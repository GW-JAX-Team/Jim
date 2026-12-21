// CUDA specialization included inside aligned_walk.h. State shared by
// the proposal service warp, edge warps and four-lane calibration groups.
#pragma once
#include "aligned_band.h"
#ifdef JIM_WINDOWED_WALKS
#include "aligned_window.h"
#endif

template<int W>
struct Pipeline {
  static_assert(W==3 || W==5);
  static constexpr int threads=32*(W+1);
  static constexpr int capacity=W==5 ? 64 : 320;
  static constexpr int depth=32/W;
  static int blocks(int rows) { return (rows+W-1)/W; }

  struct Chain {
    float point[10],level;
    int accepted;
    bool bad;
  };
  Chain chain[W];
  State candidate[W];
#ifdef JIM_FACTORED_WALKS
  ripple_native::MassPowers mass[W];
#endif
  Jump jumps[2][depth][W];
  float2 wave[W][capacity];
#ifdef JIM_WINDOWED_WALKS
  WindowBuffer<capacity> window[W];
#else
  float4 edge[W][capacity];
#endif
  float sums[W][2][67];
  LocalFactor factors[W][4];
};

// Each refill writes a complete future batch into the inactive bank.
// No draw depends on the outcome of an earlier proposal.
template<int W>
LOCAL void refill(Pipeline<W>& g,const Walk& w,int lane,int64_t first,int64_t start,int bank) {
  const int k=lane/W, slot=lane%W;
  if (k<g.depth && first+slot<w.rows && start+k<w.steps)
    prepare_jump(w,g.jumps[bank][k][slot],first+slot,start+k);
}

// Each lane traverses one primary and one optional secondary column.
// The secondary pointer and stride stay fixed across the full edge grid.
LOCAL void mixed_columns(const float4* edge,const float2* p,float* out,int n,int lane) {
  const float2* first=p+2*n+lane;
  const float2* second=lane<22 ? p+34*n+lane : p+(lane&1);
  const int stride=lane<22 ? 22 : 2;
  const bool power=lane<12 || lane==22;
  float primary=0,real=0,imag=0;
  #pragma unroll 4
  for (int i=0;i<n;++i) {
    const float4 v=edge[i];
    const float2 a=first[32*i], b=second[stride*i];
    primary=fmaf(a.y,v.w,fmaf(a.x,v.z,primary));
    if (power) real=fmaf(b.y,v.w,fmaf(b.x,v.z,real));
    else {
      real+=v.x*b.x-v.y*b.y;
      imag+=v.x*b.y+v.y*b.x;
    }
  }
  out[23+lane]=primary;
  if (lane<12) out[55+lane]=real;
  else if (lane==22) out[22]=real;
  else if (lane<24) {
    const int j=lane==23 ? 0 : lane-11;
    out[2*j]=real;
    out[2*j+1]=imag;
  }
}

template<int W>
LOCAL void projected_edges(Pipeline<W>& g,Walk w,int slot,int lane) {
  const State& s=g.candidate[slot];
  const int n=int(w.n);
  float2* wave=g.wave[slot];
#ifdef JIM_WINDOWED_WALKS
  float4* edge=g.window[slot].edge;
#else
  float4* edge=g.edge[slot];
#endif
  for (int i=lane;i<n;i+=32) {
    float a,b;
#ifdef JIM_FACTORED_WALKS
    ripple_native::mixed_edge<true>(s.coeff,w.config[22]!=0,w.grid[i],a,b,
                                    &g.mass[slot],w.grid+i,n);
#else
    ripple_native::mixed_edge(s.coeff,w.config[22]!=0,w.grid[i],a,b);
#endif
    wave[i]=make_float2(a,b);
  }
  __syncwarp();
  for (int site=0;site<2;++site) {
    const double* beam=s.x+11+3*site;
    const float2* ref=reinterpret_cast<const float2*>(w.data)+site*pipeline_pairs(n);
    for (int i=lane;i<n;i+=32) {
      const float2 u=ref[i], h=wave[i];
      const double cycles=w.grid[i]*beam[2];
      const float angle=float(-2*ripple_native::pi*(cycles-nearbyint(cycles)));
      float sn,cs;
      sincosf(angle,&sn,&cs);
      const float x=cs*float(beam[0])-sn*float(beam[1]);
      const float y=sn*float(beam[0])+cs*float(beam[1]);
      const float ar=h.x*u.x-h.y*u.y, ai=h.x*u.y+h.y*u.x;
      const float re=ar*x-ai*y, im=ar*y+ai*x;
      edge[i]=make_float4(re,im,re*re+im*im,0);
    }
    __syncwarp();
    // Adjacent-bin terms include the boundary between two warp tiles.
    for (int i=lane;i+1<n;i+=32)
      edge[i].w=edge[i].x*edge[i+1].x+edge[i].y*edge[i+1].y;
    __syncwarp();
#ifdef JIM_WINDOWED_WALKS
    window_columns(g.window[slot],ref+n,g.sums[slot][site],n,lane);
#else
    mixed_columns(edge,ref+n,g.sums[slot][site],n,lane);
#endif
    __syncwarp();
  }
}

LOCAL double component_sum(double x) {
  x+=__shfl_xor_sync(0xffffffffu,x,1,4);
  return x+__shfl_xor_sync(0xffffffffu,x,2,4);
}

// s.valid remains immutable across setup warps. Only after the block
// barrier may a consumer read the chart warp's physical support result.
LOCAL bool supported_candidate(const State& s) {
#ifdef JIM_CONCURRENT_WALKS
  return s.valid && s.x[10]!=-INFINITY;
#else
  return s.valid;
#endif
}

// The whole first warp participates. Four adjacent lanes handle the
// amplitude and phase factors of two detectors for a single candidate.
// Inactive groups contribute neutral values to the warp collectives.
template<int W>
LOCAL void finish_candidates(Pipeline<W>& g,Walk w,int lane) {
  const int slot=lane/4, component=lane%4, safe=slot<W ? slot : 0;
  State& s=g.candidate[safe];
  const bool active=slot<W && supported_candidate(s);
  const auto& z=g.sums[safe];
  PhaseStats phase{};
  double base=0;
  if (active) {
    phase=phase_stats(double(z[0][0])+z[1][0],double(z[0][1])+z[1][1]);
    base=phase.value-.5*(double(z[0][22])+z[1][22]);
  }
  const double* prior=w.sigma+component*100;
  LocalFactor& factor=g.factors[safe][component];
  BandSums sums{};
  const bool ok=active && density_finite(base) &&
      forward_band(z[component/2],prior,component&1,phase,factor,sums);
  const unsigned good=__ballot_sync(0xffffffffu,ok);
  const double logdet=component_sum(sums.logdet);
  const double xx=component_sum(sums.xx), xy=component_sum(sums.xy), yy=component_sum(sums.yy);
  const double x=component_sum(sums.x), y=component_sum(sums.y);
  double det=0,dx=0,dy=0;
  const bool valid=((good>>(4*slot))&15u)==15u &&
      phase_update(phase,xx,xy,yy,x,y,det,dx,dy);
  double q=0;
  double peak=valid ? reverse_band(factor,prior,dx,dy,q) : INFINITY;
  peak=fmax(peak,__shfl_xor_sync(0xffffffffu,peak,1,4));
  peak=fmax(peak,__shfl_xor_sync(0xffffffffu,peak,2,4));
  const double quadratic=component_sum(q);
  if (!active || component!=0) return;
  double value=base;
  if (valid && peak<3) {
    const double adjusted=base+.5*quadratic-logdet-.5*log(det);
    if (density_finite(adjusted)) value=adjusted;
  }
  const float score=float(s.x[10]+value+w.box[20]);
  s.score=score;
  s.fatal=!density_finite(score) && !(score<0);
  s.take=density_finite(score) && score>(w.pool ? w.pool[11*w.rows-1] : *w.cut);
}

template<int W>
__global__ void __launch_bounds__(Pipeline<W>::threads) constrained_walk(Walk w) {
  static_assert(sizeof(Pipeline<W>)<=48*1024,"Pipeline exceeds static shared memory");
  __shared__ Pipeline<W> g;
  const int warp=threadIdx.x/32, lane=threadIdx.x%32;
  const int64_t first=int64_t(blockIdx.x)*W, row=first+lane;
  const bool leader=warp==0 && lane<W && row<w.rows;
  if (leader) {
    const float* p=w.pool ? parent_of(w,row) : w.initial+10*row;
    auto& chain=g.chain[lane];
    for (int i=0;i<10;++i) chain.point[i]=p[i];
    chain.level=w.pool ? p[10] : w.levels[row];
    chain.accepted=0;
    chain.bad=false;
  }
  if (warp==W && w.pool) refill(g,w,lane,first,0,0);
  __syncthreads();
#ifdef JIM_CONCURRENT_WALKS
  constexpr int setup_warps=3, amplitude=3;
#else
  constexpr int setup_warps=2, amplitude=2;
#endif
  for (int64_t step=0;step<w.steps;++step) {
    const int bank=(step/g.depth)&1, index=step%g.depth;
    if (warp==0 && lane<W) {
      State& s=g.candidate[lane];
      s.take=s.fatal=s.valid=false;
      if (leader)
        propose_move(w,s,row,step,g.chain[lane].point,
                     w.pool ? &g.jumps[bank][index][lane] : nullptr);
    }
    __syncthreads();
    if (warp<setup_warps && lane<W && g.candidate[lane].valid) {
      State& s=g.candidate[lane];
      if (warp==0) setup_coefficients<1>(w,s);
#ifdef JIM_CONCURRENT_WALKS
      else if (warp==2) {
        chart_response(s.coordinates,w.config,w.sites,s.x,s.cutoff,false);
        if (s.x[10]!=-INFINITY) setup_coefficients<4>(w,s);
      }
#endif
      else {
        setup_coefficients<amplitude>(w,s);
#ifdef JIM_FACTORED_WALKS
        // This warp owns both mass values and eta. No inter-warp reads here.
        g.mass[lane]=ripple_native::mass_powers(g.candidate[lane].coeff,w.config[22]!=0);
#endif
      }
    }
    __syncthreads();
    if (warp==W) {
      if (w.pool && index==0) refill(g,w,lane,first,step+g.depth,bank^1);
    } else if (supported_candidate(g.candidate[warp])) {
      projected_edges(g,w,warp,lane);
    }
    __syncthreads();
    if (!warp) finish_candidates(g,w,lane);
    if (!warp) __syncwarp();
    if (leader) {
      const State& s=g.candidate[lane];
      auto& chain=g.chain[lane];
      chain.bad|=s.fatal;
      if (s.take) {
        for (int i=0;i<10;++i) chain.point[i]=s.trial[i];
        chain.level=s.score;
        ++chain.accepted;
      }
    }
    __syncthreads();
  }
  if (leader) {
    const auto& chain=g.chain[lane];
    for (int i=0;i<10;++i) w.points[10*row+i]=chain.point[i];
    w.scores[row]=chain.level;
    w.accepted[row]=chain.accepted;
    w.bad[row]=chain.bad;
  }
}
