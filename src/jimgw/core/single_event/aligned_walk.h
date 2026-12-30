// A walker owns its state across constrained moves. Grouped CUDA builds
// assign a warp per walker and share setup warps across the group.
// Use supplied draws for replay or draw directly from ranked survivors. XLA owns the scratch rows.
#pragma once
namespace {
using Draws = ffi::BufferR3<ffi::F32>;
using Counts = ffi::BufferR1<ffi::S32>;
using Vector = ffi::BufferR1<ffi::F64>;
#ifdef __CUDACC__
__host__ __device__
#endif
inline int64_t gram_size(int64_t nodes,bool banded) {
  return banded ? nodes+1+4*nodes-6 : (nodes+1)*(nodes+2)/2;
}

#if defined(JIM_CONCURRENT_WALKS) && !defined(JIM_FACTORED_WALKS)
#error "Concurrent setup requires factored walks"
#endif
#ifdef JIM_FAST_WALKS
using WalkGrid = ffi::BufferR2<ffi::F32>;
using WalkData = ffi::BufferR3<ffi::F32>;
using WalkSigma = ffi::BufferR3<ffi::F32>;
using WalkQnm = ffi::BufferR1<ffi::F32>;
inline int64_t walk_edges(WalkGrid grid) {
  const auto r = grid.dimensions()[0];
  return (r >= 98 && (r - 2) % 3 == 0 && grid.dimensions()[1] == 4) ? ((r - 2) / 3) : -1;
}
constexpr int kFastMaxSites = 3;
constexpr int fast_edge_limit(int64_t sites) { return sites == 3 ? 1024 : 320; }
inline bool valid_walk_data(WalkData data, int64_t places, int64_t nodes, bool banded) {
  const auto sites = data.dimensions()[0];
  if (sites < 2 || sites > kFastMaxSites || !banded || nodes != 10 ||
      places < 32 || places > fast_edge_limit(sites) || places % 32 != 0) return false;
  const auto rec = data.dimensions()[1];
  return data.dimensions()[2] == 4 &&
         (rec == 4 * places + 32 || rec == 12 * places + 10);
}
#else
using WalkSigma = Network;
using WalkQnm = Vector;
#ifdef JIM_FACTORED_WALKS
#if !defined(JIM_WINDOWED_WALKS) || !defined(JIM_PIPELINED_WALKS)
#error "Factored walks require the windowed pipeline"
#endif
using WalkGrid = Matrix;
inline int64_t walk_edges(WalkGrid grid) {
  return grid.dimensions()[0]==9 ? grid.dimensions()[1] : -1;
}
#else
using WalkGrid = Vector;
inline int64_t walk_edges(WalkGrid grid) {return grid.dimensions()[0];}
#endif

// The split handler uses rank-three inputs so an old packer cannot
// silently bind an ordinary detector table with the same byte count.
#ifdef JIM_PIPELINED_WALKS
#if !defined(JIM_GROUPED_WALKS) || !defined(__CUDACC__)
#error "Pipeline requires grouped CUDA"
#endif
using WalkData = ffi::BufferR3<ffi::F32>;
__host__ __device__ inline int pipeline_pairs(int n) {
#ifdef JIM_WINDOWED_WALKS
  return n+32+26*32*((n+31)/32);
#else
  return 57*n;
#endif
}
bool valid_walk_data(WalkData data, int64_t n, int64_t nodes, bool banded) {
  return banded && nodes==10 && n<=320 && data.dimensions()[0]==2 &&
         data.dimensions()[1]==pipeline_pairs(int(n)) && data.dimensions()[2]==2 &&
         reinterpret_cast<uintptr_t>(data.typed_data())%alignof(float2)==0;
}
#elif defined(JIM_SPLIT_COLUMNS)
#if !defined(JIM_GROUPED_WALKS) || !defined(__CUDACC__)
#error "Split columns require grouped CUDA walks"
#endif
using WalkData = Network;
bool valid_walk_data(WalkData data, int64_t n, int64_t nodes, bool banded) {
  return banded && nodes==10 && data.dimensions()[1]==57*n && data.dimensions()[2]==2 &&
         reinterpret_cast<uintptr_t>(data.typed_data())%alignof(double2)==0;
}
#else
using WalkData = Matrix;
bool valid_walk_data(WalkData data, int64_t n, int64_t nodes, bool banded) {
  return data.dimensions()[1]==n*(2+2*(nodes+1)+2*gram_size(nodes,banded));
}
#endif
#endif  // JIM_FAST_WALKS

struct Walk {
  const float *initial, *levels, *draws, *cut;
  const double *config, *box;
#ifdef JIM_FAST_WALKS
  const float *grid, *data, *sigma, *rd, *damp;
#else
  const double *grid;
#ifdef JIM_PIPELINED_WALKS
  const float* data;
#else
  const double* data;
#endif
  const double *sigma, *rd, *damp;
#endif
  float *points, *scores;
  int32_t *accepted;
  bool *bad;
  double *work;
  int64_t rows, steps, sites, n, nodes, stride, fit;
  const float *pool=nullptr, *scales=nullptr;
  const double *progress=nullptr;
  const uint32_t *words=nullptr;
  int64_t pairs=0;
  bool banded=false, speculative=false;
};

struct State {
  double x[20], coeff[81], totals[3], coordinates[11], cutoff;
  float trial[10];
  float score;
  bool valid, take, fatal;
};

// Counter stream and draw order for the differential-evolution sampler of Alvey et al. (2026).
// Each iteration, walker and move has its own deterministic starting offset.
LOCAL uint64_t mix64(uint64_t x) {
  x+=0x9e3779b97f4a7c15ULL;
  x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;
  return x^(x>>31);
}
LOCAL uint64_t stream_word(const Walk& w,uint64_t a,uint64_t b) {
  const uint64_t seed=(uint64_t(w.words[0])<<32)|w.words[1];
  return mix64(mix64(seed^mix64(a*0x100000001b3ULL+b)));
}
LOCAL uint32_t mix32(uint32_t x) {
  x=(x^(x>>16))*0x7feb352du;
  x=(x^(x>>15))*0x846ca68bu;
  return x^(x>>16);
}
struct MoveStream {
  uint32_t key,offset;
  LOCAL uint32_t next() {
    return mix32(key^mix32(0x7f4a7c15u+0x9e3779b9u*offset++));
  }
  LOCAL int below(int n) {return int((uint64_t(next())*n)>>32);}
  LOCAL float unit(int positive=0) {return float((next()>>8)+positive)*0x1p-24f;}
};

LOCAL const float* parent_of(const Walk& w,int64_t row) {
  const int it=int(w.progress[0]);
  const auto pair=stream_word(w,0x57a27ULL+it,row)%w.pairs;
  const auto side=stream_word(w,0xb0b0,it)&1;
  return w.pool+11*(w.rows+2*pair+side);
}

// Queue only state-independent quantities. The multiply-add must use the
// current parent after every preceding accept or reject.
struct Jump {
  float difference[10], noise[10], scale;
  unsigned active;
  LOCAL void apply(float* trial,const float* from) const {
    for (int j=0;j<10;++j)
      trial[j]=(active & (1u<<j)) ? fmaf(scale,difference[j],from[j])+noise[j] : from[j];
  }
};

LOCAL void prepare_jump(const Walk& w,Jump& jump,int64_t row,int64_t step) {
  const int it=int(w.progress[0]);
  const uint64_t word=stream_word(w,it+1,row);
  MoveStream rng{uint32_t(word)^uint32_t(word>>32),uint32_t(25*step)};
  const int a=rng.below(w.pairs);
  const int b=(a+1+rng.below(w.pairs-1))%w.pairs;
  const int side=int(stream_word(w,0xb0b0,it)&1);
  const float* donors=w.pool+11*(w.rows+1-side);
  const int forced=rng.below(10);
  float gamma=w.scales[it]*(2.38f/sqrtf(18.f))*exp2f(4*rng.unit()-3);
  if (rng.unit()<.1f) gamma=1;
  jump.scale=gamma;
  unsigned mask=0;
  for (int i=0;i<10;++i) if (rng.unit()<.9f || i==forced) mask|=1u<<i;
  jump.active=mask;
  for (int i=0;i<10;i+=2) {
    const float r=1.e-4f*sqrtf(-2*logf(rng.unit(1)));
    const float angle=float(2*ripple_native::pi*rng.unit());
    for (int h=0;h<2;++h) {
      const int j=i+h;
      jump.difference[j]=donors[22*a+j]-donors[22*b+j];
      jump.noise[j]=r*(h ? sinf(angle) : cosf(angle));
    }
  }
}

LOCAL void draw_trial(const Walk& w,float* trial,int64_t row,int64_t step,const float* from) {
  Jump jump;
  prepare_jump(w,jump,row,step);
  jump.apply(trial,from);
}

LOCAL void propose_move(Walk w, State& s, int64_t row, int64_t step,
                        const float* from,const Jump* queued=nullptr) {
  double* c=s.coordinates;
  c[10]=0;
  s.valid=true;
  if (queued) queued->apply(s.trial,from);
  else if (w.pool) draw_trial(w,s.trial,row,step,from);
  for (int i=0;i<10;++i) {
    float u;
    if (w.pool) u=s.trial[i];
    else {
      const float* d=w.draws+31*(step*w.rows+row);
      const float delta=fmaf(d[10],d[i],d[11+i]);
      u=from[i]+(d[21+i] ? delta : 0.f);
    }
    s.trial[i]=u;
    s.valid=s.valid && u>0 && u<1;
    c[i]=w.box[i]+w.box[10+i]*u;
  }
  if (!s.valid) return;
#ifdef JIM_CONCURRENT_WALKS
  // The pipeline does not use the full phase fit. Reuse its scratch
  // scalar for the spin span until the chart warp consumes it.
  s.cutoff=chart_intrinsic(c,w.config,s.x);
  for (int i=0;i<4;++i)
    s.valid=s.valid && s.x[i]>w.config[2*i] && s.x[i]<w.config[2*i+1];
  if (w.config[22])
    for (int i=8;i<10;++i)
      s.valid=s.valid && c[i]>w.config[2*i] && c[i]<w.config[2*i+1];
#else
  chart_row(c,w.config,w.sites,s.x,w.fit!=0);
  if (s.x[10]==-INFINITY) {s.valid=false; return;}
#endif
}

template<int Part>
LOCAL void setup_coefficients(const Walk& w, State& s) {
  const double q=s.x[1];
  double p[11]={s.x[0],q/((1+q)*(1+q)),s.x[2],s.x[3]};
  int j=4;
#ifdef JIM_CONCURRENT_WALKS
  // Tides and rotated sky are mutually exclusive. Read the immutable
  // tidal coordinates while the chart warp writes x[4..16].
  if (w.config[22]) {p[j++]=s.coordinates[8]; p[j++]=s.coordinates[9];}
  static_assert(Part==1 || Part==3 || Part==4);
  if constexpr (Part==4) p[j++]=s.x[4];
  else p[j++]=1.;
#else
  if (w.config[22]) {p[j++]=s.x[8]; p[j++]=s.x[9];}
  p[j++]=s.x[4];
#endif
  p[j++]=0; p[j++]=w.box[21];
  p[j++]=w.box[22]; p[j++]=w.box[23];
#ifdef JIM_FACTORED_WALKS
  if (j==9) ripple_native::factored_pack7<Part>(p,w.rd,w.damp,s.coeff);
  else ripple_native::factored_pack9<Part>(p,w.rd,w.damp,s.coeff);
#else
  ripple_native::prepare<Part>(p,j,w.rd,w.damp,s.coeff,0);
#endif
}

#ifdef JIM_FAST_WALKS
#include "aligned_fast.h"
#ifndef __CUDACC__
#include "aligned_cpu_fast.h"
#endif
#elif defined(JIM_PIPELINED_WALKS)
#include "aligned_pipeline.h"
#else
LOCAL void begin_waveform(const Walk& w, State& s) {
  if (w.fit) {
    // The fit uses zero orbital phase and the spacing of its own sparse
    // grid. Restore the likelihood cutoff and phase before projection.
    s.cutoff=s.coeff[63];
    s.coeff[61]=0;
    s.coeff[63]=floor(w.box[26]/s.coeff[62]/w.box[25])*w.box[25];
  }
  for (int i=0;i<3;++i) s.totals[i]=0;
}

LOCAL void unpack_site(Walk w,State& s,int64_t site,const double* z,
                       const double* gram,double* table) {
  s.totals[0]+=z[0]; s.totals[1]+=z[1]; s.totals[2]+=gram[0];
  const int64_t n=w.nodes;
  const double* sig=w.sigma+2*n*site;
  for (int i=0;i<n;++i) {
    double* t=table+(site*n+i)*(n+5);
    t[0]=z[2*i+2]; t[1]=z[2*i+3]; t[2]=gram[i+1];
    t[3]=w.banded ? 1 : sig[i]; t[4]=w.banded ? 1 : sig[n+i];
    if (w.banded) {
      // Only the lower triangle within the band is read by factor_component.
      for (int d=0;d<=3 && d<=i;++d)
        t[5+i-d]=gram[n+1+d*n-d*(d-1)/2+i-d];
      continue;
    }
    for (int j=0;j<n;++j) {
      const int a=(i<j ? i : j)+1, b=(i<j ? j : i)+1;
      t[5+j]=gram[a*(n+1)-a*(a-1)/2+b-a];
    }
  }
}

template<int Width=32>
LOCAL void score_move(Walk w,State& s,double* table) {
  double out[5];
  calibrate<Width>({s.totals,table,out,table+w.sites*w.nodes*(w.nodes+5),w.sites,w.nodes,
             w.banded ? w.sigma : nullptr},0);
#ifdef JIM_GROUPED_WALKS
  if (threadIdx.x%Width) return;
#endif
  // This walk keeps the linear calibration factor. The dense weights use the full one.
  const double value=out[4] ? out[0] : NAN;
  const float trial=float(s.x[10]+value+w.box[20]);
  s.fatal=!density_finite(trial) && !(trial<0);
  s.take=density_finite(trial) && trial>(w.pool ? w.pool[11*w.rows-1] : *w.cut);
  s.score=trial;
}

// Only the branch reached by the chain may publish a score or fatal flag.
LOCAL void commit_move(const Walk& w,const State& s,int64_t row) {
  if (s.fatal) w.bad[row]=true;
  if (!s.take) return;
  for (int i=0;i<10;++i) w.points[10*row+i]=s.trial[i];
  w.scores[row]=s.score;
  ++w.accepted[row];
}

template<int C>
LOCAL void propose_slots(const Walk& w,State* slots,int64_t row,int64_t step) {
  for (int i=0;i<C;++i) slots[i].take=slots[i].fatal=slots[i].valid=false;
  if (row>=w.rows) return;
  const float* from=w.points+10*row;
  propose_move(w,slots[0],row,step,from);
  if constexpr (C==3) {
    if (step+1>=w.steps) return;
    propose_move(w,slots[1],row,step+1,from);
    if (slots[0].valid) propose_move(w,slots[2],row,step+1,slots[0].trial);
  }
}

template<int C>
LOCAL void commit_slots(const Walk& w,const State* slots,int64_t row) {
  commit_move(w,slots[0],row);
  if constexpr (C==3) commit_move(w,slots[0].take ? slots[2] : slots[1],row);
}

#ifdef JIM_GROUPED_WALKS
#define WALK_SYNC() __syncwarp()
#elif defined(__CUDACC__)
#define WALK_SYNC() __syncthreads()
#else
#define WALK_SYNC() ((void)0)
#endif

LOCAL double* calibration_table(Walk w,int64_t slot) {
  return w.work+slot*w.stride+4*w.n+2*(w.nodes+1)+gram_size(w.nodes,w.banded);
}

#ifdef JIM_SPLIT_COLUMNS
// One warp contracts a detector. Each lane handles one of the first
// 32 nonconstant powers, then up to one more power or complex match.
// The work stride can be odd, so read ratios as scalars. Only the
// paired read-only table is guaranteed to have double2 alignment.
LOCAL void split_columns(const double* r, const double* moments,
                         double* z, int64_t n, int lane) {
  const double2* base=reinterpret_cast<const double2*>(moments);
  const double2* cols=base+2*n;
  // Select the second stream once per lane. Lanes 22 and 23 read
  // the two constants. Lanes 24-31 share those valid addresses and
  // discard the second result, keeping a single load path per edge.
  const double2* second=lane<22 ? cols+32*n+lane : base+(lane&1);
  const int64_t stride=lane<22 ? 22 : 2;
  double power=0, real=0, imag=0;
  double x=r[0], y=r[1];
  const bool quadratic=lane<12 || lane==22;
  for (int64_t i=0;i<n;++i) {
    const double2 a=cols[32*i+lane];
    const double2 b=second[i*stride];
    const double norm=__fma_rn(x,x,y*y);
    power=__fma_rn(norm,a.x,power);
    if (quadratic) {
      // Preserve the single rounding even across the match/power branch.
      real=__fma_rn(norm,b.x,real);
    } else {
      real+=x*b.x-y*b.y;
      imag+=x*b.y+y*b.x;
    }
    if (i+1<n) {
      const double u=r[2*i+2], v=r[2*i+3];
      const double dot=__fma_rn(x,u,y*v);
      power=__fma_rn(dot,a.y,power);
      if (quadratic) real=__fma_rn(dot,b.y,real);
      x=u; y=v;
    }
  }
  // The ten-node layout has 22 real match components followed by
  // 45 power components in the contiguous walker workspace.
  z[23+lane]=power;
  if (lane<12) z[55+lane]=real;
  else if (lane==22) z[22]=real;
  else if (lane<24) {
    const int col=lane==23 ? 0 : lane-11;
    z[2*col]=real;
    z[2*col+1]=imag;
  }
}
#endif

LOCAL void evaluate_slot(Walk w,State& state,int64_t slot,int64_t lane,int64_t lanes,
                         double* shared_ratio=nullptr) {
  const int64_t k=w.nodes+1, packed=gram_size(w.nodes,w.banded), n=w.n;
  double* amp=w.work+slot*w.stride;
  double *phase=amp+n, *ratio=phase+n, *z=ratio+2*n, *gram=z+2*k, *table=calibration_table(w,slot);
  // Keep the global workspace layout identical for larger grids and replay.
  if (shared_ratio) ratio=shared_ratio;
  WALK_SYNC();
  const bool valid=state.valid;
  // Finish reading the shared flag before the next proposal can overwrite it.
  WALK_SYNC();
  if (!valid) return;
  if (w.fit) {
    // Reuse the phase buffer in tiles. The fit grid can be longer than
    // the likelihood grid. Accumulate in bin order on both backends.
    const double *edges=w.box+27, *anchor=edges+w.fit, *weights=anchor+w.fit;
    double slope=0,previous=0;
    for (int64_t start=0;start<w.fit;start+=n) {
      const auto count=(w.fit-start<n ? w.fit-start : n);
      for (int64_t i=lane;i<count;i+=lanes) {
        double unused,value;
        ripple_native::point(state.coeff,w.config[22]!=0,edges[start+i],unused,value);
        phase[i]=value-anchor[start+i];
      }
      WALK_SYNC();
      if (!lane) {
        for (int64_t i=0;i<count;++i) {
          if (start+i) slope+=weights[start+i-1]*((previous+phase[i])*.5);
          previous=phase[i];
        }
      }
      WALK_SYNC();
    }
    if (!lane) {
      state.coeff[61]=w.box[21]; state.coeff[63]=state.cutoff;
      if (!density_finite(slope)) {
        // Recheck the deferred time prior at zero shift. A failed fit
        // is fatal only for an otherwise supported proposal.
        chart_row(state.coordinates,w.config,w.sites,state.x);
        if (state.x[10]!=-INFINITY) state.fatal=true;
        state.valid=false;
      } else {
        state.coordinates[10]=fmax(-w.box[24],fmin(w.box[24],slope));
        chart_row(state.coordinates,w.config,w.sites,state.x);
        state.valid=state.x[10]!=-INFINITY;
      }
    }
    WALK_SYNC();
    const bool supported=state.valid;
    WALK_SYNC();
    if (!supported) return;
  }
  for (int64_t i=lane;i<n;i+=lanes)
    ripple_native::point(state.coeff,w.config[22]!=0,w.grid[i],amp[i],phase[i]);
  for (int64_t site=0;site<w.sites;++site) {
    const double* ref=w.data+site*n*(2+2*k+2*packed);
    const double* match=ref+2*n;
    Mode m{w.grid,ref,amp,phase,state.x+11+3*site,0,0,0};
    for (int64_t i=lane;i<n;i+=lanes) synthesize(m,0,i,ratio+2*i);
    WALK_SYNC();
#ifdef JIM_SPLIT_COLUMNS
    split_columns(ratio,match,z,n,lane);
#else
    const double* diag=match+2*n*k;
    BinTables b{ratio,match,diag,diag+n*packed,z,gram,n,k,packed};
    for (int64_t col=lane;col<k+packed;col+=lanes) bin_column(b,0,col);
#endif
    WALK_SYNC();
    if (!lane) unpack_site(w,state,site,z,gram,table);
    WALK_SYNC();
  }
#if defined(JIM_PACKED_SOLVES)
  // After the block barrier a different warp consumes the table.
#elif defined(JIM_GROUPED_WALKS)
  score_move(w,state,table);
  WALK_SYNC();
#else
  if (!lane) score_move(w,state,table);
#endif
}

// Only active slots with a valid proposal can publish a score. A tile
// may refer to a different walker than its warp did during projection.
template<int Count, int Width>
LOCAL int packed_candidate(int tid,int64_t block,int64_t size,const State* states) {
  const int index=tid/Width;
  if (index>=Count || block*Count+index>=size || !states[index].valid) return -1;
  return index;
}

#ifdef JIM_GROUPED_WALKS
// The kernel, standalone launcher and graph must use the same grouping.
template<int C>
struct WalkLayout {
  static_assert(C==1 || C==3);
#if defined(JIM_PAIR_WALKS)
  static constexpr int walkers=2;
#elif defined(JIM_COMPACT_WALKS)
  static constexpr int walkers=C==3 ? 3 : 4;
#else
  static constexpr int walkers=5;
#endif
  static constexpr int threads=32*walkers*C;
  static int blocks(int rows) { return (rows+walkers-1)/walkers; }
};
template<int C>
__global__ void __launch_bounds__(WalkLayout<C>::threads) constrained_walk(Walk w) {
  constexpr int walkers_per_block=WalkLayout<C>::walkers;
  __shared__ State states[walkers_per_block*C];
  const int warp=threadIdx.x/32, lane=threadIdx.x%32;
  const int64_t row=int64_t(blockIdx.x)*walkers_per_block+warp/C;
  double* shared_ratio=nullptr;
#ifdef JIM_SHARED_RATIOS
  // Each candidate warp owns one complex ratio vector across detector passes.
  constexpr int capacity=C==3 ? 64 : 320;
  __shared__ double ratios[walkers_per_block*C][2*capacity];
  if (w.n<=capacity) shared_ratio=ratios[warp];
#endif
  State* slots=states+(warp/C)*C;
  const bool leader=!lane && warp%C==0;
#elif defined(__CUDACC__)
__global__ void constrained_walk(Walk w) {
  constexpr int C=1;
  __shared__ State slots[C];
  const int64_t row=blockIdx.x, lane=threadIdx.x, lanes=blockDim.x;
  const bool leader=!lane;
#else
template<int C>
void cpu_walk(Walk w,int64_t row) {
  State slots[C];
  constexpr int64_t lane=0, lanes=1;
  constexpr bool leader=true;
#endif
  if (leader && row<w.rows) {
    if (w.pool) {
      const float* parent=parent_of(w,row);
      for (int i=0;i<10;++i) w.points[10*row+i]=parent[i];
      w.scores[row]=parent[10];
    } else {
      for (int i=0;i<10;++i) w.points[10*row+i]=w.initial[10*row+i];
      w.scores[row]=w.levels[row];
    }
    w.accepted[row]=0; w.bad[row]=false;
  }
  for (int64_t step=0;step<w.steps;step+=(C==3 ? 2 : 1)) {
    if (leader) propose_slots<C>(w,slots,row,step);
#ifdef JIM_GROUPED_WALKS
    __syncthreads();
    // Inactive warps still service the partial group and join every barrier.
    if (warp<2 && lane<walkers_per_block*C && states[lane].valid) {
      if (warp==0) setup_coefficients<1>(w,states[lane]);
      else setup_coefficients<2>(w,states[lane]);
    }
    __syncthreads();
    if (!lane && states[warp].valid) begin_waveform(w,states[warp]);
    if (row<w.rows)
      evaluate_slot(w,states[warp],row*C+warp%C,lane,32,shared_ratio);
#ifdef JIM_PACKED_SOLVES
    // Each group of eight lanes solves one candidate. Include inactive
    // warps at both barriers so tables and scores can cross warp boundaries.
    __syncthreads();
    constexpr int width=8, count=walkers_per_block*C;
    const int candidate=packed_candidate<count,width>(threadIdx.x,blockIdx.x,w.rows*C,states);
    if (candidate>=0) {
      const int64_t slot=int64_t(blockIdx.x)*count+candidate;
      score_move<width>(w,states[candidate],calibration_table(w,slot));
    }
    __syncthreads();
#else
    if constexpr (C==3) __syncthreads();
#endif
#else
    for (int i=0;i<C;++i) {
      if (leader && slots[i].valid) {
        setup_coefficients<0>(w,slots[i]);
        begin_waveform(w,slots[i]);
      }
      evaluate_slot(w,slots[i],row*C+i,lane,lanes);
    }
#endif
    if (leader && row<w.rows) commit_slots<C>(w,slots,row);
  }
}
#ifndef __CUDACC__
void constrained_walk(Walk w,int64_t row) {
  if (w.speculative) cpu_walk<3>(w,row);
  else cpu_walk<1>(w,row);
}
#endif
#undef WALK_SYNC
#endif  // JIM_FAST_WALKS / JIM_PIPELINED_WALKS

int64_t fit_size(int64_t length) {
  if (length==24) return 0;
#ifdef JIM_FAST_WALKS
  length-=1+2*ripple_native::qnm_size;
#endif
#ifdef JIM_FACTORED_FIT
  // Count, two QNM tables, nine power rows and one checksum.
  // ripple's strided point evaluator uses int offsets up to 8*n.
  if (length<27+12*3 || (length-27)%12!=0) return -1;
  const auto n=(length-27)/12;
  return n<=INT32_MAX/9 ? n : -1;
#else
  return length>=35 && (length-26)%3==0 ? (length-26)/3 : -1;
#endif
}

#ifdef JIM_FAST_WALKS
// Only pass host buffers here. CUDA metadata is copied on the caller's stream.
bool valid_fast_shift(const double* cfg, const double* p, int64_t length, int64_t sites) {
  const auto n=fit_size(length);
  if (n<0) return false;
  // A truncated full-fit packet must not become a zero-shift chirp walk.
  if (n==0) return cfg[41]==0.05;
  if (sites!=2) return false;
  // After the usual phase-fit pack, one count and two fp64 QNM tables.
  if (cfg[22]!=0 || cfg[39]!=0 || cfg[40]!=0 || cfg[41]!=0 ||
      p[26+3*n]!=n || p[24]!=0.05 || p[25]!=p[28]-p[27] ||
      p[26]!=0.2 || !(p[27]>0) || !(p[22]>0)) return false;
  const double *edge=p+27, *weight=edge+2*n;
  for (int64_t i=0;i<26+3*n;++i)
    if (!std::isfinite(p[i])) return false;
  bool positive=false,negative=false;
  for (int64_t i=1;i<n;++i) {
    if (!(edge[i]>edge[i-1])) return false;
    positive|=weight[i-1]>0;
    negative|=weight[i-1]<0;
  }
  // Check once per dispatch, outside the constrained-move loop.
  const auto end=27+3*n+2*ripple_native::qnm_size;
  for (int64_t i=27+3*n;i<end;++i)
    if (!(p[i]>0) || !std::isfinite(p[i])) return false;
#ifdef JIM_FACTORED_FIT
  const double* powers=p+end;
  // Compare with Python's zlib.adler32 on the same contiguous fp64 bytes.
  // Limit each subtotal to the standard 5552 byte block before reduction.
  const auto* bytes=reinterpret_cast<const unsigned char*>(powers);
  const int64_t size=9*n*sizeof(double);
  uint32_t lo=1, hi=0;
  for (int64_t start=0;start<size;start+=5552) {
    const auto stop=std::min(start+5552,size);
    for (auto k=start;k<stop;++k) {
      lo+=bytes[k];
      hi+=lo;
    }
    lo%=65521;
    hi%=65521;
  }
  if (p[length-1]!=double((hi<<16)|lo)) return false;
  for (int64_t i=0;i<n;++i) {
    if (powers[i]!=edge[i]) return false;
    for (int row=1;row<9;++row) {
      const double v=powers[row*n+i];
      if (!std::isfinite(v) || (row!=3 && !(v>0))) return false;
    }
  }
#endif
  return positive && negative;
}

#ifndef __CUDACC__
bool valid_fast_cpu_shift(Vector config,Vector box,int64_t sites) {
  return config.dimensions()[0]==44+13*sites &&
         valid_fast_shift(config.typed_data(),box.typed_data(),box.dimensions()[0],sites);
}
#endif
#endif

#ifdef JIM_FAST_WALKS
inline FastConfigF32 load_fast_config(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Vector config, Vector box, WalkGrid grid, WalkData data, int64_t places) {
  // Determine offsets from the validated dimensions before trusting the metadata.
  const int64_t rec=data.dimensions()[1];
  const bool window=rec==4*places+32;
  const int rows=window ? 32 : 10;
  const int sites = int(data.dimensions()[0]);
  const int config_size = 44 + 13 * sites;
  double cfg_h[44 + 13 * kFastMaxSites], box_h[24];
  float meta_h[8], bounds[kFastMaxSites][128];
#ifdef __CUDACC__
  auto copy=[&](void* to,const void* from,size_t bytes) {
    return cudaMemcpyAsync(to,from,bytes,cudaMemcpyDeviceToHost,stream)==cudaSuccess;
  };
  // Keep the chirp packet on the stack. A full packet includes the fp64
  // QNM tables. Validate it once per launch, outside the graph loop.
  const auto length=box.dimensions()[0];
  std::vector<double> packet;
  if (length>24) packet.resize(length);
  double* host_box=packet.empty() ? box_h : packet.data();
  bool ok=copy(cfg_h,config.typed_data(),config_size * sizeof(double)) &&
          copy(host_box,box.typed_data(),length * sizeof(double)) &&
          copy(meta_h,grid.typed_data()+12*places,sizeof(meta_h));
  for (int d=0;d<sites && ok;++d)
    ok=copy(bounds[d],data.typed_data()+4*((d+1)*rec-rows),4*rows*sizeof(float));
  if (cudaStreamSynchronize(stream)!=cudaSuccess || !ok) return {};
  if (!valid_fast_shift(cfg_h,host_box,length,sites)) return {};
  if (!packet.empty()) std::copy_n(host_box,24,box_h);
#else
  std::copy_n(config.typed_data(),config_size,cfg_h);
  std::copy_n(box.typed_data(),24,box_h);
  std::copy_n(grid.typed_data()+12*places,8,meta_h);
  for (int d=0;d<sites;++d)
    std::copy_n(data.typed_data()+4*((d+1)*rec-rows),4*rows,bounds[d]);
#endif
  auto index=[](float v,int limit) {
    return v>=0 && v<=limit && v==float(int(v));
  };
  if (meta_h[3]!=float(window) || !index(meta_h[4],1) ||
      !index(meta_h[5],places) || meta_h[5]<2 || meta_h[5]<=places-32 ||
      (window && places<=64) || meta_h[7]!=(sites==3 ? 3.0f : 0.0f) ||
      (sites==3 && (meta_h[4]!=0 || !std::isfinite(meta_h[6])))) return {};
  for (int d=0; d<sites; ++d) {
    const auto& det=bounds[d];
    if (window)
      for (int lane=0;lane<32;++lane)
        if (!index(det[4*lane],4)) return {};
    for (int node=0;node<10;++node) {
      const auto* range=det+4*node+int(window);
      const int limit=window ? 32 : int(meta_h[5])-1;
      if (!index(range[0],limit) || !index(range[1],limit) || range[0]>range[1])
        return {};
    }
  }
  return build_fast_config(cfg_h, box_h, static_cast<int>(meta_h[5]), meta_h, sites);
}
#endif

ffi::Error walk_call(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Points start,Scores values,Draws draws,Cut cut,Vector config,Vector box,
    WalkGrid grid,WalkData data,WalkSigma sigma,WalkQnm rd,WalkQnm damp,
    ffi::Result<Points> points,ffi::Result<Scores> scores,ffi::Result<Counts> accepted,
    ffi::Result<Mask> bad,ffi::Result<Matrix> work) {
  const auto rows=start.dimensions()[0], n=walk_edges(grid), steps=draws.dimensions()[0];
  const auto sites=sigma.dimensions()[0], nodes=sigma.dimensions()[2];
  if (rows<1 || rows>65535 || n<2 || n>2147483647 || sites<1 || sites>3 ||
      nodes<1 || nodes>256 || steps<1 || steps>2147483647)
    return ffi::Error::InvalidArgument("Invalid walk dimensions");
  const auto k=nodes+1, packed=gram_size(nodes,sigma.dimensions()[1]==20);
#if defined(JIM_PIPELINED_WALKS) || defined(JIM_FAST_WALKS)
  const int64_t stride=1;
#if defined(JIM_FAST_WALKS) && !defined(__CUDACC__)
  if (!valid_fast_cpu_shift(config,box,sites) || work->dimensions()[1]!=stride)
    return ffi::Error::InvalidArgument("Invalid fast CPU shift or candidate count");
#elif defined(JIM_FAST_WALKS)
  if (fit_size(box.dimensions()[0])<0)
    return ffi::Error::InvalidArgument("Invalid fast CUDA time shift");
#else
  if (fit_size(box.dimensions()[0])!=0 || work->dimensions()[1]!=stride)
    return ffi::Error::InvalidArgument("Pipeline requires one candidate and a chirp shift");
#endif
#else
  const auto stride=4*n+2*k+packed+sites*nodes*(3*nodes+11);
#endif
  if (start.dimensions()[1]!=10 || values.dimensions()[0]!=rows ||
      draws.dimensions()[1]!=rows || draws.dimensions()[2]!=31 ||
      config.dimensions()[0]!=44+13*sites || fit_size(box.dimensions()[0])<0 ||
      data.dimensions()[0]!=sites || !valid_walk_data(data,n,nodes,sigma.dimensions()[1]==20) ||
      (sigma.dimensions()[1]!=2 && (sigma.dimensions()[1]!=20 || nodes<5)) || rd.dimensions()[0]!=ripple_native::qnm_size ||
      damp.dimensions()[0]!=ripple_native::qnm_size || points->dimensions()[0]!=rows ||
      points->dimensions()[1]!=10 || scores->dimensions()[0]!=rows ||
      accepted->dimensions()[0]!=rows || bad->dimensions()[0]!=rows ||
      work->dimensions()[0]!=rows || (work->dimensions()[1]!=stride && work->dimensions()[1]!=3*stride))
    return ffi::Error::InvalidArgument("Inconsistent walk buffers");
  Walk w{start.typed_data(),values.typed_data(),draws.typed_data(),cut.typed_data(),
         config.typed_data(),box.typed_data(),grid.typed_data(),data.typed_data(),
         sigma.typed_data(),rd.typed_data(),damp.typed_data(),points->typed_data(),
         scores->typed_data(),accepted->typed_data(),bad->typed_data(),work->typed_data(),
         rows,steps,sites,n,nodes,stride,fit_size(box.dimensions()[0])};
  w.banded=sigma.dimensions()[1]==20;
  w.speculative=work->dimensions()[1]==3*stride;
#if defined(__CUDACC__) && !defined(JIM_GROUPED_WALKS) && !defined(JIM_FAST_WALKS)
  if (w.speculative) return ffi::Error::InvalidArgument("Lookahead needs grouped CUDA");
#endif
#ifdef JIM_FAST_WALKS
  FastConfigF32 cfg=load_fast_config(
#ifdef __CUDACC__
      stream,
#endif
      config,box,grid,data,n);
  if (cfg.places!=n || cfg.n_edges<2 || cfg.n_edges>fast_edge_limit(sites))
    return ffi::Error::InvalidArgument("Inconsistent fast walk grid metadata or time shift");
  if (w.speculative && !fast_pair_supported(cfg, steps))
    return ffi::Error::InvalidArgument("Fast lookahead requires a two-site BBH grid of 33 to 64 edges");
#ifdef __CUDACC__
  const auto launch = fast_launch(cfg, int(rows), w.speculative, w.fit != 0);
  auto status = launch.configure();
  if (status == cudaSuccess) {
    void* args[] = {&w, &cfg};
    status = cudaLaunchKernel(launch.fn, launch.groups, launch.threads, args,
                              launch.bytes, stream);
  }
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
  const FastCpuTables tab=build_fast_cpu_tables(cfg,grid.typed_data(),data.typed_data(),sigma.typed_data());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) if(rows>1)
#endif
  for (int64_t i=0;i<rows;++i) fast_cpu_walk_row(w,cfg,tab,rd.typed_data(),damp.typed_data(),i);
#endif
#elif defined(__CUDACC__)
#ifdef JIM_PIPELINED_WALKS
  if (n<=64) constrained_walk<5><<<Pipeline<5>::blocks(rows),Pipeline<5>::threads,0,stream>>>(w);
  else constrained_walk<3><<<Pipeline<3>::blocks(rows),Pipeline<3>::threads,0,stream>>>(w);
#elif defined(JIM_GROUPED_WALKS)
  if (w.speculative) constrained_walk<3><<<WalkLayout<3>::blocks(rows),WalkLayout<3>::threads,0,stream>>>(w);
  else constrained_walk<1><<<WalkLayout<1>::blocks(rows),WalkLayout<1>::threads,0,stream>>>(w);
#else
  constrained_walk<<<rows,128,0,stream>>>(w);
#endif
  const auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for if(rows>1)
#endif
  for (int64_t i=0;i<rows;++i) constrained_walk(w,i);
#endif
  return ffi::Error::Success();
}
}  // namespace
#ifdef JIM_FAST_WALKS
#ifdef JIM_FACTORED_FIT
extern "C" int aligned_factored_fit_v1() { return 1; }
#endif
#ifdef __CUDACC__
extern "C" int aligned_cuda_two_move_v1() { return 1; }
extern "C" int aligned_cuda_phase_v1() { return 1; }
extern "C" int aligned_cuda_paired_phase_v1() { return 1; }
#endif
#define JIM_WALK_HANDLER aligned_walk_fast
#elif defined(JIM_CONCURRENT_WALKS)
#define JIM_WALK_HANDLER aligned_walk_concurrent
#elif defined(JIM_FACTORED_WALKS)
#define JIM_WALK_HANDLER aligned_walk_factored
#elif defined(JIM_WINDOWED_WALKS)
#define JIM_WALK_HANDLER aligned_walk_windowed
#elif defined(JIM_PIPELINED_WALKS)
#define JIM_WALK_HANDLER aligned_walk_pipeline
#elif defined(JIM_SPLIT_COLUMNS)
#define JIM_WALK_HANDLER aligned_walk_split
#else
#define JIM_WALK_HANDLER aligned_walk
#endif
XLA_FFI_DEFINE_HANDLER_SYMBOL(JIM_WALK_HANDLER,walk_call,
    BINDING.Arg<Points>().Arg<Scores>().Arg<Draws>().Arg<Cut>().Arg<Vector>().Arg<Vector>()
        .Arg<WalkGrid>().Arg<WalkData>().Arg<WalkSigma>().Arg<WalkQnm>().Arg<WalkQnm>()
        .Ret<Points>().Ret<Scores>().Ret<Counts>().Ret<Mask>().Ret<Matrix>());
#undef JIM_WALK_HANDLER
