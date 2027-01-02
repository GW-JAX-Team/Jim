// Included by fused.cc for both CPU and CUDA. All workspaces belong to XLA.
#pragma once
#include "aligned_chart.h"
namespace {
// log I0(r), gradient and symmetric Hessian in Cartesian coordinates.
// Below 40 sum the positive I0 series and its radial derivative. Above
// 40 use the asymptotic expansion and differentiate the same series.
struct PhaseStats {
  double value, x, y, xx, xy, yy;
};

LOCAL PhaseStats phase_stats(double x, double y) {
  const double r2=x*x+y*y;
  if (r2<1e-8)
    return {r2/4-r2*r2/64, x*(.5-r2/16), y*(.5-r2/16),
            .5-r2/16-x*x/8, -x*y/8, .5-r2/16-y*y/8};
  const double r=sqrt(r2);
  double sum=1, term=1, derivative=0, value, slope, curvature;
  if (r<40) {
    for (int i=1;i<=100;++i) {
      term*=r2/(4.*i*i);
      sum+=term;
      derivative+=2*i*term;
      if (term<1e-18*sum) break;
    }
    value=log(sum);
    slope=derivative/(r*sum);
    curvature=1-slope/r-slope*slope;
  } else {
    double second=0;
    for (int i=1;i<=16;++i) {
      term*=(2*i-1)*(2*i-1)/(8.*i*r);
      sum+=term;
      derivative-=i*term;
      second+=i*(i+1)*term;
      if (term<1e-18*sum) break;
    }
    value=r-.5*(log(6.2831853071795864769)+log(r))+log(sum);
    slope=1+(derivative/sum-.5)/r;
    curvature=(.5+second/sum-(derivative/sum)*(derivative/sum))/r2;
  }
  const double a=slope/r, b=(curvature-a)/r2;
  return {value,a*x,a*y,a+b*x*x,b*x*y,a+b*y*y};
}

// Exponent a.n + n.S.n / 2 for the unit vector n of the orbital phase.
struct PhaseForm {
  double a0, a1, s00, s01, s11;

  LOCAL double value(double c, double s) const {
    return a0*c+a1*s+.5*(s00*c*c+s11*s*s)+s01*c*s;
  }

  // The relative error of the trapezoidal rule is 2 exp(-2 (pi / h)^2) for
  // a spacing of h widths of the narrowest peak. Keep h below 0.89, for an
  // error of 3e-11. The largest count holds this up to a matched filter
  // of about 3e5, and 1e-3 up to about 1e6. The sampling kernels need less
  // and pass a scale of 20, for an error of 1e-4.
  LOCAL int points(double scale=50) const {
    const double bound=sqrt(a0*a0+a1*a1)+sqrt((s00-s11)*(s00-s11)+4*s01*s01);
    int count=32;
    while (count<4096 && count*double(count)<scale*bound) count*=2;
    return count;
  }

  // Whether the exponent has one narrow peak close to the angle of (a0, a1).
  // Then a few points around it can replace the circle.
  LOCAL bool single() const {
    const double size=sqrt(a0*a0+a1*a1);
    return size>50 && 16*((s00-s11)*(s00-s11)+4*s01*s01)<size*size;
  }

  // Move from the best point of the rule to the maximum.
  LOCAL void peak(double angle, double& c, double& s) const {
    for (int i=0;i<7;++i) {
      c=cos(angle); s=sin(angle);
      const double slope=-a0*s+a1*c+(s11-s00)*c*s+s01*(c*c-s*s);
      const double bend=-a0*c-a1*s+(s11-s00)*(c*c-s*s)-4*s01*c*s;
      if (!(bend<0)) return;
      if (i<6) angle-=fmax(-.2,fmin(.2,slope/bend));
    }
  }
};

constexpr double kPhaseTurn=6.2831853071795864769;

// Log of the mean of exp(form) over the circle, and the best unit vector.
// Lanes of a group share the points and all return the same result.
template<int Width=1>
LOCAL double phase_integral(const PhaseForm& f, double& c, double& s, int lane=0,
                            unsigned mask=0xffffffffu) {
  const int count=f.points();
  double top=-INFINITY, best=0;
  for (int i=lane;i<count;i+=Width) {
    const double angle=kPhaseTurn*i/count, value=f.value(cos(angle),sin(angle));
    if (value>top) { top=value; best=angle; }
  }
#ifdef __CUDACC__
  for (int delta=Width/2;delta;delta/=2) {
    const double other=__shfl_xor_sync(mask,top,delta,Width), at=__shfl_xor_sync(mask,best,delta,Width);
    if (other>top || (other==top && at<best)) { top=other; best=at; }
  }
#endif
  double sum=0;
  for (int i=lane;i<count;i+=Width) {
    const double angle=kPhaseTurn*i/count;
    sum+=exp(f.value(cos(angle),sin(angle))-top);
  }
#ifdef __CUDACC__
  for (int delta=Width/2;delta;delta/=2) sum+=__shfl_xor_sync(mask,sum,delta,Width);
#endif
  f.peak(best,c,s);
  return top+log(sum/count);
}

// Change of the log likelihood from the linear to the full calibration
// factor, given the filter at the best errors and how both sums change.
LOCAL double factor_change(const double* moved, double re, double im, double power) {
  return phase_stats(moved[0]+re,moved[1]+im).value-phase_stats(moved[0],moved[1]).value-.5*power;
}

struct Calibration {
  const double *total, *tables;
  double *out, *work;
  int64_t detectors, nodes;
  // Per component and local spline row: upper prior diagonals (4),
  // whitened node map (5) and log absolute determinant (row zero).
  const double* local=nullptr;
};

struct PhaseReduction {
  double logdet=0, s00=0, s01=0, s11=0, w0=0, w1=0, square=0;
  LOCAL void add(const double* line, int64_t n, int64_t i) {
    const double* rhs=line+n;
    logdet+=log(line[i]);
    s00+=rhs[1]*rhs[1]; s01+=rhs[1]*rhs[2]; s11+=rhs[2]*rhs[2];
    w0+=rhs[0]*rhs[1]; w1+=rhs[0]*rhs[2]; square+=rhs[0]*rhs[0];
  }
};

// A detector has independent amplitude and phase factors. Each owns n
// rows of the existing scratch allocation, including its three RHS vectors.
LOCAL bool factor_component(const double* table, double* a, int64_t n,
                            bool phase, PhaseReduction& sums, const double* prior) {
  const int64_t stride=n+3;
  for (int64_t i=0;i<n;++i) {
    const double* d=table+i*(n+5);
    const double sigma=d[3+phase];
    double* line=a+i*stride;
    const int64_t start=prior && i>3 ? i-3 : 0;
    for (int64_t j=start;j<=i;++j) {
      double value=prior ? prior[10*j+i-j]+d[5+j]
                         : (i==j)+sigma*d[5+j]*table[j*(n+5)+3+phase];
      for (int64_t k=start;k<j;++k) value-=line[k]*a[j*stride+k];
      if (i==j) {
        if (!(value>0)) return false;
        line[i]=sqrt(value);
      } else line[j]=value/a[j*stride+j];
    }
    double* rhs=line+n;
    rhs[1]=sigma*(phase ? -d[1] : d[0]);
    rhs[2]=sigma*(phase ? d[0] : d[1]);
    rhs[0]=phase ? 0 : -sigma*d[2];
    for (int k=0;k<3;++k) {
      for (int64_t j=start;j<i;++j) rhs[k]-=line[j]*a[j*stride+n+k];
      rhs[k]/=line[i];
    }
#ifndef JIM_GROUPED_WALKS
    sums.add(line,n,i);
#endif
  }
  return true;
}

// Inputs per node: real/imaginary match, linear power, amplitude and phase
// sigmas, then its Gram row. Blocks are padded with zero-sigma nodes.
// Grouped callers supply a whole warp or an aligned eight-lane tile.
// Integrate over the errors for each orbital phase, then over the phase.
// Only the leader publishes the result, for a factor linear in the errors.
// The first right-hand side of the workspace returns the best errors.
template<int Width=32>
LOCAL void calibrate(Calibration t, int64_t row) {
#ifdef JIM_GROUPED_WALKS
  static_assert(Width==32 || Width==8);
  const int lane=threadIdx.x%Width, width=Width;
  // All lanes of a tile follow the same returns, even if a different
  // tile in the warp has no valid candidate or a failing factorization.
  const unsigned mask=(0xffffffffu >> (32-Width)) << (threadIdx.x%32-lane);
#else
  const int lane=0, width=1;
#endif
  const int64_t n=t.nodes, blocks=2*t.detectors, stride=n+3;
  const double* z=t.total+3*row;
  const auto p=phase_stats(z[0],z[1]);
  const double base=p.value-z[2]/2;
  double* out=t.out+5*row;
  if (!lane) {
    out[0]=out[2]=out[3]=NAN;
    out[1]=base;
    out[4]=0;
  }
  if (!density_finite(base)) return;
  const double* data=t.tables+row*t.detectors*n*(n+5);
  double* work=t.work+row*blocks*n*stride;
  PhaseReduction sums;
  bool valid=true;
  for (int64_t block=lane;block<blocks;block+=width) {
    if (!factor_component(data+(block/2)*n*(n+5),work+block*n*stride,n,block%2,sums,
                          t.local ? t.local+10*block*n : nullptr)) {
      valid=false;
      break;
    }
  }
#ifdef JIM_GROUPED_WALKS
  if (!__all_sync(mask,valid)) return;
  __syncwarp(mask);
  // Keep the original accumulation order across components. The rank-two
  // phase correction couples all components before back substitution.
  for (int64_t i=0;i<blocks*n;++i) sums.add(work+i*stride,n,i%n);
#else
  if (!valid) return;
#endif
  if (t.local) {
    // Undo the determinant of the map from spline to whitened node space.
    for (int64_t block=0;block<blocks;++block) sums.logdet-=t.local[10*block*n+9];
  }
  const PhaseForm form{z[0]+sums.w0,z[1]+sums.w1,sums.s00,sums.s01,sums.s11};
  double c,s;
#ifdef JIM_GROUPED_WALKS
  const double integral=phase_integral<Width>(form,c,s,lane,mask);
#else
  const double integral=phase_integral(form,c,s);
#endif
  double peak=0;
  for (int64_t block=lane;block<blocks;block+=width) {
    double* l=work+block*n*stride;
    for (int64_t i=n-1;i>=0;--i) {
      double* line=l+i*stride;
      double* rhs=line+n;
      double v=rhs[0]+rhs[1]*c+rhs[2]*s;
      for (int64_t j=i+1;j<n && (!t.local || j<=i+3);++j) v-=l[j*stride+i]*l[j*stride+n];
      rhs[0]=v/line[i];
      if (!density_finite(rhs[0])) peak=INFINITY;
      if (!t.local) peak=fmax(peak,fabs(rhs[0]));
    }
    if (t.local) {
      // Report the shift at the physical nodes, never spline coefficients.
      for (int64_t i=0;i<n;++i) {
        const double* map=t.local+10*(block*n+i)+4;
        double shift=0;
        for (int64_t j=i>2 ? i-2 : 0;j<n && j<=i+2;++j)
          shift+=map[j-i+2]*l[j*stride+n];
        peak=density_finite(shift) ? fmax(peak,fabs(shift)) : INFINITY;
      }
    }
  }
#ifdef JIM_GROUPED_WALKS
  for (int delta=Width/2;delta;delta/=2)
    peak=fmax(peak,__shfl_down_sync(mask,peak,delta,Width));
  if (lane) return;
#endif
  if (!density_finite(peak)) return;
  const double value=integral+.5*(sums.square-z[2])-sums.logdet;
  if (!density_finite(value)) return;
  out[0]=value; out[2]=value-base; out[3]=peak; out[4]=1;
}

#ifdef __CUDACC__
__global__ void calibration_kernel(Calibration t, int64_t rows) {
  const int64_t tid=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
#ifdef JIM_GROUPED_WALKS
  const int64_t i=tid/32;
#else
  const int64_t i=tid;
#endif
  if (i<rows) calibrate(t,i);
}
#endif

ffi::Error calibration_call(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Rows total, Rows tables, ffi::Result<Rows> out, ffi::Result<Rows> work) {
  const auto z=total.dimensions(), t=tables.dimensions(), o=out->dimensions(), w=work->dimensions();
  const auto r=z.size();
  if ((r!=1 && r!=2) || t.size()!=r+2 || o.size()!=r || w.size()!=r+1)
    return ffi::Error::InvalidArgument("Invalid calibration ranks");
  const int64_t rows=r==1 ? 1 : z[0], detectors=t[r-1], nodes=t[r];
  if (rows<1 || rows>2147483647 || detectors<1 || detectors>3 || nodes<1 || nodes>4096 ||
      z[r-1]!=3 || t[r+1]!=nodes+5 || o[r-1]!=5 || w[r-1]!=2*detectors*nodes ||
      w[r]!=nodes+3 || (r==2 && (t[0]!=rows || o[0]!=rows || w[0]!=rows)))
    return ffi::Error::InvalidArgument("Inconsistent calibration shapes");
  Calibration args{total.typed_data(),tables.typed_data(),out->typed_data(),work->typed_data(),detectors,nodes};
#ifdef __CUDACC__
#ifdef JIM_GROUPED_WALKS
  calibration_kernel<<<(rows+3)/4,128,0,stream>>>(args,rows);
#else
  calibration_kernel<<<(rows+127)/128,128,0,stream>>>(args,rows);
#endif
  const auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
  for (int64_t i=0;i<rows;++i) calibrate(args,i);
#endif
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_calibration, calibration_call,
    BINDING.Arg<Rows>().Arg<Rows>().Ret<Rows>().Ret<Rows>());

namespace {
LOCAL void chart_row(const double* c,const double* cfg,int64_t sites,double* x,
                     bool defer_time=false) {
  const double span=chart_intrinsic(c,cfg,x);
  chart_response(c,cfg,sites,x,span,defer_time);
}

#ifdef __CUDACC__
__global__ void chart_kernel(const double* c,const double* cfg,int64_t sites,double* x,int64_t rows) {
  const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (i<rows) chart_row(c+i*11,cfg,sites,x+i*(11+3*sites));
}
#endif

ffi::Error chart_call(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Rows c,Rows config,ffi::Result<Rows> out) {
  const auto s=c.dimensions(), cfg=config.dimensions(), o=out->dimensions();
  const auto r=s.size();
  if ((r!=1 && r!=2) || cfg.size()!=r || o.size()!=r)
    return ffi::Error::InvalidArgument("Invalid coordinate ranks");
  const int64_t rows=r==1 ? 1 : s[0], length=cfg[r-1];
  if (rows<1 || rows>2147483647 || s[r-1]!=11 ||
      (r==2 && (cfg[0]!=1 || o[0]!=rows)) || length<57 || length>83 || (length-44)%13 || o[r-1]!=11+3*((length-44)/13))
    return ffi::Error::InvalidArgument("Invalid coordinate inputs");
  const int64_t sites=(length-44)/13;
#ifdef __CUDACC__
  chart_kernel<<<(rows+127)/128,128,0,stream>>>(c.typed_data(),config.typed_data(),sites,out->typed_data(),rows);
  const auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
  for (int64_t i=0;i<rows;++i)
    chart_row(c.typed_data()+i*11,config.typed_data(),sites,out->typed_data()+i*(11+3*sites));
#endif
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_chart, chart_call,
    BINDING.Arg<Rows>().Arg<Rows>().Ret<Rows>());
