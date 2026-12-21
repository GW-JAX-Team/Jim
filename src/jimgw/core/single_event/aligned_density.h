// Included by fused.cc for both CPU and CUDA. All workspaces belong to XLA.
#pragma once
namespace {
LOCAL bool density_finite(double x) {
#ifdef __CUDACC__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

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

struct Calibration {
  const double *total, *tables;
  double *out, *work;
  int64_t detectors, nodes;
  // Per component and local spline row: upper prior diagonals (4),
  // whitened node map (5) and log absolute determinant (row zero).
  const double* local=nullptr;
};

struct PhaseReduction {
  double logdet=0, s00=0, s01=0, s11=0, w0=0, w1=0;
  LOCAL void add(const double* line, int64_t n, int64_t i) {
    const double* rhs=line+n;
    logdet+=log(line[i]);
    s00+=rhs[1]*rhs[1]; s01+=rhs[1]*rhs[2]; s11+=rhs[2]*rhs[2];
    w0+=rhs[0]*rhs[1]; w1+=rhs[0]*rhs[2];
  }
};

// A detector has independent amplitude and phase factors. Each owns n
// rows of the existing scratch allocation, including its three RHS vectors.
LOCAL bool factor_component(const double* table, double* a, int64_t n,
                            bool phase, const PhaseStats& p, PhaseReduction& sums, const double* prior) {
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
    rhs[1]=sigma*(phase ? d[1] : d[0]);
    rhs[2]=sigma*(phase ? -d[0] : d[1]);
    rhs[0]=rhs[1]*p.x+rhs[2]*p.y-(phase ? 0 : sigma*d[2]);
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

LOCAL bool phase_update(const PhaseStats& p,double s00,double s01,double s11,
                        double w0,double w1,double& det,double& dx,double& dy) {
  // Apply the rank-two correction and determinant lemma. The eigenvalues
  // of H S are real since S is positive semidefinite.
  const double a=1-p.xx*s00-p.xy*s01, b=-p.xx*s01-p.xy*s11;
  const double c=-p.xy*s00-p.yy*s01, d=1-p.xy*s01-p.yy*s11;
  det=a*d-b*c;
  if (!(a+d>0 && det>0)) return false;
  const double x=p.xx*w0+p.xy*w1, y=p.xy*w0+p.yy*w1;
  dx=(d*x-b*y)/det; dy=(a*y-c*x)/det;
  return true;
}

// Inputs per node: real/imaginary match, linear power, amplitude and phase
// sigmas, then its Gram row. Blocks are padded with zero-sigma nodes.
// Grouped callers supply a whole warp or an aligned eight-lane tile.
// Only its leader publishes a result, including on the fallback paths.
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
    if (!factor_component(data+(block/2)*n*(n+5),work+block*n*stride,n,block%2,p,sums,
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
  const auto& [logdet,s00,s01,s11,w0,w1]=sums;
  double det,dx,dy;
  if (!phase_update(p,s00,s01,s11,w0,w1,det,dx,dy)) return;
  double quadratic=0, peak=0;
#ifdef JIM_GROUPED_WALKS
  // Read every original RHS before any lane reuses it for the solution.
  if (!lane) {
    for (int64_t block=0;block<blocks;++block) {
      for (int64_t i=n-1;i>=0;--i) {
        const double* rhs=work+(block*n+i)*stride+n;
        const double v=rhs[0]+rhs[1]*dx+rhs[2]*dy;
        quadratic+=rhs[0]*v;
      }
    }
  }
  __syncwarp(mask);
#endif
  for (int64_t block=lane;block<blocks;block+=width) {
    double* l=work+block*n*stride;
    for (int64_t i=n-1;i>=0;--i) {
      double* line=l+i*stride;
      double* rhs=line+n;
      double v=rhs[0]+rhs[1]*dx+rhs[2]*dy;
#ifndef JIM_GROUPED_WALKS
      quadratic+=rhs[0]*v;
#endif
      for (int64_t j=i+1;j<n && (!t.local || j<=i+3);++j) v-=l[j*stride+i]*l[j*stride+n];
      rhs[0]=v/line[i];
      if (!density_finite(rhs[0])) peak=INFINITY;
      if (!t.local) peak=fmax(peak,fabs(rhs[0]));
    }
    if (t.local) {
      // The three-sigma test is on physical nodes, never spline coefficients.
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
  const double correction=.5*quadratic-logdet-.5*log(det);
  if (!density_finite(correction) || !density_finite(base+correction)) return;
  out[0]=peak<3 ? base+correction : base;
  out[2]=correction; out[3]=peak; out[4]=peak<3;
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
// The proposal uses the trigger angle. The projected waveform uses the
// physical arrival epoch and returns a complex beam and delay for each site.
LOCAL double network_response(const double* x, const double* cfg, int64_t sites,
                              double ra, double dec, double gmst, double* out) {
  constexpr double pi=3.14159265358979323846;
  const double phi=ra-fmod(gmst,2*pi), theta=pi/2-dec;
  const double u[]={cos(phi)*cos(theta),cos(theta)*sin(phi),-sin(theta)};
  const double v[]={-sin(phi),cos(phi),0};
  double m[3], n[3];
  for (int i=0;i<3;++i) {
    m[i]=-u[i]*sin(x[6])-v[i]*cos(x[6]);
    n[i]=-u[i]*cos(x[6])+v[i]*sin(x[6]);
  }
  const double ci=cos(x[5]);
  double response=0;
  for (int64_t site=0;site<sites;++site) {
    const double* det=cfg+44+site*13;
    double plus=0,cross=0;
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
      const double a=det[1+i*3+j];
      plus+=a*(m[i]*m[j]-n[i]*n[j]);
      cross+=a*(m[i]*n[j]+n[i]*m[j]);
    }
    plus*=(1+ci*ci)/2; cross*=ci;
    if (out) {
      out[3*site]=plus;
      out[3*site+1]=-cross;
      const double travel=det[10]*sin(theta)*cos(phi)+det[11]*sin(theta)*sin(phi)+det[12]*cos(theta);
      out[3*site+2]=cfg[42]+x[7]-travel;
    }
    response+=det[0]*(plus*plus+cross*cross);
  }
  return response;
}

// Configuration layout is shared with aligned/native.py::_configuration.
LOCAL double chart_intrinsic(const double* c,const double* cfg,double* x) {
  const double cap=cfg[5];
  x[0]=c[0];
  const double q=exp(c[1]), total=c[2]*(1+q);
  const double low=fmax(-cap,(total-cap)/q), span=fmin(cap,(total+cap)/q)-low;
  x[1]=q;
  x[3]=low+span*c[3];
  x[2]=total-q*x[3];
  return span;
}

// Also used by the independent detector warp of the fast scorer.
LOCAL double chart_sky_time(const double* c,const double* cfg,double* x) {
  constexpr double pi=3.14159265358979323846;
  const double gmst=cfg[25];
  const bool rotated=cfg[26]!=0;
  for (int i=5;i<10;++i) x[i]=c[i];
  double extra=0;
  if (rotated) {
    const double s=sin(c[8]), u=s*cos(c[9]), v=s*sin(c[9]), w=cos(c[8]);
    double n[3];
    for (int i=0;i<3;++i) {
      const double* r=cfg+27+3*i;
      n[i]=r[0]*u+r[1]*v+r[2]*w;
      x[7]+=cfg[36+i]*n[i];
    }
    const double r=hypot(n[0],n[1]);
    x[8]=fmod(atan2(n[1],n[0])+gmst,2*pi);
    if (x[8]<0) x[8]+=2*pi;
    x[9]=atan2(n[2],r);
    extra=c[8]>0 && c[8]<pi && c[9]>=0 && c[9]<2*pi && r>0 ?
          log(s)-log(r) : -INFINITY;
  }
  const double delay=cfg[39]*(pow(c[0],-5./3.)-cfg[40]);
  x[7]+=fmin(cfg[41],fmax(-cfg[41],delay))+c[10];
  return extra;
}

LOCAL void chart_response(const double* c,const double* cfg,int64_t sites,double* x,
                          double span,bool defer_time,bool project=true) {
  const double cap=cfg[5], gmst=cfg[25], q=x[1];
  const bool tidal=cfg[22]!=0;
  const double extra=chart_sky_time(c,cfg,x);
  const double ra=tidal ? cfg[23] : x[8], dec=tidal ? cfg[24] : x[9];
  const double response=network_response(x,cfg,sites,ra,dec,gmst,nullptr);
  const double scale=fmax(pow(x[0],5./6.)*sqrt(response),cfg[21]);
  x[4]=c[4]*scale;
  if (project) network_response(x,cfg,sites,ra,dec,gmst+cfg[43]*x[7],x+11);
  const double logdet=c[1]+log((1+q)*span)+log(scale)+extra;
  x[10]=-INFINITY;
  if (!(c[1]<0 && c[3]>0 && c[3]<1 && c[4]>0 && density_finite(logdet))) return;
  for (int i=0;i<10;++i) {
    // The full phase fit can move only physical time back into support.
    if (defer_time && i==7) continue;
    if (!(x[i]>cfg[2*i] && x[i]<cfg[2*i+1])) return;
  }
  double prior=log(x[0])+.4*log1p(q)-1.2*log(q)+2*log(x[4])+log(sin(x[5]))-cfg[20];
  for (int i=2;i<=3;++i) prior+=log(log(cap/fmax(fabs(x[i]),1e-300))/(2*cap));
  if (!tidal) prior+=log(cos(x[9]));
  x[10]=prior+logdet;
}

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
