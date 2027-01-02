// The sampling chart: physical point, detector response and log prior of a proposal.
// Each function works in the precision of its coordinates. The configuration is always double.
#pragma once
namespace {
template<typename Real> LOCAL bool density_finite(Real x) {
#ifdef __CUDACC__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

// The proposal uses the trigger angle. The projected waveform uses the
// physical arrival epoch and returns a complex beam and delay for each site.
template<typename Real>
LOCAL Real network_response(const Real* x, const double* cfg, int64_t sites,
                            Real ra, Real dec, Real gmst, Real* out) {
  constexpr Real pi=Real(3.14159265358979323846);
  const Real phi=ra-fmod(gmst,2*pi), theta=pi/2-dec;
  const Real u[]={cos(phi)*cos(theta),cos(theta)*sin(phi),-sin(theta)};
  const Real v[]={-sin(phi),cos(phi),0};
  Real m[3], n[3];
  for (int i=0;i<3;++i) {
    m[i]=-u[i]*sin(x[6])-v[i]*cos(x[6]);
    n[i]=-u[i]*cos(x[6])+v[i]*sin(x[6]);
  }
  const Real ci=cos(x[5]);
  Real response=0;
  for (int64_t site=0;site<sites;++site) {
    const double* det=cfg+44+site*13;
    Real plus=0,cross=0;
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
      const Real a=Real(det[1+i*3+j]);
      plus+=a*(m[i]*m[j]-n[i]*n[j]);
      cross+=a*(m[i]*n[j]+n[i]*m[j]);
    }
    plus*=(1+ci*ci)/2; cross*=ci;
    if (out) {
      out[3*site]=plus;
      out[3*site+1]=-cross;
      const Real travel=Real(det[10])*sin(theta)*cos(phi)+Real(det[11])*sin(theta)*sin(phi)+Real(det[12])*cos(theta);
      out[3*site+2]=Real(cfg[42])+x[7]-travel;
    }
    response+=Real(det[0])*(plus*plus+cross*cross);
  }
  return response;
}

// Configuration layout is shared with aligned/native.py::_configuration.
template<typename Real>
LOCAL Real chart_intrinsic(const Real* c,const double* cfg,Real* x) {
  const Real cap=Real(cfg[5]);
  x[0]=c[0];
  const Real q=exp(c[1]), total=c[2]*(1+q);
  const Real low=fmax(-cap,(total-cap)/q), span=fmin(cap,(total+cap)/q)-low;
  x[1]=q;
  x[3]=low+span*c[3];
  x[2]=total-q*x[3];
  return span;
}

// The trigger angle in the configuration counts all turns since J2000.
// Reduce it modulo 2 pi before passing it in single precision.
// Also used by the independent detector warp of the fast scorer.
template<typename Real>
LOCAL Real chart_sky_time(const Real* c,const double* cfg,Real* x,Real gmst) {
  constexpr Real pi=Real(3.14159265358979323846);
  const bool rotated=cfg[26]!=0;
  for (int i=5;i<10;++i) x[i]=c[i];
  Real extra=0;
  if (rotated) {
    const Real s=sin(c[8]), u=s*cos(c[9]), v=s*sin(c[9]), w=cos(c[8]);
    Real n[3];
    for (int i=0;i<3;++i) {
      const double* r=cfg+27+3*i;
      n[i]=Real(r[0])*u+Real(r[1])*v+Real(r[2])*w;
      x[7]+=Real(cfg[36+i])*n[i];
    }
    const Real r=hypot(n[0],n[1]);
    x[8]=fmod(atan2(n[1],n[0])+gmst,2*pi);
    if (x[8]<0) x[8]+=2*pi;
    x[9]=atan2(n[2],r);
    extra=c[8]>0 && c[8]<pi && c[9]>=0 && c[9]<2*pi && r>0 ?
          log(s)-log(r) : -Real(INFINITY);
  }
  const Real delay=Real(cfg[39])*(pow(c[0],Real(-5./3.))-Real(cfg[40]));
  x[7]+=fmin(Real(cfg[41]),fmax(-Real(cfg[41]),delay))+c[10];
  return extra;
}

template<typename Real>
LOCAL void chart_response(const Real* c,const double* cfg,int64_t sites,Real* x,
                          Real span,Real gmst,bool defer_time,bool project=true) {
  constexpr bool narrow=sizeof(Real)<sizeof(double);
  constexpr Real tiny=narrow ? Real(1e-30) : Real(1e-300);
  const Real cap=Real(cfg[5]), q=x[1];
  const bool tidal=cfg[22]!=0;
  const Real extra=chart_sky_time(c,cfg,x,gmst);
  const Real ra=tidal ? Real(cfg[23]) : x[8], dec=tidal ? Real(cfg[24]) : x[9];
  const Real response=network_response(x,cfg,sites,ra,dec,gmst,static_cast<Real*>(nullptr));
  const Real scale=fmax(pow(x[0],Real(5./6.))*sqrt(response),Real(cfg[21]));
  x[4]=c[4]*scale;
  if (project) network_response(x,cfg,sites,ra,dec,gmst+Real(cfg[43])*x[7],x+11);
  const Real logdet=c[1]+log((1+q)*span)+log(scale)+extra;
  x[10]=-Real(INFINITY);
  if (!(c[1]<0 && c[3]>0 && c[3]<1 && c[4]>0 && density_finite(logdet))) return;
  for (int i=0;i<10;++i) {
    // The full phase fit can move only physical time back into support.
    if (defer_time && i==7) continue;
    Real low=Real(cfg[2*i]), high=Real(cfg[2*i+1]);
    if constexpr (narrow) {
      // Rounding must not accept a point that the double chart rejects.
      const Real margin=Real(1e-5)*(high-low);
      low+=margin;
      high-=margin;
    }
    if (!(x[i]>low && x[i]<high)) return;
  }
  Real prior=log(x[0])+Real(.4)*log1p(q)-Real(1.2)*log(q)+2*log(x[4])+log(sin(x[5]))-Real(cfg[20]);
  for (int i=2;i<=3;++i) prior+=log(log(cap/fmax(fabs(x[i]),tiny))/(2*cap));
  if (!tidal) prior+=log(cos(x[9]));
  x[10]=prior+logdet;
}

// The double chart reads the trigger angle from the configuration.
LOCAL double chart_sky_time(const double* c,const double* cfg,double* x) {
  return chart_sky_time(c,cfg,x,cfg[25]);
}

LOCAL void chart_response(const double* c,const double* cfg,int64_t sites,double* x,
                          double span,bool defer_time,bool project=true) {
  chart_response(c,cfg,sites,x,span,cfg[25],defer_time,project);
}
}  // namespace
