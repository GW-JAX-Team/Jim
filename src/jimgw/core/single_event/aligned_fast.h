// Includes code adapted from gw-speed-limit (arXiv:2612.28780). See NOTICE.md.
// Fast single-precision CUDA aligned walk kernel and shared chart/calibration helpers.
// Included inside aligned_walk.h when JIM_FAST_WALKS is defined.
// Reimplemented from specifications for Jim/ripple:
//   - fp64 support and prior, fp32 waveform, response and banded solve
//   - 4-warp concurrent scalar stage (phase, amplitude, chart+prior, detector responses)
//   - Out-of-cube fast-forwarding and optional two-move lookahead
//   - Compact 40-byte queued jumps (delta folded at draw time)
//   - Single trig per detector edge, coalesced float4 loads, 64 B/bin window path for BNS,
//     register-resident EPL=2 path for BBH (enabling 2 blocks/SM on Pascal P100)
#pragma once

#include "aligned_fast_wave.h"

constexpr int kFastNodes = 10;
constexpr int kFastBand = 4;
constexpr int kFastQueue = 16;
constexpr int kFastWindow = 6;
constexpr float kFastPi = 3.14159265358979323846f;
constexpr float kFastTwoPi = 6.28318530717958647692f;

// -----------------------------------------------------------------------------
// Compact float32 detector geometry (converted once from config/box).
// -----------------------------------------------------------------------------

struct FastDetectorF32 {
  float tensor[9];
  float vertex_c[3];  // vertex / c [s]
};

struct FastConfigF32 {
  int tidal;
  float fixed_ra, fixed_dec;
  float gmst;
  float omega_earth;
  float box_log_vol;
  float f_ref, df;
  int sites;
  float t_fid[kFastMaxSites];
  float f_max;
  int n_edges, epl, places;
  int use_window, shared_basis;
  FastDetectorF32 det[kFastMaxSites];
};

// The paired specialization indexes two edges per lane, with no window.
// Bound both direct and staged calls before computing queue and round limits.
inline bool fast_pair_supported(const FastConfigF32& cfg, int64_t steps) {
  return cfg.sites == 2 && !cfg.tidal && !cfg.use_window && cfg.places == 64 &&
         cfg.epl == 2 && cfg.n_edges > 32 && cfg.n_edges <= 64 &&
         steps > 0 && steps <= 16777216;
}

struct FastPointF32 {
  float p[10];
  float log_prior;
  int inside;
};

struct FastResponseF32 {
  float f_plus, f_cross, delay;
};

struct FastBlockSums {
  float uvv, uvw, uwv, uww, uvg, uwg, gg, log_diag;
  bool positive;
};

// -----------------------------------------------------------------------------
// Float32 chart, detector response, Bessel functions and banded calibration.
// -----------------------------------------------------------------------------

#ifdef __CUDACC__
#define FAST_INLINE __host__ __device__ __forceinline__
#else
#define FAST_INLINE inline __attribute__((always_inline))
#endif

FAST_INLINE bool fast_finite(float x) {
#ifdef __CUDACC__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

FAST_INLINE float fast_log_i0(float x) {
  if (x > 12.0f) {
    const float r = 1.0f / x;
    const float s =
        1.0f + r * (0.125f + r * (9.0f / 128.0f + r * (225.0f / 3072.0f + r * (11025.0f / 98304.0f))));
    return x - 0.5f * logf(kFastTwoPi * x) + logf(s);
  }
  const float y = 0.25f * x * x;
  float term = 1.0f, s = 1.0f;
  for (int k = 1; k < 40 && term > 1.0e-8f * s; ++k) {
    term *= y / static_cast<float>(k * k);
    s += term;
  }
  return logf(s);
}

FAST_INLINE float fast_i1_over_i0(float x) {
  if (x > 12.0f) {
    const float r = 1.0f / x;
    return 1.0f - r * (0.5f + r * (0.125f + r * (0.125f + r * (25.0f / 128.0f))));
  }
  const float y = 0.25f * x * x;
  float t0 = 1.0f, s0 = 1.0f, t1 = 0.5f * x, s1 = 0.5f * x;
  for (int k = 1; k < 40 && t0 > 1.0e-8f * s0; ++k) {
    t0 *= y / static_cast<float>(k * k);
    s0 += t0;
    t1 *= y / static_cast<float>(k * (k + 1));
    s1 += t1;
  }
  return s1 / s0;
}

// Keep the narrow mass interval, angular cuts, Jacobian and spin prior
// in the same precision as posterior export. Only round after transformation.
// The final CUDA stage with fitted times is the exception and uses float.
template<typename Real>
LOCAL void fast_coordinates(const Walk& w,const float* u,Real* c) {
  for (int i=0;i<10;++i) c[i]=Real(w.box[i])+Real(w.box[10+i])*Real(u[i]);
  c[10]=0;
}

LOCAL void fast_chart_intrinsic(const Walk& w,const float* u,float* p) {
  double c[11], x[4];
  fast_coordinates(w,u,c);
  chart_intrinsic(c,w.config,x);
  for (int i=0;i<4;++i) p[i]=float(x[i]);
  p[8]=float(c[8]);
  p[9]=float(c[9]);
}

FAST_INLINE FastResponseF32 fast_det_response(const FastDetectorF32& det, float ra, float dec,
                                              float psi, float gmst) {
  const float phi = ra - fmodf(gmst, kFastTwoPi);
  const float theta = 0.5f * kFastPi - dec;
  float sp, cp, st, ct, spsi, cpsi;
  ripple_fast::fast_sincosf(phi, sp, cp);
  ripple_fast::fast_sincosf(theta, st, ct);
  ripple_fast::fast_sincosf(psi, spsi, cpsi);
  const float u0 = cp * ct, u1 = ct * sp, u2 = -st;
  const float v0 = -sp, v1 = cp;
  const float m0 = -u0 * spsi - v0 * cpsi, m1 = -u1 * spsi - v1 * cpsi, m2 = -u2 * spsi;
  const float n0 = -u0 * cpsi + v0 * spsi, n1 = -u1 * cpsi + v1 * spsi, n2 = -u2 * cpsi;
  const float* D = det.tensor;
  const float mm00 = m0 * m0 - n0 * n0, mm01 = m0 * m1 - n0 * n1, mm02 = m0 * m2 - n0 * n2;
  const float mm11 = m1 * m1 - n1 * n1, mm12 = m1 * m2 - n1 * n2, mm22 = m2 * m2 - n2 * n2;
  const float plus = D[0] * mm00 + D[4] * mm11 + D[8] * mm22 +
                     2.0f * (D[1] * mm01 + D[2] * mm02 + D[5] * mm12);
  const float mn00 = 2.0f * m0 * n0, mn01 = m0 * n1 + n0 * m1, mn02 = m0 * n2 + n0 * m2;
  const float mn11 = 2.0f * m1 * n1, mn12 = m1 * n2 + n1 * m2, mn22 = 2.0f * m2 * n2;
  const float cross = D[0] * mn00 + D[4] * mn11 + D[8] * mn22 +
                      2.0f * (D[1] * mn01 + D[2] * mn02 + D[5] * mn12);
  const float travel = det.vertex_c[0] * st * cp + det.vertex_c[1] * st * sp + det.vertex_c[2] * ct;
  return {plus, cross, -travel};
}

// The full shift belongs to the physical chart. Compute it before rounding
// the intrinsic parameters for the fast likelihood. As in the general walk,
// defer only the time cut and fit the phase in increasing frequency order.
// Only a complete warp may call the parallel specialization. All lanes
// see the same point and take the same early support exit, if any.
template<bool Parallel=false>
LOCAL FastPointF32 fast_phase_point(const Walk& w,const float* u,bool& bad,
                                     double* deltas=nullptr) {
  double c[11], x[11];
  fast_coordinates(w,u,c);
  const double span=chart_intrinsic(c,w.config,x);
  chart_response(c,w.config,w.sites,x,span,true,false);
  if (x[10]==-INFINITY) return {};

  const double *edges=w.box+27, *anchor=edges+w.fit, *weights=anchor+w.fit;
  const double *rd=weights+w.fit, *damp=rd+ripple_native::qnm_size;
  const double q=x[1];
  // Unit distance, zero coalescence time and phase, sparse-grid spacing.
  const double p[9]={x[0],q/((1+q)*(1+q)),x[2],x[3],1.,0.,0.,w.box[22],w.box[25]};
  double coeff[64];
  ripple_native::prepare(p,9,rd,damp,coeff,0);
#ifdef JIM_FACTORED_FIT
  const auto mass=ripple_native::mass_powers(coeff,false);
  const double* powers=damp+ripple_native::qnm_size;
#endif
  // One expression for the serial loop and the warp's strided edge loop.
  const auto phase_at=[&](int64_t i) {
    double unused,value;
#ifdef JIM_FACTORED_FIT
    ripple_native::point<true,true>(coeff,false,edges[i],unused,value,
                                   &mass,powers+i,int(w.fit));
#else
    ripple_native::point(coeff,false,edges[i],unused,value);
#endif
    return value;
  };
#ifdef __CUDACC__
  if constexpr (Parallel) {
    const int lane = threadIdx.x % 32;
    for (int i=lane; i<w.fit; i+=32) {
      deltas[i]=phase_at(i)-anchor[i];
    }
    __syncwarp();
    if (lane != 0) return {};
  }
#endif
  // Accumulation order affects clipping and the physical time prior.
  double slope=0, previous=0;
  for (int64_t i=0;i<w.fit;++i) {
    double delta;
    if constexpr (Parallel) {
      delta=deltas[i];
    } else {
      delta=phase_at(i)-anchor[i];
    }
    if (i) slope+=weights[i-1]*((previous+delta)*.5);
    previous=delta;
  }
  if (!density_finite(slope)) {
    chart_response(c,w.config,w.sites,x,span,false,false);
    if (x[10]!=-INFINITY) bad=true;
    return {};
  }
  c[10]=fmax(-w.box[24],fmin(w.box[24],slope));
  chart_response(c,w.config,w.sites,x,span,false,false);
  FastPointF32 out{};
  out.inside=density_finite(x[10]);
  out.log_prior=float(x[10]);
  for (int i=0;i<10;++i) out.p[i]=float(x[i]);
  return out;
}

LOCAL FastPointF32 fast_chart_point(const Walk& w,const float* u) {
  double c[11], x[11];
  fast_coordinates(w,u,c);
  const double span=chart_intrinsic(c,w.config,x);
  chart_response(c,w.config,w.sites,x,span,false,false);
  FastPointF32 out{};
  out.inside=density_finite(x[10]);
  out.log_prior=float(x[10]);
  for (int i=0;i<10;++i) out.p[i]=float(x[i]);
  return out;
}

#ifdef __CUDACC__

// The single-pass fit reads one weight per likelihood edge. Edge 0 is off,
// 1 runs the fit and 2 also records every scored trial.
struct EdgeTrial {
  double shift, time;
  float proposal[10], score;
  int move, support, evaluated;
};
static_assert(sizeof(EdgeTrial) == 72);
struct EdgeWalk : Walk {
  const float* weights;       // one per place, zero on padding
  const double* parent_time;  // physical times of the sorted population
  double* times;              // physical time of each returned point
  EdgeTrial* trial;           // (round, walker), only read in mode 2
  float clip;
};
template <int Edge> struct WalkPacket { using type = EdgeWalk; };
template <> struct WalkPacket<0> { using type = Walk; };

// Shared state of the fit, placed after the ordinary group and its scratch.
template <int Slots>
struct EdgeGroup {
  double x[Slots][11];
  double time[Slots], saved[Slots];
};

// -----------------------------------------------------------------------------
// Register-resident banded Cholesky solve in float32 (10 B-spline nodes, band 4).
// -----------------------------------------------------------------------------

FAST_INLINE FastBlockSums fast_band_solve(const float4 (*sums)[2], const float* prior_row, int part,
                                          float r, float u_re, float u_im, float f_re, float f_im,
                                          float f2, float* xg, float* xv, float* xw) {
  float g[kFastNodes], v[kFastNodes], w[kFastNodes];
  float L[kFastNodes][kFastBand], inv[kFastNodes];
#pragma unroll
  for (int k = 0; k < kFastNodes; ++k) {
    const float4 s0 = sums[k][0], s1 = sums[k][1];
    const float z_re = f_re * s0.x - f_im * s0.y;
    const float z_im = f_re * s0.y + f_im * s0.x;
    const float a_re = u_re * z_re + u_im * z_im;
    const float a_im = u_re * z_im - u_im * z_re;
    w[k] = part == 0 ? a_re : a_im;
    v[k] = part == 0 ? a_im : -a_re;
    g[k] = part == 0 ? (r * a_re - f2 * s0.z) : (r * a_im);
    const float* pr = prior_row + 10 * k;
    L[k][0] = f2 * s1.x + pr[0];
    L[k][1] = f2 * s1.y + pr[1];
    L[k][2] = f2 * s1.z + pr[2];
    L[k][3] = f2 * s1.w + pr[3];
  }
  FastBlockSums out = {0, 0, 0, 0, 0, 0, 0, 0, true};
  // The product of all ten factors can overflow for narrow priors, so take two logarithms.
  float prod = 1.0f, log_half = 0.0f;
#pragma unroll
  for (int j = 0; j < kFastNodes; ++j) {
    if (j == kFastNodes / 2) {
      log_half = logf(prod);
      prod = 1.0f;
    }
    float a = L[j][0];
#pragma unroll
    for (int k = (j > 3 ? j - 3 : 0); k < j; ++k) a -= L[k][j - k] * L[k][j - k];
    if (!(a > 0.0f) || !fast_finite(a)) {
      out.positive = false;
      a = 1.0f;
    }
    const float l = sqrtf(a);
    L[j][0] = l;
    inv[j] = 1.0f / l;
    prod *= l;
#pragma unroll
    for (int i = j + 1; i < kFastNodes && i < j + kFastBand; ++i) {
      float b = L[j][i - j];
#pragma unroll
      for (int k = (i > 3 ? i - 3 : 0); k < j; ++k) b -= L[k][i - k] * L[k][j - k];
      L[j][i - j] = b * inv[j];
    }
  }
  out.log_diag = log_half + logf(prod);
#pragma unroll
  for (int i = 0; i < kFastNodes; ++i) {
    float a1 = g[i], a2 = v[i], a3 = w[i];
#pragma unroll
    for (int k = (i > 3 ? i - 3 : 0); k < i; ++k) {
      const float lk = L[k][i - k];
      a1 -= lk * xg[k];
      a2 -= lk * xv[k];
      a3 -= lk * xw[k];
    }
    xg[i] = a1 * inv[i];
    xv[i] = a2 * inv[i];
    xw[i] = a3 * inv[i];
  }
#pragma unroll
  for (int i = kFastNodes - 1; i >= 0; --i) {
    float a1 = xg[i], a2 = xv[i], a3 = xw[i];
#pragma unroll
    for (int k = i + 1; k < kFastNodes && k < i + kFastBand; ++k) {
      const float lk = L[i][k - i];
      a1 -= lk * xg[k];
      a2 -= lk * xv[k];
      a3 -= lk * xw[k];
    }
    xg[i] = a1 * inv[i];
    xv[i] = a2 * inv[i];
    xw[i] = a3 * inv[i];
  }
#pragma unroll
  for (int k = 0; k < kFastNodes; ++k) {
    out.uvv += v[k] * xv[k];
    out.uvw += v[k] * xw[k];
    out.uwv += w[k] * xv[k];
    out.uww += w[k] * xw[k];
    out.uvg += v[k] * xg[k];
    out.uwg += w[k] * xg[k];
    out.gg += g[k] * xg[k];
  }
  return out;
}

FAST_INLINE float fast_band_worst(const float* prior_row, const float* xg, const float* xv,
                                  const float* xw, float y0, float y1) {
  float c[kFastNodes];
#pragma unroll
  for (int j = 0; j < kFastNodes; ++j) c[j] = xg[j] + xv[j] * y0 + xw[j] * y1;
  float worst = 0.0f;
#pragma unroll
  for (int k = 0; k < kFastNodes; ++k) {
    const float* map = prior_row + 10 * k + 4;
    float x = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int j = k - 2 + i;
      if (j >= 0 && j < kFastNodes) x += map[i] * c[j];
    }
    if (!fast_finite(x)) return INFINITY;
    worst = fmaxf(worst, fabsf(x));
  }
  return worst;
}

// -----------------------------------------------------------------------------
// Compact 40-byte jump (scale*diff + noise pre-folded in service warp).
// -----------------------------------------------------------------------------

struct FastJump {
  float delta[10];
};

__device__ __forceinline__ void fast_prepare_jump(const Walk& w, FastJump& jump, int64_t row,
                                                  int64_t step) {
  const int it = w.pool ? int(w.progress[0]) : 0;
  if (!w.pool) {
    const float* d = w.draws + 31 * (step * w.rows + row);
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      const float val = fmaf(d[10], d[j], d[11 + j]);
      jump.delta[j] = d[21 + j] ? val : 0.0f;
    }
    return;
  }
  const uint64_t word = stream_word(w, it + 1, row);
  MoveStream rng{uint32_t(word) ^ uint32_t(word >> 32), uint32_t(25 * step)};
  const int a = rng.below(w.pairs);
  const int b = (a + 1 + rng.below(w.pairs - 1)) % w.pairs;
  const int side = int(stream_word(w, 0xb0b0, it) & 1);
  const float* donors = w.pool + 11 * (w.rows + 1 - side);
  const int forced = rng.below(10);
  float gamma = w.scales[it] * (2.38f / sqrtf(18.0f)) * exp2f(4.0f * rng.unit() - 3.0f);
  if (rng.unit() < 0.1f) gamma = 1.0f;
  unsigned mask = 0;
#pragma unroll
  for (int i = 0; i < 10; ++i)
    if (rng.unit() < 0.9f || i == forced) mask |= (1u << i);
#pragma unroll
  for (int i = 0; i < 10; i += 2) {
    const float r = 1.0e-4f * sqrtf(-2.0f * logf(rng.unit(1)));
    const float angle = kFastTwoPi * rng.unit();
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const int j0 = i, j1 = i + 1;
    jump.delta[j0] =
        (mask & (1u << j0)) ? fmaf(gamma, donors[22 * a + j0] - donors[22 * b + j0], r * cs) : 0.0f;
    jump.delta[j1] =
        (mask & (1u << j1)) ? fmaf(gamma, donors[22 * a + j1] - donors[22 * b + j1], r * sn) : 0.0f;
  }
}

#include "aligned_lookahead.h"

__device__ __forceinline__ float fast_warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o /= 2) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

// Keep each walker inside a power-of-two shuffle group. With three
// detectors the last two lanes contribute zeros and no veto.
template <int Width>
__device__ __forceinline__ float fast_block_sum(float x) {
#pragma unroll
  for (int delta = 1; delta < Width; delta *= 2)
    x += __shfl_xor_sync(0xffffffffu, x, delta, Width);
  return x;
}

// -----------------------------------------------------------------------------
// Fast staged group state in shared memory.
// -----------------------------------------------------------------------------

template <int W, int Sites, int C = 1>
struct FastGroup {
  static_assert(W == 3 || W == 5);
  static_assert(C == 1 || (C == 3 && W == 5 && Sites == 2));
  static constexpr int kSlots = W * C;
  static constexpr int kThreads = 32 * (kSlots + 1);
  static int blocks(int rows) { return (rows + W - 1) / W; }

  ripple_fast::PhaseWaveF32 phase[kSlots];
  ripple_fast::AmpWaveF32 amp[kSlots];
  ripple_fast::MassPowersF32 mp[kSlots];
  FastPointF32 pt[kSlots];
  FastResponseF32 resp[kSlots][Sites];
  float4 sums[kSlots];
  float4 factor[kSlots][Sites];
  float4 local[kSlots][Sites][kFastNodes][2];
  float x[W][10], lx[W];
  float cand[kSlots][10];
  int has[kSlots], move_of[kSlots], done[W], ready[W], finished[W], accepted[W];
  bool bad[W];
  FastJump queue[W][kFastQueue];
};

// Window register accumulator for BNS (6 splines per lane).
struct FastWinAcc {
  float l[3][kFastWindow];
  float b[kFastWindow][kFastBand];
};

__device__ __forceinline__ void fast_win_zero(FastWinAcc& s) {
#pragma unroll
  for (int i = 0; i < kFastWindow; ++i) {
    s.l[0][i] = s.l[1][i] = s.l[2][i] = 0.0f;
#pragma unroll
    for (int k = 0; k < kFastBand; ++k) s.b[i][k] = 0.0f;
  }
}

__device__ __forceinline__ void fast_win_add(FastWinAcc& s, float4 wa, float4 wb, float re,
                                             float im, float h) {
  const float w[6] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y};
#pragma unroll
  for (int i = 0; i < kFastWindow; ++i) {
    const float wi = w[i];
    const float hs = wi * h;
    s.l[0][i] = fmaf(wi, re, s.l[0][i]);
    s.l[1][i] = fmaf(wi, im, s.l[1][i]);
    s.l[2][i] += hs;
#pragma unroll
    for (int k = 0; k < kFastBand; ++k)
      if (i + k < kFastWindow) s.b[i][k] = fmaf(hs, w[i + k], s.b[i][k]);
  }
}

__device__ __forceinline__ void fast_win_store(const FastWinAcc& s, float4* scratch, int first,
                                               int lane) {
  const int r = first % kFastWindow;
#pragma unroll
  for (int i = 0; i < kFastWindow; ++i) {
    const int idx = r + i < kFastWindow ? r + i : r + i - kFastWindow;
    const int p = lane * kFastWindow + idx;
    scratch[2 * p] = make_float4(s.l[0][i], s.l[1][i], s.l[2][i], 0.0f);
    scratch[2 * p + 1] = make_float4(s.b[i][0], s.b[i][1], s.b[i][2], s.b[i][3]);
  }
}

__device__ __forceinline__ void fast_win_gather(const float4* win_meta, const float4* scratch,
                                                float4 (*out)[2], int lane) {
  __syncwarp();
  const int j = lane / 3, k = lane - 3 * j;
  float v[7] = {0, 0, 0, 0, 0, 0, 0};
  if (j < kFastNodes) {
    const float4 meta = win_meta[j];
    const int la = __float2int_rz(meta.y), lb = __float2int_rz(meta.z);
    const int n = lb - la;
    const int l0 = la + (n * k) / 3, l1 = la + (n * (k + 1)) / 3;
    const int at = j % kFastWindow;
    for (int l = l0; l < l1; ++l) {
      const float4 a = scratch[2 * (l * kFastWindow + at)];
      const float4 q = scratch[2 * (l * kFastWindow + at) + 1];
      v[0] += a.x;
      v[1] += a.y;
      v[2] += a.z;
      v[3] += q.x;
      v[4] += q.y;
      v[5] += q.z;
      v[6] += q.w;
    }
  }
#pragma unroll
  for (int i = 0; i < 7; ++i)
    v[i] = v[i] + __shfl_down_sync(0xffffffffu, v[i], 1) + __shfl_down_sync(0xffffffffu, v[i], 2);
  if (j < kFastNodes && k == 0) {
    out[j][0] = make_float4(v[0], v[1], v[2], 0.0f);
    out[j][1] = make_float4(v[3], v[4], v[5], v[6]);
  }
  __syncwarp();
}

// Non-windowed local basis sums (used by BBH with EPL=2).
__device__ __forceinline__ void fast_local_sums(const float4* weights_base, const float4* ranges,
                                                int places, int first_det, int count,
                                                const float4* bins, float4 (*out)[kFastNodes][2],
                                                int lane) {
  __syncwarp();
  const int j = lane / 3, k = lane - 3 * j;
  float v[2][7];
#pragma unroll
  for (int d = 0; d < 2; ++d)
#pragma unroll
    for (int i = 0; i < 7; ++i) v[d][i] = 0.0f;
  if (j < kFastNodes) {
    const float4 rng = ranges[j];
    const int lo = __float2int_rz(rng.x), hi = __float2int_rz(rng.y);
    const int n = hi - lo;
    const int b0 = lo + (n * k) / 3, b1 = lo + (n * (k + 1)) / 3;
    const float4* w = weights_base + j * places;
    for (int b = b0; b < b1; ++b) {
      const float4 wb = w[b];
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        if (d >= count) break;
        const float4 y = bins[d * places + b];
        const float hs = wb.x * y.z;
        v[d][0] = fmaf(wb.x, y.x, v[d][0]);
        v[d][1] = fmaf(wb.x, y.y, v[d][1]);
        v[d][2] += hs;
        v[d][3] = fmaf(hs, wb.x, v[d][3]);
        v[d][4] = fmaf(hs, wb.y, v[d][4]);
        v[d][5] = fmaf(hs, wb.z, v[d][5]);
        v[d][6] = fmaf(hs, wb.w, v[d][6]);
      }
    }
  }
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (d >= count) break;
#pragma unroll
    for (int i = 0; i < 7; ++i)
      v[d][i] = v[d][i] + __shfl_down_sync(0xffffffffu, v[d][i], 1) +
                __shfl_down_sync(0xffffffffu, v[d][i], 2);
    if (j < kFastNodes && k == 0) {
      out[first_det + d][j][0] = make_float4(v[d][0], v[d][1], v[d][2], 0.0f);
      out[first_det + d][j][1] = make_float4(v[d][3], v[d][4], v[d][5], v[d][6]);
    }
  }
  __syncwarp();
}

// Fast-forward through queued draws until an in-cube candidate or step limit.
template <int W, int Sites>
__device__ __forceinline__ void fast_propose(FastGroup<W, Sites>& g, int n_steps, bool live, int w) {
  g.has[w] = 0;
  int s = g.done[w];
  const int ready = g.ready[w];
  while (live && s < n_steps && s < ready) {
    if (fast_apply_jump(g.queue[w][s % kFastQueue], g.x[w], g.cand[w])) {
      g.move_of[w] = s;
      g.has[w] = 1;
      return;
    }
    ++s;
  }
  g.done[w] = s;
  g.finished[w] = (!live || s >= n_steps) ? 1 : 0;
}

template <int W, int Sites, int C>
__device__ __forceinline__ void fast_draw_moves(FastGroup<W, Sites, C>& g, const Walk& walk, int& made,
                                                int done, bool on, int w, int k, int64_t row) {
  constexpr int per = 32 / W;
  const int limit = min(int(walk.steps), done + kFastQueue);
  const int n = on ? min(per, limit - made) : 0;
  if (k < n) fast_prepare_jump(walk, g.queue[w][(made + k) % kFastQueue], row, made + k);
  if (n > 0) made += n;
}

template <int W, int Sites, int C>
__device__ __forceinline__ bool fast_any_walking(const FastGroup<W, Sites, C>& g) {
  int any = 0;
#pragma unroll
  for (int w = 0; w < W; ++w) any |= !g.finished[w];
  return any != 0;
}

// Data layout per detector site in walk.data (float4 records):
//   Non-windowed (EPL=2): [2*places bins_ab/uv | 10*places weights | 10 ranges]
//   Windowed (BNS):       [2*places bins_ab/uv | 2*places win_weights | 32 win_meta]
__host__ __device__ inline int fast_site_records(int places, bool windowed) {
  return windowed ? (4 * places + 32) : (12 * places + 10);
}

template <int W, int Sites>
__host__ __device__ inline size_t fast_slot_scratch_bytes(int places, bool windowed, bool shared) {
  if (windowed) {
    return size_t(places) * sizeof(float2) + size_t(32 * kFastWindow * 2) * sizeof(float4);
  }
  const int at_once = shared ? 2 : 1;
  return size_t(places) * sizeof(float2) + size_t(at_once * places) * sizeof(float4);
}

template <int W, int Sites, int C = 1>
__host__ __device__ inline size_t fast_group_bytes(int places, bool windowed, bool shared) {
  const size_t head = ((sizeof(FastGroup<W, Sites, C>) + 15) / 16) * 16;
  return head + size_t(W * C) * fast_slot_scratch_bytes<W, Sites>(places, windowed, shared);
}

// -----------------------------------------------------------------------------
// Main fast staged CUDA walk kernel.
// -----------------------------------------------------------------------------

inline bool parallel_phase_supported(const FastConfigF32& cfg, int64_t fit) {
  return cfg.sites == 2 && !cfg.tidal && !cfg.use_window &&
         cfg.places == 64 && cfg.epl == 2 && cfg.n_edges > 32 && cfg.n_edges <= 64 &&
         fit >= 3 && fit <= 64;
}

template <int W, bool WINDOW_FORM, int EPL, int Sites, int C, bool Full, bool Parallel=false, int Edge=0>
__global__ void __launch_bounds__(FastGroup<W, Sites, C>::kThreads)
    fast_constrained_walk(typename WalkPacket<Edge>::type walk, FastConfigF32 cfg) {
  // Only the traced form (2) is limited to one candidate per walker.
  static_assert(Edge == 0 || (Edge <= 2 && Full && !Parallel && W == 5 && Sites == 2 &&
                              (C == 1 || (C == 3 && Edge == 1)) && EPL == 2 && !WINDOW_FORM));
  extern __shared__ float4 shared_mem[];
  FastGroup<W, Sites, C>& g = *reinterpret_cast<FastGroup<W, Sites, C>*>(shared_mem);
  const size_t head_vec4 = (sizeof(FastGroup<W, Sites, C>) + 15) / 16;
  float* scratch_base = reinterpret_cast<float*>(shared_mem + head_vec4);

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int64_t first_row = int64_t(blockIdx.x) * W;
  constexpr int slots = W * C;
  static_assert(!Parallel || (Full && W == 5 && Sites == 2 && (C == 1 || C == 3) &&
                              EPL == 2 && !WINDOW_FORM));
  static_assert(C == 1 || (EPL == 2 && !WINDOW_FORM));
  const bool service = (warp == slots) && (lane < W * (32 / W));
  const int sw = lane % W, sk = lane / W;
  const int64_t srow = first_row + sw;
  const bool slive = srow < walk.rows;

  constexpr int blocks = 2 * Sites;
  constexpr int width = Sites == 3 ? 8 : 4;
  static_assert((Sites == 2 || Sites == 3) && width * W <= 32);
  const int lw = lane / width;
  const bool walker_leader = warp == 0 && lane % width == 0 && lw < W;
  const int64_t lrow = first_row + lw;
  const bool llive = walker_leader && (lrow < walk.rows);

  const float* qnm_rd = reinterpret_cast<const float*>(walk.rd);
  const float* qnm_damp = reinterpret_cast<const float*>(walk.damp);
  const float4* edge_a = reinterpret_cast<const float4*>(walk.grid);
  const float4* edge_b = edge_a + cfg.places;
  const float4* edge_c = edge_b + cfg.places;
  const float4* data_all = reinterpret_cast<const float4*>(walk.data);
  const float* prior_all = reinterpret_cast<const float*>(walk.sigma);
  const int site_stride = fast_site_records(cfg.places, WINDOW_FORM);
  const int at_once = (Sites == 2 && !WINDOW_FORM && cfg.shared_basis) ? 2 : 1;
  const size_t slot_floats = fast_slot_scratch_bytes<W, Sites>(cfg.places, WINDOW_FORM, cfg.shared_basis) / 4;
  EdgeGroup<slots>* fitted = nullptr;
  if constexpr (Edge != 0)
    fitted = reinterpret_cast<EdgeGroup<slots>*>(
        reinterpret_cast<char*>(shared_mem) +
        fast_group_bytes<W, Sites, C>(cfg.places, WINDOW_FORM, cfg.shared_basis));
  const float lstar = walk.pool ? walk.pool[11 * walk.rows - 1] : *walk.cut;

  int made = 0;
  if (walker_leader) {
    if (llive) {
      const float* p = walk.pool ? parent_of(walk, lrow) : (walk.initial + 10 * lrow);
#pragma unroll
      for (int i = 0; i < 10; ++i) g.x[lw][i] = p[i];
      g.lx[lw] = walk.pool ? p[10] : walk.levels[lrow];
      // Without a population there is no parent, and an unaccepted row returns no score.
      if constexpr (Edge != 0)
        fitted->saved[lw] = walk.pool ? walk.parent_time[(p - walk.pool) / 11] : 0.0;
    }
    g.done[lw] = 0;
    g.ready[lw] = 0;
    g.finished[lw] = llive ? 0 : 1;
    g.has[lw] = 0;
    g.accepted[lw] = 0;
    g.bad[lw] = false;
  }
  __syncthreads();
  if (service) {
    for (int pass = 0; pass < 2; ++pass)
      fast_draw_moves(g, walk, made, 0, slive, sw, sk, srow);
    if (sk == 0) g.ready[sw] = made;
  }
  __syncthreads();
  if (walker_leader) {
    if constexpr (C == 3) fast_pair_propose(g, int(walk.steps), llive, lw);
    else fast_propose(g, int(walk.steps), llive, lw);
  }
  __syncthreads();

  const int max_rounds = 4 * int(walk.steps) + 64;
  for (int round = 0; fast_any_walking(g) && round < max_rounds; ++round) {
    int done_snap = 0;
    bool on_snap = false;
    if (service) {
      done_snap = g.done[sw];
      on_snap = !g.finished[sw];
    }

    // -------------------------------------------------------------------------
    // Stage 1 prepares the waveform, chart, prior and detector responses.
    // -------------------------------------------------------------------------
    if (warp < 4 && lane < slots && g.has[lane]) {
      const float* u = g.cand[lane];
      if (warp == 0) {
        float p[10];
        fast_chart_intrinsic(walk, u, p);
        ripple_fast::setup_phase_f32(p[0], p[1], p[2], p[3], p[8], p[9], cfg.tidal != 0,
                                     cfg.f_ref, cfg.df, qnm_rd, qnm_damp, ripple_native::qnm_size,
                                     g.phase[lane], g.mp[lane]);
      } else if (warp == 1) {
        float p[10];
        fast_chart_intrinsic(walk, u, p);
        ripple_fast::setup_amp_f32(p[0], p[1], p[2], p[3], p[8], p[9], cfg.tidal != 0, cfg.df,
                                   qnm_rd, qnm_damp, ripple_native::qnm_size, g.amp[lane]);
      } else if constexpr (Full) {
        // The fit changes both the support test and the sidereal angle.
        // One warp handles the serial path. The parallel path runs below.
        if constexpr (Edge != 0) {
          // Test everything except the time cut, which needs the shift.
          if (warp == 2) {
            // Single precision is enough here, because the dense reweighting uses double.
            float c[11], x[11];
            fast_coordinates(walk, u, c);
            const float span = chart_intrinsic(c, walk.config, x);
            chart_response(c, walk.config, walk.sites, x, span, cfg.gmst, true, false);
            g.pt[lane].inside = density_finite(x[10]);
            for (int i = 0; i < 11; ++i) fitted->x[lane][i] = x[i];
          }
        } else if (!Parallel && warp == 2) {
          // Failures belong to candidate slots, not walkers. Only a
          // consumed branch may mark its walker invalid.
          bool failed = false;
          auto pt = fast_phase_point(walk, u, failed);
          if (failed) pt.inside = -1;
          g.pt[lane] = pt;
          if (pt.inside > 0) {
            const float gmst_t = cfg.gmst + cfg.omega_earth * pt.p[7];
#pragma unroll
            for (int d = 0; d < Sites; ++d)
              g.resp[lane][d] = fast_det_response(cfg.det[d], pt.p[8], pt.p[9], pt.p[6], gmst_t);
          }
        }
      } else if (warp == 2) {
        g.pt[lane] = fast_chart_point(walk, u);
      } else {
        double c[11], x[10];
        fast_coordinates(walk,u,c);
        chart_sky_time(c,walk.config,x);
        const float ra=cfg.tidal ? cfg.fixed_ra : float(x[8]);
        const float dec=cfg.tidal ? cfg.fixed_dec : float(x[9]);
        const float psi=float(x[6]), t_c=float(x[7]);
        const float gmst_t = cfg.gmst + cfg.omega_earth * t_c;
#pragma unroll
        for (int d = 0; d < Sites; ++d)
          g.resp[lane][d] = fast_det_response(cfg.det[d], ra, dec, psi, gmst_t);
      }
    }
    if constexpr (Parallel) {
      // The service warp owns no candidate. The group barrier before
      // stage 2 also protects the writes to the chart and responses.
      __shared__ double deltas[slots][64];
      if (warp < slots && g.has[warp]) {
        bool failed = false;
        auto pt = fast_phase_point<true>(walk, g.cand[warp], failed, deltas[warp]);
        if (lane == 0) {
          if (failed) pt.inside = -1;
          g.pt[warp] = pt;
          if (pt.inside > 0) {
            const float gmst_t = cfg.gmst + cfg.omega_earth * pt.p[7];
#pragma unroll
            for (int d = 0; d < Sites; ++d)
              g.resp[warp][d] = fast_det_response(cfg.det[d], pt.p[8], pt.p[9], pt.p[6], gmst_t);
          }
        }
      }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Stage 2: One warp per candidate plus one service warp for the queue.
    // -------------------------------------------------------------------------
    if (warp < slots) {
      const int slot = warp;
      if (g.has[slot]) {
        const FastPointF32& x = g.pt[slot];
        if (x.inside <= 0) {
          if (lane == 0) g.sums[slot] = make_float4(0, 0, 0, 0);
        } else {
          const ripple_fast::PhaseWaveF32 pw = g.phase[slot];
          const ripple_fast::AmpWaveF32 aw = g.amp[slot];
          const ripple_fast::MassPowersF32 mp = g.mp[slot];
          const bool tidal = cfg.tidal != 0;
          const bool has_mr = !(cfg.f_max < pw.f2 && cfg.f_max < aw.f4);
          float* slot_scratch = scratch_base + slot * slot_floats;
          float2* values = reinterpret_cast<float2*>(slot_scratch);
          float4* bin_scratch = reinterpret_cast<float4*>(values + cfg.places);
          const int epl = EPL > 0 ? EPL : cfg.epl;
          float2 kept[EPL > 0 ? EPL : 1];

          for (int j = 0; j < epl; ++j) {
            const int place = 32 * j + lane;
            const float4 a = edge_a[place], b = edge_b[place], c = edge_c[place];
            float amp_val, phi_val;
            ripple_fast::eval_edge_f32(pw, aw, mp, tidal, has_mr, a.x, a.y, a.z, a.w, b.x, b.y,
                                       b.z, amp_val, phi_val);
            const float2 val = make_float2(amp_val * c.x, phi_val - c.y);
            if constexpr (EPL > 0) kept[j] = val;
            else values[place] = val;
          }

          if constexpr (Edge != 0) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < EPL; ++j) sum = fmaf(walk.weights[32 * j + lane], kept[j].y, sum);
            sum = fast_warp_sum(sum);
            if (lane == 0) {
              // One lane completes the chart at the time the scorer will use.
              FastPointF32 pt{};
              if (!fast_finite(sum)) {
                pt.inside = -1;
              } else {
                const float shift = fmaxf(-walk.clip, fminf(walk.clip, sum / kFastTwoPi));
                // The shift moves only the time. The rest of the chart was tested in stage 1.
                double* x1 = fitted->x[slot];
                x1[7] += shift;
                if (!(x1[7] > walk.config[14] && x1[7] < walk.config[15])) x1[10] = -INFINITY;
                fitted->time[slot] = x1[7];
                pt.inside = density_finite(x1[10]);
                pt.log_prior = float(x1[10]);
                for (int i = 0; i < 10; ++i) pt.p[i] = float(x1[i]);
                if (pt.inside > 0) {
                  const float gmst_t = cfg.gmst + cfg.omega_earth * pt.p[7];
#pragma unroll
                  for (int d = 0; d < Sites; ++d)
                    g.resp[slot][d] = fast_det_response(cfg.det[d], pt.p[8], pt.p[9], pt.p[6], gmst_t);
                }
                if constexpr (Edge == 2) {
                  auto& row = walk.trial[round * walk.rows + first_row + slot];
                  row.shift = shift;
                  row.time = x1[7];
                  row.evaluated = 1;
                }
              }
              g.pt[slot] = pt;
            }
            __syncwarp();
          }
          // Without the fit this repeats the test above.
          const bool supported = Edge == 0 || g.pt[slot].inside > 0;
          if (supported) {
          const float inv_d = 1.0f / x.p[4];
          const float ci = cosf(x.p[5]), plus_f = 0.5f * (1.0f + ci * ci);
          float z_re = 0.0f, z_im = 0.0f, h_tot = 0.0f;

          for (int d = 0; d < Sites; ++d) {
            const FastResponseF32 r = g.resp[slot][d];
            const float dt = (x.p[7] + r.delay) - cfg.t_fid[d];
            const float f_re = r.f_plus * plus_f * inv_d;
            const float f_im = -r.f_cross * ci * inv_d;
            const float f2 = f_re * f_re + f_im * f_im;
            if (lane == 0) g.factor[slot][d] = make_float4(f_re, f_im, f2, 0.0f);

            const float4* sd = data_all + d * site_stride;
            const float4* bins_ab = sd;
            const float4* bins_uv = sd + cfg.places;
            const float4* win_w = sd + 2 * cfg.places;
            const float4* win_meta = sd + 4 * cfg.places;

            float y_re = 0.0f, y_im = 0.0f, y_h = 0.0f;
            FastWinAcc win;
            if constexpr (WINDOW_FORM) fast_win_zero(win);

            float4 uv = bins_uv[lane];
            const float2 v0 = (EPL > 0) ? kept[0] : values[lane];
            float sn, cs;
            sincosf(v0.y - uv.w * dt, &sn, &cs);
            float lo_re = v0.x * cs, lo_im = v0.x * sn;
            const float next_re = __shfl_down_sync(0xffffffffu, lo_re, 1);
            const float next_im = __shfl_down_sync(0xffffffffu, lo_im, 1);

            for (int j = 0; j < epl; ++j) {
              const int place = 32 * j + lane;
              const float4 ab = bins_ab[place];
              const float4 ub = uv;
              float hi_re = next_re, hi_im = next_im;
              if (j + 1 < epl) {
                uv = bins_uv[place + 32];
                const float2 vn = (EPL > 0) ? kept[j + 1 < epl ? j + 1 : 0] : values[place + 32];
                sincosf(vn.y - uv.w * dt, &sn, &cs);
                hi_re = vn.x * cs;
                hi_im = vn.x * sn;
              }
              const float b_re = ab.x * lo_re - ab.y * lo_im + ab.z * hi_re - ab.w * hi_im;
              const float b_im = ab.x * lo_im + ab.y * lo_re + ab.z * hi_im + ab.w * hi_re;
              const float b_h = ub.x * (lo_re * lo_re + lo_im * lo_im) +
                                ub.y * (hi_re * hi_re + hi_im * hi_im) +
                                ub.z * (lo_re * hi_re + lo_im * hi_im);
              y_re += b_re;
              y_im += b_im;
              y_h += b_h;
              if constexpr (WINDOW_FORM) {
                fast_win_add(win, win_w[2 * place], win_w[2 * place + 1], b_re, b_im, b_h);
              } else {
                bin_scratch[(at_once > 1 ? d * cfg.places : 0) + lane * epl + j] =
                    make_float4(b_re, b_im, b_h, 0.0f);
              }
              lo_re = hi_re;
              lo_im = hi_im;
            }
            z_re += f_re * y_re - f_im * y_im;
            z_im += f_re * y_im + f_im * y_re;
            h_tot += f2 * y_h;

            if constexpr (WINDOW_FORM) {
              const int first_node = __float2int_rz(win_meta[lane].x);
              fast_win_store(win, bin_scratch, first_node, lane);
              fast_win_gather(win_meta, bin_scratch, g.local[slot][d], lane);
            } else if (at_once == 1) {
              fast_local_sums(sd + 2 * cfg.places, sd + 12 * cfg.places, cfg.places, d, 1,
                              bin_scratch, g.local[slot], lane);
            }
          }
          if constexpr (!WINDOW_FORM) {
            if (at_once > 1) {
              const float4* sd0 = data_all;
              fast_local_sums(sd0 + 2 * cfg.places, sd0 + 12 * cfg.places, cfg.places, 0, 2,
                              bin_scratch, g.local[slot], lane);
            }
          }
          z_re = fast_warp_sum(z_re);
          z_im = fast_warp_sum(z_im);
          h_tot = fast_warp_sum(h_tot);
          if (lane == 0) g.sums[slot] = make_float4(z_re, z_im, h_tot, 1.0f);
          } else if (lane == 0) {
            g.sums[slot] = make_float4(0, 0, 0, 0);
          }
        }
      }
    } else if (service) {
      constexpr int passes = (32 / W < 4) ? 2 : 1;
      for (int pass = 0; pass < passes; ++pass)
        fast_draw_moves(g, walk, made, done_snap, on_snap, sw, sk, srow);
      if (sk == 0) g.ready[sw] = made;
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Stage 3: Each width-lane group solves one candidate. Fifteen slots
    // span two warps. Ballots and reductions are local to the current warp.
    // -------------------------------------------------------------------------
    if (warp < (slots * width + 31) / 32) {
      const int slot = warp * (32 / width) + lw, blk = lane % width;
      const bool mine = (slot < slots) && (g.has[slot] != 0);
      const float4 z = mine ? g.sums[slot] : make_float4(0, 0, 0, 0);
      const bool active = mine && blk < blocks && (z.w != 0.0f);
      const float az = active ? sqrtf(z.x * z.x + z.y * z.y) : 1.0f;
      const float r = active ? fast_i1_over_i0(az) : 0.0f;
      const float u_re = active && az > 0.0f ? (z.x / az) : 1.0f;
      const float u_im = active && az > 0.0f ? (z.y / az) : 0.0f;
      const float* prior_blk = prior_all + (blk < blocks ? blk * 100 : 0);
      float xg[kFastNodes], xv[kFastNodes], xw[kFastNodes];
      FastBlockSums bs = {0, 0, 0, 0, 0, 0, 0, 0, true};
      if (active) {
        const float4 f = g.factor[slot][blk >> 1];
        bs = fast_band_solve(g.local[slot][blk >> 1], prior_blk, blk & 1, r, u_re, u_im, f.x, f.y,
                             f.z, xg, xv, xw);
      }
      const unsigned pos_mask = __ballot_sync(0xffffffffu, active && bs.positive);
      constexpr unsigned required = (1u << blocks) - 1;
      const bool all_pos = ((pos_mask >> (width * lw)) & required) == required;
      const float uvv = fast_block_sum<width>(bs.uvv);
      const float uvw = fast_block_sum<width>(bs.uvw);
      const float uwv = fast_block_sum<width>(bs.uwv);
      const float uww = fast_block_sum<width>(bs.uww);
      const float uvg = fast_block_sum<width>(bs.uvg);
      const float uwg = fast_block_sum<width>(bs.uwg);
      const float gg = fast_block_sum<width>(bs.gg);
      const float log_diag = fast_block_sum<width>(bs.log_diag);
      // Sum -logdet(mapping) across the active blocks (stored at prior_blk[9]).
      const float neg_log_map = fast_block_sum<width>(active ? -prior_blk[9] : 0.0f);

      const float c0 = az > 0.0f ? (r / az) : 0.5f;
      const float c1 = 1.0f - c0 - r * r;
      const float k00 = 1.0f - c0 * uvv, k01 = -c0 * uvw;
      const float k10 = -c1 * uwv, k11 = 1.0f - c1 * uww;
      const float det_k = k00 * k11 - k01 * k10;
      const float r0 = c0 * uvg, r1 = c1 * uwg;
      const float y0 = (k11 * r0 - k01 * r1) / det_k;
      const float y1 = (k00 * r1 - k10 * r0) / det_k;
      const bool ok_det = all_pos && (det_k > 0.0f) && (k00 + k11 > 0.0f);

      float worst = (active && ok_det) ? fast_band_worst(prior_blk, xg, xv, xw, y0, y1) : 0.0f;
#pragma unroll
      for (int delta = 1; delta < width; delta *= 2)
        worst = fmaxf(worst, __shfl_xor_sync(0xffffffffu, worst, delta, width));

      // Finish all reads of sums before the leader repurposes its first word.
      if constexpr (C == 3) __syncwarp();
      if (blk == 0 && slot < slots) {
        if (mine) {
          float score = -INFINITY;
          if constexpr (Full) {
            // fast_pair_commit reads just the selected successor's score.
            if (g.pt[slot].inside < 0) score = NAN;
          }
          if (active) {
            const float log_l0 = fast_log_i0(az) - 0.5f * z.z;
            float log_l = log_l0;
            if (ok_det && worst < 3.0f) {
              const float cand_l =
                  log_l0 + 0.5f * (gg + uvg * y0 + uwg * y1) - (log_diag + neg_log_map) -
                  0.5f * logf(det_k);
              if (fast_finite(cand_l)) log_l = cand_l;
            }
            score = log_l + g.pt[slot].log_prior + cfg.box_log_vol;
          }
          if constexpr (C == 3) {
            g.sums[slot].x = score;
          } else {
            if constexpr (Edge == 2) {
              auto& row = walk.trial[round * walk.rows + first_row + slot];
              row.score = score;
              row.move = 1 + g.move_of[slot];
              row.support = g.pt[slot].inside;
              for (int i = 0; i < 10; ++i) row.proposal[i] = g.cand[slot][i];
            }
            const bool fatal = !fast_finite(score) && !(score < 0.0f);
            g.bad[slot] |= fatal;
            if (fast_finite(score) && score > lstar) {
#pragma unroll
              for (int i = 0; i < 10; ++i) g.x[slot][i] = g.cand[slot][i];
              g.lx[slot] = score;
              if constexpr (Edge != 0) fitted->saved[slot] = fitted->time[slot];
              ++g.accepted[slot];
            }
            g.done[slot] = g.move_of[slot] + 1;
          }
        }
        if constexpr (C == 1) fast_propose(g, int(walk.steps), llive, lw);
      }
    }
    if constexpr (C == 3) {
      // A walker can have candidates on opposite sides of a warp boundary.
      __syncthreads();
      if (walker_leader) {
        const int taken = fast_pair_accept(g, lstar, lw);
        if constexpr (Edge != 0) {
          if (taken >= 0) fitted->saved[lw] = fitted->time[taken];
        }
        fast_pair_propose(g, int(walk.steps), llive, lw);
      }
    }
    __syncthreads();
  }

  if (llive) {
#pragma unroll
    for (int i = 0; i < 10; ++i) walk.points[10 * lrow + i] = g.x[lw][i];
    walk.scores[lrow] = g.lx[lw];
    if constexpr (Edge != 0) walk.times[lrow] = fitted->saved[lw];
    walk.accepted[lrow] = g.accepted[lw];
    walk.bad[lrow] = g.bad[lw] || (C == 3 && !g.finished[lw]);
  }
}

// Initialization, individual walks and the stage graph share one launch plan.
struct FastLaunch {
  void* fn;
  int groups, threads;
  unsigned bytes;

  cudaError_t configure() const {
    // Opt in before either the direct launch or graph construction. CUDA
    // rejects allocations exceeding the device and kernel shared budget.
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes));
  }
};

template <int W, bool Window, int EPL, int Sites, int C = 1, bool Full = false>
inline FastLaunch fast_plan(const FastConfigF32& cfg, int rows) {
  using Group = FastGroup<W, Sites, C>;
#ifdef JIM_TRACE_FAST_PLAN
  std::printf("walk-plan %d %d %d %d %d %d %d\n", int(Full), C, Sites, W, rows, cfg.n_edges, Group::kThreads);
  std::fflush(stdout);
#endif
  return {reinterpret_cast<void*>(fast_constrained_walk<W, Window, EPL, Sites, C, Full>),
          Group::blocks(rows), Group::kThreads,
          unsigned(fast_group_bytes<W, Sites, C>(cfg.places, Window, cfg.shared_basis))};
}

// The fit is private to the calibrated two-site black hole grid without a window.
template <int Edge>
inline bool edge_plan(const FastConfigF32& cfg, int rows, bool paired, FastLaunch& plan) {
  if (cfg.sites != 2 || cfg.tidal || cfg.use_window || cfg.epl != 2 || cfg.places != 64 ||
      cfg.n_edges <= 32 || cfg.n_edges > 64)
    return false;
  if (paired) {
    if constexpr (Edge == 1) {
      plan = fast_plan<5, false, 2, 2, 3, true>(cfg, rows);
      plan.fn = reinterpret_cast<void*>(fast_constrained_walk<5, false, 2, 2, 3, true, false, Edge>);
      plan.bytes += unsigned(sizeof(EdgeGroup<15>));
      return true;
    }
    return false;
  }
  plan = fast_plan<5, false, 2, 2, 1, true>(cfg, rows);
  plan.fn = reinterpret_cast<void*>(fast_constrained_walk<5, false, 2, 2, 1, true, false, Edge>);
  plan.bytes += unsigned(sizeof(EdgeGroup<5>));
  return true;
}

inline FastLaunch fast_launch(const FastConfigF32& cfg, int rows, bool paired, bool full) {
  if (full) {
    // Host validation has excluded tides and networks other than two detectors.
    if (paired) return fast_plan<5, false, 2, 2, 3, true>(cfg, rows);
    if (cfg.use_window) return fast_plan<3, true, 0, 2, 1, true>(cfg, rows);
    if (cfg.epl == 2) return fast_plan<5, false, 2, 2, 1, true>(cfg, rows);
    return fast_plan<5, false, 0, 2, 1, true>(cfg, rows);
  }
  if (paired) return fast_plan<5, false, 2, 2, 3>(cfg, rows);
  if (cfg.sites == 3) {
    // Three walker warps plus a service warp. Each walker processes all
    // detectors, reusing its spline scratch after each detector.
    if (cfg.use_window) return fast_plan<3, true, 0, 3>(cfg, rows);
    return fast_plan<3, false, 0, 3>(cfg, rows);
  }
  if (cfg.use_window) return fast_plan<3, true, 0, 2>(cfg, rows);
  if (cfg.epl == 2) return fast_plan<5, false, 2, 2>(cfg, rows);
  return fast_plan<5, false, 0, 2>(cfg, rows);
}

#endif  // __CUDACC__

inline FastConfigF32 build_fast_config(const double* config, const double* box, int n_edges,
                                       const float* grid_meta, int sites) {
  FastConfigF32 cfg{};
  cfg.tidal = config[22] != 0.0 ? 1 : 0;
  cfg.fixed_ra = static_cast<float>(config[23]);
  cfg.fixed_dec = static_cast<float>(config[24]);
  constexpr double kTwoPiD = 6.28318530717958647692;
  double gmst_mod = std::fmod(config[25], kTwoPiD);
  if (gmst_mod < 0.0) gmst_mod += kTwoPiD;
  cfg.gmst = static_cast<float>(gmst_mod);
  cfg.omega_earth = static_cast<float>(config[43]);
  cfg.sites = sites;
  for (int d = 0; d < sites; ++d) {
    const double* src = config + 44 + 13 * d;
    for (int i = 0; i < 9; ++i) cfg.det[d].tensor[i] = static_cast<float>(src[1 + i]);
    for (int i = 0; i < 3; ++i) cfg.det[d].vertex_c[i] = static_cast<float>(src[10 + i]);
  }
  cfg.box_log_vol = static_cast<float>(box[20]);
  cfg.f_ref = static_cast<float>(box[22]);
  cfg.df = static_cast<float>(box[23]);
  cfg.n_edges = n_edges;
  cfg.epl = (n_edges + 31) / 32;
  cfg.places = 32 * cfg.epl;
  cfg.f_max = grid_meta[0];
  cfg.t_fid[0] = grid_meta[1];
  cfg.t_fid[1] = grid_meta[2];
  if (sites == 3) cfg.t_fid[2] = grid_meta[6];
  cfg.use_window = grid_meta[3] != 0.0f ? 1 : 0;
  cfg.shared_basis = grid_meta[4] != 0.0f ? 1 : 0;
  return cfg;
}

#undef FAST_INLINE
