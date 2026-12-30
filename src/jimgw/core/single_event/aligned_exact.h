// Fused double-precision exact dense aligned likelihood with 10-node calibration marginalization.
// Compiled into both CPU (OpenMP across candidates) and CUDA (tiled shared-memory deterministic
// reduction, one 128-thread block per candidate). Eliminates JAX dense compilation and giant
// intermediate frequency buffers during refits and posterior reweighting.
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>
#include "xla/ffi/api/ffi.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EXACT_LOCAL __device__
#else
#define EXACT_LOCAL inline
#endif

namespace {

using ExactVec = ffi::BufferR1<ffi::F64>;
constexpr int kExactNodes = 10;
constexpr int kExactGram = kExactNodes * (kExactNodes + 1) / 2;  // 55
constexpr int kExactPerDet = 3 + 3 * kExactNodes + kExactGram;   // 88

// Map upper-triangular packed index p in [0..54] to (row r, col c) with 0 <= r <= c < 10.
EXACT_LOCAL void exact_triu_pair(int p, int& r, int& c) {
  r = 0;
  int rem = p;
  int len = kExactNodes;
  while (rem >= len) {
    rem -= len;
    ++r;
    --len;
  }
  c = r + rem;
}

struct ExactSolve {
  double lower[6][kExactGram], rhs[6][3 * kExactNodes];
};

// Integrate over ten calibration nodes for each orbital phase, for a factor
// linear in the errors. This needs no limit. Return what is left to integrate
// over the phase, and its constant offset (NaN on failure).
// Input moments per detector d: [0..2]=z_re,z_im,hh; [3..12]=dz_re; [13..22]=dz_im;
// [23..32]=dh; [33..87]=upper-triangle Gram (55).
EXACT_LOCAL double exact_solve_10(int sites, const double* det_moments, const double* sigmas,
                                  ExactSolve& solve, PhaseForm& phase) {
  double z_re = 0.0, z_im = 0.0, hh = 0.0;
  for (int d = 0; d < sites; ++d) {
    const double* m = det_moments + d * kExactPerDet;
    z_re += m[0];
    z_im += m[1];
    hh += m[2];
  }
  const int blocks = 2 * sites;
  double form[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, logdet = 0.0;
  for (int blk = 0; blk < blocks; ++blk) {
    const int part = blk & 1;
    const double* m = det_moments + (blk >> 1) * kExactPerDet;
    const double *dz_re = m + 3, *dz_im = m + 13, *dh = m + 23, *gram = m + 33;
    const double* sig = sigmas + blk * kExactNodes;
    double* l = solve.lower[blk];
    // Whitened precision I + diag(sig) * Gram * diag(sig) in the lower triangle.
    for (int r = 0, p = 0; r < kExactNodes; ++r)
      for (int c = r; c < kExactNodes; ++c, ++p)
        l[c * (c + 1) / 2 + r] = (r == c ? 1.0 : 0.0) + sig[r] * gram[p] * sig[c];
    for (int i = 0; i < kExactNodes; ++i) {
      double* line = l + i * (i + 1) / 2;
      for (int j = 0; j < i; ++j) {
        const double* above = l + j * (j + 1) / 2;
        for (int k = 0; k < j; ++k) line[j] -= line[k] * above[k];
        line[j] /= above[j];
        line[i] -= line[j] * line[j];
      }
      if (!(line[i] > 0.0) || !density_finite(line[i])) return NAN;
      line[i] = sqrt(line[i]);
      logdet += log(line[i]);
      // Cosine and sine of the phase, and the part without the phase.
      double* y = solve.rhs[blk] + 3 * i;
      y[0] = sig[i] * (part ? -dz_im[i] : dz_re[i]);
      y[1] = sig[i] * (part ? dz_re[i] : dz_im[i]);
      y[2] = part ? 0.0 : -sig[i] * dh[i];
      for (int side = 0; side < 3; ++side) {
        for (int k = 0; k < i; ++k) y[side] -= line[k] * solve.rhs[blk][3 * k + side];
        y[side] /= line[i];
      }
      form[0] += y[0] * y[0];
      form[1] += y[0] * y[1];
      form[2] += y[1] * y[1];
      form[3] += y[0] * y[2];
      form[4] += y[1] * y[2];
      form[5] += y[2] * y[2];
    }
  }
  phase = {z_re + form[3], z_im + form[4], form[0], form[1], form[2]};
  return 0.5 * (form[5] - hh) - logdet;
}

// Best errors at the nodes for the unit vector (c, s) of the phase, amplitude
// and phase for each detector, and the filter of the linear factor there.
EXACT_LOCAL void exact_errors_10(int sites, const double* det_moments, const double* sigmas,
                                 const ExactSolve& solve, double c, double s, double* errors,
                                 double* moved) {
  moved[0] = moved[1] = 0.0;
  for (int d = 0; d < sites; ++d) {
    moved[0] += det_moments[d * kExactPerDet];
    moved[1] += det_moments[d * kExactPerDet + 1];
  }
  for (int blk = 0; blk < 2 * sites; ++blk) {
    const int part = blk & 1;
    const double* m = det_moments + (blk >> 1) * kExactPerDet;
    double* x = errors + blk * kExactNodes;
    for (int i = kExactNodes - 1; i >= 0; --i) {
      const double* y = solve.rhs[blk] + 3 * i;
      double v = y[0] * c + y[1] * s + y[2];
      for (int k = i + 1; k < kExactNodes; ++k) v -= solve.lower[blk][k * (k + 1) / 2 + i] * x[k];
      x[i] = v / solve.lower[blk][i * (i + 1) / 2 + i];
    }
    for (int i = 0; i < kExactNodes; ++i) {
      x[i] *= sigmas[blk * kExactNodes + i];
      moved[0] += x[i] * (part ? -m[13 + i] : m[3 + i]);
      moved[1] += x[i] * (part ? m[3 + i] : m[13 + i]);
    }
  }
}

// Add to sums how the full calibration factor changes one product of the
// template, for amplitude and phase errors a and p at this frequency.
// The full factor is (1 + a) (2 + ip) / (2 - ip), the linear one 1 + a + ip.
EXACT_LOCAL void exact_factor(double a, double p, double re, double im, double power, double* sums) {
  const double scale = p / (4.0 + p * p);
  const double x = -2.0 * p * (1.0 + a) * scale, y = (4.0 * a - p * p) * scale;
  sums[0] += re * x - im * y;
  sums[1] += re * y + im * x;
  sums[2] -= power * p * p;
}

EXACT_LOCAL void exact_prepare_candidate(const double* pt, const double* cfg, const double* meta,
                                         const double* rd, const double* damp, int sites,
                                         double* coeff, double* beams) {
  const bool tidal = cfg[22] != 0.0;
  const double q = pt[1];
  double p[11];
  p[0] = pt[0];
  p[1] = q / ((1.0 + q) * (1.0 + q));
  p[2] = pt[2];
  p[3] = pt[3];
  int j = 4;
  if (tidal) {
    p[j++] = pt[8];
    p[j++] = pt[9];
  }
  p[j++] = pt[4];     // d_L
  p[j++] = 0.0;       // t_c_wave
  p[j++] = meta[2];   // phase_c
  p[j++] = meta[0];   // f_ref
  p[j++] = meta[1];   // df
  ripple_native::prepare<0>(p, j, rd, damp, coeff, 0);
  const double ra = tidal ? cfg[23] : pt[8];
  const double dec = tidal ? cfg[24] : pt[9];
  const double gmst_t = cfg[25] + cfg[43] * pt[7];
  network_response(pt, cfg, sites, ra, dec, gmst_t, beams);
}

#ifdef __CUDACC__

constexpr int kExactTile = 128;

// Integrate over the phase with one warp once the moments are complete.
// Leave the best errors, the filter there and the value in shared memory.
__device__ __forceinline__ void exact_finish(int sites, const double* moments, const double* sigma,
                                             int tid, PhaseForm& form, double* errors,
                                             double* moved, double& value) {
  ExactSolve solve;
  if (tid == 0) value = exact_solve_10(sites, moments, sigma, solve, form);
  __syncthreads();
  if (tid < 32 && density_finite(value)) {
    double c, s;
    const double integral = phase_integral<32>(form, c, s, tid);
    if (tid == 0) {
      exact_errors_10(sites, moments, sigma, solve, c, s, errors, moved);
      value += integral;
    }
  }
  __syncthreads();
}

// Collect what each thread found at its own frequencies.
__device__ __forceinline__ void exact_publish(const double* own, double (*parts)[3], int tid,
                                              const double* moved, double value, double* out) {
  for (int i = 0; i < 3; ++i) parts[tid][i] = own[i];
  __syncthreads();
  if (tid != 0) return;
  double sums[3] = {0.0, 0.0, 0.0};
  for (int t = 0; t < kExactTile; ++t)
    for (int i = 0; i < 3; ++i) sums[i] += parts[t][i];
  *out = value + factor_change(moved, sums[0], sums[1], sums[2]);
}

template<bool Factored, bool Common>
__device__ __forceinline__ void exact_device(const double* points, const double* cfg, const double* meta,
                                      const double* freq, const double* data, const double* weight,
                                      const double* basis, const double* sigma, const double* rd,
                                      const double* damp, int64_t rows, int64_t nf, int sites,
                                      double* out) {
  __shared__ double coeff[81];
  __shared__ ripple_native::MassPowers mass;
  __shared__ double beams[9];
  __shared__ double h0[kExactTile][2];
  __shared__ double prod[kExactTile][3];
  __shared__ double btile[kExactTile][kExactNodes];
  __shared__ double moments[3 * kExactPerDet];
  __shared__ double errors[6 * kExactNodes], moved[2], value;
  __shared__ PhaseForm form;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;

  if (tid == 0) {
    exact_prepare_candidate(points + 10 * row, cfg, meta, rd, damp, sites, coeff, beams);
    if constexpr (Factored) mass = ripple_native::mass_powers(coeff, cfg[22] != 0.0);
  }
  __syncthreads();

  const bool tidal = cfg[22] != 0.0;
  double acc[3] = {0.0, 0.0, 0.0};
  int gr = 0, gc = 0;
  if (tid >= 33 && tid < kExactPerDet) exact_triu_pair(tid - 33, gr, gc);

  for (int64_t base = 0; base < nf; base += kExactTile) {
    const int count = (nf - base < kExactTile) ? int(nf - base) : kExactTile;
    if (tid < count) {
      double amp, phase;
      if constexpr (Factored) {
        const double* column = freq + base + tid;
        ripple_native::point<true, true>(coeff, tidal, *column, amp, phase, &mass, column, int(nf));
      } else {
        ripple_native::point(coeff, tidal, freq[base + tid], amp, phase);
      }
      h0[tid][0] = amp;
      h0[tid][1] = phase;
    }
    __syncthreads();

    for (int d = 0; d < sites; ++d) {
      if (tid < count) {
        const int64_t k = base + tid;
        const double* b = beams + 3 * d;
        const double angle = h0[tid][1] - 6.2831853071795864769 * freq[k] * b[2];
        double sn, cs;
        sincos(angle, &sn, &cs);
        const double u = cs * b[0] - sn * b[1];
        const double v = sn * b[0] + cs * b[1];
        const double hr = h0[tid][0] * u, hi = h0[tid][0] * v;
        const double w = weight[d * nf + k];
        const double* dk = data + 2 * (d * nf + k);
        prod[tid][0] = w * (dk[0] * hr + dk[1] * hi);
        prod[tid][1] = w * (dk[0] * hi - dk[1] * hr);
        prod[tid][2] = w * (hr * hr + hi * hi);
      }
      // Coalesced load of basis tile (count x 10 doubles).
      if (!Common || d == 0) {
        const double* bbase = basis + (d * nf + base) * kExactNodes;
        for (int idx = tid; idx < count * kExactNodes; idx += kExactTile) {
          btile[idx / kExactNodes][idx % kExactNodes] = bbase[idx];
        }
      }
      __syncthreads();

      if (tid < kExactPerDet) {
        double s = 0.0;
        if (tid == 0) {
          for (int k = 0; k < count; ++k) s += prod[k][0];
        } else if (tid == 1) {
          for (int k = 0; k < count; ++k) s += prod[k][1];
        } else if (tid == 2) {
          for (int k = 0; k < count; ++k) s += prod[k][2];
        } else if (tid < 13) {
          const int c = tid - 3;
          for (int k = 0; k < count; ++k) s += prod[k][0] * btile[k][c];
        } else if (tid < 23) {
          const int c = tid - 13;
          for (int k = 0; k < count; ++k) s += prod[k][1] * btile[k][c];
        } else if (tid < 33) {
          const int c = tid - 23;
          for (int k = 0; k < count; ++k) s += prod[k][2] * btile[k][c];
        } else {
          for (int k = 0; k < count; ++k) s += prod[k][2] * btile[k][gr] * btile[k][gc];
        }
        acc[d] += s;
      }
      __syncthreads();
    }
  }

  if (tid < kExactPerDet) {
    for (int d = 0; d < sites; ++d) moments[d * kExactPerDet + tid] = acc[d];
  }
  __syncthreads();

  exact_finish(sites, moments, sigma, tid, form, errors, moved, value);
  // Evaluate the waveform again, now with the errors at each frequency.
  double own[3] = {0.0, 0.0, 0.0};
  for (int64_t k = tid; k < nf; k += kExactTile) {
    double amp, phase;
    if constexpr (Factored) {
      const double* column = freq + k;
      ripple_native::point<true, true>(coeff, tidal, *column, amp, phase, &mass, column, int(nf));
    } else {
      ripple_native::point(coeff, tidal, freq[k], amp, phase);
    }
    for (int d = 0; d < sites; ++d) {
      const double* line = basis + ((Common ? 0 : d) * nf + k) * kExactNodes;
      const double* at = errors + 2 * d * kExactNodes;
      double a = 0.0, p = 0.0;
      for (int i = 0; i < kExactNodes; ++i) {
        a += line[i] * at[i];
        p += line[i] * at[kExactNodes + i];
      }
      const double* b = beams + 3 * d;
      double sn, cs;
      sincos(phase - 6.2831853071795864769 * freq[k] * b[2], &sn, &cs);
      const double hr = amp * (cs * b[0] - sn * b[1]), hi = amp * (sn * b[0] + cs * b[1]);
      const double w = weight[d * nf + k];
      const double* dk = data + 2 * (d * nf + k);
      exact_factor(a, p, w * (dk[0] * hr + dk[1] * hi), w * (dk[0] * hi - dk[1] * hr),
                   w * (hr * hr + hi * hi), own);
    }
  }
  exact_publish(own, prod, tid, moved, value, out + row);
}

template<bool Factored>
__global__ void exact_likelihood_cuda(const double* points, const double* cfg, const double* meta,
                                      const double* freq, const double* data, const double* weight,
                                      const double* basis, const double* sigma, const double* rd,
                                      const double* damp, int64_t rows, int64_t nf, int sites,
                                      double* out) {
  exact_device<Factored, false>(points, cfg, meta, freq, data, weight, basis, sigma,
                                     rd, damp, rows, nf, sites, out);
}

#include "aligned_cubic.h"

// One complete block per point. All threads take the same branch before
// any barriers. An invalid active count poisons the entire result.
__device__ __forceinline__ bool active_correction_row(const double* meta, double* out) {
  const double n = meta[4];
  if (n >= 1.0 && n <= gridDim.x && n == int(n) && blockIdx.x < n)
    return true;
  if (threadIdx.x == 0) out[blockIdx.x] = NAN;
  return false;
}

// The compact handler is separate so the original CUDA kernels keep
// their shared-memory layout and arithmetic.
__global__ void __launch_bounds__(128, 3) cubic_exact_cuda(
    const double* points, const double* cfg, const double* meta, const double* freq,
    const double* data, const double* weight, const double* basis, const double* sigma,
    const double* rd, const double* damp, int nf, int tiles, bool counted, double* out) {
  if (counted && !active_correction_row(meta, out)) return;
  static_assert(kExactTile == cubic::tile && kExactPerDet == cubic::moments);
  __shared__ double coeff[81];
  __shared__ ripple_native::MassPowers mass;
  __shared__ double beams[9];
  __shared__ double products[3][3 * kExactTile];
  __shared__ double values[5 * kExactTile];
  __shared__ double sums[3 * kExactPerDet];
  __shared__ double errors[6 * kExactNodes], moved[2], value;
  __shared__ PhaseForm form;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const double* inverse = basis + 4 * nf;
  const double* directory = inverse + 100;
  const bool tidal = cfg[22] != 0.;
  if (tid == 0) {
    exact_prepare_candidate(points + 10 * row, cfg, meta, rd, damp, 3, coeff, beams);
    mass = ripple_native::mass_powers(coeff, tidal);
  }
  for (int i = tid; i < 3 * kExactPerDet; i += kExactTile) sums[i] = 0.;
  __syncthreads();

  int base = 0;
  for (int t = 0; t < tiles; ++t) {
    int count, first;
    // The entire block reads the same directory entry and exits together.
    if (!cubic::parse(directory + 4*t, base, nf - base, count, first)) {
      if (tid == 0) out[row] = NAN;
      return;
    }
    if (tid < count) {
      const int k = base + tid;
      values[5*tid] = 1.;
      for (int i = 0; i < 4; ++i) values[5*tid + i + 1] = basis[4*k + i];
      double amp, phase;
      ripple_native::point<true, true>(coeff, tidal, freq[k], amp, phase, &mass, freq + k, nf);
      for (int d = 0; d < 3; ++d) {
        const double* b = beams + 3*d;
        double sn, cs;
        sincos(phase - 6.2831853071795864769 * freq[k] * b[2], &sn, &cs);
        const double hr = amp * (cs * b[0] - sn * b[1]);
        const double hi = amp * (sn * b[0] + cs * b[1]);
        const double w = weight[d * nf + k];
        const double* dk = data + 2 * (d * nf + k);
        products[d][3*tid] = w * (dk[0] * hr + dk[1] * hi);
        products[d][3*tid + 1] = w * (dk[0] * hi - dk[1] * hr);
        products[d][3*tid + 2] = w * (hr * hr + hi * hi);
      }
    }
    __syncthreads();
    const int site = tid / 32;
    const int lane = tid % 32;
    if (site < 3 && lane < cubic::terms)
      cubic::accumulate(sums + site * kExactPerDet, products[site], values, count, first, lane);
    __syncthreads();
    base += count;
  }
  if (base != nf) {
    if (tid == 0) out[row] = NAN;
    return;
  }

  // All frequency tiles are consumed. Recycle the product storage.
  if (tid < 100)
    for (int d = 0; d < 3; ++d)
      cubic::right(sums + d * kExactPerDet, inverse, products[d], tid);
  __syncthreads();
  if (tid < 100)
    for (int d = 0; d < 3; ++d)
      cubic::restore(sums + d * kExactPerDet, inverse, products[d], tid);
  __syncthreads();
  exact_finish(3, sums, sigma, tid, form, errors, moved, value);
  // Turn the errors at the nodes into local spline coefficients.
  if (tid < 60) {
    double local = 0.;
    for (int i = 0; i < 10; ++i) local += inverse[10 * (tid % 10) + i] * errors[tid - tid % 10 + i];
    values[tid] = local;
  }
  __syncthreads();
  double own[3] = {0., 0., 0.};
  base = 0;
  for (int t = 0; t < tiles; ++t) {
    int count, first;
    // The first pass has checked every header.
    cubic::parse(directory + 4*t, base, nf - base, count, first);
    if (tid < count) {
      const int k = base + tid;
      double amp, phase;
      ripple_native::point<true, true>(coeff, tidal, freq[k], amp, phase, &mass, freq + k, nf);
      for (int d = 0; d < 3; ++d) {
        const double* at = values + 20*d + first;
        double a = 0., p = 0.;
        for (int i = 0; i < 4; ++i) {
          a += basis[4*k + i] * at[i];
          p += basis[4*k + i] * at[10 + i];
        }
        const double* b = beams + 3*d;
        double sn, cs;
        sincos(phase - 6.2831853071795864769 * freq[k] * b[2], &sn, &cs);
        const double hr = amp * (cs * b[0] - sn * b[1]);
        const double hi = amp * (sn * b[0] + cs * b[1]);
        const double w = weight[d * nf + k];
        const double* dk = data + 2 * (d * nf + k);
        exact_factor(a, p, w * (dk[0] * hr + dk[1] * hi), w * (dk[0] * hi - dk[1] * hr),
                     w * (hr * hr + hi * hi), own);
      }
    }
    base += count;
  }
  static_assert(sizeof(products) == sizeof(double[3 * kExactTile][3]));
  exact_publish(own, reinterpret_cast<double(*)[3]>(products), tid, moved, value, out + row);
}

__global__ void __launch_bounds__(128, 3) shared_exact_cuda(const double* points, const double* cfg, const double* meta,
                                      const double* freq, const double* data, const double* weight,
                                      const double* basis, const double* sigma, const double* rd,
                                      const double* damp, int64_t rows, int64_t nf, int sites,
                                      bool counted, double* out) {
  if (counted && !active_correction_row(meta, out)) return;
  exact_device<true, true>(points, cfg, meta, freq, data, weight, basis, sigma,
                                     rd, damp, rows, nf, sites, out);
}

#endif

template<typename Frequencies, bool Common = false, bool Local = false, bool Counted = false>
ffi::Error exact_call(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Matrix points, ExactVec config, ExactVec meta, Frequencies freq, ComplexRows data, Matrix weight,
    Network basis, Matrix sigma, ExactVec rd, ExactVec damp, ffi::Result<ExactVec> out) {
  static_assert(!Counted || Common);
  const auto rows = points.dimensions()[0];
  constexpr bool factored = std::is_same_v<Frequencies, Matrix>;
  const auto nf = freq.dimensions()[factored ? 1 : 0];
  if constexpr (factored) {
    // ripple uses signed int offsets through 8 * nf from the first row.
    if (freq.dimensions()[0] != 9 || nf > INT32_MAX / 8)
      return ffi::Error::InvalidArgument("Invalid exact frequency power table");
  }
  const auto sites = data.dimensions()[0];
  if (rows < 1 || rows > 65535 || nf < 2 || sites < 1 || sites > 3 ||
      (Common && sites != 3) ||
      points.dimensions()[1] != 10 || config.dimensions()[0] != 44 + 13 * sites ||
      meta.dimensions()[0] != (Counted ? 5 : 4) || data.dimensions()[1] != nf ||
      weight.dimensions()[0] != sites || weight.dimensions()[1] != nf ||
      basis.dimensions()[0] != (Common ? 1 : sites) ||
      (!Local && (basis.dimensions()[1] != nf || basis.dimensions()[2] != kExactNodes)) ||
      (Local && (basis.dimensions()[2] != 4 ||
                 basis.dimensions()[1] < nf + 25 + (nf + 127) / 128 ||
                 basis.dimensions()[1] > 2 * nf + 25)) ||
      sigma.dimensions()[0] != 2 * sites ||
      sigma.dimensions()[1] != kExactNodes || rd.dimensions()[0] != ripple_native::qnm_size ||
      damp.dimensions()[0] != ripple_native::qnm_size || out->dimensions()[0] != rows)
    return ffi::Error::InvalidArgument("Inconsistent exact likelihood buffers");

  const double* data_d = static_cast<const double*>(data.untyped_data());
#ifdef __CUDACC__
  if constexpr (Local) {
    static_assert(factored && Common);
    const int tiles = int(basis.dimensions()[1] - nf - 25);
    cubic_exact_cuda<<<int(rows), kExactTile, 0, stream>>>(
        points.typed_data(), config.typed_data(), meta.typed_data(), freq.typed_data(), data_d,
        weight.typed_data(), basis.typed_data(), sigma.typed_data(), rd.typed_data(),
        damp.typed_data(), int(nf), tiles, Counted, out->typed_data());
  } else if constexpr (Common) {
    static_assert(factored);
    shared_exact_cuda<<<int(rows), kExactTile, 0, stream>>>(
        points.typed_data(), config.typed_data(), meta.typed_data(), freq.typed_data(), data_d,
        weight.typed_data(), basis.typed_data(), sigma.typed_data(), rd.typed_data(),
        damp.typed_data(), rows, nf, int(sites), Counted, out->typed_data());
  } else {
    exact_likelihood_cuda<factored><<<int(rows), kExactTile, 0, stream>>>(
        points.typed_data(), config.typed_data(), meta.typed_data(), freq.typed_data(), data_d,
        weight.typed_data(), basis.typed_data(), sigma.typed_data(), rd.typed_data(),
        damp.typed_data(), rows, nf, int(sites), out->typed_data());
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (rows > 1)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    out->typed_data()[r] = exact_likelihood_cpu_row(
        points.typed_data() + 10 * r, config.typed_data(), meta.typed_data(), freq.typed_data(),
        data_d, weight.typed_data(), basis.typed_data(), sigma.typed_data(), rd.typed_data(),
        damp.typed_data(), nf, int(sites));
  }
#endif
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact, exact_call<ExactVec>,
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<ExactVec>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
#ifdef __CUDACC__
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_power, exact_call<Matrix>,
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<Matrix>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
constexpr auto cubic_exact_handler = exact_call<Matrix, true, true>;
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_shared_local, cubic_exact_handler,
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<Matrix>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
constexpr auto shared_exact_handler = exact_call<Matrix, true>;
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_shared, shared_exact_handler,
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<Matrix>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
constexpr auto shared_active_handler = exact_call<Matrix, true, false, true>;
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_shared_active, shared_active_handler,
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<Matrix>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
constexpr auto cubic_active_handler = exact_call<Matrix, true, true, true>;
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_shared_local_active, cubic_active_handler,
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<Matrix>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
#endif
#undef EXACT_LOCAL
