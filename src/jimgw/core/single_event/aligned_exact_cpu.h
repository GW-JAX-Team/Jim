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

// Exact fp64 10-node calibration marginalization with explicit phase fallback.
// Input moments per detector d: [0..2]=z_re,z_im,hh; [3..12]=dz_re; [13..22]=dz_im;
// [23..32]=dh; [33..87]=upper-triangle Gram (55).
EXACT_LOCAL double exact_marginalise_10(int sites, const double* det_moments,
                                        const double* sigmas, bool phase_fallback) {
  double z_re = 0.0, z_im = 0.0, hh = 0.0;
  for (int d = 0; d < sites; ++d) {
    const double* m = det_moments + d * kExactPerDet;
    z_re += m[0];
    z_im += m[1];
    hh += m[2];
  }
  const auto ps = phase_stats(z_re, z_im);
  const double base = ps.value - 0.5 * hh;
  if (!density_finite(base)) return NAN;
  const double invalid = phase_fallback ? base : NAN;

  const int blocks = 2 * sites;
  double L[kExactGram];
  double rhs[3 * kExactNodes];
  double xg[6 * kExactNodes], xv[6 * kExactNodes], xw[6 * kExactNodes];
  double logdet = 0.0, s00 = 0.0, s01 = 0.0, s11 = 0.0, w0 = 0.0, w1 = 0.0;

  for (int blk = 0; blk < blocks; ++blk) {
    const int d = blk >> 1, part = blk & 1;
    const double* m = det_moments + d * kExactPerDet;
    const double* dz_re = m + 3;
    const double* dz_im = m + 13;
    const double* dh = m + 23;
    const double* gram = m + 33;
    const double* sig = sigmas + blk * kExactNodes;

    // Form whitened precision block I + diag(sig) * Gram * diag(sig) in lower triangle.
    for (int r = 0, p = 0; r < kExactNodes; ++r) {
      for (int c = r; c < kExactNodes; ++c, ++p) {
        L[c * (c + 1) / 2 + r] = (r == c ? 1.0 : 0.0) + sig[r] * gram[p] * sig[c];
      }
    }
    // Cholesky factorization L L^T = M_blk.
    for (int j = 0; j < kExactNodes; ++j) {
      double v = L[j * (j + 1) / 2 + j];
      for (int k = 0; k < j; ++k) {
        const double ljk = L[j * (j + 1) / 2 + k];
        v -= ljk * ljk;
      }
      if (!(v > 0.0) || !density_finite(v)) return invalid;
      const double diag = sqrt(v);
      L[j * (j + 1) / 2 + j] = diag;
      logdet += log(diag);
      for (int i = j + 1; i < kExactNodes; ++i) {
        double off = L[i * (i + 1) / 2 + j];
        for (int k = 0; k < j; ++k) off -= L[i * (i + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
        L[i * (i + 1) / 2 + j] = off / diag;
      }
    }
    // Forward solve L * [y_g, y_x, y_y] = [g, j_x, j_y] in whitened coordinates.
    for (int i = 0; i < kExactNodes; ++i) {
      const double jx = sig[i] * (part ? dz_im[i] : dz_re[i]);
      const double jy = sig[i] * (part ? -dz_re[i] : dz_im[i]);
      const double gi = jx * ps.x + jy * ps.y - (part ? 0.0 : sig[i] * dh[i]);
      double a0 = gi, a1 = jx, a2 = jy;
      for (int k = 0; k < i; ++k) {
        const double lik = L[i * (i + 1) / 2 + k];
        a0 -= lik * rhs[3 * k + 0];
        a1 -= lik * rhs[3 * k + 1];
        a2 -= lik * rhs[3 * k + 2];
      }
      const double inv_d = 1.0 / L[i * (i + 1) / 2 + i];
      a0 *= inv_d;
      a1 *= inv_d;
      a2 *= inv_d;
      rhs[3 * i + 0] = a0;
      rhs[3 * i + 1] = a1;
      rhs[3 * i + 2] = a2;
      s00 += a1 * a1;
      s01 += a1 * a2;
      s11 += a2 * a2;
      w0 += a0 * a1;
      w1 += a0 * a2;
    }
    // Store L^T^-1 inputs for back-substitution after rank-2 phase update.
    double* og = xg + blk * kExactNodes;
    double* ox = xv + blk * kExactNodes;
    double* oy = xw + blk * kExactNodes;
    // Save L^-1 * rhs first, then backsolve L^T using L right here!
    for (int i = kExactNodes - 1; i >= 0; --i) {
      double a0 = rhs[3 * i + 0], a1 = rhs[3 * i + 1], a2 = rhs[3 * i + 2];
      for (int k = i + 1; k < kExactNodes; ++k) {
        const double lki = L[k * (k + 1) / 2 + i];
        a0 -= lki * og[k];
        a1 -= lki * ox[k];
        a2 -= lki * oy[k];
      }
      const double inv_d = 1.0 / L[i * (i + 1) / 2 + i];
      og[i] = a0 * inv_d;
      ox[i] = a1 * inv_d;
      oy[i] = a2 * inv_d;
    }
  }

  double det = 0.0, dx = 0.0, dy = 0.0;
  if (!phase_update(ps, s00, s01, s11, w0, w1, det, dx, dy)) return invalid;

  // Quadratic form g^T (M - J^T H J)^-1 g = sum_blk ||y_g||^2 + w0*dx + w1*dy
  // Wait: compute directly from whitened shift = og + ox*dx + oy*dy, and quadratic:
  // Note y_g^T (y_g + y_x*dx + y_y*dy) = sum_blk y_g^T y_g + w0*dx + w1*dy!
  // Let's also check peak = max |shift| across all whitened nodes.
  double peak = 0.0, quad = 0.0;
  for (int blk = 0; blk < blocks; ++blk) {
    const int d = blk >> 1, part = blk & 1;
    const double* m = det_moments + d * kExactPerDet;
    const double* dz_re = m + 3;
    const double* dz_im = m + 13;
    const double* dh = m + 23;
    const double* sig = sigmas + blk * kExactNodes;
    const double* og = xg + blk * kExactNodes;
    const double* ox = xv + blk * kExactNodes;
    const double* oy = xw + blk * kExactNodes;
    for (int i = 0; i < kExactNodes; ++i) {
      const double shift = og[i] + ox[i] * dx + oy[i] * dy;
      if (!density_finite(shift)) return invalid;
      peak = fmax(peak, fabs(shift));
      const double jx = sig[i] * (part ? dz_im[i] : dz_re[i]);
      const double jy = sig[i] * (part ? -dz_re[i] : dz_im[i]);
      const double gi = jx * ps.x + jy * ps.y - (part ? 0.0 : sig[i] * dh[i]);
      quad += gi * shift;
    }
  }
  if (!(peak < 3.0)) return invalid;
  const double corr = 0.5 * quad - logdet - 0.5 * log(det);
  const double val = base + corr;
  return (density_finite(corr) && density_finite(val)) ? val : invalid;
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

template<bool Factored>
__global__ void exact_likelihood_cuda(const double* points, const double* cfg, const double* meta,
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
      const double* bbase = basis + (d * nf + base) * kExactNodes;
      for (int idx = tid; idx < count * kExactNodes; idx += kExactTile) {
        btile[idx / kExactNodes][idx % kExactNodes] = bbase[idx];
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

  if (tid == 0) {
    out[row] = exact_marginalise_10(sites, moments, sigma, meta[3] == 1.0);
  }
}

#else

// Upper triangle in the same row order as exact_marginalise_10.
inline int exact_slot(int i, int j) { return i * (21 - i) / 2 + (j - i); }

// A maps local cubic coefficients to their values at the ten nodes.
// Convert linear forms by A^-T and Gram matrices by A^-T G A^-1.
// This leaves the original priors, peak-shift test and solver untouched.
inline void exact_restore_nodes(double* m, const double* inverse) {
  for (int group = 0; group < 3; ++group) {
    double* v = m + 3 + group * 10;
    double nodal[10] = {};
    for (int k = 0; k < 10; ++k)
      for (int j = 0; j < 10; ++j) nodal[j] += v[k] * inverse[10*k + j];
    for (int j = 0; j < 10; ++j) v[j] = nodal[j];
  }
  double* gram = m + 33;
  double right[10][10] = {};
  for (int i = 0; i < 10; ++i) {
    for (int k = 0; k < 10; ++k) {
      const double g = gram[i <= k ? exact_slot(i, k) : exact_slot(k, i)];
      for (int j = 0; j < 10; ++j) right[i][j] += g * inverse[10*k + j];
    }
  }
  for (int i = 0; i < 10; ++i) {
    for (int j = i; j < 10; ++j) {
      double value = 0.;
      for (int k = 0; k < 10; ++k) value += inverse[10*k + i] * right[k][j];
      gram[exact_slot(i, j)] = value;
    }
  }
}

template<bool Factored, bool Compact>
inline double exact_likelihood_cpu_row(const double* pt, const double* cfg, const double* meta,
                                       const double* freq, const double* data, const double* weight,
                                       const double* basis, const double* sigma, const double* rd,
                                       const double* damp, int64_t nf, int sites) {
  double coeff[81], beams[9];
  exact_prepare_candidate(pt, cfg, meta, rd, damp, sites, coeff, beams);
  const bool tidal = cfg[22] != 0.0;
  ripple_native::MassPowers mass;
  if constexpr (Factored) mass = ripple_native::mass_powers(coeff, tidal);
  double moments[3 * kExactPerDet] = {};

  for (int64_t k = 0; k < nf; ++k) {
    const double f = freq[k];
    double amp, phase;
    if constexpr (Factored) {
      ripple_native::point<true, true>(coeff, tidal, f, amp, phase, &mass, freq+k, int(nf));
    } else {
      ripple_native::point<true, false>(coeff, tidal, f, amp, phase);
    }
    const double omega = 6.2831853071795864769 * f;
    for (int d = 0; d < sites; ++d) {
      const double* b = beams + 3 * d;
      const double angle = phase - omega * b[2];
      const double cs = std::cos(angle), sn = std::sin(angle);
      const double u = cs * b[0] - sn * b[1];
      const double v = sn * b[0] + cs * b[1];
      const double hr = amp * u, hi = amp * v;
      const double w = weight[d * nf + k];
      const double* dk = data + 2 * (d * nf + k);
      const double zr = w * (dk[0] * hr + dk[1] * hi);
      const double zi = w * (dk[0] * hi - dk[1] * hr);
      const double hh = w * (hr * hr + hi * hi);
      double* m = moments + d * kExactPerDet;
      m[0] += zr;
      m[1] += zi;
      m[2] += hh;
      if constexpr (Compact) {
        const double* row = basis + 5 * (d * (nf + 20) + k);
        if (!(row[0] >= 0. && row[0] <= 6.) || int(row[0]) != row[0]) return NAN;
        const int first = int(row[0]);
        for (int i = 0; i < 4; ++i) {
          const double si = row[i+1];
          const int node = first + i;
          m[3 + node] += zr * si;
          m[13 + node] += zi * si;
          m[23 + node] += hh * si;
          const double weighted_basis = hh * si;
          for (int j = i; j < 4; ++j)
            m[33 + exact_slot(node, first+j)] += weighted_basis * row[j+1];
        }
        continue;
      }
      const double* sb = basis + (d * nf + k) * kExactNodes;
      double* dzr = m + 3;
      double* dzi = m + 13;
      double* dh = m + 23;
      double* gram = m + 33;
      for (int i = 0; i < kExactNodes; ++i) {
        const double si = sb[i];
        dzr[i] += si * zr;
        dzi[i] += si * zi;
        dh[i] += si * hh;
      }
      for (int i = 0, p = 0; i < kExactNodes; ++i) {
        const double hsi = hh * sb[i];
        for (int j = i; j < kExactNodes; ++j, ++p) gram[p] += hsi * sb[j];
      }
    }
  }
  if constexpr (Compact) {
    for (int d = 0; d < sites; ++d)
      exact_restore_nodes(moments + d * kExactPerDet, basis + 5 * (d * (nf + 20) + nf));
  }
  return exact_marginalise_10(sites, moments, sigma, meta[3] == 1.0);
}

#endif

template<typename Frequencies, bool Compact = false>
ffi::Error exact_call(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Matrix points, ExactVec config, ExactVec meta, Frequencies freq, ComplexRows data, Matrix weight,
    Network basis, Matrix sigma, ExactVec rd, ExactVec damp, ffi::Result<ExactVec> out) {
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
      points.dimensions()[1] != 10 || config.dimensions()[0] != 44 + 13 * sites ||
      meta.dimensions()[0] != 4 || data.dimensions()[1] != nf ||
      weight.dimensions()[0] != sites || weight.dimensions()[1] != nf ||
      basis.dimensions()[0] != sites || basis.dimensions()[1] != nf + (Compact ? 20 : 0) ||
      basis.dimensions()[2] != (Compact ? 5 : kExactNodes) || sigma.dimensions()[0] != 2 * sites ||
      sigma.dimensions()[1] != kExactNodes || rd.dimensions()[0] != ripple_native::qnm_size ||
      damp.dimensions()[0] != ripple_native::qnm_size || out->dimensions()[0] != rows)
    return ffi::Error::InvalidArgument("Inconsistent exact likelihood buffers");

  const double* data_d = static_cast<const double*>(data.untyped_data());
#ifdef __CUDACC__
  exact_likelihood_cuda<factored><<<int(rows), kExactTile, 0, stream>>>(
      points.typed_data(), config.typed_data(), meta.typed_data(), freq.typed_data(), data_d,
      weight.typed_data(), basis.typed_data(), sigma.typed_data(), rd.typed_data(),
      damp.typed_data(), rows, nf, int(sites), out->typed_data());
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (rows > 1)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    out->typed_data()[r] = exact_likelihood_cpu_row<factored, Compact>(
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
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_power, exact_call<Matrix>,
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<Matrix>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
#ifndef __CUDACC__
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_compact, (exact_call<ExactVec, true>),
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<ExactVec>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_exact_power_compact, (exact_call<Matrix, true>),
    BINDING.Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Arg<Matrix>().Arg<ComplexRows>()
        .Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<ExactVec>().Arg<ExactVec>().Ret<ExactVec>());
#endif
#undef EXACT_LOCAL
