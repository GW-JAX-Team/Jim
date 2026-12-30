// Fused double-precision exact dense aligned likelihood with 10-node calibration marginalization.
// Compiled into both CPU (OpenMP across candidates) and CUDA (tiled shared-memory deterministic
// reduction, one 128-thread block per candidate). Eliminates JAX dense compilation and giant
// intermediate frequency buffers during refits and posterior reweighting.
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>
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

// Upper triangle in the same row order as exact_solve_10.
inline int exact_slot(int i, int j) { return i * (21 - i) / 2 + (j - i); }

// A maps local cubic coefficients to their values at the ten nodes.
// Convert linear forms by A^-T and Gram matrices by A^-T G A^-1.
// This leaves the original priors and solver untouched.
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

// Turn errors at the nodes into local spline coefficients, which equal A^-1 times the errors.
inline void exact_local_errors(double* errors, const double* inverse) {
  double local[10] = {};
  for (int k = 0; k < 10; ++k)
    for (int j = 0; j < 10; ++j) local[k] += inverse[10 * k + j] * errors[j];
  for (int k = 0; k < 10; ++k) errors[k] = local[k];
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
  std::vector<double> products(3 * nf * sites);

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
      double* kept = products.data() + 3 * (d * nf + k);
      kept[0] = zr;
      kept[1] = zi;
      kept[2] = hh;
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
  double errors[6 * kExactNodes], moved[2], sums[3] = {};
  ExactSolve solve;
  PhaseForm form;
  double c, s;
  double value = exact_solve_10(sites, moments, sigma, solve, form);
  if (!density_finite(value)) return NAN;
  value += phase_integral(form, c, s);
  exact_errors_10(sites, moments, sigma, solve, c, s, errors, moved);
  if constexpr (Compact) {
    // The packed rows use local spline coefficients instead of nodes.
    for (int d = 0; d < sites; ++d)
      for (int part = 0; part < 2; ++part)
        exact_local_errors(errors + (2 * d + part) * kExactNodes, basis + 5 * (d * (nf + 20) + nf));
  }
  for (int d = 0; d < sites; ++d) {
    const double *size = errors + 2 * d * kExactNodes, *turn = size + kExactNodes;
    for (int64_t k = 0; k < nf; ++k) {
      double a = 0.0, p = 0.0;
      if constexpr (Compact) {
        const double* row = basis + 5 * (d * (nf + 20) + k);
        const int first = int(row[0]);
        for (int i = 0; i < 4; ++i) {
          a += row[i + 1] * size[first + i];
          p += row[i + 1] * turn[first + i];
        }
      } else {
        const double* row = basis + (d * nf + k) * kExactNodes;
        for (int i = 0; i < kExactNodes; ++i) {
          a += row[i] * size[i];
          p += row[i] * turn[i];
        }
      }
      const double* kept = products.data() + 3 * (d * nf + k);
      exact_factor(a, p, kept[0], kept[1], kept[2], sums);
    }
  }
  return value + factor_change(moved, sums[0], sums[1], sums[2]);
}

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
