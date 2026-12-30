// Includes code adapted from gw-speed-limit (arXiv:2612.28780). See NOTICE.md.
// Fast SIMD float32 CPU aligned walk with an fp64 banded integral over the calibration.
// Uses Structure-of-Arrays (SoA) edge/bin tables transposed once per stage so GCC/Clang
// auto-vectorizes waveform evaluation, phasors and bin contractions with #pragma omp simd.
#pragma once

#ifndef __CUDACC__

#include "aligned_fast.h"

constexpr int kFastCpuBlocks = 2 * kFastMaxSites;

struct FastCpuTables {
  int blocks;
  int n_edges, n_bins;
  std::vector<float> f, log_f, f13, fm13, f34, fm76, inv_f, inv_amp, phi_fid, two_pi_f;
  struct Site {
    std::vector<float> ab_x, ab_y, ab_z, ab_w;
    std::vector<float> u_lo, u_hi, v_cross;
    std::vector<int> b_first;      // first active B-spline in bin b
    std::vector<float> b_w0, b_w1, b_w2, b_w3;
  };
  Site site[kFastMaxSites];
  double prior_prec[kFastCpuBlocks][10][4];
  double prior_map[kFastCpuBlocks][10][5];
  double prior_logdet[kFastCpuBlocks];
};

inline FastCpuTables build_fast_cpu_tables(const FastConfigF32& cfg, const float* grid_ptr,
                                           const float* data_ptr, const float* sigma_ptr) {
  FastCpuTables t{};
  const int n = cfg.n_edges, nb = n - 1, epl = cfg.epl, places = cfg.places;
  t.blocks = 2 * cfg.sites;
  t.n_edges = n;
  t.n_bins = nb;
  t.f.resize(n);
  t.log_f.resize(n);
  t.f13.resize(n);
  t.fm13.resize(n);
  t.f34.resize(n);
  t.fm76.resize(n);
  t.inv_f.resize(n);
  t.inv_amp.resize(n);
  t.phi_fid.resize(n);
  t.two_pi_f.resize(n);

  const float* ea = grid_ptr;
  const float* eb = ea + 4 * places;
  const float* ec = eb + 4 * places;
  for (int e = 0; e < n; ++e) {
    const int place = 32 * (e % epl) + (e / epl);
    t.f[e] = ea[4 * place + 0];
    t.log_f[e] = ea[4 * place + 1];
    t.f13[e] = ea[4 * place + 2];
    t.fm13[e] = ea[4 * place + 3];
    t.f34[e] = eb[4 * place + 0];
    t.fm76[e] = eb[4 * place + 1];
    t.inv_f[e] = eb[4 * place + 2];
    t.inv_amp[e] = ec[4 * place + 0];
    t.phi_fid[e] = ec[4 * place + 1];
    t.two_pi_f[e] = ec[4 * place + 2];
  }

  const bool windowed = cfg.use_window != 0;
  const int site_rec = windowed ? (4 * places + 32) : (12 * places + 10);
  for (int d = 0; d < cfg.sites; ++d) {
    auto& s = t.site[d];
    s.ab_x.resize(nb);
    s.ab_y.resize(nb);
    s.ab_z.resize(nb);
    s.ab_w.resize(nb);
    s.u_lo.resize(nb);
    s.u_hi.resize(nb);
    s.v_cross.resize(nb);
    s.b_first.assign(nb, 0);
    s.b_w0.assign(nb, 0.0f);
    s.b_w1.assign(nb, 0.0f);
    s.b_w2.assign(nb, 0.0f);
    s.b_w3.assign(nb, 0.0f);

    const float* sd = data_ptr + 4 * d * site_rec;
    const float* ab = sd;
    const float* uv = sd + 4 * places;
    for (int b = 0; b < nb; ++b) {
      const int place = 32 * (b % epl) + (b / epl);
      s.ab_x[b] = ab[4 * place + 0];
      s.ab_y[b] = ab[4 * place + 1];
      s.ab_z[b] = ab[4 * place + 2];
      s.ab_w[b] = ab[4 * place + 3];
      s.u_lo[b] = uv[4 * place + 0];
      s.u_hi[b] = uv[4 * place + 1];
      s.v_cross[b] = uv[4 * place + 2];
    }

    if (windowed) {
      const float* ww = sd + 4 * (2 * places);
      const float* wm = sd + 4 * (4 * places);
      for (int b = 0; b < nb; ++b) {
        const int lane = b / epl;
        const int place = 32 * (b % epl) + lane;
        const int first_lane = static_cast<int>(wm[4 * lane + 0]);
        const float w6[6] = {ww[8 * place + 0], ww[8 * place + 1], ww[8 * place + 2],
                             ww[8 * place + 3], ww[8 * place + 4], ww[8 * place + 5]};
        int f0 = 0;
        while (f0 < 2 && w6[f0] == 0.0f) ++f0;
        s.b_first[b] = std::min(first_lane + f0, 6);
        const int off = s.b_first[b] - first_lane;
        s.b_w0[b] = off + 0 < 6 ? w6[off + 0] : 0.0f;
        s.b_w1[b] = off + 1 < 6 ? w6[off + 1] : 0.0f;
        s.b_w2[b] = off + 2 < 6 ? w6[off + 2] : 0.0f;
        s.b_w3[b] = off + 3 < 6 ? w6[off + 3] : 0.0f;
      }
    } else {
      const float* wb = sd + 4 * (2 * places);
      for (int b = 0; b < nb; ++b) {
        int j0 = 0;
        for (int j = 0; j < 7; ++j) {
          // At the upper clamp only the fourth entry is nonzero.
          const float* v = wb + 4 * (j * places + b);
          if (v[0] != 0 || v[1] != 0 || v[2] != 0 || v[3] != 0) {
            j0 = j;
            break;
          }
        }
        s.b_first[b] = j0;
        const float* r = wb + 4 * (j0 * places + b);
        s.b_w0[b] = r[0];
        s.b_w1[b] = r[1];
        s.b_w2[b] = r[2];
        s.b_w3[b] = r[3];
      }
    }
  }

  for (int blk = 0; blk < t.blocks; ++blk) {
    const float* pr = sigma_ptr + 100 * blk;
    t.prior_logdet[blk] = static_cast<double>(pr[9]);
    for (int k = 0; k < 10; ++k) {
      for (int d = 0; d < 4; ++d) t.prior_prec[blk][k][d] = static_cast<double>(pr[10 * k + d]);
      for (int d = 0; d < 5; ++d) t.prior_map[blk][k][d] = static_cast<double>(pr[10 * k + 4 + d]);
    }
  }
  return t;
}

// The rule of phase_integral with tabulated angles.
struct PhaseCircle {
  static constexpr int size = 4096;
  double c[size], s[size];
  PhaseCircle() {
    for (int i = 0; i < size; ++i) {
      const double angle = kPhaseTurn * i / size;
      c[i] = std::cos(angle);
      s[i] = std::sin(angle);
    }
  }
};

inline double cpu_phase_integral(const PhaseForm& f, double& c, double& s) {
  static const PhaseCircle circle;
  const int count = f.points(), stride = PhaseCircle::size / count;
  double logs[PhaseCircle::size];
  double top = -INFINITY;
#ifdef _OPENMP
#pragma omp simd reduction(max : top)
#endif
  for (int i = 0; i < count; ++i) {
    logs[i] = f.value(circle.c[i * stride], circle.s[i * stride]);
    top = std::max(top, logs[i]);
  }
  double sum = 0.0;
  int best = 0;
  for (int i = count - 1; i >= 0; --i) {
    if (logs[i] == top) best = i;
    if (logs[i] > top - 40.0) sum += std::exp(logs[i] - top);
  }
  f.peak(kPhaseTurn * best / count, c, s);
  return top + std::log(sum / count);
}

// Integrate over the calibration for each orbital phase, and then over the phase.
// At a fixed phase the log likelihood is a parabola in the errors of a linear
// calibration factor. Its curvature is that of the prior plus the power of the
// template, so this integral always exists. Return the best errors as spline
// coefficients and the filter there, for the full factor.
inline double cpu_calibration_first(const FastCpuTables& tab, double z_re, double z_im,
                                    double h_tot, const double (*local_re)[10],
                                    const double (*local_im)[10], const double (*local_h)[10],
                                    const double (*local_g)[10][4], const double (*fac)[3],
                                    double (*errors)[10], double* moved) {
  double solved[kFastCpuBlocks][3][10], sides[kFastCpuBlocks][3][10];
  double form[6] = {}, logdet = 0.0;
  for (int blk = 0; blk < tab.blocks; ++blk) {
    const int d = blk >> 1, part = blk & 1;
    const double f_re = fac[d][0], f_im = fac[d][1], f2 = fac[d][2];
    double L[10][4], inv[10];
    auto& rhs = sides[blk];
    for (int k = 0; k < 10; ++k) {
      const double zr = f_re * local_re[d][k] - f_im * local_im[d][k];
      const double zi = f_re * local_im[d][k] + f_im * local_re[d][k];
      rhs[0][k] = part == 0 ? zr : -zi;
      rhs[1][k] = part == 0 ? zi : zr;
      rhs[2][k] = part == 0 ? -f2 * local_h[d][k] : 0.0;
      for (int off = 0; off < 4; ++off)
        L[k][off] = f2 * local_g[d][k][off] + tab.prior_prec[blk][k][off];
    }
    logdet -= tab.prior_logdet[blk];
    for (int j = 0; j < 10; ++j) {
      double a = L[j][0];
      for (int k = (j > 3 ? j - 3 : 0); k < j; ++k) a -= L[k][j - k] * L[k][j - k];
      if (!(a > 0.0) || !std::isfinite(a)) return NAN;
      const double l = std::sqrt(a);
      L[j][0] = l;
      inv[j] = 1.0 / l;
      logdet += std::log(l);
      for (int i = j + 1; i < 10 && i < j + 4; ++i) {
        double b = L[j][i - j];
        for (int k = (i > 3 ? i - 3 : 0); k < j; ++k) b -= L[k][i - k] * L[k][j - k];
        L[j][i - j] = b * inv[j];
      }
    }
    // Solve L L^T x = rhs with three subdiagonals in column storage.
    for (int side = 0; side < 3; ++side) {
      double* x = solved[blk][side];
      for (int row = 0; row < 10; ++row) {
        double value = rhs[side][row];
        for (int col = std::max(0, row - 3); col < row; ++col)
          value -= L[col][row - col] * x[col];
        x[row] = value * inv[row];
      }
      for (int row = 9; row >= 0; --row) {
        double value = x[row];
        for (int col = row + 1; col <= std::min(row + 3, 9); ++col)
          value -= L[row][col - row] * x[col];
        x[row] = value * inv[row];
      }
    }
    for (int i = 0, slot = 0; i < 3; ++i)
      for (int j = i; j < 3; ++j, ++slot)
        for (int k = 0; k < 10; ++k) form[slot] += rhs[i][k] * solved[blk][j][k];
  }
  double c, s;
  const PhaseForm phase{z_re + form[2], z_im + form[4], form[0], form[1], form[3]};
  const double value = cpu_phase_integral(phase, c, s) + 0.5 * (form[5] - h_tot) - logdet;
  moved[0] = z_re;
  moved[1] = z_im;
  for (int blk = 0; blk < tab.blocks; ++blk)
    for (int k = 0; k < 10; ++k) {
      const double x = solved[blk][0][k] * c + solved[blk][1][k] * s + solved[blk][2][k];
      errors[blk][k] = x;
      moved[0] += sides[blk][0][k] * x;
      moved[1] += sides[blk][1][k] * x;
    }
  return value;
}

// Keep two-site scratch at its original size. The handlers validate the
// site count and edge limit before constructing these tables.
template<int Sites>
inline void fast_cpu_walk_row_impl(const Walk& walk, const FastConfigF32& cfg, const FastCpuTables& tab,
                              const float* qnm_rd, const float* qnm_damp, int64_t row) {
  float cur[10];
  float level;
  if (walk.pool) {
    const float* p = parent_of(walk, row);
    for (int i = 0; i < 10; ++i) cur[i] = p[i];
    level = p[10];
  } else {
    for (int i = 0; i < 10; ++i) cur[i] = walk.initial[10 * row + i];
    level = walk.levels[row];
  }
  const float lstar = walk.pool ? walk.pool[11 * walk.rows - 1] : *walk.cut;
  const int n = tab.n_edges, nb = tab.n_bins;
  const bool tidal = cfg.tidal != 0;

  constexpr int capacity = fast_edge_limit(Sites);
  alignas(32) float edge_amp[capacity], edge_dphi[capacity];
  alignas(32) float ph_re[capacity], ph_im[capacity];
  alignas(32) float b_re[Sites][capacity], b_im[Sites][capacity], b_h[Sites][capacity];

  int accepted = 0;
  bool bad = false;

  const int it = walk.pool ? static_cast<int>(walk.progress[0]) : 0;
  const uint64_t word = walk.pool ? stream_word(walk, it + 1, row) : 0;
  const int side = walk.pool ? static_cast<int>(stream_word(walk, 0xb0b0, it) & 1) : 0;
  const float* donors = walk.pool ? (walk.pool + 11 * (walk.rows + 1 - side)) : nullptr;

  for (int64_t step = 0; step < walk.steps; ++step) {
    float trial[10];
    bool inside = true;
    if (walk.pool) {
      MoveStream rng{static_cast<uint32_t>(word) ^ static_cast<uint32_t>(word >> 32),
                     static_cast<uint32_t>(25 * step)};
      const int a = rng.below(walk.pairs);
      const int b = (a + 1 + rng.below(walk.pairs - 1)) % walk.pairs;
      const int forced = rng.below(10);
      float gamma = walk.scales[it] * (2.38f / std::sqrt(18.0f)) * std::exp2(4.0f * rng.unit() - 3.0f);
      if (rng.unit() < 0.1f) gamma = 1.0f;
      unsigned mask = 0;
      for (int i = 0; i < 10; ++i)
        if (rng.unit() < 0.9f || i == forced) mask |= (1u << i);
      for (int i = 0; i < 10; i += 2) {
        const float r = 1.0e-4f * std::sqrt(-2.0f * std::log(rng.unit(1)));
        const float angle = kFastTwoPi * rng.unit();
        float sn, cs;
        ripple_fast::fast_sincosf(angle, sn, cs);
        const int j0 = i, j1 = i + 1;
        trial[j0] = (mask & (1u << j0))
                        ? std::fma(gamma, donors[22 * a + j0] - donors[22 * b + j0], cur[j0]) + r * cs
                        : cur[j0];
        trial[j1] = (mask & (1u << j1))
                        ? std::fma(gamma, donors[22 * a + j1] - donors[22 * b + j1], cur[j1]) + r * sn
                        : cur[j1];
      }
    } else {
      const float* d = walk.draws + 31 * (step * walk.rows + row);
      for (int j = 0; j < 10; ++j)
        trial[j] = cur[j] + (d[21 + j] ? std::fma(d[10], d[j], d[11 + j]) : 0.0f);
    }
    for (int j = 0; j < 10; ++j) inside = inside && (trial[j] > 0.0f) && (trial[j] < 1.0f);
    if (!inside) continue;

    const FastPointF32 pt = walk.fit ? fast_phase_point(walk,trial,bad)
                                     : fast_chart_point(walk,trial);
    if (!pt.inside) continue;

    ripple_fast::PhaseWaveF32 pw;
    ripple_fast::AmpWaveF32 aw;
    ripple_fast::MassPowersF32 mp;
    ripple_fast::setup_phase_f32(pt.p[0], pt.p[1], pt.p[2], pt.p[3], pt.p[8], pt.p[9], tidal,
                                 cfg.f_ref, cfg.df, qnm_rd, qnm_damp, ripple_native::qnm_size, pw, mp);
    ripple_fast::setup_amp_f32(pt.p[0], pt.p[1], pt.p[2], pt.p[3], pt.p[8], pt.p[9], tidal, cfg.df,
                               qnm_rd, qnm_damp, ripple_native::qnm_size, aw);
    const bool has_mr = !(cfg.f_max < pw.f2 && cfg.f_max < aw.f4);

    const float* pf = tab.f.data();
    const float* plog = tab.log_f.data();
    const float* pf13 = tab.f13.data();
    const float* pfm13 = tab.fm13.data();
    const float* pf34 = tab.f34.data();
    const float* pfm76 = tab.fm76.data();
    const float* pinvf = tab.inv_f.data();
    const float* pinva = tab.inv_amp.data();
    const float* pphi = tab.phi_fid.data();
    const float* p2pif = tab.two_pi_f.data();

#ifdef _OPENMP
#pragma omp simd
#endif
    for (int e = 0; e < n; ++e) {
      float a_val, phi_val;
      ripple_fast::eval_edge_f32(pw, aw, mp, tidal, has_mr, pf[e], plog[e], pf13[e], pfm13[e],
                                 pf34[e], pfm76[e], pinvf[e], a_val, phi_val);
      edge_amp[e] = a_val * pinva[e];
      edge_dphi[e] = phi_val - pphi[e];
    }

    const float ra = tidal ? cfg.fixed_ra : pt.p[8];
    const float dec = tidal ? cfg.fixed_dec : pt.p[9];
    const float gmst_t = cfg.gmst + cfg.omega_earth * pt.p[7];
    const float inv_d = 1.0f / pt.p[4];
    const float ci = std::cos(pt.p[5]), plus_f = 0.5f * (1.0f + ci * ci);

    double z_re = 0.0, z_im = 0.0, h_tot = 0.0;
    double local_re[Sites][10] = {}, local_im[Sites][10] = {}, local_h[Sites][10] = {};
    double local_g[Sites][10][4] = {};
    double fac[Sites][3];

    for (int d = 0; d < Sites; ++d) {
      const FastResponseF32 resp = fast_det_response(cfg.det[d], ra, dec, pt.p[6], gmst_t);
      const float dt = (pt.p[7] + resp.delay) - cfg.t_fid[d];
      const float f_re = resp.f_plus * plus_f * inv_d;
      const float f_im = -resp.f_cross * ci * inv_d;
      const float f2 = f_re * f_re + f_im * f_im;
      fac[d][0] = f_re;
      fac[d][1] = f_im;
      fac[d][2] = f2;

#ifdef _OPENMP
#pragma omp simd
#endif
      for (int e = 0; e < n; ++e) {
        float sn, cs;
        ripple_fast::fast_sincosf(edge_dphi[e] - p2pif[e] * dt, sn, cs);
        ph_re[e] = edge_amp[e] * cs;
        ph_im[e] = edge_amp[e] * sn;
      }

      const auto& sd = tab.site[d];
      const float* abx = sd.ab_x.data();
      const float* aby = sd.ab_y.data();
      const float* abz = sd.ab_z.data();
      const float* abw = sd.ab_w.data();
      const float* ulo = sd.u_lo.data();
      const float* uhi = sd.u_hi.data();
      const float* vcr = sd.v_cross.data();

      float y_re = 0.0f, y_im = 0.0f, y_h = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : y_re, y_im, y_h)
#endif
      for (int b = 0; b < nb; ++b) {
        const float lr = ph_re[b], li = ph_im[b], hr = ph_re[b + 1], hi = ph_im[b + 1];
        const float br = abx[b] * lr - aby[b] * li + abz[b] * hr - abw[b] * hi;
        const float bi = abx[b] * li + aby[b] * lr + abz[b] * hi + abw[b] * hr;
        const float bh = ulo[b] * (lr * lr + li * li) + uhi[b] * (hr * hr + hi * hi) +
                         vcr[b] * (lr * hr + li * hi);
        b_re[d][b] = br;
        b_im[d][b] = bi;
        b_h[d][b] = bh;
        y_re += br;
        y_im += bi;
        y_h += bh;
      }
      z_re += static_cast<double>(f_re) * y_re - static_cast<double>(f_im) * y_im;
      z_im += static_cast<double>(f_re) * y_im + static_cast<double>(f_im) * y_re;
      h_tot += static_cast<double>(f2) * y_h;

      const int* bf = sd.b_first.data();
      const float* w0 = sd.b_w0.data();
      const float* w1 = sd.b_w1.data();
      const float* w2 = sd.b_w2.data();
      const float* w3 = sd.b_w3.data();
      for (int b = 0; b < nb; ++b) {
        const int j0 = bf[b];
        const float wv[4] = {w0[b], w1[b], w2[b], w3[b]};
        const double br = b_re[d][b], bi = b_im[d][b], bh = b_h[d][b];
        for (int i = 0; i < 4; ++i) {
          const int j = j0 + i;
          const double wi = wv[i];
          const double hs = wi * bh;
          local_re[d][j] += wi * br;
          local_im[d][j] += wi * bi;
          local_h[d][j] += hs;
          for (int k = 0; i + k < 4; ++k) local_g[d][j][k] += hs * wv[i + k];
        }
      }
    }

    double errors[2 * Sites][10], moved[2];
    double log_l = cpu_calibration_first(tab, z_re, z_im, h_tot, local_re, local_im, local_h, local_g,
                                         fac, errors, moved);
    double full_re = 0.0, full_im = 0.0, full_h = 0.0;
    for (int d = 0; d < Sites; ++d) {
      // Errors in each bin, and there the full factor minus the linear one.
      const auto& sd = tab.site[d];
      float size[10], phase[10];
      for (int k = 0; k < 10; ++k) {
        size[k] = static_cast<float>(errors[2 * d][k]);
        phase[k] = static_cast<float>(errors[2 * d + 1][k]);
      }
      float y_re = 0.0f, y_im = 0.0f, y_h = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : y_re, y_im, y_h)
#endif
      for (int b = 0; b < nb; ++b) {
        const int j = sd.b_first[b];
        const float a = sd.b_w0[b] * size[j] + sd.b_w1[b] * size[j + 1] +
                        sd.b_w2[b] * size[j + 2] + sd.b_w3[b] * size[j + 3];
        const float p = sd.b_w0[b] * phase[j] + sd.b_w1[b] * phase[j + 1] +
                        sd.b_w2[b] * phase[j + 2] + sd.b_w3[b] * phase[j + 3];
        // p (2ia - p) / (2 - ip)
        const float scale = p / (4.0f + p * p);
        const float k_re = -2.0f * p * (1.0f + a) * scale, k_im = (4.0f * a - p * p) * scale;
        y_re += b_re[d][b] * k_re - b_im[d][b] * k_im;
        y_im += b_re[d][b] * k_im + b_im[d][b] * k_re;
        y_h -= b_h[d][b] * p * p;
      }
      full_re += fac[d][0] * y_re - fac[d][1] * y_im;
      full_im += fac[d][0] * y_im + fac[d][1] * y_re;
      full_h += fac[d][2] * y_h;
    }
    log_l += factor_change(moved, full_re, full_im, full_h);
    const float score = static_cast<float>(log_l + pt.log_prior + cfg.box_log_vol);
    if (!std::isfinite(score) && !(score < 0.0f)) bad = true;
    if (std::isfinite(score) && score > lstar) {
      for (int i = 0; i < 10; ++i) cur[i] = trial[i];
      level = score;
      ++accepted;
    }
  }

  for (int i = 0; i < 10; ++i) walk.points[10 * row + i] = cur[i];
  walk.scores[row] = level;
  walk.accepted[row] = accepted;
  walk.bad[row] = bad;
}

inline void fast_cpu_walk_row(const Walk& walk, const FastConfigF32& cfg, const FastCpuTables& tab,
                              const float* rd, const float* damp, int64_t row) {
  if (cfg.sites == 3)
    fast_cpu_walk_row_impl<3>(walk, cfg, tab, rd, damp, row);
  else
    fast_cpu_walk_row_impl<2>(walk, cfg, tab, rd, damp, row);
}

#endif  // !__CUDACC__
