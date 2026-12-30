// Both entry points share one row evaluator.
// The generated fragments come from the verified CPU translation unit.
#include "fused.cc"

extern "C" float probe_shift(const float* weights, const float* phase, int n, float clip) {
  float sum = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(phase[i]) || !std::isfinite(weights[i])) return NAN;
    sum = std::fma(weights[i], phase[i], sum);
  }
  if (!std::isfinite(sum)) return NAN;
  return std::clamp(sum / (2 * kFastPi), -clip, clip);
}

// Columns 0..10 hold the physical coordinates and log density. The last
// four hold the actual float shift, base time, scorer time and level.
template<bool Compact>
static int evaluate_rows(const double* config, const double* box, const float* grid,
                         const float* data, const float* sigma, const float* weights,
                         const float* rows, const float* qnm_rd, const float* qnm_damp,
                         int n, int count, int size, float clip, double* result,
                         float* residual) {
  constexpr int Sites = 2;
  constexpr int capacity = fast_edge_limit(Sites);
  const bool tidal = false;
  const auto* meta = grid + 12 * 64;
  if (size != ripple_native::qnm_size || n < 33 || n > 64 || meta[5] != n ||
      meta[3] != 0 || config[22] != 0 || config[39] != 0 || float(config[41]) != clip)
    return 1;
  Walk walk{};
  walk.box = box;
  walk.config = config;
  walk.sites = Sites;
  const auto cfg = build_fast_config(config, box, n, meta, Sites);
  const auto tab = build_fast_cpu_tables(cfg, grid, data, sigma);
  const int nb = n - 1;
  int code = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:code) if(Compact)
#endif
  for (int i = 0; i < count; ++i) {
    alignas(32) float edge_amp[capacity], edge_dphi[capacity], ph_re[capacity], ph_im[capacity];
    alignas(32) float b_re[Sites][capacity], b_im[Sites][capacity], b_h[Sites][capacity];

    const float* trial = rows + 10 * i;
    double local[15];
    double* rec = Compact ? local : result + 15 * i;
    if constexpr (Compact) {
      result[i] = NAN;
      residual[i] = -INFINITY;
    }
    rec[14] = -INFINITY;
    if (!std::all_of(trial, trial + 10, [](float u){return u > 0 && u < 1;})) continue;
    double c[11], x[11]{};
    fast_coordinates(walk, trial, c);
    const double span = chart_intrinsic(c, config, x);
    chart_response(c, config, Sites, x, span, true, false);
    if (!density_finite(x[10])) continue;
    rec[12] = x[7];
    FastPointF32 pt{};
    for (int j = 0; j < 10; ++j) pt.p[j] = float(x[j]);
#include "proposal_edges.inc"
    if constexpr (!Compact) std::copy_n(edge_dphi, n, residual + i * n);
    const float shift = probe_shift(weights, edge_dphi, n, clip);
    if (!std::isfinite(shift)) { code |= 2; continue; }
    rec[11] = shift;
    c[10] = shift;
    chart_response(c, config, Sites, x, span, false, false);
    std::copy_n(x, 11, rec);
    if (!density_finite(x[10])) continue;
    for (int j = 0; j < 10; ++j) pt.p[j] = float(x[j]);
    pt.log_prior = float(x[10]);
    pt.inside = true;
    rec[13] = pt.p[7];
#include "proposal_score.inc"
    if (!std::isfinite(score)) { code |= 4; continue; }
    rec[14] = score;
    if constexpr (Compact) {
      result[i] = x[7];
      residual[i] = score;
    }
  }
  return code;
}

extern "C" int probe_row(const double* config, const double* box, const float* grid,
                         const float* data, const float* sigma, const float* weights,
                         const float* rows, const float* qnm_rd, const float* qnm_damp,
                         int n, int count, int size, float clip, double* result,
                         float* residual) {
  return evaluate_rows<false>(config, box, grid, data, sigma, weights, rows, qnm_rd, qnm_damp,
                               n, count, size, clip, result, residual);
}

// Synchronous entry points report only work done on this calling thread.
static thread_local uint64_t initial_rows = 0;
extern "C" uint64_t selected_initial_rows() { return initial_rows; }

extern "C" int selected_initial(const double* config, const double* box, const float* grid,
                         const float* data, const float* sigma, const float* weights,
                         const float* rows, const float* qnm_rd, const float* qnm_damp,
                         int n, int count, int size, float clip, double* result,
                         float* residual) {
  const int status = evaluate_rows<true>(config, box, grid, data, sigma, weights, rows, qnm_rd, qnm_damp,
                               n, count, size, clip, result, residual);
  if (status == 0) initial_rows += count;
  return status;
}
