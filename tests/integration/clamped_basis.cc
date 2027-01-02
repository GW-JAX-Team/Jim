#include "fused.cc"
extern "C" float decode(float *grid, float *data) {
  FastConfigF32 cfg{};
  cfg.sites=2; cfg.n_edges=3; cfg.places=32; cfg.epl=1; cfg.use_window=0;
  float sigma[400]={};
  const auto tables=build_fast_cpu_tables(cfg,grid,data,sigma);
  const auto &s=tables.site[0];
  return s.b_w0[1]+s.b_w1[1]+s.b_w2[1]+s.b_w3[1];
}
