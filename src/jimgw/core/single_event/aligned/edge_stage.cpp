// The sampler extension is compiled only by StageAdapter on CPU.
// Keep the original handlers and the isolated proposal oracle in the same library.
#include <memory>
#include "edge_time.cpp"
#include "selected_move.inc"

// Every successful proposal writes its fp64 support time. If none pass,
// inherit the time of precisely the survivor selected by parent_of().
static thread_local uint64_t finished_batches = 0;
extern "C" uint64_t selected_batches() { return finished_batches; }

extern "C" int selected_stage(
    const double* config, const double* box, const float* grid, const float* data,
    const float* sigma, const float* weights, const float* rd, const float* damp,
    const float* start, const float* levels, const double* initial_time,
    const uint32_t* words, const float* scales, int n, int qnm, int size, int k,
    int steps, int limit, double tolerance, float* saved, double* times,
    float* trace, int32_t* counts, double* state) {
  const float* meta = grid + 12 * 64;
  if (n < 33 || n > 64 || meta[5] != n || meta[3] != 0 || qnm != ripple_native::qnm_size ||
      config[22] != 0 || config[39] != 0 || config[41] != 0.05 ||
      k < 1 || size < k+4 || (size-k)%2 || limit < 1 || steps < 1) return 1;
  const auto cfg = build_fast_config(config, box, n, meta, 2);
  const auto tab = build_fast_cpu_tables(cfg, grid, data, sigma);
  const auto capacity = int64_t(k)*limit;
  std::vector<float> live(11*size), sorted(11*size), points(10*k), scores(k);
  std::vector<int32_t> accepts(k);
  auto bad = std::make_unique<bool[]>(k);
  std::vector<double> time(initial_time,initial_time+size), ordered(size);
  Walk w{};
  w.initial=start;
  w.levels=levels;
  w.box=box;
  w.config=config;
  w.sites=2;
  w.rows=k;
  w.steps=steps;
  w.pool=sorted.data();
  w.pairs=(size-k)/2;
  w.progress=state;
  w.scales=scales;
  w.words=words;
  w.points=points.data();
  w.scores=scores.data();
  w.accepted=accepts.data();
  w.bad=bad.get();
  Population p{w,live.data(),sorted.data(),saved,trace,counts,state,size,limit,tolerance};
  for (int i=0;i<size;++i) initialize_stage(p,i);
  std::vector<int> order(size);
  auto sort_live=[&] {
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
      return live[11*a+10] < live[11*b+10];
    });
    for (int i=0;i<size;++i) {
      std::copy_n(live.data()+11*order[i],11,sorted.data()+11*i);
      ordered[i]=time[order[i]];
    }
  };
  do {
    sort_live();
    const auto offset=int64_t(state[0])*k;
    std::copy_n(ordered.data(),k,times+offset);
    std::copy(ordered.begin()+k,ordered.end(),time.begin()+k);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1)
#endif
    for (int i=0;i<k;++i) {
      const auto parent=(parent_of(w,i)-w.pool)/11;
      time[i]=ordered[parent];
      selected_move<2>(w,cfg,tab,rd,damp,i,weights,time[i]);
    }
    for (int i=0;i<size;++i) replace_point(p,i);
  } while (conclude_batch(p));
  sort_live();
  std::copy(sorted.begin(),sorted.end(),saved+11*capacity);
  std::copy(ordered.begin(),ordered.end(),times+capacity);
  if (!state[4]) finished_batches += static_cast<uint64_t>(state[0]);
  return 0;
}
