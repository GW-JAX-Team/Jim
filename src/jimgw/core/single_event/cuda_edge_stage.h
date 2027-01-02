// Includes code adapted from gw-speed-limit (arXiv:2612.28780). See NOTICE.md.
// Private CUDA final stage of the single-pass fit. Included at the end of aligned_stage.h.
// Both entry points take host arrays and the same arguments as their CPU versions in edge_time.cpp
// and edge_stage.cpp. Every point carries the fp64 time at which it was scored.
#pragma once
#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>
#if defined(__CUDACC__) && defined(JIM_FAST_WALKS) && CUDART_VERSION >= 12040
namespace {
#define EDGE_TRY(expr) do { cudaError_t rc_ = (expr); if (rc_ != cudaSuccess) return rc_; } while (0)

// Own every device buffer of one call, and its stream.
struct EdgeBuffers {
  std::vector<void*> owned;
  cudaStream_t stream = nullptr;
  ~EdgeBuffers() {
    if (stream) cudaStreamSynchronize(stream);
    for (void* p : owned) cudaFree(p);
    if (stream) cudaStreamDestroy(stream);
  }
  template <class T>
  cudaError_t zeros(T** out, size_t count) {
    void* p = nullptr;
    EDGE_TRY(cudaMalloc(&p, count * sizeof(T)));
    owned.push_back(p);
    *out = static_cast<T*>(p);
    return cudaMemsetAsync(p, 0, count * sizeof(T), stream);
  }
  template <class T>
  cudaError_t load(const T** out, const T* host, size_t count) {
    void* p = nullptr;
    EDGE_TRY(cudaMalloc(&p, count * sizeof(T)));
    owned.push_back(p);
    *out = static_cast<const T*>(p);
    return cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice);
  }
  template <class T>
  cudaError_t fetch(T* host, const T* device, size_t count) {
    return cudaMemcpyAsync(host, device, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
  }
};

struct EdgePopulation : Population {
  double *time, *ordered, *record;  // current, sorted and saved times
  const double* first;              // times of the initial points
};

__global__ void edge_start_population(EdgePopulation p) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= p.size) return;
  initialize_stage(p, i);
  p.time[i] = p.first[i];
}

// The rank of fast_order_population, applied to the times as well.
__global__ void __launch_bounds__(kFastSortThreads) edge_order_population(EdgePopulation p) {
  extern __shared__ float keys[];
  __shared__ int rank[32];
  for (int i = threadIdx.x; i < p.size; i += blockDim.x) {
    const float v = p.live[11 * i + 10];
    keys[i] = v == v ? v : -INFINITY;
  }
  if (threadIdx.x < 32) rank[threadIdx.x] = 0;
  __syncthreads();
  const int e = threadIdx.x & 31, part = threadIdx.x >> 5;
  const int i = int(blockIdx.x) * 32 + e;
  constexpr int parts = kFastSortThreads / 32;
  const int per = (int(p.size) + parts - 1) / parts;
  if (i < p.size) {
    const float k = keys[i];
    int n = 0;
    const int j1 = min(int(p.size), (part + 1) * per);
    for (int j = part * per; j < j1; ++j) n += (keys[j] < k) | ((keys[j] == k) & (j < i));
    atomicAdd(&rank[e], n);
  }
  __syncthreads();
  if (part == 0 && i < p.size) {
    const int r = rank[e];
#pragma unroll
    for (int c = 0; c < 11; ++c) p.sorted[11 * r + c] = p.live[11 * i + c];
    p.ordered[r] = p.time[i];
  }
}

__global__ void edge_update_population(EdgePopulation p, const double* moved) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= p.size) return;
  replace_point(p, i);
  if (i < p.w.rows) {
    p.record[int64_t(p.state[0]) * p.w.rows + i] = p.ordered[i];
    p.time[i] = moved[i];
  } else {
    p.time[i] = p.ordered[i];
  }
}

struct EdgeGraph {
  cudaGraph_t root = nullptr;
  cudaGraphExec_t executable = nullptr;
  ~EdgeGraph() {
    if (executable) cudaGraphExecDestroy(executable);
    if (root) cudaGraphDestroy(root);
  }
  cudaError_t launch(EdgePopulation p, EdgeWalk walk, FastConfigF32 cfg, FastLaunch plan,
                     cudaStream_t stream) {
    cudaGraphConditionalHandle condition;
    cudaGraphNode_t start, loop, sort, move, update, check, finish;
    auto append = [](cudaGraph_t graph, cudaGraphNode_t* out, cudaGraphNode_t* parent, void* fn,
                     int grid, int threads, void** params, unsigned bytes = 0) {
      cudaKernelNodeParams spec{};
      spec.func = fn;
      spec.gridDim = dim3(grid);
      spec.blockDim = dim3(threads);
      spec.sharedMemBytes = bytes;
      spec.kernelParams = params;
      return cudaGraphAddKernelNode(out, graph, parent, parent ? 1 : 0, &spec);
    };
    Population plain = p;
    void* args[] = {&p};
    void* update_args[] = {&p, &walk.times};
    void* walk_args[] = {&walk, &cfg};
    const int blocks = int((p.size + 127) / 128), sort_grid = int((p.size + 31) / 32);
    const unsigned keys = unsigned(sizeof(float) * size_t(p.size));
    EDGE_TRY(cudaFuncSetAttribute(edge_order_population, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  int(keys)));
    EDGE_TRY(plan.configure());
    EDGE_TRY(cudaGraphCreate(&root, 0));
    EDGE_TRY(cudaGraphConditionalHandleCreate(&condition, root, 1, cudaGraphCondAssignDefault));
    void* check_args[] = {&plain, &condition};
    EDGE_TRY(append(root, &start, nullptr, (void*)edge_start_population, blocks, 128, args));
    cudaGraphNodeParams node{};
    node.type = cudaGraphNodeTypeConditional;
    node.conditional.handle = condition;
    node.conditional.type = cudaGraphCondTypeWhile;
    node.conditional.size = 1;
#if CUDART_VERSION >= 13000
    EDGE_TRY(cudaGraphAddNode(&loop, root, &start, nullptr, 1, &node));
#else
    EDGE_TRY(cudaGraphAddNode(&loop, root, &start, 1, &node));
#endif
    const auto body = node.conditional.phGraph_out[0];
    EDGE_TRY(append(body, &sort, nullptr, (void*)edge_order_population, sort_grid, kFastSortThreads,
                    args, keys));
    EDGE_TRY(append(body, &move, &sort, plan.fn, plan.groups, plan.threads, walk_args, plan.bytes));
    EDGE_TRY(append(body, &update, &move, (void*)edge_update_population, blocks, 128, update_args));
    EDGE_TRY(append(body, &check, &update, (void*)fast_check_population, 1, kFastCheckThreads,
                    check_args));
    EDGE_TRY(append(root, &finish, &loop, (void*)edge_order_population, sort_grid, kFastSortThreads,
                    args, keys));
    EDGE_TRY(cudaGraphInstantiate(&executable, root, 0));
    EDGE_TRY(cudaGraphLaunch(executable, stream));
    return cudaStreamSynchronize(stream);
  }
};

// The event tables that both entry points share.
struct EdgeTables {
  EdgeBuffers buffers;
  EdgeWalk walk{};
  FastConfigF32 cfg{};
  FastLaunch plan{};

  bool accepts(const double* config, const float* grid, int n, int qnm, float clip) const {
    const float* meta = grid + 12 * 64;
    return n >= 33 && n <= 64 && meta[5] == n && meta[3] == 0 && qnm == ripple_native::qnm_size &&
           config[22] == 0 && config[39] == 0 && config[41] == 0.05 && clip == 0.05f;
  }

  cudaError_t bind(const double* config, const double* box, const float* grid, const float* data,
                   const float* sigma, const float* weights, const float* rd, const float* damp,
                   int n, int rows, float clip, bool paired = false) {
    cfg = build_fast_config(config, box, n, grid + 12 * 64, 2);
    if (!edge_plan<1>(cfg, rows, paired, plan)) return cudaErrorInvalidConfiguration;
    // Neighbouring edges share a lane of the grid. The caller lists the weights by frequency.
    float packed[64] = {};
    for (int e = 0; e < n; ++e) packed[32 * (e % 2) + e / 2] = weights[e];
    EDGE_TRY(cudaStreamCreate(&buffers.stream));
    EDGE_TRY(buffers.load(&walk.config, config, 70));
    EDGE_TRY(buffers.load(&walk.box, box, 24));
    EDGE_TRY(buffers.load(&walk.grid, grid, 4 * 194));
    EDGE_TRY(buffers.load(&walk.data, data, 2 * 778 * 4));
    EDGE_TRY(buffers.load(&walk.sigma, sigma, 2 * 20 * 10));
    EDGE_TRY(buffers.load(&walk.rd, rd, ripple_native::qnm_size));
    EDGE_TRY(buffers.load(&walk.damp, damp, ripple_native::qnm_size));
    EDGE_TRY(buffers.load(&walk.weights, static_cast<const float*>(packed), 64));
    EDGE_TRY(buffers.zeros(&walk.points, 10 * size_t(rows)));
    EDGE_TRY(buffers.zeros(&walk.scores, rows));
    EDGE_TRY(buffers.zeros(&walk.accepted, rows));
    EDGE_TRY(buffers.zeros(&walk.bad, rows));
    EDGE_TRY(buffers.zeros(&walk.times, rows));
    walk.rows = rows;
    walk.sites = 2;
    walk.n = 64;
    walk.nodes = 10;
    walk.stride = 1;
    walk.banded = true;
    walk.clip = clip;
    return cudaSuccess;
  }
};

// Score each row once by proposing the point itself against a threshold of minus infinity.
inline cudaError_t edge_initial(EdgeTables& t, const float* rows, int count, double* times,
                                float* levels, int& status) {
  auto& b = t.buffers;
  float *draws, *floor;
  const std::vector<float> low(size_t(count) + 1, -INFINITY);
  EDGE_TRY(b.load(&t.walk.initial, rows, 10 * size_t(count)));
  EDGE_TRY(b.zeros(&draws, 31 * size_t(count)));
  EDGE_TRY(b.load(const_cast<const float**>(&floor), low.data(), low.size()));
  t.walk.draws = draws;
  t.walk.levels = floor;
  t.walk.cut = floor + count;
  t.walk.steps = 1;
  EDGE_TRY(t.plan.configure());
  void* args[] = {&t.walk, &t.cfg};
  EDGE_TRY(cudaLaunchKernel(t.plan.fn, dim3(t.plan.groups), dim3(t.plan.threads), args, t.plan.bytes,
                            b.stream));
  const auto bad = std::make_unique<bool[]>(count);
  EDGE_TRY(b.fetch(times, t.walk.times, count));
  EDGE_TRY(b.fetch(levels, t.walk.scores, count));
  EDGE_TRY(b.fetch(bad.get(), t.walk.bad, count));
  EDGE_TRY(cudaStreamSynchronize(b.stream));
  status = std::any_of(bad.get(), bad.get() + count, [](bool v) { return v; }) ? 4 : 0;
  return cudaSuccess;
}
#undef EDGE_TRY

static thread_local uint64_t edge_initial_rows = 0, edge_batches = 0;
inline int edge_failure(const char* where, cudaError_t rc) {
  std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(rc));
  return 16;
}
}  // namespace

extern "C" uint64_t selected_initial_rows() { return edge_initial_rows; }
extern "C" uint64_t selected_batches() { return edge_batches; }

extern "C" int selected_initial(const double* config, const double* box, const float* grid,
                                const float* data, const float* sigma, const float* weights,
                                const float* rows, const float* rd, const float* damp, int n,
                                int count, int qnm, float clip, double* result, float* levels) {
  EdgeTables t;
  if (!t.accepts(config, grid, n, qnm, clip) || count < 1 || count > 32768) return 1;
  auto rc = t.bind(config, box, grid, data, sigma, weights, rd, damp, n, count, clip);
  int status = 0;
  if (rc == cudaSuccess) rc = edge_initial(t, rows, count, result, levels, status);
  if (rc != cudaSuccess) return edge_failure("selected_initial", rc);
  if (!status) edge_initial_rows += count;
  return status;
}

static int run_selected_stage(
    bool paired,
    const double* config, const double* box, const float* grid, const float* data,
    const float* sigma, const float* weights, const float* rd, const float* damp,
    const float* start, const float* levels, const double* initial_time,
    const uint32_t* words, const float* scales, int n, int qnm, int size, int k,
    int steps, int limit, double tolerance, float* saved, double* times,
    float* trace, int32_t* counts, double* state) {
  EdgeTables t;
  if (!t.accepts(config, grid, n, qnm, 0.05f) || k < 1 || k > kFastCheckThreads || size < k + 4 ||
      size > 8192 || (size - k) % 2 || limit < 1 || steps < 1)
    return 1;
  const size_t capacity = size_t(k) * limit;
  auto& b = t.buffers;
  auto& w = t.walk;
  EdgePopulation p{};
  const auto run = [&]() -> cudaError_t {
#define EDGE_TRY(expr) do { cudaError_t rc_ = (expr); if (rc_ != cudaSuccess) return rc_; } while (0)
    EDGE_TRY(t.bind(config, box, grid, data, sigma, weights, rd, damp, n, k, 0.05f, paired));
    EDGE_TRY(b.load(&w.initial, start, 10 * size_t(size)));
    EDGE_TRY(b.load(&w.levels, levels, size));
    EDGE_TRY(b.load(&w.words, words, 2));
    EDGE_TRY(b.load(&w.scales, scales, limit));
    EDGE_TRY(b.load(&p.first, initial_time, size));
    EDGE_TRY(b.zeros(&p.live, 11 * size_t(size)));
    EDGE_TRY(b.zeros(&p.sorted, 11 * size_t(size)));
    EDGE_TRY(b.zeros(&p.history, 11 * capacity));
    if (trace) EDGE_TRY(b.zeros(&p.trace, 21 * capacity));
    EDGE_TRY(b.zeros(&p.counts, limit));
    EDGE_TRY(b.zeros(&p.state, 5));
    EDGE_TRY(b.zeros(&p.time, size));
    EDGE_TRY(b.zeros(&p.ordered, size));
    EDGE_TRY(b.zeros(&p.record, capacity));
    w.steps = steps;
    w.pool = p.sorted;
    w.progress = p.state;
    w.pairs = (size - k) / 2;
    w.parent_time = p.ordered;
    p.w = w;
    p.size = size;
    p.limit = limit;
    p.tolerance = tolerance;
    EDGE_TRY(EdgeGraph{}.launch(p, w, t.cfg, t.plan, b.stream));
    EDGE_TRY(b.fetch(state, p.state, 5));
    EDGE_TRY(cudaStreamSynchronize(b.stream));
    // Copy only the batches that ran. The caller reads nothing beyond them.
    const size_t rows = size_t(k) * std::min<size_t>(limit, size_t(state[0]));
    EDGE_TRY(b.fetch(saved, p.history, 11 * rows));
    EDGE_TRY(b.fetch(saved + 11 * capacity, p.sorted, 11 * size_t(size)));
    EDGE_TRY(b.fetch(times, p.record, rows));
    EDGE_TRY(b.fetch(times + capacity, p.ordered, size));
    EDGE_TRY(b.fetch(counts, p.counts, limit));
    if (trace) EDGE_TRY(b.fetch(trace, p.trace, 21 * rows));
    return cudaStreamSynchronize(b.stream);
#undef EDGE_TRY
  };
  const auto rc = run();
  if (rc != cudaSuccess) return edge_failure("selected_stage", rc);
  if (!state[4]) edge_batches += uint64_t(state[0]);
  return 0;
}

#define EDGE_STAGE_ENTRY(name, paired)                                                           \
  extern "C" int name(                                                                           \
      const double* config, const double* box, const float* grid, const float* data,             \
      const float* sigma, const float* weights, const float* rd, const float* damp,              \
      const float* start, const float* levels, const double* initial_time,                       \
      const uint32_t* words, const float* scales, int n, int qnm, int size, int k, int steps,    \
      int limit, double tolerance, float* saved, double* times, float* trace, int32_t* counts,   \
      double* state) {                                                                           \
    return run_selected_stage(paired, config, box, grid, data, sigma, weights, rd, damp, start,  \
                              levels, initial_time, words, scales, n, qnm, size, k, steps,       \
                              limit, tolerance, saved, times, trace, counts, state);             \
  }
// The second form scores the next two moves of each walker together. Its chains are the same.
EDGE_STAGE_ENTRY(selected_stage, false)
EDGE_STAGE_ENTRY(selected_stage_paired, true)
#undef EDGE_STAGE_ENTRY
#endif
