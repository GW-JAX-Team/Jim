// Includes code adapted from gw-speed-limit (arXiv:2612.28780). See NOTICE.md.
// Native paired differential evolution. Each iteration reads one stable
// snapshot of the live set. The likelihood and move code live in aligned_walk.h.
#pragma once
#include <algorithm>
#include <numeric>
#include <vector>
#if defined(__CUDACC__) && defined(JIM_FAST_WALKS)
#include <atomic>
// Count successful graph attachments, not graph iterations or direct initial scores.
static std::atomic<int> parallel_phase_nodes{0};
extern "C" int aligned_parallel_phase_nodes() {
  return parallel_phase_nodes.load(std::memory_order_relaxed);
}
static std::atomic<int> parallel_pair_nodes{0};
extern "C" int aligned_parallel_pair_nodes() {
  return parallel_pair_nodes.load(std::memory_order_relaxed);
}

// Keep the launch shape and function in the same specialization.
template<int C>
static FastLaunch parallel_plan(const FastConfigF32& cfg, int rows) {
  auto plan = fast_plan<5, false, 2, 2, C, true>(cfg, rows);
  plan.fn = reinterpret_cast<void*>(fast_constrained_walk<5,false,2,2,C,true,true>);
  return plan;
}

// Inspect the attached node while its graph is still private to this call.
// This counts graph construction. It cannot count iterations of a device loop.
template<int C>
static cudaError_t check_parallel_node(cudaGraphNode_t node, const FastConfigF32& cfg, int rows) {
  cudaKernelNodeParams actual{};
  const auto status = cudaGraphKernelNodeGetParams(node, &actual);
  if (status != cudaSuccess) return status;
  const auto threads = 32u * (5*C+1);
  if (actual.func != reinterpret_cast<void*>(fast_constrained_walk<5,false,2,2,C,true,true>) ||
      actual.gridDim.x != (unsigned(rows)+4)/5 || actual.gridDim.y != 1 || actual.gridDim.z != 1 ||
      actual.blockDim.x != threads || actual.blockDim.y != 1 || actual.blockDim.z != 1 ||
      actual.sharedMemBytes != fast_group_bytes<5,2,C>(cfg.places,false,cfg.shared_basis))
    return cudaErrorInvalidConfiguration;
  parallel_phase_nodes.fetch_add(1, std::memory_order_relaxed);
  if constexpr (C == 3) parallel_pair_nodes.fetch_add(1, std::memory_order_relaxed);
  return cudaSuccess;
}
#endif
namespace {
struct Population {
  Walk w;
  float *live,*sorted,*history,*trace;
  int32_t* counts;
  double* state;  // completed batches, log mass, log integral, remaining, failed
  int64_t size,limit;
  double tolerance;
};

LOCAL void initialize_stage(Population p,int64_t i) {
  for (int j=0;j<10;++j) p.live[11*i+j]=p.w.initial[10*i+j];
  // Direct FFI callers bypass initialization checks. Give invalid rows a
  // stable rank before sorting and flag the first batch below.
  const float level=p.w.levels[i];
  p.live[11*i+10]=density_finite(level) ? level : -INFINITY;
  if (!i) {
    p.state[0]=p.state[1]=p.state[4]=0;
    p.state[2]=-INFINITY;
    p.state[3]=INFINITY;
  }
}

// Rank ties by their original index, including repeated surviving parents.
LOCAL void rank_point(Population p,int64_t i) {
  const float value=p.live[11*i+10];
  int64_t rank=0;
  for (int64_t j=0;j<p.size;++j) {
    const float other=p.live[11*j+10];
    rank+=other<value || (other==value && j<i);
  }
  for (int j=0;j<11;++j) p.sorted[11*rank+j]=p.live[11*i+j];
}

LOCAL void replace_point(Population p,int64_t i) {
  const auto k=p.w.rows;
  const int it=int(p.state[0]);
  const float* old=p.sorted+11*i;
  float* next=p.live+11*i;
  if (i>=k) {
    for (int j=0;j<11;++j) next[j]=old[j];
    return;
  }
  float* saved=p.history+11*(it*k+i);
  for (int j=0;j<11;++j) saved[j]=old[j];
  for (int j=0;j<10;++j) next[j]=p.w.points[10*i+j];
  next[10]=p.w.scores[i];
  if (p.trace) {
    const float* parent=parent_of(p.w,i);
    float* log=p.trace+21*(it*k+i);
    for (int j=0;j<10;++j) {
      log[j]=parent[j];
      log[10+j]=next[j];
    }
    log[20]=float(p.w.accepted[i]);
  }
}

LOCAL double add_logs(double a,double b) {
  if (a==-INFINITY) return b;
  if (b==-INFINITY) return a;
  return fmax(a,b)+log1p(exp(-fabs(a-b)));
}

LOCAL bool conclude_batch(Population p) {
  const int it=int(p.state[0]);
  double mass=p.state[1], integral=p.state[2];
  // Nonfinite initial levels sort first, including ties at -infinity.
  bool invalid=!density_finite(p.sorted[10]);
  int count=0;
  for (int64_t i=0;i<p.w.rows;++i) {
    const double change=-1./double(p.size-i);
    integral=add_logs(integral,p.sorted[11*i+10]+mass+log(-expm1(change)));
    mass+=change;
    count+=p.w.accepted[i];
    invalid=invalid || p.w.bad[i];
  }
  double peak=-INFINITY,total=0;
  for (int64_t i=0;i<p.size;++i) peak=fmax(peak,double(p.live[11*i+10]));
  for (int64_t i=0;i<p.size;++i) total+=exp(double(p.live[11*i+10])-peak);
  const double delta=add_logs(0.,mass+peak+log(total/p.size)-integral);
  invalid=invalid || !count || !density_finite(delta);
  p.counts[it]=count;
  p.state[0]=it+1; p.state[1]=mass; p.state[2]=integral;
  p.state[3]=delta; p.state[4]=invalid;
  return !invalid && it+1<p.limit && delta>p.tolerance;
}

#ifdef __CUDACC__
#if CUDART_VERSION >= 12040
__global__ void start_population(Population p) {
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if (i<p.size) initialize_stage(p,i);
}
__global__ void order_population(Population p) {
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if (i<p.size) rank_point(p,i);
}
__global__ void update_population(Population p) {
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if (i<p.size) replace_point(p,i);
}
__global__ void check_population(Population p,cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle,conclude_batch(p) ? 1u : 0u);
}

#ifdef JIM_FAST_WALKS
constexpr int kFastSortThreads = 256;
constexpr int kFastCheckThreads = 1024;

__global__ void __launch_bounds__(kFastSortThreads) fast_order_population(Population p) {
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
  }
}

__device__ double stage_block_sum(double x, double* sh) {
#pragma unroll
  for (int o = 16; o > 0; o /= 2) x += __shfl_xor_sync(0xffffffffu, x, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = x;
  __syncthreads();
  double s = 0.0;
  for (int w = 0; w < int(blockDim.x) / 32; ++w) s += sh[w];
  __syncthreads();
  return s;
}

__device__ double stage_block_max(double x, double* sh) {
#pragma unroll
  for (int o = 16; o > 0; o /= 2) x = fmax(x, __shfl_xor_sync(0xffffffffu, x, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = x;
  __syncthreads();
  double s = -INFINITY;
  for (int w = 0; w < int(blockDim.x) / 32; ++w) s = fmax(s, sh[w]);
  __syncthreads();
  return s;
}

__global__ void __launch_bounds__(kFastCheckThreads)
    fast_check_population(Population p, cudaGraphConditionalHandle handle) {
  __shared__ double sh[kFastCheckThreads / 32];
  __shared__ double scan[kFastCheckThreads];
  __shared__ int count_sh[kFastCheckThreads / 32];
  __shared__ int bad_sh[kFastCheckThreads / 32];
  const int tid = threadIdx.x;
  const int it = int(p.state[0]);
  const int N = int(p.size), K = int(p.w.rows);
  const double mass0 = p.state[1], integral0 = p.state[2];

  // Dead points inclusive prefix scan of -1 / (N - j).
  const double dlx = tid < K ? (-1.0 / double(N - tid)) : 0.0;
  scan[tid] = dlx;
  __syncthreads();
  for (int o = 1; o < kFastCheckThreads; o <<= 1) {
    const double v = tid >= o ? scan[tid - o] : 0.0;
    __syncthreads();
    scan[tid] += v;
    __syncthreads();
  }
  const double before = scan[tid] - dlx;
  const double mass_next = mass0 + scan[K - 1];
  const double term =
      tid < K ? (double(p.sorted[11 * tid + 10]) + mass0 + before + log(-expm1(dlx))) : -INFINITY;
  const double top_term = stage_block_max(fmax(term, integral0), sh);
  double integral_next = -INFINITY;
  if (top_term > -INFINITY) {
    const double sum = stage_block_sum(tid < K ? exp(term - top_term) : 0.0, sh) +
                       exp(integral0 - top_term);
    integral_next = top_term + log(sum);
  }

  // Accepted move count and bad flags.
  int my_count = tid < K ? int(p.w.accepted[tid]) : 0;
  int my_bad = (tid < K && p.w.bad[tid]) ? 1 : 0;
#pragma unroll
  for (int o = 16; o > 0; o /= 2) {
    my_count += __shfl_xor_sync(0xffffffffu, my_count, o);
    my_bad |= __shfl_xor_sync(0xffffffffu, my_bad, o);
  }
  if ((tid & 31) == 0) {
    count_sh[tid >> 5] = my_count;
    bad_sh[tid >> 5] = my_bad;
  }
  __syncthreads();

  // Live set remaining evidence estimate.
  double my_peak = -INFINITY;
  for (int i = tid; i < N; i += blockDim.x) my_peak = fmax(my_peak, double(p.live[11 * i + 10]));
  const double peak = stage_block_max(my_peak, sh);
  double my_tot = 0.0;
  for (int i = tid; i < N; i += blockDim.x) my_tot += exp(double(p.live[11 * i + 10]) - peak);
  const double total = stage_block_sum(my_tot, sh);

  if (tid == 0) {
    int count = 0;
    bool invalid = !density_finite(p.sorted[10]);
    for (int w = 0; w < kFastCheckThreads / 32; ++w) {
      count += count_sh[w];
      invalid = invalid || (bad_sh[w] != 0);
    }
    const double delta = add_logs(0.0, mass_next + peak + log(total / double(N)) - integral_next);
    invalid = invalid || !count || !density_finite(delta);
    p.counts[it] = count;
    p.state[0] = it + 1;
    p.state[1] = mass_next;
    p.state[2] = integral_next;
    p.state[3] = delta;
    p.state[4] = invalid;
    const bool go = !invalid && (it + 1 < p.limit) && (delta > p.tolerance);
    cudaGraphSetConditional(handle, go ? 1u : 0u);
  }
}
#endif  // JIM_FAST_WALKS

struct StageGraph {
  cudaGraph_t root=nullptr;
  cudaGraphExec_t executable=nullptr;
  ~StageGraph() {
    if (executable) cudaGraphExecDestroy(executable);
    if (root) cudaGraphDestroy(root);
  }
  cudaError_t launch(Population p,
#ifdef JIM_FAST_WALKS
                     FastConfigF32 cfg,
#endif
                     cudaStream_t stream) {
    cudaGraphConditionalHandle condition;
    cudaGraphNode_t start,loop,sort,walk,update,check,finish;
    void* args[]={&p,&condition};
#ifdef JIM_FAST_WALKS
    void* walk_args[]={&p.w,&cfg};
#else
    void* walk_args[]={&p.w};
#endif
    const int blocks=(p.size+127)/128;
    auto append=[](cudaGraph_t graph,cudaGraphNode_t* output,cudaGraphNode_t* parent,
                   void* fn,int grid,int threads,void** params,unsigned smem=0) {
      cudaKernelNodeParams spec{};
      spec.func=fn; spec.gridDim=dim3(grid); spec.blockDim=dim3(threads);
      spec.sharedMemBytes=smem;
      spec.kernelParams=params;
      return cudaGraphAddKernelNode(output,graph,parent,parent ? 1 : 0,&spec);
    };
#define STAGE_TRY(expr) do {cudaError_t rc=(expr); if (rc!=cudaSuccess) return rc;} while (0)
    STAGE_TRY(cudaGraphCreate(&root,0));
    STAGE_TRY(cudaGraphConditionalHandleCreate(&condition,root,1,cudaGraphCondAssignDefault));
    STAGE_TRY(append(root,&start,nullptr,(void*)start_population,blocks,128,args));
    cudaGraphNodeParams node{};
    node.type=cudaGraphNodeTypeConditional;
    node.conditional.handle=condition;
    node.conditional.type=cudaGraphCondTypeWhile;
    node.conditional.size=1;
#if CUDART_VERSION >= 13000
    STAGE_TRY(cudaGraphAddNode(&loop,root,&start,nullptr,1,&node));
#else
    STAGE_TRY(cudaGraphAddNode(&loop,root,&start,1,&node));
#endif
    const auto body=node.conditional.phGraph_out[0];
#ifdef JIM_FAST_WALKS
    const bool fast_sort = sizeof(float) * size_t(p.size) <= 48 * 1024;
    void* sort_fn = fast_sort ? (void*)fast_order_population : (void*)order_population;
    const int sort_grid = fast_sort ? int((p.size + 31) / 32) : blocks;
    const int sort_threads = fast_sort ? kFastSortThreads : 128;
    const unsigned sort_smem = fast_sort ? unsigned(sizeof(float) * size_t(p.size)) : 0u;
    if (fast_sort)
      STAGE_TRY(cudaFuncSetAttribute(fast_order_population,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, int(sort_smem)));
    STAGE_TRY(append(body,&sort,nullptr,sort_fn,sort_grid,sort_threads,args,sort_smem));

    const int rows = int(p.w.rows);
    if (p.w.fit && !parallel_phase_supported(cfg, p.w.fit))
      return cudaErrorInvalidConfiguration;
    const auto launch = !p.w.fit ? fast_launch(cfg,rows,p.w.speculative,false) :
                        p.w.speculative ? parallel_plan<3>(cfg,rows) : parallel_plan<1>(cfg,rows);
    STAGE_TRY(launch.configure());
    STAGE_TRY(append(body,&walk,&sort,launch.fn,launch.groups,launch.threads,
                     walk_args,launch.bytes));
    if (p.w.fit) {
      if (p.w.speculative) {
        STAGE_TRY(check_parallel_node<3>(walk,cfg,rows));
      } else {
        STAGE_TRY(check_parallel_node<1>(walk,cfg,rows));
      }
    }
    STAGE_TRY(append(body,&update,&walk,(void*)update_population,blocks,128,args));
    if (p.w.rows <= kFastCheckThreads) {
      STAGE_TRY(append(body,&check,&update,(void*)fast_check_population,1,kFastCheckThreads,args));
    } else {
      STAGE_TRY(append(body,&check,&update,(void*)check_population,1,1,args));
    }
    STAGE_TRY(append(root,&finish,&loop,sort_fn,sort_grid,sort_threads,args,sort_smem));
#else
    STAGE_TRY(append(body,&sort,nullptr,(void*)order_population,blocks,128,args));
#ifdef JIM_PIPELINED_WALKS
    const bool small=p.w.n<=64;
    void* fn=small ? (void*)constrained_walk<5> : (void*)constrained_walk<3>;
    const int groups=small ? Pipeline<5>::blocks(p.w.rows) : Pipeline<3>::blocks(p.w.rows);
    const int threads=small ? Pipeline<5>::threads : Pipeline<3>::threads;
    STAGE_TRY(append(body,&walk,&sort,fn,groups,threads,walk_args));
#elif defined(JIM_GROUPED_WALKS)
    void* fn=p.w.speculative ? (void*)constrained_walk<3> : (void*)constrained_walk<1>;
    const int groups=p.w.speculative ? WalkLayout<3>::blocks(p.w.rows) : WalkLayout<1>::blocks(p.w.rows);
    const int threads=p.w.speculative ? WalkLayout<3>::threads : WalkLayout<1>::threads;
    STAGE_TRY(append(body,&walk,&sort,fn,groups,threads,walk_args));
#else
    STAGE_TRY(append(body,&walk,&sort,(void*)constrained_walk,p.w.rows,128,walk_args));
#endif
    STAGE_TRY(append(body,&update,&walk,(void*)update_population,blocks,128,args));
    STAGE_TRY(append(body,&check,&update,(void*)check_population,1,1,args));
    STAGE_TRY(append(root,&finish,&loop,(void*)order_population,blocks,128,args));
#endif  // JIM_FAST_WALKS
    STAGE_TRY(cudaGraphInstantiate(&executable,root,0));
    return cudaGraphLaunch(executable,stream);
#undef STAGE_TRY
  }
};
#endif
#endif

using SeedWords=ffi::BufferR1<ffi::U32>;
ffi::Error stage_call(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Points start,Scores values,SeedWords key,Scores scales,Vector config,Vector box,
    WalkGrid grid,WalkData data,WalkSigma sigma,WalkQnm rd,WalkQnm damp,
    int64_t steps,double tolerance,
    ffi::Result<Points> live,ffi::Result<Points> sorted,ffi::Result<Draws> history,
    ffi::Result<Counts> counts,ffi::Result<Draws> trace,ffi::Result<Vector> state,
    ffi::Result<Points> points,ffi::Result<Scores> scores,ffi::Result<Counts> accepted,
    ffi::Result<Mask> bad,ffi::Result<Matrix> work) {
  const auto size=start.dimensions()[0], rows=points->dimensions()[0], limit=scales.dimensions()[0];
  const auto sites=sigma.dimensions()[0], nodes=sigma.dimensions()[2], n=walk_edges(grid);
  if (rows<1 || rows>65535 || size<rows+4 || size>2147483647 || (size-rows)%2 ||
      limit<1 || limit>2147483647 || !(tolerance>0) || !std::isfinite(tolerance) ||
      steps<1 || steps>2147483647/rows || steps>16777216 ||
      n<2 || n>2147483647 || sites<1 || sites>3 || nodes<1 || nodes>256)
    return ffi::Error::InvalidArgument("Invalid native stage size or schedule");
  const auto k=nodes+1, packed=gram_size(nodes,sigma.dimensions()[1]==20);
#if defined(JIM_PIPELINED_WALKS) || defined(JIM_FAST_WALKS)
  const int64_t stride=1;
#if defined(JIM_FAST_WALKS) && !defined(__CUDACC__)
  if (!valid_fast_cpu_shift(config,box,sites) || work->dimensions()[1]!=stride)
    return ffi::Error::InvalidArgument("Invalid fast CPU shift or candidate count");
#elif defined(JIM_FAST_WALKS)
  if (fit_size(box.dimensions()[0])<0)
    return ffi::Error::InvalidArgument("Invalid fast CUDA time shift");
#else
  if (fit_size(box.dimensions()[0])!=0 || work->dimensions()[1]!=stride)
    return ffi::Error::InvalidArgument("Pipeline requires one candidate and a chirp shift");
#endif
#else
  const auto stride=4*n+2*k+packed+sites*nodes*(3*nodes+11);
#endif
  const auto h=history->dimensions(), t=trace->dimensions();
  if (start.dimensions()[1]!=10 || values.dimensions()[0]!=size || key.dimensions()[0]!=2 ||
      config.dimensions()[0]!=44+13*sites || fit_size(box.dimensions()[0])<0 ||
      data.dimensions()[0]!=sites || !valid_walk_data(data,n,nodes,sigma.dimensions()[1]==20) ||
      (sigma.dimensions()[1]!=2 && (sigma.dimensions()[1]!=20 || nodes<5)) || rd.dimensions()[0]!=ripple_native::qnm_size ||
      damp.dimensions()[0]!=ripple_native::qnm_size || points->dimensions()[1]!=10 ||
      scores->dimensions()[0]!=rows || accepted->dimensions()[0]!=rows ||
      bad->dimensions()[0]!=rows || work->dimensions()[0]!=rows || (work->dimensions()[1]!=stride && work->dimensions()[1]!=3*stride) ||
      live->dimensions()[0]!=size || live->dimensions()[1]!=11 ||
      sorted->dimensions()[0]!=size || sorted->dimensions()[1]!=11 ||
      h[0]!=limit || h[1]!=rows || h[2]!=11 || counts->dimensions()[0]!=limit ||
      (t[0]!=limit && t[0]!=1) || t[1]!=rows || t[2]!=21 || state->dimensions()[0]!=5)
    return ffi::Error::InvalidArgument("Inconsistent native stage buffers");
  Walk w{start.typed_data(),values.typed_data(),nullptr,nullptr,config.typed_data(),box.typed_data(),
         grid.typed_data(),data.typed_data(),sigma.typed_data(),rd.typed_data(),damp.typed_data(),
         points->typed_data(),scores->typed_data(),accepted->typed_data(),bad->typed_data(),
         work->typed_data(),rows,steps,sites,n,nodes,stride,fit_size(box.dimensions()[0]),
         sorted->typed_data(),scales.typed_data(),state->typed_data(),key.typed_data(),(size-rows)/2};
  w.banded=sigma.dimensions()[1]==20;
  w.speculative=work->dimensions()[1]==3*stride;
#if defined(__CUDACC__) && !defined(JIM_GROUPED_WALKS) && !defined(JIM_FAST_WALKS)
  if (w.speculative) return ffi::Error::InvalidArgument("Lookahead needs grouped CUDA");
#endif
  Population p{w,live->typed_data(),sorted->typed_data(),history->typed_data(),
               t[0]==limit ? trace->typed_data() : nullptr,counts->typed_data(),
               state->typed_data(),size,limit,tolerance};
#ifdef JIM_FAST_WALKS
  const FastConfigF32 cfg=load_fast_config(
#ifdef __CUDACC__
      stream,
#endif
      config,box,grid,data,n);
  if (cfg.places!=n || cfg.n_edges<2 || cfg.n_edges>fast_edge_limit(sites))
    return ffi::Error::InvalidArgument("Inconsistent fast stage grid metadata or time shift");
  if (w.speculative && !fast_pair_supported(cfg, steps))
    return ffi::Error::InvalidArgument("Fast lookahead requires a two-site BBH grid of 33 to 64 edges");
#endif
#ifdef __CUDACC__
#if CUDART_VERSION >= 12040
  auto rc=cudaMemsetAsync(p.history,0,history->size_bytes(),stream);
  if (rc==cudaSuccess) rc=cudaMemsetAsync(p.counts,0,counts->size_bytes(),stream);
  if (rc==cudaSuccess) rc=cudaMemsetAsync(trace->typed_data(),0,trace->size_bytes(),stream);
#ifdef JIM_FAST_WALKS
  if (rc==cudaSuccess) rc=StageGraph{}.launch(p,cfg,stream);
#else
  if (rc==cudaSuccess) rc=StageGraph{}.launch(p,stream);
#endif
  if (rc!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(rc));
#else
  return ffi::Error::InvalidArgument("The native stage requires CUDA 12.4 or newer");
#endif
#else
  std::fill_n(p.history,history->element_count(),0.f);
  std::fill_n(p.counts,limit,0);
  std::fill_n(trace->typed_data(),trace->element_count(),0.f);
  for (int64_t i=0;i<size;++i) initialize_stage(p,i);
  std::vector<int64_t> order(size);
  auto sort_live=[&] {
    std::iota(order.begin(),order.end(),int64_t(0));
    std::stable_sort(order.begin(),order.end(),[&](int64_t a,int64_t b) {
      return p.live[11*a+10]<p.live[11*b+10];
    });
    for (int64_t i=0;i<size;++i)
      std::copy_n(p.live+11*order[i],11,p.sorted+11*i);
  };
#ifdef JIM_FAST_WALKS
  const FastCpuTables tab=build_fast_cpu_tables(cfg,grid.typed_data(),data.typed_data(),sigma.typed_data());
#endif
  do {
    sort_live();
#ifdef JIM_FAST_WALKS
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1)
#endif
    for (int64_t row=0;row<rows;++row)
      fast_cpu_walk_row(w,cfg,tab,rd.typed_data(),damp.typed_data(),row);
#else
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int64_t row=0;row<rows;++row) constrained_walk(w,row);
#endif
    for (int64_t i=0;i<size;++i) replace_point(p,i);
  } while (conclude_batch(p));
  sort_live();
#endif
  return ffi::Error::Success();
}
}  // namespace
#ifdef JIM_FAST_WALKS
#define JIM_STAGE_HANDLER aligned_stage_fast
#elif defined(JIM_CONCURRENT_WALKS)
#define JIM_STAGE_HANDLER aligned_stage_concurrent
#elif defined(JIM_FACTORED_WALKS)
#define JIM_STAGE_HANDLER aligned_stage_factored
#elif defined(JIM_WINDOWED_WALKS)
#define JIM_STAGE_HANDLER aligned_stage_windowed
#elif defined(JIM_PIPELINED_WALKS)
#define JIM_STAGE_HANDLER aligned_stage_pipeline
#elif defined(JIM_SPLIT_COLUMNS)
#define JIM_STAGE_HANDLER aligned_stage_split
#else
#define JIM_STAGE_HANDLER aligned_stage
#endif
XLA_FFI_DEFINE_HANDLER_SYMBOL(JIM_STAGE_HANDLER,stage_call,
    BINDING.Arg<Points>().Arg<Scores>().Arg<SeedWords>().Arg<Scores>().Arg<Vector>().Arg<Vector>()
        .Arg<WalkGrid>().Arg<WalkData>().Arg<WalkSigma>().Arg<WalkQnm>().Arg<WalkQnm>()
        .Attr<int64_t>("steps").Attr<double>("tolerance")
        .Ret<Points>().Ret<Points>().Ret<Draws>().Ret<Counts>().Ret<Draws>().Ret<Vector>()
        .Ret<Points>().Ret<Scores>().Ret<Counts>().Ret<Mask>().Ret<Matrix>());
#undef JIM_STAGE_HANDLER
#include "cuda_edge_stage.h"
