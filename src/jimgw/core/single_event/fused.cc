// Dense aligned likelihood and three conditional derivatives in one pass.
// A block owns 256 frequencies. XLA sums its four outputs across blocks.
#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef JIM_TRACE_FAST_PLAN
#include <cstdio>
#endif
#include <cstring>
#include <vector>
#include "xla/ffi/api/ffi.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LOCAL __device__
#else
#define LOCAL inline
#endif

namespace {
namespace ffi = xla::ffi;
using Matrix = ffi::BufferR2<ffi::F64>;
using Network = ffi::BufferR3<ffi::F64>;
using Scalar = ffi::BufferR0<ffi::F64>;
constexpr int width = 256;
struct Totals {
  double logl, chirp, time, distance;
  LOCAL void add(const Totals& b) {
    logl += b.logl;
    chirp += b.chirp;
    time += b.time;
    distance += b.distance;
  }
};

LOCAL Totals sample(const double* wave, const double* network,
                    const double* response, double ratio,
                    int64_t n, int64_t detectors, int64_t i) {
  const double omega = 6.2831853071795864769 * wave[i];
  const double amp = wave[n+i], phi = wave[2*n+i];
  const double da = wave[3*n+i], dp = wave[4*n+i];
  Totals result{};
  for (int64_t j=0; j<detectors; ++j) {
    const double* beam = response + 3*j;
    const double* data = network + 3*j*n;
    const double angle = phi - omega * beam[2];
    const double c = cos(angle), s = sin(angle);
    const double u = c * beam[0] - s * beam[1];
    const double v = s * beam[0] + c * beam[1];
    const double w = data[2*n+i];
    const double dot = data[i]*u + data[n+i]*v;
    const double power = amp * (u*u + v*v);
    // Quadrature projection gives dL/dphase for both chirp and time.
    const double phase = w * amp * (data[n+i]*u - data[i]*v);
    const double radial = w * (dot - power);
    result.logl += w * amp * (dot - 0.5*power);
    result.chirp += da * radial + dp * phase;
    result.time -= omega * phase;
    result.distance -= amp * radial / ratio;
  }
  return result;
}

LOCAL void store(double* out, const Totals& t) {
  out[0]=t.logl; out[1]=t.chirp; out[2]=t.time; out[3]=t.distance;
}

#ifdef __CUDACC__
__global__ void blocks(const double* wave, const double* data, const double* beam,
                       const double* ratio, int64_t n, int64_t detectors, double* out) {
  __shared__ Totals rows[width];
  const int lane = threadIdx.x;
  const int64_t index = int64_t(blockIdx.x)*width + lane;
  rows[lane] = index<n ? sample(wave,data,beam,*ratio,n,detectors,index) : Totals{};
  __syncthreads();
  for (int stride=width/2; stride>0; stride/=2) {
    if (lane<stride) rows[lane].add(rows[lane+stride]);
    __syncthreads();
  }
  if (lane==0) store(out + 4*blockIdx.x, rows[0]);
}
#endif

ffi::Error reduce(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Matrix wave, Network data, Matrix beam, Scalar ratio, ffi::Result<Matrix> out) {
  const int64_t n=wave.dimensions()[1], k=data.dimensions()[0];
  const int64_t count=(n+width-1)/width;
  if (n<1 || k<1 || wave.dimensions()[0]!=5 || data.dimensions()[1]!=3 ||
      data.dimensions()[2]!=n || beam.dimensions()[0]!=k || beam.dimensions()[1]!=3 ||
      out->dimensions()[0]!=count || out->dimensions()[1]!=4)
    return ffi::Error::InvalidArgument("Inconsistent aligned likelihood dimensions");
#ifdef __CUDACC__
  blocks<<<count,width,0,stream>>>(wave.typed_data(),data.typed_data(),beam.typed_data(),
                                  ratio.typed_data(),n,k,out->typed_data());
  const auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t b=0;b<count;++b) {
    Totals t{};
    for (int64_t i=b*width;i<n && i<(b+1)*width;++i)
      t.add(sample(wave.typed_data(),data.typed_data(),beam.typed_data(),
                   *ratio.typed_data(),n,k,i));
    store(out->typed_data()+4*b,t);
  }
#endif
  return ffi::Error::Success();
}
}  // namespace

#ifdef __CUDACC__
#define BINDING ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
#else
#define BINDING ffi::Ffi::Bind()
#endif
XLA_FFI_DEFINE_HANDLER_SYMBOL(aligned_reduce, reduce,
    BINDING.Arg<Matrix>().Arg<Network>().Arg<Matrix>().Arg<Scalar>().Ret<Matrix>());

// Retain the frequency axis for phase and calibration marginalization.
namespace {
LOCAL void product(const double* h, const double* network, double* out,
                   int64_t n, int64_t i) {
  const double a = h[i], b = h[n+i], w = network[2*n+i];
  const double x = network[i], y = network[n+i];
  out[i] = w * (x*a + y*b);
  out[n+i] = w * (x*b - y*a);
  out[2*n+i] = w * (a*a + b*b);
}

#ifdef __CUDACC__
__global__ void products_kernel(const double* h, const double* network,
                                double* out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x)*width + threadIdx.x;
  if (i<n) product(h,network,out,n,i);
}
#endif

ffi::Error products(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Matrix h, Matrix network, ffi::Result<Matrix> out) {
  const int64_t n = h.dimensions()[1];
  if (n<1 || h.dimensions()[0]!=2 || network.dimensions()[0]!=3 ||
      network.dimensions()[1]!=n || out->dimensions()[0]!=3 ||
      out->dimensions()[1]!=n)
    return ffi::Error::InvalidArgument("Inconsistent detector products");
#ifdef __CUDACC__
  products_kernel<<<(n+width-1)/width,width,0,stream>>>(
      h.typed_data(),network.typed_data(),out->typed_data(),n);
  auto status = cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
  for (int64_t i=0;i<n;++i)
    product(h.typed_data(),network.typed_data(),out->typed_data(),n,i);
#endif
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(detector_products, products,
    BINDING.Arg<Matrix>().Arg<Matrix>().Ret<Matrix>());

// One vmap axis. expand_dims supplies a singleton row for shared operands.
namespace {
using Rows = ffi::Buffer<ffi::F64>;

LOCAL void row_product(const double* h, const double* data, double* out,
                       int64_t n, int64_t row, int64_t i,
                       int64_t h_stride, int64_t data_stride) {
  product(h + row*h_stride, data + row*data_stride, out + row*3*n, n, i);
}

#ifdef __CUDACC__
__global__ void batched_products_kernel(const double* h, const double* data,
                                       double* out, int64_t n, int64_t h_stride,
                                       int64_t data_stride) {
  const int64_t i = int64_t(blockIdx.x)*width + threadIdx.x;
  if (i<n) row_product(h, data, out, n, blockIdx.y, i, h_stride, data_stride);
}
#endif

ffi::Error batched_products(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Rows h, Rows data, ffi::Result<Rows> out) {
  const auto x=h.dimensions(), y=data.dimensions(), z=out->dimensions();
  const auto rank=z.size();
  if ((rank!=2 && rank!=3) || x.size()!=rank || y.size()!=rank)
    return ffi::Error::InvalidArgument("Expected one optional product batch axis");
  const int64_t rows=rank==3 ? z[0] : 1, n=z[rank-1];
  if (rows<1 || rows>65535 || n<1 || x[rank-1]!=n || y[rank-1]!=n ||
      x[rank-2]!=2 || y[rank-2]!=3 || z[rank-2]!=3 ||
      (rank==3 && ((x[0]!=1 && x[0]!=rows) || (y[0]!=1 && y[0]!=rows))))
    return ffi::Error::InvalidArgument("Inconsistent batched detector products");
  const int64_t hs=rank==3 && x[0]==1 ? 0 : 2*n;
  const int64_t ds=rank==3 && y[0]==1 ? 0 : 3*n;
#ifdef __CUDACC__
  const dim3 grid((n+width-1)/width, rows);
  batched_products_kernel<<<grid,width,0,stream>>>(
      h.typed_data(),data.typed_data(),out->typed_data(),n,hs,ds);
  auto status = cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
  for (int64_t row=0;row<rows;++row)
    for (int64_t i=0;i<n;++i)
      row_product(h.typed_data(),data.typed_data(),out->typed_data(),n,row,i,hs,ds);
#endif
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(batched_detector_products, batched_products,
    BINDING.Arg<Rows>().Arg<Rows>().Ret<Rows>());

#ifdef __CUDACC__
// Only the opt-in symbol advertises capture. For fixed shapes the handler
// enqueues one grid on the supplied stream, without allocation or synchronization.
XLA_FFI_DEFINE_HANDLER_SYMBOL(graph_detector_products, batched_products,
    BINDING.Arg<Rows>().Arg<Rows>().Ret<Rows>(),
    {ffi::Traits::kCmdBufferCompatible});
#endif

namespace {
using ComplexRows = ffi::Buffer<ffi::C128>;
struct Product { double re, im, power; };
struct DirectBuffers {
  const double *h, *data, *weight;
  double *match, *power;
  int64_t n, hs, ds, ws;

  LOCAL Product apply(int64_t row, int64_t i) const {
    // XLA C128 uses adjacent real and imaginary doubles.
    const auto j = row*n + i;
    const auto u = 2*(row*hs + i), v = 2*(row*ds + i);
    const double a = h[u], b = h[u+1], x = data[v], y = data[v+1];
    const double w = weight[row*ws+i];
    Product p{w * (x*a + y*b), w * (x*b - y*a), w * (a*a + b*b)};
    match[2*j] = p.re;
    match[2*j+1] = p.im;
    power[j] = p.power;
    return p;
  }
};

#ifdef __CUDACC__
__global__ void direct_products_kernel(DirectBuffers buffers) {
  const int64_t i = int64_t(blockIdx.x)*width + threadIdx.x;
  if (i<buffers.n) buffers.apply(blockIdx.y, i);
}

__device__ Product warp_sum(Product p) {
  for (int step=16; step>0; step/=2) {
    p.re += __shfl_down_sync(0xffffffff, p.re, step);
    p.im += __shfl_down_sync(0xffffffff, p.im, step);
    p.power += __shfl_down_sync(0xffffffff, p.power, step);
  }
  return p;
}

__global__ void reduced_products_kernel(DirectBuffers buffers, double* partials) {
  static_assert(width == 256);
  __shared__ Product sums[width/32];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int64_t i = int64_t(blockIdx.x)*width + threadIdx.x;
  // All lanes participate, including zero-padded lanes in the last block.
  Product p = i<buffers.n ? buffers.apply(blockIdx.y, i) : Product{};
  p = warp_sum(p);
  if (!lane) sums[warp] = p;
  __syncthreads();
  if (!warp) {
    p = warp_sum(lane<width/32 ? sums[lane] : Product{});
    if (!lane) {
      auto out = partials + 3*(int64_t(blockIdx.y)*gridDim.x + blockIdx.x);
      out[0]=p.re; out[1]=p.im; out[2]=p.power;
    }
  }
}
#endif

ffi::Error launch_products(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    ComplexRows h, ComplexRows data, Rows weight,
    ffi::Result<ComplexRows> match, ffi::Result<Rows> power, const Rows* partials) {
  const auto shape = match->dimensions();
  const auto rank = shape.size();
  if (rank!=1 && rank!=2)
    return ffi::Error::InvalidArgument("Expected one optional product batch axis");
  const int64_t rows = rank==2 ? shape[0] : 1, n = shape[rank-1];
  auto valid = [&](auto dims) {
    return dims.size()==rank && dims[rank-1]==n &&
        (rank==1 || dims[0]==1 || dims[0]==rows);
  };
  if (rows<1 || rows>65535 || n<1 || !valid(h.dimensions()) ||
      !valid(data.dimensions()) || !valid(weight.dimensions()) ||
      !valid(power->dimensions()) || power->dimensions()[0]!=shape[0])
    return ffi::Error::InvalidArgument("Inconsistent direct detector products");
  const int64_t blocks = (n+width-1)/width;
  if (partials) {
    const auto dims = partials->dimensions();
    if (dims.size()!=rank+1 || dims[rank]!=3 || dims[rank-1]!=blocks ||
        (rank==2 && dims[0]!=rows))
      return ffi::Error::InvalidArgument("Inconsistent product partials");
  }
  auto stride = [&](auto x) { return rank==2 && x.dimensions()[0]==1 ? 0 : n; };
  DirectBuffers buf{static_cast<const double*>(h.untyped_data()),
                    static_cast<const double*>(data.untyped_data()), weight.typed_data(),
                    static_cast<double*>(match->untyped_data()), power->typed_data(),
                    n, stride(h), stride(data), stride(weight)};
#ifdef __CUDACC__
  const dim3 grid((n+width-1)/width, rows);
  if (partials)
    reduced_products_kernel<<<grid,width,0,stream>>>(buf,partials->typed_data());
  else
    direct_products_kernel<<<grid,width,0,stream>>>(buf);
  auto status = cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
  for (int64_t row=0;row<rows;++row)
    for (int64_t i=0;i<n;++i) {
      const auto p = buf.apply(row,i);
      if (partials) {
        auto out = partials->typed_data() + 3*(row*blocks+i/width);
        if (i%width==0) out[0]=out[1]=out[2]=0;
        out[0]+=p.re; out[1]+=p.im; out[2]+=p.power;
      }
    }
#endif
  return ffi::Error::Success();
}

ffi::Error reduced_products(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    ComplexRows h, ComplexRows data, Rows weight,
    ffi::Result<ComplexRows> match, ffi::Result<Rows> power, ffi::Result<Rows> partials) {
  return launch_products(
#ifdef __CUDACC__
      stream,
#endif
      h, data, weight, match, power, &*partials);
}

ffi::Error direct_products(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    ComplexRows h, ComplexRows data, Rows weight,
    ffi::Result<ComplexRows> match, ffi::Result<Rows> power) {
  return launch_products(
#ifdef __CUDACC__
      stream,
#endif
      h, data, weight, match, power, nullptr);
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(direct_detector_products, direct_products,
    BINDING.Arg<ComplexRows>().Arg<ComplexRows>().Arg<Rows>()
        .Ret<ComplexRows>().Ret<Rows>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(reduced_detector_products, reduced_products,
    BINDING.Arg<ComplexRows>().Arg<ComplexRows>().Arg<Rows>()
        .Ret<ComplexRows>().Ret<Rows>().Ret<Rows>());

// One walker per row. All walkers share the detector's interpolation moments.
// Each column accumulates either a complex match or a packed Gram entry.
namespace {
struct BinTables {
  const double *ratio, *match, *diag, *cross;
  double *z, *gram;
  int64_t n, k, packed;
};

LOCAL void contract_tile(BinTables b, int64_t row, int64_t col,
                         const double* r, int64_t start, int64_t count) {
  if (col < b.k) {
    double re = 0, im = 0;
    for (int64_t i=0; i<count; ++i) {
      const double* m = b.match + 2*((start+i)*b.k+col);
      re += r[2*i]*m[0] - r[2*i+1]*m[1];
      im += r[2*i]*m[1] + r[2*i+1]*m[0];
    }
    double* out = b.z + 2*(row*b.k+col);
    out[0] = start ? out[0]+re : re;
    out[1] = start ? out[1]+im : im;
  } else {
    col -= b.k;
    double sum = 0;
    for (int64_t i=0; i<count; ++i) {
      const double x = r[2*i], y = r[2*i+1];
      sum += (x*x+y*y)*b.diag[(start+i)*b.packed+col];
      if (start+i+1<b.n)
        sum += (x*r[2*i+2]+y*r[2*i+3])*b.cross[(start+i)*b.packed+col];
    }
    double* out = b.gram + row*b.packed+col;
    *out = start ? *out+sum : sum;
  }
}

LOCAL void bin_column(BinTables b, int64_t row, int64_t col) {
  contract_tile(b,row,col,b.ratio+2*row*b.n,0,b.n);
}

#ifdef __CUDACC__
__global__ void bin_kernel(BinTables b) {
  const int64_t col = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (col<b.k+b.packed) bin_column(b,blockIdx.y,col);
}
#endif

ffi::Error contract_bins(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    ComplexRows ratio, ComplexRows match, Rows diag, Rows cross,
    ffi::Result<ComplexRows> z, ffi::Result<Rows> gram) {
  const auto shape = ratio.dimensions();
  const auto rank = shape.size();
  if ((rank!=1 && rank!=2) || z->dimensions().size()!=rank)
    return ffi::Error::InvalidArgument("Expected one optional walker axis");
  const int64_t rows = rank==2 ? shape[0] : 1;
  const int64_t n = shape[rank-1], k = z->dimensions()[rank-1];
  if (rows<1 || rows>65535 || n<2 || k<1 || k>65535)
    return ffi::Error::InvalidArgument("Invalid bin dimensions");
  const int64_t packed = k*(k+1)/2;
  auto table = [&](auto d, int64_t count, int64_t cols) {
    return d.size()==rank+1 && (rank==1 || d[0]==1) &&
           d[rank-1]==count && d[rank]==cols;
  };
  auto output = [&](auto d, int64_t cols) {
    return d.size()==rank && (rank==1 || d[0]==rows) && d[rank-1]==cols;
  };
  if (!table(match.dimensions(),n,k) || !table(diag.dimensions(),n,packed) ||
      !table(cross.dimensions(),n-1,packed) || !output(z->dimensions(),k) ||
      !output(gram->dimensions(),packed))
    return ffi::Error::InvalidArgument("Expected shared interpolation tables");
  BinTables b{static_cast<const double*>(ratio.untyped_data()),
              static_cast<const double*>(match.untyped_data()),
              diag.typed_data(), cross.typed_data(),
              static_cast<double*>(z->untyped_data()), gram->typed_data(), n,k,packed};
#ifdef __CUDACC__
  dim3 grid((k+packed+width-1)/width,rows);
  bin_kernel<<<grid,width,0,stream>>>(b);
  auto status = cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for if(rows>1)
#endif
  for (int64_t row=0; row<rows; ++row)
    for (int64_t col=0; col<k+packed; ++col) bin_column(b,row,col);
#endif
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(binned_moments, contract_bins,
    BINDING.Arg<ComplexRows>().Arg<ComplexRows>().Arg<Rows>().Arg<Rows>()
        .Ret<ComplexRows>().Ret<Rows>());

// Synthesize a detector strain and contract its ratio without materializing
// either array in global memory. The extra node covers the inter-tile edge.
namespace {
struct Mode {
  const double *frequency, *ref, *amp, *phase, *beam;
  int64_t amp_stride, phase_stride, beam_stride;
};

LOCAL void synthesize(Mode m, int64_t row, int64_t i, double* out) {
  const double re=m.ref[2*i], im=m.ref[2*i+1];
  const double scale=fmax(fabs(re),fabs(im));
  if (scale==0) {
    out[0]=out[1]=0;
    return;
  }
  const double* b=m.beam+row*m.beam_stride;
  const double angle=m.phase[row*m.phase_stride+i] -
      6.2831853071795864769*m.frequency[i]*b[2];
  const double c=cos(angle), s=sin(angle);
  const double x=c*b[0]-s*b[1], y=c*b[1]+s*b[0];
  const double u=re/scale, v=im/scale;
  const double a=(m.amp[row*m.amp_stride+i]/scale)/(u*u+v*v);
  out[0]=a*(x*u+y*v);
  out[1]=a*(y*u-x*v);
}

#ifdef __CUDACC__
__global__ void projected_kernel(Mode m, BinTables t) {
  __shared__ double tile[2*(width+1)];
  const int64_t row=blockIdx.y, lane=threadIdx.x;
  const int64_t col=blockIdx.x*width+lane;
#else
void projected_row(Mode m, BinTables t, int64_t row) {
  double tile[2*(width+1)];
#endif
  const int64_t columns=t.k+t.packed;
  for (int64_t start=0;start<t.n;start+=width) {
    const int64_t count=t.n-start<width ? t.n-start : width;
#ifdef __CUDACC__
    if (lane<count) synthesize(m,row,start+lane,tile+2*lane);
    if (!lane && start+count<t.n) synthesize(m,row,start+count,tile+2*count);
    __syncthreads();
    if (col<columns) {
#else
    for (int64_t j=0;j<count+(start+count<t.n);++j)
      synthesize(m,row,start+j,tile+2*j);
    for (int64_t col=0;col<columns;++col) {
#endif
      contract_tile(t,row,col,tile,start,count);
    }
#ifdef __CUDACC__
    __syncthreads();
#endif
  }
}

ffi::Error project_bins(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Rows freq, ComplexRows ref, Rows amp, Rows phase, Rows beam,
    ComplexRows match, Rows diag, Rows cross,
    ffi::Result<ComplexRows> z, ffi::Result<Rows> gram) {
  const auto shape=z->dimensions();
  const auto rank=shape.size();
  if ((rank!=1 && rank!=2) || freq.dimensions().size()!=rank)
    return ffi::Error::InvalidArgument("Expected one optional walker axis");
  const int64_t rows=rank==2 ? shape[0] : 1;
  const int64_t k=shape[rank-1], n=freq.dimensions()[rank-1];
  if (rows<1 || rows>65535 || n<2 || k<1 || k>65535)
    return ffi::Error::InvalidArgument("Invalid projection dimensions");
  const int64_t packed=k*(k+1)/2;
  auto vector=[&](auto d,int64_t length,int64_t batch) {
    return d.size()==rank && d[rank-1]==length && (rank==1 || d[0]==batch);
  };
  auto stride=[&](Rows a,int64_t length) -> int64_t {
    if (vector(a.dimensions(),length,1)) return 0;
    return vector(a.dimensions(),length,rows) ? length : -1;
  };
  auto table=[&](auto d,int64_t length,int64_t cols) {
    return d.size()==rank+1 && (rank==1 || d[0]==1) &&
           d[rank-1]==length && d[rank]==cols;
  };
  Mode m{freq.typed_data(),static_cast<const double*>(ref.untyped_data()),
         amp.typed_data(),phase.typed_data(),beam.typed_data(),
         stride(amp,n),stride(phase,n),stride(beam,3)};
  if (m.amp_stride<0 || m.phase_stride<0 || m.beam_stride<0 ||
      !vector(freq.dimensions(),n,1) || !vector(ref.dimensions(),n,1) ||
      !table(match.dimensions(),n,k) || !table(diag.dimensions(),n,packed) ||
      !table(cross.dimensions(),n-1,packed) || !vector(gram->dimensions(),packed,rows))
    return ffi::Error::InvalidArgument("Inconsistent projection inputs");
  BinTables t{nullptr,static_cast<const double*>(match.untyped_data()),
              diag.typed_data(),cross.typed_data(),
              static_cast<double*>(z->untyped_data()),gram->typed_data(),n,k,packed};
#ifdef __CUDACC__
  dim3 grid((k+packed+width-1)/width,rows);
  projected_kernel<<<grid,width,0,stream>>>(m,t);
  auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for if(rows>1)
#endif
  for (int64_t row=0;row<rows;++row) projected_row(m,t,row);
#endif
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(projected_moments, project_bins,
    BINDING.Arg<Rows>().Arg<ComplexRows>().Arg<Rows>().Arg<Rows>().Arg<Rows>()
        .Arg<ComplexRows>().Arg<Rows>().Arg<Rows>().Ret<ComplexRows>().Ret<Rows>());

#ifdef RIPPLE_ALIGNED
#include "aligned_native.h"
#endif

// Each row accepts the previous score and prepares the next safe evaluation.
// Keep the original open unit box and strict likelihood contour.
namespace {
using Points = ffi::BufferR2<ffi::F32>;
using Scores = ffi::BufferR1<ffi::F32>;
using Mask = ffi::BufferR1<ffi::PRED>;
using Cut = ffi::BufferR0<ffi::F32>;
using Active = ffi::BufferR2<ffi::PRED>;

struct Transition {
  const float *points, *values, *trial, *levels;
  const bool *inside;
  const float *cut, *diff, *gamma, *jitter;
  const bool *active;
  float *next, *scores, *candidate;
  bool *valid, *accepted, *bad;
  int64_t dim;
};

LOCAL void advance_walker(Transition t, int64_t row) {
  const float level = t.levels[row];
#ifdef __CUDACC__
  const bool finite = isfinite(level);
#else
  const bool finite = std::isfinite(level);
#endif
  const bool take = t.inside[row] && finite && level > *t.cut;
  t.accepted[row] = take;
  t.bad[row] = !finite && !(level < 0);
  t.scores[row] = take ? level : t.values[row];
  const float* selected = take ? t.trial : t.points;
  const int64_t offset = row*t.dim;
  bool valid = true;
  for (int64_t j=offset; j<offset+t.dim; ++j) {
    const float x = selected[j];
    // A separate multiply and add can change the next contour crossing.
    const float delta = fmaf(t.gamma[row], t.diff[j], t.jitter[j]);
    const float u = x+(t.active[j] ? delta : 0.0f);
    t.next[j] = x;
    t.candidate[j] = u;
    valid = valid && u>0 && u<1;
  }
  t.valid[row] = valid;
  if (!valid)
    for (int64_t j=offset; j<offset+t.dim; ++j) t.candidate[j] = selected[j];
}

#ifdef __CUDACC__
__global__ void advance_walkers(Transition t, int64_t rows) {
  const int64_t row = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (row<rows) advance_walker(t,row);
}
#endif

ffi::Error transition(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Points points, Scores values, Points trial, Scores levels, Mask inside,
    Cut cut, Points diff, Scores gamma, Points jitter, Active active, ffi::Result<Points> next, ffi::Result<Scores> scores,
    ffi::Result<Points> candidate, ffi::Result<Mask> valid,
    ffi::Result<Mask> accepted, ffi::Result<Mask> bad) {
  const auto rows = points.dimensions()[0], dim = points.dimensions()[1];
  auto matrix = [&](Points p) {
    return p.dimensions()[0]==rows && p.dimensions()[1]==dim;
  };
  if (rows<1 || rows>2147483647 || dim<1 || dim>2147483647 ||
      !matrix(jitter) || gamma.dimensions()[0]!=rows ||
      active.dimensions()[0]!=rows || active.dimensions()[1]!=dim ||
      !matrix(trial) || !matrix(diff) || !matrix(*next) || !matrix(*candidate) ||
      values.dimensions()[0]!=rows || levels.dimensions()[0]!=rows ||
      inside.dimensions()[0]!=rows || scores->dimensions()[0]!=rows ||
      valid->dimensions()[0]!=rows || accepted->dimensions()[0]!=rows ||
      bad->dimensions()[0]!=rows)
    return ffi::Error::InvalidArgument("Inconsistent walker buffers");
  Transition t{points.typed_data(),values.typed_data(),trial.typed_data(),
               levels.typed_data(),inside.typed_data(),cut.typed_data(),diff.typed_data(),
               gamma.typed_data(),jitter.typed_data(),active.typed_data(),
               next->typed_data(),scores->typed_data(),candidate->typed_data(),
               valid->typed_data(),accepted->typed_data(),bad->typed_data(),dim};
#ifdef __CUDACC__
  advance_walkers<<<(rows+width-1)/width,width,0,stream>>>(t,rows);
  const auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
  for (int64_t row=0; row<rows; ++row) advance_walker(t,row);
#endif
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(de_transition, transition,
    BINDING.Arg<Points>().Arg<Scores>().Arg<Points>().Arg<Scores>().Arg<Mask>()
        .Arg<Cut>().Arg<Points>().Arg<Scores>().Arg<Points>().Arg<Active>().Ret<Points>().Ret<Scores>().Ret<Points>()
        .Ret<Mask>().Ret<Mask>().Ret<Mask>());

#include "aligned_density.h"

#ifdef RIPPLE_ALIGNED
#ifdef __CUDACC__
#include "aligned_exact.h"
#else
#include "aligned_exact_cpu.h"
#endif
#include "aligned_walk.h"
#include "aligned_stage.h"
#endif
