// Shared vocabulary on top of the CUDA C++ runtime API (cuda::stream, cuda::launch, cuda::buffer, ..).
// Errors are reported as cuda::cuda_error.
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#include <cuda/algorithm>
#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>
#include <cuda/warp>
#include <cuda_runtime.h>

inline constexpr int DEVICE = 0;  // everything runs on one GPU

// for the few C API calls without a cuda:: counterpart (graphs, stack limit, free memory)
inline void check(cudaError_t e, const char* what,
                  cuda::std::source_location loc = cuda::std::source_location::current()) {
  if (e != cudaSuccess) throw cuda::cuda_error(e, what, nullptr, loc);
}

inline void set_stack_limit(size_t bytes) { check(cudaDeviceSetLimit(cudaLimitStackSize, bytes), "stack limit"); }

struct MemInfo { size_t free, total; };
inline MemInfo mem_info() {
  MemInfo m;
  check(cudaMemGetInfo(&m.free, &m.total), "memory info");
  return m;
}

__host__ __device__ constexpr int cdiv(long a, long b) { return (int)cuda::ceil_div(a, b); }

// n blocks of THREADS threads (cuda::distribute<THREADS>(n) is the same for n threads in total)
template <int THREADS, class... Options>
constexpr auto blocks(int n, const Options&... options) {
  return cuda::make_config(cuda::block_dims<THREADS>(), cuda::grid_dims(n), options...);
}

// launch option: BYTES of dynamic shared memory (may exceed the 48 KB every GPU guarantees)
template <size_t BYTES>
constexpr auto shared_bytes() {
  return cuda::dynamic_shared_memory<char[BYTES]>(cuda::non_portable);
}

// ------------------------------------------------------------------ copies
// cuda::copy_bytes may read the source in any order by default; these state what each direction needs.

// n elements in stream order; asynchronous (dst, if on the host, is valid after a sync)
template <class T>
void copy(cuda::stream_ref s, const T* src, size_t n, std::type_identity_t<T>* dst) {
  cuda::copy_bytes(s, cuda::std::span<const T>(src, n), cuda::std::span<T>(dst, n),
                   {.src_access_order = cuda::source_access_order::stream});
}
// host -> device; src may be reused or destroyed as soon as this returns
template <class T>
void upload(cuda::stream_ref s, const T* src, size_t n, std::type_identity_t<T>* dst) {
  cuda::copy_bytes(s, cuda::std::span<const T>(src, n), cuda::std::span<T>(dst, n),
                   {.src_access_order = cuda::source_access_order::during_api_call});
}
template <class T>
void upload(cuda::stream_ref s, const std::vector<T>& src, std::type_identity_t<T>* dst) {
  upload(s, src.data(), src.size(), dst);
}
// device -> host; waits for the stream
template <class T>
void download(cuda::stream_ref s, const T* src, size_t n, std::type_identity_t<T>* dst) {
  copy(s, src, n, dst);
  s.sync();
}
template <class T>
std::vector<T> download(cuda::stream_ref s, const T* src, size_t n) {
  std::vector<T> h(n);
  download(s, src, n, h.data());
  return h;
}
template <class T>
T read(cuda::stream_ref s, const T* src) {
  T v;
  download(s, src, 1, &v);
  return v;
}

template <class T>
void fill(cuda::stream_ref s, T* p, size_t n, unsigned char byte) {
  cuda::fill_bytes(s, cuda::std::span<T>(p, n), byte);
}

// ------------------------------------------------------------------ memory

// Owns device allocations that are handed out as raw pointers, for the structs of pointers the kernels
// take by value. Allocation and release are ordered on the stream, which must outlive this object.
class DeviceMemory {
  cuda::stream_ref s_{cuda::invalid_stream};
  std::vector<cuda::device_buffer<std::byte>> bufs_;

 public:
  DeviceMemory() = default;
  explicit DeviceMemory(cuda::stream_ref s) : s_(s) {}

  template <class T>
  T* alloc(size_t n) {  // uninitialised; null if n == 0
    if (n == 0) return nullptr;
    bufs_.push_back(cuda::make_device_buffer<std::byte>(s_, DEVICE, n * sizeof(T), cuda::no_init));
    return reinterpret_cast<T*>(bufs_.back().data());
  }
  template <class T>
  T* alloc(size_t n, unsigned char byte) {
    T* p = alloc<T>(n);
    if (n) fill(s_, p, n, byte);
    return p;
  }
};

// pinned host memory, visible to the device; the host may use it at once
template <class T>
class PinnedArray {
  using Buffer = decltype(cuda::make_pinned_buffer<T>(std::declval<cuda::stream_ref>(), size_t{}, cuda::no_init));
  Buffer b_;

 public:
  PinnedArray(cuda::stream_ref s, size_t n) : b_(cuda::make_pinned_buffer<T>(s, n, cuda::no_init)) {
    s.sync();  // the allocation is stream-ordered
  }
  T* data() { return b_.data(); }
  T& operator[](size_t i) { return b_.data()[i]; }
};

template <class T>
auto device_array(cuda::stream_ref s, size_t n) {
  return cuda::make_device_buffer<T>(s, DEVICE, n, cuda::no_init);
}

// ------------------------------------------------------------------ graphs (C API: cuda:: has none)

class GraphExec {
  struct Destroy {
    void operator()(cudaGraphExec_t g) const { cudaGraphExecDestroy(g); }
  };
  std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, Destroy> g_;

 public:
  GraphExec() = default;
  explicit GraphExec(cudaGraphExec_t g) : g_(g) {}
  void launch(cuda::stream_ref s) const { check(cudaGraphLaunch(g_.get(), s.get()), "graph launch"); }
};

// record what f launches on s, without running it
template <class F>
GraphExec capture_graph(cuda::stream_ref s, F&& f) {
  check(cudaStreamBeginCapture(s.get(), cudaStreamCaptureModeThreadLocal), "graph capture");
  f();
  cudaGraph_t g;
  check(cudaStreamEndCapture(s.get(), &g), "graph capture");
  cudaGraphExec_t x;
  const cudaError_t e = cudaGraphInstantiate(&x, g, 0);
  cudaGraphDestroy(g);
  check(e, "graph instantiation");
  return GraphExec(x);
}

// ------------------------------------------------------------------ device side

// Thread index in a block; all blocks here are one-dimensional. gpu_thread.rank_as(block) is the same
// number computed from all three dimensions: with it a training step takes 6% longer.
__device__ __forceinline__ int block_thread() { return (int)cuda::gpu_thread.index(cuda::block).x; }

template <class T>
__device__ __forceinline__ auto device_atomic(T& x) {
  return cuda::atomic_ref<T, cuda::thread_scope_device>(x);
}
// for a variable in shared memory
template <class T>
__device__ __forceinline__ auto block_atomic(T& x) {
  return cuda::atomic_ref<T, cuda::thread_scope_block>(x);
}
// counters and sums: no ordering of other accesses implied
template <class T>
__device__ __forceinline__ T fetch_add(T& x, std::type_identity_t<T> v) {
  return device_atomic(x).fetch_add(v, cuda::memory_order_relaxed);
}
__device__ __forceinline__ void device_fence(cuda::memory_order order) {
  cuda::atomic_thread_fence(order, cuda::thread_scope_device);
}
