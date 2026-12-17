#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <tuple>
#include <functional>
#include <algorithm>
#include <chrono>
#include <ucontext.h>

#define CUDART_VERSION 12040
#define PP_EMULATED 1
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __constant__
#define __shared__ static
#define __restrict__ __restrict
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct emu_uint3 { unsigned x, y, z; };

inline emu_uint3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return uint4{x, y, z, w}; }
struct alignas(8) uint2 { unsigned x, y; };
inline uint2 make_uint2(unsigned x, unsigned y) { return uint2{x, y}; }
struct alignas(8) float2 { float x, y; };
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline float2 make_float2(float x, float y) { return float2{x, y}; }

inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }

struct __half {
    _Float16 v;
    __half() = default;
};
inline __half __float2half_rn(float f) { __half h; h.v = (_Float16)f; return h; }
inline __half __float2half(float f) { return __float2half_rn(f); }
inline float __half2float(__half h) { return (float)h.v; }
inline unsigned short __half_as_ushort(__half h) { unsigned short u; memcpy(&u, &h.v, sizeof(u)); return u; }

namespace emu {
enum FState { F_RUN, F_WAIT_BLOCK, F_WAIT_WARP, F_DONE };
struct Fiber { ucontext_t ctx; FState st = F_DONE; unsigned tid = 0; };
inline ucontext_t g_sched;
inline std::vector<Fiber> g_fibers;
inline std::vector<std::vector<char>> g_stacks;
inline int g_cur = -1;
inline bool g_in_fiber_mode = false;
inline const std::function<void()>* g_body = nullptr;
inline std::vector<uint64_t> g_xchg;
constexpr size_t STACK = 256 * 1024;

inline unsigned linear_tid() { return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); }
inline void set_tid(unsigned t) {
    threadIdx.x = t % blockDim.x;
    threadIdx.y = (t / blockDim.x) % blockDim.y;
    threadIdx.z = t / (blockDim.x * blockDim.y);
}

inline void fiber_entry() {
    (*g_body)();
    g_fibers[g_cur].st = F_DONE;
    swapcontext(&g_fibers[g_cur].ctx, &g_sched);
}

inline void wait_at(FState kind) {
    if (!g_in_fiber_mode) {
        fprintf(stderr, "emu: barrier in a kernel launched without fibre mode (convert.py detection)\n");
        abort();
    }
    g_fibers[g_cur].st = kind;
    swapcontext(&g_fibers[g_cur].ctx, &g_sched);
}
inline void block_barrier() { wait_at(F_WAIT_BLOCK); }
inline void warp_barrier() { wait_at(F_WAIT_WARP); }

inline unsigned long long g_block_serial = 0;

inline void run_block_fibers(unsigned nthreads, const std::function<void()>& body) {
    ++g_block_serial;
    g_body = &body;
    if (g_fibers.size() < nthreads) g_fibers.resize(nthreads);
    if (g_stacks.size() < nthreads) g_stacks.resize(nthreads);
    for (unsigned t = 0; t < nthreads; ++t) {
        if (g_stacks[t].empty()) g_stacks[t].resize(STACK);
        Fiber& f = g_fibers[t];
        f.st = F_RUN; f.tid = t;
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = g_stacks[t].data();
        f.ctx.uc_stack.ss_size = STACK;
        f.ctx.uc_link = nullptr;
        makecontext(&f.ctx, (void (*)())fiber_entry, 0);
    }
    g_xchg.assign(nthreads, 0);
    g_in_fiber_mode = true;
    const bool rev = getenv("EMU_REVERSE") != nullptr;
    const unsigned n_warps = (nthreads + 31) / 32;
    for (;;) {
        for (unsigned i = 0; i < nthreads; ++i) {
            unsigned t = rev ? nthreads - 1 - i : i;
            if (g_fibers[t].st != F_RUN) continue;
            g_cur = (int)t;
            set_tid(t);
            swapcontext(&g_sched, &g_fibers[t].ctx);
        }
        bool all_done = true;
        for (unsigned t = 0; t < nthreads; ++t) all_done &= (g_fibers[t].st == F_DONE);
        if (all_done) break;
        bool released = false;
        for (unsigned w = 0; w < n_warps; ++w) {
            unsigned a = w * 32, b = std::min(nthreads, a + 32);
            bool any = false, all = true;
            for (unsigned t = a; t < b; ++t) {
                if (g_fibers[t].st == F_DONE) continue;
                any = true;
                all &= (g_fibers[t].st == F_WAIT_WARP);
            }
            if (any && all) {
                for (unsigned t = a; t < b; ++t) if (g_fibers[t].st == F_WAIT_WARP) g_fibers[t].st = F_RUN;
                released = true;
            }
        }
        if (!released) {
            bool all = true;
            for (unsigned t = 0; t < nthreads; ++t)
                if (g_fibers[t].st != F_DONE) all &= (g_fibers[t].st == F_WAIT_BLOCK);
            if (all) {
                for (unsigned t = 0; t < nthreads; ++t) if (g_fibers[t].st == F_WAIT_BLOCK) g_fibers[t].st = F_RUN;
                released = true;
            }
        }
        if (!released) {
            fprintf(stderr, "emu: barrier deadlock in block (%u,%u,%u): threads wait at different barriers\n",
                    blockIdx.x, blockIdx.y, blockIdx.z);
            abort();
        }
    }
    g_in_fiber_mode = false;
    g_cur = -1;
}

inline long long g_launches = 0;

inline void launch_now(bool needs_sync, dim3 grid, dim3 block, const std::function<void()>& body) {
    ++g_launches;
    if (grid.x == 0 || grid.y == 0 || grid.z == 0 || grid.y > 65535 || grid.z > 65535 || block.x == 0 ||
        block.x * block.y * block.z > 1024) {
        fprintf(stderr, "emu: invalid launch configuration grid(%u,%u,%u) block(%u,%u,%u)\n", grid.x, grid.y,
                grid.z, block.x, block.y, block.z);
        abort();
    }
    gridDim = grid;
    blockDim = block;
    unsigned nthreads = block.x * block.y * block.z;
    const bool rev = getenv("EMU_REVERSE") != nullptr;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bxi = 0; bxi < grid.x; ++bxi) {
                unsigned bx = rev ? grid.x - 1 - bxi : bxi;
                blockIdx.x = bx; blockIdx.y = by; blockIdx.z = bz;
                if (needs_sync) run_block_fibers(nthreads, body);
                else if (rev)
                    for (unsigned t = nthreads; t-- > 0;) { set_tid(t); body(); }
                else
                    for (unsigned t = 0; t < nthreads; ++t) { set_tid(t); body(); }
            }
}
}

struct emu_stream {
    bool capturing = false;
    std::vector<std::function<void()>> ops;
};
typedef emu_stream* cudaStream_t;

inline void emu_submit(cudaStream_t s, std::function<void()> op) {
    if (s && s->capturing) s->ops.push_back(std::move(op));
    else op();
}

namespace emu {
inline dim3 to_dim3(dim3 d) { return d; }
inline dim3 to_dim3(int v) { return dim3((unsigned)v); }
inline dim3 to_dim3(unsigned v) { return dim3(v); }
inline dim3 to_dim3(long long v) { return dim3((unsigned)v); }
inline dim3 to_dim3(long v) { return dim3((unsigned)v); }
inline dim3 to_dim3(size_t v) { return dim3((unsigned)v); }
template <class G, class B, class F>
inline void launch(bool needs_sync, G grid, B block, cudaStream_t s, F body) {
    dim3 g = to_dim3(grid), b = to_dim3(block);
    std::function<void()> fn = body;
    emu_submit(s, [needs_sync, g, b, fn]() { launch_now(needs_sync, g, b, fn); });
}
}

inline void __syncthreads() { emu::block_barrier(); }
inline int __syncthreads_or(int pred) {
    unsigned t = emu::linear_tid();
    emu::g_xchg[t] = pred ? 1 : 0;
    emu::block_barrier();
    unsigned n = blockDim.x * blockDim.y * blockDim.z;
    int r = 0;
    for (unsigned i = 0; i < n; ++i)
        if (emu::g_fibers[i].st != emu::F_DONE && emu::g_xchg[i]) r = 1;
    emu::block_barrier();
    return r;
}
inline void __syncwarp(unsigned = 0xffffffffu) { emu::warp_barrier(); }

inline unsigned __ballot_sync(unsigned, int pred) {
    unsigned t = emu::linear_tid();
    emu::g_xchg[t] = pred ? 1 : 0;
    emu::warp_barrier();
    unsigned w = t / 32, r = 0, n = blockDim.x * blockDim.y * blockDim.z;
    for (unsigned l = 0; l < 32; ++l) {
        unsigned i = w * 32 + l;
        if (i < n && emu::g_fibers[i].st != emu::F_DONE && emu::g_xchg[i]) r |= 1u << l;
    }
    emu::warp_barrier();
    return r;
}
template <class T>
inline T emu_shfl(T v, int src) {
    static_assert(sizeof(T) <= 8, "shfl");
    unsigned t = emu::linear_tid();
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(T));
    emu::g_xchg[t] = bits;
    emu::warp_barrier();
    unsigned w = t / 32;
    uint64_t got = emu::g_xchg[w * 32 + (unsigned)(src & 31)];
    emu::warp_barrier();
    T out;
    memcpy(&out, &got, sizeof(T));
    return out;
}
inline int __shfl_sync(unsigned, int v, int src) { return emu_shfl(v, src); }
inline unsigned __shfl_sync(unsigned, unsigned v, int src) { return emu_shfl(v, src); }
inline float __shfl_sync(unsigned, float v, int src) { return emu_shfl(v, src); }
inline unsigned long long __shfl_sync(unsigned, unsigned long long v, int src) { return emu_shfl(v, src); }

inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }

inline int atomicAdd(int* p, int v) { int o = *p; *p = o + v; return o; }
inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p = o + v; return o; }
inline float atomicAdd(float* p, float v) { float o = *p; *p = o + v; return o; }
inline unsigned atomicOr(unsigned* p, unsigned v) { unsigned o = *p; *p = o | v; return o; }
inline int atomicMin(int* p, int v) { int o = *p; *p = std::min(o, v); return o; }
inline int atomicMax(int* p, int v) { int o = *p; *p = std::max(o, v); return o; }
inline int atomicExch(int* p, int v) { int o = *p; *p = v; return o; }

typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
struct emu_event { std::chrono::high_resolution_clock::time_point t; bool recorded = false; };
typedef emu_event* cudaEvent_t;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1, cudaStreamCaptureModeRelaxed = 2 };
constexpr unsigned cudaEventDefault = 0, cudaEventDisableTiming = 2, cudaEventRecordDefault = 0, cudaEventRecordExternal = 1;
constexpr unsigned cudaStreamDefault = 0, cudaStreamNonBlocking = 1;
struct cudaDeviceProp { char name[256]; int major, minor; size_t totalGlobalMem; int multiProcessorCount; };

inline const char* cudaGetErrorString(cudaError_t) { return "emu error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    strcpy(p->name, "CPU emulator");
    p->major = 8; p->minor = 6;
    p->totalGlobalMem = 0;
    const char* sms = getenv("EMU_SMS");
    p->multiProcessorCount = sms ? atoi(sms) : 4;
    return cudaSuccess;
}
inline size_t g_emu_bytes = 0;
template <class T> inline cudaError_t cudaMalloc(T** p, size_t n) {
    void* m = malloc(n ? n : 1);
    if (!m) return 2;
    memset(m, 0xff, n);
    g_emu_bytes += n;
    *p = (T*)m;
    return cudaSuccess;
}
template <class T> inline cudaError_t cudaMallocHost(T** p, size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t st = nullptr) {
    emu_submit(st, [d, s, n]() { memmove(d, s, n); });
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t st = nullptr) {
    emu_submit(st, [d, v, n]() { memset(d, v, n); });
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = new emu_stream(); return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new emu_event(); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return cudaEventCreate(e); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecordWithFlags(cudaEvent_t e, cudaStream_t st = nullptr, unsigned = 0) {
    emu_submit(st, [e]() { e->t = std::chrono::high_resolution_clock::now(); e->recorded = true; });
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t st = nullptr) { return cudaEventRecordWithFlags(e, st, 0); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    if (!a->recorded || !b->recorded) { fprintf(stderr, "emu: cudaEventElapsedTime on an event never recorded\n"); abort(); }
    *ms = (float)std::chrono::duration<double, std::milli>(b->t - a->t).count();
    return cudaSuccess;
}

struct emu_graph { std::vector<std::function<void()>> ops; };
typedef emu_graph* cudaGraph_t;
typedef emu_graph* cudaGraphExec_t;
typedef void* cudaGraphNode_t;
inline long long g_graph_launches = 0;
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
    if (!s || s->capturing) { fprintf(stderr, "emu: bad cudaStreamBeginCapture\n"); abort(); }
    s->capturing = true;
    s->ops.clear();
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    if (!s || !s->capturing) { fprintf(stderr, "emu: bad cudaStreamEndCapture\n"); abort(); }
    *g = new emu_graph{std::move(s->ops)};
    s->ops.clear();
    s->capturing = false;
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* x, cudaGraph_t g, unsigned long long = 0) {
    *x = new emu_graph{g->ops};
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* x, cudaGraph_t g, cudaGraphNode_t*, char*, size_t) {
    return cudaGraphInstantiateWithFlags(x, g, 0);
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t x, cudaStream_t s) {
    emu_submit(s, [x]() { ++g_graph_launches; for (auto& op : x->ops) op(); });
    return cudaSuccess;
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t x) { delete x; return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; return cudaSuccess; }
