#pragma once
#include "../emu_cuda.h"
#include <type_traits>
#include <vector>

namespace nvcuda {
namespace wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment {
    static constexpr int rows = std::is_same<Use, matrix_b>::value ? K : M;
    static constexpr int cols = std::is_same<Use, matrix_a>::value ? K : N;
    static constexpr int num_elements = rows * cols;
    T x[rows * cols];
};

template <class Use, int M, int N, int K, class T, class L, class V>
inline void fill_fragment(fragment<Use, M, N, K, T, L>& f, V v) {
    for (int i = 0; i < f.num_elements; ++i) f.x[i] = (T)v;
}
template <class Use, int M, int N, int K, class T, class L>
inline void load_matrix_sync(fragment<Use, M, N, K, T, L>& f, const T* p, unsigned ldm) {
    static_assert(std::is_same<L, row_major>::value, "emulated WMMA: row_major fragments only");
    for (int r = 0; r < f.rows; ++r)
        for (int c = 0; c < f.cols; ++c) f.x[r * f.cols + c] = p[(size_t)r * ldm + c];
}
inline float to_f(__half h) { return __half2float(h); }
inline float to_f(float v) { return v; }
struct MmaEntry { std::vector<float> in; std::vector<float> out; };
inline std::vector<std::vector<MmaEntry>> g_mma_cache;
inline std::vector<unsigned> g_mma_calls;
inline unsigned long long g_mma_serial = ~0ULL;

template <int M, int N, int K, class TA, class TB, class LA, class LB>
inline void mma_sync(fragment<accumulator, M, N, K, float>& d, const fragment<matrix_a, M, N, K, TA, LA>& a,
                     const fragment<matrix_b, M, N, K, TB, LB>& b, const fragment<accumulator, M, N, K, float>& c) {
    const unsigned nthreads = blockDim.x * blockDim.y * blockDim.z;
    if (g_mma_serial != emu::g_block_serial) {
        g_mma_serial = emu::g_block_serial;
        g_mma_cache.assign((nthreads + 31) / 32, {});
        g_mma_calls.assign(nthreads, 0);
    }
    const unsigned t = emu::linear_tid();
    const unsigned call = g_mma_calls[t]++;
    std::vector<float> in;
    in.reserve(M * K + K * N + M * N);
    for (int i = 0; i < M * K; ++i) in.push_back(to_f(a.x[i]));
    for (int i = 0; i < K * N; ++i) in.push_back(to_f(b.x[i]));
    for (int i = 0; i < M * N; ++i) in.push_back(c.x[i]);
    std::vector<MmaEntry>& wc = g_mma_cache[t / 32];
    if (call < wc.size() && wc[call].in == in) {
        for (int i = 0; i < M * N; ++i) d.x[i] = wc[call].out[i];
        return;
    }
    std::vector<float> out(M * N);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = c.x[i * N + j];
            for (int k = 0; k < K; ++k) acc += to_f(a.x[i * K + k]) * to_f(b.x[k * N + j]);
            out[i * N + j] = acc;
        }
    for (int i = 0; i < M * N; ++i) d.x[i] = out[i];
    if (call >= wc.size()) wc.resize(call + 1);
    wc[call].in = std::move(in);
    wc[call].out = std::move(out);
}
template <int M, int N, int K>
inline void store_matrix_sync(float* p, const fragment<accumulator, M, N, K, float>& f, unsigned ldm, layout_t layout) {
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            if (layout == mem_row_major) p[(size_t)r * ldm + c] = f.x[r * N + c];
            else p[(size_t)c * ldm + r] = f.x[r * N + c];
        }
}
}
}
