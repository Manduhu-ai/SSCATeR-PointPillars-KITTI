#pragma once
#include "params.cuh"
#include "scan.cuh"
#include <mma.h>

struct ActGroup {
    std::string name;
    int n_sites = 0;
    int* d_cnt = nullptr;
    const uint8_t* d_src = nullptr;
    uint8_t* d_act = nullptr;
    int* d_tog = nullptr;

    void alloc(const std::string& nm, int n, bool with_cnt) {
        name = nm; n_sites = n;
        if (with_cnt) CUDA_CHECK(cudaMalloc(&d_cnt, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act, (size_t)n));
        CUDA_CHECK(cudaMalloc(&d_tog, (size_t)n * sizeof(int)));
    }
    void reset(cudaStream_t st, bool all_active = false) {
        if (d_cnt) CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, (size_t)n_sites * sizeof(int), st));
        CUDA_CHECK(cudaMemsetAsync(d_act, all_active ? 1 : 0, (size_t)n_sites, st));
        CUDA_CHECK(cudaMemsetAsync(d_tog, 0xff, (size_t)n_sites * sizeof(int), st));
    }
    void free_all() {
        if (d_cnt) CUDA_CHECK(cudaFree(d_cnt));
        if (d_act) CUDA_CHECK(cudaFree(d_act));
        if (d_tog) CUDA_CHECK(cudaFree(d_tog));
        d_cnt = nullptr; d_act = nullptr; d_tog = nullptr;
    }
};

struct SparseLevel {
    std::string name;
    int nx = 0, ny = 0, n_sites = 0, C = 0;
    float* d_z = nullptr;
    bool owns_z = true;
    float* d_a = nullptr;
    uint8_t* d_touched = nullptr;
    int count_idx = -1;

    int n_slices = 1;
    ActGroup* groups[3] = {nullptr, nullptr, nullptr};
    bool owner[3] = {false, false, false};
    bool identity = false;
    float* d_bn_s = nullptr;
    float* d_bn_t = nullptr;
    bool owns_bn = true;
    std::vector<float> h_bn_s, h_bn_t;

    void alloc(const std::string& nm, int nx_, int ny_, int C_, bool with_state) {
        name = nm; nx = nx_; ny = ny_; n_sites = nx * ny; C = C_;
        CUDA_CHECK(cudaMalloc(&d_z, (size_t)n_sites * C * sizeof(float)));
        if (with_state) {
            CUDA_CHECK(cudaMalloc(&d_a, (size_t)n_sites * C * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_touched, (size_t)n_sites));
            CUDA_CHECK(cudaMalloc(&d_bn_s, (size_t)C * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_bn_t, (size_t)C * sizeof(float)));
        }
    }
    void alloc_shadow(const SparseLevel& src, const std::string& nm) {
        name = nm; nx = src.nx; ny = src.ny; n_sites = src.n_sites; C = src.C;
        d_z = src.d_z; owns_z = false;
        CUDA_CHECK(cudaMalloc(&d_a, (size_t)n_sites * C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_touched, (size_t)n_sites));
        d_bn_s = src.d_bn_s; d_bn_t = src.d_bn_t; owns_bn = false;
        identity = src.identity;
    }
    void reset(cudaStream_t st, bool mark_all = false) {
        if (owns_z) CUDA_CHECK(cudaMemsetAsync(d_z, 0, (size_t)n_sites * C * sizeof(float), st));
        if (d_a) CUDA_CHECK(cudaMemsetAsync(d_a, 0, (size_t)n_sites * C * sizeof(float), st));
        if (d_touched) CUDA_CHECK(cudaMemsetAsync(d_touched, mark_all ? 1 : 0, (size_t)n_sites, st));
    }
    void upload_bn() {
        CUDA_CHECK(cudaMemcpy(d_bn_s, h_bn_s.data(), C * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bn_t, h_bn_t.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    }
    size_t bytes() const {
        size_t b = owns_z ? (size_t)n_sites * C * sizeof(float) : 0;
        if (d_a) b += (size_t)n_sites * (C * sizeof(float) + 1);
        return b;
    }
    void free_all() {
        if (d_z && owns_z) CUDA_CHECK(cudaFree(d_z));
        if (d_a) CUDA_CHECK(cudaFree(d_a));
        if (d_touched) CUDA_CHECK(cudaFree(d_touched));
        if (owns_bn) {
            if (d_bn_s) CUDA_CHECK(cudaFree(d_bn_s));
            if (d_bn_t) CUDA_CHECK(cudaFree(d_bn_t));
        }
        d_z = d_a = d_bn_s = d_bn_t = nullptr; d_touched = nullptr;
    }
};

enum ScatterMode : int {
    SCATTER_NEW_GROUP = 0,
    SCATTER_SUBM = 1,
    SCATTER_HEAD = 2,
};

struct SparseConvLayer {
    std::string name;
    int K = 3, S = 1, P = 1;
    bool transposed = false;
    int Cin = 0, Cout = 0;
    SparseLevel* in = nullptr;
    SparseLevel* out = nullptr;
    int out_ch_off = 0;
    int mode = SCATTER_SUBM;
    ActGroup* out_group = nullptr;
    uint8_t* touched2 = nullptr;
    std::vector<float> h_W;
    float* d_Wt = nullptr;
    __half* d_Wh = nullptr;
    int Npad = 0;

    int taps() const { return K * K; }
    int N() const { return K * K * Cout; }
    void upload(bool fp16) {
        const int n = N();
        std::vector<float> wt((size_t)Cin * n);
        for (int j = 0; j < n; ++j)
            for (int c = 0; c < Cin; ++c) wt[(size_t)c * n + j] = h_W[(size_t)j * Cin + c];
        if (!d_Wt) CUDA_CHECK(cudaMalloc(&d_Wt, wt.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_Wt, wt.data(), wt.size() * sizeof(float), cudaMemcpyHostToDevice));
        Npad = (n + 15) / 16 * 16;
        if (fp16) {
            std::vector<__half> wh((size_t)Cin * Npad, __float2half(0.0f));
            for (int c = 0; c < Cin; ++c)
                for (int j = 0; j < n; ++j) wh[(size_t)c * Npad + j] = __float2half(wt[(size_t)c * n + j]);
            if (!d_Wh) CUDA_CHECK(cudaMalloc(&d_Wh, wh.size() * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(d_Wh, wh.data(), wh.size() * sizeof(__half), cudaMemcpyHostToDevice));
        }
    }
    void free_all() {
        if (d_Wt) CUDA_CHECK(cudaFree(d_Wt));
        if (d_Wh) CUDA_CHECK(cudaFree(d_Wh));
        d_Wt = nullptr; d_Wh = nullptr;
    }
};

struct GatherParams {
    const uint32_t* list; const int* count;
    int C;
    const float* z; float* a;
    const float* bn_s; const float* bn_t; int identity;
    int n_slices, slice_C;
    uint8_t* act[3]; int* tog[3]; const int* cnt[3]; const uint8_t* src_act[3]; int owner[3];
    float* delta; __half* delta_h;
    uint32_t* flags;
    const FrameState* fs;
    float delta_eps;
};

struct FusedOut {
    const float* Wt; const __half* Wh;
    int N, Npad, K, P, transposed, Cout;
    int s_shift, s_mask;
    int out_nx, out_ny;
    float* z; int ld, ch_off;
    int mode; uint8_t* touched; uint8_t* touched2; int* cnt; const uint8_t* act;
};

struct ScatterParams {
    const float* delta; const __half* delta_h;
    const uint32_t* flags; const uint32_t* list; const int* count;
    int C, in_ny;
    int R;
    FusedOut out[2]; int n_out;
    int groups[2];
};

constexpr int GATHER_TPB = 256;
constexpr int GATHER_ROWS = 32;
constexpr int CS_TPB = 256;
constexpr int CS_COLS = 64;
constexpr int CS_MAX_ROWS = 64;
constexpr int CS_RPT = CS_MAX_ROWS / 4;
constexpr int CS_SMEM_FLOATS = 7680;
constexpr int F16_ROWS = 64;
constexpr int F16_KCH = 192;
constexpr int F16_STAGE_BYTES = (CS_TPB / 32) * 256 * 4;
constexpr uint32_t NO_SITE = 0xffffffffu;

#ifdef PP_EMULATED
static unsigned char pp_dyn_smem[64 * 1024] __attribute__((aligned(32)));
#else
extern __shared__ __align__(32) unsigned char pp_dyn_smem[];
#endif

__device__ __forceinline__ float round_to_half(float d) {
    return __half2float(__float2half_rn(fminf(fmaxf(d, -65504.f), 65504.f)));
}

template <bool HALF>
__device__ void gather_rows(const GatherParams& G)
{
    __shared__ uint32_t sSite[GATHER_ROWS], sFlag[GATHER_ROWS];
    const int m = *G.count;
    const int frame = G.fs->frame;
    const int C = G.C, C4 = C >> 2;
    const int tid = threadIdx.x;
    const float* __restrict__ z = G.z;
    float* __restrict__ a = G.a;

    for (int row0 = blockIdx.x * GATHER_ROWS; row0 < m; row0 += gridDim.x * GATHER_ROWS) {
        if (tid < GATHER_ROWS) {
            uint32_t s = NO_SITE, f = 0;
            const int r = row0 + tid;
            if (r < m) {
                s = G.list[r];
                for (int k = 0; k < G.n_slices; ++k) {
                    if (!G.owner[k]) continue;
                    const uint8_t now = G.src_act[k] ? G.src_act[k][s] : (uint8_t)(G.cnt[k][s] > 0 ? 1 : 0);
                    if (now != G.act[k][s]) { G.act[k][s] = now; G.tog[k][s] = frame; }
                }
                if (G.tog[0][s] == frame) f |= FLAG_TOGGLED;
                if (G.act[0][s]) f |= FLAG_ACTIVE;
            }
            sSite[tid] = s;
            sFlag[tid] = f;
        }
        __syncthreads();
        for (int e = tid; e < GATHER_ROWS * C4; e += blockDim.x) {
            const int rr = e / C4, c = (e - rr * C4) * 4;
            const uint32_t s = sSite[rr];
            if (s == NO_SITE) continue;
            const int k = c / G.slice_C;
            const bool active = G.act[k][s] != 0;
            const bool may_hold = G.tog[k][s] != frame;
            const size_t o = (size_t)s * C + c;
            float an[4] = {0.f, 0.f, 0.f, 0.f};
            if (active) {
                const float4 z4 = *reinterpret_cast<const float4*>(z + o);
                an[0] = z4.x; an[1] = z4.y; an[2] = z4.z; an[3] = z4.w;
                if (!G.identity) {
                    const float4 s4 = *reinterpret_cast<const float4*>(G.bn_s + c);
                    const float4 t4 = *reinterpret_cast<const float4*>(G.bn_t + c);
                    an[0] = fmaxf(s4.x * an[0] + t4.x, 0.f);
                    an[1] = fmaxf(s4.y * an[1] + t4.y, 0.f);
                    an[2] = fmaxf(s4.z * an[2] + t4.z, 0.f);
                    an[3] = fmaxf(s4.w * an[3] + t4.w, 0.f);
                }
            }
            const float4 a4 = *reinterpret_cast<const float4*>(a + o);
            float ao[4] = {a4.x, a4.y, a4.z, a4.w}, anew[4], sent[4];
            bool nz = false;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float d = an[j] - ao[j];
                if (fabsf(d) <= G.delta_eps && may_hold) {
                    sent[j] = 0.f; anew[j] = ao[j];
                } else if (HALF) {
                    sent[j] = round_to_half(d); anew[j] = ao[j] + sent[j];
                } else {
                    sent[j] = d; anew[j] = an[j];
                }
                nz |= (sent[j] != 0.f);
            }
            *reinterpret_cast<float4*>(a + o) = make_float4(anew[0], anew[1], anew[2], anew[3]);
            const size_t d_off = (size_t)(row0 + rr) * C + c;
            if (HALF) {
                const uint32_t h0 = __half_as_ushort(__float2half_rn(sent[0]));
                const uint32_t h1 = __half_as_ushort(__float2half_rn(sent[1]));
                const uint32_t h2 = __half_as_ushort(__float2half_rn(sent[2]));
                const uint32_t h3 = __half_as_ushort(__float2half_rn(sent[3]));
                *reinterpret_cast<uint2*>(G.delta_h + d_off) = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
            } else {
                *reinterpret_cast<float4*>(G.delta + d_off) = make_float4(sent[0], sent[1], sent[2], sent[3]);
            }
            if (nz) atomicOr(&sFlag[rr], FLAG_NONZERO);
        }
        __syncthreads();
        if (tid < GATHER_ROWS && row0 + tid < m) G.flags[row0 + tid] = sFlag[tid];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(GATHER_TPB) level_gather_f32(GatherParams G) { gather_rows<false>(G); }
__global__ void __launch_bounds__(GATHER_TPB) level_gather_f16(GatherParams G) { gather_rows<true>(G); }

struct Item { int tile, o, g; };

__device__ __forceinline__ Item decode_item(int it, const ScatterParams& S)
{
    const int per = S.groups[0] + S.groups[1];
    Item x;
    x.tile = it / per;
    const int g = it - x.tile * per;
    x.o = (g < S.groups[0]) ? 0 : 1;
    x.g = x.o ? g - S.groups[0] : g;
    return x;
}

__device__ __forceinline__ bool load_item_rows(const ScatterParams& S, int row0, int R, int m,
                                               uint32_t* sSite, uint32_t* sFlag, int* sIx, int* sIy)
{
    int work = 0;
    if ((int)threadIdx.x < R) {
        const int r = row0 + threadIdx.x;
        uint32_t s = NO_SITE, f = 0;
        int ix = 0, iy = 0;
        if (r < m) {
            s = S.list[r];
            f = S.flags[r];
            ix = (int)(s / (uint32_t)S.in_ny);
            iy = (int)(s - (uint32_t)ix * (uint32_t)S.in_ny);
        }
        sSite[threadIdx.x] = s; sFlag[threadIdx.x] = f; sIx[threadIdx.x] = ix; sIy[threadIdx.x] = iy;
        work = (f & (FLAG_NONZERO | FLAG_TOGGLED)) ? 1 : 0;
    }
    return __syncthreads_or(work) != 0;
}

__device__ __forceinline__ void scatter_value(const FusedOut& O, uint32_t s, int ix, int iy, uint32_t fl,
                                              int kx, int ky, int f, float v)
{
    int ox, oy;
    if (!O.transposed) {
        const int nx = ix - kx + O.P, ny = iy - ky + O.P;
        if (nx < 0 || ny < 0 || (nx & O.s_mask) || (ny & O.s_mask)) return;
        ox = nx >> O.s_shift; oy = ny >> O.s_shift;
    } else {
        ox = (ix << O.s_shift) + kx - O.P; oy = (iy << O.s_shift) + ky - O.P;
        if (ox < 0 || oy < 0) return;
    }
    if (ox >= O.out_nx || oy >= O.out_ny) return;
    const uint32_t o = (uint32_t)ox * (uint32_t)O.out_ny + (uint32_t)oy;
    if (fl & FLAG_NONZERO) atomicAdd(&O.z[(size_t)o * O.ld + O.ch_off + f], v);
    if (f == 0) {
        if (O.mode == SCATTER_NEW_GROUP) {
            O.touched[o] = 1;
            if (O.touched2) O.touched2[o] = 1;
            if (fl & FLAG_TOGGLED) atomicAdd(&O.cnt[o], (fl & FLAG_ACTIVE) ? 1 : -1);
        } else if (O.mode == SCATTER_SUBM) {
            if (O.act[o] || (o == s && (fl & FLAG_TOGGLED))) {
                O.touched[o] = 1;
                if (O.touched2) O.touched2[o] = 1;
            }
        }
    }
}

__global__ void __launch_bounds__(CS_TPB, 3) level_conv_scatter_f32(ScatterParams S)
{
    float* sA = reinterpret_cast<float*>(pp_dyn_smem);
    __shared__ uint32_t sSite[CS_MAX_ROWS], sFlag[CS_MAX_ROWS];
    __shared__ int sIx[CS_MAX_ROWS], sIy[CS_MAX_ROWS];
    const int m = *S.count;
    const int R = S.R, C = S.C, C4 = C >> 2, RPT = R >> 2;
    const int per = S.groups[0] + S.groups[1];
    const int n_items = ((m + R - 1) / R) * per;
    const int tid = threadIdx.x, j = tid & (CS_COLS - 1), rg = tid >> 6;

    for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
        const Item x = decode_item(it, S);
        const int row0 = x.tile * R;
        if (load_item_rows(S, row0, R, m, sSite, sFlag, sIx, sIy)) {
            const float4* src = reinterpret_cast<const float4*>(S.delta + (size_t)row0 * C);
            const int lim = min(R, m - row0) * C4;
            for (int e = tid; e < R * C4; e += CS_TPB)
                reinterpret_cast<float4*>(sA)[e] = (e < lim) ? src[e] : make_float4(0.f, 0.f, 0.f, 0.f);
            __syncthreads();
            const FusedOut& O = S.out[x.o];
            const int n = x.g * CS_COLS + j;
            if (n < O.N) {
                float acc[CS_RPT];
                #pragma unroll
                for (int r = 0; r < CS_RPT; ++r) acc[r] = 0.f;
                const float* __restrict__ wcol = O.Wt + n;
                const float* arow = sA + rg * RPT * C;
                for (int c = 0; c < C; c += 4) {
                    const float w0 = wcol[(size_t)(c + 0) * O.N];
                    const float w1 = wcol[(size_t)(c + 1) * O.N];
                    const float w2 = wcol[(size_t)(c + 2) * O.N];
                    const float w3 = wcol[(size_t)(c + 3) * O.N];
                    #pragma unroll
                    for (int r = 0; r < CS_RPT; ++r) {
                        if (r < RPT) {
                            const float4 a4 = *reinterpret_cast<const float4*>(arow + r * C + c);
                            acc[r] = fmaf(a4.x, w0, acc[r]);
                            acc[r] = fmaf(a4.y, w1, acc[r]);
                            acc[r] = fmaf(a4.z, w2, acc[r]);
                            acc[r] = fmaf(a4.w, w3, acc[r]);
                        }
                    }
                }
                const int t = n / O.Cout, f = n - t * O.Cout;
                const int kx = t / O.K, ky = t - kx * O.K;
                #pragma unroll
                for (int r = 0; r < CS_RPT; ++r) {
                    if (r < RPT) {
                        const int row = rg * RPT + r;
                        const uint32_t fl = sFlag[row];
                        if (fl & (FLAG_NONZERO | FLAG_TOGGLED))
                            scatter_value(O, sSite[row], sIx[row], sIy[row], fl, kx, ky, f, acc[r]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(CS_TPB, 3) level_conv_scatter_f16(ScatterParams S)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    (void)S;
#else
    using namespace nvcuda;
    const int C = S.C;
    const int ld = min(C, F16_KCH);
    const int tile_bytes = (F16_ROWS * ld * 2 + 31) / 32 * 32;
    __half* sA = reinterpret_cast<__half*>(pp_dyn_smem);
    float* sC = reinterpret_cast<float*>(pp_dyn_smem + tile_bytes);
    __shared__ uint32_t sSite[F16_ROWS], sFlag[F16_ROWS];
    __shared__ int sIx[F16_ROWS], sIy[F16_ROWS];
    const int m = *S.count;
    const int per = S.groups[0] + S.groups[1];
    const int n_items = ((m + F16_ROWS - 1) / F16_ROWS) * per;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cb = warp & 3, rb = (warp >> 2) * 2;

    for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
        const Item x = decode_item(it, S);
        const int row0 = x.tile * F16_ROWS;
        if (load_item_rows(S, row0, F16_ROWS, m, sSite, sFlag, sIx, sIy)) {
            const FusedOut& O = S.out[x.o];
            const int n0 = x.g * CS_COLS + cb * 16;
            const bool active = n0 < O.Npad;
            const int rows = min(F16_ROWS, m - row0);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
            wmma::fill_fragment(c0, 0.0f);
            wmma::fill_fragment(c1, 0.0f);
            for (int kc = 0; kc < C; kc += F16_KCH) {
                const int kl = min(F16_KCH, C - kc), kl8 = kl >> 3;
                if (kc > 0) __syncthreads();
                if (kl == C) {
                    const uint4* src = reinterpret_cast<const uint4*>(S.delta_h + (size_t)row0 * C);
                    const int lim = rows * kl8;
                    for (int e = tid; e < F16_ROWS * kl8; e += CS_TPB)
                        reinterpret_cast<uint4*>(sA)[e] = (e < lim) ? src[e] : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    for (int r = warp; r < F16_ROWS; r += CS_TPB / 32) {
                        const uint4* src = reinterpret_cast<const uint4*>(S.delta_h + (size_t)(row0 + r) * C + kc);
                        uint4* dst = reinterpret_cast<uint4*>(sA + r * ld);
                        for (int q = lane; q < kl8; q += 32) dst[q] = (r < rows) ? src[q] : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
                if (active) {
                    for (int k0 = 0; k0 < kl; k0 += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                        wmma::load_matrix_sync(a0, sA + (rb * 16) * ld + k0, ld);
                        wmma::load_matrix_sync(a1, sA + (rb * 16 + 16) * ld + k0, ld);
                        wmma::load_matrix_sync(b, O.Wh + (size_t)(kc + k0) * O.Npad + n0, O.Npad);
                        wmma::mma_sync(c0, a0, b, c0);
                        wmma::mma_sync(c1, a1, b, c1);
                    }
                }
            }
            if (active) {
                float* sw = sC + warp * 256;
                const int col = lane & 15, n = n0 + col;
                int t = 0, f = 0, kx = 0, ky = 0;
                if (n < O.N) { t = n / O.Cout; f = n - t * O.Cout; kx = t / O.K; ky = t - kx * O.K; }
                for (int half = 0; half < 2; ++half) {
                    wmma::store_matrix_sync(sw, half ? c1 : c0, 16, wmma::mem_row_major);
                    __syncwarp();
                    if (n < O.N) {
                        for (int i = 0; i < 8; ++i) {
                            const int rl = (lane >> 4) + 2 * i;
                            const int row = (rb + half) * 16 + rl;
                            const uint32_t fl = sFlag[row];
                            if (fl & (FLAG_NONZERO | FLAG_TOGGLED))
                                scatter_value(O, sSite[row], sIx[row], sIy[row], fl, kx, ky, f, sw[rl * 16 + col]);
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
#endif
}

struct SparseConvContext {
    cudaStream_t stream = nullptr;
    Compactor compactor;
    int* d_counts = nullptr;
    int n_counts = 0;
    float* d_delta = nullptr;
    uint32_t* d_flags = nullptr;
    float delta_eps = 0.0f;
    bool fp16 = false;

    void alloc(int max_sites, size_t max_delta_elems, int n_count_slots) {
        compactor.alloc(max_sites);
        n_counts = n_count_slots;
        CUDA_CHECK(cudaMalloc(&d_counts, (size_t)n_counts * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_counts, 0, (size_t)n_counts * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_delta, max_delta_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_flags, (size_t)max_sites * sizeof(uint32_t)));
    }
    size_t bytes(size_t max_delta_elems, int max_sites) const {
        return max_delta_elems * sizeof(float) + (size_t)max_sites * 2 * sizeof(uint32_t);
    }
    void free_all() {
        compactor.free_all();
        if (d_counts) CUDA_CHECK(cudaFree(d_counts));
        if (d_delta) CUDA_CHECK(cudaFree(d_delta));
        if (d_flags) CUDA_CHECK(cudaFree(d_flags));
        d_counts = nullptr; d_delta = nullptr; d_flags = nullptr;
    }
};

static void enqueue_compact(SparseConvContext& ctx, SparseLevel& L)
{
    g_prof.begin(ctx.stream, "compaction (2 kernels, every level)");
    ctx.compactor.enqueue(L.d_touched, L.n_sites, ctx.d_counts + L.count_idx, ctx.stream);
    g_prof.end(ctx.stream);
}

static FusedOut make_fused_out(const SparseConvLayer& Ly)
{
    const SparseLevel& out = *Ly.out;
    FusedOut o;
    o.Wt = Ly.d_Wt; o.Wh = Ly.d_Wh;
    o.N = Ly.N(); o.Npad = Ly.Npad;
    o.K = Ly.K; o.P = Ly.P; o.transposed = Ly.transposed ? 1 : 0; o.Cout = Ly.Cout;
    int sh = 0;
    while ((1 << sh) < Ly.S) ++sh;
    if ((1 << sh) != Ly.S) { fprintf(stderr, "%s: stride %d must be a power of two\n", Ly.name.c_str(), Ly.S); exit(1); }
    o.s_shift = sh; o.s_mask = Ly.S - 1;
    o.out_nx = out.nx; o.out_ny = out.ny;
    o.z = out.d_z; o.ld = out.C; o.ch_off = Ly.out_ch_off;
    o.mode = Ly.mode;
    o.touched = out.d_touched;
    o.touched2 = Ly.touched2;
    o.cnt = (Ly.mode == SCATTER_NEW_GROUP) ? Ly.out_group->d_cnt : nullptr;
    o.act = (Ly.mode == SCATTER_SUBM) ? Ly.out_group->d_act : nullptr;
    return o;
}

static void enqueue_fused_level(SparseConvContext& ctx, SparseLevel& L, SparseConvLayer* c0, SparseConvLayer* c1,
                                const FrameState* d_fs)
{
    SparseConvLayer* cs[2] = {c0, c1};
    if (L.C % 4 != 0 || (L.C / L.n_slices) % 4 != 0) {
        fprintf(stderr, "%s: channels (per slice) must be a multiple of 4\n", L.name.c_str());
        exit(1);
    }
    bool half_ok = ctx.fp16 && (L.C % 16 == 0);
    for (int i = 0; i < 2; ++i) {
        if (!cs[i]) continue;
        if (cs[i]->Cin != L.C) { fprintf(stderr, "%s: Cin mismatch\n", cs[i]->name.c_str()); exit(1); }
        if (!cs[i]->d_Wh) half_ok = false;
    }
    const cudaStream_t st = ctx.stream;

    GatherParams G;
    memset(&G, 0, sizeof(G));
    G.list = ctx.compactor.d_list; G.count = ctx.d_counts + L.count_idx;
    G.C = L.C; G.z = L.d_z; G.a = L.d_a;
    G.bn_s = L.d_bn_s; G.bn_t = L.d_bn_t; G.identity = L.identity ? 1 : 0;
    G.n_slices = L.n_slices; G.slice_C = L.C / L.n_slices;
    for (int k = 0; k < 3; ++k) {
        ActGroup* g = L.groups[k < L.n_slices ? k : 0];
        G.act[k] = g->d_act; G.tog[k] = g->d_tog; G.cnt[k] = g->d_cnt; G.src_act[k] = g->d_src;
        G.owner[k] = (k < L.n_slices && L.owner[k]) ? 1 : 0;
    }
    G.delta = ctx.d_delta; G.delta_h = reinterpret_cast<__half*>(ctx.d_delta);
    G.flags = ctx.d_flags; G.fs = d_fs; G.delta_eps = ctx.delta_eps;
    const int gblocks = std::max(1, std::min(div_up(L.n_sites, GATHER_ROWS), g_num_sms * 8));
    g_prof.begin(st, "gather deltas (every level)");
    if (half_ok) {
        level_gather_f16<<<gblocks, GATHER_TPB, 0, st>>>(G);
        KERNEL_CHECK("level_gather_f16");
    } else {
        level_gather_f32<<<gblocks, GATHER_TPB, 0, st>>>(G);
        KERNEL_CHECK("level_gather_f32");
    }
    g_prof.end(st);

    ScatterParams S;
    memset(&S, 0, sizeof(S));
    S.delta = ctx.d_delta; S.delta_h = reinterpret_cast<const __half*>(ctx.d_delta);
    S.flags = ctx.d_flags; S.list = ctx.compactor.d_list; S.count = ctx.d_counts + L.count_idx;
    S.C = L.C; S.in_ny = L.ny;
    S.R = half_ok ? F16_ROWS : std::min(CS_MAX_ROWS, (CS_SMEM_FLOATS / L.C) & ~3);
    if (S.R < 4) { fprintf(stderr, "%s: too many channels\n", L.name.c_str()); exit(1); }
    S.n_out = 0;
    for (int i = 0; i < 2; ++i) {
        if (!cs[i]) continue;
        S.out[S.n_out] = make_fused_out(*cs[i]);
        S.groups[S.n_out] = div_up(cs[i]->N(), CS_COLS);
        ++S.n_out;
    }
    const long long max_items = (long long)div_up(L.n_sites, S.R) * (S.groups[0] + S.groups[1]);
    const int sblocks = (int)std::max(1LL, std::min(max_items, (long long)g_num_sms * 8));
    std::string label = "conv " + L.name + " ->";
    for (int i = 0; i < 2; ++i) if (cs[i]) label += " " + cs[i]->name;
    g_prof.begin(st, label, L.count_idx);
    if (half_ok) {
        const size_t smem = (size_t)(F16_ROWS * std::min(L.C, F16_KCH) * 2 + 31) / 32 * 32 + F16_STAGE_BYTES;
        level_conv_scatter_f16<<<sblocks, CS_TPB, smem, st>>>(S);
        KERNEL_CHECK("level_conv_scatter_f16");
    } else {
        const size_t smem = (size_t)S.R * L.C * sizeof(float);
        level_conv_scatter_f32<<<sblocks, CS_TPB, smem, st>>>(S);
        KERNEL_CHECK("level_conv_scatter_f32");
    }
    g_prof.end(st);
}
