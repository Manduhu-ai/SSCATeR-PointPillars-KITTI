#pragma once
#include "params.cuh"
#include "nms.cuh"

constexpr int SCORE_BINS = 8192;

struct DecodeParams {
    int nx, ny;
    int A, NC, NH;
    int format;
    int off_occ, off_loc, off_size, off_ang, off_hdg, off_clf;
    int off_cls, off_box, off_dir, n_dir;
    float dir_offset;
    float score_thresh;
    float min_x, min_y, cell_x, cell_y, center_off, angle_sign;
    const float* anchors;
    const float* bias;
    const uint8_t* act[3];
};

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float anchor_score(const float* __restrict__ zh, const DecodeParams& dp, int s, int a,
                                              int* best_class = nullptr)
{
    if (!(dp.act[0][s] | dp.act[1][s] | dp.act[2][s])) return -1.f;
    float sc;
    if (dp.format == 1) {
        const int o = dp.off_cls + a * dp.NC;
        const float* h = zh + (size_t)s * dp.NH + o;
        float best = h[0] + dp.bias[o];
        int bc = 0;
        for (int k = 1; k < dp.NC; ++k) {
            const float v = h[k] + dp.bias[o + k];
            if (v > best) { best = v; bc = k; }
        }
        if (best_class) *best_class = bc;
        sc = sigmoidf_(best);
    } else {
        sc = sigmoidf_(zh[(size_t)s * dp.NH + dp.off_occ + a] + dp.bias[dp.off_occ + a]);
    }
    return (sc >= dp.score_thresh) ? sc : -1.f;
}

__device__ __forceinline__ int score_bin(float sc) { return min(SCORE_BINS - 1, (int)(sc * (float)SCORE_BINS)); }

__global__ void head_score_hist(const float* __restrict__ zh, DecodeParams dp, int* __restrict__ hist)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)dp.nx * dp.ny * dp.A) return;
    int s = (int)(idx / dp.A), a = (int)(idx % dp.A);
    float sc = anchor_score(zh, dp, s, a);
    if (sc >= 0.f) atomicAdd(&hist[score_bin(sc)], 1);
}

__device__ __forceinline__ int score_fine(float sc, int bin)
{
    return min(SCORE_BINS - 1, (int)((sc * (float)SCORE_BINS - (float)bin) * (float)SCORE_BINS));
}

__device__ void lowest_bin_within(const int* __restrict__ hist, int limit, int* best_out, int* suffix_out)
{
    __shared__ int s_sum[SCAN_THREADS];
    __shared__ int s_best, s_suffix;
    const int per = SCORE_BINS / SCAN_THREADS;
    const int tid = threadIdx.x;
    const int b0 = tid * per;
    int local = 0;
    for (int b = b0; b < b0 + per; ++b) local += hist[b];
    s_sum[tid] = local;
    if (tid == 0) { s_best = SCORE_BINS; s_suffix = 0; }
    __syncthreads();
    for (int off = 1; off < SCAN_THREADS; off <<= 1) {
        int v = (tid + off < SCAN_THREADS) ? s_sum[tid + off] : 0;
        __syncthreads();
        s_sum[tid] += v;
        __syncthreads();
    }
    int running = s_sum[tid] - local;
    for (int b = b0 + per - 1; b >= b0; --b) {
        running += hist[b];
        if (running <= limit) atomicMin(&s_best, b);
    }
    __syncthreads();
    const int best = s_best;
    if (best < SCORE_BINS && best >= b0 && best < b0 + per) {
        int run = s_sum[tid] - local;
        for (int b = b0 + per - 1; b >= best; --b) run += hist[b];
        s_suffix = run;
    }
    __syncthreads();
    if (tid == 0) { *best_out = best; *suffix_out = s_suffix; }
}

__global__ void head_select_cutoff(const int* __restrict__ hist, int K, int* __restrict__ sel)
{
    __shared__ int s_b, s_n;
    lowest_bin_within(hist, K, &s_b, &s_n);
    __syncthreads();
    if (threadIdx.x == 0) {
        sel[0] = s_b;
        sel[1] = K;
        sel[2] = s_b > 0 ? s_b - 1 : -1;
        sel[3] = K - s_n;
        sel[4] = SCORE_BINS;
    }
}

__global__ void head_score_hist_fine(const float* __restrict__ zh, DecodeParams dp, const int* __restrict__ sel,
                                     int* __restrict__ hist2)
{
    const int c = sel[2];
    if (c < 0) return;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)dp.nx * dp.ny * dp.A) return;
    int s = (int)(idx / dp.A), a = (int)(idx % dp.A);
    float sc = anchor_score(zh, dp, s, a);
    if (sc >= 0.f && score_bin(sc) == c) atomicAdd(&hist2[score_fine(sc, c)], 1);
}

__global__ void head_select_fine(const int* __restrict__ hist2, int* __restrict__ sel)
{
    if (sel[2] < 0) return;
    __shared__ int s_b, s_n;
    lowest_bin_within(hist2, sel[3], &s_b, &s_n);
    __syncthreads();
    if (threadIdx.x == 0) sel[4] = s_b;
}

__global__ void head_decode_select(const float* __restrict__ zh, DecodeParams dp, const int* __restrict__ sel,
                                   int* __restrict__ counter, Box3D* __restrict__ cand)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)dp.nx * dp.ny * dp.A) return;
    int s = (int)(idx / dp.A), a = (int)(idx % dp.A);
    int best_class = 0;
    float sc = anchor_score(zh, dp, s, a, &best_class);
    if (sc < 0.f) return;
    const int bin = score_bin(sc);
    if (bin < sel[0] && !(bin == sel[2] && score_fine(sc, bin) >= sel[4])) return;
    int j = atomicAdd(counter, 1);
    if (j >= sel[1]) return;

    if (dp.format == 1) {
        const float* h = zh + (size_t)s * dp.NH;
        const float* bb = dp.bias;
        const float* an = dp.anchors + a * 5;
        const float la = an[0], wa = an[1], ha = an[2], za = an[3], ra = an[4];
        const int ix = s / dp.ny, iy = s % dp.ny;
        const float xa = dp.min_x + ((float)ix + dp.center_off) * dp.cell_x;
        const float ya = dp.min_y + ((float)iy + dp.center_off) * dp.cell_y;
        const float diag = sqrtf(la * la + wa * wa);
        const int ob = dp.off_box + a * 7;
        Box3D b;
        b.x = (h[ob + 0] + bb[ob + 0]) * diag + xa;
        b.y = (h[ob + 1] + bb[ob + 1]) * diag + ya;
        b.z = (h[ob + 2] + bb[ob + 2]) * ha + za;
        b.l = expf(fminf(h[ob + 3] + bb[ob + 3], 10.f)) * la;
        b.w = expf(fminf(h[ob + 4] + bb[ob + 4], 10.f)) * wa;
        b.h = expf(fminf(h[ob + 5] + bb[ob + 5], 10.f)) * ha;
        const float rg = h[ob + 6] + bb[ob + 6] + ra;
        const int od = dp.off_dir + a * dp.n_dir;
        int label = 0;
        float bestd = h[od] + bb[od];
        for (int k = 1; k < dp.n_dir; ++k) {
            const float v = h[od + k] + bb[od + k];
            if (v > bestd) { bestd = v; label = k; }
        }
        const float period = 2.0f * PP_PI / (float)dp.n_dir;
        const float v = rg - dp.dir_offset;
        const float dir_rot = v - floorf(v / period) * period;
        b.yaw = dir_rot + dp.dir_offset + period * (float)label;
        b.heading = (float)label;
        b.cls = best_class;
        b.score = sc;
        b.id = s * dp.A + a;
        cand[j] = b;
        return;
    }

    const float* h = zh + (size_t)s * dp.NH;
    const float* bb = dp.bias;
    const float* an = dp.anchors + a * 5;
    const float la = an[0], wa = an[1], ha = an[2], za = an[3], ya = an[4];
    const int ix = s / dp.ny, iy = s % dp.ny;
    const float xa = dp.min_x + ((float)ix + dp.center_off) * dp.cell_x;
    const float yac = dp.min_y + ((float)iy + dp.center_off) * dp.cell_y;
    const float diag = sqrtf(la * la + wa * wa);

    Box3D b;
    int ol = dp.off_loc + a * 3, os = dp.off_size + a * 3;
    b.x = (h[ol + 0] + bb[ol + 0]) * diag + xa;
    b.y = (h[ol + 1] + bb[ol + 1]) * diag + yac;
    b.z = (h[ol + 2] + bb[ol + 2]) * ha + za;
    b.l = expf(fminf(h[os + 0] + bb[os + 0], 10.f)) * la;
    b.w = expf(fminf(h[os + 1] + bb[os + 1], 10.f)) * wa;
    b.h = expf(fminf(h[os + 2] + bb[os + 2], 10.f)) * ha;
    float ang = fminf(fmaxf(h[dp.off_ang + a] + bb[dp.off_ang + a], -1.f), 1.f);
    b.yaw = ya + dp.angle_sign * asinf(ang);
    b.heading = sigmoidf_(h[dp.off_hdg + a] + bb[dp.off_hdg + a]);
    int best_c = 0;
    float best_v = h[dp.off_clf + a * dp.NC] + bb[dp.off_clf + a * dp.NC];
    for (int k = 1; k < dp.NC; ++k) {
        float v = h[dp.off_clf + a * dp.NC + k] + bb[dp.off_clf + a * dp.NC + k];
        if (v > best_v) { best_v = v; best_c = k; }
    }
    b.cls = best_c;
    b.score = sc;
    b.id = s * dp.A + a;
    cand[j] = b;
}

struct HeadDecoder {
    DecodeParams dp;
    int K = 1000;
    int* d_hist = nullptr;
    int* d_sel = nullptr;
    int* d_counter = nullptr;
    Box3D* d_cand = nullptr;
    float* d_anchors = nullptr;
    float* d_bias = nullptr;

    void alloc(const PPConfig& c, const std::vector<float>& anchors, const std::vector<float>& bias,
               const uint8_t* actD1, const uint8_t* actD2, const uint8_t* actD3) {
        K = std::min(c.nms_pre_max, NMS_MAX_BOXES);
        dp.nx = c.head_nx(); dp.ny = c.head_ny();
        dp.A = c.nb_anchors; dp.NC = c.nb_classes; dp.NH = c.head_channels();
        dp.format = c.head_format;
        dp.off_occ = c.off_occ(); dp.off_loc = c.off_loc(); dp.off_size = c.off_size();
        dp.off_ang = c.off_ang(); dp.off_hdg = c.off_hdg(); dp.off_clf = c.off_clf();
        dp.off_cls = c.off_cls(); dp.off_box = c.off_box(); dp.off_dir = c.off_dir(); dp.n_dir = c.num_dir_bins;
        dp.dir_offset = c.dir_offset;
        dp.score_thresh = c.score_thresh;
        dp.min_x = c.min_x; dp.min_y = c.min_y;
        if (c.anchors_span_range) {
            dp.cell_x = (c.max_x - c.min_x) / (float)(c.head_nx() - 1);
            dp.cell_y = (c.max_y - c.min_y) / (float)(c.head_ny() - 1);
            dp.center_off = 0.0f;
        } else {
            dp.cell_x = 2.0f * c.voxel_x; dp.cell_y = 2.0f * c.voxel_y;
            dp.center_off = c.anchor_center_offset;
        }
        dp.angle_sign = c.angle_sign;
        CUDA_CHECK(cudaMalloc(&d_anchors, anchors.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_anchors, anchors.data(), anchors.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_bias, bias.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        dp.anchors = d_anchors; dp.bias = d_bias;
        dp.act[0] = actD1; dp.act[1] = actD2; dp.act[2] = actD3;
        CUDA_CHECK(cudaMalloc(&d_hist, 2 * SCORE_BINS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sel, 5 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_counter, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cand, (size_t)K * sizeof(Box3D)));
    }
    void free_all() {
        if (d_hist) CUDA_CHECK(cudaFree(d_hist));
        if (d_sel) CUDA_CHECK(cudaFree(d_sel));
        if (d_counter) CUDA_CHECK(cudaFree(d_counter));
        if (d_cand) CUDA_CHECK(cudaFree(d_cand));
        if (d_anchors) CUDA_CHECK(cudaFree(d_anchors));
        if (d_bias) CUDA_CHECK(cudaFree(d_bias));
        d_hist = d_sel = d_counter = nullptr; d_cand = nullptr; d_anchors = d_bias = nullptr;
    }

    void enqueue_decode(const float* d_zhead, cudaStream_t st) {
        const int TPB = 256;
        const long long total = (long long)dp.nx * dp.ny * dp.A;
        g_prof.begin(st, "decode: score histogram");
        CUDA_CHECK(cudaMemsetAsync(d_hist, 0, 2 * SCORE_BINS * sizeof(int), st));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(int), st));
        head_score_hist<<<div_up(total, TPB), TPB, 0, st>>>(d_zhead, dp, d_hist);
        KERNEL_CHECK("head_score_hist");
        g_prof.end(st);
        g_prof.begin(st, "decode: top-K cutoff");
        head_select_cutoff<<<1, SCAN_THREADS, 0, st>>>(d_hist, K, d_sel);
        KERNEL_CHECK("head_select_cutoff");
        head_score_hist_fine<<<div_up(total, TPB), TPB, 0, st>>>(d_zhead, dp, d_sel, d_hist + SCORE_BINS);
        KERNEL_CHECK("head_score_hist_fine");
        head_select_fine<<<1, SCAN_THREADS, 0, st>>>(d_hist + SCORE_BINS, d_sel);
        KERNEL_CHECK("head_select_fine");
        g_prof.end(st);
        g_prof.begin(st, "decode: boxes of the top-K");
        head_decode_select<<<div_up(total, TPB), TPB, 0, st>>>(d_zhead, dp, d_sel, d_counter, d_cand);
        KERNEL_CHECK("head_decode_select");
        g_prof.end(st);
    }
};

__global__ void store_candidate_count(const int* __restrict__ counter, int K, int* __restrict__ info)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) info[0] = min(*counter, K);
}

__global__ void store_level_counts(const int* __restrict__ counts, int n, int* __restrict__ info)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x) info[2 + i] = counts[i];
}

struct NmsStage {
    int K = 0, max_out = 0, n_counts = 0;
    size_t info_bytes = 0, res_bytes = 0;
    float iou_thresh = 0.1f;
    bool per_class = false;
    struct Buf {
        Box3D* d_sorted = nullptr;
        unsigned long long* d_mask = nullptr;
        int* d_keep = nullptr;
        char* d_res = nullptr; char* h_res = nullptr;
        int* d_info = nullptr; Box3D* d_out = nullptr;
        int* h_info = nullptr; Box3D* h_out = nullptr;
    } buf[2];

    void alloc(int K_, int max_out_, int n_counts_, float thresh, bool per_cls) {
        K = K_; max_out = max_out_; n_counts = n_counts_; iou_thresh = thresh; per_class = per_cls;
        const int col_blocks = div_up(K, NMS_TPB);
        info_bytes = ((size_t)(2 + n_counts) * sizeof(int) + 15) / 16 * 16;
        res_bytes = info_bytes + (size_t)max_out * sizeof(Box3D);
        for (auto& b : buf) {
            CUDA_CHECK(cudaMalloc(&b.d_sorted, (size_t)K * sizeof(Box3D)));
            CUDA_CHECK(cudaMalloc(&b.d_mask, (size_t)K * col_blocks * sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&b.d_keep, (size_t)K * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&b.d_res, res_bytes));
            CUDA_CHECK(cudaMemset(b.d_res, 0, res_bytes));
            CUDA_CHECK(cudaMallocHost(&b.h_res, res_bytes));
            memset(b.h_res, 0, res_bytes);
            b.d_info = reinterpret_cast<int*>(b.d_res);
            b.d_out = reinterpret_cast<Box3D*>(b.d_res + info_bytes);
            b.h_info = reinterpret_cast<int*>(b.h_res);
            b.h_out = reinterpret_cast<Box3D*>(b.h_res + info_bytes);
        }
    }
    void free_all() {
        for (auto& b : buf) {
            if (b.d_sorted) CUDA_CHECK(cudaFree(b.d_sorted));
            if (b.d_mask) CUDA_CHECK(cudaFree(b.d_mask));
            if (b.d_keep) CUDA_CHECK(cudaFree(b.d_keep));
            if (b.d_res) CUDA_CHECK(cudaFree(b.d_res));
            if (b.h_res) CUDA_CHECK(cudaFreeHost(b.h_res));
            b = Buf();
        }
    }
    void enqueue_level_counts(int p, const int* d_counts, cudaStream_t st) {
        store_level_counts<<<1, 256, 0, st>>>(d_counts, n_counts, buf[p].d_info);
        KERNEL_CHECK("store_level_counts");
    }
    void enqueue_candidate_count(int p, const HeadDecoder& dec, cudaStream_t st) {
        store_candidate_count<<<1, 32, 0, st>>>(dec.d_counter, K, buf[p].d_info);
        KERNEL_CHECK("store_candidate_count");
    }
    void enqueue_nms(int p, const Box3D* d_cand, cudaStream_t st) {
        Buf& b = buf[p];
        const int col_blocks = div_up(K, NMS_TPB);
        g_prof.begin(st, "nms: sort by score");
        rank_sort_boxes<<<div_up(K, SORT_PER_BLOCK), 256, 0, st>>>(d_cand, b.d_info, b.d_sorted);
        KERNEL_CHECK("rank_sort_boxes");
        g_prof.end(st);
        g_prof.begin(st, "nms: IoU mask (rotated IoU)");
        nms_mask_kernel<<<dim3(col_blocks, col_blocks), NMS_MASK_TPB, 0, st>>>(b.d_sorted, b.d_info, iou_thresh,
                                                                                per_class ? 1 : 0, b.d_mask);
        KERNEL_CHECK("nms_mask_kernel");
        g_prof.end(st);
        g_prof.begin(st, "nms: greedy pass");
        nms_greedy<<<1, GREEDY_TPB, 0, st>>>(b.d_mask, b.d_info, max_out, b.d_keep, b.d_info + 1);
        KERNEL_CHECK("nms_greedy");
        g_prof.end(st);
        g_prof.begin(st, "nms: gather + copy to host");
        gather_kept_boxes<<<div_up(max_out, 256), 256, 0, st>>>(b.d_sorted, b.d_keep, b.d_info + 1, max_out, b.d_out);
        KERNEL_CHECK("gather_kept_boxes");
        CUDA_CHECK(cudaMemcpyAsync(b.h_res, b.d_res, res_bytes, cudaMemcpyDeviceToHost, st));
        g_prof.end(st);
    }
};
