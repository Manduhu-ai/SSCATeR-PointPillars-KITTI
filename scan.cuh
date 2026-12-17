#pragma once
#include "params.cuh"

constexpr int SCAN_THREADS = 1024;

__global__ void mask_to_words_clear(uint8_t* __restrict__ mask, int n, int n_words, uint32_t* __restrict__ words)
{
    for (int base = blockIdx.x * blockDim.x; base < n_words * WORD_BITS; base += gridDim.x * blockDim.x) {
        int i = base + threadIdx.x;
        bool pred = (i < n) && (mask[i] != 0);
        if (pred) mask[i] = 0;
        uint32_t bits = __ballot_sync(0xffffffffu, pred);
        if ((threadIdx.x & 31) == 0 && (i >> 5) < n_words) words[i >> 5] = bits;
    }
}

__global__ void scan_words_list(const uint32_t* __restrict__ words, int n_words, uint32_t* __restrict__ list,
                                int* __restrict__ total)
{
    __shared__ uint32_t s[SCAN_THREADS];
    int tid = threadIdx.x;
    int per = (n_words + SCAN_THREADS - 1) / SCAN_THREADS;
    int begin = tid * per;
    int end = min(begin + per, n_words);

    uint32_t local = 0;
    for (int w = begin; w < end; ++w) local += __popc(words[w]);
    s[tid] = local;
    __syncthreads();
    for (int off = 1; off < SCAN_THREADS; off <<= 1) {
        uint32_t v = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += v;
        __syncthreads();
    }
    uint32_t run = s[tid] - local;
    for (int w = begin; w < end; ++w) {
        uint32_t bits = words[w];
        while (bits) {
            const int b = __ffs((int)bits) - 1;
            list[run++] = (uint32_t)w * 32u + (uint32_t)b;
            bits &= bits - 1u;
        }
    }
    if (tid == SCAN_THREADS - 1) *total = (int)s[tid];
}

struct Compactor {
    int max_sites = 0;
    uint32_t* d_words = nullptr;
    uint32_t* d_list = nullptr;

    void alloc(int max_n) {
        max_sites = max_n;
        int nw = div_up(max_n, WORD_BITS);
        CUDA_CHECK(cudaMalloc(&d_words, nw * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_list, (size_t)max_n * sizeof(uint32_t)));
    }
    void free_all() {
        if (d_words) CUDA_CHECK(cudaFree(d_words));
        if (d_list) CUDA_CHECK(cudaFree(d_list));
        d_words = d_list = nullptr;
    }
    void enqueue(uint8_t* d_mask, int n, int* d_count, cudaStream_t st) {
        if (n > max_sites) { fprintf(stderr, "Compactor: n=%d > max=%d\n", n, max_sites); exit(1); }
        const int TPB = 256;
        int n_words = div_up(n, WORD_BITS);
        mask_to_words_clear<<<div_up((long long)n_words * WORD_BITS, TPB), TPB, 0, st>>>(d_mask, n, n_words, d_words);
        KERNEL_CHECK("mask_to_words_clear");
        scan_words_list<<<1, SCAN_THREADS, 0, st>>>(d_words, n_words, d_list, d_count);
        KERNEL_CHECK("scan_words_list");
    }
};
