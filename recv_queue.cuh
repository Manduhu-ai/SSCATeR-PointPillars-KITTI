#pragma once
#include "params.cuh"

struct RecvQueue {
    int num_slots = 0;
    int capacity = 0;
    float4* d_points = nullptr;
    float4* d_staging = nullptr;
    int* d_slot_count = nullptr;

    void alloc(int slots, int cap, cudaStream_t st) {
        num_slots = slots;
        capacity = cap;
        CUDA_CHECK(cudaMalloc(&d_points, (size_t)slots * cap * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_staging, (size_t)cap * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_slot_count, (size_t)slots * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_slot_count, 0, (size_t)slots * sizeof(int), st));
    }
    void free_all() {
        if (d_points) CUDA_CHECK(cudaFree(d_points));
        if (d_staging) CUDA_CHECK(cudaFree(d_staging));
        if (d_slot_count) CUDA_CHECK(cudaFree(d_slot_count));
        d_points = nullptr; d_staging = nullptr; d_slot_count = nullptr;
    }
    size_t bytes() const { return (size_t)(num_slots + 1) * capacity * sizeof(float4); }

    void upload(const float4* h_points, int n, cudaStream_t st) {
        if (n > 0)
            CUDA_CHECK(cudaMemcpyAsync(d_staging, h_points, (size_t)n * sizeof(float4), cudaMemcpyHostToDevice, st));
    }
};

__global__ void recv_store_chunk(const float4* __restrict__ staging, float4* __restrict__ ring, int capacity,
                                 int* __restrict__ slot_count, const FrameState* __restrict__ fs)
{
    const int slot = fs->slot, n = fs->n_new;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        ring[(size_t)slot * capacity + i] = staging[i];
    if (blockIdx.x == 0 && threadIdx.x == 0) slot_count[slot] = n;
}
