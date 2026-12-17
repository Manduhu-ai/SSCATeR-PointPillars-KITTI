#pragma once
#include "params.cuh"
#include "recv_queue.cuh"

struct GridQueue {
    int n_pillars = 0;
    GridParams g;
    uint32_t* d_idx = nullptr;
    int* d_slot_cnt = nullptr;
    bool keep_first = false;
    int* d_pid = nullptr;
    int* d_ovf = nullptr;
    int* d_ovf_count = nullptr;
    int max_ovf = 0;

    void alloc(const GridParams& gp, int capacity, bool keep_first_points, cudaStream_t st) {
        g = gp;
        n_pillars = g.nx * g.ny;
        size_t n_idx = (size_t)n_pillars * g.num_slots * g.pps;
        CUDA_CHECK(cudaMalloc(&d_idx, n_idx * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_cnt, (size_t)n_pillars * g.num_slots * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_slot_cnt, 0, (size_t)n_pillars * g.num_slots * sizeof(int), st));
        keep_first = keep_first_points;
        CUDA_CHECK(cudaMalloc(&d_pid, (size_t)capacity * sizeof(int)));
        max_ovf = capacity / (g.pps + 1) + 1;
        CUDA_CHECK(cudaMalloc(&d_ovf, (size_t)max_ovf * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ovf_count, sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_ovf_count, 0, sizeof(int), st));
    }
    void free_all() {
        if (d_idx) CUDA_CHECK(cudaFree(d_idx));
        if (d_slot_cnt) CUDA_CHECK(cudaFree(d_slot_cnt));
        if (d_pid) CUDA_CHECK(cudaFree(d_pid));
        if (d_ovf) CUDA_CHECK(cudaFree(d_ovf));
        if (d_ovf_count) CUDA_CHECK(cudaFree(d_ovf_count));
        d_idx = nullptr; d_slot_cnt = nullptr; d_pid = nullptr; d_ovf = nullptr; d_ovf_count = nullptr;
    }
    size_t bytes() const {
        return (size_t)n_pillars * g.num_slots * (g.pps * sizeof(uint32_t) + sizeof(int));
    }
};

__global__ void grid_remove_chunk(const float4* __restrict__ ring, int capacity, const int* __restrict__ slot_count,
                                  const FrameState* __restrict__ fs, GridParams g,
                                  int* __restrict__ slot_cnt, uint8_t* __restrict__ touched)
{
    const int slot = fs->slot;
    const int n_old = slot_count[slot];
    const float4* old_pts = ring + (size_t)slot * capacity;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_old; i += gridDim.x * blockDim.x) {
        float4 q = old_pts[i];
        int p = point_to_pillar(q.x, q.y, q.z, g);
        if (p < 0) continue;
        slot_cnt[(size_t)p * g.num_slots + slot] = 0;
        touched[p] = 1;
    }
}

__global__ void grid_add_chunk(const float4* __restrict__ ring, int capacity, const int* __restrict__ slot_count,
                               const FrameState* __restrict__ fs, GridParams g,
                               uint32_t* __restrict__ grid_idx, int* __restrict__ slot_cnt,
                               uint8_t* __restrict__ touched, int* __restrict__ pid, int keep_first,
                               int* __restrict__ ovf, int* __restrict__ ovf_count)
{
    const int slot = fs->slot;
    const int n_new = slot_count[slot];
    const uint32_t base = (uint32_t)slot * (uint32_t)capacity;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_new; i += gridDim.x * blockDim.x) {
        float4 q = ring[base + i];
        int p = point_to_pillar(q.x, q.y, q.z, g);
        pid[i] = p;
        if (p < 0) continue;
        int k = atomicAdd(&slot_cnt[(size_t)p * g.num_slots + slot], 1);
        if (k < g.pps)
            grid_idx[((size_t)p * g.num_slots + slot) * g.pps + k] = base + (uint32_t)i;
        else if (keep_first && k == g.pps)
            ovf[atomicAdd(ovf_count, 1)] = p;
        touched[p] = 1;
    }
}

__global__ void grid_keep_first(const int* __restrict__ pid, const int* __restrict__ slot_count,
                                const FrameState* __restrict__ fs, GridParams g, int capacity,
                                const int* __restrict__ ovf, const int* __restrict__ ovf_count,
                                uint32_t* __restrict__ grid_idx)
{
    __shared__ int s_warp[32];
    __shared__ int s_written;
    const int slot = fs->slot;
    const int n = slot_count[slot];
    const int count = *ovf_count;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
    for (int q = blockIdx.x; q < count; q += gridDim.x) {
        const int p = ovf[q];
        uint32_t* dst = grid_idx + ((size_t)p * g.num_slots + slot) * g.pps;
        if (threadIdx.x == 0) s_written = 0;
        __syncthreads();
        for (int base = 0; base < n; base += blockDim.x) {
            const int i = base + threadIdx.x;
            const bool match = (i < n) && pid[i] == p;
            const unsigned bal = __ballot_sync(0xffffffffu, match);
            if (lane == 0) s_warp[warp] = __popc(bal);
            __syncthreads();
            int rank = s_written + __popc(bal & ((1u << lane) - 1u));
            for (int w = 0; w < warp; ++w) rank += s_warp[w];
            if (match && rank < g.pps) dst[rank] = (uint32_t)slot * (uint32_t)capacity + (uint32_t)i;
            __syncthreads();
            if (threadIdx.x == 0) {
                int tot = 0;
                for (int w = 0; w < n_warps; ++w) tot += s_warp[w];
                s_written += tot;
            }
            __syncthreads();
            if (s_written >= g.pps) break;
        }
        __syncthreads();
    }
}

static void enqueue_grid_update(GridQueue& gq, RecvQueue& recv, const FrameState* d_fs, uint8_t* d_touched,
                                cudaStream_t st)
{
    const int TPB = 256;
    const int grid = grid_for(recv.capacity, TPB);
    grid_remove_chunk<<<grid, TPB, 0, st>>>(recv.d_points, recv.capacity, recv.d_slot_count, d_fs, gq.g,
                                            gq.d_slot_cnt, d_touched);
    KERNEL_CHECK("grid_remove_chunk");
    recv_store_chunk<<<grid, TPB, 0, st>>>(recv.d_staging, recv.d_points, recv.capacity, recv.d_slot_count, d_fs);
    KERNEL_CHECK("recv_store_chunk");
    if (gq.keep_first) CUDA_CHECK(cudaMemsetAsync(gq.d_ovf_count, 0, sizeof(int), st));
    grid_add_chunk<<<grid, TPB, 0, st>>>(recv.d_points, recv.capacity, recv.d_slot_count, d_fs, gq.g, gq.d_idx,
                                         gq.d_slot_cnt, d_touched, gq.d_pid, gq.keep_first ? 1 : 0, gq.d_ovf,
                                         gq.d_ovf_count);
    KERNEL_CHECK("grid_add_chunk");
    if (gq.keep_first) {
        grid_keep_first<<<grid_for((long long)gq.max_ovf * TPB, TPB, 4), TPB, 0, st>>>(
            gq.d_pid, recv.d_slot_count, d_fs, gq.g, recv.capacity, gq.d_ovf, gq.d_ovf_count, gq.d_idx);
        KERNEL_CHECK("grid_keep_first");
    }
}
