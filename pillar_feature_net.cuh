#pragma once
#include "params.cuh"
#include "scan.cuh"

struct PFNParams {
    const float* w;
    const float* bn_s;
    const float* bn_t;
    int C;
    int n_feat;
    int max_points;
    int include_padding;
    float z_center;
};

template <class F>
__device__ __forceinline__ int for_each_pillar_point(const uint32_t* __restrict__ idx, const int* __restrict__ cnt,
                                                     const float4* __restrict__ ring, const GridParams& g,
                                                     int first_slot, int max_points, F visit)
{
    int used = 0;
    for (int bb = 0; bb < g.num_slots && used < max_points; ++bb) {
        const int b = (first_slot + bb) % g.num_slots;
        const int k = min(cnt[b], g.pps);
        const uint32_t* id = idx + b * g.pps;
        if (used + k <= max_points) {
            for (int j = 0; j < k; ++j) visit(ring[id[j]]);
            used += k;
        } else {
            const int need = max_points - used;
            for (int j = 0; j < k; ++j) {
                int rank = 0;
                for (int l = 0; l < k; ++l) rank += (id[l] < id[j]) ? 1 : 0;
                if (rank < need) visit(ring[id[j]]);
            }
            used = max_points;
        }
    }
    return used;
}

__global__ void pillar_feature_net(const uint32_t* __restrict__ list, const int* __restrict__ d_m, GridParams g,
                                   const uint32_t* __restrict__ grid_idx, const int* __restrict__ slot_cnt,
                                   const float4* __restrict__ ring, PFNParams pf, float* __restrict__ pseudo,
                                   uint8_t* __restrict__ act0, int* __restrict__ tog0,
                                   const FrameState* __restrict__ fs)
{
    const int c = threadIdx.x;
    if (c >= pf.C) return;
    const int m = *d_m;
    const int frame = fs->frame;
    const int first_slot = (fs->slot + 1) % g.num_slots;

    float w[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) w[k] = (k < pf.n_feat) ? pf.w[k * pf.C + c] : 0.f;
    const float s = pf.bn_s[c], t = pf.bn_t[c];

    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        const uint32_t p = list[r];
        const int* cnt = slot_cnt + (size_t)p * g.num_slots;
        const uint32_t* idx = grid_idx + (size_t)p * g.num_slots * g.pps;

        float sx = 0.f, sy = 0.f, sz = 0.f;
        const int n = for_each_pillar_point(idx, cnt, ring, g, first_slot, pf.max_points,
                                            [&](const float4& q) { sx += q.x; sy += q.y; sz += q.z; });
        if (c == 0) {
            uint8_t now_active = (n > 0) ? 1 : 0;
            if (now_active != act0[p]) { act0[p] = now_active; tog0[p] = frame; }
        }
        float* out = pseudo + (size_t)p * pf.C;
        if (n == 0) { out[c] = 0.f; continue; }

        const float mx = sx / (float)n, my = sy / (float)n, mz = sz / (float)n;
        const int ix = (int)(p / (uint32_t)g.ny), iy = (int)(p % (uint32_t)g.ny);
        const float cx = g.min_x + ((float)ix + 0.5f) * g.vx;
        const float cy = g.min_y + ((float)iy + 0.5f) * g.vy;
        const float cz = pf.z_center;

        float best = 0.f;
        if (pf.include_padding && n < pf.max_points) best = fmaxf(t, 0.f);

        for_each_pillar_point(idx, cnt, ring, g, first_slot, pf.max_points, [&](const float4& q) {
            float v = w[0] * q.x + w[1] * q.y + w[2] * q.z + w[3] * q.w
                    + w[4] * (q.x - mx) + w[5] * (q.y - my) + w[6] * (q.z - mz)
                    + w[7] * (q.x - cx) + w[8] * (q.y - cy) + w[9] * (q.z - cz);
            v = fmaxf(s * v + t, 0.f);
            best = fmaxf(best, v);
        });
        out[c] = best;
    }
}

static void enqueue_pillar_feature_net(const uint32_t* d_list, const int* d_m, int max_pillars, const GridParams& g,
                                       const uint32_t* d_grid_idx, const int* d_slot_cnt, const float4* d_ring,
                                       const PFNParams& pf, float* d_pseudo, uint8_t* d_act0, int* d_tog0,
                                       const FrameState* d_fs, cudaStream_t st)
{
    int blocks = std::min(max_pillars, g_num_sms * 32);
    pillar_feature_net<<<blocks, pf.C, 0, st>>>(d_list, d_m, g, d_grid_idx, d_slot_cnt, d_ring, pf, d_pseudo, d_act0,
                                                d_tog0, d_fs);
    KERNEL_CHECK("pillar_feature_net");
}
