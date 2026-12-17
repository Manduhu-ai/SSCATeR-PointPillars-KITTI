#pragma once
#include "params.cuh"

struct Box3D {
    float x, y, z;
    float l, w, h;
    float yaw;
    float score;
    float heading;
    int cls;
    int id;
};

constexpr int NMS_TPB = 64;
constexpr int NMS_MAX_BOXES = 4096;

__host__ __device__ inline void box_corners_bev(float cx, float cy, float l, float w, float yaw, float* px, float* py)
{
    float c = cosf(yaw), s = sinf(yaw);
    const float dx[4] = { 0.5f * l, -0.5f * l, -0.5f * l,  0.5f * l};
    const float dy[4] = { 0.5f * w,  0.5f * w, -0.5f * w, -0.5f * w};
    for (int i = 0; i < 4; ++i) {
        px[i] = cx + dx[i] * c - dy[i] * s;
        py[i] = cy + dx[i] * s + dy[i] * c;
    }
}

__host__ __device__ inline float rotated_iou_bev(float ax, float ay, float al, float aw, float ayaw,
                                                 float bx, float by, float bl, float bw, float byaw)
{
    float area_a = al * aw, area_b = bl * bw;
    if (!(area_a > 0.f) || !(area_b > 0.f)) return 0.f;
    float ra = 0.5f * sqrtf(al * al + aw * aw), rb = 0.5f * sqrtf(bl * bl + bw * bw);
    float ddx = bx - ax, ddy = by - ay;
    if (ddx * ddx + ddy * ddy > (ra + rb) * (ra + rb)) return 0.f;

    float px[16], py[16], qx[16], qy[16];
    box_corners_bev(ax, ay, al, aw, ayaw, px, py);
    float cxs[4], cys[4];
    box_corners_bev(bx, by, bl, bw, byaw, cxs, cys);
    int n = 4;
    for (int e = 0; e < 4 && n > 0; ++e) {
        float x1 = cxs[e], y1 = cys[e], x2 = cxs[(e + 1) & 3], y2 = cys[(e + 1) & 3];
        float ex = x2 - x1, ey = y2 - y1;
        int m = 0;
        for (int i = 0; i < n; ++i) {
            int j = (i + 1 == n) ? 0 : i + 1;
            float si = ex * (py[i] - y1) - ey * (px[i] - x1);
            float sj = ex * (py[j] - y1) - ey * (px[j] - x1);
            bool in_i = si >= 0.f, in_j = sj >= 0.f;
            if (in_i) { qx[m] = px[i]; qy[m] = py[i]; ++m; }
            if (in_i != in_j) {
                float tt = si / (si - sj);
                qx[m] = px[i] + tt * (px[j] - px[i]);
                qy[m] = py[i] + tt * (py[j] - py[i]);
                ++m;
            }
        }
        n = m;
        for (int i = 0; i < n; ++i) { px[i] = qx[i]; py[i] = qy[i]; }
    }
    float inter = 0.f;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1 == n) ? 0 : i + 1;
        inter += px[i] * py[j] - px[j] * py[i];
    }
    inter = fmaxf(0.5f * inter, 0.f);
    float uni = area_a + area_b - inter;
    return (uni > 0.f) ? inter / uni : 0.f;
}

__host__ __device__ inline bool iou_may_exceed(float ax, float ay, float al, float aw, float ayaw,
                                               float bx, float by, float bl, float bw, float byaw, float thresh)
{
    const float aa = al * aw, ab = bl * bw;
    if (!(aa > 0.f) || !(ab > 0.f)) return false;
    if (fminf(aa, ab) <= thresh * fmaxf(aa, ab)) return false;
    const float ca = fabsf(cosf(ayaw)), sa = fabsf(sinf(ayaw));
    const float cb = fabsf(cosf(byaw)), sb = fabsf(sinf(byaw));
    const float hxa = 0.5f * (al * ca + aw * sa), hya = 0.5f * (al * sa + aw * ca);
    const float hxb = 0.5f * (bl * cb + bw * sb), hyb = 0.5f * (bl * sb + bw * cb);
    if (fabsf(bx - ax) > hxa + hxb || fabsf(by - ay) > hya + hyb) return false;
    return true;
}

constexpr int SORT_PER_BLOCK = 64;
__global__ void rank_sort_boxes(const Box3D* __restrict__ in, const int* __restrict__ d_n, Box3D* __restrict__ out)
{
    __shared__ float s_score[256];
    __shared__ int s_id[256];
    __shared__ int s_part[4][SORT_PER_BLOCK];
    const int n = *d_n;
    const int il = threadIdx.x & (SORT_PER_BLOCK - 1), q = threadIdx.x >> 6;
    for (int i0 = blockIdx.x * SORT_PER_BLOCK; i0 < n; i0 += gridDim.x * SORT_PER_BLOCK) {
        const int i = i0 + il;
        float si = 0.f; int idi = 0;
        if (i < n) { si = in[i].score; idi = in[i].id; }
        int rank = 0;
        for (int base = 0; base < n; base += 256) {
            const int j = base + threadIdx.x;
            s_score[threadIdx.x] = (j < n) ? in[j].score : -1.f;
            s_id[threadIdx.x] = (j < n) ? in[j].id : 0x7fffffff;
            __syncthreads();
            const int lim = min(min(256, n - base), q * 64 + 64);
            if (i < n)
                for (int k = q * 64; k < lim; ++k)
                    rank += (s_score[k] > si) || (s_score[k] == si && s_id[k] < idi);
            __syncthreads();
        }
        s_part[q][il] = rank;
        __syncthreads();
        if (q == 0 && i < n) out[s_part[0][il] + s_part[1][il] + s_part[2][il] + s_part[3][il]] = in[i];
        __syncthreads();
    }
}

constexpr int NMS_MASK_TPB = 256;
__global__ void __launch_bounds__(NMS_MASK_TPB) nms_mask_kernel(const Box3D* __restrict__ boxes,
                                                                const int* __restrict__ d_n, float thresh,
                                                                int per_class, unsigned long long* __restrict__ mask)
{
    const int n = *d_n;
    const int col_blocks = (n + NMS_TPB - 1) / NMS_TPB;
    const int row_blk = blockIdx.y, col_blk = blockIdx.x;
    if (row_blk >= col_blocks || col_blk >= col_blocks || row_blk > col_blk) return;
    const int row_size = min(n - row_blk * NMS_TPB, NMS_TPB);
    const int col_size = min(n - col_blk * NMS_TPB, NMS_TPB);
    const int il = threadIdx.x & (NMS_TPB - 1), q = threadIdx.x >> 6;

    __shared__ float sb[NMS_TPB][6];
    __shared__ unsigned long long sbits[4][NMS_TPB];
    if ((int)threadIdx.x < col_size) {
        const Box3D& b = boxes[col_blk * NMS_TPB + threadIdx.x];
        sb[threadIdx.x][0] = b.x; sb[threadIdx.x][1] = b.y; sb[threadIdx.x][2] = b.l;
        sb[threadIdx.x][3] = b.w; sb[threadIdx.x][4] = b.yaw; sb[threadIdx.x][5] = (float)b.cls;
    }
    __syncthreads();
    unsigned long long bits = 0ULL;
    if (il < row_size) {
        const Box3D bi = boxes[row_blk * NMS_TPB + il];
        const int start = max((row_blk == col_blk) ? il + 1 : 0, q * 16);
        const int stop = min(col_size, q * 16 + 16);
        for (int j = start; j < stop; ++j) {
            if (per_class && (int)sb[j][5] != bi.cls) continue;
            if (!iou_may_exceed(bi.x, bi.y, bi.l, bi.w, bi.yaw, sb[j][0], sb[j][1], sb[j][2], sb[j][3], sb[j][4], thresh))
                continue;
            const float iou = rotated_iou_bev(bi.x, bi.y, bi.l, bi.w, bi.yaw, sb[j][0], sb[j][1], sb[j][2], sb[j][3], sb[j][4]);
            if (iou > thresh) bits |= 1ULL << j;
        }
    }
    sbits[q][il] = bits;
    __syncthreads();
    if (q == 0 && il < row_size)
        mask[(size_t)(row_blk * NMS_TPB + il) * col_blocks + col_blk] = sbits[0][il] | sbits[1][il] | sbits[2][il] | sbits[3][il];
}

constexpr int GREEDY_TPB = 256;
constexpr int GREEDY_ROWS = 32;
__device__ __forceinline__ void greedy_load_rows(unsigned long long (*dst)[64], const unsigned long long* __restrict__ mask,
                                                 int chunk, int n, int col_blocks, int t0, int nt)
{
    for (int e = t0; e < GREEDY_ROWS * col_blocks; e += nt) {
        const int r = e / col_blocks, wd = e - r * col_blocks;
        const int i = chunk * GREEDY_ROWS + r;
        dst[r][wd] = (i < n) ? mask[(size_t)i * col_blocks + wd] : 0ULL;
    }
}

__global__ void __launch_bounds__(GREEDY_TPB) nms_greedy(const unsigned long long* __restrict__ mask,
                                                         const int* __restrict__ d_n, int max_out,
                                                         int* __restrict__ keep, int* __restrict__ n_keep)
{
    __shared__ unsigned long long sRows[2][GREEDY_ROWS][64];
    __shared__ unsigned long long sRemoved[64];
    __shared__ int sCnt, sStop;
    const int n = *d_n;
    const int col_blocks = (n + NMS_TPB - 1) / NMS_TPB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_chunks = (n + GREEDY_ROWS - 1) / GREEDY_ROWS;
    if (tid < 64) sRemoved[tid] = 0ULL;
    if (tid == 0) { sCnt = 0; sStop = 0; }
    greedy_load_rows(sRows[0], mask, 0, n, col_blocks, tid, GREEDY_TPB);
    __syncthreads();
    for (int k = 0; k < n_chunks; ++k) {
        const int cur = k & 1;
        if (warp == 0) {
            int cnt = sCnt;
            for (int r = 0; r < GREEDY_ROWS; ++r) {
                const int i = k * GREEDY_ROWS + r;
                if (i >= n || cnt >= max_out) break;
                const int w = i >> 6, b = i & 63;
                if (!((sRemoved[w] >> b) & 1ULL)) {
                    if (lane == 0) keep[cnt] = i;
                    ++cnt;
                    if (lane >= w && lane < col_blocks) sRemoved[lane] |= sRows[cur][r][lane];
                    if (lane + 32 >= w && lane + 32 < col_blocks) sRemoved[lane + 32] |= sRows[cur][r][lane + 32];
                }
                __syncwarp();
            }
            if (lane == 0) { sCnt = cnt; if (cnt >= max_out) sStop = 1; }
        } else if (k + 1 < n_chunks) {
            greedy_load_rows(sRows[cur ^ 1], mask, k + 1, n, col_blocks, tid - 32, GREEDY_TPB - 32);
        }
        __syncthreads();
        if (sStop) break;
    }
    if (tid == 0) *n_keep = sCnt;
}

__global__ void gather_kept_boxes(const Box3D* __restrict__ sorted, const int* __restrict__ keep,
                                  const int* __restrict__ n_keep, int max_out, Box3D* __restrict__ out)
{
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < max_out; k += gridDim.x * blockDim.x)
        if (k < *n_keep) out[k] = sorted[keep[k]];
}
