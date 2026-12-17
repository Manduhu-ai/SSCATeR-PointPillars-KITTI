#pragma once

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                              \
    do {                                                                                              \
        cudaError_t e_ = (call);                                                                      \
        if (e_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "CUDA error '%s' at %s:%d: %s\n", #call, __FILE__, __LINE__,              \
                    cudaGetErrorString(e_));                                                          \
            exit(EXIT_FAILURE);                                                                       \
        }                                                                                             \
    } while (0)

static bool g_debug_sync = false;

#define KERNEL_CHECK(name)                                                                            \
    do {                                                                                              \
        cudaError_t e_ = cudaGetLastError();                                                          \
        if (e_ == cudaSuccess && g_debug_sync) e_ = cudaDeviceSynchronize();                          \
        if (e_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "Kernel '%s' failed (%s:%d): %s\n", name, __FILE__, __LINE__,             \
                    cudaGetErrorString(e_));                                                          \
            exit(EXIT_FAILURE);                                                                       \
        }                                                                                             \
    } while (0)

struct StepProfiler {
    bool on = false;
    std::vector<std::string> names;
    std::vector<int> count_idx;
    std::vector<double> ms;
    std::vector<double> rows;
    std::vector<long long> calls;
    std::vector<cudaEvent_t> pool;
    struct Step { int label; int ev; };
    std::vector<Step> steps;
    int n_used = 0, n_chunks = 0;

    int find(const std::string& name, int cidx) {
        for (size_t i = 0; i < names.size(); ++i) if (names[i] == name) return (int)i;
        names.push_back(name); count_idx.push_back(cidx); ms.push_back(0.0); rows.push_back(0.0); calls.push_back(0);
        return (int)names.size() - 1;
    }
    cudaEvent_t next_event() {
        if (n_used == (int)pool.size()) { cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); pool.push_back(e); }
        return pool[n_used++];
    }
    void begin(cudaStream_t st, const std::string& name, int cidx = -1) {
        if (!on) return;
        Step s; s.label = find(name, cidx); s.ev = n_used;
        CUDA_CHECK(cudaEventRecord(next_event(), st));
        next_event();
        steps.push_back(s);
    }
    void end(cudaStream_t st) {
        if (!on) return;
        CUDA_CHECK(cudaEventRecord(pool[steps.back().ev + 1], st));
    }
    void collect(const int* counts, bool skip = false) {
        if (!on) return;
        if (skip) { steps.clear(); n_used = 0; return; }
        for (const Step& s : steps) {
            float t = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&t, pool[s.ev], pool[s.ev + 1]));
            ms[s.label] += t;
            calls[s.label] += 1;
            if (count_idx[s.label] >= 0) rows[s.label] += counts[count_idx[s.label]];
        }
        steps.clear();
        n_used = 0;
        ++n_chunks;
    }
    void print() const {
        if (!on || n_chunks == 0) return;
        std::vector<int> order(names.size());
        double total = 0.0;
        for (size_t i = 0; i < names.size(); ++i) { order[i] = (int)i; total += ms[i]; }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return ms[a] > ms[b]; });
        printf("\nGPU time per step (--profile, average per chunk over %d chunks):\n", n_chunks);
        printf("  %-44s %9s %7s %8s %14s\n", "step", "ms", "%", "launches", "changed sites");
        for (int i : order) {
            printf("  %-44s %9.4f %6.1f%% %8.1f", names[i].c_str(), ms[i] / n_chunks, 100.0 * ms[i] / total,
                   (double)calls[i] / n_chunks);
            if (count_idx[i] >= 0) printf(" %14.0f", rows[i] / n_chunks);
            printf("\n");
        }
        printf("  %-44s %9.4f\n", "sum of all steps", total / n_chunks);
    }
};
static StepProfiler g_prof;

constexpr float PP_PI = 3.14159265358979323846f;
constexpr int   WORD_BITS = 32;

static inline int div_up(long long a, long long b) { return (int)((a + b - 1) / b); }

static int g_num_sms = 16;
static inline int grid_for(long long max_threads, int tpb, int blocks_per_sm = 8) {
    long long b = (max_threads + tpb - 1) / tpb;
    long long cap = (long long)g_num_sms * blocks_per_sm;
    if (b > cap) b = cap;
    return (int)(b < 1 ? 1 : b);
}

enum : uint32_t {
    FLAG_NONZERO = 1u,
    FLAG_TOGGLED = 2u,
    FLAG_ACTIVE  = 4u,
};

struct PPConfig {
    float min_x = 0.0f,    max_x = 80.64f;
    float min_y = -40.32f, max_y = 40.32f;
    float min_z = -11.0f,  max_z = 11.0f;
    float voxel_x = 0.16f, voxel_y = 0.16f;

    int num_slots = 10;
    int points_per_slot = 20;
    int max_points_per_frame = 40000;
    bool pfn_include_padding = true;

    int pfn_channels = 64;
    int block_channels[3] = {64, 64, 64};
    int up_channels[3] = {64, 64, 64};
    int num_subm[3] = {3, 5, 5};
    int pfn_features = 9;
    int pfn_max_points = 0;
    bool keep_first_points = false;
    bool dense = false;
    int conv_kernel = 3, conv_pad = 1;
    int deconv_stride[3] = {1, 2, 4};
    int deconv_kernel[3] = {3, 3, 3};
    int deconv_pad[3] = {1, 1, 1};

    int nb_anchors = 21;
    int nb_classes = 1;
    float anchor_center_offset = 0.5f;
    float angle_sign = -1.0f;
    int head_format = 0;
    bool anchors_span_range = false;
    float dir_offset = 0.78539f;
    int num_dir_bins = 2;

    float score_thresh = 0.3f;
    float nms_iou_thresh = 0.1f;
    int nms_pre_max = 1000;
    int nms_post_max = 500;
    bool nms_per_class = false;

    int refresh_period = 1000;
    float delta_eps = 0.0f;
    uint32_t seed = 1234;
    bool use_graph = true;
    bool overlap = false;
    bool fp16 = false;
    int deep_every = 1;
    bool graph_stage_times = false;

    int nx() const { return (int)std::lround((max_x - min_x) / voxel_x); }
    int ny() const { return (int)std::lround((max_y - min_y) / voxel_y); }
    int head_nx() const { return nx() / 2; }
    int head_ny() const { return ny() / 2; }
    int head_channels() const {
        return head_format == 1 ? nb_anchors * (nb_classes + 7 + num_dir_bins) : nb_anchors * (9 + nb_classes);
    }
    void set_channels(int c) { for (int k = 0; k < 3; ++k) { block_channels[k] = c; up_channels[k] = c; } }
    int concat_channels() const { return up_channels[0] + up_channels[1] + up_channels[2]; }

    int off_cls() const { return 0; }
    int off_box() const { return nb_anchors * nb_classes; }
    int off_dir() const { return nb_anchors * (nb_classes + 7); }

    int off_occ()  const { return 0; }
    int off_loc()  const { return nb_anchors; }
    int off_size() const { return 4 * nb_anchors; }
    int off_ang()  const { return 7 * nb_anchors; }
    int off_hdg()  const { return 8 * nb_anchors; }
    int off_clf()  const { return 9 * nb_anchors; }
};

struct FrameState {
    int frame;
    int slot;
    int n_new;
    int pad;
};

struct GridParams {
    float min_x, min_y, min_z, max_z;
    float vx, vy;
    int nx, ny;
    int num_slots;
    int pps;
};

static inline GridParams make_grid_params(const PPConfig& c) {
    GridParams g;
    g.min_x = c.min_x; g.min_y = c.min_y; g.min_z = c.min_z; g.max_z = c.max_z;
    g.vx = c.voxel_x;  g.vy = c.voxel_y;
    g.nx = c.nx();     g.ny = c.ny();
    g.num_slots = c.num_slots;
    g.pps = c.points_per_slot;
    return g;
}

__host__ __device__ __forceinline__ int point_to_pillar(float x, float y, float z, const GridParams& g) {
    if (!(z >= g.min_z && z < g.max_z)) return -1;
    float fx = (x - g.min_x) / g.vx;
    float fy = (y - g.min_y) / g.vy;
    if (!(fx >= 0.0f && fx < (float)g.nx && fy >= 0.0f && fy < (float)g.ny)) return -1;
    int ix = (int)fx;
    int iy = (int)fy;
    if (ix >= g.nx) ix = g.nx - 1;
    if (iy >= g.ny) iy = g.ny - 1;
    return ix * g.ny + iy;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint32_t next() {
        uint64_t old = s;
        s = old * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = (uint32_t)(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
    }
    float uniform() { return (next() >> 8) * (1.0f / 16777216.0f); }
    float uniform(float a, float b) { return a + (b - a) * uniform(); }
    float normal() {
        float u1 = uniform(), u2 = uniform();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * PP_PI * u2);
    }
};
