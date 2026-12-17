#include "params.cuh"
#include "recv_queue.cuh"
#include "grid_queue.cuh"
#include "scan.cuh"
#include "pillar_feature_net.cuh"
#include "sparse_conv.cuh"
#include "nms.cuh"
#include "detection_head.cuh"
#include "weights.cuh"
#include "lidar_input.cuh"

#include <chrono>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
#define PP_GRAPH_EVENTS 1
#else
#define PP_GRAPH_EVENTS 0
#endif

static void record_event(cudaEvent_t e, cudaStream_t st, bool in_graph)
{
#if PP_GRAPH_EVENTS
    if (in_graph) { CUDA_CHECK(cudaEventRecordWithFlags(e, st, cudaEventRecordExternal)); return; }
#else
    if (in_graph) return;
#endif
    CUDA_CHECK(cudaEventRecord(e, st));
}

static void instantiate_graph(cudaGraphExec_t* x, cudaGraph_t g)
{
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11040
    CUDA_CHECK(cudaGraphInstantiateWithFlags(x, g, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(x, g, nullptr, nullptr, 0));
#endif
}

struct StageTimes {
    double update = 0, pfn = 0, backbone = 0, front = 0, head = 0, decode = 0, nms = 0, latency = 0;
    int n = 0;
};

struct ChunkResult {
    int frame = 0, n_points = 0, n_cand = 0, n_det = 0;
    bool deep = true;
    bool full = false;
    double gpu_ms = 0.0;
    const Box3D* boxes = nullptr;
    const int* counts = nullptr;
};

struct Pipeline {
    PPConfig cfg;
    GridParams gp;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr;

    RecvQueue recv;
    GridQueue grid;

    ActGroup G0, G1, G2, G3, GD[3];
    ActGroup G2S;

    SparseLevel P;
    std::vector<SparseLevel> B[3];
    SparseLevel HC, HEAD;
    SparseLevel B2S;

    std::vector<SparseConvLayer> blk[3];
    SparseConvLayer deconv[3];
    SparseConvLayer head;

    std::vector<float> h_pfn_w, h_pfn_s, h_pfn_t;
    float *d_pfn_w = nullptr, *d_pfn_s = nullptr, *d_pfn_t = nullptr;
    std::vector<float> anchors, head_bias;

    SparseConvContext ctx;
    HeadDecoder decoder;
    NmsStage nms;
    FrameState* d_fs = nullptr;
    FrameState* h_fs = nullptr;
    bool shadow = false;
    int n_counts = 0;
    size_t max_delta = 0;

    cudaGraph_t gA[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaGraphExec_t xA[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaGraph_t gB[2] = {nullptr, nullptr}, gD[2] = {nullptr, nullptr}, gN[2] = {nullptr, nullptr};
    cudaGraphExec_t xB[2] = {nullptr, nullptr}, xD[2] = {nullptr, nullptr}, xN[2] = {nullptr, nullptr};

    cudaEvent_t ev[2][6];
    cudaEvent_t en[2][3];
    bool stage_times = true;
    struct Pending { bool valid = false; int frame = 0, n_points = 0; bool deep = true, full = false; } pend[2];

    int frame = 0;
    StageTimes times;
    StageTimes times_full;

    explicit Pipeline(const PPConfig& c) : cfg(c) {}

    std::string level_name(int b, int i) const {
        char buf[64];
        if (i == 0) snprintf(buf, sizeof(buf), "block%d.conv0", b + 1);
        else snprintf(buf, sizeof(buf), "block%d.subm%d", b + 1, i);
        return buf;
    }

    void build(const std::string& weight_dir, bool kernel_yx = false, bool strict_weights = false) {
        gp = make_grid_params(cfg);
        CUDA_CHECK(cudaStreamCreate(&st));
        CUDA_CHECK(cudaStreamCreate(&st2));
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < 6; ++i) CUDA_CHECK(cudaEventCreate(&ev[p][i]));
            for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaEventCreate(&en[p][i]));
        }
        shadow = cfg.deep_every > 1;
        stage_times = !cfg.use_graph || (cfg.graph_stage_times && PP_GRAPH_EVENTS);

        const int NX = gp.nx, NY = gp.ny;
        if (NX % 8 != 0 || NY % 8 != 0) {
            fprintf(stderr, "grid %d x %d must be divisible by 8 (three stride-2 levels)\n", NX, NY);
            exit(1);
        }
        const int CP = cfg.pfn_channels;
        const int* CB = cfg.block_channels;
        const int U = cfg.up_channels[0];
        const int CC = cfg.concat_channels();
        const int K = cfg.conv_kernel, PAD = cfg.conv_pad;
        const bool dense = cfg.dense;
        if (cfg.pfn_channels > 1024) { fprintf(stderr, "pfn_channels must be <= 1024\n"); exit(1); }
        if (cfg.up_channels[1] != U || cfg.up_channels[2] != U) {
            fprintf(stderr, "the three deconvs must have the same number of output channels\n");
            exit(1);
        }
        if (cfg.pfn_features != 9 && cfg.pfn_features != 10) { fprintf(stderr, "pfn_features must be 9 or 10\n"); exit(1); }

        recv.alloc(cfg.num_slots, cfg.max_points_per_frame, st);
        grid.alloc(gp, cfg.max_points_per_frame, cfg.keep_first_points, st);

        int n1 = (NX / 2) * (NY / 2), n2 = (NX / 4) * (NY / 4), n3 = (NX / 8) * (NY / 8);
        G0.alloc("pillars", NX * NY, false);
        G1.alloc("block1", n1, true);
        G2.alloc("block2", n2, true);
        G3.alloc("block3", n3, true);
        for (int k = 0; k < 3; ++k) GD[k].alloc("deconv" + std::to_string(k + 1), n1, true);

        WeightSource ws(weight_dir, cfg.seed, kernel_yx, strict_weights);

        P.alloc("pseudo_image", NX, NY, CP, true);
        P.groups[0] = &G0; P.owner[0] = false; P.identity = true;
        P.h_bn_s.assign(CP, 1.f); P.h_bn_t.assign(CP, 0.f); P.upload_bn();

        {
            const int NF = cfg.pfn_features;
            std::vector<float> w_pt;
            if (ws.load("pfn.weight.bin", w_pt, (size_t)CP * NF)) {
                h_pfn_w.resize((size_t)NF * CP);
                for (int c = 0; c < CP; ++c) for (int k = 0; k < NF; ++k) h_pfn_w[k * CP + c] = w_pt[c * NF + k];
            } else {
                ws.normal(h_pfn_w, (size_t)NF * CP, std::sqrt(2.0f / (float)NF) * 0.5f);
            }
            ws.bn("pfn", h_pfn_s, h_pfn_t, CP);
            CUDA_CHECK(cudaMalloc(&d_pfn_w, h_pfn_w.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pfn_s, CP * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pfn_t, CP * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_pfn_w, h_pfn_w.data(), h_pfn_w.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pfn_s, h_pfn_s.data(), CP * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pfn_t, h_pfn_t.data(), CP * sizeof(float), cudaMemcpyHostToDevice));
        }

        ActGroup* Gb[3] = {&G1, &G2, &G3};
        for (int b = 0; b < 3; ++b) {
            B[b].resize(1 + cfg.num_subm[b]);
            blk[b].resize(1 + cfg.num_subm[b]);
        }
        for (int b = 0; b < 3; ++b) {
            int nl = 1 + cfg.num_subm[b];
            int bx = NX >> (b + 1), by = NY >> (b + 1);
            for (int i = 0; i < nl; ++i) {
                SparseLevel& L = B[b][i];
                L.alloc(level_name(b, i), bx, by, CB[b], true);
                L.groups[0] = Gb[b];
                L.owner[0] = (i == 0) && !dense;
                SparseConvLayer& Ly = blk[b][i];
                Ly.name = level_name(b, i);
                Ly.K = K; Ly.P = PAD;
                Ly.S = (i == 0) ? 2 : 1;
                Ly.transposed = false;
                Ly.Cin = (i == 0) ? (b == 0 ? CP : CB[b - 1]) : CB[b];
                Ly.Cout = CB[b];
                Ly.in = (i == 0) ? (b == 0 ? &P : &B[b - 1].back()) : &B[b][i - 1];
                Ly.out = &L;
                Ly.mode = (i == 0 && !dense) ? SCATTER_NEW_GROUP : SCATTER_SUBM;
                Ly.out_group = Gb[b];
                size_t nW = (size_t)K * K * Ly.Cout * Ly.Cin;
                std::vector<float> w_pt;
                if (ws.load(Ly.name + ".weight.bin", w_pt, nW)) Ly.h_W = conv_weight_from_pytorch(w_pt, Ly.Cout, Ly.Cin, K, ws.kernel_yx);
                else ws.normal(Ly.h_W, nW, std::sqrt(2.0f / (float)(Ly.Cin * K * K)));
                Ly.upload(cfg.fp16);
                ws.bn(Ly.name, L.h_bn_s, L.h_bn_t, CB[b]);
                L.upload_bn();
            }
        }

        HC.alloc("concat", NX / 2, NY / 2, CC, true);
        HC.n_slices = 3;
        HC.h_bn_s.resize(CC); HC.h_bn_t.resize(CC);
        for (int k = 0; k < 3; ++k) {
            HC.groups[k] = &GD[k];
            HC.owner[k] = !dense;
            SparseConvLayer& D = deconv[k];
            D.name = "deconv" + std::to_string(k + 1);
            D.K = cfg.deconv_kernel[k]; D.S = cfg.deconv_stride[k]; D.P = cfg.deconv_pad[k];
            D.transposed = true;
            D.Cin = CB[k]; D.Cout = U;
            D.in = &B[k].back(); D.out = &HC; D.out_ch_off = k * U;
            D.mode = dense ? SCATTER_SUBM : SCATTER_NEW_GROUP; D.out_group = &GD[k];
            if ((NX >> (k + 1)) * D.S != NX / 2) { fprintf(stderr, "deconv%d stride does not reach 1/2 res\n", k + 1); exit(1); }
            size_t nW = (size_t)D.K * D.K * U * CB[k];
            std::vector<float> w_pt;
            if (ws.load(D.name + ".weight.bin", w_pt, nW)) D.h_W = deconv_weight_from_pytorch(w_pt, CB[k], U, D.K, ws.kernel_yx);
            else ws.normal(D.h_W, nW, std::sqrt(2.0f / (float)(CB[k] * D.K * D.K)) * std::sqrt((float)(D.S * D.S)));
            D.upload(cfg.fp16);
            std::vector<float> s, t;
            ws.bn(D.name, s, t, U);
            for (int c = 0; c < U; ++c) { HC.h_bn_s[k * U + c] = s[c]; HC.h_bn_t[k * U + c] = t[c]; }
        }
        HC.upload_bn();

        const int NH = cfg.head_channels();
        HEAD.alloc("head", NX / 2, NY / 2, NH, false);
        head.name = "head";
        head.K = 1; head.S = 1; head.P = 0; head.transposed = false;
        head.Cin = CC; head.Cout = NH;
        head.in = &HC; head.out = &HEAD; head.mode = SCATTER_HEAD;
        {
            const bool opc = cfg.head_format == 1;
            const int A = cfg.nb_anchors, NC = cfg.nb_classes;
            std::vector<float> w_pt;
            if (ws.load("head.weight.bin", w_pt, (size_t)NH * CC)) head.h_W = conv_weight_from_pytorch(w_pt, NH, CC, 1);
            else {
                ws.normal(head.h_W, (size_t)NH * CC, 0.01f);
                Rng r2(cfg.seed + 99u);
                const int s0 = opc ? cfg.off_cls() : cfg.off_occ(), s1 = s0 + (opc ? A * NC : A);
                for (int f = s0; f < s1; ++f)
                    for (int c = 0; c < CC; ++c) head.h_W[(size_t)f * CC + c] = 0.08f * r2.normal();
                const int c0 = opc ? cfg.off_dir() : cfg.off_clf();
                for (int f = c0; f < NH; ++f)
                    for (int c = 0; c < CC; ++c) head.h_W[(size_t)f * CC + c] = 0.08f * r2.normal();
            }
            head.upload(cfg.fp16);
            if (!ws.load("head.bias.bin", head_bias, NH)) {
                head_bias.assign(NH, 0.f);
                if (opc) for (int j = 0; j < A * NC; ++j) head_bias[cfg.off_cls() + j] = -1.0f;
                else for (int a = 0; a < A; ++a) head_bias[cfg.off_occ() + a] = -1.0f;
            }
            if (!ws.load("anchors.bin", anchors, (size_t)cfg.nb_anchors * 5, true))
                anchors = opc ? openpcdet_kitti_anchors(cfg.nb_anchors) : default_anchors(cfg.nb_anchors);
        }

        if (shadow) {
            SparseLevel& last2 = B[1].back();
            G2S.alloc("block2_sent", n2, false);
            G2S.d_src = G2.d_act;
            B2S.alloc_shadow(last2, last2.name + "_sent");
            B2S.groups[0] = &G2S; B2S.owner[0] = !dense;
            blk[1].back().touched2 = B2S.d_touched;
            blk[2][0].in = &B2S;
        }

        n_counts = 0;
        P.count_idx = n_counts++;
        for (int b = 0; b < 3; ++b) for (auto& L : B[b]) L.count_idx = n_counts++;
        HC.count_idx = n_counts++;
        if (shadow) B2S.count_idx = n_counts++;

        max_delta = (size_t)P.n_sites * P.C;
        for (int b = 0; b < 3; ++b) for (auto& L : B[b]) max_delta = std::max(max_delta, (size_t)L.n_sites * L.C);
        max_delta = std::max(max_delta, (size_t)HC.n_sites * HC.C);
        ctx.stream = st;
        ctx.delta_eps = cfg.delta_eps;
        ctx.fp16 = cfg.fp16;
        ctx.alloc(P.n_sites, max_delta, n_counts);

        decoder.alloc(cfg, anchors, head_bias, GD[0].d_act, GD[1].d_act, GD[2].d_act);
        nms.alloc(decoder.K, cfg.nms_post_max, n_counts, cfg.nms_iou_thresh, cfg.nms_per_class);

        CUDA_CHECK(cudaMalloc(&d_fs, sizeof(FrameState)));
        CUDA_CHECK(cudaMallocHost(&h_fs, 2 * sizeof(FrameState)));
        memset(h_fs, 0, 2 * sizeof(FrameState));

        reset_state();
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (cfg.use_graph) capture_graphs();
    }

    void reset_state() {
        const bool d = cfg.dense;
        G0.reset(st); G1.reset(st, d); G2.reset(st, d); G3.reset(st, d);
        for (int k = 0; k < 3; ++k) GD[k].reset(st, d);
        P.reset(st, d);
        for (int b = 0; b < 3; ++b) for (auto& L : B[b]) L.reset(st, d);
        HC.reset(st, d);
        HEAD.reset(st);
        if (shadow) { G2S.reset(st, d); B2S.reset(st, d); }
    }

    size_t device_bytes() const {
        size_t b = grid.bytes() + recv.bytes() + P.bytes() + HC.bytes() + HEAD.bytes() + B2S.bytes()
                 + ctx.bytes(max_delta, P.n_sites);
        for (int k = 0; k < 3; ++k) for (auto& L : B[k]) b += L.bytes();
        return b;
    }

    void enqueue_A(bool deep, int p, bool in_graph) {
        CUDA_CHECK(cudaMemsetAsync(ctx.d_counts, 0, (size_t)n_counts * sizeof(int), st));

        g_prof.begin(st, "points -> grid queue (3 kernels)");
        enqueue_grid_update(grid, recv, d_fs, P.d_touched, st);
        g_prof.end(st);
        enqueue_compact(ctx, P);
        if (stage_times) record_event(ev[p][1], st, in_graph);

        PFNParams pf;
        pf.w = d_pfn_w; pf.bn_s = d_pfn_s; pf.bn_t = d_pfn_t; pf.C = cfg.pfn_channels;
        pf.n_feat = cfg.pfn_features;
        pf.max_points = cfg.pfn_max_points > 0 ? cfg.pfn_max_points : cfg.num_slots * cfg.points_per_slot;
        pf.include_padding = cfg.pfn_include_padding ? 1 : 0;
        pf.z_center = 0.5f * (cfg.min_z + cfg.max_z);
        g_prof.begin(st, "pillar feature net", P.count_idx);
        enqueue_pillar_feature_net(ctx.compactor.d_list, ctx.d_counts + P.count_idx, P.n_sites, gp, grid.d_idx,
                                   grid.d_slot_cnt, recv.d_points, pf, P.d_z, G0.d_act, G0.d_tog, d_fs, st);
        g_prof.end(st);
        enqueue_fused_level(ctx, P, &blk[0][0], nullptr, d_fs);
        if (stage_times) record_event(ev[p][2], st, in_graph);

        for (int b = 0; b < 3; ++b) {
            if (b == 2 && shadow) {
                if (!deep) break;
                enqueue_compact(ctx, B2S);
                enqueue_fused_level(ctx, B2S, &blk[2][0], nullptr, d_fs);
            }
            const int nl = (int)B[b].size();
            for (int i = 0; i < nl; ++i) {
                enqueue_compact(ctx, B[b][i]);
                if (i + 1 < nl) {
                    enqueue_fused_level(ctx, B[b][i], &blk[b][i + 1], nullptr, d_fs);
                } else {
                    SparseConvLayer* next = (b < 2 && !(b == 1 && shadow)) ? &blk[b + 1][0] : nullptr;
                    enqueue_fused_level(ctx, B[b][i], &deconv[b], next, d_fs);
                }
            }
        }
    }

    void enqueue_B(int p) {
        enqueue_compact(ctx, HC);
        enqueue_fused_level(ctx, HC, &head, nullptr, d_fs);
        nms.enqueue_level_counts(p, ctx.d_counts, st);
    }

    void enqueue_D(int p, cudaStream_t s) {
        decoder.enqueue_decode(HEAD.d_z, s);
        nms.enqueue_candidate_count(p, decoder, s);
    }

    void enqueue_N(int p, cudaStream_t s) { nms.enqueue_nms(p, decoder.d_cand, s); }

    void capture_graphs() {
        for (int deep = shadow ? 0 : 1; deep < 2; ++deep)
            for (int p = 0; p < 2; ++p) {
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                enqueue_A(deep != 0, p, true);
                CUDA_CHECK(cudaStreamEndCapture(st, &gA[deep][p]));
                instantiate_graph(&xA[deep][p], gA[deep][p]);
            }
        for (int p = 0; p < 2; ++p) {
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            enqueue_B(p);
            CUDA_CHECK(cudaStreamEndCapture(st, &gB[p]));
            instantiate_graph(&xB[p], gB[p]);
            CUDA_CHECK(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
            enqueue_D(p, st2);
            CUDA_CHECK(cudaStreamEndCapture(st2, &gD[p]));
            instantiate_graph(&xD[p], gD[p]);
            CUDA_CHECK(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
            enqueue_N(p, st2);
            CUDA_CHECK(cudaStreamEndCapture(st2, &gN[p]));
            instantiate_graph(&xN[p], gN[p]);
        }
    }

    int submit(const float4* h_pts, int n) {
        ++frame;
        const int p = frame & 1, q = p ^ 1;
        if (pend[p].valid) { fprintf(stderr, "submit: buffer %d still holds chunk %d\n", p, pend[p].frame); exit(1); }
        const bool refresh = cfg.refresh_period > 0 && frame > 1 && (frame % cfg.refresh_period) == 0;
        const bool deep = !shadow || refresh || (frame % cfg.deep_every) == 0;

        h_fs[p].frame = frame;
        h_fs[p].slot = frame % cfg.num_slots;
        h_fs[p].n_new = n;
        h_fs[p].pad = 0;

        CUDA_CHECK(cudaStreamWaitEvent(st, en[p][2], 0));
        CUDA_CHECK(cudaEventRecord(ev[p][0], st));
        CUDA_CHECK(cudaMemcpyAsync(d_fs, &h_fs[p], sizeof(FrameState), cudaMemcpyHostToDevice, st));
        recv.upload(h_pts, n, st);
        if (refresh) {
            if (cfg.overlap) CUDA_CHECK(cudaStreamWaitEvent(st, en[q][1], 0));
            reset_state();
            CUDA_CHECK(cudaMemsetAsync(P.d_touched, 1, (size_t)P.n_sites, st));
        }
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xA[deep ? 1 : 0][p], st));
        else enqueue_A(deep, p, false);
        CUDA_CHECK(cudaEventRecord(ev[p][3], st));
        if (cfg.overlap) CUDA_CHECK(cudaStreamWaitEvent(st, en[q][1], 0));
        CUDA_CHECK(cudaEventRecord(ev[p][4], st));
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xB[p], st));
        else enqueue_B(p);
        CUDA_CHECK(cudaEventRecord(ev[p][5], st));

        cudaStream_t sn = cfg.overlap ? st2 : st;
        if (cfg.overlap) CUDA_CHECK(cudaStreamWaitEvent(st2, ev[p][5], 0));
        CUDA_CHECK(cudaEventRecord(en[p][0], sn));
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xD[p], sn));
        else enqueue_D(p, sn);
        CUDA_CHECK(cudaEventRecord(en[p][1], sn));
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xN[p], sn));
        else enqueue_N(p, sn);
        CUDA_CHECK(cudaEventRecord(en[p][2], sn));

        pend[p].valid = true; pend[p].frame = frame; pend[p].n_points = n; pend[p].deep = deep;
        pend[p].full = (frame == 1) || refresh;
        return frame;
    }

    ChunkResult collect(int p) {
        if (!pend[p].valid) { fprintf(stderr, "collect: buffer %d is empty\n", p); exit(1); }
        CUDA_CHECK(cudaEventSynchronize(en[p][2]));
        const int* info = nms.buf[p].h_info;
        ChunkResult r;
        r.frame = pend[p].frame; r.n_points = pend[p].n_points; r.deep = pend[p].deep; r.full = pend[p].full;
        r.n_cand = info[0]; r.n_det = info[1];
        r.boxes = nms.buf[p].h_out;
        r.counts = info + 2;

        auto ms = [](cudaEvent_t a, cudaEvent_t b) { float v = 0.f; CUDA_CHECK(cudaEventElapsedTime(&v, a, b)); return (double)v; };
        StageTimes& T = (cfg.dense && r.full) ? times_full : times;
        if (stage_times) {
            T.update += ms(ev[p][0], ev[p][1]);
            T.pfn += ms(ev[p][1], ev[p][2]);
            T.backbone += ms(ev[p][2], ev[p][3]);
        }
        const double t_front = ms(ev[p][0], ev[p][3]), t_head = ms(ev[p][4], ev[p][5]);
        const double t_decode = ms(en[p][0], en[p][1]), t_nms = ms(en[p][1], en[p][2]);
        T.front += t_front;
        T.head += t_head;
        T.decode += t_decode;
        T.nms += t_nms;
        T.latency += ms(ev[p][0], en[p][2]);
        T.n++;
        r.gpu_ms = t_front + t_head + t_decode + t_nms;
        g_prof.collect(r.counts, cfg.dense && r.full);
        pend[p].valid = false;
        return r;
    }

    long long total_changed(const ChunkResult& r) const {
        long long s = 0;
        for (int i = 0; i < n_counts; ++i) s += r.counts[i];
        return s;
    }

    void dump_weights(const std::string& dir) const {
        auto host_copy = [](const std::vector<float>& v, const std::string& path) { write_floats(path, v.data(), v.size()); };
        host_copy(h_pfn_w, dir + "/pfn_w.bin");
        host_copy(h_pfn_s, dir + "/pfn_s.bin");
        host_copy(h_pfn_t, dir + "/pfn_t.bin");
        for (int b = 0; b < 3; ++b)
            for (size_t i = 0; i < blk[b].size(); ++i) {
                host_copy(blk[b][i].h_W, dir + "/" + blk[b][i].name + ".W.bin");
                host_copy(B[b][i].h_bn_s, dir + "/" + blk[b][i].name + ".s.bin");
                host_copy(B[b][i].h_bn_t, dir + "/" + blk[b][i].name + ".t.bin");
            }
        for (int k = 0; k < 3; ++k) host_copy(deconv[k].h_W, dir + "/" + deconv[k].name + ".W.bin");
        host_copy(HC.h_bn_s, dir + "/concat.s.bin");
        host_copy(HC.h_bn_t, dir + "/concat.t.bin");
        host_copy(head.h_W, dir + "/head.W.bin");
        host_copy(head_bias, dir + "/head.b.bin");
        host_copy(anchors, dir + "/anchors.bin");
        FILE* f = fopen((dir + "/config.txt").c_str(), "w");
        if (!f) { fprintf(stderr, "cannot write %s/config.txt\n", dir.c_str()); exit(EXIT_FAILURE); }
        fprintf(f, "min_x %.9g\nmax_x %.9g\nmin_y %.9g\nmax_y %.9g\nmin_z %.9g\nmax_z %.9g\n", cfg.min_x, cfg.max_x,
                cfg.min_y, cfg.max_y, cfg.min_z, cfg.max_z);
        fprintf(f, "voxel_x %.9g\nvoxel_y %.9g\nnum_slots %d\npoints_per_slot %d\npfn_include_padding %d\n", cfg.voxel_x,
                cfg.voxel_y, cfg.num_slots, cfg.points_per_slot, cfg.pfn_include_padding ? 1 : 0);
        fprintf(f, "pfn_channels %d\nblock_channels %d %d %d\nup_channels %d %d %d\n", cfg.pfn_channels,
                cfg.block_channels[0], cfg.block_channels[1], cfg.block_channels[2], cfg.up_channels[0],
                cfg.up_channels[1], cfg.up_channels[2]);
        fprintf(f, "num_subm %d %d %d\nconv_kernel %d\nconv_pad %d\n", cfg.num_subm[0], cfg.num_subm[1],
                cfg.num_subm[2], cfg.conv_kernel, cfg.conv_pad);
        fprintf(f, "pfn_features %d\npfn_max_points %d\nkeep_first_points %d\ndense %d\n", cfg.pfn_features,
                cfg.pfn_max_points, cfg.keep_first_points ? 1 : 0, cfg.dense ? 1 : 0);
        fprintf(f, "head_format %d\nanchors_span_range %d\ndir_offset %.9g\nnum_dir_bins %d\n", cfg.head_format,
                cfg.anchors_span_range ? 1 : 0, cfg.dir_offset, cfg.num_dir_bins);
        fprintf(f, "deconv_stride %d %d %d\ndeconv_kernel %d %d %d\ndeconv_pad %d %d %d\n", cfg.deconv_stride[0],
                cfg.deconv_stride[1], cfg.deconv_stride[2], cfg.deconv_kernel[0], cfg.deconv_kernel[1], cfg.deconv_kernel[2],
                cfg.deconv_pad[0], cfg.deconv_pad[1], cfg.deconv_pad[2]);
        fprintf(f, "nb_anchors %d\nnb_classes %d\nanchor_center_offset %.9g\nangle_sign %.9g\n", cfg.nb_anchors,
                cfg.nb_classes, cfg.anchor_center_offset, cfg.angle_sign);
        fprintf(f, "score_thresh %.9g\nnms_iou_thresh %.9g\nnms_pre_max %d\nnms_post_max %d\nnms_per_class %d\n",
                cfg.score_thresh, cfg.nms_iou_thresh, cfg.nms_pre_max, cfg.nms_post_max, cfg.nms_per_class ? 1 : 0);
        fprintf(f, "refresh_period %d\ndelta_eps %.9g\nfp16 %d\ndeep_every %d\n", cfg.refresh_period, cfg.delta_eps,
                cfg.fp16 ? 1 : 0, cfg.deep_every);
        fclose(f);
    }

    void dump_level(const SparseLevel& L, const std::string& path, bool z_instead_of_a = false) const {
        std::vector<float> h((size_t)L.n_sites * L.C);
        CUDA_CHECK(cudaMemcpy(h.data(), z_instead_of_a ? L.d_z : L.d_a, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        write_floats(path, h.data(), h.size());
    }

    void dump_frame(const std::string& dir, const ChunkResult& r) const {
        char pre[512];
        snprintf(pre, sizeof(pre), "%s/frame_%05d", dir.c_str(), r.frame);
        std::string p(pre);
        dump_level(P, p + "_pseudo_image.bin");
        for (int b = 0; b < 3; ++b)
            for (auto& L : B[b]) dump_level(L, p + "_" + L.name + ".bin");
        dump_level(HC, p + "_concat.bin");
        dump_level(HEAD, p + "_head.bin", true);
        std::vector<float> bx((size_t)r.n_det * 11);
        for (int i = 0; i < r.n_det; ++i) {
            const Box3D& b = r.boxes[i];
            float v[11] = {b.x, b.y, b.z, b.l, b.w, b.h, b.yaw, b.score, b.heading, (float)b.cls, (float)b.id};
            for (int k = 0; k < 11; ++k) bx[(size_t)i * 11 + k] = v[k];
        }
        write_floats(p + "_boxes.bin", bx.data(), bx.size());
    }

    void free_all() {
        auto destroy = [](cudaGraphExec_t& x, cudaGraph_t& g) {
            if (x) CUDA_CHECK(cudaGraphExecDestroy(x));
            if (g) CUDA_CHECK(cudaGraphDestroy(g));
            x = nullptr; g = nullptr;
        };
        for (int p = 0; p < 2; ++p) {
            destroy(xA[0][p], gA[0][p]); destroy(xA[1][p], gA[1][p]);
            destroy(xB[p], gB[p]); destroy(xD[p], gD[p]); destroy(xN[p], gN[p]);
        }
        recv.free_all(); grid.free_all();
        G0.free_all(); G1.free_all(); G2.free_all(); G3.free_all(); G2S.free_all();
        for (int k = 0; k < 3; ++k) GD[k].free_all();
        P.free_all(); B2S.free_all();
        for (int b = 0; b < 3; ++b) { for (auto& L : B[b]) L.free_all(); for (auto& Ly : blk[b]) Ly.free_all(); }
        for (int k = 0; k < 3; ++k) deconv[k].free_all();
        HC.free_all(); HEAD.free_all(); head.free_all();
        if (d_pfn_w) CUDA_CHECK(cudaFree(d_pfn_w));
        if (d_pfn_s) CUDA_CHECK(cudaFree(d_pfn_s));
        if (d_pfn_t) CUDA_CHECK(cudaFree(d_pfn_t));
        if (d_fs) CUDA_CHECK(cudaFree(d_fs));
        if (h_fs) CUDA_CHECK(cudaFreeHost(h_fs));
        ctx.free_all();
        decoder.free_all();
        nms.free_all();
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < 6; ++i) CUDA_CHECK(cudaEventDestroy(ev[p][i]));
            for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaEventDestroy(en[p][i]));
        }
        CUDA_CHECK(cudaStreamDestroy(st));
        CUDA_CHECK(cudaStreamDestroy(st2));
    }
};

static void save_boxes(const std::string& dir, const ChunkResult& r, const PPConfig& cfg, const std::string& tag,
                       float summary_score = 0.3f) {
    char name[512];
    if (!tag.empty()) snprintf(name, sizeof(name), "%s/%s.txt", dir.c_str(), tag.c_str());
    else snprintf(name, sizeof(name), "%s/frame_%05d.txt", dir.c_str(), r.frame);
    FILE* f = fopen(name, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", name); return; }
    static const char* kitti_names[3] = {"Car", "Pedestrian", "Cyclist"};
    fprintf(f, "# chunk %d, %d boxes: class x y z l w h yaw score\n", r.frame, r.n_det);
    for (int i = 0; i < r.n_det; ++i) {
        const Box3D& b = r.boxes[i];
        char cls[32];
        if (cfg.head_format == 1 && cfg.nb_classes == 3 && b.cls >= 0 && b.cls < 3) snprintf(cls, sizeof(cls), "%s", kitti_names[b.cls]);
        else snprintf(cls, sizeof(cls), "class%d", b.cls);
        fprintf(f, "%s %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f\n", cls, b.x, b.y, b.z, b.l, b.w, b.h, b.yaw, b.score);
    }
    fclose(f);
    std::vector<int> per(std::max(cfg.nb_classes, 1), 0);
    int strong = 0;
    for (int i = 0; i < r.n_det; ++i)
        if (r.boxes[i].score >= summary_score && r.boxes[i].cls >= 0 && r.boxes[i].cls < (int)per.size()) {
            ++per[r.boxes[i].cls];
            ++strong;
        }
    printf("saved %s: %d boxes, %d with score >= %.1f (", name, r.n_det, strong, summary_score);
    for (size_t c = 0; c < per.size(); ++c) {
        if (cfg.head_format == 1 && cfg.nb_classes == 3) printf("%s%s %d", c ? ", " : "", kitti_names[c], per[c]);
        else printf("%sclass%zu %d", c ? ", " : "", c, per[c]);
    }
    printf(")\n");
}

static void usage() {
    printf("usage: cuda_pp [options]\n"
           "  --frames N          number of 10 ms chunks to process (default 200; --kitti: all sweeps)\n"
           "  --kitti f1.bin ...  KITTI velodyne sweeps; each is split into 10 azimuth chunks\n"
           "  --kitti-file-order  split each sweep into 10 runs of consecutive points instead (file order)\n"
           "  --weights DIR       load weights (raw float32, PyTorch layout, see README.md)\n"
           "  --kernel-yx         weights were trained on a [C][y][x] BEV tensor (OpenPCDet / PyTorch)\n"
           "  --openpcdet         OpenPCDet KITTI PointPillars (tools/convert_openpcdet.py): Car / Pedestrian /\n"
           "                      Cyclist, 432 x 496 pillars, 64/128/256 channels, dense-equivalent convs\n"
           "  --save-boxes DIR    write the boxes as text (KITTI: DIR/<sweep>.txt at the end of every sweep)\n"
           "  --save-every N      write them every N chunks (default: once per sweep = num_slots chunks)\n"
           "  --small             small test configuration (64 x 64 pillars, 16 channels, 4 anchors)\n"
           "network (the defaults are the Keras PointPillars of the original code):\n"
           "  --channels C        channels of all three blocks and deconvs (default 64)\n"
           "  --block-channels A B C / --up-channels A B C   per block / per deconv (deconvs: all equal)\n"
           "  --layers A B C      3x3 convs after the strided conv of each block (default 3 5 5)\n"
           "  --pfn-channels C    pseudo-image channels (default 64)\n"
           "  --pfn-features N    9 (Keras) or 10 (OpenPCDet: + z offset to the pillar centre)\n"
           "  --pfn-max-points N  points per pillar the PFN uses, oldest chunks first (default: all kept)\n"
           "  --points-per-slot N points a pillar keeps from one chunk (default 20)\n"
           "  --keep-first        keep the first points of a chunk in input order (like a voxel generator)\n"
           "  --dense / --sparse  dense-equivalent convs, every site active (networks trained densely;\n"
           "                      --openpcdet uses it) / sparse semantics, inactive sites are 0 (default)\n"
           "  --range X0 Y0 Z0 X1 Y1 Z1 / --voxel VX VY   point cloud range and pillar size\n"
           "  --max-points N      capacity of one chunk (default 40000)\n"
           "  --anchors A --classes NC\n"
           "  --score T --nms T --pre-max K --post-max K --per-class-nms   (default pre-max 1000)\n"
           "  --refresh N         full recompute every N chunks (0 = never, default 1000)\n"
           "  --conv-pad P        padding of the 3x3 convs (default 1 = PyTorch; TF 'same' stride 2 = 0)\n"
           "  --deconv-kernel K1 K2 K3 / --deconv-pad P1 P2 P3   (default 3 3 3 / 1 1 1; OpenPCDet: 1 2 4 / 0 0 0)\n"
           "speed options (the first three are approximations, check the accuracy with your weights):\n"
           "  --delta-eps E       skip activation changes |d| <= E (default 0 = exact; e.g. 0.01)\n"
           "  --deep-every N      update block 3 (63 x 63) every N chunks only (default 1 = every chunk)\n"
           "  --fp16              FP16 Tensor Cores in the sparse convs, FP32 sums (sm_70 or newer)\n"
           "  --overlap           decode + NMS of a chunk on a second stream, alongside the next chunk\n"
           "  --no-graph          launch kernel by kernel instead of replaying a CUDA Graph\n"
           "  --stage-times       split update / PFN / backbone times in graph mode (timing nodes in graph A)\n"
           "debugging:\n"
           "  --seed S            weights / synthetic data seed\n"
           "  --dump DIR          write weights, points and all feature maps (for tools/check_reference.py)\n"
           "  --dump-every N      dump feature maps every N chunks (default 1)\n"
           "  --print-every N     print a status line every N chunks (default 10)\n"
           "  --profile           GPU time of every step (kernel by kernel, implies --no-graph)\n"
           "  --debug             synchronise and check after every kernel (implies --no-graph)\n");
}

static void make_openpcdet_config(PPConfig& c) {
    c.min_x = 0.0f;    c.max_x = 69.12f;
    c.min_y = -39.68f; c.max_y = 39.68f;
    c.min_z = -3.0f;   c.max_z = 1.0f;
    c.voxel_x = 0.16f; c.voxel_y = 0.16f;
    c.points_per_slot = 32;
    c.keep_first_points = true;
    c.pfn_max_points = 32;
    c.pfn_features = 10;
    c.pfn_include_padding = true;
    c.pfn_channels = 64;
    c.block_channels[0] = 64; c.block_channels[1] = 128; c.block_channels[2] = 256;
    for (int k = 0; k < 3; ++k) c.up_channels[k] = 128;
    c.num_subm[0] = 3; c.num_subm[1] = 5; c.num_subm[2] = 5;
    c.conv_kernel = 3; c.conv_pad = 1;
    for (int k = 0; k < 3; ++k) { c.deconv_kernel[k] = c.deconv_stride[k]; c.deconv_pad[k] = 0; }
    c.dense = true;
    c.nb_anchors = 6; c.nb_classes = 3;
    c.head_format = 1;
    c.anchors_span_range = true;
    c.dir_offset = 0.78539f; c.num_dir_bins = 2;
    c.score_thresh = 0.1f;
    c.nms_iou_thresh = 0.01f;
    c.nms_pre_max = 4096;
    c.nms_post_max = 500;
    c.nms_per_class = false;
}

static void make_small_config(PPConfig& c) {
    c.min_x = 0.0f;   c.max_x = 10.24f;
    c.min_y = -5.12f; c.max_y = 5.12f;
    c.min_z = -3.0f;  c.max_z = 3.0f;
    c.voxel_x = 0.16f; c.voxel_y = 0.16f;
    c.set_channels(16); c.pfn_channels = 16;
    c.nb_anchors = 4; c.nb_classes = 2;
    c.max_points_per_frame = 8192;
    c.nms_pre_max = 256; c.nms_post_max = 64;
    c.refresh_period = 25;
}

int main(int argc, char** argv) {
    PPConfig cfg;
    int n_frames = -1, dump_every = 1, print_every = 10;
    std::string weight_dir, dump_dir;
    std::vector<std::string> kitti_files;
    bool small = false, kernel_yx = false;

    bool openpcdet = false, kitti_file_order = false;
    std::string save_dir;
    int save_every = 0;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--openpcdet")) { openpcdet = true; kernel_yx = true; make_openpcdet_config(cfg); }
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--small")) { small = true; make_small_config(cfg); }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](void) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--small" || a == "--openpcdet") {}
        else if (a == "--frames") n_frames = atoi(next());
        else if (a == "--weights") weight_dir = next();
        else if (a == "--channels") cfg.set_channels(atoi(next()));
        else if (a == "--block-channels") { for (int k = 0; k < 3; ++k) cfg.block_channels[k] = atoi(next()); }
        else if (a == "--up-channels") { for (int k = 0; k < 3; ++k) cfg.up_channels[k] = atoi(next()); }
        else if (a == "--layers") { for (int k = 0; k < 3; ++k) cfg.num_subm[k] = atoi(next()); }
        else if (a == "--pfn-features") cfg.pfn_features = atoi(next());
        else if (a == "--pfn-max-points") cfg.pfn_max_points = atoi(next());
        else if (a == "--points-per-slot") cfg.points_per_slot = atoi(next());
        else if (a == "--keep-first") cfg.keep_first_points = true;
        else if (a == "--dense") cfg.dense = true;
        else if (a == "--sparse") cfg.dense = false;
        else if (a == "--range") {
            cfg.min_x = (float)atof(next()); cfg.min_y = (float)atof(next()); cfg.min_z = (float)atof(next());
            cfg.max_x = (float)atof(next()); cfg.max_y = (float)atof(next()); cfg.max_z = (float)atof(next());
        }
        else if (a == "--voxel") { cfg.voxel_x = (float)atof(next()); cfg.voxel_y = (float)atof(next()); }
        else if (a == "--max-points") cfg.max_points_per_frame = atoi(next());
        else if (a == "--kitti-file-order") kitti_file_order = true;
        else if (a == "--save-boxes") save_dir = next();
        else if (a == "--save-every") save_every = atoi(next());
        else if (a == "--pfn-channels") cfg.pfn_channels = atoi(next());
        else if (a == "--anchors") cfg.nb_anchors = atoi(next());
        else if (a == "--classes") cfg.nb_classes = atoi(next());
        else if (a == "--score") cfg.score_thresh = (float)atof(next());
        else if (a == "--nms") cfg.nms_iou_thresh = (float)atof(next());
        else if (a == "--pre-max") cfg.nms_pre_max = atoi(next());
        else if (a == "--post-max") cfg.nms_post_max = atoi(next());
        else if (a == "--per-class-nms") cfg.nms_per_class = true;
        else if (a == "--refresh") cfg.refresh_period = atoi(next());
        else if (a == "--conv-pad") cfg.conv_pad = atoi(next());
        else if (a == "--delta-eps") cfg.delta_eps = (float)atof(next());
        else if (a == "--deep-every") cfg.deep_every = atoi(next());
        else if (a == "--fp16") cfg.fp16 = true;
        else if (a == "--overlap") cfg.overlap = true;
        else if (a == "--no-graph") cfg.use_graph = false;
        else if (a == "--stage-times") cfg.graph_stage_times = true;
        else if (a == "--profile") g_prof.on = true;
        else if (a == "--kernel-yx") kernel_yx = true;
        else if (a == "--deconv-kernel") { for (int k = 0; k < 3; ++k) cfg.deconv_kernel[k] = atoi(next()); }
        else if (a == "--deconv-pad") { for (int k = 0; k < 3; ++k) cfg.deconv_pad[k] = atoi(next()); }
        else if (a == "--seed") cfg.seed = (uint32_t)atoi(next());
        else if (a == "--dump") dump_dir = next();
        else if (a == "--dump-every") dump_every = atoi(next());
        else if (a == "--print-every") print_every = atoi(next());
        else if (a == "--debug") g_debug_sync = true;
        else if (a == "--kitti") { while (i + 1 < argc && argv[i + 1][0] != '-') kitti_files.push_back(argv[++i]); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 1; }
    }
    if (cfg.nms_pre_max > NMS_MAX_BOXES) cfg.nms_pre_max = NMS_MAX_BOXES;
    if (cfg.nms_pre_max < 1) cfg.nms_pre_max = 1;
    if (cfg.nms_post_max > cfg.nms_pre_max) cfg.nms_post_max = cfg.nms_pre_max;
    if (cfg.deep_every < 1) cfg.deep_every = 1;
    if (dump_every < 1) dump_every = 1;
    if (g_debug_sync) cfg.use_graph = false;
    if (g_prof.on) {
        cfg.use_graph = false;
        cfg.overlap = false;
    }
    if (!dump_dir.empty() && cfg.overlap) {
        printf("--dump: --overlap switched off (the feature maps are read right after each chunk)\n");
        cfg.overlap = false;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    g_num_sms = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 16;
    printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (cfg.fp16 && prop.major < 7) {
        printf("--fp16 needs Tensor Cores (sm_70 or newer): running in FP32\n");
        cfg.fp16 = false;
    }
    if (save_every <= 0) save_every = cfg.num_slots;
    if (n_frames < 0) n_frames = kitti_files.empty() ? 200 : (int)kitti_files.size() * cfg.num_slots;
    if ((cfg.nx() >> 3) << 3 != cfg.nx() || (cfg.ny() >> 3) << 3 != cfg.ny()) {
        fprintf(stderr, "the pillar grid (%d x %d) must be a multiple of 8 in both directions\n", cfg.nx(), cfg.ny());
        return 1;
    }
    printf("pillar grid %d x %d, head grid %d x %d, channels %d/%d/%d up %d, anchors %d, classes %d%s%s%s\n",
           cfg.nx(), cfg.ny(), cfg.head_nx(), cfg.head_ny(), cfg.block_channels[0], cfg.block_channels[1],
           cfg.block_channels[2], cfg.up_channels[0], cfg.nb_anchors, cfg.nb_classes,
           openpcdet ? " (--openpcdet)" : "", small ? " (--small)" : "", cfg.dense ? ", dense-equivalent" : "");
    printf("mode: %s, %s%s%s, pre-max %d\n", cfg.use_graph ? "CUDA Graph per chunk" : "kernel by kernel",
           cfg.fp16 ? "FP16 Tensor Cores" : "FP32", cfg.overlap ? ", decode + NMS on a second stream" : "",
           cfg.deep_every > 1 ? (", block 3 every " + std::to_string(cfg.deep_every) + " chunks").c_str() : "",
           cfg.nms_pre_max);

    if (!dump_dir.empty() && !make_directories(dump_dir)) {
        fprintf(stderr, "cannot create the dump folder '%s'\n", dump_dir.c_str());
        return 1;
    }
    if (!save_dir.empty() && !make_directories(save_dir)) {
        fprintf(stderr, "cannot create the folder '%s'\n", save_dir.c_str());
        return 1;
    }

    Pipeline pp(cfg);
    pp.build(weight_dir, kernel_yx, openpcdet);
    printf("device memory used by the pipeline: %.1f MB\n", pp.device_bytes() / 1048576.0);
    if (!dump_dir.empty()) pp.dump_weights(dump_dir);

    float4* h_chunk[2] = {nullptr, nullptr};
    for (int k = 0; k < 2; ++k)
        CUDA_CHECK(cudaMallocHost(&h_chunk[k], (size_t)cfg.max_points_per_frame * sizeof(float4)));

    SyntheticLidar sim(cfg, small ? 4 : 25, small ? 300 : 9000, small ? 60 : 120, small ? 40 : 800);
    KittiChunker kitti;
    kitti.files = kitti_files;
    kitti.n_chunks = cfg.num_slots;
    kitti.file_order = kitti_file_order;
    std::vector<float4> pts;

    auto report = [&](const ChunkResult& r) {
        if (!dump_dir.empty() && (r.frame % dump_every) == 0) pp.dump_frame(dump_dir, r);
        if (!save_dir.empty() && (r.frame % save_every) == 0) {
            std::string tag;
            if (!kitti_files.empty()) {
                const int sweep = (r.frame - 1) / cfg.num_slots;
                if ((r.frame % cfg.num_slots) == 0 && sweep < (int)kitti_files.size()) {
                    std::string b = kitti_files[sweep];
                    size_t sl = b.find_last_of("/\\");
                    if (sl != std::string::npos) b = b.substr(sl + 1);
                    size_t dot = b.find_last_of('.');
                    if (dot != std::string::npos) b = b.substr(0, dot);
                    tag = b;
                }
            }
            save_boxes(save_dir, r, cfg, tag);
        }
        if (print_every > 0 && (r.frame % print_every) == 0) {
            const int* c = r.counts;
            printf("chunk %5d: %5d pts | changed sites: pillars %6d  b1 %6d  b2 %5d  b3 %5d  concat %6d  all %7lld"
                   " | cand %4d det %3d | GPU %6.3f ms%s",
                   r.frame, r.n_points, c[pp.P.count_idx], c[pp.B[0][0].count_idx], c[pp.B[1][0].count_idx],
                   c[pp.B[2][0].count_idx], c[pp.HC.count_idx], pp.total_changed(r), r.n_cand, r.n_det, r.gpu_ms,
                   (cfg.dense && r.full) ? " (whole map)" : "");
            if (r.n_det > 0) {
                const Box3D& b = r.boxes[0];
                printf(" | best: (%.2f, %.2f, %.2f) l=%.2f w=%.2f h=%.2f yaw=%.2f s=%.3f c=%d", b.x, b.y, b.z, b.l, b.w,
                       b.h, b.yaw, b.score, b.cls);
            }
            printf("\n");
        }
    };

    bool warned_capacity = false;
    auto wall0 = std::chrono::high_resolution_clock::now();
    for (int f = 0; f < n_frames; ++f) {
        if (!kitti_files.empty()) { if (!kitti.make_chunk(pts)) break; }
        else sim.make_chunk(f, pts);
        const int next = pp.frame + 1;
        float4* hc = h_chunk[next & 1];
        int n = std::min((int)pts.size(), cfg.max_points_per_frame);
        if ((int)pts.size() > cfg.max_points_per_frame && !warned_capacity) {
            fprintf(stderr, "warning: a chunk has %zu points, more than the capacity %d (the rest is dropped): "
                    "raise --max-points\n", pts.size(), cfg.max_points_per_frame);
            warned_capacity = true;
        }
        if (n > 0) memcpy(hc, pts.data(), (size_t)n * sizeof(float4));

        if (!dump_dir.empty()) {
            char path[512];
            snprintf(path, sizeof(path), "%s/frame_%05d_points.bin", dump_dir.c_str(), next);
            write_floats(path, (const float*)hc, (size_t)n * 4);
        }

        pp.submit(hc, n);
        if (cfg.overlap) {
            const int prev = (next - 1) & 1;
            if (pp.pend[prev].valid) report(pp.collect(prev));
        } else {
            report(pp.collect(next & 1));
        }
    }
    for (int k = 0; k < 2; ++k) {
        const int p = (pp.frame + 1 + k) & 1;
        if (pp.pend[p].valid) report(pp.collect(p));
    }
    auto wall1 = std::chrono::high_resolution_clock::now();

    const StageTimes& t = pp.times;
    const StageTimes& tf = pp.times_full;
    const int n_all = t.n + tf.n;
    if (tf.n == 1) {
        printf("\n--dense: the first chunk computed the whole map: %.3f ms GPU time (not in the averages below)\n",
               tf.front + tf.head + tf.decode + tf.nms);
    } else if (tf.n > 1) {
        printf("\n--dense: %d chunks computed the whole map (first chunk, refresh): %.3f ms GPU time each on average "
               "(not in the averages below)\n", tf.n, (tf.front + tf.head + tf.decode + tf.nms) / tf.n);
    }
    if (t.n > 0) {
        const char* second = cfg.overlap ? "   (second stream)" : "";
        printf("\naverage over %d chunks (GPU time, ms):\n", t.n);
        if (pp.stage_times) {
            printf("  points -> changed pillars : %.3f\n", t.update / t.n);
            printf("  pillar feature net        : %.3f\n", t.pfn / t.n);
            printf("  backbone (sparse convs)   : %.3f\n", t.backbone / t.n);
        } else {
            printf("  points .. backbone        : %.3f   (split per stage: --stage-times or --no-graph)\n", t.front / t.n);
        }
        printf("  SSD head conv             : %.3f\n", t.head / t.n);
        printf("  decode + top-K            : %.3f%s\n", t.decode / t.n, second);
        printf("  sort + NMS                : %.3f%s\n", t.nms / t.n, second);
        printf("  total                     : %.3f   (budget per chunk: 10 ms)\n",
               (t.front + t.head + t.decode + t.nms) / t.n);
        printf("  latency, upload -> boxes  : %.3f\n", t.latency / t.n);
        printf("  wall clock per chunk      : %.3f ms%s\n",
               std::chrono::duration<double, std::milli>(wall1 - wall0).count() / n_all,
               tf.n > 0 ? "   (all chunks)" : "");
    }
    g_prof.print();

    for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaFreeHost(h_chunk[k]));
    pp.free_all();
    return 0;
}
