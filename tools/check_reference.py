#!/usr/bin/env python3
import glob
import math
import os
import sys

import numpy as np

try:
    from shapely.geometry import Polygon
except ImportError:
    Polygon = None

DEFAULTS = {"pfn_features": 9, "pfn_max_points": 0, "keep_first_points": 0, "dense": 0, "head_format": 0,
            "anchors_span_range": 0, "dir_offset": 0.78539, "num_dir_bins": 2}

def read_cfg(d):
    cfg = dict(DEFAULTS)
    for line in open(os.path.join(d, "config.txt")):
        k, *v = line.split()
        vals = [float(x) for x in v]
        cfg[k] = vals[0] if len(vals) == 1 else vals
    if "block_channels" not in cfg:
        cfg["block_channels"] = [cfg["channels"]] * 3
        cfg["up_channels"] = [cfg["channels"]] * 3
    return cfg

def rd(path, shape=None):
    a = np.fromfile(path, dtype=np.float32)
    return a.reshape(shape) if shape is not None else a

def pillarise(chunks, cfg):
    nx = int(round((cfg["max_x"] - cfg["min_x"]) / cfg["voxel_x"]))
    ny = int(round((cfg["max_y"] - cfg["min_y"]) / cfg["voxel_y"]))
    pps = int(cfg["points_per_slot"])
    keep_first = int(cfg["keep_first_points"])
    pillars = {}
    overflow = 0
    f32 = np.float32
    for pts in chunks:
        per = {}
        for q in pts:
            x, y, z = f32(q[0]), f32(q[1]), f32(q[2])
            if not (z >= f32(cfg["min_z"]) and z < f32(cfg["max_z"])):
                continue
            fx = (x - f32(cfg["min_x"])) / f32(cfg["voxel_x"])
            fy = (y - f32(cfg["min_y"])) / f32(cfg["voxel_y"])
            if not (fx >= 0 and fx < nx and fy >= 0 and fy < ny):
                continue
            ix, iy = min(int(fx), nx - 1), min(int(fy), ny - 1)
            per.setdefault(ix * ny + iy, []).append(q)
        for p, lst in per.items():
            if len(lst) > pps:
                if not keep_first:
                    overflow += 1
                lst = lst[:pps]
            pillars.setdefault(p, []).extend(lst)
    return pillars, nx, ny, overflow

def pfn(pillars, nx, ny, W, s, t, cfg):
    C = s.shape[0]
    out = np.zeros((nx * ny, C))
    act = np.zeros(nx * ny, dtype=bool)
    maxp = int(cfg["pfn_max_points"]) or int(cfg["num_slots"]) * int(cfg["points_per_slot"])
    pad = int(cfg["pfn_include_padding"])
    nf = int(cfg["pfn_features"])
    zc = 0.5 * (cfg["min_z"] + cfg["max_z"])
    for p, lst in pillars.items():
        P = np.array(lst[:maxp], dtype=np.float64)
        n = len(P)
        mean = P[:, :3].mean(0)
        ix, iy = p // ny, p % ny
        cx = cfg["min_x"] + (ix + 0.5) * cfg["voxel_x"]
        cy = cfg["min_y"] + (iy + 0.5) * cfg["voxel_y"]
        cols = [P, P[:, :3] - mean, (P[:, 0] - cx)[:, None], (P[:, 1] - cy)[:, None]]
        if nf == 10:
            cols.append((P[:, 2] - zc)[:, None])
        F = np.concatenate(cols, 1)
        v = np.maximum(F @ W * s + t, 0.0)
        best = v.max(0)
        if pad and n < maxp:
            best = np.maximum(best, np.maximum(t, 0.0))
        out[p] = best
        act[p] = True
    return out.reshape(nx, ny, C), act.reshape(nx, ny)

def _ranges(n_out, n_in, k, S, P, transposed):
    if not transposed:
        o0 = max(0, -((k - P) // S) if (k - P) < 0 else 0)
        while S * o0 + k - P < 0:
            o0 += 1
        o1 = n_out
        while o1 > o0 and S * (o1 - 1) + k - P >= n_in:
            o1 -= 1
        return o0, o1, S * o0 + k - P, 1, S
    else:
        i0 = 0
        while S * i0 + k - P < 0:
            i0 += 1
        i1 = n_in
        while i1 > i0 and S * (i1 - 1) + k - P >= n_out:
            i1 -= 1
        return S * i0 + k - P, S * (i1 - i0), i0, S, 1

def conv(a, act_in, W, K, S, P, Cout, out_shape, transposed):
    nx_o, ny_o = out_shape
    nx_i, ny_i, _ = a.shape
    z = np.zeros((nx_o, ny_o, Cout))
    reach = np.zeros((nx_o, ny_o), dtype=bool)
    for kx in range(K):
        for ky in range(K):
            Wt = W[kx * K + ky]
            if not transposed:
                ox0, ox1, ix0, _, sx = _ranges(nx_o, nx_i, kx, S, P, False)
                oy0, oy1, iy0, _, sy = _ranges(ny_o, ny_i, ky, S, P, False)
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                ins = a[ix0: ix0 + S * (ox1 - ox0 - 1) + 1: S, iy0: iy0 + S * (oy1 - oy0 - 1) + 1: S]
                ina = act_in[ix0: ix0 + S * (ox1 - ox0 - 1) + 1: S, iy0: iy0 + S * (oy1 - oy0 - 1) + 1: S]
                z[ox0:ox1, oy0:oy1] += ins @ Wt.T
                reach[ox0:ox1, oy0:oy1] |= ina
            else:
                i0x = 0
                while S * i0x + kx - P < 0:
                    i0x += 1
                i1x = nx_i
                while i1x > i0x and S * (i1x - 1) + kx - P >= nx_o:
                    i1x -= 1
                i0y = 0
                while S * i0y + ky - P < 0:
                    i0y += 1
                i1y = ny_i
                while i1y > i0y and S * (i1y - 1) + ky - P >= ny_o:
                    i1y -= 1
                if i1x <= i0x or i1y <= i0y:
                    continue
                ox0, oy0 = S * i0x + kx - P, S * i0y + ky - P
                sl = (slice(ox0, ox0 + S * (i1x - i0x - 1) + 1, S), slice(oy0, oy0 + S * (i1y - i0y - 1) + 1, S))
                z[sl] += a[i0x:i1x, i0y:i1y] @ Wt.T
                reach[sl] |= act_in[i0x:i1x, i0y:i1y]
    return z, reach

def activate(z, act, s, t):
    return np.where(act[..., None], np.maximum(z * s + t, 0.0), 0.0)

def forward(chunks, cfg, w):
    pillars, nx, ny, overflow = pillarise(chunks, cfg)
    CB = [int(x) for x in cfg["block_channels"]]
    U = int(cfg["up_channels"][0])
    dense = int(cfg["dense"])
    K, PAD = int(cfg["conv_kernel"]), int(cfg["conv_pad"])
    out = {}
    pseudo, act0 = pfn(pillars, nx, ny, w["pfn_w"], w["pfn_s"], w["pfn_t"], cfg)
    out["pseudo_image"] = pseudo
    a, act = pseudo, act0
    block_out = []
    nsub = [int(x) for x in cfg["num_subm"]]
    for b in range(3):
        shape = (nx >> (b + 1), ny >> (b + 1))
        C = CB[b]
        for i in range(1 + nsub[b]):
            name = "block%d.%s" % (b + 1, "conv0" if i == 0 else "subm%d" % i)
            Wl = w[name + ".W"].reshape(K * K, C, -1)
            if i == 0:
                z, act = conv(a, act, Wl, K, 2, PAD, C, shape, False)
                if dense:
                    act = np.ones(shape, dtype=bool)
            else:
                z, _ = conv(a, act, Wl, K, 1, PAD, C, shape, False)
            a = activate(z, act, w[name + ".s"], w[name + ".t"])
            out[name] = a
        block_out.append((a, act))
    hx, hy = nx // 2, ny // 2
    as3 = lambda v: [int(x) for x in v] if isinstance(v, list) else [int(v)] * 3
    KDs = as3(cfg["deconv_kernel"])
    PDs = as3(cfg["deconv_pad"])
    strides = [int(x) for x in cfg["deconv_stride"]]
    cat, acts = [], []
    for k in range(3):
        a_in, act_in = block_out[k]
        KD, PD = KDs[k], PDs[k]
        Wd = w["deconv%d.W" % (k + 1)].reshape(KD * KD, U, CB[k])
        z, actd = conv(a_in, act_in, Wd, KD, strides[k], PD, U, (hx, hy), True)
        if dense:
            actd = np.ones((hx, hy), dtype=bool)
        cat.append(activate(z, actd, w["concat.s"][k * U:(k + 1) * U], w["concat.t"][k * U:(k + 1) * U]))
        acts.append(actd)
    acat = np.concatenate(cat, -1)
    out["concat"] = acat
    NH = w["head.b"].shape[0]
    Wh = w["head.W"].reshape(NH, 3 * U)
    zh = acat @ Wh.T
    out["head"] = zh
    head_act = acts[0] | acts[1] | acts[2]
    return out, head_act, overflow

def iou_bev(a, b):
    def poly(bx):
        x, y, l, wd, yaw = bx
        c, s = math.cos(yaw), math.sin(yaw)
        pts = []
        for dx, dy in ((0.5 * l, 0.5 * wd), (-0.5 * l, 0.5 * wd), (-0.5 * l, -0.5 * wd), (0.5 * l, -0.5 * wd)):
            pts.append((x + dx * c - dy * s, y + dx * s + dy * c))
        return pts

    if a[2] * a[3] <= 0 or b[2] * b[3] <= 0:
        return 0.0
    if Polygon is not None:
        pa, pb = Polygon(poly(a)), Polygon(poly(b))
        inter = pa.intersection(pb).area
    else:
        subj = poly(a)
        clip = poly(b)
        for e in range(4):
            x1, y1 = clip[e]
            x2, y2 = clip[(e + 1) % 4]
            new = []
            for i in range(len(subj)):
                p, q = subj[i], subj[(i + 1) % len(subj)]
                sp = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
                sq = (x2 - x1) * (q[1] - y1) - (y2 - y1) * (q[0] - x1)
                if sp >= 0:
                    new.append(p)
                if (sp >= 0) != (sq >= 0):
                    tt = sp / (sp - sq)
                    new.append((p[0] + tt * (q[0] - p[0]), p[1] + tt * (q[1] - p[1])))
            subj = new
            if not subj:
                break
        inter = 0.0
        for i in range(len(subj)):
            inter += subj[i][0] * subj[(i + 1) % len(subj)][1] - subj[(i + 1) % len(subj)][0] * subj[i][1]
        inter = max(0.5 * inter, 0.0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0

def select_top_k(sc, cfg):
    f32 = np.float32
    s32 = sc.astype(f32)
    bins = np.minimum(8191, (s32 * f32(8192)).astype(np.int64))
    K = int(min(cfg["nms_pre_max"], 4096))

    def lowest_within(h, limit):
        suffix = np.cumsum(h[::-1])[::-1]
        ok = np.nonzero(suffix <= limit)[0]
        return (ok[0], suffix[ok[0]]) if len(ok) else (8192, 0)

    best, n_above = lowest_within(np.bincount(bins, minlength=8192), K)
    sel = bins >= best
    if best > 0:
        c = best - 1
        inb = bins == c
        fine = np.minimum(8191, ((s32[inb] * f32(8192) - f32(c)) * f32(8192)).astype(np.int64))
        f, _ = lowest_within(np.bincount(fine, minlength=8192), K - n_above)
        sel[inb] = fine >= f
    return sel

def nms(boxes, cfg):
    boxes.sort(key=lambda b: (-b[7], b[10]))
    keep = []
    removed = [False] * len(boxes)
    for i, b in enumerate(boxes):
        if removed[i]:
            continue
        keep.append(b)
        if len(keep) >= int(cfg["nms_post_max"]):
            break
        for j in range(i + 1, len(boxes)):
            if removed[j]:
                continue
            if int(cfg["nms_per_class"]) and boxes[j][9] != b[9]:
                continue
            reach = 0.5 * (math.hypot(b[3], b[4]) + math.hypot(boxes[j][3], boxes[j][4]))
            if math.hypot(boxes[j][0] - b[0], boxes[j][1] - b[1]) > reach:
                continue
            if iou_bev((b[0], b[1], b[3], b[4], b[6]), (boxes[j][0], boxes[j][1], boxes[j][3], boxes[j][4], boxes[j][6])) > cfg["nms_iou_thresh"]:
                removed[j] = True
    return np.array(keep).reshape(-1, 11)

def decode_openpcdet(zh, head_act, cfg, w):
    A, NC = int(cfg["nb_anchors"]), int(cfg["nb_classes"])
    nb = int(cfg["num_dir_bins"])
    hx, hy, NH = zh.shape
    f32 = np.float32
    z32 = zh.astype(f32) + w["head.b"].astype(f32)
    anchors = w["anchors"].reshape(A, 5).astype(f32)
    off_box, off_dir = A * NC, A * (NC + 7)
    logits = z32[..., :A * NC].reshape(hx, hy, A, NC)
    best = logits.max(-1)
    label = logits.argmax(-1)
    one = f32(1.0)
    score = (one / (one + np.exp(-best))).astype(np.float64)
    mask = head_act[..., None] & (score >= cfg["score_thresh"])
    ix, iy, a = np.nonzero(mask)
    sc = score[ix, iy, a]
    sel = select_top_k(sc, cfg)
    ix, iy, a, sc = ix[sel], iy[sel], a[sel], sc[sel]
    if int(cfg["anchors_span_range"]):
        cell_x = f32(f32(cfg["max_x"]) - f32(cfg["min_x"])) / f32(hx - 1)
        cell_y = f32(f32(cfg["max_y"]) - f32(cfg["min_y"])) / f32(hy - 1)
        off = f32(0.0)
    else:
        cell_x, cell_y = f32(2.0) * f32(cfg["voxel_x"]), f32(2.0) * f32(cfg["voxel_y"])
        off = f32(cfg["anchor_center_offset"])
    period = f32(2.0) * f32(math.pi) / f32(nb)
    dir_off = f32(cfg["dir_offset"])
    boxes = []
    for i in range(len(sc)):
        h = z32[ix[i], iy[i]]
        la, wa, ha, za, ra = anchors[a[i]]
        xa = f32(cfg["min_x"]) + (f32(ix[i]) + off) * cell_x
        ya = f32(cfg["min_y"]) + (f32(iy[i]) + off) * cell_y
        diag = np.sqrt(la * la + wa * wa)
        ob = off_box + 7 * a[i]
        od = off_dir + nb * a[i]
        rg = h[ob + 6] + ra
        dl = int(np.argmax(h[od:od + nb]))
        v = rg - dir_off
        yaw = (v - np.floor(v / period) * period) + dir_off + period * f32(dl)
        boxes.append([float(h[ob] * diag + xa), float(h[ob + 1] * diag + ya), float(h[ob + 2] * ha + za),
                      float(np.exp(min(h[ob + 3], f32(10))) * la), float(np.exp(min(h[ob + 4], f32(10))) * wa),
                      float(np.exp(min(h[ob + 5], f32(10))) * ha), float(yaw), sc[i], float(dl),
                      int(label[ix[i], iy[i], a[i]]), (ix[i] * hy + iy[i]) * A + a[i]])
    return nms(boxes, cfg), len(sc)

def decode(zh, head_act, cfg, w):
    if int(cfg["head_format"]) == 1:
        return decode_openpcdet(zh, head_act, cfg, w)
    A, NC = int(cfg["nb_anchors"]), int(cfg["nb_classes"])
    hx, hy, NH = zh.shape
    z32 = zh.astype(np.float32) + w["head.b"].astype(np.float32)
    z = z32.astype(np.float64)
    anchors = w["anchors"].reshape(A, 5)
    off_loc, off_size, off_ang, off_hdg, off_clf = A, 4 * A, 7 * A, 8 * A, 9 * A
    one = np.float32(1.0)
    score = (one / (one + np.exp(-z32[..., :A]))).astype(np.float64)
    mask = head_act[..., None] & (score >= cfg["score_thresh"])
    ix, iy, a = np.nonzero(mask)
    sc = score[ix, iy, a]
    sel = select_top_k(sc, cfg)
    ix, iy, a, sc = ix[sel], iy[sel], a[sel], sc[sel]
    boxes = []
    for i in range(len(sc)):
        h = z[ix[i], iy[i]]
        la, wa, ha, za, ya = anchors[a[i]]
        xa = cfg["min_x"] + (ix[i] + cfg["anchor_center_offset"]) * 2 * cfg["voxel_x"]
        yb = cfg["min_y"] + (iy[i] + cfg["anchor_center_offset"]) * 2 * cfg["voxel_y"]
        diag = math.sqrt(la * la + wa * wa)
        lo, so = off_loc + 3 * a[i], off_size + 3 * a[i]
        ang = min(max(h[off_ang + a[i]], -1.0), 1.0)
        cls = int(np.argmax(h[off_clf + a[i] * NC: off_clf + (a[i] + 1) * NC]))
        boxes.append([h[lo] * diag + xa, h[lo + 1] * diag + yb, h[lo + 2] * ha + za,
                      math.exp(min(h[so], 10.0)) * la, math.exp(min(h[so + 1], 10.0)) * wa,
                      math.exp(min(h[so + 2], 10.0)) * ha, ya + cfg["angle_sign"] * math.asin(ang), sc[i],
                      1.0 / (1.0 + math.exp(-h[off_hdg + a[i]])), cls, (ix[i] * hy + iy[i]) * A + a[i]])
    return nms(boxes, cfg), len(sc)

def compare_boxes(gb, rb):
    def same_row(i):
        return gb[i, 10] == rb[i, 10] and gb[i, 9] == rb[i, 9] and np.abs(gb[i, :9] - rb[i, :9]).max() < 1e-3
    n = min(len(gb), len(rb))
    i = 0
    while i < n and same_row(i):
        i += 1
    if i == n and len(gb) == len(rb):
        return "identical"
    if i < n and abs(gb[i, 7] - rb[i, 7]) < 1e-5:
        return "same up to rank %d, then a near tie (scores %.8f / %.8f) changes the NMS order" % (i, gb[i, 7], rb[i, 7])
    return "DIFFERENT"

def box_agreement(gb, rb, iou_min=0.5):
    def matched(a, b):
        if len(a) == 0:
            return 1.0
        hit = 0
        for x in a:
            for y in b:
                if x[9] == y[9] and abs(x[0] - y[0]) < 10 and abs(x[1] - y[1]) < 10 and \
                        iou_bev((x[0], x[1], x[3], x[4], x[6]), (y[0], y[1], y[3], y[4], y[6])) >= iou_min:
                    hit += 1
                    break
        return hit / len(a)
    return matched(rb, gb), matched(gb, rb)

def main():
    args = sys.argv[1:]
    tol = None
    if "--tol" in args:
        i = args.index("--tol")
        tol = float(args[i + 1])
        del args[i:i + 2]
    d = args[0]
    approx = tol is not None
    tol = 1e-4 if tol is None else tol
    cfg = read_cfg(d)
    w = {}
    for f in glob.glob(os.path.join(d, "*.bin")):
        base = os.path.basename(f)
        if base.startswith("frame_"):
            continue
        w[base[:-4]] = rd(f).astype(np.float64)
    w["pfn_w"] = w["pfn_w"].reshape(int(cfg["pfn_features"]), -1)
    for k in list(w):
        if k.endswith(".W") and k.startswith(("block", "deconv")):
            pass
    nslots = int(cfg["num_slots"])
    point_files = sorted(glob.glob(os.path.join(d, "frame_*_points.bin")))
    chunks = {int(os.path.basename(f)[6:11]): rd(f).reshape(-1, 4) for f in point_files}
    dumped = sorted({int(os.path.basename(f)[6:11]) for f in glob.glob(os.path.join(d, "frame_*_head.bin"))})
    nx = int(round((cfg["max_x"] - cfg["min_x"]) / cfg["voxel_x"]))
    ny = int(round((cfg["max_y"] - cfg["min_y"]) / cfg["voxel_y"]))
    worst = 0.0
    box_problems = 0
    agree = []
    for fr in dumped:
        window = [chunks[f] for f in range(max(1, fr - nslots + 1), fr + 1)]
        ref, head_act, overflow = forward(window, cfg, w)
        line = ["frame %4d" % fr]
        if overflow:
            line.append("(%d pillar-slot overflows: GPU keeps an arbitrary subset)" % overflow)
        for name, r in ref.items():
            path = os.path.join(d, "frame_%05d_%s.bin" % (fr, name))
            g = rd(path).reshape(r.shape).astype(np.float64)
            err = np.abs(g - r).max()
            rel = err / max(1.0, np.abs(r).max())
            worst = max(worst, rel)
            if rel > tol:
                bad = np.unravel_index(np.argmax(np.abs(g - r)), r.shape)
                line.append("\n   MISMATCH %-14s max|diff| %.3e at %s gpu %.6f ref %.6f" % (name, err, bad, g[bad], r[bad]))
        gb = rd(os.path.join(d, "frame_%05d_boxes.bin" % fr)).reshape(-1, 11).astype(np.float64)
        g_head = rd(os.path.join(d, "frame_%05d_head.bin" % fr)).reshape(ref["head"].shape).astype(np.float64)
        nb, ncand = decode(g_head, head_act, cfg, w)
        v1 = compare_boxes(gb, nb)
        rb, _ = decode(ref["head"], head_act, cfg, w)
        v2 = compare_boxes(gb, rb)
        if approx:
            ra, ga = box_agreement(gb, rb)
            agree.append((ra, ga))
            v2 = "%d ref boxes, %.0f%% found by the GPU / %d GPU boxes, %.0f%% in the reference" % (
                len(rb), 100 * ra, len(gb), 100 * ga)
        if v1 != "identical" or (v2 == "DIFFERENT" and not approx):
            box_problems += 1
            line.append("\n   BOXES: decode+NMS on GPU head: %s | end-to-end: %s (gpu %d ref %d, %d candidates)"
                        % (v1, v2, len(gb), len(rb), ncand))
        else:
            line.append("ok: all %d maps match (worst rel err %.1e), %d candidates -> %d boxes, NMS identical, end-to-end %s"
                        % (len(ref), worst, ncand, len(gb), v2))
        print(" ".join(line))
    print("\nworst relative error over all feature maps: %.2e, frames with box differences: %d / %d" % (worst, box_problems, len(dumped)))
    if approx and agree:
        print("box agreement (IoU >= 0.5, same class): reference boxes found %.1f%%, GPU boxes confirmed %.1f%% (mean over %d frames)"
              % (100 * np.mean([a for a, _ in agree]), 100 * np.mean([b for _, b in agree]), len(agree)))
    ok = worst < tol and box_problems == 0
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
