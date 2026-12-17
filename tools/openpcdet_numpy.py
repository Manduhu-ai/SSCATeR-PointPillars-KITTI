#!/usr/bin/env python3
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openpcdet_common import (anchor_list, grid_size, iou_bev, load_model_cfg, load_state_dict,
                              write_boxes)

f32 = np.float32
BN_EPS = 1e-3

def voxelize(points, cfg):
    r = np.array(cfg["POINT_CLOUD_RANGE"], dtype=f32)
    vs = np.array(cfg["VOXEL_SIZE"], dtype=f32)
    gs = grid_size(cfg)
    m = (points[:, 0] >= r[0]) & (points[:, 0] <= r[3]) & (points[:, 1] >= r[1]) & (points[:, 1] <= r[4])
    pts = points[m]
    c = np.floor((pts[:, :3] - r[:3]) / vs).astype(np.int64)
    ok = np.all((c >= 0) & (c < gs), axis=1)
    pts, c = pts[ok], c[ok]
    key = (c[:, 2] * gs[1] + c[:, 1]) * gs[0] + c[:, 0]
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    rank = np.empty(len(uniq), dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(uniq))
    vid = rank[inv]
    order = np.argsort(vid, kind="stable")
    sv = vid[order]
    pos = np.empty(len(vid), dtype=np.int64)
    pos[order] = np.arange(len(sv)) - np.searchsorted(sv, sv, side="left")
    maxp, maxv = int(cfg["MAX_POINTS_PER_VOXEL"]), int(cfg["MAX_NUMBER_OF_VOXELS"])
    keep = (pos < maxp) & (vid < maxv)
    nv = min(len(uniq), maxv)
    voxels = np.zeros((nv, maxp, pts.shape[1]), dtype=f32)
    voxels[vid[keep], pos[keep]] = pts[keep]
    num = np.bincount(vid[keep], minlength=nv).astype(f32)
    coords = np.zeros((nv, 3), dtype=np.int64)
    cv = c[np.sort(first)[:nv]] if nv else np.zeros((0, 3), dtype=np.int64)
    coords[:, 0], coords[:, 1], coords[:, 2] = cv[:, 2], cv[:, 1], cv[:, 0]
    return voxels, num, coords

def bn(x, sd, name, axis):
    shape = [1] * x.ndim
    shape[axis] = -1
    inv = (sd[name + ".weight"] / np.sqrt(sd[name + ".running_var"] + f32(BN_EPS))).astype(f32)
    return ((x - sd[name + ".running_mean"].reshape(shape)) * inv.reshape(shape)
            + sd[name + ".bias"].reshape(shape)).astype(f32)

def pillar_vfe(voxels, num, coords, sd, cfg):
    r = np.array(cfg["POINT_CLOUD_RANGE"], dtype=f32)
    vx, vy, vz = [f32(v) for v in cfg["VOXEL_SIZE"]]
    x_off, y_off, z_off = vx / 2 + r[0], vy / 2 + r[1], vz / 2 + r[2]
    points_mean = voxels[:, :, :3].sum(axis=1, keepdims=True) / num.reshape(-1, 1, 1)
    f_cluster = voxels[:, :, :3] - points_mean
    f_center = np.zeros_like(voxels[:, :, :3])
    f_center[:, :, 0] = voxels[:, :, 0] - (coords[:, 2:3].astype(f32) * vx + x_off)
    f_center[:, :, 1] = voxels[:, :, 1] - (coords[:, 1:2].astype(f32) * vy + y_off)
    f_center[:, :, 2] = voxels[:, :, 2] - (coords[:, 0:1].astype(f32) * vz + z_off)
    vfe = cfg["VFE"]
    feats = [voxels if vfe["USE_ABSLOTE_XYZ"] else voxels[..., 3:], f_cluster, f_center]
    if vfe["WITH_DISTANCE"]:
        feats.append(np.linalg.norm(voxels[:, :, :3], axis=2, keepdims=True))
    x = np.concatenate(feats, axis=-1)
    mask = np.arange(x.shape[1])[None, :] < num[:, None]
    x = x * mask[..., None].astype(f32)
    n_layers = len([k for k in sd if k.startswith("vfe.pfn_layers.") and k.endswith(".linear.weight")])
    for i in range(n_layers):
        pre = "vfe.pfn_layers.%d" % i
        x = x @ sd[pre + ".linear.weight"].T
        if pre + ".linear.bias" in sd:
            x = x + sd[pre + ".linear.bias"]
        if pre + ".norm.weight" in sd:
            x = bn(x, sd, pre + ".norm", axis=2)
        x = np.maximum(x, 0)
        x_max = x.max(axis=1, keepdims=True)
        if i < n_layers - 1:
            x = np.concatenate([x, np.repeat(x_max, x.shape[1], axis=1)], axis=2)
        else:
            x = x_max
    return x[:, 0, :]

def scatter(pillar_features, coords, cfg):
    nx, ny, nz = [int(v) for v in grid_size(cfg)]
    C = pillar_features.shape[1]
    spatial = np.zeros((C, nz * ny * nx), dtype=f32)
    idx = coords[:, 0] + coords[:, 1] * nx + coords[:, 2]
    spatial[:, idx] = pillar_features.T
    return spatial.reshape(C * nz, ny, nx)

def conv2d(x, w, stride, pad):
    Cin, H, W = x.shape
    Cout, _, K, _ = w.shape
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    Ho, Wo = (H + 2 * pad - K) // stride + 1, (W + 2 * pad - K) // stride + 1
    out = np.zeros((Cout, Ho * Wo), dtype=f32)
    for ky in range(K):
        for kx in range(K):
            xs = x[:, ky: ky + stride * (Ho - 1) + 1: stride, kx: kx + stride * (Wo - 1) + 1: stride]
            out += w[:, :, ky, kx] @ xs.reshape(Cin, -1)
    return out.reshape(Cout, Ho, Wo)

def conv_transpose2d(x, w, stride, pad=0):
    Cin, H, W = x.shape
    _, Cout, K, _ = w.shape
    Ho, Wo = (H - 1) * stride - 2 * pad + K, (W - 1) * stride - 2 * pad + K
    full = np.zeros((Cout, (H - 1) * stride + K, (W - 1) * stride + K), dtype=f32)
    xf = x.reshape(Cin, -1)
    for ky in range(K):
        for kx in range(K):
            full[:, ky: ky + stride * (H - 1) + 1: stride, kx: kx + stride * (W - 1) + 1: stride] += \
                (w[:, :, ky, kx].T @ xf).reshape(Cout, H, W)
    return full[:, pad: pad + Ho, pad: pad + Wo]

def backbone(x, sd, cfg):
    bb = cfg["BACKBONE_2D"]
    ups = []
    for b in range(len(bb["LAYER_NUMS"])):
        pre = "backbone_2d.blocks.%d" % b
        x = conv2d(np.pad(x, ((0, 0), (1, 1), (1, 1))), sd[pre + ".1.weight"], int(bb["LAYER_STRIDES"][b]), 0)
        x = np.maximum(bn(x, sd, pre + ".2", 0), 0)
        for k in range(int(bb["LAYER_NUMS"][b])):
            x = conv2d(x, sd["%s.%d.weight" % (pre, 4 + 3 * k)], 1, 1)
            x = np.maximum(bn(x, sd, "%s.%d" % (pre, 5 + 3 * k), 0), 0)
        dpre = "backbone_2d.deblocks.%d" % b
        s = bb["UPSAMPLE_STRIDES"][b]
        if s >= 1:
            u = conv_transpose2d(x, sd[dpre + ".0.weight"], int(s))
        else:
            u = conv2d(x, sd[dpre + ".0.weight"], int(round(1 / s)), 0)
        ups.append(np.maximum(bn(u, sd, dpre + ".1", 0), 0))
    return np.concatenate(ups, axis=0)

def generate_anchors(cfg, feat_shape):
    r = np.array(cfg["POINT_CLOUD_RANGE"], dtype=f32)
    ny, nx = feat_shape
    per_class = []
    for a in cfg["ANCHOR_GENERATOR_CONFIG"]:
        if a.get("align_center", False):
            xs_, ys_ = float(r[3] - r[0]) / nx, float(r[4] - r[1]) / ny
            xo, yo = xs_ / 2, ys_ / 2
        else:
            xs_, ys_ = float(r[3] - r[0]) / (nx - 1), float(r[4] - r[1]) / (ny - 1)
            xo, yo = 0.0, 0.0
        n_x = int(math.ceil((float(r[3]) + 1e-5 - (float(r[0]) + xo)) / xs_))
        n_y = int(math.ceil((float(r[4]) + 1e-5 - (float(r[1]) + yo)) / ys_))
        x_shifts = (float(r[0]) + xo + np.arange(n_x) * xs_).astype(f32)
        y_shifts = (float(r[1]) + yo + np.arange(n_y) * ys_).astype(f32)
        z_shifts = np.array(a["anchor_bottom_heights"], dtype=f32)
        sizes = np.array(a["anchor_sizes"], dtype=f32).reshape(-1, 3)
        rots = np.array(a["anchor_rotations"], dtype=f32)
        X, Y, Z = np.meshgrid(x_shifts, y_shifts, z_shifts, indexing="ij")
        anc = np.zeros((n_x, n_y, len(z_shifts), len(sizes), len(rots), 7), dtype=f32)
        anc[..., 0] = X[:, :, :, None, None]
        anc[..., 1] = Y[:, :, :, None, None]
        anc[..., 2] = Z[:, :, :, None, None]
        anc[..., 3:6] = sizes[None, None, None, :, None, :]
        anc[..., 6] = rots[None, None, None, None, :]
        anc = anc.transpose(2, 1, 0, 3, 4, 5).copy()
        anc[..., 2] += anc[..., 5] / 2
        per_class.append(anc)
    return np.concatenate(per_class, axis=-3).reshape(-1, 7)

def limit_period(val, offset, period):
    return val - np.floor(val / period + offset) * period

def nms_bev(boxes, scores, thresh):
    order = np.argsort(-scores, kind="stable")
    b = boxes[order]
    rad = 0.5 * np.hypot(b[:, 3], b[:, 4])
    removed = np.zeros(len(order), dtype=bool)
    keep = []
    for i in range(len(order)):
        if removed[i]:
            continue
        keep.append(order[i])
        d = np.hypot(b[i + 1:, 0] - b[i, 0], b[i + 1:, 1] - b[i, 1])
        near = np.nonzero(~removed[i + 1:] & (d <= rad[i] + rad[i + 1:]))[0] + i + 1
        a = (b[i, 0], b[i, 1], b[i, 3], b[i, 4], b[i, 6])
        for j in near:
            if iou_bev(a, (b[j, 0], b[j, 1], b[j, 3], b[j, 4], b[j, 6])) > thresh:
                removed[j] = True
    return np.array(keep, dtype=np.int64)

def head_and_post(feat, sd, cfg):
    def conv1x1(name):
        w = sd["dense_head.%s.weight" % name]
        y = w.reshape(w.shape[0], -1) @ feat.reshape(feat.shape[0], -1) + sd["dense_head.%s.bias" % name][:, None]
        return y.reshape(w.shape[0], feat.shape[1], feat.shape[2]).transpose(1, 2, 0)

    cls_preds, box_preds, dir_preds = conv1x1("conv_cls"), conv1x1("conv_box"), conv1x1("conv_dir_cls")
    anchors = generate_anchors(cfg, feat.shape[1:])
    na = anchors.shape[0]
    nc = len(cfg["CLASS_NAMES"])
    cls = cls_preds.reshape(na, nc)
    box = box_preds.reshape(na, -1)
    dirp = dir_preds.reshape(na, -1)
    xa, ya, za, dxa, dya, dza, ra = [anchors[:, i] for i in range(7)]
    diag = np.sqrt(dxa ** 2 + dya ** 2)
    boxes = np.stack([box[:, 0] * diag + xa, box[:, 1] * diag + ya, box[:, 2] * dza + za,
                      np.exp(box[:, 3]) * dxa, np.exp(box[:, 4]) * dya, np.exp(box[:, 5]) * dza,
                      box[:, 6] + ra], axis=1).astype(f32)
    period = f32(2 * np.pi / int(cfg["NUM_DIR_BINS"]))
    dir_labels = np.argmax(dirp, axis=1)
    dir_rot = limit_period(boxes[:, 6] - f32(cfg["DIR_OFFSET"]), f32(cfg["DIR_LIMIT_OFFSET"]), period)
    boxes[:, 6] = dir_rot + f32(cfg["DIR_OFFSET"]) + period * dir_labels.astype(f32)
    scores_all = (1.0 / (1.0 + np.exp(-cls))).astype(f32)
    scores = scores_all.max(axis=1)
    labels = scores_all.argmax(axis=1)
    m = scores >= f32(cfg["SCORE_THRESH"])
    idx = np.nonzero(m)[0]
    if len(idx) == 0:
        return boxes[:0], scores[:0], labels[:0], 0
    s = scores[idx]
    top = np.argsort(-s, kind="stable")[: min(int(cfg["NMS_PRE_MAXSIZE"]), len(idx))]
    cand = idx[top]
    keep = nms_bev(boxes[cand].astype(np.float64), scores[cand], float(cfg["NMS_THRESH"]))
    sel = cand[keep[: int(cfg["NMS_POST_MAXSIZE"])]]
    return boxes[sel], scores[sel], labels[sel], len(idx)

def run(points, sd, cfg):
    voxels, num, coords = voxelize(points, cfg)
    pf = pillar_vfe(voxels, num, coords, sd, cfg)
    bev = scatter(pf, coords, cfg)
    feat = backbone(bev, sd, cfg)
    return head_and_post(feat, sd, cfg) + (len(num),)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="convert_openpcdet.py output folder, OpenPCDet .pth or state-dict .npz")
    ap.add_argument("points", nargs="+", help="KITTI-format .bin files (float32 x, y, z, intensity)")
    ap.add_argument("-o", "--out", required=True, help="output folder for <name>.txt")
    ap.add_argument("--cfg", help="OpenPCDet model YAML (default: model_cfg.json of the weights folder, "
                                  "else tools/cfgs/kitti_models/pointpillar.yaml values)")
    args = ap.parse_args()
    if os.path.isdir(args.weights):
        sd = load_state_dict(os.path.join(args.weights, "model.npz"))
        cfg_path = args.cfg or os.path.join(args.weights, "model_cfg.json")
    else:
        sd = load_state_dict(args.weights)
        cfg_path = args.cfg
    cfg = load_model_cfg(cfg_path if cfg_path and os.path.exists(cfg_path) else None)
    os.makedirs(args.out, exist_ok=True)
    for path in args.points:
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        boxes, scores, labels, n_cand, n_vox = run(pts, sd, cfg)
        names = [cfg["CLASS_NAMES"][int(l)] for l in labels]
        rows = np.concatenate([boxes, scores[:, None]], axis=1) if len(boxes) else np.zeros((0, 8))
        out = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0] + ".txt")
        write_boxes(out, names, rows, "openpcdet_numpy, %d voxels, %d boxes >= score threshold" % (n_vox, n_cand))
        print("%s: %d voxels, %d candidates -> %d boxes -> %s" % (path, n_vox, n_cand, len(names), out))

if __name__ == "__main__":
    main()
