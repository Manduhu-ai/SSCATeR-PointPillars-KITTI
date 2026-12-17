#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openpcdet_common import KITTI_POINTPILLAR

YAML = """CLASS_NAMES: ['Car', 'Pedestrian', 'Cyclist']
DATA_CONFIG:
    POINT_CLOUD_RANGE: [%s]
    DATA_PROCESSOR:
        - NAME: transform_points_to_voxels
          VOXEL_SIZE: [0.16, 0.16, 4]
          MAX_POINTS_PER_VOXEL: 32
          MAX_NUMBER_OF_VOXELS: {'train': 16000, 'test': 40000}
MODEL:
    NAME: PointPillar
    VFE: {NAME: PillarVFE, WITH_DISTANCE: False, USE_ABSLOTE_XYZ: True, USE_NORM: True, NUM_FILTERS: [%d]}
    BACKBONE_2D:
        NAME: BaseBEVBackbone
        LAYER_NUMS: [3, 5, 5]
        LAYER_STRIDES: [2, 2, 2]
        NUM_FILTERS: [%d, %d, %d]
        UPSAMPLE_STRIDES: [1, 2, 4]
        NUM_UPSAMPLE_FILTERS: [%d, %d, %d]
"""
SIZES = {
    "small": ("0, -10.24, -3, 20.48, 10.24, 1", 32, (32, 64, 128), 64, 18.0, 0.2),
    "mid": ("0, -5.12, -3, 10.24, 5.12, 1", 64, (64, 128, 256), 128, 9.0, 0.2),
    "kitti": ("0, -39.68, -3, 69.12, 39.68, 1", 64, (64, 128, 256), 128, 60.0, 0.16),
    "odd": ("0, -8.32, -3, 14.08, 8.32, 1", 32, (32, 64, 128), 64, 13.0, 0.2),
}

def fake_state_dict(size, rng):
    _, CP, NF, U, _, _ = SIZES[size]
    layers = [3, 5, 5]
    A, NC = 6, 3
    sd = {}

    def bn(name, c):
        sd[name + ".weight"] = rng.uniform(0.6, 1.4, c)
        sd[name + ".bias"] = rng.normal(0.0, 0.2, c)
        sd[name + ".running_mean"] = rng.normal(0.0, 0.2, c)
        sd[name + ".running_var"] = rng.uniform(0.5, 1.5, c)
        sd[name + ".num_batches_tracked"] = np.array(1000.0)

    sd["vfe.pfn_layers.0.linear.weight"] = rng.normal(0.0, 0.3, (CP, 10))
    bn("vfe.pfn_layers.0.norm", CP)
    cin = CP
    for b in range(3):
        pre = "backbone_2d.blocks.%d" % b
        for i in range(1 + layers[b]):
            sd["%s.%d.weight" % (pre, 1 + 3 * i)] = rng.normal(0.0, math.sqrt(2.0 / (9 * cin)), (NF[b], cin, 3, 3))
            bn("%s.%d" % (pre, 2 + 3 * i), NF[b])
            cin = NF[b]
        k = [1, 2, 4][b]
        sd["backbone_2d.deblocks.%d.0.weight" % b] = rng.normal(0.0, math.sqrt(2.0 / cin), (cin, U, k, k))
        bn("backbone_2d.deblocks.%d.1" % b, U)
    CC = 3 * U
    sd["dense_head.conv_cls.weight"] = rng.normal(0.0, 0.03, (A * NC, CC, 1, 1))
    sd["dense_head.conv_cls.bias"] = np.full(A * NC, -3.5) + rng.normal(0.0, 0.1, A * NC)
    sd["dense_head.conv_box.weight"] = rng.normal(0.0, 0.003, (A * 7, CC, 1, 1))
    sd["dense_head.conv_box.bias"] = rng.normal(0.0, 0.05, A * 7)
    sd["dense_head.conv_dir_cls.weight"] = rng.normal(0.0, 0.05, (A * 2, CC, 1, 1))
    sd["dense_head.conv_dir_cls.bias"] = rng.normal(0.0, 0.1, A * 2)
    return {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()}

def ray_box(o, d, c, size, yaw):
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ol = R @ (o - c)
    dl = d @ R.T
    half = np.asarray(size) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - ol) / dl
        t2 = (half - ol) / dl
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= tmin) & (tmax > 0)
    t = np.where(tmin > 0, tmin, tmax)
    return np.where(hit, t, np.inf)

def make_sweep(rng, size):
    _, _, _, _, span, step = SIZES[size]
    elev = np.radians(np.linspace(2.0, -24.9, 64))
    az = np.radians(np.arange(0.0, 360.0, step))
    E, Az = np.meshgrid(elev, az, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(Az), np.cos(E) * np.sin(Az), np.sin(E)], -1).reshape(-1, 3)
    o = np.zeros(3)
    t = np.full(len(d), np.inf)
    with np.errstate(divide="ignore"):
        tg = np.where(d[:, 2] < 0, -1.73 / d[:, 2], np.inf)
    t = np.minimum(t, tg)
    objs = []
    for _ in range(25 if size == "kitti" else 6):
        x, y = rng.uniform(2.0, span), rng.uniform(-span / 2, span / 2)
        kind = rng.integers(0, 3)
        size = [(3.9, 1.6, 1.56), (0.8, 0.6, 1.73), (1.76, 0.6, 1.73)][kind]
        objs.append(((x, y, -1.73 + size[2] / 2), size, rng.uniform(-math.pi, math.pi)))
    objs.append(((4.5, min(6.0, span / 3), -0.5), (6.0, 0.3, 2.5), 0.2))
    for c, size, yaw in objs:
        t = np.minimum(t, ray_box(o, d, np.array(c), size, yaw))
    ok = np.isfinite(t) & (t < 120.0)
    p = d[ok] * t[ok, None] + rng.normal(0.0, 0.01, (ok.sum(), 3))
    r = rng.uniform(0.0, 1.0, (ok.sum(), 1))
    return np.concatenate([p, r], 1).astype(np.float32)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--size", choices=sorted(SIZES), default="small")
    ap.add_argument("--sweeps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "model.npz"), **fake_state_dict(args.size, rng))
    r, CP, NF, U, _, _ = SIZES[args.size]
    open(os.path.join(args.out, "model.yaml"), "w").write(YAML % (r, CP, NF[0], NF[1], NF[2], U, U, U))
    cfg = json.loads(json.dumps(KITTI_POINTPILLAR))
    cfg["POINT_CLOUD_RANGE"] = [float(v) for v in r.split(",")]
    cfg["VFE"]["NUM_FILTERS"] = [CP]
    cfg["BACKBONE_2D"]["NUM_FILTERS"] = list(NF)
    cfg["BACKBONE_2D"]["NUM_UPSAMPLE_FILTERS"] = [U, U, U]
    json.dump(cfg, open(os.path.join(args.out, "model.json"), "w"), indent=1)
    for i in range(args.sweeps):
        pts = make_sweep(rng, args.size)
        pts.tofile(os.path.join(args.out, "sweep_%04d.bin" % i))
        print("sweep_%04d.bin: %d points" % (i, len(pts)))

if __name__ == "__main__":
    main()
