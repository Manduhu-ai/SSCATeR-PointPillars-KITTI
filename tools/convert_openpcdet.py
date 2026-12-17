#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openpcdet_common import anchor_list, grid_size, load_model_cfg, load_state_dict, save_json

BN_EPS = 1e-3

def fold_bn(sd, name, n):
    g, b = sd[name + ".weight"].astype(np.float64), sd[name + ".bias"].astype(np.float64)
    m, v = sd[name + ".running_mean"].astype(np.float64), sd[name + ".running_var"].astype(np.float64)
    if g.shape != (n,):
        raise SystemExit("%s: %d channels, expected %d" % (name, g.shape[0], n))
    s = g / np.sqrt(v + BN_EPS)
    return s.astype(np.float32), (b - m * s).astype(np.float32)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="OpenPCDet .pth (or a state dict saved as .npz)")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--cfg", help="OpenPCDet model YAML (default: KITTI pointpillar.yaml values)")
    args = ap.parse_args()

    cfg = load_model_cfg(args.cfg)
    sd = load_state_dict(args.checkpoint)
    os.makedirs(args.out, exist_ok=True)
    files = {}

    def put(name, arr):
        files[name] = np.ascontiguousarray(arr, dtype=np.float32)

    def need(key):
        if key not in sd:
            raise SystemExit("%s not in the checkpoint: is it OpenPCDet's PointPillar (PillarVFE + BaseBEVBackbone"
                             " + AnchorHeadSingle)?" % key)
        return sd[key]

    vfe = cfg["VFE"]
    if len([k for k in sd if k.startswith("vfe.pfn_layers.") and k.endswith(".linear.weight")]) != 1:
        raise SystemExit("one PFN layer is supported (VFE.NUM_FILTERS = [C])")
    if not vfe["USE_ABSLOTE_XYZ"] or vfe["WITH_DISTANCE"]:
        raise SystemExit("PillarVFE with USE_ABSLOTE_XYZ True and WITH_DISTANCE False is supported")
    w = need("vfe.pfn_layers.0.linear.weight")
    CP, NF = w.shape
    if NF != 10:
        raise SystemExit("PFN input has %d features, expected 10 (x y z r, offsets to mean and centre)" % NF)
    put("pfn.weight.bin", w)
    if "vfe.pfn_layers.0.norm.weight" in sd:
        s, t = fold_bn(sd, "vfe.pfn_layers.0.norm", CP)
    else:
        s, t = np.ones(CP, np.float32), sd.get("vfe.pfn_layers.0.linear.bias", np.zeros(CP, np.float32))
    put("pfn.bn_scale.bin", s)
    put("pfn.bn_shift.bin", t)

    bb = cfg["BACKBONE_2D"]
    if len(bb["LAYER_NUMS"]) != 3 or list(bb["LAYER_STRIDES"]) != [2, 2, 2]:
        raise SystemExit("three blocks with stride 2 are supported (LAYER_STRIDES = [2, 2, 2])")
    if [float(v) for v in bb["UPSAMPLE_STRIDES"]] != [1.0, 2.0, 4.0]:
        raise SystemExit("UPSAMPLE_STRIDES must be [1, 2, 4] (all branches end at 1/2 resolution)")
    cin = CP
    block_c, layers, up_c, dk = [], [], [], []
    for b in range(3):
        pre = "backbone_2d.blocks.%d" % b
        n_conv = 0
        while "%s.%d.weight" % (pre, 1 + 3 * n_conv) in sd:
            n_conv += 1
        if n_conv < 1:
            raise SystemExit("%s has no conv layers" % pre)
        for i in range(n_conv):
            wc = sd["%s.%d.weight" % (pre, 1 + 3 * i)]
            if wc.ndim != 4 or wc.shape[2:] != (3, 3) or wc.shape[1] != cin:
                raise SystemExit("%s.%d.weight: shape %s, expected [C][%d][3][3]" % (pre, 1 + 3 * i, wc.shape, cin))
            name = "block%d.%s" % (b + 1, "conv0" if i == 0 else "subm%d" % i)
            put(name + ".weight.bin", wc)
            s, t = fold_bn(sd, "%s.%d" % (pre, 2 + 3 * i), wc.shape[0])
            put(name + ".bn_scale.bin", s)
            put(name + ".bn_shift.bin", t)
            cin = wc.shape[0]
        block_c.append(cin)
        layers.append(n_conv - 1)
        wd = need("backbone_2d.deblocks.%d.0.weight" % b)
        if wd.shape[0] != cin or wd.shape[2] != wd.shape[3]:
            raise SystemExit("deblock %d: unexpected shape %s" % (b, wd.shape))
        put("deconv%d.weight.bin" % (b + 1), wd)
        s, t = fold_bn(sd, "backbone_2d.deblocks.%d.1" % b, wd.shape[1])
        put("deconv%d.bn_scale.bin" % (b + 1), s)
        put("deconv%d.bn_shift.bin" % (b + 1), t)
        up_c.append(wd.shape[1])
        dk.append(wd.shape[2])
    if len(set(up_c)) != 1:
        raise SystemExit("the three deblocks must have the same number of output channels (%s)" % up_c)
    if "backbone_2d.deblocks.3.0.weight" in sd:
        raise SystemExit("an extra deblock after the concatenation is not supported")

    anchors = anchor_list(cfg)
    A, NC, NB = len(anchors), len(cfg["CLASS_NAMES"]), int(cfg["NUM_DIR_BINS"])
    if any(a[6] for a in anchors) or len(set(a[6] for a in anchors)) > 1:
        raise SystemExit("anchors with align_center True are not supported")
    cc = need("dense_head.conv_cls.weight")
    cb = need("dense_head.conv_box.weight")
    cd = need("dense_head.conv_dir_cls.weight")
    CC = 3 * up_c[0]
    for name, wt, n in (("conv_cls", cc, A * NC), ("conv_box", cb, A * 7), ("conv_dir_cls", cd, A * NB)):
        if wt.shape[0] != n or wt.shape[1] != CC:
            raise SystemExit("dense_head.%s: shape %s, expected [%d][%d][1][1] (%d anchors, %d classes)"
                             % (name, wt.shape, n, CC, A, NC))
    put("head.weight.bin", np.concatenate([cc.reshape(A * NC, CC), cb.reshape(A * 7, CC), cd.reshape(A * NB, CC)]))
    put("head.bias.bin", np.concatenate([need("dense_head.conv_cls.bias"), need("dense_head.conv_box.bias"),
                                         need("dense_head.conv_dir_cls.bias")]))
    put("anchors.bin", np.array([[a[1], a[2], a[3], a[4], a[5]] for a in anchors], dtype=np.float32))

    for name, arr in files.items():
        arr.tofile(os.path.join(args.out, name))
    np.savez(os.path.join(args.out, "model.npz"), **sd)
    save_json(os.path.join(args.out, "model_cfg.json"), cfg)

    r, vs = cfg["POINT_CLOUD_RANGE"], cfg["VOXEL_SIZE"]
    gs = grid_size(cfg)
    flags = ["--openpcdet"]
    if [round(v, 4) for v in r] != [0.0, -39.68, -3.0, 69.12, 39.68, 1.0]:
        flags += ["--range"] + ["%g" % v for v in r]
    if [round(v, 4) for v in vs[:2]] != [0.16, 0.16]:
        flags += ["--voxel", "%g" % vs[0], "%g" % vs[1]]
    mp = int(cfg["MAX_POINTS_PER_VOXEL"])
    if mp != 32:
        flags += ["--points-per-slot", str(mp), "--pfn-max-points", str(mp)]
    if CP != 64:
        flags += ["--pfn-channels", str(CP)]
    if block_c != [64, 128, 256]:
        flags += ["--block-channels"] + [str(c) for c in block_c]
    if up_c != [128, 128, 128]:
        flags += ["--up-channels"] + [str(c) for c in up_c]
    if layers != [3, 5, 5]:
        flags += ["--layers"] + [str(n) for n in layers]
    if A != 6 or NC != 3:
        flags += ["--anchors", str(A), "--classes", str(NC)]
    if dk != [1, 2, 4]:
        flags += ["--deconv-kernel"] + [str(k) for k in dk]
    if abs(cfg["SCORE_THRESH"] - 0.1) > 1e-9:
        flags += ["--score", "%g" % cfg["SCORE_THRESH"]]
    if abs(cfg["NMS_THRESH"] - 0.01) > 1e-9:
        flags += ["--nms", "%g" % cfg["NMS_THRESH"]]
    if int(cfg["NMS_PRE_MAXSIZE"]) != 4096:
        flags += ["--pre-max", str(int(cfg["NMS_PRE_MAXSIZE"]))]
    if int(cfg["NMS_POST_MAXSIZE"]) != 500:
        flags += ["--post-max", str(int(cfg["NMS_POST_MAXSIZE"]))]
    if NB != 2 or abs(float(cfg["DIR_OFFSET"]) - 0.78539) > 1e-6 or float(cfg["DIR_LIMIT_OFFSET"]) != 0.0:
        raise SystemExit("NUM_DIR_BINS 2, DIR_OFFSET 0.78539 and DIR_LIMIT_OFFSET 0 are supported")
    if (gs[0] % 8) or (gs[1] % 8):
        raise SystemExit("the pillar grid %d x %d must be a multiple of 8 in x and y" % (gs[0], gs[1]))
    flags += ["--weights", args.out]
    with open(os.path.join(args.out, "flags.txt"), "w") as f:
        f.write(" ".join(flags) + "\n")

    print("classes %s, %d anchors per location, pillar grid %d x %d" % (cfg["CLASS_NAMES"], A, gs[0], gs[1]))
    print("PFN %d -> %d, blocks %s (+%s convs), deconvs %s -> %d each, head %d -> %d"
          % (NF, CP, block_c, layers, dk, up_c[0], CC, A * (NC + 7 + NB)))
    print("wrote %d weight files, model.npz and model_cfg.json to %s" % (len(files), args.out))
    print("run:  ./cuda_pp %s --kitti <sweep.bin> --save-boxes <out dir>" % " ".join(flags))

if __name__ == "__main__":
    main()
