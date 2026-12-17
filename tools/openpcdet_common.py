import json
import math
import os

import numpy as np

KITTI_POINTPILLAR = {
    "CLASS_NAMES": ["Car", "Pedestrian", "Cyclist"],
    "POINT_CLOUD_RANGE": [0.0, -39.68, -3.0, 69.12, 39.68, 1.0],
    "VOXEL_SIZE": [0.16, 0.16, 4.0],
    "MAX_POINTS_PER_VOXEL": 32,
    "MAX_NUMBER_OF_VOXELS": 40000,
    "VFE": {"WITH_DISTANCE": False, "USE_ABSLOTE_XYZ": True, "USE_NORM": True, "NUM_FILTERS": [64]},
    "BACKBONE_2D": {"LAYER_NUMS": [3, 5, 5], "LAYER_STRIDES": [2, 2, 2], "NUM_FILTERS": [64, 128, 256],
                    "UPSAMPLE_STRIDES": [1, 2, 4], "NUM_UPSAMPLE_FILTERS": [128, 128, 128]},
    "ANCHOR_GENERATOR_CONFIG": [
        {"class_name": "Car", "anchor_sizes": [[3.9, 1.6, 1.56]], "anchor_rotations": [0, 1.57],
         "anchor_bottom_heights": [-1.78], "align_center": False, "feature_map_stride": 2},
        {"class_name": "Pedestrian", "anchor_sizes": [[0.8, 0.6, 1.73]], "anchor_rotations": [0, 1.57],
         "anchor_bottom_heights": [-0.6], "align_center": False, "feature_map_stride": 2},
        {"class_name": "Cyclist", "anchor_sizes": [[1.76, 0.6, 1.73]], "anchor_rotations": [0, 1.57],
         "anchor_bottom_heights": [-0.6], "align_center": False, "feature_map_stride": 2},
    ],
    "DIR_OFFSET": 0.78539,
    "DIR_LIMIT_OFFSET": 0.0,
    "NUM_DIR_BINS": 2,
    "SCORE_THRESH": 0.1,
    "NMS_THRESH": 0.01,
    "NMS_PRE_MAXSIZE": 4096,
    "NMS_POST_MAXSIZE": 500,
}

def load_model_cfg(path=None):
    cfg = json.loads(json.dumps(KITTI_POINTPILLAR))
    if path is None:
        return cfg
    if path.endswith(".json"):
        cfg.update(json.load(open(path)))
        return cfg
    import yaml
    y = yaml.safe_load(open(path))
    if "CLASS_NAMES" in y:
        cfg["CLASS_NAMES"] = list(y["CLASS_NAMES"])
    data = y.get("DATA_CONFIG", {}) or {}
    if "POINT_CLOUD_RANGE" in data:
        cfg["POINT_CLOUD_RANGE"] = [float(v) for v in data["POINT_CLOUD_RANGE"]]
    for proc in data.get("DATA_PROCESSOR", []) or []:
        if proc.get("NAME") == "transform_points_to_voxels":
            cfg["VOXEL_SIZE"] = [float(v) for v in proc["VOXEL_SIZE"]]
            cfg["MAX_POINTS_PER_VOXEL"] = int(proc["MAX_POINTS_PER_VOXEL"])
            mv = proc.get("MAX_NUMBER_OF_VOXELS", 40000)
            cfg["MAX_NUMBER_OF_VOXELS"] = int(mv["test"] if isinstance(mv, dict) else mv)
    model = y.get("MODEL", {}) or {}
    if model.get("NAME") not in (None, "PointPillar"):
        raise SystemExit("only OpenPCDet's PointPillar model is supported (MODEL.NAME = %s)" % model.get("NAME"))
    vfe = model.get("VFE", {}) or {}
    for k in ("WITH_DISTANCE", "USE_ABSLOTE_XYZ", "USE_NORM", "NUM_FILTERS"):
        if k in vfe:
            cfg["VFE"][k] = vfe[k]
    bb = model.get("BACKBONE_2D", {}) or {}
    for k in cfg["BACKBONE_2D"]:
        if k in bb:
            cfg["BACKBONE_2D"][k] = [int(v) if float(v).is_integer() else float(v) for v in bb[k]]
    head = model.get("DENSE_HEAD", {}) or {}
    if head.get("NAME", "AnchorHeadSingle") != "AnchorHeadSingle":
        raise SystemExit("only AnchorHeadSingle is supported (DENSE_HEAD.NAME = %s)" % head.get("NAME"))
    if "ANCHOR_GENERATOR_CONFIG" in head:
        cfg["ANCHOR_GENERATOR_CONFIG"] = head["ANCHOR_GENERATOR_CONFIG"]
    for k in ("DIR_OFFSET", "DIR_LIMIT_OFFSET", "NUM_DIR_BINS"):
        if k in head:
            cfg[k] = head[k]
    post = model.get("POST_PROCESSING", {}) or {}
    if "SCORE_THRESH" in post:
        cfg["SCORE_THRESH"] = float(post["SCORE_THRESH"])
    nms = post.get("NMS_CONFIG", {}) or {}
    if nms.get("MULTI_CLASSES_NMS", False):
        raise SystemExit("MULTI_CLASSES_NMS is not supported (class-agnostic NMS only)")
    for k in ("NMS_THRESH", "NMS_PRE_MAXSIZE", "NMS_POST_MAXSIZE"):
        if k in nms:
            cfg[k] = nms[k]
    return cfg

def load_state_dict(path):
    if path.endswith(".npz"):
        z = np.load(path)
        return {k: z[k].astype(np.float32) for k in z.files}
    try:
        import torch
    except ImportError:
        raise SystemExit("reading %s needs PyTorch (pip install torch), or pass the model.npz written by "
                         "convert_openpcdet.py" % path)
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(path, map_location="cpu")
    sd = ck
    for key in ("model_state", "state_dict", "model"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    out = {}
    for k, v in sd.items():
        if hasattr(v, "detach") and v.dtype.is_floating_point:
            out[k[7:] if k.startswith("module.") else k] = v.detach().cpu().float().numpy()
    return out

def anchor_list(cfg):
    out = []
    for ci, a in enumerate(cfg["ANCHOR_GENERATOR_CONFIG"]):
        if len(a["anchor_bottom_heights"]) != 1:
            raise SystemExit("one anchor bottom height per class is supported")
        if int(a.get("feature_map_stride", 2)) != 2:
            raise SystemExit("feature_map_stride must be 2")
        zb = float(a["anchor_bottom_heights"][0])
        for (dx, dy, dz) in a["anchor_sizes"]:
            for r in a["anchor_rotations"]:
                out.append((ci, float(dx), float(dy), float(dz), zb + 0.5 * float(dz), float(r),
                            bool(a.get("align_center", False))))
    return out

def grid_size(cfg):
    r = np.array(cfg["POINT_CLOUD_RANGE"], dtype=np.float32)
    v = np.array(cfg["VOXEL_SIZE"], dtype=np.float32)
    return np.round((r[3:6] - r[0:3]) / v).astype(np.int64)

def read_boxes(path):
    names, rows = [], []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        names.append(p[0])
        rows.append([float(v) for v in p[1:9]])
    return names, np.array(rows, dtype=np.float64).reshape(-1, 8)

def write_boxes(path, names, boxes, comment=None):
    with open(path, "w") as f:
        f.write("# %s%d boxes: class x y z l w h yaw score\n" % ((comment + ", ") if comment else "", len(names)))
        for n, b in zip(names, boxes):
            f.write("%s %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f\n" % (n, *[float(v) for v in b[:8]]))

def box_polygon(x, y, l, w, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + dx * c - dy * s, y + dx * s + dy * c)
            for dx, dy in ((0.5 * l, 0.5 * w), (-0.5 * l, 0.5 * w), (-0.5 * l, -0.5 * w), (0.5 * l, -0.5 * w))]

def iou_bev(a, b):
    if a[2] * a[3] <= 0 or b[2] * b[3] <= 0:
        return 0.0
    if math.hypot(a[0] - b[0], a[1] - b[1]) > 0.5 * (math.hypot(a[2], a[3]) + math.hypot(b[2], b[3])):
        return 0.0
    subj = box_polygon(*a)
    clip = box_polygon(*b)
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
                t = sp / (sp - sq)
                new.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        subj = new
        if not subj:
            return 0.0
    inter = 0.0
    for i in range(len(subj)):
        inter += subj[i][0] * subj[(i + 1) % len(subj)][1] - subj[(i + 1) % len(subj)][0] * subj[i][1]
    inter = max(0.5 * inter, 0.0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0

def read_kitti_calib(path):
    vals = {}
    for line in open(path):
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        vals[k.strip()] = np.array([float(x) for x in v.split()])
    r0 = vals["R0_rect"].reshape(3, 3)
    v2c = vals["Tr_velo_to_cam"].reshape(3, 4)
    return r0, v2c

def read_kitti_label(label_path, calib_path):
    r0, v2c = read_kitti_calib(calib_path)
    R0 = np.eye(4)
    R0[:3, :3] = r0
    V2C = np.eye(4)
    V2C[:3, :] = v2c
    rect_to_lidar = np.linalg.inv(R0 @ V2C)
    names, rows = [], []
    for line in open(label_path):
        p = line.split()
        if len(p) < 15 or p[0] == "DontCare":
            continue
        h, w, l = float(p[8]), float(p[9]), float(p[10])
        loc = np.array([float(p[11]), float(p[12]), float(p[13]), 1.0])
        ry = float(p[14])
        xyz = (rect_to_lidar @ loc)[:3]
        xyz[2] += 0.5 * h
        names.append(p[0])
        rows.append([xyz[0], xyz[1], xyz[2], l, w, h, -(ry + math.pi / 2), 1.0])
    return names, np.array(rows, dtype=np.float64).reshape(-1, 8)

def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)

def tools_dir():
    return os.path.dirname(os.path.abspath(__file__))
