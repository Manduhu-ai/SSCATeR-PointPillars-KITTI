#!/usr/bin/env python3
import argparse
import glob
import os

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

class BinDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, files, logger):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=False, root_path=None,
                         logger=logger)
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        points = np.fromfile(self.files[index], dtype=np.float32).reshape(-1, 4)
        return self.prepare_data(data_dict={"points": points, "frame_id": index})

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg_file", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", nargs="+", required=True, help=".bin files or folders")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = []
    for d in args.data:
        files += sorted(glob.glob(os.path.join(d, "*.bin"))) if os.path.isdir(d) else [d]
    cfg_from_yaml_file(args.cfg_file, cfg)
    logger = common_utils.create_logger()
    ds = BinDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, files, logger)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()
    os.makedirs(args.out, exist_ok=True)
    with torch.no_grad():
        for i, path in enumerate(files):
            batch = ds.collate_batch([ds[i]])
            load_data_to_gpu(batch)
            pred, _ = model.forward(batch)
            boxes = pred[0]["pred_boxes"].cpu().numpy()
            scores = pred[0]["pred_scores"].cpu().numpy()
            labels = pred[0]["pred_labels"].cpu().numpy()
            out = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0] + ".txt")
            with open(out, "w") as f:
                f.write("# OpenPCDet %s, %d boxes: class x y z l w h yaw score\n" % (os.path.basename(args.ckpt), len(boxes)))
                for b, s, l in zip(boxes, scores, labels):
                    f.write("%s %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f\n" % (cfg.CLASS_NAMES[int(l) - 1], *b[:7], s))
            print("%s: %d boxes -> %s" % (path, len(boxes), out))

if __name__ == "__main__":
    main()
