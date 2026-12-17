#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openpcdet_common import box_polygon, read_boxes, read_kitti_label

COLORS = {"Car": "#1f5fbf", "Pedestrian": "#d62728", "Cyclist": "#ff7f0e"}

def draw(ax, names, B, style, width, with_score):
    for n, b in zip(names, B):
        c = COLORS.get(n, "#7f3fbf") if style != "gt" else "#1a9e3a"
        poly = box_polygon(b[0], b[1], b[3], b[4], b[6])
        xs = [p[0] for p in poly] + [poly[0][0]]
        ys = [p[1] for p in poly] + [poly[0][1]]
        ax.plot(xs, ys, color=c, lw=width, ls="--" if style == "dashed" else "-")
        hx, hy = b[0] + 0.5 * b[3] * np.cos(b[6]), b[1] + 0.5 * b[3] * np.sin(b[6])
        ax.plot([b[0], hx], [b[1], hy], color=c, lw=width)
        if with_score:
            ax.text(b[0], b[1] + 0.5 * max(b[3], b[4]) + 0.3, "%.2f" % b[7], color=c, fontsize=6,
                    ha="center", va="bottom", clip_on=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points", help="KITTI .bin sweep (float32 x, y, z, intensity)")
    ap.add_argument("boxes", nargs="?", help="box file (cuda_pp --save-boxes)")
    ap.add_argument("--other", help="second box file, drawn dashed")
    ap.add_argument("--label", help="KITTI label_2 file (ground truth, needs --calib)")
    ap.add_argument("--calib", help="KITTI calib file")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--range", type=float, nargs=4, default=[0.0, 69.12, -39.68, 39.68], metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("-o", "--out", default="bev.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = np.fromfile(args.points, dtype=np.float32).reshape(-1, 4)
    x0, x1, y0, y1 = args.range
    m = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    p = pts[m]
    w = 12.0
    fig, ax = plt.subplots(figsize=(w, w * (x1 - x0) / (y1 - y0) + 0.6), dpi=150)
    ax.scatter(p[:, 1], p[:, 0], s=0.4, c=np.clip(p[:, 2], -2.5, 1.0), cmap="Greys", linewidths=0, vmin=-3.5, vmax=0.5,
               rasterized=True)

    def swap(names, B):
        S = B.copy()
        S[:, 0], S[:, 1] = B[:, 1], B[:, 0]
        S[:, 3], S[:, 4] = B[:, 3], B[:, 4]
        S[:, 6] = np.pi / 2 - B[:, 6]
        return names, S

    title = [os.path.basename(args.points)]
    if args.label:
        if not args.calib:
            raise SystemExit("--label needs --calib")
        gn, G = read_kitti_label(args.label, args.calib)
        draw(ax, *swap(gn, G), "gt", 2.2, False)
        title.append("ground truth green (%d)" % len(gn))
    if args.other:
        on, O = read_boxes(args.other)
        k = O[:, 7] >= args.min_score
        draw(ax, *swap([n for n, kk in zip(on, k) if kk], O[k]), "dashed", 0.9, False)
        title.append("%s dashed (%d)" % (os.path.basename(os.path.dirname(os.path.abspath(args.other))), k.sum()))
    if args.boxes:
        bn, B = read_boxes(args.boxes)
        k = B[:, 7] >= args.min_score
        draw(ax, *swap([n for n, kk in zip(bn, k) if kk], B[k]), "solid", 1.0, True)
        title.append("%s solid (%d with score >= %.2f)" % (os.path.basename(os.path.dirname(os.path.abspath(args.boxes))), k.sum(), args.min_score))
    ax.set_xlim(y1, y0)
    ax.set_ylim(x0, x1)
    ax.set_aspect("equal")
    ax.set_xlabel("y (m, left)")
    ax.set_ylabel("x (m, forward)")
    ax.set_title(" | ".join(title) + "\nCar blue, Pedestrian red, Cyclist orange", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out)
    print("wrote", args.out)

if __name__ == "__main__":
    main()
