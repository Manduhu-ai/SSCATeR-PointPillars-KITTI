#!/usr/bin/env python3
import argparse
import os

import numpy as np

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", help="KITTI .bin (float32 x, y, z, intensity)")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--sweeps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=5.0, help="m/s (0.1 s between sweeps)")
    args = ap.parse_args()
    pts = np.fromfile(args.sweep, dtype=np.float32).reshape(-1, 4)
    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.sweep))[0]
    for k in range(args.sweeps):
        q = pts.copy()
        q[:, 0] -= np.float32(args.speed * 0.1 * k)
        q.tofile(os.path.join(args.out, "%s_%03d.bin" % (name, k)))
    print("wrote %d sweeps of %d points to %s (%.1f m in total)" % (args.sweeps, len(pts), args.out,
                                                                   args.speed * 0.1 * (args.sweeps - 1)))

if __name__ == "__main__":
    main()
