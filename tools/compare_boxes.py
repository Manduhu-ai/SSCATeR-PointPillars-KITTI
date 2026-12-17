#!/usr/bin/env python3
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openpcdet_common import iou_bev, read_boxes

def angle_diff(a, b):
    d = (a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)

def match(na, A, ia, nb, B, min_iou):
    pairs, used = [], set()
    for i in sorted(ia, key=lambda k: -A[k, 7]):
        best, bj = 0.0, -1
        for j in range(len(B)):
            if j in used or nb[j] != na[i]:
                continue
            v = iou_bev((A[i, 0], A[i, 1], A[i, 3], A[i, 4], A[i, 6]), (B[j, 0], B[j, 1], B[j, 3], B[j, 4], B[j, 6]))
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= min_iou:
            used.add(bj)
            pairs.append((i, bj, best))
    return pairs

def compare(fa, fb, args):
    na, A = read_boxes(fa)
    nb, B = read_boxes(fb)
    ia = [k for k in range(len(A)) if A[k, 7] >= args.min_score]
    ib = [k for k in range(len(B)) if B[k, 7] >= args.min_score]
    pairs = match(na, A, ia, nb, B, args.iou)
    back = match(nb, B, ib, na, A, args.iou)
    agree_a = len(pairs) / len(ia) if ia else 1.0
    agree_b = len(back) / len(ib) if ib else 1.0
    print("%s: %d boxes | %s: %d boxes | score >= %.2f, matched (same class, IoU >= %.2f): %d"
          % (fa, len(ia), fb, len(ib), args.min_score, args.iou, len(pairs)))
    ok = True
    if pairs:
        d = np.array([[np.hypot(A[i, 0] - B[j, 0], A[i, 1] - B[j, 1]), abs(A[i, 2] - B[j, 2]),
                       np.abs(A[i, 3:6] - B[j, 3:6]).max(), angle_diff(A[i, 6], B[j, 6]), abs(A[i, 7] - B[j, 7]), v]
                      for i, j, v in pairs])
        print("   matched pairs: mean / max  centre %.4f / %.4f m, z %.4f / %.4f m, size %.4f / %.4f m, "
              "yaw %.4f / %.4f rad, score %.5f / %.5f, IoU min %.4f"
              % (d[:, 0].mean(), d[:, 0].max(), d[:, 1].mean(), d[:, 1].max(), d[:, 2].mean(), d[:, 2].max(),
                 d[:, 3].mean(), d[:, 3].max(), d[:, 4].mean(), d[:, 4].max(), d[:, 5].min()))
        if args.strict and (d[:, 5].min() < 0.99 or d[:, 4].max() > 0.002):
            ok = False
    cross = [(i, j) for i, j, _ in pairs if B[j, 7] < args.min_score] + \
            [(j, i) for i, j, _ in back if A[j, 7] < args.min_score]
    if cross:
        show = ", ".join("%s %.3f / %.3f at (%.1f, %.1f)" % (na[i], A[i, 7], B[j, 7], A[i, 0], A[i, 1]) for i, j in cross[:6])
        print("   across the score cut (score in the first / second file): %d  (%s%s)"
              % (len(cross), show, ", ..." if len(cross) > 6 else ""))
    for tag, names, X, sel, used in (("only in the first ", na, A, ia, {p[0] for p in pairs}),
                                     ("only in the second", nb, B, ib, {p[0] for p in back})):
        rest = [k for k in sel if k not in used]
        if rest:
            ok = ok and not args.strict
            rest.sort(key=lambda k: -X[k, 7])
            show = ", ".join("%s %.3f at (%.1f, %.1f)" % (names[k], X[k, 7], X[k, 0], X[k, 1]) for k in rest[:8])
            print("   %s: %d  (%s%s)" % (tag, len(rest), show, ", ..." if len(rest) > 8 else ""))
    by_class = {}
    for k in ia:
        by_class.setdefault(na[k], [0, 0])[0] += 1
    for k in ib:
        by_class.setdefault(nb[k], [0, 0])[1] += 1
    print("   per class (first / second): " + ", ".join("%s %d / %d" % (k, v[0], v[1]) for k, v in sorted(by_class.items())))
    if args.agree is not None:
        print("   with a partner: first %.1f%%, second %.1f%%" % (100 * agree_a, 100 * agree_b))
        ok = ok and agree_a >= args.agree and agree_b >= args.agree
    return ok

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--agree", type=float)
    args = ap.parse_args()
    if os.path.isdir(args.first):
        names = sorted(set(os.listdir(args.first)) & set(os.listdir(args.second)))
        names = [n for n in names if n.endswith(".txt")]
        if not names:
            raise SystemExit("no file name is in both folders")
        pairs = [(os.path.join(args.first, n), os.path.join(args.second, n)) for n in names]
    else:
        pairs = [(args.first, args.second)]
    ok = all([compare(a, b, args) for a, b in pairs])
    if args.strict or args.agree is not None:
        print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
