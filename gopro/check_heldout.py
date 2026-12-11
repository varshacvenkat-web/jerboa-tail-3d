"""
Is the 3D tail right? Check it against a camera that was NOT used to build it.

With only 2 cameras, "error 0.00 px" means nothing (two rays can always be made to meet). The honest test:
build the tail from GP6 + GP8, project those 3D points into GP9 (and GP7), and measure how far they land from
the tail SAM3 found in that camera. If the calibration and sync are right, they land on the tail.

  cd ~/Downloads/20261206_JerbJump
  python3 ~/Downloads/check_heldout.py --csv jump_tail3d_GP6GP8.csv --masks jump_masks --calib calibration.json

Prints, per camera, how far (px) the projected 3D tail is from that camera's tail mask, and saves
heldout_<camera>.jpg: the camera's tail mask (white) with the projected 3D tail (red = base ... yellow = tip).
"""
import argparse
import json
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="jump_tail3d_GP6GP8.csv")
    ap.add_argument("--masks", default="jump_masks")
    ap.add_argument("--calib", default="calibration.json")
    a = ap.parse_args()

    cal = json.load(open(a.calib))["cameras"]
    meta = json.load(open(f"{a.masks}/frames.json"))
    rows = np.genfromtxt(a.csv, delimiter=",", names=True)
    moments = np.unique(rows["i"]).astype(int)
    per = np.array([np.sum(rows["i"] == i) for i in moments])
    print(f"{len(moments)} moments, {len(rows)} 3D tail points from {a.csv} "
          f"(points per moment: median {np.median(per):.0f}, max {per.max()})\n")
    print(f"{'camera':8s} {'moments':>8s} {'median miss':>12s} {'90% within':>11s}   (px from the 3D tail, projected, to that camera's tail mask)")

    for c in meta["cams"]:
        e = cal.get(c)
        if e is None or "R" not in e:
            print(f"{c:8s} not calibrated - skipped"); continue
        K, D = np.array(e["K"]), np.array(e["dist"])
        rv, _ = cv2.Rodrigues(np.array(e["R"])); t = np.array(e["t"], float)
        d_all, used, best = [], 0, None
        for i in moments:
            mp = f"{a.masks}/{c}/{i:05d}_tail.png"
            if not os.path.exists(mp):
                continue
            m = cv2.imread(mp, 0) > 127
            if m.sum() < 20:
                continue
            S = rows[rows["i"] == i]; S = S[np.argsort(S["point"])]
            X = np.stack([S["X_mm"], S["Y_mm"], S["Z_mm"]], 1)
            p, _ = cv2.projectPoints(X, rv, t, K, D); p = p.reshape(-1, 2)
            dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)   # px to the nearest mask pixel
            inside = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < m.shape[1] - 1) & (p[:, 1] < m.shape[0] - 1)
            if inside.sum() < len(p) // 2:
                continue
            q = p[inside].astype(int)
            d = dist[q[:, 1], q[:, 0]]
            d_all += list(d); used += 1
            key = (len(p), -np.median(d))      # picture: the moment with the most 3D points (then the closest)
            if best is None or key > best[0]:
                best = (key, i, m, p)
        if not d_all:
            print(f"{c:8s} {'0':>8s}   no moment with both a tail mask and the 3D tail in view"); continue
        d_all = np.array(d_all)
        print(f"{c:8s} {used:8d} {np.median(d_all):12.1f} {np.percentile(d_all, 90):11.1f}")
        _, i, m, p = best
        print(f"{'':8s} picture: moment {i} with {len(p)} 3D points")
        vis = cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) // 2
        for k, (x, y) in enumerate(p):
            col = (0, int(255 * k / max(1, len(p) - 1)), 255)
            cv2.circle(vis, (int(x), int(y)), max(4, m.shape[1] // 250), col, -1)
        ys, xs = np.nonzero(m)
        pad = 150
        x0, x1 = max(0, min(xs.min(), p[:, 0].min()) - pad), min(m.shape[1], max(xs.max(), p[:, 0].max()) + pad)
        y0, y1 = max(0, min(ys.min(), p[:, 1].min()) - pad), min(m.shape[0], max(ys.max(), p[:, 1].max()) + pad)
        cv2.imwrite(f"heldout_{c}.jpg", vis[int(y0):int(y1), int(x0):int(x1)])
    print("\nCameras used to build the 3D tail should be ~0-3 px (they define it). The others are the real test:")
    print("  under ~10 px: calibration + sync are right.  Tens of px: that camera's position or sync is off.")
    print("Saved heldout_<camera>.jpg (white = tail mask, dots = projected 3D tail, red base -> yellow tip).")


if __name__ == "__main__":
    main()
