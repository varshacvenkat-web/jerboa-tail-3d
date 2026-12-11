"""
3D tail over time from SAM3 masks in several calibrated GoPros.

For every moment of the clip:
  1. each camera: tail mask -> 1-pixel centreline, ordered base -> tip
     (base = the end touching the rest of the animal, from the whole-animal mask)
  2. the camera that sees the longest tail is the "guide": N points spaced along its centreline
  3. for each guide point, its epipolar line in every other camera crosses that camera's centreline:
     that crossing is the same physical point on the tail
  4. triangulate each point from every camera that has it (N-view least squares) -> X, Y, Z in mm
  5. drop a camera from a point if it disagrees by more than --max_err px

Usage (on your Mac, in Downloads, with calibration.json from the 3-camera run):
  python3 tail_3d_take.py --masks take7_masks
Writes take7_tail3d.csv  (one row per moment x tail point) and take7_tail3d.png (checks).

CSV columns: i, time_s, point (0 = base ... N-1 = tip), X_mm, Y_mm, Z_mm, n_cams, err_px
Coordinates are in the calibration's origin camera frame (Goropro2): x right, y down, z forward from that camera.
"""
import argparse
import json
import os

import cv2
import networkx as nx
import numpy as np
from skimage.morphology import skeletonize

N_POINTS = 20


def load_cal(path, cams):
    cal = json.load(open(path))
    out = {}
    for c in cams:
        e = cal["cameras"].get(c)
        if e is None or "R" not in e:
            print(f"  {c}: not in {path} (or not placed) - skipped")
            continue
        K = np.array(e["K"]); R = np.array(e["R"]); t = np.array(e["t"]).reshape(3, 1)
        out[c] = dict(K=K, D=np.array(e["dist"]), R=R, t=t, P=K @ np.hstack([R, t]))
    return out


def fundamental(a, b):
    """F with x_b^T F x_a = 0 for undistorted pixels."""
    R = b["R"] @ a["R"].T
    t = (b["t"] - R @ a["t"]).ravel()
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return np.linalg.inv(b["K"]).T @ tx @ R @ np.linalg.inv(a["K"])


def centreline(tail, animal):
    """Ordered (x, y) pixels base -> tip, or None."""
    m = cv2.morphologyEx(tail.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2:
        return None
    m = lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))       # biggest piece only
    sk = skeletonize(m)
    ys, xs = np.nonzero(sk)
    if len(xs) < 10:
        return None
    G = nx.Graph()
    pix = set(zip(xs.tolist(), ys.tolist()))
    for x, y in pix:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx or dy) and (x + dx, y + dy) in pix:
                    G.add_edge((x, y), (x + dx, y + dy), weight=float(np.hypot(dx, dy)))
    G = G.subgraph(max(nx.connected_components(G), key=len))
    ends = [p for p in G if G.degree(p) == 1] or list(G)
    # longest path between two ends = the tail's spine
    d0 = nx.single_source_dijkstra_path_length(G, ends[0])
    a = max(ends, key=lambda p: d0.get(p, -1))
    da, paths = nx.single_source_dijkstra(G, a)
    b = max(ends, key=lambda p: da.get(p, -1))
    path = np.array(paths[b], float)
    if animal is not None:                                   # base = end closest to the body
        body = animal & ~cv2.dilate(tail.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        if body.any():
            # use only the thick torso, not the thin legs/feet: a hanging tail's tip can touch the feet
            dt = cv2.distanceTransform(body.astype(np.uint8), cv2.DIST_L2, 5)
            core = dt > 0.5 * dt.max()
            dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
            if dist[int(path[-1, 1]), int(path[-1, 0])] < dist[int(path[0, 1]), int(path[0, 0])]:
                path = path[::-1]
    return path


def resample(poly, n):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, poly[:, 0]), np.interp(u, s, poly[:, 1])], s / max(s[-1], 1e-9)


def crossing(line, poly, frac, want, min_angle=0.0):
    """Point where the line a x + b y + c = 0 crosses the polyline, nearest to fraction `want` along it.
    Crossings where the tail runs almost along the line (angle < min_angle degrees) are skipped: there a tiny
    error slides the match far along the tail, which puts the 3D point at the wrong depth."""
    v = poly @ line[:2] + line[2]
    ldir = np.array([line[1], -line[0]])
    best = None
    for k in np.nonzero(np.sign(v[:-1]) * np.sign(v[1:]) <= 0)[0]:
        lo, hi = max(0, k - 3), min(len(poly) - 1, k + 4)          # local tail direction over a few pixels
        sdir = poly[hi] - poly[lo]
        if np.linalg.norm(sdir) > 0:
            ang = np.degrees(np.arccos(min(1.0, abs(sdir @ ldir) / (np.linalg.norm(sdir) * np.linalg.norm(ldir)))))
            if ang < min_angle:
                continue
        w = v[k] / (v[k] - v[k + 1]) if v[k] != v[k + 1] else 0.0
        p = poly[k] + w * (poly[k + 1] - poly[k]); f = frac[k] + w * (frac[k + 1] - frac[k])
        if best is None or abs(f - want) < abs(best[1] - want):
            best = (p, f)
    return best


def triangulate(obs, cams):
    A = []
    for c, p in obs.items():
        P = cams[c]["P"]
        A += [p[0] * P[2] - P[0], p[1] * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    X = X[:3] / X[3]
    err = {c: float(np.linalg.norm((cams[c]["P"] @ np.r_[X, 1])[:2] / (cams[c]["P"] @ np.r_[X, 1])[2] - p))
           for c, p in obs.items()}
    return X, err


def frame_3d(lines2d, cams, F, n, max_err, min_angle=0.0):
    """lines2d: {cam: undistorted centreline} -> list of (point, X, n_cams, err) ."""
    if len(lines2d) < 2:
        return []
    lens = {c: np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for c, p in lines2d.items()}
    guide = max(lens, key=lens.get)
    gpts, _ = resample(lines2d[guide], n)
    fr = {c: (p, resample(p, 2)[1]) for c, p in lines2d.items()}      # (polyline, fraction along it)
    rows = []
    for k, x in enumerate(gpts):
        obs = {guide: x}
        for c in lines2d:
            if c == guide:
                continue
            l = F[(guide, c)] @ np.r_[x, 1]
            hit = crossing(l / np.linalg.norm(l[:2]), fr[c][0], fr[c][1], k / (n - 1), min_angle)
            if hit is not None:            # a mask can show only part of the tail, so fractions needn't agree
                obs[c] = hit[0]
        if len(obs) < 2:
            continue
        X, err = triangulate(obs, cams)
        while len(obs) > 2 and max(err.values()) > max_err:        # drop the camera that disagrees most
            obs.pop(max(err, key=err.get)); X, err = triangulate(obs, cams)
        if max(err.values()) <= max_err:
            rows.append((k, X, len(obs), max(err.values())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="take7_masks")
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--points", type=int, default=N_POINTS)
    ap.add_argument("--max_err", type=float, default=6.0, help="px; worse camera-points are dropped")
    ap.add_argument("--min_angle", type=float, default=0.0,
                    help="deg; skip matches where the tail runs nearly along the other camera's epipolar line")
    ap.add_argument("--exclude", nargs="*", default=[], help="cameras whose masks are wrong, e.g. --exclude GoPro1")
    ap.add_argument("--shifts", default=None, help="clip_shifts.json from refine_clip_sync.py (per-camera frame corrections)")
    a = ap.parse_args()
    meta = json.load(open(f"{a.masks}/frames.json"))
    cams = load_cal(a.calib, [c for c in meta["cams"] if c not in a.exclude])
    F = {(p, q): fundamental(cams[p], cams[q]) for p in cams for q in cams if p != q}
    print(f"Cameras used: {sorted(cams)}")

    rows, seen = [], {c: 0 for c in cams}
    shifts = json.load(open(a.shifts))["shifts"] if a.shifts else {}
    if shifts:
        print("Frame corrections used:", shifts)
    for fm in meta["frames"]:
        i0 = fm["i"]; i = i0; lines2d = {}
        for c in cams:
            i = i0 + int(shifts.get(c, 0))
            tp = f"{a.masks}/{c}/{i:05d}_tail.png"
            if not os.path.exists(tp):
                continue
            tail = cv2.imread(tp, 0) > 127
            ap_ = f"{a.masks}/{c}/{i:05d}_animal.png"
            animal = cv2.imread(ap_, 0) > 127 if os.path.exists(ap_) else None
            poly = centreline(tail, animal)
            if poly is None:
                continue
            und = cv2.undistortPoints(poly.reshape(-1, 1, 2), cams[c]["K"], cams[c]["D"], P=cams[c]["K"])[:, 0]
            lines2d[c] = und; seen[c] += 1
        for k, X, nc, e in frame_3d(lines2d, cams, F, a.points, a.max_err, a.min_angle):
            rows.append((i0, fm["time_s"], k, *X, nc, e))
    print("Moments where each camera's tail was usable:", seen, f"of {len(meta['frames'])}")
    if not rows:
        raise SystemExit("No 3D tail points - check the overlay images in the masks folder.")

    R = np.array(rows, float)
    name = a.masks.replace("_masks", "_tail3d")
    with open(f"{name}.csv", "w") as f:
        f.write("i,time_s,point,X_mm,Y_mm,Z_mm,n_cams,err_px\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.4f},{r[2]},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]},{r[7]:.2f}\n")

    # checks: tail length per moment (should stay about constant) and a few 3D tails
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 4.5))
    ax1 = fig.add_subplot(1, 2, 1); ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    lens, ts = [], []
    for i in np.unique(R[:, 0]):
        S = R[R[:, 0] == i]; S = S[np.argsort(S[:, 2])]
        if len(S) >= 0.7 * a.points:
            lens.append(np.linalg.norm(np.diff(S[:, 3:6], axis=0), axis=1).sum()); ts.append(S[0, 1])
    ax1.plot(ts, lens, ".-"); ax1.set_xlabel("time (s)"); ax1.set_ylabel("tail length (mm)")
    ax1.set_title("Tail length per moment (should be ~constant)")
    for i in np.unique(R[:, 0])[::max(1, len(np.unique(R[:, 0])) // 8)]:
        S = R[R[:, 0] == i]; S = S[np.argsort(S[:, 2])]
        ax2.plot(S[:, 3], S[:, 5], -S[:, 4], ".-", ms=3)
        ax2.scatter(S[0, 3], S[0, 5], -S[0, 4], c="k", s=12)
    ax2.set_xlabel("X mm"); ax2.set_ylabel("Z mm"); ax2.set_zlabel("-Y mm"); ax2.set_title("3D tail at a few moments (dot = base)")
    fig.tight_layout(); fig.savefig(f"{name}.png", dpi=130)
    if lens:
        print(f"Tail length: median {np.median(lens):.1f} mm, spread (10-90%) {np.percentile(lens, 10):.1f}-{np.percentile(lens, 90):.1f} mm")
    print(f"Median cameras per point {np.median(R[:, 6]):.0f}, median error {np.median(R[:, 7]):.2f} px")
    print(f"Saved {name}.csv and {name}.png")


if __name__ == "__main__":
    main()
