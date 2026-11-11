"""
Step 1 on Jialeng's synthetic RGB-D jerboa: does my TRIANGULATION recover the true 3D tail?

For every frame:
  1. tail mask (stands in for SAM3) in camera_a and camera_b -> thin to a centreline,
     ordered base -> tip (base = the end touching the body)
  2. match the two views with epipolar lines (tail_3d.reconstruct, same code as on the real data)
  3. triangulate -> 3D tail points (world mm)
  4. grade against the true 3D tail centreline from the renderer
A second run uses the renderer's perfect 2D centrelines instead of masks, to separate
"finding the tail in 2D" errors from triangulation errors.

Usage:
  python synthetic/triangulate_synthetic.py --seq <path to takeoff_tail_tip_loop_real_stereo_bird> --out results/synthetic
"""
import argparse
import json
import os
import sys

import cv2
import networkx as nx
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "triangulation"))
from tail_3d import reconstruct  # noqa: E402


def load_cams(seq):
    return {c["name"]: {k: np.array(c[k], float) for k in ("K", "D", "R", "t")}
            for c in json.load(open(os.path.join(seq, "cameras.json")))}


def stereo_cal(ca, cb):
    """Projection matrices in WORLD coordinates + fundamental matrix a -> b (undistorted pixels)."""
    P0 = ca["K"] @ np.c_[ca["R"], ca["t"]]
    P1 = cb["K"] @ np.c_[cb["R"], cb["t"]]
    Rr = cb["R"] @ ca["R"].T
    tr = cb["t"] - Rr @ ca["t"]
    tx = np.array([[0, -tr[2], tr[1]], [tr[2], 0, -tr[0]], [-tr[1], tr[0], 0]])
    F = np.linalg.inv(cb["K"]).T @ tx @ Rr @ np.linalg.inv(ca["K"])
    return dict(P0=P0, P1=P1, F=F)


def undistort(px, cam):
    return cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), cam["K"], cam["D"], P=cam["K"])[:, 0]


def mask_centreline(tail_mask, body_mask):
    """Thin the tail mask to a 1-px skeleton; longest path starting at the end nearest the body."""
    m = cv2.morphologyEx(tail_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    sk = skeletonize(m)
    ys, xs = np.nonzero(sk)
    if len(xs) < 5:
        return None
    G = nx.Graph()
    pix = set(zip(xs, ys))
    for x, y in pix:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx or dy) and (x + dx, y + dy) in pix:
                    G.add_edge((x, y), (x + dx, y + dy), weight=float(np.hypot(dx, dy)))
    if G.number_of_nodes() == 0:
        return None
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    body = body_mask & ~tail_mask
    by, bx = np.nonzero(body)
    if len(bx) == 0:
        return None
    body_pts = np.c_[bx, by][:: max(1, len(bx) // 4000)]
    ends = [n for n in G if G.degree(n) == 1] or list(G.nodes)
    dist_to_body = lambda n: np.min(np.hypot(body_pts[:, 0] - n[0], body_pts[:, 1] - n[1]))
    base = min(ends, key=dist_to_body)
    d, paths = nx.single_source_dijkstra(G, base, weight="weight")
    tip = max(d, key=d.get)                       # farthest skeleton pixel along the tail
    poly = np.array(paths[tip], float)
    # light smoothing: skeleton paths are jagged pixel steps
    if len(poly) > 7:
        k = np.ones(5) / 5
        sm = np.c_[np.convolve(poly[:, 0], k, "same"), np.convolve(poly[:, 1], k, "same")]
        sm[:2], sm[-2:] = poly[:2], poly[-2:]
        poly = sm
    return poly


def dense(poly, step=0.5):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    u = np.arange(0, s[-1], step)
    return np.c_[[np.interp(u, s, poly[:, i]) for i in range(poly.shape[1])]].T, u


def grade(X, gt):
    """Distance of each triangulated point to the true centreline + how much of the tail is covered."""
    G, s = dense(gt)
    d = np.linalg.norm(X[:, None] - G[None], axis=2)
    j = d.argmin(1)
    L = lambda P: np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    return dict(n=len(X), med=float(np.median(d.min(1))), worst=float(d.min(1).max()),
                cover=float((s[j].max() - s[j].min()) / s[-1]), length=float(L(X)), true_length=float(L(gt)),
                along=s[j] / s[-1])


def triangulate_frame(seq, f, cams, cal, source, n=20):
    rows = {}
    for cam in ("camera_a", "camera_b"):
        if source == "mask":
            tm = np.array(Image.open(f"{seq}/views/{cam}/tail_mask/{f:06d}.png")) > 0
            am = np.array(Image.open(f"{seq}/views/{cam}/animal_mask/{f:06d}.png")) > 0
            poly = mask_centreline(tm, am)
            if poly is None:
                return None, None
        else:
            poly = np.load(f"{seq}/views/{cam}/keypoints2d/{f:06d}.npz")["tail_centerline"].astype(float)
        rows[cam] = undistort(poly, cams[cam])
    pa, pb = rows["camera_a"], rows["camera_b"]
    r = reconstruct(pa, pb, cal, n, force_ends=False)
    r2 = reconstruct(pa, pb[::-1], cal, n, force_ends=False)
    if len(r2) > len(r):
        r, pb = r2, pb[::-1]
    return r, (pa, pb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", default="results/synthetic")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cams = load_cams(a.seq)
    cal = stereo_cal(cams["camera_a"], cams["camera_b"])
    occ = {o["frame"]: o for o in json.load(open(os.path.join(a.seq, "occlusion_metrics.json")))}
    frames = sorted(int(x[:6]) for x in os.listdir(os.path.join(a.seq, "gt", "tail_centerlines")))

    results = {}
    for source in ("perfect2d", "mask"):
        res = []
        for f in frames:
            gt = np.load(f"{a.seq}/gt/tail_centerlines/{f:06d}.npy").astype(float)
            r, polys = triangulate_frame(a.seq, f, cams, cal, source, a.n)
            if r is None or len(r) < 3:
                res.append(dict(frame=f, n=0)); continue
            g = grade(r[:, 4:7], gt)
            g.update(frame=f, phase=occ[f]["phase"], occ_b=occ[f]["views"]["camera_b"]["body_occlusion_fraction"])
            g["X"] = r[:, 4:7]; g["polys"] = polys; g["gt"] = gt
            res.append(g)
            if source == "mask":
                np.savetxt(f"{a.out}/tri_{f:06d}.csv", np.c_[np.arange(len(r)), r[:, 4:7]], delimiter=",",
                           header="idx,X_mm,Y_mm,Z_mm", comments="", fmt="%.2f")
        results[source] = res

    for source, res in results.items():
        ok = [r for r in res if r["n"]]
        print(f"\n=== {source}: tail found and matched in {len(ok)}/{len(res)} frames")
        print(f"  {'frame':>5} {'phase':8} {'pts':>4} {'median err':>10} {'worst':>6} {'covers':>7} "
              f"{'length':>7} {'true':>6}")
        for r in res:
            if not r["n"]:
                print(f"  {r['frame']:5d}  -- failed --"); continue
            print(f"  {r['frame']:5d} {r['phase'][:8]:8} {r['n']:4d} {r['med']:8.1f}mm {r['worst']:5.1f} "
                  f"{r['cover'] * 100:6.0f}% {r['length']:6.0f}mm {r['true_length']:5.0f}")
        if ok:
            print(f"  ALL: median error {np.median([r['med'] for r in ok]):.1f} mm, worst {max(r['worst'] for r in ok):.1f} mm, "
                  f"covers {np.median([r['cover'] for r in ok]) * 100:.0f}% of the tail, "
                  f"length {np.median([r['length'] / r['true_length'] for r in ok]):.2f}x true")

    # figure: error per frame (both sources) + one example frame in 3D
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(20, 5))
    ax = fig.add_subplot(1, 4, 1)
    for source, mk in (("perfect2d", "o-"), ("mask", "s-")):
        fr = [r["frame"] for r in results[source] if r["n"]]
        ax.plot(fr, [r["med"] for r in results[source] if r["n"]], mk, label=f"{source}: median")
        ax.plot(fr, [r["worst"] for r in results[source] if r["n"]], mk.replace("-", ":"), alpha=0.5, label=f"{source}: worst")
    ax.set_xlabel("frame"); ax.set_ylabel("3D error vs true tail (mm)"); ax.set_title("Triangulation error per frame"); ax.legend(fontsize=8)
    ax = fig.add_subplot(1, 4, 2)
    for source, mk in (("perfect2d", "o-"), ("mask", "s-")):
        ok = [r for r in results[source] if r["n"]]
        ax.plot([r["frame"] for r in ok], [r["cover"] * 100 for r in ok], mk, label=source)
    ax.set_ylim(0, 105); ax.set_xlabel("frame"); ax.set_ylabel("% of the tail recovered"); ax.set_title("How much of the tail was matched"); ax.legend(fontsize=8)
    ok = [r for r in results["mask"] if r["n"]]
    typical = min(ok, key=lambda r: abs(r["med"] - np.median([q["med"] for q in ok])) + abs(r["cover"] - np.median([q["cover"] for q in ok])))
    worst = max(ok, key=lambda r: r["med"])
    for i, (ex, ttl) in enumerate(((typical, "Typical"), (worst, "Worst"))):
        ax = fig.add_subplot(1, 4, 3 + i, projection="3d")
        G = ex["gt"]; X = ex["X"]
        ax.plot(G[:, 0], G[:, 2], G[:, 1], "k-", lw=2, label="true tail")
        ax.plot(X[:, 0], X[:, 2], X[:, 1], "o-", c="tab:orange", ms=4, label="my triangulation (masks)")
        allp = np.r_[G, X]; m = allp.mean(0); rr = np.ptp(allp, axis=0).max() / 2 + 2
        ax.set_xlim(m[0] - rr, m[0] + rr); ax.set_ylim(m[2] - rr, m[2] + rr); ax.set_zlim(m[1] - rr, m[1] + rr)
        ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)"); ax.set_zlabel("y (mm)"); ax.legend(fontsize=7)
        ax.set_title(f"{ttl}: frame {ex['frame']}, median {ex['med']:.1f} mm, covers {ex['cover'] * 100:.0f}%")
    plt.tight_layout(); plt.savefig(f"{a.out}/triangulation_synthetic.png", dpi=110)
    json.dump({s: [{k: v for k, v in r.items() if k not in ("X", "polys", "gt", "along")} for r in res]
               for s, res in results.items()}, open(f"{a.out}/triangulation_synthetic.json", "w"), indent=1)
    print(f"\nSaved {a.out}/triangulation_synthetic.png, .json and per-frame tri_*.csv")


if __name__ == "__main__":
    main()
