"""
3D tail by fitting one curve to ALL cameras at once (instead of matching points pair by pair).

Why: tail_3d_take.py matches each tail point between two cameras along an epipolar line. When the tail runs
almost along that line (GP6 and GP8 sit side by side and the tail lies flat), the match slides along the tail
and the depth comes out wrong, and most moments end up with only a few points.
Here the tail is a chain of 20 points in 3D, moved until its picture lands on the SAM3 tail mask in every
camera that sees it:
  - every projected point should sit on the mask            (distance-to-mask, from a distance transform)
  - the projected curve should cover the whole mask          (mask centreline -> nearest curve segment)
  - the base should sit at the mask's base (next to the body) in each camera
  - the curve is smooth and evenly spaced (it's a tail, not a zigzag)
Each moment starts from the previous moment's tail, so the fit follows the motion.

  cd ~/Downloads/20261206_JerbJump
  python3 ~/Downloads/tail_fit_3d.py --masks jump_masks --calib calibration.json
  python3 ~/Downloads/tail_fit_3d.py --masks jump_masks --calib calibration.json --exclude GP8 --out tail_fit_noGP8
  python3 ~/Downloads/check_heldout.py --csv tail_fit_noGP8.csv --masks jump_masks --calib calibration.json

Writes <out>.csv (same columns as tail_3d_take.py: i,time_s,point,X_mm,Y_mm,Z_mm,n_cams,err_px - err_px is
the median distance of that moment's projected tail from the masks) and <out>.png (checks).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # tail_3d_take.py sits next to this file
from tail_3d_take import centreline, resample

N = 20


def load_cams(path, names):
    cal = json.load(open(path))["cameras"]
    out = {}
    for c in names:
        e = cal.get(c)
        if e is None or "R" not in e:
            print(f"  {c}: not calibrated - skipped"); continue
        R = np.array(e["R"]); t = np.array(e["t"], float)
        out[c] = dict(K=np.array(e["K"]), D=np.array(e["dist"]), rv=cv2.Rodrigues(R)[0], R=R, t=t)
    return out


def project(X, cam):
    p, _ = cv2.projectPoints(X.reshape(-1, 3), cam["rv"], cam["t"], cam["K"], cam["D"])
    return p.reshape(-1, 2)


def bilinear(img, p):
    h, w = img.shape
    x = np.clip(p[:, 0], 0, w - 1.001); y = np.clip(p[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int); dx, dy = x - x0, y - y0
    v = (img[y0, x0] * (1 - dx) * (1 - dy) + img[y0, x0 + 1] * dx * (1 - dy)
         + img[y0 + 1, x0] * (1 - dx) * dy + img[y0 + 1, x0 + 1] * dx * dy)
    outside = (p[:, 0] < 0) | (p[:, 1] < 0) | (p[:, 0] > w - 1) | (p[:, 1] > h - 1)
    return np.where(outside, 200.0, v)


def point_to_polyline(S, P):
    """distance from each point in S to the polyline P (both Nx2)."""
    A, B = P[:-1], P[1:]; AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-9)
    t = np.clip(((S[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
    Q = A[None] + t[..., None] * AB[None]
    return np.sqrt(((S[:, None, :] - Q) ** 2).sum(2)).min(1)


def views_for(i, masks, cams):
    v = {}
    for c in cams:
        tp = f"{masks}/{c}/{i:05d}_tail.png"
        if not os.path.exists(tp):
            continue
        tail = cv2.imread(tp, 0) > 127
        if tail.sum() < 30:
            continue
        ap_ = f"{masks}/{c}/{i:05d}_animal.png"
        animal = cv2.imread(ap_, 0) > 127 if os.path.exists(ap_) else None
        line = centreline(tail, animal)
        if line is None:
            continue
        dt = cv2.distanceTransform((~tail).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        v[c] = dict(dt=dt, skel=resample(line, 30)[0], base=line[0], has_body=animal is not None and animal.any())
    return v


def triangulate2(pa, pb, ca, cb):
    def P(c):
        return c["K"] @ np.hstack([c["R"], c["t"].reshape(3, 1)])
    ua = cv2.undistortPoints(pa.reshape(-1, 1, 2), ca["K"], ca["D"], P=ca["K"]).reshape(-1, 2)
    ub = cv2.undistortPoints(pb.reshape(-1, 1, 2), cb["K"], cb["D"], P=cb["K"]).reshape(-1, 2)
    X = cv2.triangulatePoints(P(ca), P(cb), ua.T, ub.T)
    return (X[:3] / X[3]).T


def init_curve(v, cams):
    """straight-ish first guess from the pair of cameras whose viewing directions differ most."""
    cs = list(v)
    best = None
    for a in range(len(cs)):
        for b in range(a + 1, len(cs)):
            za = cams[cs[a]]["R"][2]; zb = cams[cs[b]]["R"][2]
            ang = np.degrees(np.arccos(np.clip(za @ zb, -1, 1)))
            if best is None or ang > best[0]:
                best = (ang, cs[a], cs[b])
    _, a, b = best
    # match base to base and the point 80% along, which both views usually show
    pa = np.array([v[a]["skel"][0], v[a]["skel"][int(0.8 * 29)]]); pb = np.array([v[b]["skel"][0], v[b]["skel"][int(0.8 * 29)]])
    X = triangulate2(pa, pb, cams[a], cams[b])
    return np.linspace(X[0], X[1], N)


def fit(X0, v, cams, w_cover=1.0, w_base=0.5, w_smooth=2.0, w_space=1.0):
    seg0 = np.linalg.norm(np.diff(X0, axis=0), axis=1).mean()

    def res(x):
        X = x.reshape(N, 3); r = []
        for c, d in v.items():
            p = project(X, cams[c])
            r.append(bilinear(d["dt"], p))                               # on the mask
            r.append(w_cover * point_to_polyline(d["skel"], p))           # covers the mask
            if d["has_body"]:
                r.append(w_base * (p[0] - d["base"]))                     # base at the body end
        sec = X[2:] - 2 * X[1:-1] + X[:-2]
        r.append(w_smooth * sec.ravel())                                  # smooth (mm)
        seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
        r.append(w_space * (seg - seg.mean()))                            # evenly spaced (mm)
        return np.concatenate([np.ravel(a) for a in r])

    sol = least_squares(res, X0.ravel(), loss="soft_l1", f_scale=3.0, max_nfev=200, x_scale=max(seg0, 1.0))
    X = sol.x.reshape(N, 3)
    err = float(np.median(np.concatenate([bilinear(d["dt"], project(X, cams[c])) for c, d in v.items()])))
    return X, err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", default="jump_masks")
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", default=None, help="output name (default: <masks without _masks>_tailfit)")
    ap.add_argument("--max_err", type=float, default=8.0, help="px; moments whose fit lands further off are flagged")
    a = ap.parse_args()
    out = a.out or a.masks.replace("_masks", "_tailfit")
    meta = json.load(open(f"{a.masks}/frames.json"))
    cams = load_cams(a.calib, [c for c in meta["cams"] if c not in a.exclude])
    print("Cameras used:", sorted(cams))

    rows, prev, used = [], None, {c: 0 for c in cams}
    for fm in meta["frames"]:
        i = fm["i"]
        v = views_for(i, a.masks, cams)
        if len(v) < 2:
            continue
        X0 = prev if prev is not None else init_curve(v, cams)
        X, err = fit(X0, v, cams)
        if prev is not None and err > a.max_err:          # lost track: restart from scratch and keep the better
            X2, e2 = fit(init_curve(v, cams), v, cams)
            if e2 < err:
                X, err = X2, e2
        for c in v:
            used[c] += 1
        for k, x in enumerate(X):
            rows.append((i, fm["time_s"], k, *x, len(v), err))
        if err <= a.max_err:
            prev = X
        print(f"\r  moment {i}: {len(v)} cameras, fit {err:.1f} px   ", end="", flush=True)
    print()
    if not rows:
        raise SystemExit("No moment had the tail in 2+ calibrated cameras.")
    R = np.array(rows, float)
    with open(f"{out}.csv", "w") as f:
        f.write("i,time_s,point,X_mm,Y_mm,Z_mm,n_cams,err_px\n")
        for r in rows:
            f.write(f"{int(r[0])},{r[1]:.4f},{int(r[2])},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{int(r[6])},{r[7]:.2f}\n")

    ids = np.unique(R[:, 0]); good = []
    lens, ts, errs = [], [], []
    for i in ids:
        S = R[R[:, 0] == i]
        lens.append(np.linalg.norm(np.diff(S[:, 3:6], axis=0), axis=1).sum()); ts.append(S[0, 1]); errs.append(S[0, 7])
        if S[0, 7] <= a.max_err:
            good.append(i)
    lens, errs = np.array(lens), np.array(errs)
    ok = errs <= a.max_err
    print("Moments with the tail in 2+ cameras, per camera:", used)
    print(f"Fitted {len(ids)} moments; {ok.sum()} land within {a.max_err:g} px of the masks (median fit {np.median(errs):.1f} px)")
    if ok.any():
        print(f"Tail length (good moments): median {np.median(lens[ok]):.1f} mm, spread (10-90%) "
              f"{np.percentile(lens[ok], 10):.1f}-{np.percentile(lens[ok], 90):.1f} mm")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 4.5))
    ax1 = fig.add_subplot(1, 3, 1); ax2 = fig.add_subplot(1, 3, 2); ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax1.plot(np.array(ts)[ok], lens[ok], ".-", label="fit OK"); ax1.plot(np.array(ts)[~ok], lens[~ok], "x", c="r", label="fit poor")
    ax1.set_xlabel("time (s)"); ax1.set_ylabel("tail length (mm)"); ax1.set_title("Tail length per moment"); ax1.legend()
    ax2.plot(ts, errs, ".-"); ax2.axhline(a.max_err, c="r", ls="--"); ax2.set_xlabel("time (s)"); ax2.set_ylabel("px")
    ax2.set_title("How far the 3D tail lands from the masks")
    for i in good[::max(1, len(good) // 10)]:
        S = R[R[:, 0] == i]
        ax3.plot(S[:, 3], S[:, 5], -S[:, 4], ".-", ms=3); ax3.scatter(S[0, 3], S[0, 5], -S[0, 4], c="k", s=12)
    ax3.set_xlabel("X mm"); ax3.set_ylabel("Z mm"); ax3.set_zlabel("-Y mm"); ax3.set_title("3D tail (dot = base)")
    fig.tight_layout(); fig.savefig(f"{out}.png", dpi=120); plt.close(fig)
    print(f"Saved {out}.csv and {out}.png")


if __name__ == "__main__":
    main()
