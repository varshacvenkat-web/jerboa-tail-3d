"""
Re-fit where the cameras are, using the board views AND the clicked fixed landmarks together.

Board views give real millimetres but suffer from timing (the board moves); landmarks can't move, so they
tie the cameras together exactly. Lenses (K, distortion) are kept from calibration.json.

Unknowns:  each camera's position (origin camera fixed), each board view's position, each landmark's 3D point.
Fit:       every board corner and every clicked landmark should land where it was seen (robust to outliers).
Then:      checks - landmark agreement per camera, epipolar misses per camera pair, 40 mm / 15 mm checks.
Writes calibration_refined.json.

Usage:  python3 refine_extrinsics.py --takes 5 6 8
        python3 tail_3d_take.py --masks take7_masks --calib calibration_refined.json
"""
import argparse
import itertools
import json
import pickle

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import calibrate as C


def load_cams(path):
    cal = json.load(open(path))
    cams = {}
    for c, e in cal["cameras"].items():
        if "R" not in e:
            continue
        T = np.eye(4); T[:3, :3] = np.array(e["R"]); T[:3, 3] = np.array(e["t"])
        cams[c] = dict(K=np.array(e["K"]), D=np.array(e["dist"]), T=T)
    return cal, cams


def triangulate(obs, cams):
    A = []
    for c, p in obs.items():
        n = cv2.undistortPoints(np.array(p, float).reshape(1, 1, 2), cams[c]["K"], cams[c]["D"]).ravel()
        P = cams[c]["T"][:3]
        A += [n[0] * P[2] - P[0], n[1] * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def proj(X, T, cam):
    r, t = C.from_T(T)
    p, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 3), r, t, cam["K"], cam["D"])
    return p.reshape(-1, 2)


def epipolar_report(cams, views, lm):
    print("  epipolar misses (median px): board corners | landmarks")
    for a, b in itertools.combinations(sorted(cams), 2):
        Ta, Tb = cams[a]["T"], cams[b]["T"]
        R = Tb[:3, :3] @ Ta[:3, :3].T; t = Tb[:3, 3] - R @ Ta[:3, 3]
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        F = np.linalg.inv(cams[b]["K"]).T @ tx @ R @ np.linalg.inv(cams[a]["K"])

        def miss(pa, pb):
            ua = cv2.undistortPoints(np.float64(pa).reshape(-1, 1, 2), cams[a]["K"], cams[a]["D"], P=cams[a]["K"])[:, 0]
            ub = cv2.undistortPoints(np.float64(pb).reshape(-1, 1, 2), cams[b]["K"], cams[b]["D"], P=cams[b]["K"])[:, 0]
            return [abs(np.r_[y, 1] @ F @ np.r_[x, 1]) / np.linalg.norm((F @ np.r_[x, 1])[:2]) for x, y in zip(ua, ub)]
        db = []
        for v in views:
            if a in v["obs"] and b in v["obs"]:
                ia, pa = v["obs"][a]; ib, pb = v["obs"][b]
                com = sorted(set(ia.tolist()) & set(ib.tolist()))
                if com:
                    db.append(np.median(miss([pa[list(ia).index(k)] for k in com], [pb[list(ib).index(k)] for k in com])))
        com = [k for k in lm.get(a, {}) if k in lm.get(b, {})]
        dl = miss([lm[a][k] for k in com], [lm[b][k] for k in com]) if com else []
        fb = f"{np.median(db):6.1f} ({len(db)} moments)" if db else "     -"
        fl = f"{np.median(dl):6.1f} ({len(dl)} points)" if dl else "     -"
        print(f"    {a:8s}-{b:8s}: {fb} | {fl}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--landmarks", default="landmarks.json")
    ap.add_argument("--takes", type=int, nargs="+", default=[5, 6, 8])
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--lm_weight", type=float, default=3.0, help="how much more a landmark click counts than a board corner")
    ap.add_argument("--out", default="calibration_refined.json")
    a = ap.parse_args()

    cal, cams = load_cams(a.calib)
    origin = cal["reference"]
    lm = {c: {k: v for k, v in pts.items()} for c, pts in json.load(open(a.landmarks))["points"].items() if c in cams}
    views = []
    for t in a.takes:
        v, _ = pickle.load(open(f"boardviews_take{t}_{a.samples}_seq.pkl", "rb"))
        views += v
    for v in views:
        v["obs"] = {c: o for c, o in v["obs"].items() if c in cams}
    views = [v for v in views if v["obs"]]
    print("Before:")
    epipolar_report(cams, views, lm)

    free = [c for c in sorted(cams) if c != origin]
    ids = sorted({k for c in lm for k in lm[c]}, key=int)
    ids = [k for k in ids if sum(k in lm[c] for c in lm) >= 2]

    # Stage 1 - landmarks only. Keep the origin and the camera that already agrees best with it fixed
    # (that also keeps the board's millimetre scale); move the others so the landmarks line up.
    def lm_miss(c):
        com = [k for k in lm.get(c, {}) if k in lm.get(origin, {})]
        if len(com) < 4:
            return 1e9
        X = [triangulate({origin: lm[origin][k], c: lm[c][k]}, cams) for k in com]
        return float(np.median([np.linalg.norm(proj(Xi, cams[c]["T"], cams[c])[0] - lm[c][k]) +
                                np.linalg.norm(proj(Xi, cams[origin]["T"], cams[origin])[0] - lm[origin][k])
                                for Xi, k in zip(X, com)]))
    anchor = min(free, key=lm_miss)
    loose = [c for c in free if c != anchor]
    print(f"\nStage 1: landmarks only, {origin} and {anchor} held fixed, moving {loose}")
    for it in range(3):
        X1 = {k: triangulate({c: lm[c][k] for c in (origin, anchor) if k in lm.get(c, {})}, cams)
              for k in ids if sum(k in lm.get(c, {}) for c in (origin, anchor)) == 2}
        for c in loose:
            com = [k for k in X1 if k in lm.get(c, {})]
            if len(com) >= 4:
                ok, r, t = cv2.solvePnP(np.array([X1[k] for k in com]), np.array([lm[c][k] for k in com]),
                                        cams[c]["K"], cams[c]["D"], *C.from_T(cams[c]["T"]), useExtrinsicGuess=True)
                if ok:
                    cams[c]["T"] = C.to_T(r, t)
    X0 = {k: triangulate({c: lm[c][k] for c in lm if k in lm[c]}, cams) for k in ids}
    print("After stage 1:")
    epipolar_report(cams, views, lm)
    # board pose per view (in the origin frame), from its best camera
    bp0 = []
    for v in views:
        c = max(v["obs"], key=lambda c: len(v["obs"][c][0]))
        ids_c, px = v["obs"][c]
        ok, r, t = cv2.solvePnP(C.obj_points(v["board"], ids_c), px, cams[c]["K"], cams[c]["D"])
        bp0.append(np.r_[C.from_T(np.linalg.inv(cams[c]["T"]) @ C.to_T(r, t))])
    nf, nv, nl = len(free), len(views), len(ids)
    x0 = np.r_[np.ravel([np.r_[C.from_T(cams[c]["T"])] for c in free]), np.ravel(bp0), np.ravel([X0[k] for k in ids])]

    rows = []
    for j, v in enumerate(views):
        for c in v["obs"]:
            rows.append(("b", j, c, len(v["obs"][c][0])))
    for li, k in enumerate(ids):
        for c in lm:
            if k in lm[c]:
                rows.append(("l", li, c, 1))

    def unpack(x):
        T = {origin: cams[origin]["T"]}
        for i, c in enumerate(free):
            T[c] = C.to_T(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6])
        B = x[6 * nf:6 * nf + 6 * nv].reshape(nv, 6)
        L = x[6 * nf + 6 * nv:].reshape(nl, 3)
        return T, B, L

    def resid(x):
        T, B, L = unpack(x)
        out = []
        for kind, j, c, n in rows:
            if kind == "b":
                ids_c, px = views[j]["obs"][c]
                out.append((proj(C.obj_points(views[j]["board"], ids_c), T[c] @ C.to_T(B[j, :3], B[j, 3:]), cams[c]) - px).ravel())
            else:
                out.append(a.lm_weight * (proj(L[j], T[c], cams[c]) - np.array(lm[c][ids[j]])).ravel())
        return np.concatenate(out)

    A = lil_matrix((sum(2 * n for *_, n in rows), len(x0)), dtype=int)
    r0 = 0
    for kind, j, c, n in rows:
        sl = slice(r0, r0 + 2 * n)
        if c != origin:
            i = free.index(c); A[sl, 6 * i:6 * i + 6] = 1
        if kind == "b":
            A[sl, 6 * nf + 6 * j:6 * nf + 6 * j + 6] = 1
        else:
            A[sl, 6 * nf + 6 * nv + 3 * j:6 * nf + 6 * nv + 3 * j + 3] = 1
        r0 += 2 * n
    print(f"\nFitting {nf} camera positions with {nv} board views and {nl} landmarks...")
    sol = least_squares(resid, x0, jac_sparsity=A, loss="huber", f_scale=3.0, x_scale="jac", max_nfev=300)
    c0, c1 = 0.5 * np.sum(resid(x0) ** 2), 0.5 * np.sum(resid(sol.x) ** 2)
    print(f"  fit: {sol.nfev} steps, error {c0:.3g} -> {c1:.3g} ({sol.message})")
    T, B, L = unpack(sol.x)
    for c in free:
        cams[c]["T"] = T[c]

    # Which clicks disagree? Triangulate each landmark from the two trusted cameras and show the miss in every camera.
    print("\n  per-landmark check (px miss in each camera; big numbers = probably a mismatched click):")
    print("    id  " + "".join(f"{c:>10s}" for c in sorted(lm)))
    for k in ids:
        seen = [c for c in lm if k in lm[c]]
        Xk = triangulate({c: lm[c][k] for c in seen}, cams)
        row = ""
        for c in sorted(lm):
            row += f"{np.linalg.norm(proj(Xk, cams[c]['T'], cams[c])[0] - lm[c][k]):10.1f}" if k in lm[c] else f"{'-':>10s}"
        print(f"    {k:>3s} " + row)
    few = [c for c in free if sum(k in lm.get(c, {}) for k in ids) < 6]
    if few:
        print(f"\n  WARNING: {few} have fewer than 6 landmarks - not enough to pin them down. Click more points they can see.")

    print("\nAfter:")
    epipolar_report(cams, views, lm)
    print("  landmark error per camera (px):")
    for c in sorted(lm):
        e = [np.linalg.norm(proj(L[i], T[c], cams[c])[0] - lm[c][k]) for i, k in enumerate(ids) if k in lm[c]]
        if e:
            print(f"    {c:8s}: median {np.median(e):.1f}, worst {max(e):.1f}  ({len(e)} points)")
    Tc = {c: cams[c]["T"] for c in cams}
    intr = {c: dict(K=cams[c]["K"], D=cams[c]["D"]) for c in cams}
    for kind in ("big", "small"):
        d = C.triangulate_check(views, intr, Tc, kind)
        if len(d):
            print(f"  {kind}-board squares triangulated: {np.median(d):.2f} mm (true {C.BOARDS[kind]['square']:g}), {len(d)} pairs")

    for c in cams:
        e = cal["cameras"][c]
        e["R"] = cams[c]["T"][:3, :3].tolist(); e["t"] = cams[c]["T"][:3, 3].tolist()
        e["position_in_ref_mm"] = (-cams[c]["T"][:3, :3].T @ cams[c]["T"][:3, 3]).round(1).tolist()
    cal["note"] += " | positions refined with clicked landmarks (refine_extrinsics.py)"
    json.dump(cal, open(a.out, "w"), indent=2)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
