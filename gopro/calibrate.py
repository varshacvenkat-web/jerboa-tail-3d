"""
Calibrate the GoPros: each camera's lens (K, distortion) and where each camera sits (R, t), in mm.

Uses two ChArUco boards:
  big   (take 6): calib.io 14x9, DICT_5X5_100, 40 mm squares, 30 mm markers   -> gives real millimetres
  small (takes 5, 8): EMBiR gold PCB 14x10, DICT_4X4_100 (inverted), 15 mm squares, 10.5 mm markers
  (both sizes from the boards' printed labels). With --solve_small_size the small board's square size is
  instead solved from the videos, as a check (it came out 15.04 mm before the label was read).
(Assumes the cameras did not move between takes 5, 6 and 8.)

Steps:
  1. Pick moments across each take; using the audio sync, grab the SAME moment from every camera.
  2. Find the board's corners in each camera.
  3. Lens of each camera (intrinsics K, dist) from all its board views.
  4. Board pose in each camera (solvePnP) -> first guess of where each camera is, relative to the reference.
  5. Bundle adjustment: fine-tune all camera positions, board positions and the small board's square size
     together so every corner lands where it was seen.
  6. Check: triangulate big-board corners from several cameras; neighbouring corners should be 40 mm apart.

Needs sync_take5.json, sync_take6.json, sync_take8.json (from sync_audio.py, same --ref) in this folder.

Usage:
  python3 calibrate.py                          # takes 5 6 8, reference G4, 60 moments per take
  python3 calibrate.py --samples 100            # more moments = better but slower
Writes calibration.json and calib_report.txt.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from detect_board import TAKES, find_video

BOARDS = {
    "big":   dict(dict="DICT_5X5_100", size=(14, 9), square=40.0, marker=30.0, small=False),
    "small": dict(dict="DICT_4X4_100", size=(14, 10), square=15.0, marker=10.5, small=True),
}
TAKE_BOARD = {5: "small", 6: "big", 8: "small"}
MIN_CORNERS = 8


# ---------------------------------------------------------------- board detection
def make_detector(name):
    b = BOARDS[name]
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dict"]))
    board = cv2.aruco.CharucoBoard(b["size"], b["square"], b["marker"], d)
    p = cv2.aruco.DetectorParameters()
    if b["small"]:
        p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 63, 4
        p.minMarkerPerimeterRate = 0.003
        p.detectInvertedMarker = True
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return board, cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), p)


def find_corners(gray, name, det):
    """-> (corner ids, pixel positions Nx2) at full resolution, or None.
    Small board: tries two clean-ups and keeps the better one -
      a) contrast boost + 2x upscale (works on clear views, the 20261119 data)
      b) light blur + contrast boost: removes the fine mesh of the box wall that the cameras look through
         (20261206 JerbJump data), which otherwise breaks up the little markers."""
    if not BOARDS[name]["small"]:
        cc, ci, _, _ = det.detectBoard(gray)
        return None if ci is None or len(ci) < MIN_CORNERS else (ci.ravel().astype(int), cc.reshape(-1, 2))
    best = None
    clahe = cv2.createCLAHE(2.0, (8, 8))
    sigma = 1.7 * max(gray.shape) / 2576            # tuned on a 1448x2576 frame of GP6, take 24
    for g, up in ((cv2.resize(cv2.createCLAHE(3.0, (8, 8)).apply(gray), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 2),
                  (clahe.apply(cv2.GaussianBlur(gray, (0, 0), sigma)), 1)):
        cc, ci, _, _ = det.detectBoard(g)
        if ci is not None and len(ci) >= MIN_CORNERS and (best is None or len(ci) > len(best[0])):
            best = (ci.ravel().astype(int), cc.reshape(-1, 2) / up)
    return best


def read_frames(path, wanted):
    """Yield (frame_index, image) for the wanted frame numbers by reading the video straight through.
    OpenCV's jump-to-frame (CAP_PROP_POS_FRAMES) is not frame-accurate on GoPro H.264/H.265 files - it can
    land several frames off, which made 'the same moment' differ between cameras. Reading in order is exact."""
    wanted = sorted(set(int(w) for w in wanted if w >= 0))
    cap = cv2.VideoCapture(path)
    i, k = 0, 0
    while k < len(wanted):
        if not cap.grab():
            break
        if i == wanted[k]:
            ok, img = cap.retrieve()
            if ok:
                yield i, img
            k += 1
        i += 1
    cap.release()


def collect(take, ref, n_samples, root, exclude=()):
    """Grab the same moment from every camera, n_samples times across the take."""
    name = TAKE_BOARD[take]
    board, det = make_detector(name)
    sync = json.load(open(f"sync_take{take}.json"))
    if sync["reference"] != ref:
        sys.exit(f"sync_take{take}.json uses reference {sync['reference']}, not {ref}. Rerun sync_audio.py --ref {ref}.")
    paths = {c: find_video(root, c, n) for c, n in TAKES[take].items() if c not in exclude}
    nfr_ref = int(cv2.VideoCapture(find_video(root, ref, TAKES[take][ref])).get(cv2.CAP_PROP_FRAME_COUNT))
    moments = np.linspace(nfr_ref * 0.03, nfr_ref * 0.97, n_samples).astype(int)
    found = {int(fr): {} for fr in moments}
    size = None
    for c, path in paths.items():
        cam_to_ref = {int(round(fr - sync["offset_frames"][c])): int(fr) for fr in moments}   # ref = cam + offset
        n = 0
        for f, img in read_frames(path, cam_to_ref):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = size or g.shape[::-1]
            r = find_corners(g, name, det)
            if r is not None:
                found[cam_to_ref[f]][c] = r; n += 1
            print(f"\r  take {take} {c}: frame {f}, board found {n} times        ", end="", flush=True)
        print()
    views = [dict(take=take, board=name, frame=fr, obs=obs) for fr, obs in found.items() if obs]
    return views, size


# ---------------------------------------------------------------- geometry helpers
def to_T(rvec, tvec):
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]; T[:3, 3] = np.ravel(tvec); return T


def from_T(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()


def obj_points(name, ids):
    board, _ = BOARDS_OBJ[name]
    return board.getChessboardCorners()[ids].astype(np.float64)


BOARDS_OBJ = {n: make_detector(n) for n in BOARDS}


def calibrate_intrinsics(views, cams, size, max_views=40):
    intr = {}
    for c in cams:
        vs = [v for v in views if c in v["obs"]]
        vs = sorted(vs, key=lambda v: -len(v["obs"][c][0]))[:max_views]
        if len(vs) < 4:
            print(f"  {c}: only {len(vs)} board views - can't calibrate its lens")
            continue
        objs = [obj_points(v["board"], v["obs"][c][0]).astype(np.float32) for v in vs]
        imgs = [v["obs"][c][1].astype(np.float32) for v in vs]
        # each board's own units are fine here: a lens doesn't care about the board's size
        rms, K, D, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None)
        intr[c] = dict(K=K, D=D, rms=rms, n_views=len(vs))
        print(f"  {c}: lens fit from {len(vs)} views, reprojection error {rms:.2f} px")
    return intr


def board_pose(view, c, intr):
    ids, px = view["obs"][c]
    ok, r, t = cv2.solvePnP(obj_points(view["board"], ids), px, intr[c]["K"], intr[c]["D"])
    return to_T(r, t) if ok else None


def initial_extrinsics(views, intr, ref, solve_small=False):
    """Camera-from-ref transforms (mm) by walking camera pairs that saw the big board together,
    then the small board (whose square size s is guessed from pairs already placed)."""
    cams = list(intr)
    T = {ref: np.eye(4)}
    for v in views:
        v["pose"] = {c: board_pose(v, c, intr) for c in v["obs"] if c in intr}

    def link(board_kind, s):
        changed = True
        while changed:
            changed = False
            for c in cams:
                if c in T:
                    continue
                cand = []
                for v in views:
                    if v["board"] != board_kind:
                        continue
                    for a in T:
                        if a in v["pose"] and c in v["pose"] and v["pose"][a] is not None and v["pose"][c] is not None:
                            Pa, Pc = v["pose"][a].copy(), v["pose"][c].copy()
                            Pa[:3, 3] *= s; Pc[:3, 3] *= s
                            cand.append(Pc @ np.linalg.inv(Pa) @ T[a])    # cam_c <- board <- cam_a <- ref
                if cand:
                    rv = np.median([from_T(x)[0] for x in cand], axis=0)
                    tv = np.median([from_T(x)[1] for x in cand], axis=0)
                    T[c] = to_T(rv, tv); changed = True

    link("big", 1.0)
    # small board square size: compare camera-to-board distances in squares with the placed cameras
    ratios = []
    for v in views:
        if v["board"] != "small":
            continue
        placed = [c for c in v["pose"] if c in T and v["pose"][c] is not None]
        for i, a in enumerate(placed):
            for b in placed[i + 1:]:
                base_mm = np.linalg.norm(from_T(T[b] @ np.linalg.inv(T[a]))[1])
                rel = v["pose"][b] @ np.linalg.inv(v["pose"][a])
                base_sq = np.linalg.norm(rel[:3, 3])
                if base_sq > 1e-6:
                    ratios.append(base_mm / base_sq)
    s = (float(np.median(ratios)) if ratios else 1.0) if solve_small else 1.0
    link("small", s)
    return T, s


# ---------------------------------------------------------------- bundle adjustment
def bundle_adjust(views, intr, T, s, ref, solve_small=False):
    cams = [c for c in T if c != ref]
    ci = {c: i for i, c in enumerate(cams)}
    use = [v for v in views if sum(c in T for c in v["obs"]) >= 1 and any(c in T for c in v["obs"])]
    # board pose per view, from the camera with most corners
    x0 = [np.r_[from_T(T[c])] for c in cams]
    bp0 = []
    keep = []
    for v in use:
        cs = [c for c in v["obs"] if c in T and v["pose"].get(c) is not None]
        if not cs:
            continue
        c = max(cs, key=lambda c: len(v["obs"][c][0]))
        P = v["pose"][c].copy()
        if v["board"] == "small":
            P[:3, 3] *= s
        Bref = np.linalg.inv(T[c]) @ P                       # ref <- board
        bp0.append(np.r_[from_T(Bref)]); keep.append(v)
    use = keep
    nc, nv = len(cams), len(use)
    x0 = np.r_[np.ravel(x0) if cams else np.zeros(0), np.ravel(bp0)]
    if solve_small:
        x0 = np.r_[x0, np.log(s)]

    rows = []                                                # (view index, camera) per residual block
    for j, v in enumerate(use):
        for c in v["obs"]:
            if c in T:
                rows.append((j, c, len(v["obs"][c][0])))
    nres = sum(2 * n for _, _, n in rows)

    def unpack(x):
        Tc = {ref: np.eye(4)}
        for c in cams:
            k = 6 * ci[c]; Tc[c] = to_T(x[k:k + 3], x[k + 3:k + 6])
        b = x[6 * nc: 6 * nc + 6 * nv].reshape(nv, 6)
        return Tc, b, (float(np.exp(x[-1])) if solve_small else 1.0)

    def resid(x):
        Tc, b, sc = unpack(x)
        out = []
        for j, c, _ in rows:
            v = use[j]
            ids, px = v["obs"][c]
            obj = obj_points(v["board"], ids) * (sc if v["board"] == "small" else 1.0)
            Tcb = Tc[c] @ to_T(b[j, :3], b[j, 3:])
            r, t = from_T(Tcb)
            proj, _ = cv2.projectPoints(obj, r, t, intr[c]["K"], intr[c]["D"])
            out.append((proj.reshape(-1, 2) - px).ravel())
        return np.concatenate(out)

    A = lil_matrix((nres, len(x0)), dtype=int)
    r0 = 0
    for j, c, n in rows:
        sl = slice(r0, r0 + 2 * n)
        if c != ref:
            A[sl, 6 * ci[c]: 6 * ci[c] + 6] = 1
        A[sl, 6 * nc + 6 * j: 6 * nc + 6 * j + 6] = 1
        if solve_small and use[j]["board"] == "small":
            A[sl, len(x0) - 1] = 1
        r0 += 2 * n
    print(f"  fine-tuning {nc} camera positions and {nv} board positions "
          f"against {nres // 2} corner sightings...")
    sol = least_squares(resid, x0, jac_sparsity=A, loss="huber", f_scale=2.0, x_scale="jac", max_nfev=200, verbose=0)
    Tc, b, sc = unpack(sol.x)
    res = sol.fun.reshape(-1, 2)
    per_cam, r0 = {}, 0
    for j, c, n in rows:
        per_cam.setdefault(c, []).append(np.linalg.norm(res[r0:r0 + n], axis=1)); r0 += n
    per_cam = {c: float(np.median(np.concatenate(e))) for c, e in per_cam.items()}
    per_take, r0 = {}, 0
    for j, c, n in rows:
        per_take.setdefault((use[j]["take"], c), []).append(np.linalg.norm(res[r0:r0 + n], axis=1)); r0 += n
    print("  median corner error by take and camera (a bad sync or a moved camera shows up as one big number):")
    for (t, c), e in sorted(per_take.items()):
        print(f"    take {t} {c:9s} {np.median(np.concatenate(e)):7.2f} px  ({len(e)} views)")
    return Tc, sc, per_cam, (use, b)


def shared_moment_report(use, bposes, intr, Tc):
    """Moments where 2+ cameras saw the board: the ones that tie cameras together. Single-camera views always
    fit (their board pose is free), so the per-camera medians above can hide problems; these can't."""
    print("\n  Shared moments (2+ cameras): corner error in each camera, and board square measured by triangulation")
    for j, v in enumerate(use):
        cs = [c for c in v["obs"] if c in Tc]
        if len(cs) < 2:
            continue
        errs = []
        for c in cs:
            ids, px = v["obs"][c]
            obj = obj_points(v["board"], ids)
            r, t = from_T(Tc[c] @ to_T(bposes[j, :3], bposes[j, 3:]))
            pr, _ = cv2.projectPoints(obj, r, t, intr[c]["K"], intr[c]["D"])
            errs.append(f"{c} {np.median(np.linalg.norm(pr.reshape(-1, 2) - px, axis=1)):.1f}px")
        d = triangulate_check([v], intr, Tc, v["board"])
        sq = f"{np.median(d):.1f} mm (true {BOARDS[v['board']]['square']:g})" if len(d) else "-"
        print(f"    take {v['take']} frame {v['frame']:6d} {v['board']:5s}: " + ", ".join(errs) + f"  | square {sq}")


def triangulate_check(views, intr, Tc, kind="big"):
    """Triangulate board corners seen by 2+ cameras; distance between neighbouring corners vs the square size."""
    cols = BOARDS[kind]["size"][0] - 1
    d = []
    for v in views:
        if v["board"] != kind:
            continue
        cs = [c for c in v["obs"] if c in Tc]
        if len(cs) < 2:
            continue
        pts = {}
        for cid in set.intersection(*[set(v["obs"][c][0].tolist()) for c in cs]):
            A = []
            for c in cs:
                ids, px = v["obs"][c]
                u = px[list(ids).index(cid)]
                n = cv2.undistortPoints(u.reshape(1, 1, 2), intr[c]["K"], intr[c]["D"]).ravel()
                P = Tc[c][:3]
                A += [n[0] * P[2] - P[0], n[1] * P[2] - P[1]]
            X = np.linalg.svd(np.array(A))[2][-1]
            pts[cid] = X[:3] / X[3]
        for cid, X in pts.items():
            if (cid + 1) in pts and (cid + 1) % cols != 0:
                d.append(np.linalg.norm(pts[cid + 1] - X))
    return np.array(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", type=int, nargs="+", default=[5, 6, 8])
    ap.add_argument("--ref", default="G4", help="camera whose clock the sync files use (sync_audio --ref)")
    ap.add_argument("--origin", default=None,
                    help="camera placed at (0,0,0); default = --ref. Use when the sync reference fits badly")
    ap.add_argument("--exclude", nargs="*", default=[], help="cameras to leave out, e.g. --exclude G4 G5")
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--root", default="jerb")
    ap.add_argument("--solve_small_size", action="store_true",
                    help="ignore the small board's printed 15 mm and solve its size from the videos (a check)")
    a = ap.parse_args()

    import pickle
    views, size = [], None
    for t in a.takes:
        cache = f"boardviews_take{t}_{a.samples}_seq.pkl"        # detections are slow; reuse them on reruns
        if os.path.exists(cache):
            v, sz = pickle.load(open(cache, "rb")); print(f"  take {t}: board detections loaded from {cache}")
        else:
            v, sz = collect(t, a.ref, a.samples, a.root)
            pickle.dump((v, sz), open(cache, "wb"))
        views += v; size = size or sz
    for v in views:                                          # leave out excluded cameras
        v["obs"] = {c: o for c, o in v["obs"].items() if c not in a.exclude}
    views = [v for v in views if v["obs"]]
    cams = sorted({c for v in views for c in v["obs"]} | set(TAKES[a.takes[0]]))
    print(f"\nImage size {size}. Board views per camera:",
          {c: sum(c in v["obs"] for v in views) for c in cams})

    print("\nMoments where two cameras saw the board together (needed to place a camera):")
    for kind in ("big", "small"):
        pairs = {}
        for v in views:
            if v["board"] != kind:
                continue
            cs = sorted(v["obs"])
            for i, x in enumerate(cs):
                for y in cs[i + 1:]:
                    pairs[(x, y)] = pairs.get((x, y), 0) + 1
        print(f"  {kind} board: " + (", ".join(f"{x}+{y}: {n}" for (x, y), n in sorted(pairs.items())) or "none"))

    print("\n[1] Lenses (intrinsics):")
    intr = calibrate_intrinsics(views, cams, size)
    origin = a.origin or a.ref
    cams = [c for c in cams if c not in a.exclude]
    if origin not in intr:
        sys.exit(f"The reference camera {origin} has no lens calibration - pick another --origin.")

    print("\n[2] First guess of camera positions:")
    T, s0 = initial_extrinsics(views, intr, origin, a.solve_small_size)
    print(f"  placed: {sorted(T)}")
    missing = [c for c in cams if c not in T]
    if missing:
        print(f"  NOT placed (never saw a board together with a placed camera): {missing}")

    print("\n[3] Bundle adjustment:")
    Tc, s, per_cam, (use, bposes) = bundle_adjust(views, intr, T, s0, origin, a.solve_small_size)
    shared_moment_report(use, bposes, intr, Tc)
    s *= BOARDS["small"]["square"]
    print(f"  small-board square size: {s:.2f} mm" + (" (solved from video; label says 15.00)" if a.solve_small_size else " (from its label)"))
    for c, e in per_cam.items():
        print(f"  {c}: median corner error {e:.2f} px")

    lines = []
    for kind in ("big", "small"):
        sq = BOARDS[kind]["square"]
        d = triangulate_check(views, intr, Tc, kind)
        lines.append(f"{kind}-board neighbouring corners triangulated {np.median(d):.2f} mm apart "
                     f"(should be {sq:.2f}; {len(d)} pairs, middle 80%: {np.percentile(d, 10):.2f}-{np.percentile(d, 90):.2f})"
                     if len(d) else f"no {kind}-board view seen by 2+ placed cameras - can't run the {sq:g} mm check")
    check = "\n".join(lines)
    print("\n[4] Check (more pairs = more trustworthy):\n  " + "\n  ".join(lines))

    out = dict(reference=origin, sync_reference=a.ref, image_size=list(size), units="mm",
               small_board_square_mm=round(s, 3),
               note="X_cam = R @ X_ref + t  (ref = reference camera's frame)",
               cameras={})
    for c in cams:
        if c not in intr:
            continue
        e = dict(K=intr[c]["K"].tolist(), dist=intr[c]["D"].ravel().tolist(),
                 lens_rms_px=round(intr[c]["rms"], 3), lens_views=intr[c]["n_views"])
        if c in Tc:
            e.update(R=Tc[c][:3, :3].tolist(), t=Tc[c][:3, 3].tolist(),
                     position_in_ref_mm=(-Tc[c][:3, :3].T @ Tc[c][:3, 3]).round(1).tolist(),
                     median_corner_error_px=round(per_cam.get(c, float("nan")), 3))
        out["cameras"][c] = e
    json.dump(out, open("calibration.json", "w"), indent=2)
    with open("calib_report.txt", "w") as f:
        for c, e in out["cameras"].items():
            f.write(f"{c}: lens rms {e['lens_rms_px']} px ({e['lens_views']} views)"
                    + (f", position {e['position_in_ref_mm']} mm, corner error {e['median_corner_error_px']} px\n"
                       if "R" in e else ", NOT placed\n"))
        f.write(f"small board square: {s:.2f} mm\n{check}\n")
    print("\nSaved calibration.json and calib_report.txt")


if __name__ == "__main__":
    main()
