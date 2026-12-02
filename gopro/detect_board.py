"""
Work out an unknown ChArUco board from video: ArUco dictionary, squares across x down,
marker/square ratio and whether it uses OpenCV's "legacy" layout. No measuring needed.
The square SIZE in mm can't come from images alone (scale ambiguity): calibrate in
square units and fix mm later with one known length (e.g. the lab's 40 mm board).

Usage (in ~/Downloads, next to jerb/):
  python3 detect_board.py --take 8
Writes board_guess_take<N>.json and board_check_take<N>_<camera>.jpg (detected markers drawn).
Small gold EMBiR board: add --small --dict DICT_4X4_100 (full res, 2x enlarge, contrast boost, inverted markers).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

TAKES = {
    8: {"GoPro1": "010517", "Goropro2": "010038", "G3": "010755", "G4": "010042", "G5": "012544"},
    6: {"GoPro1": "010515", "Goropro2": "010036", "G3": "010753", "G4": "010040", "G5": "012542"},
    5: {"GoPro1": "010514", "Goropro2": "010035", "G3": "010752", "G4": "010039", "G5": "012541"},
}
DICTS = [n for n in dir(cv2.aruco) if n.startswith("DICT_")]


def find_video(root, cam, num):
    d = os.path.join(root, cam)
    for f in os.listdir(d):
        if f.upper() in (f"GX{num}.MP4", f"GH{num}.MP4"):
            return os.path.join(d, f)
    sys.exit(f"Can't find GX{num}.MP4 in {d}")


SMALL = False          # set by --small: full resolution, contrast boost, 2x enlarge, inverted markers


def prep(g):
    if not SMALL:
        return g
    g = cv2.createCLAHE(3.0, (8, 8)).apply(g)
    return cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def sample_frames(path, n, max_w=1920):
    cap = cv2.VideoCapture(path)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(N * 0.05, N * 0.95, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if max_w and g.shape[1] > max_w:
                g = cv2.resize(g, (max_w, int(g.shape[0] * max_w / g.shape[1])))
            out.append(prep(g))
    cap.release()
    return out


def detect(gray, dict_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    p = cv2.aruco.DetectorParameters()
    if SMALL:                            # tiny, shiny gold-on-black board: smaller windows, tiny markers, inverted
        p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 63, 4
        p.minMarkerPerimeterRate = 0.003
        p.detectInvertedMarker = True
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(gray)
    return corners, (ids.ravel() if ids is not None else np.array([], int))


def best_dictionary(frames):
    scores = {}
    for name in DICTS:
        tot, seen = 0, set()
        for g in frames[:: max(1, len(frames) // 8)]:
            _, ids = detect(g, name)
            tot += len(ids); seen |= set(ids.tolist())
        # favour dictionaries that explain many detections with few distinct ids (real board),
        # not big dictionaries that "find" scattered false ids
        scores[name] = tot - 0.5 * max(0, len(seen) - tot / 2)
    top = max(scores.values())
    tied = [n for n, v in scores.items() if v >= top - 1e-9]
    size = lambda n: int(n.split("_")[-1]) if n.split("_")[-1].isdigit() else 10 ** 6
    best = min(tied, key=size)          # smallest dictionary that detects everything: what the board was made with
    return best, scores


def board_centres(cols, rows, legacy):
    """Marker centres (in square units) for a ChArUco board, keyed by marker id."""
    b = cv2.aruco.CharucoBoard((cols, rows), 1.0, 0.5, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000))
    if legacy and hasattr(b, "setLegacyPattern"):
        b.setLegacyPattern(True)
    obj = b.getObjPoints()
    ids = b.getIds().ravel()
    return {int(i): np.asarray(o)[:, :2].mean(0) for i, o in zip(ids, obj)}


def fit_grid(dets, max_id, slack=0):
    """Try grid sizes whose marker count fits the ids seen; keep the one whose marker positions fit
    the image by a homography. slack=0: marker count must be exactly highest id + 1 (true when every
    marker was seen at least once); widened only if nothing fits."""
    results = []
    dets = sorted(dets, key=lambda d: -len(d[1]))[:12]          # the 12 frames with the most markers
    for cols in range(3, 26):
        for rows in range(3, 26):
            n = (cols * rows) // 2
            if n <= max_id or n > max_id + 1 + slack:
                continue
            for legacy in (False, True):
                C = board_centres(cols, rows, legacy)
                errs, used = [], 0
                for corners, ids in dets:
                    keep = [k for k, i in enumerate(ids) if int(i) in C]
                    if len(keep) < 6:
                        continue
                    src = np.float32([C[int(ids[k])] for k in keep])
                    dst = np.float32([np.asarray(corners[k]).reshape(4, 2).mean(0) for k in keep])
                    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
                    if H is None:
                        continue
                    proj = cv2.perspectiveTransform(src[None], H)[0]
                    side = np.median([np.linalg.norm(np.diff(np.asarray(corners[k]).reshape(4, 2), axis=0), axis=1).mean() for k in keep])
                    errs.append(np.median(np.linalg.norm(proj - dst, axis=1)) / max(side, 1e-6))
                    used += 1
                if used >= 2:
                    results.append((float(np.median(errs)), cols, rows, legacy, used))
    results.sort()
    return results


def marker_ratio(dets, cols, rows, legacy):
    """Marker side / square side, measured by mapping detected marker corners into board units."""
    C = board_centres(cols, rows, legacy)
    r = []
    for corners, ids in dets:
        keep = [k for k, i in enumerate(ids) if int(i) in C]
        if len(keep) < 6:
            continue
        src = np.float32([C[int(ids[k])] for k in keep])
        dst = np.float32([np.asarray(corners[k]).reshape(4, 2).mean(0) for k in keep])
        H, _ = cv2.findHomography(dst, src, cv2.RANSAC, 3.0)
        if H is None:
            continue
        for k in keep:
            q = cv2.perspectiveTransform(np.float32(corners[k]).reshape(1, 4, 2), H)[0]
            r.append(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1).mean())
    return float(np.median(r)) if r else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", type=int, default=8)
    ap.add_argument("--root", default="jerb")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--small", action="store_true", help="small gold EMBiR board: full res, enlarge, inverted markers")
    ap.add_argument("--dict", default=None, help="skip the dictionary search, e.g. DICT_4X4_100")
    a = ap.parse_args()
    global SMALL
    SMALL = a.small
    cams = TAKES[a.take]
    frames = {c: sample_frames(find_video(a.root, c, n), a.frames, max_w=None if a.small else 1920) for c, n in cams.items()}
    allf = [g for c in frames for g in frames[c]]
    print(f"Read {len(allf)} frames from {len(cams)} cameras (take {a.take}). Trying {len(DICTS)} ArUco dictionaries...")
    dname, scores = (a.dict, {a.dict: 0}) if a.dict else best_dictionary(allf)
    top = sorted(scores.items(), key=lambda kv: -kv[1])[:4]
    print("  best matches: " + ", ".join(f"{k} ({v:.0f})" for k, v in top))

    dets, per_cam = [], {}
    for c, fs in frames.items():
        n_frames_with_board, best_img = 0, None
        for g in fs:
            corners, ids = detect(g, dname)
            if len(ids) >= 6:
                dets.append((corners, ids)); n_frames_with_board += 1
                if best_img is None or len(ids) > best_img[1]:
                    best_img = (g, len(ids), corners, ids)
        per_cam[c] = n_frames_with_board
        if best_img:
            vis = cv2.cvtColor(best_img[0], cv2.COLOR_GRAY2BGR)
            cv2.aruco.drawDetectedMarkers(vis, best_img[2], best_img[3].reshape(-1, 1))
            cv2.imwrite(f"board_check_take{a.take}_{c}.jpg", vis)
    if not dets:
        sys.exit("No board found with at least 6 markers in any sampled frame - check the take number.")
    # a stray false detection (e.g. a "marker" on the stairs) can carry a high id and make the board
    # look bigger than it is: only trust ids seen in at least 3 frames
    from collections import Counter
    seen = Counter(int(i) for _, ids in dets for i in set(ids.tolist()))
    real = {i for i, n in seen.items() if n >= 3}
    dropped = sorted(set(seen) - real)
    if dropped:
        print(f"  ignoring ids seen in fewer than 3 frames (likely false detections): {dropped}")
    dets = [(tuple(c for c, i in zip(cs, ids) if int(i) in real), np.array([i for i in ids if int(i) in real]))
            for cs, ids in dets]
    dets = [(cs, ids) for cs, ids in dets if len(ids) >= 6]
    max_id = max(real)
    tidy = lambda fs: sorted(fs, key=lambda f: (round(f[0], 3), f[1] * f[2]))   # equal fit: smaller board wins
    fits = tidy(fit_grid(dets, max_id))
    if not fits or fits[0][0] > 0.05:                          # not every marker seen? allow bigger boards
        fits = tidy(fits + fit_grid(dets, max_id, slack=40))
    if not fits:
        sys.exit("Couldn't fit a ChArUco grid - send me board_check_*.jpg.")
    err, cols, rows, legacy, used = fits[0]
    ratio = marker_ratio(dets, cols, rows, legacy)
    runner = fits[1] if len(fits) > 1 else None
    out = dict(dictionary=dname, squares_x=cols, squares_y=rows, legacy_pattern=legacy,
               marker_to_square_ratio=round(ratio, 3), highest_marker_id=max_id,
               fit_error_in_marker_sizes=round(err, 4), frames_with_board=per_cam,
               square_length="1 (unknown mm - set later from a known length)")
    json.dump(out, open(f"board_guess_take{a.take}.json", "w"), indent=2)
    print(f"\nBoard: {dname}, {cols} x {rows} squares, marker/square = {ratio:.2f}"
          f"{', legacy layout' if legacy else ''}   (highest marker id seen: {max_id})")
    print(f"  fit error {err:.3f} marker-widths" + (f" (next best {runner[1]}x{runner[2]}: {runner[0]:.3f})" if runner else ""))
    print("  frames (of %d sampled per camera) where each camera sees the board: %s" % (a.frames, per_cam))
    print(f"Saved board_guess_take{a.take}.json and board_check_take{a.take}_<camera>.jpg")
    if err > 0.1:
        print("WARNING: weak fit - the grid guess may be wrong. Send me the board_check images.")


if __name__ == "__main__":
    main()
