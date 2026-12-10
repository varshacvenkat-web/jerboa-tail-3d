"""
Fine-tune the time offset of each camera using the calibration board itself.

Why: when two cameras see the board at "the same moment", each camera alone fits it to < 1 px, but together
they disagree by 1-240 px - small when the board is still, large when it moves. That is the signature of the
cameras being a few frames apart in time. The audio sync is close but not exact.

What it does, for each take and each camera that shares board moments with the origin camera (Goropro2):
  1. re-reads that camera's video around those moments, shifted by -K ... +K frames
  2. for each shift, fits the two cameras together and measures how well the board lines up
  3. keeps the shift that lines up best, and replaces those detections in the cache
Writes sync_fix.json (frames to add, per take and camera) and updates boardviews_take*_seq.pkl (old ones kept as .bak).
Then rerun calibrate.py (fast: it reuses the cache).

Usage:  python3 refine_sync.py --takes 5 6 8 --origin Goropro2
"""
import argparse
import contextlib
import io
import json
import os
import pickle
import shutil

import cv2
import numpy as np

import calibrate as C
from detect_board import find_video
from sync_audio import TAKES


def pair_score(views, intr, a, b, T0):
    """Fit cameras a and b together on these moments; median over moments of the worse camera's error (px)."""
    sub = [dict(v, obs={c: o for c, o in v["obs"].items() if c in (a, b)}) for v in views]
    for v in sub:
        v["pose"] = {c: C.board_pose(v, c, intr) for c in v["obs"]}
    with contextlib.redirect_stdout(io.StringIO()):
        Tc, _, _, (use, bp) = C.bundle_adjust(sub, intr, T0, 1.0, a)
    worst = []
    for j, v in enumerate(use):
        e = []
        for c in (a, b):
            ids, px = v["obs"][c]
            r, t = C.from_T(Tc[c] @ C.to_T(bp[j, :3], bp[j, 3:]))
            pr, _ = cv2.projectPoints(C.obj_points(v["board"], ids), r, t, intr[c]["K"], intr[c]["D"])
            e.append(np.median(np.linalg.norm(pr.reshape(-1, 2) - px, axis=1)))
        worst.append(max(e))
    return float(np.median(worst)), Tc


def best_start(views, intr, a, b):
    """Try each moment's own camera-to-camera guess as a start; keep the best (the fit can get stuck otherwise)."""
    best = None
    for v in views:
        pa, pb = C.board_pose(v, a, intr), C.board_pose(v, b, intr)
        if pa is None or pb is None:
            continue
        sc, Tc = pair_score(views, intr, a, b, {a: np.eye(4), b: pb @ np.linalg.inv(pa)})
        if best is None or sc < best[0]:
            best = (sc, Tc)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", type=int, nargs="+", default=[5, 6, 8])
    ap.add_argument("--origin", default="Goropro2")
    ap.add_argument("--ref", default="G4", help="sync reference used by sync_take*.json")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--max_shift", type=int, default=8, help="frames to try either side")
    ap.add_argument("--root", default="jerb")
    a = ap.parse_args()

    caches = {t: f"boardviews_take{t}_{a.samples}_seq.pkl" for t in a.takes}
    data = {t: pickle.load(open(p, "rb")) for t, p in caches.items()}
    views = [v for t in a.takes for v in data[t][0]]
    size = data[a.takes[0]][1]
    cams = sorted({c for v in views for c in v["obs"]})
    with contextlib.redirect_stdout(io.StringIO()):
        intr = C.calibrate_intrinsics(views, cams, size)
    fix = json.load(open("sync_fix.json")) if os.path.exists("sync_fix.json") else {}

    for t in a.takes:
        sync = json.load(open(f"sync_take{t}.json"))
        name = C.TAKE_BOARD[t]
        _, det = C.make_detector(name)
        tv = data[t][0]
        for c in cams:
            if c == a.origin or c not in intr or a.origin not in intr:
                continue
            shared = [v for v in tv if a.origin in v["obs"] and c in v["obs"]]
            if len(shared) < 3:
                print(f"take {t} {c}: only {len(shared)} shared moments with {a.origin} - left as is")
                continue
            start = best_start(shared, intr, a.origin, c)
            if start is None:
                continue
            base = {v["frame"]: int(round(v["frame"] - sync["offset_frames"][c])) for v in shared}
            wanted = {}                 # frame -> every (moment, shift) that needs it (shifted windows can overlap)
            for fr in base:
                for s in range(-a.max_shift, a.max_shift + 1):
                    wanted.setdefault(base[fr] + s, []).append((fr, s))
            got = {}
            print(f"take {t} {c}: reading {len(wanted)} frames around {len(shared)} shared moments...")
            for f, img in C.read_frames(find_video(a.root, c, TAKES[t][c]), wanted):
                r = C.find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), name, det)
                if r is not None:
                    for key in wanted[f]:
                        got[key] = r
            scores = {}
            for s in range(-a.max_shift, a.max_shift + 1):
                trial = [dict(v, obs={**v["obs"], c: got[(v["frame"], s)]}) for v in shared if (v["frame"], s) in got]
                if len(trial) >= 3:
                    scores[s] = pair_score(trial, intr, a.origin, c, start[1])[0]
            if not scores:
                continue
            s_best = min(scores, key=scores.get)
            line = "  ".join(f"{s:+d}:{scores[s]:.1f}" for s in sorted(scores))
            print(f"   error (px) by shift: {line}")
            print(f"   -> best shift {s_best:+d} frames ({scores[s_best]:.1f} px vs {scores.get(0, float('nan')):.1f} px unshifted)")
            fix.setdefault(str(t), {})[c] = s_best
            for v in shared:                                   # use the shifted detections from now on
                if (v["frame"], s_best) in got:
                    v["obs"][c] = got[(v["frame"], s_best)]
                else:
                    v["obs"].pop(c, None)
        if not os.path.exists(caches[t] + ".bak"):
            shutil.copy(caches[t], caches[t] + ".bak")
        pickle.dump((tv, size), open(caches[t], "wb"))
    json.dump(fix, open("sync_fix.json", "w"), indent=2)
    print("\nSaved sync_fix.json (frames to ADD to each camera's frame number, per take) and updated the caches.")
    print("Next: python3 calibrate.py --takes 5 6 8 --samples 200 --origin Goropro2 --exclude G5")


if __name__ == "__main__":
    main()
