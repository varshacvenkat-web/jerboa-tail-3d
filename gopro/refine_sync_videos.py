"""
Fine-tune each camera's frame offset using the moving board (for calib_videos.py runs).

Why: the audio sync is close but can be a few frames off. When the board is moving, a few frames at 240 fps is
enough to make two cameras disagree by several px (e.g. GP8 at 4-6 px while GP6 is at 1-2 px). The right offset is
the one where the board lines up best between two cameras that saw it at the same moment.

For each camera (starting next to the origin camera, then outwards through the cameras it shares moments with):
  re-read its video around the shared board moments, shifted by -K..+K frames, fit the pair, keep the best shift.
Updates sync_jump.json (offset_frames, marked refined) and the board-detection cache (old one kept as .bak).
Then rerun calib_videos.py with the same arguments: it reuses both, so it's quick.

  cd ~/Downloads/20261206_JerbJump
  python3 ~/Downloads/refine_sync_videos.py --cache boardviews_GX010066_..._600.pkl
"""
import argparse
import json
import pickle
import shutil
import os

import cv2
import numpy as np

import calibrate as C
import contextlib
import io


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
    ap.add_argument("--cache", required=True, help="the boardviews_*.pkl calib_videos.py wrote")
    ap.add_argument("--sync", default="sync_jump.json")
    ap.add_argument("--max_shift", type=int, default=8, help="frames to try either side")
    ap.add_argument("--min_shared", type=int, default=3)
    ap.add_argument("--calib", default="calibration.json", help="camera positions from the first calib_videos.py run (start point)")
    ap.add_argument("--max_moments", type=int, default=25, help="shared moments used to score each shift (speed)")
    a = ap.parse_args()

    views, size = pickle.load(open(a.cache, "rb"))
    sync = json.load(open(a.sync))
    board = views[0]["board"]
    _, det = C.make_detector(board)
    cams = list(sync["videos"])
    with contextlib.redirect_stdout(io.StringIO()):
        intr = C.calibrate_intrinsics(views, cams, size)
    origin = sync["reference"]
    cal = {}
    if os.path.exists(a.calib):
        for c, e in json.load(open(a.calib))["cameras"].items():
            if "R" in e:
                T = np.eye(4); T[:3, :3] = e["R"]; T[:3, 3] = e["t"]; cal[c] = T
    shared = lambda x, y: [v for v in views if x in v["obs"] and y in v["obs"]]

    done, order = {origin}, []
    while True:      # next camera = the one sharing the most moments with a camera already done
        cand = [(len(shared(d, c)), d, c) for c in cams if c not in done and c in intr for d in done if d in intr]
        cand = [x for x in cand if x[0] >= a.min_shared]
        if not cand:
            break
        n, partner, c = max(cand)
        order.append((c, partner)); done.add(c)
    left = [c for c in cams if c not in done]
    if left:
        print(f"Can't refine {left}: fewer than {a.min_shared} shared board moments with the others.")

    for c, partner in order:
        sv = shared(partner, c)
        score_v = [sv[i] for i in np.linspace(0, len(sv) - 1, min(len(sv), a.max_moments)).astype(int)]
        if partner in cal and c in cal:          # start from the first calibration's camera positions
            T0 = {partner: np.eye(4), c: cal[c] @ np.linalg.inv(cal[partner])}
        else:
            few = [score_v[i] for i in np.linspace(0, len(score_v) - 1, min(len(score_v), 6)).astype(int)]
            st = best_start(few, intr, partner, c)
            if st is None:
                print(f"{c}: no usable start with {partner} - left as is"); continue
            T0 = st[1]
        allv = [v for v in views if c in v["obs"] and len(v["obs"]) > 1]     # every multi-camera moment of c
        base = {v["frame"]: int(round(v["frame"] - sync["offset_frames"][c])) for v in allv}
        wanted = {}                     # frame -> every (moment, shift) that needs it (shifted windows overlap)
        for fr in base:
            for s in range(-a.max_shift, a.max_shift + 1):
                wanted.setdefault(base[fr] + s, []).append((fr, s))
        got = {}
        print(f"{c} (vs {partner}, {len(sv)} shared moments): reading {len(wanted)} frames...", flush=True)
        for f, img in C.read_frames(sync["videos"][c], wanted):
            r = C.find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), board, det)
            if r is not None:
                for key in wanted[f]:
                    got[key] = r
        scores = {}
        for s in range(-a.max_shift, a.max_shift + 1):
            trial = [dict(v, obs={**v["obs"], c: got[(v["frame"], s)]}) for v in score_v if (v["frame"], s) in got]
            if len(trial) >= a.min_shared:
                scores[s] = pair_score(trial, intr, partner, c, T0)[0]
        if not scores:
            print("   no shift worked - left as is"); continue
        sb = min(scores, key=scores.get)
        print("   error (px) by shift: " + "  ".join(f"{s:+d}:{scores[s]:.1f}" for s in sorted(scores)))
        print(f"   -> best {sb:+d} frames ({scores[sb]:.1f} px vs {scores.get(0, float('nan')):.1f} px unshifted)")
        # the partner may itself have been shifted earlier: offsets add up along the chain
        sync["offset_frames"][c] = sync["offset_frames"][c] - sb
        for v in allv:
            if (v["frame"], sb) in got:
                v["obs"][c] = got[(v["frame"], sb)]
            else:
                v["obs"].pop(c, None)

    if not os.path.exists(a.cache + ".bak"):
        shutil.copy(a.cache, a.cache + ".bak")
    pickle.dump(([v for v in views if v["obs"]], size), open(a.cache, "wb"))
    sync["refined"] = True
    json.dump(sync, open(a.sync, "w"), indent=2)
    print(f"\nSaved {a.sync} (refined offsets) and updated {a.cache}. Now rerun calib_videos.py with the same arguments.")


if __name__ == "__main__":
    main()
