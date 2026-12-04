"""
Fine-tune each camera's timing on a jerboa clip, using the animal itself (no board needed).

The audio sync can be a few frames off (we found up to 6 frames in the board takes). When the jerboa moves,
that puts the cameras' views a few milliseconds apart, so the tail doesn't line up between cameras.

For each camera, compared with the origin camera (Goropro2), and each frame shift -K ... +K:
  the centre of the jerboa in the origin view defines an epipolar line in the other camera;
  if the timing is right, the jerboa's centre in the other camera sits on that line.
  Score = median distance (px) from the line over the clip. The best shift is the smallest score.
(The centre of a silhouette isn't exactly the same 3D point in every view, which adds a constant offset -
 but only the right timing removes the part that follows the animal's motion, so the minimum still finds it.)

Needs a clip pulled at every frame (--step 1), with masks:
  python3 extract_clip.py --take 7 --start 130 --dur 2 --step 1 --cams GoPro1 Goropro2 G3 G4
  (SAM3 in Colab -> take7_masks)
  python3 refine_clip_sync.py --masks take7_masks
  python3 tail_3d_take.py --masks take7_masks --shifts clip_shifts.json
"""
import argparse
import json
import os

import cv2
import numpy as np

from tail_3d_take import fundamental, load_cal


def centre(path_tail, path_animal, cam):
    m = None
    for p in (path_animal, path_tail):
        if os.path.exists(p):
            x = cv2.imread(p, 0) > 127
            m = x if m is None else (m | x)
    if m is None or m.sum() < 50:
        return None
    ys, xs = np.nonzero(m)
    c = np.array([[xs.mean(), ys.mean()]], np.float64)
    return cv2.undistortPoints(c.reshape(1, 1, 2), cam["K"], cam["D"], P=cam["K"]).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="take7_masks")
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--origin", default="Goropro2")
    ap.add_argument("--max_shift", type=int, default=10)
    a = ap.parse_args()
    meta = json.load(open(f"{a.masks}/frames.json"))
    if meta.get("step", 1) != 1:
        print(f"Warning: this clip keeps every {meta['step']}th frame, so shifts are in steps of {meta['step']} frames. "
              f"Pull it with --step 1 for frame-level timing.")
    cams = load_cal(a.calib, meta["cams"])
    n = len(meta["frames"])
    C = {c: [centre(f"{a.masks}/{c}/{i:05d}_tail.png", f"{a.masks}/{c}/{i:05d}_animal.png", cams[c]) for i in range(n)]
         for c in cams}
    out = {"origin": a.origin, "shifts": {a.origin: 0}, "scores": {}}
    for c in cams:
        if c == a.origin:
            continue
        F = fundamental(cams[a.origin], cams[c])
        sc = {}
        for s in range(-a.max_shift, a.max_shift + 1):
            d = []
            for i in range(n):
                j = i + s
                if 0 <= j < n and C[a.origin][i] is not None and C[c][j] is not None:
                    l = F @ np.r_[C[a.origin][i], 1]
                    d.append(abs(l @ np.r_[C[c][j], 1]) / np.linalg.norm(l[:2]))
            if len(d) >= 10:
                sc[s] = float(np.median(d))
        if not sc:
            print(f"{c}: not enough frames where both cameras see the jerboa")
            continue
        best = min(sc, key=sc.get)
        out["shifts"][c] = best
        out["scores"][c] = sc
        print(f"{c}: best shift {best:+d} frames  ({sc[best]:.1f} px vs {sc.get(0, float('nan')):.1f} px unshifted)")
        print("   " + "  ".join(f"{s:+d}:{v:.0f}" for s, v in sorted(sc.items())))
    json.dump(out, open("clip_shifts.json", "w"), indent=1)
    print("Saved clip_shifts.json - use it with: python3 tail_3d_take.py --masks", a.masks, "--shifts clip_shifts.json")


if __name__ == "__main__":
    main()
