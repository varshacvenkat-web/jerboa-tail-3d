"""
Did any camera move (get bumped, re-aimed) between takes?

For each camera, takes the first frame of each take and lines its background up with the jerboa take (7)
using ORB feature matches. If the camera didn't move, the background lines up with ~0 px shift.
A camera that moved shows a shift of many pixels (or a rotation) - and then a calibration from another take
doesn't fit the jerboa take for that camera.

Usage:  python3 check_camera_moved.py --takes 5 6 7 8 --against 7
Saves moved_check_<camera>.jpg (the two frames blended) so you can see it by eye too.
"""
import argparse

import cv2
import numpy as np

from detect_board import find_video
from sync_audio import TAKES


def first_frame(path, at_s=1.0):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 120
    for _ in range(int(at_s * fps)):
        cap.grab()
    ok, img = cap.read()
    return img if ok else None


def shift_between(a, b):
    """Median pixel displacement of matched background features from a to b, and how many matched."""
    orb = cv2.ORB_create(4000)
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 20:
        return None, len(m)
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    if H is None:
        return None, 0
    inl = inl.ravel().astype(bool)
    moved = np.linalg.norm(cv2.perspectiveTransform(pa[inl][None], H)[0] - pa[inl], axis=1)
    return float(np.median(moved)), int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", type=int, nargs="+", default=[5, 6, 7, 8])
    ap.add_argument("--against", type=int, default=7)
    ap.add_argument("--cams", nargs="+", default=["GoPro1", "Goropro2", "G3", "G4", "G5"])
    ap.add_argument("--root", default="jerb")
    a = ap.parse_args()
    for c in a.cams:
        ref = first_frame(find_video(a.root, c, TAKES[a.against][c]))
        if ref is None:
            print(f"{c}: can't read take {a.against}")
            continue
        line = []
        for t in a.takes:
            if t == a.against:
                continue
            try:
                img = first_frame(find_video(a.root, c, TAKES[t][c]))
            except Exception:
                img = None
            if img is None:
                line.append(f"take {t}: no video")
                continue
            s, n = shift_between(img, ref)
            line.append(f"take {t}: {'?' if s is None else f'{s:.1f} px'} ({n} matches)")
            if t == a.takes[0] or (s is not None and s > 3):
                cv2.imwrite(f"moved_check_{c}_take{t}.jpg", cv2.addWeighted(img, 0.5, ref, 0.5, 0)[::2, ::2])
        print(f"{c} vs take {a.against}:  " + "   ".join(line))
    print("Background shift near 0-2 px = camera didn't move. Tens of px = it moved (or was re-aimed).")


if __name__ == "__main__":
    main()
