"""
Pull a short, time-synced clip of the jerboa from several GoPros, as JPG frames, ready for SAM3 in Colab.

Step 1 - find a good moment (the jerboa visible, tail moving):
  python3 extract_clip.py --take 7 --preview
  -> preview_take7.jpg: one snapshot every 10 s per camera, labelled with the time

Step 2 - pull the clip (times are on the reference camera's clock, G4):
  python3 extract_clip.py --take 7 --start 63 --dur 4 --step 4
  -> take7_clip/<camera>/00000.jpg ...  (same instant in every camera, via sync_take7.json)
     take7_clip/frames.json             (which video frame each JPG came from, and its time)
     take7_clip.zip                     (upload this to Colab)

--step 4 keeps every 4th frame (120 fps -> 30 fps). 4 s x 30 fps x 3 cameras = 360 images (~300 MB).
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

from detect_board import find_video
from sync_audio import TAKES          # has every take (5-9), including the jerboa takes 7 and 9

GOOD = ["GoPro1", "Goropro2", "G3"]


def preview(take, cams, root, every_s=10):
    rows = []
    for c in cams:
        cap = cv2.VideoCapture(find_video(root, c, TAKES[take][c]))
        fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tiles = []
        for t in np.arange(0, n / fps, every_s):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (180, int(180 * f.shape[0] / f.shape[1])))
            cv2.putText(f, f"{c} {t:.0f}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(f)
        rows.append(tiles)
    w = max(len(r) for r in rows); h = rows[0][0].shape[0]
    sheet = np.zeros((h * len(rows), 180 * w, 3), np.uint8)
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            sheet[i * h:i * h + t.shape[0], j * 180:(j + 1) * 180] = t[:h]
    cv2.imwrite(f"preview_take{take}.jpg", sheet)
    print(f"Saved preview_take{take}.jpg (times are each camera's own clock; they differ from G4 by < 0.05 s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", type=int, default=7)
    ap.add_argument("--cams", nargs="+", default=GOOD)
    ap.add_argument("--start", type=float, help="start time in seconds (reference camera clock)")
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--step", type=int, default=4, help="keep every Nth frame")
    ap.add_argument("--root", default="jerb")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    if a.preview:
        return preview(a.take, a.cams, a.root)
    if a.start is None:
        raise SystemExit("Give --start (seconds). Run with --preview first to pick a moment.")

    sync = json.load(open(f"sync_take{a.take}.json"))
    fps = sync["fps"]
    ref_frames = np.arange(round(a.start * fps), round((a.start + a.dur) * fps), a.step)
    out = f"take{a.take}_clip"
    shutil.rmtree(out, ignore_errors=True)
    meta = dict(take=a.take, fps=fps, sync_reference=sync["reference"], step=a.step, cams=a.cams,
                frames=[dict(i=i, ref_frame=int(r), time_s=round(r / fps, 4), cam_frame={}) for i, r in enumerate(ref_frames)])
    for c in a.cams:
        os.makedirs(f"{out}/{c}")
        want = {int(round(r - sync["offset_frames"][c])): i for i, r in enumerate(ref_frames)}   # cam frame -> index
        cap = cv2.VideoCapture(find_video(a.root, c, TAKES[a.take][c]))
        first, last = min(want), max(want)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for f in range(first, last + 1):                       # read straight through: faster than seeking
            ok, img = cap.read()
            if not ok:
                break
            if f in want:
                i = want[f]
                cv2.imwrite(f"{out}/{c}/{i:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                meta["frames"][i]["cam_frame"][c] = f
        print(f"  {c}: {len(os.listdir(f'{out}/{c}'))} frames")
    json.dump(meta, open(f"{out}/frames.json", "w"), indent=1)
    shutil.make_archive(out, "zip", ".", out)
    print(f"Saved {out}/ and {out}.zip  ({len(ref_frames)} moments x {len(a.cams)} cameras) - upload the zip to Colab")


if __name__ == "__main__":
    main()
