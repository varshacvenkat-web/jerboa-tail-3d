"""
First look at the jerboa dataset.

Usage:
    pip install opencv-python numpy
    python jerboa_inventory.py /path/to/jerboa_data

Produces:
    - A printed table: file, resolution, fps, frame count, duration
    - contact_sheets/<video>.jpg : 8 evenly spaced frames per video
    - audit.csv : one row per video, ready for you to fill in by eye
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".cine"}
N_FRAMES = 8          # frames per contact sheet
THUMB_W = 320         # thumbnail width in pixels

root = Path(sys.argv[1])
videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
if not videos:
    sys.exit(f"No video files found in {root}. If the data is image folders, tell Claude.")

out_dir = Path("contact_sheets")
out_dir.mkdir(exist_ok=True)

print(f"{'file':50s} {'WxH':>11s} {'fps':>7s} {'frames':>7s} {'sec':>6s}")
rows = []
for vid in videos:
    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        print(f"{str(vid.relative_to(root)):50s}  could not open")
        continue
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sec = n / fps if fps else float("nan")
    name = str(vid.relative_to(root))
    print(f"{name:50s} {w:>5d}x{h:<5d} {fps:7.1f} {n:7d} {sec:6.2f}")

    # Contact sheet: N evenly spaced frames in a 2 x 4 grid
    thumbs = []
    for idx in np.linspace(0, max(n - 1, 0), N_FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((h or 240, w or 320, 3), np.uint8)
        th = int(frame.shape[0] * THUMB_W / frame.shape[1])
        frame = cv2.resize(frame, (THUMB_W, th))
        cv2.putText(frame, f"f{idx}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        thumbs.append(frame)
    cap.release()
    sheet = np.vstack([np.hstack(thumbs[:4]), np.hstack(thumbs[4:])])
    cv2.imwrite(str(out_dir / (vid.stem + ".jpg")), sheet)

    rows.append({
        "file": name, "fps": round(fps, 1), "frames": n,
        # Fill these in by eye (Y/N, or frame ranges like 120-180):
        "tail_fully_visible_frame0": "",
        "tail_crosses_itself": "",
        "tail_hidden_by_body_or_legs": "",
        "tip_leaves_frame": "",
        "motion_blur_on_tail": "",
        "notes": "",
    })

with open("audit.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nContact sheets -> {out_dir}/   Audit sheet -> audit.csv")
print("Note: the data uses an adaptive frame rate, so the fps above is what the file claims; "
      "ask Yeheng/Maggie if there are per-frame timestamps.")
