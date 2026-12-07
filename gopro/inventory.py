"""
Step 0 for the 5-GoPro recording: what's in each camera folder?

For every video in every camera folder it reports length, frame rate, resolution, recording
time and GoPro timecode (if the cameras were timecode-synced), and saves a contact sheet of
thumbnails (two per video: ~3 s in, where the calibration board is, and 1/3 of the way in), so board videos and jerboa trials can be
told apart at a glance.

Usage (Colab, after copying the data to Drive):
  !python inventory.py "/content/drive/MyDrive/20261119_MaggieJerbMegaData"
  add --lrv to use GoPro's small .LRV preview copies instead of the full .MP4s (much faster;
  GL010031.LRV has the same length and timing as GX010031.MP4)
Each sub-folder (GoPro1, Goropro2, G3, G4, G5, ...) is treated as one camera.

Outputs: inventory.csv, contact_<camera>.jpg
"""
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np

VIDEO = (".mp4", ".mov", ".avi", ".lrv")


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", path],
                         capture_output=True, text=True).stdout
    info = json.loads(out or "{}")
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    tags = {**info.get("format", {}).get("tags", {}), **v.get("tags", {})}
    tmcd = next((s.get("tags", {}).get("timecode") for s in info.get("streams", [])
                 if s.get("codec_tag_string") == "tmcd" or "timecode" in s.get("tags", {})), None)
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return dict(duration_s=round(float(info.get("format", {}).get("duration", 0)), 2), fps=round(fps, 3),
                width=v.get("width"), height=v.get("height"), frames=v.get("nb_frames"),
                created=tags.get("creation_time"), timecode=tmcd or tags.get("timecode"),
                has_audio=any(s.get("codec_type") == "audio" for s in info.get("streams", [])))


def thumb(path, w=320):
    """Two frames side by side: ~3 s in (calibration board at the start) and 1/3 of the way in."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = []
    for i in (min(int(3 * fps), max(n - 1, 0)), max(n // 3, 0)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        out.append(cv2.resize(f, (w, int(w * f.shape[0] / f.shape[1]))) if ok else np.zeros((int(w * 9 / 16), w, 3), np.uint8))
    cap.release()
    h = max(o.shape[0] for o in out)
    return np.hstack([cv2.copyMakeBorder(o, 0, h - o.shape[0], 0, 2, cv2.BORDER_CONSTANT) for o in out])


def main(root, use_lrv=False):
    cams = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    rows = []
    for cam in cams:
        files = os.listdir(os.path.join(root, cam))
        if use_lrv:
            vids = sorted(f for f in files if f.lower().endswith(".lrv"))
        else:
            vids = sorted(f for f in files if f.lower().endswith(VIDEO) and not f.lower().endswith(".lrv"))
        tiles = []
        for name in vids:
            p = os.path.join(root, cam, name)
            r = dict(camera=cam, file=name, size_mb=round(os.path.getsize(p) / 1e6, 1), **probe(p))
            rows.append(r)
            t = thumb(p)
            cv2.putText(t, name[:28], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(t, f"{r['duration_s']}s {r['fps']}fps", (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(t)
        if tiles:
            h = max(t.shape[0] for t in tiles)
            tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
            per_row = 3
            rows_img = [np.hstack(tiles[i:i + per_row] + [np.zeros_like(tiles[0])] * (per_row - len(tiles[i:i + per_row])))
                        for i in range(0, len(tiles), per_row)]
            cv2.imwrite(f"contact_{cam}.jpg", np.vstack(rows_img))
        print(f"{cam}: {len(vids)} videos")
    if not rows:
        sys.exit("No videos found - check the folder path.")
    with open("inventory.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n{'camera':10s} {'file':26s} {'len s':>7s} {'fps':>7s} {'size':>10s} {'created':22s} timecode")
    for r in rows:
        print(f"{r['camera'][:10]:10s} {r['file'][:26]:26s} {r['duration_s']:7.1f} {r['fps']:7.2f} "
              f"{str(r['width']) + 'x' + str(r['height']):>10s} {str(r['created'])[:22]:22s} {r['timecode']}")
    fps = {r["fps"] for r in rows}; res = {(r["width"], r["height"]) for r in rows}
    print(f"\nFrame rates: {sorted(fps)}   Resolutions: {sorted(res)}")
    if len(fps) > 1 or len(res) > 1:
        print("NOTE: cameras don't all use the same frame rate/resolution - fine, but each needs its own calibration.")
    if any(r["timecode"] for r in rows):
        print("Timecode found: the cameras may have been timecode-synced (makes syncing much easier).")
    else:
        print("No timecode: we'll sync with a clap (audio) or a visible event.")
    print("Saved inventory.csv and contact_<camera>.jpg")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--lrv"]
    main(args[0] if args else ".", use_lrv="--lrv" in sys.argv)
