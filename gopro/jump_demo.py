"""
Quick demo for the 20261206_JerbJump GoPros: one jump, all cameras, same instant, SAM3 tail on top.
No calibration needed - this is the 2D part of the pipeline.

Folder layout (on your Mac):  ~/Downloads/20261206_JerbJump/GP6, GP7, GP8, GP9, GP10  (one sub-folder per camera)

1. Which files belong to the same take?  (matches video lengths; works on .LRV previews too)
     python3 jump_demo.py match --root ~/Downloads/20261206_JerbJump
   -> table of takes (one file per camera, matched by video length) + match.csv

2. Where in the take is the jump?  (give the 5 full .MP4s of one take, from the match table)
     python3 jump_demo.py preview --videos GP6/GX010xxx.MP4 GP7/... GP8/... GP9/... GP10/...
   -> jump_preview.jpg: a snapshot every 2 s from each camera, labelled with the time

3. Cut the synced clip for Colab:
     python3 jump_demo.py clip --videos <same 5 files> --start 41 --dur 2 --step 2
   -> jump_clip/<camera>/00000.jpg ... + frames.json, jump_clip.zip (audio-synced: same instant in every camera)

4. In Colab, run sam3_tail_masks.ipynb with take7 replaced by jump  -> jump_masks.zip

5. The video to show:
     python3 jump_demo.py montage --clip jump_clip --masks jump_masks
   -> jump_demo.mp4 (all cameras side by side, tail in red, body outlined) and jump_demo_still.jpg
"""
import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime

import cv2
import numpy as np

from calibrate import read_frames
from sync_audio import audio, envelope, solve_all_pairs

VIDEO = (".mp4", ".lrv")


def cam_of(path):
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def video_info(path):
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", path],
                         capture_output=True, text=True).stdout
    info = json.loads(out or "{}")
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    tags = {**info.get("format", {}).get("tags", {}), **v.get("tags", {})}
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    t = tags.get("creation_time")
    return dict(fps=float(num) / float(den) if float(den) else 0.0,
                dur=float(info.get("format", {}).get("duration", 0)),
                created=datetime.fromisoformat(t.replace("Z", "+00:00")) if t else None)


def align(ref, other, gap=6.0):
    """Line up two cameras' video lists by their lengths (same take = same length, the remote starts and stops
    them together). Needleman-Wunsch on durations; returns {ref index: other index}."""
    n, m = len(ref), len(other)
    def cost(a, b):
        d = abs(a - b)
        return d / max(1.0, 0.02 * max(a, b)) if d <= max(2.0, 0.05 * max(a, b)) else 1e6
    D = np.zeros((n + 1, m + 1)); D[:, 0] = np.arange(n + 1) * gap; D[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + cost(ref[i - 1], other[j - 1]), D[i - 1, j] + gap, D[i, j - 1] + gap)
    i, j, pairs = n, m, {}
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + cost(ref[i - 1], other[j - 1]) and cost(ref[i - 1], other[j - 1]) < 1e6:
            pairs[i - 1] = j - 1; i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    return pairs


def match(root, tol_s=None):
    """Which file in each camera belongs to the same take. GoPro clocks can be off by hours, so takes are
    matched by the sequence of video LENGTHS (each camera's own files kept in recording order)."""
    cams = sorted((d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))),
                  key=lambda c: (len(c), c))
    lists = {}
    for c in cams:
        names = sorted(f for f in os.listdir(os.path.join(root, c)) if f.lower().endswith(VIDEO))
        mp4 = {os.path.splitext(f)[0][2:] for f in names if f.lower().endswith(".mp4")}
        L = []
        for f in names:            # one entry per recording: the .MP4 if there, else its .LRV
            if f.lower().endswith(".lrv") and os.path.splitext(f)[0][2:] in mp4:
                continue
            L.append((f, video_info(os.path.join(root, c, f))["dur"]))
        lists[c] = L
        print(f"  {c}: {len(L)} videos", flush=True)
    ref = max(cams, key=lambda c: len(lists[c]))
    rd = [d for _, d in lists[ref]]
    maps = {c: align(rd, [d for _, d in lists[c]]) for c in cams if c != ref}
    rows = []
    for i, (f, d) in enumerate(lists[ref]):
        row = {ref: f}
        for c in maps:
            if i in maps[c]:
                row[c] = lists[c][maps[c][i]][0]
        rows.append((i + 1, round(d), row))
    with open("match.csv", "w") as fh:
        fh.write("take,length_s," + ",".join(cams) + "\n")
        for k, d, row in rows:
            fh.write(f"{k},{d}," + ",".join(row.get(c, "") for c in cams) + "\n")
    print(f"\n{'take':>4s} {'len s':>6s} " + "".join(f"{c:>15s}" for c in cams) + "   cams")
    for k, d, row in rows:
        print(f"{k:4d} {d:6d} " + "".join(f"{row.get(c, '-'):>15s}" for c in cams) + f"   {len(row)}")
    print(f"\nMatched by video length (camera clocks disagree). Reference list: {ref}. Saved match.csv")
    print("Short clips (under ~5 s) can match by chance - check those by eye.")


def preview(videos, every_s, w=200):
    rows = []
    for p in videos:
        cap = cv2.VideoCapture(p)
        fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tiles = []
        for t in np.arange(0, n / fps, every_s):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (w, int(w * f.shape[0] / f.shape[1])))
            cv2.putText(f, f"{cam_of(p)} {t:.0f}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(f)
        rows.append(tiles)
    h = max(t.shape[0] for r in rows for t in r); cols = max(len(r) for r in rows)
    sheet = np.zeros((h * len(rows), w * cols, 3), np.uint8)
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            sheet[i * h:i * h + t.shape[0], j * w:(j + 1) * w] = t
    cv2.imwrite("jump_preview.jpg", sheet)
    print("Saved jump_preview.jpg - find the seconds where the jerboa jumps (times are close across cameras;")
    print("the clip step lines them up exactly by audio).")


def clip(videos, start, dur, step, max_lag_s):
    cams = [cam_of(p) for p in videos]
    path = dict(zip(cams, videos))
    fps = video_info(videos[0])["fps"]
    old = json.load(open("sync_jump.json")) if os.path.exists("sync_jump.json") else {}
    if old.get("videos") and set(path.values()) <= set(old["videos"].values()) and old.get("reference") == cams[0]:
        print("Using the sync in sync_jump.json (same videos as the calibration" + (", board-refined)" if old.get("refined") else ")"))
        offs = {c: old["offset_frames"][c] / fps for c in cams}
        used = {c: 9 for c in cams}
    else:
        print(f"Reading audio from {len(cams)} cameras ({fps:.2f} fps)...")
        A = {c: audio(path[c]) for c in cams}
        E = {c: envelope(x) for c, x in A.items()}
        offs, used = solve_all_pairs(A, E, cams, cams[0], max_lag_s, fps)
    print(f"\n{'camera':8s} {'starts later than ' + cams[0] + ' by':>28s}")
    for c in cams:
        flag = "   <- weak audio match, check the montage by eye" if c != cams[0] and used[c] < 2 else ""
        print(f"{c:8s} {offs[c]:+27.3f}s ({offs[c] * fps:+.1f} frames){flag}")

    ref_frames = np.arange(round(start * fps), round((start + dur) * fps), step)
    out = "jump_clip"
    shutil.rmtree(out, ignore_errors=True)
    meta = dict(take="jump", fps=fps, sync_reference=cams[0], step=step, cams=cams,
                videos={c: os.path.basename(path[c]) for c in cams},
                offset_frames={c: round(float(offs[c]) * fps, 2) for c in cams},
                frames=[dict(i=i, ref_frame=int(r), time_s=round(r / fps, 4), cam_frame={}) for i, r in enumerate(ref_frames)])
    for c in cams:
        os.makedirs(f"{out}/{c}")
        want = {int(round(r - offs[c] * fps)): i for i, r in enumerate(ref_frames)}
        for f, img in read_frames(path[c], want):
            i = want[f]
            cv2.imwrite(f"{out}/{c}/{i:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            meta["frames"][i]["cam_frame"][c] = f
        print(f"  {c}: {len(os.listdir(f'{out}/{c}'))} frames")
    json.dump(meta, open(f"{out}/frames.json", "w"), indent=1)
    shutil.make_archive(out, "zip", ".", out)
    print(f"Saved {out}/ and {out}.zip ({len(ref_frames)} moments x {len(cams)} cameras) - upload the zip to Colab")


def montage(clip_dir, masks_dir, tile_w, fps_out):
    meta = json.load(open(f"{clip_dir}/frames.json"))
    cams = meta["cams"]
    cols = 3 if len(cams) > 4 else 2 if len(cams) > 1 else 1
    rows_n = -(-len(cams) // cols)
    vw = None
    found = {c: 0 for c in cams}
    still, best = None, -1
    for fm in meta["frames"]:
        i = fm["i"]; tiles = []; n_tail = 0
        for c in cams:
            p = f"{clip_dir}/{c}/{i:05d}.jpg"
            img = cv2.imread(p) if os.path.exists(p) else None
            if img is None:
                tiles.append(None); continue
            for kind, colour in (("animal", (255, 200, 0)), ("tail", (0, 0, 255))):
                mp = f"{masks_dir}/{c}/{i:05d}_{kind}.png"
                if not os.path.exists(mp):
                    continue
                m = cv2.imread(mp, 0) > 127
                if m.shape != img.shape[:2]:
                    m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                if kind == "tail":
                    img[m] = (0.45 * img[m] + 0.55 * np.array(colour)).astype(np.uint8)
                    found[c] += 1; n_tail += 1
                else:
                    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img, cnts, -1, colour, max(2, img.shape[1] // 400))
            t = cv2.resize(img, (tile_w, int(tile_w * img.shape[0] / img.shape[1])))
            cv2.rectangle(t, (0, 0), (tile_w, 30), (0, 0, 0), -1)
            cv2.putText(t, c, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(t)
        th = max(t.shape[0] for t in tiles if t is not None)
        tiles = [np.zeros((th, tile_w, 3), np.uint8) if t is None else cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                 for t in tiles]
        tiles += [np.zeros((th, tile_w, 3), np.uint8)] * (rows_n * cols - len(tiles))
        grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows_n)])
        bar = np.zeros((40, grid.shape[1], 3), np.uint8)
        cv2.putText(bar, f"t = {fm['time_s']:.3f} s   (audio-synced, {meta['fps']:.0f} fps)   red = tail (SAM3)   blue outline = body",
                    (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        frame = np.vstack([bar, grid])
        if vw is None:
            vw = cv2.VideoWriter("jump_demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (frame.shape[1], frame.shape[0]))
        vw.write(frame)
        if n_tail > best:
            still, best = frame, n_tail
    vw.release()
    cv2.imwrite("jump_demo_still.jpg", still)
    print("Tail found per camera:", found, f"of {len(meta['frames'])}")
    print(f"Saved jump_demo.mp4 ({fps_out} fps playback) and jump_demo_still.jpg (the moment with the tail in the most cameras)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match"); m.add_argument("--root", required=True)
    p = sub.add_parser("preview"); p.add_argument("--videos", nargs="+", required=True); p.add_argument("--every_s", type=float, default=2)
    c = sub.add_parser("clip"); c.add_argument("--videos", nargs="+", required=True); c.add_argument("--start", type=float, required=True)
    c.add_argument("--dur", type=float, default=2); c.add_argument("--step", type=int, default=2); c.add_argument("--max_lag_s", type=float, default=5)
    g = sub.add_parser("montage"); g.add_argument("--clip", default="jump_clip"); g.add_argument("--masks", default="jump_masks")
    g.add_argument("--tile_w", type=int, default=480); g.add_argument("--fps_out", type=int, default=15)
    a = ap.parse_args()
    if a.cmd == "match":
        match(a.root)
    elif a.cmd == "preview":
        preview(a.videos, a.every_s)
    elif a.cmd == "clip":
        clip(a.videos, a.start, a.dur, a.step, a.max_lag_s)
    else:
        montage(a.clip, a.masks, a.tile_w, a.fps_out)


if __name__ == "__main__":
    main()
