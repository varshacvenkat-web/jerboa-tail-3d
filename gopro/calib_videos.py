"""
Calibrate the cameras of ONE take from the board waved at the start of its videos (20261206_JerbJump style:
"calibration data at the beginning of almost every video"). The same files then go to jump_demo.py clip,
so calibration and jump come from the same recording: the cameras can't have moved in between.

  cd ~/Downloads/20261206_JerbJump
  python3 ~/Downloads/calib_videos.py --videos GP6/GX01....MP4 GP7/... GP8/... GP9/... GP10/... --cal_end 30
     --cal_start/--cal_end: seconds of the video where the board is shown (look at jump_preview.jpg)
     --board big|small|auto (auto tries both on a few frames)

If the corner errors look uneven between cameras (moving board + a few frames of sync error), run
  refine_sync_videos.py --cache <the boardviews_*.pkl printed below>, then this again (it reuses everything).

Writes calibration.json (same format as calibrate.py, used by tail_3d_take.py) and calib_report.txt.
Then:  jump_demo.py clip ... (same --videos)  ->  SAM3 in Colab  ->
       python3 ~/Downloads/tail_3d_take.py --masks jump_masks --calib calibration.json
"""
import argparse
import json
import os
import pickle
import sys

import cv2
import numpy as np

import calibrate as C
from jump_demo import cam_of, video_info
from sync_audio import audio, envelope, solve_all_pairs


def pick_board(path, fps, t0, t1, n=12):
    want = set(np.linspace(t0 * fps, t1 * fps, n).astype(int))
    dets = {k: C.make_detector(k) for k in C.BOARDS}
    hits = {k: 0 for k in C.BOARDS}
    for f, img in C.read_frames(path, want):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for k, (_, det) in dets.items():
            hits[k] += C.find_corners(g, k, det) is not None
    print(f"  board check on {n} frames of {cam_of(path)}: {hits}")
    if max(hits.values()) == 0:
        sys.exit("No board found in the calibration seconds - check --cal_start/--cal_end against jump_preview.jpg.")
    return max(hits, key=hits.get)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True, help="one video per camera, same take; folder name = camera")
    ap.add_argument("--cal_start", type=float, default=0.0)
    ap.add_argument("--cal_end", type=float, default=30.0)
    ap.add_argument("--samples", type=int, default=150, help="moments to look at within the calibration seconds")
    ap.add_argument("--board", default="auto", choices=["auto", "big", "small"])
    ap.add_argument("--origin", default=None, help="camera at (0,0,0); default = first video's camera")
    ap.add_argument("--max_lag_s", type=float, default=5)
    a = ap.parse_args()

    cams = [cam_of(p) for p in a.videos]
    path = dict(zip(cams, a.videos))
    ref = cams[0]
    fps = video_info(a.videos[0])["fps"]

    old = json.load(open("sync_jump.json")) if os.path.exists("sync_jump.json") else {}
    if old.get("refined") and old.get("videos") == path:
        offset_frames = old["offset_frames"]
        print("[0] Using the board-refined sync from sync_jump.json (refine_sync_videos.py):")
        for c in cams:
            print(f"  {c:8s} {offset_frames[c]:+.1f} frames after {ref}")
    else:
        print(f"[0] Audio sync of {len(cams)} cameras ({fps:.2f} fps)...")
        A = {c: audio(path[c]) for c in cams}
        E = {c: envelope(x) for c, x in A.items()}
        offs, used = solve_all_pairs(A, E, cams, ref, a.max_lag_s, fps)
        offset_frames = {c: float(offs[c]) * fps for c in cams}
        for c in cams:
            print(f"  {c:8s} starts {offs[c]:+.3f} s ({offset_frames[c]:+.1f} frames) after {ref}"
                  + ("   <- weak audio match" if c != ref and used[c] < 2 else ""))
        json.dump(dict(reference=ref, fps=fps, offset_frames=offset_frames, videos=path), open("sync_jump.json", "w"), indent=2)

    board = a.board if a.board != "auto" else pick_board(path[ref], fps, a.cal_start, a.cal_end)
    print(f"  using the {board} board ({C.BOARDS[board]['square']:g} mm squares)")

    key = "_".join(os.path.splitext(os.path.basename(path[c]))[0] for c in cams)
    cache = f"boardviews_{key}_{board}_{a.cal_start:g}-{a.cal_end:g}_{a.samples}.pkl"
    if os.path.exists(cache):
        views, size = pickle.load(open(cache, "rb")); print(f"  board detections loaded from {cache}")
    else:
        _, det = C.make_detector(board)
        moments = np.linspace(a.cal_start * fps, a.cal_end * fps, a.samples).astype(int)
        found = {int(fr): {} for fr in moments}
        size = None
        for c in cams:
            cam_to_ref = {int(round(fr - offset_frames[c])): int(fr) for fr in moments}
            n = 0
            for f, img in C.read_frames(path[c], cam_to_ref):
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                size = size or g.shape[::-1]
                r = C.find_corners(g, board, det)
                if r is not None:
                    found[cam_to_ref[f]][c] = r; n += 1
                print(f"\r  {c}: frame {f}, board found {n} times        ", end="", flush=True)
            print()
        views = [dict(take="jump", board=board, frame=fr, obs=obs) for fr, obs in found.items() if obs]
        pickle.dump((views, size), open(cache, "wb"))

    print(f"  (board-detection cache: {cache})")
    print(f"\nImage size {size}. Board views per camera:", {c: sum(c in v["obs"] for v in views) for c in cams})
    pairs = {}
    for v in views:
        cs = sorted(v["obs"])
        for i, x in enumerate(cs):
            for y in cs[i + 1:]:
                pairs[(x, y)] = pairs.get((x, y), 0) + 1
    print("Moments where two cameras saw the board together:", ", ".join(f"{x}+{y}: {n}" for (x, y), n in sorted(pairs.items())) or "none")

    print("\n[1] Lenses (intrinsics):")
    intr = C.calibrate_intrinsics(views, cams, size)
    origin = a.origin or ref
    if origin not in intr:
        sys.exit(f"{origin} has no lens calibration (saw the board too rarely) - pick another --origin.")

    print("\n[2] First guess of camera positions:")
    T, s0 = C.initial_extrinsics(views, intr, origin, False)
    print(f"  placed: {sorted(T)}")
    missing = [c for c in cams if c not in T]
    if missing:
        print(f"  NOT placed (never saw the board together with a placed camera): {missing}")

    print("\n[3] Bundle adjustment:")
    Tc, s, per_cam, (use, bposes) = C.bundle_adjust(views, intr, T, s0, origin, False)
    C.shared_moment_report(use, bposes, intr, Tc)
    for c, e in per_cam.items():
        print(f"  {c}: median corner error {e:.2f} px")

    sq = C.BOARDS[board]["square"]
    d = C.triangulate_check(views, intr, Tc, board)
    check = (f"{board}-board neighbouring corners triangulated {np.median(d):.2f} mm apart (should be {sq:.2f}; "
             f"{len(d)} pairs, middle 80%: {np.percentile(d, 10):.2f}-{np.percentile(d, 90):.2f})" if len(d)
             else "no board view seen by 2+ placed cameras - can't run the mm check")
    print("\n[4] Check:\n  " + check)

    out = dict(reference=origin, sync_reference=ref, image_size=list(size), units="mm",
               small_board_square_mm=C.BOARDS["small"]["square"], offset_frames=offset_frames,
               videos=path, calibration_seconds=[a.cal_start, a.cal_end],
               note="X_cam = R @ X_ref + t  (ref = reference camera's frame)", cameras={})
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
        f.write(check + "\n")
    print("\nSaved calibration.json and calib_report.txt")


if __name__ == "__main__":
    main()
