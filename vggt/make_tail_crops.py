"""
Make zoomed-in crops around the tail for a VGGT-Omega rerun (test: does more
pixels on the tail fix its tilt/length?).

Same preprocessing as Jialeng's full-frame run: undistorted, NOT brightened,
not rotated (he rotates Primary cw90 / Secondary ccw90 in his pipeline).
The crop is centred on my triangulated tail, projected into each camera.

Usage (Colab, Drive mounted):
  !python make_tail_crops.py "{PRIMARY}" "{SECONDARY}" --frame 3128 \
      --tail tail_points_3d_frame3128.csv --calib extrinsics.json

Outputs (in tail_crops/):
  zoom2_primary.png / zoom2_secondary.png    half-size crop  -> tail 2x bigger in VGGT's input
  zoom3_primary.png / zoom3_secondary.png    third-size crop -> tail 3x bigger
  full_primary.png  / full_secondary.png     uncropped, for reference
  crops.json        crop corners (x0, y0) and sizes, needed to line results up again
  crop_overview.png where the crops are
"""
import argparse
import json
import os

import cv2
import numpy as np


def grab_undistorted(path, idx, K, D):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame {idx} of {path}")
    return cv2.undistort(f, K, D)


def box_around(center, size, img_wh):
    w, h = size
    x0 = int(np.clip(round(center[0] - w / 2), 0, img_wh[0] - w))
    y0 = int(np.clip(round(center[1] - h / 2), 0, img_wh[1] - h))
    return x0, y0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("primary"); ap.add_argument("secondary")
    ap.add_argument("--frame", type=int, default=3128)
    ap.add_argument("--tail", default="tail_points_3d_frame3128.csv")
    ap.add_argument("--calib", default="extrinsics.json")
    ap.add_argument("--zooms", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--out", default="tail_crops")
    a = ap.parse_args()

    c = json.load(open(a.calib))
    K0, D0, K1, D1 = (np.array(c[k], float) for k in ("K0", "D0", "K1", "D1"))
    R, t = np.array(c["R"], float), np.array(c["t"], float).reshape(3)
    off = int(c.get("frame_offset_secondary_minus_primary", 0))
    X = np.loadtxt(a.tail, delimiter=",", skiprows=1)[:, 1:4]
    q0 = (K0 @ X.T).T; u0 = q0[:, :2] / q0[:, 2:]
    q1 = (K1 @ ((R @ X.T).T + t).T).T; u1 = q1[:, :2] / q1[:, 2:]

    img = {"primary": grab_undistorted(a.primary, a.frame, K0, D0),
           "secondary": grab_undistorted(a.secondary, a.frame + off, K1, D1)}
    tail_px = {"primary": u0, "secondary": u1}
    os.makedirs(a.out, exist_ok=True)
    meta = {"frame": a.frame, "undistorted": True, "brightened": False, "rotated": False,
            "note": "Rotate as in the full-frame run (primary cw90, secondary ccw90) before VGGT-Omega.",
            "crops": {}}
    over = {}
    for cam in ("primary", "secondary"):
        H, W = img[cam].shape[:2]
        cv2.imwrite(f"{a.out}/full_{cam}.png", img[cam])
        meta["crops"][f"full_{cam}"] = {"x0": 0, "y0": 0, "w": W, "h": H}
        ov = img[cam].copy()
        lo, hi = np.percentile(ov, [1, 99.5]); ov = np.clip((ov - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
        ctr = tail_px[cam].mean(0)
        for z in a.zooms:
            w, h = W // z, H // z
            x0, y0 = box_around(ctr, (w, h), (W, H))
            u = tail_px[cam]
            inside = (u[:, 0] >= x0) & (u[:, 0] < x0 + w) & (u[:, 1] >= y0) & (u[:, 1] < y0 + h)
            if not inside.all():
                print(f"  WARNING {cam} zoom{z}: {int((~inside).sum())} tail points fall outside the crop")
            cv2.imwrite(f"{a.out}/zoom{z}_{cam}.png", img[cam][y0:y0 + h, x0:x0 + w])
            meta["crops"][f"zoom{z}_{cam}"] = {"x0": x0, "y0": y0, "w": w, "h": h}
            cv2.rectangle(ov, (x0, y0), (x0 + w, y0 + h), (0, 255, 255) if z == 2 else (255, 0, 255), 4)
            cv2.putText(ov, f"zoom {z}x", (x0 + 10, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            print(f"  {cam:9s} zoom{z}: crop x {x0}-{x0 + w}, y {y0}-{y0 + h}  ({w}x{h})")
        for p in tail_px[cam].astype(int):
            cv2.circle(ov, tuple(p), 4, (0, 0, 255), -1)
        over[cam] = cv2.resize(ov, (960, int(960 * H / W)))
    cv2.imwrite(f"{a.out}/crop_overview.png", np.hstack([over["primary"], over["secondary"]]))
    json.dump(meta, open(f"{a.out}/crops.json", "w"), indent=2)
    print(f"Saved crops + crops.json + crop_overview.png in {a.out}/")


if __name__ == "__main__":
    main()
