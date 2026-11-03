"""
Grade a VGGT(-Omega) per-pixel depth export against the stereo-triangulated tail.

Inputs
  --bundle   camera_a_per_pixel_bundle.npz  (needs depth_mm, confidence, xyz_camera_mm)
  --tail     tail_points_3d.csv from triangulation/tail_3d.py (same frame!)
  --calib    extrinsics json (K0 = Primary intrinsics)
  --image    camera_a_model_input.png (the exact image VGGT saw, for the figure)
  --rotation how the Primary frame was rotated before VGGT: cw90 | ccw90 | none
  --orig_wh  size of the undistorted Primary frame before rotation/resizing (default 1920 1080)

How
  1. Project the triangulated tail into the undistorted Primary image (K0).
  2. Apply the same rotation + resize used for the VGGT input -> tail pixels in the depth map.
  3. Read VGGT depth / 3D point / confidence at those pixels (bilinear).
  4. Compare: depth error (mm), depth trend along the tail (correlation), tail-vs-wall gap,
     error after one global scale fix, tail length.

Example (Jialeng's frame 3128 export):
  python vggt/compare_vggt_omega.py --bundle camera_a_per_pixel_bundle.npz \
      --tail results/frame3128/tail_points_3d_frame3128.csv \
      --calib calibration/extrinsics_20260731.json --image camera_a_model_input.png --rotation cw90
"""
import argparse
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vggt_tail_compare import bilinear, side_offsets   # noqa: E402


def to_model_pixels(uv, rotation, W, H, w_in, h_in):
    """Undistorted full-res pixels -> pixels of the (rotated, resized) VGGT input."""
    if rotation == "cw90":        # cv2.ROTATE_90_CLOCKWISE: (x, y) -> (H-1-y, x); image becomes H x W
        x, y, rw, rh = H - 1 - uv[:, 1], uv[:, 0], H, W
    elif rotation == "ccw90":     # (x, y) -> (y, W-1-x)
        x, y, rw, rh = uv[:, 1], W - 1 - uv[:, 0], H, W
    else:
        x, y, rw, rh = uv[:, 0], uv[:, 1], W, H
    return np.c_[x * w_in / rw, y * h_in / rh]


def to_primary_axes(xyz, rotation):
    """VGGT camera-frame XYZ of the rotated camera -> unrotated Primary axes."""
    if rotation == "cw90":
        return np.c_[xyz[:, 1], -xyz[:, 0], xyz[:, 2]]
    if rotation == "ccw90":
        return np.c_[-xyz[:, 1], xyz[:, 0], xyz[:, 2]]
    return xyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--tail", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--image", default=None)
    ap.add_argument("--rotation", default="cw90", choices=["cw90", "ccw90", "none"])
    ap.add_argument("--orig_wh", type=int, nargs=2, default=[1920, 1080],
                    help="size of the (undistorted) image VGGT was given, before rotation; for a crop: the crop size")
    ap.add_argument("--crop_xy", type=float, nargs=2, default=[0, 0],
                    help="top-left corner of the crop in the undistorted full Primary frame (0 0 = no crop)")
    ap.add_argument("--wall_px", type=float, default=15, help="how far beside the tail to sample the wall")
    ap.add_argument("--out", default="vggt_omega_vs_triangulation.png")
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    K0 = np.array(json.load(open(a.calib))["K0"], float)
    X = np.loadtxt(a.tail, delimiter=",", skiprows=1)[:, 1:4]
    b = np.load(a.bundle)
    dmm, conf, xyz = b["depth_mm"], b["confidence"], b["xyz_camera_mm"]
    h_in, w_in = dmm.shape
    W, H = a.orig_wh

    q = (K0 @ X.T).T
    uvr = to_model_pixels(q[:, :2] / q[:, 2:] - np.array(a.crop_xy), a.rotation, W, H, w_in, h_in)
    smp = lambda img, p: bilinear(img if img.ndim == 3 else img[..., None], p[:, 0], p[:, 1])
    d = smp(dmm, uvr)[:, 0]
    Xv = to_primary_axes(smp(xyz, uvr), a.rotation)
    ct = smp(conf, uvr)[:, 0]
    l, r = side_offsets(uvr, a.wall_px)
    wall = np.median(np.c_[smp(dmm, l)[:, 0], smp(dmm, r)[:, 0]], axis=1)
    Z = X[:, 2]
    L = lambda P: np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    s = np.median(Z) / np.median(d)
    corr = np.corrcoef(d, Z)[0, 1]

    print(f"Tail points: {len(X)}   (triangulated length {L(X):.0f} mm)")
    print(f"Depth error (VGGT - triangulated): median {np.median(d - Z):+.0f} mm "
          f"({np.median(d) / np.median(Z) * 100 - 100:+.0f}%)")
    print(f"Depth trend along tail: VGGT {d[-1] - d[0]:+.0f} mm vs triangulated {Z[-1] - Z[0]:+.0f} mm, corr {corr:+.2f}")
    print(f"Tail in front of wall ({a.wall_px:.0f} px beside): {np.median(wall - d):+.0f} mm "
          f"({np.median(wall - d) * s:+.0f} mm after scale fix)")
    print(f"After one global scale fix (x{s:.3f}): median |depth err| {np.median(np.abs(d * s - Z)):.0f} mm, "
          f"worst {np.abs(d * s - Z).max():.0f} mm")
    print(f"Tail length: VGGT {L(Xv):.0f} mm ({L(Xv) * s:.0f} after scale fix) vs triangulated {L(X):.0f} mm")
    # scale-free shape checks: a uniform scale (any ruler) cannot change these
    tilt_v, tilt_t = (d[-1] - d[0]) / np.median(d), (Z[-1] - Z[0]) / np.median(Z)
    len_v, len_t = L(Xv) / np.median(d), L(X) / np.median(Z)
    print(f"Scale-free tilt (base->tip depth change / depth): VGGT {tilt_v * 100:+.1f}% vs triangulated "
          f"{tilt_t * 100:+.1f}%  -> {tilt_v / tilt_t:.1f}x")
    print(f"Scale-free length (length / depth): VGGT {len_v * 100:.1f}% vs triangulated {len_t * 100:.1f}% "
          f"-> {len_v / len_t:.1f}x   (1.0x = right shape)")
    print(f"Confidence: on tail {np.median(ct):.2f}, on wall beside {np.median(smp(conf, l)[:, 0]):.2f}, "
          f"whole image {np.median(conf):.2f}")

    u, v = uvr[:, 0], uvr[:, 1]
    x0, x1 = max(int(u.min()) - 40, 0), int(u.max()) + 40
    y0, y1 = max(int(v.min()) - 40, 0), int(v.max()) + 40
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    if a.image:
        ax[0].imshow(cv2.imread(a.image)[:, :, ::-1][y0:y1, x0:x1])
    ax[0].plot(u - x0, v - y0, "r.-", ms=4); ax[0].set_title("VGGT input (Primary) + my triangulated tail")
    crop = dmm[y0:y1, x0:x1]; lo, hi = np.percentile(crop, [2, 98])
    im = ax[1].imshow(crop, cmap="turbo", vmin=lo, vmax=hi); ax[1].plot(u - x0, v - y0, "w.", ms=3)
    ax[1].set_title("VGGT depth (mm)"); plt.colorbar(im, ax=ax[1], fraction=0.046)
    im = ax[2].imshow(conf[y0:y1, x0:x1], cmap="magma"); ax[2].plot(u - x0, v - y0, "c.", ms=3)
    ax[2].set_title("VGGT confidence"); plt.colorbar(im, ax=ax[2], fraction=0.046)
    ax[3].plot(Z, "o-", label="my triangulated tail"); ax[3].plot(d, "s-", label="VGGT tail")
    ax[3].plot(wall, "x--", label=f"VGGT wall ({a.wall_px:.0f} px beside)")
    ax[3].set_xlabel("tail point (base -> tip)"); ax[3].set_ylabel("depth from Primary (mm)"); ax[3].legend()
    ax[3].set_title("Depth along the tail")
    for x_ in ax[:3]: x_.axis("off")
    fig.suptitle(f"{a.title}VGGT vs my triangulated tail: depth error median {np.median(d - Z):+.0f} mm, "
                 f"length {L(Xv):.0f} vs {L(X):.0f} mm, shape corr {corr:+.2f}")
    plt.tight_layout(); plt.savefig(a.out, dpi=110)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
