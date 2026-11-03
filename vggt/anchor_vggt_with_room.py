"""
Give VGGT(-Omega) a ruler using the triangulated ROOM, then re-grade the tail.

Idea
  VGGT's depth has the right shape but the wrong size. The room (wall, floor) is
  triangulated in real mm by triangulation/room_point_cloud.py. At those same
  pixels we read VGGT's depth and fit ONE straight line:

        real mm = a * VGGT + b        (a = stretch, b = shift)

  The tail is NOT used for the fit (it is the answer key). We then apply a, b to
  VGGT's tail and compare with the triangulated tail.

Inputs
  --room     room_cloud.csv from triangulation/room_point_cloud.py (X_mm,Y_mm,Z_mm,gray)
  --bundle   VGGT export npz (depth_mm, confidence, xyz_camera_mm) for the same Primary view
  --tail     tail_points_3d.csv from triangulation/tail_3d.py (same frame as the bundle)
  --calib    extrinsics json (K0 = Primary intrinsics)
  --rotation / --orig_wh   how the Primary frame was rotated/resized for VGGT (as compare_vggt_omega.py)

Example
  python vggt/anchor_vggt_with_room.py --room room_cloud.csv \
      --bundle camera_a_per_pixel_bundle.npz \
      --tail results/frame3128/tail_points_3d_frame3128.csv \
      --calib calibration/extrinsics_20260731.json --rotation cw90
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_vggt_omega import to_model_pixels, to_primary_axes   # noqa: E402
from vggt_tail_compare import bilinear                             # noqa: E402


def robust_line(x, y, iters=5, k=3.0):
    """Fit y = a*x + b, dropping outliers (> k * MAD) a few times. Returns a, b, kept mask."""
    keep = np.ones(len(x), bool)
    for _ in range(iters):
        a, b = np.polyfit(x[keep], y[keep], 1)
        r = y - (a * x + b)
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) * 1.4826 + 1e-9
        new = np.abs(r) < k * mad
        if new.sum() < 10 or (new == keep).all():
            break
        keep = new
    return a, b, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--tail", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--rotation", default="cw90", choices=["cw90", "ccw90", "none"])
    ap.add_argument("--orig_wh", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--min_conf", type=float, default=0.0, help="ignore room pixels VGGT is less sure about")
    ap.add_argument("--tail_gap_px", type=float, default=20, help="skip room points this close to the tail")
    ap.add_argument("--out", default="vggt_ruler_from_room.png")
    a = ap.parse_args()
    if os.path.exists(a.out):
        os.remove(a.out)          # never leave an old figure behind that looks like a new result

    K0 = np.array(json.load(open(a.calib))["K0"], float)
    room = np.loadtxt(a.room, delimiter=",", skiprows=1)[:, :3]
    tail = np.loadtxt(a.tail, delimiter=",", skiprows=1)[:, 1:4]
    bnd = np.load(a.bundle)
    dmm, conf, xyz = bnd["depth_mm"], bnd["confidence"], bnd["xyz_camera_mm"]
    h_in, w_in = dmm.shape
    W, H = a.orig_wh
    smp = lambda img, p: bilinear(img if img.ndim == 3 else img[..., None], p[:, 0], p[:, 1])

    def pix(X):
        q = (K0 @ X.T).T
        return to_model_pixels(q[:, :2] / q[:, 2:], a.rotation, W, H, w_in, h_in)

    # ---- room points -> VGGT pixels
    up_t = pix(tail)
    up_r = pix(room)
    inside = (up_r[:, 0] >= 0) & (up_r[:, 0] <= w_in - 1) & (up_r[:, 1] >= 0) & (up_r[:, 1] <= h_in - 1)
    near_tail = np.min(np.linalg.norm(up_r[:, None] - up_t[None], axis=2), axis=1) < a.tail_gap_px
    ok = inside & ~near_tail
    Zr, ur = room[ok, 2], up_r[ok]
    dr, cr = smp(dmm, ur)[:, 0], smp(conf, ur)[:, 0]
    good = np.isfinite(dr) & (dr > 0) & (cr >= a.min_conf)
    Zr, dr, ur = Zr[good], dr[good], ur[good]
    print(f"Room points: {len(room)} total, {len(Zr)} usable inside VGGT's view "
          f"({int((inside & near_tail).sum())} skipped for being next to the tail)")
    if len(Zr) < 4:
        sys.exit("Too few room points inside VGGT's view to fit a ruler (need at least 4).")
    few = len(Zr) < 15

    # ---- fit the ruler on the room
    if few:      # hand-clicked points: trust every one, but show each so a bad click can be spotted
        A, B = np.polyfit(dr, Zr, 1); kept = np.ones(len(Zr), bool)
    else:
        A, B, kept = robust_line(dr, Zr)
    res = Zr[kept] - (A * dr[kept] + B)
    print(f"\nRuler: real mm = {A:.4f} x VGGT + {B:+.0f}   (fit on {kept.sum()} room points, "
          f"{(~kept).sum()} outliers dropped)")
    print(f"  Room error before ruler: median |VGGT - true| {np.median(np.abs(dr - Zr)):.0f} mm")
    print(f"  Room error after ruler:  median {np.median(np.abs(res)):.0f} mm")

    # honest check: predict each room point from a ruler fitted WITHOUT it
    if few:
        loo = np.array([Zr[i] - np.polyval(np.polyfit(np.delete(dr, i), np.delete(Zr, i), 1), dr[i])
                        for i in range(len(Zr))])
        print(f"  Leave-one-out room error: median {np.median(np.abs(loo)):.0f} mm "
              f"(each point predicted by a ruler fitted on the others)")
        print(f"\n  {'point':>5s}{'true (mm)':>11s}{'VGGT (mm)':>11s}{'after ruler':>13s}{'left out':>10s}")
        for i in range(len(Zr)):
            print(f"  {i + 1:5d}{Zr[i]:11.0f}{dr[i]:11.0f}{A * dr[i] + B - Zr[i]:+13.0f}{-loo[i]:+10.0f}")
        print("  (last two columns = error in mm; one point much worse than the rest = probably a wrong click)")
    else:
        idx = np.arange(len(Zr)); tr, te = idx % 2 == 0, idx % 2 == 1
        A2, B2, _ = robust_line(dr[tr], Zr[tr])
        print(f"  Held-out room half:      median {np.median(np.abs(Zr[te] - (A2 * dr[te] + B2))):.0f} mm "
              f"(ruler fit on the other half)")
    rc = np.corrcoef(dr[kept], Zr[kept])[0, 1]
    print(f"  Room agreement (VGGT vs true depth, correlation): {rc:+.2f}   (want close to +1)")
    if rc < 0.7 or not 0.3 < A < 3:
        print("  WARNING: VGGT and the room points don't line up (low correlation or odd stretch a).")
        print("  The ruler is not trustworthy: check room_matches.png for wrong matches, and that the")
        print("  room cloud and the VGGT export come from the same camera and calibration.")
    print(f"  Room points inside VGGT's view: {inside.mean() * 100:.0f}% "
          f"(low = many room points project outside the image -> bad matches)")

    # ---- apply to the tail (never used in the fit)
    Z = tail[:, 2]
    dt = smp(dmm, up_t)[:, 0]
    fixed = A * dt + B
    S = np.median(Zr / dr)                 # simpler ruler: one stretch only (b = 0), steadier with few points
    scaled = S * dt
    Xv = to_primary_axes(smp(xyz, up_t), a.rotation)
    Xv_fixed = Xv * (fixed / dt)[:, None]
    L = lambda P: np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    print(f"\nTail ({len(Z)} points), compared with my triangulated tail:")
    Xv_scaled = Xv * S
    print(f"  (stretch-only ruler: real mm = {S:.4f} x VGGT, from the same room points)")
    print(f"  {'':22s}{'raw VGGT':>10s}{'+ ruler a,b':>13s}{'+ stretch':>11s}{'triangulated':>14s}")
    def row(name, f, sign=False):
        fmt = "+.0f" if sign else ".0f"
        vals = [f(dt), f(fixed), f(scaled), f(Z)]
        print(f"  {name:22s}" + "".join(format(format(v, fmt), f">{w}") for v, w in zip(vals, (10, 13, 11, 14))))
    row("median depth (mm)", np.median)
    row("median |error| (mm)", lambda v: np.median(np.abs(v - Z)))
    row("worst |error| (mm)", lambda v: np.abs(v - Z).max())
    row("base->tip depth change", lambda v: v[-1] - v[0], sign=True)
    print(f"  {'tail length (mm)':22s}{L(Xv):10.0f}{L(Xv_fixed):13.0f}{L(Xv_scaled):11.0f}{L(tail):14.0f}")
    print("  The ruler fixes size errors shared by the whole picture; what is left is the tail's own error.")

    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    xs = np.linspace(min(dr.min(), dt.min()), max(dr.max(), dt.max()), 50)
    ax[0].scatter(dr[kept], Zr[kept], s=6, alpha=0.5, label="room points (used for ruler)")
    ax[0].scatter(dr[~kept], Zr[~kept], s=6, c="lightgray", label="room outliers (dropped)")
    ax[0].plot(xs, A * xs + B, "k-", label=f"ruler: mm = {A:.3f}·VGGT {B:+.0f}")
    ax[0].scatter(dt, Z, s=30, c="red", marker="*", label="my tail (NOT used in fit)")
    ax[0].set_xlabel("VGGT depth (mm)"); ax[0].set_ylabel("triangulated depth (mm)")
    ax[0].set_title("Building the ruler from the room"); ax[0].legend(fontsize=8)
    ax[1].plot(Z, "o-", label="my triangulated tail")
    ax[1].plot(dt, "s--", alpha=0.6, label="raw VGGT")
    ax[1].plot(fixed, "^-", label="VGGT + room ruler (a, b)")
    ax[1].plot(scaled, "v-", label="VGGT + stretch only")
    ax[1].set_xlabel("tail point (base -> tip)"); ax[1].set_ylabel("depth from Primary (mm)")
    ax[1].set_title(f"Tail depth: error {np.median(np.abs(dt - Z)):.0f} -> {np.median(np.abs(fixed - Z)):.0f} mm, "
                    f"length {L(Xv_fixed):.0f} vs {L(tail):.0f} mm"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(a.out, dpi=110)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
