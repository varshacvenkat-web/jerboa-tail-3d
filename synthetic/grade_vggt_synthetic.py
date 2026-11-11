"""
Step 2 on Jialeng's synthetic RGB-D jerboa: how good is VGGT(-Omega) depth on the tail,
when the answer key is perfect?

Same scorecard as the real frame 3128:
  - background ruler: one stretch number fitted on BACKGROUND pixels only (true depth / VGGT depth),
    never on the tail
  - tail depth error after the ruler (mm), along the true tail centreline (visible part only)
  - base->tip lean: VGGT vs truth (mm), after the ruler
  - tail length from VGGT depth along the true 2D centreline, vs true length
Also checks that VGGT's model_input lines up with the rendered RGB, so a resize/crop mismatch
can't silently corrupt the result.

Expected VGGT output layout (one folder per frame, per camera):
  <vggt_dir>/<frame:06d>/<camera>/per_pixel_bundle.npz   (needs 'depth'; optional 'confidence')
  <vggt_dir>/<frame:06d>/<camera>/model_input.png
Usage:
  python synthetic/grade_vggt_synthetic.py --seq <sequence dir> --vggt <vggt dir> [--camera camera_a]
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image


def bilinear(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001); y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = x - x0, y - y0
    return ((1 - ax) * (1 - ay) * img[y0, x0] + ax * (1 - ay) * img[y0, x0 + 1]
            + (1 - ax) * ay * img[y0 + 1, x0] + ax * ay * img[y0 + 1, x0 + 1])


def load_cams(seq):
    return {c["name"]: {k: np.array(c[k], float) for k in ("K", "D", "R", "t")}
            for c in json.load(open(os.path.join(seq, "cameras.json")))}


def grade_frame(seq, vdir, f, cam, C, rng):
    b = np.load(f"{vdir}/{f:06d}/{cam}/per_pixel_bundle.npz")
    dv = b["depth"].astype(float)
    if dv.ndim == 3: dv = dv[..., 0]
    h_in, w_in = dv.shape
    rgb = np.array(Image.open(f"{seq}/views/{cam}/rgb/{f:06d}.png").convert("L"), float)
    H, W = rgb.shape
    sx, sy = w_in / W, h_in / H                       # rendered pixel -> VGGT pixel (plain resize)
    # line-up check: model_input should look like the rendered image resized
    mi_path = f"{vdir}/{f:06d}/{cam}/model_input.png"
    lineup = np.nan
    if os.path.exists(mi_path):
        mi = np.array(Image.open(mi_path).convert("L"), float)
        rs = cv2.resize(rgb, (mi.shape[1], mi.shape[0]), interpolation=cv2.INTER_AREA)
        lineup = float(np.corrcoef(rs.ravel(), mi.ravel())[0, 1])
    gt_depth = np.load(f"{seq}/views/{cam}/depth_mm/{f:06d}.npy").astype(float)
    tail = np.array(Image.open(f"{seq}/views/{cam}/tail_mask/{f:06d}.png")) > 0
    animal = np.array(Image.open(f"{seq}/views/{cam}/animal_mask/{f:06d}.png")) > 0

    # ---- background ruler: one stretch, background pixels only (away from the animal)
    bg = ~cv2.dilate(animal.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & np.isfinite(gt_depth)
    ys, xs = np.nonzero(bg)
    pick = rng.choice(len(xs), min(5000, len(xs)), replace=False)
    xs, ys = xs[pick], ys[pick]
    vb = bilinear(dv, (xs + 0.5) * sx - 0.5, (ys + 0.5) * sy - 0.5)
    gb = gt_depth[ys, xs]
    ok = np.isfinite(vb) & (vb > 0) & np.isfinite(gb)
    if ok.sum() < 50:
        return None
    S = np.median(gb[ok] / vb[ok])
    bg_err = np.median(np.abs(S * vb[ok] - gb[ok]))

    # ---- tail: true centreline (2D in the rendered image), visible points only
    uv = np.load(f"{seq}/views/{cam}/keypoints2d/{f:06d}.npz")["tail_centerline"].astype(float)
    X = np.load(f"{seq}/gt/tail_centerlines/{f:06d}.npy").astype(float)
    Xc = (C["R"] @ X.T).T + C["t"]                    # true tail in this camera's frame
    ui = np.clip(np.round(uv).astype(int), 0, [W - 1, H - 1])
    vis = tail[ui[:, 1], ui[:, 0]]
    # nearest pixel (not blended): the tail is only a few px wide, blending would mix in the wall
    mx = np.clip(np.floor((uv[:, 0] + 0.5) * sx).astype(int), 0, w_in - 1)
    my = np.clip(np.floor((uv[:, 1] + 0.5) * sy).astype(int), 0, h_in - 1)
    d_raw = dv[my, mx]
    vis &= np.isfinite(d_raw)
    if vis.sum() < 4:
        return None
    d_tail = S * d_raw
    z_true = Xc[:, 2]
    # rays through the (undistorted) centreline pixels -> VGGT tail in 3D
    und = cv2.undistortPoints(uv.reshape(-1, 1, 2), C["K"], C["D"], P=C["K"])[:, 0]
    rays = np.c_[(und - C["K"][:2, 2]) / np.diag(C["K"])[:2], np.ones(len(und))]
    Pv, Pt = rays * d_tail[:, None], Xc
    L = lambda P: np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    v = np.where(vis)[0]
    seg = v[np.r_[True, np.diff(v) == 1]]             # longest contiguous visible stretch for length / lean
    runs = np.split(v, np.where(np.diff(v) != 1)[0] + 1)
    run = max(runs, key=len)
    return dict(frame=f, S=float(S), bg_err=float(bg_err), lineup=lineup,
                n_vis=int(vis.sum()),
                tail_err=float(np.median(np.abs(d_tail[vis] - z_true[vis]))),
                tail_worst=float(np.abs(d_tail[vis] - z_true[vis]).max()),
                lean_vggt=float(d_tail[run[-1]] - d_tail[run[0]]), lean_true=float(z_true[run[-1]] - z_true[run[0]]),
                len_vggt=float(L(Pv[run])), len_true=float(L(Pt[run])),
                corr=float(np.corrcoef(d_tail[vis], z_true[vis])[0, 1]) if np.ptp(z_true[vis]) > 1 else np.nan,
                d_tail=d_tail, z_true=z_true, vis=vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--vggt", required=True)
    ap.add_argument("--camera", default="camera_a")
    ap.add_argument("--out", default="vggt_synthetic")
    a = ap.parse_args()
    cams = load_cams(a.seq)
    rng = np.random.default_rng(0)
    frames = sorted(int(x) for x in os.listdir(a.vggt) if x.isdigit())
    res = [r for f in frames if (r := grade_frame(a.seq, a.vggt, f, a.camera, cams[a.camera], rng))]
    if not res:
        raise SystemExit("No frames graded - check the folder layout (see the top of this file).")
    bad = [r["frame"] for r in res if np.isfinite(r["lineup"]) and r["lineup"] < 0.9]
    if bad:
        print(f"WARNING: model_input doesn't line up with the rendered image (corr < 0.9) in frames {bad}: "
              f"VGGT may have cropped/padded, so pixel positions would be off.")
    print(f"{a.camera}: {len(res)} frames.  Ruler = one stretch per frame, fitted on background pixels only.")
    print(f"  {'frame':>5} {'ruler':>7} {'bg err':>7} {'tail err':>9} {'worst':>6} {'lean VGGT':>10} {'true':>6} "
          f"{'length VGGT':>12} {'true':>6}")
    for r in res:
        print(f"  {r['frame']:5d} {r['S']:7.3f} {r['bg_err']:5.0f}mm {r['tail_err']:7.0f}mm {r['tail_worst']:5.0f} "
              f"{r['lean_vggt']:+9.0f}mm {r['lean_true']:+5.0f} {r['len_vggt']:10.0f}mm {r['len_true']:5.0f}")
    med = lambda k: np.median([r[k] for r in res])
    print(f"\n  ALL: background error {med('bg_err'):.0f} mm | tail error {med('tail_err'):.0f} mm "
          f"(worst {max(r['tail_worst'] for r in res):.0f}) | |lean| VGGT {np.median([abs(r['lean_vggt']) for r in res]):.0f} mm "
          f"vs true {np.median([abs(r['lean_true']) for r in res]):.0f} mm | length "
          f"{np.median([r['len_vggt'] / r['len_true'] for r in res]):.2f}x true")
    print("  (Same meaning as frame 3128: if the tail error is much bigger than the background error, or the lean/length")
    print("   are too big, VGGT has a tail-specific problem even on clean images.)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    fr = [r["frame"] for r in res]
    ax[0].plot(fr, [r["bg_err"] for r in res], "o-", label="background (after ruler)")
    ax[0].plot(fr, [r["tail_err"] for r in res], "s-", label="tail (after ruler)")
    ax[0].set_xlabel("frame"); ax[0].set_ylabel("median depth error (mm)"); ax[0].legend(); ax[0].set_title("Depth error")
    ax[1].plot(fr, [r["lean_true"] for r in res], "k-", label="true")
    ax[1].plot(fr, [r["lean_vggt"] for r in res], "o-", label="VGGT + ruler")
    ax[1].set_xlabel("frame"); ax[1].set_ylabel("base->tip depth change (mm)"); ax[1].legend(); ax[1].set_title("Lean")
    ax[2].plot(fr, [r["len_true"] for r in res], "k-", label="true")
    ax[2].plot(fr, [r["len_vggt"] for r in res], "o-", label="VGGT + ruler")
    ax[2].set_xlabel("frame"); ax[2].set_ylabel("visible tail length (mm)"); ax[2].legend(); ax[2].set_title("Length")
    plt.suptitle(f"VGGT on synthetic jerboa ({a.camera}), graded against perfect depth")
    plt.tight_layout(); plt.savefig(f"{a.out}_{a.camera}.png", dpi=110)
    json.dump([{k: v for k, v in r.items() if k not in ("d_tail", "z_true", "vis")} for r in res],
              open(f"{a.out}_{a.camera}.json", "w"), indent=1)
    print(f"Saved {a.out}_{a.camera}.png / .json")


if __name__ == "__main__":
    main()
