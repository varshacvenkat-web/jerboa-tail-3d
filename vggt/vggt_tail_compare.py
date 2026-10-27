"""
Run VGGT on one frame (both cameras) and grade its TAIL against triangulation.

Needs (in /content): extrinsics.json, tail_3d.py, and tail_points_3d.csv from
    tail_3d.run(PRIMARY, SECONDARY, frame=F)     <- same frame F as here!
and the VGGT code:  !git clone -q https://github.com/facebookresearch/vggt.git
GPU runtime required (Runtime > Change runtime type > T4 GPU).

Use:
    import vggt_tail_compare as V
    V.run(PRIMARY, SECONDARY, frame=3128)

Steps
  1. Same undistorted + brightened frames tail_3d.py showed you -> VGGT (both views).
  2. VGGT gives a 3D point for every pixel, in its own units, with Primary as origin.
  3. Put VGGT into mm using something it was never told: the true distance
     between the two cameras (from your calibration) vs. the distance VGGT predicts.
  4. Find your tail pixels (project the triangulated tail into Primary) and read
     VGGT's 3D point there.
  5. Compare: per-point error (mm), depth error, tail length, VGGT's confidence on the tail.
"""
import json
import sys

import os

import cv2
import numpy as np

# tail_3d.py lives in ../triangulation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "triangulation"))

VGGT_W = 518            # VGGT works on ~518-px-wide images (sizes must be multiples of 14)


# ------------------------------------------------------------------ pure geometry (testable without a GPU)
def bilinear(img, u, v):
    """Sample img (H,W,C) at float pixel coords."""
    H, W = img.shape[:2]
    u = np.clip(u, 0, W - 1.001); v = np.clip(v, 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    f = lambda a, b: img[b, a].reshape(len(u), -1)
    return (f(u0, v0) * (1 - du) * (1 - dv) + f(u0 + 1, v0) * du * (1 - dv)
            + f(u0, v0 + 1) * (1 - du) * dv + f(u0 + 1, v0 + 1) * du * dv)


def rot_angle_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def compare(world0, conf0, E1, X_tri, P0, R_cal, t_cal, full_wh):
    """
    world0: (h,w,3) VGGT points for the Primary view, VGGT units, Primary = origin
    conf0 : (h,w)   VGGT confidence for the Primary view
    E1    : (3,4)   VGGT's predicted Secondary extrinsic [R|t] (camera-from-world)
    X_tri : (N,3)   triangulated tail, mm, Primary coords
    P0    : (3,4)   Primary projection matrix (undistorted pixels)
    """
    h, w = world0.shape[:2]
    W, H = full_wh
    # scale: true camera spacing / VGGT's camera spacing
    C_cal = -R_cal.T @ t_cal
    C_vg = -E1[:, :3].T @ E1[:, 3]
    scale = np.linalg.norm(C_cal) / np.linalg.norm(C_vg)
    rot_err = rot_angle_deg(R_cal, E1[:, :3])
    # tail pixels in Primary (full res) -> VGGT res
    q = (P0 @ np.c_[X_tri, np.ones(len(X_tri))].T).T
    uv = q[:, :2] / q[:, 2:]
    u, v = uv[:, 0] * w / W, uv[:, 1] * h / H
    X_vg = bilinear(world0, u, v) * scale
    c_tail = bilinear(conf0[..., None], u, v)[:, 0]
    err3d = np.linalg.norm(X_vg - X_tri, axis=1)
    dz = X_vg[:, 2] - X_tri[:, 2]
    L = lambda X: np.linalg.norm(np.diff(X, axis=0), axis=1).sum()
    # best case: if we also let VGGT's tail be shifted/rotated/scaled onto ours (shape-only error)
    mu_a, mu_b = X_vg.mean(0), X_tri.mean(0)
    A, B = X_vg - mu_a, X_tri - mu_b
    U, S, Vt = np.linalg.svd(B.T @ A)
    Dm = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rb = U @ Dm @ Vt
    sb = (S * np.diag(Dm)).sum() / (A ** 2).sum()
    shape_err = np.linalg.norm((sb * (Rb @ A.T)).T + mu_b - X_tri, axis=1)
    return dict(scale=scale, rot_err=rot_err, uv=uv, X_vg=X_vg, conf_tail=c_tail,
                conf_all=np.median(conf0), err3d=err3d, dz=dz, len_vg=L(X_vg), len_tri=L(X_tri),
                shape_err=shape_err, baseline_mm=np.linalg.norm(C_cal))


# ------------------------------------------------------------------ Colab run
def run(primary, secondary, frame, calib="extrinsics.json", tail_csv="tail_points_3d.csv", vggt_dir="/content/vggt"):
    import torch
    import matplotlib
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    sys.path.insert(0, vggt_dir)
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    import tail_3d as T

    if not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime > Change runtime type > T4 GPU, then rerun everything.")
    cal = T.load_cal(calib)
    c = json.load(open(calib))
    R_cal, t_cal = np.array(c["R"], float), np.array(c["t"], float).reshape(3)
    X_tri = np.loadtxt(tail_csv, delimiter=",", skiprows=1)[:, 1:4]
    print(f"Triangulated tail: {len(X_tri)} points from {tail_csv} (make sure it's frame {frame}!)")

    # 1. same images you clicked on
    im0 = T.view(primary, frame, cal["K0"], cal["D0"])
    im1 = T.view(secondary, frame + cal["offset"], cal["K1"], cal["D1"])
    H, W = im0.shape
    h = int(round(H * VGGT_W / W / 14)) * 14
    batch = np.stack([cv2.resize(cv2.cvtColor(im, cv2.COLOR_GRAY2RGB), (VGGT_W, h), interpolation=cv2.INTER_AREA)
                      for im in (im0, im1)]).astype(np.float32) / 255.0
    images = torch.from_numpy(batch).permute(0, 3, 1, 2).cuda()        # (2,3,h,518), Primary first = origin

    # 2. VGGT
    print("Loading VGGT (first time downloads ~5 GB)...")
    model = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
        pred = model(images)
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    world = pred["world_points"][0].float().cpu().numpy()                 # (2,h,518,3)
    conf = pred["world_points_conf"][0].float().cpu().numpy()             # (2,h,518)
    E1 = extr[0, 1].float().cpu().numpy()                                 # Secondary [R|t]

    # 3-5. compare
    r = compare(world[0], conf[0], E1, X_tri, cal["P0"], R_cal, t_cal, (W, H))
    print(f"\nVGGT's camera layout: Secondary rotation off by {r['rot_err']:.2f} deg "
          f"(Jialeng found 2.57 deg); scale set from the {r['baseline_mm']:.0f} mm camera spacing")
    print(f"\nTAIL, VGGT vs triangulation ({len(X_tri)} points):")
    print(f"  3D error per point : median {np.median(r['err3d']):.0f} mm, worst {r['err3d'].max():.0f} mm")
    print(f"  depth (z) error    : median {np.median(r['dz']):+.0f} mm  (+ = VGGT puts the tail farther away)")
    print(f"  tail length        : VGGT {r['len_vg']:.0f} mm vs triangulated {r['len_tri']:.0f} mm")
    print(f"  shape-only error   : median {np.median(r['shape_err']):.0f} mm (after best shift/rotate/scale)")
    print(f"  VGGT confidence    : tail {np.median(r['conf_tail']):.2f} vs whole image {r['conf_all']:.2f} "
          f"(much lower on tail = VGGT is unsure / may be ignoring it)")

    np.savetxt("vggt_vs_triangulation.csv",
               np.c_[np.arange(len(X_tri)), X_tri, r["X_vg"], r["err3d"], r["conf_tail"]], delimiter=",",
               header="idx,tri_X,tri_Y,tri_Z,vggt_X,vggt_Y,vggt_Z,err_mm,vggt_conf", comments="", fmt="%.2f")

    # pictures
    fig = plt.figure(figsize=(16, 9))
    depth0 = world[0][..., 2] * r["scale"]
    lo, hi = np.percentile(depth0, [2, 98])
    ax = fig.add_subplot(2, 3, 1); ax.imshow(batch[0]); ax.set_title("Primary (what VGGT saw)")
    ax.plot(r["uv"][:, 0] * VGGT_W / W, r["uv"][:, 1] * h / H, "r.-", ms=3); ax.axis("off")
    ax = fig.add_subplot(2, 3, 2); im = ax.imshow(depth0, cmap="turbo", vmin=lo, vmax=hi)
    ax.set_title("VGGT depth (mm)"); ax.axis("off"); plt.colorbar(im, ax=ax, fraction=0.03)
    ax = fig.add_subplot(2, 3, 3); im = ax.imshow(conf[0], cmap="magma"); ax.set_title("VGGT confidence")
    ax.plot(r["uv"][:, 0] * VGGT_W / W, r["uv"][:, 1] * h / H, "c.-", ms=3); ax.axis("off"); plt.colorbar(im, ax=ax, fraction=0.03)
    ax = fig.add_subplot(2, 3, 4)
    ax.plot(X_tri[:, 2], "o-", label="triangulated"); ax.plot(r["X_vg"][:, 2], "s-", label="VGGT")
    ax.set_xlabel("tail point (base -> tip)"); ax.set_ylabel("depth z (mm)"); ax.legend(); ax.set_title("Depth along the tail")
    ax = fig.add_subplot(2, 3, 5); ax.bar(range(len(X_tri)), r["err3d"]); ax.set_xlabel("tail point")
    ax.set_ylabel("VGGT 3D error (mm)"); ax.set_title("Error per tail point")
    ax = fig.add_subplot(2, 3, 6, projection="3d")
    ax.plot(X_tri[:, 0], X_tri[:, 2], -X_tri[:, 1], "o-", label="triangulated")
    ax.plot(r["X_vg"][:, 0], r["X_vg"][:, 2], -r["X_vg"][:, 1], "s-", label="VGGT")
    ax.set_xlabel("x"); ax.set_ylabel("z depth"); ax.set_zlabel("up"); ax.legend(); ax.set_title("Tail in 3D (mm)")
    fig.suptitle(f"Frame {frame}: VGGT vs triangulated tail - median error {np.median(r['err3d']):.0f} mm, "
                 f"length {r['len_vg']:.0f} vs {r['len_tri']:.0f} mm")
    plt.tight_layout(); plt.savefig("vggt_tail_compare.png", dpi=110); plt.close()
    display(Image("vggt_tail_compare.png"))
    print("Saved vggt_tail_compare.png, vggt_vs_triangulation.csv")
    return r


# ================================================================== CROP MODE
# VGGT shrinks each image to 518 px wide, so a full 1920-px frame makes the tail ~1 px thick.
# Here we crop a square around the tail in each view, so the tail is many pixels wide for VGGT.
# We do NOT use VGGT's camera guess (it failed with 2 views). Instead we ask:
#   (a) does VGGT's depth show the tail as something in FRONT of the background?
#   (b) is VGGT's depth along the tail shaped like the triangulated tail?
# VGGT has no mm scale, so one scale factor is fitted (median tail depth = triangulated);
# this makes the test about SHAPE of the depth along the tail, not absolute distance.

def crop_box(uv, W, H, grow=2.0, min_side=256):
    lo, hi = uv.min(0), uv.max(0)
    side = int(max(min_side, max(hi - lo) * grow + 100))
    side = min(side, W, H)
    cx, cy = (lo + hi) / 2
    x0 = int(np.clip(cx - side / 2, 0, W - side)); y0 = int(np.clip(cy - side / 2, 0, H - side))
    return x0, y0, side


def side_offsets(uv, px):
    """Points px pixels to the left/right of the tail centreline (perpendicular)."""
    d = np.gradient(uv, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    return uv + px * n, uv - px * n


def crop_metrics(depth, uv, Z_tri, side_px):
    """depth: VGGT depth map of the crop; uv: tail pixels in that map; Z_tri: triangulated depth (mm)."""
    d_tail = bilinear(depth[..., None], uv[:, 0], uv[:, 1])[:, 0]
    l, r = side_offsets(uv, side_px)
    d_bg = np.minimum(bilinear(depth[..., None], l[:, 0], l[:, 1])[:, 0],
                      bilinear(depth[..., None], r[:, 0], r[:, 1])[:, 0])   # nearer side = background beside tail
    s = np.median(Z_tri) / np.median(d_tail)                                # VGGT units -> mm (shape test only)
    tail_mm, bg_mm = d_tail * s, d_bg * s
    corr = np.corrcoef(tail_mm, Z_tri)[0, 1] if np.std(tail_mm) > 1e-9 else 0.0
    return dict(scale=s, tail_mm=tail_mm, bg_mm=bg_mm, err=tail_mm - Z_tri,
                in_front_mm=np.median(bg_mm - tail_mm), corr=corr,
                range_vg=np.ptp(tail_mm), range_tri=np.ptp(Z_tri))


def run_crop(primary, secondary, frame, calib="extrinsics.json", tail_csv="tail_points_3d.csv",
             vggt_dir="/content/vggt", grow=2.0):
    import torch
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    sys.path.insert(0, vggt_dir)
    from vggt.models.vggt import VGGT
    import tail_3d as T

    if not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime > Change runtime type > T4 GPU, then rerun everything.")
    cal = T.load_cal(calib)
    X_tri = np.loadtxt(tail_csv, delimiter=",", skiprows=1)[:, 1:4]
    im0 = T.view(primary, frame, cal["K0"], cal["D0"])
    im1 = T.view(secondary, frame + cal["offset"], cal["K1"], cal["D1"])
    H, W = im0.shape
    proj = lambda P: (lambda q: q[:, :2] / q[:, 2:])((P @ np.c_[X_tri, np.ones(len(X_tri))].T).T)
    uv0, uv1 = proj(cal["P0"]), proj(cal["P1"])
    boxes = [crop_box(uv0, W, H, grow), crop_box(uv1, W, H, grow)]
    crops = []
    for im, (x0, y0, s) in zip((im0, im1), boxes):
        c = cv2.resize(im[y0:y0 + s, x0:x0 + s], (VGGT_W, VGGT_W), interpolation=cv2.INTER_AREA)
        crops.append(cv2.cvtColor(c, cv2.COLOR_GRAY2RGB))
    x0, y0, s0 = boxes[0]
    f = VGGT_W / s0
    uvc = (uv0 - [x0, y0]) * f                                  # tail pixels inside the Primary crop
    tail_width_px = 4 * f                                       # ~4 px tail at full res
    print(f"Primary crop: {s0} px square -> tail is ~{tail_width_px:.0f} px wide for VGGT "
          f"(full frame gave ~{4 * VGGT_W / W:.1f} px)")

    batch = np.stack(crops).astype(np.float32) / 255.0
    images = torch.from_numpy(batch).permute(0, 3, 1, 2).cuda()
    print("Loading VGGT...")
    model = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        pred = model(images)
    depth = pred["depth"][0, 0, ..., 0].float().cpu().numpy()          # Primary crop depth
    dconf = pred["depth_conf"][0, 0].float().cpu().numpy()

    side_px = max(6, 3 * tail_width_px)
    m = crop_metrics(depth, uvc, X_tri[:, 2], side_px)
    c_tail = np.median(bilinear(dconf[..., None], uvc[:, 0], uvc[:, 1])[:, 0])
    print(f"\nCROPPED VGGT vs triangulated tail (frame {frame}, {len(X_tri)} points)")
    print(f"  (VGGT scaled so its median tail depth = triangulated; this tests SHAPE, not distance)")
    print(f"  Tail in front of background? VGGT says {m['in_front_mm']:+.0f} mm "
          f"(~0 = tail blended into the wall)")
    print(f"  Depth change base->tip   : VGGT {m['range_vg']:.0f} mm vs triangulated {m['range_tri']:.0f} mm")
    print(f"  Depth error along tail   : median |err| {np.median(np.abs(m['err'])):.0f} mm, "
          f"worst {np.abs(m['err']).max():.0f} mm")
    print(f"  Shape agreement (corr.)  : {m['corr']:+.2f}  (+1 = same trend, 0 = unrelated)")
    print(f"  VGGT confidence          : tail {c_tail:.2f} vs crop {np.median(dconf):.2f} (1.00 = lowest possible)")

    np.savetxt("vggt_crop_vs_triangulation.csv",
               np.c_[np.arange(len(X_tri)), X_tri[:, 2], m["tail_mm"], m["bg_mm"], m["err"]], delimiter=",",
               header="idx,tri_Z,vggt_Z_scaled,vggt_background_beside_Z,err_mm", comments="", fmt="%.2f")
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    ax[0].imshow(crops[0]); ax[0].plot(uvc[:, 0], uvc[:, 1], "r.-", ms=3); ax[0].set_title("Primary crop (VGGT input)")
    lo, hi = np.percentile(depth, [2, 98])
    im = ax[1].imshow(depth, cmap="turbo", vmin=lo, vmax=hi); ax[1].plot(uvc[:, 0], uvc[:, 1], "w.", ms=2)
    ax[1].set_title("VGGT depth (is the tail visible?)"); plt.colorbar(im, ax=ax[1], fraction=0.046)
    im = ax[2].imshow(dconf, cmap="magma"); ax[2].plot(uvc[:, 0], uvc[:, 1], "c.", ms=2)
    ax[2].set_title("VGGT confidence"); plt.colorbar(im, ax=ax[2], fraction=0.046)
    ax[3].plot(X_tri[:, 2], "o-", label="triangulated tail"); ax[3].plot(m["tail_mm"], "s-", label="VGGT tail (scaled)")
    ax[3].plot(m["bg_mm"], "x--", label="VGGT background beside tail")
    ax[3].set_xlabel("tail point (base -> tip)"); ax[3].set_ylabel("depth z (mm)"); ax[3].legend()
    ax[3].set_title("Depth along the tail")
    for a in ax[:3]: a.axis("off")
    fig.suptitle(f"Frame {frame}, cropped VGGT: tail {m['in_front_mm']:+.0f} mm in front of background, "
                 f"shape corr {m['corr']:+.2f}")
    plt.tight_layout(); plt.savefig("vggt_crop_compare.png", dpi=110); plt.close()
    display(Image("vggt_crop_compare.png"))
    print("Saved vggt_crop_compare.png, vggt_crop_vs_triangulation.csv")
    return m
