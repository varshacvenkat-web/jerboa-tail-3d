"""
CoTracker3 (baseline) vs TrackDeform3D on the same rope clip.

Run from inside trackDeform3D-core-tracking/, AFTER dlo_tracking.py has run
with the length constraint ON:
    python cotracker_vs_trackdeform.py --td3d_dir output/dlo/chunk_1/clip_0

What it does
  1. Loads frames 0-299 of the rope video (clip 0), the depth, and camera K.
  2. Takes TrackDeform3D's frame-0 beads, projects them into the image, and
     gives those SAME pixels to CoTracker3 as its starting dots (fair start).
  3. CoTracker3 follows each dot in 2D. Each dot is lifted to 3D with the
     depth camera, so both methods are measured in mm.
  4. For each neighbouring pair (bead i -> i+1) it tracks the gap length over
     time, as % change from frame 0. A real rope can't stretch, so a good
     tracker stays near 0%.

Outputs (in ./comparison/):
  edge_length_comparison.png   the slide figure
  cotracker_rope.mp4           CoTracker3's dots drawn on the video
  printed summary              mean / max % gap change for each method
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--chunk_dir", default="input_data/dlo/chunk_1")
ap.add_argument("--calib", default="input_data/dlo/calibration/transform_ee_cam_world.npz")
ap.add_argument("--td3d_dir", default="output/dlo/chunk_1/clip_0")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n_frames", type=int, default=300)   # clip 0 = frames 0-299 at 30 fps
ap.add_argument("--scale", type=float, default=0.5)    # downscale video for GPU memory
a = ap.parse_args()

out = Path("comparison")
out.mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", device, "(switch Colab to a GPU runtime if this says cpu)")

# ---------- 1. Load data ----------
rgbd = np.load(Path(a.chunk_dir) / "rgbd.npz")
color = rgbd["color"][a.start:a.start + a.n_frames]          # (T,H,W,3) BGR
depth = rgbd["depth"][a.start:a.start + a.n_frames]          # (T,H,W) mm
K = np.load(a.calib)["K"]
fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
T, H, W = depth.shape
print(f"Loaded {T} frames at {W}x{H}")

td = np.load(Path(a.td3d_dir) / "3d_keypoints.npz")
td_kp = td["full"][:T]                                       # (T,N,3) mm, camera frame
edges = td["edge_connection"].astype(int)                    # (N-1, 2)
N = td_kp.shape[1]

# ---------- 2. Same starting points: project TrackDeform3D's frame-0 beads ----------
X0 = td_kp[0]
u0 = fx * X0[:, 0] / X0[:, 2] + cx
v0 = fy * X0[:, 1] / X0[:, 2] + cy
print(f"Using TrackDeform3D's {N} frame-0 beads as CoTracker3's starting dots")

# ---------- 3. Run CoTracker3 (offline model: sees the whole clip) ----------
small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), None, fx=a.scale, fy=a.scale) for f in color]
video = torch.from_numpy(np.stack(small)).permute(0, 3, 1, 2)[None].float().to(device)  # (1,T,3,h,w)
queries = torch.tensor([[0, u * a.scale, v * a.scale] for u, v in zip(u0, v0)],
                       dtype=torch.float32, device=device)[None]                       # (1,N,3)

model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device)
with torch.no_grad():
    tracks, vis = model(video, queries=queries)
tracks = tracks[0].cpu().numpy() / a.scale   # (T,N,2) full-res pixels
vis = vis[0].cpu().numpy() > 0.5             # (T,N)

# ---------- 4. Lift CoTracker3's 2D dots to 3D with the depth camera ----------
def lift(t, u, v, r=3):
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < W and 0 <= vi < H):
        return np.full(3, np.nan)
    patch = depth[t, max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1].astype(float)
    patch = patch[patch > 0]
    if patch.size == 0:
        return np.full(3, np.nan)
    z = np.median(patch)
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])

ct_kp = np.array([[lift(t, *tracks[t, n]) for n in range(N)] for t in range(T)])  # (T,N,3)

# ---------- 5. Gap lengths over time, as % change from frame 0 ----------
def gap_change(kp):
    L = np.linalg.norm(kp[:, edges[:, 0]] - kp[:, edges[:, 1]], axis=2)  # (T, N-1)
    return 100 * (L - L[0]) / L[0]

td_pct, ct_pct = gap_change(td_kp), gap_change(ct_kp)
for name, p in [("TrackDeform3D", td_pct), ("CoTracker3   ", ct_pct)]:
    print(f"{name}: mean |gap change| = {np.nanmean(np.abs(p)):5.1f}%   "
          f"worst = {np.nanmax(np.abs(p)):6.1f}%")
print(f"CoTracker3 dots marked hidden: {100 * (1 - vis.mean()):.1f}% of dot-frames")

# ---------- 6. Slide figure ----------
t_sec = np.arange(T) / 30.0
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, p, title in [(axes[0], ct_pct, "CoTracker3 (baseline)"), (axes[1], td_pct, "TrackDeform3D")]:
    for e in range(p.shape[1]):
        ax.plot(t_sec, p[:, e], lw=1, alpha=0.7)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"{title}: mean |change| {np.nanmean(np.abs(p)):.1f}%")
    ax.set_xlabel("time (s)")
axes[0].set_ylabel("gap between neighbouring points\n(% change from frame 0)")
lim = np.nanpercentile(np.abs(ct_pct), 99) * 1.1 if np.isfinite(ct_pct).any() else 50
axes[0].set_ylim(-lim, lim)
fig.suptitle("Same rope, same starting points: does the spacing stay constant? (one line per gap)")
fig.tight_layout()
fig.savefig(out / "edge_length_comparison.png", dpi=150)
print("Saved", out / "edge_length_comparison.png")

# ---------- 7. Video of CoTracker3's dots ----------
vw = cv2.VideoWriter(str(out / "cotracker_rope.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
for t in range(T):
    f = color[t].copy()
    for n in range(N):
        u, v = tracks[t, n]
        cv2.circle(f, (int(u), int(v)), 6, (0, 255, 0) if vis[t, n] else (0, 0, 255), -1)
    for i, j in edges:
        cv2.line(f, tuple(tracks[t, i].astype(int)), tuple(tracks[t, j].astype(int)), (255, 255, 0), 1)
    vw.write(f)
vw.release()
print("Saved", out / "cotracker_rope.mp4", "(green = visible, red = CoTracker3 thinks hidden)")
