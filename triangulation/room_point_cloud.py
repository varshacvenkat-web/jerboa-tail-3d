"""
Static ROOM point cloud from two calibrated cameras (triangulation).

Why the room first: it doesn't move, so the two videos don't need to be in
sync. The jerboa (moving) comes next, once we know the frame sync.

Steps
  1. Background: median of ~40 frames per camera -> the jerboa disappears,
     only the still room is left.
  2. Brighten (CLAHE) - the July 31 videos are very dark.
  3. Find distinctive spots (SIFT) in both backgrounds.
  4. Match them USING the calibration: a spot in Primary may only match a spot
     in Secondary that lies on its epipolar line (within 2 px).
  5. Triangulate each match -> (x, y, z) in mm, Primary's coordinates.
     z = depth = distance straight out from Primary.
  6. Keep only points that re-project onto both images within 2 px.

Usage (Colab):
  !python room_point_cloud.py "PRIMARY.avi" "SECONDARY.avi"
Needs extrinsics.json in the current folder.

Outputs: room_cloud.ply (open in MeshLab / CloudCompare / Open3D),
         room_cloud.csv, room_cloud.png, room_matches.png
"""
import argparse
import json
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("primary")
ap.add_argument("secondary")
ap.add_argument("--calib", default="extrinsics.json")
ap.add_argument("--n_bg", type=int, default=40, help="frames used for the median background")
ap.add_argument("--max_feat", type=int, default=12000)
ap.add_argument("--epi_px", type=float, default=2.0, help="max distance from epipolar line")
args = ap.parse_args()

cal = json.load(open(args.calib))
K0, D0 = np.array(cal["K0"], float), np.array(cal["D0"], float)
K1, D1 = np.array(cal["K1"], float), np.array(cal["D1"], float)
R, t = np.array(cal["R"], float), np.array(cal["t"], float).reshape(3)


def background(path, n):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Could not open {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        sys.exit(f"Could not read frames from {path}")
    print(f"  {path.split('/')[-1]}: {total} frames, median of {len(frames)}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


print("1. Building still backgrounds (jerboa removed)...")
bg0, bg1 = background(args.primary, args.n_bg), background(args.secondary, args.n_bg)
# undistort the images so straight lines stay straight and K alone describes the lens
u0, u1 = cv2.undistort(bg0, K0, D0), cv2.undistort(bg1, K1, D1)

print("2-3. Brightening and finding spots...")
def brighten(img):
    # stretch the dark range to full 0-255, then local contrast boost
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    img = np.clip((img.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(img)

g0, g1 = brighten(u0), brighten(u1)
cv2.imwrite("bright_backgrounds.png", np.hstack([cv2.resize(g0, (960, 540)), cv2.resize(g1, (960, 540))]))
# low contrast threshold = keep faint spots too (the videos are dark)
sift = cv2.SIFT_create(args.max_feat, contrastThreshold=0.01, edgeThreshold=15)
k0, d0 = sift.detectAndCompute(g0, None)
k1, d1 = sift.detectAndCompute(g1, None)
if d0 is None or d1 is None:
    sys.exit("No features found.")
p0 = np.float64([k.pt for k in k0])
p1 = np.float64([k.pt for k in k1])
d0, d1 = d0.astype(np.float32), d1.astype(np.float32)
print(f"   {len(p0)} spots in Primary, {len(p1)} in Secondary")

tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
F = np.linalg.inv(K1).T @ tx @ R @ np.linalg.inv(K0)

# ---- Safety check: does the calibration fit THIS video? (same test as test_calib_on_video.py)
# Match WITHOUT using the calibration, then ask how far those matches sit from the calibration's lines.
m = cv2.BFMatcher().knnMatch(d0, d1, k=2)
gm = [x for x, y in (z for z in m if len(z) == 2) if x.distance < 0.7 * y.distance]
if len(gm) >= 15:
    qa = np.float64([p0[g.queryIdx] for g in gm]); qb = np.float64([p1[g.trainIdx] for g in gm])
    _, inl = cv2.findFundamentalMat(qa, qb, cv2.FM_RANSAC, 3.0, 0.999)
    qa, qb = qa[inl.ravel() == 1], qb[inl.ravel() == 1]
    l = (np.c_[qa, np.ones(len(qa))] @ F.T)
    dists = np.abs(np.sum(l * np.c_[qb, np.ones(len(qb))], 1)) / np.hypot(l[:, 0], l[:, 1])
    fit = np.median(dists)
    print(f"   Calibration fit check: {len(qa)} independent matches, median {fit:.1f} px from the "
          f"calibration's lines, {np.mean(dists < 3)*100:.0f}% within 3 px (under ~3 px = fits)")
    va, vb = cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR), cv2.cvtColor(g1, cv2.COLOR_GRAY2BGR)
    for j in range(min(30, len(qa))):
        c = tuple(int(v) for v in np.random.default_rng(j).integers(60, 255, 3))
        cv2.circle(va, tuple(qa[j].astype(int)), 12, c, 3); cv2.circle(vb, tuple(qb[j].astype(int)), 12, c, 3)
    cv2.imwrite("fitcheck_matches.png", np.hstack([cv2.resize(va, (960, 540)), cv2.resize(vb, (960, 540))]))
    if len(qa) < 40:
        print("   INCONCLUSIVE: too few independent matches to judge (dark / very different views).")
        print("   Look at fitcheck_matches.png: if same-colour circles are NOT on the same object, the")
        print("   matches are wrong and this number means nothing. Continuing anyway - check results.")
    elif fit > 5:
        sys.exit("   STOP: calibration does not fit this video (cameras moved?). Point cloud would be garbage.")
else:
    print("   (too few independent matches to run the fit check - double-check with test_calib_on_video.py)")

# ---- 4. Epipolar-guided matching
h1 = np.c_[p1, np.ones(len(p1))]
n1sq = (d1 ** 2).sum(1)
pairs = []
for s in range(0, len(p0), 400):
    pa = np.c_[p0[s:s + 400], np.ones(len(p0[s:s + 400]))]
    L = pa @ F.T                                                        # epipolar lines in Secondary
    dist = np.abs(L @ h1.T) / np.hypot(L[:, :1], L[:, 1:2])             # (chunk, N1) px from line
    dd = (d0[s:s + 400] ** 2).sum(1)[:, None] + n1sq[None] - 2 * d0[s:s + 400] @ d1.T
    dd[dist > args.epi_px] = np.inf                                      # only candidates ON the line
    order = np.argsort(dd, axis=1)[:, :2]
    for r in range(len(pa)):
        b, sb = dd[r, order[r, 0]], dd[r, order[r, 1]]
        if np.isfinite(b) and (not np.isfinite(sb) or b < 0.8 ** 2 * sb):
            pairs.append((s + r, order[r, 0]))
if len(pairs) < 10:
    sys.exit(f"Only {len(pairs)} matches on epipolar lines - calibration probably doesn't fit these videos "
             f"(run test_calib_on_video.py).")
# one-to-one: if several Primary spots picked the same Secondary spot, keep none of them
pairs = np.array(pairs)
uniq, cnt = np.unique(pairs[:, 1], return_counts=True)
pairs = pairs[np.isin(pairs[:, 1], uniq[cnt == 1])]
a, b = p0[pairs[:, 0]], p1[pairs[:, 1]]
print(f"4. {len(a)} matches that sit on their epipolar line")

# ---- 5. Triangulate
P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
P1 = K1 @ np.hstack([R, t.reshape(3, 1)])
Xh = cv2.triangulatePoints(P0, P1, a.T, b.T)
X = (Xh[:3] / Xh[3]).T                                                  # mm, Primary coords

# ---- 6. Keep points in front of both cameras that re-project accurately
def reproj(P, X, px):
    q = (P @ np.c_[X, np.ones(len(X))].T).T
    return np.linalg.norm(q[:, :2] / q[:, 2:] - px, axis=1), q[:, 2]

e0, z0 = reproj(P0, X, a)
e1, z1 = reproj(P1, X, b)
keep = (z0 > 0) & (z1 > 0) & (e0 < 2) & (e1 < 2)
X, a, b = X[keep], a[keep], b[keep]
gray = g0[a[:, 1].astype(int).clip(0, g0.shape[0] - 1), a[:, 0].astype(int).clip(0, g0.shape[1] - 1)]
print(f"5-6. {len(X)} good 3D points (re-project within 2 px on both images)")
if len(X) == 0:
    sys.exit("No points survived.")
depth = X[:, 2]
print(f"\n   Depth (distance from Primary): median {np.median(depth)/1000:.2f} m, "
      f"range {np.percentile(depth, 2)/1000:.2f} - {np.percentile(depth, 98)/1000:.2f} m")
print(f"   (the calibration board was ~3.55 m away; the arena should be in that ballpark)")

# ---- Save
np.savetxt("room_cloud.csv", np.c_[X, gray], delimiter=",", header="X_mm,Y_mm,Z_mm,gray", comments="", fmt="%.2f")
with open("room_cloud.ply", "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for (x, y, z), g in zip(X, gray):
        f.write(f"{x:.2f} {y:.2f} {z:.2f} {g} {g} {g}\n")

fig = plt.figure(figsize=(15, 5))
views = [("seen from Primary", 90, -90), ("from above", 0, -90), ("3D view", 20, -60)]
for i, (title, el, az) in enumerate(views):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    ax.scatter(X[:, 0], X[:, 2], -X[:, 1], c=depth, cmap="viridis_r", s=3)
    ax.set_xlabel("x right (mm)"); ax.set_ylabel("z depth (mm)"); ax.set_zlabel("up (mm)")
    ax.view_init(elev=el, azim=az); ax.set_title(title)
fig.suptitle(f"Room point cloud: {len(X)} triangulated points (colour = depth)")
plt.tight_layout(); plt.savefig("room_cloud.png", dpi=120)

vis0, vis1 = cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR), cv2.cvtColor(g1, cv2.COLOR_GRAY2BGR)
rng = np.random.default_rng(0)
for j in rng.choice(len(a), min(40, len(a)), replace=False):
    c = tuple(int(v) for v in rng.integers(60, 255, 3))
    cv2.circle(vis0, tuple(a[j].astype(int)), 10, c, 3)
    cv2.circle(vis1, tuple(b[j].astype(int)), 10, c, 3)
both = np.hstack([cv2.resize(vis0, (960, 540)), cv2.resize(vis1, (960, 540))])
cv2.putText(both, "same colour = same spot in both cameras", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
cv2.imwrite("room_matches.png", both)
print("\nSaved room_cloud.ply, room_cloud.csv, room_cloud.png, room_matches.png")
