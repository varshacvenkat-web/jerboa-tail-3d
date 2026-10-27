"""
Does an existing calibration (extrinsics.json) fit a different pair of videos?

Idea: if the cameras haven't moved, any spot seen by Primary must appear in
Secondary ON its epipolar line. We find spots both cameras see (automatic
feature matching on the still background, so the videos don't need to be in
sync), then measure how far each spot lands from its line.

  ~1-3 px   -> calibration fits these videos
  10+ px    -> cameras were in a different place (or the lens/zoom changed)

Usage (Colab):
  !python test_calib_on_video.py "PRIMARY.avi" "SECONDARY.avi"
  optional:  --frame 0   (which frame to use)

Output: calib_fit_check.png
"""
import argparse
import json
import sys

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("primary")
ap.add_argument("secondary")
ap.add_argument("--frame", type=int, default=0)
ap.add_argument("--calib", default="extrinsics.json")
args = ap.parse_args()

cal = json.load(open(args.calib))
K0, D0 = np.array(cal["K0"]), np.array(cal["D0"])
K1, D1 = np.array(cal["K1"]), np.array(cal["D1"])
R, t = np.array(cal["R"]), np.array(cal["t"]).reshape(3)


def grab(path, idx):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Could not open {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Could not read frame {idx} of {path}")
    return f


def Fmat(Ka, Kb, R, t):
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return np.linalg.inv(Kb).T @ tx @ R @ np.linalg.inv(Ka)


def line_dist(F, pa, pb):
    l = (F @ np.c_[pa, np.ones(len(pa))].T).T
    return np.abs(np.sum(l * np.c_[pb, np.ones(len(pb))], 1)) / np.hypot(l[:, 0], l[:, 1]), l


fa, fb = grab(args.primary, args.frame), grab(args.secondary, args.frame)
print(f"Primary video:   {fa.shape[1]} x {fa.shape[0]}   (calibration lens centre at x={K0[0,2]:.0f}, y={K0[1,2]:.0f})")
print(f"Secondary video: {fb.shape[1]} x {fb.shape[0]}   (calibration lens centre at x={K1[0,2]:.0f}, y={K1[1,2]:.0f})")
for name, f, K in [("Primary", fa, K0), ("Secondary", fb, K1)]:
    if not (0 < K[0, 2] < f.shape[1] and 0 < K[1, 2] < f.shape[0]):
        print(f"  WARNING: {name}'s lens centre is outside this image -> different resolution/crop; calibration can't apply.")

# 1. Find spots both cameras see (SIFT matches, cleaned up by a model-free RANSAC)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))       # brighten dark videos so features show up
ga, gb = (clahe.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in (fa, fb))
sift = cv2.SIFT_create(8000)
ka, da = sift.detectAndCompute(ga, None)
kb, db = sift.detectAndCompute(gb, None)
if da is None or db is None:
    sys.exit("No features found in one of the images.")
m = cv2.BFMatcher().knnMatch(da, db, k=2)
good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
pa = np.float64([ka[g.queryIdx].pt for g in good])
pb = np.float64([kb[g.trainIdx].pt for g in good])
if len(pa) < 15:
    sys.exit(f"Only {len(pa)} matches between the two views - too few to test. Try another --frame.")
_, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 3.0, 0.999)
inl = inl.ravel().astype(bool)
pa, pb = pa[inl], pb[inl]
print(f"\nFound {len(pa)} spots seen by both cameras")
if len(pa) < 15:
    print("  (few matches - the views may be too different for automatic matching; treat result with caution)")

# 2. Measure distance from the calibration's epipolar lines (try both camera orders)
ua, ub = (cv2.undistortPoints(p.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2) for p, K, D in [(pa, K0, D0), (pb, K1, D1)])
d_as, lines = line_dist(Fmat(K0, K1, R, t), ua, ub)
ua2, ub2 = (cv2.undistortPoints(p.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2) for p, K, D in [(pb, K0, D0), (pa, K1, D1)])
d_sw, _ = line_dist(Fmat(K0, K1, R, t), ua2, ub2)
swapped = np.median(d_sw) < np.median(d_as)
d = d_sw if swapped else d_as

print(f"\nDistance of each spot from its epipolar line (calibration from {args.calib}):")
print(f"   median {np.median(d):.1f} px,  {np.mean(d < 3) * 100:.0f}% of spots within 3 px")
if swapped:
    print("   (fit better with the two videos swapped - your 'primary' may be the calibration's Secondary)")
if np.median(d) < 3:
    print("   VERDICT: calibration FITS these videos - you can triangulate with it.")
elif np.median(d) < 10:
    print("   VERDICT: borderline - cameras may have shifted slightly. Ask before relying on it.")
else:
    print("   VERDICT: calibration does NOT fit - these videos were shot with the cameras somewhere else.")

# 3. Picture: 8 spread-out spots, circles in Primary, lines in Secondary
A, B = (fb, fa) if swapped else (fa, fb)
if swapped:
    ua, ub, lines = ua2, ub2, line_dist(Fmat(K0, K1, R, t), ua2, ub2)[1]
A, B = cv2.undistort(A, K0, D0), cv2.undistort(B, K1, D1)
H, W = B.shape[:2]
cols = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255)]
pick = [0]
while len(pick) < min(8, len(ua)):
    pick.append(int(np.argmax(np.min(np.linalg.norm(ua[:, None] - ua[pick][None], axis=2), axis=1))))
for j, k in enumerate(pick):
    c = cols[j]
    cv2.circle(A, tuple(ua[k].astype(int)), 14, c, 4)
    a_, b_, c_ = lines[k]
    p1, p2 = ((0, int(-c_ / b_)), (W, int(-(c_ + a_ * W) / b_))) if abs(b_) > abs(a_) else \
             ((int(-c_ / a_), 0), (int(-(c_ + b_ * H) / a_), H))
    cv2.line(B, p1, p2, c, 3)
    cv2.circle(B, tuple(ub[k].astype(int)), 14, c, 4)
out = np.hstack([cv2.resize(A, (960, 540)), cv2.resize(B, (960, 540))])
cv2.putText(out, "PRIMARY", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
cv2.putText(out, f"SECONDARY: lines through circles = fits (median {np.median(d):.1f} px)", (980, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
cv2.imwrite("calib_fit_check.png", out)
print("\nSaved calib_fit_check.png")
