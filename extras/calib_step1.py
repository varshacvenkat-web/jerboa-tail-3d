"""
Step 1 of the jerboa point-cloud plan: load Yeheng's calibration, undistort one
frame from each camera, and (once extrinsics are available) draw epipolar lines
to check the calibration.

Run on your Mac (the clicking window doesn't work in Colab):
  cd ~/jerboa && source .venv/bin/activate

  # A. Undistort + show both views (works now)
  python calib_step1.py --video0 Jump_Real/PrimaryCamera_11152023_1454_000000.avi \
                        --video1 Jump_Real/SecondaryCamera_202311152023_1454_000000.avi --frame 100

  # B. Epipolar check (once you have extrinsics R, t)
  python calib_step1.py --video0 ... --video1 ... --frame 100 --extrinsics extrinsics.json
      -> click a few tail points in camera 0; their lines are drawn on camera 1.
         If calibration is right, each line passes through the same tail spot.

extrinsics.json format (camera 1 relative to camera 0, t in mm):
  {"R": [[r11,r12,r13],[r21,r22,r23],[r31,r32,r33]], "t": [tx, ty, tz]}
  meaning: a 3D point X in camera-0 coordinates is at R @ X + t in camera-1 coordinates.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---- Intrinsics from Yeheng (Slack, Oct 7). Camera 0 assumed = Prime, camera 1 = Secondary.
K0 = np.array([[10311.6219527332, 0.0, 877.1478977138],
               [0.0, 10298.8422675047, 452.3843035432],
               [0.0, 0.0, 1.0]])
D0 = np.array([0.0356678026, 1.6322559837, 0.0018841069, -0.0033196379])   # k1 k2 p1 p2
K1 = np.array([[10457.1276889668, 0.0, 1106.6298009248],
               [0.0, 10452.8110494807, 384.8127349220],
               [0.0, 0.0, 1.0]])
D1 = np.array([-0.0152722348, 5.7896666516, 0.0002320246, 0.0055844535])
W, H = 1920, 1080


def grab(video, idx):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame {idx} from {video}")
    return f


def fov_deg(K):
    return (np.degrees(2 * np.arctan(W / 2 / K[0, 0])), np.degrees(2 * np.arctan(H / 2 / K[1, 1])))


def load_extrinsics(path):
    d = json.loads(Path(path).read_text())
    R, t = np.array(d["R"], float), np.array(d["t"], float).reshape(3)
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-3):
        raise SystemExit("R is not a valid rotation matrix; check the file")
    return R, t


def fundamental(K0, K1, R, t):
    """F such that x1^T F x0 = 0 for matching pixels on the UNDISTORTED images."""
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return np.linalg.inv(K1).T @ tx @ R @ np.linalg.inv(K0)


def draw_line(img, l, color):
    a, b, c = l
    if abs(b) > 1e-9:
        p1, p2 = (0, int(-c / b)), (W, int(-(c + a * W) / b))
    else:
        p1, p2 = (int(-c / a), 0), (int(-c / a), H)
    cv2.line(img, p1, p2, color, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video0", required=True, help="camera 0 (Prime) video")
    ap.add_argument("--video1", required=True, help="camera 1 (Secondary) video")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--extrinsics", help="JSON with R and t (camera 1 relative to camera 0)")
    ap.add_argument("--n_points", type=int, default=4)
    a = ap.parse_args()

    for name, K in [("camera 0", K0), ("camera 1", K1)]:
        h, v = fov_deg(K)
        print(f"{name}: field of view about {h:.1f} deg wide x {v:.1f} deg tall (very zoomed)")

    f0, f1 = grab(a.video0, a.frame), grab(a.video1, a.frame)
    u0, u1 = cv2.undistort(f0, K0, D0), cv2.undistort(f1, K1, D1)
    cv2.imwrite("undistorted_cam0.png", u0)
    cv2.imwrite("undistorted_cam1.png", u1)
    print("Saved undistorted_cam0.png / undistorted_cam1.png (lens bending removed)")

    if not a.extrinsics:
        print("\nNo --extrinsics given, so stopping before the epipolar check.")
        return

    R, t = load_extrinsics(a.extrinsics)
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print(f"\nCamera 1 is rotated {angle:.1f} deg from camera 0 (biplanar should be roughly 90), "
          f"{np.linalg.norm(t):.0f} mm away")
    F = fundamental(K0, K1, R, t)

    plt.figure(figsize=(14, 8))
    plt.imshow(cv2.cvtColor(u0, cv2.COLOR_BGR2RGB))
    plt.title(f"Camera 0: click {a.n_points} points ON THE TAIL, then wait")
    pts = np.array(plt.ginput(a.n_points, timeout=0))
    plt.close()

    vis0, vis1 = u0.copy(), u1.copy()
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
    for i, (x, y) in enumerate(pts):
        col = colors[i % len(colors)]
        cv2.circle(vis0, (int(x), int(y)), 12, col, -1)
        draw_line(vis1, F @ np.array([x, y, 1.0]), col)
    both = np.hstack([cv2.resize(vis0, (W // 2, H // 2)), cv2.resize(vis1, (W // 2, H // 2))])
    cv2.imwrite("epipolar_check.png", both)
    print("Saved epipolar_check.png: each colored line on the right should pass through "
          "the same-colored tail spot you clicked on the left.")


if __name__ == "__main__":
    main()
