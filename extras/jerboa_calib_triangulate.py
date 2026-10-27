"""
First 3D tail points from the jerboa biplanar videos.

What it does
  1. Reads the calibration files from CamConfig2:
       cal01_xypts.csv          ball pixel positions in camera 1 (assumed Prime)
       cal02_xypts.csv          ball pixel positions in camera 2 (assumed Secondary)
       CalibrationLocation.csv  real 3D ball positions (same ball order)
  2. Solves each camera's position + focal length (approximate: principal point
     at image centre, no lens distortion; only 4 balls, so treat as a first pass).
  3. Reports reprojection error and the angle between the two cameras
     (should be roughly 90 degrees for a biplanar setup).
  4. Optional: grabs the same frame from the Prime and Secondary jump videos,
     lets you click points along the tail (base -> tip) in each view, and
     triangulates them to 3D, printing segment lengths.

Usage
  pip install opencv-python numpy scipy matplotlib pandas
  python jerboa_calib_triangulate.py --calib_dir CamConfig2 \
      --cal_video1 CamConfig2/<Primary cal video>.avi --cal_video2 CamConfig2/<Secondary cal video>.avi
  python jerboa_calib_triangulate.py --calib_dir CamConfig2 \
      --video1 Jump_Real2/1537_Prime_11152023.avi \
      --video2 Jump_Real2/1537_Secon_11152023.avi --frame 120 --n_points 5
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

W, H = 1920, 1080  # from the camera .txt settings files


def read_points(path, ncols):
    """Read a small CSV of numbers, with or without a header row."""
    df = pd.read_csv(path, header=None)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all").dropna(axis=1, how="all")
    pts = df.to_numpy(dtype=float)
    if pts.shape[1] != ncols:
        raise ValueError(f"{path}: expected {ncols} numeric columns, got {pts.shape}. Contents:\n{df}")
    return pts


def K_of(f):
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)


def residuals(params, X, x):
    f, rvec, tvec = params[0], params[1:4], params[4:7]
    proj, _ = cv2.projectPoints(X, rvec, tvec, K_of(f), None)
    return (proj.reshape(-1, 2) - x).ravel()


def calibrate_camera(X, x):
    """Search focal length, solve pose for each, then refine everything together."""
    best = None
    for f in np.geomspace(300, 20000, 120):
        ok, rvec, tvec = cv2.solvePnP(X, x, K_of(f), None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or tvec[2, 0] <= 0:  # camera must be in front of the object
            continue
        err = np.sqrt(np.mean(residuals(np.r_[f, rvec.ravel(), tvec.ravel()], X, x) ** 2))
        if best is None or err < best[0]:
            best = (err, np.r_[f, rvec.ravel(), tvec.ravel()])
    if best is None:
        raise RuntimeError("Could not solve this camera. Check the point order and files.")
    sol = least_squares(residuals, best[1], args=(X, x)).x
    rms = np.sqrt(np.mean(residuals(sol, X, x) ** 2))
    f, rvec, tvec = sol[0], sol[1:4].reshape(3, 1), sol[4:7].reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    P = K_of(f) @ np.hstack([R, tvec])
    center = (-R.T @ tvec).ravel()
    view_dir = R.T @ np.array([0, 0, 1.0])
    return dict(f=f, R=R, t=tvec, P=P, center=center, view_dir=view_dir, rms=rms)


def triangulate(P1, P2, x1, x2):
    Xh = cv2.triangulatePoints(P1, P2, x1.T.astype(float), x2.T.astype(float))
    return (Xh[:3] / Xh[3]).T


def grab_frame(video, idx):
    if str(video).lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
        img = cv2.imread(str(video))
        if img is None:
            raise RuntimeError(f"Could not open {video}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {idx} from {video}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def click_points(img, n, title):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(14, 8))
    plt.imshow(img)
    plt.title(f"{title}: click {n} points, tail BASE -> TIP, then close")
    pts = np.array(plt.ginput(n, timeout=0))
    plt.close()
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib_dir", required=True)
    ap.add_argument("--video1", help="Prime camera jump video (.avi)")
    ap.add_argument("--video2", help="Secondary camera jump video (.avi)")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--n_points", type=int, default=5)
    ap.add_argument("--cal_video1", help="Prime calibration video, to check the ball points line up")
    ap.add_argument("--cal_video2", help="Secondary calibration video")
    ap.add_argument("--flip_y", action="store_true",
                    help="Use if the dots land mirrored top-to-bottom (y measured from image bottom)")
    a = ap.parse_args()

    d = Path(a.calib_dir)
    X = read_points(d / "CalibrationLocation.csv", 3)
    x1 = read_points(d / "cal01_xypts.csv", 2)
    x2 = read_points(d / "cal02_xypts.csv", 2)
    if a.flip_y:
        x1[:, 1], x2[:, 1] = H - x1[:, 1], H - x2[:, 1]
    print("3D ball positions:\n", X)

    # Visual check: do the clicked ball positions sit on the balls?
    for vid, x, tag in [(a.cal_video1, x1, "cam1"), (a.cal_video2, x2, "cam2")]:
        if vid:
            img = cv2.cvtColor(grab_frame(vid, 0), cv2.COLOR_RGB2BGR)
            for i, (u, v) in enumerate(x):
                cv2.circle(img, (int(u), int(v)), 18, (0, 0, 255), 3)
                cv2.putText(img, str(i + 1), (int(u) + 22, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.imwrite(f"check_{tag}_balls.jpg", img)
            print(f"Saved check_{tag}_balls.jpg  -> red circles should sit on the balls")
    assert len(X) == len(x1) == len(x2), "Ball counts differ between files"

    cams = []
    for name, x in [("cam1 (Prime?)", x1), ("cam2 (Secondary?)", x2)]:
        c = calibrate_camera(X, x)
        cams.append(c)
        print(f"\n{name}: focal ~ {c['f']:.0f} px, reprojection RMS = {c['rms']:.2f} px")
        print(f"  camera position (calibration units): {np.round(c['center'], 1)}")

    cosang = np.clip(cams[0]["view_dir"] @ cams[1]["view_dir"], -1, 1)
    print(f"\nAngle between camera viewing directions: {np.degrees(np.arccos(cosang)):.1f} deg"
          " (biplanar should be roughly 90)")

    # Sanity check: triangulate the calibration balls back and compare to known 3D
    Xr = triangulate(cams[0]["P"], cams[1]["P"], x1, x2)
    print("Ball triangulation error (calibration units):",
          np.round(np.linalg.norm(Xr - X, axis=1), 2))

    if a.video1 and a.video2:
        im1, im2 = grab_frame(a.video1, a.frame), grab_frame(a.video2, a.frame)
        p1 = click_points(im1, a.n_points, "PRIME")
        p2 = click_points(im2, a.n_points, "SECONDARY (same points, same order)")
        Xt = triangulate(cams[0]["P"], cams[1]["P"], p1, p2)
        seg = np.linalg.norm(np.diff(Xt, axis=0), axis=1)
        print(f"\nFrame {a.frame} tail points in 3D:\n", np.round(Xt, 2))
        print("Segment lengths base->tip:", np.round(seg, 2), " total:", round(seg.sum(), 2))
        np.savetxt(f"tail3d_frame{a.frame}.csv", Xt, delimiter=",", header="X,Y,Z", comments="")
        print(f"Saved tail3d_frame{a.frame}.csv")


if __name__ == "__main__":
    main()
