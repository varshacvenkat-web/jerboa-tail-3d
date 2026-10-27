"""
Verify the two-camera calibration on real frames, and build a first 3D point
cloud: the calibration board itself.

Needs extrinsics.json (from calib_extrinsics.py) in the current folder.

Usage (Colab):
  !python verify_calibration.py "{PRIMARY}" "{SECONDARY}"

Checks
  1. Epipolar lines: each board corner seen by Primary defines a line in the
     Secondary image where that corner must appear. Measures how far the real
     corner is from its line (should be ~1 px or less).
  2. Triangulation: turns corners seen by both cameras into 3D points (mm),
     then checks what we know is true: neighbouring corners are 40 mm apart
     and all lie on one flat plane.

Outputs: epipolar_check.png, board_3d.png, board_points_3d.csv
"""
import json
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

cal = json.load(open("extrinsics.json"))
K0, D0 = np.array(cal["K0"]), np.array(cal["D0"])
K1, D1 = np.array(cal["K1"]), np.array(cal["D1"])
R, t = np.array(cal["R"]), np.array(cal["t"]).reshape(3)
OFFSET = int(cal.get("frame_offset_secondary_minus_primary", 0))
b = cal["board"]
COLS, ROWS = b["squares"]
SQUARE = b["square_mm"]

board = cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE, b["marker_mm"],
                               cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
detector = cv2.aruco.CharucoDetector(board)
NC = COLS - 1                      # inner corners per row (corner IDs go row by row)


def grab(video, idx):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def corners(img):
    c, ids, _, _ = detector.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): p for i, p in zip(ids.ravel(), c.reshape(-1, 2))}


def undist(pts, K, D):
    """Remove lens bending; result is still in pixels (same K)."""
    return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, D, P=K).reshape(-1, 2)


def main():
    prim, sec = sys.argv[1], sys.argv[2]
    n = int(cv2.VideoCapture(prim).get(cv2.CAP_PROP_FRAME_COUNT))

    # Find the frame where both cameras see the most shared corners
    best = (0, None)
    for i in np.linspace(0, n - 1, 40).astype(int):
        if not 0 <= i + OFFSET < n:
            continue
        fa, fb = grab(prim, i), grab(sec, i + OFFSET)
        if fa is None or fb is None:
            continue
        ca, cb = corners(fa), corners(fb)
        common = sorted(set(ca) & set(cb))
        if len(common) > best[0]:
            best = (len(common), (i, fa, fb, ca, cb, common))
    if best[1] is None or best[0] < 8:
        sys.exit("Couldn't find a frame where both cameras see the board.")
    i, fa, fb, ca, cb, common = best[1]
    print(f"Using Primary frame {i} / Secondary frame {i + OFFSET}: {len(common)} corners seen by both")

    pa = undist(np.array([ca[k] for k in common]), K0, D0)
    pb = undist(np.array([cb[k] for k in common]), K1, D1)

    # ---- 1. Epipolar check
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K1).T @ tx @ R @ np.linalg.inv(K0)
    lines = (F @ np.c_[pa, np.ones(len(pa))].T).T                       # line in Secondary per corner
    dist = np.abs(np.sum(lines * np.c_[pb, np.ones(len(pb))], axis=1)) / np.hypot(lines[:, 0], lines[:, 1])
    print(f"\n1. EPIPOLAR CHECK: real corner's distance from its line in Secondary")
    print(f"   median {np.median(dist):.2f} px, worst {dist.max():.2f} px   (under ~1-2 px = calibration is right)")

    ua, ub = cv2.undistort(fa, K0, D0), cv2.undistort(fb, K1, D1)
    H, W = ub.shape[:2]
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255)]
    pick = [0]                                   # spread the 8 shown corners across the board
    while len(pick) < min(8, len(common)):
        d = np.min(np.linalg.norm(pa[:, None] - pa[pick][None], axis=2), axis=1)
        pick.append(int(np.argmax(d)))
    for j, k in enumerate(pick):
        col = colors[j % len(colors)]
        cv2.circle(ua, tuple(pa[k].astype(int)), 14, col, 4)
        a_, b_, c_ = lines[k]
        if abs(b_) > abs(a_):
            p1, p2 = (0, int(-c_ / b_)), (W, int(-(c_ + a_ * W) / b_))
        else:
            p1, p2 = (int(-c_ / a_), 0), (int(-(c_ + b_ * H) / a_), H)
        cv2.line(ub, p1, p2, col, 3)
        cv2.circle(ub, tuple(pb[k].astype(int)), 14, col, 4)
    both = np.hstack([cv2.resize(ua, (960, 540)), cv2.resize(ub, (960, 540))])
    cv2.putText(both, "PRIMARY: circled corners", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    cv2.putText(both, "SECONDARY: each line should pass through its circle", (980, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.imwrite("epipolar_check.png", both)
    print("   Saved epipolar_check.png")

    # ---- 2. Triangulation check
    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K1 @ np.hstack([R, t.reshape(3, 1)])
    Xh = cv2.triangulatePoints(P0, P1, pa.T, pb.T)
    X = (Xh[:3] / Xh[3]).T                                               # (N,3) mm, Primary's coordinates
    idx = {k: j for j, k in enumerate(common)}
    gaps = []
    for k in common:                                                     # right and down neighbours
        for nb in ([k + 1] if (k % NC) != NC - 1 else []) + [k + NC]:
            if nb in idx:
                gaps.append(np.linalg.norm(X[idx[k]] - X[idx[nb]]))
    gaps = np.array(gaps)
    centroid = X.mean(0)
    normal = np.linalg.svd(X - centroid)[2][-1]
    flat = np.abs((X - centroid) @ normal)
    print(f"\n2. TRIANGULATION CHECK ({len(X)} board corners turned into 3D points)")
    print(f"   Neighbouring corners: {gaps.mean():.2f} mm apart on average (true: {SQUARE:.0f} mm), "
          f"spread +/- {gaps.std():.2f} mm")
    print(f"   Flatness: points sit within {np.median(flat):.2f} mm (median), {flat.max():.2f} mm (worst) "
          f"of one plane (true: 0, it's a flat board)")
    print(f"   Board is {np.linalg.norm(centroid) / 1000:.2f} m from Primary")

    np.savetxt("board_points_3d.csv", np.c_[common, X], delimiter=",", header="corner_id,X_mm,Y_mm,Z_mm", comments="")
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[:, 0], X[:, 2], -X[:, 1], s=12, c=np.array(common), cmap="viridis")
    ax.set_xlabel("x: right (mm)"); ax.set_ylabel("z: forward (mm)"); ax.set_zlabel("up (mm)")
    ax.set_title(f"Board corners in 3D from both cameras\nmean spacing {gaps.mean():.1f} mm (true 40)")
    lim = np.ptp(X, axis=0).max() / 2
    for setlim, c in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], [centroid[0], centroid[2], -centroid[1]]):
        setlim(c - lim, c + lim)
    plt.tight_layout(); plt.savefig("board_3d.png", dpi=130)
    print("   Saved board_3d.png and board_points_3d.csv")


if __name__ == "__main__":
    main()
