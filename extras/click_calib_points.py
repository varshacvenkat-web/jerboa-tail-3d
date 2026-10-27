"""
Click the calibration balls on one camera's calibration image and save their
pixel positions, in the same format as CamConfig2/cal01_xypts.csv.

Usage:
  python click_calib_points.py "CamConfig/Camera 1 Images/CALIB_1.png" CamConfig/cal01_xypts.csv 1
  python click_calib_points.py "CamConfig/Camera 2 Images/CALIB_2.png" CamConfig/cal02_xypts.csv 2

Click the CENTRE of each ball, in the order Claude gives you (it must match the
row order of CalibrationLocation.csv). Zoom with the magnifier tool first if
needed, then switch zoom off before clicking. The window closes after 4 clicks.
"""
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

img_path, out_csv, cam = sys.argv[1], sys.argv[2], sys.argv[3]
N_BALLS = 4

img = cv2.imread(img_path)
if img is None:
    sys.exit(f"Could not open {img_path}")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(14, 8))
plt.imshow(img)
plt.title(f"Camera {cam}: click the {N_BALLS} ball centres in order (ball 1 first)")
pts = np.array(plt.ginput(N_BALLS, timeout=0))
plt.close()

np.savetxt(out_csv, pts, delimiter=",", header=f"cam{cam}_X,cam{cam}_Y", comments="", fmt="%.3f")
print(f"Saved {out_csv}:\n{pts}")
print(f"Image size: {img.shape[1]} x {img.shape[0]} (script assumes 1920 x 1080)")
