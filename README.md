# Jerboa Tail 3D: calibration → triangulation → VGGT evaluation

Measuring the 3D shape of a jerboa's tail from two synchronized high-speed cameras, and using that
measurement as ground truth to evaluate VGGT / VGGT-Ω depth (ROAHM lab, mentor: Yeheng Zong).



```mermaid
flowchart LR
  A[ChArUco board videos] --> B[inspect_board.py<br/>find board layout]
  B --> C[calib_extrinsics.py<br/>R, t between cameras]
  C --> D[verify_calibration.py<br/>epipolar + 3D board check]
  C --> E[test_calib_on_video.py<br/>does calib fit a trial?]
  E --> F[tail_3d.py<br/>click tail in both views<br/>→ triangulated 3D tail]
  F --> G[vggt_tail_compare.py<br/>run VGGT, grade tail]
  F --> H[compare_vggt_omega.py<br/>grade a VGGT-Ω export]
  C --> I[room_point_cloud.py<br/>static arena cloud]
```

## Repository layout

| Folder | Script | What it does |
|---|---|---|
| `calibration/` | `inspect_board.py` | Detects the ChArUco board (dictionary + 14×9 grid) in the calibration video |
| | `calib_extrinsics.py` | Syncs the two videos and solves R, t (intrinsics K, D held fixed) with `cv2.stereoCalibrate` |
| | `verify_calibration.py` | Epipolar-line check + triangulates board corners (should be 40 mm apart, flat) |
| | `test_calib_on_video.py` | Checks whether a calibration still fits a recording (static background, no sync needed) |
| | `extrinsics_20260731.json` | Calibration result for the July 31, 2026 session |
| `triangulation/` | `tail_3d.py` | Click the tail base→tip in both views; epipolar matching + triangulation → 3D tail points (mm) |
| | `room_point_cloud.py` | Static arena point cloud from the median background of both videos |
| | `click_background.py` | Click 15–20 background spots in both views (guided by epipolar lines) → trustworthy 3D points for the VGGT ruler |
| `vggt/` | `vggt_tail_compare.py` | Runs public VGGT (full frame or crop around the tail) and grades its tail depth |
| | `compare_vggt_omega.py` | Grades a per-pixel VGGT-Ω export (e.g. Jialeng's) against the triangulated tail |
| | `make_tail_crops.py` | Zoomed crops around the tail (2×, 3×) for a VGGT-Ω rerun; `compare_vggt_omega.py --crop_xy` grades them |
| | `anchor_vggt_with_room.py` | Gives VGGT a ruler (mm = a·VGGT + b) fitted on the triangulated room, then re-grades the tail |
| `results/calibration/` | | Board epipolar check + triangulated board corners (3D plot + CSV) |
| `results/frame3128/` | | Triangulated tail (matches, 3D plot, CSV) + VGGT-Ω comparison for trial 1703, frame 3128 |
| `results/frame1200/` | | Earlier triangulated tail, frame 1200 |
| `results/room/` | | Room point cloud run: brightened backgrounds + output |
| `docs/` | | Explainer diagrams (intrinsics/extrinsics, epipolar vs triangulation, VGGT, TrackDeform3D) |
| `extras/` | | Earlier exploration (2023 data inventory, CoTracker3 vs TrackDeform3D, first epipolar test) |

Videos are **not** in the repo (hundreds of MB each); they live in the lab Dropbox
(`Research Projects/2025 Wall slap/data/`).

## Calibration result (July 31, 2026 session)

- Stereo reprojection RMS **0.23 px**; frame offset between cameras **0**
- Board corners triangulate **40.00 ± 0.03 mm** apart (true 40 mm), flat to **0.06 mm**
- Cameras ~**5.1 m** apart, ~**76°** between viewing directions; board ~3.55 m from Primary
- Does **not** fit the Nov 15, 2023 `Jump_Real` videos (~1000 px epipolar error → cameras moved)

**Epipolar check:** a corner circled in Primary must lie on its coloured line in Secondary.

![Epipolar check on the board](results/calibration/epipolar_check_board.png)

**Board triangulated in 3D:** the corners come out as a flat 14×9 grid, 40 mm apart.

![Board corners in 3D](results/calibration/board_3d.png)

## Results: trial 1703, frame 3128

**Triangulated tail (ground truth):** 19 points, length **142 mm**, 3.71–3.78 m from Primary
(Jialeng's independent stereo estimate on the same frame: 151.5 mm).

**Matching the tail in both views:** I clicked the tail in each view (base→tip). Each coloured
point in Primary gives a same-coloured epipolar line in Secondary, and the matched point is where
that line crosses my clicked tail.

![Tail matches, frame 3128](results/frame3128/tail_check_frame3128.png)

**My triangulated tail in 3D** (`tail_points_3d_frame3128.csv`):

![Triangulated tail, frame 3128](results/frame3128/tail_3d_frame3128.png)

**Frame 1200 (first run, 10 points, 157 mm):**

![Triangulated tail, frame 1200](results/frame1200/tail_3d_frame1200.png)

**Room point cloud** (`room_point_cloud.py`): median background of each camera with the jerboa
removed, brightened, then 721 epipolar matches triangulated. Median depth is 3.51 m, which fits the
board at about 3.55 m. The independent fit check was inconclusive (only 13 matches) because the
two views are dark and look at the room from very different angles.

![Brightened backgrounds](results/room/bright_backgrounds.png)
![Room point cloud printout](results/room/room_cloud_printout.png)

### VGGT comparison

**Synthetic check** ([details](results/synthetic/README.md)): on Jialeng's 33-frame synthetic jerboa
with the real camera layout, triangulation from tail masks is accurate to 0.8 mm (0.1 mm from perfect
2D centrelines). The body hides the tail base in camera_b (~20% of the tail), and that hidden part is where
the one-camera method is needed. VGGT grading is ready (`synthetic/grade_vggt_synthetic.py`).

**Background ruler** ([details](results/frame3128/background_ruler/README.md)): fitting VGGT-Ω's scale on
7 hand-clicked, triangulated background points (not the tail) cuts the tail depth error from 870 mm to
41 mm, but the tail's tilt (+246 vs +72 mm) and length (335 vs 142 mm) stay wrong.

**Crop test** ([details](results/frame3128/crop_test/README.md)): zooming in 2× and 3× made the tail
sharper but its tilt *worse* (3.5× → 4.8× → 9.2× too big), so the shape error is a VGGT-Ω bias, not
just too few pixels.


| | Original VGGT (2 views, this repo) | VGGT-Ω (Jialeng's export) |
|---|---|---|
| Camera pose | Secondary rotation off by ~134° | 2.57° (10-view, Jialeng) |
| Tail visible in depth? | No — flattened onto the wall | **Yes** — ~205 mm in front of the wall |
| Depth trend along tail | Opposite (corr −0.98) | **Same** (corr +0.96) |
| Absolute depth | ~5× too far | +870 mm (+23%) too far |
| After one global scale fix | — | median 34 mm, worst 141 mm |
| Tail length | — | 415 mm (337 after scale fix) vs 142 mm |

![VGGT-Ω vs triangulated tail](results/frame3128/vggt_omega_vs_triangulation_f3128.png)

**Takeaway:** VGGT-Ω detects the tail and its rough 3D direction, but its absolute depth, the
depth change along the tail (~3× exaggerated) and the tail length are not accurate enough;
stereo triangulation remains the ground truth. One frame so far.

## Running in Google Colab

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/<your-username>/jerboa-tail-3d.git   # private repo: use a token URL
%cd jerboa-tail-3d
PRIMARY   = '/content/drive/MyDrive/PrimaryCamera_20260731_1703_000000.avi'
SECONDARY = '/content/drive/MyDrive/SecondaryCamera_20260731_1703_000000.avi'
CALIB     = 'calibration/extrinsics_20260731.json'
```

**Calibration** (once per camera setup):
```python
!python calibration/inspect_board.py "PRIMARY_CALIB.avi"
!python calibration/calib_extrinsics.py "PRIMARY_CALIB.avi" "SECONDARY_CALIB.avi"   # -> extrinsics.json
!python calibration/verify_calibration.py "PRIMARY_CALIB.avi" "SECONDARY_CALIB.avi"
!python calibration/test_calib_on_video.py "{PRIMARY}" "{SECONDARY}" --calib {CALIB}
```

**Triangulate the tail** (click base → tip in both views):
```python
import sys; sys.path.insert(0, 'triangulation'); import tail_3d
tail_3d.preview(PRIMARY, SECONDARY, calib=CALIB)
X = tail_3d.run(PRIMARY, SECONDARY, frame=3128, calib=CALIB)   # -> tail_points_3d.csv
```

**Grade VGGT** (GPU runtime; `!git clone https://github.com/facebookresearch/vggt.git /content/vggt`):
```python
sys.path.insert(0, 'vggt'); import vggt_tail_compare as V
V.run(PRIMARY, SECONDARY, frame=3128, calib=CALIB)        # full frame, 2 views
V.run_crop(PRIMARY, SECONDARY, frame=3128, calib=CALIB)   # cropped around the tail
```

**Grade a VGGT-Ω export:**
```bash
python vggt/compare_vggt_omega.py --bundle camera_a_per_pixel_bundle.npz \
  --tail tail_points_3d.csv --calib calibration/extrinsics_20260731.json \
  --image camera_a_model_input.png --rotation cw90
```

## Notes / caveats
- Intrinsics (K, D) for both cameras were provided and held fixed during calibration.
- Videos are dark; scripts brighten frames  before matching.
- Triangulated depth is sparse (only clicked/matched tail points), from manual clicks.
- VGGT results: one frame, two views. More frames needed before general conclusions.
