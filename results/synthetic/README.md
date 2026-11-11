# Synthetic jerboa (Jialeng's RGB-D render): triangulation and VGGT

Dataset: `takeoff_tail_tip_loop_real_stereo_bird`, 33 frames at 48 fps (stand → crouch → takeoff →
flight → land), with a tail-tip loop. camera_a and camera_b use the real Episode-1703 calibration
(half resolution, 540×960), so the views match the real Primary/Secondary. Perfect answer keys:
the 3D tail centreline, per-view depth maps, tail and body masks, and 2D centrelines.

## Step 1: triangulation (`synthetic/triangulate_synthetic.py`)

The same matching code as on the real data (`triangulation/tail_3d.py` → `reconstruct`, with
`force_ends=False` because the body hides the start of the tail in camera_b).

| 2D input | Frames matched | Median 3D error | Worst | Tail covered |
|---|---|---|---|---|
| Perfect 2D centrelines (renderer) | 33/33 | **0.1 mm** | 3.3 mm | 95% |
| Tail masks → centreline (stands in for SAM3) | 33/33 | **0.8 mm** | 21 mm (frame 20) | 77% |

![Triangulation on synthetic](triangulation_synthetic.png)

- **The geometry is right.** With perfect 2D centrelines the error is 0.1 mm, which confirms the
  calibration convention, the epipolar matching and the triangulation.
- **Starting from masks, matched points are still sub-millimetre.** What drops is *coverage*:
  the first ~10% of the tail (camera_a) and ~20% (camera_b) are hidden behind the body, so the
  tail base can't be matched. This is the part where the one-camera method (rays + known length
  + VGGT for near/far) is needed.
- **Failure case, frame 20 (tail-tip loop):** in camera_b the mask centreline went the wrong way around
  the loop, so its matches are off (median 10.6 mm). Loops need a better centreline than "longest
  skeleton path" (e.g. use the previous frame or SAM3 tracking to choose the branch).

## Step 2: VGGT (`synthetic/grade_vggt_synthetic.py`)

Waiting for VGGT-Ω outputs (needs Jialeng's GPU and weights). The grader is ready and validated:
- One stretch-only ruler per frame, fitted on **background pixels only** using the perfect depth map.
- Scores the tail (visible part of the true centreline): depth error, base→tip lean, length.
- Validated on fake outputs: perfect shape with the scale wrong gives 3 mm tail error (surface vs
  centreline) and the correct lean and length; an injected +250 mm lean is reported as +215 mm,
  which is the visible 86% of the tail.

Note: in camera_a the true tail is almost exactly flat (depth 3797–3802 mm), so any lean VGGT
reports there is its own error.
