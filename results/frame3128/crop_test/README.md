# Does zooming in fix VGGT-Ω's tail shape? (trial 1703, frame 3128)

Hypothesis: the tail is only ~3–4 px wide in VGGT-Ω's 384×688 input, so its depth
blends with the wall behind it. If so, zoomed crops should bring the tail's shape closer to the truth.

VGGT-Ω-1B-512 rerun by Jialeng on crops from `vggt/make_tail_crops.py` (undistorted,
not brightened, Primary cw90 / Secondary ccw90). Graded with `vggt/compare_vggt_omega.py --crop_xy`.

Scale-free shape checks (a uniform scale or ruler cannot change these; 1.0× = correct):

| Input | Tail width in input | Tilt (base→tip depth change ÷ depth) | Length ÷ depth | Confidence on tail |
|---|---|---|---|---|
| Full frame | ~3.5 px | **3.5×** too big | 2.4× | 7.8 |
| 2× crop | ~7 px | **4.8×** too big | 3.3× | 7.8 |
| 3× crop | ~10 px | **9.2×** too big | 11.1× | 1.0 (minimum: model failed) |

Result: the hypothesis is **not supported**. Zooming makes the tail sharp and clearly
separated in the depth map, but the tilt gets *worse*. VGGT-Ω places the tail base near
the body's depth and slides the tip back toward the wall depth: a systematic bias, not a
resolution limit. Cropping also removes context; at 3× the predicted camera baseline
collapsed (0.19 vs ~1.0 units) and confidence dropped to its minimum, so 3× is unusable.

Caveats: one frame. The length metric also depends on VGGT's estimated focal length for
the crop, so the tilt (depth-only) is the more reliable number.
