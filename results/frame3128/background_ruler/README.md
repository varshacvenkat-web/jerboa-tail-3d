# Giving VGGT-Ω a ruler from the triangulated background (trial 1703, frame 3128)

VGGT-Ω predicts depth with the right shape but no real scale. To convert it to mm
*without using the tail* (the tail is the answer key), we triangulate background spots
in real mm and compare them with VGGT's depth at the same pixels.

## Attempt 1: automatic room cloud (failed)

`triangulation/room_point_cloud.py` → 777 SIFT matches on the median background,
then `vggt/anchor_vggt_with_room.py --room room_cloud.csv`.

- Room agreement (VGGT vs triangulated depth): **+0.19** → ruler not trustworthy (a = 0.115).
- Cause: the cameras are ~76° apart and the scene has many look-alike spots (binder clips,
  rails). A wrong match that slides along the epipolar line still re-projects within 2 px,
  so the check can't catch it, but its depth is wrong.

![Automatic room ruler](automatic_room_ruler_failed.png)

## Attempt 2: hand-clicked background points (worked)

`triangulation/click_background.py`: 20 spots clicked in Primary; in Secondary each spot is
clicked on its epipolar line, one line at a time, with a zoom of the Primary spot.
11 skipped (not visible in Secondary), 2 rejected (> 15 px from their line) → **7 points**,
3.46–3.83 m from Primary.

![Clicked background points](clicked_background_points.png)

- Room agreement: **+0.85**.
- Stretch-only ruler (one number, steadier with 7 points): **real mm = 0.806 × VGGT**.
  (The two-number a·VGGT + b fit was unstable with 7 points over a narrow depth range: a = 0.51.)

| | Raw VGGT-Ω | + background ruler (0.806×) | My triangulation |
|---|---|---|---|
| Median tail depth | 4606 mm | 3714 mm | 3737 mm |
| Median depth error | 870 mm | **41 mm** | 0 |
| Worst depth error | 1053 mm | 117 mm | 0 |
| Base→tip depth change | +306 mm | +246 mm | +72 mm |
| Tail length | 415 mm | 335 mm | 142 mm |

![Ruler result](ruler_result.png)

## What it means

- **Scale is fixable from the background:** the tail depth goes from 870 mm to 41 mm off,
  with a ruler fitted only on background points.
- **The tail's shape is not:** a uniform ruler can't change the tilt or length ratios, which stay
  ~3.5× and ~2.4× off. The crop test ([../crop_test](../crop_test/README.md)) shows this is a
  VGGT-Ω bias, not a resolution limit.
- Note: the earlier "34 mm after scale fix" in `compare_vggt_omega.py` sets the scale from the
  tail itself, so it is a best case, not a fair result. The 41 mm here is the fair number.
- One suspicious point (true ≈ 3.57 m, VGGT ≈ 4.76 m; probably #10) sits below the others;
  dropping it may shift the numbers slightly but not the conclusion. One frame so far.
