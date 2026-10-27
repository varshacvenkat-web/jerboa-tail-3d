"""
Compute the extrinsics (R, t): where the Secondary camera sits relative to the
Primary camera, from the two "calibration-BOTH" videos of the ChArUco board.

What it does
  1. Motion signal: measures how much each video changes frame to frame.
  2. Sync: the cameras aren't hardware-synced, so it slides one motion signal
     against the other to find candidate frame offsets, then keeps the one
     where the two cameras' views of the board fit together geometrically.
  3. Corners: on still moments (least motion blur and timing error), detects
     the board's corners in both views and keeps the corners both cameras see.
  4. Intrinsics check: tests Yeheng's camera 0 / camera 1 numbers both ways
     round and keeps the assumed order unless swapping fits clearly better.
  5. Stereo calibration: with each lens fixed (Yeheng's K, D), solves for R, t.
  6. Saves extrinsics.json, used by calib_step1.py for the epipolar check.

Usage (Colab):
  !python calib_extrinsics.py "{PRIMARY}" "{SECONDARY}"

Convention: a 3D point X in Primary-camera coordinates (mm) is at R @ X + t
in Secondary-camera coordinates.
"""
import json
import sys

import cv2
import numpy as np

# ---- Board, read from its printed label: calib.io 9x14, 40 mm squares, 30 mm markers, DICT_5X5
SQUARES = (14, 9)            # squares across, down
SQUARE_MM, MARKER_MM = 40.0, 30.0
DICT = cv2.aruco.DICT_5X5_100

# ---- Intrinsics from Yeheng (camera 0 / camera 1)
K_A = np.array([[10311.6219527332, 0.0, 877.1478977138],
                [0.0, 10298.8422675047, 452.3843035432],
                [0.0, 0.0, 1.0]])
D_A = np.array([0.0356678026, 1.6322559837, 0.0018841069, -0.0033196379])
K_B = np.array([[10457.1276889668, 0.0, 1106.6298009248],
                [0.0, 10452.8110494807, 384.8127349220],
                [0.0, 0.0, 1.0]])
D_B = np.array([-0.0152722348, 5.7896666516, 0.0002320246, 0.0055844535])

STEP = 5           # check every 5th frame for the board
MIN_COMMON = 12    # need at least this many corners seen by both cameras in a frame
MAX_PAIRS = 60     # frames used for calibration


def motion_signal(video):
    """Mean absolute change between consecutive (shrunk) frames."""
    cap = cv2.VideoCapture(video)
    prev, sig = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (240, 135)).astype(np.float32)
        sig.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    return np.array(sig)


def candidate_offsets(a, b, n=5, max_shift=1500):
    """Top-n shifts s (frame i in A <-> frame i + s in B) by motion-signal match, best first."""
    za = (a - a.mean()) / (a.std() + 1e-9)
    zb = (b - b.mean()) / (b.std() + 1e-9)
    scores = {}
    for s in range(-max_shift, max_shift + 1):
        ia = np.arange(max(0, -s), min(len(za), len(zb) - s))
        if len(ia) < 0.4 * min(len(za), len(zb)):
            continue
        scores[s] = float(np.mean(za[ia] * zb[ia + s]))
    # keep local peaks only, so the candidates are genuinely different offsets
    peaks = [s for s in scores if scores[s] >= scores.get(s - 1, -np.inf) and scores[s] >= scores.get(s + 1, -np.inf)]
    peaks.sort(key=lambda s: -scores[s])
    out = []
    for s in peaks:
        if all(abs(s - o) > 10 for o in out):
            out.append(s)
        if len(out) == n:
            break
    return [(s, scores[s]) for s in out]


def detect_at(video, frames, detector):
    """ChArUco corners at the requested frame numbers: {frame: (ids, corners)}."""
    want, out = set(frames), {}
    cap = cv2.VideoCapture(video)
    i = 0
    last = max(want) if want else -1
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            _, f = cap.retrieve()
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            c, ids, _, _ = detector.detectBoard(g)
            if ids is not None and len(ids) >= 6:
                out[i] = (ids.ravel(), c.reshape(-1, 2))
        i += 1
    cap.release()
    return out


def main():
    prim, sec = sys.argv[1], sys.argv[2]
    board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM, MARKER_MM, cv2.aruco.getPredefinedDictionary(DICT))
    detector = cv2.aruco.CharucoDetector(board)
    board_pts = board.getChessboardCorners()   # (N, 3) corner positions on the board, mm

    # 1-2. Sync: candidate offsets from motion, then pick the one whose geometry fits
    print("1/5 Measuring motion in each video (reads every frame, ~1-2 min each)...")
    ma, mb = motion_signal(prim), motion_signal(sec)
    print(f"    Frames: Primary {len(ma)}, Secondary {len(mb)}")
    cands_off = candidate_offsets(ma, mb)
    print("2/5 Candidate alignments (Primary frame i <-> Secondary frame i+offset): " +
          ", ".join(f"{s:+d} (match {c:.2f})" for s, c in cands_off))

    def gather(shift):
        cand = [i for i in range(0, len(ma), STEP) if 0 <= i + shift < len(mb)]
        still = np.array([max(ma[i], mb[i + shift]) for i in cand])
        cand = [c for c, m in zip(cand, still) if m <= np.percentile(still, 60)]   # stillest 60%
        da = detect_at(prim, cand, detector)
        db = detect_at(sec, [c + shift for c in cand], detector)
        pairs = []
        for i in cand:
            if i in da and (i + shift) in db:
                ida, ca = da[i]
                idb, cb = db[i + shift]
                common = np.intersect1d(ida, idb)
                if len(common) >= MIN_COMMON:
                    sa = np.array([ca[np.where(ida == k)[0][0]] for k in common])
                    sb = np.array([cb[np.where(idb == k)[0][0]] for k in common])
                    pairs.append((i, board_pts[common].astype(np.float32),
                                  sa.astype(np.float32), sb.astype(np.float32)))
        if len(pairs) > MAX_PAIRS:   # spread the picks across the video
            pairs = [pairs[j] for j in np.linspace(0, len(pairs) - 1, MAX_PAIRS).astype(int)]
        return pairs, len(da), len(db)

    def stereo(pairs, K0, D0, K1, D1):
        return cv2.stereoCalibrate(
            [p[1] for p in pairs], [p[2] for p in pairs], [p[3] for p in pairs],
            K0, D0, K1, D1, (1920, 1080), flags=cv2.CALIB_FIX_INTRINSIC,
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9))

    print("3/5 Detecting the board at still moments for each candidate alignment...")
    trials = []
    for shift, _ in cands_off:
        pairs, na, nb = gather(shift)
        if len(pairs) < 5:
            print(f"    offset {shift:+d}: board seen by both in only {len(pairs)} frame pairs, skipped")
            continue
        rms = stereo(pairs, K_A, D_A, K_B, D_B)[0]
        print(f"    offset {shift:+d}: {len(pairs)} frame pairs, stereo fit {rms:.2f} px")
        trials.append((rms, shift, pairs))
    if not trials:
        sys.exit("Too few frames where both cameras see the board. Send this output to Claude.")
    trials.sort(key=lambda x: x[0])
    rms_best, shift, pairs = trials[0]
    print(f"    -> using offset {shift:+d} (best geometric fit)")

    # 4. Which intrinsics belong to which camera? Decide by stereo fit; swap only if clearly better.
    rms_as = stereo(pairs, K_A, D_A, K_B, D_B)[0]
    rms_sw = stereo(pairs, K_B, D_B, K_A, D_A)[0]
    if rms_sw < 0.8 * rms_as:
        K0, D0, K1, D1, note = K_B, D_B, K_A, D_A, "SWAPPED: Yeheng's camera 1 = Primary"
    else:
        K0, D0, K1, D1, note = K_A, D_A, K_B, D_B, "as assumed: Yeheng's camera 0 = Primary"
    print(f"4/5 Intrinsics {note} (fit {rms_as:.2f} px as assumed vs {rms_sw:.2f} px swapped)")

    # 5. Stereo calibration with the lenses held fixed
    rms, _, _, _, _, R, T, _, _ = stereo(pairs, K0, D0, K1, D1)
    t = T.ravel()
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    C1 = -R.T @ t                        # Secondary's position, in Primary's coordinates
    look1 = R.T @ np.array([0, 0, 1.0])  # direction Secondary looks, in Primary's coordinates
    view_angle = np.degrees(np.arccos(np.clip(look1[2], -1, 1)))
    print(f"5/5 Stereo calibration done using {len(pairs)} frame pairs")
    print(f"    Reprojection error: {rms:.2f} px   (under ~1 px is good, under ~2 px usable)")
    print(f"    Angle between the two cameras' viewing directions: {view_angle:.1f} deg "
          f"(biplanar = roughly 90)")
    print(f"    Total rotation incl. roll (camera turned on its side/upside down): {angle:.1f} deg")
    print(f"    Secondary sits {np.linalg.norm(C1):.0f} mm from Primary, at "
          f"(x {C1[0]:.0f}, y {C1[1]:.0f}, z {C1[2]:.0f}) mm in Primary's coordinates "
          f"[x = right, y = down, z = forward]")
    print("    R =\n", np.round(R, 4))
    print("    t (mm) =", np.round(t, 1))

    json.dump({"R": R.tolist(), "t": t.tolist(), "reprojection_rms_px": rms,
               "frame_offset_secondary_minus_primary": int(shift),
               "intrinsics_assignment": note,
               "K0": K0.tolist(), "D0": D0.tolist(), "K1": K1.tolist(), "D1": D1.tolist(),
               "board": {"squares": SQUARES, "square_mm": SQUARE_MM, "marker_mm": MARKER_MM, "dict": "DICT_5X5"}},
              open("extrinsics.json", "w"), indent=2)
    print("Saved extrinsics.json")


if __name__ == "__main__":
    main()
