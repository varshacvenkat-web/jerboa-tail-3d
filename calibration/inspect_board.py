"""
Figure out what calibration board is in a video: which ArUco marker dictionary
it uses and how many squares it has. No board specs needed.

Usage (on your Mac, inside ~/jerboa with .venv active):
  python inspect_board.py calibration_data/PrimaryCamera_20260731_1013-calibration-BOTH_000000.avi

Prints the best-matching dictionary and the square grid, and saves
board_detected.png with the markers and corners drawn.
The square SIZE in mm can't be read from video -- ask Yeheng, or measure the printed board.
"""
import sys

import cv2
import numpy as np

DICTS = [n for n in dir(cv2.aruco) if n.startswith("DICT_")]


def frames(video, n=15):
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        sys.exit(f"Could not read {video}")
    out = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append((int(i), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
    cap.release()
    return out


def detect_markers(gray, dict_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    return corners, ids


def main():
    video = sys.argv[1]
    fs = frames(video)
    print(f"Checked {len(fs)} frames spread across the video")

    # 1. Which dictionary finds the most markers?
    scores = {}
    for name in DICTS:
        found = [detect_markers(g, name)[1] for _, g in fs]
        ids = np.concatenate([x.ravel() for x in found if x is not None]) if any(x is not None for x in found) else np.array([])
        scores[name] = (len(ids), int(ids.max()) if len(ids) else -1)
    best = max(scores, key=lambda k: scores[k][0])
    n_found, max_id = scores[best]
    if n_found == 0:
        print("No ArUco markers found. The board may be a plain checkerboard; trying that instead.")
        for cols, rows in [(9, 6), (8, 6), (7, 5), (10, 7), (11, 8), (12, 9), (6, 4)]:
            for idx, g in fs:
                ok, c = cv2.findChessboardCornersSB(g, (cols, rows))
                if ok:
                    print(f"Plain checkerboard: {cols} x {rows} inner corners "
                          f"({cols + 1} x {rows + 1} squares), seen in frame {idx}")
                    return
        print("No standard checkerboard found either. Send a screenshot of a frame.")
        return
    runner = sorted(scores.items(), key=lambda kv: -kv[1][0])[1]
    print(f"Best dictionary: {best} ({n_found} marker detections, highest marker ID {max_id})")
    print(f"Runner-up: {runner[0]} ({runner[1][0]} detections)"
          "  (a tie within the same family, e.g. 5X5_100 vs 5X5_1000, is fine: same markers)")

    # 2. Grid size: a ChArUco board of C x R squares has floor(C*R/2) markers, IDs 0..N-1.
    n_markers = max_id + 1
    cands = [(c, r) for c in range(3, 30) for r in range(3, c + 1) if (c * r) // 2 == n_markers]
    print(f"About {n_markers} markers -> candidate grids (squares): {cands}")

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, best))
    results = []
    for c, r in cands:
        for cc, rr in [(c, r), (r, c)]:
            board = cv2.aruco.CharucoBoard((cc, rr), 1.0, 0.75, d)
            det = cv2.aruco.CharucoDetector(board)
            total = 0
            for _, g in fs:
                ch_c, ch_ids, _, _ = det.detectBoard(g)
                total += 0 if ch_ids is None else len(ch_ids)
            results.append((total, cc, rr))
    if not results:
        print("Couldn't infer the grid from marker count; ask Yeheng for squares across x down.")
        return
    results.sort(reverse=True)
    total, cc, rr = results[0]
    print(f"Best ChArUco grid: {cc} x {rr} squares ({total} corners found across the checked frames)")

    # 3. Save a picture of the frame with the most corners
    board = cv2.aruco.CharucoBoard((cc, rr), 1.0, 0.75, d)
    det = cv2.aruco.CharucoDetector(board)
    best_frame = max(fs, key=lambda f: (lambda x: 0 if x[1] is None else len(x[1]))(det.detectBoard(f[1])))
    g = best_frame[1]
    ch_c, ch_ids, m_c, m_ids = det.detectBoard(g)
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if m_ids is not None:
        cv2.aruco.drawDetectedMarkers(vis, m_c, m_ids)
    if ch_c is not None:
        for (x, y) in np.asarray(ch_c).reshape(-1, 2):
            cv2.circle(vis, (int(x), int(y)), 6, (0, 0, 255), -1)
    cv2.imwrite("board_detected.png", vis)
    print(f"Saved board_detected.png (frame {best_frame[0]}): green = markers, red = board corners")


if __name__ == "__main__":
    main()
