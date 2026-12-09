"""
Why isn't the board being found? Pull a few full-resolution frames and try the detector several ways.

  cd ~/Downloads/20261206_JerbJump
  python3 ~/Downloads/board_debug.py --video GP6/GX010066.MP4 --times 10 12 14 16 18

Prints, per frame and per detector setting, how many ArUco markers and how many board corners were found,
and saves dbg_<camera>_<seconds>s.jpg (the raw frame) and dbg_<camera>_<seconds>s_found.jpg (what was found).
"""
import argparse
import os

import cv2
import numpy as np

import calibrate as C


def variants():
    out = []
    for dict_name, size, sq, mk in (("DICT_4X4_100", (14, 10), 15.0, 10.5), ("DICT_5X5_100", (14, 9), 40.0, 30.0)):
        for inv in (True, False):
            for up in (1, 2):
                for clahe in (False, True):
                    out.append(dict(dict=dict_name, size=size, sq=sq, mk=mk, inv=inv, up=up, clahe=clahe))
    return out


def detect(gray, v):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, v["dict"]))
    board = cv2.aruco.CharucoBoard(v["size"], v["sq"], v["mk"], d)
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 63, 4
    p.minMarkerPerimeterRate = 0.003
    p.detectInvertedMarker = v["inv"]
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), p)
    g = cv2.createCLAHE(3.0, (8, 8)).apply(gray) if v["clahe"] else gray
    if v["up"] > 1:
        g = cv2.resize(g, None, fx=v["up"], fy=v["up"], interpolation=cv2.INTER_CUBIC)
    cc, ci, mc, mi = det.detectBoard(g)
    return (0 if mi is None else len(mi), 0 if ci is None else len(ci),
            None if mc is None else [m / v["up"] for m in mc], None if cc is None else cc.reshape(-1, 2) / v["up"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--times", type=float, nargs="+", default=[10, 12, 14, 16, 18])
    a = ap.parse_args()
    cam = os.path.basename(os.path.dirname(os.path.abspath(a.video)))
    fps = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS)
    want = {int(round(t * fps)): t for t in a.times}
    for f, img in C.read_frames(a.video, want):
        t = want[f]
        name = f"dbg_{cam}_{t:g}s"
        cv2.imwrite(f"{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print(f"\n{cam} at {t:g} s (frame {f}, {img.shape[1]}x{img.shape[0]}):")
        best = None
        for v in variants():
            nm, nc, mc, cc = detect(gray, v)
            print(f"  {v['dict'][5:8]} inverted={'y' if v['inv'] else 'n'} x{v['up']} contrast={'y' if v['clahe'] else 'n'}: "
                  f"{nm:3d} markers, {nc:3d} board corners")
            if best is None or (nc, nm) > best[0]:
                best = ((nc, nm), mc, cc)
        vis = img.copy()
        if best[1]:
            cv2.polylines(vis, [m.reshape(-1, 2).astype(np.int32) for m in best[1]], True, (0, 0, 255), 3)
        if best[2] is not None:
            for x, y in best[2]:
                cv2.circle(vis, (int(x), int(y)), 6, (0, 255, 0), -1)
        cv2.imwrite(f"{name}_found.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("\nSaved dbg_*.jpg (raw frames) and dbg_*_found.jpg (red = markers found, green = board corners found)")


if __name__ == "__main__":
    main()
