"""
Click fixed landmarks (box corners, bolts, bracket holes) in one frame of each camera.

These points never move, so - unlike the hand-held board - camera timing can't spoil them. They pin down
cameras the board calibration left loose (G3, GoPro1). refine_extrinsics.py uses them.

How it works:
  1. The first camera (Goropro2) opens. Click 8-15 sharp, fixed points spread around the box -
     corners where frame bars meet, bolt heads, holes in the corner brackets. Each click gets a number.
     Pick points you think other cameras can see too. Press ENTER when done.
  2. Each other camera opens next to Goropro2's picture with the numbered points. Click the SAME points
     in the SAME order. If a point isn't visible in this camera, press S to skip it.
     U = undo the last click.   Use the magnifier in the toolbar to zoom, then press it again to click.
Saves landmarks.json.

Usage:  python3 click_landmarks.py --clip take7_clip
"""
import argparse
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ORDER = ["Goropro2", "G4", "G3", "GoPro1"]
plt.rcParams["keymap.save"] = []          # S is our "skip" key, not "save figure"
plt.rcParams["keymap.back"] = [k for k in plt.rcParams["keymap.back"] if k != "u"] if "u" in plt.rcParams["keymap.back"] else plt.rcParams["keymap.back"]


def load(clip, cam, frame):
    return np.asarray(Image.open(f"{clip}/{cam}/{frame:05d}.jpg").convert("RGB"))


def click_reference(img, cam):
    pts = []
    fig, ax = plt.subplots(figsize=(7, 11))
    ax.imshow(img); ax.set_title(f"{cam}: click fixed points (ENTER = done, U = undo)")
    marks = []

    def redraw():
        for m in marks:
            m.remove()
        marks.clear()
        for k, (x, y) in enumerate(pts):
            marks.append(ax.plot(x, y, "y+", ms=14, mew=2)[0])
            marks.append(ax.text(x + 15, y - 15, str(k + 1), color="yellow", fontsize=12, weight="bold"))
        fig.canvas.draw_idle()

    def on_click(e):
        if e.inaxes is ax and fig.canvas.toolbar.mode == "" and e.button == 1:
            pts.append((float(e.xdata), float(e.ydata))); redraw()

    def on_key(e):
        if e.key == "u" and pts:
            pts.pop(); redraw()
        elif e.key == "enter":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    return pts


def click_matching(ref_img, ref_pts, img, cam, ref_cam):
    got = []                                   # one entry per reference point: (x, y) or None
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 11))
    a0.imshow(ref_img); a0.set_title(f"{ref_cam} (reference)")
    for k, (x, y) in enumerate(ref_pts):
        a0.plot(x, y, "y+", ms=14, mew=2); a0.text(x + 15, y - 15, str(k + 1), color="yellow", fontsize=12, weight="bold")
    a1.imshow(img)
    ring = a0.plot([], [], "o", mfc="none", mec="red", ms=28, mew=2)[0]
    marks = []

    def redraw():
        for m in marks:
            m.remove()
        marks.clear()
        for k, p in enumerate(got):
            if p is not None:
                marks.append(a1.plot(p[0], p[1], "c+", ms=14, mew=2)[0])
                marks.append(a1.text(p[0] + 15, p[1] - 15, str(k + 1), color="cyan", fontsize=12, weight="bold"))
        k = len(got)
        if k < len(ref_pts):
            ring.set_data([ref_pts[k][0]], [ref_pts[k][1]])
            a1.set_title(f"{cam}: click point {k + 1} (circled on the left)   S = not visible, U = undo")
        else:
            ring.set_data([], []); a1.set_title(f"{cam}: all done - close the window")
        fig.canvas.draw_idle()

    def on_click(e):
        if e.inaxes is a1 and fig.canvas.toolbar.mode == "" and e.button == 1 and len(got) < len(ref_pts):
            got.append((float(e.xdata), float(e.ydata))); redraw()

    def on_key(e):
        if e.key == "s" and len(got) < len(ref_pts):
            got.append(None); redraw()
        elif e.key == "u" and got:
            got.pop(); redraw()
        elif e.key == "enter":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()
    return got + [None] * (len(ref_pts) - len(got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="take7_clip")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--cams", nargs="+", default=ORDER)
    a = ap.parse_args()
    ref_cam = a.cams[0]
    ref_img = load(a.clip, ref_cam, a.frame)
    ref_pts = click_reference(ref_img, ref_cam)
    if len(ref_pts) < 6:
        raise SystemExit("Need at least 6 points - run again.")
    out = {"frame": a.frame, "clip": a.clip, "points": {ref_cam: {str(k + 1): list(p) for k, p in enumerate(ref_pts)}}}
    for c in a.cams[1:]:
        got = click_matching(ref_img, ref_pts, load(a.clip, c, a.frame), c, ref_cam)
        out["points"][c] = {str(k + 1): list(p) for k, p in enumerate(got) if p is not None}
        print(f"{c}: {len(out['points'][c])} of {len(ref_pts)} points")
    json.dump(out, open("landmarks.json", "w"), indent=1)
    print("Saved landmarks.json")


if __name__ == "__main__":
    main()
