"""
3D points along the jerboa TAIL from the two calibrated cameras.

In Colab (after mounting Drive, with extrinsics.json in /content):
    from tail_3d import preview, run
    preview(PRIMARY, SECONDARY)              # thumbnails -> pick a frame where the tail shows in BOTH
    run(PRIMARY, SECONDARY, frame=1200)      # click the tail in each view, get 3D points

How it works
  1. You click along the tail, BASE -> TIP, in Primary, then in Secondary.
  2. The Primary tail is split into N evenly spaced points.
  3. For each point, its epipolar line is drawn in Secondary; where that line
     crosses your Secondary tail clicks is the SAME tail spot.
  4. Each pair is triangulated -> (x, y, z) in mm (Primary's coordinates).

Outputs: tail_points_3d.csv, tail_3d.png, tail_check.png
"""
import base64
import json

import cv2
import numpy as np

N_POINTS = 20


# ------------------------------------------------------------------ calibration
def load_cal(path="extrinsics.json"):
    c = json.load(open(path))
    K0, D0, K1, D1 = (np.array(c[k], float) for k in ("K0", "D0", "K1", "D1"))
    R, t = np.array(c["R"], float), np.array(c["t"], float).reshape(3)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K1).T @ tx @ R @ np.linalg.inv(K0)
    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K1 @ np.hstack([R, t.reshape(3, 1)])
    off = int(c.get("frame_offset_secondary_minus_primary", 0))
    return dict(K0=K0, D0=D0, K1=K1, D1=D1, F=F, P0=P0, P1=P1, offset=off)


# ------------------------------------------------------------------ images
def grab(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {idx} of {path} (it has {n} frames)")
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def brighten(g):
    lo, hi = np.percentile(g, 1), np.percentile(g, 99.5)
    g = np.clip((g.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)


def view(path, idx, K, D):
    """Undistorted + brightened frame, so clicked pixels can be used with K directly."""
    return brighten(cv2.undistort(grab(path, idx), K, D))


def preview(primary, secondary, n=8, calib="extrinsics.json"):
    """Show n frames from both cameras side by side, to pick one where the tail is clear."""
    import matplotlib.pyplot as plt
    cal = load_cal(calib)
    total = int(cv2.VideoCapture(primary).get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, total - 1 - abs(cal["offset"]), n).astype(int)
    fig, ax = plt.subplots(n, 2, figsize=(14, 3.2 * n))
    for r, i in enumerate(idx):
        ax[r, 0].imshow(view(primary, i, cal["K0"], cal["D0"]), cmap="gray")
        ax[r, 1].imshow(view(secondary, i + cal["offset"], cal["K1"], cal["D1"]), cmap="gray")
        ax[r, 0].set_title(f"Primary  frame {i}"); ax[r, 1].set_title(f"Secondary  frame {i + cal['offset']}")
        ax[r, 0].axis("off"); ax[r, 1].axis("off")
    plt.tight_layout(); plt.show()


# ------------------------------------------------------------------ clicking (Colab)
def click_points(img, title):
    """Full-resolution image in the notebook; click points, then press Done."""
    from google.colab.output import eval_js
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b64 = base64.b64encode(buf).decode()
    h, w = img.shape[:2]
    js = f"""
    new Promise(resolve => {{
      const box = document.createElement('div');
      box.style.cssText = 'font:15px sans-serif;margin:8px 0';
      box.innerHTML = '<b>{title}</b><br>Click along the tail from BASE to TIP (6-15 clicks). '
        + 'Scroll to the tail if needed.<br>';
      const undo = document.createElement('button'); undo.textContent = 'Undo';
      const done = document.createElement('button'); done.textContent = 'Done';
      done.style.marginLeft = '8px';
      const info = document.createElement('span'); info.style.marginLeft = '12px';
      box.appendChild(undo); box.appendChild(done); box.appendChild(info);
      const wrap = document.createElement('div');
      wrap.style.cssText = 'overflow:auto;max-height:700px;max-width:100%;border:1px solid #888;margin-top:6px';
      const cv = document.createElement('canvas'); cv.width = {w}; cv.height = {h};
      cv.style.cursor = 'crosshair';
      wrap.appendChild(cv); box.appendChild(wrap); document.body.appendChild(box);
      const ctx = cv.getContext('2d'); const im = new Image(); const pts = [];
      function draw() {{
        ctx.drawImage(im, 0, 0);
        ctx.strokeStyle = '#ff2d6f'; ctx.fillStyle = '#ffd400'; ctx.lineWidth = 2;
        ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
        pts.forEach((p, i) => {{ ctx.beginPath(); ctx.arc(p[0], p[1], i ? 4 : 7, 0, 7); ctx.fill(); }});
        info.textContent = pts.length + ' points' + (pts.length ? '  (big dot = base)' : '');
      }}
      im.onload = () => {{ draw(); google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); }};
      im.src = 'data:image/jpeg;base64,{b64}';
      cv.onclick = e => {{ const r = cv.getBoundingClientRect();
        pts.push([(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]); draw(); }};
      undo.onclick = () => {{ pts.pop(); draw(); }};
      done.onclick = () => {{ if (pts.length < 2) {{ info.textContent = 'need at least 2 points'; return; }}
        box.remove(); resolve(JSON.stringify(pts)); }};
    }})"""
    return np.array(json.loads(eval_js(js)), float)


# ------------------------------------------------------------------ geometry
def resample(poly, n):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, poly[:, 0]), np.interp(u, s, poly[:, 1])], u / s[-1]


def crossings(line, poly):
    """All places the epipolar line crosses the Secondary polyline: (fraction along tail, point, angle)."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)] / seg.sum()
    v = poly @ line[:2] + line[2]                       # signed side of the line
    out = []
    for i in range(len(poly) - 1):
        if v[i] == v[i + 1] or np.sign(v[i]) * np.sign(v[i + 1]) > 0:
            continue
        a = v[i] / (v[i] - v[i + 1])
        d = poly[i + 1] - poly[i]
        ang = np.degrees(np.arcsin(min(1.0, abs(d @ line[:2]) / (np.linalg.norm(d) * np.hypot(*line[:2]) + 1e-9))))
        out.append((s[i] + a * (s[i + 1] - s[i]), poly[i] + a * d, ang))
    return out


def reconstruct(poly0, poly1, cal, n=N_POINTS, force_ends=True):
    """poly0/poly1: clicked tail (undistorted px), base->tip, in Primary/Secondary.
    Each Primary point is matched to a crossing of its epipolar line with the Secondary tail;
    when a line crosses the tail several times, pick crossings that keep going base->tip (no going back).
    force_ends=False: don't assume both polylines start/end at the same tail spot (e.g. one view's base
    is hidden behind the body, or the polylines come from masks rather than clicks)."""
    pts0, frac = resample(poly0, n)
    cands = []
    for k, (p, f) in enumerate(zip(pts0, frac)):
        if force_ends and k == 0:
            c = [(0.0, poly1[0], 90.0)]                 # base and tip were clicked directly
        elif force_ends and k == n - 1:
            c = [(1.0, poly1[-1], 90.0)]
        else:
            c = crossings(cal["F"] @ np.r_[p, 1], poly1)
        cands.append(c)
    # dynamic programming: choose one crossing per point (or skip it) so fractions never decrease
    keep = [k for k in range(n) if cands[k]]
    best = {}                                            # (k, j) -> (cost, prev)
    for idx, k in enumerate(keep):
        for j, (fb, _, _) in enumerate(cands[k]):
            cost = abs(fb - frac[k])
            prev = None
            for kk in keep[:idx]:
                for jj, (fp, _, _) in enumerate(cands[kk]):
                    if fp <= fb + 1e-6 and (kk, jj) in best:
                        skip = idx - keep.index(kk) - 1  # points skipped in between
                        c = best[(kk, jj)][0] + cost + 0.3 * skip
                        if prev is None or c < prev[0]:
                            prev = (c, (kk, jj))
            if prev is None:
                best[(k, j)] = (cost + 0.3 * idx, None)
            else:
                best[(k, j)] = prev
    if not best:
        return np.empty((0, 8))
    end = min(best, key=lambda kj: best[kj][0] + 0.3 * (len(keep) - 1 - keep.index(kj[0])))
    chain = []
    while end is not None:
        chain.append(end); end = best[end][1]
    rows = []
    for k, j in reversed(chain):
        p = pts0[k]; _, q, ang = cands[k][j]
        X = cv2.triangulatePoints(cal["P0"], cal["P1"], p.reshape(2, 1), q.reshape(2, 1))
        rows.append((*p, *q, *(X[:3, 0] / X[3, 0]), ang))
    return np.array(rows)        # cols: u0 v0 u1 v1 X Y Z crossing_angle


# ------------------------------------------------------------------ main
def run(primary, secondary, frame, calib="extrinsics.json", n=N_POINTS):
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    cal = load_cal(calib)
    im0 = view(primary, frame, cal["K0"], cal["D0"])
    im1 = view(secondary, frame + cal["offset"], cal["K1"], cal["D1"])
    poly0 = click_points(im0, f"PRIMARY frame {frame}")
    poly1 = click_points(im1, f"SECONDARY frame {frame + cal['offset']}")
    rows = reconstruct(poly0, poly1, cal, n)
    flipped = reconstruct(poly0, poly1[::-1], cal, n)        # in case the two views were clicked in opposite directions
    if len(flipped) > len(rows):
        print("Note: your Secondary clicks seem to go the opposite way (tip->base) - flipped them to match Primary.")
        poly1, rows = poly1[::-1], flipped
    if len(rows) < n // 2:
        print(f"Warning: only {len(rows)} of {n} points could be matched - check tail_check.png "
              f"(same colour should be the same tail spot in both views).")
    if len(rows) < 2:
        print("Could not match the two tails - the epipolar lines never crossed your Secondary clicks.")
        print("Check you clicked the same tail, base->tip, in both views.")
        return None
    X, ang = rows[:, 4:7], rows[:, 7]
    shaky = ang < 15            # line almost parallel to the tail -> position along the tail is uncertain
    seglen = np.linalg.norm(np.diff(X, axis=0), axis=1)
    print(f"{len(X)} tail points in 3D (of {n}).")
    print(f"Tail length along the points: {seglen.sum():.0f} mm")
    print(f"Base-to-tip straight distance: {np.linalg.norm(X[-1] - X[0]):.0f} mm")
    print(f"Distance from Primary: {np.median(X[:, 2]) / 1000:.2f} m")
    if shaky.any():
        print(f"{shaky.sum()} points are shaky (tail runs almost along the epipolar line there) - marked x.")

    np.savetxt("tail_points_3d.csv", np.c_[np.arange(len(X)), X, ang], delimiter=",",
               header="idx,X_mm,Y_mm,Z_mm,crossing_angle_deg", comments="", fmt="%.2f")

    # check image: clicks, matched points, and their epipolar lines
    v0, v1 = cv2.cvtColor(im0, cv2.COLOR_GRAY2BGR), cv2.cvtColor(im1, cv2.COLOR_GRAY2BGR)
    cv2.polylines(v0, [poly0.astype(np.int32)], False, (255, 120, 0), 2)
    cv2.polylines(v1, [poly1.astype(np.int32)], False, (255, 120, 0), 2)
    W = v1.shape[1]
    for k, r in enumerate(rows):
        c = tuple(int(x) for x in cv2.applyColorMap(np.uint8([[k * 255 // max(len(rows) - 1, 1)]]), cv2.COLORMAP_JET)[0, 0])
        l = cal["F"] @ np.r_[r[0], r[1], 1]
        if abs(l[1]) > 1e-9:
            cv2.line(v1, (0, int(-l[2] / l[1])), (W, int(-(l[2] + l[0] * W) / l[1])), c, 1)
        cv2.circle(v0, (int(r[0]), int(r[1])), 6, c, -1)
        cv2.circle(v1, (int(r[2]), int(r[3])), 6, c, -1)
    pad = 120
    def crop(v, poly):
        x0, y0 = np.maximum(poly.min(0).astype(int) - pad, 0)
        x1, y1 = poly.max(0).astype(int) + pad
        return v[y0:y1, x0:x1]
    a, b = crop(v0, poly0), crop(v1, poly1)
    hgt = 500
    a = cv2.resize(a, (int(a.shape[1] * hgt / a.shape[0]), hgt)); b = cv2.resize(b, (int(b.shape[1] * hgt / b.shape[0]), hgt))
    cv2.imwrite("tail_check.png", np.hstack([a, np.zeros((hgt, 10, 3), np.uint8), b]))

    fig = plt.figure(figsize=(12, 5))
    for i, (el, az, ttl) in enumerate([(20, -60, "3D view"), (90, -90, "from above")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.plot(X[:, 0], X[:, 2], -X[:, 1], "-", c="gray")
        sc = ax.scatter(X[:, 0], X[:, 2], -X[:, 1], c=np.arange(len(X)), cmap="jet", s=40)
        if shaky.any():
            ax.scatter(X[shaky, 0], X[shaky, 2], -X[shaky, 1], marker="x", c="k", s=80)
        ax.scatter(*X[0, [0, 2]], -X[0, 1], s=150, facecolors="none", edgecolors="k")
        ax.set_xlabel("x (mm)"); ax.set_ylabel("z depth (mm)"); ax.set_zlabel("up (mm)")
        rng = np.ptp(X, axis=0).max() / 2 + 5; m = X.mean(0)
        ax.set_xlim(m[0] - rng, m[0] + rng); ax.set_ylim(m[2] - rng, m[2] + rng); ax.set_zlim(-m[1] - rng, -m[1] + rng)
        ax.view_init(el, az); ax.set_title(ttl)
    fig.suptitle(f"Jerboa tail, frame {frame}: {len(X)} points, length {seglen.sum():.0f} mm  (circle = base, blue->red = base->tip)")
    plt.tight_layout(); plt.savefig("tail_3d.png", dpi=120); plt.close()
    display(Image("tail_check.png")); display(Image("tail_3d.png"))
    print("Saved tail_points_3d.csv, tail_check.png, tail_3d.png")
    return X
