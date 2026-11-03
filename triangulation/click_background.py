"""
Hand-picked BACKGROUND points in 3D (real mm), for giving VGGT a ruler.

Why: the automatic room cloud matches look-alike spots along the epipolar line
(binder clips, rails...). Those still pass the 2-px check but have the wrong depth.
Clicking the same spot yourself in both views avoids that.

In Colab (Drive mounted, extrinsics.json in /content):
    from click_background import run
    run(PRIMARY, SECONDARY, frame=3128)

How it works
  1. Primary: click 15-20 background spots you can ALSO see in Secondary
     (binder clip corners, rail ends, cabinet door corners...). Spread them from
     near to far. Avoid the jerboa.
  2. Secondary: each Primary click becomes a numbered coloured line. Click spot #1
     on line 1, spot #2 on line 2, and so on, in order.
  3. Each Secondary click is snapped onto its line, and the pair is triangulated.
     A click far from its line is flagged (wrong spot, or the spot isn't visible).

Outputs: background_points_3d.csv  (X_mm,Y_mm,Z_mm,line_px - same first 3 columns
         as room_cloud.csv, so it goes straight into vggt/anchor_vggt_with_room.py),
         background_check.png
"""
import base64
import json

import cv2
import numpy as np

from tail_3d import load_cal, view

COLORS = [(255, 64, 64), (64, 200, 255), (255, 210, 0), (120, 255, 120), (255, 120, 255),
          (255, 150, 40), (0, 255, 200), (180, 140, 255)]


def click(img_rgb, title, howto, expected=None):
    """Show an RGB image full-size in Colab, click numbered points, press Done."""
    from google.colab.output import eval_js
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    b64 = base64.b64encode(buf).decode()
    h, w = img_rgb.shape[:2]
    need = "null" if expected is None else str(int(expected))
    js = f"""
    new Promise(resolve => {{
      const need = {need};
      const box = document.createElement('div');
      box.style.cssText = 'font:15px sans-serif;margin:8px 0';
      box.innerHTML = '<b>{title}</b><br>{howto}<br>';
      const undo = document.createElement('button'); undo.textContent = 'Undo';
      const done = document.createElement('button'); done.textContent = 'Done';
      done.style.marginLeft = '8px';
      const info = document.createElement('span'); info.style.marginLeft = '12px';
      box.appendChild(undo); box.appendChild(done); box.appendChild(info);
      const wrap = document.createElement('div');
      wrap.style.cssText = 'overflow:auto;max-height:750px;max-width:100%;border:1px solid #888;margin-top:6px';
      const cv = document.createElement('canvas'); cv.width = {w}; cv.height = {h};
      cv.style.cursor = 'crosshair';
      wrap.appendChild(cv); box.appendChild(wrap); document.body.appendChild(box);
      const ctx = cv.getContext('2d'); const im = new Image(); const pts = [];
      function draw() {{
        ctx.drawImage(im, 0, 0);
        ctx.font = 'bold 22px sans-serif'; ctx.lineWidth = 3;
        pts.forEach((p, i) => {{
          ctx.fillStyle = '#ffd400'; ctx.strokeStyle = '#000';
          ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, 7); ctx.fill(); ctx.stroke();
          ctx.strokeText(String(i + 1), p[0] + 9, p[1] - 9); ctx.fillText(String(i + 1), p[0] + 9, p[1] - 9);
        }});
        info.textContent = pts.length + (need ? ' of ' + need : '') + ' points'
          + (need && pts.length < need ? '  - next: #' + (pts.length + 1) : '');
      }}
      im.onload = () => {{ draw(); google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); }};
      im.src = 'data:image/jpeg;base64,{b64}';
      cv.onclick = e => {{ if (need && pts.length >= need) return; const r = cv.getBoundingClientRect();
        pts.push([(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]); draw(); }};
      undo.onclick = () => {{ pts.pop(); draw(); }};
      done.onclick = () => {{
        if (need && pts.length !== need) {{ info.textContent = 'click all ' + need + ' points first'; return; }}
        if (!need && pts.length < 6) {{ info.textContent = 'click at least 6 points (15-20 is best)'; return; }}
        box.remove(); resolve(JSON.stringify(pts)); }};
    }})"""
    return np.array(json.loads(eval_js(js)), float)


def patch_b64(img, p, half=110, zoom=2):
    """Zoomed crop of img around p with a red crosshair, as base64 jpg."""
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    pad = cv2.copyMakeBorder(rgb, half, half, half, half, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    x, y = int(round(p[0])) + half, int(round(p[1])) + half
    crop = cv2.resize(pad[y - half:y + half, x - half:x + half], None, fx=zoom, fy=zoom,
                      interpolation=cv2.INTER_NEAREST)
    c = half * zoom
    cv2.line(crop, (c - 30, c), (c - 8, c), (255, 40, 40), 2); cv2.line(crop, (c + 8, c), (c + 30, c), (255, 40, 40), 2)
    cv2.line(crop, (c, c - 30), (c, c - 8), (255, 40, 40), 2); cv2.line(crop, (c, c + 8), (c, c + 30), (255, 40, 40), 2)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf).decode()


def click_one_at_a_time(img_gray, ends, patches, title):
    """Secondary: show ONE epipolar line at a time + a zoom of that spot in Primary.
    Returns a list of [x, y] or None (skipped) per point."""
    from google.colab.output import eval_js
    ok, buf = cv2.imencode(".jpg", img_gray, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b64 = base64.b64encode(buf).decode()
    h, w = img_gray.shape[:2]
    js = f"""
    new Promise(resolve => {{
      const ends = {json.dumps([[list(map(float, e)) for e in es] for es in ends])};
      const patches = {json.dumps(patches)};
      const n = ends.length; const res = []; let k = 0;
      const box = document.createElement('div'); box.style.cssText = 'font:15px sans-serif;margin:8px 0';
      const head = document.createElement('div');
      const row = document.createElement('div'); row.style.cssText = 'display:flex;gap:12px;align-items:flex-start;margin-top:6px';
      const side = document.createElement('div'); side.style.cssText = 'flex:0 0 240px';
      const pimg = document.createElement('img'); pimg.style.cssText = 'width:220px;border:2px solid #ff2828';
      const ptxt = document.createElement('div'); ptxt.style.cssText = 'font-size:13px;margin-top:4px';
      ptxt.textContent = 'This spot in PRIMARY (red cross). Click the same thing on the yellow line.';
      const undo = document.createElement('button'); undo.textContent = 'Undo';
      const skip = document.createElement('button'); skip.textContent = "Can't see it - skip"; skip.style.marginLeft = '6px';
      const btns = document.createElement('div'); btns.style.marginTop = '8px'; btns.appendChild(undo); btns.appendChild(skip);
      side.appendChild(pimg); side.appendChild(ptxt); side.appendChild(btns);
      const wrap = document.createElement('div');
      wrap.style.cssText = 'overflow:auto;max-height:750px;flex:1;border:1px solid #888';
      const cv = document.createElement('canvas'); cv.width = {w}; cv.height = {h}; cv.style.cursor = 'crosshair';
      wrap.appendChild(cv); row.appendChild(side); row.appendChild(wrap);
      box.appendChild(head); box.appendChild(row); document.body.appendChild(box);
      const ctx = cv.getContext('2d'); const im = new Image();
      function draw() {{
        ctx.drawImage(im, 0, 0);
        ctx.font = 'bold 22px sans-serif';
        res.forEach((p, i) => {{ if (!p) return;
          ctx.fillStyle = '#4cff6a'; ctx.strokeStyle = '#000'; ctx.lineWidth = 3;
          ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, 7); ctx.fill(); ctx.stroke();
          ctx.strokeText(String(i + 1), p[0] + 9, p[1] - 9); ctx.fillText(String(i + 1), p[0] + 9, p[1] - 9); }});
        if (k < n && ends[k].length === 2) {{
          ctx.strokeStyle = '#ffe600'; ctx.lineWidth = 3; ctx.beginPath();
          ctx.moveTo(ends[k][0][0], ends[k][0][1]); ctx.lineTo(ends[k][1][0], ends[k][1][1]); ctx.stroke(); }}
        head.innerHTML = '<b>{title}</b> - spot <b>' + Math.min(k + 1, n) + ' of ' + n + '</b>'
          + (ends[k] && ends[k].length < 2 ? ' (its line is outside this image: press skip)' : '');
        if (k < n) pimg.src = 'data:image/jpeg;base64,' + patches[k];
      }}
      function next() {{ k++; if (k >= n) {{ box.remove(); resolve(JSON.stringify(res)); }} else draw(); }}
      im.onload = () => {{ draw(); google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); }};
      im.src = 'data:image/jpeg;base64,{b64}';
      cv.onclick = e => {{ const r = cv.getBoundingClientRect();
        res.push([(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]); next(); }};
      skip.onclick = () => {{ res.push(null); next(); }};
      undo.onclick = () => {{ if (k > 0) {{ res.pop(); k--; draw(); }} }};
    }})"""
    return json.loads(eval_js(js))


def line_ends(l, w, h):
    """Where the line a*x + b*y + c = 0 enters/leaves the image."""
    a, b, c = l
    pts = []
    for x in (0, w - 1):
        if abs(b) > 1e-9:
            y = -(a * x + c) / b
            if 0 <= y <= h - 1: pts.append((x, y))
    for y in (0, h - 1):
        if abs(a) > 1e-9:
            x = -(b * y + c) / a
            if 0 <= x <= w - 1: pts.append((x, y))
    return pts[:2]


def snap(q, l):
    """Closest point to q on line l, and how far q was from it (px)."""
    a, b, c = l
    d = (a * q[0] + b * q[1] + c) / np.hypot(a, b)
    return q - d * np.array([a, b]) / np.hypot(a, b), abs(d)


def run(primary, secondary, frame, calib="extrinsics.json", max_line_px=15, out="background_points_3d.csv"):
    import matplotlib
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    cal = load_cal(calib)
    im0 = view(primary, frame, cal["K0"], cal["D0"])
    im1 = view(secondary, frame + cal["offset"], cal["K1"], cal["D1"])
    h1, w1 = im1.shape[:2]

    # 1. Primary clicks
    p0 = click(cv2.cvtColor(im0, cv2.COLOR_GRAY2RGB), f"PRIMARY frame {frame}",
               "Click 15-20 BACKGROUND spots you can also see in Secondary (clip corners, rail ends, "
               "door corners). Spread them near to far. Avoid the jerboa.")
    n = len(p0)

    # show Primary with numbers, so you remember what each number is
    ref = cv2.cvtColor(im0, cv2.COLOR_GRAY2RGB)
    for i, p in enumerate(p0):
        c = COLORS[i % len(COLORS)]
        cv2.circle(ref, tuple(p.astype(int)), 10, c, 3)
        cv2.putText(ref, str(i + 1), tuple((p + [12, -12]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, 3)
    cv2.imwrite("background_primary_numbered.png", cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
    display(Image("background_primary_numbered.png", width=900))

    # 2. Secondary: one epipolar line at a time, with a zoom of that spot in Primary
    lines = [cal["F"] @ np.r_[p, 1] for p in p0]
    ends = [line_ends(l, w1, h1) for l in lines]
    patches = [patch_b64(im0, p) for p in p0]
    p1 = click_one_at_a_time(im1, ends, patches, f"SECONDARY frame {frame + cal['offset']}")

    # 3. snap + triangulate (skipped spots are dropped)
    kept_idx = [i for i in range(n) if p1[i] is not None]
    if len(kept_idx) < n:
        print(f"  Skipped {n - len(kept_idx)} spot(s) you couldn't see in Secondary: "
              f"{[i + 1 for i in range(n) if p1[i] is None]}")
    rows = []
    for i in kept_idx:
        q, dist = snap(np.array(p1[i], float), lines[i])
        X = cv2.triangulatePoints(cal["P0"], cal["P1"], p0[i].reshape(2, 1), q.reshape(2, 1))
        X = X[:3, 0] / X[3, 0]
        rows.append((*X, dist, *p0[i], *q))
    if not rows:
        print("No spots clicked in Secondary."); return np.empty((0, 4))
    rows = np.array(rows)
    num = [i + 1 for i in kept_idx]          # the spot numbers you saw while clicking
    bad = rows[:, 3] > max_line_px
    for i in np.where(bad)[0]:
        print(f"  #{num[i]}: your Secondary click was {rows[i, 3]:.0f} px from its line -> left out "
              f"(probably not the same spot)")
    good = rows[~bad & (rows[:, 2] > 0)]
    np.savetxt(out, good[:, :4], delimiter=",", header="X_mm,Y_mm,Z_mm,line_px", comments="", fmt="%.2f")
    if not len(good):
        print("No background points kept."); return good
    z = good[:, 2]
    print(f"\n{len(good)} of {n} background points kept. Depth from Primary: "
          f"{z.min() / 1000:.2f} - {z.max() / 1000:.2f} m (median {np.median(z) / 1000:.2f} m)")
    if len(good) and z.max() - z.min() < 300:
        print("  Tip: these are all at about the same depth. Add some nearer and farther points so the "
              "ruler's stretch (a) can be measured.")
    print(f"Saved {out}")

    # check figure
    fig, ax = plt.subplots(1, 2, figsize=(18, 6))
    ax[0].imshow(im0, cmap="gray"); ax[1].imshow(im1, cmap="gray")
    cmap = matplotlib.colormaps["viridis_r"]
    zn = (rows[:, 2] - z.min()) / max(np.ptp(z), 1)
    for i, r in enumerate(rows):
        col = "red" if bad[i] else cmap(np.clip(zn[i], 0, 1))
        ax[0].plot(r[4], r[5], "o", ms=9, mfc="none", mec=col, mew=2)
        ax[1].plot(r[6], r[7], "o", ms=9, mfc="none", mec=col, mew=2)
        lab = f"{num[i]}" + ("" if bad[i] else f": {r[2] / 1000:.2f} m")
        ax[0].annotate(lab, (r[4], r[5]), color=col, xytext=(6, -6), textcoords="offset points", fontsize=9)
        ax[1].annotate(str(num[i]), (r[6], r[7]), color=col, xytext=(6, -6), textcoords="offset points", fontsize=9)
    ax[0].set_title("Primary: my background points (label = depth)"); ax[1].set_title("Secondary (snapped onto lines)")
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig("background_check.png", dpi=110); plt.close()
    display(Image("background_check.png"))
    return good
