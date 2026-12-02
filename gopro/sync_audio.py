"""
Sync the 5 GoPros within one take by matching their SOUND.

Every GoPro records audio. The same noises (voices, clicks, the jerboa landing) reach all
cameras at the same moment, so sliding one camera's audio until it lines up with the reference
camera's gives the time offset between them (to about 1 ms, far finer than one 120 fps frame).

Usage (in ~/Downloads, next to the jerb/ folder):
  python3 sync_audio.py --take 8 --ref G4 --all_pairs     (recommended: checks all 10 camera pairs)
  python3 sync_audio.py --take 7 --ref G4 --all_pairs
Uses ffmpeg to pull the audio. Writes sync_take<N>.json:
  offset_s[camera]   = how many seconds LATER that camera started recording than the reference
  frame of reference camera = frame of other camera + offset_frames[camera]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

TAKES = {  # take -> {camera: file number}, from matched_takes.csv
    7: {"GoPro1": "010516", "Goropro2": "010037", "G3": "010754", "G4": "010041", "G5": "012543"},
    8: {"GoPro1": "010517", "Goropro2": "010038", "G3": "010755", "G4": "010042", "G5": "012544"},
    6: {"GoPro1": "010515", "Goropro2": "010036", "G3": "010753", "G4": "010040", "G5": "012542"},
    5: {"GoPro1": "010514", "Goropro2": "010035", "G3": "010752", "G4": "010039", "G5": "012541"},
    9: {"GoPro1": "010518", "Goropro2": "010039", "G3": "010756", "G4": "010043", "G5": "012545"},
}
SR = 8000          # audio sample rate used for matching (Hz); plenty for timing


def find_video(root, cam, num):
    d = os.path.join(root, cam)
    for f in os.listdir(d):
        if f.upper() in (f"GX{num}.MP4", f"GH{num}.MP4"):
            return os.path.join(d, f)
    sys.exit(f"Can't find GX{num}.MP4 in {d}")


def audio(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32)
    if len(a) == 0:
        sys.exit(f"No audio in {path}")
    return a


def envelope(a):
    """Loudness over time (10 ms steps): robust to different microphones/gains."""
    hop = SR // 100
    n = len(a) // hop
    e = np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-6
    e = np.log(e)
    return (e - e.mean()) / (e.std() + 1e-9)


def xcorr_lag(ref, other, max_lag, excl):
    """Best k (samples) such that ref[t + k] lines up with other[t], via FFT cross-correlation.
    clarity = best score / best score more than `excl` samples away (how unambiguous the match is)."""
    n = 1 << int(np.ceil(np.log2(len(ref) + len(other))))
    c = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(other, n)), n)   # c[k] = sum ref[t+k] other[t]
    lags = np.r_[np.arange(0, max_lag + 1), np.arange(-max_lag, 0)]
    vals = c[lags % n]
    i = int(np.argmax(vals))
    far = vals[np.abs(lags - lags[i]) > excl]
    clarity = float(vals[i] / far.max()) if len(far) and far.max() > 0 else float("inf")
    return int(lags[i]), clarity


def pair_offset(A, E, ref, c, max_lag_s):
    """Seconds by which camera c started later than camera ref, and how clear the match is."""
    k_e, clar = xcorr_lag(E[ref], E[c], int(max_lag_s * 100), excl=50)
    k = k_e * (SR // 100)
    s0 = max(0, -k) + SR
    N = min(60 * SR, len(A[c]) - s0, len(A[ref]) - (s0 + k)) - SR
    if N > SR:
        o = A[c][s0:s0 + N]; r = A[ref][s0 + k:s0 + k + N]
        f, _ = xcorr_lag(r - r.mean(), o - o.mean(), int(0.02 * SR), excl=int(0.002 * SR))
        k += f
    return k / SR, clar


def solve_all_pairs(A, E, cams, ref, max_lag_s, fps):
    """Measure every camera pair, then find the one offset per camera that fits all pairs best
    (weighted by clarity), dropping pairs that disagree with the rest."""
    pairs = []
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            d, cl = pair_offset(A, E, a, b, max_lag_s)       # b started d s later than a
            pairs.append([a, b, d, cl, True])
    idx = {c: i for i, c in enumerate(cams)}
    for _ in range(len(pairs)):
        rows, rhs, w = [], [], []
        for a, b, d, cl, use in pairs:
            if not use or cl < 1.3: continue
            r = np.zeros(len(cams)); r[idx[b]] = 1; r[idx[a]] = -1
            rows.append(r); rhs.append(d); w.append(cl)
        r = np.zeros(len(cams)); r[idx[ref]] = 1; rows.append(r); rhs.append(0); w.append(1e3)
        W = np.sqrt(np.array(w))[:, None]
        x = np.linalg.lstsq(np.array(rows) * W, np.array(rhs) * W[:, 0], rcond=None)[0]
        res = [(abs(d - (x[idx[b]] - x[idx[a]])) * fps, k) for k, (a, b, d, cl, use) in enumerate(pairs) if use and cl >= 1.3]
        worst = max(res) if res else (0, None)
        if worst[0] <= 0.5: break
        pairs[worst[1]][4] = False                          # drop the most inconsistent pair, re-solve
    print(f"\n{'pair':22s} {'measured':>9s} {'fitted':>8s} {'clarity':>8s}  (frames)")
    for a, b, d, cl, use in pairs:
        fit = (x[idx[b]] - x[idx[a]]) * fps
        tag = "" if use and cl >= 1.3 else ("  dropped: weak" if cl < 1.3 else "  dropped: disagrees with the others")
        print(f"{a + ' -> ' + b:22s} {d * fps:+9.2f} {fit:+8.2f} {cl:8.2f}{tag}")
    used = {c: sum(1 for a, b, d, cl, u in pairs if u and cl >= 1.3 and c in (a, b)) for c in cams}
    return {c: x[idx[c]] for c in cams}, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", type=int, required=True)
    ap.add_argument("--root", default="jerb")
    ap.add_argument("--ref", default="GoPro1")
    ap.add_argument("--fps", type=float, default=119.88)
    ap.add_argument("--max_lag_s", type=float, default=30)
    ap.add_argument("--all_pairs", action="store_true",
                    help="measure all 10 camera pairs and fit one consistent set of offsets (recommended)")
    a = ap.parse_args()
    cams = TAKES[a.take]
    print(f"Take {a.take}: reading audio...")
    A = {c: audio(find_video(a.root, c, n)) for c, n in cams.items()}
    ref = A[a.ref]
    E = {c: envelope(x) for c, x in A.items()}
    out = {"take": a.take, "reference": a.ref, "fps": a.fps, "offset_s": {}, "offset_frames": {}, "clarity": {}}
    if a.all_pairs:
        offs, used = solve_all_pairs(A, E, list(cams), a.ref, a.max_lag_s, a.fps)
        print(f"\n{'camera':10s} {'starts later than ' + a.ref + ' by':>32s} {'frames':>8s} {'pairs used':>11s}")
        for c in cams:
            out["offset_s"][c] = round(float(offs[c]), 4); out["offset_frames"][c] = round(float(offs[c]) * a.fps, 2)
            out["clarity"][c] = f"{used[c]} pairs"
            flag = "   <- fewer than 2 good pairs, check by eye" if used[c] < 2 else ""
            print(f"{c:10s} {offs[c]:+31.3f}s {offs[c] * a.fps:+8.1f} {used[c]:>11d}{flag}")
    else:
        print(f"\n{'camera':10s} {'starts later than ' + a.ref + ' by':>32s} {'frames':>8s} {'clarity':>8s}")
        for c in cams:
            if c == a.ref:
                out["offset_s"][c] = 0.0; out["offset_frames"][c] = 0; out["clarity"][c] = None
                print(f"{c:10s} {'(reference)':>32s}"); continue
            off, clar = pair_offset(A, E, a.ref, c, a.max_lag_s)
            out["offset_s"][c] = round(off, 4); out["offset_frames"][c] = round(off * a.fps, 2); out["clarity"][c] = round(clar, 2)
            flag = "" if clar >= 1.3 else "   <- weak match, check by eye"
            print(f"{c:10s} {off:+31.3f}s {off * a.fps:+8.1f} {clar:8.2f}{flag}")
    json.dump(out, open(f"sync_take{a.take}.json", "w"), indent=2)
    print(f"\nframe in {a.ref} = frame in camera + offset_frames[camera]   (saved sync_take{a.take}.json)")
    print("Clarity = how much the best match beats the next best; above ~1.3 is a clear match.")


if __name__ == "__main__":
    main()
