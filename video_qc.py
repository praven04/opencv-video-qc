#!/usr/bin/env python3
"""OpenCV video QC: finds scene cuts, black segments and frozen segments, and checks the spec.

usage:
  video_qc.py video.mp4 [--width W --height H --fps F]   # report + spec check
  video_qc.py --selftest                                  # builds a clip with known defects and verifies detection
Exit code: 0 = ok, 1 = spec/defect failure.
"""
import sys, argparse, tempfile, os
import cv2
import numpy as np

CUT_T, BLACK_T, FREEZE_T, MIN_RUN = 40.0, 12.0, 0.5, 10   # thresholds (frames for MIN_RUN)

def analyze(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(3)), int(cap.get(4))
    prev, cuts, black, frozen = None, [], [], []
    bstart = fstart = None
    i = -1
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        g = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY)
        # black frames
        if g.mean() < BLACK_T:
            bstart = i if bstart is None else bstart
        elif bstart is not None:
            black.append((bstart, i - 1)); bstart = None
        if prev is not None:
            d = cv2.absdiff(g, prev).mean()
            if d > CUT_T:
                cuts.append(i)
            # frozen frames
            if d < FREEZE_T:
                fstart = i - 1 if fstart is None else fstart
            elif fstart is not None:
                frozen.append((fstart, i - 1)); fstart = None
        prev = g
    n = i + 1
    if bstart is not None: black.append((bstart, n - 1))
    if fstart is not None: frozen.append((fstart, n - 1))
    cap.release()
    long_run = lambda runs: [(a, b) for a, b in runs if b - a + 1 >= MIN_RUN]
    # black runs also look frozen; report them only as black
    frozen = [r for r in long_run(frozen) if not any(a <= r[0] and r[1] <= b for a, b in black)]
    return dict(w=w, h=h, fps=fps, frames=n, cuts=cuts, black=long_run(black), frozen=frozen)

def make_test_clip(path, fps=25):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    def scene(seed, n):
        rng = np.random.default_rng(seed)
        base = rng.integers(60, 255, 3).astype(np.uint8)
        for k in range(n):
            f = np.full((240, 320, 3), base, np.uint8)
            cv2.circle(f, (20 + k * 5 % 280, 120), 25, (0, 0, 0), -1)  # moving ball -> not frozen
            vw.write(f)
    scene(1, 50)                                       # frames   0-49
    scene(2, 50)                                       # frames  50-99  -> cut at 50
    for _ in range(25): vw.write(np.zeros((240, 320, 3), np.uint8))   # 100-124 black
    still = np.full((240, 320, 3), (200, 80, 40), np.uint8)
    for _ in range(40): vw.write(still)                # 125-164 frozen
    scene(3, 50)                                       # 165-214
    vw.release()

def selftest():
    p = os.path.join(tempfile.mkdtemp(), "t.mp4")
    make_test_clip(p)
    r = analyze(p)
    print(r)
    ok = (50 in r["cuts"] and any(a >= 99 and b <= 125 and b - a >= 20 for a, b in r["black"])
          and any(a >= 124 and b <= 166 and b - a >= 35 for a, b in r["frozen"]))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--width", type=int); ap.add_argument("--height", type=int); ap.add_argument("--fps", type=float)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.video:
        ap.error("video required")
    r = analyze(a.video)
    t = lambda i: f"{i / r['fps']:.2f}s"
    print(f"{r['w']}x{r['h']} @ {r['fps']:.2f} fps, {r['frames']} frames")
    print("scene cuts :", [t(i) for i in r["cuts"]] or "none")
    print("black      :", [f"{t(x)}-{t(y)}" for x, y in r["black"]] or "none")
    print("frozen     :", [f"{t(x)}-{t(y)}" for x, y in r["frozen"]] or "none")
    bad = []
    if a.width and r["w"] != a.width: bad.append(f"width {r['w']} != {a.width}")
    if a.height and r["h"] != a.height: bad.append(f"height {r['h']} != {a.height}")
    if a.fps and abs(r["fps"] - a.fps) > 0.01: bad.append(f"fps {r['fps']:.2f} != {a.fps}")
    if r["black"]: bad.append("black segment found")
    if r["frozen"]: bad.append("frozen segment found")
    print("FAIL: " + "; ".join(bad) if bad else "PASS")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
