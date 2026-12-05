#!/usr/bin/env python3
"""Tell me what the filmed cameras give us to calibrate with. Moves and changes nothing.

For one run (or several), and the calibration videos, it reports:
  - each video's size, frame rate, length (and the calibration videos': they must match)
  - whether a checkerboard is visible in frame 0 of the Xtion and of each camera,
    and its inner-corner count
and saves frame 0 of every camera (with any board found drawn on it) to probe/.

Usage (Mac, from video-processing/):
  python3 calib/probe.py runs/pick_place/run01 runs/stack2/run01 --calib raw/CALIBRATION_*.MOV raw/CALIBRATION_*.mov
Send me the printout and the probe/ folder (zip it).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

SIZES = [(c, r) for c in range(11, 3, -1) for r in range(c, 2, -1)]   # inner corners, biggest first


def find_board(img, sizes=None):
    """(cols, rows), corners for the biggest checkerboard found, or (None, None)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = min(1.0, 1280 / max(g.shape))
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    for size in sizes or SIZES:
        ok, c = cv2.findChessboardCornersSB(small, size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            return size, c / s
    return None, None


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, f0 = cap.read()
    return (f0.shape[1], f0.shape[0]) if ok else None, fps, n, f0 if ok else None


def report(name, img, out):
    size, c = find_board(img)
    vis = img.copy()
    if size:
        cv2.drawChessboardCorners(vis, size, c.astype(np.float32), True)
    cv2.imwrite(str(out), vis)
    return f"board {size[0]}x{size[1]} inner corners" if size else "no checkerboard found"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--calib", nargs="*", default=[])
    a = ap.parse_args()
    out = Path("probe")
    out.mkdir(exist_ok=True)
    for r in map(Path, a.runs):
        tag = f"{r.parent.name}_{r.name}"
        print(f"\n== {r}")
        x0 = sorted((r / "xtion" / "rgb").glob("*.png"))
        if x0:
            img = cv2.imread(str(x0[0]))
            print(f"  xtion   {img.shape[1]}x{img.shape[0]}, {len(x0)} frames  | "
                  + report("xtion", img, out / f"{tag}_xtion.jpg"))
        for v in sorted(r.glob("*.mp4")):
            if v.stem not in ("mac", "ipad", "phone"):
                continue
            size, fps, n, f0 = video_info(v)
            if f0 is None:
                print(f"  {v.stem:7s} unreadable")
                continue
            print(f"  {v.stem:7s} {size[0]}x{size[1]}, {fps:.2f} fps, {n} frames ({n / max(fps, 1e-6):.1f} s)  | "
                  + report(v.stem, f0, out / f"{tag}_{v.stem}.jpg"))
    for c in map(Path, a.calib):
        size, fps, n, f0 = video_info(c)
        if f0 is None:
            print(f"\n{c}: unreadable")
            continue
        cap = cv2.VideoCapture(str(c))
        found = []
        for k in np.linspace(0, max(n - 1, 0), 8).astype(int):         # 8 frames through the video
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, f = cap.read()
            if ok:
                bs, _ = find_board(f)
                found.append(f"{bs[0]}x{bs[1]}" if bs else "-")
        print(f"\n{c.name}: {size[0]}x{size[1]}, {fps:.2f} fps, {n} frames | board in 8 sampled frames: {' '.join(found)}")
        report(c.stem, f0, out / f"calib_{c.stem}.jpg")
    print(f"\nframes saved in {out}/ - zip it and send it with this printout")


if __name__ == "__main__":
    main()