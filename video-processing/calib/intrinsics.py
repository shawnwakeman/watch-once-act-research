#!/usr/bin/env python3
"""Lens calibration (intrinsics K + distortion D) of a filmed camera from its checkerboard
video (the CALIBRATION_*.MOV you recorded).

  1. read about 3 frames a second, find the board in each (corner count from --board,
     or found automatically as in probe.py)
  2. keep sharp frames, spread through the video (at most 40)
  3. OpenCV calibrateCamera; frames whose error is > 2x the median are dropped, refit
The square size doesn't matter for K and D (it only scales the board).

Usage (Mac, from video-processing/):
  python3 calib/intrinsics.py raw/calibration/CALIBRATION_MAC.mov    --board 9x6 --out calib/mac.yaml   --like runs/stack2/run01/mac.mp4
  python3 calib/intrinsics.py raw/calibration/CALIBRATION_IPAD.MOV   --board 9x6 --out calib/ipad.yaml  --like runs/stack2/run01/ipad.mp4
  python3 calib/intrinsics.py raw/calibration/CALIBRATION_IPHONE.MOV --board 9x6 --out calib/phone.yaml --like runs/stack2/run01/phone.mp4
--like: a demo video from that camera; K is rescaled to its size if the calibration video
was recorded at another resolution with the same shape (refused if the shape differs).
Good result: error under 1 px.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from probe import SIZES, find_board


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--board", help="the full board's inner corners, e.g. 9x6: tried first, then its "
                    "sub-grids (a board partly out of view). Default: every size (slower)")
    ap.add_argument("--like", help="a demo video from the same camera (for its size)")
    ap.add_argument("--max-views", type=int, default=40)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / 3)))
    size = tuple(sorted((int(v) for v in a.board.lower().split("x")), reverse=True)) if a.board else None
    cands = [sz for sz in SIZES if sz[0] <= size[0] and sz[1] <= size[1]] if size else SIZES   # it, then its sub-grids
    views, img_size = [], None
    for k in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        if not ok:
            break
        img_size = (f.shape[1], f.shape[0])
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sz, c = find_board(f, cands)          # biggest grid in THIS frame: a board half out of view
        if sz is None:                        # still gives a smaller grid with the same squares
            continue
        sharp = cv2.Laplacian(g, cv2.CV_64F).var()
        views.append((k, sharp, c.reshape(-1, 1, 2).astype(np.float32), sz))
    if len(views) < 8:
        raise SystemExit(f"board found in only {len(views)} frames - need at least 8 (try --board CxR)")
    # sharp frames, spread through the video
    views.sort(key=lambda v: v[0])         # frame order
    med = np.median([v[1] for v in views])
    views = [v for v in views if v[1] >= 0.5 * med]
    idx = np.linspace(0, len(views) - 1, min(a.max_views, len(views))).astype(int)
    views = [views[i] for i in idx]
    from collections import Counter
    sizes = Counter(f"{v[3][0]}x{v[3][1]}" for v in views)
    print("grids used: " + ", ".join(f"{k} in {n}" for k, n in sizes.most_common()))

    def grid(sz):
        o = np.zeros((sz[0] * sz[1], 3), np.float32)
        o[:, :2] = np.mgrid[0:sz[0], 0:sz[1]].T.reshape(-1, 2)
        return o

    for rnd in range(2):
        obj = [grid(v[3]) for v in views]
        img = [v[2] for v in views]
        rms, K, D, rv, tv = cv2.calibrateCamera(obj, img, img_size, None, None)
        errs = []
        for o, i, r, t in zip(obj, img, rv, tv):
            p, _ = cv2.projectPoints(o, r, t, K, D)
            errs.append(float(np.sqrt(np.mean(np.sum((p - i) ** 2, axis=2)))))
        if rnd == 0:
            keep = np.array(errs) <= 2 * np.median(errs)
            views = [v for v, k in zip(views, keep) if k]
    print(f"{len(views)} views, reprojection error {rms:.2f} px, image {img_size[0]}x{img_size[1]}")
    print(f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f} | D {np.round(D.ravel(), 4).tolist()}")
    W, H = img_size
    if a.like:
        cap2 = cv2.VideoCapture(a.like)
        ok, f = cap2.read()
        if not ok:
            raise SystemExit(f"can't read {a.like}")
        w2, h2 = f.shape[1], f.shape[0]
        if (w2, h2) != (W, H):
            if abs(w2 / h2 - W / H) > 0.01:
                raise SystemExit(f"calibration video is {W}x{H} but the demo video is {w2}x{h2} - different shape "
                                 "(rotated? cropped?): can't reuse this calibration")
            s = w2 / W
            K = K.copy()
            K[0, 0] *= s
            K[1, 1] *= s
            K[0, 2] = (K[0, 2] + 0.5) * s - 0.5
            K[1, 2] = (K[1, 2] + 0.5) * s - 0.5
            print(f"rescaled to the demo video's {w2}x{h2}")
            W, H = w2, h2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(yaml.safe_dump({
        "source": str(a.video), "width": int(W), "height": int(H),
        "board": max(sizes, key=lambda k: int(k.split("x")[0]) * int(k.split("x")[1])),
        "views": len(views), "rms_px": round(float(rms), 3),
        "K": [float(v) for v in K.ravel()], "D": [float(v) for v in D.ravel()]}, sort_keys=False))
    print(f"-> {a.out}" + ("" if rms < 1.0 else "   (error over 1 px: check the board video is sharp)"))


if __name__ == "__main__":
    main()