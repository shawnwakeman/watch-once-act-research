#!/usr/bin/env python3
"""Make every quality version that comes from the Xtion recording (no extra calibration
needed): L1 and all the edited versions.

  l1                    the Xtion's own color frames (depth comes later from Depth Anything)
  shake1/2/3            L1 + smooth random camera wobble (RMS 0.5 deg + 3 px / 1.5 deg + 8 px
                        / 3 deg + 16 px); the pipeline still assumes the camera stood still
  res320/160/80         L1 shrunk so it is 320 / 160 / 80 px wide; K scaled to match
  crf28/35/45           L1 re-encoded with H.264 at quality 28 / 35 / 45 (higher = worse)
  occ10/25/40           L1 + a grey patch drifting over the object, its area 10 / 25 / 40%
                        of the object's bounding box (the box comes from the L0 tracks)

Every edit uses a fixed random seed per run + version, so a rerun gives the same video.
Each version gets <run>/<version>.mp4 + <run>/<version>/{camera.yaml, frames.csv}. The
camera pose and intrinsics are the Xtion's (scaled for resN): a shaken or occluded video
is analysed as if it were a clean one from the same camera - the error that adds is
what is being measured.

Combinations (--combos): every mix of two or more properties at their middle level
(occ25, shake2, res160, crf35) - 6 pairs, 4 triples, all four = 11 versions named like
"shake2+res160". The edits are applied in the order a real camera would add them:
occlusion (in the scene), shake, resolution, compression; each part uses the SAME seed as
its single version, so "shake2+res160" has exactly shake2's wobble, shrunk like res160.

Usage (Mac, from video-processing/):
  python3 levels/make_levels.py runs/*/run*                 # all versions, all runs
  python3 levels/make_levels.py runs/*/run* --combos        # the 11 combinations
  python3 levels/make_levels.py --list-combos               # their names, comma-separated
  python3 levels/make_levels.py runs/*/run* --only l1,res160
  python3 levels/make_levels.py runs/*/run* --force         # redo existing ones
Then: python3 levels/depth_anything.py runs/*/run*
"""
import argparse
import itertools
import math
import re
import zlib

import cv2
import numpy as np

import vlib

SHAKE = {"shake1": (0.5, 3.0), "shake2": (1.5, 8.0), "shake3": (3.0, 16.0)}   # RMS deg, RMS px
RES = {"res320": 320, "res160": 160, "res80": 80}
CRF = {"crf28": 28, "crf35": 35, "crf45": 45}
OCC = {"occ10": 0.10, "occ25": 0.25, "occ40": 0.40}
ALL = ["l1", *SHAKE, *RES, *CRF, *OCC]
PATCH_BGR = (90, 90, 90)
COMBO_PARTS = ["occ25", "shake2", "res160", "crf35"]           # middle levels, in application order
COMBOS = ["+".join(c) for k in (2, 3, 4) for c in itertools.combinations(COMBO_PARTS, k)]
_ORDER = {"l": 0, "occ": 1, "shake": 2, "res": 3, "crf": 4}   # scene -> camera motion -> sensor -> encoder


def parts_of(name):
    """'occ25+shake2' -> ['occ25', 'shake2'] in the order the edits are applied."""
    return sorted(name.split("+"), key=lambda p: _ORDER.get(re.match(r"[a-z]+", p).group(), 9))


def rng_for(run, name):
    return np.random.default_rng(zlib.crc32(f"{run.parent.name}/{run.name}/{name}".encode()))


def smooth_noise(t, rng, f_lo=0.4, f_hi=3.0, n=6):
    """Smooth random signal over times t (s): a sum of sines, unit RMS."""
    s = np.zeros_like(t)
    for f in rng.uniform(f_lo, f_hi, n):
        s += np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi)) / math.sqrt(f)
    return s / (s.std() + 1e-12)


def shake(frames, t, rng, deg, px):
    h, w = frames[0].shape[:2]
    th, tx, ty = deg * smooth_noise(t, rng), px * smooth_noise(t, rng), px * smooth_noise(t, rng)
    out = []
    for f, a, x, y in zip(frames, th, tx, ty):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        M[:, 2] += (x, y)
        out.append(cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return out


def object_boxes(run, n):
    """Per frame: the object's bounding box from the L0 tracks (all tracked points, 5th-95th
    percentile, so a few strays don't stretch it)."""
    trk = np.load(run / "perception" / "xtion" / "tracks.npz")["tracks"]
    boxes = []
    for i in range(n):
        p = trk[min(i, len(trk) - 1)]
        lo, hi = np.percentile(p, 5, axis=0), np.percentile(p, 95, axis=0)
        boxes.append((lo, hi))
    return boxes


def occlude(frames, t, rng, cov, boxes):
    """A square grey patch with area = cov x the object's box, drifting smoothly over it."""
    ox, oy = 0.6 * np.tanh(smooth_noise(t, rng, 0.1, 0.6)), 0.6 * np.tanh(smooth_noise(t, rng, 0.1, 0.6))
    out = []
    for f, (lo, hi), a, b in zip(frames, boxes, ox, oy):
        f = f.copy()
        size = hi - lo
        side = math.sqrt(cov * max(size[0], 1) * max(size[1], 1))
        c = (lo + hi) / 2 + np.array([a, b]) * size / 2
        x0, y0 = (c - side / 2).astype(int)
        x1, y1 = (c + side / 2).astype(int)
        cv2.rectangle(f, (x0, y0), (x1, y1), PATCH_BGR, -1)
        out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--only", help="comma list of versions (default: all)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--combos", action="store_true", help="make the 11 combinations instead")
    ap.add_argument("--list-combos", action="store_true", help="print the combination names and stop")
    a = ap.parse_args()
    if a.list_combos:
        print(",".join(COMBOS))
        return
    if not a.runs:
        raise SystemExit("give the runs, e.g. runs/*/run*")
    names = COMBOS if a.combos else (a.only.split(",") if a.only else ALL)
    bad = [n for n in names if n not in ALL and n not in COMBOS]
    if bad:
        raise SystemExit(f"unknown version(s) {bad}; made here: {ALL} and the combinations {COMBOS}")
    if any(p in CRF for n in names for p in n.split("+")) and vlib._encoder() != "libx264":
        raise SystemExit("the compression versions need ffmpeg with libx264 (brew install ffmpeg)")

    for run in vlib.run_dirs(a.runs):
        todo = [n for n in names if a.force or not ((run / f"{n}.mp4").exists() and (run / n / "camera.yaml").exists())]
        if not todo:
            print(f"{run}: all done")
            continue
        files, times = vlib.xtion_frames(run)
        frames = [cv2.imread(str(f)) for f in files]
        t = times - times[0]
        K, D, size, T = vlib.xtion_camera(run)
        print(f"{run}: {len(frames)} frames -> {', '.join(todo)}")
        for n in todo:
            built = build(run, n, frames, t, K, size)
            if built is None:
                print(f"  {n}: skipped - needs the L0 tracks (perceive.py on xtion) for the object's position")
                continue
            out, Kn, sz, crf, how = built
            vlib.write_video(run / f"{n}.mp4", out, crf=crf)
            vlib.save_version(run, n, Kn, D, sz, T, times, how)
            if "+" in n:                                  # vlib doesn't know the combinations' level
                cy = run / n / "camera.yaml"
                cy.write_text(cy.read_text().replace("level: '?'", "level: C", 1))
            print(f"  {n}: {how}")


def build(run, n, frames, t, K, size):
    """One version (single or combination): (frames, K, size, crf, how), or None if the
    occlusion part has no L0 tracks to place its patch."""
    out, Kn, sz, crf, hows = frames, K, size, 12, []
    for p in parts_of(n):
        rng = rng_for(run, p)                             # each part: the seed of its single version
        if p == "l1":
            hows.append("Xtion RGB as is")
        elif p in OCC:
            if not (run / "perception" / "xtion" / "tracks.npz").exists():
                return None
            out = occlude(out, t, rng, OCC[p], object_boxes(run, len(out)))
            hows.append(f"grey patch, {int(100 * OCC[p])}% of the object's box")
        elif p in SHAKE:
            deg, px = SHAKE[p]
            out = shake(out, t, rng, deg, px)
            hows.append(f"shake RMS {deg} deg + {px} px")
        elif p in RES:
            w = RES[p]
            h = int(round(w * sz[1] / sz[0]))
            sc = np.array([w / sz[0], h / sz[1]])
            out = [cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in out]
            K2 = Kn.copy()
            K2[0, 0], K2[1, 1] = Kn[0, 0] * sc[0], Kn[1, 1] * sc[1]
            K2[0, 2], K2[1, 2] = (Kn[0, 2] + 0.5) * sc[0] - 0.5, (Kn[1, 2] + 0.5) * sc[1] - 0.5
            Kn, sz = K2, (w, h)
            hows.append(f"shrunk to {w}x{h}")
        elif p in CRF:
            crf = CRF[p]
            hows.append(f"H.264 crf {CRF[p]}")
    return out, Kn, sz, crf, " + ".join(hows)


if __name__ == "__main__":
    main()
