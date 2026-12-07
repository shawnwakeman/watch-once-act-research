#!/usr/bin/env python3
"""The real-depth arm: each Xtion-based version again, but with the Xtion's own depth
instead of Depth Anything, made to match that version's video the way a real RGB-D camera
with the same problem would:

  l1_td               depth as is: the same re-encoded video as l1 with real depth. Compared
                      with L0 this is the noise floor (re-encoding + the version pipeline)
  shake1/2/3_td       depth shaken with exactly the same per-frame warp as the video
                      (regenerated from make_levels.py's seed); the pipeline still assumes a
                      still camera, which is what shake tests
  res320/160/80_td    depth reduced to the same resolution (median of each block of valid
                      pixels), like a low-res depth camera
  crf28/35/45_td      depth as is: compression only touches the colour video
  occ10/25/40_td      depth as is, except none under the patch (a real occluder hides the
                      cube from the depth sensor too)
  mac/ipad/phone_td   the Xtion's depth rendered into that camera's view: each Xtion depth
                      frame (the one nearest in time) -> 3D points -> projected through the
                      camera's calibrated pose (per frame for the phone) and lens. Where the
                      camera sees something the Xtion can't (the cube face turned toward it)
                      there is no depth, and those tracked points are simply not used

Detection, segmentation and tracking are NOT redone: each X_td reuses perception/X's tracks
and target mask (same video), so the two arms differ only in depth. Only lift.py runs, with
--true-depth; results go to runs/.../perception/X_td/ (nothing of X is touched).

Usage (Mac, perception venv, from video-processing/, after perception has run on X):
  python3 levels/true_depth.py runs/*/run*                    # every X with tracks, all runs
  python3 levels/true_depth.py runs/stack2/run04 --versions shake3,crf45
  python3 levels/true_depth.py runs/*/run* --force            # redo existing ones
  python3 levels/true_depth.py runs/*/run* --combos           # the combinations' real-depth twins
  python3 levels/true_depth.py runs/bowl_drop/run02 --check   # overlays: depth edges on the
        version's video (mid-motion frame) -> results/td_check/, to see that they line up
Writes results/<X>_td_summary.csv per version and logs to results/td_log.txt.

Stage swap (--ct): the opposite substitution - L0's tracks and target (mapped onto X's image)
with X's OWN estimated depth -> perception/X_ct. With X (X's tracks + X's depth) and X_td (X's
tracks + real depth) this splits X's effect into what it does through tracking and what it
does through the depth estimate:
  python3 levels/true_depth.py runs/*/run* --ct             # the Xtion-based versions
  python3 levels/true_depth.py runs/*/run* --ct --combos    # and the combinations
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_levels as ml  # noqa: E402
import vlib  # noqa: E402

BASES = ["l1", *ml.SHAKE, *ml.RES, *ml.CRF, *ml.OCC, *vlib.FILMED]   # versions with a real-depth twin
ROBOT = [*ml.SHAKE, *ml.RES, *ml.CRF, *ml.OCC, *vlib.FILMED]          # the ones the robot trials use
RENDER_W = 640                    # rendered depth width for the filmed cameras (~ the Xtion's density)


def base_of(name):
    return name[:-3] if name.endswith("_td") else name


class TrueDepth:
    """Xtion depth (16-bit mm) for every frame of version `name`, matched to its video.
    Combinations ("occ25+shake2+res160") apply their parts in make_levels' order."""

    def __init__(self, run, name):
        run = Path(run)
        self.run, self.name = run, name
        self.files = sorted((run / "xtion" / "depth").glob("*.png"))
        rgb, times = vlib.xtion_frames(run)               # make_levels' frames and times, exactly
        if not self.files:
            raise SystemExit(f"no {run}/xtion/depth")
        self.n = min(len(self.files), len(rgb))
        t = times - times[0]
        self.steps, self.M, self.rects, self.size = [], None, None, None
        if name in vlib.FILMED:
            self._init_render(run, name)
            return
        h, w = cv2.imread(str(self.files[0]), cv2.IMREAD_UNCHANGED).shape[:2]
        for p in ml.parts_of(name):
            if p in ml.OCC:                               # same calls, same order as make_levels.occlude
                rng = ml.rng_for(run, p)
                ox = 0.6 * np.tanh(ml.smooth_noise(t, rng, 0.1, 0.6))
                oy = 0.6 * np.tanh(ml.smooth_noise(t, rng, 0.1, 0.6))
                rects = []
                for (lo, hi), a, b in zip(ml.object_boxes(run, len(rgb)), ox, oy):
                    size = hi - lo
                    side = np.sqrt(ml.OCC[p] * max(size[0], 1) * max(size[1], 1))
                    c = (lo + hi) / 2 + np.array([a, b]) * size / 2
                    x0, y0 = (c - side / 2).astype(int)
                    x1, y1 = (c + side / 2).astype(int)
                    rects.append((int(x0), int(y0), int(x1), int(y1)))
                self.rects = rects
                self.steps.append(("occ", rects))
            elif p in ml.SHAKE:                           # same calls, same order as make_levels.shake
                deg, px = ml.SHAKE[p]
                rng = ml.rng_for(run, p)
                th, tx, ty = deg * ml.smooth_noise(t, rng), px * ml.smooth_noise(t, rng), px * ml.smooth_noise(t, rng)
                Ms = []
                for a, x, y in zip(th, tx, ty):
                    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
                    M[:, 2] += (x, y)
                    Ms.append(M)
                self.M = Ms
                self.steps.append(("shake", Ms))
            elif p in ml.RES:
                self.size = vlib.load_version(run, name)[2]   # (w, h) of this version's video
                self.steps.append(("res", self.size))
            elif p not in ("l1", *ml.CRF):                # compression only touches the colour video
                raise SystemExit(f"no real-depth twin for {name} (only {', '.join(BASES)} and the combinations)")
        self.kind = "+".join(k for k, _ in self.steps) or "same"

    def map_points(self, i, uv):
        """Pixel positions in the clean Xtion image -> the same scene points in this version's frame i."""
        uv = np.asarray(uv, float)
        for k, data in self.steps:
            if k == "shake":
                M = data[i]
                uv = uv @ M[:, :2].T + M[:, 2]
            elif k == "res":
                s = np.array([data[0] / 640.0, data[1] / 480.0])
                uv = (uv + 0.5) * s - 0.5
        return uv

    def map_mask(self, m, i=0):
        """A mask on the clean Xtion image -> this version's frame i."""
        m = m.astype(np.uint8)
        for k, data in self.steps:
            if k == "shake":
                m = cv2.warpAffine(m, data[i], (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)
            elif k == "res":
                m = cv2.resize(m, data, interpolation=cv2.INTER_NEAREST)
        return m > 0

    def _init_render(self, run, name):
        self.kind = "render"
        Kx, _, (wx, hx), Tx = vlib.xtion_camera(run)
        ft = np.genfromtxt(run / "xtion" / "frames.csv", delimiter=",", skip_header=1, ndmin=2)
        self.xt = ft[:len(self.files), 2 if ft.shape[1] > 2 else 1]      # depth time of each Xtion frame
        v, u = np.mgrid[0:hx, 0:wx]                       # Xtion pixel rays (as L0: no lens model)
        self.rays = np.stack([(u - Kx[0, 2]) / Kx[0, 0], (v - Kx[1, 2]) / Kx[1, 1], np.ones_like(u, float)], -1)
        self.Rx, self.tx = Tx[:3, :3], Tx[:3, 3]
        Kc, Dc, (wc, hc), Tc, tc = vlib.load_version(run, name)
        self.ct, self.Dc = tc, Dc
        self.poses = vlib.load_poses(run, name)           # phone: one pose per frame
        self.Tc = Tc
        s = min(1.0, RENDER_W / wc)
        self.size = (int(round(wc * s)), int(round(hc * s)))
        K = Kc.copy()
        K[0, 0], K[1, 1] = Kc[0, 0] * s, Kc[1, 1] * s
        K[0, 2], K[1, 2] = (Kc[0, 2] + 0.5) * s - 0.5, (Kc[1, 2] + 0.5) * s - 0.5
        self.Kr = K
        self.n = len(tc) if self.poses is None else min(len(tc), len(self.poses))
        self.max_dt = 0.0

    def _render(self, i):
        j = int(np.argmin(np.abs(self.xt - self.ct[i])))  # the Xtion depth frame nearest in time
        self.max_dt = max(self.max_dt, abs(self.xt[j] - self.ct[i]))
        d = cv2.imread(str(self.files[j]), cv2.IMREAD_UNCHANGED)
        ok = d > 0
        P = self.rays[ok] * (d[ok] / 1000.0)[:, None]          # Xtion optical frame
        P = P @ self.Rx.T + self.tx                            # base_link
        T = self.poses[i] if self.poses is not None else self.Tc
        P = (P - T[:3, 3]) @ T[:3, :3]                         # this camera's optical frame
        P = P[P[:, 2] > 0.05]
        uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.Kr, self.Dc)
        uv = np.round(uv.reshape(-1, 2)).astype(int)
        w, h = self.size
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        z = np.full(h * w, np.inf)
        np.minimum.at(z, uv[inb, 1] * w + uv[inb, 0], P[inb, 2])   # z-buffer: nearest surface wins
        z = z.reshape(h, w)
        valid = np.isfinite(z)
        zf = np.where(valid, z, 1e9).astype(np.float32)
        fill = cv2.erode(zf, np.ones((3, 3), np.uint8))        # 1-px gaps between projected points
        z = np.where(valid, z, np.where(fill < 1e8, fill, 0)).astype(np.float32)
        # See-through: a surface this camera sees but the Xtion doesn't (e.g. the cube face turned
        # toward it) has no points of its own, so what lands there is the background behind it.
        # Those pixels sit just next to much nearer ones -> no depth there.
        near = cv2.erode(np.where(z > 0, z, 1e9).astype(np.float32), np.ones((7, 7), np.uint8))
        z[(z > 0) & (z > near * 1.03 + 0.03)] = 0
        return np.clip(z * 1000, 0, 65535).astype(np.uint16)

    def frame(self, i):
        if self.kind == "render":
            return self._render(i)
        d = cv2.imread(str(self.files[i]), cv2.IMREAD_UNCHANGED)
        for k, data in self.steps:
            if k == "occ":
                d = d.copy()
                x0, y0, x1, y1 = data[i]
                cv2.rectangle(d, (x0, y0), (x1, y1), 0, -1)   # the same pixels the grey patch covers
            elif k == "shake":
                h, w = d.shape[:2]
                d = cv2.warpAffine(d, data[i], (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
            elif k == "res":
                d = block_median(d, data)
        return d


def block_median(d, size):
    """Shrink a depth image to size=(w, h): median of the valid (non-zero) pixels of each block."""
    w, h = size
    H, W = d.shape[:2]
    if H % h == 0 and W % w == 0:                         # the usual case: 2x, 4x, 8x
        fy, fx = H // h, W // w
        b = d.reshape(h, fy, w, fx).transpose(0, 2, 1, 3).reshape(h, w, fy * fx).astype(np.float32)
        b[b == 0] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmedian(b, axis=2)
        return np.nan_to_num(m, nan=0.0).round().astype(np.uint16)
    out = np.zeros((h, w), np.uint16)                     # odd sizes: block by block
    ys = np.linspace(0, H, h + 1).round().astype(int)
    xs = np.linspace(0, W, w + 1).round().astype(int)
    for j in range(h):
        rows = d[ys[j]:ys[j + 1]]
        for i in range(w):
            blk = rows[:, xs[i]:xs[i + 1]]
            blk = blk[blk > 0]
            if blk.size:
                out[j, i] = np.median(blk)
    return out


def mid_motion_frame(run, name):
    """A frame where the object moves fastest (from L0's trajectory), else the middle one."""
    f = run / "perception" / "xtion" / "trajectory.npz"
    if f.exists():
        T = np.load(f)["T_base"]
        v = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)
        return int(np.argmax(v))
    return len(sorted((run / "xtion" / "depth").glob("*.png"))) // 2


def check(run, name, out_dir):
    """Depth edges (green) on the version's own video frame: they should sit on object edges."""
    td = TrueDepth(run, name)
    i = mid_motion_frame(run, name)
    cap = cv2.VideoCapture(str(run / f"{name}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    if not ok:
        return None
    d = td.frame(i).astype(np.float32)
    if td.kind == "render":
        d = cv2.resize(d, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if d.shape[:2] != img.shape[:2]:
        img = img[:d.shape[0], :d.shape[1]]               # the encoder's 1-px padding
    e = cv2.Canny(cv2.convertScaleAbs(d, alpha=255.0 / max(1.0, float(d.max()))), 30, 90) > 0
    if "res" in td.kind:                                  # tiny images: blow both up to see them
        s = 640 // d.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        e = cv2.resize(e.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
    img[e] = (0, 255, 0)
    out = out_dir / f"{run.parent.name}_{run.name}_{name}_f{i}.jpg"
    cv2.imwrite(str(out), img)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--versions", help=f"comma list of bases (default: {','.join(BASES)})")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true", help="only write alignment overlays")
    ap.add_argument("--combos", action="store_true", help="the combinations (make_levels.py --combos) instead")
    ap.add_argument("--ct", action="store_true", help="stage swap: L0's tracks + the version's own depth (X_ct)")
    a = ap.parse_args()
    names = a.versions.split(",") if a.versions else (ml.COMBOS if a.combos else BASES)
    bad = [n for n in names if base_of(n) not in BASES and base_of(n) not in ml.COMBOS]
    if bad:
        raise SystemExit(f"no real-depth twin for {bad}; possible: {BASES}")
    names = [base_of(n) for n in names]
    if a.ct:
        names = [n for n in names if n not in vlib.FILMED]   # clean tracks only exist in the Xtion's view
    suffix = "_ct" if a.ct else "_td"
    results = Path("results")
    results.mkdir(exist_ok=True)

    if a.check:
        out_dir = results / "td_check"
        out_dir.mkdir(exist_ok=True)
        for run in vlib.run_dirs(a.runs):
            for n in names:
                if (run / f"{n}.mp4").exists():
                    print(f"  {check(run, n, out_dir)}")
        return

    lift = HERE.parent / "perception" / "lift.py"
    with open(results / "td_log.txt", "a") as log:
        for run in vlib.run_dirs(a.runs):
            done_before = 0
            for n in names:
                pin, pout = run / "perception" / n, run / "perception" / f"{n}{suffix}"
                tag = f"{run.parent.name}/{run.name} {n}{suffix}"
                if a.ct and not ((run / "perception" / "xtion" / "tracks.npz").exists() and (run / n / "depth").is_dir()):
                    print(f"{tag}: needs L0 tracks and {n}'s depth (depth_anything.py) - skipped")
                    continue
                if not a.ct and not (pin / "tracks.npz").exists():
                    print(f"{tag}: no tracks for {n} yet (perception/run_all.py --source {n}) - skipped")
                    continue
                if (pout / "trajectory.yaml").exists() and not a.force:
                    done_before += 1
                    continue
                cmd = [sys.executable, str(lift), str(run), "--source", n, "--clean-tracks" if a.ct else "--true-depth"]
                r = subprocess.run(cmd, capture_output=True, text=True)
                log.write(f"\n===== {' '.join(cmd)}\n{r.stdout}\n{r.stderr}\n")
                log.flush()
                pout.mkdir(parents=True, exist_ok=True)
                if r.returncode != 0:
                    last = (r.stderr.strip() or r.stdout.strip()).splitlines()[-1:] or ["?"]
                    (pout / "FAILED.txt").write_text(f"lift.py: {last[0]}\n")
                    print(f"{tag}: FAILED - {last[0][:120]}")
                else:
                    (pout / "FAILED.txt").unlink(missing_ok=True)
                    print(f"{tag}: ok")
            if done_before:
                print(f"{run.parent.name}/{run.name}: {done_before} already done (--force to redo)")

    # summaries, the same table run_all.py makes for every other version
    sys.path.insert(0, str(HERE.parent / "perception"))
    import csv
    import run_all
    root = Path(vlib.run_dirs(a.runs)[0]).parents[1]
    for n in names:
        rows = run_all.summarize(root, f"{n}{suffix}")
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(results / f"{n}{suffix}_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"summaries: results/<version>{suffix}_summary.csv   (full output: results/td_log.txt)")


if __name__ == "__main__":
    main()
