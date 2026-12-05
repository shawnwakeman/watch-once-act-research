#!/usr/bin/env python3
"""Depth for every non-L0 version: Depth Anything V2 on each video frame, scaled to metres
with the table.

Depth Anything gives depth only up to an unknown scale and offset (in inverse depth). We
know the table: a flat plane at the height the Xtion measured (vlib.table_z), and where
this camera sits (camera.yaml). So for every pixel that sees the table we know its true
depth. Only pixels where the Xtion itself saw the table count (from this camera's view: not
the floor past the table's edge, not the box or robot on it). Per frame, fit
1/depth = a * DA(pixel) + b   on those pixels - robustly, so a hand passing over drops out - then smooth a and b
over time (median of 9 frames) and convert the whole frame. The fit's quality is saved:
<version>/depth_fit.csv (frame, a, b, share of table pixels that fit, median table error in
mm). depth_fit.csv is written last: a version without it is redone (interrupted, disk full).

Usage (Mac, perception venv, from video-processing/):
  python3 levels/depth_anything.py runs/*/run*                     # every version that has camera.yaml
  python3 levels/depth_anything.py runs/*/run* --versions l1,res160
  python3 levels/depth_anything.py runs/*/run* --force
Model: depth-anything/Depth-Anything-V2-Small-hf (downloads once, ~100 MB). Runs on MPS.
Writes <run>/<version>/depth/000000.png ... (16-bit mm, at most 960 px wide; 0 = no depth).
Disk: about 0.1-0.15 MB a frame, roughly 7 GB for every version of every run.
"""
import argparse
import csv

import cv2
import numpy as np

import vlib

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
WORK_R = (0.15, 0.90)       # table pixels used for the fit: 0.15-0.90 m from the robot base
MAX_Z = 3.0                 # m; anything farther is set to 0
SAVE_W = 960                # depth saved at most this wide (Depth Anything itself works at ~518 px)


class DA:
    def __init__(self, model=MODEL, device="auto"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = torch.device(device)
        self.proc = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModelForDepthEstimation.from_pretrained(model).to(self.dev).eval()
        print(f"Depth Anything ({model}) on {device}")

    def __call__(self, frames_bgr):
        """Relative inverse depth (bigger = closer) per frame, at the frame's size."""
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        inputs = self.proc(images=rgb, return_tensors="pt")
        inputs = {k: v.float().to(self.dev) for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model(**inputs).predicted_depth            # (B, h, w)
        h, w = frames_bgr[0].shape[:2]
        out = self.torch.nn.functional.interpolate(out[:, None], size=(h, w), mode="bicubic", align_corners=False)
        return out[:, 0].float().cpu().numpy()


def table_samples(K, D, size, T, tz, cloud=None):
    """Pixels that see the table, and the inverse depth the table has there.
    cloud: the Xtion's 3D points (base_link). Given, a pixel only counts if the Xtion saw the
    table surface there from this camera's point of view - not the floor past the table's
    edge, not the box, the robot or anything else standing on it."""
    w, h = size
    step = max(1, w // 160)
    vs, us = np.mgrid[step // 2:h:step, step // 2:w:step]
    us, vs = us.ravel().astype(np.float64), vs.ravel().astype(np.float64)
    if np.any(np.abs(D) > 1e-9):
        nrm = cv2.undistortPoints(np.stack([us, vs], 1)[:, None], K, D)[:, 0]
    else:
        nrm = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1]], 1)
    rays = np.c_[nrm, np.ones(len(nrm))]                       # optical frame, z = 1
    rb = rays @ T[:3, :3].T                                    # in base_link
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = (tz - T[2, 3]) / rb[:, 2]                          # depth along the optical axis
    hit = T[:3, 3] + rb * Z[:, None]
    r = np.hypot(hit[:, 0], hit[:, 1])
    ok = (Z > 0.1) & (Z < MAX_Z) & (r > WORK_R[0]) & (r < WORK_R[1])
    if cloud is not None and ok.any():
        zb = cloud_zbuffer(cloud, K, D, size, T, step)
        zc = zb[(vs // step).astype(int), (us // step).astype(int)]
        table = np.isfinite(zc) & (np.abs(zc - Z) < 0.01 + 0.02 * Z)
        if (ok & table).sum() >= 200:
            ok &= table
        else:
            print(f"  (only {(ok & table).sum()} pixels where the Xtion saw table from here - using the whole plane)")
    return us[ok].astype(int), vs[ok].astype(int), 1.0 / Z[ok]


def cloud_zbuffer(X, K, D, size, T, step):
    """Nearest depth of the Xtion's points from this camera, on a grid of step x step pixel cells."""
    w, h = size
    T_ob = np.linalg.inv(T)
    pc = X @ T_ob[:3, :3].T + T_ob[:3, 3]
    z = pc[:, 2]
    front = z > 0.05
    n = pc[front, :2] / z[front, None]
    lim = _lim(K, D, size)
    keep = (np.abs(n[:, 0]) < lim[0]) & (np.abs(n[:, 1]) < lim[1])
    pts = pc[front][keep]
    uv = cv2.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    gu, gv = np.floor(uv[:, 0] / step).astype(int), np.floor(uv[:, 1] / step).astype(int)
    GW, GH = w // step + 1, h // step + 1
    inb = (gu >= 0) & (gu < GW) & (gv >= 0) & (gv < GH)
    zb = np.full((GH, GW), np.inf)
    np.minimum.at(zb, (gv[inb], gu[inb]), pts[inb, 2])
    return zb


def _lim(K, D, size):
    """How far off-axis (normalized) the picture reaches, +15% (stops lens-model wrap-around)."""
    w, h = size
    b = np.concatenate([np.stack([np.linspace(0, w - 1, 40), np.zeros(40)], 1),
                        np.stack([np.linspace(0, w - 1, 40), np.full(40, h - 1)], 1),
                        np.stack([np.zeros(40), np.linspace(0, h - 1, 40)], 1),
                        np.stack([np.full(40, w - 1), np.linspace(0, h - 1, 40)], 1)])
    if np.any(np.abs(D) > 1e-9):
        n = cv2.undistortPoints(b[:, None], K, D)[:, 0]
    else:
        n = np.stack([(b[:, 0] - K[0, 2]) / K[0, 0], (b[:, 1] - K[1, 2]) / K[1, 1]], 1)
    return np.abs(n).max(0) * 1.15


def fit_frame(x, y, iters=5):
    """Robust fit y = a x + b. Returns a, b, inlier share, inlier mask."""
    keep = np.ones(len(x), bool)
    a = b = np.nan
    for _ in range(iters):
        if keep.sum() < 50:
            break
        A = np.c_[x[keep], np.ones(keep.sum())]
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        r = np.abs(a * x + b - y)
        mad = 1.4826 * np.median(r[keep]) + 1e-9
        new = r < 2.5 * mad
        if (new == keep).all():
            break
        keep = new
    return a, b, float(keep.mean()), keep


def running_median(v, win=9):
    v = np.asarray(v, float)
    out = v.copy()
    for i in range(len(v)):
        s = v[max(0, i - win // 2):i + win // 2 + 1]
        s = s[np.isfinite(s)]
        out[i] = np.median(s) if len(s) else np.nan
    return out


def save_size(size):
    """Depth is saved at most SAVE_W wide: Depth Anything works at ~518 px, so a bigger
    depth image holds nothing more, just bytes. lift.py scales its pixels to match."""
    w, h = size
    if w <= SAVE_W:
        return (w, h)
    return (SAVE_W, int(round(h * SAVE_W / w)))


def process(model, run, name, batch=8):
    K, D, size, T, times = vlib.load_version(run, name)
    poses = vlib.load_poses(run, name)          # handheld camera: the table moves in the picture
    tz = vlib.table_z(run)
    cloud = vlib.xtion_cloud(run)               # where the Xtion saw surfaces (the real table)
    us, vs, inv_exp = table_samples(K, D, size, T, tz, cloud)
    if len(us) < 200:
        raise SystemExit(f"{run}/{name}: the camera sees almost no table at 0.15-0.9 m from the base - "
                         "check its camera.yaml pose")
    ssz = save_size(size)
    cap = cv2.VideoCapture(str(run / f"{name}.mp4"))
    rel, fits = [], []
    while True:
        frames = []
        for _ in range(batch):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f[:size[1], :size[0]])
        if not frames:
            break
        for d in model(frames):
            if poses is not None:
                us, vs, inv_exp = table_samples(K, D, size, poses[min(len(rel), len(poses) - 1)], tz, cloud)
            small = d if ssz == tuple(size) else cv2.resize(d, ssz, interpolation=cv2.INTER_AREA)
            rel.append(small.astype(np.float16))  # kept until the fits are smoothed
            if len(us) < 50:
                fits.append((np.nan, np.nan, 0.0, np.nan))
                continue
            a, b, share, keep = fit_frame(d[vs, us].astype(np.float64), inv_exp)
            z_fit = 1.0 / np.clip(a * d[vs, us] + b, 1e-6, None)
            err = 1000 * float(np.median(np.abs(z_fit - 1.0 / inv_exp)))   # over every table pixel
            fits.append((a, b, share, err))
    fits = np.array(fits, float)
    a_s, b_s = running_median(fits[:, 0]), running_median(fits[:, 1])
    ddir = run / name / "depth"
    ddir.mkdir(parents=True, exist_ok=True)
    done = run / name / "depth_fit.csv"           # written last: marks a finished version
    done.unlink(missing_ok=True)
    for old in ddir.glob("*.png"):
        old.unlink()
    for i, d in enumerate(rel):
        inv = a_s[i] * d.astype(np.float32) + b_s[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(inv > 1.0 / MAX_Z, 1.0 / inv, 0.0)
        z[z < 0.1] = 0
        if not cv2.imwrite(str(ddir / f"{i:06d}.png"), np.clip(z * 1000, 0, 65535).astype(np.uint16)):
            raise SystemExit(f"couldn't write {ddir}/{i:06d}.png - disk full?")
    with open(done, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "a", "b", "a_smoothed", "b_smoothed", "table_share_fit", "table_err_mm"])
        for i, (a, b, s, e) in enumerate(fits):
            wr.writerow([i, f"{a:.6g}", f"{b:.6g}", f"{a_s[i]:.6g}", f"{b_s[i]:.6g}", f"{s:.3f}", f"{e:.1f}"])
    print(f"  {name}: {len(rel)} frames, {len(us)} table pixels, fit keeps {np.nanmedian(fits[:, 2]):.0%}, "
          f"table error median {np.nanmedian(fits[:, 3]):.1f} mm (table z {tz:.3f}), saved {ssz[0]}x{ssz[1]}")
    if len(rel) != len(times):
        print(f"  !! {name}: {len(rel)} video frames but {len(times)} times in frames.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--versions", help="comma list (default: every version folder with camera.yaml)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    model = None
    for run in vlib.run_dirs(a.runs):
        names = a.versions.split(",") if a.versions else [n for n in vlib.VERSIONS if (run / n / "camera.yaml").exists()]
        for n in names:
            if not (run / n / "camera.yaml").exists():
                print(f"{run}/{n}: no camera.yaml yet (make_levels.py, or camera_pose.py for filmed cameras) - skipped")
                continue
            if (run / n / "depth_fit.csv").exists() and not a.force:     # finished before
                continue
            if model is None:
                model = DA(a.model, a.device)
            print(f"{run}:")
            process(model, run, n)


if __name__ == "__main__":
    main()