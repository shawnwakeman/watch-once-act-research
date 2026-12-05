#!/usr/bin/env python3
"""Where each filmed camera (mac, ipad, phone) was, in base_link, so its video can be lifted
to 3D the same way as the Xtion's.

For every run it compares the camera's first frame with the Xtion frame taken at the same
moment. That Xtion frame has depth and a calibrated pose, so every Xtion pixel is a known
3D point in base_link. Finding the same points in the camera image gives the camera's pose
(PnP). Ways to find them, tried in this order (--method picks one):
  board     a checkerboard both cameras see (its square size comes from the Xtion depth,
            nothing to measure)
  features  SIFT features matched between the two pictures
  reuse     the camera hasn't moved since a run already solved (same picture): same pose
  clicks    you click 6+ matching points in the two pictures (a window opens; needs a screen)
After any of these, the pose is refined with every feature that agrees with it.

Polish: the pose is then moved to best line up the Xtion's fine detail with the camera
picture (a search from 5 starting points; how closely they agree is printed - that's the
precision), then, where the two views are alike, refined further by tracking points.

Checks printed per run:
  cube check  the pink cube as the Xtion measured it, projected into the camera picture:
              share of it on the camera's pink cube (80%+ good) and the centre offset (the
              cameras see different faces, so a few px is normal)
  photo       correlation of fine detail (real cameras score lower than you'd think: ~0.2-0.4)
  camera      where the camera is, in base_link (m)
and <run>/<cam>/pose_check.jpg: the Xtion's edges (green), its cube points (magenta), a 10 cm
grid on the table (yellow) and the base_link axes drawn over the camera's frame.

--moving (the handheld phone): one pose per frame. The first frame as above, then features
tracked frame to frame, with their 3D from the Xtion's view, and re-anchored to the Xtion
picture every second. Writes poses.npy (lift.py and depth_anything.py use it), pose_track.csv
and pose_check.mp4 (watch it: the green edges should stay on the scene).

Usage (Mac, from video-processing/):
  python3 calib/camera_pose.py runs/*/run* --cam mac   --intr calib/mac.yaml
  python3 calib/camera_pose.py runs/*/run* --cam ipad  --intr calib/ipad.yaml
  python3 calib/camera_pose.py runs/*/run* --cam phone --intr calib/phone.yaml --moving
Writes <run>/<cam>/camera.yaml and frames.csv (+ poses.npy): the same files make_levels.py
writes for the other versions. Runs already done are skipped unless --force.
"""
import argparse
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "levels"))
import vlib  # noqa: E402
from probe import find_board  # noqa: E402

WORK_W = 960        # camera pictures are matched at this width
TRACK_W = 640       # and tracked (--moving) at this width
MIN_INLIERS = 25
_SAID = set()


def quiet(f, *args):
    """Call f, showing its printed notes (e.g. lift.py's 'camera frames not in this run's
    camera.yaml') only the first time each is said."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*args)
    for line in buf.getvalue().splitlines():
        if line.strip() and line not in _SAID:
            _SAID.add(line)
            print(line)
    return out
GOOD_PHOTO, BAD_PHOTO = 0.5, 0.3
PINK_HSV = [int(v) for v in __import__('os').environ.get('PINK_HSV', '140,70,70,179,255,255').split(',')]


# ------------------------------------------------------------------ geometry ---
def scale_K(K, s):
    K = np.array(K, float).copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] = (K[0, 2] + 0.5) * s - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * s - 0.5
    return K


def load_intrinsics(path, size):
    c = yaml.safe_load(Path(path).read_text())
    K = np.array(c["K"], float).reshape(3, 3)
    D = np.array(c["D"], float).ravel()
    W, H = int(c["width"]), int(c["height"])
    if (W, H) != tuple(size):
        if abs(size[0] / size[1] - W / H) > 0.01:
            raise SystemExit(f"{path} is for {W}x{H} video but this video is {size[0]}x{size[1]} "
                             "(rotated or cropped?) - recalibrate with --like this video")
        K = scale_K(K, size[0] / W)
    return K, D


def pose_to_rt(T_bo):
    T_ob = np.linalg.inv(T_bo)
    return cv2.Rodrigues(T_ob[:3, :3])[0], T_ob[:3, 3].reshape(3, 1).copy()


def rt_to_pose(rvec, tvec):
    T_ob = np.eye(4)
    T_ob[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T_ob[:3, 3] = np.ravel(tvec)
    return np.linalg.inv(T_ob)


class View:
    """What one camera picture covers: pixels <-> rays, with lens distortion."""

    def __init__(self, K, D, size):
        self.K, self.D, self.size = K, np.asarray(D, float).ravel(), size
        w, h = size
        b = np.concatenate([np.stack([np.linspace(0, w - 1, 50), np.zeros(50)], 1),
                            np.stack([np.linspace(0, w - 1, 50), np.full(50, h - 1)], 1),
                            np.stack([np.zeros(50), np.linspace(0, h - 1, 50)], 1),
                            np.stack([np.full(50, w - 1), np.linspace(0, h - 1, 50)], 1)])
        n = self.rays(b)
        self.lim = np.abs(n[:, :2]).max(0) * 1.15        # normalized extent (stops wrap-around)

    def rays(self, uv):
        uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        n = cv2.undistortPoints(uv, self.K, self.D)[:, 0] if np.any(self.D) else \
            np.stack([(uv[:, 0, 0] - self.K[0, 2]) / self.K[0, 0], (uv[:, 0, 1] - self.K[1, 2]) / self.K[1, 1]], 1)
        return np.c_[n, np.ones(len(n))]

    def project(self, X, T_bo):
        """base_link points -> pixels; ok = in front and inside the picture."""
        T_ob = np.linalg.inv(T_bo)
        pc = X @ T_ob[:3, :3].T + T_ob[:3, 3]
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            n = pc[:, :2] / z[:, None]
        ok = (z > 0.05) & (np.abs(n[:, 0]) < self.lim[0]) & (np.abs(n[:, 1]) < self.lim[1])
        uv = np.full((len(X), 2), -1.0)
        if ok.any():
            rvec, tvec = pose_to_rt(T_bo)
            uv[ok] = cv2.projectPoints(X[ok].reshape(-1, 1, 3), rvec, tvec, self.K, self.D)[0][:, 0]
        w, h = self.size
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
        return uv, z, ok


class XtionView:
    """One Xtion frame: picture, and every pixel as a base_link point."""

    def __init__(self, run, t):
        files, times = vlib.xtion_frames(run)
        self.index = i = int(np.argmin(np.abs(times[:len(files)] - t)))
        self.img = cv2.imread(str(files[i]))
        dfile = run / "xtion" / "depth" / files[i].name
        if not dfile.exists():
            dfile = sorted((run / "xtion" / "depth").glob("*.png"))[i]
        self.Z = cv2.imread(str(dfile), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        self.Z[(self.Z < 0.1) | (self.Z > 4.0)] = 0
        self.K, _, _, self.T = quiet(vlib.xtion_camera, run)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self._feat = None

    def points(self, uv, r=2, max_spread=0.02):
        """base_link points at pixels uv (N, 2); nan where there's no depth or on a depth edge."""
        H, W = self.Z.shape
        uv = np.asarray(uv, float).reshape(-1, 2)
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        offs = [(du, dv) for du in range(-r, r + 1) for dv in range(-r, r + 1)]
        Zs = np.stack([self.Z[np.clip(v + dv, 0, H - 1), np.clip(u + du, 0, W - 1)] for du, dv in offs], 1)
        Zs[Zs == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med, spread = np.nanmedian(Zs, 1), np.nanmax(Zs, 1) - np.nanmin(Zs, 1)
        ok = (np.sum(~np.isnan(Zs), 1) >= len(offs) // 2) & (spread < max_spread)
        Z = np.where(ok, med, np.nan)
        K = self.K
        pc = np.stack([(uv[:, 0] - K[0, 2]) * Z / K[0, 0], (uv[:, 1] - K[1, 2]) * Z / K[1, 1], Z], 1)
        return pc @ self.T[:3, :3].T + self.T[:3, 3]

    def cloud(self, step=1):
        """All pixels with depth, as base_link points."""
        H, W = self.Z.shape
        v, u = np.mgrid[0:H:step, 0:W:step]
        Z = self.Z[v, u]
        ok = Z > 0
        u, v, Z = u[ok], v[ok], Z[ok]
        K = self.K
        pc = np.stack([(u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1], Z], 1)
        return pc @ self.T[:3, :3].T + self.T[:3, 3], u, v

    def features(self):
        """SIFT keypoints that have depth, their base_link points and descriptors."""
        if self._feat is None:
            p, d = sift(self.gray, (self.Z > 0).astype(np.uint8) * 255)
            X = self.points(p) if len(p) else np.zeros((0, 3))
            ok = ~np.isnan(X[:, 0])
            self._feat = (p[ok], X[ok], d[ok] if d is not None else None)
        return self._feat


# ------------------------------------------------------------------ matching ---
_SIFT = None


def sift(gray, mask=None):
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.02)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    kp, des = _SIFT.detectAndCompute(g, mask)
    return np.array([k.pt for k in kp], np.float32).reshape(-1, 2), des


def mutual_ratio(d1, d2, ratio=0.8):
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m12 = bf.knnMatch(d1, d2, k=2)
    back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(d2, d1, k=1) if m}
    out = [(m[0].queryIdx, m[0].trainIdx) for m in m12
           if len(m) == 2 and m[0].distance < ratio * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx]
    return np.array(out, int).reshape(-1, 2)


def pnp(X, uv, view, guess=None, thr=4.0, iters=5000):
    """PnP + RANSAC + LM refine. dict(T, inliers, err) or None."""
    if len(X) < 6:
        return None
    X = np.asarray(X, np.float64).reshape(-1, 1, 3)
    uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    kw = dict(iterationsCount=iters, reprojectionError=thr, confidence=0.999)
    try:
        if guess is not None:
            r0, t0 = pose_to_rt(guess)
            ok, r, t, inl = cv2.solvePnPRansac(X, uv, view.K, view.D, r0, t0, useExtrinsicGuess=True, **kw)
        else:
            ok, r, t, inl = cv2.solvePnPRansac(X, uv, view.K, view.D, **kw)
    except cv2.error:
        return None
    if not ok or inl is None or len(inl) < 6:
        return None
    inl = inl.ravel()
    r, t = cv2.solvePnPRefineLM(X[inl], uv[inl], view.K, view.D, r, t)
    p = cv2.projectPoints(X[inl], r, t, view.K, view.D)[0]
    err = float(np.sqrt(np.mean(np.sum((p - uv[inl]) ** 2, axis=2))))
    return {"T": rt_to_pose(r, t), "inliers": inl, "err": err}


def sane(T, tz):
    """Camera above the table and within 4 m of the robot."""
    c = T[:3, 3]
    return c[2] > tz + 0.03 and np.linalg.norm(c) < 4.0


def highpass(gray, sigma):
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def photo_score(xt, gray, view, T, n=8000, seed=0):
    """Correlation of fine detail: Xtion textured points vs the camera picture where they land."""
    hx = highpass(xt.gray, 3.0)
    s = 3.0 * view.K[0, 0] / xt.K[0, 0]
    hc = highpass(gray, max(1.0, s))
    mag = cv2.magnitude(cv2.Sobel(xt.gray, cv2.CV_32F, 1, 0), cv2.Sobel(xt.gray, cv2.CV_32F, 0, 1))
    cand = np.argwhere((xt.Z > 0) & (mag > np.percentile(mag[xt.Z > 0], 70)))
    if len(cand) < 200:
        return 0.0
    cand = cand[np.random.default_rng(seed).choice(len(cand), min(n, len(cand)), replace=False)]
    X = xt.points(cand[:, ::-1].astype(float), r=1)
    keep = ~np.isnan(X[:, 0])
    uv, _, ok = view.project(X[keep], T)
    if ok.sum() < 200:
        return 0.0
    a = hx[cand[keep][ok, 0], cand[keep][ok, 1]]
    b = cv2.remap(hc, uv[ok, 0].astype(np.float32).reshape(-1, 1), uv[ok, 1].astype(np.float32).reshape(-1, 1),
                  cv2.INTER_LINEAR).ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------ methods ---
def similarity(A, B):
    """s, R, t with B ~ s R A + t (Umeyama)."""
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ np.diag(d) @ Vt
    s = float((S * d).sum() / np.mean(np.sum(A0 ** 2, 1)))
    return s, R, mb - s * R @ ma


def by_board(xt, img, gray, view, tz, square_m=None):
    sx, cx = find_board(xt.img)
    if sx is None:
        return None, "no checkerboard in the Xtion frame"
    sc, cc = find_board(img)
    if sc is None:
        return None, "no checkerboard in the camera frame"
    if sc != sx:
        return None, f"board {sx[0]}x{sx[1]} in the Xtion frame but {sc[0]}x{sc[1]} in the camera's"
    c, r = sx
    if c * r < 20:
        return None, f"only a {c}x{r} grid (keys, vents...) - a real board on the table would be bigger"
    M = np.zeros((c * r, 3))
    M[:, :2] = np.mgrid[0:c, 0:r].T.reshape(-1, 2)
    Xm = xt.points(cx.reshape(-1, 2), r=1)
    ok = ~np.isnan(Xm[:, 0])
    if ok.sum() < max(8, len(ok) // 2):
        return None, "the board corners have no Xtion depth"
    for _ in range(2):           # fit the flat grid to the measured corners, drop bad depth, refit
        if square_m:
            s = square_m
            R, t = vlib.kabsch(M[ok] * s, Xm[ok])
            fit = (R @ (M * s).T).T + t
        else:
            s, R, t = similarity(M[ok], Xm[ok])
            fit = s * (R @ M.T).T + t
        res = np.linalg.norm(fit - Xm, axis=1)
        ok &= ~(res > max(0.003, 3 * np.nanmedian(res[ok])))
    board = fit
    cc = cc.reshape(-1, 2)
    idx = np.arange(c * r).reshape(r, c)
    best = None
    for name, perm in (("as found", idx), ("turned 180", idx[::-1, ::-1]),
                       ("flipped", idx[::-1, :]), ("flipped other way", idx[:, ::-1])):
        p = cc[perm.ravel()]
        try:
            okp, rv, tv = cv2.solvePnP(board.reshape(-1, 1, 3), p.reshape(-1, 1, 2).astype(np.float64),
                                       view.K, view.D, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            continue
        if not okp:
            continue
        rv, tv = cv2.solvePnPRefineLM(board.reshape(-1, 1, 3), p.reshape(-1, 1, 2).astype(np.float64),
                                      view.K, view.D, rv, tv)
        T = rt_to_pose(rv, tv)
        q = cv2.projectPoints(board.reshape(-1, 1, 3), rv, tv, view.K, view.D)[0][:, 0]
        err = float(np.sqrt(np.mean(np.sum((q - p) ** 2, 1))))
        if err > 3.0 or not sane(T, tz):
            continue
        ps = photo_score(xt, gray, view, T)
        if best is None or ps > best[0]:
            best = (ps, T, err, name)
    if best is None:
        return None, "board found in both, but no consistent camera pose"
    return {"T": best[1], "err": best[2], "n": int(ok.sum()),
            "note": f"board {c}x{r}, square {1000 * s:.1f} mm, order {best[3]}"}, ""


def by_features(xt, gray, view, tz):
    px, X, dx = xt.features()
    pc, dc = sift(gray)
    m = mutual_ratio(dx, dc)
    if len(m) < MIN_INLIERS:
        return None, f"only {len(m)} feature matches"
    res = pnp(X[m[:, 0]], pc[m[:, 1]], view, thr=4.0)
    if res is None or len(res["inliers"]) < MIN_INLIERS or len(res["inliers"]) < 0.15 * len(m):
        n = 0 if res is None else len(res["inliers"])
        return None, f"no reliable matches ({len(m)} found, {n} consistent) - normal when the views differ a lot"
    if not sane(res["T"], tz):
        return None, "feature pose puts the camera under the table"
    return {"T": res["T"], "err": res["err"], "n": len(res["inliers"]), "note": f"{len(m)} matches"}, ""


def render_xtion(xt, view, T, max_splat=8):
    """The Xtion's picture as the camera would see it from pose T (an inverse warp through the
    Xtion's depth), and the depth of each pixel in the camera (nan where the Xtion saw nothing).
    Each Xtion pixel is splatted to find which one a camera pixel sees (nearest wins), then the
    exact spot inside it comes from the local projection Jacobian, and the Xtion picture is
    sampled there - so nothing is shifted by the splat size."""
    H, W = xt.Z.shape
    vv, uu = np.mgrid[0:H, 0:W]
    Z = xt.Z
    K = xt.K
    pc = np.stack([(uu - K[0, 2]) * Z / K[0, 0], (vv - K[1, 2]) * Z / K[1, 1], Z], -1).reshape(-1, 3)
    X = pc @ xt.T[:3, :3].T + xt.T[:3, 3]
    uv, z, ok = view.project(X, T)
    ok &= Z.ravel() > 0
    uv, z, ok = uv.reshape(H, W, 2), z.reshape(H, W), ok.reshape(H, W)

    def cont(dz_nb):
        return (dz_nb[0] > 0) & (np.abs(dz_nb[0] - Z) < 0.01 + 0.02 * Z)

    # d(uv)/d(Xtion u) and d(uv)/d(Xtion v): forward difference, backward at an edge
    Jc = []
    good = ok.copy()
    for axis in (1, 0):
        f = np.zeros_like(uv)
        bk = np.zeros_like(uv)
        zf = np.zeros_like(Z)
        zb_ = np.zeros_like(Z)
        if axis == 1:
            f[:, :-1], zf[:, :-1] = uv[:, 1:] - uv[:, :-1], Z[:, 1:]
            bk[:, 1:], zb_[:, 1:] = uv[:, 1:] - uv[:, :-1], Z[:, :-1]
        else:
            f[:-1], zf[:-1] = uv[1:] - uv[:-1], Z[1:]
            bk[1:], zb_[1:] = uv[1:] - uv[:-1], Z[:-1]
        cf, cb = cont((zf,)), cont((zb_,))
        d = np.where(cf[..., None], f, bk)
        good &= cf | cb
        Jc.append(d)
    a, bb = Jc                                        # columns of J (pixels per Xtion pixel)
    det = a[..., 0] * bb[..., 1] - a[..., 1] * bb[..., 0]
    good &= np.abs(det) > 1e-4
    ku = np.clip(np.ceil(np.abs(a[..., 0]) + np.abs(bb[..., 0])), 1, max_splat).astype(int)
    kv = np.clip(np.ceil(np.abs(a[..., 1]) + np.abs(bb[..., 1])), 1, max_splat).astype(int)
    vi0, ui0 = np.nonzero(good)
    src = vi0 * W + ui0
    ku, kv, zz = ku[vi0, ui0], kv[vi0, ui0], z[vi0, ui0]
    u0 = np.round(uv[vi0, ui0, 0] - (ku - 1) / 2).astype(int)
    v0 = np.round(uv[vi0, ui0, 1] - (kv - 1) / 2).astype(int)
    w, h = view.size
    idx, zs, ss = [], [], []
    for dy in range(max_splat):
        for dx in range(max_splat):
            m = (ku > dx) & (kv > dy)
            if not m.any():
                continue
            u2, v2 = u0[m] + dx, v0[m] + dy
            inb = (u2 >= 0) & (u2 < w) & (v2 >= 0) & (v2 < h)
            idx.append((v2 * w + u2)[inb])
            zs.append(zz[m][inb])
            ss.append(src[m][inb])
    idx, zs, ss = np.concatenate(idx), np.concatenate(zs), np.concatenate(ss)
    order = np.argsort(-zs)                           # far first: the nearest is written last
    who = np.full(h * w, -1, np.int64)
    who[idx[order]] = ss[order]
    pix = np.nonzero(who >= 0)[0]
    s_ = who[pix]
    sv, su = s_ // W, s_ % W
    py, px = (pix // w).astype(np.float64), (pix % w).astype(np.float64)
    du, dv = px - uv[sv, su, 0], py - uv[sv, su, 1]
    A0, A1, B0, B1, dt = a[sv, su, 0], a[sv, su, 1], bb[sv, su, 0], bb[sv, su, 1], det[sv, su]
    fx = np.clip((B1 * du - B0 * dv) / dt, -1.0, 1.0)
    fy = np.clip((-A1 * du + A0 * dv) / dt, -1.0, 1.0)
    mapx = np.full(h * w, -10.0, np.float32)
    mapy = np.full(h * w, -10.0, np.float32)
    mapx[pix], mapy[pix] = su + fx, sv + fy
    mapx, mapy = mapx.reshape(h, w), mapy.reshape(h, w)
    img = cv2.remap(xt.gray.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderValue=0)
    zc = np.where(ok, z, 0).astype(np.float32)
    zb = cv2.remap(zc, mapx, mapy, cv2.INTER_NEAREST, borderValue=0)
    zb[(mapx < -1) | (zb <= 0)] = np.nan
    have = (~np.isnan(zb)).astype(np.float32)
    if have.any():                                    # holes: a smooth fill from around them, no edges
        bw_ = cv2.GaussianBlur(have, (0, 0), 15)
        fill = cv2.GaussianBlur(img * have, (0, 0), 15) / np.maximum(bw_, 1e-3)
        fill[bw_ < 1e-3] = float(img[have > 0].mean())
        img = np.where(have > 0, img, fill)
    return img, zb


def _norm(img):
    return cv2.createCLAHE(2.0, (8, 8)).apply(np.clip(img, 0, 255).astype(np.uint8))


def refine(xt, gray, view, T, iters=5):
    """Polish a pose: render the Xtion's view from it, track corners from that render into the
    real picture (same perspective, so this works from any side), PnP, repeat.
    Returns (T, points used, err px) - T unchanged if it doesn't work."""
    n_used, err = 0, np.nan
    real = _norm(gray)
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    for k in range(iters):
        syn, zb = render_xtion(xt, view, T)
        valid = cv2.erode((~np.isnan(zb)).astype(np.uint8), np.ones((11, 11), np.uint8))
        a = _norm(syn)
        p = cv2.goodFeaturesToTrack(a, 1500, 0.01, 6, mask=valid * 255)
        if p is None or len(p) < MIN_INLIERS:
            break
        q, st, _ = cv2.calcOpticalFlowPyrLK(a, real, p, None, **lk)
        b, st2, _ = cv2.calcOpticalFlowPyrLK(real, a, q, None, **lk)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((b - p).reshape(-1, 2), axis=1) < 1.0)
        p, q = p.reshape(-1, 2)[good], q.reshape(-1, 2)[good]
        # 3D of each render corner: its ray at the front-surface depth
        keep, zs = [], []
        for (u, v) in p:
            win = zb[int(v) - 1:int(v) + 2, int(u) - 1:int(u) + 2]
            win = win[~np.isnan(win)]
            if len(win) >= 5 and win.max() - win.min() < 0.015:
                keep.append(True)
                zs.append(np.median(win))
            else:
                keep.append(False)
        keep = np.array(keep, bool)
        if keep.sum() < MIN_INLIERS:
            break
        rays = view.rays(p[keep])
        X = (rays * np.array(zs)[:, None]) @ T[:3, :3].T + T[:3, 3]
        res = pnp(X, q[keep], view, guess=T, thr=3.0 if k < 2 else 1.5, iters=1000)
        if res is None or len(res["inliers"]) < MIN_INLIERS:
            break
        step = np.linalg.norm(res["T"][:3, 3] - T[:3, 3])
        T, n_used, err = res["T"], len(res["inliers"]), res["err"]
        if step < 0.0003:
            break
    return T, n_used, err


def same_view(g1, g2):
    """Did the camera stay put? (median feature shift between two pictures, px)"""
    if g1.shape != g2.shape:
        return False, np.inf
    p = cv2.goodFeaturesToTrack(g1, 400, 0.01, 10)
    if p is None:
        return False, np.inf
    q, st, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.mean() < 0.6:
        return False, np.inf
    d = float(np.median(np.linalg.norm((q - p)[ok].reshape(-1, 2), axis=1)))
    return d < 1.5, d


def by_clicks(xt, img, view, tz, title, save=None, scale=1.0, reclick=False):
    """Click a point in the Xtion picture (left), then the same point in the camera's (right).
    The pairs are saved (save: clicks.yaml, camera pixels at full size) and reused on a rerun."""
    if save is not None and save.exists() and not reclick:
        c = yaml.safe_load(save.read_text())
        pairs = [(np.array(x, float), np.array(cpt, float) * scale) for x, cpt in zip(c["xtion_px"], c["camera_px"])]
        print(f"  clicks: reusing {len(pairs)} saved pairs from {save} (--reclick to click again)")
        return solve_clicks(xt, pairs, view, tz)
    h = 540
    sa, sb = h / xt.img.shape[0], h / img.shape[0]
    a = cv2.resize(xt.img, (int(round(xt.img.shape[1] * sa)), h))
    b = cv2.resize(img, (int(round(img.shape[1] * sb)), h))
    wa = a.shape[1]
    pairs, state = [], {"pending": None, "msg": ""}

    def on_mouse(ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        if x < wa:
            uv = np.array([[x / sa, y / sa]])
            if np.isnan(xt.points(uv)[0, 0]):
                state["msg"] = "no depth there - pick a point on a surface, not an edge"
                return
            state["pending"], state["msg"] = uv[0], "now the same point on the right"
        elif state["pending"] is not None:
            pairs.append((state["pending"], np.array([(x - wa) / sb, y / sb])))
            state["pending"], state["msg"] = None, ""

    win = f"camera_pose: {title}"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        can = np.hstack([a, b]).copy()
        for k, (pa, pb) in enumerate(pairs):
            for (u, v), off, s in ((pa, 0, sa), (pb, wa, sb)):
                cv2.circle(can, (int(u * s) + off, int(v * s)), 5, (0, 255, 255), 2)
                cv2.putText(can, str(k + 1), (int(u * s) + off + 6, int(v * s) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if state["pending"] is not None:
            u, v = state["pending"]
            cv2.circle(can, (int(u * sa), int(v * sa)), 6, (0, 0, 255), 2)
        txt = (f"{len(pairs)} pairs | click left then right, spread over the table and objects | "
               f"u undo, Enter done (6+), Esc skip  {state['msg']}")
        cv2.putText(can, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(can, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, can)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pairs:
            pairs.pop()
        elif k in (13, 10, 32) and len(pairs) >= 6:
            break
        elif k == 27:
            pairs = []
            break
    cv2.destroyWindow(win)
    cv2.waitKey(1)
    if len(pairs) < 6:
        return None, "skipped"
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(yaml.safe_dump({
            "xtion_frame": int(xt.index),
            "xtion_px": [[round(float(v), 2) for v in p[0]] for p in pairs],
            "camera_px": [[round(float(v) / scale, 2) for v in p[1]] for p in pairs]}, sort_keys=False))
    return solve_clicks(xt, pairs, view, tz)


def solve_clicks(xt, pairs, view, tz):
    X = xt.points(np.array([p[0] for p in pairs]))
    uv = np.array([p[1] for p in pairs])
    if len(pairs) >= 8:
        res = pnp(X, uv, view, thr=8.0)
    else:
        ok, rv, tv = cv2.solvePnP(X.reshape(-1, 1, 3), uv.reshape(-1, 1, 2), view.K, view.D, flags=cv2.SOLVEPNP_SQPNP)
        res = {"T": rt_to_pose(rv, tv), "inliers": np.arange(len(X)), "err": np.nan} if ok else None
    if res is None or not sane(res["T"], tz):
        return None, "the clicked points don't give a consistent pose - try again with more spread-out points"
    return {"T": res["T"], "err": res["err"], "n": len(res["inliers"]), "note": f"{len(pairs)} clicked pairs"}, ""


# ------------------------------------------------------------------- checks ---
def draw_check(img, xt, view, T, tz, lines, cube=None):
    out = img.copy()
    if cube is not None:                                     # the Xtion's cube points (magenta)
        uv, _, ok = view.project(cube, T)
        for p in uv[ok].astype(int):
            cv2.circle(out, (int(p[0]), int(p[1])), 1, (255, 0, 255), -1)
    edges = cv2.Canny(xt.gray, 60, 150)
    v, u = np.nonzero(edges)
    X = xt.points(np.stack([u, v], 1).astype(float), r=1)
    X = X[~np.isnan(X[:, 0])]
    uv, _, ok = view.project(X, T)
    for p in uv[ok].astype(int):
        out[p[1], p[0]] = (0, 255, 0)
    for x in np.arange(0.0, 0.91, 0.1):                     # 10 cm grid on the table
        seg = np.stack([np.full(91, x), np.linspace(-0.45, 0.45, 91), np.full(91, tz)], 1)
        _polyline(out, view, T, seg, (0, 220, 255))
    for y in np.arange(-0.4, 0.41, 0.1):
        seg = np.stack([np.linspace(0, 0.9, 91), np.full(91, y), np.full(91, tz)], 1)
        _polyline(out, view, T, seg, (0, 220, 255))
    for ax, col in ((0, (0, 0, 255)), (1, (0, 255, 0)), (2, (255, 0, 0))):   # base_link axes, 10 cm
        seg = np.zeros((21, 3))
        seg[:, ax] = np.linspace(0, 0.1, 21)
        _polyline(out, view, T, seg, col, 3)
    for k, line in enumerate(lines):
        cv2.putText(out, line, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, line, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def _polyline(img, view, T, X, col, thick=1):
    uv, _, ok = view.project(X, T)
    for i in range(len(X) - 1):
        if ok[i] and ok[i + 1]:
            cv2.line(img, tuple(uv[i].astype(int)), tuple(uv[i + 1].astype(int)), col, thick)


def quality(photo):
    return "good" if photo >= GOOD_PHOTO else ("CHECK pose_check.jpg" if photo >= BAD_PHOTO else "PROBABLY WRONG")


def perturb(T, d, c=None):
    """Pose T moved by d = (rx, ry, rz [rad], tx, ty, tz [m]) in the camera frame, rotating
    about point c (camera coords, e.g. the scene centre) so rotating and sliding don't trade off."""
    T_ob = np.linalg.inv(T)
    R = cv2.Rodrigues(np.asarray(d[:3], float))[0]
    c = np.zeros(3) if c is None else np.asarray(c, float)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = c - R @ c + np.asarray(d[3:], float)
    return np.linalg.inv(M @ T_ob)


def direct_refine(xt, gray, view, T, n=12000, seed=0, scales=((6.0, 0.02), (3.0, 0.006), (1.5, 0.002))):
    """The pose that best lines up the Xtion's fine detail with the camera picture: a pattern
    search on their correlation, coarse to fine, using only points the camera can see. Works
    across big viewpoint changes (opposite sides of the table, different exposure), where
    tracking single points fails. Returns (T, correlation at the finest scale)."""
    mag = cv2.magnitude(cv2.Sobel(xt.gray, cv2.CV_32F, 1, 0), cv2.Sobel(xt.gray, cv2.CV_32F, 0, 1))
    okd = xt.Z > 0
    cand = np.argwhere(okd & (mag > np.percentile(mag[okd], 60)))
    cand = cand[np.random.default_rng(seed).choice(len(cand), min(n, len(cand)), replace=False)]
    X = xt.points(cand[:, ::-1].astype(float), r=1)
    keep = ~np.isnan(X[:, 0])
    X, cand = X[keep], cand[keep]
    ratio = view.K[0, 0] / xt.K[0, 0]
    best = -1.0
    for sig, step0 in scales:
        hx = xt.gray.astype(np.float32)
        hx = cv2.GaussianBlur(hx - cv2.GaussianBlur(hx, (0, 0), sig * 3), (0, 0), sig / 2)
        hc = gray.astype(np.float32)
        hc = cv2.GaussianBlur(hc - cv2.GaussianBlur(hc, (0, 0), sig * 3 * ratio), (0, 0), max(0.5, sig / 2 * ratio))
        a_all = hx[cand[:, 0], cand[:, 1]]
        _, zb = render_xtion(xt, view, T)
        uv0, z0, ok0 = view.project(X, T)
        zz = zb[np.clip(uv0[:, 1].astype(int), 0, zb.shape[0] - 1), np.clip(uv0[:, 0].astype(int), 0, zb.shape[1] - 1)]
        vis = ok0 & ~(np.isfinite(zz) & (z0 > zz + 0.02))          # not hidden behind something from here
        Xv, av = X[vis], a_all[vis]
        T_ob = np.linalg.inv(T)
        cen = np.median(Xv @ T_ob[:3, :3].T + T_ob[:3, 3], 0) if len(Xv) else np.zeros(3)

        def score(Tc):
            uv, _, ok = view.project(Xv, Tc)
            if ok.sum() < 300:
                return -1.0
            b = cv2.remap(hc, uv[ok, 0].astype(np.float32).reshape(-1, 1), uv[ok, 1].astype(np.float32).reshape(-1, 1),
                          cv2.INTER_LINEAR).ravel()
            a = av[ok]
            if a.std() < 1e-6 or b.std() < 1e-6:
                return -1.0
            return float(np.corrcoef(a, b)[0, 1])

        steps = np.full(6, step0)
        best = score(T)
        for _ in range(300):
            improved = False
            for k in range(6):
                for sgn in (1, -1):
                    d = np.zeros(6)
                    d[k] = sgn * steps[k]
                    Tn = perturb(T, d, cen)
                    sc = score(Tn)
                    if sc > best + 1e-4:
                        T, best, improved = Tn, sc, True
                        break
            if not improved:
                steps /= 2
                if steps[0] < step0 / 8:
                    break
    return T, best


def pose_diff(A, B):
    """(mm, deg) between two camera poses."""
    ang = np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))
    return 1000 * float(np.linalg.norm(A[:3, 3] - B[:3, 3])), float(ang)


def direct_polish(xt, gray, view, T, starts=5, max_move=(60.0, 5.0)):
    """direct_refine from the pose and from starts-1 nearby ones (1.5 cm / 1.5 deg); keeps the
    best-scoring. The spread of the results is the precision. None if it moved implausibly far."""
    rng = np.random.default_rng(0)
    res = []
    for k in range(starts):
        T0 = T if k == 0 else perturb(T, np.r_[rng.normal(0, 0.015, 3), rng.normal(0, 0.015, 3)])
        Tk, ck = direct_refine(xt, gray, view, T0, seed=k)
        mm, deg = pose_diff(Tk, T)
        if mm <= max_move[0] and deg <= max_move[1]:          # a start that ran away doesn't count
            res.append((Tk, ck))
    if not res:
        return None, -1.0, (0, starts, np.nan, np.nan)
    Tb, cb = max(res, key=lambda r: r[1])
    d = [pose_diff(r[0], Tb) for r in res]
    agree = [x for x in d if x[0] < 20 and x[1] < 1.0]
    return Tb, cb, (len(agree), starts, max(x[0] for x in agree), max(x[1] for x in agree))


def pink_blobs(bgr):
    """Labels of the pink blobs (0 = none), and their areas."""
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(h, tuple(PINK_HSV[:3]), tuple(PINK_HSV[3:]))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return lab, st[:, cv2.CC_STAT_AREA]


def pink_mask(bgr):
    lab, area = pink_blobs(bgr)
    if len(area) < 2:
        return None
    k = 1 + int(np.argmax(area[1:]))
    return (lab == k) if area[k] >= 30 else None


def cube_check(xt, img, view, T):
    """The pink cube as the Xtion measured it (3D), projected into the camera picture with T:
    share of its points that land on the camera's pink blob, and the centre offset in px.
    (The two cameras see different faces, so ~1 cm / a few px of offset is normal.)"""
    mx = pink_mask(xt.img)                     # the cube: the Xtion's biggest pink blob
    lab, area = pink_blobs(img)
    if mx is None or len(area) < 2:
        return None
    v, u = np.nonzero(mx)
    X = xt.points(np.stack([u, v], 1).astype(float), r=1)
    X = X[~np.isnan(X[:, 0])]
    if len(X) < 20:
        return None
    uv, _, ok = view.project(X, T)
    if ok.sum() < 20:
        return 0.0, np.inf, X
    uv = uv[ok]
    hit = lab[np.clip(uv[:, 1].astype(int), 0, lab.shape[0] - 1), np.clip(uv[:, 0].astype(int), 0, lab.shape[1] - 1)]
    if not (hit > 0).any():
        return 0.0, np.inf, X
    k = np.bincount(hit[hit > 0]).argmax()     # the camera's pink blob the cube lands on
    on = hit == k
    vc, uc = np.nonzero(lab == k)
    off = float(np.hypot(uv[:, 0].mean() - uc.mean(), uv[:, 1].mean() - vc.mean()))
    return float(on.mean()), off, X


def quality_of(cc):
    if cc is None:
        return "no cube check (cube not found in both pictures) - judge by pose_check.jpg"
    share, off, _ = cc
    tag = "good" if share >= 0.8 and off < 15 else ("CHECK pose_check.jpg" if share >= 0.5 else "PROBABLY WRONG")
    return f"cube check {share:.0%} on the cube, centre off {off:.0f} px [{tag}]"


# ----------------------------------------------------------- moving camera ---
def R_to_q(R):
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def q_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def smooth_poses(P, sigma=1.0):
    """Light Gaussian smoothing of a pose sequence (removes PnP jitter, keeps real shake)."""
    if sigma <= 0 or len(P) < 3:
        return P
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()

    def filt(x):
        xp = np.pad(x, ((r, r), (0, 0)), mode="edge")
        return np.stack([np.convolve(xp[:, c], k, mode="valid") for c in range(x.shape[1])], 1)

    q = np.array([R_to_q(T[:3, :3]) for T in P])
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    qs, ts = filt(q), filt(P[:, :3, 3])
    out = P.copy()
    for i in range(len(P)):
        out[i, :3, :3] = q_to_R(qs[i])
        out[i, :3, 3] = ts[i]
    return out


def seed_tracks(gray, T, xt, view, existing=None, n=600):
    """New corners to track, with their base_link points (depth from the Xtion's view)."""
    mask = np.full(gray.shape, 255, np.uint8)
    if existing is not None:
        for u, v in existing.reshape(-1, 2).astype(int):
            cv2.circle(mask, (int(u), int(v)), 8, 0, -1)
    p = cv2.goodFeaturesToTrack(gray, n, 0.01, 8, mask=mask)
    if p is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 3))
    p = p.reshape(-1, 2)
    X, _, _ = xt.cloud(1)
    uv, z, ok = view.project(X, T)
    w, h = view.size
    zbuf = np.full((h, w), np.inf, np.float32)
    ui, vi = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
    np.minimum.at(zbuf, (vi, ui), z[ok].astype(np.float32))
    zbuf[np.isinf(zbuf)] = np.nan
    out_p, out_X = [], []
    rays = view.rays(p)
    T_ = T
    for (u, v), ray in zip(p, rays):
        u0, v0 = int(round(u)), int(round(v))
        win = zbuf[max(0, v0 - 2):v0 + 3, max(0, u0 - 2):u0 + 3]
        win = win[~np.isnan(win)]
        if len(win) < 3:
            continue
        near = win[win < win.min() + 0.02]          # the front surface only
        if len(near) < 3 or len(near) < 0.6 * len(win):
            continue                                 # a depth edge
        zc = float(np.median(near))
        out_p.append((u, v))
        out_X.append(T_[:3, :3] @ (ray * zc) + T_[:3, 3])
    return np.array(out_p, np.float32).reshape(-1, 2), np.array(out_X).reshape(-1, 3)


def track_moving(run, cam, K, D, size, T0, t0, fps):
    s = min(1.0, TRACK_W / size[0])
    view = View(scale_K(K, s), D, (int(round(size[0] * s)), int(round(size[1] * s))))
    cap = cv2.VideoCapture(str(run / f"{cam}.mp4"))
    grays = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = f[:size[1], :size[0]]
        grays.append(cv2.cvtColor(cv2.resize(f, view.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    n = len(grays)
    xt = XtionView(run, t0)
    pts, X = seed_tracks(grays[0], T0, xt, view)
    poses, rows = [T0], [(0, len(pts), 0.0, "start")]
    lost = 0
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for i in range(1, n):
        T = poses[-1]
        note = ""
        if len(pts) >= 6:
            q, st, _ = cv2.calcOpticalFlowPyrLK(grays[i - 1], grays[i], pts.reshape(-1, 1, 2), None, **lk)
            b, st2, _ = cv2.calcOpticalFlowPyrLK(grays[i], grays[i - 1], q, None, **lk)
            keep = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((b - pts.reshape(-1, 1, 2)).reshape(-1, 2), axis=1) < 1.0)
            pts, X = q.reshape(-1, 2)[keep], X[keep]
        res = pnp(X, pts, view, guess=T, thr=2.0, iters=300) if len(pts) >= 6 else None
        if res is None or len(res["inliers"]) < 20:
            lost += 1
            note = "lost (pose held)"
        else:
            T = res["T"]
            pts, X = pts[res["inliers"]], X[res["inliers"]]
        if i % max(1, int(round(fps))) == 0 or len(pts) < 80:          # re-anchor to the Xtion picture
            xt = XtionView(run, t0 + i / fps)
            T2, _ = direct_refine(xt, grays[i], view, T, scales=((3.0, 0.006), (1.5, 0.002)))
            T2, n2, _ = refine(xt, grays[i], view, T2, iters=3)
            n2 = max(n2, MIN_INLIERS)                     # the direct search alone is enough to re-anchor
            if pose_diff(T2, T)[0] < 30 and photo_score(xt, grays[i], view, T2) >= photo_score(xt, grays[i], view, T) - 0.02:
                T = T2
                pts, X = seed_tracks(grays[i], T, xt, view)
                note = (note + " re-anchored").strip()
        if len(pts) < 150:
            p2, X2 = seed_tracks(grays[i], T, xt, view, existing=pts)
            pts, X = np.vstack([pts, p2]), np.vstack([X, X2])
        poses.append(T)
        rows.append((i, len(pts), float(res["err"]) if res else np.nan, note))
    P = smooth_poses(np.array(poses), 1.0)
    return P, rows, lost, view


# ---------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cam", required=True, choices=list(vlib.FILMED))
    ap.add_argument("--intr", required=True, help="the camera's intrinsics yaml (calib/intrinsics.py)")
    ap.add_argument("--method", default="auto", choices=["auto", "board", "features", "reuse", "clicks"])
    ap.add_argument("--no-clicks", action="store_true", help="auto: never open the click window")
    ap.add_argument("--square-mm", type=float, help="board square size, if you'd rather not take it from depth")
    ap.add_argument("--frame", type=int, default=0, help="camera frame to solve on (static cameras)")
    ap.add_argument("--moving", action="store_true", help="handheld: a pose per frame (phone)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reclick", action="store_true", help="ignore saved clicks.yaml and click again")
    a = ap.parse_args()

    solved = []          # (run, gray, T) of runs done this session, for --method reuse
    summary = []
    for run in vlib.run_dirs(a.runs):
        vid = run / f"{a.cam}.mp4"
        if not vid.exists():
            print(f"{run}: no {a.cam}.mp4 - skipped")
            continue
        vdir = run / a.cam
        if (vdir / "camera.yaml").exists() and not a.force:
            print(f"{run}: {a.cam} pose already done (--force to redo)")
            prev = yaml.safe_load((vdir / "camera.yaml").read_text())
            cap = cv2.VideoCapture(str(vid))
            ok, f = cap.read()
            if ok:
                s = min(1.0, WORK_W / f.shape[1])
                g = cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                solved.append((run, g, np.array(prev["T_base_optical"], float)))
            continue
        sync_f = run / "sync.yaml"
        t0 = float(yaml.safe_load(sync_f.read_text())["start_pc_time"]) if sync_f.exists() else \
            float(yaml.safe_load((run / "xtion" / "camera.yaml").read_text())["start_pc_time"])
        cap = cv2.VideoCapture(str(vid))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_i = 0 if a.moving else a.frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_i)
        ok, full = cap.read()
        if not ok:
            print(f"{run}: can't read {vid}")
            continue
        size = (full.shape[1], full.shape[0])
        K, D = load_intrinsics(a.intr, size)
        s = min(1.0, WORK_W / size[0])
        img = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else full
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        view = View(scale_K(K, s), D, (img.shape[1], img.shape[0]))
        xt = XtionView(run, t0 + frame_i / fps)
        tz = quiet(vlib.table_z, run)
        print(f"\n{run}: {a.cam} {size[0]}x{size[1]} @ {fps:.2f} fps, {n_frames} frames | Xtion frame {xt.index}")

        methods = [a.method] if a.method != "auto" else ["board", "features", "reuse"] + ([] if a.no_clicks else ["clicks"])
        sol, used = None, None
        for m in methods:
            if m == "board":
                sol, why = by_board(xt, img, gray, view, tz, a.square_mm / 1000 if a.square_mm else None)
            elif m == "features":
                sol, why = by_features(xt, gray, view, tz)
            elif m == "reuse":
                sol, why = None, "no earlier run with the same picture"
                for r0, g0, T0 in solved:
                    same, d = same_view(g0, gray)
                    if same:
                        sol, why = {"T": T0, "err": np.nan, "n": 0, "note": f"same view as {r0} (shift {d:.1f} px)"}, ""
                        break
            elif m == "clicks":
                sol, why = by_clicks(xt, img, view, tz, f"{run} {a.cam}", vdir / "clicks.yaml", s, a.reclick)
            if sol is not None:
                used = m
                break
            print(f"  {m}: {why}")
        if sol is None:
            print(f"  !! no pose for {run} {a.cam}")
            summary.append((run, "FAILED", ""))
            continue
        T, photo = sol["T"], photo_score(xt, gray, view, sol["T"])
        Td, cd, spread = direct_polish(xt, gray, view, T)           # polish 1: works from any side
        if Td is None:
            print("  polish (direct): moved implausibly far (> 6 cm / 5 deg) from the first pose - NOT used")
        else:
            pd = photo_score(xt, gray, view, Td)
            mm, deg = pose_diff(Td, T)
            n_ag, n_st, sp_mm, sp_deg = spread
            agree = f"{n_ag} of {n_st} starts agree within {sp_mm:.0f} mm / {sp_deg:.2f} deg"
            if pd >= photo - 0.01:
                T, photo = Td, pd
                sol["note"] += f", polished {mm:.0f} mm / {deg:.1f} deg ({agree})"
                print(f"  polish (direct): moved {mm:.0f} mm, {deg:.1f} deg, photo -> {pd:.2f}; {agree}"
                      + ("   <-- few starts agree: check pose_check.jpg" if n_ag < 3 else ""))
            else:
                print(f"  polish (direct): no improvement (photo {photo:.2f} -> {pd:.2f}), pose kept as is")
        T2, n2, e2 = refine(xt, gray, view, T)                      # polish 2: sub-pixel when views are alike
        p2 = photo_score(xt, gray, view, T2)
        if n2 >= MIN_INLIERS and p2 >= photo - 0.01:
            print(f"  polish (tracking): {n2} points agree ({e2:.1f} px), photo {photo:.2f} -> {p2:.2f}")
        else:
            print("  polish (tracking): no help here (it needs two similar-looking views), pose kept as is")
        if n2 >= MIN_INLIERS and p2 >= photo - 0.01:
            moved = 1000 * np.linalg.norm(T2[:3, 3] - T[:3, 3])
            T, photo = T2, p2
            sol["note"] += f", refined on {n2} points ({e2:.1f} px, moved {moved:.0f} mm)"
            sol["err"] = e2
        c = T[:3, 3]
        look = T[:3, 2]
        cc = cube_check(xt, img, view, T)
        line1 = f"{a.cam}: {used} ({sol['note']})"
        line2 = (f"{quality_of(cc)} | photo {photo:.2f} | camera at "
                 f"({c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f}) m looking ({look[0]:+.2f}, {look[1]:+.2f}, {look[2]:+.2f})")
        print("  " + line1 + "\n  " + line2)
        vdir.mkdir(exist_ok=True)
        cv2.imwrite(str(vdir / "pose_check.jpg"),
                    draw_check(img, xt, view, T, tz, [line1, line2], cube=None if cc is None else cc[2]))

        if a.moving:
            P, rows, lost, tview = track_moving(run, a.cam, K, D, size, T, t0, fps)
            n_frames = len(P)
            np.save(vdir / "poses.npy", P)
            with open(vdir / "pose_track.csv", "w") as f:
                f.write("frame,tracked_points,reproj_px,note\n")
                f.writelines(f"{i},{n},{e:.2f},{note}\n" for i, n, e, note in rows)
            motion = np.linalg.norm(P[:, :3, 3] - P[0, :3, 3], axis=1).max()
            print(f"  tracked {n_frames} frames: {lost} lost ({lost / max(1, n_frames):.0%}), camera moved up to "
                  f"{100 * motion:.1f} cm" + ("   <-- tracking unreliable, watch pose_check.mp4" if lost > 0.1 * n_frames else ""))
            write_track_video(run, a.cam, vdir / "pose_check.mp4", P, tview, size, fps, t0)
            T = P[0]
            how_extra = f"; moving: poses.npy, {lost} of {n_frames} frames lost"
        else:
            how_extra = ""
        times = t0 + np.arange(n_frames) / fps
        vlib.save_version(run, a.cam, K, D, size, T, times,
                          f"camera_pose.py {used}: {sol['note']}; photo {photo:.2f}; err {sol['err']:.1f} px" + how_extra)
        g_small = gray
        solved.append((run, g_small, T))
        summary.append((run, used, quality_of(cc)))

    if summary:
        print("\nSummary:")
        for run, used, q in summary:
            print(f"  {str(run):32s} {used:9s} {q}")
        print("Open <run>/" + a.cam + "/pose_check.jpg for any run that isn't 'good'.")


def write_track_video(run, cam, path, P, view, size, fps, t0):
    xt = XtionView(run, t0)
    edges = cv2.Canny(xt.gray, 60, 150)
    v, u = np.nonzero(edges)
    X = xt.points(np.stack([u, v], 1).astype(float), r=1)
    X = X[~np.isnan(X[:, 0])]
    cap = cv2.VideoCapture(str(run / f"{cam}.mp4"))
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, view.size)
    for i in range(len(P)):
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f[:size[1], :size[0]], view.size, interpolation=cv2.INTER_AREA)
        uv, _, okp = view.project(X, P[i])
        for p in uv[okp].astype(int):
            f[p[1], p[0]] = (0, 255, 0)
        out.write(f)
    out.release()


if __name__ == "__main__":
    main()