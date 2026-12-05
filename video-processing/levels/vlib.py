"""Shared helpers for the quality levels (Mac, perception venv).

Every version of a run lives next to the L0 data, in the same shape:
  runs/<task>/runNN/<version>.mp4               the video perceive.py reads
  runs/<task>/runNN/<version>/camera.yaml       K, D, size, T_base_optical (4x4), how it was made
  runs/<task>/runNN/<version>/frames.csv        index,time (pc clock, s) of every video frame
  runs/<task>/runNN/<version>/depth/000000.png  depth, 16-bit mm, same size as the video
                                                (written by depth_anything.py)
L0 stays where prep_runs.py put it (runs/.../xtion/).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "perception"))
from lift import base_to_optical, kabsch  # noqa: E402,F401  (base_link -> Xtion optical frame, same as L0)

# The ladder, in report order: version -> (level, what it is)
VERSIONS = {
    "l1":     ("L1", "Xtion RGB, depth from Depth Anything"),
    "mac":    ("L2", "MacBook side camera (filmed)"),
    "phone":  ("L3", "handheld phone (filmed)"),
    "shake1": ("L3", "L1 + synthetic shake, light"),
    "shake2": ("L3", "L1 + synthetic shake, medium"),
    "shake3": ("L3", "L1 + synthetic shake, strong"),
    "ipad":   ("L4", "iPad, low-res webcam stand-in (filmed)"),
    "res320": ("L4", "L1 shrunk to 320 px wide"),
    "res160": ("L4", "L1 shrunk to 160 px wide"),
    "res80":  ("L4", "L1 shrunk to 80 px wide"),
    "crf28":  ("L5", "L1 re-encoded, H.264 quality 28"),
    "crf35":  ("L5", "L1 re-encoded, H.264 quality 35"),
    "crf45":  ("L5", "L1 re-encoded, H.264 quality 45"),
    "occ10":  ("L6", "L1 + patch over 10% of the object"),
    "occ25":  ("L6", "L1 + patch over 25% of the object"),
    "occ40":  ("L6", "L1 + patch over 40% of the object"),
}
FILMED = ("mac", "phone", "ipad")
TABLE_Z_DEFAULT = -0.052


def run_dirs(args):
    """Run folders from the command line (globs already expanded by the shell)."""
    out = [Path(a) for a in args if (Path(a) / "xtion").is_dir()]
    if not out:
        raise SystemExit("no run folders given (e.g. runs/*/run*)")
    return sorted(out)


# ------------------------------------------------------------------ L0 (Xtion) ---
def xtion_frames(run):
    """L0 color frames (BGR), and their times (s, pc clock)."""
    files = sorted((run / "xtion" / "rgb").glob("*.png"))
    csv = np.genfromtxt(run / "xtion" / "frames.csv", delimiter=",", skip_header=1, ndmin=2)
    return files, csv[:len(files), 1]


def xtion_camera(run):
    cam = yaml.safe_load((run / "xtion" / "camera.yaml").read_text())
    K = np.array(cam["K"], float).reshape(3, 3)
    D = np.array(cam.get("D", [0, 0, 0, 0, 0]), float).ravel()
    size = (int(cam.get("width", 640)), int(cam.get("height", 480)))
    return K, D, size, base_to_optical(cam)


def xtion_cloud(run, step=2):
    """The Xtion's frame-0 depth as base_link points (every step-th pixel)."""
    K, _, _, T = xtion_camera(run)
    d = cv2.imread(str(sorted((run / "xtion" / "depth").glob("*.png"))[0]), cv2.IMREAD_UNCHANGED)
    v, u = np.mgrid[0:d.shape[0]:step, 0:d.shape[1]:step]
    Z = d[v, u] / 1000.0
    ok = (Z > 0.1) & (Z < 4.0)
    u, v, Z = u[ok], v[ok], Z[ok]
    pc = np.stack([(u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1], Z], 1)
    return pc @ T[:3, :3].T + T[:3, 3]


def table_z(run):
    """Height of the table in base_link as the Xtion saw it in frame 0 (median of the
    points within 3 cm of the nominal table height). The same calibration as L0, so the
    other levels are scaled to the same table."""
    K, _, _, T = xtion_camera(run)
    d = cv2.imread(str(sorted((run / "xtion" / "depth").glob("*.png"))[0]), cv2.IMREAD_UNCHANGED)
    v, u = np.nonzero(d > 0)
    Z = d[v, u] / 1000.0
    pc = np.stack([(u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1], Z], 1)
    z = (T[:3, :3] @ pc.T).T[:, 2] + T[2, 3]
    near = z[np.abs(z - TABLE_Z_DEFAULT) < 0.03]
    return float(np.median(near)) if len(near) > 500 else TABLE_Z_DEFAULT


# ------------------------------------------------------------- version files ---
def save_version(run, name, K, D, size, T_bo, times, how):
    vdir = run / name
    vdir.mkdir(exist_ok=True)
    cam = {"version": name, "level": VERSIONS.get(name, ("?", ""))[0], "how": how,
           "width": int(size[0]), "height": int(size[1]),
           "K": [float(v) for v in np.asarray(K).ravel()], "D": [float(v) for v in np.asarray(D).ravel()],
           "T_base_optical": [[float(v) for v in row] for row in np.asarray(T_bo)]}
    (vdir / "camera.yaml").write_text(yaml.safe_dump(cam, sort_keys=False))
    (vdir / "frames.csv").write_text("index,time\n" + "".join(f"{i},{t:.6f}\n" for i, t in enumerate(times)))


def load_version(run, name):
    cam = yaml.safe_load((run / name / "camera.yaml").read_text())
    K = np.array(cam["K"], float).reshape(3, 3)
    D = np.array(cam.get("D", [0] * 5), float).ravel()
    T = np.array(cam["T_base_optical"], float)
    times = np.genfromtxt(run / name / "frames.csv", delimiter=",", skip_header=1, ndmin=2)[:, 1]
    return K, D, (cam["width"], cam["height"]), T, times


def load_poses(run, name):
    """Per-frame T_base_optical (N, 4, 4) for a moving camera (camera_pose.py --moving), else None."""
    f = run / name / "poses.npy"
    return np.load(f) if f.exists() else None


# ---------------------------------------------------------------------- video ---
def _encoder():
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libx264" if "libx264" in out else "h264_videotoolbox"


def write_video(path, frames, fps=30.0, crf=12):
    """BGR frames -> H.264 mp4. crf 12 = visually lossless (as prep_runs.py's cuts); the
    compression level (L5) passes its own crf. Even sizes are required by H.264, so odd
    sizes are padded by one pixel on the right / bottom (K is unaffected)."""
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found")
    h, w = frames[0].shape[:2]
    enc = _encoder()
    q = ["-crf", str(crf), "-preset", "medium"] if enc == "libx264" else ["-q:v", str(max(1, 100 - 2 * crf))]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", enc, *q,
           "-pix_fmt", "yuv420p", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit(f"ffmpeg failed writing {path}")


def read_video(path, size=None):
    """All frames (BGR). size=(w, h) crops the 1-px padding write_video may have added."""
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f[:size[1], :size[0]] if size else f)
    return out