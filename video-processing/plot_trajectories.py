#!/usr/bin/env python3
"""Overlay extracted cube trajectories as slide-size images.

ONE IMAGE PER GROUP, L0 underneath (cameras, shake, resolution, compression, occlusion):

    python3 plot_trajectories.py --groups runs/stack2/run04/perception -o traj_stack2_run04

  writes traj_stack2_run04_cameras.png, ..._shake.png, ..._resolution.png,
  ..._compression.png and ..._occlusion.png. Each shows L0 (perception/xtion) as a thick grey
  line underneath, with the group's versions on top: the three cameras, or levels 1-3 of
  one property. All five images share the same axes, so they can be compared slide to slide
  (--own-scale gives each its own). --td uses the real-depth versions (shake2_td, ...)
  instead of the estimated-depth ones; note mac_td's depth is known to be broken.

  It also writes traj_stack2_run04_slideshow.gif: the five images in turn, 4 s each, looping
  forever, so they fit on one slide (in Google Slides: Insert > Image > Upload from computer;
  a GIF plays and loops by itself). The frames line up exactly, so only the lines change.
  --gif-seconds 5 holds each image longer; --gif-width sets the size (default 1920 px);
  --gif-bg sets the background (default #FAFAFA, the deck's slide colour; GIF can't do soft
  transparency); --no-gif skips it.

  --robot path/to/robot_trials_scored.csv (from effects.py's results/effects/) colours each
  version's line green if it succeeded on the robot (at least 2 of its 3 trials) or red if it
  did not, keeping its dash style, with a grey end square. L0 stays grey. The task is read from the folder path
  (runs/<task>/<run>/perception); marks are only drawn for the recording the robot replayed
  (pick_place run05, slide_path run01, stack2 run04, bowl_drop run02). Success is the analysis's
  score: objective for pick_place and slide_path, the hand score for stack2 and bowl_drop.

ANY TRAJECTORIES YOU NAME:

    python3 plot_trajectories.py \
        L0=runs/stack2/run04/perception/xtion/trajectory.npz \
        shake2=runs/stack2/run04/perception/shake2/trajectory.npz \
        -o traj_stack2_run04.png

  Each argument is LABEL=path/to/trajectory.npz. The first is drawn in black as the
  reference; up to five more get colours.

Left panel: the cube's path seen from above (base frame, cm). Right: its height over time,
relative to L0's start. One legend for both sits underneath.

Options:
    --smooth 0.8    apply the replay's Gaussian position smoothing (sigma, s) first, so the plot
                    shows what the arm would follow; default: as extracted
    --title "..."   slide title drawn above the plot (default none; in --groups mode
                    "{group}" is replaced by the group's name)
    --width 13.3    figure width in inches (13.3 = a full 16:9 slide)

Needs: Python 3 with numpy and matplotlib.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIGHT, MID, DARK = "#4A90D9", "#0072B2", "#08306B"    # blues, light to dark (all >= 3:1 on white)
COLORS = [LIGHT, MID, DARK, "#D55E00", "#009E73"]
REF_DIR = "xtion"                                  # L0's folder under perception/
GROUPS = {
    "cameras": [("mac", "MacBook"), ("ipad", "iPad"), ("phone", "iPhone, handheld")],
    "shake": [("shake1", "Shake 1"), ("shake2", "Shake 2"), ("shake3", "Shake 3")],
    "resolution": [("res320", "320 px wide"), ("res160", "160 px wide"), ("res80", "80 px wide")],
    "compression": [("crf28", "CRF 28"), ("crf35", "CRF 35"), ("crf45", "CRF 45")],
    "occlusion": [("occ10", "10% occluded"), ("occ25", "25% occluded"), ("occ40", "40% occluded")],
}
# one scheme for every image: 1st line light blue dashed, 2nd mid blue dotted, 3rd dark blue solid
# (MacBook / iPad / iPhone, or level 1 / 2 / 3)
STYLES = [(LIGHT, (0, (6, 2))), (MID, (0, (1.5, 1.5))), (DARK, "-")]
ROBOT_RUN = {"pick_place": "run05", "slide_path": "run01", "stack2": "run04", "bowl_drop": "run02"}
OBJECTIVE_TASKS = {"pick_place", "slide_path"}


def read_robot(csv_path, base, suffix):
    """{version name: (successes, trials)} for the task and recording in base; {} if the robot
    did not replay this recording."""
    parts = os.path.normpath(os.path.abspath(base)).split(os.sep)
    task = next((x for x in parts if x in ROBOT_RUN), None)
    run = next((x for x in parts if re.fullmatch(r"run\d+", x)), None)
    if task is None or run is None:
        print(f"  --robot: can't tell the task and run from {base}; end squares left as they are")
        return {}
    if ROBOT_RUN[task] != run:
        print(f"  --robot: the robot replayed {task} {ROBOT_RUN[task]}, not {run}; end squares left as they are")
        return {}
    col = "obj_success" if task in OBJECTIVE_TASKS else "success"
    out = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            v = r["version"]
            if r["task"] != task or r["arm"] == "L0":
                continue
            if "+" in v or (suffix and not v.endswith(suffix)) or (not suffix and v.endswith("_td")):
                continue
            name = v[: len(v) - len(suffix)] if suffix else v
            ok = str(r.get(col, "")).strip() in ("1", "1.0", "True")
            k, n = out.get(name, (0, 0))
            out[name] = (k + ok, n + 1)
    print(f"  robot ({task} {run}): " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in out.items()))
    return out


def gauss_smooth(p, t, sigma_s):
    """Gaussian smoothing over time with the ends pinned, like the replay's position smoothing."""
    if sigma_s <= 0 or len(p) < 3:
        return p
    dt = float(np.median(np.diff(t)))
    s = sigma_s / dt
    r = int(np.ceil(3 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(p[:1], r, 0), p, np.repeat(p[-1:], r, 0)])
    out = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(p.shape[1])], 1)
    out[0], out[-1] = p[0], p[-1]
    return out


def load(path, smooth):
    d = np.load(path, allow_pickle=True)
    if "T_base" not in d.files:
        sys.exit(f"{path}: no T_base in this file (has {', '.join(d.files)})")
    T = d["T_base"]
    t = d["times"] if "times" in d.files else np.arange(len(T)) / 30.0
    p = T[:, :3, 3].astype(float)
    ok = np.isfinite(p).all(1)
    p, t = p[ok], np.asarray(t, float)[ok]
    return gauss_smooth(p, t, smooth) * 100.0, t - t[0]          # cm, seconds from the start


def style():
    plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 22, "xtick.labelsize": 18,
                         "ytick.labelsize": 18, "legend.fontsize": 20, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})


def draw(ref, others, out, width, title=None, underlay=False, lims=None, keep=False, robot=None):
    """ref, others: (label, p_cm, t_s, color, linestyle). underlay=True draws ref thick and grey
    beneath the others; otherwise ref is a black line on top. keep=True returns the figure open
    (for the slideshow) instead of closing it."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(width, width * 0.46), gridspec_kw=dict(wspace=0.28))
    z0 = ref[1][0, 2]
    rc, rlw, rz = ("#8C8C8C", 6.0, 1) if underlay else ("#1A1A1A", 3.2, 3)
    series = [(ref[0], ref[1], ref[2], rc, "-", rlw, rz)] + [(l, p, t, c, ls, 2.4, 2) for l, p, t, c, ls in others]
    handles = []
    for lab, p, t, c, ls, lw, z in series:
        res = (robot or {}).get(lab) if lab != ref[0] else None
        end_c = c
        if res is not None:                            # robot outcome: line green if most trials succeeded, else red
            c = "#1A9850" if 2 * res[0] > res[1] else "#D73027"
            end_c = "#777777"
        a1.plot(p[:, 0], p[:, 1], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round")
        a1.plot(p[0, 0], p[0, 1], "o", color=c, ms=10, zorder=4)
        a1.plot(p[-1, 0], p[-1, 1], "s", color=end_c, ms=10, zorder=4)
        h, = a2.plot(t, p[:, 2] - z0, color=c, lw=lw, ls=ls, label=lab, zorder=z, solid_capstyle="round")
        handles.append(h)
    if lims:
        (x0, x1), (y0, y1), (h0, h1), tmax = lims
        a2.set_ylim(h0 - z0, h1 - z0); a2.set_xlim(-0.2, tmax + 0.2)
    else:
        P = np.concatenate([p for _, p, *_ in series])
        x0, x1, y0, y1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
        mx, my = (x1 - x0) * 0.06 + 0.5, (y1 - y0) * 0.06 + 0.5
        x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
        a2.margins(0.06)
    equal_scale(fig, a1, x0, x1, y0, y1)              # true top-down shape; both panels keep the same size
    a1.set_xlabel("x (cm)"); a1.set_ylabel("y (cm)")
    a2.set_xlabel("Time (s)"); a2.set_ylabel("Height above start (cm)")
    a2.axhline(0, color="#DDDDDD", lw=1, zorder=0)
    marks = [plt.Line2D([], [], marker="o", ls="", color="#777777", ms=10),
             plt.Line2D([], [], marker="s", ls="", color="#777777", ms=10)]
    labels = [h.get_label() for h in handles] + ["start", "end"]
    ncol = len(labels) if sum(len(l) for l in labels) <= 60 else (len(labels) + 1) // 2
    fig.legend(handles + marks, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol,
               fontsize=20, handlelength=2.6, columnspacing=1.6, handletextpad=0.5)
    if title:
        fig.suptitle(title, x=0.06, y=1.02, ha="left", fontsize=26)
    fig.savefig(out, dpi=200, bbox_inches="tight", transparent=True)
    print(f"wrote {out}")
    for lab, p, t, *_ in series:
        path = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        print(f"  {lab:18s} {t[-1]:5.1f} s  path {path:6.1f} cm  "
              f"end ({p[-1, 0]:.1f}, {p[-1, 1]:.1f}, {p[-1, 2] - z0:.1f}) cm")
    if keep:
        return fig
    plt.close(fig)


def write_slideshow(figs, out, seconds, width_px, bg):
    """One looping GIF that shows each figure in turn. Every frame is cropped to the same box (the
    union of the figures' tight boxes), so the axes stay put from frame to frame. GIF has no partial
    transparency, so frames sit on a solid background (default: the deck's slide colour)."""
    import io
    from PIL import Image
    from matplotlib.transforms import Bbox
    boxes = []
    for fig in figs:
        fig.canvas.draw()
        boxes.append(fig.get_tightbbox(fig.canvas.get_renderer()))
    box = Bbox.union(boxes).padded(0.15)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    mediancut = getattr(Image, "Quantize", Image).MEDIANCUT
    frames = []
    for fig in figs:
        for ax in fig.axes:
            ax.set_facecolor(bg)                       # no white box behind each panel
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches=box, facecolor=bg, transparent=False)
        im = Image.open(buf).convert("RGB")
        if width_px and im.width > width_px:
            im = im.resize((width_px, round(im.height * width_px / im.width)), resample)
        frames.append(im.quantize(colors=256, method=mediancut))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(seconds * 1000), loop=0)
    mb = os.path.getsize(out) / 1e6
    print(f"wrote {out}  ({len(frames)} frames, {seconds:g} s each, {frames[0].width}x{frames[0].height} px, {mb:.1f} MB)")
    if mb > 50:
        print("  over Google Slides' 50 MB image limit: lower --gif-width")


def equal_scale(fig, ax, x0, x1, y0, y1):
    """Widen the x or y range so 1 cm is the same length on both axes, without shrinking the panel."""
    pos = ax.get_position()
    W, H = fig.get_size_inches()
    box = (pos.height * H) / (pos.width * W)          # panel height / width
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if h / w > box:
        w = h / box
    else:
        h = w * box
    ax.set_xlim(cx - w / 2, cx + w / 2)
    ax.set_ylim(cy - h / 2, cy + h / 2)


def shared_limits(tracks, pad=0.06):
    P = np.concatenate([p for _, p, _ in tracks])
    T = max(t[-1] for _, _, t in tracks)
    out = []
    for j in range(3):
        lo, hi = float(P[:, j].min()), float(P[:, j].max())
        m = (hi - lo) * pad + 0.5
        out.append((lo - m, hi + m))
    # make the top-down box square-ish so equal aspect doesn't leave one axis cramped
    (x0, x1), (y0, y1) = out[0], out[1]
    span = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - span / 2, cx + span / 2), (cy - span / 2, cy + span / 2), out[2], T


def run_groups(a):
    base = a.groups
    ref_path = os.path.join(base, REF_DIR, "trajectory.npz")
    if not os.path.exists(ref_path):
        sys.exit(f"no L0 trajectory at {ref_path}; check the folder (ls \"{base}\")")
    ref = ("Baseline", *load(ref_path, a.smooth))
    suf = "_td" if a.td else ""
    loaded = {}
    for g, members in GROUPS.items():
        for name, lab in members:
            path = os.path.join(base, name + suf, "trajectory.npz")
            if os.path.exists(path):
                loaded[(g, name)] = (lab + (" (real depth)" if a.td else ""), *load(path, a.smooth))
            else:
                print(f"  missing {path} - left out")
    lims = None if a.own_scale else shared_limits([ref] + list(loaded.values()))
    rob = read_robot(a.robot, base, suf) if a.robot else {}
    robot = {lab: rob[name] for (g, name), (lab, *_r) in loaded.items() if name in rob}
    prefix = a.out[:-4] if a.out.lower().endswith(".png") else a.out
    figs = []
    for g, members in GROUPS.items():
        others = []
        for i, (name, _) in enumerate(members):
            if (g, name) not in loaded:
                continue
            lab, p, t = loaded[(g, name)]
            c, ls = STYLES[i]
            others.append((lab, p, t, c, ls))
        if not others:
            print(f"  {g}: nothing found, skipped")
            continue
        title = a.title.replace("{group}", g) if a.title else None
        figs.append(draw(ref, others, f"{prefix}_{g}.png", a.width, title, underlay=True, lims=lims, keep=True,
                         robot=robot))
    if figs and not a.no_gif:
        write_slideshow(figs, f"{prefix}_slideshow.gif", a.gif_seconds, a.gif_width, a.gif_bg)
    for fig in figs:
        plt.close(fig)


def run_named(a):
    if not a.traj:
        sys.exit("give LABEL=path/to/trajectory.npz arguments, or --groups path/to/perception")
    items = []
    for s in a.traj:
        if "=" not in s:
            sys.exit(f"'{s}': write it as LABEL=path/to/trajectory.npz")
        lab, path = s.split("=", 1)
        items.append((lab, *load(path, a.smooth)))
    if len(items) > 1 + len(COLORS):
        sys.exit(f"at most {1 + len(COLORS)} trajectories")
    others = [(l, p, t, *(STYLES[i] if i < len(STYLES) else (COLORS[i], "-"))) for i, (l, p, t) in enumerate(items[1:])]
    out = a.out if a.out.lower().endswith(".png") else a.out + ".png"
    draw(items[0], others, out, a.width, a.title)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj", nargs="*", metavar="LABEL=FILE")
    ap.add_argument("--groups", metavar="PERCEPTION_DIR", help="one image per group, L0 underneath")
    ap.add_argument("--td", action="store_true", help="--groups: use the real-depth (_td) versions")
    ap.add_argument("--own-scale", action="store_true", help="--groups: each image gets its own axes")
    ap.add_argument("--robot", metavar="CSV", help="--groups: robot_trials_scored.csv; colour lines by robot success")
    ap.add_argument("-o", "--out", default="trajectories.png")
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--width", type=float, default=13.3)
    ap.add_argument("--gif-seconds", type=float, default=6.8, help="--groups: seconds each image stays up")
    ap.add_argument("--gif-width", type=int, default=1920, help="--groups: slideshow width in pixels")
    ap.add_argument("--gif-bg", default="#FAFAFA", help="--groups: slideshow background colour")
    ap.add_argument("--no-gif", action="store_true", help="--groups: skip the slideshow")
    a = ap.parse_args()
    style()
    if a.groups:
        run_groups(a)
    else:
        run_named(a)


if __name__ == "__main__":
    main()