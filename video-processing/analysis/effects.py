#!/usr/bin/env python3
"""Watch Once, Act - every analysis in the final analysis plan, written as CSV tables and figures.

Usage (Mac, from video-processing/):
  python3 analysis/effects.py                    every part whose inputs exist
  python3 analysis/effects.py --part robot       one part (or a comma list): robot, calib, offline, smoothing,
                                                 link, stages, camcheck
  python3 analysis/effects.py --boot 2000        fewer bootstrap draws for a quick look
  python3 analysis/effects.py --check            list what each part would read, and stop

Reads (each path is an option; these are the defaults):
  results/robot/trials_final.csv     the cleaned robot log (run_trials.py --final on the lab PC)
  results/robot/follow_log.jsonl     replay's plan for every trial (what replay changed)
  results/robot/handeye.csv          the hand-eye check (handeye.py)
  results/trial_plan.csv, results/trial_plan_combos.csv
                                     perception failures, which never ran on the arm
  calibration/current.yaml           the published base_link -> camera_link calibration
  calibration/touch_points_*.yaml    the touch-point raw points (the newest, unless --touch)
  runs/<task>/<run>/perception/<version>/trajectory.npz + trajectory.yaml   (lift.py)
  runs/<task>/<run>/perception/<version>/tracks.npz, detections.json, mask.png, target_mask.png
  runs/<task>/<run>/<version>/camera.yaml, frames.csv, depth/*.png (+ poses.npy for the phone),
  levels/true_depth.py and perception/lift.py (imported, as lift.py does)

Writes results/effects/:
  robot_*.csv      scored trials, success with Wilson intervals, distance curves, perception and
                   execution split, failure routes, McNemar, drift, slide_path spot 5, replay changes,
                   sensitivity
  calib_*.csv      hand-eye fits, the per-trial calibration model against L0, touch-point refit,
                   uniform against sideways camera scale
  offline_*.csv    measures per recording x version, paired effects with bootstrap CI + Wilcoxon +
                   Holm, per task, dose-response, the stage-swap split, interactions (predictions
                   are written before any combination is read), the noise floor
  smoothing_*.csv  how much replay's smoothing hides, at sigma 0 / 0.1 / 0.4 / 0.8 s
  link_*.csv       offline error -> robot success: logistic fits, cross-arm and leave-one-property-out
                   checks, the combination check, carry-over slopes
  stage_*.csv      per-stage measures: Grounding DINO scores (detections.json), visible share and still-cube
                   jitter of the 2D tracks, 2D track error against L0's tracks mapped into the version
                   (levels/true_depth.py), estimated against real depth on the cube by height above its
                   start, on the table, and on the box rim during the bowl_drop carry
  camcheck_*.csv   the filmed cameras' calibration: L0's cube projected into mac / ipad / phone at frame 0
                   (mask overlap, offset from the camera's own track) and on later frames (extra offset:
                   sync plus the part of a rotation error that grows with the motion), the phone's spread
                   on still frames, and how far a 0.5 / 1 deg turn of the camera moves each demo
  fig_*.png        the figures

Definitions follow the analysis plan doc ("Watch Once, Act - Analysis Plan"). Every distance is in
cm. Offline errors compare a version with L0 on the same recording after moving the version's
start onto L0's start; recordings are the unit of pairing and of the bootstrap.
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="All-NaN slice")
warnings.filterwarnings("ignore", message="Mean of empty slice")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "levels"))

try:                                                   # the ladder, from the repo when available
    from vlib import VERSIONS                          # noqa: E402
except Exception:                                      # standalone copy: the same 16 versions
    VERSIONS = {v: (lv, "") for v, lv in [
        ("l1", "L1"), ("mac", "L2"), ("phone", "L3"), ("shake1", "L3"), ("shake2", "L3"), ("shake3", "L3"),
        ("ipad", "L4"), ("res320", "L4"), ("res160", "L4"), ("res80", "L4"), ("crf28", "L5"), ("crf35", "L5"),
        ("crf45", "L5"), ("occ10", "L6"), ("occ25", "L6"), ("occ40", "L6")]}

# ------------------------------------------------------------------------------ settings ---
TASKS = ["pick_place", "slide_path", "stack2", "bowl_drop"]
GRASP_TASKS = ("pick_place", "stack2", "bowl_drop")
TARGET_TASKS = ("stack2", "bowl_drop")
ROBOT_REC = {"pick_place": "run05", "bowl_drop": "run02", "slide_path": "run01", "stack2": "run04"}
FILMED = ("mac", "ipad", "phone")
EDITS = {"shake": ["shake1", "shake2", "shake3"], "resolution": ["res320", "res160", "res80"],
         "compression": ["crf28", "crf35", "crf45"], "occlusion": ["occ10", "occ25", "occ40"]}
LEVEL_X = {"shake1": 1, "shake2": 2, "shake3": 3, "res320": 1, "res160": 2, "res80": 3,     # level step
           "crf28": 1, "crf35": 2, "crf45": 3, "occ10": 1, "occ25": 2, "occ40": 3}
PHYS_X = {"shake1": 1, "shake2": 2, "shake3": 3, "res320": 2, "res160": 4, "res80": 8,       # physical
          "crf28": 28, "crf35": 35, "crf45": 45, "occ10": 10, "occ25": 25, "occ40": 40}
PHYS_UNIT = {"shake": "strength", "resolution": "downscale factor", "compression": "CRF",
             "occlusion": "% covered"}
EXCLUDE_REAL = {"mac_td"}             # rendered depth broken from the Mac's side (plan: Exclusions)
THRESH_CM = 3.0                       # yes/no success for pick_place and slide_path
CURVE_D = np.round(np.arange(0, 8.0001, 0.25), 2)
OFFSPOT_CM = 3.0
OFF_TABLE_M = 0.015                   # pick_place / slide_path end found this far above its start: a misdetection
MOVE_START_M, SETTLE_M = 0.005, 0.003                 # follow.py: when the demo cube moves / settles
SMOOTH_SIGMAS = [(0.0, 0.0), (0.1, 0.025), (0.4, 0.1), (0.8, 0.2)]   # (position, rotation) sigma, s
AS_RUN_SIGMA = (0.8, 0.2)             # logged on every plan
PRIMARY = ("end_cm", "path_cm")
SECONDARY = ("rot_end_deg", "rot_rms_deg", "path_ratio", "jitter_cm", "target_cm")
CODES = ["OK", "G", "S", "P", "T", "C", "F", "E", "PF"]   # PF = perception failure, never ran
# Perception failures if the plan files aren't there (stack2 run04 had no usable target):
PF_FALLBACK = [("stack2", v, s) for v in ("res320", "res160", "res320_td", "res160_td",
                                          "shake2+res160_td", "occ25+shake2+res160+crf35_td") for s in (1, 3, 5)]
FX_DEFAULT, FX_CALIBRATED = 525.0, 557.0             # Xtion driver default and the checkerboard result


# ------------------------------------------------------------------------------- helpers ---
def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def write(path, rows, keys=None):
    rows = list(rows)
    if not rows:
        return
    if keys is None:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in keys})
    print(f"  wrote {path}")


def fmt(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        return round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def tparse(s):
    try:
        return datetime.strptime(s.strip()[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, AttributeError):
        return None


# --------------------------------------------------------------------------------- stats ---
def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n: stays inside 0-1 and behaves at small n."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p from the two kinds of discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def wilcoxon_p(d):
    """Two-sided Wilcoxon signed-rank p; exact (ties by average ranks) up to n = 30, normal above.
    Zero differences are dropped."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d) & (d != 0)]
    n = len(d)
    if n == 0:
        return np.nan
    r = rankdata(np.abs(d))
    w = r[d > 0].sum()
    if n > 30:
        mu = n * (n + 1) / 4
        _, cnt = np.unique(r, return_counts=True)
        var = n * (n + 1) * (2 * n + 1) / 24 - (cnt ** 3 - cnt).sum() / 48
        z = (abs(w - mu) - 0.5) / math.sqrt(var)
        return min(1.0, math.erfc(z / math.sqrt(2)))
    r2 = np.round(2 * r).astype(int)                   # half ranks -> integers
    counts = np.zeros(r2.sum() + 1)
    counts[0] = 1
    for x in r2:
        counts[x:] = counts[x:] + counts[:-x].copy() if x else counts
    counts /= counts.sum()
    w2 = int(round(2 * w))
    return min(1.0, 2 * min(counts[:w2 + 1].sum(), counts[w2:].sum()))


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.nonzero(np.isfinite(ps))[0]
    order = ok[np.argsort(ps[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        out[j] = run
    return out


def boot_ci(d, rng, B, stat=np.median):
    """stat(d) and its percentile bootstrap 95% interval, resampling the values (recordings)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan, np.nan, np.nan
    if len(d) == 1:
        return float(stat(d)), np.nan, np.nan
    idx = rng.integers(0, len(d), size=(B, len(d)))
    bs = stat(d[idx], axis=1)
    return float(stat(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def theil_sen(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    keep = np.abs(dx) > 1e-12
    if not keep.any():
        return np.nan, np.nan
    m = float(np.median((y[j] - y[i])[keep] / dx[keep]))
    return m, float(np.median(y - m * x))


def logit_fit(X, y, lam=1e-2, iters=200):
    """Logistic regression by Newton's method; X has no intercept column (added here). A small ridge
    on the slopes keeps a perfectly separated set finite."""
    X = np.c_[np.ones(len(X)), np.asarray(X, float)]
    y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    pen = lam * np.r_[0, np.ones(X.shape[1] - 1)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (y - p) - pen * b
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen) + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def logit_pred(b, X):
    X = np.c_[np.ones(len(X)), np.asarray(X, float)]
    return 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def auc(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    if y.min() == y.max():
        return np.nan
    r = rankdata(p)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def kabsch(P, Q):
    """R, t minimising |R P + t - Q| (rows are points)."""
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.eye(P.shape[1])
    D[-1, -1] = d
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def umeyama(P, Q):
    """s, R, t minimising |s R P + t - Q| (any dimension)."""
    cp, cq = P.mean(0), Q.mean(0)
    A, B = P - cp, Q - cq
    U, S, Vt = np.linalg.svd(B.T @ A / len(P))
    D = np.eye(P.shape[1])
    D[-1, -1] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (A ** 2).sum(1).mean())
    return s, R, cq - s * R @ cp


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.nanmean(x ** 2))) if np.isfinite(x).any() else np.nan


# =========================================================================== robot part ===
def robot_version(level):
    """'L0', 'L0anchor', 'shake2', 'shake2_td', 'occ25+shake2_td' -> what the row is."""
    lv = (level or "").strip()
    if lv in ("L0", "xtion"):
        return {"kind": "L0", "arm": "L0", "base": "L0", "version": "L0"}
    if lv == "L0anchor":
        return {"kind": "anchor", "arm": "L0", "base": "L0", "version": "L0anchor"}
    td = lv.endswith("_td")
    base = lv[:-3] if td else lv
    return {"kind": "combo" if "+" in base else "single", "arm": "real" if td else "est", "base": base,
            "version": lv}


def prop_of(base):
    if base in ("L0", "L0anchor"):
        return "reference"
    if "+" in base:
        return "combination"
    if base == "l1":
        return "depth"
    if base in FILMED:
        return "camera"
    for p, vs in EDITS.items():
        if base in vs:
            return p
    return "other"


def read_follow_log(path):
    """follow_log.jsonl, record by record (some lines hold two records run together)."""
    if not path.exists():
        return []
    s, dec, i, out = path.read_text(), json.JSONDecoder(), 0, []
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s):
            break
        try:
            o, i = dec.raw_decode(s, i)
        except json.JSONDecodeError:
            j = s.find("\n", i)
            i = len(s) if j < 0 else j + 1
            continue
        o["_t"] = tparse(o.get("time", ""))
        out.append(o)
    return out


def plan_of(rec):
    """The plan that ran (the last one with status ok), with the grasp yaw parsed from its label."""
    plans = rec.get("plans") or []
    if not plans:
        return {}
    ok = [p for p in plans if p.get("status") == "ok"]
    p = dict((ok or plans)[-1])
    m = re.search(r"grasp at (-?\d+(?:\.\d+)?) deg", p.get("label", ""))
    p["grasp_yaw_deg"] = float(m.group(1)) if m else np.nan
    p["attempts"] = len(plans)
    return p


def join_follow(rows, recs, window_s=900):
    by = defaultdict(list)
    for r in recs:
        if r["_t"] is not None:
            by[(r.get("task"), r.get("demo"), r.get("level"))].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["_t"])
    n = 0
    for row in rows:
        row["plan"] = {}
        t = row.get("_t")
        cand = by.get((row["task"], row["demo"], row["level"]), [])
        best = None
        for r in cand:
            if t is not None and r["_t"] <= t and (t - r["_t"]).total_seconds() <= window_s:
                best = r
        if best is not None:
            row["plan"] = plan_of(best)
            n += 1
    return n


def read_plan_failures(results):
    """Trials that never reached the arm: (task, version, spot) with status != ok in the plans."""
    out, seen = [], False
    for name in ("trial_plan.csv", "trial_plan_combos.csv"):
        p = results / name
        if not p.exists():
            continue
        seen = True
        for r in csv.DictReader(open(p)):
            if r.get("status", "ok") != "ok":
                try:
                    out.append((r["task"], r["version"], int(r["spot"]), r["status"]))
                except (KeyError, ValueError):
                    pass
    if not seen:
        print("  (no trial_plan*.csv: using the known perception failures, stack2 res320/res160 and two combinations)")
        out = [(t, v, s, "perception failed: target (fallback list)") for t, v, s in PF_FALLBACK]
    return sorted(set(out))


def load_robot(path, results, follow_path):
    raw = list(csv.DictReader(open(path)))
    rows = []
    for r in raw:
        v = robot_version(r.get("level"))
        row = {**v, "time": r.get("time", ""), "_t": tparse(r.get("time", "")), "task": r["task"],
               "demo": r.get("demo", ""), "level": r.get("level", ""), "mode": r.get("mode", ""),
               "label_spot": int(fnum(r.get("spot"))) if np.isfinite(fnum(r.get("spot"))) else None,
               "code": (r.get("code") or "").strip().upper(), "success": int(r.get("success") in ("1", "True", "true")),
               "flag": r.get("flag", ""), "exclude": r.get("exclude", ""), "note": r.get("note", ""),
               "start": np.array([fnum(r.get("cube_x")), fnum(r.get("cube_y"))]),
               "goal": np.array([fnum(r.get("goal_x")), fnum(r.get("goal_y"))]),
               "goal_z": fnum(r.get("goal_z")),
               "end": np.array([fnum(r.get("end_x")), fnum(r.get("end_y"))]),
               "end_z": fnum(r.get("end_z")), "replay_err_cm": fnum(r.get("err_xy_cm")), "source": "robot"}
        if row["flag"].startswith("end equal to start"):     # the camera re-found the cube in the wrong place
            row["end"] = np.array([np.nan, np.nan])
            row["end_z"] = np.nan
        dz = row["end_z"] - fnum(r.get("cube_z"))
        if row["task"] in ("pick_place", "slide_path") and np.isfinite(dz) and dz > OFF_TABLE_M:
            row["end"] = np.array([np.nan, np.nan])          # re-found well above the table: not the cube
            row["end_z"] = np.nan
            row["flag"] = (row["flag"] + "; " if row["flag"] else "") + f"end re-found {100 * dz:.1f} cm above its start"
        if not row["code"]:                                  # e.g. '3-5-2 P: on second leg ...'
            m = re.search(r"(?<![A-Za-z])(OK|[GSPTCFE])(?![A-Za-z])", row["note"])
            row["code"] = m.group(1) if m else ("OK" if row["success"] else "?")
        row["prop"] = prop_of(row["base"])
        rows.append(row)
    recs = read_follow_log(follow_path)
    n_join = join_follow(rows, recs) if recs else 0
    print(f"  {len(rows)} trials in {path.name}; {n_join} matched to a plan in {follow_path.name}"
          if recs else f"  {len(rows)} trials in {path.name}; no follow log")
    for task, ver, spot, status in read_plan_failures(results):
        v = robot_version(ver)
        rows.append({**v, "time": "", "_t": None, "task": task, "demo": "", "level": ver, "mode": "",
                     "label_spot": spot, "code": "PF", "success": 0, "flag": "", "note": status,
                     "exclude": "real-depth comparison: Mac rendering" if ver in EXCLUDE_REAL else "",
                     "start": np.full(2, np.nan), "goal": np.full(2, np.nan), "goal_z": np.nan,
                     "end": np.full(2, np.nan), "end_z": np.nan, "replay_err_cm": np.nan,
                     "source": "plan (perception failure)", "plan": {}, "prop": prop_of(v["base"])})
    return rows, recs


def spot_refs(rows):
    """L0's reference at each task + labelled spot: mean start, end and planned goal."""
    ref = defaultdict(lambda: {"start": [], "end": [], "end_ok": [], "goal": [], "goal_z": [], "ok": []})
    for r in rows:
        if r["kind"] == "L0" and r["label_spot"]:
            d = ref[(r["task"], r["label_spot"])]
            d["start"].append(r["start"])
            d["goal"].append(r["goal"])
            d["goal_z"].append(r["goal_z"])
            d["ok"].append(r["success"])
            if np.isfinite(r["end"]).all():
                d["end"].append(r["end"])
                if r["success"]:
                    d["end_ok"].append(r["end"])
    out = {}
    for k, d in ref.items():
        ends = d["end_ok"] or d["end"]                    # where L0 put the cube when it succeeded
        out[k] = {"start": np.nanmean(d["start"], 0), "goal": np.nanmean(d["goal"], 0),
                  "goal_z": np.nanmean(d["goal_z"]) if np.isfinite(d["goal_z"]).any() else np.nan,
                  "end": np.mean(ends, 0) if ends else np.full(2, np.nan), "n_end": len(ends),
                  "n": len(d["start"]), "ok": int(sum(d["ok"]))}
    return out


def score_robot(rows):
    """Matched spot, objective end error, perception and execution distances, objective success."""
    refs = spot_refs(rows)
    grey = [r["end"] for r in rows if r["task"] == "stack2" and r["success"] and r["source"] == "robot"
            and np.isfinite(r["end"]).all()]
    grey_ref = np.median(grey, 0) if grey else np.full(2, np.nan)
    grey_z = np.nanmedian([r["end_z"] for r in rows if r["task"] == "stack2" and r["success"]
                           and np.isfinite(r["end_z"])]) if grey else np.nan
    for r in rows:
        r.update(match_spot=None, match_cm=np.nan, obj_cm=np.nan, perc_cm=np.nan, exec_cm=np.nan,
                 aim3d_cm=np.nan, obj_success=r["success"], offspot=False)
        if r["source"] != "robot":
            r["match_spot"] = r["label_spot"]
            r["obj_cm"] = np.inf                          # never moved: outside every distance
            continue
        cands = {s: v for (t, s), v in refs.items() if t == r["task"]}
        if not cands:
            continue
        if not np.isfinite(r["start"]).all():           # refused before the cube was measured
            r["match_spot"] = r["label_spot"]
            if r["code"] == "F":
                r["obj_cm"] = np.inf
                r["obj_success"] = 0
            continue
        s, d = min(((s, float(np.linalg.norm(r["start"] - v["start"]))) for s, v in cands.items()),
                   key=lambda x: x[1])
        r["match_spot"], r["match_cm"] = s, 100 * d
        ref = cands[s]
        shift = r["start"] - ref["start"] if r["task"] in ("pick_place", "slide_path") else np.zeros(2)
        goal_ref = ref["goal"] + shift
        if np.isfinite(r["goal"]).all():
            r["perc_cm"] = 100 * float(np.linalg.norm(r["goal"] - goal_ref))
        if r["task"] in ("pick_place", "slide_path"):
            if not np.isfinite(r["end"]).all() and r["code"] == "F":
                r["obj_cm"], r["obj_success"] = np.inf, 0
            elif np.isfinite(r["end"]).all():
                r["obj_cm"] = 100 * float(np.linalg.norm(r["end"] - (ref["end"] + shift)))
                r["obj_success"] = int(r["obj_cm"] <= THRESH_CM)
        elif r["task"] == "stack2":
            if np.isfinite(r["end"]).all():
                r["obj_cm"] = 100 * float(np.linalg.norm(r["end"] - grey_ref))
        else:                                             # bowl_drop: the release point is the aim
            if np.isfinite(r["goal"]).all():
                dz = (r["goal_z"] - ref["goal_z"]) if np.isfinite(r["goal_z"]) and np.isfinite(ref["goal_z"]) else 0.0
                r["aim3d_cm"] = 100 * float(math.hypot(np.linalg.norm(r["goal"] - ref["goal"]), dz))
        if r["task"] == "bowl_drop":
            r["exec_cm"] = fnum(r["plan"].get("release_off_mm")) / 10
        elif np.isfinite(r["end"]).all() and np.isfinite(r["goal"]).all():
            r["exec_cm"] = 100 * float(np.linalg.norm(r["end"] - r["goal"]))
        r["offspot"] = bool(r["flag"].startswith("started"))
    return refs, grey_ref, grey_z


def is_main(r):
    """Rows that enter the version comparisons: degraded trials, not anchors, not mac_td."""
    return r["kind"] in ("single", "combo") and not r["exclude"]


def success_rows(rows, label_of, group_name):
    out = []
    groups = defaultdict(list)
    for r in rows:
        for g in label_of(r):
            groups[g].append(r)
    for g, sel in sorted(groups.items(), key=lambda x: [str(v) for v in x[0]]):
        n = len(sel)
        k = sum(r["success"] for r in sel)
        ko = sum(r["obj_success"] for r in sel)
        p, lo, hi = wilson(k, n)
        po, loo, hio = wilson(ko, n)
        out.append({**dict(zip(group_name, g)), "trials": n, "successes": k, "rate": p, "ci_low": lo,
                    "ci_high": hi, "obj_successes": ko, "obj_rate": po, "obj_ci_low": loo, "obj_ci_high": hio})
    return out


def robot_part(a, out, figs):
    path = Path(a.robot) / "trials_final.csv"
    if not path.exists():
        print(f"robot: no {path} - skipped")
        return None
    print("robot:")
    rows, recs = load_robot(path, Path(a.results), Path(a.robot) / "follow_log.jsonl")
    refs, grey_ref, grey_z = score_robot(rows)
    print(f"  stack2 reference (median end of successful stack2 trials): ({grey_ref[0]:.3f}, {grey_ref[1]:.3f}) m,"
          f" top z {grey_z:.3f} m")

    # every scored trial
    flat = []
    for r in rows:
        p = r.get("plan", {})
        flat.append({**{k: r[k] for k in ("time", "task", "version", "kind", "arm", "base", "prop", "label_spot",
                                       "match_spot", "match_cm", "code", "success", "obj_success", "obj_cm",
                                       "perc_cm", "exec_cm", "aim3d_cm", "replay_err_cm", "offspot", "flag",
                                       "exclude", "source", "mode")},
                    **{"start_x": r["start"][0], "start_y": r["start"][1], "goal_x": r["goal"][0],
                       "goal_y": r["goal"][1], "goal_z": r["goal_z"], "end_x": r["end"][0], "end_y": r["end"][1],
                       "end_z": r["end_z"], "grasp_yaw_deg": p.get("grasp_yaw_deg", np.nan), "k": p.get("k", np.nan),
                       "yaw_only": p.get("yaw_only", ""), "bend_cm": 100 * fnum(p.get("bend_m")),
                       "floored": p.get("floored", ""), "end_raised_mm": p.get("end_raised_mm", ""),
                       "release_off_mm": p.get("release_off_mm", ""), "attempts": p.get("attempts", ""),
                       "smooth_pos_s": p.get("smooth_pos_s", ""), "smooth_rot_s": p.get("smooth_rot_s", "")}})
    write(out / "robot_trials_scored.csv", flat)
    sig = Counter((p.get("smooth_pos_s"), p.get("smooth_rot_s")) for r in rows if (p := r.get("plan")))
    if sig:
        print("  smoothing in the logged plans (position, rotation sigma, s): "
              + ", ".join(f"{k}: {n}" for k, n in sig.most_common()))

    main = [r for r in rows if is_main(r)]
    l0 = [r for r in rows if r["kind"] == "L0"]
    # success, hand-scored and objective, with Wilson intervals
    st = success_rows(l0 + main, lambda r: [(r["arm"], r["version"], r["prop"], r["task"]),
                                           (r["arm"], r["version"], r["prop"], "all")],
                      ("arm", "version", "property", "task"))
    st += success_rows(l0 + main, lambda r: [(r["arm"], "all " + r["kind"], "", r["task"]),
                                            (r["arm"], "all " + r["kind"], "", "all")],
                       ("arm", "version", "property", "task"))
    st += success_rows([r for r in rows if r["exclude"]], lambda r: [(r["arm"], r["version"], r["prop"], r["task"]),
                                                                    (r["arm"], r["version"], r["prop"], "all")],
                       ("arm", "version", "property", "task"))
    for s in st:
        if s["version"] in EXCLUDE_REAL:
            s["note"] = "excluded from comparisons (rendering artefact)"
    write(out / "robot_success.csv", st)
    tot = next((s for s in st if s["arm"] == "L0" and s["task"] == "all" and s["version"] == "L0"), None)
    if tot:
        print(f"  L0: {tot['successes']}/{tot['trials']} ({100 * tot['rate']:.1f}%, Wilson "
              f"{100 * tot['ci_low']:.0f}-{100 * tot['ci_high']:.0f}%)")
    for arm in ("est", "real"):
        s = next((x for x in st if x["arm"] == arm and x["version"] == "all single" and x["task"] == "all"), None)
        if s:
            print(f"  {arm:4s} arm, single properties: {s['successes']}/{s['trials']} hand-scored, "
                  f"{s['obj_successes']}/{s['trials']} objective")

    # distance curves (pick_place, slide_path): share within d of L0's end
    curves = []
    for task in ("pick_place", "slide_path"):
        groups = defaultdict(list)
        for r in l0 + main:
            if r["task"] == task:
                groups[(r["arm"], r["version"])].append(r["obj_cm"])
                groups[(r["arm"], "all " + r["kind"])].append(r["obj_cm"])
        for (arm, ver), e in sorted(groups.items()):
            e = np.array([x for x in e if not np.isnan(x)])          # inf (never moved) stays in
            if not len(e):
                continue
            share = [(e <= d).mean() for d in CURVE_D]
            fin = e[np.isfinite(e)]
            curves.append({"task": task, "arm": arm, "version": ver, "trials": len(e),
                           "median_cm": float(np.median(e)), "share_within_3cm": float((e <= THRESH_CM).mean()),
                           "mean_cm_moved": float(fin.mean()) if len(fin) else np.nan,
                           **{f"d{d:g}": s for d, s in zip(CURVE_D, share)}})
    write(out / "robot_curves.csv", curves)

    # perception against execution
    split = []
    groups = defaultdict(list)
    for r in l0 + main:
        groups[(r["task"], r["arm"], r["version"])].append(r)
    for (task, arm, ver), sel in sorted(groups.items()):
        pc = [r["perc_cm"] for r in sel]
        ex = [r["exec_cm"] for r in sel]
        split.append({"task": task, "arm": arm, "version": ver, "trials": len(sel),
                      "perception_median_cm": np.nanmedian(pc) if np.isfinite(pc).any() else np.nan,
                      "execution_median_cm": np.nanmedian(ex) if np.isfinite(ex).any() else np.nan,
                      "objective_median_cm": np.nanmedian([r["obj_cm"] for r in sel if np.isfinite(r["obj_cm"])])
                      if any(np.isfinite(r["obj_cm"]) for r in sel) else np.nan,
                      "bowl_aim3d_median_cm": np.nanmedian([r["aim3d_cm"] for r in sel])
                      if task == "bowl_drop" and np.isfinite([r["aim3d_cm"] for r in sel]).any() else np.nan,
                      "successes": sum(r["success"] for r in sel)})
    write(out / "robot_split.csv", split)

    # failure routes
    routes = []
    groups = defaultdict(Counter)
    for r in l0 + main + [x for x in rows if x["exclude"]]:
        groups[(r["arm"], r["version"], r["task"])][r["code"]] += 1
        groups[(r["arm"], r["version"], "all")][r["code"]] += 1
        groups[(r["arm"], "all " + r["kind"], "all")][r["code"]] += 1
    for (arm, ver, task), c in sorted(groups.items()):
        routes.append({"arm": arm, "version": ver, "task": task, "trials": sum(c.values()),
                       **{k: c.get(k, 0) for k in CODES}, "other": sum(v for k, v in c.items() if k not in CODES)})
    write(out / "robot_routes.csv", routes)

    # McNemar: estimated against real depth, same version x task x spot (mac left out)
    est = {(r["base"], r["task"], r["label_spot"]): r for r in main if r["arm"] == "est"}
    real = {(r["base"], r["task"], r["label_spot"]): r for r in main if r["arm"] == "real"}
    pairs = [(k, est[k], real[k]) for k in sorted(set(est) & set(real), key=str)]
    mc = []
    for name, sel in ([("all", pairs)] + [(f"task {t}", [p for p in pairs if p[0][1] == t]) for t in TASKS]
                      + [(f"version {v}", [p for p in pairs if p[0][0] == v])
                         for v in sorted({p[0][0] for p in pairs}, key=lambda v: list(VERSIONS).index(v)
                                         if v in VERSIONS else 99)]):
        for score in ("success", "obj_success"):
            b = sum(1 for _, e, t in sel if e[score] and not t[score])
            c = sum(1 for _, e, t in sel if t[score] and not e[score])
            mc.append({"group": name, "score": "hand" if score == "success" else "objective", "pairs": len(sel),
                       "both_ok": sum(1 for _, e, t in sel if e[score] and t[score]),
                       "est_ok_real_fail": b, "est_fail_real_ok": c,
                       "both_fail": sum(1 for _, e, t in sel if not e[score] and not t[score]),
                       "est_rate": np.mean([e[score] for _, e, _ in sel]) if sel else np.nan,
                       "real_rate": np.mean([t[score] for _, _, t in sel]) if sel else np.nan,
                       "mcnemar_p": mcnemar_exact(b, c)})
    write(out / "robot_mcnemar.csv", mc)
    m0 = next((m for m in mc if m["group"] == "all" and m["score"] == "hand"), None)
    if m0:
        print(f"  McNemar, {m0['pairs']} pairs: est ok/real fail {m0['est_ok_real_fail']}, "
              f"est fail/real ok {m0['est_fail_real_ok']}, p = {m0['mcnemar_p']:.2g}")

    # drift: the L0 anchors against November's L0 at the same spot
    drift = []
    for r in rows:
        if r["kind"] != "anchor":
            continue
        ref = refs.get((r["task"], r["match_spot"]), {})
        l0_same = [x["obj_cm"] for x in l0 if x["task"] == r["task"] and x["match_spot"] == r["match_spot"]
                   and np.isfinite(x["obj_cm"])]
        drift.append({"time": r["time"], "task": r["task"], "label_spot": r["label_spot"],
                      "match_spot": r["match_spot"], "match_cm": r["match_cm"], "code": r["code"],
                      "success": r["success"], "objective_cm": r["obj_cm"], "perception_cm": r["perc_cm"],
                      "aim3d_cm": r["aim3d_cm"], "L0_trials_at_spot": ref.get("n", 0),
                      "L0_successes_at_spot": ref.get("ok", 0),
                      "L0_own_spread_cm": max(l0_same) if l0_same else np.nan})
    write(out / "robot_drift.csv", drift)

    # slide_path spot 5, every arm
    s5 = []
    for arm, kind in (("L0", "L0"), ("L0", "anchor"), ("est", "single"), ("real", "single"), ("real", "combo")):
        sel = [r for r in rows if r["task"] == "slide_path" and r["match_spot"] == 5 and r["arm"] == arm
               and r["kind"] == kind and not r["exclude"]]
        if sel:
            k = sum(r["success"] for r in sel)
            p, lo, hi = wilson(k, len(sel))
            s5.append({"arm": arm, "kind": kind, "trials": len(sel), "successes": k, "rate": p, "ci_low": lo,
                       "ci_high": hi, "codes": " ".join(f"{c}:{n}" for c, n in Counter(r["code"] for r in sel).most_common())})
    write(out / "robot_slide_s5.csv", s5)

    # what replay changed, per version
    rc = []
    groups = defaultdict(list)
    for r in l0 + main:
        if r.get("plan"):
            groups[(r["arm"], r["version"], r["task"])].append(r)
            groups[(r["arm"], r["version"], "all")].append(r)
    for (arm, ver, task), sel in sorted(groups.items()):
        P = [r["plan"] for r in sel]
        rc.append({"arm": arm, "version": ver, "task": task, "plans": len(P),
                   "k_median": np.nanmedian([fnum(p.get("k")) for p in P]),
                   "yaw_only": sum(bool(p.get("yaw_only")) for p in P),
                   "bend_cm_median": 100 * np.nanmedian([fnum(p.get("bend_m")) for p in P]),
                   "floored": sum(fnum(p.get("floored")) > 0 for p in P),
                   "end_raised": sum(fnum(p.get("end_raised_mm")) > 0 for p in P),
                   "release_off_mm_median": np.nanmedian([fnum(p.get("release_off_mm")) for p in P])
                   if np.isfinite([fnum(p.get("release_off_mm")) for p in P]).any() else np.nan,
                   "attempts_mean": np.mean([fnum(p.get("attempts")) for p in P])})
    write(out / "robot_replay_changes.csv", rc)

    # sensitivity: the pooled results again without flagged rows, without slide_path spot 5
    sens = []
    variants = {"all": lambda r: True, "without off-spot starts": lambda r: not r["offspot"],
                "without slide_path spot 5": lambda r: not (r["task"] == "slide_path" and r["match_spot"] == 5),
                "without either": lambda r: not r["offspot"] and not (r["task"] == "slide_path" and r["match_spot"] == 5)}
    for vname, keep in variants.items():
        for s in success_rows([r for r in l0 + main if keep(r)],
                              lambda r: [(r["arm"], r["kind"], r["task"]), (r["arm"], r["kind"], "all")],
                              ("arm", "kind", "task")):
            sens.append({"variant": vname, **s})
    write(out / "robot_sensitivity.csv", sens)

    l0f = [f for f in flat if f["kind"] == "L0" and not f["success"]]
    for f in l0f:
        print(f"  L0 failure: {f['time']} {f['task']} spot {f['label_spot']} code {f['code']}")
    write(out / "robot_l0_failures.csv", [{**f, "note": next((r["note"] for r in rows if r["time"] == f["time"]), "")}
                                         for f in l0f])
    # where the hand score and the 3 cm objective score disagree
    dis = [f for f in flat if f["task"] in ("pick_place", "slide_path") and f["source"] == "robot"
           and f["success"] != f["obj_success"]]
    write(out / "robot_disagree.csv", dis)
    print(f"  hand and objective scores disagree on {len(dis)} pick_place/slide_path trials")
    return {"rows": rows, "refs": refs, "grey_ref": grey_ref, "follow": recs}


# ===================================================================================== calib ===
def find_key(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def quat_R(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_calibration(path):
    """base_link -> camera_link as published: (R, t), plus the manual offset on record."""
    import yaml
    if not path.exists():
        return None
    d = yaml.safe_load(path.read_text())
    tf = find_key(d, "transformation")
    if tf is None:
        return None
    return {"R": quat_R(tf["qx"], tf["qy"], tf["qz"], tf["qw"]), "t": np.array([tf["x"], tf["y"], tf["z"]], float),
            "manual_offset_mm": find_key(d, "manual_offset_mm"), "path": str(path)}


def handeye_fits(rows):
    arm = np.array([[fnum(r["arm_x"]), fnum(r["arm_y"])] for r in rows])
    xt = np.array([[fnum(r["xtion_x"]), fnum(r["xtion_y"])] for r in rows])
    ok = np.isfinite(arm).all(1) & np.isfinite(xt).all(1)
    arm, xt = arm[ok], xt[ok]
    rows = [r for r, k in zip(rows, ok) if k]
    d = 100 * (xt - arm)
    dist = np.hypot(d[:, 0], d[:, 1])
    rad = np.hypot(arm[:, 0], arm[:, 1])
    s, R2, t2 = umeyama(arm, xt)
    res_sim = 100 * np.linalg.norm(s * arm @ R2.T + t2 - xt, axis=1)
    A = np.c_[arm, np.ones(len(arm))]
    coef, *_ = np.linalg.lstsq(A, xt, rcond=None)
    M, ta = coef[:2].T, coef[2]
    res_aff = 100 * np.linalg.norm(arm @ M.T + ta - xt, axis=1)
    sx = np.polyfit(arm[:, 0], xt[:, 0], 1)[0]
    sy = np.polyfit(arm[:, 1], xt[:, 1], 1)[0]
    kr, _ = np.polyfit(rad, dist, 1)
    tilt = np.array([fnum(r.get("tilt_deg")) for r in rows])
    fit = {"spots": len(arm), "mean_dx_cm": d[:, 0].mean(), "mean_dy_cm": d[:, 1].mean(),
           "median_cm": float(np.median(dist)), "rms_cm": rms(dist), "max_cm": float(dist.max()),
           "similarity_scale": s, "similarity_rot_deg": math.degrees(math.atan2(R2[1, 0], R2[0, 0])),
           "similarity_shift_x_cm": 100 * t2[0], "similarity_shift_y_cm": 100 * t2[1],
           "similarity_residual_rms_cm": rms(res_sim),
           "affine_m11": M[0, 0], "affine_m12": M[0, 1], "affine_m21": M[1, 0], "affine_m22": M[1, 1],
           "affine_t_x_cm": 100 * ta[0], "affine_t_y_cm": 100 * ta[1], "affine_residual_rms_cm": rms(res_aff),
           "slope_x": sx, "slope_y": sy, "implied_stretch_x": 1 / sx, "implied_stretch_y": 1 / sy,
           "replay_stretch_x": 1.06, "replay_stretch_y": 1.05,
           "error_growth_cm_per_m": kr, "radius_min_m": rad.min(), "radius_max_m": rad.max(),
           "tilt_min_deg": np.nanmin(tilt) if np.isfinite(tilt).any() else np.nan,
           "tilt_max_deg": np.nanmax(tilt) if np.isfinite(tilt).any() else np.nan}
    spots = [{"label": r.get("label", ""), "arm_x": a_[0], "arm_y": a_[1], "xtion_x": x_[0], "xtion_y": x_[1],
              "dx_cm": dd[0], "dy_cm": dd[1], "dist_cm": di, "radius_m": ra, "tilt_deg": ti,
              "residual_similarity_cm": rs, "residual_affine_cm": rf}
             for r, a_, x_, dd, di, ra, ti, rs, rf in zip(rows, arm, xt, d, dist, rad, tilt, res_sim, res_aff)]
    return fit, spots, {"M": M, "t": ta, "s": s, "R": R2, "ts": t2}


def floor_model(rows, M, t):
    """Calibration error each robot trial should show, from the hand-eye map Xtion = M arm + t.
    Grasp tasks: measured end - goal = M (e_start . u) u + (M - I)(goal - start), with u the axis
    the fingers close on (gripper x or y at the grasp yaw; both tried). slide_path: the pusher goes
    to the goal's coordinates, so measured end - goal = (M - I) goal + t."""
    Minv, I = np.linalg.inv(M), np.eye(2)
    out = []
    for r in rows:
        if r["source"] != "robot" or r["task"] == "bowl_drop" or r["exclude"]:
            continue
        s, g, e = r["start"], r["goal"], r["end"]
        if not (np.isfinite(s).all() and np.isfinite(g).all() and np.isfinite(e).all()):
            continue
        obs = 100 * (e - g)
        row = {"time": r["time"], "task": r["task"], "version": r["version"], "kind": r["kind"],
               "match_spot": r["match_spot"], "obs_x_cm": obs[0], "obs_y_cm": obs[1]}
        if r["task"] == "slide_path":
            preds = {"scale_only": (M - I) @ g + t}
        else:
            e_s = s - Minv @ (s - t)                      # camera error at the start
            base = (M - I) @ (g - s)
            preds = {"scale_only": base}
            psi = math.radians(fnum(r["plan"].get("grasp_yaw_deg")))
            if np.isfinite(psi):
                for ax, u in (("x", np.array([math.cos(psi), math.sin(psi)])),
                              ("y", np.array([math.sin(psi), -math.cos(psi)]))):
                    preds[f"close_{ax}"] = M @ ((e_s @ u) * u) + base
        for k, p in preds.items():
            row[f"pred_{k}_x_cm"], row[f"pred_{k}_y_cm"] = 100 * p
            row[f"res_{k}_cm"] = float(np.linalg.norm(obs - 100 * p))
        row["obs_cm"] = float(np.linalg.norm(obs))
        out.append(row)
    summ = []
    for task in ("pick_place", "stack2", "slide_path"):
        for who in ("L0", "all"):
            sel = [x for x in out if x["task"] == task and (who == "all" or x["kind"] == "L0")]
            if not sel:
                continue
            for k in ("scale_only", "close_x", "close_y"):
                ss = [x for x in sel if f"res_{k}_cm" in x]
                if not ss:
                    continue
                obs = np.array([[x["obs_x_cm"], x["obs_y_cm"]] for x in ss])
                pr = np.array([[x[f"pred_{k}_x_cm"], x[f"pred_{k}_y_cm"]] for x in ss])
                ss_obs, ss_res = (obs ** 2).sum(), ((obs - pr) ** 2).sum()
                summ.append({"task": task, "trials": who, "model": k, "n": len(ss),
                             "obs_rms_cm": rms(np.linalg.norm(obs, axis=1)),
                             "obs_mean_x_cm": obs[:, 0].mean(), "obs_mean_y_cm": obs[:, 1].mean(),
                             "pred_mean_x_cm": pr[:, 0].mean(), "pred_mean_y_cm": pr[:, 1].mean(),
                             "residual_rms_cm": rms(np.linalg.norm(obs - pr, axis=1)),
                             "share_explained": 1 - ss_res / ss_obs if ss_obs > 0 else np.nan})
    return out, summ


def scale_fits(P, Q, label):
    """Q (base) from P (camera_link): rigid; similarity; and a camera-frame model with a uniform scale
    (what a depth-scale error does: every coordinate grows with depth) times an extra sideways scale
    on camera_link y and z (what a focal-length error does). camera_link x points along the view."""
    def resid(sd, sl):
        S = np.diag([sd, sd * sl, sd * sl])
        R, t = kabsch(P @ S.T, Q)
        return rms(np.linalg.norm(P @ S.T @ R.T + t - Q, axis=1)), R, t
    out = []
    r0, _, _ = resid(1.0, 1.0)
    out.append({"points": label, "model": "rigid", "n": len(P), "uniform_scale": 1.0, "sideways_scale": 1.0,
                "residual_rms_cm": 100 * r0})
    s, R, t = umeyama(P, Q)
    out.append({"points": label, "model": "similarity", "n": len(P), "uniform_scale": s, "sideways_scale": 1.0,
                "residual_rms_cm": 100 * rms(np.linalg.norm(s * P @ R.T + t - Q, axis=1))})
    def free_fit(P_, Q_):
        def r_(sd, sl):
            S = np.diag([sd, sd * sl, sd * sl])
            R_, t_ = kabsch(P_ @ S.T, Q_)
            return rms(np.linalg.norm(P_ @ S.T @ R_.T + t_ - Q_, axis=1))
        best = (np.inf, 1, 1)
        for step, span in ((0.005, 0.15), (0.0005, 0.01)):
            c_sd, c_sl = (1.0, 1.0) if step == 0.005 else (best[1], best[2])
            for sd in np.arange(c_sd - span, c_sd + span + 1e-9, step):
                for sl in np.arange(c_sl - span, c_sl + span + 1e-9, step):
                    v = r_(sd, sl)
                    if v < best[0]:
                        best = (v, sd, sl)
        return best
    best = free_fit(P, Q)
    loo = [free_fit(np.delete(P, i, 0), np.delete(Q, i, 0)) for i in range(len(P))] if len(P) > 5 else []
    out.append({"points": label, "model": "uniform + sideways (free)", "n": len(P), "uniform_scale": best[1],
                "sideways_scale": best[2], "residual_rms_cm": 100 * best[0],
                "leave_one_out_uniform": f"{min(x[1] for x in loo):.3f}-{max(x[1] for x in loo):.3f}" if loo else "",
                "leave_one_out_sideways": f"{min(x[2] for x in loo):.3f}-{max(x[2] for x in loo):.3f}" if loo else ""})
    for name, sd, sl in (("sideways only = 557/525 (focal length)", 1.0, FX_CALIBRATED / FX_DEFAULT),
                         ("uniform only, free (depth scale)", None, 1.0)):
        if sd is None:
            sd = min(np.arange(0.85, 1.15, 0.0005), key=lambda v: resid(v, 1.0)[0])
        out.append({"points": label, "model": name, "n": len(P), "uniform_scale": sd, "sideways_scale": sl,
                    "residual_rms_cm": 100 * resid(sd, sl)[0]})
    return out


def calib_part(a, out, figs, robot):
    print("calib:")
    he_path = Path(a.handeye) if a.handeye else Path(a.robot) / "handeye.csv"
    cal = load_calibration(Path(a.calib))
    res = {}
    if he_path.exists():
        rows = list(csv.DictReader(open(he_path)))
        fit, spots, maps = handeye_fits(rows)
        res.update(fit=fit, spots=spots, maps=maps)
        write(out / "calib_handeye_fits.csv", [fit])
        write(out / "calib_handeye_spots.csv", spots)
        print(f"  hand-eye, {fit['spots']} spots: RMS {fit['rms_cm']:.2f} cm; similarity scale "
              f"{fit['similarity_scale']:.3f}, {fit['similarity_rot_deg']:+.2f} deg, residual "
              f"{fit['similarity_residual_rms_cm']:.2f} cm; implied stretch {fit['implied_stretch_x']:.3f} / "
              f"{fit['implied_stretch_y']:.3f}")
        if robot:
            per, summ = floor_model(robot["rows"], maps["M"], maps["t"])
            write(out / "calib_floor_trials.csv", per)
            write(out / "calib_floor_summary.csv", summ)
            for s in summ:
                if s["trials"] == "L0":
                    print(f"  L0 {s['task']:10s} {s['model']:10s}: observed end-goal RMS {s['obs_rms_cm']:.2f} cm,"
                          f" left after the model {s['residual_rms_cm']:.2f} cm (n={s['n']})")
        if cal is not None:
            Rc, tc = cal["R"], cal["t"]
            xt3 = np.array([[fnum(r["xtion_x"]), fnum(r["xtion_y"]), fnum(r["xtion_z"])] for r in rows])
            arm3 = np.array([[fnum(r["arm_x"]), fnum(r["arm_y"]), fnum(r["arm_z"])] for r in rows])
            ok = np.isfinite(xt3).all(1) & np.isfinite(arm3).all(1)
            P = (xt3[ok] - tc) @ Rc                       # camera_link coordinates of each reading
            res["scale_handeye"] = scale_fits(P, arm3[ok], "hand-eye (Xtion reading vs arm)")
        else:
            print(f"  no calibration file at {a.calib}: the camera-frame scale test on the hand-eye points is skipped")
    else:
        print(f"  no {he_path}: hand-eye fits and the per-trial calibration model are skipped")
    touch = Path(a.touch) if a.touch else None
    if touch is None:
        cands = sorted(Path(a.calib).parent.glob("touch_points_*.yaml"))
        touch = cands[-1] if cands else None
    if touch is not None and touch.exists():
        import yaml
        d = yaml.safe_load(touch.read_text())
        P, Q = np.array(d["points_camera"], float), np.array(d["points_base"], float)
        res["scale_touch"] = scale_fits(P, Q, f"touch points ({touch.name})")
    else:
        print("  no touch_points_*.yaml: the touch-point refit is skipped")
    sc = res.get("scale_touch", []) + res.get("scale_handeye", [])
    if sc:
        write(out / "calib_scale_source.csv", sc)
        for s in sc:
            print(f"  {s['points'][:34]:34s} {s['model']:40s} uniform {s['uniform_scale']:.4f} sideways "
                  f"{s['sideways_scale']:.4f}  residual {s['residual_rms_cm']:.2f} cm")
    return res


# =================================================================================== offline ===
TARGET_KEYS = ("target_top_base_m", "target_base_m", "target_centroid_base_m")


def off_class(name):
    """Offline version folder name -> L0 / est / real (_td) / swap (_ct), base name, combination."""
    if name in ("xtion", "L0"):
        return {"arm": "L0", "base": "L0", "combo": False}
    for suf, arm in (("_td", "real"), ("_ct", "swap")):
        if name.endswith(suf):
            b = name[: -len(suf)]
            return {"arm": arm, "base": b, "combo": "+" in b}
    return {"arm": "est", "base": name, "combo": "+" in name}


def load_traj(pdir):
    import yaml
    f = pdir / "trajectory.npz"
    if not f.exists():
        return None
    z = np.load(f)
    T = np.asarray(z["T_base"], float)
    times = np.asarray(z["times"], float) if "times" in z.files else np.arange(len(T)) / 30.0
    summ = yaml.safe_load((pdir / "trajectory.yaml").read_text()) if (pdir / "trajectory.yaml").exists() else {}
    summ = summ or {}
    tgt = next((np.array(summ[k], float) for k in TARGET_KEYS if summ.get(k) is not None), None)
    emt = summ.get("end_minus_target_m")
    emt = np.array(emt, float) if emt is not None else (T[-1, :3, 3] - tgt if tgt is not None else None)
    R0 = T[0, :3, :3]
    return {"t": times - times[0], "P": T[:, :3, 3].copy(), "R": np.einsum("ji,njk->nik", R0, T[:, :3, :3]),
            "T": T, "summ": summ, "target": tgt, "emt": emt}


def rot_angle(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def motion_window(P):
    mv = np.nonzero(np.linalg.norm(P - P[0], axis=1) > MOVE_START_M)[0]
    st = np.nonzero(np.linalg.norm(P - P[-1], axis=1) > SETTLE_M)[0]
    a_ = int(mv[0]) if len(mv) else 0
    b_ = int(st[-1]) if len(st) else len(P) - 1
    return (a_, b_) if b_ > a_ else (0, len(P) - 1)


def measures(v, l0, task):
    """Every trajectory measure of version v against L0 on the same recording, starts aligned."""
    pv, p0 = v["P"] - v["P"][0], l0["P"] - l0["P"][0]
    a_, b_ = motion_window(l0["P"])
    tw = l0["t"][a_:b_ + 1]
    inside = tw <= v["t"][-1] + 1e-6
    tw_in = tw[inside]
    m = {"coverage": float(inside.mean())}
    if len(tw_in):
        pi = np.stack([np.interp(tw_in, v["t"], pv[:, k]) for k in range(3)], 1)
        m["path_cm"] = 100 * float(np.linalg.norm(pi - p0[a_:b_ + 1][inside], axis=1).mean())
        iv = np.clip(np.searchsorted(v["t"], tw_in), 0, len(v["t"]) - 1)
        m["rot_rms_deg"] = rms([rot_angle(v["R"][i], l0["R"][j]) for i, j in zip(iv, range(a_, a_ + len(tw_in)))])
    else:
        m["path_cm"] = m["rot_rms_deg"] = np.nan
    m["end_start_aligned_cm"] = 100 * float(np.linalg.norm(pv[-1] - p0[-1]))
    m["rot_end_deg"] = rot_angle(v["R"][-1], l0["R"][-1])
    lv = np.linalg.norm(np.diff(v["P"], axis=0), axis=1).sum()
    l0len = np.linalg.norm(np.diff(l0["P"], axis=0), axis=1).sum()
    m["path_ratio"] = float(lv / l0len) if l0len > 0 else np.nan
    pre = v["t"] < l0["t"][a_]
    post = v["t"] > l0["t"][b_]
    j = [rms(np.linalg.norm(pv[pre], axis=1)) if pre.sum() > 2 else np.nan,
         rms(np.linalg.norm(v["P"][post] - v["P"][-1], axis=1)) if post.sum() > 2 else np.nan]
    m["jitter_cm"] = 100 * float(np.nanmean(j)) if np.isfinite(j).any() else np.nan
    if task in TARGET_TASKS:
        if v["target"] is not None and l0["target"] is not None:
            m["target_cm"] = 100 * float(np.linalg.norm(v["target"] - l0["target"]))
        else:
            m["target_cm"] = np.nan
        m["end_cm"] = (100 * float(np.linalg.norm(v["emt"] - l0["emt"]))
                       if v["emt"] is not None and l0["emt"] is not None else np.nan)
    else:
        m["target_cm"] = np.nan
        m["end_cm"] = m["end_start_aligned_cm"]
    s = v["summ"]
    for k in ("fit_rms_mm_median", "fit_rms_mm_p95", "frames_rejected_interpolated", "points_used_median",
              "release_frame"):
        m[k] = fnum(s.get(k))
    return m


def discover(runs):
    """{(task, run): {version: folder}} from runs/<task>/<run>/perception/<version>/."""
    found = {}
    for task in TASKS:
        for run in sorted((runs / task).glob("run*")):
            pd = run / "perception"
            if pd.is_dir():
                found[(task, run.name)] = {d.name: d for d in sorted(pd.iterdir()) if d.is_dir()}
    return found


def fail_stage(pdir):
    """Where perception stopped, from perception/<version>/FAILED.txt (as score_offline.py reads it)."""
    f = pdir / "FAILED.txt"
    if not f.exists():
        return "not run"
    msg = f.read_text().lower()
    if msg.startswith("perceive"):
        if "found no" in msg or "dino" in msg:
            return "detection"
        if "sam" in msg or "mask" in msg:
            return "segmentation"
        return "tracking"
    if "depth" in msg:
        return "depth"
    return "pose fit"


def measure_set(found, names, failures):
    E = {}
    for (task, run), vers in found.items():
        if "xtion" not in vers:
            continue
        l0 = load_traj(vers["xtion"])
        if l0 is None:
            continue
        for name in names:
            if name not in vers:
                continue
            v = load_traj(vers[name])
            if v is None:
                failures.append({"task": task, "run": run, "version": name, "stage": fail_stage(vers[name]),
                                 "detail": (vers[name] / "FAILED.txt").read_text().strip()[:200]
                                 if (vers[name] / "FAILED.txt").exists() else ""})
                continue
            m = measures(v, l0, task)
            if task in TARGET_TASKS and v["target"] is None:
                failures.append({"task": task, "run": run, "version": name, "stage": "target detection",
                                 "detail": str(v["summ"].get("target_rejected", "no target mask"))})
            E[(task, run, name)] = m
    return E


def specs_for(names):
    """(version, baseline, arm, family) - family 'primary-est' / 'primary-real' get Wilcoxon + Holm."""
    names = set(names)
    out = []
    def add(v, b, arm, fam):
        if v in names and (b in names or b == "xtion"):
            out.append((v, b, arm, fam))
    add("l1", "xtion", "est", "descriptive")
    add("l1", "l1_td", "est", "primary-est")
    add("l1_td", "xtion", "real", "noise floor")
    for f in FILMED:
        add(f, "xtion", "est", "descriptive")
        add(f, "l1", "est", "primary-est")
        add(f + "_td", "l1_td", "real", "excluded" if f + "_td" in EXCLUDE_REAL else "primary-real")
    for p, vs in EDITS.items():
        for v in vs:
            add(v, "l1", "est", "primary-est")
            add(v + "_td", "l1_td", "real", "primary-real")
    for n in sorted(names):
        c = off_class(n)
        if c["combo"] and c["arm"] == "est":
            add(n, "l1", "est", "combination-est")
        if c["combo"] and c["arm"] == "real":
            add(n, "l1_td", "real", "combination-real")
    return out


def paired(E, v, b, measure, tasks=TASKS):
    recs = sorted({(t, r) for (t, r, n) in E if n == v and t in tasks})
    d = []
    for t, r in recs:
        ev = E[(t, r, v)].get(measure, np.nan)
        eb = 0.0 if b == "xtion" else E.get((t, r, b), {}).get(measure, np.nan)
        d.append(ev - eb)
    return np.array(d, float)


def effects_table(E, specs, rng, B):
    rows = []
    for v, b, arm, fam in specs:
        for measure in PRIMARY + SECONDARY:
            for tsel, tname in [(TASKS, "all")] + [((t,), t) for t in TASKS]:
                d = paired(E, v, b, measure, tsel)
                d = d[np.isfinite(d)]
                if not len(d):
                    continue
                med, lo, hi = boot_ci(d, rng, B)
                test = fam.startswith("primary") and measure in PRIMARY and tname == "all"
                rows.append({"version": v, "baseline": b, "arm": arm, "family": fam, "measure": measure,
                             "task": tname, "n": len(d), "median_diff": med, "ci_low": lo, "ci_high": hi,
                             "mean_diff": float(d.mean()), "worse_in": int((d > 0).sum()),
                             "wilcoxon_p": wilcoxon_p(d) if test else np.nan, "holm_p": np.nan})
    for fam in ("primary-est", "primary-real"):
        for measure in PRIMARY:
            idx = [i for i, r in enumerate(rows) if r["family"] == fam and r["measure"] == measure and r["task"] == "all"]
            adj = holm([rows[i]["wilcoxon_p"] for i in idx])
            for i, p in zip(idx, adj):
                rows[i]["holm_p"] = p
    return rows


def dose_table(E, rng, B):
    rows = []
    for prop, vs in EDITS.items():
        for arm, suf, base in (("est", "", "l1"), ("real", "_td", "l1_td")):
            for measure in PRIMARY + ("path_ratio", "rot_end_deg"):
                xs, ys, recs = [], [], []
                for v in vs:
                    d = paired(E, v + suf, base, measure)
                    rr = sorted({(t, r) for (t, r, n) in E if n == v + suf})
                    for (t, r), dv in zip(rr, d):
                        if np.isfinite(dv):
                            xs.append(LEVEL_X[v]); ys.append(dv); recs.append((t, r))
                if len(set(xs)) < 2:
                    continue
                xs, ys = np.array(xs, float), np.array(ys, float)
                slope, icpt = theil_sen(xs, ys)
                phys = {LEVEL_X[v]: PHYS_X[v] for v in vs}
                pslope = theil_sen(np.array([phys[int(x)] for x in xs], float), ys)[0]
                uniq = sorted(set(recs))
                rid = np.array([uniq.index(rc) for rc in recs])
                groups = [np.nonzero(rid == k)[0] for k in range(len(uniq))]
                bs = []
                for _ in range(min(B, 2000)):
                    sel = np.concatenate([groups[k] for k in rng.integers(0, len(uniq), len(uniq))])
                    if len(set(xs[sel])) > 1:
                        bs.append(theil_sen(xs[sel], ys[sel])[0])
                rows.append({"property": prop, "arm": arm, "measure": measure, "points": len(xs),
                             "slope_per_level": slope, "ci_low": np.percentile(bs, 2.5) if bs else np.nan,
                             "ci_high": np.percentile(bs, 97.5) if bs else np.nan, "intercept": icpt,
                             "slope_physical": pslope, "physical_unit": PHYS_UNIT[prop],
                             **{f"median_{v}": float(np.nanmedian(paired(E, v + suf, base, measure)))
                                if np.isfinite(paired(E, v + suf, base, measure)).any() else np.nan for v in vs}})
    return rows


def decomposition(E, rng, B):
    """X - L0 = (l1 - L0) + (X_ct - l1) + (X - X_ct), per recording; means add, so they're reported too."""
    rows = []
    names = {n for (_, _, n) in E}
    for x in [v for vs in EDITS.values() for v in vs] + sorted(n for n in names if "+" in n and off_class(n)["arm"] == "est"):
        if x + "_ct" not in names:
            continue
        for measure in PRIMARY:
            parts = {"total": [], "depth_anything": [], "depth_on_degraded_image": [], "detection_tracking": [],
                     "tracking_with_real_depth": []}
            for (t, r, n) in E:
                if n != x or (t, r, x + "_ct") not in E or (t, r, "l1") not in E:
                    continue
                ex, ect, el1 = E[(t, r, x)][measure], E[(t, r, x + "_ct")][measure], E[(t, r, "l1")][measure]
                if not np.isfinite([ex, ect, el1]).all():
                    continue
                parts["total"].append(ex)
                parts["depth_anything"].append(el1)
                parts["depth_on_degraded_image"].append(ect - el1)
                parts["detection_tracking"].append(ex - ect)
                if (t, r, x + "_td") in E and (t, r, "l1_td") in E:
                    parts["tracking_with_real_depth"].append(E[(t, r, x + "_td")][measure] - E[(t, r, "l1_td")][measure])
            for k, d in parts.items():
                if not d:
                    continue
                mn, mlo, mhi = boot_ci(d, rng, B, stat=np.mean)
                md, dlo, dhi = boot_ci(d, rng, B)
                rows.append({"version": x, "measure": measure, "term": k, "n": len(d), "mean": mn, "mean_ci_low": mlo,
                             "mean_ci_high": mhi, "median": md, "median_ci_low": dlo, "median_ci_high": dhi})
    for f in FILMED:                                   # the filmed cameras' depth share
        if f in names and f + "_td" in names:
            for measure in PRIMARY:
                d = [E[(t, r, f)][measure] - E[(t, r, f + "_td")][measure] for (t, r, n) in E
                     if n == f and (t, r, f + "_td") in E]
                d = [v for v in d if np.isfinite(v)]
                if d:
                    mn, mlo, mhi = boot_ci(d, rng, B, stat=np.mean)
                    md, dlo, dhi = boot_ci(d, rng, B)
                    rows.append({"version": f, "measure": measure, "term": "estimated_depth (X - X_td)", "n": len(d),
                                 "mean": mn, "mean_ci_low": mlo, "mean_ci_high": mhi, "median": md,
                                 "median_ci_low": dlo, "median_ci_high": dhi,
                                 "note": "excluded: rendering artefact" if f + "_td" in EXCLUDE_REAL else ""})
    return rows


def predictions(E, combos):
    """Additive and root-sum-of-squares predictions for each combination, from single properties only."""
    rows = []
    for c in combos:
        cl = off_class(c)
        suf, base = ("_td", "l1_td") if cl["arm"] == "real" else ("", "l1")
        parts = [p + suf for p in cl["base"].split("+")]
        for (t, r) in sorted({(t, r) for (t, r, n) in E if n == base}):
            for measure in PRIMARY:
                eb = E[(t, r, base)][measure]
                ds = [E.get((t, r, p), {}).get(measure, np.nan) - eb for p in parts]
                if not np.isfinite([eb] + ds).all():
                    continue
                rows.append({"combination": c, "arm": cl["arm"], "task": t, "run": r, "measure": measure,
                             "baseline": eb, "pred_additive": eb + sum(ds),
                             "pred_rss": eb + math.sqrt(sum(max(0.0, x) ** 2 for x in ds)),
                             "largest_single": eb + max(ds)})
    return rows


def interactions(E, preds, rng, B):
    by = defaultdict(list)
    for p in preds:
        obs = E.get((p["task"], p["run"], p["combination"]), {}).get(p["measure"], np.nan)
        if np.isfinite(obs):
            by[(p["combination"], p["arm"], p["measure"])].append((obs, p["pred_additive"], p["pred_rss"],
                                                                    p["largest_single"]))
    rows = []
    for (c, arm, measure), v in sorted(by.items()):
        v = np.array(v)
        d_add, d_rss = v[:, 0] - v[:, 1], v[:, 0] - v[:, 2]
        m, lo, hi = boot_ci(d_add, rng, B)
        mr, lor, hir = boot_ci(d_rss, rng, B)
        verdict = "compounds (above the sum)" if lo > 0 else "overlaps (below the sum)" if hi < 0 else "adds (sum within CI)"
        rows.append({"combination": c, "arm": arm, "measure": measure, "n": len(v),
                     "observed_median": float(np.median(v[:, 0])), "additive_median": float(np.median(v[:, 1])),
                     "rss_median": float(np.median(v[:, 2])), "largest_single_median": float(np.median(v[:, 3])),
                     "obs_minus_additive": m, "ci_low": lo, "ci_high": hi, "obs_minus_rss": mr,
                     "rss_ci_low": lor, "rss_ci_high": hir, "verdict": verdict})
    return rows


def offline_part(a, out, figs, rng):
    runs = Path(a.runs)
    found = discover(runs)
    if not found:
        print(f"offline: no {runs}/<task>/<run>/perception/ folders - skipped")
        return None
    print("offline:")
    allnames = sorted({n for v in found.values() for n in v})
    combos = [n for n in allnames if off_class(n)["combo"] and off_class(n)["arm"] in ("est", "real")]
    singles = [n for n in allnames if n != "xtion" and n not in combos]
    print(f"  {len(found)} recordings; {len(singles)} single versions (incl. _td/_ct), {len(combos)} combinations")
    fails = []
    E = measure_set(found, singles, fails)
    preds = predictions(E, combos)                   # written before any combination is read
    write(out / "offline_predictions.csv", preds)
    E.update(measure_set(found, combos, fails))
    flat = [{"task": t, "run": r, "version": n, **off_class(n), **m} for (t, r, n), m in sorted(E.items())]
    write(out / "offline_measures.csv", flat)
    write(out / "offline_failures.csv", fails)
    eff = effects_table(E, specs_for({n for (_, _, n) in E} | {"xtion"}), rng, a.boot)
    write(out / "offline_effects.csv", eff)
    floor = [r for r in eff if r["family"] == "noise floor"]
    write(out / "offline_noise_floor.csv", floor)
    dose = dose_table(E, rng, a.boot)
    write(out / "offline_dose.csv", dose)
    dec = decomposition(E, rng, a.boot)
    write(out / "offline_decomposition.csv", dec)
    inter = interactions(E, preds, rng, a.boot)
    write(out / "offline_interactions.csv", inter)
    real = []                                         # the real handheld phone against synthetic shake
    for v in ("l1", "shake1", "shake2", "shake3", "phone"):
        for measure in ("jitter_cm", "path_ratio", "path_cm", "end_cm", "rot_rms_deg"):
            d = [m[measure] for (t, r, n), m in E.items() if n == v and np.isfinite(m.get(measure, np.nan))]
            if d:
                md, lo, hi = boot_ci(d, rng, a.boot)
                real.append({"version": v, "measure": measure, "n": len(d), "median": md, "ci_low": lo, "ci_high": hi})
    write(out / "offline_phone_vs_shake.csv", real)
    for r in eff:
        if r["family"].startswith("primary") and r["task"] == "all" and r["measure"] == "end_cm":
            print(f"  {r['version']:10s} vs {r['baseline']:6s} end error {r['median_diff']:+6.2f} cm "
                  f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]  worse in {r['worse_in']}/{r['n']}  Holm p {r['holm_p']:.3g}")
    return {"E": E, "found": found, "effects": eff, "dose": dose, "decomp": dec, "inter": inter}


# ================================================================================= smoothing ===
def gauss(x, sigma):
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    xp = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(xp[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def so3_log(R):
    th = math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-9:
        return np.zeros(3)
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th)) * th


def so3_exp(v):
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def smooth_traj(tr, sp, sr):
    """follow.py's smooth_segment: Gaussian smoothing with the start and end poses pinned."""
    if sp <= 0 and sr <= 0:
        return tr
    t, P, R = tr["t"], tr["P"], tr["R"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = (d / d[-1] if d[-1] > 1e-9 else np.linspace(0, 1, len(P)))[:, None]
    ps = gauss(P, sp / dt)
    ps += (1 - s) * (P[0] - ps[0]) + s * (P[-1] - ps[-1])
    rv = np.array([so3_log(Ri) for Ri in R])
    rs = gauss(rv, sr / dt)
    rs += s * (rv[-1] - rs[-1]) + (1 - s) * (rv[0] - rs[0])
    return {**tr, "P": ps, "R": np.array([so3_exp(v) for v in rs])}


def smoothing_part(a, out, figs, rng):
    found = discover(Path(a.runs))
    if not found:
        print("smoothing: no trajectories - skipped")
        return None
    print("smoothing:")
    rows = []
    for (task, run), vers in sorted(found.items()):
        if "xtion" not in vers:
            continue
        l0 = load_traj(vers["xtion"])
        if l0 is None:
            continue
        for name, pdir in vers.items():
            cl = off_class(name)
            if name == "xtion" or cl["arm"] == "swap":
                continue
            v = load_traj(pdir)
            if v is None:
                continue
            for sp, sr in SMOOTH_SIGMAS:
                m = measures(smooth_traj(v, sp, sr), smooth_traj(l0, sp, sr), task)
                rows.append({"task": task, "run": run, "version": name, "arm": cl["arm"], "sigma_pos_s": sp,
                             "sigma_rot_s": sr, **{k: m[k] for k in ("end_cm", "path_cm", "path_ratio",
                                                                      "rot_rms_deg", "rot_end_deg", "jitter_cm")}})
    write(out / "smoothing_measures.csv", rows)
    summ = []
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], r["run"], r["version"], r["arm"])][r["sigma_pos_s"]] = r
    vers = sorted({k[2] for k in by})
    for ver in vers:
        for measure in ("path_cm", "path_ratio", "rot_rms_deg", "end_cm"):
            raw = [d[0.0][measure] for k, d in by.items() if k[2] == ver and 0.0 in d]
            for sp, _ in SMOOTH_SIGMAS[1:]:
                hid = [d[0.0][measure] - d[sp][measure] for k, d in by.items() if k[2] == ver and 0.0 in d and sp in d]
                hid = [x for x in hid if np.isfinite(x)]
                if not hid:
                    continue
                m, lo, hi = boot_ci(hid, rng, a.boot)
                summ.append({"version": ver, "measure": measure, "sigma_pos_s": sp, "n": len(hid),
                             "unsmoothed_median": float(np.nanmedian(raw)), "hidden_median": m, "ci_low": lo,
                             "ci_high": hi, "hidden_share_median": float(np.nanmedian(
                                 [h / r0 for h, r0 in zip(hid, raw) if r0 and np.isfinite(r0)])) if raw else np.nan})
    write(out / "smoothing_summary.csv", summ)
    return {"rows": rows, "summary": summ}


# ====================================================================================== link ===
def link_part(a, out, figs, robot, off):
    if not robot or not off:
        print("link: needs both the robot log and the offline trajectories - skipped")
        return None
    print("link:")
    E = off["E"]
    data = []
    for r in robot["rows"]:
        if r["kind"] not in ("L0", "single", "combo") or r["exclude"]:
            continue
        name = "xtion" if r["kind"] == "L0" else r["version"]
        key = (r["task"], ROBOT_REC[r["task"]], name)
        m = E.get(key, {}) if name != "xtion" else {"end_cm": 0.0, "path_ratio": 1.0, "target_cm": 0.0}
        rad = float(np.hypot(*r["start"])) if np.isfinite(r["start"]).all() else np.nan
        data.append({"task": r["task"], "version": r["version"], "kind": r["kind"], "arm": r["arm"], "prop": r["prop"],
                     "spot": r["match_spot"], "success": r["success"], "obj_success": r["obj_success"],
                     "code": r["code"], "offline_end_cm": m.get("end_cm", np.nan),
                     "offline_target_cm": m.get("target_cm", np.nan), "offline_path_ratio": m.get("path_ratio", np.nan),
                     "start_radius_m": rad, "robot_perc_cm": r["perc_cm"]})
    write(out / "link_dataset.csv", data)

    def X_of(rows, extra=False):
        X = [[d["offline_end_cm"]] + [1.0 if d["task"] == t else 0.0 for t in TASKS[1:]]
             + ([d["offline_path_ratio"], d["start_radius_m"]] if extra else []) for d in rows]
        return np.array(X, float)

    def usable(rows, extra=False):
        return [d for d in rows if np.isfinite(X_of([d], extra)).all()]

    models, checks = [], []
    singles = [d for d in data if d["kind"] in ("L0", "single")]
    for extra in (False, True):
        tr = usable(singles, extra)
        if len(tr) < 10:
            continue
        b = logit_fit(X_of(tr, extra), [d["success"] for d in tr])
        names = ["intercept", "offline_end_cm"] + [f"task_{t}" for t in TASKS[1:]] + (
            ["path_ratio", "start_radius_m"] if extra else [])
        p = logit_pred(b, X_of(tr, extra))
        models.append({"model": "with path ratio + radius" if extra else "end error + task", "fit_on": "all singles + L0",
                       "n": len(tr), "auc_in_sample": auc([d["success"] for d in tr], p),
                       **{f"b_{k}": v for k, v in zip(names, b)}})

    def check(name, train, test):
        tr, te = usable(train), usable(test)
        if len(tr) < 10 or not te:
            return
        b = logit_fit(X_of(tr), [d["success"] for d in tr])
        p = logit_pred(b, X_of(te))
        y = np.array([d["success"] for d in te])
        checks.append({"check": name, "train_n": len(tr), "test_n": len(te), "auc": auc(y, p),
                       "brier": float(np.mean((p - y) ** 2)), "expected_successes": float(p.sum()),
                       "observed_successes": int(y.sum())})
        return b

    l0 = [d for d in data if d["kind"] == "L0"]
    est = [d for d in singles if d["arm"] == "est"]
    real = [d for d in singles if d["arm"] == "real"]
    check("fit estimated-depth arm + L0, predict real-depth arm", est + l0, real)
    check("fit real-depth arm + L0, predict estimated-depth arm", real + l0, est)
    for prop in sorted({d["prop"] for d in singles if d["prop"] != "reference"}):
        check(f"leave out {prop}", [d for d in singles if d["prop"] != prop], [d for d in singles if d["prop"] == prop])
    write(out / "link_models.csv", models)
    write(out / "link_checks.csv", checks)
    # the combination check: fitted on single properties only
    tr = usable(singles)
    combo = [d for d in data if d["kind"] == "combo"]
    cc = []
    if len(tr) >= 10 and combo:
        b = logit_fit(X_of(tr), [d["success"] for d in tr])
        groups = defaultdict(list)
        for d in combo:
            groups[(d["version"], d["task"])].append(d)
        for (v, t), sel in sorted(groups.items()):
            ok = usable(sel)
            p = logit_pred(b, X_of(ok)) if ok else np.array([])
            cc.append({"combination": v, "task": t, "trials": len(sel), "perception_failures": len(sel) - len(ok),
                       "expected_successes": float(p.sum()), "observed_successes": int(sum(d["success"] for d in sel)),
                       "offline_end_cm": ok[0]["offline_end_cm"] if ok else np.nan})
    write(out / "link_combinations.csv", cc)
    carry = []
    for t in TASKS:
        sel = [d for d in data if d["task"] == t and np.isfinite(d["robot_perc_cm"]) and np.isfinite(d["offline_end_cm"])]
        if len(sel) >= 5:
            m_, c_ = theil_sen([d["offline_end_cm"] for d in sel], [d["robot_perc_cm"] for d in sel])
            carry.append({"task": t, "n": len(sel), "slope": m_, "intercept_cm": c_})
    write(out / "link_carryover.csv", carry)
    for c in checks[:2]:
        print(f"  {c['check']}: AUC {c['auc']:.2f}, expected {c['expected_successes']:.1f} vs observed "
              f"{c['observed_successes']} successes")
    return {"data": data, "checks": checks, "combos": cc}


# ==================================================================================== stages ===
TABLE_Z = -0.052                      # table height in base_link (vlib.TABLE_Z_DEFAULT)
TABLE_BAND_M = 0.015                  # a pixel counts as table within this height of it
DEPTH_STEP = 3                        # every 3rd frame for the depth measures
HEIGHT_BINS_CM = [-1, 1, 3, 6, 10, 15, 30]


def read_yaml(p):
    import yaml
    p = Path(p)
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else None


def parse_detections(path):
    """Grounding DINO scores from perception/<version>/detections.json, whatever its layout: every
    numeric score with the nearest label-like text (prompt, phrase, label, or the key it sits under).
    The pink cube is the object; grey block / cardboard box the target."""
    try:
        d = json.loads(Path(path).read_text())
    except Exception:
        return {}
    found = []
    label_keys = ("label", "phrase", "prompt", "text", "name", "class", "query", "role", "kind")
    score_keys = ("score", "confidence", "logit", "box_score", "det_score")

    def walk(o, ctx):
        if isinstance(o, dict):
            lab = next((str(o[k]) for k in label_keys if isinstance(o.get(k), str)), "")
            here = f"{ctx} {lab}".strip()
            for k in score_keys:
                if isinstance(o.get(k), (int, float)) and not isinstance(o.get(k), bool):
                    found.append((here.lower(), float(o[k])))
            for k, v in o.items():
                if k in score_keys:
                    continue
                if k in ("scores", "confidences", "logits") and isinstance(v, list):
                    found.extend((here.lower(), float(x)) for x in v if isinstance(x, (int, float)))
                elif isinstance(v, (dict, list)):
                    walk(v, f"{here} {k}")
        elif isinstance(o, list):
            for x in o:
                walk(x, ctx)
    walk(d, "")
    tgt_words = ("grey", "gray", "block", "cardboard", "target")
    obj = [s for l, s in found if not any(w in l for w in tgt_words)]
    tgt = [s for l, s in found if any(w in l for w in tgt_words)]
    return {"object_score": max(obj) if obj else np.nan, "target_score": max(tgt) if tgt else np.nan,
            "scores_found": len(found)}


def sample_px(img, u, v, r=2):
    """Median of valid (>0) values in a (2r+1)^2 patch, NaN where none (lift.sample_depth, vectorised)."""
    h, w = img.shape[:2]
    out = np.full(len(u), np.nan)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    for k, (x, y) in enumerate(zip(ui, vi)):
        if 0 <= x < w and 0 <= y < h:
            p = img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].ravel()
            p = p[p > 0]
            if len(p):
                out[k] = float(np.median(p))
    return out


def subset_delta(tr, vis, t):
    """Centroid motion from frame 0 to t over the points visible in both (no jumps when points drop)."""
    m = vis[0] & vis[t] & np.isfinite(tr[0]).all(1) & np.isfinite(tr[t]).all(1)
    if m.sum() < 3:
        return np.full(2, np.nan)
    return tr[t, m].mean(0) - tr[0, m].mean(0)


def cam_info(rdir, name):
    cam = read_yaml(rdir / name / "camera.yaml")
    if cam is None:
        return None
    K = np.array(cam["K"], float).reshape(3, 3)
    poses = np.load(rdir / name / "poses.npy") if (rdir / name / "poses.npy").exists() else None
    return {"K": K, "D": np.array(cam.get("D", [0] * 5), float).ravel(), "w": int(cam.get("width", 640)),
            "h": int(cam.get("height", 480)), "T": np.array(cam["T_base_optical"], float) if "T_base_optical" in cam else None,
            "poses": poses, "times": np.genfromtxt(rdir / name / "frames.csv", delimiter=",", skip_header=1, ndmin=2)[:, 1]
            if (rdir / name / "frames.csv").exists() else None}


def depth_files(rdir, name):
    return sorted((rdir / name / "depth").glob("*.png"))


def base_z(depth_mm, K_img, T):
    """Base-frame height of every pixel of a depth image (K already scaled to that image)."""
    h, w = depth_mm.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    Z = depth_mm / 1000.0
    X = (u - K_img[0, 2]) * Z / K_img[0, 0]
    Y = (v - K_img[1, 2]) * Z / K_img[1, 1]
    return T[2, 0] * X + T[2, 1] * Y + T[2, 2] * Z + T[2, 3]


def stage_part(a, out, figs, rng):
    import cv2
    runs = Path(a.runs)
    found = discover(runs)
    if not found:
        print("stages: no trajectories - skipped")
        return None
    print("stages:")
    sys.path.insert(0, str(HERE.parent / "levels"))
    try:
        from true_depth import TrueDepth
    except Exception as e:                            # noqa: BLE001
        TrueDepth = None
        print(f"  (levels/true_depth.py not importable: {type(e).__name__}: {e} - depth and 2D track error skipped)")
    det_rows, trk_rows, dep_frames, tab_rows, rim_rows = [], [], [], [], []
    shown = False
    for (task, run), vers in sorted(found.items()):
        rdir = runs / task / run
        l0dir = vers.get("xtion")
        if l0dir is None:
            continue
        l0 = load_traj(l0dir)
        l0trk = np.load(l0dir / "tracks.npz") if (l0dir / "tracks.npz").exists() else None
        if l0 is None or l0trk is None:
            continue
        a_, b_ = motion_window(l0["P"])
        for name, pdir in sorted(vers.items()):
            cl = off_class(name)
            if cl["arm"] in ("real", "swap"):
                continue                               # same detections and tracks as the estimated version
            d = parse_detections(pdir / "detections.json") if (pdir / "detections.json").exists() else {}
            if d and not shown and name == "xtion":
                print(f"  detections.json read as: {d} (from {pdir / 'detections.json'}) - check this matches the file")
                shown = True
            summ = read_yaml(pdir / "trajectory.yaml") or {}
            det_rows.append({"task": task, "run": run, "version": name, **d,
                             "trajectory": (pdir / "trajectory.npz").exists(),
                             "failed_stage": "" if (pdir / "trajectory.npz").exists() else fail_stage(pdir),
                             "target_rejected": summ.get("target_rejected", "")})
            if name == "xtion" or not (pdir / "tracks.npz").exists():
                continue
            trk = np.load(pdir / "tracks.npz")
            tr, vis = np.asarray(trk["tracks"], float), np.asarray(trk["visible"], bool)
            ci = cam_info(rdir, name)
            scale = 640.0 / ci["w"] if ci else 1.0       # px quoted at the Xtion's 640-px width
            n = min(len(tr), len(l0trk["tracks"]))
            row = {"task": task, "run": run, "version": name, "visible_mean": float(vis[:n].mean()),
                   "frames_under_half_visible": int((vis[:n].mean(1) < 0.5).sum()), "frames": n}
            c = np.array([tr[t, vis[t]].mean(0) if vis[t].any() else [np.nan, np.nan] for t in range(n)])
            still = np.arange(0, min(a_, n))
            if len(still) > 3:
                row["still_jitter_px"] = scale * rms(np.linalg.norm(np.diff(c[still], 2, axis=0), axis=1))
            td = None
            if TrueDepth is not None and name not in FILMED:
                try:
                    td = TrueDepth(rdir, name)
                except Exception as e:                # noqa: BLE001
                    row["note"] = f"TrueDepth: {type(e).__name__}"
            if td is not None and hasattr(td, "map_points"):
                L0tr, L0vis = np.asarray(l0trk["tracks"], float), np.asarray(l0trk["visible"], bool)
                errs = []
                for t in range(a_, min(b_ + 1, n)):
                    dv = subset_delta(tr, vis, t)
                    m = L0vis[0] & L0vis[t]
                    if m.sum() < 3:
                        continue
                    p0 = td.map_points(0, L0tr[0, m])
                    pt = td.map_points(t, L0tr[t, m])
                    errs.append(scale * float(np.linalg.norm(dv - (np.mean(pt, 0) - np.mean(p0, 0)))))
                row["track_err_px"] = float(np.mean(errs)) if errs else np.nan
            trk_rows.append(row)

            # depth: estimated against real depth, on the cube's tracked points, the table and the box rim
            if td is None and not (TrueDepth is not None and name in FILMED and name + "_td" not in EXCLUDE_REAL):
                continue
            if td is None:
                try:
                    td = TrueDepth(rdir, name)
                except Exception:                     # noqa: BLE001
                    continue
            ef = depth_files(rdir, name)
            if not ef or ci is None:
                continue
            l0t, l0z = l0["t"], l0["P"][:, 2] - l0["P"][0, 2]
            xt0 = np.genfromtxt(rdir / "xtion" / "frames.csv", delimiter=",", skip_header=1, ndmin=2)[0, 1] \
                if (rdir / "xtion" / "frames.csv").exists() else None
            vt = (ci["times"] - (xt0 if xt0 is not None else ci["times"][0])) if ci["times"] is not None \
                else np.arange(len(ef)) / 30.0                 # on L0's clock
            tmask = None
            if task == "bowl_drop" and (pdir / "target_mask.png").exists():
                tmask = cv2.imread(str(pdir / "target_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
            nn = min(n, len(ef), getattr(td, "n", len(ef)))
            for t in range(0, nn, DEPTH_STEP):
                est = cv2.imread(str(ef[t]), cv2.IMREAD_UNCHANGED)
                tru = np.asarray(td.frame(t))
                if est is None or tru is None:
                    continue
                u, v = tr[t, vis[t], 0], tr[t, vis[t], 1]
                se = sample_px(est, u * est.shape[1] / ci["w"], v * est.shape[0] / ci["h"])
                st_ = sample_px(tru, u * tru.shape[1] / ci["w"], v * tru.shape[0] / ci["h"])
                ok = np.isfinite(se) & np.isfinite(st_)
                tt = vt[t] if t < len(vt) else np.nan
                h_cm = 100 * float(np.interp(tt, l0t, l0z)) if np.isfinite(tt) and tt <= l0t[-1] else np.nan
                in_motion = bool(np.isfinite(tt) and l0t[a_] <= tt <= l0t[b_])
                fr = {"task": task, "run": run, "version": name, "frame": t, "height_cm": h_cm, "in_motion": in_motion,
                      "points": int(ok.sum())}
                if ok.sum() >= 3:
                    dd = (se[ok] - st_[ok]) / 10.0
                    fr.update(cube_abs_cm=float(np.median(np.abs(dd))), cube_signed_cm=float(np.median(dd)))
                T = ci["poses"][t] if ci["poses"] is not None and t < len(ci["poses"]) else ci["T"]
                need_tab = t % (DEPTH_STEP * 10) == 0                    # the table, every 30th frame
                need_rim = tmask is not None and in_motion               # the box rim, through the carry
                if T is not None and (need_tab or need_rim):
                    Kt = ci["K"].copy()
                    Kt[0] *= tru.shape[1] / ci["w"]
                    Kt[1] *= tru.shape[0] / ci["h"]
                    z = base_z(tru.astype(float), Kt, T)
                    tab = (tru > 0) & (np.abs(z - TABLE_Z) < TABLE_BAND_M) & need_tab
                    if vis[t].any():                   # keep well away from the cube
                        cu, cv_ = np.nanmean(u) * tru.shape[1] / ci["w"], np.nanmean(v) * tru.shape[0] / ci["h"]
                        yy, xx = np.mgrid[0:tru.shape[0], 0:tru.shape[1]]
                        tab &= np.hypot(xx - cu, yy - cv_) > 0.08 * tru.shape[1]
                    ys, xs = np.nonzero(tab)
                    if need_tab and len(xs) > 50:
                        pick = rng.choice(len(xs), min(4000, len(xs)), replace=False)
                        ys, xs = ys[pick], xs[pick]
                        e2 = cv2.resize(est, (tru.shape[1], tru.shape[0]), interpolation=cv2.INTER_NEAREST) \
                            if est.shape[:2] != tru.shape[:2] else est
                        dd = (e2[ys, xs].astype(float) - tru[ys, xs].astype(float)) / 10.0
                        dd = dd[e2[ys, xs] > 0]
                        if len(dd):
                            tab_rows.append({"task": task, "run": run, "version": name, "frame": t,
                                             "table_abs_cm": float(np.median(np.abs(dd))),
                                             "table_signed_cm": float(np.median(dd)), "pixels": len(dd)})
                    if tmask is not None and in_motion:                     # bowl_drop: the box rim
                        m2 = cv2.resize(tmask.astype(np.uint8), (tru.shape[1], tru.shape[0]),
                                        interpolation=cv2.INTER_NEAREST) > 0
                        box = m2 & (tru > 0)
                        if box.sum() > 30:
                            rim = box & (z > np.percentile(z[box], 95) - TABLE_BAND_M)
                            e2 = cv2.resize(est, (tru.shape[1], tru.shape[0]), interpolation=cv2.INTER_NEAREST) \
                                if est.shape[:2] != tru.shape[:2] else est
                            ok2 = rim & (e2 > 0)
                            if ok2.sum() > 10:
                                dd = (e2[ok2].astype(float) - tru[ok2].astype(float)) / 10.0
                                fr.update(rim_abs_cm=float(np.median(np.abs(dd))), rim_signed_cm=float(np.median(dd)))
                dep_frames.append(fr)
    write(out / "stage_detection.csv", det_rows)
    write(out / "stage_tracking.csv", trk_rows)
    write(out / "stage_depth_frames.csv", dep_frames)
    write(out / "stage_table.csv", tab_rows)
    # summaries per version: medians over recordings, with bootstrap CIs
    summ = []
    vers = sorted({r["version"] for r in dep_frames})
    for v in vers:
        per_rec = defaultdict(list)
        for r in dep_frames:
            if r["version"] == v and np.isfinite(r.get("cube_abs_cm", np.nan)):
                per_rec[(r["task"], r["run"])].append(r)
        row = {"version": v, "recordings": len(per_rec)}
        for label, sel in (("cube_all", lambda r: True), ("cube_moving", lambda r: r["in_motion"]),
                           ("cube_on_table", lambda r: np.isfinite(r["height_cm"]) and abs(r["height_cm"]) < 1),
                           ("cube_lifted_3cm", lambda r: np.isfinite(r["height_cm"]) and r["height_cm"] >= 3)):
            vals = [np.median([r["cube_abs_cm"] for r in rs if sel(r)]) for rs in per_rec.values() if any(sel(r) for r in rs)]
            m, lo, hi = boot_ci(vals, rng, a.boot)
            row.update({f"{label}_cm": m, f"{label}_ci_low": lo, f"{label}_ci_high": hi})
        tv = [np.median([r["table_abs_cm"] for r in tab_rows if r["version"] == v and (r["task"], r["run"]) == k])
              for k in {(r["task"], r["run"]) for r in tab_rows if r["version"] == v}]
        m, lo, hi = boot_ci(tv, rng, a.boot)
        row.update(table_cm=m, table_ci_low=lo, table_ci_high=hi)
        summ.append(row)
    write(out / "stage_depth_summary.csv", summ)
    by_h = []
    for v in vers:
        for lo_, hi_ in zip(HEIGHT_BINS_CM[:-1], HEIGHT_BINS_CM[1:]):
            vals = [r["cube_abs_cm"] for r in dep_frames if r["version"] == v and np.isfinite(r.get("cube_abs_cm", np.nan))
                    and np.isfinite(r["height_cm"]) and lo_ <= r["height_cm"] < hi_]
            if vals:
                by_h.append({"version": v, "height_from_cm": lo_, "height_to_cm": hi_, "frames": len(vals),
                             "median_abs_cm": float(np.median(vals)), "q25": float(np.percentile(vals, 25)),
                             "q75": float(np.percentile(vals, 75))})
    write(out / "stage_depth_by_height.csv", by_h)
    for v in vers:                                    # rim against cube, bowl_drop
        recs = defaultdict(list)
        for r in dep_frames:
            if r["version"] == v and r["task"] == "bowl_drop" and np.isfinite(r.get("rim_abs_cm", np.nan)):
                recs[r["run"]].append(r)
        for run, rs in sorted(recs.items()):
            rim_rows.append({"version": v, "run": run, "frames": len(rs),
                             "rim_abs_cm": float(np.median([r["rim_abs_cm"] for r in rs])),
                             "rim_signed_cm": float(np.median([r["rim_signed_cm"] for r in rs])),
                             "cube_abs_cm": float(np.nanmedian([r.get("cube_abs_cm", np.nan) for r in rs])),
                             "cube_signed_cm": float(np.nanmedian([r.get("cube_signed_cm", np.nan) for r in rs]))})
    write(out / "stage_rim_vs_cube.csv", rim_rows)
    dsum = []
    for v in sorted({r["version"] for r in det_rows}):
        sel = [r for r in det_rows if r["version"] == v]
        o = [r["object_score"] for r in sel if np.isfinite(r.get("object_score", np.nan))]
        g = [r["target_score"] for r in sel if r["task"] in TARGET_TASKS and np.isfinite(r.get("target_score", np.nan))]
        dsum.append({"version": v, "runs": len(sel), "object_score_median": np.median(o) if o else np.nan,
                     "object_below_0.30": sum(x < 0.30 for x in o),
                     "target_score_median": np.median(g) if g else np.nan,
                     "target_failures": sum(1 for r in sel if r["task"] in TARGET_TASKS and (r["target_rejected"]
                                                                                            or not r["trajectory"])),
                     "no_trajectory": sum(1 for r in sel if not r["trajectory"])})
    write(out / "stage_detection_summary.csv", dsum)
    return {"det": det_rows, "trk": trk_rows, "dep": dep_frames, "by_h": by_h, "rim": rim_rows, "summary": summ,
            "det_summary": dsum}


# ================================================================================== camcheck ===
def rot_axis(k, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return [np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])][k]


def rotate_traj(tr, Rb, c):
    """The trajectory as a camera rotated by Rb about its centre c would have lifted it."""
    P = (tr["P"] - c) @ Rb.T + c
    tgt = None if tr["target"] is None else Rb @ (tr["target"] - c) + c
    emt = None if tr["emt"] is None else Rb @ tr["emt"]
    return {**tr, "P": P, "R": np.einsum("ij,njk,lk->nil", Rb, tr["R"], Rb), "target": tgt, "emt": emt}


def camcheck_part(a, out, figs, rng):
    import cv2
    runs = Path(a.runs)
    found = discover(runs)
    if not found:
        print("camcheck: no trajectories - skipped")
        return None
    print("camcheck:")
    sys.path.insert(0, str(HERE.parent / "perception"))
    try:
        from lift import base_to_optical
    except Exception as e:                            # noqa: BLE001
        print(f"  (perception/lift.py not importable: {type(e).__name__}: {e} - skipped)")
        return None
    rows, frames, sens = [], [], []
    for (task, run), vers in sorted(found.items()):
        rdir = runs / task / run
        if "xtion" not in vers:
            continue
        xcam = read_yaml(rdir / "xtion" / "camera.yaml")
        l0trk_f = vers["xtion"] / "tracks.npz"
        xdep = sorted((rdir / "xtion" / "depth").glob("*.png"))
        l0 = load_traj(vers["xtion"])
        if xcam is None or not l0trk_f.exists() or not xdep or l0 is None:
            continue
        Kx = np.array(xcam["K"], float).reshape(3, 3)
        Tx = base_to_optical(xcam)
        xt = np.genfromtxt(rdir / "xtion" / "frames.csv", delimiter=",", skip_header=1, ndmin=2)[:, 1]
        L0 = np.load(l0trk_f)
        Ltr, Lvis = np.asarray(L0["tracks"], float), np.asarray(L0["visible"], bool)
        a_, b_ = motion_window(l0["P"])
        cache = {}

        def l0_points(i):
            """L0's tracked cube points at Xtion frame i, in base_link, and which tracks they are."""
            if i not in cache:
                d = cv2.imread(str(xdep[i]), cv2.IMREAD_UNCHANGED)
                m = Lvis[i]
                Z = sample_px(d, Ltr[i, m, 0], Ltr[i, m, 1]) / 1000.0
                P = np.stack([(Ltr[i, m, 0] - Kx[0, 2]) * Z / Kx[0, 0], (Ltr[i, m, 1] - Kx[1, 2]) * Z / Kx[1, 1], Z], 1)
                ok = np.isfinite(Z)
                cache[i] = (P[ok] @ Tx[:3, :3].T + Tx[:3, 3], np.nonzero(m)[0][ok])
            return cache[i]

        for cam_name in FILMED:
            if cam_name not in vers:
                continue
            ci = cam_info(rdir, cam_name)
            pdir = vers[cam_name]
            if ci is None or ci["T"] is None and ci["poses"] is None or not (pdir / "tracks.npz").exists():
                continue
            ct = np.load(pdir / "tracks.npz")
            Ctr, Cvis = np.asarray(ct["tracks"], float), np.asarray(ct["visible"], bool)
            mask = cv2.imread(str(pdir / "mask.png"), cv2.IMREAD_GRAYSCALE) if (pdir / "mask.png").exists() else None
            ctimes = (ci["times"] if ci["times"] is not None else np.arange(len(Ctr)) / 30.0)
            pose = lambda j: ci["poses"][min(j, len(ci["poses"]) - 1)] if ci["poses"] is not None else ci["T"]  # noqa: E731

            def project(Pb, T):
                Po = (Pb - T[:3, 3]) @ T[:3, :3]
                uv, _ = cv2.projectPoints(Po.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), ci["K"], ci["D"])
                return uv.reshape(-1, 2), Po[:, 2]

            # frame 0: calibration alone
            i0 = int(np.argmin(np.abs(xt - ctimes[0])))
            Pb0, idx0 = l0_points(i0)
            uv0, z0 = project(Pb0, pose(0))
            row = {"task": task, "run": run, "camera": cam_name, "points": len(uv0)}
            if mask is not None and len(uv0):
                mu = uv0 * np.array([mask.shape[1] / ci["w"], mask.shape[0] / ci["h"]])
                inside = (mu[:, 0] >= 0) & (mu[:, 0] < mask.shape[1]) & (mu[:, 1] >= 0) & (mu[:, 1] < mask.shape[0])
                on = np.zeros(len(mu), bool)
                on[inside] = mask[mu[inside, 1].astype(int), mu[inside, 0].astype(int)] > 0
                ys, xs = np.nonzero(mask > 0)
                mc = np.array([xs.mean() / (mask.shape[1] / ci["w"]), ys.mean() / (mask.shape[0] / ci["h"])]) if len(xs) else np.full(2, np.nan)
                row.update(overlap=float(on.mean()), offset_to_mask_px=float(np.linalg.norm(uv0.mean(0) - mc)))
            c0 = Ctr[0, Cvis[0]].mean(0) if Cvis[0].any() else np.full(2, np.nan)
            off0 = uv0.mean(0) - c0
            row["offset_to_tracks_px"] = float(np.linalg.norm(off0))
            row["offset_to_tracks_cm"] = 100 * row["offset_to_tracks_px"] * float(np.median(z0)) / ci["K"][0, 0]
            row["pan_tilt_deg"] = math.degrees(math.atan(row["offset_to_tracks_px"] / ci["K"][0, 0]))
            # motion frames: what grows beyond the frame-0 offset is time sync (and tracking)
            ex, still = [], []
            for j in range(0, min(len(Ctr), len(ctimes)), 2):
                tj = ctimes[j] - xt[0]                         # on L0's clock
                i = int(np.argmin(np.abs(xt - ctimes[j])))
                if i >= len(xdep) or i >= len(Ltr):
                    continue
                Pb, idx = l0_points(i)
                if len(Pb) < 3:
                    continue
                keep = np.isin(idx, idx0)                  # the same L0 tracks as frame 0
                uv, _ = project(Pb[keep], pose(j))
                m = Cvis[0] & Cvis[j]
                if m.sum() < 3 or not len(uv):
                    continue
                uvb, _ = project(Pb0[np.isin(idx0, idx[keep])], pose(0))
                dproj = uv.mean(0) - uvb.mean(0)
                dtrk = Ctr[j, m].mean(0) - Ctr[0, m].mean(0)
                e = float(np.linalg.norm(dproj - dtrk))
                frames.append({"task": task, "run": run, "camera": cam_name, "frame": j, "time_s": tj, "excess_px": e})
                if l0["t"][a_] <= tj <= l0["t"][b_]:
                    ex.append(e)
                elif tj < l0["t"][a_]:
                    still.append(dproj - dtrk)
            row["motion_excess_median_px"] = float(np.median(ex)) if ex else np.nan
            row["motion_excess_p90_px"] = float(np.percentile(ex, 90)) if ex else np.nan
            row["still_spread_px"] = rms(np.linalg.norm(np.array(still) - np.mean(still, 0), axis=1)) if len(still) > 3 else np.nan
            rows.append(row)

            # pose-nudge sensitivity: the camera turned by +-0.5 / +-1 deg about each of its axes
            v = load_traj(pdir)
            if v is None:
                continue
            T0 = pose(0)
            base = measures(v, l0, task)
            dv = v["P"] - v["P"][0]
            va, vb = motion_window(v["P"])
            for k, axis in enumerate("xyz"):
                for dg in (-1.0, -0.5, 0.5, 1.0):
                    Rb = T0[:3, :3] @ rot_axis(k, dg) @ T0[:3, :3].T
                    v2 = rotate_traj(v, Rb, T0[:3, 3])
                    m2 = measures(v2, l0, task)
                    # how far the turn moves the demo: its end (target-relative where the robot uses that)
                    # and its path, against the same demo unturned
                    if task in TARGET_TASKS and v["emt"] is not None:
                        shift_end = 100 * float(np.linalg.norm(v2["emt"] - v["emt"]))
                    else:
                        shift_end = 100 * float(np.linalg.norm((v2["P"][-1] - v2["P"][0]) - dv[-1]))
                    shift_path = 100 * float(np.linalg.norm((v2["P"] - v2["P"][0] - dv)[va:vb + 1], axis=1).mean())
                    sens.append({"task": task, "run": run, "camera": cam_name, "axis": axis, "deg": dg,
                                 "shift_end_cm": shift_end, "shift_path_cm": shift_path,
                                 "end_cm_per_deg": shift_end / abs(dg), "path_cm_per_deg": shift_path / abs(dg),
                                 "change_in_end_error_cm": m2["end_cm"] - base["end_cm"],
                                 "change_in_path_error_cm": m2["path_cm"] - base["path_cm"]})
    write(out / "camcheck_runs.csv", rows)
    write(out / "camcheck_frames.csv", frames)
    write(out / "camcheck_nudges.csv", sens)
    summ = []
    for cam_name in FILMED:
        r = [x for x in rows if x["camera"] == cam_name]
        s = [x for x in sens if x["camera"] == cam_name]
        if not r:
            continue
        row = {"camera": cam_name, "runs": len(r)}
        for k in ("overlap", "offset_to_mask_px", "offset_to_tracks_px", "offset_to_tracks_cm", "pan_tilt_deg",
                  "motion_excess_median_px", "motion_excess_p90_px", "still_spread_px"):
            vals = [x.get(k, np.nan) for x in r]
            vals = [x for x in vals if np.isfinite(x)]
            row[k + "_median"] = float(np.median(vals)) if vals else np.nan
            row[k + "_range"] = f"{min(vals):.3g}-{max(vals):.3g}" if vals else ""
        for axis in "xyz":
            e = [x["end_cm_per_deg"] for x in s if x["axis"] == axis and np.isfinite(x["end_cm_per_deg"])]
            p_ = [x["path_cm_per_deg"] for x in s if x["axis"] == axis and np.isfinite(x["path_cm_per_deg"])]
            row[f"end_cm_per_deg_{axis}"] = float(np.median(e)) if e else np.nan
            row[f"path_cm_per_deg_{axis}"] = float(np.median(p_)) if p_ else np.nan
        worst = np.nanmax([row[f"end_cm_per_deg_{ax}"] for ax in "xyz"])
        row["calibration_share_end_cm_est"] = worst * row["pan_tilt_deg_median"]
        summ.append(row)
        print(f"  {cam_name:5s}: overlap {row['overlap_median']:.0%}, frame-0 offset {row['offset_to_tracks_px_median']:.1f} px "
              f"({row['offset_to_tracks_cm_median']:.2f} cm), extra on motion frames {row['motion_excess_median_px_median']:.1f} px; "
              f"a 1 deg turn moves the demo's end {worst:.2f} cm -> calibration's share about {row['calibration_share_end_cm_est']:.2f} cm")
    write(out / "camcheck_summary.csv", summ)
    return {"rows": rows, "frames": frames, "sens": sens, "summary": summ}


# =================================================================================== figures ===
ARM = {"est": {"color": "#B5541A", "marker": "o", "label": "estimated depth"},
       "real": {"color": "#2B6CB0", "marker": "s", "label": "real depth (_td)"},
       "L0": {"color": "#222222", "marker": "^", "label": "L0"},
       "combo": {"color": "#6B46A8", "marker": "D", "label": "combinations, real depth"}}
CODE_STYLE = {"OK": ("#5E8C6A", ""), "P": ("#B5541A", "//"), "S": ("#2B6CB0", "\\\\"), "F": ("#8A8A8A", ".."),
              "PF": ("#FFFFFF", "xx"), "other": ("#C9B458", "--")}
CODE_NAME = {"OK": "success", "P": "placement", "S": "slip", "F": "refused or controller", "PF": "perception failure",
             "other": "grasp, tipped, collision, e-stop"}
LADDER = ["l1"] + list(FILMED) + [v for vs in EDITS.values() for v in vs]


def fig_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                         "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
                         "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "lines.linewidth": 1.2, "axes.linewidth": 0.8})
    return plt


def save(fig, out, name):
    fig.savefig(out / name)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  wrote {out / name}")


def legend_below(fig, axes, ncol=4):
    seen = {}
    for ax in np.atleast_1d(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    if seen:                                            # just under the lowest axis label
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        y0 = min(inv.transform(ax.get_tightbbox(r))[0, 1] for ax in fig.axes)
        fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", bbox_to_anchor=(0.5, y0 - 0.01),
                   ncol=min(ncol, len(seen)), fontsize=8)


def eff_lookup(eff, version, baseline, measure, task="all"):
    return next((r for r in eff if r["version"] == version and r["baseline"] == baseline and r["measure"] == measure
                 and r["task"] == task), None)


def fig_offline_effects(off, out):
    plt = fig_style()
    eff = off["effects"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True)
    ys = np.arange(len(LADDER))[::-1]
    for ax, measure, title in zip(axes, PRIMARY, ("End error over the baseline", "Mean path error over the baseline")):
        ax.axvline(0, color="#9A9A9A", lw=0.8)
        for arm, dy in (("est", 0.17), ("real", -0.17)):
            st = ARM[arm]
            for y, v in zip(ys, LADDER):
                ver, base = (v, "l1_td" if v == "l1" else "l1") if arm == "est" else (v + "_td", "l1_td")
                if arm == "real" and v == "l1":
                    continue
                r = eff_lookup(eff, ver, base, measure)
                if r is None:
                    continue
                hollow = ver in EXCLUDE_REAL
                ax.errorbar(r["median_diff"], y + dy, xerr=[[r["median_diff"] - r["ci_low"]], [r["ci_high"] - r["median_diff"]]]
                            if np.isfinite(r["ci_low"]) else None, fmt=st["marker"], ms=4, color=st["color"],
                            mfc="white" if hollow else st["color"], elinewidth=0.9, capsize=0,
                            label=("mac_td (excluded)" if hollow else st["label"]))
        ax.set_title(title)
        ax.set_xlabel("median paired difference (cm)")
        ax.margins(x=0.06)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(LADDER)
    axes[0].set_ylim(-0.7, len(LADDER) - 0.3)
    legend_below(fig, axes, 3)
    fig.text(0.0, -0.12, "Baselines: l1 against l1_td (the cost of estimated depth); filmed cameras and edits against l1;\n"
             "_td versions against l1_td. Whiskers: bootstrap 95% CI over 20 recordings.", fontsize=7, color="#555555",
             va="top")
    save(fig, out, "fig_offline_effects.png")


def fig_dose(off, out):
    plt = fig_style()
    eff = off["effects"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, (prop, vs) in zip(axes, EDITS.items()):
        ax.axhline(0, color="#9A9A9A", lw=0.8)
        for arm, dx in (("est", -0.06), ("real", 0.06)):
            st = ARM[arm]
            pts = []
            for i, v in enumerate(vs, 1):
                ver, base = (v, "l1") if arm == "est" else (v + "_td", "l1_td")
                r = eff_lookup(eff, ver, base, "end_cm")
                if r:
                    pts.append((i + dx, r["median_diff"], r["ci_low"], r["ci_high"]))
            if pts:
                p = np.array(pts, float)
                ax.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], fmt=st["marker"] + "-",
                            ms=4, color=st["color"], elinewidth=0.9, capsize=0, label=st["label"])
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(vs)
        ax.set_title(prop)
        ax.margins(x=0.15)
    axes[0].set_ylabel("extra end error (cm)")
    fig.subplots_adjust(wspace=0.45)
    legend_below(fig, axes)
    save(fig, out, "fig_dose_response.png")


def fig_decomp(off, out):
    plt = fig_style()
    dec = [r for r in off["decomp"] if r["measure"] == "end_cm"]
    xs = [v for vs in EDITS.values() for v in vs if any(r["version"] == v for r in dec)]
    if not xs:
        return
    terms = [("depth_anything", "Depth Anything (l1 − L0)", "#C9B458", ""),
             ("depth_on_degraded_image", "depth on the degraded image (X_ct − l1)", "#B5541A", "//"),
             ("detection_tracking", "detection and tracking (X − X_ct)", "#2B6CB0", "..")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    w = 0.26
    for k, (term, label, col, hatch) in enumerate(terms):
        vals = [next((r for r in dec if r["version"] == v and r["term"] == term), None) for v in xs]
        x = np.arange(len(xs)) + (k - 1) * w
        m = np.array([r["mean"] if r else np.nan for r in vals])
        lo = np.array([r["mean_ci_low"] if r else np.nan for r in vals])
        hi = np.array([r["mean_ci_high"] if r else np.nan for r in vals])
        ax.bar(x, m, w, color=col, hatch=hatch, edgecolor="#333333", lw=0.5, label=label)
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor="#222222", elinewidth=0.8)
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels(xs)
    ax.set_ylabel("share of end error (cm, mean)")
    ax.set_title("Where each edit's end error enters (the three steps add up to its total)")
    legend_below(fig, ax, 3)
    save(fig, out, "fig_decomposition.png")


def fig_inter(off, out):
    plt = fig_style()
    rows = [r for r in off["inter"] if r["measure"] == "end_cm"]
    if not rows:
        return
    names = sorted({off_class(r["combination"])["base"] for r in rows}, key=lambda s: (s.count("+"), s))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ys = np.arange(len(names))[::-1]
    ax.axvline(0, color="#9A9A9A", lw=0.8)
    for arm, dy in (("est", 0.15), ("real", -0.15)):
        st = ARM[arm]
        for y, n in zip(ys, names):
            r = next((x for x in rows if x["arm"] == arm and off_class(x["combination"])["base"] == n), None)
            if r:
                ax.errorbar(r["obs_minus_additive"], y + dy, xerr=[[r["obs_minus_additive"] - r["ci_low"]],
                                                                   [r["ci_high"] - r["obs_minus_additive"]]],
                            fmt=st["marker"], ms=4, color=st["color"], elinewidth=0.9,
                            label=st["label"] if n == names[0] else None)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlabel("observed minus additive prediction, end error (cm)")
    ax.set_title("Combinations against the sum of their parts (right of 0: compounding)")
    legend_below(fig, ax)
    ax.margins(x=0.08)
    save(fig, out, "fig_interactions.png")


def fig_routes(robot, out):
    plt = fig_style()
    rows = [r for r in robot["rows"] if is_main(r) and r["kind"] == "single"]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
    order = ["OK", "P", "S", "F", "PF", "other"]
    for ax, arm in zip(axes, ("est", "real")):
        vs = [v for v in LADDER if any(r["base"] == v and r["arm"] == arm for r in rows)]
        bottom = np.zeros(len(LADDER))
        for code in order:
            cnt = np.array([sum(1 for r in rows if r["base"] == v and r["arm"] == arm and
                                (r["code"] == code if code != "other" else r["code"] not in order)) for v in LADDER], float)
            col, hatch = CODE_STYLE[code]
            ax.bar(np.arange(len(LADDER)), cnt, 0.7, bottom=bottom, color=col, hatch=hatch, edgecolor="#333333",
                   lw=0.5, label=CODE_NAME[code])
            bottom += cnt
        ax.set_ylabel("trials")
        ax.set_title(("Estimated depth" if arm == "est" else "Real depth (_td; mac_td excluded)")
                     + ": robot outcome per version")
        for i, v in enumerate(LADDER):
            if v not in vs:
                ax.text(i, 0.3, "excl." if arm == "real" and v + "_td" in EXCLUDE_REAL else "n.d.", ha="center",
                        fontsize=7, color="#555555")
    axes[1].set_xticks(np.arange(len(LADDER)))
    axes[1].set_xticklabels(LADDER, rotation=45, ha="right")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    save(fig, out, "fig_robot_routes.png")


def fig_curves(robot, out):
    plt = fig_style()
    rows = robot["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, task in zip(axes, ("pick_place", "slide_path")):
        groups = [("L0", lambda r: r["kind"] == "L0"), ("est", lambda r: is_main(r) and r["kind"] == "single" and r["arm"] == "est"),
                  ("real", lambda r: is_main(r) and r["kind"] == "single" and r["arm"] == "real"),
                  ("combo", lambda r: is_main(r) and r["kind"] == "combo")]
        for key, sel in groups:
            e = np.array([r["obj_cm"] for r in rows if r["task"] == task and sel(r) and not np.isnan(r["obj_cm"])])
            if not len(e):
                continue
            st = ARM[key]
            ax.step(CURVE_D, [(e <= d).mean() for d in CURVE_D], where="post", color=st["color"],
                    ls={"L0": "-", "est": "-", "real": "--", "combo": ":"}[key], label=f"{st['label']} (n={len(e)})")
        ax.axvline(THRESH_CM, color="#9A9A9A", lw=0.8, ls=":")
        ax.set_title(task)
        ax.set_xlabel("distance from L0's end at the same spot (cm)")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("share of trials within")
    legend_below(fig, axes)
    save(fig, out, "fig_robot_curves.png")


def fig_split(robot, out):
    plt = fig_style()
    rows = [r for r in robot["rows"] if (is_main(r) or r["kind"] == "L0") and r["source"] == "robot"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for ax, task in zip(axes, TASKS):
        for key, sel in (("est", lambda r: r["arm"] == "est"), ("real", lambda r: r["arm"] == "real" and r["kind"] == "single"),
                         ("combo", lambda r: r["kind"] == "combo"), ("L0", lambda r: r["kind"] == "L0")):
            pts = np.array([(r["perc_cm"], r["exec_cm"]) for r in rows if r["task"] == task and sel(r)
                            and np.isfinite(r["perc_cm"]) and np.isfinite(r["exec_cm"])])
            if len(pts):
                st = ARM[key]
                ax.scatter(pts[:, 0], pts[:, 1], s=9, marker=st["marker"], facecolor="none" if key != "L0" else st["color"],
                           edgecolor=st["color"], lw=0.7, label=st["label"])
        ax.set_title(task)
        ax.set_xlabel("perception (cm)")
        ax.margins(0.05)
    axes[0].set_ylabel("execution (cm)")
    fig.subplots_adjust(wspace=0.45)
    legend_below(fig, axes)
    save(fig, out, "fig_robot_split.png")


def fig_link(link, out):
    plt = fig_style()
    d = [x for x in link["data"] if np.isfinite(x["offline_end_cm"])]
    singles = [x for x in d if x["kind"] in ("L0", "single")]
    if len(singles) < 10:
        return
    X = np.array([[x["offline_end_cm"]] + [1.0 if x["task"] == t else 0.0 for t in TASKS[1:]] for x in singles])
    b = logit_fit(X, [x["success"] for x in singles])
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    rng = np.random.default_rng(1)
    for k, (ax, task) in enumerate(zip(axes, TASKS)):
        sel = [x for x in d if x["task"] == task]
        for key, f in (("est", lambda x: x["arm"] == "est" and x["kind"] != "L0"), ("real", lambda x: x["arm"] == "real" and x["kind"] == "single"),
                       ("combo", lambda x: x["kind"] == "combo"), ("L0", lambda x: x["kind"] == "L0")):
            pts = np.array([(x["offline_end_cm"], x["success"]) for x in sel if f(x)], float)
            if len(pts):
                st = ARM[key]
                ax.scatter(pts[:, 0], pts[:, 1] + rng.normal(0, 0.03, len(pts)), s=8, marker=st["marker"],
                           facecolor="none", edgecolor=st["color"], lw=0.6, label=st["label"])
        xs = np.linspace(0, max([x["offline_end_cm"] for x in sel] + [1]), 100)
        Xg = np.c_[xs, np.tile([1.0 if task == t else 0.0 for t in TASKS[1:]], (len(xs), 1))]
        ax.plot(xs, logit_pred(b, Xg), color="#222222", lw=1.2)
        ax.set_title(task)
        ax.set_xlabel("offline end error (cm)")
        ax.set_yticks([0, 0.5, 1])
    axes[0].set_ylabel("robot success")
    legend_below(fig, axes)
    save(fig, out, "fig_link.png")


def fig_handeye(cal, out):
    plt = fig_style()
    sp = cal.get("spots")
    if not sp:
        return
    fit = cal["fit"]
    a_ = np.array([[s["arm_x"], s["arm_y"]] for s in sp])
    d = np.array([[s["dx_cm"], s["dy_cm"]] for s in sp])
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.scatter([0], [0], marker="+", color="#222222", s=40)
    ax.text(0.005, 0.005, "arm base", fontsize=7)
    k = 5.0                                                    # arrow length: 1 cm drawn as 5 cm
    ax.quiver(a_[:, 0], a_[:, 1], d[:, 0] / 100 * k, d[:, 1] / 100 * k, angles="xy", scale_units="xy", scale=1,
              color="#2B6CB0", width=0.006)
    ax.scatter(a_[:, 0], a_[:, 1], s=10, color="#222222", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("base x (m)")
    ax.set_ylabel("base y (m)")
    ax.set_title(f"Xtion minus arm at {len(sp)} spots (arrows ×{k:g})")
    x0, y0 = a_[:, 0].min(), a_[:, 1].min() - 0.06
    ax.annotate("", xy=(x0 + 0.01 * k, y0), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "color": "#2B6CB0"})
    ax.text(x0 + 0.01 * k + 0.01, y0, "1 cm", fontsize=7, va="center")
    ax.text(0.98, 0.02, f"similarity fit: scale {fit['similarity_scale']:.3f},\nresidual {fit['similarity_residual_rms_cm']:.2f} cm "
            f"(before: {fit['rms_cm']:.2f} cm RMS)", transform=ax.transAxes, fontsize=7, va="bottom", ha="right")
    ax.margins(0.15)
    save(fig, out, "fig_handeye.png")


def fig_smoothing(sm, out):
    plt = fig_style()
    rows = sm["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, measure, lab in zip(axes, ("path_cm", "rot_rms_deg"), ("mean path error (cm)", "rotation error, RMS (deg)")):
        for arm in ("est", "real"):
            st = ARM[arm]
            med = [np.nanmedian([r[measure] for r in rows if r["arm"] == arm and r["sigma_pos_s"] == sp])
                   for sp, _ in SMOOTH_SIGMAS]
            ax.plot([sp for sp, _ in SMOOTH_SIGMAS], med, st["marker"] + "-", color=st["color"], ms=4, label=st["label"])
        ax.axvline(AS_RUN_SIGMA[0], color="#9A9A9A", lw=0.8, ls=":")
        ax.text(AS_RUN_SIGMA[0] - 0.01, ax.get_ylim()[1], "as run ", fontsize=7, va="top", ha="right", color="#555555")
        ax.set_xlabel("position smoothing σ (s)")
        ax.set_ylabel(lab)
    axes[0].set_title("Error left after replay's smoothing (median, all versions)")
    fig.subplots_adjust(wspace=0.35)
    legend_below(fig, axes)
    save(fig, out, "fig_smoothing.png")


FOCUS = [("l1", "#222222", "o"), ("shake3", "#B5541A", "s"), ("res80", "#2B6CB0", "^"), ("crf45", "#6B46A8", "D"),
         ("occ40", "#5E8C6A", "v"), ("ipad", "#C9A227", "P"), ("phone", "#8A8A8A", "X")]


def fig_depth_height(st, out):
    plt = fig_style()
    rows = st["by_h"]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for v, col, mk in FOCUS:
        r = [x for x in rows if x["version"] == v and x["frames"] >= 5]
        if r:
            xs = [(x["height_from_cm"] + x["height_to_cm"]) / 2 for x in r]
            ax.plot(xs, [x["median_abs_cm"] for x in r], marker=mk, color=col, ms=4, label=v)
    ax.set_xlabel("cube height above its start (cm)")
    ax.set_ylabel("|estimated − real depth| on the cube (cm)")
    ax.set_title("Estimated depth worsens as the cube leaves the table")
    ax.set_ylim(bottom=0)
    legend_below(fig, ax, 4)
    save(fig, out, "fig_depth_height.png")


def fig_detection(st, out):
    plt = fig_style()
    ds = [r for r in st["det_summary"] if r["version"] in ["xtion"] + LADDER]
    order = ["xtion"] + [v for v in LADDER if any(r["version"] == v for r in ds)]
    if not ds:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, key, title in zip(axes, ("object", "target"), ("Pink cube (object)", "Grey block / box (target)")):
        for i, v in enumerate(order):
            vals = [r[f"{key}_score"] for r in st["det"] if r["version"] == v and np.isfinite(r.get(f"{key}_score", np.nan))
                    and (key == "object" or r["task"] in TARGET_TASKS)]
            if vals:
                ax.scatter(np.full(len(vals), i) + np.random.default_rng(i).normal(0, 0.08, len(vals)), vals, s=8,
                           facecolor="none", edgecolor="#2B6CB0", lw=0.6)
                ax.plot([i - 0.3, i + 0.3], [np.median(vals)] * 2, color="#222222", lw=1.5)
        ax.axhline(0.30, color="#B5541A", lw=0.8, ls=":")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["L0" if v == "xtion" else v for v in order], rotation=60, ha="right")
        ax.set_title(title)
    axes[0].set_ylabel("Grounding DINO score, frame 0")
    axes[1].text(len(order) - 0.5, 0.31, "0.30: counted as a detection failure", fontsize=7, ha="right", va="bottom",
                 color="#B5541A")
    save(fig, out, "fig_detection.png")


def fig_rim(st, out):
    plt = fig_style()
    r = [x for x in st["rim"] if np.isfinite(x["rim_abs_cm"]) and np.isfinite(x["cube_abs_cm"])]
    if not r:
        return
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    lim = max(max(x["rim_abs_cm"] for x in r), max(x["cube_abs_cm"] for x in r)) * 1.1
    ax.plot([0, lim], [0, lim], color="#9A9A9A", lw=0.8, ls=":")
    for x in r:
        col = "#B5541A" if x["version"] in FILMED else "#2B6CB0"
        ax.scatter(x["rim_abs_cm"], x["cube_abs_cm"], s=12, facecolor="none", edgecolor=col, lw=0.7)
    ax.set_xlabel("depth error on the box rim (cm)")
    ax.set_ylabel("depth error on the held cube (cm)")
    ax.set_title("bowl_drop carry: rim against cube (above the line: object bias)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    save(fig, out, "fig_rim_vs_cube.png")


def fig_camcheck(cc, out):
    plt = fig_style()
    rows = cc["rows"]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, key, lab in zip(axes, ("offset_to_tracks_px", "motion_excess_median_px"),
                            ("offset from the camera's own track (px)", "extra offset over frame 0 (px)")):
        for i, cam in enumerate(FILMED):
            vals = [r[key] for r in rows if r["camera"] == cam and np.isfinite(r.get(key, np.nan))]
            if vals:
                ax.scatter(np.full(len(vals), i) + np.random.default_rng(i).normal(0, 0.06, len(vals)), vals, s=10,
                           facecolor="none", edgecolor="#2B6CB0", lw=0.7)
                ax.plot([i - 0.25, i + 0.25], [np.median(vals)] * 2, color="#222222", lw=1.5)
        ax.set_xticks(range(len(FILMED)))
        ax.set_xticklabels(FILMED)
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
    axes[0].set_title("L0's cube in each camera, at frame 0")
    axes[1].set_title("and while it moves")
    fig.subplots_adjust(wspace=0.45)
    save(fig, out, "fig_camcheck.png")


def figures(state, out):
    print("figures:")
    off, rob, cal, sm, lk = (state.get(k) for k in ("offline", "robot", "calib", "smoothing", "link"))
    jobs = []
    if off:
        jobs += [(fig_offline_effects, off), (fig_dose, off), (fig_decomp, off), (fig_inter, off)]
    if rob:
        jobs += [(fig_routes, rob), (fig_curves, rob), (fig_split, rob)]
    if lk:
        jobs.append((fig_link, lk))
    if cal:
        jobs.append((fig_handeye, cal))
    if sm:
        jobs.append((fig_smoothing, sm))
    st, cc = state.get("stages"), state.get("camcheck")
    if st:
        jobs += [(fig_depth_height, st), (fig_detection, st), (fig_rim, st)]
    if cc:
        jobs.append((fig_camcheck, cc))
    for f, arg in jobs:
        try:
            f(arg, out)
        except Exception as e:                           # a figure never stops the tables
            print(f"  !! {f.__name__} failed: {type(e).__name__}: {e}")


# ===================================================================================== main ===
PARTS = ["robot", "calib", "offline", "smoothing", "link", "stages", "camcheck"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", help="all, or a comma list of: " + ", ".join(PARTS))
    ap.add_argument("--results", default="results")
    ap.add_argument("--robot", default="results/robot")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--calib", default="calibration/current.yaml")
    ap.add_argument("--touch", help="touch_points_<stamp>.yaml (default: the newest in calibration/)")
    ap.add_argument("--handeye", help="default: <robot>/handeye.csv")
    ap.add_argument("--out", help="default: <results>/effects")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or Path(a.results) / "effects")
    out.mkdir(parents=True, exist_ok=True)
    parts = PARTS if a.part == "all" else a.part.split(",")
    figs = not a.no_figs
    if a.check:
        rb = Path(a.robot)
        touch = Path(a.touch) if a.touch else (sorted(Path(a.calib).parent.glob("touch_points_*.yaml")) or [None])[-1]
        for name, p in [("robot log", rb / "trials_final.csv"), ("follow log", rb / "follow_log.jsonl"),
                        ("hand-eye", Path(a.handeye) if a.handeye else rb / "handeye.csv"),
                        ("plan", Path(a.results) / "trial_plan.csv"), ("combination plan", Path(a.results) / "trial_plan_combos.csv"),
                        ("calibration", Path(a.calib)), ("touch points", touch)]:
            print(f"  {name:17s} {p}  {'ok' if p and Path(p).exists() else 'MISSING'}")
        found = discover(Path(a.runs))
        names = Counter(n for v in found.values() for n in v)
        print(f"  trajectories      {a.runs}: {len(found)} recordings, {len(names)} version folders")
        for n, c in sorted(names.items()):
            print(f"    {n:32s} {c:2d} recordings  ({off_class(n)['arm']})")
        return
    state = {}
    if "robot" in parts or "calib" in parts or "link" in parts:
        state["robot"] = robot_part(a, out, figs)
    if "calib" in parts:
        state["calib"] = calib_part(a, out, figs, state.get("robot"))
    rng = np.random.default_rng(a.seed)
    if "offline" in parts or "link" in parts:
        state["offline"] = offline_part(a, out, figs, rng)
    if "smoothing" in parts:
        state["smoothing"] = smoothing_part(a, out, figs, rng)
    if "link" in parts:
        state["link"] = link_part(a, out, figs, state.get("robot"), state.get("offline"))
    if "stages" in parts:
        state["stages"] = stage_part(a, out, figs, rng)
    if "camcheck" in parts:
        state["camcheck"] = camcheck_part(a, out, figs, rng)
    if figs:
        figures({k: v for k, v in state.items() if k in parts or k == "robot" and "robot" in parts}, out)
    print(f"-> {out}/")


if __name__ == "__main__":
    main()