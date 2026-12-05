#!/usr/bin/env python3
"""Both datasets -> the report's figures and tables.

Reads (Mac, from video-processing/):
  results/offline_scores.csv     score_offline.py (every recording x version vs its L0)
  results/trial_plan.csv         pick_trials.py (which degraded trials exist, perception failures)
  results/robot/trials.csv       replay.py on the lab PC (copied after every session)
  results/robot/follow_log.jsonl replay.py (what the robot added beyond the demo), optional
  results/robot/trial_env.sh     the frozen settings, optional
Trials count only if their note starts with the spot (s1..s5): tuning runs before the
frozen L0 trials don't have one. The failure code is the next word (G S P T C F E, OK).
--since "2026-11-18 00:00" also drops anything logged before then.

Placement error: replay logs each trial's error against the end of the demo it was given,
which for a degraded demo is where the BAD demo put the cube. The error that matters is
from where the cube really ended (logged end_x, end_y) to where it should have gone: the
L0 goal at the same task + spot (mean of the L0 repeats there), moved with the cube's start
for pick_place / slide_path (their goal is start + displacement), fixed for stack2 /
bowl_drop (their goal is relative to the block / box). That is place_err_cm; replay's own
number is kept as followed_err_cm (how well the arm followed the demo it was given).

Writes results/:
  fig_error_by_version.png    final position error per version, a line per task, spread over the recordings
  fig_error_carryover.png     each robot trial's demo error (offline) vs its placement error, L0 noise band, slope
  fig_failure_threshold.png   success vs demo error, logistic fit per task, the error at 50% success
  fig_success_by_version.png  success rate per version (pooled over tasks) with 95% Wilson intervals
  fig_failure_stages.png      per version: perception stage or robot failure code
  success_by_version.csv      per version x task and pooled: successes / trials, rate, 95% CI
  paired.csv                  same task + spot at L0 vs each version: flips, McNemar p
  thresholds.csv              logistic fit per task: error at 50% success, bootstrap 95% CI
  interventions.csv           what the robot added beyond the demo (follow log + frozen settings)
  robot_trials_merged.csv     every counted trial with its demo error, for anything else you want to plot
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "levels"))
from vlib import FILMED, VERSIONS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TASKS = ["pick_place", "stack2", "bowl_drop", "slide_path"]
TASK_NAMES = {"pick_place": "Pick & place", "stack2": "Stack", "bowl_drop": "Box drop", "slide_path": "Slide path"}
COLORS = {"pick_place": "#1f77b4", "stack2": "#9467bd", "bowl_drop": "#d62728", "slide_path": "#2ca02c"}
ORDER = ["xtion"] + list(VERSIONS)                 # report order: L0 then the ladder
CODES = {"OK": "success", "G": "grasp", "S": "slip", "P": "placement", "T": "tipped", "C": "collision",
         "F": "plan/controller", "E": "E-stop"}
PERC_STAGES = ["detection", "target detection", "segmentation", "tracking", "depth", "pose fit"]


# ------------------------------------------------------------------ stats ---
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p for b, c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def logistic_fit(x, y, lam=1e-2, iters=100):
    """P(success) = 1 / (1 + exp(-(b0 + b1 x))), small ridge so a perfect split stays finite."""
    X = np.c_[np.ones(len(x)), x]
    b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p)
        g = X.T @ (y - p) - lam * np.r_[0, b[1]]
        H = X.T @ (X * W[:, None]) + lam * np.diag([0, 1]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def x50(b):
    return -b[0] / b[1] if b[1] < -1e-9 else np.nan


def theil_sen(x, y):
    s = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)) if abs(x[j] - x[i]) > 1e-9]
    if not s:
        return np.nan, np.nan
    m = float(np.median(s))
    return m, float(np.median(np.asarray(y) - m * np.asarray(x)))


# ------------------------------------------------------------------- data ---
def read_csv(p):
    return list(csv.DictReader(open(p))) if Path(p).exists() else []


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_note(note):
    """'s3 OK', 's2 G missed by 1cm' -> (3, 'OK' / 'G'); spot None if the note has none."""
    m = re.match(r"\s*s(\d)\b\s*(\S+)?", note or "", re.I)
    if not m:
        return None, None
    code = (m.group(2) or "").upper().rstrip(".,;:")
    return int(m.group(1)), code if code in CODES else None


def version_of(row):
    lv = (row.get("level") or "").strip()
    if lv.upper() == "L0" or lv == "xtion":
        return "xtion"
    if lv in VERSIONS:
        return lv
    m = re.search(r"demos_degraded/([^/]+)/", row.get("demo", ""))
    return m.group(1) if m and m.group(1) in VERSIONS else None


def offline_error(off, task, version, recording):
    """The demo error the robot trial carried: target-offset error for the two-object tasks
    (that's what replay uses), final displacement error otherwise. L0 = 0 by definition."""
    if version == "xtion":
        return 0.0
    r = off.get((task, recording, version))
    if r is None or r.get("ok") not in ("True", "true", "1"):
        return np.nan
    if task in ("stack2", "bowl_drop") and np.isfinite(fnum(r.get("target_err_cm"))):
        return fnum(r["target_err_cm"])
    return fnum(r.get("pos_err_final_cm"))


def placement_errors(tr):
    """place_err_cm for every trial: logged end position vs the L0 goal at the same task + spot."""
    ref = {}
    for r in tr:
        if r["version"] == "xtion" and r["source"] == "robot" and np.isfinite(r["goal"][0]):
            ref.setdefault((r["task"], r["spot"]), []).append((r["goal"], r["start"]))
    missing = set()
    for r in tr:
        r["place_err_cm"] = np.nan
        if not np.isfinite(r["end"][0]):
            continue                                 # cube not re-found (in the box, off the table)
        k = (r["task"], r["spot"])
        if k not in ref:
            missing.add(k)
            continue
        g = np.mean([x[0] for x in ref[k]], 0)
        s0 = np.mean([x[1] for x in ref[k]], 0)
        if r["task"] in ("pick_place", "slide_path") and np.isfinite(r["start"][0]):
            g = g + (np.array(r["start"]) - s0)      # their goal moves with where the cube started
        r["place_err_cm"] = 100 * float(np.hypot(r["end"][0] - g[0], r["end"][1] - g[1]))
    return missing


# ---------------------------------------------------------------- figures ---
def fig_error_by_version(off_rows, out):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    xs = np.arange(len(VERSIONS))
    for k, task in enumerate(TASKS):
        med, lo, hi = [], [], []
        for v in VERSIONS:
            e = [fnum(r["pos_err_final_cm"]) for r in off_rows if r["task"] == task and r["version"] == v
                 and r["ok"] in ("True", "true", "1")]
            e = [x for x in e if np.isfinite(x)]
            med.append(np.median(e) if e else np.nan)
            lo.append(np.min(e) if e else np.nan)
            hi.append(np.max(e) if e else np.nan)
        x = xs + (k - 1.5) * 0.12
        med, lo, hi = map(np.array, (med, lo, hi))
        ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="o", color=COLORS[task], ms=4, capsize=2,
                    label=TASK_NAMES[task])
        levels = [VERSIONS[v][0] if v not in FILMED else v for v in VERSIONS]
        for lv in dict.fromkeys(levels):                       # join only one level's synthetic series
            i = [j for j, l in enumerate(levels) if l == lv]
            if len(i) > 1:
                ax.plot(x[i], med[i], "-", color=COLORS[task], lw=1, alpha=0.7)
    for j in range(1, len(VERSIONS)):                          # level boundaries
        if list(VERSIONS.values())[j][0] != list(VERSIONS.values())[j - 1][0]:
            ax.axvline(j - 0.5, color="0.85", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{v}\n{VERSIONS[v][0]}" for v in VERSIONS], fontsize=8)
    ax.set_ylabel("final position error vs L0 (cm)")
    ax.set_ylim(bottom=0)
    ax.set_title("Demo error by version (median, range over recordings; missing = perception failed)")
    ax.legend(frameon=False, ncol=4)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_error_by_version.png", dpi=160)
    plt.close(fig)


def fig_carryover(tr, out):
    fig, ax = plt.subplots(figsize=(7, 5))
    lines = []
    for task in TASKS:
        rows = [r for r in tr if r["task"] == task and np.isfinite(r["demo_err_cm"]) and np.isfinite(r["place_err_cm"])]
        if not rows:
            continue
        l0 = [r["place_err_cm"] for r in rows if r["version"] == "xtion"]
        if len(l0) >= 2:
            band = np.percentile(l0, 95)
            ax.axhspan(0, band, color=COLORS[task], alpha=0.06)
        x = np.array([r["demo_err_cm"] for r in rows])
        y = np.array([r["place_err_cm"] for r in rows])
        jit = np.random.default_rng(0).normal(0, 0.03, len(x))
        ax.scatter(x + jit, y, s=18, color=COLORS[task], alpha=0.8,
                   marker="o", label=TASK_NAMES[task], edgecolors="none")
        m, c = theil_sen(x, y)
        if np.isfinite(m) and x.max() > 0:
            xx = np.linspace(0, x.max(), 20)
            ax.plot(xx, m * xx + c, color=COLORS[task], lw=1)
            lines.append((task, m, c, len(x)))
    lim = ax.get_xlim()[1]
    ax.plot([0, lim], [0, lim], "k:", lw=0.8, label="all demo error reaches the cube")
    ax.set_xlabel("demo error (offline, cm)")
    ax.set_ylabel("robot placement error (cm)")
    ax.set_title("How much demo error carries over (shaded: L0 95th percentile per task)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_error_carryover.png", dpi=160)
    plt.close(fig)
    return lines


def fig_threshold(tr, out, boot=500):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows_out = []
    rng = np.random.default_rng(0)
    for task in TASKS:
        rows = [r for r in tr if r["task"] == task and np.isfinite(r["demo_err_cm"])]
        if len(rows) < 5:
            continue
        x = np.array([r["demo_err_cm"] for r in rows])
        y = np.array([r["success"] for r in rows], float)
        ax.scatter(x, y + rng.normal(0, 0.02, len(y)) + (TASKS.index(task) - 1.5) * 0.02,
                   s=14, color=COLORS[task], alpha=0.7, edgecolors="none")
        if y.min() == y.max():
            rows_out.append({"task": task, "n": len(x), "successes": int(y.sum()), "err_at_50pct_cm": "",
                             "ci_low": "", "ci_high": "", "note": "all trials the same outcome - no curve"})
            continue
        b = logistic_fit(x, y)
        xx = np.linspace(0, max(x.max(), 1) * 1.05, 200)
        ax.plot(xx, 1 / (1 + np.exp(-(b[0] + b[1] * xx))), color=COLORS[task], lw=1.5, label=TASK_NAMES[task])
        bs = []
        for _ in range(boot):
            i = rng.integers(0, len(x), len(x))
            if y[i].min() != y[i].max():
                bs.append(x50(logistic_fit(x[i], y[i])))
        bs = np.array([v for v in bs if np.isfinite(v)])
        t = x50(b)
        rows_out.append({"task": task, "n": len(x), "successes": int(y.sum()),
                         "err_at_50pct_cm": round(t, 2) if np.isfinite(t) else "",
                         "ci_low": round(np.percentile(bs, 2.5), 2) if len(bs) > 20 else "",
                         "ci_high": round(np.percentile(bs, 97.5), 2) if len(bs) > 20 else "",
                         "note": "" if np.isfinite(t) else "success doesn't fall with error"})
        if np.isfinite(t) and t < xx[-1]:
            ax.axvline(t, color=COLORS[task], ls="--", lw=0.8)
    ax.set_xlabel("demo error (offline, cm)")
    ax.set_ylabel("success")
    ax.set_yticks([0, 0.5, 1])
    ax.set_title("Where each task starts failing (dashed: 50% success)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_failure_threshold.png", dpi=160)
    plt.close(fig)
    return rows_out


def success_table(tr):
    rows = []
    for v in ORDER:
        for task in TASKS + ["all"]:
            sel = [r for r in tr if r["version"] == v and (task == "all" or r["task"] == task)]
            k, n = sum(r["success"] for r in sel), len(sel)
            p, lo, hi = wilson(k, n)
            rows.append({"version": v, "level": "L0" if v == "xtion" else VERSIONS[v][0], "task": task,
                         "successes": k, "trials": n, "rate": round(p, 3) if n else "",
                         "ci_low": round(lo, 3) if n else "", "ci_high": round(hi, 3) if n else ""})
    return rows


def fig_success(rows, out):
    pooled = [r for r in rows if r["task"] == "all" and r["trials"]]
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(pooled))
    p = np.array([r["rate"] for r in pooled], float)
    lo = np.array([r["ci_low"] for r in pooled], float)
    hi = np.array([r["ci_high"] for r in pooled], float)
    ax.bar(x, p, color=["#444" if r["version"] == "xtion" else "#7a9cc6" for r in pooled], width=0.65)
    ax.errorbar(x, p, yerr=[p - lo, hi - p], fmt="none", ecolor="k", capsize=3, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['version']}\n{r['level']}\nn={r['trials']}" for r in pooled], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("success rate (all tasks)")
    ax.set_title("Robot success by version, 95% Wilson intervals (perception failures count as failures)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_success_by_version.png", dpi=160)
    plt.close(fig)


def fig_stages(tr, out):
    cats = PERC_STAGES + [CODES[c] for c in ("G", "S", "P", "T", "C", "F", "E")] + ["failure, no code"]
    cmap = plt.get_cmap("tab20")
    vs = [v for v in ORDER if any(r["version"] == v for r in tr)]
    counts = np.zeros((len(vs), len(cats)))
    for i, v in enumerate(vs):
        for r in tr:
            if r["version"] != v or r["success"]:
                continue
            c = r["stage"]
            counts[i, cats.index(c) if c in cats else -1] += 1
    fig, ax = plt.subplots(figsize=(11, 4.5))
    bottom = np.zeros(len(vs))
    for j, c in enumerate(cats):
        if counts[:, j].any():
            ax.bar(np.arange(len(vs)), counts[:, j], bottom=bottom, color=cmap(j), label=c, width=0.65)
            bottom += counts[:, j]
    ax.set_xticks(np.arange(len(vs)))
    ax.set_xticklabels(vs, fontsize=8, rotation=45)
    ax.set_ylabel("failed trials")
    ax.set_title("Where it broke: perception stages, then robot failure codes")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out / "fig_failure_stages.png", dpi=160)
    plt.close(fig)


def paired(tr):
    """L0 outcome at a task + spot (success only if every L0 repeat there succeeded) vs each
    version's trial at the same task + spot."""
    l0 = {}
    for r in tr:
        if r["version"] == "xtion" and r["spot"]:
            l0.setdefault((r["task"], r["spot"]), []).append(r["success"])
    out = []
    for v in VERSIONS:
        ss = sf = fs = ff = 0
        for r in tr:
            if r["version"] != v or (r["task"], r["spot"]) not in l0:
                continue
            base = all(l0[(r["task"], r["spot"])])
            if base and r["success"]:
                ss += 1
            elif base:
                sf += 1
            elif r["success"]:
                fs += 1
            else:
                ff += 1
        out.append({"version": v, "level": VERSIONS[v][0], "pairs": ss + sf + fs + ff, "both_success": ss,
                    "L0_success_version_fail": sf, "L0_fail_version_success": fs, "both_fail": ff,
                    "mcnemar_p": round(mcnemar_exact(sf, fs), 4)})
    return out


def interventions(robot_dir):
    rows = []
    env = robot_dir / "trial_env.sh"
    if env.exists():
        for ln in env.read_text().splitlines():
            for k, v in re.findall(r"(\w+)=(\"[^\"]*\"|\S+)", ln.split("#")[0]):
                rows.append({"what": k, "value": v.strip('"'), "source": "trial_env.sh (frozen)"})
    log = robot_dir / "follow_log.jsonl"
    if log.exists():
        plans = []
        for ln in log.read_text().splitlines():
            try:
                e = json.loads(ln)
            except json.JSONDecodeError:
                continue
            for p in e.get("plans", []):
                plans.append(p)
        for k in ("err_cm_max", "err_cm_mean", "err_deg_max", "smooth_mm", "smooth_deg", "end_raised_mm",
                  "stop_short_mm", "release_off_mm", "k"):
            vals = [fnum(p[k]) for p in plans if k in p]
            vals = [x for x in vals if np.isfinite(x)]
            if vals:
                rows.append({"what": k, "value": f"median {np.median(vals):.3g}, max {np.max(vals):.3g} (n={len(vals)})",
                             "source": "follow_log.jsonl (per plan)"})
        fl = [p for p in plans if "floored" in p]
        if fl:
            rows.append({"what": "end floored above the block", "value": f"{sum(fnum(p['floored']) > 0 for p in fl)} of {len(fl)} plans",
                         "source": "follow_log.jsonl"})
        yo = [p for p in plans if "yaw_only" in p]
        if yo:
            rows.append({"what": "fell back to yaw-only", "value": f"{sum(bool(p['yaw_only']) for p in yo)} of {len(yo)} plans",
                         "source": "follow_log.jsonl"})
    return rows


def write(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--robot", default="results/robot", help="folder with trials.csv / follow_log.jsonl")
    ap.add_argument("--since", help="ignore trials logged before this time, e.g. '2026-11-18 00:00'")
    a = ap.parse_args()
    out = Path(a.results)
    robot = Path(a.robot)
    off_rows = read_csv(out / "offline_scores.csv")
    off = {(r["task"], r["run"], r["version"]): r for r in off_rows}
    plan = read_csv(out / "trial_plan.csv")
    raw = read_csv(robot / "trials.csv")
    if not off_rows:
        print("no results/offline_scores.csv - run analysis/score_offline.py first")
    if off_rows:
        fig_error_by_version(off_rows, out)

    tr, skipped = [], 0
    for r in raw:
        if a.since and r.get("time", "") < a.since:
            skipped += 1
            continue
        spot, code = parse_note(r.get("note", ""))
        v = version_of(r)
        if spot is None or v is None or r.get("task") not in TASKS:
            skipped += 1
            continue
        rec = re.search(r"(run\d+)", r.get("demo", ""))
        rec = rec.group(1) if rec else "run01"
        ok = r.get("success") in ("1", "True", "true", "y")
        stage = "success" if ok else (CODES.get(code, "failure, no code") if code != "OK" else "failure, no code")
        tr.append({"task": r["task"], "version": v, "level": "L0" if v == "xtion" else VERSIONS[v][0],
                   "spot": spot, "recording": rec, "success": int(ok), "code": code or "", "stage": stage,
                   "followed_err_cm": fnum(r.get("err_xy_cm")), "err_z_cm": fnum(r.get("err_z_cm")),
                   "start": (fnum(r.get("cube_x")), fnum(r.get("cube_y"))),
                   "goal": (fnum(r.get("goal_x")), fnum(r.get("goal_y"))),
                   "end": (fnum(r.get("end_x")), fnum(r.get("end_y"))),
                   "demo_err_cm": offline_error(off, r["task"], v, rec), "time": r.get("time", ""), "source": "robot"})
    for p in plan:                                   # perception failures never reached the arm
        if p["status"] != "ok":
            st = p["status"].replace("perception failed: ", "")
            tr.append({"task": p["task"], "version": p["version"], "level": p["level"], "spot": int(p["spot"]),
                       "recording": p["recording"], "success": 0, "code": "", "stage": st, "followed_err_cm": np.nan,
                       "start": (np.nan, np.nan), "goal": (np.nan, np.nan), "end": (np.nan, np.nan),
                       "err_z_cm": np.nan, "demo_err_cm": np.nan, "time": "", "source": "plan (perception failed)"})
    print(f"{len(raw)} rows in trials.csv: {len(raw) - skipped} counted, {skipped} skipped (no spot in the note, "
          f"unknown level, or before --since); {sum(p['status'] != 'ok' for p in plan)} perception failures from the plan")
    if plan:
        want = {(p["task"], p["version"], int(p["spot"])) for p in plan if p["status"] == "ok"}
        have = {(r["task"], r["version"], r["spot"]) for r in tr if r["source"] == "robot"}
        left = want - have
        if left:
            print(f"  {len(left)} planned degraded trials not logged yet")
        dup = {}
        for r in tr:
            if r["source"] == "robot" and r["version"] != "xtion":
                dup[(r["task"], r["version"], r["spot"])] = dup.get((r["task"], r["version"], r["spot"]), 0) + 1
        dups = [k for k, n in dup.items() if n > 1]
        if dups:
            print(f"  !! {len(dups)} degraded trials logged more than once (e.g. {dups[0]}): all are counted - "
                  "delete the extra rows from trials.csv if they were redos of a broken setup")
    if not tr:
        print("no robot trials yet - only fig_error_by_version.png written")
        return
    no_ref = placement_errors(tr)
    if no_ref:
        print(f"  !! no L0 trial at {', '.join(f'{t} s{s}' for t, s in sorted(no_ref))}: "
              "those trials have no placement error (run L0 there, with the spot in the note)")
    for r in tr:                                     # flatten the positions for the csv
        for k in ("start", "goal", "end"):
            r[k + "_x"], r[k + "_y"] = r.pop(k)
    write(out / "robot_trials_merged.csv", tr)
    lines = fig_carryover(tr, out)
    for task, m, c, n in lines:
        print(f"  carry-over {task:10s}: placement error = {m:.2f} x demo error + {c:.2f} cm  (n={n}, Theil-Sen)")
    thr = fig_threshold(tr, out)
    write(out / "thresholds.csv", thr)
    st = success_table(tr)
    write(out / "success_by_version.csv", st)
    fig_success(st, out)
    fig_stages(tr, out)
    pr = paired(tr)
    write(out / "paired.csv", pr)
    iv = interventions(robot)
    write(out / "interventions.csv", iv)
    print(f"{'version':8s} {'level':5s} {'success (all tasks)':>20s}   flips L0->fail  McNemar p")
    for r in st:
        if r["task"] != "all" or not r["trials"]:
            continue
        p = next((x for x in pr if x["version"] == r["version"]), None)
        print(f"{r['version']:8s} {r['level']:5s} {r['successes']:>3d}/{r['trials']:<3d} "
              f"{100 * r['rate']:5.0f}% [{100 * r['ci_low']:3.0f}-{100 * r['ci_high']:3.0f}]"
              + (f"   {p['L0_success_version_fail']:>5d} of {p['pairs']:<3d}   {p['mcnemar_p']:.3f}" if p else ""))
    print(f"-> {out}/fig_*.png, success_by_version.csv, paired.csv, thresholds.csv, interventions.csv")


if __name__ == "__main__":
    main()
