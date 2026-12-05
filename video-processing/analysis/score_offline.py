#!/usr/bin/env python3
"""Score every version of every run against the same run's L0 trajectory (dataset A).

What is compared is what replay.py uses: the object's motion RELATIVE TO ITS START
(each camera sees different faces of the cube, so the absolute "object position" -
the middle of the tracked points - differs between cameras by a few cm; the motion
doesn't), and for stack2 / bowl_drop the cube's final offset to the target.

  pos_err_mean_cm   mean over the L0 frames of |motion(version) - motion(L0)| at the same
                    time (the version's last pose is held if it ends earlier)
  pos_err_final_cm  |total displacement(version) - total displacement(L0)|, each its own end
  rot_err_max_deg   largest difference in the cube's rotation since its start
  rot_err_final_deg the same at each one's end
  target_err_cm     stack2 / bowl_drop: |end-minus-target(version) - end-minus-target(L0)|, x-y
  path_ratio        path length / L0 path length (jitter makes paths longer)
  ok, fail_stage    no trajectory -> where it broke: detection, segmentation, tracking,
                    depth, pose fit (from perception/<version>/FAILED.txt), or not run

Usage (Mac, from video-processing/):
  python3 analysis/score_offline.py            # -> results/offline_scores.csv + results/fig_offline_*.png
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "levels"))
sys.path.insert(0, str(HERE.parent / "perception"))
from vlib import VERSIONS  # noqa: E402
from run_all import TASKS  # noqa: E402


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def load(pdir):
    if not (pdir / "trajectory.npz").exists():
        return None
    d = np.load(pdir / "trajectory.npz")
    y = yaml.safe_load((pdir / "trajectory.yaml").read_text())
    return d["T_base"], d["T_rel"], d["times"], y


def fail_stage(pdir):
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


def compare(ref, ver):
    T0, R0, t0, y0 = ref
    Tv, Rv, tv, yv = ver
    d0 = T0[:, :3, 3] - T0[0, :3, 3]
    dv = Tv[:, :3, 3] - Tv[0, :3, 3]
    dv_at = np.stack([np.interp(t0, tv, dv[:, j]) for j in range(3)], 1)   # holds the end past tv[-1]
    idx = np.clip(np.searchsorted(tv, t0), 0, len(tv) - 1)
    rot = [rot_deg(R0[i, :3, :3].T @ Rv[j, :3, :3]) for i, j in enumerate(idx)]
    row = {
        "pos_err_mean_cm": 100 * float(np.linalg.norm(dv_at - d0, axis=1).mean()),
        "pos_err_final_cm": 100 * float(np.linalg.norm(np.array(yv["displacement_m"]) - np.array(y0["displacement_m"]))),
        "rot_err_max_deg": float(max(rot)),
        "rot_err_final_deg": rot_deg(R0[-1, :3, :3].T @ Rv[-1, :3, :3]),
        "path_ratio": float(yv["path_length_m"] / max(y0["path_length_m"], 1e-6)),
        "duration_ratio": float(yv["duration_s"] / max(y0["duration_s"], 1e-6)),
        "start_offset_cm": 100 * float(np.linalg.norm(np.array(yv["start_base_m"]) - np.array(y0["start_base_m"]))),
    }
    if "end_minus_target_m" in y0 and "end_minus_target_m" in yv:
        e0, ev = np.array(y0["end_minus_target_m"][:2]), np.array(yv["end_minus_target_m"][:2])
        row["target_err_cm"] = 100 * float(np.linalg.norm(ev - e0))
    elif "end_minus_target_m" in y0:
        row["target_err_cm"] = None                # the version didn't find the target
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}


def plots(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(VERSIONS)
    labels = [f"{n}\n{VERSIONS[n][0]}" for n in names]
    for metric, title in [("pos_err_final_cm", "Final displacement error vs L0 (cm)"),
                          ("pos_err_mean_cm", "Mean path error vs L0 (cm)"),
                          ("target_err_cm", "Final offset-to-target error vs L0 (cm)")]:
        fig, ax = plt.subplots(figsize=(13, 4.5))
        for k, task in enumerate(sorted(TASKS)):
            med, lo, hi, xs = [], [], [], []
            for i, n in enumerate(names):
                v = [r[metric] for r in rows if r["task"] == task and r["version"] == n and r["ok"]
                     and r.get(metric) is not None]
                if v:
                    xs.append(i + (k - 1.5) * 0.12)
                    med.append(np.median(v))
                    lo.append(np.median(v) - min(v))
                    hi.append(max(v) - np.median(v))
            if xs:
                ax.errorbar(xs, med, yerr=[lo, hi], fmt="o", ms=4, capsize=2, lw=1, label=task)   # versions are categories: no lines between them
        ax.set_xticks(range(len(names)), labels, fontsize=8)
        ax.set_ylabel("cm")
        ax.set_title(title + " - median over the runs, whiskers = min-max")
        ax.grid(axis="y", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"fig_offline_{metric.replace('_cm', '')}.png", dpi=130)
        plt.close(fig)
    stages = ["detection", "segmentation", "tracking", "depth", "pose fit", "not run"]
    fig, ax = plt.subplots(figsize=(13, 3.5))
    bottom = np.zeros(len(names))
    for st in stages:
        c = np.array([sum(1 for r in rows if r["version"] == n and not r["ok"] and r["fail_stage"] == st) for n in names])
        if c.any():
            ax.bar(range(len(names)), c, bottom=bottom, label=st)
            bottom += c
    ax.set_xticks(range(len(names)), labels, fontsize=8)
    ax.set_ylabel("runs without a trajectory")
    ax.set_title("Where perception failed, per version (all tasks)")
    if bottom.any():
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_offline_failures.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    rows = []
    for task in sorted(TASKS):
        for run in sorted((Path(a.runs) / task).glob("run*")):
            ref = load(run / "perception" / "xtion")
            if ref is None:
                print(f"{task}/{run.name}: no L0 trajectory - skipped")
                continue
            for n in VERSIONS:
                pdir = run / "perception" / n
                ver = load(pdir)
                row = {"task": task, "run": run.name, "version": n, "level": VERSIONS[n][0], "ok": ver is not None,
                       "fail_stage": "" if ver is not None else fail_stage(pdir)}
                if ver is not None:
                    row.update(compare(ref, ver))
                rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = out / "offline_scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    plots(rows, out)
    print(f"{len(rows)} rows -> {path}")
    print(f"{'version':8s} {'level':5s} {'ok':>7s} {'final cm (median)':>18s} {'target cm':>10s}")
    for n in VERSIONS:
        rs = [r for r in rows if r["version"] == n]
        ok = [r for r in rs if r["ok"]]
        fin = np.median([r["pos_err_final_cm"] for r in ok]) if ok else float("nan")
        tg = [r["target_err_cm"] for r in ok if r.get("target_err_cm") is not None]
        print(f"{n:8s} {VERSIONS[n][0]:5s} {len(ok):3d}/{len(rs):<3d} {fin:18.2f} "
              f"{(np.median(tg) if tg else float('nan')):10.2f}")
    print(f"figures: {out}/fig_offline_*.png")


if __name__ == "__main__":
    main()
