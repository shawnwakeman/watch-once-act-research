#!/usr/bin/env python3
"""The degraded robot trials: which to run, in what order, and the demos to copy to the lab PC.

Every version of the recording the robot replays for each task (default: pick_place run05,
bowl_drop run02, slide_path run01, stack2 run04), from taped spots 1, 3, 5:
16 versions x 4 tasks x 3 spots = 192 trials.

Order: three rounds, one per spot (1, then 3, then 5). Each round runs every task once as a
block (4 scene setups per round), and inside a block the 16 versions are shuffled with a
fixed seed, so drift during a session spreads over every version instead of looking like a
difference between them. Stopping at the end of any round leaves a balanced set: every
version of every task, from the same spots.

A version whose perception failed for that recording (no trajectory, or for stack2 /
bowl_drop no target found) never reaches the arm: its trials are listed as perception
failures, to log as failures without running.

Usage (Mac, from video-processing/, after perception has run on every version):
  python3 analysis/pick_trials.py --seed 1          (recordings and spots 1,3,5 by default)
      -> results/trial_plan.csv and results/trial_plan.txt (a checklist with one command per trial)
  python3 analysis/pick_trials.py --export ../demos_degraded
      -> demos_degraded/<version>/<task>/<run>/trajectory.yaml + .npz (+ the plan), for the lab PC
--with-td adds the real-depth arm (levels/true_depth.py): shake/res/crf/occ with the Xtion's depth,
and mac/ipad/phone with the Xtion's depth rendered into their view: 15 more versions x 4 tasks x
3 spots = 180 trials, shuffled in with the others so session drift can't look like a depth effect.
--by-task instead keeps all of a task's trials together (one setup per task, but stopping
early leaves whole tasks undone).
Remaking the plan later (--force, e.g. to add --with-td) is safe: run_trials.py skips every trial
already in trials.csv (matched by task + version + spot), so only the order of what's left changes.
"""
import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "levels"))
sys.path.insert(0, str(HERE))
from vlib import VERSIONS  # noqa: E402
from score_offline import fail_stage  # noqa: E402

TASKS = ["pick_place", "stack2", "bowl_drop", "slide_path"]
NEEDS_TARGET = {"stack2", "bowl_drop"}
SECONDS_PER_TRIAL = 100
DEFAULT_RECORDINGS = "pick_place=run05,bowl_drop=run02,slide_path=run01,stack2=run04"


def recordings(arg):
    """'run01' -> that run for every task; 'task=run,...' -> per task."""
    if "=" not in arg:
        return {t: arg for t in TASKS}
    m = dict(kv.split("=") for kv in arg.split(","))
    missing = [t for t in TASKS if t not in m]
    if missing:
        raise SystemExit(f"--recording has no run for {', '.join(missing)}")
    return m


def status(run, version, task):
    """'ok', or why this version can't go on the robot."""
    pdir = run / "perception" / version
    if (pdir / "trajectory.npz").exists() and (pdir / "trajectory.yaml").exists():
        if task in NEEDS_TARGET:
            y = yaml.safe_load((pdir / "trajectory.yaml").read_text())
            if "end_minus_target_m" not in y:
                return "perception failed: target detection"
        return "ok"
    st = fail_stage(pdir)
    return "not run yet" if st == "not run" else f"perception failed: {st}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--recording", default=DEFAULT_RECORDINGS,
                    help="the recording the robot replays: one for every task (run01) or per task "
                         "(task=run,...). Default: " + DEFAULT_RECORDINGS)
    ap.add_argument("--spots", default="1,3,5")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--by-task", action="store_true", help="keep each task's trials together")
    ap.add_argument("--with-td", action="store_true", help="add the real-depth versions (X_td, 15 of them)")
    ap.add_argument("--export", help="copy every runnable version's trajectory here (the plan must exist)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing plan")
    a = ap.parse_args()
    out = Path(a.out)
    plan_csv, plan_txt = out / "trial_plan.csv", out / "trial_plan.txt"

    if a.export:
        if not plan_csv.exists():
            raise SystemExit(f"make the plan first: no {plan_csv}")
        rows = list(csv.DictReader(open(plan_csv)))
        dest = Path(a.export)
        done = set()
        for r in rows:
            if r["status"] != "ok" or (r["version"], r["task"]) in done:
                continue
            src = Path(a.runs) / r["task"] / r["recording"] / "perception" / r["version"]
            d = dest / r["version"] / r["task"] / r["recording"]
            d.mkdir(parents=True, exist_ok=True)
            for f in ("trajectory.yaml", "trajectory.npz"):
                shutil.copy2(src / f, d / f)
            done.add((r["version"], r["task"]))
        shutil.copy2(plan_csv, dest / "trial_plan.csv")
        shutil.copy2(plan_txt, dest / "trial_plan.txt")
        print(f"{len(done)} demos -> {dest}/<version>/<task>/<run>/  (+ trial_plan.csv/.txt)")
        print(f"Copy to the lab PC with the same rsync pull as demos_l0, into shawn_scripts/{dest.name}/")
        return

    if plan_csv.exists() and not a.force:
        raise SystemExit(f"{plan_csv} already exists - the plan is made once (--force to remake it "
                         "before any degraded trial has been run)")
    spots = [int(s) for s in a.spots.split(",")]
    versions = [v for v in VERSIONS]               # the 16 degraded versions (L0 is not in VERSIONS)
    level = {v: VERSIONS[v][0] for v in versions}
    if a.with_td:                                  # the real-depth twins of the Xtion-based edits
        for v in VERSIONS:
            if v != "l1":                          # l1_td = L0's video re-encoded: offline noise floor only
                versions.append(f"{v}_td")
                level[f"{v}_td"] = VERSIONS[v][0] + "td"
    trials, missing = [], []
    recs = recordings(a.recording)
    for task in TASKS:
        run = Path(a.runs) / task / recs[task]
        if not run.is_dir():
            raise SystemExit(f"no {run}")
        for v in versions:
            st = status(run, v, task)
            if st == "not run yet":
                missing.append(f"{task}/{v}")
            for s in spots:
                trials.append({"task": task, "version": v, "level": level[v], "spot": s, "status": st,
                               "recording": recs[task]})
    if missing:
        raise SystemExit(f"perception hasn't run for {len(missing)} task/version pairs (e.g. {', '.join(missing[:6])}) "
                         "- run perception/run_all.py --source all first (and levels/true_depth.py for _td)")
    rng = random.Random(a.seed)
    if a.by_task:
        order = []
        tasks = TASKS[:]
        rng.shuffle(tasks)
        for t in tasks:
            block = [r for r in trials if r["task"] == t]
            rng.shuffle(block)
            order += block
    else:                                         # a round per spot; inside it, one block per task
        order = []
        for sp in spots:
            tasks = TASKS[:]
            rng.shuffle(tasks)
            for t in tasks:
                block = [r for r in trials if r["spot"] == sp and r["task"] == t]
                rng.shuffle(block)
                order += block
    out.mkdir(exist_ok=True)
    n = 0
    lines = []
    cur_spot = cur_task = None
    for r in order:
        if r["status"] == "ok":
            if not a.by_task and r["spot"] != cur_spot:
                cur_spot, cur_task = r["spot"], None
                lines += ["", f"==== ROUND: spot {cur_spot}  (if time runs out, stop at the end of a round)"]
            if r["task"] != cur_task:
                cur_task = r["task"]
                lines.append(f"  -- {cur_task}: set up its scene")
        demo = f"demos_degraded/{r['version']}/{r['task']}/{r['recording']}"
        if r["status"] == "ok":
            n += 1
            r["order"] = n
            r["command"] = f"python3 replay.py {r['task']} {demo} --level {r['version']}"
            r["note"] = f"s{r['spot']} <code>"
            lines.append(f"[ ] {n:3d}  {r['task']:10s} {r['version']:7s} spot {r['spot']}   {r['command']}    note: s{r['spot']} ...")
        else:
            r["order"], r["command"], r["note"] = "", "", ""
    fails = [r for r in order if r["status"] != "ok"]
    with open(plan_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["order", "task", "version", "level", "spot", "recording", "status", "command", "note"])
        w.writeheader()
        w.writerows([r for r in order if r["status"] == "ok"] + fails)
    head = [f"Degraded trials, seed {a.seed}{', by task' if a.by_task else ''}: {n} to run "
            f"(~{n * SECONDS_PER_TRIAL / 3600:.1f} h at {SECONDS_PER_TRIAL} s), {len(fails)} perception failures (not run).",
            "Before each: cube on the spot, square to the table edge. Note = spot + code (G S P T C F E or OK), e.g. 's1 OK'.",
            ""]
    tail = ["", "Perception failures - nothing to run, already counted as failures:"] + \
           sorted({f"  {r['task']:10s} {r['version']:7s} {r['status']}" for r in fails})
    plan_txt.write_text("\n".join(head + lines + tail) + "\n")
    print("\n".join(head[:1]))
    by_v = {}
    for r in fails:
        by_v.setdefault(r["version"], set()).add(r["task"])
    for v, ts in by_v.items():
        print(f"  {v:7s} perception failed for: {', '.join(sorted(ts))}")
    print(f"-> {plan_csv}, {plan_txt}\nNext: python3 analysis/pick_trials.py --export ../demos_degraded")


if __name__ == "__main__":
    main()
