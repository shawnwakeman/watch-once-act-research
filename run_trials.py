#!/usr/bin/env python3
"""Run the degraded trials in plan order, with pause and resume across sessions.

Reads demos_degraded/trial_plan.csv and runs replay.py for each trial in order, exactly as
the plan's commands would (same replay.py, same settings; --level only labels the row).
Progress is read from trials.csv itself: a trial counts as done once its row is there
(level + task + spot), so stopping at any point and starting again picks up at the next
trial - nothing else to keep in sync.

At replay's prompts:
  "Follow the demo ...? [y/N]"  -> y to move (gamepad RB = E-stop)
  "success? [y/n]"              -> same criteria as the L0 trials
  "note"                        -> just the code (Enter = OK on a success); the spot is added
                                   for you. Codes: OK G S P T C F E (see CODES below), extra
                                   words after the code are kept, e.g. "C hit the box rim".
After each trial: Enter = next, v = void it (setup mistake: the row moves to
trials_void.csv and the same trial runs again), p = pause.
If replay ends without logging (you answered no, it refused to plan, it crashed):
r = retry, f = log it as F, e = log it as E, p = pause.

Usage (lab PC, inside the container, in the folder with replay.py; driver, camera,
publish_calibration.py and RViz running):
  python3 run_trials.py              # L0 calibration check, then the next trial not yet logged
  python3 run_trials.py --no-check   # skip the calibration check
  python3 run_trials.py --status     # progress and successes so far; moves nothing
  python3 run_trials.py --undo 3     # take back the last 3 logged degraded trials (they run again)
  python3 run_trials.py --plan demos_degraded/trial_plan_combos.csv --no-check
                                     # the combination set; its first round is the L0 anchor trials
  python3 run_trials.py --final      # write trials_final.csv (cleaned, flagged) from trials.csv and stop
A plan may list the same trial twice (e.g. two L0 anchors at slide_path spot 5): each one runs.
A plan row with a 'replaces' time is a redo: once it is logged, the row it replaces moves to
trials_void.csv (with the reason), so trials.csv keeps one row per trial.
When a plan is finished, trials_final.csv is written: trials.csv with the cleaning and flags of the
analysis plan applied (trials.csv itself stays the raw log).
Before each trial it shows where the L0 trials had the cube for that task + spot; replay's
'cube top (color+depth)' line should match it within ~2 cm before you answer y.
"""
import argparse
import collections
import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODES = {"OK": "success", "G": "missed the grasp", "S": "slipped / dropped while carrying",
         "P": "wrong place / missed the target", "T": "tipped over",
         "C": "hit something (box rim, grey cube, table)", "F": "refused to plan / controller failed",
         "E": "you pressed the e-stop"}
REPLAY_HEADER = ["time", "level", "task", "demo", "mode", "success", "err_xy_cm", "err_z_cm",
                 "cube_x", "cube_y", "cube_z", "goal_x", "goal_y", "goal_z",
                 "end_x", "end_y", "end_z", "note"]
WATCH = {   # from the offline check of where each demo makes the arm go
    ("bowl_drop", "crf45"): "aims down INTO the box (no release found in this video) - watch the walls. "
                            "replay may warn this demo wasn't cut at a release: expected, carry on",
    ("bowl_drop", "shake2"): "reaches low and close to the robot's base",
    ("bowl_drop", "res160"): "reaches low and close to the robot's base",
    ("bowl_drop", "mac"): "ends near the box rim",
    ("bowl_drop", "phone"): "ends near the box rim",
    ("bowl_drop", "ipad"): "ends near the box rim",
    ("stack2", "shake3"): "wrong target in this demo: expect the cube set down on bare table",
    ("stack2", "res80"): "wrong target in this demo: expect the cube set down on bare table",
    ("stack2", "crf35"): "wrong target in this demo: expect the cube set down on bare table",
    ("stack2", "crf45"): "wrong target in this demo: expect the cube set down on bare table",
}
SCENE = {"pick_place": "nothing extra on the table",
         "stack2": "grey cube in its place",
         "bowl_drop": "box in its place",
         "slide_path": "tape path in place"}
NOTE_RE = re.compile(r"^\s*s(\d+)\b\s*(.*)$", re.I)
L0_NOTE_RE = re.compile(r"^\W*\d+-(\d+)-\d+")     # the L0 trials' notes: task-spot-repeat, e.g. 3-1-2
SPOT_TOL_M = 0.02                                   # cube further than this from L0's spot: warn
ANCHOR = "L0anchor"                                 # L0 demos replayed again as part of a plan
# The L0 trials' spot labels that differ from the tape: slide_path tape 3 was logged as L0 spot 4
# (and tape 4 as 3), so the reference for tape spot 3 comes from L0's "4" rows.
L0_LABEL = {("slide_path", 3): 4, ("slide_path", 4): 3}
REF_MIN = 3                                         # earlier plan trials needed to use them as a spot's reference
# trials_final.csv: the cleaning decided in the analysis plan (rows by their logged time)
NOTE_FIX = {"2026-12-05 03:11:02": "s5 F"}          # pasted text in the note; the trial itself was an F
END_GLITCH = {"2026-11-18 00:33:34": "end equal to start (tracking glitch); outcome from the note",
              "2026-12-05 01:26:49": "end equal to start (tracking glitch); outcome from the note",
              "2026-12-05 02:44:11": "end equal to start (tracking glitch); outcome from the note"}
EXCLUDE_LEVEL = {"mac_td": "real-depth comparison: Xtion depth rendered into the Mac's view is broken "
                           "(opposite-side viewpoint)"}
OFF_SPOT_M = 0.03                                   # trials_final.csv flags starts further than this
SECONDS_PER_TRIAL = 100


# ------------------------------------------------------------------ small helpers ---
def ask(prompt, choices, default=None):
    """Ask until the answer is one of choices ('' = Enter)."""
    while True:
        try:
            ans = input(prompt).strip().lower()
        except EOFError:
            ans = "p"
        if ans == "" and default is not None:
            return default
        if ans in choices:
            return ans
        print(f"    please answer one of: {', '.join(c or 'Enter' for c in choices)}")


def ask_code():
    print("    codes: " + "   ".join(f"{k} = {v}" for k, v in CODES.items() if k != "OK"))
    while True:
        c = input("    failure code: ").strip().upper()
        if c in CODES and c != "OK":
            return c


def read_trials(path):
    if not path.exists():
        return list(REPLAY_HEADER), []
    rows = [r for r in csv.reader(open(path, newline="")) if r]
    if not rows:
        return list(REPLAY_HEADER), []
    header = rows[0]
    return header, [r + [""] * (len(header) - len(r)) for r in rows[1:]]


def ensure_newline(path):
    """replay.py appends its row to trials.csv; if the file doesn't end in a newline, that row merges
    into the last one. Add the newline first."""
    if path.exists() and path.stat().st_size:
        with open(path, "rb+") as f:
            f.seek(-1, 2)
            if f.read(1) not in (b"\n", b"\r"):
                f.write(b"\n")


def write_csv(path, header, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def is_degraded(row, ix):
    """A row logged by a plan: a degraded demo, or an L0 anchor (not the original L0 trials)."""
    return (row[ix["demo"]].replace("\\", "/").lstrip("./").startswith("demos_degraded/")
            or row[ix["level"]] == ANCHOR)


def done_keys(header, rows):
    """How many times each (task, level, spot) is in trials.csv (plan trials only), and the rows'
    logged times per key."""
    ix = {k: i for i, k in enumerate(header)}
    done, odd, times = collections.Counter(), [], collections.defaultdict(set)
    for r in rows:
        if not is_degraded(r, ix):
            continue
        m = NOTE_RE.match(r[ix["note"]])
        if m:
            k = (r[ix["task"]], r[ix["level"]], int(m.group(1)))
            done[k] += 1
            times[k].add(r[ix["time"]].strip() if "time" in ix else "")
        else:
            odd.append(r)
    return done, odd, times


def split_plan(plan, done, times):
    """(finished, still to run), in plan order. A trial listed twice needs two logged rows; a redo
    (a 'replaces' time) is finished once the row it replaces is gone and a new one is logged."""
    used, fin, todo = collections.Counter(), [], []
    for p in plan:
        k = key(p)
        old = (p.get("replaces") or "").strip()
        if old:
            (fin if k in times and old not in times[k] else todo).append(p)
        elif used[k] < done[k]:
            used[k] += 1
            fin.append(p)
        else:
            todo.append(p)
    return fin, todo


def round_of(p):
    return p.get("round") or f"spot {p['spot']}"


def l0_spots(header, rows):
    """Mean cube position (x, y) of the L0 trials per (task, spot) - where each spot really is."""
    ix = {k: i for i, k in enumerate(header)}
    if "cube_x" not in ix or "cube_y" not in ix:
        return {}
    pts = {}
    for r in rows:
        if r[ix["level"]] != "L0":
            continue
        m = L0_NOTE_RE.match(r[ix["note"]]) or NOTE_RE.match(r[ix["note"]])
        try:
            xy = (float(r[ix["cube_x"]]), float(r[ix["cube_y"]]))
        except ValueError:
            continue
        if m:
            pts.setdefault((r[ix["task"]], int(m.group(1))), []).append(xy)
    return {k: (sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v)) for k, v in pts.items()}


def spot_refs(header, rows, skip=()):
    """Where each (task, spot) really is: the median start of the earlier plan trials there (rows
    whose time is in skip left out, e.g. the rows the redos replace); with fewer than REF_MIN of
    those, the L0 trials' mean (with the L0 label fix). -> {(task, spot): (x, y, source)}"""
    ix = {k: i for i, k in enumerate(header)}
    if "cube_x" not in ix or "cube_y" not in ix:
        return {}
    pts = collections.defaultdict(list)
    for r in rows:
        if not is_degraded(r, ix) or r[ix["time"]].strip() in skip:
            continue
        m = NOTE_RE.match(r[ix["note"]])
        try:
            xy = (float(r[ix["cube_x"]]), float(r[ix["cube_y"]]))
        except ValueError:
            continue
        if m:
            pts[(r[ix["task"]], int(m.group(1)))].append(xy)
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
    refs = {k: (med([x for x, _ in v]), med([y for _, y in v]), "earlier trials")
            for k, v in pts.items() if len(v) >= REF_MIN}
    l0 = l0_spots(header, rows)
    for (task, label), xy in l0.items():
        tape = next((t for (tk, t), lb in L0_LABEL.items() if tk == task and lb == label), label)
        refs.setdefault((task, tape), (xy[0], xy[1], "L0"))
    return refs


def retire(trials_path, void_path, p):
    """After a redo is logged: move the row it replaces from trials.csv to trials_void.csv."""
    old = (p.get("replaces") or "").strip()
    if not old:
        return
    header, data = read_trials(trials_path)
    ix = {k: i for i, k in enumerate(header)}
    hit = [i for i, r in enumerate(data) if r[ix["time"]].strip() == old and r[ix["task"]] == p["task"]
           and r[ix["level"]] == p["version"]]
    if not hit:
        return
    why = "replaced by a lab-day redo: " + (p.get("why") or "")
    vh, vrows = read_trials(void_path) if void_path.exists() else (header + ["void_reason"], [])
    write_csv(void_path, vh, vrows + [data[i] + [why] for i in hit])
    write_csv(trials_path, header, [r for i, r in enumerate(data) if i not in set(hit)])
    print(f"    the {old} run moved to trials_void.csv ({why})")


def key(p):
    return p["task"], p["version"], int(p["spot"])


def demo_of(p):
    return p.get("demo") or f"demos_degraded/{p['version']}/{p['task']}/{p['recording']}"


def normalize(note, success, spot):
    """Whatever was typed -> 'sN CODE extra', asking for a code when it's missing."""
    m = NOTE_RE.match(note or "")
    rest = (m.group(2) if m else (note or "")).strip()
    words = rest.split(maxsplit=1)
    code = words[0].upper().rstrip(".,;:") if words else ""
    extra = words[1] if len(words) > 1 else ""
    if code not in CODES:
        code, extra = "", rest
    if success and code not in ("", "OK"):
        print(f"    you answered success, but the note's code is {code} ({CODES[code]})")
        success = ask("    was it a success? [y/n] ", ["y", "n"]) == "y"
        if success:
            code = "OK"
    if not success and code in ("", "OK"):
        code = ask_code()
    if success:
        code = "OK"
    return f"s{spot} {code} {extra}".strip(), success


def run_replay(argv):
    """replay.py in the foreground. Ctrl-C reaches replay; this script just waits for it."""
    old = signal.signal(signal.SIGINT, lambda *_: None)    # a handler (not SIG_IGN): reset in the child
    try:
        return subprocess.run([sys.executable, str(HERE / "replay.py")] + argv, cwd=str(HERE)).returncode
    finally:
        signal.signal(signal.SIGINT, old)


def status(plan, fails, header, rows):
    done, odd, times = done_keys(header, rows)
    ix = {k: i for i, k in enumerate(header)}
    fin, _ = split_plan(plan, done, times)
    fin_ids = {id(p) for p in fin}
    n_done = len(fin)
    left = len(plan) - n_done
    print(f"\n{n_done} of {len(plan)} trials done, {left} left "
          f"(~{left * SECONDS_PER_TRIAL / 3600:.1f} h at {SECONDS_PER_TRIAL} s); "
          f"{len(fails)} perception failures need no run.")
    for rd in dict.fromkeys(round_of(p) for p in plan):
        rnd = [p for p in plan if round_of(p) == rd]
        d = sum(id(p) in fin_ids for p in rnd)
        print(f"  round {rd}: trials {rnd[0]['order']}-{rnd[-1]['order']}: {d}/{len(rnd)} done")
    by_v, in_plan = {}, {p["version"] for p in plan}
    for r in rows:
        if is_degraded(r, ix) and r[ix["level"]] in in_plan and NOTE_RE.match(r[ix["note"]]):
            s = by_v.setdefault(r[ix["level"]], [0, 0])
            s[0] += 1
            s[1] += r[ix["success"]] == "1"
    if by_v:
        print("  successes so far: " + "  ".join(f"{v} {s}/{n}" for v, (n, s) in sorted(by_v.items())))
    if odd:
        print(f"  !! {len(odd)} degraded row(s) in trials.csv have no 'sN' spot in the note - "
              "they don't count as done; fix the note by hand if they're real trials")
    print()


def write_final(trials_path):
    """trials_final.csv: trials.csv sorted by time, with the analysis plan's cleaning applied and four
    columns added - spot (the tape spot), code, flag (anything to check), exclude (left out of a
    comparison, and why). trials.csv itself is not changed."""
    header, data = read_trials(trials_path)
    if not data:
        print("  (no trials.csv rows - nothing to write)")
        return
    ix = {k: i for i, k in enumerate(header)}
    num = lambda r, k: float(r[ix[k]]) if k in ix and r[ix[k]].strip() not in ("", "nan") else None
    refs = spot_refs(header, data)
    ok_rows = [r for r in data if r[ix["success"]] == "1"]
    grey = [(num(r, "end_x"), num(r, "end_y")) for r in ok_rows
            if r[ix["task"]] == "stack2" and (num(r, "end_z") or 0) > 0.02 and num(r, "end_x") is not None]
    grey = (sorted(x for x, _ in grey)[len(grey) // 2], sorted(y for _, y in grey)[len(grey) // 2]) if grey else None
    seen = collections.Counter()
    out_rows = []
    for r in sorted(data, key=lambda r: r[ix["time"]].strip()):
        r = list(r)
        if len(r) > len(header):                   # a comma in a note split it: join it back
            r = r[:len(header) - 1] + [",".join(r[len(header) - 1:])]
        t, task, lvl = r[ix["time"]].strip(), r[ix["task"]], r[ix["level"]]
        flags, spot, code = [], "", ""
        if t in NOTE_FIX:
            r[ix["note"]] = NOTE_FIX[t]
        r[ix["note"]] = r[ix["note"]].strip()
        if lvl == "L0":
            m = L0_NOTE_RE.match(r[ix["note"]])
            if m:
                label = int(m.group(1))
                spot = next((tp for (tk, tp), lb in L0_LABEL.items() if tk == task and lb == label), label)
            code = "OK" if r[ix["success"]] == "1" else ""
        else:
            m = NOTE_RE.match(r[ix["note"]])
            if m:
                spot = int(m.group(1))
                words = m.group(2).split()
                code = words[0].upper() if words and words[0].upper() in CODES else ""
                if lvl != ANCHOR:
                    seen[(task, lvl, spot)] += 1
                    if seen[(task, lvl, spot)] > 1:
                        flags.append("second row for this trial")
            else:
                flags.append("no spot in the note")
        if t in END_GLITCH:
            for k in ("end_x", "end_y", "end_z", "err_xy_cm", "err_z_cm"):
                if k in ix:
                    r[ix[k]] = ""
            flags.append(END_GLITCH[t])
        cx, cy, ex, ey, ez = (num(r, k) for k in ("cube_x", "cube_y", "end_x", "end_y", "end_z"))
        ref = refs.get((task, spot)) if spot != "" else None
        if ref and cx is not None:
            off = ((cx - ref[0]) ** 2 + (cy - ref[1]) ** 2) ** 0.5
            if off > OFF_SPOT_M:
                flags.append(f"started {100 * off:.1f} cm from spot {spot} ({ref[2]})")
        ok = r[ix["success"]] == "1"
        if "FAILED" in r[ix["mode"]].upper() and ok:
            flags.append("logged OK but replay reported a failed segment")
        if task == "stack2" and ez is not None:
            if ok and ez < 0.02:
                flags.append("logged OK but the cube ended on the table")
            if not ok and grey and ez > 0.025 and ((ex - grey[0]) ** 2 + (ey - grey[1]) ** 2) ** 0.5 < 0.04:
                flags.append("logged a failure but the cube ended on the grey cube")
        if task == "bowl_drop" and ez is not None and ok and ez > 0.02:
            flags.append("logged OK but the cube ended at rim height")
        out_rows.append(r + [str(spot), code, "; ".join(flags), EXCLUDE_LEVEL.get(lvl, "")])
    out = trials_path.with_name("trials_final.csv")
    write_csv(out, header + ["spot", "code", "flag", "exclude"], out_rows)
    n_flag = sum(1 for r in out_rows if r[-2])
    n_ex = sum(1 for r in out_rows if r[-1])
    print(f"  wrote {out.name}: {len(out_rows)} trials, {n_flag} flagged (see its 'flag' column), "
          f"{n_ex} marked in 'exclude'")
    for r in out_rows:
        if r[-2]:
            print(f"    {r[ix['time']]}  {r[ix['task']]:10s} {r[ix['level']]:10s} s{r[-4]}: {r[-2]}")


# ------------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(HERE / "demos_degraded" / "trial_plan.csv"))
    ap.add_argument("--trials", default=str(HERE / "trials.csv"))
    ap.add_argument("--check-demo", default="demos_l0/pick_place/run05",
                    help="L0 demo for the calibration check at the start (not logged)")
    ap.add_argument("--no-check", action="store_true", help="skip the calibration check")
    ap.add_argument("--status", action="store_true", help="show progress and stop")
    ap.add_argument("--final", action="store_true", help="write trials_final.csv from trials.csv and stop")
    ap.add_argument("--undo", type=int, metavar="N",
                    help="move the last N degraded rows of trials.csv to trials_void.csv (asks first), then stop")
    a = ap.parse_args()

    plan_path, trials_path = Path(a.plan), Path(a.trials)
    void_path = trials_path.with_name("trials_void.csv")
    if a.final:
        write_final(trials_path)
        return
    if not plan_path.exists():
        raise SystemExit(f"no {plan_path} - copy demos_degraded/ here first")
    rows = list(csv.DictReader(open(plan_path)))
    plan = sorted((p for p in rows if p["status"] == "ok"), key=lambda p: int(p["order"]))
    fails = [p for p in rows if p["status"] != "ok"]
    header, data = read_trials(trials_path)
    for col in ("level", "task", "demo", "success", "note"):
        if col not in header:
            raise SystemExit(f"{trials_path} has no '{col}' column - is this replay.py's trials.csv?")
    if a.undo:
        ix = {k: i for i, k in enumerate(header)}
        idx = [i for i, r in enumerate(data) if is_degraded(r, ix)][-a.undo:]
        for i in idx:
            r = data[i]
            print(f"  {r[ix['time']] if 'time' in ix else ''}  {r[ix['task']]:10s} {r[ix['level']]:7s} {r[ix['note']]}")
        if idx and ask(f"Move these {len(idx)} row(s) to trials_void.csv so they run again? [y/n] ", ["y", "n"]) == "y":
            why = input("  why (for the record): ").strip()
            shutil.copy2(trials_path, trials_path.with_name("trials_before_undo.csv"))
            vh, vrows = read_trials(void_path) if void_path.exists() else (header + ["void_reason"], [])
            write_csv(void_path, vh, vrows + [data[i] + [why] for i in idx])
            write_csv(trials_path, header, [r for i, r in enumerate(data) if i not in set(idx)])
            print(f"  moved {len(idx)} row(s); they'll come up again in plan order")
        return
    status(plan, fails, header, data)
    if a.status:
        return

    if trials_path.exists():                       # one backup per session, before anything changes
        bdir = trials_path.parent / "trials_backups"
        bdir.mkdir(exist_ok=True)
        shutil.copy2(trials_path, bdir / f"trials_{time.strftime('%Y%m%d_%H%M%S')}.csv")

    if not a.no_check:
        if ask("Calibration check first: one L0 pick_place replay, not logged? [Y/n] ", ["y", "n"], "y") == "y":
            if not (HERE / a.check_demo).is_dir():
                print(f"  no {a.check_demo} - skipping the check (use --check-demo to point at the L0 demo)")
            else:
                input("  Put the cube on spot 1, then Enter.")
                run_replay(["pick_place", a.check_demo, "--no-log"])
                if ask("  Did the cube land where the L0 trials put it? [y/n] ", ["y", "n"]) == "n":
                    raise SystemExit("Recalibrate before the degraded trials (nothing was logged).")

    skip = {(p.get("replaces") or "").strip() for p in plan} - {""}
    session_done, t_start = 0, time.time()
    prev_task = prev_spot = prev_round = None
    while True:
        header, data = read_trials(trials_path)
        ix = {k: i for i, k in enumerate(header)}
        done, _, times = done_keys(header, data)
        _, todo = split_plan(plan, done, times)
        if not todo:
            print("\nAll trials in this plan are logged.")
            write_final(trials_path)
            print("Copy trials.csv, trials_void.csv and trials_final.csv back to the Mac.")
            break
        p = todo[0]
        n, spot, task, ver = int(p["order"]), int(p["spot"]), p["task"], p["version"]
        demo = demo_of(p)
        rd = round_of(p)

        if rd != prev_round:
            rnd = [q for q in plan if round_of(q) == rd]
            print(f"\n==================== ROUND: {rd}  (trials {rnd[0]['order']}-{rnd[-1]['order']}) "
                  "====================")
        if task != prev_task or spot != prev_spot or rd != prev_round:
            print(f"\n---- {task}: set up its scene ({SCENE.get(task, '')}) ----")
        print(f"\n[{n}/{len(plan)}]  {task}  {ver}  spot {spot}      ({len(todo)} left, "
              f"~{len(todo) * SECONDS_PER_TRIAL / 3600:.1f} h)")
        if (task, ver) in WATCH:
            print(f"  !! hand on the e-stop: {WATCH[(task, ver)]}")
        if not (HERE / demo).is_dir():
            print(f"  !! no {demo} here - copy {demo.split('/')[0]}/ again. Pausing.")
            break
        if (p.get("replaces") or "").strip():
            print(f"  REDO of the {p['replaces']} run: {p.get('why', '')}")
        ref = spot_refs(header, data, skip).get((task, spot))
        if ref:
            print(f"  spot {spot} for {task} ({ref[2]}): cube at ({ref[0]:.3f}, {ref[1]:.3f}). Check replay's "
                  f"'cube top (color+depth): (x, y, z)' line is within ~{100 * SPOT_TOL_M:.0f} cm of that "
                  "before answering y (if not: answer n, fix the cube, retry)")
        c = ask(f"  Cube square on spot {spot}?  Enter = run   p = pause   s = status  ", ["", "p", "s"])
        if c == "s":
            status(plan, fails, header, data)
            continue
        if c == "p":
            break

        t0, before = time.time(), len(data)
        ensure_newline(trials_path)
        run_replay([task, demo, "--level", ver])
        header, data = read_trials(trials_path)
        ix = {k: i for i, k in enumerate(header)}

        if len(data) == before + 1 and data[-1][ix["level"]] == ver and data[-1][ix["task"]] == task:
            row = data[-1]
            note, ok = normalize(row[ix["note"]], row[ix["success"]] == "1", spot)
            row[ix["note"]], row[ix["success"]] = note, str(int(ok))
            err = row[ix["err_xy_cm"]] if "err_xy_cm" in ix else ""
            print(f"  -> {'SUCCESS' if ok else 'FAIL'}   note '{note}'" + (f"   {err} cm from the goal" if err else "")
                  + f"   ({time.time() - t0:.0f} s)")
            if ref and "cube_x" in ix:
                try:
                    off = ((float(row[ix["cube_x"]]) - ref[0]) ** 2 + (float(row[ix["cube_y"]]) - ref[1]) ** 2) ** 0.5
                    if off > SPOT_TOL_M:
                        print(f"  !! the cube was {100 * off:.1f} cm from spot {spot} ({ref[2]}) - if it wasn't on "
                              "the spot, void this one (v) and redo it")
                except ValueError:
                    pass
            c = ask("  Enter = next   v = void this one (setup mistake) and redo it   p = pause  ", ["", "v", "p"])
            if c == "v":
                why = input("    what went wrong (for the record): ").strip()
                vh, vrows = read_trials(void_path) if void_path.exists() else (header + ["void_reason"], [])
                write_csv(void_path, vh, vrows + [row + [why]])
                write_csv(trials_path, header, data[:-1])
                print("    moved to trials_void.csv - the same trial runs again")
                continue
            write_csv(trials_path, header, data)
            retire(trials_path, void_path, p)
            session_done += 1
            prev_task, prev_spot, prev_round = task, spot, rd
            if c == "p":
                break
        elif len(data) == before:
            print("  replay ended without logging a result (answered no / refused to plan / crashed).")
            c = ask("  r = retry   f = log it as F (refused / controller failed)   e = log it as E (e-stop)   "
                    "p = pause  ", ["r", "f", "e", "p"])
            if c in ("f", "e"):
                code = c.upper()
                extra = input("    anything to add (Enter = none): ").strip()
                row = [""] * len(header)
                vals = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "level": ver, "task": task, "demo": demo,
                        "mode": "follow", "success": "0",
                        "note": f"s{spot} {code} {extra or 'replay exited before logging'}".strip()}
                for k, v in vals.items():
                    if k in ix:
                        row[ix[k]] = v
                write_csv(trials_path, header, data + [row])
                print(f"    logged as {code}")
                retire(trials_path, void_path, p)
                session_done += 1
                prev_task, prev_spot, prev_round = task, spot, rd
            elif c == "p":
                break
        else:
            print(f"  !! trials.csv went from {before} to {len(data)} rows, or the new row isn't this trial - "
                  "check it by hand before going on. Pausing.")
            break

    mins = (time.time() - t_start) / 60
    print(f"\nThis session: {session_done} trials in {mins:.0f} min"
          + (f" ({60 * mins / session_done:.0f} s each)" if session_done else "") + ".")
    print("Resume any time with:  python3 run_trials.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:                      # Ctrl-C at one of this script's own prompts
        print("\nPaused (every finished trial is already saved). Resume with:  python3 run_trials.py")