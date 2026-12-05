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
"""
import argparse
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


def write_csv(path, header, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def is_degraded(row, ix):
    return row[ix["demo"]].replace("\\", "/").lstrip("./").startswith("demos_degraded/")


def done_keys(header, rows):
    """(task, level, spot) of every degraded trial already in trials.csv."""
    ix = {k: i for i, k in enumerate(header)}
    done, odd = set(), []
    for r in rows:
        if not is_degraded(r, ix):
            continue
        m = NOTE_RE.match(r[ix["note"]])
        if m:
            done.add((r[ix["task"]], r[ix["level"]], int(m.group(1))))
        else:
            odd.append(r)
    return done, odd


def key(p):
    return p["task"], p["version"], int(p["spot"])


def demo_of(p):
    return f"demos_degraded/{p['version']}/{p['task']}/{p['recording']}"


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
    done, odd = done_keys(header, rows)
    ix = {k: i for i, k in enumerate(header)}
    n_done = sum(key(p) in done for p in plan)
    left = len(plan) - n_done
    print(f"\n{n_done} of {len(plan)} trials done, {left} left "
          f"(~{left * SECONDS_PER_TRIAL / 3600:.1f} h at {SECONDS_PER_TRIAL} s); "
          f"{len(fails)} perception failures need no run.")
    for sp in sorted({int(p["spot"]) for p in plan}):
        rnd = [p for p in plan if int(p["spot"]) == sp]
        d = sum(key(p) in done for p in rnd)
        print(f"  round spot {sp}: trials {rnd[0]['order']}-{rnd[-1]['order']}: {d}/{len(rnd)} done")
    by_v = {}
    for r in rows:
        if is_degraded(r, ix) and NOTE_RE.match(r[ix["note"]]):
            s = by_v.setdefault(r[ix["level"]], [0, 0])
            s[0] += 1
            s[1] += r[ix["success"]] == "1"
    if by_v:
        print("  successes so far: " + "  ".join(f"{v} {s}/{n}" for v, (n, s) in sorted(by_v.items())))
    if odd:
        print(f"  !! {len(odd)} degraded row(s) in trials.csv have no 'sN' spot in the note - "
              "they don't count as done; fix the note by hand if they're real trials")
    print()


# ------------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(HERE / "demos_degraded" / "trial_plan.csv"))
    ap.add_argument("--trials", default=str(HERE / "trials.csv"))
    ap.add_argument("--check-demo", default="demos_l0/pick_place/run05",
                    help="L0 demo for the calibration check at the start (not logged)")
    ap.add_argument("--no-check", action="store_true", help="skip the calibration check")
    ap.add_argument("--status", action="store_true", help="show progress and stop")
    a = ap.parse_args()

    plan_path, trials_path = Path(a.plan), Path(a.trials)
    void_path = trials_path.with_name("trials_void.csv")
    if not plan_path.exists():
        raise SystemExit(f"no {plan_path} - copy demos_degraded/ here first")
    rows = list(csv.DictReader(open(plan_path)))
    plan = sorted((p for p in rows if p["status"] == "ok"), key=lambda p: int(p["order"]))
    fails = [p for p in rows if p["status"] != "ok"]
    header, data = read_trials(trials_path)
    for col in ("level", "task", "demo", "success", "note"):
        if col not in header:
            raise SystemExit(f"{trials_path} has no '{col}' column - is this replay.py's trials.csv?")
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

    session_done, t_start = 0, time.time()
    prev_task = prev_spot = None
    while True:
        header, data = read_trials(trials_path)
        ix = {k: i for i, k in enumerate(header)}
        done, _ = done_keys(header, data)
        todo = [p for p in plan if key(p) not in done]
        if not todo:
            print("\nAll degraded trials are logged. Copy trials.csv back to the Mac.")
            break
        p = todo[0]
        n, spot, task, ver = int(p["order"]), int(p["spot"]), p["task"], p["version"]
        demo = demo_of(p)

        if spot != prev_spot:
            rnd = [q for q in plan if int(q["spot"]) == spot]
            print(f"\n==================== ROUND: spot {spot}  (trials {rnd[0]['order']}-{rnd[-1]['order']}) "
                  "====================")
        if task != prev_task or spot != prev_spot:
            print(f"\n---- {task}: set up its scene ({SCENE.get(task, '')}) ----")
        print(f"\n[{n}/{len(plan)}]  {task}  {ver}  spot {spot}      ({len(todo)} left, "
              f"~{len(todo) * SECONDS_PER_TRIAL / 3600:.1f} h)")
        if (task, ver) in WATCH:
            print(f"  !! hand on the e-stop: {WATCH[(task, ver)]}")
        if not (HERE / demo).is_dir():
            print(f"  !! no {demo} here - copy demos_degraded/ again. Pausing.")
            break
        c = ask(f"  Cube square on spot {spot}?  Enter = run   p = pause   s = status  ", ["", "p", "s"])
        if c == "s":
            status(plan, fails, header, data)
            continue
        if c == "p":
            break

        t0, before = time.time(), len(data)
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
            c = ask("  Enter = next   v = void this one (setup mistake) and redo it   p = pause  ", ["", "v", "p"])
            if c == "v":
                why = input("    what went wrong (for the record): ").strip()
                vh, vrows = read_trials(void_path) if void_path.exists() else (header + ["void_reason"], [])
                write_csv(void_path, vh, vrows + [row + [why]])
                write_csv(trials_path, header, data[:-1])
                print("    moved to trials_void.csv - the same trial runs again")
                continue
            write_csv(trials_path, header, data)
            session_done += 1
            prev_task, prev_spot = task, spot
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
                session_done += 1
                prev_task, prev_spot = task, spot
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
