#!/usr/bin/env python3
"""Hand-eye check: where the arm says the cube is, against where the Xtion says it is.

This script never moves the arm. You jog it; the script only reads poses and runs replay.py up
to its first question (answer n there, so nothing moves).

For each spot (aim for 12, spread over the reachable table, 0.15-0.65 m from the base: near and far,
left, centre and right):
  1. Put the cube on the spot, square to the table edge.
  2. Jog the arm (gamepad) down over it: gripper pointing straight down, fingers open and
     straddling the cube, fingertips about 1 cm above the table. Close the gripper slowly until
     both fingers just touch the cube (that centres the cube between them); check from the side
     that it's centred the other way too. Enter: the arm's tool position is read through MoveIt.
  3. Open the gripper without nudging the cube, jog straight up and out of the camera's view.
     Enter: replay.py runs the L0 pick_place demo up to its first question and prints
     'cube top (color+depth): (x, y, z)'. Answer n. The script keeps that line.
Each spot becomes a row of handeye.csv. q at the spot prompt finishes and prints the summary.

Usage (lab PC, inside the container, in the folder with replay.py; driver, camera,
publish_calibration.py and RViz running, same as for the trials):
  python3 handeye.py                  # 12 spots
  python3 handeye.py --tip 0.0        # tool_frame-to-fingertip distance (TIP in pick_place.py), m
  python3 handeye.py --summary        # summary of handeye.csv only
If MoveIt can't be read, the script asks you to type the tool position from the Kinova web app.
"""
import argparse
import csv
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUM = r"(-?\d+(?:\.\d+)?)"
CUBE_RE = re.compile(r"cube top \(color\+depth\)[^0-9\-]*" + NUM + r"\s*,\s*" + NUM + r"\s*,\s*" + NUM)
FIELDS = ["n", "time", "label", "arm_x", "arm_y", "arm_z", "tilt_deg", "xtion_x", "xtion_y", "xtion_z",
          "dx_cm", "dy_cm", "dxy_cm", "r_m"]
REPLAY_XY_SCALE = (1.06, 1.05)      # replay.py's correction of demo displacements, for comparison


# ----------------------------------------------------------------------------- reading ---
def moveit_reader(ns, group):
    """A function returning (tool xyz, tool quaternion xyzw) in the planning frame, or None."""
    try:
        os.environ.setdefault("ROS_NAMESPACE", ns)
        import rospy
        import moveit_commander
        moveit_commander.roscpp_initialize(sys.argv[:1])
        rospy.init_node("handeye_check", anonymous=True, disable_signals=True)
        arm = moveit_commander.MoveGroupCommander(group, ns=rospy.get_namespace())
        print(f"Arm pose: MoveIt group '{group}', {arm.get_end_effector_link()} in {arm.get_planning_frame()}")

        def read():
            ps = arm.get_current_pose()
            p, q = ps.pose.position, ps.pose.orientation
            return (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)
        read()
        return read
    except Exception as e:                       # noqa: BLE001 - any failure falls back to typing
        print(f"!! can't read the arm through MoveIt ({e.__class__.__name__}: {e}).")
        print("   You'll type the tool position from the Kinova web app instead (base frame).")
        return None


def tool_z_axis(q):
    """Third column of the rotation matrix of quaternion (x, y, z, w)."""
    x, y, z, w = q
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def fingertips(pos, q, tip):
    """Fingertip centre and tilt from straight down (deg), tool z pointing out of the gripper."""
    zx, zy, zz = tool_z_axis(q)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -zz))))
    return (pos[0] + tip * zx, pos[1] + tip * zy, pos[2] + tip * zz), tilt


def typed_xyz(prompt):
    """Three numbers; values above 5 are taken as mm."""
    while True:
        s = input(prompt).replace(",", " ").replace("(", " ").replace(")", " ").split()
        try:
            v = [float(t) for t in s]
        except ValueError:
            v = []
        if len(v) == 3:
            return tuple(t / 1000 if abs(t) > 5 else t for t in v)
        print("    three numbers please, e.g. 0.123 0.280 0.022")


def xtion_read(demo):
    """Run replay.py up to its first question (you answer n) and keep its cube line."""
    cmd = [sys.executable, "-u", str(HERE / "replay.py"), "pick_place", demo, "--no-log"]
    print("  ---- replay.py: answer n at its question (nothing moves) ----")
    old = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        proc = subprocess.Popen(cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        buf = b""
        while True:
            chunk = os.read(proc.stdout.fileno(), 1024)
            if not chunk:
                break
            os.write(1, chunk)
            buf += chunk
        proc.wait()
    finally:
        signal.signal(signal.SIGINT, old)
    print("  ---- replay.py done ----")
    hits = list(CUBE_RE.finditer(buf.decode(errors="replace")))
    if hits:
        v = tuple(float(g) for g in hits[-1].groups())
        return tuple(t / 1000 if abs(t) > 5 else t for t in v)
    print("  !! couldn't find replay's 'cube top (color+depth)' line in its output.")
    return typed_xyz("  type the cube's x y z as replay printed them (or from RViz): ")


# ----------------------------------------------------------------------------- summary ---
def similarity_2d(src, dst):
    """Least-squares dst ~ s R src + t (Umeyama, 2D). Returns s, angle_deg, (tx, ty), rms residual."""
    n = len(src)
    mx = sum(p[0] for p in src) / n, sum(p[1] for p in src) / n
    my = sum(p[0] for p in dst) / n, sum(p[1] for p in dst) / n
    a = [(p[0] - mx[0], p[1] - mx[1]) for p in src]
    b = [(p[0] - my[0], p[1] - my[1]) for p in dst]
    sxx = sum(u[0] * v[0] + u[1] * v[1] for u, v in zip(a, b))
    sxy = sum(u[0] * v[1] - u[1] * v[0] for u, v in zip(a, b))
    var = sum(u[0] ** 2 + u[1] ** 2 for u in a)
    th = math.atan2(sxy, sxx)
    s = math.hypot(sxx, sxy) / var if var else 1.0
    c, si = math.cos(th), math.sin(th)
    t = (my[0] - s * (c * mx[0] - si * mx[1]), my[1] - s * (si * mx[0] + c * mx[1]))
    res = [math.hypot(s * (c * p[0] - si * p[1]) + t[0] - q[0], s * (si * p[0] + c * p[1]) + t[1] - q[1])
           for p, q in zip(src, dst)]
    return s, math.degrees(th), t, math.sqrt(sum(r * r for r in res) / n)


def slope(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    vx = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / vx if vx else float("nan")


def summary(path):
    rows = list(csv.DictReader(open(path))) if path.exists() else []
    if not rows:
        print(f"no rows in {path}")
        return
    f = lambda r, k: float(r[k])                               # noqa: E731
    arm = [(f(r, "arm_x"), f(r, "arm_y")) for r in rows]
    xt = [(f(r, "xtion_x"), f(r, "xtion_y")) for r in rows]
    dx = [100 * (b[0] - a[0]) for a, b in zip(arm, xt)]
    dy = [100 * (b[1] - a[1]) for a, b in zip(arm, xt)]
    d = [math.hypot(u, v) for u, v in zip(dx, dy)]
    r = [math.hypot(*a) for a in arm]
    n = len(rows)
    print(f"\nHand-eye check, {n} spots (Xtion minus arm, base frame):")
    print(f"  mean offset   dx {sum(dx) / n:+.2f} cm   dy {sum(dy) / n:+.2f} cm")
    print(f"  distance      median {sorted(d)[n // 2]:.2f} cm   RMS {math.sqrt(sum(v * v for v in d) / n):.2f} cm"
          f"   max {max(d):.2f} cm")
    tilts = [f(q, "tilt_deg") for q in rows]
    if max(tilts) > 2:
        print(f"  !! gripper tilt up to {max(tilts):.1f} deg: rows with tilt > 2 deg are less reliable")
    if n >= 3:
        s, ang, t, rms = similarity_2d(arm, xt)
        print(f"  best fit Xtion = s R arm + t:  scale {s:.3f}   rotation {ang:+.2f} deg   "
              f"shift ({100 * t[0]:+.1f}, {100 * t[1]:+.1f}) cm   left over after the fit {100 * rms:.2f} cm RMS")
        sx = slope([a[0] for a in arm], [b[0] for b in xt])
        sy = slope([a[1] for a in arm], [b[1] for b in xt])
        print(f"  per-axis slope (Xtion vs arm):  x {sx:.3f}   y {sy:.3f}   -> implied XY scale "
              f"{1 / sx:.3f} / {1 / sy:.3f} (replay uses {REPLAY_XY_SCALE[0]} / {REPLAY_XY_SCALE[1]})")
        k = slope(r, d)
        print(f"  error against distance from the base: {k:+.2f} cm per metre "
              f"(over {min(r):.2f}-{max(r):.2f} m)")
    print()


# -------------------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "handeye.csv"))
    ap.add_argument("--spots", type=int, default=12)
    ap.add_argument("--demo", default="demos_l0/pick_place/run05", help="demo replay.py is started with")
    ap.add_argument("--tip", type=float, default=0.0, help="tool_frame to fingertip distance (m)")
    ap.add_argument("--ns", default="my_gen3_lite")
    ap.add_argument("--group", default="arm")
    ap.add_argument("--summary", action="store_true", help="summarise handeye.csv and stop")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summary:
        summary(out)
        return
    if not (HERE / "replay.py").exists():
        raise SystemExit("run this in the folder with replay.py")
    if not (HERE / a.demo).is_dir():
        raise SystemExit(f"no {a.demo} here (--demo points at an L0 pick_place demo)")
    read_arm = moveit_reader(a.ns, a.group)
    rows = list(csv.DictReader(open(out))) if out.exists() else []
    n = len(rows)
    if n:
        print(f"{out.name} already has {n} spot(s); new ones are added after them.")
    while n < a.spots:
        lab = input(f"\nSpot {n + 1}/{a.spots}: cube on a new spot. Label (Enter = h{n + 1}, q = finish): ").strip()
        if lab.lower() == "q":
            break
        lab = lab or f"h{n + 1}"
        input("  Jog the gripper down around the cube, close until both fingers touch, centred both ways. Enter: ")
        if read_arm:
            pos, q = read_arm()
            tip, tilt = fingertips(pos, q, a.tip)
        else:
            tip, tilt = typed_xyz("  tool x y z from the web app (base frame, m or mm): "), float("nan")
        r = math.hypot(tip[0], tip[1])
        print(f"  arm: fingertips at ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}), {r:.2f} m from the base"
              + (f", tilt {tilt:.1f} deg" if tilt == tilt else ""))
        if tilt == tilt and tilt > 2:
            print("  !! more than 2 deg from straight down - straighten it and redo this spot if you can")
        if not 0.15 <= r <= 0.65:
            print("  !! outside 0.15-0.65 m from the base: the trials never go there")
        input("  Open the gripper gently, jog straight up and out of the camera's view. Enter: ")
        xt = xtion_read(a.demo)
        dx, dy = 100 * (xt[0] - tip[0]), 100 * (xt[1] - tip[1])
        print(f"  Xtion: ({xt[0]:.3f}, {xt[1]:.3f}, {xt[2]:.3f})   ->  Xtion minus arm: "
              f"dx {dx:+.1f} cm  dy {dy:+.1f} cm  ({math.hypot(dx, dy):.1f} cm)")
        if math.hypot(dx, dy) > 8:
            print("  !! over 8 cm apart - was the cube nudged, or did replay find something else?")
            if input("  keep this spot? [y/n] ").strip().lower() != "y":
                continue
        n += 1
        row = {"n": n, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": lab,
               "arm_x": f"{tip[0]:.4f}", "arm_y": f"{tip[1]:.4f}", "arm_z": f"{tip[2]:.4f}",
               "tilt_deg": f"{tilt:.2f}", "xtion_x": f"{xt[0]:.4f}", "xtion_y": f"{xt[1]:.4f}",
               "xtion_z": f"{xt[2]:.4f}", "dx_cm": f"{dx:.2f}", "dy_cm": f"{dy:.2f}",
               "dxy_cm": f"{math.hypot(dx, dy):.2f}", "r_m": f"{r:.3f}"}
        new = not out.exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    summary(out)
    print(f"Copy {out.name} back to the Mac with trials.csv.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped; every finished spot is saved in handeye.csv. Run again to add more.")
