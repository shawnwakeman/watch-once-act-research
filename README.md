# Watch Once, Act

**How demonstration video quality affects object-centric one-shot imitation on a 6-DoF arm.**
CSCI 5551 final project, University of Minnesota, Fall 2026. Shawn Wakeman.

A Kinova Gen3 Lite watches one human demonstration, extracts the object's 6-DoF trajectory from the video,
and replays that motion on whatever object is on the table now. The study keeps one demonstration fixed and
changes one property of the video at a time (camera, shake, resolution, compression, occlusion), and with or
without real depth, to measure what each property costs and where in the pipeline the error enters.

## Results in brief

- **Depth decides the outcome.** With the Xtion's real depth, the single-property versions succeed on the
  robot 71% of the time (119/168); with Depth Anything V2 depth, 28% (53/192). The L0 reference replays
  succeed 39/40.
- **Monocular depth fails once the object leaves the table.** Depth Anything is about 0.5 cm off for the cube
  on the table but 11–21 cm off when the cube is lifted 6–30 cm.
- **With depth fixed, shake costs the most** (1.6 cm of end error per level). Resolution barely matters until
  80 px, compression is harmless through CRF 35, and occlusion mostly costs rotation (9–15°).
- **Combined problems are about as bad as the worst single one.**
- **Offline error predicts robot success** (AUC 0.95), so a demonstration can be screened before it uses arm
  time.

The full write-up is in the final report (`report/`); numbers come from `analysis/effects.py`'s output tables.

## Pipeline

```
demo video ─► Grounding DINO ─► SAM ─► CoTracker3 ─► 3D lift ─► robust Kabsch ─► 6-DoF cube trajectory
              (cube + target     (masks)  (100 points    (Xtion depth, or       (motion relative to
               boxes, frame 0)            per frame)     Depth Anything V2       the cube's start)
                                                         scaled to the table)
                                                                                          │
Xtion point cloud (live cube, block, box) ─► re-anchor E(t) = D(t)·E_grasp ─► smooth, IK, time-stretch
                                          ─► checks (joint limits, table, within 1 cm / 5° of the demo) ─► MoveIt
```

Perception runs offline on a Mac; replay runs on the lab PC (ROS Noetic, inside the `kinova-gen3-dev`
container).

## Repository layout

> Folder names below follow the scripts' own usage notes. Adjust them if the repo is organised differently.

```
video-processing/            Mac side: everything from raw video to analysis (run commands from here)
  raw/                       raw takes and CALIBRATION_*.MOV checkerboard videos
  runs/<task>/<run>/         one recording, cut and synced; each version in its own subfolder
    perception/<version>/    tracks, trajectory.yaml / trajectory.npz for that version
  calib/                     intrinsics.py, camera_pose.py, probe.py; per-camera .yaml files
  levels/                    make_levels.py, depth_anything.py, true_depth.py, vlib.py
  perception/                perceive.py, lift.py, run_all.py
  analysis/                  score_offline.py, pick_trials.py, analyze.py, effects.py
  results/                   CSV tables and figures written by the scripts above
  tools/                     plot_trajectories.py, make_composite.py, demo_vs_trial.py (slides and figures)

kinova_ws/ (lab PC)          ROS side, run inside the container
  replay.py                  replays a demo on the arm and logs each trial to trials.csv
  follow.py, arm_model.py    the demo-following planner and Gen3 Lite kinematics (pure numpy)
  run_trials.py              runs the degraded trials in plan order, with pause and resume
  touch_calibrate.py         touch-point hand-eye calibration (base_link -> camera_link)
  refit_touch.py             re-fits a saved calibration with a tip correction
  publish_calibration.py     publishes the calibration as a static tf
  live_detect.py             Grounding DINO + SAM on the live camera (replay.py --dino)
  demos_l0/, demos_degraded/ trajectories copied over from the Mac
```

## Tasks and versions

| Task | What the cube does |
|---|---|
| `pick_place` | Picked up and set down elsewhere |
| `slide_path` | Pushed along a taped L-shaped path |
| `stack2` | Stacked on the grey cube |
| `bowl_drop` | Dropped into a cardboard box |

Each task was recorded 5 times in one take by four cameras (Xtion RGB-D 640×480, iPad 1280×720, MacBook
1920×1080, iPhone 1920×1080 handheld), giving 20 recordings. Every recording exists in 16 versions:

| Version | How it is made |
|---|---|
| `L0` | Xtion color + Xtion depth (the reference) |
| `l1` | Xtion color + Depth Anything V2 depth (baseline for every edit) |
| `mac`, `ipad`, `phone` | The filmed cameras, with Depth Anything depth |
| `shake1`–`3` | `l1` + synthetic camera wobble |
| `res320`, `res160`, `res80` | `l1` downscaled to that width |
| `crf28`, `crf35`, `crf45` | `l1` re-encoded with H.264 |
| `occ10`, `occ25`, `occ40` | `l1` + a drifting patch covering 10/25/40% of the cube |

Suffix `_td` = the same version with the Xtion's real depth; `_ct` = the stage swap (L0's detections and
tracks with the version's own estimated depth). Combinations (e.g. `shake2+crf35`) mix `occ25`, `shake2`,
`res160` and `crf35`.

## Running it

### Mac (from `video-processing/`, in the perception venv)

```bash
# 1. Camera calibration
python3 calib/probe.py runs/pick_place/run01 --calib raw/CALIBRATION_*.MOV
python3 calib/intrinsics.py raw/CALIBRATION_MAC.mov --out calib/mac.yaml --like runs/stack2/run01/mac.mp4
python3 calib/camera_pose.py runs/*/run* --cam mac   --intr calib/mac.yaml
python3 calib/camera_pose.py runs/*/run* --cam ipad  --intr calib/ipad.yaml
python3 calib/camera_pose.py runs/*/run* --cam phone --intr calib/phone.yaml --moving

# 2. Versions and depth
python3 levels/make_levels.py runs/*/run*
python3 levels/depth_anything.py runs/*/run*

# 3. Perception (L0 first, then every version)
python3 perception/run_all.py
python3 perception/run_all.py --source all

# 4. Real-depth twins and stage swaps (after perception)
python3 levels/true_depth.py runs/*/run*
python3 levels/true_depth.py runs/*/run* --combos

# 5. Offline scores and the robot trial plan
python3 analysis/score_offline.py
python3 analysis/pick_trials.py --seed 1
python3 analysis/pick_trials.py --export ../demos_degraded
```

### Lab PC (inside the container; driver, camera, `publish_calibration.py` and RViz running)

```bash
python3 touch_calibrate.py                                          # once, or after the setup moves
python3 replay.py stack2 demos_l0/stack2/run04 --check              # plan only, moves nothing
python3 replay.py stack2 demos_l0/stack2/run04                      # one real trial
python3 run_trials.py                                               # degraded trials in plan order
python3 run_trials.py --status                                      # progress so far
```

The robot replays one recording per task: `pick_place` run05, `slide_path` run01, `stack2` run04 and
`bowl_drop` run02, from taped spots 1, 3 and 5 (L0: spots 1–5, twice each).

### Analysis and figures (Mac)

```bash
python3 analysis/effects.py                 # every table and figure whose inputs exist
python3 analysis/effects.py --part robot    # one part: robot, calib, offline, smoothing, link, stages, camcheck
python3 tools/plot_trajectories.py --groups runs/stack2/run04/perception -o traj_stack2_run04 \
        --robot results/effects/robot_trials_scored.csv
```

## Requirements

- **Mac:** Python 3 with numpy, OpenCV, matplotlib, PyTorch (MPS), and the Grounding DINO, SAM,
  CoTracker3 and Depth Anything V2 (Small) models; ffmpeg for the video tools.
- **Lab PC:** ROS Noetic, MoveIt and the Kortex driver for the Gen3 Lite (the `kinova-gen3-dev` container),
  an Asus Xtion RGB-D camera.

## Known limitations

- The Xtion reads distances about 6% short. The rigid hand-eye fit could not represent that scale, so it was
  compensated at replay (a manual offset and a 1.06/1.05 travel scale), identically for every version.
- The Xtion is only 640×480, so higher-resolution video was never tested with accurate depth.
- `mac_td` is excluded: the Xtion's depth rendered into the MacBook's view is broken.
- `replay.py` does not log why it refuses a plan; 80 of the 92 refusals have no recorded reason.
- One demonstrator, one scene, two cubes and a box.

## Acknowledgments

Thanks to Travis for help with the arm and for the `kinova-gen3-dev` container, and to the University of
Minnesota MnRI lab.
