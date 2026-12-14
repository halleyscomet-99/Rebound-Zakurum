# Rebound

**Learning Human-Inspired Contact Behaviors for Animation-Driven Robotic Drumming**

Rebound is a bimanual drumming robot, **ZAKURUM**: two 7-DoF OpenArm arms in 3D-printed, Gundam-inspired armour,
playing a Donner DED-70 electronic kit. Most drumming robots follow a position trajectory with fixed stiffness, so
every hit sounds the same. Rebound adds the layer human drummers use at contact: how stiff the arm is and how tightly
the stick is held, which is what makes a stroke free, dead, double or buzz.

The system has two pipelines that meet in a MuJoCo digital twin:

```
 drum score ──► Music-to-Motion ───────► joint trajectories ─┐
 (MIDI)         animation, hand assignment,                  │
                motion prior, retargeting                    ├─► MuJoCo twin ──► ZAKURUM on the real kit
 drummer ─────► EMG-to-Interaction ─────► stiffness + grip  ─┘   (calibrated,    (variable impedance,
 (EMG, IMU,     co-contraction, grip, stroke type,               safety guard)    J8 grip, USB-MIDI scoring)
  MIDI, camera) stiffness learned in the twin
```

## Repository layout

| Folder | What is in it | README |
|---|---|---|
| `scripts/` | human data collection: Myo EMG/IMU, DED-70 MIDI, RealSense, calibration, recording, EMG processing, live stiffness | [scripts/README.md](scripts/README.md) |
| `motion/` | Music-to-Motion: music features, MMIP training data, Bi-LSTM / EDGE motion models, retargeting | [motion/README.md](motion/README.md) |
| `animation/` | animatronics layer: MIDI -> keyframed stick animation in Blender (MIDIAnimator, Phobos) -> joint trajectory | [animation/README.md](animation/README.md) |
| `sim/` | MuJoCo twin, DED-70 kit model, transition matrices, stiffness / grip / pivot studies | [sim/README.md](sim/README.md) |
| `robot/` | the real robot: stroke lab, song player, kit teaching and alignment, cameras, twin guard, J8 gripper | [robot/README.md](robot/README.md) |
| `analysis/` | only the modules and pose / curve files the other code needs at run time (the experiment scripts are not included) | [analysis/README.md](analysis/README.md) |
| `ui/` | pipeline demo panel | [ui/README.md](ui/README.md) |
| `data/` | calibration, session metadata, processed features, MMIP and Groove data (no raw recordings, no run logs) | [data/README.md](data/README.md) |
| `models/` | stroke and grip classifiers, MediaPipe models | [models/README.md](models/README.md) |
| `config/` | take lists for the recording sessions | [config/README.md](config/README.md) |

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Also needed, next to this repository (`~/Github/`):
* `openarm_mujoco` (enactic) — the OpenArm MJCF models used by the twin (`OPENARM_MUJOCO` overrides the path);
* `openarm_description` (enactic) — URDF for Blender / Phobos;
* `openarm_can` Python bindings — CAN driver for the real arms (Damiao motors, MIT mode);
* Blender 4.2 LTS with Phobos 2.0.2, and MIDIAnimator (`~/Applications/MIDIAnimator_36a7888`) for `animation/`.

## Main results and how to get them

| Result | Command / place |
|---|---|
| End-to-end note F1 0.887, velocity correlation 0.97 (simulation, held-out phrases) | frozen baseline E4: tag `rebound-e4-frozen` of the working repo (source snapshot, inputs, results) |
| Audio drives the Bi-LSTM's hit timing (aligned vs shifted audio, 14 takes) | `motion/train_bilstm.py` |
| Free vs dead from pre-impact EMG (AUC 1.00); grip from EMG R² 0.60 vs kinematics −0.20 | `scripts/process_session.py`, `data/processed/<session>/` |
| Stroke recognition across sessions (EMG 0.91 vs IMU 0.72–0.81) | `data/processed/strokes/`, `models/stroke_*.joblib` |
| Learned stiffness + grip: free 293 mm vs dead 66 mm rebound (twin) | `analysis/report/train_kcurve.json`, `robot/sim2real.py` |
| Grip pivot vs arm authority over rebound | `sim/rebound_authority.py`, `sim/fulcrum_sim.py` |
| Real robot: live EMG-decided free / dead / double / buzz strokes | `robot/stroke_lab_mj.py --emg-udp`, `robot/emg_sim_strokes.py` |
| Real robot: two-handed pieces with cymbals | `robot/real_song.py play --new-poses --natural-way [--cym-demo] --midi` |

## Working with the real robot

* Keep the twin view open (`robot/live_view.py`) and someone at the robot for every motor run.
* Every plan is checked by `robot/twin_guard.py` before it is sent; do not relax a check and launch in the same step.
* Cymbals are reached only along the taught go-home paths (`data/robot/teach_paths/`). The kit is placed by a person;
  the robot adapts its poses (`robot/tip_probe.py`, `robot/tilt_pose.py`).
* An arm left holding is brought back with `robot/return_rest.py`. Stop processes by PID.

## Data policy

Raw recordings (~8.5 GB), robot run logs and videos (~89 GB), model checkpoints and generated motion are not part of
this repository. `data/README.md` lists what is included, what is not, and how to rebuild it. All human data is from
a single subject (the author).

## References

Groove MIDI Dataset (Gillick et al., ICML 2019) · MIDIAnimator (jamesa08) · Phobos (von Szadkowski & Reichel, JOSS 2020) ·
MMIP drum performance dataset (Kyriakou, Charalambous & Aristidou, MIG 2025) · 6D rotations (Zhou et al., CVPR 2019) ·
Dahl, Acta Acustica 2004 · MuJoCo (Todorov et al., IROS 2012) · MediaPipe (Lugaresi et al., 2019) ·
GMM-GMR (Calinon et al., IEEE SMC-B 2007) · Differential evolution (Storn & Price, 1997) · OpenArm (Enactic).
