# `data/` — what is here and what is not

This folder holds the small data the code needs to run and the results' inputs. Raw recordings, robot run logs and
videos are **not** included (see the table at the end for where they live and how to rebuild them).

```
data/
├── external/
│   ├── MMIP/          drummer motion capture + audio + MIDI (14 takes, 2024-09-03), as received
│   └── groove/        a few Groove MIDI Dataset files used for demos and held-out tests
├── sessions/          metadata of the 8 human recording sessions (no signals)
├── processed/
│   ├── 2026-*/        per-session strike tables and features (from scripts/process_session.py)
│   ├── strokes/       stroke / grip classifier results
│   └── mmip_v3.1/     MMIP training set, 60 Hz pose + audio + MIDI per take (motion/mmip_v31.py)
├── figures/           session figures + CAPTIONS.md
└── robot/             calibration of the real robot and the kit (read by robot/*.py)
```

## `external/`
| Folder | Source | Used by |
|---|---|---|
| `MMIP/` | MMIP drum performance dataset (FBX motion capture at 60 fps, `Drums.wav`, `Midi.MID` per take) | `motion/mmip_dataset.py` and the motion models |
| `groove/` | Groove MIDI Dataset (Gillick et al., ICML 2019), CC BY 4.0 | `motion/demo_groove.py`, `animation/midi_to_stick.py` |

The motion scripts read the **extracted** MMIP takes from `data/external/mmip/<take>/` (one folder per take with the
`.fbx`, `Drums.wav` and `Midi.MID`). `MMIP/` keeps the dataset as received (`<take>/Data/...`); extract or link each take
into `data/external/mmip/` before rebuilding the training set. The prepared training set `processed/mmip_v3.1/` is
included, so the motion models train and the retargeting runs without this step.

The full Groove audio renders used for the held-out onset test (`groove_audio/`, 11 GB) are not included; they come
from the Groove MIDI Dataset download.

## `sessions/`
One folder per recording session (`<YYYY-MM-DD>_S<NN>`): `session_meta.json` (armband placement, channel groups, pad
settings, take list), `mvc.json` (per-channel maximum voluntary contraction of that wearing) and notes where present.
All sessions are one subject (the author).

| Session | Content |
|---|---|
| 2026-10-08_S01 | free / dead / double / buzz takes, alternating free-dead takes (week 1) |
| 2026-10-15_S01, _S02 | alternating and graded-grip takes (g0–g3) |
| 2026-10-16_S01 | upper-arm Myo test (biceps / triceps) |
| 2026-10-22_S01 | Myo teleoperation of the robot arm |
| 2026-11-05_S01, _S02 | two Myos, mixed and graded takes with RealSense video (stick-tip tracking) |
| 2026-12-10_S01 | live EMG demo (free / dead degrees for the simulated robot), RealSense colour + depth |

## `robot/`
| File | What it is |
|---|---|
| `kit_taught.json`, `kit_taught_loose_right.json`, `demo_taught_right.json` | hand-taught contact and lifted poses per (arm, piece) |
| `teach_paths/` | taught go-home paths; cymbals are reached only along these |
| `pose_kit_contacts.json`, `pose_kit_contacts_natural.json` | kit contact poses; `_natural` is the aligned kit used by `robot/real_song.py` |
| `pose_like1210.json`, `pose_new_20261212.json` | re-posed strike poses (more upright stick) verified on the robot |
| `kit_check_results.json`, `probe_touches.json`, `tip_probe/`, `skirt_probe/` | kit / cymbal / armour positions measured with the arm |
| `stick_calib*.json` | stick-tip calibration per gripper (camera-based) |
| `j8_bench/grip_levels_can_{left,right}.json` | J8 grip-cam angles for loose / medium / tight per arm |
| `contact_v1_left.json`, `model_calib.json`, `gravity_check*_left.json` | contact model, twin calibration and gravity checks |

## Not included
| What | Size | Where it lives | How to rebuild |
|---|---|---|---|
| Raw human recordings (`data/raw/<session>/takes/*`: EMG, IMU, MIDI, video) | ~8.5 GB | the GHOST working repo | record with `scripts/` |
| Robot run logs (joint logs, per-run MIDI, stroke-lab csv) and robot videos | ~89 GB | the GHOST working repo (`data/robot/`) | produced by every `robot/` run |
| Other MMIP variants (`mmip_v2`, `mmip_v3`, `mmip_aug`, ...) | ~0.7 GB | GHOST `data/processed/` | `motion/mmip_dataset.py`, `mmip_v3.py`, `audio_augment.py` |
| Groove audio renders | 11 GB | Groove MIDI Dataset | download |
| Model checkpoints and generated motion (`motion/out/`) | ~4 GB | GHOST | `motion/train_*.py` |
