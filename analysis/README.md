# `analysis/` — runtime subset only

The experiment scripts and their results are **not** part of this repository (they stay in the working repo).
What remains here is only what the rest of the code imports or reads at run time:

| File | Used by |
|---|---|
| `sticking.py`, `sticking_robot.py` | hand assignment in `motion/kit_retarget.py`, `motion/train_bilstm_midi.py`, `sim/excerpt_bench.py` |
| `objective_ablation.py`, `velocity_ablation.py`, `expressiveness_transfer.py`, `liveliness.py` | method settings for `sim/calibrate_method.py`, `sim/transition_matrix_method.py`, `sim/transition_bench.py`, `sim/excerpt_bench.py` |
| `diag_root_drift.py` | MMIP root-drift check used by `motion/mmip_v3.py` |
| `report/showcase/human_poses.json`, `natural_poses_design.json` | strike poses for `robot/pose_kit.py` |
| `report/showcase/natural_poses_20261210.json` | strike poses for `robot/stroke_lab.py` |
| `report/showcase/real1/align_poses.json` | example input of `robot/pose_kit.py --poses` |
| `report/showcase/real2/render_layout_aligned.yaml` | aligned kit layout for `robot/real_song.py` and `robot/real_song_video.py` (run outputs are written next to it) |
| `report/match_human/human_curves.json` | human stiffness templates for `ui/pipeline_core.py` |
| `report/train_kcurve.json` | trained stiffness curves, default input of `robot/sim2real.py` |

Scripts that write results (motion training, studies in `sim/`) create their own folders under `analysis/report/`;
`.gitignore` keeps those out of the repository.
