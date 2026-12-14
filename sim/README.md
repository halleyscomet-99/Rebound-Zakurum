# `sim/` — MuJoCo simulation: the digital twin, kit model, stiffness and grip studies

The twin used for planning, safety checks and the impedance studies: OpenArm v1/v2 arms, the DED-70 kit
(`ded70.py`, `ded70_cad.py`, `kit_bimanual.py`), the robot's own armour from CAD (`robot_cad.py`), transition matrices
for hand assignment, and the stick-pivot / grip studies that led to the motorised compliant gripper.

`sim/out/kit/` holds the shared calibration (`calib.json`), the T2c transition matrix and the kit placement used by
the E4 baseline. Other files in `sim/out/` are small study results; videos are not included.

## Files
| File | What it does |
|---|---|
| `calibrate_method.py` | Per-method, per-piece impact calibration (CALIBRATION set: synthetic single-piece sequences, no song material). |
| `ded70.py` | Donner DED-70 electronic drum kit as MuJoCo primitives, laid out by sim/ded70_layout.yaml. |
| `ded70_cad.py` | DED-70 pad / cymbal shapes from the kit CAD (Onshape export ~/Downloads/drum.step, 2026-12-09). |
| `dm4310_pivot_check.py` | Does a geared motor on the stick pivot (OpenArm J8 = DM4310, 10:1) kill the natural rebound? (MuJoCo, OD model) |
| `double_stroke_control.py` | Where can the energy for the second note of a passive double stroke come from? (sprung pivot, OpenDrummer J7) |
| `drum_sim.py` | OpenArm v2 drumming in MuJoCo: does joint stiffness (EMG-style k) change the stroke outcome? |
| `excerpt_bench.py` | Excerpt bench for collision-aware planning: short song windows (real Bi-LSTM motion, robot sticking) where the free-tip planners (N4 / N4c / R3) produced most unintended contacts (2026-11-30: ride -> tom2, crash -> hihat… |
| `fulcrum_sim.py` | How should OpenArm 2 hold the stick? Rigid clamp (A) vs a pivot fulcrum squeezed by the gripper (C). |
| `gain_schedule.py` | Phase-dependent gain scheduling sweep (rule-based adaptive impedance, baseline C of the impedance study). |
| `kit_bimanual.py` | Both OpenArm v1 arms + the full DED-70 kit in MuJoCo: model, strike targets, IK, reachability, kit placement. |
| `kit_calibrate.py` | Calibrate the full-kit stroke: planned impact speed / time -> what MuJoCo produces (lag and speed gain). |
| `pivot_resonance.py` | Is the O4 velocity scatter a stick-pivot resonance? Re-simulate saved plans (no re-planning) with the pivot stiffness k in K (natural frequency sqrt(k / I) / 2 pi = 5.5 / 7.8 / 11 / 15.6 Hz) and the damping scaled with s… |
| `play_animation.py` | Play a Blender joint trajectory on the simulated OpenArm v2 with a stiffness schedule. |
| `play_stick_anim.py` | Motion line, end to end in simulation: MIDI -> MIDIAnimator stick animation -> OpenDrummer arm (MuJoCo) -> hits. |
| `rebound_authority.py` | How much can stiffness control the rebound? Rigid J7 mount vs a passive pivot (MuJoCo, OpenDrummer model). |
| `rebound_metrics.py` | Natural rebound vs stick-pivot damping: is the rebound still there once the double strikes are gone? |
| `robot_cad.py` | The real robot's shape (armour, head, skirt, V11.2 grippers) from the CAD model, on the sim arm (KIT_ROBOT_MESH=cad, default off = E4 model unchanged). |
| `stroke_feasibility.py` | Stroke feasibility map: the shortest descent (apex -> impact) the robot executes correctly, as a function of the target impact speed, the preparation height and the drum. |
| `stroke_rate_sweep.py` | Can passive stick rebound extend the stroke rate the arm can play? Rigid J7 mount vs a sprung pivot (MuJoCo). |
| `transition_bench.py` | Transition bench for collision-aware planning: the two drum changes that produce most unintended contacts (ride -> tom2, crash -> hihat; song runs 2026-11-30), one arm, the other hanging down. |
| `transition_matrix.py` | Robot-specific transition model: per arm, the minimum impact-to-impact time between two kit pieces. |
| `transition_matrix_method.py` | Transition matrix of a FROZEN method (default T2c): the same protocol as sim/transition_matrix.py (per arm, piece pair, level soft 40 / medium 80 / loud 115; sustained alternation i-j-i-j, 4 hits; grid of T; T_plan then … |
