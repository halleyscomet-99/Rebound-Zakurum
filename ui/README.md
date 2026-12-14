# `ui/` — Pipeline demo panel

A small desktop panel that runs the whole simulated pipeline (MIDI -> stick animation -> stiffness schedule -> MuJoCo)
and scores every note. Recordings it makes go to `ui/out/` (not included).

## Files
| File | What it does |
|---|---|
| `mj_replay.py` | MuJoCo native viewer that replays a simulation recorded by ui/pipeline_demo.py. |
| `pipeline_core.py` | Back-end of the pipeline demo: MIDI -> stick reference -> stiffness schedule -> MuJoCo -> per-note scores. |
| `pipeline_demo.py` | Rebound pipeline demo panel: MIDI -> stick animation (Blender) -> stiffness schedule -> MuJoCo robot. |
