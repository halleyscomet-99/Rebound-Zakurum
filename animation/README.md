# `animation/` — Animatronics layer: MIDI -> keyframed stick animation in Blender -> joint trajectory

Run inside Blender 4.2 LTS with Phobos 2.0.2 (URDF import) and MIDIAnimator (procedural drumstick rig, loaded at runtime
from `~/Applications/MIDIAnimator_36a7888`, not copied here).

```bash
blender -b --python animation/blender_drum.py -- --new          # import the OpenArm URDF, key a demo pattern, export
blender -b --python animation/midi_to_stick.py -- --midi <file.mid> --start 0 --dur 20 --name soul4
python sim/play_animation.py --k-csv sim/out/k_schedule_gmr.csv  # play it on the simulated arm with a stiffness schedule
```
`animation/out/` keeps the exported trajectories and stick curves (csv); `.blend` files and previews are not included.

## Files
| File | What it does |
|---|---|
| `blender_drum.py` | Blender + Phobos: OpenArm v2 drum animation -> joint trajectory CSV (the "animation supplies motion" half). |
| `midi_to_stick.py` | MIDI -> drumstick animation, using MIDIAnimator's procedural drumstick rig (run inside Blender). |
