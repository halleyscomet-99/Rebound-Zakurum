"""MIDI -> drumstick animation, using MIDIAnimator's procedural drumstick rig (run inside Blender).

The motion is produced by an existing, third-party animation tool, not by us:
  - MIDIAnimator (jamesa08/MIDIAnimator, GPL-3.0), commit 36a7888, custom_animation_files/drumsticks.py:
    DrumstickInstrumentNew.evalDrumstickMotion/evalDrumstickHitMovement keyframe the stick angle
    (windup -> hit -> recoil -> rest) for every note; Blender's Bezier F-curve interpolation fills in between.
  - Its source is loaded at runtime from ~/Applications/MIDIAnimator_36a7888 (not copied into GHOST).
We only (1) pick the snare notes of a Groove MIDI file, (2) give the rig one stick, and (3) sample the
resulting stick-angle F-curve at 1 kHz and convert it to stick-tip height above the head:
    tip_z = L * sin(theta),  L = fulcrum-to-tip distance (default 0.27 m; a 16" stick held ~1/3 from the butt).

Usage:
  ~/Applications/blender-4.2.23-linux-x64/blender -b --python animation/midi_to_stick.py -- \
      --midi data/external/groove/groove/drummer7/eval_session/4_soul-groove4_80_beat_4-4.mid \
      --start 0 --dur 20 --name soul4
Outputs animation/out/stick_<name>.csv (t, tip_z, theta_deg, hit) and stick_<name>_hits.csv (t, velocity, note).
"""
import argparse
import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy

MA_ROOT = Path.home() / "Applications" / "MIDIAnimator_36a7888"
REPO = Path(__file__).resolve().parents[1]


def save_blend(scene, rot, notes, t_end, a, path):
    """Viewing only: a stick mesh parented to MIDIAnimator's rotating empty (the stick lies along +Y, the rig
    rotates it about X, so theta > 0 lifts the tip), a pad under the tip, a side camera, and a timeline marker
    per note ("v<velocity>"). Nothing here feeds the CSV."""
    import math as _m
    # MIDIAnimator also keys location.z = radians(angle), one frame early (drumsticks.py evalDrumstickHitMovement);
    # it is not a hand height (it would lift the pivot ~0.8 m) and the CSV never uses it -> muted for viewing.
    for fc in rot.animation_data.action.fcurves:
        if fc.data_path == "location":
            fc.mute = True
    rot.location = (0, 0, 0)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.007, depth=a.L, location=(0, a.L / 2, 0), rotation=(_m.pi / 2, 0, 0))
    stick = bpy.context.active_object
    stick.name = "Stick"
    stick.parent = rot
    bpy.ops.mesh.primitive_cylinder_add(radius=0.10, depth=0.02, location=(0, a.L, -0.017))
    bpy.context.active_object.name = "Pad"
    cam = bpy.data.objects.new("SideCam", bpy.data.cameras.new("SideCam"))
    scene.collection.objects.link(cam)
    cam.location, cam.rotation_euler = (1.3, a.L / 2, 0.12), (_m.radians(90), 0, _m.radians(90))
    scene.camera = cam
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 2))
    for n in notes:
        scene.timeline_markers.new(f"v{n.velocity}", frame=round(n.timeOn * scene.render.fps))
    scene.frame_start, scene.frame_end = 0, int(t_end * scene.render.fps)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    print(f"[midi_to_stick] saved {path} (open in Blender, press Space to play; markers = notes)")


def load_midianimator():
    sys.path.insert(0, str(MA_ROOT))
    import MIDIAnimator  # noqa: F401  (package import; bundles its own mido)
    from MIDIAnimator.data_structures.midi import MIDIFile
    src = (MA_ROOT / "custom_animation_files" / "drumsticks.py").read_text()
    # keep the class/function definitions; drop the author's scene-specific script at the bottom
    cut = src.index("#file = MIDIFile(")
    import types
    mod = types.ModuleType("midianimator_drumsticks")
    sys.modules[mod.__name__] = mod          # dataclasses need the module registered
    exec(compile(src[:cut], str(MA_ROOT / "custom_animation_files" / "drumsticks.py"), "exec"), mod.__dict__)
    return MIDIFile, mod.__dict__


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi", required=True)
    ap.add_argument("--notes", default="38,40", help="MIDI notes to play (GM snare head, rim)")
    ap.add_argument("--start", type=float, default=0.0, help="segment start in the MIDI file (s)")
    ap.add_argument("--dur", type=float, default=20.0, help="segment length (s)")
    ap.add_argument("--lead", type=float, default=1.0, help="time before the first hit in the output (s)")
    ap.add_argument("--L", type=float, default=0.27, help="fulcrum-to-tip length (m)")
    ap.add_argument("--rate", type=float, default=1000.0, help="output sample rate (Hz)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--save-blend", action="store_true",
                    help="also save animation/out/stick_<name>.blend with a visible stick + pad to watch in Blender")
    a = ap.parse_args(argv)

    MIDIFile, ma = load_midianimator()
    notes_wanted = {int(n) for n in a.notes.split(",")}

    # ---- notes from the MIDI file (MIDIAnimator's own parser) ----
    mf = MIDIFile(str(Path(a.midi).resolve()))
    notes = sorted((n for tr in mf.getMIDITracks() for n in tr.notes
                    if n.noteNumber in notes_wanted and a.start <= n.timeOn < a.start + a.dur),
                   key=lambda n: n.timeOn)
    if len(notes) < 2:
        sys.exit(f"only {len(notes)} matching notes in the segment")
    shift = a.lead - notes[0].timeOn
    for n in notes:
        n.timeOn += shift
        n.timeOff += shift

    # ---- minimal one-stick rig ----
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = 120, 1.0
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rot = bpy.data.objects.new("StickRot", None)
    scene.collection.objects.link(rot)

    import dataclasses
    defaults = {f.name: f.default for f in dataclasses.fields(ma["DrumstickSettings"])
                if f.default is not dataclasses.MISSING}   # windup/hit/recoil/rest times + angles
    settings = SimpleNamespace(**defaults, obj=rot, stickRotObj=rot, notesToPlay=notes)

    inst = object.__new__(ma["DrumstickInstrumentNew"])
    inst.sticksParameters = [settings]
    inst.drumRotKeyframes = {}
    inst.evalDrumstickHitMovement()          # MIDIAnimator writes the keyframes

    fc = next(f for f in rot.animation_data.action.fcurves
              if f.data_path == "rotation_euler" and f.array_index == 0)

    # ---- sample ----
    t_end = notes[-1].timeOn + settings.recoilTime + settings.restTime + 0.5
    out = REPO / "animation" / "out"
    out.mkdir(parents=True, exist_ok=True)
    hit_frames = {round(n.timeOn * a.rate) for n in notes}
    with open(out / f"stick_{a.name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "tip_z", "theta_deg", "hit"])
        for i in range(int(t_end * a.rate) + 1):
            t = i / a.rate
            th = fc.evaluate(t * scene.render.fps)
            w.writerow([f"{t:.4f}", f"{a.L * math.sin(th):.5f}", f"{math.degrees(th):.3f}", int(i in hit_frames)])
    if a.save_blend:
        save_blend(scene, rot, notes, t_end, a, out / f"stick_{a.name}.blend")
    with open(out / f"stick_{a.name}_hits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "velocity", "note"])
        for n in notes:
            w.writerow([f"{n.timeOn:.4f}", n.velocity, n.noteNumber])
    print(f"[midi_to_stick] {len(notes)} hits, {t_end:.1f}s -> {out}/stick_{a.name}.csv "
          f"(windup {settings.windupValue} deg, recoil {settings.recoilValue} deg, L={a.L} m)")


main()
