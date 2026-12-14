"""Blender + Phobos: OpenArm v2 drum animation -> joint trajectory CSV (the "animation supplies motion" half).

Make a new animation (imports the URDF with Phobos, keys a demo pattern, saves .blend + CSV):
  ~/Applications/blender-4.2.23-linux-x64/blender -b --python animation/blender_drum.py -- --new
Re-export after editing the keyframes by hand in the Blender GUI:
  ~/Applications/blender-4.2.23-linux-x64/blender -b animation/out/drum.blend --python animation/blender_drum.py

Conventions
- Phobos turns every URDF link into an armature with one bone whose local Y axis is the joint axis,
  so joint angle q = pose-bone rotation about Y (Euler XYZ, radians; same sign and limits as the URDF
  and the MuJoCo model).
- Timeline markers named "hit:<stroke>" mark intended contacts (e.g. hit:full, hit:tap). The sim puts
  the pad where the stick tip is at the first hit marker.
- Export samples the F-curves directly (not frames) at --rate Hz, so the trajectory is smooth at 1 kHz
  regardless of the scene frame rate.
Output: animation/out/drum_traj.csv  (t, openarm_right_joint1..7) and drum_hits.csv (t, stroke)
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
URDF = Path(os.environ.get("OPENARM_DESCRIPTION", HERE.parent.parent / "openarm_description"))
URDF_V2 = URDF / "assets/robot/openarm_v2.0/urdf/example/v2.urdf"
LINKS = [f"openarm_right_link{i}" for i in range(1, 7)] + ["openarm_right_ee_base_link"]   # child link of joint i
JOINTS = [f"openarm_right_joint{i}" for i in range(1, 8)]
POSE = [0.35, 0.08, 0.0, 1.15, 0.0, 0.0, 0.0]         # same base pose as sim/drum_sim.py
FPS = 60          # 80 BPM beats (0.75 s) land on whole frames, so hit markers are exact


def import_openarm():
    import addon_utils
    addon_utils.enable("phobos", default_set=True)
    from phobos import core
    from phobos.blender.io.phobos2blender import createRobot
    # Phobos cannot resolve package:// paths without ROS; write a copy with absolute mesh paths
    txt = URDF_V2.read_text().replace("package://openarm_description/", str(URDF) + "/")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "openarm_v2_abs.urdf"
    tmp.write_text(txt)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    try:
        createRobot(core.Robot(inputfile=str(tmp)))
    except RuntimeError as e:   # final "view selected" needs a 3D viewport; objects are already created
        if "view3d" not in str(e):
            raise
    bpy.context.view_layer.update()
    for ln in LINKS:
        bpy.data.objects[ln].pose.bones[0].rotation_mode = "XYZ"


def add_stick():
    ee = bpy.data.objects["openarm_right_ee_base_link"]
    bpy.ops.mesh.primitive_cylinder_add(radius=0.007, depth=0.40)
    st = bpy.context.active_object
    st.name = "drumstick"
    st.parent = ee
    st.location = (0, 0, -0.068 - 0.20)         # from the pinch point along the gripper axis, like the sim
    mat = bpy.data.materials.new("stick_wood")
    mat.diffuse_color = (0.85, 0.7, 0.45, 1)
    st.data.materials.append(mat)


def key(t, q, hit=None):
    """Keyframe all 7 joints at time t (s). hit: stroke name -> sharp (vector) key + timeline marker."""
    f = t * FPS
    for ln, v in zip(LINKS, q):
        pb = bpy.data.objects[ln].pose.bones[0]
        pb.rotation_euler = (0.0, v, 0.0)
        pb.keyframe_insert("rotation_euler", index=1, frame=f)
    if hit:
        bpy.context.scene.timeline_markers.new(f"hit:{hit}", frame=int(round(f)))
        for ln in LINKS:   # keep the velocity into the contact: no ease-in at the hit key
            fc = _fcurve(ln)
            for kp in fc.keyframe_points:
                if abs(kp.co[0] - f) < 1e-3:
                    kp.handle_left_type = kp.handle_right_type = "VECTOR"


def _fcurve(ln):
    act = bpy.data.objects[ln].animation_data.action
    return next(fc for fc in act.fcurves if fc.data_path.endswith("rotation_euler") and fc.array_index == 1)


def demo_pattern(bpm=80, bars=2):
    """2 bars of 4/4: bar 1 four full strokes, bar 2 accent-tap-tap-tap. Elbow + wrist do the work."""
    period = 60 / bpm
    t0 = 1.0
    strokes = (["full"] * 4 + ["full", "tap", "tap", "tap"])[: 4 * bars]
    up = {"full": (-0.45, 0.10), "tap": (-0.08, 0.02)}     # (wrist J6, extra elbow J4) at the top
    q = list(POSE)
    q_rest = list(POSE); q_rest[5], q_rest[3] = -0.45, POSE[3] + 0.10
    key(0.0, q_rest)
    for i, s in enumerate(strokes):
        tb = t0 + i * period
        nxt = strokes[i + 1] if i + 1 < len(strokes) else "full"
        # preparation: reach the top of THIS stroke 45 % of a beat before the hit
        w, e = up[s]
        qa = list(POSE); qa[5], qa[3] = w, POSE[3] + e
        key(tb - 0.45 * period, qa)
        qh = list(POSE); qh[5] = 0.20                          # contact pose (stick tip on the head)
        key(tb, qh, hit=s)
        # rebound / lift towards the next stroke's height
        w2, e2 = up[nxt]
        qr = list(POSE); qr[5], qr[3] = w2 * 0.6, POSE[3] + e2 * 0.6
        key(tb + 0.25 * period, qr)
    key(t0 + len(strokes) * period + 0.3, q_rest)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 0, int((t0 + len(strokes) * period + 0.5) * FPS)


def export(rate=1000):
    sc = bpy.context.scene
    fps = sc.render.fps / sc.render.fps_base
    fcs = {ln: _fcurve(ln) for ln in LINKS if bpy.data.objects[ln].animation_data}
    t_end = sc.frame_end / fps
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "drum_traj.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t"] + JOINTS)
        n = int(t_end * rate) + 1
        for i in range(n):
            t = i / rate
            row = [fcs[ln].evaluate(t * fps) if ln in fcs else bpy.data.objects[ln].pose.bones[0].rotation_euler[1]
                   for ln in LINKS]
            w.writerow([f"{t:.4f}"] + [f"{v:.6f}" for v in row])
    hits = sorted((m.frame / fps, m.name.split(":", 1)[1]) for m in sc.timeline_markers if m.name.startswith("hit:"))
    with open(OUT / "drum_hits.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "stroke"])
        for t, s in hits:
            w.writerow([f"{t:.4f}", s])
    print(f"EXPORTED {n} samples ({t_end:.2f} s at {rate} Hz), {len(hits)} hits -> {OUT}")


def render_preview(path, every=2):
    """Quick Workbench render of the animation (side view) for checking without the GUI."""
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x, sc.render.resolution_y = 640, 480
    cam = bpy.data.objects.get("drum_cam")
    if cam is None:
        # aim at the right arm (shoulder .. stick tip), looking from the robot's right side
        bpy.context.scene.frame_set(0)
        sh = bpy.data.objects["openarm_right_link1"].matrix_world.translation
        tip = bpy.data.objects["drumstick"].matrix_world.translation
        target = bpy.data.objects.new("drum_cam_target", None)
        bpy.context.scene.collection.objects.link(target)
        target.location = ((sh.x + tip.x) / 2 + 0.1, (sh.y + tip.y) / 2, (sh.z + tip.z) / 2 - 0.1)
        bpy.ops.object.camera_add(location=(target.location.x, target.location.y - 1.6, target.location.z + 0.15))
        cam = bpy.context.active_object
        cam.name = "drum_cam"
        c = cam.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    sc.camera = cam
    sc.render.image_settings.file_format = "PNG"
    sc.frame_step = every
    sc.render.filepath = str(path) + "_"
    bpy.ops.render.render(animation=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", action="store_true", help="import the URDF and key the demo pattern")
    ap.add_argument("--rate", type=int, default=1000)
    ap.add_argument("--render", action="store_true", help="also render preview PNG frames")
    a = ap.parse_args(argv)
    if a.new:
        import_openarm()
        add_stick()
        demo_pattern()
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "drum.blend"))
        print(f"SAVED {OUT / 'drum.blend'}")
    export(a.rate)
    if a.render:
        render_preview(OUT / "preview" / "f")


if __name__ == "__main__":
    main()
