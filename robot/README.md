# `robot/` — Real robot: bimanual OpenArm (ZAKURUM) on the DED-70 kit

Drivers, calibration tools, the stroke lab and the song player for the real robot. Every motion is replayed in the
MuJoCo twin first (`twin_guard.py`) and refused if the stick, the other arm or the armour comes too close.

**Before any run:** open the twin view (`python robot/live_view.py`), make sure someone is at the robot, and never use
short timeouts on real runs. Arms that are left holding are brought back with `return_rest.py`.

Key entry points:
```bash
python robot/live_view.py                                              # twin + camera view, keep it open
python robot/real_song.py play --new-poses --natural-way --midi        # two-handed piece, scored over USB MIDI
python robot/real_song.py play --new-poses --natural-way --cym-demo --midi   # ride + crash piece
python robot/stroke_lab_mj.py run --natural --piece tom2 --grid E --pose-ref 22 22 -23 35 22 5 55 \
       --contact-shift 0.01 --route-speed 1.0 --emg-udp 127.0.0.1:9101 --emg-dur 60     # live EMG strokes
python robot/emg_sim_strokes.py --udp 127.0.0.1:9101                   # EMG stream for the stroke lab
python robot/return_rest.py --side right --untwist                     # bring an arm back to rest
python robot/midi_to_wav.py data/robot/<stamp>_real_song_midi.json     # listen to a run
```
Calibration files read by these scripts live in `data/robot/` (taught poses, kit contacts, grip levels).

## Files

### Run the robot

| File | What it does |
|---|---|
| `bimanual_play.py` | Bimanual drumming on the real OpenArm from TAUGHT poses (robot/kit_teach.py), no camera. HARDWARE-UNTESTED. |
| `demo_free_dead.py` | Free vs dead stroke demo on the real OpenDrummer arm (stick bolted to J7, no gripper). |
| `echo_demo.py` | EMG echo demo (2026-12-10): the human plays N hits on the snare with the Myo on the forearm; the robot answers on tom2 with N hits whose stiffness follows the human's grip tension (k) of each hit. |
| `mj_stroke.py` | Multi-joint strokes for robot/real_song.py (user 2026-12-11: "not only the wrist: several joints together - that is the point of the research"). After robot/stroke_lab_mj.py: per piece, the calibrated stick tip moves on … |
| `null_move.py` | Move a joint away from its hard stop while the stick stays put (2026-12-11, user: "near a hard stop, IK the other joints so the gripper reaches the same place, and avoid collisions"). |
| `real_song.py` | The showcase re-arranged for the REAL kit as aligned on 2026-12-11 (data/robot/pose_kit_contacts_natural.json). |
| `real_song_video.py` | Twin video of a robot/real_song.py plan: both arms in the guard's kit model (same twin as the safety check), seen from the real camera's line of sight, the struck piece's shell flashing briefly, no text, and a synthesize… |
| `replay.py` | Replay a planned joint trajectory (e.g. a generated drummer motion retargeted by motion/retarget_mmip.py) on the real OpenDrummer arm, with the same MIT law, feedforward and safety stops as robot/sim2real.py. |
| `return_rest.py` | Bring one arm that was left holding near a piece back to its hanging rest along that piece's path, then switch it off (2026-12-12: stroke_lab_mj was killed mid-run and left the right arm holding above tom2). |
| `side_path.py` | Rest <-> working pose by way of the side: the arm swings OUT first (J2 abduction), moves the other joints while it is out, then swings in, so the forearm / gripper never sweeps in front of the robot's armour skirt (user … |
| `stroke_lab.py` | Stroke lab on the real kit: which commands give a FREE, DEAD, DOUBLE and BUZZ stroke (2026-12-10). One arm, one piece, the V11.2 grip as it is now (J8 motor NOT driven: the cam holds its current clamp). |
| `stroke_lab_mj.py` | Stroke lab, MULTI-JOINT strokes + J8 grip (2026-12-10, after stroke_lab.py: user "too quiet, adjust J8, use multiple joints, not one"). |
| `stroke_lab_pose.py` | Wrist-stroke contact pose for robot/stroke_lab.py: the calibrated tip on the piece 3 cm from its centre towards the shoulder, J7 moving the tip along the face normal, stick ~15 deg to the face, near the natural pose, arm… |
| `stroke_panel.py` | Stroke panel: pick FREE / DEAD / DOUBLE / BUZZ, tune its numbers (J8 grip included), hit the real drum, save presets (2026-12-10, user request). Built on robot/stroke_lab_mj.py (multi-joint stroke along the face normal, … |
| `tilt_pose.py` | A more upright stick at the same strike point (user 2026-12-11: "the stick could hit standing up - why sideways?"). |

### EMG streams and teleoperation

| File | What it does |
|---|---|
| `arm_teleop.py` | Whole-arm Myo teleoperation of one OpenArm arm: the two Myo IMUs give the motion, forearm EMG the stiffness. |
| `emg_sim_stream.py` | SIMULATED forearm EMG stream for demos: a live window plus the same UDP 't,k,cci' lines as scripts/live_stiffness.py --udp, so robot/demo_free_dead.py --emg-udp (or sim2real teleop) cannot tell the difference. |
| `emg_sim_strokes.py` | SIMULATED forearm EMG stream that drives the stroke TYPE and the DYNAMIC of the right hand (2026-12-12 demo). No sensor: the window says SIMULATED. Two features go out as UDP 't,k,a' lines (~60 Hz): k co-contraction 0..1… |

### Safety and the twin view

| File | What it does |
|---|---|
| `live_view.py` | Live view for every robot run: the MuJoCo twin following the real joints + the RealSense picture (with the twin's pad rims / sticks drawn on it), recorded to mp4. Start it BEFORE a run, leave it open; it never commands t… |
| `skirt_probe.py` | Measure where the real skirt (tassets) is, against the twin (2026-12-10: the right wrist hit the real skirt on a route whose twin kept 5 cm from the CAD skirt). |
| `twin_guard.py` | Collision guard for real-robot runs: every commanded joint path is replayed in the MuJoCo twin (CAD armour + CAD kit + CAD stick, sim/robot_cad.py, sim/ded70_cad.py) BEFORE the motors are enabled; a path through the armo… |
| `wrist_test.py` | Wrist (J7) check in free air: hanging -> side path -> taught READY pose, then J7 alone visits the angles the playing start needs (hover = contact + 15 deg, start = contact + 43 deg), then back. Shows whether J7 can lift … |

### Kit teaching, alignment and probing

| File | What it does |
|---|---|
| `kit_check_ui.py` | A window to verify every (arm, piece) of the aligned kit on the real robot (2026-12-11, user: "give me a UI to check that each hand hits each drum correctly"). |
| `kit_locate.py` | Locate the DED-70 pieces from their AprilTags with every registered camera (robot/kitcam.yaml cameras that have data/robot/kitcam/<cam>/handeye.json, from cam_handeye.py or cam_touch.py). |
| `kit_overlay.py` | Check the whole chain on ONE camera image: the sim kit (a layout yaml) and the sim sticks (live joint angles, CAD stick mount + J7 offsets of data/robot/model_calib.json) projected into the camera with its hand-eye. If t… |
| `kit_place_guide.py` | Live guide for arranging the real DED-70 like the sim kit (analysis/design_kit.py -> data/robot/kitcam/ded70_layout_human.yaml). RealSense view with, per piece: green ring = where the face should be (design), drawn in th… |
| `kit_probe.py` | MIDI contact probing: find each piece's real strike pose from the camera-measured kit (robot/kit_locate.py), so robot/bimanual_play.py can play without teaching. HARDWARE-UNTESTED. |
| `kit_teach.py` | Teach the DED-70 kit to both arms by hand (motors OFF): one contact pose per (arm, piece), one tip-lifted pose per arm. |
| `pose_kit.py` | Place the real kit under the robot's own sim hit poses (2026-12-09, user: "put the arms where the sim hits each piece, I place the drum marker under the stick tip"). No camera / layout involved: the drums end up wherever… |
| `probe_kit.py` | Measure where the real kit pieces are with the arm as a probe (2026-12-09, user: "my teaching only says the stick tip touched the tag; it does not mean the robot has to play with the pose I showed"). Motors OFF. |
| `tag_view.py` | Live camera view with the kit tags marked (id, piece; green = seen) and a list of the pieces NOT seen, for setting up the camera so it sees every tag. Press q to quit. Moving the camera invalidates the registration: re-r… |
| `teach_session.py` | Guided teaching session, motors OFF: hold an arm in place, press Enter to record the pose. Same output as robot/kit_teach.py (data/robot/kit_taught.json), so robot/bimanual_play.py uses it directly. |
| `tip_probe.py` | Measure where the user placed a piece (2026-12-11: "only I decide where the cymbals go; adjust the robot to them"). |

### Cameras and stick calibration

| File | What it does |
|---|---|
| `cam_calib.py` | Head camera intrinsics from a printed checkerboard (robot/kitcam.yaml: checkerboard). |
| `cam_handeye.py` | Camera pose in the robot frame from a tag fixed on each V11.2 gripper (robot/kitcam.yaml tags.gripper), motors OFF. |
| `cam_register.py` | Camera -> robot registration WITHOUT moving the robot: the RealSense depth cloud of the robot's own body (torso, display skirt, head, shoulder covers + screen: rigid, from the CAD, sim/robot_cad.py) is aligned to the twi… |
| `cam_touch.py` | Register a camera to the robot frame by touching tag centres with the stick tip (motors OFF). Use it for a camera that cannot see the grippers (e.g. the head camera); it needs robot/stick_calib.py first. |
| `head_cam_view.py` | Live view of the robot head camera with AprilTag (tag25h9) detection, for aiming the camera at the kit. |
| `kitcam.py` | Shared pieces of the camera kit localisation (robot/cam_calib.py, cam_handeye.py, stick_calib.py, kit_locate.py). |
| `raise_and_look.py` | Raise one arm along the side path (NOT via the taught ready pose) to a given pose, hold it while the RealSense saves frames (marker colour tuning), and come back the same way. Guard-checked with clearance margins first. |
| `rs_record.py` | Record the RealSense colour stream to an mp4, plus a csv of wall-clock time per frame (to line it up with the robot logs, which use time.monotonic()/wall time). Stops after --dur s or on Ctrl-C / SIGTERM. |
| `stick_calib.py` | Calibrate the real stick on one arm with the camera, the robot moving itself (2026-12-10, user: "can you adjust the poses and record yourself"). Needs a registered camera (data/robot/kitcam/<cam>/handeye.json) that sees … |
| `stick_track.py` | Measure where the stick TIP really is on each gripper: a coloured marker on the tip, the RealSense (colour + depth, registered with cam_handeye.py), the arm joints (motors OFF, moved by hand) -> the tip position in link7… |
| `stick_track_auto.py` | The robot moves one arm itself through poses above its taught pieces while the RealSense tracks the red tape on the stick tip (robot/stick_track.py does the fit). Path: hanging -> side path -> taught READY -> hover over … |

### Gripper (J8) and bring-up

| File | What it does |
|---|---|
| `arm_bringup.py` | OpenArm bring-up: read every motor, then move one joint at a time, slowly. |
| `j8_bench.py` | V11.2 bench P0/P1: set and hold the J8 grip cam, arm motors OFF. Logs J8 angle and torque. |
| `j8_map.py` | Map the V11.2 grip cam: J8 torque vs angle from the open hard stop, to find where the pads start to clamp the stick (2026-12-10: the 2026-12-04 note "contact ~39 deg past the stop" was wrong, +39 is already very tight). … |
| `rebound_probe.py` | Rebound control authority on the real arm: strike-and-release strokes at several wrist stiffnesses. |
| `sim2real.py` | Sim2real on one OpenArm arm (default: left arm on can_left): same pose, same stroke, same MIT law as sim/drum_sim.py. |

### Listening to runs

| File | What it does |
|---|---|
| `midi_fill.py` | A real run's DED-70 recording with the missed planned notes filled in, as a .mid; optionally played back on the DED-70 itself (its own sounds, over USB MIDI) and recorded from the PC's audio input (needs a cable from the… |
| `midi_to_wav.py` | Listen to a real run: the DED-70 notes recorded by real_song.py play (<stamp>_real_song_midi.json) synthesised to a wav with real_song_video's simple drum synth (no soundfont needed), at the recorded times and velocities… |
