# `scripts/` — Human data collection (EMG-to-Interaction, recording side)

Everything needed to record a drummer: one or two Myo armbands (EMG + IMU), the Donner DED-70 MIDI and an optional
RealSense camera, all on one clock (`ghost_io.py`). Sessions are written to `data/raw/<YYYY-MM-DD>_S<NN>/`
(not included in this repository, see `data/README.md`).

Typical session:
```bash
python scripts/new_session.py                      # create data/raw/<date>_S<NN>/
python scripts/check_devices.py                    # Myo dongle + DED-70 MIDI
python scripts/calibrate.py --session <S>          # MVC + flexor / extensor channel groups
python scripts/ghost_studio.py --session <S> --takes config/takes_w3.json   # record with video + pose + EMG
python scripts/process_session.py --session <S>    # per-strike features, free vs dead CCI
python scripts/live_stiffness.py --session <S> --udp 127.0.0.1:9100         # live EMG -> CCI -> k over UDP
```
EMG processing (`emg_proc.py`): Myo at 200 Hz, 20-90 Hz band-pass, 60 Hz notch, RMS envelope, MVC normalisation,
co-contraction index (CCI) of the flexor and extensor groups.

## Files

### Acquisition

| File | What it does |
|---|---|
| `check_devices.py` | Step 0: verify the Myo dongle and the DED-70 MIDI port. Streams 5 s of each. |
| `ghost_io.py` | Shared acquisition layer: Myo EMG/IMU + DED-70 MIDI (+ optional audio) on ONE clock. |
| `midi_probe.py` | Step 1: characterize the DED-70 MIDI output. |
| `myo_scan.py` | List the Myos each BLED112 dongle can see, so two Myos can be pinned to (dongle, MAC) pairs. |
| `myo_worker.py` | Myo reader in its own process (started by ghost_io.MyoStream, not by hand). |
| `pose_track.py` | Body pose (MediaPipe Pose Landmarker, 33 points) live from a camera, or offline over a recorded take. |
| `rs_camera.py` | RealSense colour (+ aligned depth) capture on the shared ghost_io clock, with optional recording. |
| `velocity_sweep.py` | Tune the DED-70 velocity response (pad settings S = sensitivity, U = force curve). MIDI only, no Myo. |

### Sessions and calibration

| File | What it does |
|---|---|
| `calibrate.py` | Step 2: MVC calibration + functional channel localization (one Myo, right forearm). |
| `calibrate_upper.py` | Upper-arm Myo (second Myo, biceps/triceps): MVC calibration + the go/no-go signal test. |
| `live_view.py` | Live per-channel EMG bars - check electrode contact before calibrating. |
| `new_session.py` | Create a session folder: data/raw/<YYYY-MM-DD>_S<NN>/ with metadata template. |
| `no_calib.py` | Skip the MVC calibration: borrow a previous session's calib so the recorder runs unchanged. |
| `quick_calib.py` | Quick calibration (~1 min) for each wearing of the Myo: channel roles + a task-based amplitude reference. |

### Recording

| File | What it does |
|---|---|
| `beats.py` | Beat-grid labeling for alternating takes (e.g. 4 free / 4 dead per bar). |
| `emg_live_record.py` | Record a live EMG demo take WITH the raw signal: Myo raw 8 channels + IMU + DED-70 MIDI, plus the same causal co-contraction pipeline as live_stiffness.py (band-pass 20-90 Hz, 60 Hz notch, 30 ms RMS, / calib/mvc.json, CC… |
| `ghost_studio.py` | GHOST Studio: record and review takes with video + body pose + drum hits + 8-channel EMG. |
| `metro.py` | Built-in metronome + take-label helpers shared by record_session.py (v2) and ghost_studio.py. |
| `metronome.py` | Laptop metronome (no extra deps). Run it in a SECOND terminal during recording. |
| `record_session.py` | Step 3: record the take list. Myo stays connected across all takes. |

### Processing and live output

| File | What it does |
|---|---|
| `emg_proc.py` | EMG processing shared by calibration and analysis (Myo: 200 Hz, so 20-90 Hz band). |
| `live_stiffness.py` | Live stiffness display: Myo EMG -> CCI -> normalized stiffness k in [0, 1]. |
| `process_session.py` | Steps 4-5: per-strike features + the free-vs-dead box plot. |
