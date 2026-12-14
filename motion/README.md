# `motion/` — Music-to-Motion: from a score (or audio) to drummer motion to robot joint trajectories

* **Music preprocessing** (`music_preprocessing.py`): MIDI -> 9 Groove drum classes; audio -> 44 features per 60 Hz frame.
* **Training data** (`mmip_dataset.py`, `mmip_v3.py`, `mmip_v31.py`): the MMIP drummer motion capture (14 takes, 43.7 min)
  -> `data/processed/mmip_v3.1/` (93-D pose: hips + 15 bones in 6D rotation).
* **Motion models**: audio-conditioned Bi-LSTM (`train_bilstm.py`), MIDI-conditioned Bi-LSTM (`train_bilstm_midi.py`),
  EDGE-style diffusion (`train_edge.py`); leave-one-take-out.
* **Retargeting** (`kit_retarget.py`, `retarget_mmip.py`): sparse least-squares trajectory optimisation in MuJoCo
  (FK, Jacobians, joint limits, speed and smoothness terms) -> 1 kHz joint trajectories on both OpenArm arms.

The frozen end-to-end baseline E4 (rule-based lift prior + T2c retargeting) is kept in the working repo (tag `rebound-e4-frozen`).
Model checkpoints and generated motion (`motion/out/`, ~4 GB in the working repo) are not included; they are rebuilt
by the training scripts.

## Files

### Data and features

| File | What it does |
|---|---|
| `audio_augment.py` | Audio augmentation for audio->motion training: m audio variants per take, SAME motion label. |
| `drum_synth.py` | Tiny procedural GM drum synth (numpy): the SAME instrument renders the input MIDI and the robot's MIDI, so any audible difference is the performance (timing, velocity, missed / extra notes), not the sound source. Not a r… |
| `human_motion.py` | HumanMotion: the one interface between "where the drummer motion comes from" and everything downstream. |
| `mmip_dataset.py` | Build the V2 training set from MMIP: per take, 60 Hz frames of motion [T, 93] Hips position (3, m, relative to the take's mean) + 15 local bone rotations in 6D (90) audio [T, 44] Disney-style features from motion/music_p… |
| `mmip_v3.py` | mmip_v3 = mmip_v2 with two fixed, take-independent corrections (mmip_v2 is left untouched). |
| `mmip_v31.py` | mmip_v3.1 = mmip_v3 + one sync correction (mmip_v3 is left untouched). |
| `music_preprocessing.py` | Music preprocessing for the motion pipeline: audio and/or MIDI -> frame-aligned features. |
| `skeleton.py` | Upper-body skeleton of the MMIP drummer: rotation representation and forward kinematics. |

### Motion models

| File | What it does |
|---|---|
| `demo_groove.py` | Does the audio -> motion Bi-LSTM work on music it has never heard? Groove tracks + one held-out MMIP take. |
| `sample_edge.py` | Evaluate saved EDGE checkpoints without retraining: guidance weight x sampling seed (x pinned root). |
| `train_bilstm.py` | Audio-Conditioned Bi-LSTM Regression Baseline: audio -> human motion, with the controls that test whether it USES the music. |
| `train_bilstm_midi.py` | MIDI-conditioned Bi-LSTM: any drum MIDI (+ which hand plays each note) -> human drummer motion. |
| `train_edge.py` | Audio-conditioned motion diffusion (EDGE architecture, adapted to MMIP drumming): audio -> human motion. |

### Retargeting and validation

| File | What it does |
|---|---|
| `kit_retarget.py` | Drum MIDI -> both OpenArm arms playing the DED-70 kit in MuJoCo -> the MIDI the robot actually produced. |
| `retarget_mmip.py` | Branch 3B: human drummer motion -> OpenArm (OpenDrummer, left arm, stick on J7) joint trajectory. |
| `validate_pipeline.py` | Layered validation of audio -> human motion -> OpenArm (MuJoCo): is each step right, on its own reference? |

### Feature experiments

| File | What it does |
|---|---|
| `exp_music_features.py` | Experiments behind the choices in motion/music_preprocessing.py, on all 14 MMIP takes. |
| `exp_music_validation.py` | Validation of motion/music_preprocessing.py beyond the data its settings were chosen on. |
| `exp_stereo_bilstm.py` | Does stereo (left/right) audio help the Audio-Conditioned Bi-LSTM, compared with mono? |
| `exp_window_sweep.py` | Analysis-window sensitivity of the audio features: n_fft 1024 / 2048 / 4096 (23 / 46 / 93 ms at 44.1 kHz). |
