# 2026-11-05_S01 — session notes

Two Myos (forearm + upper arm), DED-70 MIDI, RealSense D435i colour + aligned depth at 848x480 / 60 fps.
Stick: two green tape bands (tip, and about 15 cm towards the hand). Takes from `config/takes_w3.json`.

## Takes to use

| take | folder | pad | camera | notes |
|---|---|---|---|---|
| T01 mixed_medium_A | `T01_mixed_medium_A_r6` | tom2 (45) | RealSense, right-front 30–45° | first RealSense take; free/dead 100 %, double 31 % |
| T02 mixed_medium_B | `T02_mixed_medium_B` | tom2 | RealSense, low left-front | the hit is at the bottom edge of the frame (8 % of frames without a marker) |
| T03 mixed_soft_A | `T03_mixed_soft_A_r2` | tom2 | RealSense, above left-front | pad in the middle of the frame |
| T04 mixed_soft_B | `T04_mixed_soft_B_r3` | tom2 | same as T03 | every stroke type 100 % |
| T05 graded_medium | `T05_graded_medium_r3` | tom2 | same as T03 | g0 swung faster (52 vs 36–42) |
| T06 graded_soft | `T06_graded_soft_r2` | tom2 | same as T03 | |

Not used:
- `T01_mixed_medium_A` and `_r2`, `_r3`: practice; dead swung at half the free speed in r3.
- `T01_mixed_medium_A_r4`: good, but on **tom3 (43)**, with no usable video.
- `T01_mixed_medium_A_r5`: tom2; the phone video was a Google Drive slow-motion export and cannot be synced.
- The other `_r*` folders below the chosen ones.

`video/t01.MOV` is the flattened phone slow-motion export of r5. Its playback speed varies, and `sync_video.py` matched only 4 hits, so it cannot be used.

## Known issues

- **MIDI velocity is compressed at the low end on tom2 with today's pad settings.** About half of all hits read exactly 49, and mf and p cannot be told apart. Probe (`calib/midi_*.csv`): soft 41–49, normal 49–68, loud 79–125. Hit times are fine. Tune the pad with `velocity_sweep.py` before the next session, and record the settings in `session_meta.json` → `pad_settings`.
- **RealSense depth is not usable on the stick** (thin and fast: it reads the background, 2–3 m). It is fine for the static pad. Stick height has to come from the colour image, with the pad plane from depth.
- The camera is oblique in every take (the pad appears as an ellipse), so stick heights are approximate.
- There is no camera placement photo (`photos/` is empty).

## Quick results (`process_session.py`, `stroke_check.py`, `graded_grip.py`)

- Free vs dead pre-impact CCI AUC per take: T02 0.98, T03 0.95, T04 0.97 (r6 0.82). Swing speed matched from T02 on.
- Graded grip, pre-impact CCI vs level: Spearman 0.69 (mf), 0.74 (p).
- Adjacent-level AUC:
  - g0<g1: 0.48 / 0.55 (not separable)
  - g1<g2: 0.82 / 0.82
  - g2<g3: 0.89 / 0.97
- RQ1 gate PASS. Predicting the grip level, R² is 0.57 for EMG and −0.29 for kinematics; the difference is +0.87 [95 % CI +0.52, +1.49].

## Matching the robot to the human stick (analysis/match_human.py, analysis/nn_emg.py)

- Per category (cat.json): trace error 10–47 ‰ of the prep height. Grip order: free 2.3–2.5 → g0/g1 2.8–3.2 → g2/g3/dead 3.6–4.0 N·m. Exported for the real arm to `analysis/report/match_human/human_curves.json`.
- With a force floor of 0.8 × the k = 1 force (cat_force.json), the extra contacts go away, but the dead and g3 force stays at 16–26 N. With k(t) and grip alone, the twin cannot both damp the rebound and hit loud; the motion has to change too.
- EMG network, leave-one-take-out (forearm features), trace error ‰:
  - k = 1: 155
  - one curve for all: 128
  - EMG network: 113 (rebound correlation 0.61)
  - stroke type known: 86
  - own fit: 26
  - Mixed takes: 62–88, better than knowing the stroke type (87–95). Graded takes: 136–187, because only one other graded take is left for training.
- Adding upper-arm EMG (`--upper`) made it worse: 142 ‰. It shifts per take (pre_bic 0.27 on T01 vs 0.09 on T04), so it looks like posture rather than grip.
