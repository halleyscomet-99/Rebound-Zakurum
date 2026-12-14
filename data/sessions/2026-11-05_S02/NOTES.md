# 2026-11-05_S02 — session notes

The same setup as S01: two Myos, the DED-70 on tom2, RealSense at 848x480 / 60 fps, and green tape on the stick. Takes are from `config/takes_w4.json`. The pad was not re-tuned (`calib/velocity_sweep/` is empty), so about 55 % of MIDI velocities read 49.

## Takes to use (status keep)

| take | hits | stick seen |
|---|---|---|
| T01_graded_medium_A_r3 | 64 | 0.95 |
| T02_graded_medium_B_r2 | 64 | 0.95 |
| T03_graded_medium_C_r3 | 64 | 0.94 |
| T04_graded_soft_A_r3 | 63 | 0.94 |
| T05_graded_soft_B | 65 | 0.94 |
| T06_graded_soft_C | 64 | 0.95 |
| T07_mixed_medium_A | free/dead | 0.91 |
| T08_mixed_soft_A | free/dead | 0.94 |

The pad plane RMS is 3.1–3.4 mm in every take.

## Quick results

- Graded, pre_cci vs level: Spearman 0.75 (mf), 0.60 (p). Adjacent-level AUC, mf / p:
  - g0<g1: 0.69 / 0.49
  - g1<g2: 0.66 / 0.64
  - g2<g3: 0.97 / 0.91
- RQ1 gate PASS. R² is 0.54 for EMG and 0.14 for kinematics; the difference is +0.40 [+0.29, +0.52].
- Stick rebound ratio vs level: Spearman −0.69 (mf), −0.60 (p). Medians across the 6 takes:
  - g0: 0.28–0.52
  - g3: 0.03–0.14
- Mixed, free vs dead pre_cci AUC: 0.95 (mf), 0.84 (p). Rebound ratio:
  - free: 0.51 (mf), 0.45 (p)
  - dead: 0.01 (mf), 0.08 (p)
- **Swing confound:** at g3 and on dead strokes the swing is slower and lower (gyro about 0.6×, prep height lower). The ratio normalises for height, but the EMG model could partly be reading the swing.

## EMG network on S01 + S02 (`nn_emg.py --tag S01S02`)

- 13 takes, held out one take at a time. Trace error, median ‰ of the prep height (rebound ratio correlation in brackets):

| model | error ‰ |
|---|---|
| k = 1 | 180 |
| one curve for all | 135 |
| **forearm EMG network** | **89 (0.64)** |
| stroke type known | 75 (0.72) |
| own fit | 26 |

- Graded takes: the median dropped from 136–187 (S01 only) to 89 (74–128 per take).
- **Swing control:** with the swing gyro only as input, the network gets 131 (0.20), about the same as one curve for all. With EMG plus the swing gyro it gets 95. So the network reads the EMG, not the swing.
