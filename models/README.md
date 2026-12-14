# `models/` — trained and downloaded models

| File | What it is | Made by |
|---|---|---|
| `stroke_stroke4.joblib` | free / dead / double / buzz classifier on pre-impact armband features | stroke classifier (working repo) |
| `stroke_grip4.joblib` | grip level g0–g3 classifier | stroke classifier (working repo) |
| `pose_landmarker_{lite,full,heavy}.task`, `hand_landmarker.task` | MediaPipe body / hand pose models (downloaded) | Google MediaPipe |

The motion-model checkpoints (Bi-LSTM, EDGE) are rebuilt by `motion/train_*.py`.
