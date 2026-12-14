"""Skip the MVC calibration: borrow a previous session's calib so the recorder runs unchanged.

  python scripts/no_calib.py --session $S                  # borrows 2026-11-05_S02
  python scripts/no_calib.py --session $S --from <session>

Writes calib/mvc.json (copied, tagged "borrowed_from") and the flexor/extensor channel lists into
session_meta.json. This assumes the Myo is worn the same way (logo on the extensor midline), so channel
indices match the source session. The borrowed MVC only scales the live display; offline, normalise
with process_session.py --norm session (per-channel percentile of this session's own data) instead.
"""
import argparse
from ghost_io import session_dir, load_json, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--from", dest="src", default="2026-11-05_S02")
a = ap.parse_args()

sd, src = session_dir(a.session), session_dir(a.src)
cal = load_json(src / "calib" / "mvc.json")
if cal is None:
    raise SystemExit(f"{a.src} has no calib/mvc.json")
cal["borrowed_from"] = a.src
(sd / "calib").mkdir(parents=True, exist_ok=True)
save_json(sd / "calib" / "mvc.json", cal)
meta = load_json(sd / "session_meta.json")
meta["myo"]["flexor_channels"], meta["myo"]["extensor_channels"] = cal["flexor_channels"], cal["extensor_channels"]
meta["myo"]["calibration"] = f"none (borrowed from {a.src})"
save_json(sd / "session_meta.json", meta)
print(f"borrowed calib from {a.src}: flexor {cal['flexor_channels']}, extensor {cal['extensor_channels']}")
