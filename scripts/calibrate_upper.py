"""Upper-arm Myo (second Myo, biceps/triceps): MVC calibration + the go/no-go signal test.

  python calibrate_upper.py --session $S                 # second Myo only (MYO2_TTY / MYO2_MAC)
  python calibrate_upper.py --session $S --with-forearm  # also record the forearm Myo (IMU reference pose)
  python calibrate_upper.py --session $S --analyze-only

Placement: upper arm, mid-way shoulder-elbow, logo pod on the BACK of the arm (triceps) so the band
is opposite the biceps belly; band snug, skin wet. Photo + distance from the elbow crease.
Protocol (3 x 5 s each, 30 s rest):
  rest                 arm hanging, relaxed
  elbow flexion        elbow 90 deg, palm UP, other hand (or a table edge) blocks the forearm; pull UP max
  elbow extension      elbow 90 deg, palm DOWN on a table; push DOWN max
  co-contraction       elbow 90 deg, no movement: stiffen the whole arm as if bracing for a hit (2 x)
  reference pose       3 s, elbow 90 deg, forearm horizontal pointing forward (IMU arm-triangle zero)
Verdict (printed): Myo is usable on the upper arm if both groups exist with SNR >= 10 and
selectivity flex/ext >= 2 (biceps) and <= 0.5 (triceps), and co-contraction raises both groups.
Otherwise order wet/adhesive electrodes for biceps/triceps.
Writes calib/upper/{emg2,imu2,...}.csv, calib/upper/segments.json, calib/mvc_upper.json, session_meta.myo2
"""
import argparse
import os
import queue
import time

import numpy as np
import pandas as pd

from emg_proc import CH, FS, envelope
from ghost_io import MyoStream, TakeWriter, load_json, now, save_json, session_dir, wait_for_myo

TASKS = [("eflex", "ELBOW FLEXION: elbow 90 deg, palm UP, block the forearm; pull UP as hard as you can", 3),
         ("eext", "ELBOW EXTENSION: elbow 90 deg, palm DOWN on the table; push DOWN as hard as you can", 3),
         ("cocon", "CO-CONTRACTION: elbow 90 deg, do not move; stiffen the whole arm (biceps AND triceps)", 2)]

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--with-forearm", action="store_true")
ap.add_argument("--hold", type=float, default=5.0)
ap.add_argument("--rest", type=float, default=30.0)
ap.add_argument("--analyze-only", action="store_true")
ap.add_argument("--placement", default="upper arm, mid shoulder-elbow, logo pod on the triceps (back of arm)")
a = ap.parse_args()

sd = session_dir(a.session)
cdir = sd / "calib" / "upper"


def countdown(sec, label, streams):
    end = time.time() + sec
    while (left := end - time.time()) > 0:
        print(f"\r  {label} {left:4.1f}s ", end="", flush=True)
        for s in streams:
            if s.last_emg_t is not None and now() - s.last_emg_t > 1.0:
                print(f"\n\n!! Myo{s.tag} EMG stream stopped (battery / disconnect). Calibration aborted; re-run.")
                for x in streams:
                    x.close()
                os._exit(1)
        time.sleep(0.1)
    print()


if not a.analyze_only:
    q = queue.Queue()
    up = MyoStream(q, tag="2")
    up.start()
    print("Connecting to the UPPER-ARM Myo (MYO2_TTY / MYO2_MAC) ...")
    wait_for_myo(up)
    streams = [up]
    if a.with_forearm:
        fa = MyoStream(q)
        fa.start()
        print("Connecting to the FOREARM Myo (MYO_TTY / MYO_MAC) ...")
        wait_for_myo(fa)
        streams.append(fa)
    time.sleep(1.0)
    while not q.empty():
        q.get_nowait()
    writer = TakeWriter(q, cdir)
    writer.start()
    segs = []
    input("Arm hanging relaxed at your side. Enter = 5 s REST ...")
    t0 = now(); countdown(5, "REST", streams); segs.append({"task": "rest", "rep": 0, "t0": t0, "t1": now()})
    for task, cue, reps in TASKS:
        for rep in range(1, reps + 1):
            print(f"\n[{task} {rep}/{reps}] {cue}")
            countdown(3, "get ready", streams)
            print("  GO!")
            t0 = now(); countdown(a.hold, "HOLD", streams)
            segs.append({"task": task, "rep": rep, "t0": t0, "t1": now()})
            countdown(a.rest, "rest", streams)
    print("\nREFERENCE POSE: elbow 90 deg, forearm horizontal pointing forward, palm facing in. Hold still.")
    countdown(3, "get ready", streams)
    t0 = now(); countdown(3, "HOLD STILL", streams); segs.append({"task": "ref_pose", "rep": 0, "t0": t0, "t1": now()})
    writer.close()
    for s in streams:
        s.close()
    save_json(cdir / "segments.json", segs)
    print(f"\nupper-arm EMG samples: {writer.counts.get('emg2', 0)}")

# ---------- analysis ----------
segs = load_json(cdir / "segments.json")
df = pd.read_csv(cdir / "emg2.csv")
b, c0 = np.polyfit(df["idx"], df["t"], 1)             # jitter-free timeline from the sample index
t = c0 + b * df["idx"].values
raw = df[CH].values
env = envelope(raw)
env1s = np.apply_along_axis(lambda c: np.convolve(c, np.ones(int(FS)) / int(FS), mode="same"), 0, env)
peaks, means, clip = {}, {}, {}
for s in segs:
    m = (t >= s["t0"]) & (t <= s["t1"])
    if not m.any():
        raise SystemExit(f"No upper-arm EMG in {s['task']}{s['rep']} - stream dropped; re-run.")
    peaks.setdefault(s["task"], []).append(env1s[m].max(axis=0))
    means.setdefault(s["task"], []).append(env[m].mean(axis=0))
    clip.setdefault(s["task"], []).append((np.abs(raw[m]) >= 127).mean(axis=0))
tm = {k: np.median(v, axis=0) for k, v in means.items()}
mvc = np.max(np.stack([np.median(peaks[k], axis=0) for k in ("eflex", "eext")]), axis=0)
rest = tm["rest"]
snr = mvc / np.maximum(rest, 1e-9)
ratio = tm["eflex"] / np.maximum(tm["eext"], 1e-9)
print("\nchannel   rest   eflex    eext   cocon     MVC  MVC/rest  flex/ext  clip%")
for i in range(8):
    cm = max(np.max(v, axis=0)[i] for v in clip.values()) * 100
    print(f"  ch{i}  {rest[i]:6.2f}  {tm['eflex'][i]:6.2f}  {tm['eext'][i]:6.2f}  {tm['cocon'][i]:6.2f}"
          f"  {mvc[i]:6.2f}  {snr[i]:7.1f}  {ratio[i]:7.2f}  {cm:5.1f}")
order = sorted(range(8), key=lambda i: ratio[i])
tri, bic = sorted(order[:2]), sorted(order[-2:])
nb = lambda ch, task: float(np.mean(tm[task][ch] / mvc[ch]))
checks = {
    "biceps SNR >= 10": min(snr[bic]) >= 10,
    "triceps SNR >= 10": min(snr[tri]) >= 10,
    "biceps selective (flex/ext >= 2)": min(ratio[bic]) >= 2,
    "triceps selective (flex/ext <= 0.5)": max(ratio[tri]) <= 0.5,
    "co-contraction raises BOTH (>= 15 %MVC each)": nb(bic, "cocon") >= 0.15 and nb(tri, "cocon") >= 0.15,
}
print(f"\nbiceps channels {bic}, triceps channels {tri}")
print(f"co-contraction: biceps {nb(bic, 'cocon') * 100:.0f} %MVC, triceps {nb(tri, 'cocon') * 100:.0f} %MVC")
for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
ok = all(checks.values())
print("\nVERDICT: " + ("Myo works on the upper arm -> use 2 Myos (forearm + upper arm)." if ok else
                       "Myo upper-arm signal NOT good enough -> order adhesive electrodes for biceps/triceps "
                       "(or re-place the band: tighter, wetter, logo on the triceps, and re-run)."))

ref = None
im = cdir / "imu2.csv"
seg_ref = [s for s in segs if s["task"] == "ref_pose"]
if im.exists() and seg_ref:
    imu = pd.read_csv(im)
    w = (imu.t >= seg_ref[0]["t0"]) & (imu.t <= seg_ref[0]["t1"])
    ref = {"upper_quat": imu.loc[w, ["qw", "qx", "qy", "qz"]].median().tolist()}
    if (cdir / "imu.csv").exists():
        fi = pd.read_csv(cdir / "imu.csv")
        w2 = (fi.t >= seg_ref[0]["t0"]) & (fi.t <= seg_ref[0]["t1"])
        if w2.any():
            ref["forearm_quat"] = fi.loc[w2, ["qw", "qx", "qy", "qz"]].median().tolist()
    ref["elbow_deg"] = 90
save_json(sd / "calib" / "mvc_upper.json", {
    "mvc": mvc.tolist(), "rest": rest.tolist(), "task_mean": {k: v.tolist() for k, v in tm.items()},
    "biceps_channels": bic, "triceps_channels": tri, "checks": {k: bool(v) for k, v in checks.items()},
    "verdict_ok": bool(ok), "ref_pose": ref, "method": "median over reps"})
meta = load_json(sd / "session_meta.json")
meta["myo2"] = {"placement": a.placement, "landmark_cm_from_elbow_crease": meta.get("myo2", {}).get("landmark_cm_from_elbow_crease"),
                "mac": os.environ.get("MYO2_MAC"), "tty": os.environ.get("MYO2_TTY"),
                "biceps_channels": bic, "triceps_channels": tri, "photo": "photos/myo2_position.jpg"}
save_json(sd / "session_meta.json", meta)
print("Written to calib/mvc_upper.json and session_meta.json -> myo2")
