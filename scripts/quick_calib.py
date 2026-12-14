"""Quick calibration (~1 min) for each wearing of the Myo: channel roles + a task-based amplitude reference.

  python quick_calib.py --session $S
  python quick_calib.py --session $S --analyze-only        # re-run the analysis on what was recorded

Replaces the full MVC protocol (calibrate.py: 3 x 5 s MAXIMAL fist / flexion / extension, ~5 min). Two jobs,
kept separate:
  1. channel roles: rest 5 s, then wrist flexion and wrist extension at a comfortable, repeatable effort
     (about half of maximum, NOT maximal), 2 x 5 s each -> flexor / extensor / dead channels, with the same
     rule as calibrate.py (flex/ext ratio, rest SNR).
  2. amplitude reference: 12 s of normal mf drumming at ~80 bpm, alternating 4 free / 4 dead, on the study pad
     -> per channel, the 95th percentile of the envelope during that drumming ("P95 reference").
     Features are then "session-normalised EMG" = envelope / P95 reference. This is NOT %MVC.
     (Task-based normalisation: Burden 2010, J Electromyogr Kinesiol 20:1023; choose the method by the study
     goal: CEDE consensus, Besomi et al. 2020, J Electromyogr Kinesiol 53:102438.)
The reference comes only from this calibration block, never from the takes, so a held-out session is
normalised without looking at its test strokes, and live use can apply the same fixed numbers.

Writes calib/quick/{emg,imu,midi}.csv + segments.json, calib/quick.json, and calib/mvc.json in the same
format as calibrate.py (with "mvc" = the P95 reference, "normalization": "p95_drumming") so ghost_studio and
process_session run unchanged. Raw emg.csv is always kept: any other normalisation can be recomputed later.
"""
import argparse
import queue
import time

import numpy as np

from emg_proc import CH, envelope, load_emg
from ghost_io import MidiStream, MyoStream, TakeWriter, load_json, now, save_json, session_dir, wait_for_myo

TASKS = [("rest", 1, 5.0, "REST: arm relaxed on your thigh, hand loose"),
         ("flex", 2, 5.0, "FLEXION: palm UP, other hand on the palm; curl the palm up against it at a "
                          "COMFORTABLE effort (about half), wrist still, fingers open"),
         ("ext", 2, 5.0, "EXTENSION: palm DOWN, other hand on the back of the hand; lift against it at a "
                         "COMFORTABLE effort (about half), wrist still, fingers open"),
         ("drum", 1, 12.0, "DRUM: normal mf strokes on the study pad, ~80 bpm, 4 free then 4 dead, repeat")]

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--rest-between", type=float, default=8.0)
ap.add_argument("--no-midi", action="store_true")
ap.add_argument("--analyze-only", action="store_true")
a = ap.parse_args()

sd = session_dir(a.session)
cdir = sd / "calib" / "quick"

if not a.analyze_only:
    q = queue.Queue()
    myo = MyoStream(q)
    myo.start()
    print("Connecting to Myo ...")
    wait_for_myo(myo)
    midi = None if a.no_midi else MidiStream(q)
    time.sleep(1.0)
    while not q.empty():
        q.get_nowait()
    writer = TakeWriter(q, cdir)
    writer.start()
    segs = []

    def countdown(sec, label):
        end = time.time() + sec
        while (left := end - time.time()) > 0:
            if myo.last_emg_t is not None and now() - myo.last_emg_t > 1.0:
                raise SystemExit("\nEMG stream stopped (battery / connection). Re-run quick_calib.py.")
            print(f"\r  {label} {left:4.1f}s ", end="", flush=True)
            time.sleep(0.1)
        print()

    try:
        for i, (task, reps, hold, cue) in enumerate(TASKS):
            for rep in range(1, reps + 1):
                print(f"\n[{task} {rep}/{reps}] {cue}")
                input("  press Enter when ready ...")
                countdown(2, "get ready")
                t0 = now(); countdown(hold, "GO"); t1 = now()
                segs.append({"task": task, "rep": rep, "t0": t0, "t1": t1})
                last = i == len(TASKS) - 1 and rep == reps
                if not last and task != "rest":
                    countdown(a.rest_between, "relax")
    finally:
        writer.close()
        myo.close()
        if midi is not None:
            midi.close()
    save_json(cdir / "segments.json", segs)
    print(f"\nEMG samples: {writer.counts['emg']}, MIDI events: {writer.counts['midi']}")

# ---------------- analysis ----------------
segs = load_json(cdir / "segments.json")
df = load_emg(cdir / "emg.csv")
env, t, raw = envelope(df[CH].values), df["t"].values, df[CH].values
means, p95 = {}, None
for s in segs:
    m = (t >= s["t0"]) & (t <= s["t1"])
    if not m.any():
        raise SystemExit(f"no EMG in segment {s['task']}{s['rep']}: stream dropped, re-run")
    means.setdefault(s["task"], []).append(env[m].mean(0))
    if s["task"] == "drum":
        p95 = np.percentile(env[m], 95, axis=0)
task_mean = {k: np.median(v, axis=0) for k, v in means.items()}
rest = task_mean["rest"]
active = np.maximum(task_mean["flex"], task_mean["ext"])
snr = active / np.maximum(rest, 1e-9)
dead = [i for i in range(8) if snr[i] < 2]
ratio = task_mean["flex"] / np.maximum(task_mean["ext"], 1e-9)
live = [i for i in range(8) if i not in dead]
order = sorted(live, key=lambda i: ratio[i])
ext_ch, flex_ch = sorted(order[:3]), sorted(order[-3:])

print("\nchannel   rest    flex     ext    drum P95  active/rest  flex/ext")
for i in range(8):
    tag = "  <-- DEAD" if i in dead else " F" if i in flex_ch else " E" if i in ext_ch else ""
    print(f"  ch{i}  {rest[i]:6.2f}  {task_mean['flex'][i]:6.2f}  {task_mean['ext'][i]:6.2f}  {p95[i]:8.2f}"
          f"  {snr[i]:10.1f}  {ratio[i]:8.2f}{tag}")
print(f"\nflexor channels {flex_ch}   extensor channels {ext_ch}" + (f"   dead {dead}" if dead else ""))
if min(ratio[i] for i in ext_ch) >= 1.0:
    print("WARNING: no extensor-dominant channel: redo extension (palm DOWN, lift the back of the hand)")
for k in ("flex", "ext"):
    v = np.array(means[k])
    cv = np.median((v.std(0) / np.maximum(v.mean(0), 1e-9))[live])
    if cv > 0.35:
        print(f"WARNING: the two {k} reps differ a lot (median CV {cv:.2f}): same posture and effort each time")
mi = cdir / "midi.csv"
if mi.exists():
    import pandas as pd
    n_hits = int((pd.read_csv(mi)["type"] == "note_on").sum())
    print(f"drum block: {n_hits} hits" + ("  <-- too few, redo the drum block" if n_hits < 8 else ""))

info = {"method": "quick_calib", "normalization": "p95_drumming", "ref": p95.tolist(), "rest": rest.tolist(),
        "task_mean": {k: v.tolist() for k, v in task_mean.items()},
        "flexor_channels": flex_ch, "extensor_channels": ext_ch, "dead_channels": dead,
        "fs_est": df.attrs["fs_est"]}
save_json(sd / "calib" / "quick.json", info)
# calibrate.py-compatible file so ghost_studio / process_session work unchanged ("mvc" = P95 reference here)
tm = {k: v.tolist() for k, v in task_mean.items()}
tm["fist"] = task_mean["drum"].tolist()          # studio reads a "fist" entry; the drum block stands in
save_json(sd / "calib" / "mvc.json", {"mvc": p95.tolist(), "rest": rest.tolist(), "task_mean": tm,
                                       "flexor_channels": flex_ch, "extensor_channels": ext_ch,
                                       "dead_channels": dead, "method": "quick_calib",
                                       "normalization": "p95_drumming (NOT %MVC)", "fs_est": df.attrs["fs_est"]})
meta = load_json(sd / "session_meta.json")
meta["myo"]["flexor_channels"], meta["myo"]["extensor_channels"] = flex_ch, ext_ch
meta["myo"]["dead_channels"] = dead
meta["myo"]["calibration"] = "quick_calib (channel roles: half-effort flex/ext; amplitude: P95 of drumming)"
save_json(sd / "session_meta.json", meta)
print("written calib/quick.json, calib/mvc.json (P95 reference), session_meta.json")
