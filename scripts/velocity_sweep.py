"""Tune the DED-70 velocity response (pad settings S = sensitivity, U = force curve). MIDI only, no Myo.

  python velocity_sweep.py --session 2026-10-15_S01

For each setting you try: change it on the module (hold MENU, edit S / U, hold REC/SAV 2 s to save),
type a short label such as "U2 S6", then play 10 soft, 10 normal and 10 loud hits on the study pad
(Enter after each group). After every setting a comparison table of all settings so far is printed.
Saved to calib/velocity_sweep/<label>.csv and calib/velocity_sweep/summary.csv.

What a good setting looks like:
  floor%  low   - few hits stuck on one minimum value (the 49 pile-up we saw)
  cap%    low   - few hits at 125-127
  AUC s<n and n<l near 1 - the three dynamics separate
  span    wide  - normal sits well inside the range
"""
import argparse
import queue
import re

import numpy as np
import pandas as pd

from ghost_io import MidiStream, session_dir

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--port", default=None)
ap.add_argument("--note", type=int, default=None, help="study pad note (default: the most-hit note)")
a = ap.parse_args()

out = session_dir(a.session) / "calib" / "velocity_sweep"
out.mkdir(parents=True, exist_ok=True)
q = queue.Queue()
midi = MidiStream(q, a.port)
print(f"MIDI: {midi.name}")


def collect(prompt):
    while not q.empty():
        q.get_nowait()
    input(f"  {prompt} - press Enter to START, play, then Enter again to stop ...")
    while not q.empty():
        q.get_nowait()
    input("  recording ... Enter to stop")
    rows = []
    while not q.empty():
        it = q.get_nowait()
        if it[2] == "note_on":
            rows.append((it[1], it[3], it[4]))
    return rows


def auc(lo, hi):
    lo, hi = np.asarray(lo), np.asarray(hi)
    if not len(lo) or not len(hi):
        return np.nan
    return float(((hi[:, None] > lo[None, :]).sum() + 0.5 * (hi[:, None] == lo[None, :]).sum()) / (len(lo) * len(hi)))


summary = []
while True:
    lab = input("\nSetting label (e.g. 'U2 S6'; empty to finish): ").strip()
    if not lab:
        break
    data = []
    for lvl in ["soft", "normal", "loud"]:
        for t, note, vel in collect(f"[{lab}] 10 x {lvl.upper()}"):
            data.append({"setting": lab, "level": lvl, "t": t, "note": note, "velocity": vel})
    df = pd.DataFrame(data)
    if df.empty:
        print("  no hits recorded")
        continue
    note = a.note or int(df.note.mode()[0])
    df = df[df.note == note]
    df.to_csv(out / (re.sub(r"[^\w.-]+", "_", lab) + ".csv"), index=False)
    v = {l: df[df.level == l].velocity.values for l in ["soft", "normal", "loud"]}
    allv = df.velocity.values
    top_val, top_n = np.unique(allv, return_counts=True)
    summary.append({
        "setting": lab, "note": note, "n": len(allv),
        "soft_med": np.median(v["soft"]) if len(v["soft"]) else np.nan,
        "normal_med": np.median(v["normal"]) if len(v["normal"]) else np.nan,
        "loud_med": np.median(v["loud"]) if len(v["loud"]) else np.nan,
        "floor%": 100 * top_n.max() / len(allv) if top_val[top_n.argmax()] == allv.min() else 0.0,
        "cap%": 100 * (allv >= 125).mean(),
        "AUC s<n": auc(v["soft"], v["normal"]), "AUC n<l": auc(v["normal"], v["loud"]),
        "span": allv.max() - allv.min(),
    })
    tab = pd.DataFrame(summary)
    print("\n" + tab.round(2).to_string(index=False))
    tab.to_csv(out / "summary.csv", index=False)

midi.close()
print(f"\nSaved to {out}")
