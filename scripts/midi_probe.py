"""Step 1: characterize the DED-70 MIDI output.

  python scripts/midi_probe.py --session S --label notemap   # hit every pad once
  python scripts/midi_probe.py --session S --label soft      # 10 quietest strikes
  python scripts/midi_probe.py --session S --label normal
  python scripts/midi_probe.py --session S --label loud
  python scripts/midi_probe.py --session S --label doubles   # fast double strokes

Ctrl+C to stop. Every note_on is printed with the gap to the previous one;
gaps < 100 ms are flagged so you can see whether doubles get swallowed.
"""
import argparse
import csv
import queue
import statistics
from ghost_io import MidiStream, session_dir

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--port", default=None, help="substring of MIDI port name")
a = ap.parse_args()

out = session_dir(a.session) / "calib" / f"midi_{a.label}.csv"
q = queue.Queue()
midi = MidiStream(q, a.port)
print(f"Listening on {midi.name}  ->  {out}\nCtrl+C to stop.\n")

rows, last_t = [], None
try:
    while True:
        try:
            _, t, typ, note, vel, ctl, val, hx = q.get(timeout=0.2)
        except queue.Empty:
            continue
        rows.append([t, typ, note, vel, ctl, val, hx])
        if typ != "note_on":
            if typ != "note_off":
                print(f"   ({typ} {hx})")
            continue
        gap = "" if last_t is None else f"gap {1000 * (t - last_t):7.1f} ms"
        flag = "  <-- possible double" if last_t is not None and t - last_t < 0.1 else ""
        print(f"note {note:3d}  vel {vel:3d}  {gap}{flag}")
        last_t = t
except KeyboardInterrupt:
    pass
midi.close()

with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "type", "note", "velocity", "control", "value", "hex"])
    w.writerows(rows)

ons = [r for r in rows if r[1] == "note_on"]
print(f"\nSaved {len(rows)} messages ({len(ons)} note_on) to {out}")
for note in sorted({r[2] for r in ons}):
    v = [r[3] for r in ons if r[2] == note]
    print(f"  note {note}: n={len(v)}  vel min {min(v)}  median {statistics.median(v)}  max {max(v)}")
