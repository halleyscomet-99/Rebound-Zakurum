"""A real run's DED-70 recording with the missed planned notes filled in, as a .mid; optionally played back on the
DED-70 itself (its own sounds, over USB MIDI) and recorded from the PC's audio input (needs a cable from the
module's output to the PC's line / mic in; without it the wav is silence).

  python robot/midi_fill.py data/robot/20261212_075957_real_song_midi.json [--play] [--rec]
Out: <stem>_filled.mid (and <stem>_d70.wav with --rec). Filled notes: the planned piece and time, the median
recorded velocity of that piece (DED-70 head note). Nothing here moves the robot.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import mido
import numpy as np

HEAD = {"hihat": 46, "snare": 38, "tom1": 48, "tom2": 45, "tom3": 43, "crash": 49, "ride": 51}
PIECE = {42: "hihat", 46: "hihat", 44: "hihat", 38: "snare", 40: "snare", 37: "snare", 48: "tom1", 50: "tom1",
         45: "tom2", 47: "tom2", 43: "tom3", 58: "tom3", 49: "crash", 55: "crash", 51: "ride", 59: "ride", 53: "ride"}


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("json")
    ap.add_argument("--play", action="store_true", help="send it to the DED-70 (USB MIDI out)")
    ap.add_argument("--rec", action="store_true", help="with --play: record the PC audio input meanwhile")
    a = ap.parse_args()
    d = json.loads(Path(a.json).read_text())
    hits = [(t, n, v) for t, n, v in d["hits"]]
    vel = {}
    for t, n, v in hits:
        vel.setdefault(PIECE.get(n, "snare"), []).append(v)
    fill = [(t, HEAD[p], int(np.median(vel.get(p, [60])))) for t, _, p in d["missed"]]
    ev = sorted([(t, n, v, False) for t, n, v in hits] + [(t, n, v, True) for t, n, v in fill])
    t0 = ev[0][0] - 0.5
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tempo = 500000                                       # 120 bpm: 1 beat = 0.5 s, 960 ticks / s
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo))
    msgs = []
    for t, n, v, _ in ev:
        msgs += [(t - t0, mido.Message("note_on", channel=9, note=n, velocity=int(v))),
                 (t - t0 + 0.08, mido.Message("note_off", channel=9, note=n, velocity=0))]
    msgs.sort(key=lambda x: x[0])
    last = 0.0
    for t, m in msgs:
        m.time = int(round((t - last) * 960))
        tr.append(m)
        last = t
    stem = Path(a.json).with_name(Path(a.json).name.replace("_midi.json", ""))
    out = Path(f"{stem}_filled.mid")
    mid.save(out)
    print(f"{out}: {len(hits)} recorded + {len(fill)} filled notes "
          f"({', '.join(sorted({PIECE[n] for _, n, _ in fill}))})")
    if not a.play:
        return
    name = next(x for x in mido.get_output_names() if "USB MIDI" in x)
    rec = None
    if a.rec:
        wav = Path(f"{stem}_d70.wav")
        dur = int(mid.length + 2)
        rec = subprocess.Popen(["arecord", "-q", "-f", "cd", "-d", str(dur), str(wav)])
        time.sleep(0.3)
    with mido.open_output(name) as port:
        print(f"playing on {name} ({mid.length:.1f} s)")
        for m in mid.play():
            port.send(m)
    if rec:
        rec.wait()
        print(f"recorded {wav}")


if __name__ == "__main__":
    sys.exit(main())
