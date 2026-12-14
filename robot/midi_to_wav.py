"""Listen to a real run: the DED-70 notes recorded by real_song.py play (<stamp>_real_song_midi.json) synthesised to a
wav with real_song_video's simple drum synth (no soundfont needed), at the recorded times and velocities. With
--plan, a second wav of what was planned (the same synth, the planned hits), to compare by ear.

  python robot/midi_to_wav.py data/robot/20261212_072536_real_song_midi.json [--plan]
Out: <same stem>_heard.wav (and _plan.wav) next to the json.
"""
import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_song_video as rv  # noqa: E402

PIECE = {}
for p_, notes_ in {"hihat": (42, 46, 44), "snare": (38, 40, 37), "tom1": (48, 50), "tom2": (45, 47),
                   "tom3": (43, 58), "crash": (49, 55), "ride": (51, 59, 53)}.items():
    for n_ in notes_:
        PIECE[n_] = p_


def write(path, events, lead=0.5):
    t0 = min(t for t, _, _ in events)
    ev = [(t - t0 + lead, p, v) for t, p, v in events]
    T = max(t for t, _, _ in ev) + 1.0
    with wave.open(str(path), "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rv.SR)
        f.writeframes(rv.synth(ev, T).tobytes())
    print(f"{path}  ({len(ev)} notes, {T:.1f} s)")


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("json")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    d = json.loads(Path(a.json).read_text())
    heard = [(t, PIECE.get(n, "snare"), v) for t, n, v in d["hits"]]
    vmax = max(v for *_, v in heard)
    heard = [(t, p, 127 * v / vmax) for t, p, v in heard]     # the DED-70 gave ~30-50: scaled to the loudest
    stem = Path(a.json).with_name(Path(a.json).name.replace("_midi.json", ""))
    write(Path(f"{stem}_heard.wav"), heard)
    if a.plan:
        write(Path(f"{stem}_plan.wav"), [(t, p, 100) for t, _, p in d["plan"]])


if __name__ == "__main__":
    main()
