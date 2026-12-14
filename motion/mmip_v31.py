"""mmip_v3.1 = mmip_v3 + one sync correction (mmip_v3 is left untouched).

19_01_44: the whole mocap is 7 frames (117 ms) LATE relative to the audio / MIDI. Evidence (analysis/report/sync/):
the right-foot downstroke before isolated kick notes peaks +17 ms after the note vs -67..-200 ms (median -100) in
the other 13 takes; the left foot (hi-hat pedal) and the hands are late by a similar amount; stable over every 20 s
window. Correction: motion'[t] = motion[min(t + 7, T - 1)] (and the same for the stored hand tips): the motion is
moved 7 frames EARLIER, the last 7 frames repeat the last valid pose. They are marked valid = False.
Audio, MIDI, notes, the frame count and every timestamp are unchanged; the other 13 takes are copied bit for bit
(valid = all True).

  python motion/mmip_v31.py      -> data/processed/mmip_v3.1/<take>.npz + checks.txt
"""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/processed/mmip_v3"
OUT = ROOT / "data/processed/mmip_v3.1"
SHIFT = {"19_01_44": 7}            # frames the motion is moved earlier


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for p in sorted(SRC.glob("*.npz")):
        z = dict(np.load(p))
        T = len(z["motion"])
        n = SHIFT.get(p.stem, 0)
        idx = np.minimum(np.arange(T) + n, T - 1)
        valid = np.ones(T, bool)
        if n:
            valid[T - n:] = False
            for key in ("motion", "hand_tip"):
                z[key] = z[key][idx]
        z["valid"] = valid
        np.savez_compressed(OUT / p.name, **z)
        y = np.load(OUT / p.name)
        same = {k: bool(np.array_equal(y[k], np.load(p)[k])) for k in ("motion", "hand_tip", "audio", "midi", "notes")}
        lines.append(f"{p.stem}: frames {T} -> {len(y['motion'])}, motion moved {n} frames earlier"
                     f"{f', last {n} frames padded with the last pose (valid=False)' if n else ''}; unchanged vs v3: "
                     + ", ".join(f"{k} {v}" for k, v in same.items()))
    if (SRC / "checks.txt").exists():
        shutil.copy(SRC / "checks.txt", OUT / "checks_v3.txt")
    txt = "\n".join(lines) + "\n"
    print(txt)
    (OUT / "checks.txt").write_text(txt)


if __name__ == "__main__":
    main()
