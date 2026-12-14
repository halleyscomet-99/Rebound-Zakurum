"""Analysis-window sensitivity of the audio features: n_fft 1024 / 2048 / 4096 (23 / 46 / 93 ms at 44.1 kHz).

Runs Rebound's data/processing/music_preprocessing.py unchanged except WIN_S, on the 14 MMIP takes (mono, 60 fps),
and scores the detected audio onsets against the MIDI notes (+-50 ms, one-to-one), plus the audio tempo.
Out: analysis/report/window/window_sweep.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REB = Path.home() / "Github/Rebound"
sys.path.insert(0, str(REB / "data/processing"))
import music_preprocessing as mp  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "analysis/report/window"
WINDOWS = {1024: 1024 / 44100, 2048: 0.046, 4096: 4096 / 44100}


def run(job):
    take, n = job
    mp.WIN_S = WINDOWS[n]
    audio, midi = mp.find_pair(REB / "data/external/MMIP" / take)
    o = mp.process(audio=audio, midi=midi, fps=60)
    a = o["audio"]
    return dict(take=take[-8:], n_fft=n, win_ms=round(n / 44100 * 1000, 1), onsets=int(a[:, 0].sum()),
                notes=len(mp.merge_onsets(o["notes"][:, 0])), onset_P=o["onset_P"], onset_R=o["onset_R"],
                onset_F=o["onset_F"], offset_ms=o["onset_offset_ms"], tempo_audio=o["tempo_audio"],
                tempo_midi=o["tempo_midi"])


if __name__ == "__main__":
    import pandas as pd
    takes = sorted(p.name for p in (REB / "data/external/MMIP").iterdir() if p.name.startswith("Drums_"))
    jobs = [(t, n) for t in takes for n in WINDOWS]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(run, jobs))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "window_sweep.csv", index=False)
    df["tempo_err"] = (df.tempo_audio - df.tempo_midi).abs()
    print(df.groupby("n_fft")[["onset_P", "onset_R", "onset_F", "offset_ms", "onsets", "notes", "tempo_err"]]
          .agg(["mean", "median"]).round(3).T.to_string())
    piv = df.pivot(index="take", columns="n_fft", values="onset_F")
    print(piv.round(3).to_string())
    for n in (1024, 4096):
        dl = piv[2048] - piv[n]
        print(f"F(2048) - F({n}): mean {dl.mean():+.4f}  median {dl.median():+.4f}  2048 better in {(dl > 0).sum()}/14")
