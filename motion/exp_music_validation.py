"""Validation of motion/music_preprocessing.py beyond the data its settings were chosen on.

  part mmip     (MMIP, 14 takes, ONSET_DELTA = 0.02)
                 recall of the audio onsets by MIDI velocity (ghost notes), and the beat-tracker failure on
                 take 19_01_44: local tempo (30 s windows) from the audio beats vs from the MIDI notes.
  part effects  (MMIP, first 90 s of each take) robustness to the audio effects an augmentation would use:
                 gain, white noise, reverb, EQ (high-pass + low-pass), compression, pitch shift, each at
                 strength 0.25 / 0.5 / 1.0. For each: onset F vs MIDI, and the TIME SHIFT of the detected onsets
                 relative to the clean audio (an effect that moves onsets would break audio-motion alignment).
                 All filters are causal (as a real effect would be), so any delay they add is measured.
  part groove   (Groove MIDI Dataset audio, never used for tuning; data/external/groove_audio) onset P/R/F and
                 offset vs MIDI, recall by velocity, tempo check vs the metronome BPM in info.csv; by split and
                 by beat / fill.

  python motion/exp_music_validation.py mmip effects        -> analysis/report/music_validation/*.txt, *.png
  python motion/exp_music_validation.py groove
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import music_preprocessing as mp  # noqa: E402

RAW = ROOT / "data/external/mmip"
GROOVE = ROOT / "data/external/groove_audio/groove"
OUT = ROOT / "analysis/report/music_validation"
FPS = 60
VBINS = [(0, 40), (40, 70), (70, 100), (100, 128)]


def mmip_takes():
    return sorted(RAW.glob("Drums_03_09_24_*"))


def onset_times(y, sr, hop, delta=mp.ONSET_DELTA):
    import librosa
    n_fft = int(2 ** np.round(np.log2(mp.WIN_S * sr)))
    st = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_fft=n_fft)
    return librosa.onset.onset_detect(onset_envelope=st, sr=sr, hop_length=hop, delta=delta) / FPS, st


def recall_by_velocity(det, notes):
    rows = []
    for t0 in mp.merge_onsets(notes[:, 0]):
        g = notes[np.abs(notes[:, 0] - t0) <= 0.03]
        rows.append((g[:, 2].max(), np.any(np.abs(det - t0) <= mp.MATCH_S)))
    return np.array(rows, float)


def vel_lines(vr, tag):
    out = []
    for lo, hi in VBINS:
        s = (vr[:, 0] >= lo) & (vr[:, 0] < hi)
        if s.any():
            out.append(f"   {tag} recall, MIDI velocity {lo:3d}-{hi - 1:3d}: {vr[s, 1].mean():.2f}  (n {int(s.sum())})")
    return out


# ------------------------------------------------------------------ part mmip
def part_mmip(lines):
    import librosa
    lines.append(f"== MMIP, ONSET_DELTA = {mp.ONSET_DELTA}")
    allv = []
    for d in mmip_takes():
        wav, mid = mp.find_pair(d)
        (_, y), = mp.load_audio(wav, FPS)[0]
        sr, hop = mp.grid_rate(FPS)
        det, st = onset_times(y, sr, hop)
        notes = mp.load_midi(mid)
        allv.append(recall_by_velocity(det, notes))
        if d.name.endswith("19_01_44"):
            _, beats = librosa.beat.beat_track(onset_envelope=st, sr=sr, hop_length=hop)
            bt = beats / FPS
            lines.append("   19_01_44 local tempo, 30 s windows (audio beat tracker / MIDI notes, BPM):")
            for w0 in np.arange(0, notes[:, 0].max(), 30):
                b = bt[(bt >= w0) & (bt < w0 + 30)]
                n = notes[(notes[:, 0] >= w0) & (notes[:, 0] < w0 + 30), 0]
                if len(b) > 3 and len(n) > 8:
                    ta = 60 / np.median(np.diff(b))
                    tm = mp.tempo_from_notes(n - w0)
                    lines.append(f"     {w0:5.0f}-{w0 + 30:3.0f} s: {ta:6.1f} / {tm:6.1f}   ratio {ta / tm:.2f}")
            # inter-onset intervals of the merged MIDI onsets, in beats of the MIDI-note tempo
            tm = mp.tempo_from_notes(notes[:, 0])
            ioi = np.diff(mp.merge_onsets(notes[:, 0])) * tm / 60
            h, e = np.histogram(ioi, bins=[0, 0.2, 0.3, 0.4, 0.6, 0.7, 0.9, 1.1, 2, 10])
            lines.append(f"   19_01_44 IOI in beats (at {tm:.0f} BPM): " +
                         ", ".join(f"{e[i]:.1f}-{e[i + 1]:.1f}: {h[i]}" for i in range(len(h))))
            lines.append("     (0.33 / 0.67 = triplets, 0.25 / 0.5 = straight 16ths / 8ths)")
    vr = np.concatenate(allv)
    lines += vel_lines(vr, "MMIP")
    lines.append(f"   overall recall {vr[:, 1].mean():.2f}; share of onsets with velocity < 70: {(vr[:, 0] < 70).mean():.0%}")


# ------------------------------------------------------------------ part effects
def fx(name, s, y, sr, rng):
    import librosa
    from scipy import signal
    if name == "gain":
        return y * 10 ** (-12 * s / 20)
    if name == "noise":
        snr = 40 - 30 * s                       # 32.5 / 25 / 10 dB
        return y + rng.normal(0, y.std() / 10 ** (snr / 20), len(y))
    if name == "reverb":
        rt60 = 0.2 + 1.3 * s                    # 0.5 / 0.85 / 1.5 s
        n = int(rt60 * sr)
        ir = rng.normal(0, 1, n) * np.exp(-6.91 * np.arange(n) / n)
        ir = ir / np.sqrt((ir ** 2).sum())
        wet = signal.fftconvolve(y, ir)[:len(y)]
        mix = 0.6 * s
        return (1 - mix) * y + mix * wet * y.std() / (wet.std() + 1e-12)
    if name == "eq":
        hp = signal.butter(2, 30 + 370 * s, "highpass", fs=sr, output="sos")
        lp = signal.butter(2, 16000 - 13000 * s, "lowpass", fs=sr, output="sos")
        return signal.sosfilt(lp, signal.sosfilt(hp, y))
    if name == "compress":
        thr, ratio = -6 - 24 * s, 1 + 7 * s     # dB re the peak, ratio
        a_at, a_re = np.exp(-1 / (0.005 * sr)), np.exp(-1 / (0.08 * sr))
        x = np.abs(y) / (np.abs(y).max() + 1e-12)
        env = np.empty_like(x)
        e = 0.0
        for i, v in enumerate(x):                 # causal peak follower (attack 5 ms, release 80 ms)
            e = a_at * e + (1 - a_at) * v if v > e else a_re * e + (1 - a_re) * v
            env[i] = e
        lev = 20 * np.log10(env + 1e-9)
        g = np.where(lev > thr, (thr + (lev - thr) / ratio) - lev, 0.0)
        return y * 10 ** (g / 20)
    if name == "pitch":
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=4 * s * (1 if rng.random() < 0.5 else -1))
    raise ValueError(name)


def shift_vs_clean(det, clean, tol=mp.MATCH_S):
    j = np.searchsorted(clean, det)
    d = []
    for t, k in zip(det, j):
        c = [clean[i] for i in (k - 1, k) if 0 <= i < len(clean)]
        if c:
            b = min(c, key=lambda x: abs(x - t))
            if abs(b - t) <= tol:
                d.append(t - b)
    return 1000 * np.array(d)


def part_effects(lines):
    import time
    rng = np.random.default_rng(0)
    names = ["gain", "noise", "reverb", "eq", "compress", "pitch"]
    S = [0.25, 0.5, 1.0]
    res = {}
    tic = time.time()
    for d in mmip_takes():
        wav, mid = mp.find_pair(d)
        (_, y), = mp.load_audio(wav, FPS)[0]
        sr, hop = mp.grid_rate(FPS)
        y = y[:90 * sr]
        ref = mp.merge_onsets(mp.load_midi(mid)[:, 0])
        ref = ref[ref < 90]
        clean, _ = onset_times(y, sr, hop)
        res.setdefault(("clean", 0), []).append((*mp.onset_scores(clean, ref), 0.0, 0.0))
        for n in names:
            for s in S:
                det, _ = onset_times(fx(n, s, y, sr, rng).astype(np.float32), sr, hop)
                sh = shift_vs_clean(det, clean)
                P, R, F, off = mp.onset_scores(det, ref)
                res.setdefault((n, s), []).append((P, R, F, off, np.median(sh) if len(sh) else np.nan,
                                                   np.mean(np.abs(sh) > 1000 / FPS / 2) if len(sh) else np.nan))
        print(d.name, f"{time.time() - tic:.0f}s", flush=True)
    lines.append("\n== audio effects (MMIP, 14 takes x first 90 s): onset detection after each effect")
    lines.append("   effect     strength   F     dF vs clean   offset vs MIDI   shift vs clean (median)   onsets moved > half a frame")
    F0 = np.mean([v[2] for v in res[("clean", 0)]])
    O0 = np.nanmean([v[3] for v in res[("clean", 0)]])
    lines.append(f"   clean         -      {F0:.3f}       -          {O0:+6.1f} ms")
    for n in names:
        for s in S:
            v = np.array(res[(n, s)], float)
            lines.append(f"   {n:9s}   {s:4.2f}     {v[:, 2].mean():.3f}    {v[:, 2].mean() - F0:+.3f}      "
                         f"{np.nanmean(v[:, 3]):+6.1f} ms          {np.nanmean(v[:, 4]):+6.2f} ms              "
                         f"{np.nanmean(v[:, 5]):.1%}")
    return res, F0


# ------------------------------------------------------------------ part groove
def part_groove(lines):
    import csv
    import time
    rows = list(csv.DictReader(open(GROOVE / "info.csv")))
    rows = [r for r in rows if r.get("audio_filename") and (GROOVE / r["audio_filename"]).exists()]
    lines.append(f"\n== Groove MIDI Dataset audio (not used for tuning): {len(rows)} performances with audio")
    per, allv = [], []
    tic = time.time()
    for k, r in enumerate(rows):
        o = mp.process(GROOVE / r["audio_filename"], GROOVE / r["midi_filename"], FPS)
        det = o["t"][o["audio"][:, 0] > 0]
        notes = o["notes"]
        allv.append(recall_by_velocity(det, notes))
        dur = float(r["duration"])
        bpm = float(r["bpm"])
        ta = o["tempo_audio"]
        ratio = ta / bpm if np.isfinite(ta) else np.nan
        per.append(dict(split=r["split"], kind=r["beat_type"], drummer=r["drummer"], dur=dur, F=o["onset_F"],
                        P=o["onset_P"], R=o["onset_R"], off=o["onset_offset_ms"], bpm=bpm, ta=ta, ratio=ratio))
        if k % 100 == 0:
            print(k, len(rows), f"{time.time() - tic:.0f}s", flush=True)
    import pandas as pd
    df = pd.DataFrame(per)
    df.to_csv(OUT / "groove_per_file.csv", index=False)

    def agg(g, tag):
        w = g.dur / g.dur.sum()
        return (f"   {tag:28s} n {len(g):4d}  P {np.sum(w * g.P):.2f}  R {np.sum(w * g.R):.2f}  F {np.sum(w * g.F):.2f} "
                f"(duration-weighted; median F {g.F.median():.2f})  offset {g.off.median():+5.1f} ms")
    lines.append(agg(df, "all"))
    for (sp, kd), g in df.groupby(["split", "kind"]):
        lines.append(agg(g, f"{sp} / {kd}"))
    lines.append(f"   worst 5 percent of files by F: F < {df.F.quantile(0.05):.2f}")
    lines += vel_lines(np.concatenate(allv), "Groove")
    long = df[(df.kind == "beat") & (df.dur >= 20)]
    r = long.ratio
    ok = (r - 1).abs() < 0.04
    dbl = ((r - 2).abs() < 0.08) | ((r - 0.5).abs() < 0.02)
    lines.append(f"   tempo vs metronome BPM (beats >= 20 s, n {len(long)}): same {ok.mean():.0%}, "
                 f"double / half {dbl.mean():.0%}, other {(~ok & ~dbl).mean():.0%}")
    return df


def figure_effects(res, F0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["gain", "noise", "reverb", "eq", "compress", "pitch"]
    S = [0.25, 0.5, 1.0]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    cols = ["#2a78d6", "#eb6834", "#1f9e74", "#8a5cd1", "#c9a227", "#d62a72"]
    for n, c in zip(names, cols):
        axs[0].plot(S, [np.mean([v[2] for v in res[(n, s)]]) for s in S], marker="o", color=c, label=n)
        axs[1].plot(S, [np.nanmean([v[4] for v in res[(n, s)]]) for s in S], marker="o", color=c, label=n)
    axs[0].axhline(F0, color="k", lw=0.8, ls=":")
    axs[0].set_ylabel("onset F vs MIDI")
    axs[1].axhspan(-1000 / FPS / 2, 1000 / FPS / 2, color="#eee", zorder=0)
    axs[1].set_ylabel("median onset shift vs clean (ms)\n(grey = within half a 60 fps frame)")
    for a in axs:
        a.set_xlabel("effect strength")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    axs[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "effects.png", dpi=130)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = sys.argv[1:] or ["mmip", "effects"]
    for p in parts:
        lines = []
        if p == "mmip":
            part_mmip(lines)
        elif p == "effects":
            res, F0 = part_effects(lines)
            figure_effects(res, F0)
        elif p == "groove":
            part_groove(lines)
        txt = "\n".join(lines)
        print(txt, flush=True)
        (OUT / f"{p}.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
