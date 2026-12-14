"""Audio augmentation for audio->motion training: m audio variants per take, SAME motion label.

Disney 2026 (Sec. 3.2) makes m = 50 variants per sample by (1) re-synthesising the audio from the MIDI with a
random acoustic / electronic kit and (2) applying 13 random effects of strength U[0, 1]. Here:
  source "orig"    the original recording (always available)
  source "resynth" the MIDI rendered with FluidSynth + a General-MIDI soundfont, random drum kit
                   (needs `fluidsynth` and e.g. /usr/share/sounds/sf2/FluidR3_GM.sf2; skipped if missing)
  effects          a random chain of the effects that motion/exp_music_validation.py found NOT to move onsets,
                   with strengths capped where onset detection degraded:
                     gain (-12..+0 dB), EQ (high-pass 30..400 Hz, low-pass 16..3 kHz), compression
                     (threshold -6..-30 dB, ratio 1..8), reverb (RT60 0.2..0.85 s), white noise (SNR >= 25 dB).
                   NOT used: librosa pitch_shift (moves ~72 % of onsets one frame early) and any time stretch.
Each variant is checked against the clean original before it is kept:
  timing     onsets detected in the variant vs in the clean audio: median shift must be 0 and at most 15 % of
             onsets may move by more than half a frame; onset F vs MIDI may drop by at most 0.05
  audio      finite, peak <= 1 (no clipping: < 0.01 % samples at full scale)
  dynamics   Spearman correlation of MIDI velocity with the RMS at the hit frames must stay >= 0.8 x the clean
             value (compression must not erase loud/soft)
  features   per-dimension shift of the 44 features in units of the clean std (reported, not a criterion)
Kept variants: data/processed/mmip_aug/<take>/v<k>.npz (audio [T, 44], params as JSON, checks);
all variants incl. rejected: data/processed/mmip_aug/variants.csv.

  python motion/audio_augment.py --m 8                 # all 14 takes
  python motion/audio_augment.py --takes 18_11_57 --m 3 --save-wav
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import music_preprocessing as mp  # noqa: E402

RAW = ROOT / "data/external/mmip"
DATA = ROOT / "data/processed/mmip_v2"
OUT = ROOT / "data/processed/mmip_aug"
FPS = 60
SF2 = [Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"), Path("/usr/share/soundfonts/FluidR3_GM.sf2")]
GM_KITS = {0: "Standard", 8: "Room", 16: "Power", 24: "Electronic", 25: "TR-808", 32: "Jazz", 40: "Brush"}


# ---------------------------------------------------------------- effects (parameters explicit, all causal)
def sample_params(rng):
    p = {}
    if rng.random() < 0.7:
        p["gain_db"] = float(rng.uniform(-12, 0))
    if rng.random() < 0.5:
        p["eq"] = dict(hp_hz=float(rng.uniform(30, 400)), lp_hz=float(rng.uniform(3000, 16000)))
    if rng.random() < 0.5:
        p["compress"] = dict(thr_db=float(rng.uniform(-30, -6)), ratio=float(rng.uniform(1, 8)))
    if rng.random() < 0.5:
        p["reverb"] = dict(rt60_s=float(rng.uniform(0.2, 0.85)), mix=float(rng.uniform(0.1, 0.4)),
                           seed=int(rng.integers(1 << 31)))
    if rng.random() < 0.5:
        p["noise"] = dict(snr_db=float(rng.uniform(25, 45)), seed=int(rng.integers(1 << 31)))
    return p


def _compress(y, sr, thr_db, ratio):
    from numba import njit

    @njit(cache=True)
    def env_follow(x, a_at, a_re):
        e, out = 0.0, np.empty_like(x)
        for i in range(len(x)):
            v = x[i]
            e = a_at * e + (1 - a_at) * v if v > e else a_re * e + (1 - a_re) * v
            out[i] = e
        return out
    x = np.abs(y) / (np.abs(y).max() + 1e-12)
    env = env_follow(x, np.exp(-1 / (0.005 * sr)), np.exp(-1 / (0.08 * sr)))
    lev = 20 * np.log10(env + 1e-9)
    g = np.where(lev > thr_db, (thr_db + (lev - thr_db) / ratio) - lev, 0.0)
    out = y * 10 ** (g / 20)
    return out * (np.abs(y).max() / (np.abs(out).max() + 1e-12))       # make-up gain to the input peak


def apply(y, sr, p):
    from scipy import signal
    y = y.astype(np.float64)
    if "eq" in p:
        y = signal.sosfilt(signal.butter(2, p["eq"]["hp_hz"], "highpass", fs=sr, output="sos"), y)
        y = signal.sosfilt(signal.butter(2, p["eq"]["lp_hz"], "lowpass", fs=sr, output="sos"), y)
    if "compress" in p:
        y = _compress(y, sr, p["compress"]["thr_db"], p["compress"]["ratio"])
    if "reverb" in p:
        r = np.random.default_rng(p["reverb"]["seed"])
        n = int(p["reverb"]["rt60_s"] * sr)
        ir = r.normal(0, 1, n) * np.exp(-6.91 * np.arange(n) / n)
        wet = signal.fftconvolve(y, ir / np.sqrt((ir ** 2).sum()))[:len(y)]
        m = p["reverb"]["mix"]
        y = (1 - m) * y + m * wet * y.std() / (wet.std() + 1e-12)
    if "noise" in p:
        r = np.random.default_rng(p["noise"]["seed"])
        y = y + r.normal(0, y.std() / 10 ** (p["noise"]["snr_db"] / 20), len(y))
    if "gain_db" in p:
        y = y * 10 ** (p["gain_db"] / 20)
    pk = np.abs(y).max()
    if pk > 0.999:                     # never clip: scale down (a pure gain does not move onsets)
        y = y * 0.999 / pk
    return y.astype(np.float32)


# ---------------------------------------------------------------- resynthesis from MIDI
def find_sf2():
    return next((p for p in SF2 if p.exists()), None)


def resynth(mid, sr, kit_program, out_wav):
    """Render the MIDI on channel 10 with GM drum kit `kit_program` (bank 128) via the fluidsynth CLI."""
    import shutil
    import subprocess
    import tempfile

    import mido
    if shutil.which("fluidsynth") is None or find_sf2() is None:
        raise RuntimeError("resynth needs `fluidsynth` and a GM soundfont: sudo apt install fluidsynth fluid-soundfont-gm")
    mf = mido.MidiFile(str(mid))
    for tr in mf.tracks:                       # force channel 10 (index 9) + the chosen kit
        for msg in tr:
            if hasattr(msg, "channel"):
                msg.channel = 9
        tr.insert(0, mido.Message("program_change", channel=9, program=kit_program, time=0))
    with tempfile.NamedTemporaryFile(suffix=".mid") as tmp:
        mf.save(tmp.name)
        subprocess.run(["fluidsynth", "-ni", "-g", "1.0", "-r", str(int(sr)), "-F", str(out_wav), str(find_sf2()),
                        tmp.name], check=True, capture_output=True)


# ---------------------------------------------------------------- checks
def onsets(y, sr, hop):
    import librosa
    n_fft = int(2 ** np.round(np.log2(mp.WIN_S * sr)))
    st = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_fft=n_fft)
    return librosa.onset.onset_detect(onset_envelope=st, sr=sr, hop_length=hop, delta=mp.ONSET_DELTA) / FPS


def shift_ms(det, clean, tol=mp.MATCH_S):
    j = np.searchsorted(clean, det)
    d = []
    for t, k in zip(det, j):
        c = [clean[i] for i in (k - 1, k) if 0 <= i < len(clean)]
        if c:
            b = min(c, key=lambda x: abs(x - t))
            if abs(b - t) <= tol:
                d.append(t - b)
    return 1000 * np.array(d)


def dyn_corr(A, notes):
    from scipy.stats import spearmanr
    i = np.clip(np.round(notes[:, 0] * FPS).astype(int), 0, len(A) - 1)
    rms = np.array([A[max(k - 1, 0):k + 3, 2].max() for k in i])
    return float(spearmanr(notes[:, 2], rms).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="*")
    ap.add_argument("--m", type=int, default=8, help="variants per take")
    ap.add_argument("--p-resynth", type=float, default=0.5, help="share of variants re-synthesised from MIDI")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-wav", action="store_true")
    a = ap.parse_args()
    import pandas as pd
    import soundfile as sf
    rng = np.random.default_rng(a.seed)
    can_resynth = find_sf2() is not None and __import__("shutil").which("fluidsynth") is not None
    if not can_resynth:
        print("[audio_augment] fluidsynth / soundfont not found: effects on the original audio only")
    takes = a.takes or sorted(p.stem for p in DATA.glob("*.npz"))
    rows = []
    for tk in takes:
        T = len(np.load(DATA / f"{tk}.npz")["motion"])
        wav, mid = mp.find_pair(RAW / f"Drums_03_09_24_{tk}")
        (_, y0), = mp.load_audio(wav, FPS)[0]
        sr, hop = mp.grid_rate(FPS)
        notes = mp.load_midi(mid)
        ref = mp.merge_onsets(notes[:, 0])
        clean = onsets(y0, sr, hop)
        F0 = mp.onset_scores(clean, ref)[2]
        A0 = mp.audio_features(y0, sr, hop)
        A0 = mp.fit_length(A0, T)
        dc0 = dyn_corr(A0, notes)
        mu0, sd0 = A0.mean(0), A0.std(0) + 1e-6
        od = OUT / tk
        od.mkdir(parents=True, exist_ok=True)
        k = 0
        for v in range(a.m):
            params = sample_params(rng)
            src = "orig"
            y = y0
            if can_resynth and rng.random() < a.p_resynth:
                kit = int(rng.choice(list(GM_KITS)))
                tmpw = od / f"_resynth_{kit}.wav"
                if not tmpw.exists():
                    resynth(mid, sr, kit, tmpw)
                yr, _ = sf.read(tmpw)
                y = (yr.mean(1) if yr.ndim == 2 else yr).astype(np.float32)
                y = np.pad(y, (0, max(0, len(y0) - len(y))))[:len(y0)]
                src = f"resynth:{GM_KITS[kit]}"
            ya = apply(y, sr, params)
            A = mp.fit_length(mp.audio_features(ya, sr, hop), T)
            det = onsets(ya, sr, hop)
            # timing vs the clean audio of the SAME source (orig: the recording; resynth: vs the MIDI)
            sh = shift_ms(det, clean) if src == "orig" else np.array([])
            P, R, F, off = mp.onset_scores(det, ref)
            moved = float(np.mean(np.abs(sh) > 1000 / FPS / 2)) if len(sh) else np.nan
            dc = dyn_corr(A, notes)
            clip = float(np.mean(np.abs(ya) >= 0.999))
            fshift = np.abs((A.mean(0) - mu0) / sd0)
            ok_t = (src != "orig") or (len(sh) and abs(np.median(sh)) < 1 and moved <= 0.15)
            ok = bool(ok_t and F >= F0 - 0.05 and np.isfinite(ya).all() and clip < 1e-4
                      and np.isfinite(A).all() and dc >= 0.8 * dc0)
            row = dict(take=tk, variant=v, source=src, params=json.dumps(params), onset_F=round(F, 3),
                       dF=round(F - F0, 3), offset_ms=round(off, 1),
                       shift_med_ms=round(float(np.median(sh)), 2) if len(sh) else np.nan,
                       moved_half_frame=round(moved, 3) if np.isfinite(moved) else np.nan,
                       vel_rms_rho=round(dc, 3), vel_rms_rho_clean=round(dc0, 3), clip_frac=clip,
                       feat_shift_max_sd=round(float(fshift.max()), 2), feat_shift_mean_sd=round(float(fshift.mean()), 2),
                       kept=ok)
            rows.append(row)
            if ok:
                np.savez_compressed(od / f"v{k}.npz", audio=A, params=json.dumps(params), source=src,
                                    checks=json.dumps({kk: row[kk] for kk in row if kk not in ("params",)}, default=str))
                if a.save_wav:
                    sf.write(od / f"v{k}.wav", ya, int(sr))
                k += 1
            print(f"{tk} v{v} {src:18s} F {F:.3f} (clean {F0:.3f}) shift {row['shift_med_ms']} moved {row['moved_half_frame']} "
                  f"rho {dc:.2f}/{dc0:.2f} -> {'kept' if ok else 'REJECTED'}  {list(params)}", flush=True)
    df = pd.DataFrame(rows)
    p = OUT / "variants.csv"
    if p.exists() and a.takes:
        old = pd.read_csv(p)
        df = pd.concat([old[~old.take.astype(str).isin(takes)], df])
    df.to_csv(p, index=False)
    print(f"kept {int(df.kept.sum())} / {len(df)} -> {OUT}")


if __name__ == "__main__":
    main()
