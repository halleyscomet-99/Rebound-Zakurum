"""Experiments behind the choices in motion/music_preprocessing.py, on all 14 MMIP takes.

A  Binary onset detector vs MIDI: precision / recall / F (+-50 ms, chords within 30 ms merged) for several
   peak-picking thresholds (delta) at 60 and 120 fps; recall by MIDI velocity (are soft notes missed?).
B  Tempo: audio beat tracker vs the tempo of the MIDI notes themselves (the MIDI set_tempo of 120 is a DAW
   default: the notes are not on its grid).
C  Information probe (cheap stand-in for training the generator): how well can a LINEAR model predict the
   drummer's hand motion from the audio features of a +-133 ms window?  Leave-one-take-out ridge regression;
   targets = 3-D velocity of both hand tips (R^2 on the held-out take), plus the hand that plays each snare
   note (accuracy; labels from the mocap: the hand moving down faster just before the note).
   Feature sets: base44 (binary onset, the Disney-style default), cont44 (continuous onset strength in place
   of the binary onset = the previous version), base44+strength (45), lr88 (left + right channel), ms88
   (mid + side). A linear probe says how much linearly usable information there is, not how a diffusion
   model will do; it is a sanity check for the ablation options, not a result for the thesis.

  python motion/exp_music_features.py        -> analysis/report/music_features/{summary.txt, *.png}
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import music_preprocessing as mp  # noqa: E402

RAW = ROOT / "data/external/mmip"
DATA = ROOT / "data/processed/mmip_v2"
OUT = ROOT / "analysis/report/music_features"
TAPS = np.arange(-8, 9, 2)          # context frames at 60 fps (+-133 ms)
SUB = 2                             # use every 2nd frame for the velocity probe
ALPHA = 100.0


def takes():
    return sorted(p.name.replace("Drums_03_09_24_", "") for p in RAW.glob("Drums_03_09_24_*"))


def part_a(lines):
    import librosa
    lines.append("== A. binary onset detection vs MIDI (mean over 14 takes)")
    deltas = [0.02, 0.04, 0.07, 0.10, 0.20]
    res = {}
    vel_rec = []
    for fps in (60, 120):
        for tk in takes():
            wav, mid = mp.find_pair(RAW / f"Drums_03_09_24_{tk}")
            chans, sr, hop = mp.load_audio(wav, fps)
            y = chans[0][1]
            n_fft = int(2 ** np.round(np.log2(mp.WIN_S * sr)))
            st = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_fft=n_fft)
            notes = mp.load_midi(mid)
            ref = mp.merge_onsets(notes[:, 0])
            for dl in deltas:
                on = librosa.onset.onset_detect(onset_envelope=st, sr=sr, hop_length=hop, delta=dl)
                res.setdefault((fps, dl), []).append(mp.onset_scores(on / fps, ref))
                if fps == 60 and dl == mp.ONSET_DELTA:
                    det = on / fps
                    # recall per note velocity: is there a detection within 50 ms of the (loudest note of the) onset
                    for t0 in ref:
                        grp = notes[np.abs(notes[:, 0] - t0) <= 0.03]
                        vel_rec.append((grp[:, 2].max(), np.any(np.abs(det - t0) <= mp.MATCH_S)))
    lines.append("   fps  delta   P     R     F    offset_ms")
    for (fps, dl), v in res.items():
        v = np.array(v)
        lines.append(f"   {fps:3d}  {dl:.2f}  {v[:, 0].mean():.2f}  {v[:, 1].mean():.2f}  {v[:, 2].mean():.2f}  "
                     f"{np.nanmean(v[:, 3]):+6.1f}")
    vr = np.array(vel_rec, float)
    for lo, hi in [(0, 40), (40, 70), (70, 100), (100, 128)]:
        s = (vr[:, 0] >= lo) & (vr[:, 0] < hi)
        if s.any():
            lines.append(f"   recall at 60 fps, delta {mp.ONSET_DELTA}, MIDI velocity {lo}-{hi - 1}: "
                         f"{vr[s, 1].mean():.2f} (n {int(s.sum())})")
    # how close are neighbouring onsets? (a 60 fps grid cannot separate two hits < ~2 frames apart)
    gaps = np.concatenate([np.diff(mp.merge_onsets(mp.load_midi(mp.find_pair(RAW / f"Drums_03_09_24_{tk}")[1])[:, 0]))
                           for tk in takes()])
    lines.append(f"   gaps between merged MIDI onsets: < 50 ms {np.mean(gaps < 0.05):.0%}, < 80 ms {np.mean(gaps < 0.08):.0%}, "
                 f"median {1000 * np.median(gaps):.0f} ms")
    return res


def features_all():
    """Per take, 60 fps: ms + onset strength (mono = mid) and lr, cut to the mocap length."""
    F = {}
    for tk in takes():
        z = np.load(DATA / f"{tk}.npz")
        T = len(z["motion"])
        wav, mid = mp.find_pair(RAW / f"Drums_03_09_24_{tk}")
        ms = mp.process(wav, mid, 60, T, stereo="ms", extra_onset_strength=True)
        lr = mp.process(wav, None, 60, T, stereo="lr")
        F[tk] = dict(ms=ms["audio"], lr=lr["audio"], tempo=(ms["tempo_audio"], ms["tempo_midi"]),
                     onsetF=ms["onset_F"], tip=z["hand_tip"].astype(float), notes=z["notes"])
        print(tk, "features done", flush=True)
    return F


def sets(f):
    M, S = f["ms"][:, :45], f["ms"][:, 45:]
    base = M[:, :44]
    cont = base.copy()
    cont[:, 0] = M[:, 44]
    return {"base44": base, "cont44": cont, "base44+strength": M, "lr88": f["lr"], "ms88": np.c_[base, S[:, :44]]}


def window(X, idx):
    T = len(X)
    return np.concatenate([X[np.clip(idx + d, 0, T - 1)] for d in TAPS], 1)


def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    ym = y.mean(0)
    W = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (y - ym))
    return lambda Z: ((Z - mu) / sd) @ W + ym


def snare_hand(tip, notes):
    vz = np.gradient(tip[:, :, 2], axis=0) * 60
    idx, lab = [], []
    for t, p, v in notes:
        i = int(round(t * 60))
        if int(p) in (38, 40, 37) and 4 <= i < len(tip) - 2:
            d = -vz[i - 4:i].mean(0)
            idx.append(i)
            lab.append(1.0 if d[1] > d[0] else -1.0)
    return np.array(idx), np.array(lab)


def part_bc(lines, F):
    lines.append("\n== B. tempo: audio beat tracker vs MIDI notes (BPM)")
    for tk, f in F.items():
        a, m = f["tempo"]
        lines.append(f"   {tk}: audio {a:6.1f}  MIDI notes {m:6.1f}  {'OK' if abs(a / m - 1) < 0.04 else 'DIFFER'}")
    lines.append("\n== C. linear probe, leave-one-take-out (mean over 14 held-out takes)")
    lines.append("   set               dims  hand-velocity R2   snare-hand accuracy")
    tks = list(F)
    rows = {}
    for name in sets(F[tks[0]]):
        r2s, accs = [], []
        Xv = {}
        Yv = {}
        Xh, Yh = {}, {}
        for tk in tks:
            X = sets(F[tk])[name]
            tip = F[tk]["tip"]
            vel = np.gradient(tip.reshape(len(tip), -1), axis=0) * 60
            idx = np.arange(8, len(X) - 8, SUB)
            Xv[tk], Yv[tk] = window(X, idx).astype(np.float32), vel[idx]
            hi, hl = snare_hand(tip, F[tk]["notes"])
            Xh[tk], Yh[tk] = window(X, hi), hl
        for tk in tks:
            tr = [k for k in tks if k != tk]
            f = ridge_fit(np.concatenate([Xv[k] for k in tr]), np.concatenate([Yv[k] for k in tr]), ALPHA)
            P, Y = f(Xv[tk]), Yv[tk]
            r2s.append(np.mean(1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)))
            g = ridge_fit(np.concatenate([Xh[k] for k in tr]), np.concatenate([Yh[k] for k in tr])[:, None], ALPHA)
            accs.append(np.mean(np.sign(g(Xh[tk])[:, 0]) == Yh[tk]))
        maj = np.mean([max(np.mean(Yh[k] > 0), np.mean(Yh[k] < 0)) for k in tks])
        rows[name] = (np.mean(r2s), np.std(r2s), np.mean(accs), np.std(accs))
        lines.append(f"   {name:16s} {sets(F[tks[0]])[name].shape[1]:4d}   {np.mean(r2s):.3f} +- {np.std(r2s):.3f}"
                     f"      {np.mean(accs):.3f} +- {np.std(accs):.3f}")
        print(lines[-1], flush=True)
    lines.append(f"   (snare-hand baseline 'always the majority hand of the held-out take': {maj:.3f})")
    return rows


def figure(res, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axs[0]
    for fps, c in ((60, "#2a78d6"), (120, "#eb6834")):
        ds_ = sorted(dl for (f, dl) in res if f == fps)
        F = [np.mean([v[2] for v in res[(fps, dl)]]) for dl in ds_]
        R = [np.mean([v[1] for v in res[(fps, dl)]]) for dl in ds_]
        P = [np.mean([v[0] for v in res[(fps, dl)]]) for dl in ds_]
        ax.plot(ds_, F, color=c, lw=2, marker="o", label=f"F, {fps} fps")
        ax.plot(ds_, R, color=c, lw=1, ls="--", label=f"recall, {fps} fps")
        ax.plot(ds_, P, color=c, lw=1, ls=":", label=f"precision, {fps} fps")
    ax.set_xlabel("onset peak-picking threshold (delta)")
    ax.set_title("A. audio onsets vs MIDI (14 takes)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    names = list(rows)
    v = np.array([rows[n][0] for n in names])
    e = np.array([rows[n][1] for n in names])
    ax.barh(names, v, xerr=e, color="#2a78d6", height=0.5)
    ax.invert_yaxis()
    ax.set_xlabel("hand-velocity R2, held-out take (linear probe)")
    ax.set_title("C. information in each feature set", loc="left", fontsize=9)
    for a in axs:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "music_features.png", dpi=130)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    res = part_a(lines)
    print("\n".join(lines), flush=True)
    F = features_all()
    rows = part_bc(lines, F)
    txt = "\n".join(lines)
    print(txt)
    (OUT / "summary.txt").write_text(txt + "\n")
    figure(res, rows)
    print(OUT / "music_features.png")


if __name__ == "__main__":
    main()
