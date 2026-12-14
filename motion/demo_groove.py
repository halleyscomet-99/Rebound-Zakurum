"""Does the audio -> motion Bi-LSTM work on music it has never heard?  Groove tracks + one held-out MMIP take.

1. Bi-LSTM trained on ALL 14 MMIP takes (same recipe as train_bilstm.py, aligned audio + augmentation), applied to
   Groove MIDI Dataset tracks (other drummers, other kit, 67-215 BPM). No motion ground truth there, so only
   music-alignment and plausibility: kinematic hits vs the hand-played MIDI notes (hit P/R/F, +-50 ms), BAS,
   hits per second, hand speed and jerk compared with the real MMIP drummer.
2. Held-out check: the leave-one-take-out model of 18_55_20 next to the real motion of that take.
Videos (stick figure, front + side view, with the audio): analysis/report/groove_demo/*.mp4, metrics in metrics.csv.

  python motion/demo_groove.py
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import music_preprocessing as mp  # noqa: E402
import skeleton as sk  # noqa: E402
import train_bilstm as tb  # noqa: E402

OUT = ROOT / "analysis/report/groove_demo"
GROOVE = ROOT / "data/external/groove_audio/groove"
MMIP_AUDIO = Path.home() / "Github/Rebound/data/external/MMIP"
TRACKS = {"rock_100": "drummer9/session1/2", "funk_117": "drummer1/session3/16",
          "jazz-swing_215": "drummer10/session1/4", "hiphop_67": "drummer7/session3/38"}
REF = "18_55_20"                      # skeleton / seat used to display generated motion
FPS = tb.FPS
EDGES = [(j, p) for j, p in enumerate(sk.PARENT) if p >= 0]


def norm_stats(D, test):
    tr = [k for k in D if k != test]
    A = np.concatenate([D[k]["audio"] for k in tr])
    M = np.concatenate([D[k]["motion"] for k in tr])
    return dict(a_mu=A.mean(0), a_sd=A.std(0) + 1e-6, m_mu=M.mean(0), m_sd=M.std(0) + 1e-6)


def model_all(D):
    p = tb.MODELS / "all_aligned.pt"
    if p.exists():
        net = tb.Net(44).to(tb.DEV)
        net.load_state_dict(torch.load(p, map_location=tb.DEV))
        return net.eval(), norm_stats(D, None)
    import argparse
    a = argparse.Namespace(steps=2500, batch=32, w_vel=1.0, w_fk=1.0)
    net, nm, _ = tb.train_fold(D, None, "aligned", a, 0)          # test=None -> all 14 takes in training
    torch.save(net.state_dict(), p)
    return net.eval(), nm


def generate(net, nm, audio):
    x = ((audio - nm["a_mu"]) / nm["a_sd"]).astype(np.float32)
    return tb.predict(net, x) * nm["m_sd"] + nm["m_mu"]


def joints(motion, d):
    R = sk.sixd_to_mat(motion[:, 3:].reshape(len(motion), len(sk.BODY), 6).astype(float))
    X, _, tips = sk.fk(motion[:, :3] + d["root0"], R, d["offsets"].astype(float), d["hand_len"])
    return X, tips


def kin_hits(tips):
    v = np.gradient(tips, axis=0) * FPS
    kb = []
    for h in range(2):
        vz = v[:, h, 2]
        cross = np.flatnonzero((vz[:-1] < 0) & (vz[1:] >= 0)) + 1
        kb += [i for i in cross if i >= 6 and vz[i - 6:i].min() < -0.15]
    return np.sort(np.array(kb)), v


def metrics(tips, notes, T):
    hand = notes[~np.isin(notes[:, 1].astype(int), tb.FEET)]
    onsets = mp.merge_onsets(hand[:, 0])
    kb, v = kin_hits(tips)
    P, R, F, off = mp.onset_scores(kb / FPS, onsets, tol=0.05) if len(kb) else (0, 0, 0, np.nan)
    idx = np.round(onsets * FPS).astype(int)
    idx = idx[(idx >= 4) & (idx < T)]
    bas = float(np.mean(np.exp(-np.abs(idx[:, None] - kb[None]).min(1) ** 2 / 18))) if len(kb) else 0.0
    jerk = np.linalg.norm(np.diff(v, 2, axis=0), axis=-1).mean() * FPS ** 2
    return dict(hit_P=P, hit_R=R, hit_F=F, hit_offset_ms=off, bas=bas, notes_per_s=len(onsets) / (T / FPS),
                hits_per_s=len(kb) / (T / FPS), hand_speed=float(np.linalg.norm(v, axis=-1).mean()),
                jerk=float(jerk))


def render(name, layers, audio_path, t0, dur, title, onsets):
    """layers: list of (label, joints [T, B, 3], tips [T, 2, 3], colour, alpha). Writes OUT/name.mp4 with audio."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    vfps, step = 30, FPS // 30
    f0, f1 = int(t0 * FPS), int((t0 + dur) * FPS)
    allX = np.concatenate([L[1][f0:f1].reshape(-1, 3) for L in layers])
    lo, hi = np.percentile(allX, 0.5, 0), np.percentile(allX, 99.5, 0)
    half = (hi - lo).max() / 2 + 0.08
    c = (lo + hi) / 2
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.4), dpi=100)
    fig.patch.set_facecolor("white")
    views = [(0, 2, "front (x-z)"), (1, 2, "side (y-z)")]
    artists = []
    for ax, (i, j, lab) in zip(axs, views):
        ax.set_xlim(c[i] - half, c[i] + half)
        ax.set_ylim(c[j] - half, c[j] + half)
        ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(lab, fontsize=10, color="#555")
        for s in ax.spines.values():
            s.set_color("#ddd")
        per = []
        for label, X, tips, col, al in layers:
            lines = [ax.plot([], [], "-", color=col, lw=3, alpha=al, solid_capstyle="round")[0] for _ in EDGES]
            trail = [ax.plot([], [], "-", color=col, lw=1, alpha=al * 0.6)[0] for _ in range(2)]
            dots = ax.plot([], [], "o", color=col, ms=7, alpha=al)[0]
            per.append((X, tips, lines, trail, dots))
        flash = ax.text(0.03, 0.95, "", transform=ax.transAxes, fontsize=16, color="#d33", va="top")
        artists.append((i, j, per, flash))
    handles = [plt.Line2D([], [], color=L[3], lw=3, alpha=L[4], label=L[0]) for L in layers]
    fig.legend(handles=handles, loc="lower center", ncol=len(layers), frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    tmp = OUT / f"_{name}.mp4"
    w = FFMpegWriter(fps=vfps, bitrate=2500)
    on_f = set(np.round(onsets * FPS).astype(int).tolist())
    with w.saving(fig, str(tmp), dpi=100):
        for f in range(f0, f1, step):
            for i, j, per, flash in artists:
                for X, tips, lines, trail, dots in per:
                    for ln, (a, b) in zip(lines, EDGES):
                        ln.set_data([X[f, a, i], X[f, b, i]], [X[f, a, j], X[f, b, j]])
                    for h, tr in enumerate(trail):
                        g = slice(max(f0, f - 20), f + 1)
                        tr.set_data(tips[g, h, i], tips[g, h, j])
                    dots.set_data(tips[f, :, i], tips[f, :, j])
                flash.set_text("●" if any(k in on_f for k in range(f - 2, f + 2)) else "")
            w.grab_frame()
    plt.close(fig)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ss", f"{t0}", "-t", f"{dur}",
                    "-i", str(audio_path), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-shortest", str(OUT / f"{name}.mp4")], check=True)
    tmp.unlink()


def main():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    D = tb.load()
    ref = D[REF]
    rows = []
    # real MMIP drummer, for scale
    for k in D:
        rows.append(dict(name=f"mmip_real_{k}", kind="mmip_real", **metrics(D[k]["tip"].astype(float), D[k]["notes"],
                                                                         len(D[k]["motion"]))))
    # 1. new music
    net, nm = model_all(D)
    info = pd.read_csv(GROOVE / "info.csv").set_index("id")
    for name, gid in TRACKS.items():
        r = info.loc[gid]
        wav, mid = GROOVE / r.audio_filename, GROOVE / r.midi_filename
        o = mp.process(audio=wav, midi=mid, fps=FPS)
        pred = generate(net, nm, o["audio"])
        X, tips = joints(pred, ref)
        m = metrics(tips, o["notes"], len(pred))
        rows.append(dict(name=name, kind="groove_generated", bpm=r.bpm, style=r["style"], **m))
        print(name, {k: round(v, 3) for k, v in m.items()}, flush=True)
        hand = o["notes"][~np.isin(o["notes"][:, 1].astype(int), tb.FEET)][:, 0]
        render(f"groove_{name}", [("generated (Bi-LSTM, all 14 MMIP takes)", X, tips, "#d1495b", 1.0)], wav,
               2.0, min(30.0, r.duration - 3), f"New music: Groove {r['style']} {r.bpm} BPM  (red dot = MIDI hand note)",
               hand)
    # 2. held-out MMIP take: real vs generated by the model that never saw it
    net_f = tb.Net(44).to(tb.DEV)
    net_f.load_state_dict(torch.load(tb.MODELS / f"{REF}_aligned.pt", map_location=tb.DEV))
    pred = generate(net_f.eval(), norm_stats(D, REF), ref["audio"])
    X, tips = joints(pred, ref)
    Xr, tipr = joints(ref["motion"], ref)
    rows.append(dict(name=f"heldout_{REF}", kind="mmip_heldout_generated", **metrics(tips, ref["notes"], len(pred))))
    wav = mp.find_pair(next(MMIP_AUDIO.glob(f"*{REF}")))[0]
    hand = ref["notes"][~np.isin(ref["notes"][:, 1].astype(int), tb.FEET)][:, 0]
    render(f"heldout_{REF}", [("real drummer", Xr, tipr, "#888888", 0.55),
                              ("generated (never saw this take)", X, tips, "#2a78d6", 1.0)],
           wav, 60.0, 30.0, f"Held-out MMIP take {REF}: real vs generated", hand)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    cols = ["hit_P", "hit_R", "hit_F", "bas", "notes_per_s", "hits_per_s", "hand_speed", "jerk"]
    print(df[df.kind == "mmip_real"][cols].median().round(3).rename("MMIP real (median)").to_string())
    print(df[df.kind != "mmip_real"].set_index("name")[cols].round(3).to_string())


if __name__ == "__main__":
    main()
