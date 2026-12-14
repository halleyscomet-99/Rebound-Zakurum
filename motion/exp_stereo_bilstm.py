"""Does stereo (left/right) audio help the Audio-Conditioned Bi-LSTM, compared with mono?

Same model, loss, optimiser, steps, windows and leave-one-take-out split as motion/train_bilstm.py; only the INPUT
differs:
  mono44   the 44-D mono features of data/processed/mmip_v2 (the baseline input)
  lr88     44-D features of the left channel + 44-D of the right channel (music_preprocessing --stereo lr)
Both are trained WITHOUT the audio augmentation: the saved variants are mono only, so using them for one input
and not the other would not be a fair comparison.

Extra test for lr88: the same trained model evaluated with the two channels swapped (lr88_swap). If the model
uses the stereo panning, swapping must hurt, most of all the hand-specific metrics.

Metrics: everything of train_bilstm.evaluate, plus per hand
  hand_mm_R / hand_mm_L     FK hand-tip error (mm)
  vel_corr_R / vel_corr_L   predicted vs true hand-tip velocity correlation
  hand_agree                for each hand-played MIDI onset, which hand moves DOWN fastest in the 100 ms before
                            it, in the prediction vs in the real motion: share of onsets where they agree
                            (did the model choose the right hand?). hand_agree_major = always the hand that wins
                            most often in the real motion of that take (the majority baseline).

  python motion/exp_stereo_bilstm.py --seeds 0 1 2
Out: analysis/report/bilstm_stereo/results.csv, summary.txt.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import music_preprocessing as mp  # noqa: E402
import skeleton as sk  # noqa: E402
import train_bilstm as tb  # noqa: E402

RAW = ROOT / "data/external/mmip"
LR = ROOT / "data/processed/mmip_lr"
OUT = ROOT / "analysis/report/bilstm_stereo"
FPS = tb.FPS


def lr_features(D):
    """88-D left/right features per take, cut to the mocap length (cached)."""
    LR.mkdir(parents=True, exist_ok=True)
    out = {}
    for tk, d in D.items():
        p = LR / f"{tk}.npz"
        if not p.exists():
            wav, _ = mp.find_pair(RAW / f"Drums_03_09_24_{tk}")
            r = mp.process(wav, None, FPS, len(d["motion"]), stereo="lr")
            np.savez_compressed(p, audio=r["audio"].astype(np.float32), names=r["audio_names"])
            print(tk, "lr features done", flush=True)
        out[tk] = np.load(p)["audio"]
        assert out[tk].shape == (len(d["motion"]), 88), out[tk].shape
    return out


def hand_metrics(d, pred):
    """Per-hand errors and which-hand agreement (tips: index 0 = right, 1 = left)."""
    T = len(d["motion"])
    Rp = sk.sixd_to_mat(pred[:, 3:].reshape(T, len(sk.BODY), 6))
    _, _, tp = sk.fk(pred[:, :3] + d["root0"], Rp, d["offsets"], d["hand_len"])
    tt = d["tip"].astype(float)
    vp, vt = np.gradient(tp, axis=0) * FPS, np.gradient(tt, axis=0) * FPS
    r = {}
    for h, s in ((0, "R"), (1, "L")):
        r[f"hand_mm_{s}"] = float(np.linalg.norm(tp[:, h] - tt[:, h], axis=-1).mean() * 1000)
        a, b = vp[:, h].ravel(), vt[:, h].ravel()
        r[f"vel_corr_{s}"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 else 0.0
    notes = d["notes"][~np.isin(d["notes"][:, 1].astype(int), tb.FEET)]
    idx = np.round(mp.merge_onsets(notes[:, 0]) * FPS).astype(int)
    idx = idx[(idx >= 6) & (idx < T)]
    win = lambda v: np.stack([v[i - 6:i + 1, :, 2].min(0) for i in idx])   # most downward z-speed per hand
    true_h, pred_h = win(vt).argmin(1), win(vp).argmin(1)
    r["hand_agree"] = float((true_h == pred_h).mean())
    r["hand_agree_major"] = float(max((true_h == 0).mean(), (true_h == 1).mean()))
    return r


def run(D, test, inputs, cond, a, seed):
    """Train on all takes but `test` with the given inputs; evaluate on `test`."""
    Dc = {k: dict(v, audio=inputs[k], aug=[]) for k, v in D.items()}
    tic = time.time()
    net, nm, _ = tb.train_fold(Dc, test, "aligned", a, seed)
    net.eval()
    rows = []
    variants = [(cond, inputs[test])]
    if cond == "lr88":
        variants.append(("lr88_swap", np.c_[inputs[test][:, 44:], inputs[test][:, :44]]))
    for name, x in variants:
        x = ((x - nm["a_mu"]) / nm["a_sd"]).astype(np.float32)
        pred = tb.predict(net, x) * nm["m_sd"] + nm["m_mu"]
        rows.append(dict(fold=test, cond=name, seed=seed, **tb.evaluate(D, test, pred), **hand_metrics(D[test], pred),
                         train_s=round(time.time() - tic)))
    return rows


def summary(df):
    keys = ["hand_mm", "hand_mm_R", "hand_mm_L", "rot_deg", "vel_corr", "vel_corr_R", "vel_corr_L", "bas", "hit_F",
            "hit_P", "hit_R", "hand_agree", "hand_agree_major", "speed_ratio", "jerk_ratio"]
    # average the seeds per fold first, then summarise over the 14 folds
    per = df.groupby(["cond", "fold"])[keys].mean()
    g = per.groupby("cond")
    txt = (f"seeds: {sorted(df.seed.unique())}   folds: {df.fold.nunique()}\n\nMEDIAN over folds (seeds averaged)\n"
           + g.median().round(3).T.to_string() + "\n\nMEAN over folds\n" + g.mean().round(3).T.to_string() + "\n\n")
    lower = {"hand_mm", "hand_mm_R", "hand_mm_L", "rot_deg"}
    for other in ("mono44", "lr88_swap"):
        if other not in per.index.get_level_values(0) or "lr88" not in per.index.get_level_values(0):
            continue
        txt += f"PAIRED per fold: lr88 - {other}\n"
        for m in [k for k in keys[:-2] if k != "hand_agree_major"]:
            dl = (per.loc["lr88"][m] - per.loc[other][m]).dropna()
            better = (dl < 0).sum() if m in lower else (dl > 0).sum()
            txt += (f"  {m:12s} mean {dl.mean():+8.4f}  median {dl.median():+8.4f}  "
                    f"[{dl.min():+.4f}, {dl.max():+.4f}]  lr88 better in {better}/{len(dl)}\n")
        txt += "\n"
    # seed spread: how much does the SAME input move between seeds?
    if df.seed.nunique() > 1:
        sp = df.groupby(["cond", "fold"])[["hand_mm", "hit_F", "hand_agree"]].std().groupby("cond").median()
        txt += "SEED SPREAD (median over folds of the std across seeds)\n" + sp.round(4).to_string() + "\n"
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["all"])
    ap.add_argument("--conds", nargs="*", default=["mono44", "lr88"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--w-vel", type=float, default=1.0)
    ap.add_argument("--w-fk", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import pandas as pd
    D = tb.load()
    inputs = {"mono44": {k: d["audio"] for k, d in D.items()}, "lr88": lr_features(D)}
    folds = list(D) if a.folds == ["all"] else a.folds
    OUT.mkdir(parents=True, exist_ok=True)
    res = OUT / f"results{a.tag}.csv"
    rows = pd.read_csv(res).to_dict("records") if res.exists() else []
    done = {(r["fold"], r["cond"], r["seed"]) for r in rows}
    for seed in a.seeds:
        for test in folds:
            for cond in a.conds:
                if (test, cond, seed) in done:
                    continue
                new = run(D, test, inputs[cond], cond, a, seed)
                rows += new
                for r in new:
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                           if k in ("fold", "cond", "seed", "hand_mm", "hit_F", "hand_agree", "vel_corr", "train_s")},
                          flush=True)
                pd.DataFrame(rows).to_csv(res, index=False)
    txt = summary(pd.DataFrame(rows))
    print(txt)
    (OUT / f"summary{a.tag}.txt").write_text(txt)


if __name__ == "__main__":
    main()
