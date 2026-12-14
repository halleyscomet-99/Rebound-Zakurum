"""MIDI-conditioned Bi-LSTM: any drum MIDI (+ which hand plays each note) -> human drummer motion.

The audio Bi-LSTM (motion/train_bilstm.py) needs the recording; the robot pipeline gets a MIDI file. Same
architecture, data (mmip_v3.1), leave-one-take-out split, optimiser and steps; only the input and one loss term
change. Conditions
  midi          MIDI only: per drum class (KIT, 9) the raw onset + velocity (18) and a velocity-weighted onset
                smoothed over +-2 frames (9)                                                   -> 27 dims
  midi_hand     + per hand (right, left) x hand class (8) the smoothed velocity-weighted onsets of the notes that
                hand plays (16): the sticking becomes an INPUT, so the model no longer has to guess the hand
                (the audio model's motion "half moves both hands" when it is unsure)            -> 43 dims
                training: the hand labels derived from the real motion (analysis/sticking.label)
  midi_hand_tv  midi_hand + a loss on the FK hand-tip velocity (m/s, weight --w-tv): the plain losses reward the
                mean of the possible strokes, which is a smaller stroke (speed_ratio 0.87, big lifts flattened)
Test inputs for the hand conditions: the motion-derived labels of the test take ("oracle"), the rule and the
robot planner (analysis/sticking.py), i.e. what the robot pipeline will feed it.
Metrics (on the held-out take): train_bilstm.evaluate (hand_mm, vel_corr, speed_ratio, hit_F, ...) plus
  commit       share of the input's hand notes on which THAT hand reverses (down then up, score >= 0.6 m/s) and is
               the faster of the two (the hand commits to the stroke)
  lift_ratio   median over the oracle-hand notes of predicted / true preparatory lift (tip z peak in the 400 ms
               before the note minus z at the note), and the same for the top quartile of true lifts (big strokes)
  (pose errors against the human are only meaningful with the human's own hands, i.e. the oracle input)

  MMIP_DATA=mmip_v3.1 .venv/bin/python motion/train_bilstm_midi.py --conds midi midi_hand midi_hand_tv
Out: analysis/report/bilstm_midi/{results.csv, summary.txt}, models motion/out/bilstm_midi/<take>_<cond>.{pt,json}
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis")]
import music_preprocessing as mp  # noqa: E402
import sticking as st  # noqa: E402
import train_bilstm as tb  # noqa: E402

OUT = ROOT / "analysis/report/bilstm_midi"
MODELS = ROOT / "motion/out/bilstm_midi"
FPS, WIN, DEV = tb.FPS, tb.WIN, tb.DEV
HAND_CLASSES = [c for c in mp.KIT if c != "kick"]          # 8 hand-played classes
KER = np.exp(-0.5 * (np.arange(-2, 3) / 1.0) ** 2)


def _smooth(x):
    return np.apply_along_axis(lambda c: np.convolve(c, KER, mode="same"), 0, x)


def midi_input(notes, T):
    raw, _ = mp.midi_features(notes, FPS, T)                # [T, 18] onset, velocity per class
    return np.c_[raw, _smooth(raw[:, 0::2] * raw[:, 1::2])].astype(np.float32)


def hand_input(ev, hands, T):
    """ev: sticking.events; hands: per event {class: hand} -> [T, 16] per hand x class smoothed vel-weighted onset."""
    H = np.zeros((T, 2 * len(HAND_CLASSES)), np.float32)
    for (t, cs, v), a in zip(ev, hands):
        i = int(round(t * FPS))
        if not 0 <= i < T:
            continue
        for c, h in a.items():
            if c in HAND_CLASSES:
                k = h * len(HAND_CLASSES) + HAND_CLASSES.index(c)
                H[i, k] = max(H[i, k], v / 127.0)
    return _smooth(H).astype(np.float32)


def make_x(d, cond, hands=None):
    T = len(d["motion"])
    x = midi_input(d["notes"], T)
    if cond.startswith("midi_hand"):
        x = np.c_[x, hand_input(d["ev"], hands, T)]
    return x


def train_fold(D, test, cond, a, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train = [k for k in D if k != test]
    X = {k: make_x(D[k], cond, D[k]["hands"]) for k in train}
    A_all = np.concatenate([X[k] for k in train])
    M_all = np.concatenate([D[k]["motion"] for k in train])
    a_mu, a_sd = A_all.mean(0), A_all.std(0) + 1e-6
    m_mu, m_sd = M_all.mean(0), M_all.std(0) + 1e-6
    t_msd, t_mmu = torch.tensor(m_sd, device=DEV), torch.tensor(m_mu, device=DEV)
    net = tb.Net(A_all.shape[1]).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    lens = np.array([len(D[k]["motion"]) for k in train], float)
    w_tv = a.w_tv if cond.endswith("_tv") else 0.0
    for step in range(a.steps):
        xb, yb, tbt, ob, hb = [], [], [], [], []
        for _ in range(a.batch):
            k = train[rng.choice(len(train), p=lens / lens.sum())]
            d = D[k]
            i = rng.integers(0, len(d["motion"]) - WIN)
            xb.append(((X[k][i:i + WIN] - a_mu) / a_sd).astype(np.float32))
            yb.append((d["motion"][i:i + WIN] - m_mu) / m_sd)
            tbt.append(d["tip"][i:i + WIN] - d["root0"])
            ob.append(d["offsets"])
            hb.append(d["hand_len"])
        x = torch.tensor(np.stack(xb), device=DEV)
        y = torch.tensor(np.stack(yb), device=DEV)
        tip = torch.tensor(np.stack(tbt), device=DEV)
        off = torch.tensor(np.stack(ob), device=DEV)
        hl = torch.tensor(np.array(hb, np.float32), device=DEV)
        p = net(x)
        loss = ((p - y) ** 2).mean() + a.w_vel * (((p[:, 1:] - p[:, :-1]) - (y[:, 1:] - y[:, :-1])) ** 2).mean() * 100
        tp = tb.fk_tips(p * t_msd + t_mmu, off, hl)
        loss = loss + a.w_fk * (tp - tip).norm(dim=-1).mean()
        if w_tv > 0:      # tip velocity (m/s): penalises the flattened (averaged) strokes directly
            loss = loss + w_tv * ((tp[:, 1:] - tp[:, :-1]) - (tip[:, 1:] - tip[:, :-1])).norm(dim=-1).mean() * FPS
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    return net, dict(a_mu=a_mu, a_sd=a_sd, m_mu=m_mu, m_sd=m_sd)


def reversal(tips, t):
    """Per hand reversal score at note time t (best frame within +-3): down speed before + up speed after (m/s)."""
    vz = np.gradient(tips[:, :, 2], axis=0) * FPS
    i = int(round(t * FPS))
    if not 7 <= i < len(tips) - 7:
        return None
    sc = [-vz[j - 4:j].mean(0) + vz[j:j + 4].mean(0) for j in range(i - 3, i + 4)]
    return sc[int(np.argmax([s.max() for s in sc]))]


def commit(tips, ev, hands):
    ok = n = 0
    for (t, cs, _), a in zip(ev, hands):
        if len(a) != 1:
            continue
        s = reversal(tips, t)
        if s is None:
            continue
        h = next(iter(a.values()))
        n += 1
        ok += bool(s[h] >= 0.6 and s[h] > s[1 - h])
    return ok / max(n, 1)


def hand_agree(tips, ev, hands):
    """Threshold-free: share of single-class notes on which the input's hand reverses harder than the other."""
    ok = n = 0
    for (t, cs, _), a in zip(ev, hands):
        if len(a) != 1:
            continue
        s = reversal(tips, t)
        if s is None:
            continue
        n += 1
        ok += bool(s[next(iter(a.values()))] > s[1 - next(iter(a.values()))])
    return ok / max(n, 1)


def lifts(tips, ev, lab):
    out = []
    for (t, cs, _), lb in zip(ev, lab):
        if len(cs) != 1 or not lb["conf"]:
            continue
        i = int(round(t * FPS))
        if i < 24 or i >= len(tips):
            continue
        h = lb["hands"][cs[0]]
        out.append(tips[i - 24:i + 1, h, 2].max() - tips[i, h, 2])
    return np.array(out)


def extra_metrics(d, pred, hands):
    tp = st.tips_of(d, pred)
    tt = st.tips_of(d, d["motion"].astype(float))
    r = dict(commit=commit(tp, d["ev"], hands), commit_true=commit(tt, d["ev"], hands),
             hand_agree=hand_agree(tp, d["ev"], hands), hand_agree_true=hand_agree(tt, d["ev"], hands))
    lp, lt = lifts(tp, d["ev"], d["lab"]), lifts(tt, d["ev"], d["lab"])
    if len(lt):
        big = lt >= np.quantile(lt, 0.75)
        r.update(lift_ratio=float(np.median(lp) / np.median(lt)),
                 lift_ratio_big=float(np.median(lp[big]) / np.median(lt[big])),
                 lift_true_mm=float(np.median(lt) * 1000))
    return r


def load():
    D = tb.load()
    for k, d in D.items():
        d["ev"] = st.events(d["notes"])
        d["lab"] = st.label(st.tips_of(d, d["motion"].astype(float)), d["ev"])
        d["hands"] = [lb["hands"] for lb in d["lab"]]
    return D


def test_inputs(D, test, cond):
    if not cond.startswith("midi_hand"):
        return {"": None}
    d = D[test]
    train = [(D[j]["ev"], D[j]["lab"]) for j in D if j != test]
    pri = st.prior(train)
    return {"oracle": d["hands"], "rule": st.rule(d["ev"]),
            "planner": st.plan(d["ev"], lambda i, c, h: -np.log(pri[c][h]))}


def reevaluate(D, a):
    import pandas as pd
    rows = []
    for test, d in D.items():
        pred = np.load(tb.MODELS / f"{test}_aligned_v31_pred.npy").astype(float)
        rows.append(dict(fold=test, cond="audio", inp="", **tb.evaluate(D, test, pred), **extra_metrics(d, pred, d["hands"])))
        for cond in a.conds:
            pt = MODELS / f"{test}_{cond}{a.tag}.pt"
            if not pt.exists():
                continue
            nm = {k: np.array(v, np.float32) for k, v in json.load(open(MODELS / f"{test}_{cond}{a.tag}.json")).items()}
            net = tb.Net(len(nm["a_mu"])).to(DEV)
            net.load_state_dict(torch.load(pt, map_location=DEV))
            net.eval()
            for inp, hands in test_inputs(D, test, cond).items():
                x = (make_x(d, cond, hands) - nm["a_mu"]) / nm["a_sd"]
                pred = tb.predict(net, x.astype(np.float32)) * nm["m_sd"] + nm["m_mu"]
                rows.append(dict(fold=test, cond=cond, inp=inp, **tb.evaluate(D, test, pred),
                                 **extra_metrics(d, pred, hands if hands is not None else d["hands"])))
        print(test, flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"results{a.tag}.csv", index=False)
    summarize(pd.DataFrame(rows), a)


def summarize(df, a):
    import pandas as pd  # noqa: F401
    df["inp"] = df["inp"].fillna("")
    df["normal"] = ~df["fold"].isin(["20_01_10", "20_19_42", "20_22_43"])      # root-drift takes
    cols = [c for c in ["hand_mm", "rot_deg", "vel_corr", "speed_ratio", "jerk_ratio", "hit_F", "hit_F_true", "commit",
            "commit_true", "hand_agree", "hand_agree_true", "lift_ratio", "lift_ratio_big"] if c in df]
    txt = ""
    for name, sub in (("11 normal takes", df[df.normal]), ("all 14 takes", df)):
        g = sub.groupby(["cond", "inp"])[cols]
        txt += f"MEAN over {name}\n{g.mean().round(3).to_string()}\n\nSTD over {name}\n{g.std().round(3).to_string()}\n\n"
    piv = df[df.inp.isin(["", "oracle"])].pivot_table(index="fold", columns="cond", values=["vel_corr", "lift_ratio"])
    txt += "PER TAKE (oracle hands)\n" + piv.round(3).to_string() + "\n"
    print(txt)
    (OUT / f"summary{a.tag}.txt").write_text(txt)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["all"])
    ap.add_argument("--conds", nargs="*", default=["midi", "midi_hand", "midi_hand_tv"])
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--w-vel", type=float, default=1.0)
    ap.add_argument("--w-fk", type=float, default=1.0)
    ap.add_argument("--w-tv", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-only", action="store_true", help="recompute every row from the saved models")
    a = ap.parse_args()
    D = load()
    if a.eval_only:
        return reevaluate(D, a)
    folds = list(D) if a.folds == ["all"] else a.folds
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    res_p = OUT / f"results{a.tag}.csv"
    rows = pd.read_csv(res_p).to_dict("records") if res_p.exists() else []
    done = {(r["fold"], r["cond"]) for r in rows}
    for test in folds:
        d = D[test]
        if (test, "audio") not in done:          # the audio model's held-out predictions, same metrics
            pred = np.load(tb.MODELS / f"{test}_aligned_v31_pred.npy").astype(float)
            rows.append(dict(fold=test, cond="audio", inp="", **tb.evaluate(D, test, pred),
                             **extra_metrics(d, pred, d["hands"])))
        for cond in a.conds:
            if (test, cond) in done:
                continue
            tic = time.time()
            net, nm = train_fold(D, test, cond, a, a.seed)
            net.eval()
            torch.save(net.state_dict(), MODELS / f"{test}_{cond}{a.tag}.pt")
            json.dump({k: v.tolist() for k, v in nm.items()}, open(MODELS / f"{test}_{cond}{a.tag}.json", "w"))
            for inp, hands in test_inputs(D, test, cond).items():
                x = (make_x(d, cond, hands) - nm["a_mu"]) / nm["a_sd"]
                pred = tb.predict(net, x.astype(np.float32)) * nm["m_sd"] + nm["m_mu"]
                if inp in ("", "oracle"):
                    np.save(MODELS / f"{test}_{cond}{a.tag}_pred.npy", pred.astype(np.float32))
                r = dict(fold=test, cond=cond, inp=inp, **tb.evaluate(D, test, pred),
                         **extra_metrics(d, pred, hands if hands is not None else d["hands"]),
                         train_s=round(time.time() - tic))
                rows.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                       if k in ("fold", "cond", "inp", "hand_mm", "vel_corr", "speed_ratio", "hit_F", "commit",
                                "lift_ratio", "lift_ratio_big")}, flush=True)
            pd.DataFrame(rows).to_csv(res_p, index=False)
    df = pd.DataFrame(rows)
    df["inp"] = df["inp"].fillna("")
    df["normal"] = ~df["fold"].isin(["20_01_10", "20_19_42", "20_22_43"])      # root-drift takes
    cols = [c for c in ["hand_mm", "rot_deg", "vel_corr", "speed_ratio", "jerk_ratio", "hit_F", "hit_F_true", "commit",
            "commit_true", "hand_agree", "hand_agree_true", "lift_ratio", "lift_ratio_big"] if c in df]
    txt = ""
    for name, sub in (("11 normal takes", df[df.normal]), ("all 14 takes", df)):
        g = sub.groupby(["cond", "inp"])[cols]
        txt += f"MEAN over {name}\n{g.mean().round(3).to_string()}\n\nSTD over {name}\n{g.std().round(3).to_string()}\n\n"
    piv = df[df.inp.isin(["", "oracle"])].pivot_table(index="fold", columns="cond", values=["vel_corr", "speed_ratio"])
    txt += "PER TAKE (oracle hands)\n" + piv.round(3).to_string() + "\n"
    print(txt)
    (OUT / f"summary{a.tag}.txt").write_text(txt)


if __name__ == "__main__":
    main()
