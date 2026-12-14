"""Audio-Conditioned Bi-LSTM Regression Baseline: audio -> human motion, with the controls that test whether it USES the music.

Data: data/processed/mmip_v2 (motion [T, 93] = Hips position + 15 local rotations in 6D, audio [T, 44] at 60 Hz)
plus the checked augmentation variants data/processed/mmip_aug/<take>/v*.npz (training only).
Split: leave-one-take-out (the 14 takes are one drummer; never mix frames of a take across train / test).

Conditions (same architecture, data split, optimiser and number of steps; only the INPUT differs):
  aligned   the audio of the take, aligned with its motion (clean or a random augmentation variant)
  shifted   the take's own audio circularly rolled by a random non-integer offset (10 s .. T-10 s, fixed per
            take, a fresh one for the test take): same audio distribution, no alignment, no padding
  noaudio   zeros: the model can only learn a motion prior (deterministic regression -> mean motion)
  nobeat    aligned audio with the beat channel (dim 1) zeroed: does the unreliable beat help or hurt?
After training, the aligned model is also evaluated on the test take with ROLLED audio (test-time shift).

Model: Linear(D, 128) -> ReLU -> 2-layer Bi-LSTM(256) -> Linear(512, 93); 4 s windows (240 frames).
Loss: MSE of the normalised motion + w_vel * MSE of its frame differences + w_fk * |FK hand tips - true| (m).

Metrics on the held-out take (full take, overlapping windows):
  rot_deg       mean geodesic error of the 8 arm-bone local rotations (deg)
  hand_mm       mean error of the two FK hand-tip positions (mm)
  vel_corr      correlation of predicted vs true hand-tip velocity (both hands, xyz pooled)
  bas           Beat Alignment Score (AIST++ / EDGE): for each HAND-played MIDI onset (kick / hi-hat pedal
                excluded), exp(-d^2 / 2*3^2), d = frames to the nearest kinematic hit (height minimum of either
                hand ending a downstroke faster than 0.15 m/s); bas_true = same for the real motion. Notes are
                dense, so chance is high (real motion rolled in time: 0.32-0.48): compare with the controls.
  speed_ratio   mean hand speed predicted / true (<< 1 = collapse to a still / average pose)
  hit_P/R/F     kinematic hits matched one-to-one to hand notes within +-50 ms: P = share of hits on a note
                (1 - P = extra hits), R = share of notes with a hit (1 - R = missed); *_true = same for the real
                motion (the hand-level detector misses notes played by the wrist/fingers, so R_true < 1)
  hit_offset_ms median (kinematic hit - note onset) over matched pairs
  extra_hits_per_s, missed_notes_per_s
  jerk_ratio    mean |jerk| of the hand tips predicted / true (smoothness; > 1 = jittery)

  python motion/train_bilstm.py --folds all --conds aligned shifted noaudio nobeat --steps 2500
Out: analysis/report/bilstm/results.csv (one row per fold x condition), summary.txt, models in motion/out/bilstm/.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import music_preprocessing as mp  # noqa: E402
from skeleton import BODY, PARENT  # noqa: E402

DATA = ROOT / "data/processed" / __import__("os").environ.get("MMIP_DATA", "mmip_v2")   # mmip_v3: drift-corrected
AUG = ROOT / "data/processed/mmip_aug"
OUT = ROOT / "analysis/report/bilstm"
MODELS = ROOT / "motion/out/bilstm"
FPS, WIN = 60, 240
ARM_BONES = [BODY.index(n) for n in BODY if any(s in n for s in ("Shoulder", "Arm", "ForeArm", "Hand"))]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FEET = (35, 36, 44)                  # bass drum, hi-hat pedal: played with the feet, excluded from the BAS


def load():
    D = {}
    for p in sorted(DATA.glob("*.npz")):
        z = np.load(p)
        # valid (mmip_v3.1+): False only on the padded end frames of a sync-shifted take. They are cut here, so
        # training windows, metrics and the simulation never see them; notes after the cut are ignored downstream.
        n = int(np.asarray(z["valid"]).sum()) if "valid" in z else len(z["motion"])
        if "valid" in z and not np.asarray(z["valid"])[:n].all():
            raise ValueError(f"{p.stem}: invalid frames inside the take")
        aug = [np.load(q)["audio"][:n] for q in sorted((AUG / p.stem).glob("v*.npz"))]
        D[p.stem] = dict(motion=z["motion"][:n].astype(np.float32), audio=z["audio"][:n].astype(np.float32), aug=aug,
                         notes=z["notes"], offsets=z["offsets"].astype(np.float32), root0=z["root0"].astype(np.float32),
                         hand_len=float(z["hand_len"]), tip=z["hand_tip"][:n].astype(np.float32))
    return D


# ------------------------------------------------------------------ torch FK
def sixd_to_mat(x):
    a, b = x[..., :3], x[..., 3:]
    c0 = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = b - (c0 * b).sum(-1, keepdim=True) * c0
    c1 = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.stack([c0, c1, torch.cross(c0, c1, dim=-1)], dim=-1)


def fk_tips(motion, offsets, hand_len):
    """motion [B, T, 93] (denormalised, Hips position relative to the take's root0), offsets [B, 15, 3],
    hand_len [B] -> hand tips relative to root0 [B, T, 2, 3] (right, left). Each sample uses its own take's
    skeleton (two calibrations in MMIP)."""
    B, T, _ = motion.shape
    Rl = sixd_to_mat(motion[..., 3:].reshape(B, T, len(BODY), 6))
    Rw, X = [None] * len(BODY), [None] * len(BODY)
    Rw[0], X[0] = Rl[:, :, 0], motion[..., :3]
    for j in range(1, len(BODY)):
        p = PARENT[j]
        Rw[j] = Rw[p] @ Rl[:, :, j]
        X[j] = X[p] + (Rw[p] @ offsets[:, None, j, :, None])[..., 0]
    tips = [X[BODY.index(h)] + Rw[BODY.index(h)][..., :, 1] * hand_len[:, None, None]
            for h in ("RightHand", "LeftHand")]
    return torch.stack(tips, 2)


class Net(nn.Module):
    def __init__(self, d_in, d_out=93, h=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU())
        self.lstm = nn.LSTM(128, h, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * h, d_out)

    def forward(self, x):
        return self.out(self.lstm(self.inp(x))[0])


# ------------------------------------------------------------------ inputs per condition
def roll_offset(T, rng):
    return int(rng.uniform(10 * FPS, T - 10 * FPS)) + int(rng.integers(1, FPS))   # never a whole second


def make_input(a, cond, shift):
    a = a.copy()
    if cond == "noaudio":
        return np.zeros_like(a)
    if cond == "nobeat":
        a[:, 1] = 0.0
    if cond == "shifted" or shift:
        a = np.roll(a, shift, axis=0)
    return a


def train_fold(D, test, cond, a, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train = [k for k in D if k != test]
    shifts = {k: roll_offset(len(D[k]["motion"]), rng) for k in D} if cond == "shifted" else {k: 0 for k in D}
    A_all = np.concatenate([D[k]["audio"] for k in train])
    M_all = np.concatenate([D[k]["motion"] for k in train])
    a_mu, a_sd = A_all.mean(0), A_all.std(0) + 1e-6
    m_mu, m_sd = M_all.mean(0), M_all.std(0) + 1e-6
    if cond == "noaudio":
        a_mu, a_sd = np.zeros_like(a_mu), np.ones_like(a_sd)
    t_msd = torch.tensor(m_sd, device=DEV)
    t_mmu = torch.tensor(m_mu, device=DEV)
    net = Net(A_all.shape[1]).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    lens = np.array([len(D[k]["motion"]) for k in train], float)
    for step in range(a.steps):
        xb, yb, tb, ob, hb = [], [], [], [], []
        for _ in range(a.batch):
            k = train[rng.choice(len(train), p=lens / lens.sum())]
            d = D[k]
            src = d["audio"] if (not d["aug"] or rng.random() < 0.5) else d["aug"][rng.integers(len(d["aug"]))]
            x = (make_input(src, cond, shifts[k]) - a_mu) / a_sd
            i = rng.integers(0, len(d["motion"]) - WIN)
            xb.append(x[i:i + WIN])
            yb.append((d["motion"][i:i + WIN] - m_mu) / m_sd)
            tb.append(d["tip"][i:i + WIN] - d["root0"])          # each take's own root, skeleton, hand
            ob.append(d["offsets"])
            hb.append(d["hand_len"])
        x = torch.tensor(np.stack(xb), device=DEV)
        y = torch.tensor(np.stack(yb), device=DEV)
        tip = torch.tensor(np.stack(tb), device=DEV)
        off = torch.tensor(np.stack(ob), device=DEV)
        hl = torch.tensor(np.array(hb, np.float32), device=DEV)
        p = net(x)
        loss = ((p - y) ** 2).mean() + a.w_vel * (((p[:, 1:] - p[:, :-1]) - (y[:, 1:] - y[:, :-1])) ** 2).mean() * 100
        if a.w_fk > 0:
            loss = loss + a.w_fk * (fk_tips(p * t_msd + t_mmu, off, hl) - tip).norm(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    norm = dict(a_mu=a_mu, a_sd=a_sd, m_mu=m_mu, m_sd=m_sd)
    return net, norm, rng


@torch.no_grad()
def predict(net, x):
    """Full take with overlapping windows (hop WIN/2, triangular cross-fade)."""
    T = len(x)
    out = np.zeros((T, 93))
    wsum = np.zeros((T, 1))
    w = np.bartlett(WIN + 2)[1:-1][:, None]
    starts = list(range(0, max(T - WIN, 0) + 1, WIN // 2))
    if starts[-1] != T - WIN:
        starts.append(T - WIN)
    xb = torch.tensor(np.stack([x[s:s + WIN] for s in starts]), device=DEV)
    pb = net(xb).cpu().numpy()
    for s, p in zip(starts, pb):
        out[s:s + WIN] += p * w
        wsum[s:s + WIN] += w
    return out / wsum


def geodesic_deg(R1, R2):
    c = (np.einsum("...ij,...ij->...", R1, R2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def evaluate(D, test, motion_pred):
    import skeleton as sk
    d = D[test]
    T = len(d["motion"])
    Rp = sk.sixd_to_mat(motion_pred[:, 3:].reshape(T, len(BODY), 6))
    Rt = sk.sixd_to_mat(d["motion"][:, 3:].reshape(T, len(BODY), 6).astype(float))
    _, _, tp = sk.fk(motion_pred[:, :3] + d["root0"], Rp, d["offsets"], d["hand_len"])
    tt = d["tip"].astype(float)
    vp, vt = np.gradient(tp, axis=0) * FPS, np.gradient(tt, axis=0) * FPS
    hand_notes = d["notes"][~np.isin(d["notes"][:, 1].astype(int), FEET)]
    onsets = mp.merge_onsets(hand_notes[:, 0])
    idx = np.round(onsets * FPS).astype(int)
    idx = idx[(idx >= 4) & (idx < T)]

    def bas(tips, v):
        """Beat Alignment Score (AIST++ / EDGE style): mean over hand onsets of exp(-d^2 / 2 sigma^2), d = frames
        to the nearest kinematic hit of either hand (height minimum ending a real downstroke), sigma = 3 frames."""
        kb = []
        for h in range(2):
            vz = v[:, h, 2]
            cross = np.flatnonzero((vz[:-1] < 0) & (vz[1:] >= 0)) + 1
            kb += [i for i in cross if i >= 6 and vz[i - 6:i].min() < -0.15]
        kb = np.sort(np.array(kb))
        if len(kb) == 0:
            return 0.0, kb
        d = np.abs(idx[:, None] - kb[None, :]).min(1)
        return float(np.mean(np.exp(-d ** 2 / (2 * 3.0 ** 2)))), kb
    bp, kbp = bas(tp, vp)
    bt, kbt = bas(tt, vt)
    nbp, nbt = len(kbp), len(kbt)
    # hit matching: kinematic hits (either hand) vs hand notes, one-to-one within +-50 ms
    hP, hR, hF, hoff = mp.onset_scores(kbp / FPS, onsets, tol=0.05) if nbp else (0.0, 0.0, 0.0, np.nan)
    tP, tR, tF, toff = mp.onset_scores(kbt / FPS, onsets, tol=0.05) if nbt else (0.0, 0.0, 0.0, np.nan)
    jerk = lambda v: np.linalg.norm(np.diff(v, 2, axis=0), axis=-1).mean() * FPS ** 2
    return dict(rot_deg=float(geodesic_deg(Rp[:, ARM_BONES], Rt[:, ARM_BONES]).mean()),
                hand_mm=float(np.linalg.norm(tp - tt, axis=-1).mean() * 1000),
                vel_corr=float(np.corrcoef(vp.ravel(), vt.ravel())[0, 1]) if vp.std() > 1e-6 else 0.0,
                bas=bp, bas_true=bt, kin_hits_per_s=nbp / (T / FPS), kin_hits_per_s_true=nbt / (T / FPS),
                speed_ratio=float(np.linalg.norm(vp, axis=-1).mean() / np.linalg.norm(vt, axis=-1).mean()),
                hit_P=hP, hit_R=hR, hit_F=hF, hit_offset_ms=hoff,
                hit_P_true=tP, hit_R_true=tR, hit_F_true=tF, hit_offset_ms_true=toff,
                extra_hits_per_s=nbp * (1 - hP) / (T / FPS), missed_notes_per_s=len(onsets) * (1 - hR) / (T / FPS),
                jerk_ratio=float(jerk(vp) / jerk(vt)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["all"])
    ap.add_argument("--conds", nargs="*", default=["meanpose", "aligned", "shifted", "noaudio", "nobeat"])
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--w-vel", type=float, default=1.0)
    ap.add_argument("--w-fk", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import pandas as pd
    D = load()
    folds = list(D) if a.folds == ["all"] else a.folds
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    res_p = OUT / f"results{a.tag}.csv"
    rows = pd.read_csv(res_p).to_dict("records") if res_p.exists() else []
    done = {(r["fold"], r["cond"]) for r in rows}
    for test in folds:
        for cond in a.conds:
            if (test, cond) in done:
                continue
            if cond == "meanpose":            # reference: the training-set mean pose, no model
                M = np.concatenate([D[k]["motion"] for k in D if k != test]).mean(0)
                rows.append(dict(fold=test, cond=cond, **evaluate(D, test, np.tile(M, (len(D[test]["motion"]), 1)).astype(float)),
                                 train_s=0))
                continue
            tic = time.time()
            net, nm, rng = train_fold(D, test, cond, a, a.seed)
            net.eval()
            d = D[test]
            sh = roll_offset(len(d["motion"]), rng) if cond == "shifted" else 0
            x = (make_input(d["audio"], cond, sh) - nm["a_mu"]) / nm["a_sd"]
            pred = predict(net, x.astype(np.float32)) * nm["m_sd"] + nm["m_mu"]
            r = dict(fold=test, cond=cond, **evaluate(D, test, pred), train_s=round(time.time() - tic))
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            if cond == "aligned":                  # same trained model, test audio rolled
                for k in range(3):
                    sh = roll_offset(len(d["motion"]), rng)
                    x = (make_input(d["audio"], "aligned", sh) - nm["a_mu"]) / nm["a_sd"]
                    pred = predict(net, x.astype(np.float32)) * nm["m_sd"] + nm["m_mu"]
                    rr = dict(fold=test, cond=f"aligned_testshift{k}", **evaluate(D, test, pred), train_s=0)
                    rows.append(rr)
                torch.save(net.state_dict(), MODELS / f"{test}_aligned{a.tag}.pt")
            pd.DataFrame(rows).to_csv(res_p, index=False)
    df = pd.DataFrame(rows)
    df["cond_g"] = df.cond.str.replace(r"_testshift\d", "_testshift", regex=True)
    cols = [c for c in ["rot_deg", "hand_mm", "vel_corr", "bas", "bas_true", "hit_P", "hit_R", "hit_F", "hit_F_true",
                        "hit_offset_ms", "extra_hits_per_s", "missed_notes_per_s", "kin_hits_per_s",
                        "kin_hits_per_s_true", "speed_ratio", "jerk_ratio"] if c in df]
    g = df.groupby("cond_g")[cols]
    txt = ("MEAN over folds\n" + g.mean().round(3).T.to_string() + "\n\nMEDIAN over folds\n"
           + g.median().round(3).T.to_string() + "\n\nSTD over folds\n" + g.std().round(3).T.to_string()
           + f"\n\nfolds: {sorted(df.fold.unique())}\n\n")
    # paired comparison aligned vs each control, per fold (test-shift rows averaged per fold first)
    keys = [m for m in ("vel_corr", "hand_mm", "rot_deg", "bas", "hit_F", "hit_P", "hit_R") if m in df]
    piv = df.pivot_table(index="fold", columns="cond_g", values=keys, aggfunc="mean")
    lower_better = {"hand_mm", "rot_deg"}
    for m_ in keys:
        for c in ("aligned_testshift", "shifted", "noaudio", "nobeat", "meanpose"):
            if (m_, "aligned") in piv and (m_, c) in piv:
                dlt = (piv[(m_, "aligned")] - piv[(m_, c)]).dropna()
                better = (dlt < 0).sum() if m_ in lower_better else (dlt > 0).sum()
                txt += (f"{m_:9s} aligned - {c:18s}: mean {dlt.mean():+.4f}  median {dlt.median():+.4f}  "
                        f"[min {dlt.min():+.4f}, max {dlt.max():+.4f}]  aligned better in {better}/{len(dlt)} folds\n")
    # per-take table (pose errors are dominated by a few takes -> report them separately)
    per = df[df.cond_g.isin(["meanpose", "aligned", "aligned_testshift"])].pivot_table(
        index="fold", columns="cond_g", values=[m for m in ("hand_mm", "bas", "hit_F", "vel_corr") if m in df])
    txt += "\nPER TAKE\n" + per.round(3).to_string() + "\n"
    print(txt)
    (OUT / f"summary{a.tag}.txt").write_text(txt)


if __name__ == "__main__":
    main()
