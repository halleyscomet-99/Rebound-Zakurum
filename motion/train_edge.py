"""Audio-conditioned motion diffusion (EDGE architecture, adapted to MMIP drumming): audio -> human motion.

Port of the generator of EDGE (Tseng et al., CVPR 2023, github.com/Stanford-TML/EDGE, MIT) as used by the Disney
drumming work: a FiLM transformer decoder that denoises the motion window, cross-attending to the encoded audio.
Same data, split, conditions and metrics as the Bi-LSTM baseline (train_bilstm.py is imported), so the two are
directly comparable.

What is kept from EDGE
  - model: motion -> Linear(512) + positional encoding; diffusion time -> sinusoidal -> MLP, used as FiLM on every
    decoder layer and as 2 extra cross-attention tokens; audio -> Linear(512) + PE -> 2-layer transformer encoder;
    8 FiLM decoder layers (self-attention, cross-attention to audio + time tokens, feed-forward), 8 heads, ff 1024
  - diffusion: 1000 steps, cosine schedule, the network predicts x0; classifier-free guidance (audio dropped for
    25 % of the training samples, guidance weight 2 at test); DDIM sampling (50 steps)
  - long sequences: all overlapping windows denoised in parallel; after every step the first half of each window is
    overwritten with the second half of the previous one (EDGE long_ddim_sample), so the take is one consistent motion
  - losses: x0 reconstruction + velocity + forward-kinematics
What is different
  - input: our 44-D mono audio features at 60 Hz (not 4800-D Jukebox at 30 Hz); output: 93-D (Hips position +
    15 local rotations in 6D), 4 s windows (240 frames) as the Bi-LSTM
  - FK loss on the two hand tips (MMIP drumming) instead of EDGE's foot-contact loss; no foot loss
  - AdamW (EDGE uses Adan), EMA 0.999 (fewer steps than EDGE)

Conditions: aligned (+ the same model with test audio rolled), shifted, noaudio  (see train_bilstm.py).

  python motion/train_edge.py --folds 18_55_20 --conds aligned --steps 300 --small          # local smoke test
  python motion/train_edge.py --folds all --conds aligned shifted noaudio --steps 40000     # lamb
  --pin-root: Hips position not generated (seated drummer; free root drifted 40-150 mm in the pilot)
  --amp: bf16 autocast; --ckpt-at 20000 40000: extra EMA checkpoints (evaluate with sample_edge.py)
Out: analysis/report/edge/results*.csv, summary*.txt; models in motion/out/edge/.
"""
import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import train_bilstm as tb  # noqa: E402  (load, fk_tips, make_input, roll_offset, evaluate)

OUT = ROOT / "analysis/report/edge"
MODELS = ROOT / "motion/out/edge"
FPS, WIN = tb.FPS, tb.WIN
DEV = tb.DEV


# ------------------------------------------------------------------ model (EDGE DanceDecoder)
def sinusoid(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class TimeEmb(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, t):
        half = self.d // 2
        f = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000.0) / (half - 1)))
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


def film(x, ss):
    scale, shift = ss.chunk(2, -1)
    return x * (scale[:, None] + 1) + shift[:, None]


class FiLMDecoderLayer(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.f1, self.f2, self.f3 = (nn.Sequential(nn.Mish(), nn.Linear(d, 2 * d)) for _ in range(3))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mem, t):
        h = self.n1(x)
        x = x + self.drop(film(self.sa(h, h, h, need_weights=False)[0], self.f1(t)))
        h = self.n2(x)
        x = x + self.drop(film(self.ca(h, mem, mem, need_weights=False)[0], self.f2(t)))
        h = self.n3(x)
        return x + self.drop(film(self.ff(h), self.f3(t)))


class EDGE(nn.Module):
    def __init__(self, d_motion=93, d_audio=44, d=512, layers=8, heads=8, ff=1024, drop=0.1, n=WIN):
        super().__init__()
        self.register_buffer("pe", sinusoid(n, d), persistent=False)
        self.m_in = nn.Linear(d_motion, d)
        self.c_in = nn.Linear(d_audio, d)
        self.c_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True,
                                                                      activation="gelu"), 2)
        self.null_tokens = nn.Parameter(torch.randn(1, n, d) * 0.02)       # audio dropped (classifier-free)
        self.null_pool = nn.Parameter(torch.randn(1, d) * 0.02)
        self.pool = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.t_mlp = nn.Sequential(TimeEmb(d), nn.Linear(d, 4 * d), nn.Mish())
        self.t_cond = nn.Linear(4 * d, d)
        self.t_tokens = nn.Linear(4 * d, 2 * d)
        self.dec = nn.ModuleList(FiLMDecoderLayer(d, heads, ff, drop) for _ in range(layers))
        self.out = nn.Linear(d, d_motion)
        self.d = d

    def forward(self, x, cond, t, keep):
        """x [B, T, 93] noisy motion, cond [B, T, 44] audio, t [B] step, keep [B] bool (False = audio dropped)."""
        B, T, _ = x.shape
        c = self.c_enc(self.c_in(cond) + self.pe[:T])
        k = keep[:, None, None]
        c = torch.where(k, c, self.null_tokens[:, :T].expand(B, -1, -1))
        pooled = torch.where(keep[:, None], self.pool(c.mean(1)), self.null_pool.expand(B, -1))
        th = self.t_mlp(t)
        tc = self.t_cond(th) + pooled
        mem = torch.cat([c, self.t_tokens(th).view(B, 2, self.d)], 1)
        h = self.m_in(x) + self.pe[:T]
        for layer in self.dec:
            h = layer(h, mem, tc)
        return self.out(h)


# ------------------------------------------------------------------ diffusion
class Diffusion:
    def __init__(self, n_steps=1000):
        s = 0.008
        x = torch.linspace(0, n_steps, n_steps + 1, dtype=torch.float64)
        ac = torch.cos(((x / n_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(0, 0.999)
        self.n = n_steps
        self.ac = torch.cumprod(1 - betas, 0).float().to(DEV)

    def q_sample(self, x0, t, noise):
        a = self.ac[t][:, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.no_grad()
    def sample_long(self, model, cond, T, steps=50, guidance=2.0, eta=1.0, chunk=64, gen=None):
        """cond [N, WIN, 44]: overlapping windows (hop WIN/2) of one take; returns stitched [T, 93] (normalised)."""
        N, half = len(cond), WIN // 2
        x = torch.randn(N, WIN, model.out.out_features, device=DEV, generator=gen)
        ts = torch.linspace(self.n - 1, 0, steps + 1).long().tolist()

        def x0_pred(xt, t):
            outs = []
            for i in range(0, N, chunk):
                xc, cc = xt[i:i + chunk], cond[i:i + chunk]
                b = len(xc)
                tt = torch.full((2 * b,), t, device=DEV, dtype=torch.long)
                keep = torch.cat([torch.ones(b, dtype=torch.bool), torch.zeros(b, dtype=torch.bool)]).to(DEV)
                p = model(torch.cat([xc, xc]), torch.cat([cc, cc]), tt, keep)
                pc, pu = p[:b], p[b:]
                outs.append(pu + guidance * (pc - pu))
            return torch.cat(outs)

        for t, t_prev in zip(ts[:-1], ts[1:]):
            a = self.ac[t]
            x0 = x0_pred(x, t)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            a_p = self.ac[t_prev]
            sig = eta * ((1 - a_p) / (1 - a) * (1 - a / a_p)).clamp_min(0).sqrt()
            c = (1 - a_p - sig ** 2).clamp_min(0).sqrt()
            x = a_p.sqrt() * x0 + c * eps + sig * torch.randn(x.shape, device=DEV, generator=gen)
            x[1:, :half] = x[:-1, half:]                               # EDGE long-form consistency
        x0 = x0_pred(x, 0)
        x0[1:, :half] = x0[:-1, half:]
        seq = torch.cat([x0[0]] + [x0[i, half:] for i in range(1, N)])
        return seq[:T].cpu().numpy()


def windows(x):
    """[T, D] -> [N, WIN, D], hop WIN/2, padded at the end by repeating the last frame."""
    T, half = len(x), WIN // 2
    N = max(1, math.ceil((T - WIN) / half) + 1)
    L = WIN + (N - 1) * half
    xp = np.concatenate([x, np.repeat(x[-1:], L - T, 0)]) if L > T else x
    return np.stack([xp[i * half:i * half + WIN] for i in range(N)])


# ------------------------------------------------------------------ training
def train_fold(D, test, cond, a, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train = [k for k in D if k != test]
    shifts = {k: tb.roll_offset(len(D[k]["motion"]), rng) for k in D} if cond == "shifted" else {k: 0 for k in D}
    A_all = np.concatenate([D[k]["audio"] for k in train])
    M_all = np.concatenate([D[k]["motion"] for k in train])
    a_mu, a_sd = A_all.mean(0), A_all.std(0) + 1e-6
    m_mu, m_sd = M_all.mean(0), M_all.std(0) + 1e-6
    if cond == "noaudio":
        a_mu, a_sd = np.zeros_like(a_mu), np.ones_like(a_sd)
    t_msd, t_mmu = torch.tensor(m_sd, device=DEV), torch.tensor(m_mu, device=DEV)
    root0n = torch.tensor(-m_mu[:3] / m_sd[:3], device=DEV)          # normalised value of Hips at the take centre
    cfg = dict(d=a.dim, layers=a.layers, heads=8, ff=2 * a.dim, drop=0.1)
    net = EDGE(d_audio=A_all.shape[1], **cfg).to(DEV)
    ema = copy.deepcopy(net).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    diff = Diffusion()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))   # warm-up, then constant
    lens = np.array([len(D[k]["motion"]) for k in train], float)
    tic, log = time.time(), []
    for step in range(a.steps):
        xb, yb, tipb, ob, hb = [], [], [], [], []
        for _ in range(a.batch):
            k = train[rng.choice(len(train), p=lens / lens.sum())]
            d = D[k]
            src = d["audio"] if (not d["aug"] or rng.random() < 0.5) else d["aug"][rng.integers(len(d["aug"]))]
            x = (tb.make_input(src, cond, shifts[k]) - a_mu) / a_sd
            i = rng.integers(0, len(d["motion"]) - WIN)
            xb.append(x[i:i + WIN])
            yb.append((d["motion"][i:i + WIN] - m_mu) / m_sd)
            tipb.append(d["tip"][i:i + WIN] - d["root0"])
            ob.append(d["offsets"])
            hb.append(d["hand_len"])
        c = torch.tensor(np.stack(xb), device=DEV)
        x0 = torch.tensor(np.stack(yb), device=DEV)
        tip = torch.tensor(np.stack(tipb), device=DEV)
        off = torch.tensor(np.stack(ob), device=DEV)
        hl = torch.tensor(np.array(hb, np.float32), device=DEV)
        if a.pin_root:                       # seated drummer: Hips position fixed at the seat, not generated
            x0[..., :3] = root0n
        B = len(x0)
        t = torch.randint(0, diff.n, (B,), device=DEV)
        keep = torch.rand(B, device=DEV) >= a.cond_drop
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and DEV == "cuda"):
            p = net(diff.q_sample(x0, t, torch.randn_like(x0)), c, t, keep)
        p = p.float()
        l_simple = F.mse_loss(p, x0)
        l_vel = F.mse_loss(p[:, 1:] - p[:, :-1], x0[:, 1:] - x0[:, :-1]) * 100
        l_fk = (tb.fk_tips(p * t_msd + t_mmu, off, hl) - tip).norm(dim=-1).mean()
        loss = l_simple + a.w_vel * l_vel + a.w_fk * l_fk
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            dec = min(a.ema, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(dec).add_(pn.detach(), alpha=1 - dec)
        if step + 1 in a.ckpt_at and step + 1 != a.steps:
            nm_ = dict(a_mu=a_mu, a_sd=a_sd, m_mu=m_mu, m_sd=m_sd, cfg=cfg, pin_root=a.pin_root)
            torch.save(dict(state=ema.state_dict(), norm=nm_, args=vars(a), step=step + 1),
                       MODELS / f"{test}_{cond}{a.tag}_s{step + 1}.pt")
        if step % 500 == 0 or step == a.steps - 1:
            log.append((step, float(l_simple), float(l_vel), float(l_fk) * 1000))
            print(f"  [{test} {cond}] step {step:6d}  simple {l_simple:.4f}  vel {l_vel:.4f}  "
                  f"fk {l_fk * 1000:6.1f} mm  {time.time() - tic:6.0f} s", flush=True)
    norm = dict(a_mu=a_mu, a_sd=a_sd, m_mu=m_mu, m_sd=m_sd, cfg=cfg, pin_root=a.pin_root)
    return ema, diff, norm, rng


def generate(ema, diff, nm, audio_in, a, seed):
    x = ((audio_in - nm["a_mu"]) / nm["a_sd"]).astype(np.float32)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    c = torch.tensor(windows(x), device=DEV)
    out = diff.sample_long(ema, c, len(x), steps=a.sample_steps, guidance=a.guidance, gen=gen)
    out = out * nm["m_sd"] + nm["m_mu"]
    if nm.get("pin_root"):
        out[:, :3] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["all"])
    ap.add_argument("--conds", nargs="*", default=["aligned", "shifted", "noaudio"])
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--small", action="store_true", help="d=128, 2 layers: local smoke test")
    ap.add_argument("--cond-drop", type=float, default=0.25)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--w-vel", type=float, default=1.0)
    ap.add_argument("--w-fk", type=float, default=1.0)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--n-testshift", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pin-root", action="store_true", help="Hips position fixed at the seat (not generated)")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the network")
    ap.add_argument("--ckpt-at", nargs="*", type=int, default=[], help="also save the EMA model at these steps")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.small:
        a.dim, a.layers = 128, 2
    import pandas as pd
    D = tb.load()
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
            tic = time.time()
            ema, diff, nm, rng = train_fold(D, test, cond, a, a.seed)
            train_s = round(time.time() - tic)
            d = D[test]
            sh = tb.roll_offset(len(d["motion"]), rng) if cond == "shifted" else 0
            tic = time.time()
            pred = generate(ema, diff, nm, tb.make_input(d["audio"], cond, sh), a, a.seed)
            r = dict(fold=test, cond=cond, **tb.evaluate(D, test, pred), train_s=train_s,
                     sample_s=round(time.time() - tic))
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            np.save(MODELS / f"{test}_{cond}{a.tag}_pred.npy", pred.astype(np.float32))
            if cond == "aligned":
                for k in range(a.n_testshift):
                    sh = tb.roll_offset(len(d["motion"]), rng)
                    pred = generate(ema, diff, nm, tb.make_input(d["audio"], "aligned", sh), a, a.seed)
                    rows.append(dict(fold=test, cond=f"aligned_testshift{k}", **tb.evaluate(D, test, pred),
                                     train_s=0, sample_s=0))
                torch.save(dict(state=ema.state_dict(), norm=nm, args=vars(a)), MODELS / f"{test}_aligned{a.tag}.pt")
            pd.DataFrame(rows).to_csv(res_p, index=False)
    df = pd.DataFrame(rows)
    df["cond_g"] = df.cond.str.replace(r"_testshift\d", "_testshift", regex=True)
    cols = [c for c in ["rot_deg", "hand_mm", "vel_corr", "bas", "bas_true", "hit_P", "hit_R", "hit_F", "hit_F_true",
                        "hit_offset_ms", "extra_hits_per_s", "missed_notes_per_s", "kin_hits_per_s",
                        "kin_hits_per_s_true", "speed_ratio", "jerk_ratio"] if c in df]
    g = df.groupby("cond_g")[cols]
    txt = ("MEAN over folds\n" + g.mean().round(3).T.to_string() + "\n\nMEDIAN over folds\n"
           + g.median().round(3).T.to_string() + f"\n\nfolds: {sorted(df.fold.unique())}\n\n")
    keys = [m for m in ("vel_corr", "hand_mm", "rot_deg", "bas", "hit_F") if m in df]
    piv = df.pivot_table(index="fold", columns="cond_g", values=keys, aggfunc="mean")
    for m_ in keys:
        for c in ("aligned_testshift", "shifted", "noaudio"):
            if (m_, "aligned") in piv and (m_, c) in piv:
                dlt = (piv[(m_, "aligned")] - piv[(m_, c)]).dropna()
                better = (dlt < 0).sum() if m_ in ("hand_mm", "rot_deg") else (dlt > 0).sum()
                txt += (f"{m_:9s} aligned - {c:18s}: mean {dlt.mean():+.4f}  median {dlt.median():+.4f}  "
                        f"aligned better in {better}/{len(dlt)} folds\n")
    print(txt)
    (OUT / f"summary{a.tag}.txt").write_text(txt)


if __name__ == "__main__":
    main()
