"""Liveliness metrics: per-hand, per-stroke features of the stick-tip / hand-tip height, the SAME definitions for the
human (MMIP mocap), the motion model (Bi-LSTM human motion) and the robot (MuJoCo stick tip).

Height h(t) of one hand = tip z minus the anchor (the tip z at that hand's own hits, interpolated between them), so
every hit is at h = 0 and h measures the stroke, not the drum's height. A stroke = the interval between two
consecutive hits of the hand (gap <= 1 s); per stroke:
  lift      max h in the stroke (m)                     apex_phase   time of the max / gap (0 = previous hit)
  vel       MIDI velocity of the stroke's target note   gap          interval (s)
  shape     h resampled to 32 points / lift (normalised profile)
  jerk      dimensionless jerk of h over the stroke (log10; lower = smoother)
Metrics (each separately; none is "higher is better" by itself -- compare with the human)
  vel_lift_rho     Spearman correlation of lift with velocity (dynamics -> motion)
  gap_lift_rho     Spearman correlation of lift with gap (more time -> bigger stroke)
  lift_contrast    lift p90 / p10 (big vs small strokes)
  apex_phase_med   median apex phase (anticipation: the lift peaks early and the stick waits, or late)
  accent_antic     median apex phase before accents (vel >= song p75) minus before the others
  shape_corr       correlation of the mean normalised profile with the HUMAN's (per gap bin, averaged)
  jerk_med         median log dimensionless jerk
  diversity        median coefficient of variation of lift within (velocity tercile x gap bin x piece) groups
                   (a human never repeats a stroke exactly; a rule-based robot does)
  W_lift, W_phase  1-D Wasserstein distance of the lift (normalised by the median lift) / apex-phase distribution
                   to the human's
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

GAP_BINS = [0.0, 0.2, 0.35, 0.6, 1.0]


def strokes(t, z, hits_t, hits_vel, hits_piece=None):
    """t, z: one hand's tip height trace; hits of this hand (sorted). -> DataFrame, one row per stroke."""
    t, z = np.asarray(t, float), np.asarray(z, float)
    ht = np.asarray(hits_t, float)
    if len(ht) < 3:
        return pd.DataFrame()
    zh = np.interp(ht, t, z)
    h = z - np.interp(t, ht, zh)
    dt = np.median(np.diff(t))
    rows = []
    for k in range(1, len(ht)):
        a, b = ht[k - 1], ht[k]
        gap = b - a
        if gap > 1.0 or gap < 0.05:
            continue
        sel = (t >= a) & (t <= b)
        if sel.sum() < 5:
            continue
        hs, ts = h[sel], t[sel]
        i = int(np.argmax(hs))
        lift = float(hs[i])
        if lift <= 1e-4:
            continue
        x = np.linspace(a, b, 32)
        shape = np.interp(x, ts, hs) / lift
        d3 = np.diff(hs, 3) / dt ** 3 if len(hs) > 4 else np.zeros(1)
        jerk = float(np.log10(max(np.sum(d3 ** 2) * dt * gap ** 5 / lift ** 2, 1e-12)))
        rows.append(dict(t=b, gap=gap, vel=float(hits_vel[k]), piece=None if hits_piece is None else hits_piece[k],
                         lift=lift, apex_phase=(ts[i] - a) / gap, jerk=jerk, shape=shape))
    return pd.DataFrame(rows)


def metrics(S, ref=None):
    """S: strokes of one performer (both hands pooled); ref: the human's strokes (for shape / Wasserstein)."""
    if len(S) < 10:
        return {}
    out = dict(n=len(S),
               vel_lift_rho=float(spearmanr(S.vel, S.lift)[0]) if S.vel.std() > 0 else np.nan,
               gap_lift_rho=float(spearmanr(S.gap, S.lift)[0]),
               lift_med_mm=float(S.lift.median() * 1000),
               lift_p10_mm=float(np.percentile(S.lift, 10) * 1000),
               lift_contrast=float(np.percentile(S.lift, 90) / max(np.percentile(S.lift, 10), 1e-4)),
               apex_phase_med=float(S.apex_phase.median()),
               jerk_med=float(S.jerk.median()))
    acc = S.vel >= np.percentile(S.vel, 75)
    out["accent_antic"] = float(S.apex_phase[acc].median() - S.apex_phase[~acc].median()) if acc.any() and (~acc).any() else np.nan
    S = S.assign(vbin=pd.qcut(S.vel.rank(method="first"), 3, labels=False),
                 gbin=pd.cut(S.gap, GAP_BINS, labels=False))
    keys = ["vbin", "gbin"] + (["piece"] if S.piece.notna().all() else [])
    cv = S.groupby(keys).lift.agg(lambda x: x.std() / x.mean() if len(x) >= 4 else np.nan).dropna()
    out["diversity"] = float(cv.median()) if len(cv) else np.nan
    if ref is not None and len(ref) >= 10:
        cs, es = [], []
        R = ref.assign(gbin=pd.cut(ref.gap, GAP_BINS, labels=False))
        for g, sub in S.groupby("gbin"):
            rs = R[R.gbin == g]
            if len(sub) >= 5 and len(rs) >= 5:
                a, b = np.mean(np.stack(sub["shape"].values), 0), np.mean(np.stack(rs["shape"].values), 0)
                cs.append(np.corrcoef(a, b)[0, 1])
                es.append(np.sqrt(np.mean((a - b) ** 2)))          # both normalised by their own lift: 0 = same shape
        out["shape_corr"] = float(np.mean(cs)) if cs else np.nan
        out["shape_nrmse"] = float(np.mean(es)) if es else np.nan
        out["W_lift"] = float(wasserstein_distance(S.lift / S.lift.median(), ref.lift / ref.lift.median()))
        out["W_phase"] = float(wasserstein_distance(S.apex_phase, ref.apex_phase))
    return out


def hand_strokes(tips, fps, ev, hands, t0=0.0, t1=np.inf):
    """Human / model motion: tips [T, 2, 3] (right, left) at fps; ev = sticking.events; hands per event {class: hand}.
    Single-class events only (a 2-class event's hand split is uncertain). -> strokes of both hands, pooled."""
    t = np.arange(len(tips)) / fps
    out = []
    for h in (0, 1):
        sel = [(e[0], e[2], e[1][0]) for e, a in zip(ev, hands)
               if len(e[1]) == 1 and a.get(e[1][0]) == h and t0 <= e[0] < t1]
        if len(sel) < 3:
            continue
        ht, hv, hp = map(np.array, zip(*sel))
        out.append(strokes(t, tips[:, h, 2], ht, hv, hp))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
