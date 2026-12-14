"""Per-method, per-piece impact calibration (CALIBRATION set: synthetic single-piece sequences, no song material).

Every method gets the same budget: 7 pieces x 2 arms x intervals 0.25 / 0.4 / 0.7 s x 2 velocity orders of the
levels 15 25 40 60 80 100 115 127 (ghosts, mid, accents; the order puts accents after ghosts and vice versa, so the
strokes start from varied states; the first hit of each sequence starts from rest). The method plans the sequence
with the RAW plant (kr.CAL = None: v_plan = v_of(vel), t_plan = t), MuJoCo plays it (other arm hanging down), and
each matched note gives (v_plan, v_out, lag).

pd methods need a human stroke height: a synthetic one, tip apex = (0.021 + 0.00122 vel) x min(1, gap / 0.4) m with a
sin^2 shape over the gap (fit of the Bi-LSTM-free REAL human tip apex vs the next velocity on the development windows,
gaps > 0.25 s; analysis 2026-12-01). Method A (pure rule) plans without a human height, as in the songs.

Fit per piece (pooled arms / intervals / orders, first hits excluded): v_out(v_plan) = isotonic median per level,
inverted by linear interpolation (linear extrapolation beyond the measured range); lag = c + d v_plan (least squares).
-> sim/out/kit/calib/<method>.json, <method>.csv. kit_retarget reads it with KIT_CAL=<path>.

  MMIP_DATA=mmip_v3.1 .venv/bin/python sim/calibrate_method.py <A|O1|O4|T2c>
  .venv/bin/python sim/calibrate_method.py fit <method>        (refit from the csv)
"""
import itertools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sim/out/kit/calib"
PIECES = ("snare", "tom1", "tom2", "tom3", "hihat", "crash", "ride")
TS = (0.25, 0.4, 0.7)
LEVELS = (15, 25, 40, 60, 80, 100, 115, 127)
ORDERS = ((40, 127, 15, 80, 115, 25, 100, 60), (100, 25, 60, 127, 40, 115, 15, 80))
LEAD = 0.8


def human(tt, hits):
    import numpy as np
    h = np.zeros(len(tt))
    ts, vs = hits.t.values, hits.vel.values
    for k in range(1, len(ts)):
        sel = (tt > ts[k - 1]) & (tt <= ts[k])
        g = ts[k] - ts[k - 1]
        h[sel] = (0.021 + 0.00122 * vs[k]) * min(1.0, g / 0.4) * np.sin(np.pi * (tt[sel] - ts[k - 1]) / g) ** 2
    sel = tt <= ts[0]                                       # lead-in: rise from rest into the first stroke
    h[sel] = (0.021 + 0.00122 * vs[0]) * np.sin(np.pi * np.clip((tt[sel] - (ts[0] - 0.4)) / 0.4, 0, 1)) ** 2
    return h


def job(args):
    import numpy as np
    import pandas as pd
    import kit_bimanual as kb
    import kit_retarget as kr
    method, side, piece, T, o = args
    kr.CAL = None
    kr.RETARGET = "pd"
    K = kb.Kit(kb.chosen())
    vel = ORDERS[o]
    hits = pd.DataFrame(dict(t=LEAD + np.arange(len(vel)) * T, piece=piece, vel=np.array(vel, float)))
    tt = np.arange(0, hits.t.values[-1] + 0.6, 1 / kr.HZ)
    try:
        p = kr.plan_hand(K, side, hits, tt, None if method == "A" else human(tt, hits), iters=60)
    except Exception as e:                                  # unreachable piece for this arm
        return [dict(method=method, side=side, piece=piece, T=T, order=o, error=str(e)[:80])]
    other = [s for s in kb.SIDES if s != side][0]
    ev, coll, use, _ = kr.simulate(K, tt, {side: p["q"], other: np.zeros((len(tt), 7))})
    out = kr.robot_notes(ev)
    out = out[out.side == side]
    sc, _, pairs = kr.scores(hits[["t", "piece", "vel"]], out)
    rows = []
    for k, r in hits.iterrows():
        pr = pairs[np.abs(pairs.t_ref - r.t) < 1e-6]
        o_ = out.iloc[int(np.argmin(np.abs(out.t.values - pr.t_out.values[0])))] if len(pr) else None
        rows.append(dict(method=method, side=side, piece=piece, T=T, order=o, k=k, vel=r.vel,
                         v_plan=float(kr.v_of(r.vel)), matched=o_ is not None,
                         v_out=float(o_.v_imp) if o_ is not None else np.nan,
                         lag=float(pr.t_out.values[0] - r.t) if len(pr) else np.nan,
                         n_extra=int(len(out) - len(pairs)), F1=sc["F1"]))
    return rows


def fit(method):
    import numpy as np
    import pandas as pd
    from sklearn.isotonic import IsotonicRegression
    df = pd.read_csv(OUT / f"{method}.csv")
    ok = df[df.matched.astype(bool) & (df.k > 0)]
    cal = dict(method=method, kind="per_piece_isotonic", pieces={})
    for p, g in ok.groupby("piece"):
        lv = g.groupby("v_plan").v_out.median()
        iso = IsotonicRegression(increasing=True).fit(lv.index.values, lv.values)
        vo = iso.predict(lv.index.values)
        d, c = np.polyfit(g.v_plan, g.lag, 1)
        pred = np.interp(g.v_plan, lv.index.values, vo)
        cal["pieces"][p] = dict(v_plan=lv.index.values.round(4).tolist(), v_out=vo.round(4).tolist(), c=float(c),
                                d=float(d), v_resid_sd=float(np.std(g.v_out - pred)),
                                lag_resid_sd_ms=float(np.std(g.lag - (c + d * g.v_plan)) * 1000), n=int(len(g)),
                                recall=float(df[(df.piece == p) & (df.k > 0)].matched.mean()))
    json.dump(cal, open(OUT / f"{method}.json", "w"), indent=1)
    print(json.dumps({p: {k: v for k, v in c.items() if k not in ("v_plan", "v_out")} for p, c in cal["pieces"].items()},
                     indent=1))
    return cal


def main(method):
    sys.path[:0] = [str(ROOT / "analysis")]
    import objective_ablation as oa
    os.environ.update(oa.BASE)
    if method != "A":
        os.environ.update(oa.VARIANTS.get(method, {}))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
    sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "motion")]
    import pandas as pd
    from multiprocessing import Pool
    jobs = [(method, s, p, T, o) for s, p, T, o in itertools.product(("right", "left"), PIECES, TS, range(len(ORDERS)))]
    with Pool(int(os.environ.get("CAL_PROCS", 8))) as pool:
        rows = sum(pool.map(job, jobs, chunksize=1), [])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{method}.csv", index=False)
    fit(method)


if __name__ == "__main__":
    fit(sys.argv[2]) if sys.argv[1] == "fit" else main(sys.argv[1])
