"""Calibrate the full-kit stroke: planned impact speed / time -> what MuJoCo produces (lag and speed gain).

The arm runs at the real (low) MIT gains, so a fast stroke lands late and softer than planned; the stick pivot adds
its own lag. Measured on steady strokes (single-stroke sequences, hits 2-4) on every (arm, piece) at intervals 0.25 /
0.5 s and MIDI velocities 20 ... 127, the other arm hanging down. Fits, per piece kind (pad / cymbal):
    v_out = a + b v_plan          lag (s) = c + d v_plan
kit_retarget then plans each hit lag earlier with v_plan = (v_target - a) / b (feed-forward compensation).

  .venv/bin/python sim/kit_calibrate.py   -> sim/out/kit/calib.{json,csv}
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "motion")]
import kit_bimanual as kb  # noqa: E402
import kit_retarget as kr  # noqa: E402
import transition_matrix as tm  # noqa: E402

KIND = {p: ("cymbal" if p in ("hihat", "crash", "ride") else "pad") for p in kb.PIECES}


def job(args):
    side, p, T, vel = args
    kr.CAL = None                                   # measure the raw (uncompensated) plant
    r, (tt, q, h) = tm.plan_check(side, p, p, T, vel)
    other = [s for s in kb.SIDES if s != side][0]
    ev, coll, use, _ = kr.simulate(tm.kit(), tt, {side: q, other: np.zeros((len(tt), 7))})
    out = kr.robot_notes(ev)
    out = out[(out.side == side) & (out.piece == p)]
    sc, per, pairs = kr.scores(h, out)
    rows = []
    for pr in pairs.itertuples():
        if pr.t_ref < h.t.values[1] - 1e-6:
            continue
        o = out.iloc[int(np.argmin(np.abs(out.t.values - pr.t_out)))]
        rows.append(dict(side=side, piece=p, kind=KIND[p], T=T, vel=vel, v_plan=float(kr.v_of(vel)), v_out=o.v_imp,
                         lag=pr.t_out - pr.t_ref, peak_N=o.peak_N))
    return rows


def main():
    jobs = list(itertools.product(kb.SIDES, kb.PIECES, [0.25, 0.5], [20, 50, 80, 110, 127]))
    with Pool(12) as pool:
        rows = sum(pool.map(job, jobs), [])
    df = pd.DataFrame(rows)
    df.to_csv(tm.OUT / "calib.csv", index=False)
    cal = {}
    for k, g in df.groupby("kind"):
        b, a = np.polyfit(g.v_plan, g.v_out, 1)
        d, c = np.polyfit(g.v_plan, g.lag, 1)
        res_v = g.v_out - (a + b * g.v_plan)
        res_l = g.lag - (c + d * g.v_plan)
        cal[k] = dict(a=float(a), b=float(b), c=float(c), d=float(d), v_resid_sd=float(res_v.std()),
                      lag_resid_sd_ms=float(res_l.std() * 1000), n=len(g))
    json.dump(cal, open(tm.OUT / "calib.json", "w"), indent=1)
    print(json.dumps(cal, indent=1))
    print(df.groupby(["kind", "vel"])[["v_plan", "v_out", "lag", "peak_N"]].mean().round(3))


if __name__ == "__main__":
    main()
