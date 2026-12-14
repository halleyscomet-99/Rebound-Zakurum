"""Transition bench for collision-aware planning: the two drum changes that produce most unintended contacts
(ride -> tom2, crash -> hihat; song runs 2026-11-30), one arm, the other hanging down.

Sequence: 6 hits alternating source / target at interval T, MIDI velocity vel; a synthetic human lift (apex at 50 %
of the gap, tip height H_HUMAN = G_Z x 30 mm hand lift) feeds the pd planner, so the free phase is planned the same way
as in the songs. Variant = environment flags of kit_retarget (objective_ablation.VARIANTS + C1 = N4 + departure
waypoints). Per run: F1 of the target notes, unintended contacts (robot notes not within 20 ms of a target on that
piece), double strikes on the same piece 20-150 ms after a target, the min whole-stick distance (MuJoCo
mj_geomDistance, stick capsule vs the piece's collision geometry) to the SOURCE piece over its departure
(t_k + 30 ms ... t_k+1 - 30 ms) and to every non-target piece, and the velocity error.

  .venv/bin/python sim/transition_bench.py <variant> -> sim/out/kit/transition_bench/<variant>.csv
  .venv/bin/python sim/transition_bench.py summary
"""
import itertools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sim/out/kit/transition_bench"
CASES = [("ride", "tom2"), ("crash", "hihat")]
SIDES_ = ("right", "left")
TS = (0.25, 0.4)
VELS = (70, 115)
N, LEAD, H_HUMAN = 6, 0.8, 0.06
EXTRA = {"C1": dict(KIT_EXIT_H="0.03")}


def job(args):
    import numpy as np
    import pandas as pd
    import mujoco
    import kit_bimanual as kb
    import kit_retarget as kr
    import transition_matrix as tm
    side, (pi, pj), T, vel = args
    K = tm.kit()
    ts = LEAD + np.arange(N) * T
    hits = pd.DataFrame(dict(t=ts, piece=[pi if k % 2 == 0 else pj for k in range(N)], vel=float(vel)))
    tt = np.arange(0, ts[-1] + 0.6, 1 / kr.HZ)
    h = np.zeros(len(tt))
    for k in range(1, N):
        sel = (tt > ts[k - 1]) & (tt <= ts[k])
        h[sel] = H_HUMAN * np.sin(np.pi * (tt[sel] - ts[k - 1]) / T) ** 2
    p = kr.plan_hand(K, side, hits, tt, h, iters=60)
    other = [s for s in kb.SIDES if s != side][0]
    ev, coll, use, _ = kr.simulate(K, tt, {side: p["q"], other: np.zeros((len(tt), 7))})
    tr = use["trace"]
    notes = kr.robot_notes(ev)
    notes = notes[notes.side == side]
    sc, _, _ = kr.scores(hits, notes)
    unint = dbl = 0
    for o in notes.itertuples():
        same = hits[hits.piece == o.piece]
        dd = o.t - same.t.values
        if len(same) and np.abs(dd).min() <= kr.TOL:
            continue
        if ((dd > kr.TOL) & (dd < 0.15)).any():
            dbl += 1
        else:
            unint += 1
    # whole-stick distance over the executed motion
    m, d = K.m, mujoco.MjData(K.m)
    gid = {pc: g for g, pc in K.piece_of_geom.items()}
    sg = K.stick[side]
    c = 7 if side == "right" else 14
    gc = m.jnt_qposadr[m.joint(f"grip_{side}").id]
    t = tr[:, 0]
    dmin_src, dmin_other = np.inf, np.inf
    ft = np.zeros(6)
    for i in range(0, len(t), 2):
        k = np.searchsorted(ts, t[i]) - 1
        if k < 0 or k >= N - 1:
            continue
        d.qpos[:] = 0
        d.qpos[K.qi[side]] = tr[i, c:c + 7]
        d.qpos[gc] = tr[i, 21 if side == "right" else 22]
        mujoco.mj_kinematics(m, d)
        src, dst = hits.piece[k], hits.piece[k + 1]
        if ts[k] + 0.03 < t[i] < ts[k + 1] - 0.03:
            dmin_src = min(dmin_src, mujoco.mj_geomDistance(m, d, sg, gid[src], 0.2, ft))
        for pc, g in gid.items():
            if pc not in (src, dst):
                dmin_other = min(dmin_other, mujoco.mj_geomDistance(m, d, sg, g, 0.2, ft))
    m_ = notes.merge(hits, on="piece", suffixes=("", "_r"))
    m_ = m_[np.abs(m_.t - m_.t_r) <= kr.TOL]
    vel_err = float(np.median(kr.vel_of(m_.v_imp) - vel)) if len(m_) else np.nan
    return dict(side=side, src=pi, dst=pj, T=T, vel=vel, F1=sc["F1"], recall=sc["recall"], unintended=unint,
                double=dbl, dmin_src_mm=dmin_src * 1000, dmin_other_mm=dmin_other * 1000, vel_err=vel_err,
                n_exit=kr.LAST_PROFILE.get("n_exit", 0))


def main(var):
    sys.path[:0] = [str(ROOT / "analysis")]
    import objective_ablation as oa
    os.environ.update(oa.BASE)
    os.environ.update({**oa.VARIANTS.get(var, {}), **(oa.VARIANTS["N4"] if var in EXTRA else {}), **EXTRA.get(var, {})})
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "motion")]
    import kit_retarget as kr
    kr.RETARGET = "pd"
    import pandas as pd
    from multiprocessing import Pool
    jobs = list(itertools.product(SIDES_, CASES, TS, VELS))
    with Pool(8) as pool:
        df = pd.DataFrame(pool.map(job, jobs))
    OUT.mkdir(parents=True, exist_ok=True)
    df.assign(var=var).to_csv(OUT / f"{var}.csv", index=False)
    print(df.round(2).to_string())


def summary():
    import pandas as pd
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))])
    g = df.groupby(["var", "src"])[["F1", "unintended", "double", "dmin_src_mm", "dmin_other_mm", "vel_err"]]
    txt = ("Transition bench (2 sides x T 0.25 / 0.4 s x vel 70 / 115; 6 alternating hits): means; dmin = min "
           "whole-stick distance to the source piece during the departure / to non-target pieces (mm, < 0 = "
           "penetration)\n\n" + g.mean().round(2).to_string() + "\n")
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else main(sys.argv[1])
