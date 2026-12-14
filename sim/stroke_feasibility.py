"""Stroke feasibility map: the shortest descent (apex -> impact) the robot executes correctly, as a function of the
target impact speed, the preparation height and the drum.

One arm (right; the other hangs down), 4 strokes on one piece, 0.5 s apart. Each stroke's apex is placed t_down before
the hit at height H (a synthetic "human" lift fed to the expressive profile with TAU_MIN lowered to 0.02 s, so the
requested timing is kept; the profile still raises H to the physical floor v tau / 2.5 -- the effective apex is
recorded). A cell passes when the plan is feasible (tip error < 3 mm, joint speed <= VMAX, ID torque <= limit) and the
simulation (default adaptive gains) plays every stroke, no extra note, timing within +-15 ms and velocity within
+-15 MIDI.  T_min(piece, vel, H) = the smallest t_down with every longer t_down passing.

  .venv/bin/python sim/stroke_feasibility.py -> sim/out/kit/stroke_feasibility/{grid.csv, tmin.csv, summary.txt}
"""
import itertools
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

OUT = ROOT / "sim/out/kit/stroke_feasibility"
PIECES = ("snare", "hihat")
VELS = (20, 50, 80, 110, 127)
HS = (0.01, 0.03, 0.06, 0.10)
TDOWN = (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)
GAP, LEAD, N = 0.5, 1.0, 4


def synthetic_lift(tt, ts, H, t_down):
    h = np.zeros(len(tt))
    for k in range(1, len(ts)):
        a, ap, b = ts[k - 1] + 0.02, ts[k] - t_down, ts[k]
        up = (tt > a) & (tt <= ap)
        h[up] = H * kr._mj((tt[up] - a) / max(ap - a, 1e-3))
        dn = (tt > ap) & (tt <= b)
        h[dn] = H * (1 - kr._mj((tt[dn] - ap) / max(b - ap, 1e-3)))
    return h


def job(args):
    side, piece, vel, H, t_down = args
    kr.RETARGET, kr.TAU_MIN = "expressive", 0.02
    K = tm.kit()
    ts = LEAD + np.arange(N) * GAP
    hits = pd.DataFrame(dict(t=ts, piece=piece, vel=float(vel)))
    tt = np.arange(0, ts[-1] + 0.5, 1 / kr.HZ)
    p = kr.plan_hand(K, side, hits, tt, synthetic_lift(tt, ts, H, t_down), iters=60)
    q = p["q"]
    w = (tt > LEAD - 0.3) & (tt < ts[-1] + 0.1)
    tq = kr.plan_torque(K, side, q[w])
    sp = np.abs(np.diff(q[w], axis=0)) * kr.HZ
    err = np.linalg.norm(p["tip"][p["hit_idx"]] - p["P_tip"][p["hit_idx"]], axis=1).max() * 1000
    plan_ok = bool(err < 3 and (sp <= kb.VMAX * 1.02).all() and tq["over_frac"] == 0)
    s = tm.sim_check(side, tt, q, hits)
    vel_err = abs(s["sim_vel_out"] - vel) if np.isfinite(s["sim_vel_out"]) else np.inf
    ok = bool(plan_ok and s["sim_ok"] and vel_err <= 15)
    return dict(side=side, piece=piece, vel=vel, v=float(kr.v_of(vel)), H=H, t_down=t_down,
                H_eff=float(np.median(p["info"]["apex_mm"])) / 1000, plan_ok=plan_ok, tip_err_mm=float(err),
                tau_p99_max=float(max(tq["tau_p99"])), speed_ratio_max=float((sp / kb.VMAX).max()),
                vel_err=float(vel_err), ok=ok, **{k: v for k, v in s.items() if k != "sim_collisions"})


def t_min(g):
    g = g.sort_values("t_down")
    ok = g.ok.values
    for i in range(len(ok)):
        if ok[i:].all():
            return g.t_down.values[i]
    return np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(("right",), PIECES, VELS, HS, TDOWN))
    with Pool(14) as pool:
        df = pd.DataFrame(pool.map(job, jobs, chunksize=2))
    df.to_csv(OUT / "grid.csv", index=False)
    T = df.groupby(["piece", "vel", "H"]).apply(t_min, include_groups=False).rename("T_min").reset_index()
    T.to_csv(OUT / "tmin.csv", index=False)
    txt = ("Stroke feasibility: shortest correct descent T_min (s) per piece x MIDI velocity x preparation height H "
           "(NaN = no tested descent passes; right arm, default adaptive gains)\n")
    for p, g in T.groupby("piece"):
        txt += f"\n[{p}]  rows: velocity (impact speed m/s), columns: H (m)\n" + g.assign(
            v=lambda x: [f"{v} ({kr.v_of(v):.2f})" for v in x.vel]).pivot(index="v", columns="H", values="T_min").to_string() + "\n"
    txt += "\nfailure reasons (share of failing cells)\n" + df[~df.ok].assign(
        reason=lambda x: np.select([~x.plan_ok, x.sim_recall < 1, x.sim_precision < 1, x.vel_err > 15],
                                   ["plan infeasible", "missed hit", "extra note", "velocity error"], "timing")
    ).reason.value_counts(normalize=True).round(2).to_string() + "\n"
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
