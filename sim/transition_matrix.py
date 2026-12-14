"""Robot-specific transition model: per arm, the minimum impact-to-impact time between two kit pieces.

T_min^h(d_i, d_j, v): the shortest interval T at which arm h can keep playing d_i, d_j, d_i, d_j, ... (4 hits,
a sustained alternation; the diagonal d_i = d_j is a single-stroke roll on one piece) at MIDI velocity v, with the
SAME trajectory generator as the song pipeline (motion/kit_retarget: drum-local targets, trajectory optimisation).
So the matrix is symmetric by construction (i -> j -> i); a one-off i -> j can be a little faster.

Two tiers, on a grid of T (not bisection: feasibility need not be monotonic in T, the grid shows it)
  plan-feasible   the optimised joint path puts the tip on every strike point (< 3 mm), stays under the joint speed
                  limits, and its inverse-dynamics torque (no contact) stays under the motor peak torques
  sim-validated   MuJoCo (MIT 250 Hz, real gains, torque limits, stick hinge, contacts): every hit lands on the
                  right piece within +-15 ms, no extra note, no collision of the stick with anything else
T_min = the smallest grid T from which on every larger grid T is plan-feasible, then sim-validated (moved up the
grid until the simulation passes). Velocity levels soft 40 / medium 80 / loud 115.
Simulation-validated, not measured on the robot: the real arm needs a safety margin or its own check.

  .venv/bin/python sim/transition_matrix.py [--workers 12]   -> sim/out/kit/transition_{grid,matrix}.csv, .png
"""
import argparse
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

OUT = ROOT / "sim/out/kit"
GRID = [0.08, 0.10, 0.12, 0.14, 0.17, 0.20, 0.24, 0.28, 0.33, 0.40, 0.50, 0.65, 0.80]
VELS = {"soft": 40, "medium": 80, "loud": 115}
N_HITS = 4
LEAD = 0.5
_KIT = None


def kit():
    global _KIT
    if _KIT is None:
        _KIT = kb.Kit(kb.chosen())
    return _KIT


def sequence(pi, pj, T, vel):
    ts = LEAD + np.arange(N_HITS) * T
    return pd.DataFrame(dict(t=ts, piece=[pi if k % 2 == 0 else pj for k in range(N_HITS)], vel=vel))


def plan_check(side, pi, pj, T, vel, iters=60):
    K = kit()
    hits = sequence(pi, pj, T, vel)
    tt = np.arange(0, LEAD + (N_HITS - 1) * T + 0.5, 1 / kr.HZ)
    p = kr.plan_hand(K, side, hits, tt, None, iters=iters)
    q = p["q"]
    w = (tt > LEAD - 0.3) & (tt < hits.t.values[-1] + 0.1)          # the alternation, not the lead-in / rest
    tq = kr.plan_torque(K, side, q[w])
    sp = np.abs(np.diff(q[w], axis=0)) * kr.HZ
    hit_idx = p["hit_idx"]
    err = np.linalg.norm(p["tip"][hit_idx] - p["P_tip"][hit_idx], axis=1).max() * 1000
    tau_max = float(max(tq["tau_p99"]))
    ok = bool(err < 3 and (sp <= kb.VMAX * 1.02).all() and tq["over_frac"] == 0)
    return dict(plan_ok=ok, tip_err_mm=float(err), tau_p99_max=tau_max, tau_over_frac=tq["over_frac"],
                speed_ratio_max=float((sp / kb.VMAX).max())), (tt, q, hits)


def sim_check(side, tt, q, hits):
    K = kit()
    other = [s for s in kb.SIDES if s != side][0]
    Q = {side: q, other: np.zeros((len(tt), 7))}          # the other arm hangs down, out of the kit
    ev, coll, use, _ = kr.simulate(K, tt, Q)
    out = kr.robot_notes(ev)
    out = out[out.side == side]
    ref = hits.assign(vel=hits.vel)
    sc, per, pairs = kr.scores(ref, out)
    stick_coll = {k: v for k, v in coll.items() if f"stick_{side}" in k}
    ok = bool(sc["recall"] == 1.0 and sc["precision"] == 1.0 and not stick_coll
              and (pairs.t_out - pairs.t_ref).abs().max() <= 0.015)
    return dict(sim_ok=ok, sim_recall=sc["recall"], sim_precision=sc["precision"],
                sim_timing_max_ms=float((pairs.t_out - pairs.t_ref).abs().max() * 1000) if len(pairs) else np.nan,
                sim_vel_out=float(pairs.vel_out.mean()) if len(pairs) else np.nan,
                sim_collisions=";".join(stick_coll))


def _grid_job(args):
    side, pi, pj, T, lev = args
    r, _ = plan_check(side, pi, pj, T, VELS[lev])
    return dict(side=side, pi=pi, pj=pj, T=T, level=lev, **r)


def _sim_job(args):
    side, pi, pj, lev, Ts = args
    tried = []
    for T in Ts:
        r, (tt, q, hits) = plan_check(side, pi, pj, T, VELS[lev])
        s = sim_check(side, tt, q, hits)
        tried.append(dict(T=T, **s))
        if s["sim_ok"]:
            return dict(side=side, pi=pi, pj=pj, level=lev, T_sim=T, **s, n_tried=len(tried))
    return dict(side=side, pi=pi, pj=pj, level=lev, T_sim=np.nan, **tried[-1], n_tried=len(tried))


def t_plan(g):
    """Smallest grid T with every larger grid T plan-feasible."""
    g = g.sort_values("T")
    ok = g.plan_ok.values
    if not ok[-1]:
        return np.nan, False
    k = len(ok) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    monotone = bool(not ok[:k].any())                  # no isolated feasible T below the threshold
    return float(g["T"].values[k]), monotone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--levels", nargs="*", default=list(VELS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pieces = list(kb.PIECES)
    pairs = [(pi, pj) for i, pi in enumerate(pieces) for pj in pieces[i:]]
    gp = OUT / "transition_grid.csv"
    if gp.exists():
        grid = pd.read_csv(gp)
    else:
        jobs = [(s, pi, pj, T, lev) for s in kb.SIDES for (pi, pj) in pairs for lev in a.levels for T in GRID]
        with Pool(a.workers) as pool:
            rows = []
            for k, r in enumerate(pool.imap_unordered(_grid_job, jobs, chunksize=2)):
                rows.append(r)
                if k % 50 == 0:
                    print(f"{k}/{len(jobs)}", r, flush=True)
        grid = pd.DataFrame(rows)
        grid.to_csv(gp, index=False)
    cells = []
    for (s, pi, pj, lev), g in grid.groupby(["side", "pi", "pj", "level"]):
        T, mono = t_plan(g)
        cells.append(dict(side=s, pi=pi, pj=pj, level=lev, T_plan=T, monotone=mono))
    cells = pd.DataFrame(cells)
    jobs = [(r.side, r.pi, r.pj, r.level, [T for T in GRID if T >= r.T_plan])
            for r in cells.itertuples() if np.isfinite(r.T_plan)]
    with Pool(a.workers) as pool:
        sims = pd.DataFrame(pool.map(_sim_job, jobs))
    mat = cells.merge(sims, on=["side", "pi", "pj", "level"], how="left")
    mat.to_csv(OUT / "transition_matrix.csv", index=False)
    txt = ""
    for (s, lev), g in mat.groupby(["side", "level"]):
        M = pd.DataFrame(np.nan, index=pieces, columns=pieces)
        for r in g.itertuples():
            M.loc[r.pi, r.pj] = M.loc[r.pj, r.pi] = r.T_sim
        txt += f"\n{s} arm, {lev}: T_min (s, sim-validated, NaN = not within {GRID[-1]} s)\n{M.round(2).to_string()}\n"
    txt += f"\nnon-monotone cells (a feasible T below T_plan): {int((~mat.monotone).sum())}/{len(mat)}\n"
    print(txt)
    (OUT / "transition_matrix.txt").write_text(txt)
    figure(mat, pieces)


def figure(mat, pieces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    levels = [lv for lv in VELS if lv in set(mat.level)]
    fig, axs = plt.subplots(2, len(levels), figsize=(4.2 * len(levels), 7.6), squeeze=False)
    for i, s in enumerate(kb.SIDES):
        for j, lev in enumerate(levels):
            M = np.full((len(pieces), len(pieces)), np.nan)
            for r in mat[(mat.side == s) & (mat.level == lev)].itertuples():
                a_, b_ = pieces.index(r.pi), pieces.index(r.pj)
                M[a_, b_] = M[b_, a_] = r.T_sim
            ax = axs[i, j]
            im = ax.imshow(M * 1000, cmap="Blues", vmin=0, vmax=800)
            for a_ in range(len(pieces)):
                for b_ in range(len(pieces)):
                    v = M[a_, b_]
                    ax.text(b_, a_, "-" if not np.isfinite(v) else f"{v * 1000:.0f}", ha="center", va="center",
                            fontsize=7, color="k" if not np.isfinite(v) or v < 0.45 else "w")
            ax.set_xticks(range(len(pieces)), pieces, rotation=45, fontsize=8)
            ax.set_yticks(range(len(pieces)), pieces, fontsize=8)
            ax.set_title(f"{s} arm, {lev}", fontsize=10)
    fig.colorbar(im, ax=axs, shrink=0.6, label="minimum impact-to-impact time (ms)")
    fig.suptitle("Sim-validated minimum transition time per arm (sustained alternation i-j-i-j; '-' = > 0.8 s or never)",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(OUT / "transition_matrix.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
