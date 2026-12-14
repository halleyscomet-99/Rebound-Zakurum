"""Transition matrix of a FROZEN method (default T2c): the same protocol as sim/transition_matrix.py (per arm, piece
pair, level soft 40 / medium 80 / loud 115; sustained alternation i-j-i-j, 4 hits; grid of T; T_plan then sim-validated:
every hit within +-15 ms on the right piece, no extra note, no stick collision), but planned by the method itself:
its environment flags (objective_ablation.VARIANTS), its own per-piece calibration (KIT_CAL), and for pd methods the
synthetic human stroke height of sim/calibrate_method.py. Execution = the default controller (adaptive gains SCHED,
pivot k 8 / b 0.1). Additionally logged: the played velocity of the passing T (sim_vel_out), so a velocity criterion
can be applied afterwards.

The old matrix (sim/out/kit/k8_v20_g1) was measured with the rule planner and the 10 mm press before the D / T fixes.

  MMIP_DATA=mmip_v3.1 .venv/bin/python sim/transition_matrix_method.py T2c [--workers 10]
     -> sim/out/kit/matrix_<method>/transition_{grid,matrix}.csv, .txt, .png
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    method = sys.argv.pop(1)
    sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "sim"), str(ROOT / "motion")]
    import objective_ablation as oa
    os.environ.update(oa.BASE)
    if method != "A":
        os.environ.update(oa.VARIANTS[method])
    os.environ["KIT_CAL"] = str(ROOT / f"sim/out/kit/calib/{method}.json")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np
    import calibrate_method as cm
    import kit_retarget as kr
    import transition_matrix as tm
    assert kr.CAL is not None and kr.CAL.get("kind") == "per_piece_isotonic"
    kr.RETARGET = "pd"
    tm.OUT = ROOT / f"sim/out/kit/matrix_{method}"
    tm.OUT.mkdir(parents=True, exist_ok=True)

    def plan_check(side, pi, pj, T, vel, iters=60):
        K = tm.kit()
        hits = tm.sequence(pi, pj, T, vel)
        tt = np.arange(0, tm.LEAD + (tm.N_HITS - 1) * T + 0.5, 1 / kr.HZ)
        p = kr.plan_hand(K, side, hits, tt, None if method == "A" else cm.human(tt, hits), iters=iters)
        q = p["q"]
        w = (tt > tm.LEAD - 0.3) & (tt < hits.t.values[-1] + 0.1)
        tq = kr.plan_torque(K, side, q[w])
        sp = np.abs(np.diff(q[w], axis=0)) * kr.HZ
        hi = p["hit_idx"]
        err = np.linalg.norm(p["tip"][hi] - p["P_tip"][hi], axis=1).max() * 1000
        ok = bool(err < 3 and (sp <= tm.kb.VMAX * 1.02).all() and tq["over_frac"] == 0)
        return dict(plan_ok=ok, tip_err_mm=float(err), tau_p99_max=float(max(tq["tau_p99"])),
                    tau_over_frac=tq["over_frac"], speed_ratio_max=float((sp / tm.kb.VMAX).max())), (tt, q, hits)

    tm.plan_check = plan_check
    tm.main()
