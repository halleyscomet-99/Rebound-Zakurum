"""Where can the energy for the second note of a passive double stroke come from? (sprung pivot, OpenDrummer J7)

Fixed task: one hand, double strokes at 16th interval D = 62.5 ms (240 BPM 16ths; the pivot k_piv = 1 point that
passed timing under every contact perturbation in stroke_rate_sweep.py --robust). Target tip speed for BOTH
notes V_TARGET = 1.5 m/s. One active wrist stroke per pair (the wrist reference never moves down again before the
next pair), same stroke family and model as sim/stroke_rate_sweep.py; schedules below are timed from the MIDI note
time t1 of the first note of each pair (known in advance, no contact sensing).
Controllers
  C0 constant      k_piv constant (grid 0.3 .. 3)                                        passive baseline
  C1 switched k    k_piv = k_a from the stroke start until t1 + t_sw, then k_b (grid)    stiffness modulation
                   (an ideal variable spring: changing k at angle theta costs W_mod = integral 1/2 theta^2 dk)
  C2 pivot torque  k_piv = 1 plus a torque pulse tau_p on the pivot over [t1 + a, t1 + a + w], |tau_p| <= 0.3 N m
                   (a small motor / finger at the pivot; both signs searched)
The wrist parameters (lift, overshoot, down fraction, hold) are searched together with each controller.
Energy accounting per pair (J), integrated every physics step:
  W_wrist    integral tau_J7 dq7 (net work of the wrist motor)       W_piv     integral tau_p dtheta
  W_mod      integral 1/2 theta^2 dk/dt (input of the stiffness change; 0 for C0 and C2)
  L_damp     integral b theta_dot^2 (pivot damping)                  L_fric    pivot friction + joint-limit work
  KE1, KE2   1/2 m v^2 of the stick at the two notes (tip speed, whole stick mass: a proxy, not the exact KE)
  Contact losses are not separated from the wrist coupling; they are the residual of the balance.
Wrist load, two measures (the controller torque is clipped at 7 N m):
  impact_tau_Nm / impact_impulse_mNms   APPLIED J7 controller torque, peak / integral over 30 ms after each hit
  trans_tau_Nm                          torque the stick transmits to link7 through the pivot (spring + damping +
                                        friction + limit + reaction of tau_p), peak over 30 ms after each hit
Cost (best run per controller): |v1/V - 1| + |v2/V - 1| + timing_mae/10 ms + 2 x extra_per_note + 2 x (1 - hit_rate).
Pass: hit_rate >= 0.95, timing_mae <= 10 ms, extra_per_note <= 0.10, v1 and v2 within +-20 % of V_TARGET.

  .venv/bin/python sim/double_stroke_control.py          -> sim/out/stroke_rate/double_control{.csv,_summary.txt}
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drum_sim as ds  # noqa: E402
import stroke_rate_sweep as srs  # noqa: E402

D = 0.0625
OUT = srs.OUT
WRIST_GRID = dict(lift=(0.3, 0.5), over=(0.05, 0.15), dfrac=(0.3, 0.5), hold_f=(0.0, 0.5, 1.0))


def controller_grid():
    J = []
    wr = [dict(zip(WRIST_GRID, v)) for v in itertools.product(*WRIST_GRID.values())]
    for w in wr:
        J += [("C0", w, dict(k_a=k, k_b=k, t_sw=0.0)) for k in (0.3, 0.6, 1.0, 1.8, 3.0)]
        J += [("C1", w, dict(k_a=ka, k_b=kb, t_sw=ts)) for ka, kb, ts in
              itertools.product((0.3, 1.0), (1.0, 3.0, 10.0), (0.010, 0.020, 0.030, 0.040)) if ka != kb]
        J += [("C2", w, dict(k_a=1.0, k_b=1.0, t_sw=0.0, tau=tp, a=a, w=wd)) for tp, a, wd in
              itertools.product((-0.3, -0.15, -0.05, 0.05, 0.15, 0.3), (0.005, 0.015, 0.025), (0.015, 0.030))]
    return J


def run(job):
    ctrl, wp, cp = job
    tgt = srs.targets("doubles", D)
    t1s = tgt[0::2]
    plan = srs.wrist_plan(t1s, wp["lift"], wp["over"], wp["dfrac"], wp["hold_f"] * D)
    base = dict(ctrl=ctrl, **wp, **cp)
    if plan is None:
        return {**base, "feasible": False}
    m = srs.model("pivot", 1.0, 0.002, 0.9, (1.0, 1.0))
    jid = m.joint("pivot").id
    dof, hq, sb = m.jnt_dofadr[jid], m.jnt_qposadr[jid], m.body("stick_body").id
    w7 = m.jnt_dofadr[m.joint(ds.ARM[ds.WRIST]).id]
    b_piv = float(m.dof_damping[dof])
    E = dict(W_wrist=0.0, W_piv=0.0, W_mod=0.0, L_damp=0.0, L_fric=0.0)
    trans = []
    st = {"k": cp["k_a"], "t": 0.0}

    def k_of(t):
        if ctrl != "C1":
            return cp["k_a"]
        # k_a from each stroke start until t1 + t_sw, k_b afterwards until the next stroke starts
        prev = t1s[t1s <= t + 0.03]
        if not len(prev):
            return cp["k_a"]
        return cp["k_b"] if t >= prev[-1] + cp["t_sw"] else cp["k_a"]

    def tau_p(t):
        if ctrl != "C2":
            return 0.0
        return cp["tau"] if np.any((t >= t1s + cp["a"]) & (t < t1s + cp["a"] + cp["w"])) else 0.0

    def on_step(m_, d_, rec):
        dt = m_.opt.timestep
        th, thd = d_.qpos[hq], d_.qvel[dof]
        k_new = k_of(d_.time)
        E["W_mod"] += 0.5 * th ** 2 * (k_new - st["k"])            # ideal variable spring: work of the change
        st["k"] = k_new
        m_.jnt_stiffness[jid] = k_new
        tp = tau_p(d_.time)
        g = np.array([0, 0, -9.81 * m_.body_mass[sb]])
        d_.qfrc_applied[dof] = -np.dot(np.cross(d_.xipos[sb] - d_.xanchor[jid], g), d_.xaxis[jid]) + tp
        E["W_piv"] += tp * thd * dt
        E["L_damp"] += b_piv * thd ** 2 * dt
        E["L_fric"] += -d_.qfrc_constraint[dof] * thd * dt
        E["W_wrist"] += d_.qfrc_actuator[w7] * d_.qvel[w7] * dt
        # torque on the stick from the pivot = what link7 feels back (spring, damping, friction, limit, tau_p)
        trans.append((d_.time, -(d_.qfrc_passive[dof] + d_.qfrc_constraint[dof] + tp)))
    r, _ = ds.simulate(m, srs.make_ref(*plan), tgt[-1] + 0.45, lambda t: 1.0, passive=("pivot",), on_step=on_step)
    m.jnt_stiffness[jid] = 1.0                                     # the cached model is shared between runs
    sc = srs.score(r, tgt)
    tr = np.array(trans)
    peaks = [np.abs(tr[(tr[:, 0] >= h) & (tr[:, 0] < h + 0.03), 1]).max() for h in tgt]
    n = len(t1s)
    res = {**base, "feasible": True, **sc, "trans_tau_Nm": float(np.mean(peaks)),
           **{k: v / n for k, v in E.items()},
           "KE1": 0.5 * ds.STICK_M * sc["v1"] ** 2 if np.isfinite(sc["v1"]) else np.nan,
           "KE2": 0.5 * ds.STICK_M * sc["v2"] ** 2 if np.isfinite(sc["v2"]) else np.nan}
    res["v1_err"] = abs(res["v1"] / srs.V_TARGET - 1) if np.isfinite(res["v1"]) else 1.0
    res["v2_err"] = abs(res["v2"] / srs.V_TARGET - 1) if np.isfinite(res["v2"]) else 1.0
    return res


def main():
    import pandas as pd
    J = controller_grid()
    workers = int(os.environ.get("WORKERS", 12))
    print(f"{len(J)} runs on {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame(list(ex.map(run, J, chunksize=8)))
    df.to_csv(OUT / "double_control.csv", index=False)
    df = df[df.feasible].copy()
    df["cost"] = (df.v1_err + df.v2_err + df.timing_mae_ms.fillna(50) / 10 + 2 * df.extra_per_note
                  + 2 * (1 - df.hit_rate))
    df["pass"] = ((df.hit_rate >= 0.95) & (df.timing_mae_ms <= 10) & (df.extra_per_note <= 0.10)
                  & (df.v1_err <= 0.20) & (df.v2_err <= 0.20))
    cols = ["ctrl", "pass", "cost", "hit_rate", "timing_mae_ms", "extra_per_note", "v1", "v2", "v2_over_v1",
            "impact_tau_Nm", "impact_impulse_mNms", "trans_tau_Nm", "sat", "W_wrist", "W_piv", "W_mod", "L_damp",
            "L_fric", "KE1", "KE2", "lift", "over", "dfrac", "hold_f", "k_a", "k_b", "t_sw", "tau", "a", "w"]
    cols = [c for c in cols if c in df]
    best = df.sort_values("cost").groupby("ctrl").head(3).sort_values(["ctrl", "cost"])
    txt = (f"DOUBLE STROKE at D = {D * 1000:.1f} ms, target {srs.V_TARGET} m/s for both notes\n"
           f"runs per controller: {df.groupby('ctrl').size().to_dict()}, passing: "
           f"{df.groupby('ctrl')['pass'].sum().to_dict()}\n\nbest 3 per controller\n"
           + best[cols].round(4).to_string(index=False) + "\n")
    ok = df[(df.hit_rate >= 0.95) & (df.timing_mae_ms <= 10) & (df.extra_per_note <= 0.10)]
    txt += ("\nAmong runs with correct timing (hit >= 95 %, MAE <= 10 ms, extra <= 0.1): best v2/V per controller\n"
            + ok.sort_values("v2_err").groupby("ctrl").head(1)[cols].round(4).to_string(index=False) + "\n")
    print(txt)
    (OUT / "double_control_summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
