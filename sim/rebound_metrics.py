"""Natural rebound vs stick-pivot damping: is the rebound still there once the double strikes are gone?

Re-simulates the saved song-test plans (motion/out/kit/rt/<seg>_rt_<mode>.npz) with the default phase-dependent gains
(kit_retarget.SCHED, contact-triggered) and pivot damping b in B; the pivot stiffness k stays kb.PIVOT[0].
Per impact (the robot's notes):
  e            restitution: max upward tip speed 5-60 ms after the impact / impact speed
  rebound_mm   first rebound height: max tip rise above its impact height 20-150 ms after
  omega_max    max pivot angular rate after the impact (rad/s)
  settle_ms    time until the pivot rate stays < 1 rad/s for 20 ms ("ready for the next stroke")
plus F1 / double strikes (sim/gain_schedule.evaluate) and the pivot damping ratio zeta = b / (2 sqrt(k I)), I = the
pivot's inertia in the model (mass matrix diagonal incl. armature).

  .venv/bin/python sim/rebound_metrics.py -> sim/out/kit/rebound/{runs.csv, summary.txt}
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis"), str(ROOT / "sim")]
OUT = ROOT / "sim/out/kit/rebound"
B = (0.01, 0.03, 0.06, 0.1, 0.2)
SEGS = ["19_01_44_198", "18_30_52_60", "19_45_55_60"]


def pivot_inertia(kit):
    m, d = kit.m, mujoco.MjData(kit.m)
    mujoco.mj_forward(m, d)
    out = {}
    for s in ("right", "left"):
        j = m.jnt_dofadr[m.joint(f"grip_{s}").id]
        e, r = np.zeros(m.nv), np.zeros(m.nv)
        e[j] = 1.0
        mujoco.mj_mulM(m, d, r, e)
        out[s] = float(r[j])
    return out


def per_impact(notes, tr):
    t = tr[:, 0]
    dt = np.median(np.diff(t))
    rows = []
    for r in notes.itertuples():
        col, gcol = (3, 21) if r.side == "right" else (6, 22)
        vz = np.gradient(tr[:, col], dt)
        om = tr[:, gcol + 2]
        i0 = int(np.searchsorted(t, r.t))
        if i0 >= len(t) - 40:
            continue
        a = (t > r.t + 0.005) & (t < r.t + 0.06)
        b = (t > r.t + 0.02) & (t < r.t + 0.15)
        c = t > r.t
        calm = np.abs(om[c]) < 1.0
        k = np.ones(5)
        run = np.convolve(calm.astype(float), k, "valid") >= 5           # 5 control steps = 20 ms
        settle = (np.argmax(run) * dt * 1000) if run.any() else np.nan
        rows.append(dict(e=float(vz[a].max() / max(r.v_imp, 1e-3)), rebound_mm=float((tr[b, col].max() - tr[i0, col]) * 1000),
                         omega_max=float(np.abs(om[(t > r.t) & (t < r.t + 0.15)]).max()), settle_ms=float(settle),
                         vel=r.vel))
    return pd.DataFrame(rows)


def job(args):
    seg, mode, b = args
    import kit_bimanual as kb
    import kit_retarget as kr
    import gain_schedule as gs
    kb.PIVOT = (kb.PIVOT[0], b, kb.PIVOT[2])
    K = kb.Kit(kb.chosen())
    src = gs.RT / f"{seg}_rt_{mode}"
    z = np.load(f"{src}.npz")
    hits = pd.read_csv(f"{src}_hits.csv")
    ev, other, use, _ = kr.simulate(K, z["tt"], {"right": z["q_right"], "left": z["q_left"]})
    tr = use.pop("trace")
    row = dict(seg=seg, mode=mode, b=b, **gs.evaluate(hits, ev, tr, K))
    P = per_impact(kr.robot_notes(ev), tr)
    for c in ("e", "rebound_mm", "omega_max", "settle_ms"):
        row[c] = float(P[c].median())
    soft, loud = P[P.vel < 60], P[P.vel >= 100]
    row["rebound_soft_mm"] = float(soft.rebound_mm.median()) if len(soft) else np.nan
    row["rebound_loud_mm"] = float(loud.rebound_mm.median()) if len(loud) else np.nan
    I = pivot_inertia(K)
    row["zeta"] = b / (2 * np.sqrt(kb.PIVOT[0] * I["right"]))
    row["I_pivot"] = I["right"]
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, m, b) for s in SEGS for m in ("none", "pd") for b in B]
    with Pool(10) as pool:
        df = pd.DataFrame(pool.map(job, jobs))
    df.to_csv(OUT / "runs.csv", index=False)
    M = ["zeta", "F1", "precision", "double_per_note", "vel_corr", "e", "rebound_mm", "rebound_soft_mm", "rebound_loud_mm",
         "omega_max", "settle_ms"]
    txt = (f"Pivot damping b (k = {df.iloc[0].get('k', 8.0)}, I = {df.I_pivot.iloc[0]:.2e} kg m^2), default adaptive gains, "
           "mean over 3 segments\n\n" + df.groupby(["mode", "b"])[M].mean().round(3).to_string() + "\n")
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
