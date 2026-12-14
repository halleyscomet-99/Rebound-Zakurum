"""Does a geared motor on the stick pivot (OpenArm J8 = DM4310, 10:1) kill the natural rebound? (MuJoCo, OD model)

The V1 gripper puts the DM4310 on the pivot. Unpowered (or in MIT mode with kp = kd = 0) the stick still has to
swing through the gearbox: the rotor inertia appears at the output x 100 (reflected armature) and the gear
friction as Coulomb friction. Neither is known yet (no datasheet value for the rotor inertia; friction to be
measured on the bench), so they are swept; the stick itself has ~6e-4 kg m^2 about the pivot.
Also the motor's ~0.30 kg is added to link7 (J7 must carry it).
Same strike-and-release wrist stroke as sim/rebound_authority.py (the wrist reference stops at the contact angle;
any rebound is physical), torsion spring k_piv = 1 N m/rad, the stick's weight cancelled (motor feed-forward).
Reported per case: rebound_mm (peak tip height 20-300 ms after the first contact), contacts in 300 ms, peak
contact force, impact speed, peak torque transmitted to link7 through the pivot and peak APPLIED J7 torque in the
30 ms after contact, and the J7 RMS torque over the stroke (cost of carrying the motor).

  .venv/bin/python sim/dm4310_pivot_check.py      -> sim/out/dm4310_pivot_check.{csv,txt}
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drum_sim as ds  # noqa: E402
import rebound_authority as ra  # noqa: E402

ARMATURE = [0.0, 1e-4, 3e-4, 1e-3, 3e-3]      # reflected rotor inertia at the pivot (kg m^2)
FRICTION = [0.0, 0.02, 0.05, 0.1, 0.2]        # gear Coulomb friction at the pivot (N m)
MOTOR_M = 0.30


def one(variant, arm=0.0, fric=0.0, motor_mass=0.0):
    ds.use_model("od", "right")
    ds.STRIKE = [ds.WRIST]
    m = ra.build(variant, k_piv=1.0, b_piv=0.002)
    link7 = m.body(ds.EE).id
    if motor_mass:
        m.body_mass[link7] += motor_mass
        m.body_inertia[link7] += motor_mass * 0.03 ** 2          # motor body ~3 cm around the link7 frame
    piv = variant == "pivot"
    if piv:
        jid = m.joint("pivot").id
        dof, sb = m.jnt_dofadr[jid], m.body("stick_body").id
        m.dof_armature[dof] = 1e-5 + arm
        m.dof_frictionloss[dof] = 0.002 + fric
    trans = []

    def on_step(m_, d_, rec):
        if not piv:
            return
        g = np.array([0, 0, -9.81 * m_.body_mass[sb]])
        d_.qfrc_applied[dof] = -np.dot(np.cross(d_.xipos[sb] - d_.xanchor[jid], g), d_.xaxis[jid])
        trans.append((d_.time, -(d_.qfrc_passive[dof] + d_.qfrc_constraint[dof])))
    ref, T, tc = ra.stroke()
    r, _ = ds.simulate(m, ref, T, lambda t: 1.0, passive=("pivot",) if piv else (), on_step=on_step)
    t, f, z = r["t"], r["force"], r["tip_z"]
    on = f > 0.5
    if not on.any():
        return dict(variant=variant, armature=arm, friction=fric, motor_mass=motor_mass, hit=False)
    i0 = int(np.argmax(on))
    t0 = t[i0]
    w = (t > t0 + 0.02) & (t < t0 + 0.30)
    w300 = (t >= t0) & (t < t0 + 0.30)
    w30 = (t >= t0) & (t < t0 + 0.03)
    edges = np.flatnonzero(np.diff(on.astype(int)) == 1) + 1
    v_in = (z[i0 - 7] - z[i0 - 1]) / (t[i0 - 1] - t[i0 - 7])
    tr = np.array(trans) if trans else None
    return dict(variant=variant, armature=arm, friction=fric, motor_mass=motor_mass, hit=True,
                rebound_mm=float(max(z[w].max(), 0) * 1000),
                contacts=int(1 + ((t[edges] > t0) & (t[edges] < t0 + 0.3)).sum()),
                peak_N=float(f[w300].max()), v_in=float(v_in),
                trans_tau_Nm=float(np.abs(tr[(tr[:, 0] >= t0) & (tr[:, 0] < t0 + 0.03), 1]).max()) if piv else np.nan,
                j7_impact_Nm=float(np.abs(r["tau"][w30, ds.WRIST]).max()),
                j7_impact_cmd_Nm=float(np.abs(r["tau_cmd"][w30, ds.WRIST]).max()),
                j7_rms_Nm=float(np.sqrt((r["tau"][:, ds.WRIST] ** 2).mean())))


def main():
    import pandas as pd
    rows = [one("rigid"), one("pivot")]
    rows += [one("pivot", a, f, MOTOR_M) for a, f in itertools.product(ARMATURE, FRICTION)]
    df = pd.DataFrame(rows)
    df.to_csv(ds.OUT / "dm4310_pivot_check.csv", index=False)
    pd.set_option("display.width", 200)
    txt = "reference: rigid mount (no motor) and ideal pivot (no motor)\n"
    txt += df.iloc[:2].round(3).to_string(index=False) + "\n\n"
    p = df.iloc[2:]
    for col in ("rebound_mm", "contacts", "v_in", "trans_tau_Nm", "j7_impact_cmd_Nm", "j7_rms_Nm"):
        txt += f"{col}  (rows: reflected armature kg m^2, cols: gear friction N m; motor 0.30 kg on link7)\n"
        txt += p.pivot(index="armature", columns="friction", values=col).round(3).to_string() + "\n\n"
    print(txt)
    (ds.OUT / "dm4310_pivot_check.txt").write_text(txt)


if __name__ == "__main__":
    main()
