"""How much can stiffness control the rebound? Rigid J7 mount vs a passive pivot (MuJoCo, OpenDrummer model).

Strike-and-release stroke (only the wrist J7 swings, the other joints hold POSE):
  the wrist reference swings down past the head so the tip arrives with speed; when the reference reaches the
  contact angle it STOPS there (no scripted lift) and holds for --window s. Any rebound is therefore physical:
  head elasticity + arm/pivot compliance, not the reference.
Variants
  rigid : stick bolted to J7 (today's hardware)
  pivot : stick on a passive hinge at the J7 axis (parallel to it), torsion spring K_piv + damping b_piv
          (a "spring fulcrum"); the hinge is passive (no motor).
J7's own passive damping / friction / armature are NOT identified on the real arm yet (the MuJoCo model's 0.9
N·m·s/rad is a default guess), so they are swept as nuisance parameters.
Metrics per stroke: peak tip height 20-300 ms after first contact (rebound), contacts in 300 ms, peak force,
tip speed at contact. Per condition: rebound range over k and control authority (rebound change from k=0.08
to k=1).

  python sim/rebound_authority.py            # writes sim/out/rebound_authority.csv + .png
"""
import itertools
from pathlib import Path

import numpy as np

import drum_sim as ds
import mujoco

OUT = Path(__file__).resolve().parent / "out"
J_UP, J_CONTACT = -0.45, 0.20
KS = [0.08, 0.2, 0.4, 0.7, 1.0]
HEAD = ds.load_contact()          # identified pad (head_k, head_b) from the old setup; grip part unused here


def build(variant, k_piv=0.5, b_piv=0.002, d7=0.9, f7=0.1, a7=0.002, f_piv=0.002):
    spec = ds.build(as_spec=True, head_k=HEAD.get("head_k", 3e4), head_b=HEAD.get("head_b", 8.0))
    if variant == "pivot":
        ee = spec.body(ds.EE)
        g, s = spec.geom("stick"), spec.site("tip")
        fromto, tip = list(g.fromto), list(s.pos)
        spec.delete(g)
        spec.delete(s)
        piv = np.array([0.0, ds.STICK_P0[1], 0.0])                  # on the J7 axis line, at the stick's offset
        axis = [0, -1, 0] if ds.ARM[0].split("_")[1] == "left" else [0, 1, 0]
        sb = ee.add_body(name="stick_body")
        sb.add_joint(name="pivot", type=mujoco.mjtJoint.mjJNT_HINGE, pos=piv.tolist(), axis=axis,
                     stiffness=k_piv, damping=b_piv, frictionloss=f_piv, range=[-0.6, 0.6], limited=True)
        sb.add_geom(name="stick", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[ds.STICK_R, 0, 0], mass=ds.STICK_M,
                    fromto=fromto, rgba=[0.85, 0.7, 0.45, 1])
        sb.add_site(name="tip", pos=tip)
        side = ds.ARM[0].split("_")[1]
        for i in (5, 6, 7):          # the stick hangs off the wrist: it must not collide with the wrist links
            spec.add_exclude(bodyname1="stick_body", bodyname2=f"openarm_{side}_link{i}")
    m = spec.compile()
    dof = m.joint(ds.ARM[ds.WRIST]).dofadr[0]
    m.dof_damping[dof], m.dof_frictionloss[dof], m.dof_armature[dof] = d7, f7, a7
    return m


def stroke(t_down=0.30, overshoot=0.25, t_pre=0.2, window=0.35):
    """Wrist reference (stroke coordinates): min-jerk J_UP -> J_CONTACT+overshoot, cut at the contact angle,
    then hold the contact angle. Returns ref(t) for the 7 joints, total time, planned contact time."""
    a, b = J_UP, J_CONTACT + overshoot
    ts = np.linspace(0, t_down, 4001)
    js = np.array([ds.min_jerk(t, 0, t_down, a, b)[0] for t in ts])
    tc = t_pre + ts[np.argmax(js >= J_CONTACT)]
    w, sg = ds.WRIST, ds.WRIST_DOWN

    def ref(t):
        j, dj, ddj = ds.min_jerk(t, t_pre, t_pre + t_down, a, b) if t < tc else (J_CONTACT, 0.0, 0.0)
        qd, dqd, ddqd = ds.POSE.copy(), np.zeros(7), np.zeros(7)
        qd[w], dqd[w], ddqd[w] = ds.POSE[w] + sg * j, sg * dj, sg * ddj
        return qd, dqd, ddqd
    return ref, tc + window, tc


def run(m, k, passive=()):
    ref, T, tc = stroke()
    r, _ = ds.simulate(m, ref, T, lambda t: k, passive=passive)
    t, f, z = r["t"], r["force"], r["tip_z"]
    on = f > 0.5
    if not on.any():
        return dict(hit=False)
    i0 = int(np.argmax(on))
    t0 = t[i0]
    w = (t > t0 + 0.02) & (t < t0 + 0.30)
    w300 = (t >= t0) & (t < t0 + 0.30)
    edges = np.flatnonzero(np.diff(on.astype(int)) == 1) + 1
    v_in = (z[i0 - 1] - z[max(i0 - 21, 0)]) / (t[i0 - 1] - t[max(i0 - 21, 0)])
    return dict(hit=True, rebound_mm=float(max(z[w].max(), 0) * 1000), contacts=int(1 + ((t[edges] > t0) & (t[edges] < t0 + 0.3)).sum()),
                peak_N=float(f[w300].max()), v_in=float(-v_in), t=t - t0, z=z)


def main():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds.use_model("od", "right")
    ds.STRIKE = [ds.WRIST]               # stiffness k scales the wrist only; elbow/shoulder hold POSE stiffly
    rows, traces = [], {}
    conds = [("rigid", None, d7) for d7 in (0.02, 0.1, 0.9)]
    conds += [("pivot", kp, d7) for kp, d7 in itertools.product((0.1, 0.3, 1.0, 3.0), (0.1, 0.9))]
    for variant, k_piv, d7 in conds:
        m = build(variant, k_piv=k_piv or 0.5, d7=d7)
        for k in KS:
            res = run(m, k, passive=("pivot",) if variant == "pivot" else ())
            tr = (res.pop("t", None), res.pop("z", None))
            rows.append(dict(variant=variant, k_piv=k_piv, d7=d7, k=k, **res))
            traces[(variant, k_piv, d7, k)] = tr
            print(rows[-1])
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.round(3).to_csv(OUT / "rebound_authority.csv", index=False)

    summ = (df[df.hit].groupby(["variant", "k_piv", "d7"], dropna=False)
            .apply(lambda g: pd.Series(dict(
                reb_k_low=g.loc[g.k.idxmin(), "rebound_mm"], reb_k_high=g.loc[g.k.idxmax(), "rebound_mm"],
                range_mm=g.rebound_mm.max() - g.rebound_mm.min(),
                contacts_low=g.loc[g.k.idxmin(), "contacts"], contacts_high=g.loc[g.k.idxmax(), "contacts"],
                v_in=g.v_in.mean())), include_groups=False).reset_index())
    pd.set_option("display.width", 200)
    print("\n", summ.round(2).to_string(index=False))
    summ.round(3).to_csv(OUT / "rebound_authority_summary.csv", index=False)

    # figure: rebound vs k, one line per condition
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    blues = ["#9ec5f0", "#2a78d6", "#123f7a"]
    for i, d7 in enumerate((0.02, 0.1, 0.9)):
        g = df[(df.variant == "rigid") & (df.d7 == d7)]
        axs[0].plot(g.k, g.rebound_mm, "o-", color=blues[i], lw=2, ms=6, label=f"J7 damping {d7:g}")
    axs[0].set_title("rigid J7 mount")
    oranges = ["#f6c49a", "#f0a060", "#eb6834", "#a03c12"]
    for i, kp in enumerate((0.1, 0.3, 1.0, 3.0)):
        g = df[(df.variant == "pivot") & (df.k_piv == kp) & (df.d7 == 0.9)]
        axs[1].plot(g.k, g.rebound_mm, "o-", color=oranges[i], lw=2, ms=6, label=f"pivot spring {kp:g} N·m/rad")
    axs[1].set_title("passive pivot (J7 damping 0.9)")
    for ax in axs:
        ax.set_xlabel("wrist stiffness command k")
        ax.legend(frameon=False, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("rebound: peak tip height 20-300 ms after contact (mm)")
    fig.tight_layout()
    fig.savefig(OUT / "rebound_authority.png", dpi=130)
    print(f"\n{OUT / 'rebound_authority.png'}")


if __name__ == "__main__":
    main()
