"""How should OpenArm 2 hold the stick? Rigid clamp (A) vs a pivot fulcrum squeezed by the gripper (C).

  python sim/fulcrum_sim.py            # sweep + figures + table -> sim/out/fulcrum_*
  python sim/fulcrum_sim.py --video    # A stiff / C loose / C tight side by side

Same robot, controller, pad and stroke as drum_sim.py. The stick (40 cm, 50 g) is held 1/3 from the butt
(like a human fulcrum) in both designs:
  A  rigid      stick welded to the gripper. Rebound can only come from the arm joints (k scales kp of J4, J6).
  C  fulcrum    stick on a hinge at the grip point, axis parallel to the wrist pitch (J6). The gripper fingers
                squeeze the butt behind the pivot through soft pads; that squeeze is modelled as a rotational
                spring K_f (N m/rad) + damper B_f about the pivot (pads k_pad at r ~ 5 cm: K_f ~ k_pad r^2).
                Arm joints stay at the default (stiff) gains; only K_f changes = commanded grip.
                The stick's own weight about the pivot is cancelled (spring preload / thumb friction in a human).
Reported per stroke (same trajectory and aim for everything):
  rebound_mm         max tip height above the head between the first contact and 150 ms
  n_contacts_300ms   bounces;  press_force_150ms_N  stick still pressing the head (dead stroke)
  peak_force_N       impact force (~ loudness)
  wrist_kick_rad_s   max |dq6 - dq6_des| in the 50 ms after contact: the shock the wrist motor has to absorb
  stick_rebound_deg  max stick angle relative to the hand after contact (C only; what an encoder on the pivot reads)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drum_sim as ds  # noqa: E402
import mujoco  # noqa: E402

OUT = ds.OUT
PIVOT_FROM_BUTT = 0.40 / 3            # human fulcrum: ~1/3 of the stick from the butt
TIP_ARM = ds.STICK_L - PIVOT_FROM_BUTT
HINGE = "stick_pivot"


def build(K_f=None, B_f=0.02, head_k=3.0e4, head_b=8.0, contact_j6=0.20, dt=0.0005):
    """K_f None -> design A (rigid). Otherwise design C with a hinge of stiffness K_f, damping B_f."""
    spec = mujoco.MjSpec.from_file(str(ds.MJCF))
    spec.option.timestep = dt
    for act in list(spec.actuators):
        spec.delete(act)
    for jn in [j.name for j in spec.joints]:
        spec.add_actuator(name=f"tau_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          ctrllimited=True, ctrlrange=[-50, 50])
    # J6 axis expressed in the ee frame at the reference pose -> hinge axis
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    q = ds.POSE.copy(); q[5] = contact_j6
    ds.set_arm(m0, d0, q)
    mujoco.mj_forward(m0, d0)
    ee_id = m0.body("openarm_right_ee_base_link").id
    R = d0.xmat[ee_id].reshape(3, 3)
    axis = R.T @ d0.xaxis[m0.joint("openarm_right_joint6").id]

    ee = spec.body("openarm_right_ee_base_link")
    sb = ee.add_body(name="stick_body", pos=[0, 0, ds.GRIP_Z])
    if K_f is not None:
        sb.add_joint(name=HINGE, type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis.tolist(), stiffness=K_f,
                     damping=B_f, armature=1e-5, range=[-0.9, 0.9], limited=True)
    # stick collides with the head only (contype 2; the head gets conaffinity 3)
    sb.add_geom(name="stick", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[ds.STICK_R, 0, 0], mass=ds.STICK_M,
                fromto=[0, 0, PIVOT_FROM_BUTT, 0, 0, -TIP_ARM], rgba=[0.85, 0.7, 0.45, 1],
                contype=2, conaffinity=0)
    sb.add_site(name="tip", pos=[0, 0, -TIP_ARM])
    m1 = spec.compile()
    d1 = mujoco.MjData(m1)
    ds.set_arm(m1, d1, q)
    mujoco.mj_forward(m1, d1)
    tip = d1.site_xpos[m1.site("tip").id].copy()
    pad = spec.worldbody.add_body(name="pad", pos=[tip[0], tip[1], tip[2] - ds.STICK_R - 0.01])
    pad.add_geom(name="head", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.13, 0.01, 0], contype=1, conaffinity=3,
                 rgba=[0.92, 0.92, 0.92, 1], solref=[-head_k, -head_b], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    pad.add_geom(name="rim", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.14, 0.012, 0], pos=[0, 0, -0.004],
                 rgba=[0.1, 0.1, 0.1, 1], contype=0, conaffinity=0)
    stand = spec.worldbody.add_body(name="stand", pos=[tip[0], tip[1], (tip[2] - 0.5) / 2])
    stand.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012, abs(tip[2] + 0.5) / 2 - 0.02, 0],
                   rgba=[0.2, 0.2, 0.2, 1], contype=0, conaffinity=0)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], pos=[0, 0, -0.5],
                            rgba=[0.3, 0.32, 0.35, 1], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0.5, -0.5, 1.0], dir=[-0.4, 0.4, -1], diffuse=[0.8, 0.8, 0.8])
    return spec.compile()


def stroke(m, k_joint, aim_m=0.03, contact_j6=0.20, render=None):
    aim_rad = aim_m / (TIP_ARM - 0.02)
    plan, T = ds.stroke_plan(contact_j6, aim_rad)

    def ref(t):
        (q6, d6, a6), (q4, d4, a4) = plan(t)
        qd, dqd, ddqd = ds.POSE.copy(), np.zeros(7), np.zeros(7)
        qd[5], dqd[5], ddqd[5], qd[3], dqd[3], ddqd[3] = q6, d6, a6, q4, d4, a4
        return qd, dqd, ddqd

    has_hinge = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, HINGE) >= 0
    hinge = {"q": [], "t": []}
    if has_hinge:
        jid = m.joint(HINGE).id
        hq, hv = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        sb = m.body("stick_body").id

        def on_step(m_, d_, rec):
            # cancel the stick's weight about the pivot (preloaded spring / thumb friction)
            com = d_.xipos[sb]; piv = d_.xanchor[jid]; ax = d_.xaxis[jid]
            g = np.array([0, 0, -9.81 * m_.body_mass[sb]])
            d_.qfrc_applied[hv] = -np.dot(np.cross(com - piv, g), ax)
            hinge["q"].append(d_.qpos[hq]); hinge["t"].append(d_.time)
    else:
        on_step = None
    r, frames = ds.simulate(m, ref, T, lambda t: k_joint, render=render, passive=(HINGE,), on_step=on_step)
    met = ds.metrics(r)
    if met.get("hit"):
        t, f = r["t"], r["force"]
        t0 = t[int(np.argmax(f > 0.5))]
        dq6 = np.gradient(r["q"][:, 5], t)
        dq6d = np.gradient(r["q_des"][:, 5], t)
        w = (t >= t0) & (t < t0 + 0.05)
        met["wrist_kick_rad_s"] = float(np.abs(dq6 - dq6d)[w].max())
        met["wrist_tau_peak_Nm"] = float(np.abs(r["tau"][:, 5])[w].max())
        if has_hinge:
            hq_, ht_ = np.array(hinge["q"]), np.array(hinge["t"])
            met["stick_rebound_deg"] = float(np.degrees(np.abs(hq_[(ht_ >= t0) & (ht_ < t0 + 0.3)]).max()))
    return met, r, frames, hinge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--aim", type=float, default=0.03)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)

    rows, traces = [], {}
    mA = build(None)
    for k in np.round(np.linspace(0, 1, 6), 2):
        met, r, _, _ = stroke(mA, float(k), a.aim)
        rows.append({"design": "A rigid", "k_joint": float(k), "K_f": np.nan, **met})
        if k in (0.0, 1.0):
            traces[f"A rigid, joint k={k:.0f}"] = r
        print(f"A k_joint {k:.1f}: " + " ".join(f"{n} {v:.2f}" for n, v in met.items() if isinstance(v, float)))
    KF = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30]
    for K in KF:
        mC = build(K, B_f=0.02 + 0.004 * K)
        met, r, _, h = stroke(mC, 1.0, a.aim)
        rows.append({"design": "C fulcrum", "k_joint": 1.0, "K_f": K, **met})
        if K in (0.1, 2, 30):
            traces[f"C fulcrum, K_f={K:g}"] = r
        print(f"C K_f {K:5.2f}: " + " ".join(f"{n} {v:.2f}" for n, v in met.items() if isinstance(v, float)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fulcrum_sweep.csv", index=False)

    A, C = df[df.design == "A rigid"], df[df.design == "C fulcrum"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for x, col, ttl in zip(ax, ["rebound_mm", "press_force_150ms_N", "peak_force_N", "wrist_kick_rad_s"],
                           ["tip rebound above the head (mm)", "force on head at 150 ms (N) = dead",
                            "peak impact force (N)", "wrist shock |dq6 - dq6_des| (rad/s)"]):
        x.plot(C.K_f, C[col], "o-", color="#7b4fd6", label="C fulcrum: grip stiffness K_f (arm stiff)")
        x.set_xscale("log"); x.set_xlabel("C: grip stiffness K_f (N m/rad)")
        x2 = x.twiny()
        x2.plot(A.k_joint, A[col], "s--", color="#d19a1f", label="A rigid: joint stiffness k")
        x2.set_xlabel("A: joint stiffness k", color="#d19a1f")
        x.set_title(ttl, fontsize=10); x.grid(alpha=0.3)
    ax[0].legend(fontsize=7, loc="upper right")
    ax[0].figure.legend(*x2.get_legend_handles_labels(), loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fulcrum_sweep.png", dpi=130)

    fig, axs = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    cols = ["#d19a1f", "#a0522d", "#1baf7a", "#2a78d6", "#7b4fd6"]
    for (lab, r), c in zip(traces.items(), cols):
        axs[0].plot(r["t"], r["tip_z"] * 1000, color=c, label=lab)
        axs[1].plot(r["t"], r["force"], color=c)
    axs[0].axhline(0, color="k", lw=0.8); axs[0].set_ylabel("tip height above head (mm)"); axs[0].set_ylim(-15, 140)
    axs[0].legend(fontsize=8); axs[1].set_ylabel("contact force (N)"); axs[1].set_xlabel("time (s)")
    for x in axs:
        x.grid(alpha=0.3); x.set_xlim(0.35, 1.0)
    fig.suptitle(f"same stroke (aim {a.aim * 100:.0f} cm below head): rigid clamp vs pivot fulcrum", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fulcrum_traces.png", dpi=130)
    with pd.option_context("display.width", 220):
        print(df.drop(columns=["hit"]).round(2).to_string(index=False))

    if a.video:
        import cv2
        cases = [("A rigid, arm stiff", build(None), 1.0), ("C fulcrum, loose grip", build(0.1, 0.02), 1.0),
                 ("C fulcrum, tight grip", build(30, 0.14), 1.0)]
        vids = []
        for lab, m, k in cases:
            ren = mujoco.Renderer(m, 480, 640)
            _, _, fr, _ = stroke(m, k, a.aim, render=ren)
            ren.close()
            vids.append((lab, fr))
        n = min(len(v) for _, v in vids)
        w = cv2.VideoWriter(str(OUT / "fulcrum_compare.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1920, 480))
        for i in range(n):
            row = []
            for lab, fr in vids:
                im = cv2.cvtColor(fr[i], cv2.COLOR_RGB2BGR)
                cv2.putText(im, lab, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                row.append(im)
            fr = np.hstack(row)
            cv2.putText(fr, "4x slow motion", (1720, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
            w.write(fr)
        w.release()
        print(f"saved {OUT}/fulcrum_compare.mp4")
    print(f"saved {OUT}/fulcrum_sweep.csv, fulcrum_sweep.png, fulcrum_traces.png")


if __name__ == "__main__":
    main()
