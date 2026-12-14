"""Motion line, end to end in simulation: MIDI -> MIDIAnimator stick animation -> OpenDrummer arm (MuJoCo) -> hits.

  1. animation/midi_to_stick.py (Blender + MIDIAnimator) turns the snare notes of a Groove MIDI file into a stick
     angle theta(t) (0 at each hit, windup/recoil from the rig) -> animation/out/stick_<name>.csv + _hits.csv.
  2. Retarget (this script): the stick is bolted to J7, which swings it in the vertical plane, so the stick angle
     maps 1:1 onto J7:  stroke coordinate j(t) = J_CONTACT - scale * theta(t),  q7 = POSE7 + WRIST_DOWN * j.
     Every other joint holds POSE. The head is placed where the tip is at j = J_CONTACT, raised by --aim
     (the animated path then passes --aim "through" the head, so the stick arrives with speed).
  3. Simulate the 1 kHz MIT controller with stiffness k (constant, or --compare several), identified pad.
  4. Score against the MIDI: per note, the simulated contact onset within +-50 ms (timing error), missed
     notes, extra contacts (bounces / chatter), peak force vs MIDI velocity (Spearman), and actuator
     feasibility (J7 speed and torque against the DM4310 limits).

  python sim/play_stick_anim.py --name funk5 --compare 0.08 1 --video
Writes sim/out/stickanim_<name>_*.csv / .png / .mp4
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import drum_sim as ds

ANIM = Path(__file__).resolve().parent.parent / "animation" / "out"
J_CONTACT = 0.20
MIRROR = {"right": np.ones(7), "left": np.array([-1, -1, -1, 1, -1, -1, -1.0])}   # = robot/sim2real.MIRROR
DM4310 = dict(speed=200 * 2 * np.pi / 60, tau_peak=7.0, tau_rated=3.0)   # rad/s (no-load), N·m


def stick_reference(stick, scale, mir):
    t = stick.t.values
    dt = float(np.median(np.diff(t)))
    th = np.radians(stick.theta_deg.values) * scale
    j = J_CONTACT - th
    w, sg = ds.WRIST, ds.WRIST_DOWN
    q = np.tile(ds.POSE, (len(t), 1))
    q[:, w] = ds.POSE[w] + sg * j
    q = q * mir                                             # POSE / WRIST_DOWN are right-arm conventions
    dq = np.gradient(q, dt, axis=0)
    ddq = np.gradient(dq, dt, axis=0)
    k = max(1, int(round(0.010 / dt)))                      # hit keys are sharp: smooth ddq over 10 ms (ff only)
    ddq = np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, mode="same"), 0, ddq)

    def ref(tt):
        i = min(int(tt / dt), len(t) - 1)
        return q[i], dq[i], ddq[i]
    return ref, float(t[-1]), q, dq


def score(r, hits, tol=0.05):
    t, f = r["t"], r["force"]
    on = f > 0.5
    onsets = t[np.flatnonzero(np.diff(on.astype(int)) == 1) + 1]
    onsets = onsets[onsets < hits.t.values[-1] + 0.15]      # after that the rig parks the stick on the head
    used, rows = set(), []
    for i, (ht, vel) in enumerate(zip(hits.t.values, hits.velocity.values)):
        c = np.flatnonzero(np.abs(onsets - ht) <= tol)
        c = [x for x in c if x not in used]
        if not c:
            rows.append(dict(note=i + 1, t=ht, velocity=vel, hit=False))
            continue
        x = min(c, key=lambda x: abs(onsets[x] - ht))
        used.add(x)
        nxt = hits.t.values[i + 1] if i + 1 < len(hits) else ht + 0.5
        win = (t >= onsets[x]) & (t < min(onsets[x] + 0.15, nxt - 0.02))
        bounces = int(((onsets > onsets[x]) & (onsets < min(onsets[x] + 0.15, nxt - tol))).sum())
        rows.append(dict(note=i + 1, t=ht, velocity=vel, hit=True, err_ms=(onsets[x] - ht) * 1000,
                         peak_N=float(f[win].max()), extra_contacts=bounces))
    tab = pd.DataFrame(rows)
    matched = len(used)
    stray = len(onsets) - matched - int(tab.get("extra_contacts", pd.Series(dtype=float)).fillna(0).sum())
    return tab, dict(notes=len(hits), hit=matched, missed=len(hits) - matched,
                     timing_mae_ms=float(tab.err_ms.abs().mean()) if matched else np.nan,
                     bounces=int(tab.extra_contacts.fillna(0).sum()) if matched else 0, stray=max(stray, 0),
                     vel_force_rho=float(tab[tab.hit][["velocity", "peak_N"]].corr("spearman").iloc[0, 1])
                     if matched > 3 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="funk5")
    ap.add_argument("--side", default="left", choices=["left", "right"])
    ap.add_argument("--scale", type=float, default=0.5,
                    help="stick-angle scale. The rig's 60 deg windups need ~39 rad/s at J7; 0.5 keeps the reference "
                         "under the DM4310 no-load speed (20.9 rad/s)")
    ap.add_argument("--aim", type=float, default=0.01, help="m the animated tip path passes through the head")
    ap.add_argument("--compare", type=float, nargs="+", default=[0.08, 1.0])
    ap.add_argument("--dur", type=float, default=None, help="only the first DUR seconds")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--d7", type=float, default=0.1,
                    help="J7 viscous damping (N·m·s/rad). The MuJoCo model's 0.9 is an unidentified default that caps "
                         "J7 at 7 N·m / 0.9 = 7.7 rad/s, against the DM4310's 20.9 rad/s no-load speed; the spec "
                         "bounds it below ~7/20.9 = 0.33. Identify it on the arm (robot/rebound_probe.py).")
    a = ap.parse_args()

    stick = pd.read_csv(ANIM / f"stick_{a.name}.csv")
    hits = pd.read_csv(ANIM / f"stick_{a.name}_hits.csv")
    if a.dur:
        stick, hits = stick[stick.t <= a.dur], hits[hits.t <= a.dur - 0.3]
    ds.use_model("od", a.side)
    mir = MIRROR[a.side]
    ref, T, q, dq = stick_reference(stick, a.scale, mir)
    T = min(T, float(hits.t.values[-1]) + 0.6)              # the rig parks the stick ON the head after the last note
    contact_q = ds.POSE.copy()
    contact_q[ds.WRIST] = ds.POSE[ds.WRIST] + ds.WRIST_DOWN * J_CONTACT
    contact_q = contact_q * mir
    pad = ds.load_contact()
    m = ds.build(head_k=pad["head_k"], head_b=pad["head_b"], contact_q=contact_q, pad_raise=a.aim)
    m.dof_damping[m.joint(ds.ARM[ds.WRIST]).dofadr[0]] = a.d7
    ren = None
    if a.video:
        import mujoco
        d0 = mujoco.MjData(m)
        d0.qpos[ds.arm_idx(m)[0]] = contact_q
        mujoco.mj_forward(m, d0)
        tip, elbow = d0.site("tip").xpos, d0.body(f"openarm_{a.side}_link4").xpos
        ds.CAM.update(lookat=((tip + elbow) / 2).tolist(), distance=0.85, elevation=-10,
                      azimuth=90 if a.side == "right" else -90)          # side view: the stroke plane
        ren = mujoco.Renderer(m, 480, 640)
    out = ds.OUT
    out.mkdir(parents=True, exist_ok=True)
    w = ds.WRIST
    print(f"{a.name}: {len(hits)} MIDI snare notes in {T:.1f} s, {a.side} arm, stick scale {a.scale:g}, aim {a.aim * 1000:.0f} mm, J7 damping {a.d7:g}")
    print(f"reference J7 peak speed {np.abs(dq[:, w]).max():.1f} rad/s (DM4310 no-load max {DM4310['speed']:.1f})")
    runs, summ = {}, []
    for k in a.compare:
        r, frames = ds.simulate(m, ref, T, lambda t, k=k: k, render=ren)
        tab, s = score(r, hits)
        tab.round(2).to_csv(out / f"stickanim_{a.name}_k{k:g}.csv", index=False)
        qd = np.gradient(r["q"][:, w], r["t"])
        s.update(k=k, j7_peak_speed=float(np.abs(qd).max()), j7_peak_tau=float(np.abs(r["tau"][:, w]).max()),
                 j7_rms_tau=float(np.sqrt((r["tau"][:, w] ** 2).mean())))
        summ.append(s)
        runs[k] = (r, frames)
        print(f"  k={k:g}: hit {s['hit']}/{s['notes']}, timing MAE {s['timing_mae_ms']:.1f} ms, bounces {s['bounces']}, "
              f"stray {s['stray']}, rho(MIDI vel, force) {s['vel_force_rho']:+.2f}, "
              f"J7 peak {s['j7_peak_speed']:.1f} rad/s / {s['j7_peak_tau']:.2f} N·m (rms {s['j7_rms_tau']:.2f})")
    pd.DataFrame(summ).round(3).to_csv(out / f"stickanim_{a.name}_summary.csv", index=False)
    figure(a, stick, hits, runs, out / f"stickanim_{a.name}.png")
    if a.video:
        ren.close()
        video(runs, out / f"stickanim_{a.name}.mp4")


def figure(a, stick, hits, runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = float(hits.t.values[min(10, len(hits) - 1)]) - 0.3          # a busy 4 s excerpt
    t1 = t0 + 4.0
    lever = ds.STICK_LEVER
    sel = (stick.t >= t0) & (stick.t <= t1)
    anim_tip = lever * np.sin(np.radians(stick.theta_deg.values[sel] * a.scale))
    colors = {0: "#2a78d6", 1: "#eb6834"}
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    axs[0].plot(stick.t[sel], anim_tip * 1000, color="#9aa0a6", lw=2.5, label="animation (MIDIAnimator), retargeted")
    for i, (k, (r, _)) in enumerate(runs.items()):
        s = (r["t"] >= t0) & (r["t"] <= t1)
        c = colors.get(i, "#333333")
        axs[0].plot(r["t"][s], r["tip_z"][s] * 1000, color=c, lw=1.6, label=f"simulated robot, k = {k:g}")
        axs[1].plot(r["t"][s], r["force"][s], color=c, lw=1.4, label=f"k = {k:g}")
    hs = hits[(hits.t >= t0) & (hits.t <= t1)]
    for ht, v in zip(hs.t, hs.velocity):
        for ax in axs:
            ax.axvline(ht, color="#cccccc", lw=0.8, zorder=0)
        axs[0].text(ht, axs[0].get_ylim()[1] if False else 0, f"{v}", fontsize=7, color="#666666", ha="center", va="top")
    axs[0].set_ylabel("tip height above head (mm)")
    axs[1].set_ylabel("contact force (N)")
    axs[1].set_xlabel("time (s)   grey lines: MIDI snare notes (numbers: MIDI velocity)")
    axs[0].set_title(f"MIDI -> stick animation -> OpenDrummer arm in MuJoCo ({a.name})", loc="left", fontsize=11)
    for ax in axs:
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure: {path}")


def video(runs, path):
    import cv2
    ks = list(runs)
    n = min(len(runs[k][1]) for k in ks)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640 * len(ks), 480))
    for i in range(n):          # 60 fps sim frames at 30 fps = 2x slow motion
        row = []
        for k in ks:
            r, fr = runs[k]
            im = cv2.cvtColor(fr[i], cv2.COLOR_RGB2BGR)
            j = min(int((i / 60) / (r["t"][1] - r["t"][0])), len(r["t"]) - 1)
            cv2.putText(im, f"k = {k:g}", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(im, f"t {r['t'][j]:5.2f} s  force {r['force'][j]:5.1f} N", (14, 64), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (230, 230, 230), 1, cv2.LINE_AA)
            row.append(im)
        vw.write(np.hstack(row))
    vw.release()
    print(f"video: {path} (2x slow motion)")


if __name__ == "__main__":
    main()
