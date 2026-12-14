"""Replay a planned joint trajectory (e.g. a generated drummer motion retargeted by motion/retarget_mmip.py) on
the real OpenDrummer arm, with the same MIT law, feedforward and safety stops as robot/sim2real.py.

Input .npz: t [N] (s, uniform or not), q [N, 7] (rad, robot joint order J1..J7, the sign convention the robot is
commanded in = ds.use_model(model, side) coordinates: what retarget_mmip.py saves as motion/out/retarget_*.npz).
Optional: hits_t [H] (s) for the figure. dq / ddq are taken from a cubic spline of q (time-stretched by --slow).

  python robot/replay.py validate motion/out/retarget_18_55_20_74_gen.npz            # NO robot: checks + sim
  python robot/replay.py validate <npz> --slow 4 --dur 4                             # first 4 s, 4x slower
  python robot/replay.py run <npz> --slow 4 --dur 4                                  # real arm, in the air
`run` refuses unless `validate` passes for the same file / --slow / --dur / --t0 (it re-runs the checks first).
Checks (planned motion, stretched by --slow):
  joint range       inside the model's joint range minus 2 deg
  speed             peak |dq| <= --max-speed (default 2.0 rad/s; sim2real's safety stop is at 3 rad/s)
  feedforward       planned inverse-dynamics torque <= 40 % of peak (sim2real FF_MAX; larger would be clipped)
  predicted torque  MuJoCo with the real arm's gains (no pad): |tau| <= 50 % of peak on every joint
                    (sim2real stops at 80 %)
  predicted error   MuJoCo tracking error <= 0.1 rad on every joint
  start distance    the first pose is reached from the rest pose by a min-jerk move of --move-time s
The pad must NOT be under the stick for `run` (the planned tip touches the virtual head at every hit): air only.
Sequence on the robot: gains ramp at rest -> min-jerk to the first pose -> hold 2 s -> trajectory -> hold 1 s ->
back to rest. Ctrl-C at any time: damping 1.5 s, then motors off.
Out: data/robot/<time>_replay.csv (sim2real columns) and <time>_replay_vs_plan.png (all 7 joints: plan, real, sim).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import sim2real as s2r  # noqa: E402
from sim2real import ds  # noqa: E402

LIM = dict(tau_pred=0.5, err_pred=0.1)


def load(path, t0, dur, slow):
    z = np.load(path)
    t, q = z["t"].astype(float), z["q"].astype(float)
    keep = (t >= t0) & (t <= (t0 + dur if dur else t[-1]))
    t, q = t[keep] - t[keep][0], q[keep]
    hits = z["hits_t"].astype(float) - t0 if "hits_t" in z else np.array([])
    hits = hits[(hits >= 0) & (hits <= t[-1])] * slow
    sp = CubicSpline(t * slow, q, axis=0)
    d1, d2 = sp.derivative(1), sp.derivative(2)
    T = float(t[-1] * slow)

    def ref(tt):
        tt = min(max(tt, 0.0), T)
        return sp(tt), d1(tt), d2(tt)
    return ref, T, hits


def validate(ref, T, model, a):
    """-> (ok, report lines, sim result)."""
    ts = np.arange(0, T, 1 / s2r.HZ)
    Q = np.array([ref(x)[0] for x in ts])
    DQ = np.array([ref(x)[1] for x in ts])
    FF = np.array([model.tau(*ref(x), scaled=False) for x in ts])
    m = ds.build(pad_raise=-1.0)
    rng = m.jnt_range[[m.joint(n).id for n in ds.ARM]]
    lines, ok = [], True

    def check(name, good, detail):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"  [{'OK ' if good else 'FAIL'}] {name:18s} {detail}")
    lo_m = np.degrees((Q - rng[:, 0]).min(0))
    hi_m = np.degrees((rng[:, 1] - Q).min(0))
    check("joint range", (lo_m > 2).all() and (hi_m > 2).all(),
          "margin to the range (deg): " + " ".join(f"J{i + 1} {min(lo_m[i], hi_m[i]):.0f}" for i in range(7)))
    vmax = np.abs(DQ).max(0)
    check("speed", vmax.max() <= a.max_speed,
          f"peak |dq| {vmax.max():.2f} rad/s on J{int(vmax.argmax()) + 1} (limit {a.max_speed})")
    ffr = np.abs(FF).max(0) / s2r.FF_MAX
    check("feedforward", ffr.max() < 0.999, f"peak {ffr.max() * 100:.0f} % of the FF cap on J{int(ffr.argmax()) + 1}")
    r = s2r.sim_same(ref, T, 1.0)
    taur = np.abs(r["tau"][:, :7]).max(0) / s2r.TAU_PEAK[:7]
    check("predicted torque", taur.max() <= LIM["tau_pred"],
          f"peak {taur.max() * 100:.0f} % of motor peak on J{int(taur.argmax()) + 1} (limit {LIM['tau_pred'] * 100:.0f} %)")
    err = np.abs(r["q"][:, :7] - r["q_des"][:, :7]).max(0)
    check("predicted error", err.max() <= LIM["err_pred"],
          f"peak {np.degrees(err.max()):.1f} deg on J{int(err.argmax()) + 1} (limit {np.degrees(LIM['err_pred']):.1f} deg)")
    return ok, lines, r, (ts, Q)


def figure(path, stamp, ref, T, r, hits, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    d = pd.read_csv(path)
    d = d[d.phase == "replay"]
    fig, axs = plt.subplots(4, 2, figsize=(13, 10), sharex=True)
    ts = np.arange(0, T, 1 / s2r.HZ)
    Q = np.array([ref(x)[0] for x in ts])
    print("rms tracking error (deg)   real     sim")
    for j, ax in enumerate(axs.ravel()[:7]):
        n = s2r.NAMES[j]
        ax.plot(ts, np.degrees(Q[:, j]), "k--", lw=1, label="plan")
        ax.plot(d.t, np.degrees(d[f"q_{n}"]), color="#2a78d6", lw=1.6, label="real")
        ax.plot(r["t"], np.degrees(r["q"][:, j]), color="#eb6834", lw=1.0, label="sim")
        for h in hits:
            ax.axvline(h, color="#ccc", lw=0.5, zorder=0)
        ax.set_title(n, fontsize=9)
        e_real = np.degrees(np.sqrt(np.mean((d[f"q_{n}"] - d[f"qcmd_{n}"]) ** 2)))
        e_sim = np.degrees(np.sqrt(np.mean((r["q"][:, j] - r["q_des"][:, j]) ** 2)))
        print(f"  {n}                      {e_real:6.2f}  {e_sim:6.2f}")
    axs[0, 0].legend(fontsize=8)
    ax = axs.ravel()[7]
    for j in range(7):
        n = s2r.NAMES[j]
        ax.plot(d.t, np.abs(d[f"tau_{n}"]) / s2r.TAU_PEAK[j] * 100, lw=0.8, label=n)
    ax.set_title("measured |tau| (% of motor peak)", fontsize=9)
    ax.legend(fontsize=6, ncol=4)
    fig.suptitle(f"Replay {Path(a.npz).name}  t0 {a.t0} s, {T / a.slow:.1f} s at {a.slow}x slower (grey: hits)")
    fig.tight_layout()
    out = s2r.OUT / f"{stamp}_replay_vs_plan.png"
    fig.savefig(out, dpi=110)
    print(f"figure: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "run"])
    ap.add_argument("npz")
    ap.add_argument("--slow", type=float, default=4.0, help="time-stretch factor (1 = planned speed)")
    ap.add_argument("--t0", type=float, default=0.0, help="start of the replayed window in the file (s)")
    ap.add_argument("--dur", type=float, default=4.0, help="length of the window in the file (s, 0 = to the end)")
    ap.add_argument("--max-speed", type=float, default=2.0)
    ap.add_argument("--move-time", type=float, default=6.0)
    ap.add_argument("--can", default="can_left")
    ap.add_argument("--side", default="left", choices=["left", "right"])
    ap.add_argument("--model", default="od", choices=["od", "v1", "v2"])
    ap.add_argument("--fd", action="store_true")
    ap.add_argument("--no-ff", action="store_true")
    a = ap.parse_args()
    if a.slow < 1:
        ap.error("--slow below 1 is faster than planned")
    ds.use_model(a.model, a.side)
    model = s2r.Model()
    ref, T, hits = load(a.npz, a.t0, a.dur, a.slow)
    print(f"{a.npz}: window {a.t0}..{a.t0 + T / a.slow:.2f} s of the plan, replayed in {T:.1f} s ({a.slow}x slower)")
    ok, lines, r, _ = validate(ref, T, model, a)
    print("\n".join(lines))
    print("VALIDATE:", "PASS" if ok else "FAIL")
    if a.cmd == "validate":
        return
    if not ok:
        raise SystemExit("not running: validate failed (try a larger --slow or a shorter / different --t0 --dur)")
    print("\nThe pad must NOT be under the stick. Press Enter to start (Ctrl-C to abort).")
    input()

    check = s2r.OUT / f"gravity_check_{a.model}_{a.side}.json"
    g_ok = json.load(open(check))["all_signs_ok"] if check.exists() else False
    use_ff = g_ok and not a.no_ff
    if not g_ok and not a.no_ff:
        raise SystemExit(f"gravity check {check.name} has not passed: run sim2real.py goto first, or use --no-ff")
    if use_ff:
        model.calibrate(check)
    arm = s2r.Arm(a.can, a.fd, gripper=a.model != "od")
    arm.refresh()
    q_rest, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(8)):
        raise SystemExit("some motor does not reply; run arm_bringup.py read first")
    q_rest = q_rest[:7].copy()
    if np.abs(np.degrees(q_rest)).max() > 25:
        raise SystemExit("the arm does not rest near its zero pose; see sim2real.py")
    q_first = ref(0.0)[0]
    print("rest  (deg):", " ".join(f"J{i + 1} {np.degrees(q_rest[i]):+6.1f}" for i in range(7)))
    print("first (deg):", " ".join(f"J{i + 1} {np.degrees(q_first[i]):+6.1f}" for i in range(7)))
    print(f"torque feedforward: {'ON' if use_ff else 'OFF'}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = s2r.OUT / f"{stamp}_replay.csv"
    f = open(path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "t"] + [f"{p}_{n}" for p in ("qcmd", "q", "dq", "tau", "ff") for n in s2r.NAMES[:7]]
                 + ["tmos_max"])
    kp, kd = s2r.real_gains(1.0)
    dq_max = 3.0 + 1.5 * max(np.abs(ref(x)[1]).max() for x in np.linspace(0, T, 400))
    hold = lambda q: (lambda t: (q, np.zeros(7), np.zeros(7)))  # noqa: E731
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    ran = False
    try:
        s2r.track(arm, model, hold(q_rest), 1.5, kp * 0.3, kd, False, log, "ramp")
        s2r.track(arm, model, s2r.move_ref(q_rest, q_first, a.move_time), a.move_time, kp, kd, use_ff, log, "go")
        s2r.track(arm, model, hold(q_first), 2.0, kp, kd, use_ff, log, "hold")
        print("replaying ...")
        s2r.track(arm, model, ref, T, kp, kd, use_ff, log, "replay", dq_max=dq_max)
        ran = True
        q_end = ref(T)[0]
        s2r.track(arm, model, hold(q_end), 1.0, kp, kd, use_ff, log, "hold2")
        q_now = arm.state()[0][:7]
        s2r.track(arm, model, s2r.move_ref(q_now, q_rest, a.move_time), a.move_time, kp, kd, use_ff, log, "back")
        s2r.track(arm, model, hold(q_rest), 1.0, kp * 0.3, kd, False, log, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damping 1.5 s (support the arm), then motors off")
        for _ in range(int(1.5 * 200)):
            q = arm.state()[0]
            arm.command(np.zeros(8), s2r.KD_DAMP, q)
            time.sleep(0.005)
    finally:
        arm.oa.disable_all()
        arm.oa.recv_all(2000)
        f.close()
        print(f"motors disabled\nlog: {path}")
    if ran:
        figure(path, stamp, ref, T, r, hits, a)


if __name__ == "__main__":
    main()
