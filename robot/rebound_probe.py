"""Rebound control authority on the real arm: strike-and-release strokes at several wrist stiffnesses.

Same stroke as sim/rebound_authority.py: only J7 swings; the reference swings past the head so the tip arrives
with speed, then STOPS at the contact angle (no scripted lift). Whatever the stick does after contact is
physical: pad + J7 (gearbox friction, rotor inertia) + controller. Two questions:
  1. --ks 0.08,0.3,1     how much does the J7 stiffness command change the rebound (control authority)?
  2. --passive           after contact J7 gets an all-zero MIT command (kp = 0, kd = --kd-passive, tau_ff = 0):
                         the passive rebound of the actuator itself ("passive rebound characterisation"). Each
                         block also plays k = 0.08 and k = 1 with normal control, so the four outcomes
                         (zero-gain rebounds or not x gains change it or not) are read from one session.
                         Caveats: the driver may still apply internal logic we cannot see; the decay trace alone
                         does not identify viscous vs Coulomb friction (Test A --friction gives Coulomb).
Printed per stroke (J7 encoder x lever, so the pad's own compression is not seen; cross-check with 240 fps video):
  v_in / v_out = tip speed 20 ms before / after the lowest point, e = v_out / v_in, rebound = peak tip rise
  20-300 ms after the lowest point. Safety: only J7 is ever zeroed; all other joints keep full gains; the
  usual tracking-error (0.7 rad on a zero-gain joint) and speed limits stay active and trigger damping.
Rebound is read from the J7 encoder (tip height ~ lever x wrist angle above the contact angle) and, with --midi,
from DED-70 re-hits. Needs the pad placed with `sim2real.py contact` (the od contact pose).

  python robot/rebound_probe.py --dry                          # the same strokes in MuJoCo
  python robot/rebound_probe.py --slow 2 --n 3 --ks 0.08,0.3,1 --midi
  python robot/rebound_probe.py --slow 2 --n 3 --passive --midi
  python robot/rebound_probe.py --friction        # J7 backdrivability, away from the pad (see friction_ramp)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import sim2real as s2  # noqa: E402
import drum_sim as ds  # noqa: E402
import rebound_authority as ra  # noqa: E402
from arm_bringup import KD, KD_DAMP, KP, NAMES, Arm  # noqa: E402
from demo_free_dead import wrist_gains  # noqa: E402


def joint_ref(slow, mir, overshoot):
    """ra.stroke() stretched by `slow` (positions unchanged, times x slow), mirrored for the arm."""
    ref, T, tc = ra.stroke(t_down=0.30 * slow, overshoot=overshoot, t_pre=0.3, window=0.8)

    def r(t):
        q, dq, ddq = ref(t)
        return q * mir, dq * mir, ddq * mir
    return r, T, tc


def stroke_metrics(rows, tc, mir):
    """Tip kinematics from the J7 encoder: 'height' = lever x wrist angle above its lowest point in the stroke."""
    w, n = ds.WRIST, 7
    t = np.array([r[1] for r in rows], float)
    qw = np.array([r[2 + n + w] for r in rows], float) * mir[w]
    up = -ds.WRIST_DOWN * (qw - ds.POSE[w])                 # stroke coordinate, + = tip up (=-J in ra.stroke)
    h = ds.STICK_LEVER * up
    near = (t > tc - 0.15) & (t < tc + 0.25)
    if not near.any():
        return {}
    i0 = np.flatnonzero(near)[np.argmin(h[near])]
    t0 = t[i0]

    def speed(a, b):
        m = (t >= t0 + a) & (t <= t0 + b)
        return float(np.polyfit(t[m], h[m], 1)[0]) if m.sum() >= 3 else np.nan
    v_in, v_out = -speed(-0.025, -0.005), speed(0.005, 0.025)
    later = (t > t0 + 0.02) & (t < t0 + 0.30)
    reb = float((h[later].max() - h[i0]) * 1000) if later.any() else np.nan
    return dict(t_low_ms=float((t0 - tc) * 1000), v_in=v_in, v_out=v_out,
                e=float(v_out / v_in) if v_in > 0.05 else np.nan, rebound_mm=reb)


def fmt(mt):
    return (f"v_in {mt.get('v_in', np.nan):.2f}  v_out {mt.get('v_out', np.nan):+.2f}  e {mt.get('e', np.nan):+.2f}  "
            f"rebound {mt.get('rebound_mm', np.nan):.1f} mm  (lowest point {mt.get('t_low_ms', np.nan):+.0f} ms)")


def friction_ramp(arm, model, start, use_ff, log, kp1, kd1, tau_max=0.6, rate=0.1, stop_deg=8.0):
    """Test A, J7 backdrivability without extra equipment. The arm holds the start pose (stick raised, away from
    the pad); J7 alone gets kp = kd = 0 and a slowly rising torque (rate N·m/s, up to tau_max) on top of its
    gravity feedforward, first tip-up then tip-down. Breakaway = commanded extra torque when J7 starts to move
    (> 0.05 rad/s). J7 is caught again (full gains, back to start) as soon as it moves stop_deg or the ramp ends."""
    w = ds.WRIST
    out = {}
    for sgn, name in ((1.0, "up"), (-1.0, "down")):
        q0 = start.copy()
        t0, moved = time.monotonic(), None
        while True:
            t = time.monotonic() - t0
            extra = min(rate * t, tau_max)
            ff = model.tau(q0) if use_ff else np.zeros(7)
            kp, kd = kp1.copy(), kd1.copy()
            kp[w], kd[w] = 0.0, 0.0
            up = -ds.WRIST_DOWN * s2.MIRROR_SIDE[w]            # + = tip up for this arm
            tau = ff.copy()
            tau[w] += sgn * up * extra
            arm.command(np.r_[kp, 0], np.r_[kd, 0], np.r_[q0, 0], np.zeros(8), np.r_[tau, 0])
            q, dq, tq, tm, _ = arm.state()
            log.writerow([f"fric_{name}", f"{t:.4f}", *q0, *q[:7], *dq[:7], *tq[:7], *tau, int(tm.max())])
            if moved is None and abs(dq[w]) > 0.05:
                moved = extra
            if abs(q[w] - q0[w]) > np.radians(stop_deg) or extra >= tau_max:
                break
            time.sleep(1 / 250)
        s2.track(arm, model, s2.move_ref(arm.state()[0][:7], start, 1.5), 1.5, kp1, kd1, use_ff, log, f"catch_{name}")
        out[name] = moved
        print(f"  J7 tip-{name}: starts to move at +{moved:.2f} N·m extra torque" if moved is not None
              else f"  J7 tip-{name}: did not move up to {tau_max} N·m")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="can_left")
    ap.add_argument("--side", default="left", choices=["left", "right"])
    ap.add_argument("--fd", action="store_true")
    ap.add_argument("--slow", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=3, help="blocks; each block plays every k once, shuffled")
    ap.add_argument("--ks", default="0.08,0.3,1")
    ap.add_argument("--passive", action="store_true", help="after contact: J7 kp = 0, kd = --kd-passive, tau_ff = 0")
    ap.add_argument("--kd-passive", default="0,0.05", help="J7 kd values after contact in passive strokes")
    ap.add_argument("--overshoot", type=float, default=0.15, help="rad past the contact angle the swing aims")
    ap.add_argument("--pause", type=float, default=1.5)
    ap.add_argument("--move-time", type=float, default=6.0)
    ap.add_argument("--midi", action="store_true")
    ap.add_argument("--no-ff", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--friction", action="store_true", help="only Test A: J7 breakaway torque, away from the pad")
    a = ap.parse_args()
    if a.slow < 1.5 or a.overshoot > 0.3:
        ap.error("--slow >= 1.5 and --overshoot <= 0.3 in this probe")
    ks = [float(x) for x in a.ks.split(",")]

    if a.dry:
        ds.use_model("od", "right")
        ds.STRIKE = [ds.WRIST]
        m = ra.build("rigid")
        for k in ks:
            ref, T, tc = joint_ref(a.slow, np.ones(7), a.overshoot)
            r, _ = ds.simulate(m, ref, T, lambda t, k=k: k)
            on = r["force"] > 0.5
            t0 = r["t"][np.argmax(on)] if on.any() else np.nan
            w = (r["t"] > t0 + 0.02) & (r["t"] < t0 + 0.3)
            print(f"k={k:g}: hit {on.any()}, rebound {r['tip_z'][w].max() * 1000 if w.any() else 0:.1f} mm, "
                  f"peak force {r['force'].max():.1f} N")
        return

    ds.use_model("od", a.side)
    mir = s2.MIRROR[a.side]
    s2.MIRROR_SIDE = mir
    start = ds.POSE.copy()
    start[ds.WRIST] = ds.POSE[ds.WRIST] + ds.WRIST_DOWN * ra.J_UP
    start = start * mir
    check = s2.OUT / f"gravity_check_od_{a.side}.json"
    use_ff = (not a.no_ff) and check.exists() and json.load(open(check))["all_signs_ok"]
    model = s2.Model()
    if use_ff:
        model.calibrate(check)
    print(f"gravity feedforward: {'ON' if use_ff else 'OFF'}")
    arm = Arm(a.can, a.fd, gripper=False)
    arm.refresh()
    q_rest, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
        raise SystemExit("some motor does not reply; run arm_bringup.py read first")
    q_rest = q_rest[:7].copy()
    if np.abs(np.degrees(q_rest)).max() > 25:
        raise SystemExit("the arm does not rest near zero (max |q| > 25 deg)")

    ref, T, tc = joint_ref(a.slow, mir, a.overshoot)
    dq_max = 3.0 + 1.5 * max(np.abs(ref(t)[1]).max() for t in np.linspace(0, T, 400))
    rng = np.random.default_rng(a.seed)
    kds = [float(x) for x in a.kd_passive.split(",")]
    if any(k > 0.3 for k in kds):
        ap.error("--kd-passive values must be <= 0.3")
    block = [f"p{kd:g}" for kd in kds] + [0.08, 1.0] if a.passive else ks
    seq = [block[j] for _ in range(a.n) for j in rng.permutation(len(block))]
    kp1, kd1 = wrist_gains(1.0)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = s2.OUT / f"{stamp}_rebound_probe.csv"
    s2.OUT.mkdir(parents=True, exist_ok=True)
    f = open(path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "t"] + [f"{p}_{n}" for p in ("qcmd", "q", "dq", "tau", "ff") for n in NAMES[:7]] + ["tmos_max"])
    json.dump(dict(seq=seq, t_contact=tc, slow=a.slow, overshoot=a.overshoot, side=a.side, wrist=int(ds.WRIST),
                   wrist_down=int(ds.WRIST_DOWN), lever=ds.STICK_LEVER, kd_passive=kds),
              open(str(path).replace(".csv", ".json"), "w"), indent=1)
    midi = s2.start_midi() if a.midi else None
    starts, summary = [], []
    hold_start = lambda t: (start, np.zeros(7), np.zeros(7))   # noqa: E731
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    try:
        s2.track(arm, model, lambda t: (q_rest, np.zeros(7), np.zeros(7)), 1.5, kp1 * 0.3, kd1, False, log, "ramp")
        s2.track(arm, model, s2.move_ref(q_rest, start, a.move_time), a.move_time, kp1, kd1, use_ff, log, "go")
        s2.track(arm, model, hold_start, 1.5, kp1, kd1, use_ff, log, "hold")
        if a.friction:
            res = friction_ramp(arm, model, start, use_ff, log, kp1, kd1)
            json.dump(res, open(str(path).replace(".csv", "_friction.json"), "w"))
            seq = []
        for i, k in enumerate(seq):
            label = f"PASSIVE after contact (kp 0, kd {k[1:]}, ff 0)" if isinstance(k, str) else f"J7 k={k:g}"
            print(f"stroke {i + 1}/{len(seq)}: {label}")
            starts.append(midi[1]() + tc if midi else 0.0)
            if isinstance(k, str):
                kp_a, kd_a = wrist_gains(1.0)
                kp_b, kd_b = kp_a.copy(), kd_a.copy()
                kp_b[ds.WRIST], kd_b[ds.WRIST] = 0.0, float(k[1:])
                rows = s2.track(arm, model, ref, tc, kp_a, kd_a, use_ff, log, f"s{i + 1}_down", dq_max=dq_max)
                shifted = lambda t: ref(t + tc)   # noqa: E731
                rows2 = s2.track(arm, model, shifted, T - tc, kp_b, kd_b, use_ff, log, f"s{i + 1}_passive",
                                 dq_max=dq_max, ff_off=(ds.WRIST,))
                for r_ in rows2:
                    r_[1] += tc
                rows = rows + rows2
            else:
                kp, kd = wrist_gains(k)
                rows = s2.track(arm, model, ref, T, kp, kd, use_ff, log, f"s{i + 1}_k{k:g}", dq_max=dq_max)
            summary.append((k, stroke_metrics(rows, tc, mir)))
            print("   " + fmt(summary[-1][1]))
            q_now = arm.state()[0][:7]
            s2.track(arm, model, s2.move_ref(q_now, start, 1.0 * a.slow), 1.0 * a.slow, kp1, kd1, use_ff, log, "lift")
            s2.track(arm, model, hold_start, a.pause, kp1, kd1, use_ff, log, "pause")
        q_now = arm.state()[0][:7]
        s2.track(arm, model, s2.move_ref(q_now, q_rest, a.move_time), a.move_time, kp1, kd1, use_ff, log, "back")
        s2.track(arm, model, lambda t: (q_rest, np.zeros(7), np.zeros(7)), 1.0, kp1 * 0.3, kd1, False, log, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damping 1.5 s (support the arm), then motors off")
        for _ in range(int(1.5 * 200)):
            arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
            time.sleep(0.005)
    finally:
        arm.oa.disable_all()
        arm.oa.recv_all(2000)
        f.close()
        print(f"motors disabled\nlog: {path}")
    if summary:
        print("\nper stroke (J7 encoder x lever; tip speeds in m/s, rebound in mm):")
        for k, mt in summary:
            print(f"  {k!s:6s} {fmt(mt)}")
        json.dump([dict(cond=str(k), **mt) for k, mt in summary],
                  open(str(path).replace(".csv", "_summary.json"), "w"), indent=1)
    if midi:
        q, _, stream = midi
        time.sleep(0.3)
        stream.close()
        hits = []
        while not q.empty():
            item = q.get()
            if item[0] == "midi" and item[2] == "note_on" and item[4] > 0:
                hits.append((item[1], item[4]))
        print("\nDED-70 hits per stroke (ms after planned contact, velocity):")
        for i, (k, t0) in enumerate(zip(seq, starts)):
            mine = [(t - t0, v) for t, v in hits if -0.15 < t - t0 < 0.8]
            print(f"  {i + 1:2d} k={k!s:7s}: " + (", ".join(f"{dt * 1000:+.0f} ms v{v}" for dt, v in mine) or "no hit"))


if __name__ == "__main__":
    main()
