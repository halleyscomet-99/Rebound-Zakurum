"""Free vs dead stroke demo on the real OpenDrummer arm (stick bolted to J7, no gripper).

Only the wrist (J7) strikes; every other joint holds POSE at full gains, so the arm does not sag and the tip
always comes down at the same spot. Both strokes use the SAME down-swing; they differ only after contact:
  free: the down-swing aims past the head; when the reference reaches the contact angle it turns straight
        back up to the start height, and J7 is soft (k_free) -> the stick leaves the head at once.
  dead: same down-swing; at the contact angle the reference stops a little BELOW the head (--press rad) and
        holds for --hold s with J7 stiff (k=1) -> the stick stays on the head, then lifts slowly.
This is a scripted motion + stiffness demo (no EMG): it shows that the arm can produce both behaviours.

Before the first run: the pad must sit where `sim2real.py contact` put it (tip touching the head at the
contact pose). With data/robot/gravity_check_od_<side>.json passed, gravity feedforward is used.

  python robot/demo_free_dead.py --dry                     # MuJoCo only, no robot: plot + numbers
  python robot/demo_free_dead.py --slow 3 --n 3            # real arm: free, dead, free, dead, ... (3 each)
  python robot/demo_free_dead.py --slow 2 --n 4 --midi     # faster; print the DED-70 hits per stroke
  python robot/demo_free_dead.py --seq free,dead,double    # double: soft hit, short lift, second hit, up
Ctrl-C at any time: damping 1.5 s, then motors off.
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
import sim2real as s2  # noqa: E402  (also puts sim/ and scripts/ on the path)
import drum_sim as ds  # noqa: E402
from arm_bringup import KD, KD_DAMP, KP, NAMES, Arm  # noqa: E402

J_UP, J_CONTACT = -0.45, 0.20      # wrist angle in stroke coordinates (+ = tip down), as sim2real's stroke


OVERSHOOT = 0.12
T_PRE, T_POST = 0.3, 0.6
DEAD_OVERSHOOT = None          # None = same as OVERSHOOT; smaller = the dead stroke lands slower (no bounce)
FREE_UP = 0.30                 # free / double up-stroke time (x slow)


def plan(kind, slow, press, hold, overshoot=None, t_down=0.30, t_up=0.30, t_lift=0.8, t_pre=None, t_post=None):
    """Wrist reference j(t) (stroke coordinates) for one stroke -> (ref(t) -> (j, dj, ddj), T, t_contact)."""
    overshoot = OVERSHOOT if overshoot is None else overshoot
    if kind == "dead" and DEAD_OVERSHOOT is not None:
        overshoot = DEAD_OVERSHOOT
    if kind != "dead":
        t_up = FREE_UP
    t_pre = T_PRE if t_pre is None else t_pre
    t_post = T_POST if t_post is None else t_post
    t_down, t_up, t_lift, hold = t_down * slow, t_up * slow, t_lift * slow, hold
    a, b = J_UP, J_CONTACT + overshoot              # aim past the head so the tip arrives with speed
    # time the min-jerk path a -> b crosses the contact angle
    ts = np.linspace(0, t_down, 2001)
    js = np.array([ds.min_jerk(t, 0, t_down, a, b)[0] for t in ts])
    tc = t_pre + ts[np.argmax(js >= J_CONTACT)]
    if kind == "free":
        def ref(t):
            if t < tc:
                return ds.min_jerk(t, t_pre, t_pre + t_down, a, b)
            return ds.min_jerk(t, tc, tc + t_up, J_CONTACT, J_UP)
        T = tc + t_up + t_post
    elif kind == "double":
        # free first hit, a short lift (lift2 rad above the head), a second, smaller down-stroke, then up.
        # Both hits soft (k_free). IOI ~ (t_mid_up + time to re-cross the contact) ~ 0.2 * slow s.
        lift2, ov2, t_mu, t_md = 0.22, 0.08, 0.10 * slow, 0.11 * slow
        jm = J_CONTACT - lift2
        ts2 = np.linspace(0, t_md, 2001)
        js2 = np.array([ds.min_jerk(t, 0, t_md, jm, J_CONTACT + ov2)[0] for t in ts2])
        tc2 = tc + t_mu + ts2[np.argmax(js2 >= J_CONTACT)]

        def ref(t):
            if t < tc:
                return ds.min_jerk(t, t_pre, t_pre + t_down, a, b)
            if t < tc + t_mu:
                return ds.min_jerk(t, tc, tc + t_mu, J_CONTACT, jm)
            if t < tc2:
                return ds.min_jerk(t, tc + t_mu, tc + t_mu + t_md, jm, J_CONTACT + ov2)
            return ds.min_jerk(t, tc2, tc2 + t_up, J_CONTACT, J_UP)
        T = tc2 + t_up + t_post
    else:
        jp = J_CONTACT + press

        def ref(t):
            if t < tc:
                return ds.min_jerk(t, t_pre, t_pre + t_down, a, b)
            if t < tc + 0.05:                        # settle onto the press angle
                return ds.min_jerk(t, tc, tc + 0.05, J_CONTACT, jp)
            if t < tc + hold:
                return jp, 0.0, 0.0
            return ds.min_jerk(t, tc + hold, tc + hold + t_lift, jp, J_UP)
        T = tc + hold + t_lift + t_post
    return ref, T, tc


def joint_ref(kind, slow, press, hold, mir):
    """Full 7-joint reference (mirrored for the arm) and the wrist stiffness k(t)."""
    jref, T, tc = plan(kind, slow, press, hold)
    w, sg = ds.WRIST, ds.WRIST_DOWN

    def ref(t):
        j, dj, ddj = jref(t)
        qd, dqd, ddqd = ds.POSE.copy(), np.zeros(7), np.zeros(7)
        qd[w], dqd[w], ddqd[w] = ds.POSE[w] + sg * j, sg * dj, sg * ddj
        return qd * mir, dqd * mir, ddqd * mir
    return ref, T, tc


def run_stroke(s2, arm, model, ref, T, tc, kp, kd, kp1, kd1, use_ff, log, tag, dq_max, soft_late, soft_win):
    """stiff downswing, soft from 40 ms before contact (soft_late), stiff again soft_win s after contact."""
    if not soft_late:
        return s2.track(arm, model, ref, T, kp, kd, use_ff, log, tag, dq_max=dq_max)
    t1 = tc - 0.04
    t2 = tc + soft_win if soft_win > 0 else T
    s2.track(arm, model, ref, t1, kp1, kd1, use_ff, log, tag, dq_max=dq_max)
    s2.track(arm, model, lambda t: ref(t + t1), t2 - t1, kp, kd, use_ff, log, tag, dq_max=dq_max)
    if t2 < T:
        s2.track(arm, model, lambda t: ref(t + t2), T - t2, kp1, kd1, use_ff, log, tag, dq_max=dq_max)


def wrist_gains(k):
    """Real-arm gains: default everywhere, J7 scaled by k like sim2real.real_gains (kd ~ sqrt)."""
    kp, kd = KP[:7].copy(), KD[:7].copy()
    frac = 0.08 + float(np.clip(k, 0, 1)) * 0.92
    kp[ds.WRIST] *= frac
    kd[ds.WRIST] *= np.sqrt(frac)
    return kp, kd


def dry(a):
    """Same references in MuJoCo (pad at the contact pose, only J7 scaled), plot tip height."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = ds.build()
    ds.STRIKE = [ds.WRIST]                           # sim gains(): scale only the wrist, like wrist_gains()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cols = {"free": "#2a78d6", "dead": "#eb6834", "double": "#3a9e5f"}
    for kind in dict.fromkeys(a.seq.split(",")):
        col, k = cols[kind], (1.0 if kind == "dead" else a.k_free)
        ref, T, tc = joint_ref(kind, a.slow, a.press, a.hold, np.ones(7))
        r, _ = ds.simulate(m, ref, T, lambda t, k=k: k)
        met = ds.metrics(r)
        t = r["t"] - tc
        ax.plot(t, r["tip_z"] * 1000, color=col, lw=2, label=f"{kind} (J7 k={k:g})")
        after = (t > 0.05) & (t < 0.30)
        print(f"{kind}: hit {met.get('hit')}, peak force {met.get('peak_force_N', 0):.1f} N, contacts in 300 ms "
              f"{met.get('n_contacts_300ms', 0)}, tip 50-300 ms after contact: max {r['tip_z'][after].max() * 1000:.0f} mm, "
              f"mean {r['tip_z'][after].mean() * 1000:.0f} mm, J7 max |tau| {np.abs(r['tau'][:, ds.WRIST]).max():.2f} N·m")
        on = r["tip_z"] < 0.002
        onsets = t[1:][on[1:] & ~on[:-1]]
        hits = [x for i, x in enumerate(onsets) if i == 0 or x - onsets[i - 1] > 0.04]
        print(f"   distinct touches (>40 ms apart) at {', '.join(f'{x * 1000:+.0f}' for x in hits)} ms")
    ax.axhline(0, color="#888", lw=1)
    ax.set_xlabel("time from planned contact (s)")
    ax.set_ylabel("tip above head (mm)")
    ax.set_title(f"MuJoCo dry run, slow {a.slow:g}")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    out = ROOT / "data" / "robot" / "demo_free_dead_dry.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"plot: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="can_left")
    ap.add_argument("--side", default="left", choices=["left", "right"])
    ap.add_argument("--fd", action="store_true")
    ap.add_argument("--slow", type=float, default=3.0, help="time-stretch of the swings (>= 1.5)")
    ap.add_argument("--n", type=int, default=3, help="repeats of --seq")
    ap.add_argument("--seq", default="free,dead,double", help="stroke kinds in order, from free / dead / double")
    ap.add_argument("--k-free", type=float, default=0.15, help="J7 stiffness k during a free stroke")
    ap.add_argument("--press", type=float, default=0.03, help="dead: rad below the contact angle (0.03 ~ 7 mm)")
    ap.add_argument("--hold", type=float, default=0.5, help="dead: seconds held on the head")
    ap.add_argument("--pause", type=float, default=1.5, help="seconds between strokes, at the start pose")
    ap.add_argument("--move-time", type=float, default=6.0)
    ap.add_argument("--midi", action="store_true")
    ap.add_argument("--no-ff", action="store_true")
    ap.add_argument("--dry", action="store_true", help="MuJoCo only, no robot")
    ap.add_argument("--teach", choices=["contact", "up"],
                    help="motors OFF: save the current pose as the taught contact pose (tip resting on the head) "
                         "or as a tip-lifted pose (gives the J7 tip-down sign) -> data/robot/demo_taught_<side>.json")
    ap.add_argument("--taught", action="store_true",
                    help="use the taught poses instead of the model POSE (any gripper / stick mount; no rest check, "
                         "no feedforward). Every stroke is J7 about the taught contact angle, others hold the pose")
    ap.add_argument("--lift", type=float, default=None,
                    help="with --taught: wrist lift above the head in deg (default 37 = model stroke)")
    ap.add_argument("--elbow", type=float, default=0.0,
                    help="with --taught: J4 rises this many deg with the stick and drops ~60 ms (x slow) ahead of the "
                         "wrist (whip). + = forearm up (sign inferred from the gravity sag of J4)")
    ap.add_argument("--overshoot", type=float, default=None,
                    help="with --taught: rad the planned downswing aims past the head (default 0.12; more = the tip "
                         "arrives faster, louder)")
    ap.add_argument("--soft-win", type=float, default=0.0,
                    help="free / double with --soft-late: wrist soft only until this many s after contact, then stiff "
                         "again for the lift (0 = soft for the whole up-stroke)")
    ap.add_argument("--dead-overshoot", type=float, default=None, help="dead stroke's own --overshoot (rad)")
    ap.add_argument("--dead-kd", type=float, default=1.0, help="dead: J7 damping x this (absorbs the bounce; <= 3)")
    ap.add_argument("--free-up", type=float, default=0.30, help="free up-stroke time (x slow)")
    ap.add_argument("--soft-late", action="store_true",
                    help="free / double: wrist stays stiff on the downswing and softens 40 ms before contact")
    ap.add_argument("--emg-udp", type=int, default=0,
                    help="with --taught: continuous strokes, type chosen by the stiffness k streamed on this UDP port "
                         "('t,k,cci', robot/emg_sim_stream.py or scripts/live_stiffness.py --udp): k > 0.6 dead, "
                         "k < 0.4 free (hysteresis); the free stroke's wrist k at contact follows k")
    ap.add_argument("--dur", type=float, default=40.0, help="--emg-udp: seconds of drumming")
    ap.add_argument("--place", type=float, default=0.0,
                    help="with --taught: only go to the taught contact pose, hold it this many s (place the pad), back")
    a = ap.parse_args()
    if a.slow < 1.5:
        ap.error("--slow below 1.5 is not allowed in this demo")
    if a.press > 0.06:
        ap.error("--press above 0.06 rad (~15 mm at the tip) is not allowed")

    if not set(a.seq.split(",")) <= {"free", "dead", "double"}:
        ap.error("--seq: only free, dead, double")
    ds.use_model("od", a.side if not a.dry else "right")
    if a.dry:
        return dry(a)

    taught_file = s2.OUT / f"demo_taught_{a.side}.json"
    if a.teach:
        arm = Arm(a.can, a.fd, gripper=False)
        arm.refresh()
        q, _, _, tm, tr = arm.state()
        if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
            raise SystemExit("some motor does not reply")
        T = json.loads(taught_file.read_text()) if taught_file.exists() else {}
        T[a.teach] = [float(x) for x in q[:7]]
        if "contact" in T and "up" in T:
            d7 = T["contact"][6] - T["up"][6]
            T["down_sign"] = int(np.sign(d7))
            print(f"J7 contact - up = {np.degrees(d7):+.1f} deg -> tip-down sign {T['down_sign']:+d}")
            if abs(np.degrees(d7)) < 10:
                print("WARNING: up pose less than 10 deg from contact in J7; teach `up` again with the tip clearly lifted")
        taught_file.write_text(json.dumps(T, indent=1))
        print(f"saved {a.teach}:", " ".join(f"{NAMES[i]} {np.degrees(q[i]):+6.1f}" for i in range(7)), "->", taught_file)
        return
    if a.taught:
        T = json.loads(taught_file.read_text())
        if "down_sign" not in T:
            raise SystemExit("teach both `contact` and `up` first")
        qc_t, sg_t = np.array(T["contact"]), T["down_sign"]
        if a.lift is not None:
            if not 20 <= a.lift <= 55:
                ap.error("--lift must be 20..55 deg")
            globals()["J_UP"] = J_CONTACT - np.radians(a.lift)
        if not 0 <= a.elbow <= 12:
            ap.error("--elbow must be 0..12 deg")
        globals()["FREE_UP"] = a.free_up
        if a.dead_overshoot is not None:
            globals()["DEAD_OVERSHOOT"] = a.dead_overshoot
        if a.overshoot is not None:
            if not 0.05 <= a.overshoot <= 0.35:
                ap.error("--overshoot must be 0.05..0.35 rad")
            globals()["OVERSHOOT"] = a.overshoot
        if a.emg_udp:
            globals()["T_PRE"], globals()["T_POST"] = 0.08, 0.10
            a.pause = min(a.pause, 0.15)
        amp, e4, lead = J_CONTACT - J_UP, np.radians(a.elbow), 0.06 * a.slow

        def joint_ref_t(kind, slow, press, hold, _mir):
            jref, Tt, tc = plan(kind, slow, press, hold)

            def ref(t):
                j, dj, ddj = jref(t)
                qd, dqd, ddqd = qc_t.copy(), np.zeros(7), np.zeros(7)
                qd[6], dqd[6], ddqd[6] = qc_t[6] + sg_t * (j - J_CONTACT), sg_t * dj, sg_t * ddj
                if e4:
                    jl, djl, ddjl = jref(min(t + lead, Tt))
                    u = np.clip((J_CONTACT - jl) / amp, 0, 1.2)
                    qd[3] += e4 * u
                    dqd[3], ddqd[3] = -e4 * djl / amp, -e4 * ddjl / amp
                return qd, dqd, ddqd
            return ref, Tt, tc
        globals()["joint_ref"] = joint_ref_t
        a.no_ff = True
        ds.WRIST = 6

    mir = s2.MIRROR[a.side]
    start = ds.POSE.copy()
    start[ds.WRIST] = ds.POSE[ds.WRIST] + ds.WRIST_DOWN * J_UP
    start = start * mir
    if a.taught:
        start = qc_t.copy()
        start[6] = qc_t[6] + sg_t * (J_UP - J_CONTACT)
        start[3] += e4
    check = s2.OUT / f"gravity_check_od_{a.side}.json"
    use_ff = (not a.no_ff) and check.exists() and json.load(open(check))["all_signs_ok"]
    model = s2.Model()
    if use_ff:
        model.calibrate(check)
    print(f"gravity feedforward: {'ON' if use_ff else 'OFF (no passed gravity_check_od_' + a.side + '.json)'}")

    arm = Arm(a.can, a.fd, gripper=False)
    arm.refresh()
    q_rest, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
        raise SystemExit("some motor does not reply; run arm_bringup.py read first")
    q_rest = q_rest[:7].copy()
    if a.taught:
        far = np.degrees(np.abs(q_rest - start)).max()
        print(f"taught mode: largest joint move rest -> start {far:.0f} deg; J7 start {np.degrees(start[6]):+.1f}, "
              f"contact {np.degrees(qc_t[6]):+.1f} deg")
        if far > 100:
            raise SystemExit("rest pose more than 100 deg from the start pose on some joint")
    elif np.abs(np.degrees(q_rest)).max() > 25:
        raise SystemExit("the arm does not rest near zero (max |q| > 25 deg): check --can and the joints")

    seq = [k for _ in range(a.n) for k in a.seq.split(",")]
    if a.emg_udp:
        if not a.taught:
            ap.error("--emg-udp needs --taught")
        seq = ["free", "dead"]
        listener = s2.KListener(a.emg_udp)
        t_w = time.monotonic()
        while listener.k() is None:
            if time.monotonic() - t_w > 5:
                raise SystemExit(f"no k on udp {a.emg_udp}: start robot/emg_sim_stream.py first")
            time.sleep(0.1)
    refs = {k: joint_ref(k, a.slow, a.press, a.hold, mir) for k in set(seq)}
    dq_max = 3.0 + 1.5 * max(np.abs(r(t)[1]).max() for r, T, _ in refs.values() for t in np.linspace(0, T, 400))
    kp1, kd1 = wrist_gains(1.0)
    s2.OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = s2.OUT / f"{stamp}_demo_free_dead.csv"
    f = open(path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "t"] + [f"{p}_{n}" for p in ("qcmd", "q", "dq", "tau", "ff") for n in NAMES[:7]] + ["tmos_max"])
    midi = s2.start_midi() if a.midi else None
    starts = []
    hold_start = lambda t: (start, np.zeros(7), np.zeros(7))   # noqa: E731
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    try:
        s2.track(arm, model, lambda t: (q_rest, np.zeros(7), np.zeros(7)), 1.5, kp1 * 0.3, kd1, False, log, "ramp")
        s2.track(arm, model, s2.move_ref(q_rest, start, a.move_time), a.move_time, kp1, kd1, use_ff, log, "go")
        s2.track(arm, model, hold_start, 1.5, kp1, kd1, use_ff, log, "hold")
        if a.taught and not a.place:
            # measured gravity compensation: hold J7 at a few angles (stiff), tau = what the motor needs there.
            # J1-J6: their holding torque at the start pose (constant). Up and down passes average out friction.
            # 4 angles from the start angle to 1/3 of the way to contact (stays clear of the head)
            gq = list(start[6] + (qc_t[6] - start[6]) * np.array([0.0, 0.22, 0.44, 0.66]))
            pts, qprev = [], start.copy()
            for g in gq + gq[::-1][1:]:
                tgt = start.copy()
                tgt[6] = g
                s2.track(arm, model, s2.move_ref(qprev, tgt, 0.8), 0.8, kp1, kd1, False, log, "gsweep")
                rows = s2.track(arm, model, lambda t, x=tgt: (x, np.zeros(7), np.zeros(7)), 1.0, kp1, kd1, False,
                                log, "gsweep")
                r = np.array([x[2:2 + 7 * 4] for x in rows[len(rows) // 2:]], dtype=float)
                pts.append((r[:, 7 + 6].mean(), r[:, 21 + 6].mean(), r[:, 21:27].mean(0)))
                qprev = tgt
            qg = np.array([p[0] for p in pts])
            tg = np.array([p[1] for p in pts])
            cg = np.polyfit(qg, tg, 1)
            tau16 = np.mean([p[2] for p in pts], axis=0)
            print("gravity sweep J7 (deg, N m):", " ".join(f"{np.degrees(x):+.0f}:{y:+.2f}" for x, y in zip(qg, tg)),
                  f"| fit tau = {cg[0]:+.2f}*q {cg[1]:+.2f}; J1-J6 hold tau", np.round(tau16, 2))

            class GModel:
                def tau(self, qd, dqd, ddqd):
                    ff = np.zeros(7)
                    ff[:6] = tau16
                    ff[6] = np.polyval(cg, qd[6])
                    return ff
            model, use_ff = GModel(), True
            s2.track(arm, model, s2.move_ref(qprev, start, 0.8), 0.8, kp1, kd1, True, log, "gsweep")
            s2.track(arm, model, hold_start, 1.0, kp1, kd1, True, log, "hold")
        if a.place:
            hold_c = lambda t: (qc_t, np.zeros(7), np.zeros(7))   # noqa: E731
            s2.track(arm, model, s2.move_ref(start, qc_t, 3.0), 3.0, kp1, kd1, False, log, "to_contact")
            print(f"holding the taught contact pose {a.place:g} s: place the pad under the tip now")
            s2.track(arm, model, hold_c, a.place, kp1, kd1, False, log, "place")
            s2.track(arm, model, s2.move_ref(qc_t, start, 3.0), 3.0, kp1, kd1, False, log, "from_contact")
            seq = []
        if a.emg_udp:
            seq, mode, t_end, i = [], "free", time.monotonic() + a.dur, 0
            print(f"EMG mode: {a.dur:g} s of strokes, k from udp {a.emg_udp}")
        for i, kind in enumerate(seq):
            ref, T, tc = refs[kind]
            k = 1.0 if kind == "dead" else a.k_free
            kp, kd = wrist_gains(k)
            if kind == "dead":
                kd[6] *= min(a.dead_kd, 3.0)
            print(f"stroke {i + 1}/{len(seq)}: {kind.upper()}  (J7 k={k:g}, slow {a.slow:g})")
            starts.append((midi[1]() + tc) if midi else 0.0)
            run_stroke(s2, arm, model, ref, T, tc, kp, kd, kp1, kd1, use_ff, log, f"{kind}{i + 1}", dq_max,
                       a.soft_late and kind != "dead", a.soft_win)
            s2.track(arm, model, hold_start, a.pause, kp1, kd1, use_ff, log, "pause")
        while a.emg_udp and time.monotonic() < t_end:
            kv = listener.k()
            if kv is None:
                print("  no k (stream stopped?) -> holding")
                s2.track(arm, model, hold_start, 0.5, kp1, kd1, use_ff, log, "wait")
                continue
            mode = "dead" if kv > 0.6 else ("free" if kv < 0.4 else mode)
            i += 1
            ref, T, tc = refs[mode]
            kw = 1.0 if mode == "dead" else float(np.clip(0.08 + 0.5 * kv, 0.08, 0.3))
            kp, kd = wrist_gains(kw)
            if mode == "dead":
                kd[6] *= min(a.dead_kd, 3.0)
            print(f"stroke {i}: k {kv:.2f} -> {mode.upper()}  (wrist k {kw:.2f})")
            run_stroke(s2, arm, model, ref, T, tc, kp, kd, kp1, kd1, use_ff, log, f"{mode}{i}", dq_max,
                       a.soft_late and mode == "free", a.soft_win)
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
    if midi:
        q, _, stream = midi
        time.sleep(0.3)
        stream.close()
        hits = []
        while not q.empty():
            item = q.get()
            if item[0] == "midi" and item[2] == "note_on" and item[4] > 0:
                hits.append((item[1], item[4]))
        print("\nDED-70 hits per stroke (time after planned contact, velocity):")
        for i, (kind, t0) in enumerate(zip(seq, starts)):
            mine = [(t - t0, v) for t, v in hits if -0.15 < t - t0 < 0.6]
            print(f"  {i + 1:2d} {kind:4s}: " + (", ".join(f"{dt * 1000:+.0f} ms v{v}" for dt, v in mine) or "no hit"))


if __name__ == "__main__":
    main()
