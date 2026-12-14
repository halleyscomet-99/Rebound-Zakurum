"""Stroke lab on the real kit: which commands give a FREE, DEAD, DOUBLE and BUZZ stroke (2026-12-10). One arm, one
piece, the V11.2 grip as it is now (J8 motor NOT driven: the cam holds its current clamp).

Strokes are J7-only around the piece's contact pose (J1-J6 hold it), built on robot/demo_free_dead.py's references:
  free    swing past the head, turn back up at contact; J7 soft (k) from 40 ms before to soft_win after contact
  dead    swing down, settle `press` rad below contact, hold `hold` s stiff (kd x dead_kd), lift slowly
  double  free hit, short lift, second smaller hit, up
  buzz    swing down, press `press` rad below contact and hold with a MEDIUM / soft J7 (k, kd x kd_mul): the stick
          + rocker + pad chatter by themselves
  buzzv   as buzz, plus a small J7 vibration (amp rad at freq Hz) while held: an actuated buzz
Every stroke is scored with the DED-70 (MIDI note count, velocities, inter-onset times in the window) and the RealSense
video is recorded alongside (robot/rs_record.py) for the stick motion.

  python robot/stroke_lab.py plan  --side right --piece tom2          # twin only: contact pose, path, grid
  python robot/stroke_lab.py run   --side right --piece tom2 --grid A # real robot (live_view open, user present)
  python robot/stroke_lab.py run   ... --grid tap                     # only the contact calibration taps
Grids: GRIDS below. Contact calibration (always first): gentle free taps; no note -> contact 2 deg deeper; a note
early / late -> the contact angle is moved by the J7 speed x the time error; until 2 taps land within 20 ms.
Out: data/robot/stroke_lab/<stamp>_{log.csv, strokes.csv, summary.json}
Ctrl-C: damping 1.5 s, then motors off.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import os  # noqa: E402
os.environ.setdefault("KIT_STICK", "cad")
os.environ.setdefault("KIT_STICK_CAL", "1")
import demo_free_dead as dfd  # noqa: E402  (imports sim2real, drum_sim)
import sim2real as s2  # noqa: E402
import drum_sim as ds  # noqa: E402
from arm_bringup import KD_DAMP, NAMES, Arm  # noqa: E402

ds.WRIST = 6                 # dfd.wrist_gains scales this joint (J7 in the 7-joint arm vector)

OUT = ROOT / "data/robot/stroke_lab"
POSES = ROOT / "analysis/report/showcase/natural_poses_20261210.json"   # natural poses on the measured kit (sim J7)
CAN = {"right": "can_right", "left": "can_left"}
LIFT_DEG = 37.0              # start height: J7 this far above contact (demo_free_dead J_UP - J_CONTACT)
PRE_LIFT_DEG = 60.0          # approach pose: J7 this far above contact (the stick clear of the kit)
SEG_DEG_S = 20.0             # approach speed (largest joint)

# trial grids: (kind, n, params)
GRIDS = {
    "tap": [],
    "A": [("free", 2, dict(k=0.08)), ("free", 2, dict(k=0.15)), ("free", 2, dict(k=0.3)),
          ("dead", 2, dict(press=0.01, hold=0.4, dead_kd=1.0)), ("dead", 2, dict(press=0.03, hold=0.4, dead_kd=3.0)),
          ("double", 3, dict(k=0.15)),
          ("buzz", 2, dict(press=0.03, hold=0.35, k=0.3, kd_mul=0.5)),
          ("buzz", 2, dict(press=0.05, hold=0.35, k=0.6, kd_mul=0.5)),
          ("buzzv", 2, dict(press=0.03, hold=0.35, k=1.0, amp=0.03, freq=18.0)),
          ("buzzv", 2, dict(press=0.03, hold=0.35, k=1.0, amp=0.05, freq=14.0))],
}
DEF = dict(k=0.15, press=0.02, hold=0.4, dead_kd=1.0, kd_mul=1.0, amp=0.0, freq=0.0, soft_win=0.06)


def twin():
    import stick_calib as sc
    g = sc.guard()
    g.kit_margin = 0.06                # the approach ends just above the piece (stick_calib: 0.20 m for free air)
    return sc, g


def tip7(g, s, q):
    import mujoco
    C = json.loads((ROOT / "data/robot/stick_calib.json").read_text())
    g.set({s: q})
    mujoco.mj_kinematics(g.m, g.d)
    b = g.m.body(f"openarm_{s}_link7").id
    return g.d.xmat[b].reshape(3, 3) @ np.array(C[s]["tip_link7"]) + g.d.xpos[b]


def contact_pose(g, s, piece, natural=False):
    """Contact pose (real joint angles) and the J7 sign that lifts the tip: the wrist-stroke pose of
    robot/stroke_lab_pose.py (data/robot/stroke_lab/contact_<side>_<piece>.json: J7 moves the tip along the face
    normal) if present, else the natural pose on the measured kit (sim J7 convention, converted)."""
    f = OUT / f"contact_{s}_{piece}.json"
    if f.exists() and not natural:
        q = np.array(json.loads(f.read_text())["q"], float)
    else:
        q = np.array(json.loads(POSES.read_text())[s][piece]["q"], float)
        q[6] -= g.off[s]
    z0 = tip7(g, s, q)[2]
    qu = q.copy()
    qu[6] += np.radians(5)
    up = 1.0 if tip7(g, s, qu)[2] > z0 else -1.0
    return q, up


def lifted(q, up, deg):
    x = q.copy()
    x[6] += up * np.radians(deg)
    return x


def approach_path(sc, g, s, rest, q_pre, q_other):
    """rest -> q_pre: straight if clear, else an RRT towards q_pre (stick_calib's clearance rules)."""
    disks = sc.kit_disks()
    o = "left" if s == "right" else "right"
    need = min(sc.KIT_GAP, sc.kit_gap(g, s, rest, disks)[0] - 0.01, sc.kit_gap(g, s, q_pre, disks)[0] - 0.01)

    def ok_q(q):
        return (sc.kit_gap(g, s, q, disks)[0] > need and not g.clearance_bad({s: q, o: q_other})
                and not sc.blocking(g, {s: q, o: q_other}))

    def ok_edge(A, B):
        k = max(2, int(np.degrees(np.abs(B - A).max()) / 3) + 1)
        return all(ok_q(A + (B - A) * x) for x in np.linspace(0, 1, k)[1:])
    if not ok_q(q_pre):
        raise SystemExit(f"approach pose not clear (kit gap {sc.kit_gap(g, s, q_pre, disks)})")
    if ok_edge(rest, q_pre):
        return [rest, q_pre], need
    rng = np.random.default_rng(0)
    lo, hi = np.minimum(rest, q_pre) - np.radians(25), np.maximum(rest, q_pre) + np.radians(25)
    N, par = [rest], [-1]
    step = np.radians(12)
    for it in range(4000):
        x = q_pre if rng.random() < 0.2 else rng.uniform(lo, hi)
        i = int(np.argmin(np.abs(np.array(N) - x).max(1)))
        dv = x - N[i]
        q = N[i] + dv * min(1.0, step / max(np.abs(dv).max(), 1e-9))
        if not ok_edge(N[i], q):
            continue
        N.append(q)
        par.append(i)
        if ok_edge(q, q_pre):
            path, k = [q_pre], len(N) - 1
            while k >= 0:
                path.append(N[k])
                k = par[k]
            path = path[::-1]
            sm, i = [path[0]], 0
            while i < len(path) - 1:
                j = len(path) - 1
                while j > i + 1 and not ok_edge(path[i], path[j]):
                    j -= 1
                sm.append(path[j])
                i = j
            return sm, need
    raise SystemExit("no clear approach path found")


def stroke_ref(kind, p, qc, down, slow):
    """-> ref(t) (7 joints), T, tc. J7 only; stroke coordinates of demo_free_dead (J_CONTACT = contact)."""
    base = "dead" if kind in ("buzz", "buzzv") else kind
    jref, T, tc = dfd.plan(base, slow, p["press"], p["hold"])
    amp, w = p["amp"], 2 * np.pi * p["freq"]

    def ref(t):
        j, dj, ddj = jref(t)
        if kind == "buzzv" and tc + 0.05 < t < tc + p["hold"] - 0.03:
            env = min(1.0, (t - tc - 0.05) / 0.03, (tc + p["hold"] - 0.03 - t) / 0.03)
            # vibrate ABOVE the press angle only (never deeper than the press)
            j += -amp * env * 0.5 * (1 - np.cos(w * (t - tc - 0.05)))
            dj += -amp * env * 0.5 * w * np.sin(w * (t - tc - 0.05))
        qd, dqd, ddqd = qc.copy(), np.zeros(7), np.zeros(7)
        qd[6], dqd[6], ddqd[6] = qc[6] + down * (j - dfd.J_CONTACT), down * dj, down * ddj
        return qd, dqd, ddqd
    return ref, T, tc


def gains(kind, p):
    k = p["k"] if kind in ("free", "double", "buzz", "buzzv") else 1.0
    kp, kd = dfd.wrist_gains(k)
    if kind == "dead":
        kd[6] *= min(p["dead_kd"], 3.0)
    if kind in ("buzz", "buzzv"):
        kd[6] *= float(np.clip(p["kd_mul"], 0.3, 3.0))
    return kp, kd


def plan_cmd(a):
    sc, g = twin()
    s = a.side
    qc, up = contact_pose(g, s, a.piece)
    q_start, q_pre = lifted(qc, up, a.lift), lifted(qc, up, PRE_LIFT_DEG)
    disks = sc.kit_disks()
    rest = np.zeros(7)
    other = np.zeros(7)
    g.baseline({s: rest, ("left" if s == "right" else "right"): other})
    path, need = approach_path(sc, g, s, rest, q_pre, other)
    print(f"{s} {a.piece}: contact q (real, deg) {np.degrees(qc).round(1).tolist()}, J7 lift sign {up:+.0f}")
    for name, q in (("contact", qc), ("start", q_start), ("approach", q_pre)):
        print(f"  {name:8s} tip {tip7(g, s, q).round(3)}  kit gap {sc.kit_gap(g, s, q, disks)[0] * 1000:.0f} mm")
    print(f"  approach path rest -> approach: {len(path)} waypoints (kit gap kept >= {need * 1000:.0f} mm)")
    grid = GRIDS[a.grid]
    n = sum(x[1] for x in grid)
    tt = 0.0
    for kind, k, p0 in grid:
        p = {**DEF, **p0}
        _, T, _ = stroke_ref(kind, p, qc, -up, a.slow)
        tt += k * (T + a.pause)
    print(f"grid {a.grid}: {n} strokes, ~{tt:.0f} s of striking (+ approach, gravity sweep, taps)")
    return g, qc, up, path


def run_cmd(a):
    g, qc, up, path = plan_cmd(a)
    s, down = a.side, -up
    if a.slow < 1.5:
        raise SystemExit("--slow below 1.5 is not allowed")
    dfd.J_UP = dfd.J_CONTACT - np.radians(a.lift)
    arm = Arm(CAN[s], a.fd, gripper=False)
    arm.refresh()
    q_rest, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
        raise SystemExit("some motor does not reply; run arm_bringup.py read first")
    q_rest = q_rest[:7].copy()
    if np.degrees(np.abs(q_rest[:5])).max() > 25 or np.degrees(np.abs(q_rest[5:])).max() > 90:
        raise SystemExit(f"the arm is not hanging at rest: q {np.degrees(q_rest).round(0).tolist()} deg")
    print(f"rest q {np.degrees(q_rest).round(1).tolist()} deg")
    sc, g = twin()
    o = "left" if s == "right" else "right"
    g.baseline({s: q_rest, o: np.zeros(7)})
    q_pre = lifted(qc, up, PRE_LIFT_DEG)
    path, _ = approach_path(sc, g, s, q_rest, q_pre, np.zeros(7))
    q_start = lifted(qc, up, a.lift)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    f = open(OUT / f"{stamp}_log.csv", "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "t"] + [f"{p}_{n}" for p in ("qcmd", "q", "dq", "tau", "ff") for n in NAMES[:7]] + ["tmos"])
    cam = None
    if not a.no_video:
        cam = subprocess.Popen([sys.executable, str(ROOT / "robot/rs_record.py"), "--dur", "900"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    midi = s2.start_midi()
    clock = midi[1]
    model = s2.Model()
    kp1, kd1 = dfd.wrist_gains(1.0)
    rows = []
    hold = lambda x: (lambda t: (x, np.zeros(7), np.zeros(7)))   # noqa: E731

    def go(A, B, tag):
        T = max(1.5, np.degrees(np.abs(B - A).max()) / SEG_DEG_S)
        s2.track(arm, model, s2.move_ref(A, B, T), T, kp1, kd1, use_ff[0], log, tag)

    use_ff = [False]
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    contact = qc.copy()
    try:
        s2.track(arm, model, hold(q_rest), 1.5, kp1 * 0.3, kd1, False, log, "ramp")
        for A, B in zip(path[:-1], path[1:]):
            go(A, B, "approach")
        go(q_pre, q_start, "to_start")
        s2.track(arm, model, hold(q_start), 1.0, kp1, kd1, False, log, "hold")
        # gravity: J7 at 4 angles between start and a third of the way to contact, J1-J6 holding torque
        gq = list(q_start[6] + (qc[6] - q_start[6]) * np.array([0.0, 0.22, 0.44, 0.66]))
        pts, qprev = [], q_start.copy()
        for gg in gq + gq[::-1][1:]:
            tgt = q_start.copy()
            tgt[6] = gg
            s2.track(arm, model, s2.move_ref(qprev, tgt, 0.8), 0.8, kp1, kd1, False, log, "gsweep")
            r = s2.track(arm, model, hold(tgt), 1.0, kp1, kd1, False, log, "gsweep")
            r = np.array([x[2:2 + 28] for x in r[len(r) // 2:]], dtype=float)
            pts.append((r[:, 7 + 6].mean(), r[:, 21 + 6].mean(), r[:, 21:27].mean(0)))
            qprev = tgt
        cg = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
        tau16 = np.mean([p[2] for p in pts], axis=0)

        class GModel:
            def tau(self, qd, dqd, ddqd):
                ff = np.zeros(7)
                ff[:6] = tau16
                ff[6] = np.polyval(cg, qd[6])
                return ff
        model = GModel()
        use_ff[0] = True
        s2.track(arm, model, s2.move_ref(qprev, q_start, 0.8), 0.8, kp1, kd1, True, log, "gsweep")

        def stroke(kind, p, tag):
            ref, T, tc = stroke_ref(kind, p, contact, down, a.slow)
            dq_max = 3.0 + 1.5 * max(np.abs(ref(t)[1]).max() for t in np.linspace(0, T, 400))
            kp, kd = gains(kind, p)
            t0 = clock()
            soft = kind in ("free", "double")
            dfd.run_stroke(s2, arm, model, ref, T, tc, kp, kd, kp1, kd1, True, log, tag, dq_max, soft, p["soft_win"])
            s2.track(arm, model, hold(lifted(contact, up, a.lift)), a.pause, kp1, kd1, True, log, "pause")
            return t0 + tc, T, tc

        def notes_since(t_from):
            out = []
            while not midi[0].empty():
                it = midi[0].get()
                if it[0] == "midi" and it[2] == "note_on" and it[4] and it[4] > 0:
                    out.append((it[1], int(it[3]), int(it[4])))
            return [x for x in out if x[0] > t_from - 0.3]

        # contact calibration taps (gentle free strokes)
        tap = {**DEF, "k": 0.15}
        omega = (dfd.J_CONTACT + dfd.OVERSHOOT - dfd.J_UP) / (0.30 * a.slow) * 1.4   # J7 speed near contact (rad/s)
        good = 0
        for i in range(10):
            notes_since(0)
            tcw, T, tc = stroke("free", tap, f"tap{i + 1}")
            time.sleep(0.05)
            hits = [x for x in notes_since(tcw) if -0.25 < x[0] - tcw < 0.4]
            if not hits:
                corr = np.radians(2.0)
                print(f"  tap {i + 1}: no note -> contact {np.degrees(corr):.1f} deg deeper")
            else:
                dt = hits[0][0] - tcw - a.midi_lat
                corr = float(np.clip(dt * omega, -np.radians(3), np.radians(3)))    # early hit -> contact higher
                print(f"  tap {i + 1}: note {hits[0][1]} v{hits[0][2]} at {dt * 1000:+.0f} ms -> move contact "
                      f"{np.degrees(corr):+.1f} deg" + (" (ok)" if abs(dt) < 0.02 else ""))
                good = good + 1 if abs(dt) < 0.02 else 0
                if good >= 2:
                    break
            if abs(np.degrees(contact[6] + down * corr - qc[6])) > 10:
                raise RuntimeError("contact moved more than 10 deg from the twin's estimate: check the kit position")
            contact[6] += down * corr
        print(f"contact J7 {np.degrees(contact[6]):+.1f} deg (twin {np.degrees(qc[6]):+.1f})")
        # the grid
        for kind, n, p0 in GRIDS[a.grid]:
            p = {**DEF, **p0}
            for r in range(n):
                notes_since(0)
                tag = f"{kind}{r + 1}"
                print(f"{kind.upper():6s} {r + 1}/{n} {p0}", flush=True)
                tcw, T, tc = stroke(kind, p, tag)
                time.sleep(0.05)
                win = p["hold"] + 0.5 if kind in ("dead", "buzz", "buzzv") else 0.6
                hits = [x for x in notes_since(tcw) if -0.2 < x[0] - tcw < win]
                dts = [round((h[0] - tcw) * 1000) for h in hits]
                vs = [h[2] for h in hits]
                ioi = list(np.diff(dts).astype(int)) if len(dts) > 1 else []
                print(f"       notes {len(hits)}  t {dts} ms  vel {vs}  ioi {ioi}", flush=True)
                rows.append(dict(kind=kind, rep=r + 1, **p, n_notes=len(hits), t_ms=dts, vel=vs, ioi_ms=ioi))
        q_now = arm.state()[0][:7]
        go(q_now, q_start, "back")
        go(q_start, q_pre, "back")
        for A, B in zip(path[::-1][:-1], path[::-1][1:]):
            go(A, B, "back")
        s2.track(arm, model, hold(q_rest), 1.0, kp1 * 0.3, kd1, False, log, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damping 1.5 s (support the arm), then motors off")
        for _ in range(int(1.5 * 200)):
            arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
            time.sleep(0.005)
    finally:
        arm.oa.disable_all()
        arm.oa.recv_all(2000)
        f.close()
        midi[2].close()
        if cam:
            cam.terminate()
        print("motors disabled")
    with open(OUT / f"{stamp}_strokes.csv", "w", newline="") as fo:
        if rows:
            w = csv.DictWriter(fo, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (OUT / f"{stamp}_summary.json").write_text(json.dumps(dict(
        side=s, piece=a.piece, grid=a.grid, slow=a.slow, lift=a.lift, contact_j7_deg=float(np.degrees(contact[6])),
        twin_contact_j7_deg=float(np.degrees(qc[6])), strokes=rows), indent=1, default=float))
    print("saved", OUT / f"{stamp}_strokes.csv")


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--side", default="right", choices=["right", "left"])
    ap.add_argument("--piece", default="tom2")
    ap.add_argument("--grid", default="A", choices=list(GRIDS))
    ap.add_argument("--slow", type=float, default=2.0)
    ap.add_argument("--lift", type=float, default=LIFT_DEG, help="start height above contact, J7 deg (20..45)")
    ap.add_argument("--pause", type=float, default=1.2)
    ap.add_argument("--midi-lat", type=float, default=0.008, help="DED-70 trigger -> note_on latency (s)")
    ap.add_argument("--fd", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    if not 20 <= a.lift <= 45:
        ap.error("--lift must be 20..45 deg")
    for _, _, p in GRIDS[a.grid]:
        if p.get("press", 0) > 0.06 or p.get("amp", 0) > 0.06:
            ap.error("press / amp above 0.06 rad")
    plan_cmd(a) if a.cmd == "plan" else run_cmd(a)


if __name__ == "__main__":
    main()
