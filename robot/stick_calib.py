"""Calibrate the real stick on one arm with the camera, the robot moving itself (2026-12-10, user: "can you adjust the
poses and record yourself"). Needs a registered camera (data/robot/kitcam/<cam>/handeye.json) that sees the red tape on
the stick tip, and the measured kit (data/robot/kitcam/ded70_layout_measured.yaml) for the guard.

  python robot/stick_calib.py plan  --side left [--n 12]   # twin only: pick + guard-check the poses, no motors
  python robot/stick_calib.py run   --side left [--n 12]   # motors ON: rest -> side path -> poses -> back to rest
  python robot/stick_calib.py run   --side left --hand       # the user holds the arm (motors off) in free air above
                                       # the kit first; the robot works around that pose and returns there, then
                                       # damps and turns the motors off (the user takes the arm down again). Used when
                                       # the drums stand too close to the hanging arm for a safe way out of rest.
  python robot/stick_calib.py solve                          # fit the stick model from all samples

At each pose the arm holds still, the camera finds the red tip tape (colour blob nearest the twin's tip, with depth)
-> a 3-D tip point in the robot frame. Poses: the hanging rest with the upper arm forward, the elbow bent and the wrist
(J5, J6, J7) turned differently each time, the twin's stick kept STICK_KIT_M from every measured kit piece, the tip
above TIP_Z_MIN and inside the image.
Fit (per arm): the stick hangs from a rocker whose axis is parallel to J7 (probe_kit.py): tip = T_link7(q) (a + L (cos th
e1 + sin th e2)); unknowns the axis point a (3), the length L, and th either one per pose ("free": a loose rocker) or
one per arm ("fixed": a J7 offset). Both are reported. Out: data/robot/stick_calib_samples.json, stick_calib.json.
"""
import argparse
import csv
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import kitcam as kc  # noqa: E402
import side_path as sp  # noqa: E402
import twin_guard as tg  # noqa: E402

LAYOUT = ROOT / "data/robot/kitcam/ded70_layout_measured.yaml"
SAMPLES = ROOT / "data/robot/stick_calib_samples.json"
RESULT = ROOT / "data/robot/stick_calib.json"
MIR = {"right": np.ones(7), "left": np.array([-1, -1, -1, 1, -1, -1, -1.0])}
LO = np.radians([-5, 0, -20, 0, -30, -30, -30])         # right-arm convention offsets from rest (left mirrored)
HI = np.radians([20, 20, 20, 50, 30, 30, 30])
SPREAD_HAND = np.radians([8, 8, 12, 12, 30, 30, 30])     # --hand: +- around the held pose
STICK_KIT_M = 0.20       # the twin stick (5-7 cm short of the real one) keeps this far from every kit piece
TIP_Z_MIN = 0.25         # m above the robot base (the cloth / drums below)
KI = np.array([40, 40, 30, 30, 15, 15, 15.0])
FF_MAX = 0.5
HOLD_S, GRAB_N = 1.8, 8
# the measured kit (kit_locate.py): each piece a disk (tag centre, face normal, radius with slack for the tag not
# sitting at the centre); the stick, lengthened by STICK_EXTRA (the real one is 5-7 cm longer than the twin's), must
# keep KIT_GAP from every disk on every pose and along every move
KIT = ROOT / "data/robot/kitcam/kit_measured.json"
R_PIECE = {"hihat": 0.20, "crash": 0.20, "ride": 0.21}
R_PAD, KIT_GAP, STICK_EXTRA, STICK_LEN = 0.13, 0.08, 0.08, 0.40


def kit_disks():
    M = json.loads(KIT.read_text())["pieces"]
    return [(p, np.array(v["centre"]), np.array(v["normal"]) / np.linalg.norm(v["normal"]), R_PIECE.get(p, R_PAD))
            for p, v in M.items()]


def stick_pts(g, s, q):
    tip = tip_twin(g, s, q)
    u = g.kit.stick_u(g.d, s)
    return [tip + u * a for a in np.linspace(STICK_EXTRA, STICK_EXTRA - STICK_LEN, 12)]


def kit_gap(g, s, q, disks):
    """-> (smallest distance of the lengthened stick to any kit disk, piece)."""
    best = (9.0, "")
    for p_ in stick_pts(g, s, q):
        for name, c, n, R in disks:
            v = p_ - c
            h = v @ n
            r = np.linalg.norm(v - h * n)
            dd = float(np.hypot(max(r - R, 0.0), h))
            if dd < best[0]:
                best = (dd, name)
    return best


def move_clear(g, s, A, B, disks):
    span = np.degrees(np.abs(B - A).max())
    return all(kit_gap(g, s, A + (B - A) * x, disks)[0] > KIT_GAP
               for x in np.linspace(0, 1, max(2, int(span / 3) + 1)))


def guard(other_q=None):
    g = tg.Guard(layout=LAYOUT)
    g.kit_margin = STICK_KIT_M
    return g


def project(T_wc, K, P):
    p = np.linalg.inv(T_wc)
    pc = p[:3, :3] @ P + p[:3, 3]
    u = K @ pc
    return u[:2] / u[2], pc[2]


def blocking(g, qs):
    """Contacts worse than at the baseline (rest) pose, the kit included (the stick must not touch it here)."""
    return [c for c in g.contacts(qs) if c[0] == "kit" or c[3] > g.known.get((c[1], c[2]), -1e9) + tg.WORSE]


def tip_twin(g, s, q):
    g.set({s: q})
    mujoco.mj_kinematics(g.m, g.d)
    return g.d.site_xpos[g.kit.tip[s]].copy()


def rrt_out(g, s, rest, q_other, disks, T_wc, K, iters=3000, seed=0):
    """Joint-space RRT from the hanging rest to a hub pose in free air (tip >= 0.40 m high, the lengthened stick
    >= 12 cm from the kit, tip in the image). Edges: every 3 deg guard-clear (armour, other arm, no worse than at rest)
    and the lengthened stick >= KIT_GAP from every kit disk. -> waypoint list (shortcut-smoothed) or None."""
    o = "left" if s == "right" else "right"
    rng = np.random.default_rng(seed)
    lo = rest + np.minimum(MIR[s] * np.radians([-15, -5, -30, -5, -40, -40, -60]),
                           MIR[s] * np.radians([40, 35, 30, 80, 40, 40, 60]))
    hi = rest + np.maximum(MIR[s] * np.radians([-15, -5, -30, -5, -40, -40, -60]),
                           MIR[s] * np.radians([40, 35, 30, 80, 40, 40, 60]))
    gap0 = kit_gap(g, s, rest, disks)[0]
    need = min(KIT_GAP, gap0 - 0.01)

    def ok_q(q):
        return (kit_gap(g, s, q, disks)[0] > need and not g.clearance_bad({s: q, o: q_other})
                and not blocking(g, {s: q, o: q_other}))

    def ok_edge(A, B):
        k = max(2, int(np.degrees(np.abs(B - A).max()) / 3) + 1)
        return all(ok_q(A + (B - A) * x) for x in np.linspace(0, 1, k)[1:])

    def goal(q):
        P = tip_twin(g, s, q)
        if P[2] < 0.40 or kit_gap(g, s, q, disks)[0] < 0.12:
            return False
        (u, v), z = project(T_wc, K, P)
        sc_ = 1280 / (2 * K[0, 2])
        return 100 < u * sc_ < 1180 and 80 < v * sc_ < 640 and z > 0.35
    N, par = [rest], [-1]
    step = np.radians(12)
    for it in range(iters):
        x = rng.uniform(lo, hi)
        i = int(np.argmin(np.abs(np.array(N) - x).max(1)))
        d = x - N[i]
        q = N[i] + d * min(1.0, step / max(np.abs(d).max(), 1e-9))
        if not ok_edge(N[i], q):
            continue
        N.append(q)
        par.append(i)
        if goal(q):
            path, k = [], len(N) - 1
            while k >= 0:
                path.append(N[k])
                k = par[k]
            path = path[::-1]
            sm = [path[0]]                       # shortcut smoothing
            i = 0
            while i < len(path) - 1:
                j = len(path) - 1
                while j > i + 1 and not ok_edge(path[i], path[j]):
                    j -= 1
                sm.append(path[j])
                i = j
            print(f"  RRT: free-air hub after {it + 1} samples, {len(N)} nodes, path of {len(sm)} waypoints")
            return sm
    return None


def plan(s, rest, q_other, n, seed=None, hand=False):
    """-> [q] n guard-clear poses around rest + CENTRE, ordered for short moves (first = the centre pose)."""
    T_wc = np.array(json.loads((kc.cam_dir("rs") / "handeye.json").read_text())["T_world_cam"])
    K, _ = kc.intrinsics("rs")
    W, H = 1280, 720
    sc = W / (2 * K[0, 2])                       # intrinsics.json may be at another resolution than the 1280 stream
    g = guard()
    o = "left" if s == "right" else "right"
    g.baseline({s: rest, o: q_other})
    rng = np.random.default_rng(seed)
    disks = kit_disks()
    C = rest if hand else rest + MIR[s] * (LO + HI) / 2
    if hand and kit_gap(g, s, rest, disks)[0] < KIT_GAP:
        raise SystemExit(f"the held pose is {kit_gap(g, s, rest, disks)[0] * 100:.0f} cm from the "
                         f"{kit_gap(g, s, rest, disks)[1]} (lengthened twin stick): hold it higher / further away")
    cand = []
    for _ in range(150 * n):
        q = rest + (MIR[s] * rng.uniform(-1, 1, 7) * SPREAD_HAND if hand else MIR[s] * rng.uniform(LO, HI))
        P = tip_twin(g, s, q)
        if P[2] < TIP_Z_MIN:
            continue
        (u, v), z = project(T_wc, K, P)
        u, v = u * sc, v * sc
        if not (80 < u < W - 80 and 60 < v < H - 60) or z < 0.35:
            continue
        if kit_gap(g, s, q, disks)[0] < KIT_GAP + 0.02:
            continue
        if g.clearance_bad({s: q, o: q_other}) or blocking(g, {s: q, o: q_other}):
            continue
        cand.append((q, P))
    def ok_move(A, B):
        return move_clear(g, s, A, B, disks) and not g.check_path({s: [A, B], o: [q_other] * 2}, "step")
    if hand:                                  # keep only poses with a clear move from and back to the hub
        cand = [c for c in cand if ok_move(C, c[0]) and ok_move(c[0], C)]
    if len(cand) < n:
        raise SystemExit(f"only {len(cand)} clear poses found")
    # diverse: farthest-point on (wrist angles, tip position)
    feat = np.array([np.r_[q[4:] * 0.5, P * 3] for q, P in cand])
    pick = [int(np.argmin(np.abs(np.array([c[0] for c in cand]) - C).max(1)))]
    while len(pick) < n:
        dmin = np.min([np.linalg.norm(feat - feat[i], axis=1) for i in pick], axis=0)
        pick.append(int(np.argmax(dmin)))
    Q = [cand[i][0] for i in pick]
    if hand:
        Q = [C] + Q[1:]
    else:
        C = Q[0]                               # the clear pose nearest the middle of the range: hub of the route
    # order: nearest neighbour from C; every consecutive move guard-checked (else go through C)
    order, hub, left = [Q[0]], [False], Q[1:]
    while left:
        k = int(np.argmin([np.abs(x - order[-1]).max() for x in left]))
        nxt = left.pop(k)
        if ok_move(order[-1], nxt):
            order.append(nxt)
            hub.append(False)
        elif ok_move(order[-1], C) and ok_move(C, nxt):
            order += [C, nxt]
            hub += [True, False]
        else:
            print(f"  dropped a pose: no clear move to it")
    while len(order) > 1 and not ok_move(order[-1], C):
        order.pop()
        hub.pop()
        print("  dropped the last pose: no clear move back to the hub")
    route = [C, C] if hand else sp.waypoints(rest, C, s)
    back = [C, C] if hand else sp.waypoints(C, rest, s)
    for W_ in (route, back):
        for A, B in zip(W_[:-1], W_[1:]):
            if not move_clear(g, s, A, B, disks):
                raise SystemExit("rest <-> hub path comes too close to the kit")
    ok = tg.report(g.check_path({s: route, o: [q_other] * len(route)}, "out"), f"{s} rest -> centre")
    ok &= tg.report(g.check_path({s: back, o: [q_other] * len(back)}, "back"), f"{s} centre -> rest")
    if not ok:
        raise SystemExit("guard: rest <-> centre path blocked")
    for i, q in enumerate(order):
        P = tip_twin(g, s, q)
        gap, nm = kit_gap(g, s, q, disks)
        print(f"  pose {i:2d}{' (hub, no sample)' if hub[i] else ''}: q {np.round(np.degrees(q)).astype(int).tolist()}"
              f"  twin tip {np.round(P, 2)}  long stick {gap * 100:.0f} cm from {nm}")
    return route, order, back, hub


class Cam:
    """RealSense colour + aligned depth, grabbed only on request (want(n)) so the control loop is not disturbed."""

    def __init__(self):
        import pyrealsense2 as rs
        c = kc.CFG["cameras"]["rs"]
        self.pipe, cfg = rs.pipeline(), rs.config()
        if c.get("serial"):
            cfg.enable_device(str(c["serial"]))
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        prof = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]])
        self.n, self.out, self.run = 0, [], True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.run:
            f = self.pipe.wait_for_frames()
            if self.n > 0:
                f = self.align.process(f)
                d = np.asanyarray(f.get_depth_frame().get_data()).astype(float) * self.scale
                d[d == 0] = np.nan
                self.out.append((np.asanyarray(f.get_color_frame().get_data()).copy(), d))
                self.n -= 1

    def want(self, n):
        self.out, self.n = [], n

    def close(self):
        self.run = False
        self.th.join(2)
        self.pipe.stop()


def find_tip(img, depth, K, T_wc, P_twin):
    """Red tape blob nearest the twin tip's pixel (within 150 px) -> (world point, pixel) or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 110, 90), (10, 255, 255)) | cv2.inRange(hsv, (168, 110, 90), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    (u0, v0), _ = project(T_wc, K, P_twin)
    best = None
    for i in range(1, n):
        if st[i, 4] < 30:
            continue
        dpx = np.hypot(cen[i][0] - u0, cen[i][1] - v0)
        ys, xs = np.where(lab == i)
        z = depth[ys, xs]
        z = z[np.isfinite(z)]
        if dpx > 150 or len(z) < 10:
            continue
        zz = float(np.median(z))
        u, v = cen[i]
        W = T_wc[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz]) + T_wc[:3, 3]
        if np.linalg.norm(W - P_twin) > 0.15:
            continue
        if best is None or dpx < best[2]:
            best = (W, (float(u), float(v)), dpx)
    return best


def run(s, n, check_only=False, hand=False):
    import bimanual_play as bp
    from arm_bringup import KD_DAMP
    o = "left" if s == "right" else "right"
    try:
        q_other = np.array(kc.read_arm(o))
    except RuntimeError:
        q_other = np.radians([-8, 6, 1, 24, -4, 26, 53]) * bp.s2.MIRROR[o]
    f = open(bp.s2.OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_stick_calib_{s}.csv", "w", newline="")
    log = csv.writer(f)
    duo = bp.Duo([s], log)
    if hand:
        print(f"Motors are OFF. Hold the {s} arm in free air above the kit: the stick at least 15 cm from every "
              "drum and cymbal, the red tip tape facing the camera. Keep it still and press Enter.", flush=True)
        sys.stdin.readline()
        qa = []
        for _ in range(40):
            duo.arms[s].refresh()
            qa.append(duo.q(s))
            time.sleep(0.02)
        if np.degrees(np.ptp(qa, 0)).max() > 1.5:
            raise SystemExit("the arm was moving: try again")
        rest = np.mean(qa, 0)
        print("held pose q", np.round(np.degrees(rest)).astype(int).tolist(), flush=True)
        route, poses, back, hub = plan(s, rest, q_other, n, hand=True)
    else:
        rest = duo.q(s)
        if np.degrees(np.abs(rest[3])) > 60:
            raise SystemExit("the arm is not hanging at rest (J4 > 60 deg): lower it first")
        T_wc0 = np.array(json.loads((kc.cam_dir("rs") / "handeye.json").read_text())["T_world_cam"])
        g0 = guard()
        g0.baseline({s: rest, ("left" if s == "right" else "right"): q_other})
        W = rrt_out(g0, s, rest, q_other, kit_disks(), T_wc0, kc.intrinsics("rs")[0])
        if W is None:
            raise SystemExit("no clear way out of rest found in the twin")
        _, poses, _, hub = plan(s, W[-1], q_other, n, hand=True)
        route, back = W, W[::-1]
        for q in W:
            print("  way out:", np.round(np.degrees(q)).astype(int).tolist(), flush=True)
    if check_only:
        return print("plan: motors not enabled")
    if hand:
        print("Type  go  + Enter to turn the motors on (keep holding until they take over), anything else quits.",
              flush=True)
        if sys.stdin.readline().strip().lower() != "go":
            return print("quit: motors not enabled")
    T_wc = np.array(json.loads((kc.cam_dir("rs") / "handeye.json").read_text())["T_world_cam"])
    g = guard()
    cam = Cam()
    S = json.loads(SAMPLES.read_text()) if SAMPLES.exists() else []
    arm = duo.arms[s]
    z = np.zeros(7)
    kp1, kd1 = bp.gains(1.0)
    I = np.zeros(7)
    tick = {"t": None}
    lim_ff = FF_MAX * bp.TAU_PEAK[:7]

    def track(qfn, T, tag):
        def fn(_, t):
            qd = qfn(t)
            if tick["t"] != t:
                dt = 0.0 if tick["t"] is None or t < tick["t"] else t - tick["t"]
                I[:] = np.clip(I + KI * (qd - duo.q(s)) * dt, -lim_ff, lim_ff)
            tick["t"] = t
            return qd, z, I.copy(), kp1, kd1
        tick["t"] = None
        duo.run(fn, T, tag)

    def go(A, B, tag, t_min=2.0):
        T = max(t_min, float(np.abs(B - A).max()) / 0.3)
        track(lambda t: A + (B - A) * bp.mj(min(t / T, 1.0)), T, tag)

    def path(W, tag):
        for a_, b_ in zip(W[:-1], W[1:]):
            go(a_, b_, tag)

    got = 0
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    try:
        track(lambda t: rest, 1.0, "ramp")
        path(route, "out")
        prev = poses[0]
        for i, q in enumerate(poses):
            go(prev, q, f"pose {i}")
            prev = q
            if hub[i]:
                continue
            track(lambda t: q, HOLD_S, "settle")
            q_meas = duo.q(s)
            cam.want(GRAB_N)
            t_end = time.monotonic() + 3.0
            while cam.n > 0 and time.monotonic() < t_end:
                track(lambda t: q, 0.2, "grab")
            q_meas = (q_meas + duo.q(s)) / 2
            P_twin = tip_twin(g, s, q_meas)
            hits = [find_tip(img, d, cam.K, T_wc, P_twin) for img, d in cam.out]
            hits = [h for h in hits if h is not None]
            if len(hits) < GRAB_N // 2:
                print(f"pose {i:2d}: tip tape found in {len(hits)}/{len(cam.out)} frames - skipped", flush=True)
                continue
            Pw = np.median([h[0] for h in hits], 0)
            spread = float(np.max(np.linalg.norm(np.array([h[0] for h in hits]) - Pw, axis=1)))
            S.append(dict(side=s, q=q_meas.tolist(), tip=Pw.tolist(), px=np.median([h[1] for h in hits], 0).tolist(),
                          spread_mm=round(spread * 1000, 1), twin_tip=P_twin.tolist(), t=time.strftime("%F %T")))
            SAMPLES.write_text(json.dumps(S, indent=1))
            got += 1
            print(f"pose {i:2d}: real tip {np.round(Pw, 3)}  twin tip {np.round(P_twin, 3)}  "
                  f"diff {np.linalg.norm(Pw - P_twin) * 100:.1f} cm  (spread {spread * 1000:.0f} mm)", flush=True)
        go(prev, poses[0], "to centre")
        path(back, "back")
        if hand:
            track(lambda t: rest, 1.0, "hold")
            print("\nDONE: hold the arm now - damping for 3 s, then the motors turn off.", flush=True)
            for _ in range(600):
                arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
                time.sleep(0.005)
        else:
            track(lambda t: rest, 1.0, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damping 1.5 s (support the arm), then motors off", flush=True)
        for _ in range(300):
            arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
            time.sleep(0.005)
    finally:
        arm.oa.disable_all()
        arm.oa.recv_all(2000)
        cam.close()
        f.close()
    print(f"{s}: {got} samples this run ({sum(x['side'] == s for x in S)} in total)")


def solve():
    from scipy.optimize import least_squares
    S = json.loads(SAMPLES.read_text())
    g = tg.Guard(layout=LAYOUT)
    g.off = {s: 0.0 for s in g.off}             # the J7 offset is the rocker angle here
    m, d = g.m, g.d
    out = {}
    for s in sorted({x["side"] for x in S}):
        X = [x for x in S if x["side"] == s]
        T7 = []
        for x in X:
            g.set({s: np.array(x["q"])})
            mujoco.mj_kinematics(m, d)
            b = m.body(f"openarm_{s}_link7").id
            T7.append((d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy()))
        P = np.array([x["tip"] for x in X])
        j = m.joint(f"openarm_{s}_joint7").id
        zax = m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j])
        e1 = np.cross(zax, [1, 0, 0]) if abs(zax[0]) < 0.9 else np.cross(zax, [0, 1, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(zax, e1)

        def tips(a, L, th):
            return np.array([R @ (a + L * (np.cos(t) * e1 + np.sin(t) * e2)) + p for (R, p), t in zip(T7, th)])
        res = {}
        for kind in ("fixed", "free"):
            nt = 1 if kind == "fixed" else len(X)

            def r(v):
                th = np.full(len(X), v[4]) if kind == "fixed" else v[4:]
                return (tips(v[:3], v[3], th) - P).ravel()
            best = None
            for th0 in np.radians(np.arange(0, 360, 30)):
                v0 = np.r_[0, 0, 0, 0.34, np.full(nt, th0)]
                rr = least_squares(r, v0)
                if best is None or rr.cost < best.cost:
                    best = rr
            err = np.linalg.norm(best.fun.reshape(-1, 3), axis=1)
            th = np.degrees(best.x[4:])
            res[kind] = dict(axis_point_link7=best.x[:3].tolist(), L=float(best.x[3]), theta_deg=th.tolist(),
                             rms_mm=float(np.sqrt((err ** 2).mean()) * 1000), max_mm=float(err.max() * 1000))
            print(f"{s} {kind:5s}: rms {res[kind]['rms_mm']:.1f} mm, max {res[kind]['max_mm']:.1f} mm, L "
                  f"{best.x[3] * 1000:.0f} mm, axis point {np.round(best.x[:3] * 1000)} mm, theta "
                  f"{np.round(th).astype(int).tolist() if kind == 'free' else round(float(th[0]), 1)} deg")
        twin = np.array([x["twin_tip"] for x in X])
        res["twin_minus_real_mean_cm"] = ((twin - P).mean(0) * 100).round(1).tolist()
        print(f"{s}: twin tip - real tip, mean {res['twin_minus_real_mean_cm']} cm over {len(X)} samples")
        out[s] = res
    RESULT.write_text(json.dumps(out, indent=1))
    print("saved", RESULT)


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=["plan", "run", "solve"])
    ap.add_argument("--side", choices=["left", "right"])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--hand", action="store_true", help="start from a pose the user holds in free air (see above)")
    a = ap.parse_args()
    if a.cmd == "solve":
        return solve()
    if not a.side:
        raise SystemExit("--side")
    run(a.side, a.n, check_only=a.cmd == "plan", hand=a.hand)


if __name__ == "__main__":
    main()
