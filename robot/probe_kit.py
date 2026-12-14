"""Measure where the real kit pieces are with the arm as a probe (2026-12-09, user: "my teaching only says the stick tip
touched the tag; it does not mean the robot has to play with the pose I showed"). Motors OFF.

Record: for each piece the user holds the arm so the stick TIP touches the tag centre, still, Enter -> joint angles.
Each piece is touched N times (default 4) with the wrist / forearm turned DIFFERENTLY each time (not only the stick
rotated about the wrist), plus optionally two touches off the centre (for the face tilt).

Solve: the stick hangs from a rocker whose axis is parallel to J7, so a touch fixes the tip only up to the rocker
angle. Per touch i: tip_i = T_link7(q_i) (a + L (cos th_i e1 + sin th_i e2)); unknowns: the touched point of each piece,
th_i per touch, and per arm the rocker axis point a (in link7, 2-D across the axis + along it) and the length L.
Least squares over all touches -> piece centres (+ face normals when off-centre touches exist) and the stick model.

  python robot/probe_kit.py record --pieces snare:left,crash:left,tom1:right,... [--n 3] [--plane]
  python robot/probe_kit.py solve      -> data/robot/probe_result.json, data/robot/kitcam/ded70_layout_probed.yaml
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
OUT = ROOT / "data/robot/probe_touches.json"
RES = ROOT / "data/robot/probe_result.json"
STILL_DEG, STILL_S = 1.0, 0.6
DEFAULT = "snare:left,crash:left,tom1:right,tom2:right,tom3:right,ride:right"
OFF_CENTRE = {"towards the robot's left, 6 cm from the centre": "c_left",
              "away from the robot, 6 cm from the centre": "c_far"}


def wait_still(arm):
    """Enter pressed -> wait until the arm is still (all joints within STILL_DEG over STILL_S) -> q."""
    buf = []
    while True:
        arm.refresh()
        q = arm.state()[0][:7].copy()
        buf = [(time.monotonic(), q)] + [b for b in buf if time.monotonic() - b[0] < STILL_S]
        if len(buf) > 5 and np.degrees(np.ptp([b[1] for b in buf], 0)).max() < STILL_DEG \
                and buf[0][0] - buf[-1][0] > 0.8 * STILL_S:
            return q
        time.sleep(0.02)


def record(a):
    from arm_bringup import Arm
    arms = {}
    S = json.loads(OUT.read_text()) if OUT.exists() else []
    steps = []
    for item in a.pieces.split(","):
        p, s = item.split(":")
        for k in range(a.n):
            steps.append((p, s, "centre", f"tip on the {p} tag CENTRE, touch {k + 1}/{a.n}"
                          + ("" if k == 0 else " - wrist / forearm turned differently from the last touch")))
        if a.plane:
            for where, key in OFF_CENTRE.items():
                steps.append((p, s, key, f"tip on the {p} face {where}"))
    print(f"{len(steps)} touches. Motors stay OFF. At each step hold the arm so the stick tip just touches the point "
          "(do not push), then press Enter and keep still for a moment. 's' + Enter = skip, 'q' + Enter = quit.",
          flush=True)
    for i, (p, s, kind, text) in enumerate(steps):
        if s not in arms:
            arms[s] = Arm({"right": "can_right", "left": "can_left"}[s], False, gripper=False)
        print(f"\n[{i + 1}/{len(steps)}] {s.upper()} arm: {text}", flush=True)
        line = sys.stdin.readline().strip().lower()
        if line == "q":
            break
        if line == "s":
            continue
        q = wait_still(arms[s])
        S.append(dict(piece=p, side=s, kind=kind, q=q.tolist(), t=time.strftime("%F %T")))
        OUT.write_text(json.dumps(S, indent=1))
        print(f"  recorded q {np.round(np.degrees(q)).astype(int).tolist()} deg", flush=True)
    print(f"saved {len(S)} touches in {OUT}")


def solve(a):
    import mujoco
    from scipy.optimize import least_squares
    import twin_guard as tg
    S = json.loads(OUT.read_text())
    g = tg.Guard()
    g.off = {s: 0.0 for s in g.off}             # the J7 offset is a rocker angle here (parallel axes)
    m, d = g.m, g.d
    T7 = []
    for x in S:
        g.set({x["side"]: np.array(x["q"])})
        mujoco.mj_kinematics(m, d)
        b = m.body(f"openarm_{x['side']}_link7").id
        T7.append((d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy()))
    sides = sorted({x["side"] for x in S})
    ax = {}
    for s in sides:
        j = m.joint(f"openarm_{s}_joint7").id
        z = m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j])
        e1 = np.cross(z, [1, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1, 0])
        e1 /= np.linalg.norm(e1)
        ax[s] = (z, e1, np.cross(z, e1))
    points = sorted({(x["piece"], x["kind"]) for x in S})
    ip = {k: i for i, k in enumerate(points)}
    n_p, n_t = len(points), len(S)
    L0 = a.L

    def unpack(v):
        P = v[:3 * n_p].reshape(n_p, 3)
        th = v[3 * n_p:3 * n_p + n_t]
        rest = v[3 * n_p + n_t:]
        A = {s: rest[4 * i:4 * i + 4] for i, s in enumerate(sides)}     # (u1, u2 across, w along the axis, L)
        return P, th, A

    def tip(i, th, A):
        x = S[i]
        z, e1, e2 = ax[x["side"]]
        u1, u2, w, L = A[x["side"]]
        p7 = u1 * e1 + u2 * e2 + w * z + L * (np.cos(th) * e1 + np.sin(th) * e2)
        R, t = T7[i]
        return R @ p7 + t

    def res(v):
        P, th, A = unpack(v)
        r = [tip(i, th[i], A) - P[ip[(x["piece"], x["kind"])]] for i, x in enumerate(S)]
        r += [[0.3 * (A[s][3] - L0)] for s in sides]                 # weak prior on the measured stick length
        return np.concatenate(r)
    # init: rocker at the link7 origin, tip along e1 rotated by the sim's typical angle; points from that guess
    best = None
    for th0 in np.radians(np.arange(0, 360, 30)):
        A0 = {s: np.array([0, 0, 0, L0]) for s in sides}
        P0 = np.zeros((n_p, 3))
        cnt = np.zeros(n_p)
        for i, x in enumerate(S):
            k = ip[(x["piece"], x["kind"])]
            P0[k] += tip(i, th0, A0)
            cnt[k] += 1
        P0 /= cnt[:, None]
        v0 = np.r_[P0.ravel(), np.full(n_t, th0), np.concatenate([A0[s] for s in sides])]
        r = least_squares(res, v0)
        if best is None or r.cost < best.cost:
            best = r
    P, th, A = unpack(best.x)
    err = np.array([np.linalg.norm(tip(i, th[i], A) - P[ip[(x["piece"], x["kind"])]]) for i, x in enumerate(S)])
    print(f"fit: rms residual {np.sqrt((err ** 2).mean()) * 1000:.1f} mm, max {err.max() * 1000:.1f} mm over {n_t} "
          f"touches; {n_t * 3} equations, {len(best.x)} unknowns")
    for s in sides:
        print(f"  {s} stick: rocker axis point (link7) {np.round(A[s][:3] * 1000)} mm-ish coords, length "
              f"{A[s][3] * 1000:.0f} mm")
    out = {"pieces": {}, "stick": {s: dict(u1=A[s][0], u2=A[s][1], w=A[s][2], L=A[s][3]) for s in sides},
           "rms_mm": float(np.sqrt((err ** 2).mean()) * 1000), "touches": n_t}
    for (p, kind), k in ip.items():
        n = sum(1 for x in S if x["piece"] == p and x["kind"] == kind)
        print(f"  {p:6s} {kind:7s} {np.round(P[k], 3)}  ({n} touches)")
        out["pieces"].setdefault(p, {})[kind] = P[k].tolist()
    for p, v in out["pieces"].items():
        if all(k in v for k in ("centre", "c_left", "c_far")):
            n = np.cross(np.subtract(v["c_far"], v["centre"]), np.subtract(v["c_left"], v["centre"]))
            n = n / np.linalg.norm(n) * np.sign(n[2] or 1)
            v["normal"] = n.tolist()
            print(f"  {p:6s} face tilt {np.degrees(np.arccos(n[2])):.0f} deg")
    RES.write_text(json.dumps(out, indent=1))
    print("saved", RES)


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=["record", "solve"])
    ap.add_argument("--pieces", default=DEFAULT, help="piece:arm list in touch order")
    ap.add_argument("--n", type=int, default=4, help="centre touches per piece")
    ap.add_argument("--plane", action="store_true", help="also two off-centre touches per piece (face tilt)")
    ap.add_argument("--L", type=float, default=0.34, help="stick length prior, rocker axis to tip (m)")
    a = ap.parse_args()
    record(a) if a.cmd == "record" else solve(a)


if __name__ == "__main__":
    main()
