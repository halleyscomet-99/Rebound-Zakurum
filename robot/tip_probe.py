"""Measure where the user placed a piece (2026-12-11: "only I decide where the cymbals go; adjust the robot to them").

Motors stay OFF. The user moves one arm by hand and touches the stick tip lightly on the piece - first the strike
point, then (optional) two more points on the surface, e.g. the centre and the far side - holding each touch still
for ~2 s. Every still hold (>= 1.5 s, < 0.6 deg motion, after the arm has left its start) is a touch. The twin tip
position of each touch is printed (robot frame, m; the floor is at z -0.13) and saved; with 3+ touches the surface
tilt is fitted too. Twin geometry: unverified against the real stick (tip error a few cm).

  python robot/tip_probe.py --side left --piece crash [--sec 60]
Out: data/robot/tip_probe/<stamp>_<side>_<piece>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
from arm_bringup import Arm  # noqa: E402
from skirt_probe import holds  # noqa: E402

OUT = ROOT / "data/robot/tip_probe"
HZ = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["left", "right"])
    ap.add_argument("--piece", required=True)
    ap.add_argument("--sec", type=float, default=60.0)
    a = ap.parse_args()
    import mujoco
    import twin_guard as tg
    g = tg.Guard()
    s = a.side

    def tip(q):
        g.set({s: q})
        mujoco.mj_kinematics(g.m, g.d)
        return g.d.site_xpos[g.kit.tip[s]].copy(), g.kit.stick_u(g.d, s).copy()

    arm = Arm(f"can_{s}", False, gripper=True)
    print(f"Motors OFF. Touch the {a.piece} lightly with the stick TIP: the strike point first, then (optional) two "
          f"more points on its surface; hold each touch still ~2 s. {a.sec:.0f} s.", flush=True)
    t0, T, Q = time.monotonic(), [], []
    nxt = 10
    while (t := time.monotonic() - t0) < a.sec:
        arm.refresh()
        T.append(t)
        Q.append(arm.state()[0][:7].copy())
        if t > nxt:
            print(f"  {a.sec - t:.0f} s left", flush=True)
            nxt += 10
        time.sleep(1 / HZ)
    T, Q = np.array(T), np.array(Q)
    moved = np.degrees(np.abs(Q - Q[0]).max(1)) > 15
    touches = []
    for i0, i1 in holds(T, Q, min_s=1.5):
        if not moved[i0]:
            continue
        q = Q[i0:i1 + 1].mean(0)
        p, u = tip(q)
        touches.append(dict(q=q.tolist(), tip=p.tolist(), stick_u=u.tolist(), t=[float(T[i0]), float(T[i1])]))
        print(f"touch {len(touches)}: tip {np.round(p, 3).tolist()} m = {100 * (p[2] + 0.13):.0f} cm above the floor, "
              f"stick {np.degrees(np.arcsin(np.clip(-u[2], -1, 1))):+.0f} deg below horizontal", flush=True)
    res = dict(side=s, piece=a.piece, touches=touches, t=time.strftime("%F %T"))
    if len(touches) >= 3:
        P = np.array([x["tip"] for x in touches])
        n = np.linalg.svd(P - P.mean(0))[2][-1]
        n = n if n[2] > 0 else -n
        res["normal"] = n.tolist()
        print(f"surface tilt {np.degrees(np.arccos(n[2])):.0f} deg, normal {np.round(n, 2).tolist()}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_{s}_{a.piece}.json"
    f.write_text(json.dumps(res, indent=1))
    print(f"{len(touches)} touches -> {f}", flush=True)


if __name__ == "__main__":
    main()
