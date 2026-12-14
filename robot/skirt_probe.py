"""Measure where the real skirt (tassets) is, against the twin (2026-12-10: the right wrist hit the real skirt on a
route whose twin kept 5 cm from the CAD skirt).

Motors stay OFF. The user moves one arm by hand and touches the skirt lightly with the elbow, the forearm and the wrist
at a few places, holding each touch still for ~2 s. The joints are read the whole time; every still hold (>= 1.5 s,
< 0.6 deg motion) is a touch pose. For each one the twin distance of each arm part to the skirt is printed: the part
that touched should be at 0; a positive value means the real skirt stands that much further out than the CAD one.

  python robot/skirt_probe.py --side right [--sec 90]
Out: data/robot/skirt_probe/<stamp>_<side>.csv (all samples) and .json (the touch poses + twin distances)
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
from arm_bringup import Arm  # noqa: E402

OUT = ROOT / "data/robot/skirt_probe"
HZ = 50


def holds(t, Q, min_s=1.5, tol_deg=0.6):
    """[(i0, i1)] stretches where every joint stays within tol_deg of the stretch start for at least min_s."""
    out, i0 = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or np.degrees(np.abs(Q[i] - Q[i0]).max()) > tol_deg:
            if t[i - 1] - t[i0] >= min_s:
                out.append((i0, i - 1))
            i0 = i
    return out


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", required=True, choices=["left", "right"])
    ap.add_argument("--sec", type=float, default=90.0)
    a = ap.parse_args()
    arm = Arm(f"can_{a.side}", False, gripper=True)
    arm.refresh()
    st = arm.state()
    if not np.all(np.asarray(st[3][:7]) > 0):
        raise SystemExit(f"not all arm motors reply (temps {list(st[3])})")
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    T, Q = [], []
    print(f"Recording {a.sec:.0f} s, motors OFF. Touch the skirt lightly with the elbow, forearm, wrist; hold each "
          "touch still ~2 s.", flush=True)
    t0 = time.monotonic()
    nxt = 10
    while time.monotonic() - t0 < a.sec:
        arm.refresh()
        T.append(time.monotonic() - t0)
        Q.append(np.array(arm.state()[0][:7], float))
        if T[-1] >= nxt:
            print(f"  {nxt:.0f} s", flush=True)
            nxt += 10
        time.sleep(1.0 / HZ)
    T, Q = np.array(T), np.array(Q)
    with open(OUT / f"{stamp}_{a.side}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"q{i}" for i in range(1, 8)])
        for t, q in zip(T, Q):
            w.writerow([f"{t:.3f}"] + [f"{x:.5f}" for x in q])
    print("recorded; twin distances ...", flush=True)

    import mujoco
    import twin_guard as tg
    g = tg.Guard()
    m, d = g.m, g.d
    ft = np.zeros(6)
    parts = {"upper arm (link3)": 3, "elbow (link4)": 4, "forearm (link5)": 5, "wrist (link6)": 6, "hand (link7)": 7}
    res = []
    for i0, i1 in holds(T, Q):
        q = Q[i0:i1 + 1].mean(0)
        g.set({a.side: q})
        mujoco.mj_forward(m, d)
        dist = {}
        for name, k in parts.items():
            bid = m.body(f"openarm_{a.side}_link{k}").id
            best = 9.0
            for gg in (x for x in range(m.ngeom) if m.geom_bodyid[x] == bid and m.geom_contype[x]):
                for c in g.skirt:
                    best = min(best, mujoco.mj_geomDistance(m, d, gg, int(c), 0.3, ft))
            dist[name] = round(best * 1000)
        near = min(dist, key=dist.get)
        res.append(dict(t=[round(T[i0], 1), round(T[i1], 1)], q_deg=np.round(np.degrees(q), 1).tolist(), skirt_mm=dist,
                        nearest=near))
        print(f"  hold {T[i0]:5.1f}-{T[i1]:5.1f} s  nearest {near}: {dist[near]:+d} mm   {dist}", flush=True)
    (OUT / f"{stamp}_{a.side}.json").write_text(json.dumps(dict(side=a.side, holds=res), indent=1))
    print("saved", OUT / f"{stamp}_{a.side}.json", flush=True)


if __name__ == "__main__":
    main()
