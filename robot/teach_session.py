"""Guided teaching session, motors OFF: hold an arm in place, press Enter to record the pose. Same output as
robot/kit_teach.py (data/robot/kit_taught.json), so robot/bimanual_play.py uses it directly.

  python robot/teach_session.py                       # default steps (below)
  python robot/teach_session.py --steps right:tom3,right:up

  python robot/teach_session.py --steps right:up@tom3,left:up@snare     # wrist-lift sign, two Enters each

Default steps: right tom3, right tom2, right up@tom3, left snare, left tom1, left hihat, left up@snare.
  contact step: stick tip resting lightly on the strike point (drum: head centre; hihat: top, ~2/3 out from the rod)
  up step:      from the last contact of that arm, turn ONLY the wrist (J7) so the tip lifts ~40 deg
Keys at each step:  Enter = record   s = skip   b = back one step   q = quit (everything recorded so far is saved)
The pose is recorded only if the arm is still (all joints within 1.5 deg over 0.6 s).
"""
import argparse
import json
import select
import sys
import time

import numpy as np

import kit_teach as kt
from arm_bringup import NAMES, Arm

DEFAULT = "right:tom3,right:tom2,right:up@tom3,left:snare,left:tom1,left:hihat,left:up@snare"
WHERE = {"ready": "arm raised, clear of everything","snare": "tag 1, robot's LEFT, near the body, low", "tom1": "tag 2, middle-left, further away",
         "tom2": "tag 3, middle-right, further away", "tom3": "tag 4, robot's RIGHT, near the body, low",
         "hihat": "tag 5, left cymbal, low (closed hihat top)", "crash": "tag 6, upper left", "ride": "tag 7, upper right"}
STILL_DEG, UP_MIN_DEG = 1.5, 15.0

arms = {}


def arm(side):
    if side not in arms:
        a = Arm(kt.CAN[side], False, gripper=False)
        a.refresh()
        time.sleep(0.05)
        _, _, _, tm, tr = a.state()
        if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
            raise SystemExit(f"some motor on {kt.CAN[side]} does not reply (power / CAN?)")
        arms[side] = a
    return arms[side]


def read(side):
    a = arm(side)
    a.refresh(1)
    return np.array(a.state()[0][:7], float)


def fmt(q):
    return " ".join(f"{NAMES[i]} {np.degrees(q[i]):+6.1f}" for i in range(7))


def wait_key(side):
    """Live joint readout until a line is typed; returns it (stripped, lower case)."""
    while True:
        q = read(side)
        sys.stdout.write(f"\r  live {side}: {fmt(q)}   ")
        sys.stdout.flush()
        r, _, _ = select.select([sys.stdin], [], [], 0.2)
        if r:
            sys.stdout.write("\n")
            return sys.stdin.readline().strip().lower()


def sample(side, T=0.6):
    Q = []
    t0 = time.time()
    while time.time() - t0 < T:
        Q.append(read(side))
    Q = np.array(Q)
    spread = np.degrees(Q.max(0) - Q.min(0)).max()
    return Q.mean(0), spread


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--steps", default=DEFAULT)
    a = ap.parse_args()
    steps = [tuple(s.split(":")) for s in a.steps.split(",")]
    for side, what in steps:
        if side not in kt.CAN or what.split("@")[0] not in kt.PIECES + ["up", "ready"] or \
                ("@" in what and what.split("@")[1] not in kt.PIECES):
            raise SystemExit(f"bad step {side}:{what}")
    T = kt.load()
    if kt.OUT.exists():
        bak = kt.OUT.with_name(f"kit_taught_bak_{time.strftime('%Y%m%d_%H%M%S')}.json")
        bak.write_text(kt.OUT.read_text())
        print("previous poses backed up to", bak)
    print("MOTORS ARE OFF: the arms are limp, support them by the FOREARM (not the gripper).")
    i = 0
    while i < len(steps):
        side, what = steps[i]
        S = T.setdefault(side, {})
        print(f"\n[{i + 1}/{len(steps)}] {side.upper()} arm: ", end="")
        if what.startswith("up@"):
            ref = what[3:]
            print(f"wrist-lift check. FIRST: stick tip resting on {ref.upper()} ({WHERE[ref]}), hold still")
            print("  Enter = record the resting pose, s = skip, b = back, q = quit")
            k = wait_key(side)
            if k in ("q", "s", "b"):
                if k == "q":
                    break
                i = i + 1 if k == "s" else max(0, i - 1)
                continue
            q0, spread = sample(side)
            if spread > STILL_DEG:
                print(f"  arm moved {spread:.1f} deg -> hold it still, start this step again")
                continue
            print("  NOW: keep the forearm exactly where it is and turn ONLY the wrist so the stick tip goes UP,")
            print("       away from the head, ~30-40 deg. Hold it there and press Enter.")
            k = wait_key(side)
            if k in ("q", "s", "b"):
                if k == "q":
                    break
                i = i + 1 if k == "s" else max(0, i - 1)
                continue
            q, spread = sample(side)
            d7 = np.degrees(q[6] - q0[6])
            d_other = np.degrees(np.abs(q[:6] - q0[:6]).max())
            print(f"  J7 {d7:+.1f} deg, other joints up to {d_other:.1f} deg")
            if spread > STILL_DEG or abs(d7) < 20 or d_other > 5:
                print("  not clean (need: still, J7 >= 20 deg, other joints <= 5 deg) -> this step again")
                continue
            if "up_sign" in S and S["up_sign"] != int(np.sign(d7)):
                print(f"  NOTE: differs from the earlier up_sign {S['up_sign']:+d}; using the new one")
            S["up_sign"] = int(np.sign(d7))
            S["up_deg_example"] = round(float(d7), 1)
            S.setdefault("up_check", {})[ref] = [[float(x) for x in q0], [float(x) for x in q]]
            print(f"  recorded: on the {side} arm +J7 {'lifts' if S['up_sign'] > 0 else 'lowers'} the tip")
            S.setdefault("t", {})["up"] = time.strftime("%F %T")
            kt.OUT.write_text(json.dumps(T, indent=1))
            i += 1
            continue
        if what == "up":
            print("keep the arm where it is, turn ONLY the wrist so the stick tip lifts ~40 deg")
        elif what == "ready":
            print("READY pose: arm raised beside the body, forearm forward, stick pointing up/forward, "
                  "clear of the kit and the armour skirt")
        else:
            print(f"stick tip resting lightly on {what.upper()} ({WHERE[what]})")
        print("  Enter = record, s = skip, b = back, q = quit")
        k = wait_key(side)
        if k == "q":
            break
        if k == "s":
            print("  skipped")
            i += 1
            continue
        if k == "b":
            i = max(0, i - 1)
            continue
        q, spread = sample(side)
        if spread > STILL_DEG:
            print(f"  arm moved {spread:.1f} deg while recording -> hold it still and press Enter again")
            continue
        if what == "up":
            cands = [p for p in kt.PIECES if p in S]
            if not cands:
                print("  no contact pose for this arm yet -> teach one first (b = back)")
                continue
            ref = min(cands, key=lambda p: np.abs(np.array(S[p][:6]) - q[:6]).max())
            d7 = np.degrees(q[6] - S[ref][6])
            d_other = np.degrees(np.abs(np.array(S[ref][:6]) - q[:6]).max())
            print(f"  vs {ref}: J7 {d7:+.1f} deg, other joints up to {d_other:.1f} deg")
            if abs(d7) < UP_MIN_DEG:
                print(f"  J7 moved < {UP_MIN_DEG:.0f} deg: lift the tip more (only the wrist), Enter again")
                continue
            S["up_sign"] = int(np.sign(d7))
            S["up_deg_example"] = round(float(d7), 1)
            print(f"  recorded: on the {side} arm +J7 {'lifts' if S['up_sign'] > 0 else 'lowers'} the tip")
        else:
            S[what] = [float(x) for x in q]
            print(f"  recorded {side} {what}: {fmt(q)}")
        S.setdefault("t", {})[what] = time.strftime("%F %T")
        kt.OUT.write_text(json.dumps(T, indent=1))
        i += 1
    print("\nsaved", kt.OUT)
    kt.show(T)
    for side in ("right", "left"):
        S = T.get(side, {})
        if any(p in S for p in kt.PIECES) and "up_sign" not in S:
            print(f"NOTE: {side} has contact poses but no 'up' step -> bimanual_play needs it")


if __name__ == "__main__":
    main()
