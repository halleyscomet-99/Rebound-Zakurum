"""Teach the DED-70 kit to both arms by hand (motors OFF): one contact pose per (arm, piece), one tip-lifted pose per arm.

  python robot/kit_teach.py right snare            # hold the RIGHT arm with the stick tip resting on the snare, then run
  python robot/kit_teach.py left hihat
  python robot/kit_teach.py right up               # from any taught contact, turn ONLY the wrist so the tip lifts ~40 deg
  python robot/kit_teach.py show                   # what is taught so far

Pieces: snare tom1 tom2 tom3 hihat crash ride (sim/kit_bimanual.PIECES). A piece may be taught for one arm or both.
Contact = the tip just resting on the strike point (head centre-ish for drums, the bow ~ 2/3 out for cymbals).
Out: data/robot/kit_taught.json  {side: {piece: [q1..q7 rad], ..., "up_sign": +-1}}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
from arm_bringup import NAMES, Arm  # noqa: E402

OUT = ROOT / "data/robot/kit_taught.json"
CAN = {"right": "can_right", "left": "can_left"}
PIECES = ["snare", "tom1", "tom2", "tom3", "hihat", "crash", "ride"]


def load():
    return json.loads(OUT.read_text()) if OUT.exists() else {"right": {}, "left": {}}


def show(T):
    for side in ("left", "right"):
        S = T.get(side, {})
        print(f"{side}: up_sign {S.get('up_sign', '?')}")
        for p in PIECES:
            if p in S:
                print(f"  {p:6}", " ".join(f"{NAMES[i]} {np.degrees(S[p][i]):+6.1f}" for i in range(7)))


def main():
    if len(sys.argv) < 2 or sys.argv[1] == "show":
        return show(load())
    side, what = sys.argv[1], sys.argv[2]
    if side not in CAN or what not in PIECES + ["up"]:
        raise SystemExit(__doc__)
    arm = Arm(CAN[side], False, gripper=False)
    arm.refresh()
    time.sleep(0.05)
    q, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
        raise SystemExit(f"some motor on {CAN[side]} does not reply")
    q = [float(x) for x in q[:7]]
    T = load()
    S = T.setdefault(side, {})
    if what == "up":
        # nearest taught contact: the one that differs least outside J7
        cands = [p for p in PIECES if p in S]
        if not cands:
            raise SystemExit("teach a contact pose first, then turn only the wrist")
        ref = min(cands, key=lambda p: np.abs(np.array(S[p][:6]) - q[:6]).max())
        d_other = np.degrees(np.abs(np.array(S[ref][:6]) - q[:6]).max())
        d7 = np.degrees(q[6] - S[ref][6])
        print(f"compared with {ref}: J7 {d7:+.1f} deg, other joints moved up to {d_other:.1f} deg")
        if abs(d7) < 15:
            raise SystemExit("J7 moved < 15 deg: lift the tip more (only the wrist)")
        if d_other > 8:
            print("WARNING: other joints moved > 8 deg; only the sign of J7 is used, so this is OK")
        S["up_sign"] = int(np.sign(d7))
        S["up_deg_example"] = round(float(d7), 1)
        print(f"{side}: +J7 {'lifts' if S['up_sign'] > 0 else 'lowers'} the tip")
    else:
        S[what] = q
        print(f"{side} {what}:", " ".join(f"{NAMES[i]} {np.degrees(q[i]):+6.1f}" for i in range(7)))
    S.setdefault("t", {})[what] = time.strftime("%F %T")
    OUT.write_text(json.dumps(T, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
