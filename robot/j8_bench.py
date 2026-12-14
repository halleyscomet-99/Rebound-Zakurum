"""V11.2 bench P0/P1: set and hold the J8 grip cam, arm motors OFF. Logs J8 angle and torque.

*** HARDWARE-UNTESTED (written 2026-12-03 without access to the robot). First run: check `read` first, then `zero` with
*** 1-deg steps; confirm the motor ID (0x08 / 0x18), the closing direction and that the release moves AWAY from the
*** stick. Holding torque is ~ KP x (target - actual) = 0.17 N m per degree of blocked error. The --tau-max abort is a
*** motor-side limit, not a safe load for the printed cam / pads. If this script crashes the motor keeps its last
*** command (the cam is probably self-locking anyway): cut the motor power to stop.

The grip variable is the J8 angle PAST PAD CONTACT, dgrip (deg), not an absolute encoder angle: CAD says contact at
q8 ~ +4.1 deg and the cam ends at +22 deg, i.e. ~18 deg of usable grip [CAD estimate, check on the real part].

  python robot/j8_bench.py --can can_right zero          # jog J8 by hand-typed steps, mark first pad contact
  python robot/j8_bench.py --can can_right hold --dgrip 6 # ramp to contact + 6 deg and hold; Ctrl-C releases
  python robot/j8_bench.py --can can_right read           # J8 angle / torque, motor off

Safety:
- only J8 (0x08) is enabled; the arm motors stay off, so support the wrist (the gripper must not hang on J7);
- ramp 10 deg/s; dgrip is limited to 0..18 deg;
- abort to release if |tau8| > --tau-max (default 2.0 N m) for 0.5 s, or the J8 tracking error exceeds 5 deg.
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
from arm_bringup import HZ, Arm  # noqa: E402

LOG = ROOT / "data/robot/j8_bench"
ZERO = LOG / "contact.json"
KP, KD = 10.0, 0.3            # J8 MIT gains while holding (N m/rad, N m s/rad)
RAMP = np.radians(10.0)       # rad/s
DGRIP_MAX = 18.0


def j8(arm):
    q, dq, tau, tm, _ = arm.state()
    return q[7], tau[7], tm[7]


def move(arm, target, kp, log=None, tau_max=2.0, hold=0.0):
    """Ramp the J8 target from the current angle to `target`, then hold `hold` s. Returns False on abort."""
    q0 = j8(arm)[0]
    n = max(int(abs(target - q0) / RAMP * HZ), 1)
    over = 0
    for i in range(n + int(hold * HZ)):
        qc = q0 + (target - q0) * min(1.0, (i + 1) / n)
        arm.grip(qc, kp, KD)
        q, tau, tm = j8(arm)
        if log:
            log.writerow([f"{time.time():.4f}", f"{qc:.5f}", f"{q:.5f}", f"{tau:.4f}", f"{tm:.0f}"])
        over = over + 1 if abs(tau) > tau_max else 0
        if over > HZ / 2 or abs(q - qc) > np.radians(5):
            print(f"ABORT: tau {tau:+.2f} N m, error {np.degrees(q - qc):+.1f} deg")
            return False
        time.sleep(1.0 / HZ)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "zero", "hold", "jog", "home-clamp"])
    ap.add_argument("--step", type=float, default=3.0, help="jog: deg (|step| <= 5); the motor is released after")
    ap.add_argument("--close-sign", type=int, default=1, choices=[1, -1], help="home-clamp: J8 direction that closes")
    ap.add_argument("--close", type=float, default=50.0,
                    help="home-clamp: deg from the open hard stop to the clamp target (right arm 2026-12-04: stop "
                         "~-35, clamp +15 = 50; CAD full close = 57)")
    ap.add_argument("--can", default="can_right")
    ap.add_argument("--no-fd", action="store_true")
    ap.add_argument("--dgrip", type=float, default=0.0, help="deg past pad contact (0..18)")
    ap.add_argument("--tau-max", type=float, default=2.0)
    ap.add_argument("--q8-abs", type=float, default=None,
                    help="hold: absolute J8 angle in deg instead of --dgrip (no zero needed; CAD: open -35, contact ~+4, "
                         "full +22; limited to -30..+20)")
    ap.add_argument("--keep", action="store_true",
                    help="hold: reach the target, hold 2 s, then disable WITHOUT releasing (relies on the cam "
                         "self-locking; check by hand that the stick stays clamped)")
    a = ap.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    arm = Arm(a.can, not a.no_fd, gripper=True)
    arm.refresh()
    if a.cmd == "read":
        q, tau, tm = j8(arm)
        print(f"J8 {np.degrees(q):+.2f} deg, tau {tau:+.3f} N m, T {tm:.0f} C (motor off)")
        if ZERO.exists():
            z = json.loads(ZERO.read_text())
            print(f"  = dgrip {z['close_sign'] * np.degrees(q - z['q_contact']):+.2f} deg")
        return
    kept = False
    if a.cmd == "home-clamp" and not 30 <= a.close <= 55:
        raise SystemExit("--close must be 30..55 deg")
    arm.oa.get_gripper().enable_all()
    time.sleep(0.05)
    arm.oa.recv_all(2000)
    try:
        if a.cmd == "jog":
            if abs(a.step) > 5:
                raise SystemExit("|--step| <= 5")
            q0 = j8(arm)[0]
            move(arm, q0 + np.radians(a.step), KP, tau_max=a.tau_max, hold=0.5)
            print(f"J8 {np.degrees(q0):+.2f} -> {np.degrees(j8(arm)[0]):+.2f} deg (step {a.step:+g}); "
                  "did the jaws open or close?")
            kept = True                              # leave it where it is (no release move)
        elif a.cmd == "home-clamp":
            # open slowly until blocked by the open hard stop (tracking error > 2 deg or |tau| > 0.6 N m)
            sg = a.close_sign
            q0 = j8(arm)[0]
            q_stop, target = None, q0
            for _ in range(130):                    # <= 130 x 0.75 deg
                target -= sg * np.radians(0.75)
                arm.grip(target, KP, KD)
                time.sleep(0.04)
                q, tau, _ = j8(arm)
                if abs(q - target) > np.radians(2.0) or abs(tau) > 0.6:
                    q_stop = q
                    break
            if q_stop is None:
                raise SystemExit("no open stop within 97 deg: check the close sign")
            print(f"open stop at {np.degrees(q_stop):+.2f} deg (start {np.degrees(q0):+.2f}); "
                  f"closing {a.close:g} deg")
            arm.grip(q_stop, KP, KD)
            time.sleep(0.2)
            ok = move(arm, q_stop + sg * np.radians(a.close), KP, None, a.tau_max, hold=2.0)
            q, tau, _ = j8(arm)
            print(f"{'clamped' if ok else 'ABORTED'}: J8 {np.degrees(q):+.2f} deg "
                  f"(= stop {sg * np.degrees(q - q_stop):+.1f}), tau {tau:+.3f} N m")
            if ok:
                kept = True
                p = LOG / f"home_clamp_{a.can}.json"
                p.write_text(json.dumps(dict(q_stop=float(q_stop), close_sign=sg, close_deg=a.close, q=float(q),
                                             t=time.strftime("%F %T")), indent=1))
        elif a.cmd == "zero":
            target = j8(arm)[0]
            print("Type a step in degrees (e.g. 2, -1, 0.5). Watch the upper pad. Type c at the FIRST touch of the "
                  "pad on the stick (stick still turns freely, but you feel the pad), q to quit without saving.")
            last = 0.0
            while True:
                s = input(f"J8 {np.degrees(j8(arm)[0]):+.2f} deg > ").strip()
                if s == "q":
                    break
                if s == "c":
                    if last == 0:
                        print("move at least once in the closing direction first")
                        continue
                    z = dict(q_contact=float(j8(arm)[0]), close_sign=int(np.sign(last)), t=time.strftime("%F %T"))
                    ZERO.write_text(json.dumps(z, indent=1))
                    print("saved", ZERO, z)
                    break
                try:
                    step = float(s)
                except ValueError:
                    continue
                if abs(step) > 5:
                    print("max 5 deg per step")
                    continue
                last = step
                target += np.radians(step)
                if not move(arm, target, KP, tau_max=a.tau_max, hold=0.3):
                    break
        else:
            if a.q8_abs is not None:
                if not -30 <= a.q8_abs <= 20:
                    raise SystemExit("--q8-abs must be in -30..+20 deg")
                target = np.radians(a.q8_abs)
                z = dict(q_contact=0.0, close_sign=1)
                tag = f"abs{a.q8_abs:+.1f}"
            else:
                if not ZERO.exists():
                    raise SystemExit("run `zero` first, or use --q8-abs")
                if not 0 <= a.dgrip <= DGRIP_MAX:
                    raise SystemExit(f"--dgrip must be in 0..{DGRIP_MAX}")
                z = json.loads(ZERO.read_text())
                target = z["q_contact"] + z["close_sign"] * np.radians(a.dgrip)
                tag = f"{a.dgrip:+.1f}"
            path = LOG / f"{time.strftime('%Y%m%d_%H%M%S')}_hold_{tag}.csv"
            with open(path, "w", newline="") as f:
                log = csv.writer(f)
                log.writerow(["t", "q8_cmd", "q8", "tau8", "T_mos"])
                if a.keep:
                    ok = move(arm, target, KP, log, a.tau_max, hold=2.0)
                    q, tau, _ = j8(arm)
                    print(f"{'reached' if ok else 'ABORTED at'} J8 {np.degrees(q):+.2f} deg, tau8 {tau:+.3f} N m")
                    if ok:
                        arm.oa.disable_all()
                        print("J8 disabled WITHOUT release (--keep). Check by hand that the stick is still clamped.")
                        kept = True
                elif move(arm, target, KP, log, a.tau_max):
                    print(f"holding dgrip {a.dgrip:+.1f} deg; Ctrl-C to release. Readings every 2 s:")
                    while True:
                        if not move(arm, target, KP, log, a.tau_max, hold=2.0):
                            break
                        q, tau, tm = j8(arm)
                        print(f"  dgrip {z['close_sign'] * np.degrees(q - z['q_contact']):+5.2f} deg  "
                              f"tau8 {tau:+.3f} N m  T {tm:.0f} C")
            print("log:", path)
    except KeyboardInterrupt:
        print()
    finally:
        if kept or a.cmd in ("jog", "home-clamp"):
            pass                        # never move to angles saved before a power cycle
        elif a.cmd == "hold" and a.q8_abs is not None:       # absolute mode: release to -10 deg (open side)
            move(arm, np.radians(-10.0), 4.0, tau_max=5.0)
        elif ZERO.exists():             # back to 3 deg before contact, then off
            z = json.loads(ZERO.read_text())
            move(arm, z["q_contact"] - z["close_sign"] * np.radians(3), 4.0, tau_max=5.0)
        arm.oa.disable_all()
        print("J8 kept clamped, motor disabled" if kept else "J8 released and disabled")


if __name__ == "__main__":
    main()
