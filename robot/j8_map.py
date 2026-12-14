"""Map the V11.2 grip cam: J8 torque vs angle from the open hard stop, to find where the pads start to clamp the stick
(2026-12-10: the 2026-12-04 note "contact ~39 deg past the stop" was wrong, +39 is already very tight).
Only J8 is enabled; the arm motors stay OFF (the arm hangs at rest).

  python robot/j8_map.py --can can_right [--to 39] [--end 39]
Open slowly to the stop (|tau| > 0.6 N m or tracking error > 2 deg), then close in 1-deg steps to --to deg past the stop,
holding each step 0.4 s (mean angle / torque logged); abort above --tau-max. Ends at --end deg past the stop (default:
where it started), then the motor is disabled (the cam is self-locking).
Out: data/robot/j8_bench/<stamp>_map_<can>.csv and .json (stop, contact estimate)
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

KP, KD, HZ = 10.0, 0.3, 200
OUT = ROOT / "data/robot/j8_bench"


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--can", default="can_right")
    ap.add_argument("--fd", action="store_true")
    ap.add_argument("--to", type=float, default=39.0)
    ap.add_argument("--end", type=float, default=None, help="deg past the stop to leave the cam at (default: start)")
    ap.add_argument("--tau-max", type=float, default=1.0)
    a = ap.parse_args()
    if not 5 <= a.to <= 45:
        ap.error("--to must be 5..45")
    arm = Arm(a.can, a.fd, gripper=True)
    arm.refresh()
    st = arm.state()
    if st[3][7] == 0 and st[4][7] == 0:
        raise SystemExit("J8 does not reply")
    q_start = st[0][7]
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    f = open(OUT / f"{stamp}_map_{a.can}.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["deg_past_stop", "q_cmd", "q", "tau"])
    arm.oa.get_gripper().enable_all()
    time.sleep(0.05)
    arm.oa.recv_all(2000)

    def j8():
        q, _, tau, _, _ = arm.state()
        return q[7], tau[7]

    def hold(q, sec):
        qs, ts = [], []
        for _ in range(int(sec * HZ)):
            arm.grip(q, KP, KD)
            x, t = j8()
            qs.append(x)
            ts.append(t)
            time.sleep(1.0 / HZ)
        return float(np.mean(qs[len(qs) // 2:])), float(np.mean(ts[len(ts) // 2:]))

    def ramp(q0, q1, rate=np.radians(10)):
        n = max(1, int(abs(q1 - q0) / rate * HZ))
        for i in range(n):
            qc = q0 + (q1 - q0) * (i + 1) / n
            arm.grip(qc, KP, KD)
            x, t = j8()
            if abs(t) > a.tau_max + 0.5 or abs(x - qc) > np.radians(5):
                raise RuntimeError(f"ramp: tau {t:+.2f}, error {np.degrees(x - qc):+.1f} deg")
            time.sleep(1.0 / HZ)
    stop, res = None, []
    try:
        hold(q_start, 0.3)
        tgt = q_start
        for _ in range(130):
            tgt -= np.radians(0.75)
            arm.grip(tgt, KP, KD)
            time.sleep(0.04)
            q, tau = j8()
            if abs(q - tgt) > np.radians(2.0) or abs(tau) > 0.6:
                stop = q
                break
        if stop is None:
            raise RuntimeError("no open stop within 97 deg")
        print(f"open stop {np.degrees(stop):+.1f} deg (start {np.degrees(q_start):+.1f} = stop "
              f"{np.degrees(q_start - stop):+.1f})", flush=True)
        hold(stop, 0.3)
        print(" past stop   J8 actual   torque", flush=True)
        for d in np.arange(1.0, a.to + 0.01, 1.0):
            qc = stop + np.radians(d)
            ramp(qc - np.radians(1.0), qc)
            q, tau = hold(qc, 0.4)
            res.append((d, q, tau))
            w.writerow([d, f"{qc:.5f}", f"{q:.5f}", f"{tau:.4f}"])
            print(f"  {d:5.0f}     {np.degrees(q - stop):+6.1f}    {tau:+.3f} N m", flush=True)
            if abs(tau) > a.tau_max:
                print(f"torque above {a.tau_max} N m: stop closing", flush=True)
                break
        end = q_start if a.end is None else stop + np.radians(a.end)
        cur = res[-1][1] if res else stop
        ramp(cur, end)
        hold(end, 0.5)
        print(f"left at {np.degrees(end - stop):+.1f} deg past the stop", flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"!! {e or 'Ctrl-C'}", flush=True)
    finally:
        arm.oa.get_gripper().disable_all()
        arm.oa.recv_all(2000)
        f.close()
    if res:
        d = np.array([r[0] for r in res])
        tau = np.abs(np.array([r[2] for r in res]))
        base = np.median(tau[:5])
        on = d[tau > base + 0.08]
        contact = float(on[0]) if len(on) else None
        (OUT / f"{stamp}_map_{a.can}.json").write_text(json.dumps(dict(
            stop_rad=stop, start_rad=q_start, contact_deg_past_stop=contact, tau_base=float(base), t=stamp), indent=1))
        print(f"torque rises above baseline (+0.08 N m) from {contact} deg past the stop", flush=True)
    print("J8 disabled", flush=True)


if __name__ == "__main__":
    main()
