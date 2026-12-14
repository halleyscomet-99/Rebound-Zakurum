"""Wrist (J7) check in free air: hanging -> side path -> taught READY pose, then J7 alone visits the angles the
playing start needs (hover = contact + 15 deg, start = contact + 43 deg), then back. Shows whether J7 can lift the
stick with the normal gains when nothing is in the way (2026-12-08: J7 stalled at ~56 deg above tom3 twice).

  python robot/wrist_test.py --side right [--piece tom3]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import bimanual_play as bp  # noqa: E402
import kit_teach as kt  # noqa: E402
import side_path as sp  # noqa: E402


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", default="right")
    ap.add_argument("--piece", default=None, help="contact pose whose J7 angles are used (default: first taught)")
    ap.add_argument("--sweep", type=float, default=0.0,
                    help="s of slow J5/J6/J7 sweeping at the ready pose (wiring check), instead of the J7 angle test")
    a = ap.parse_args()
    s = a.side
    T = kt.load()[s]
    if "ready" not in T:
        raise SystemExit(f"{s}: no ready pose (teach_session.py --steps {s}:ready)")
    piece = a.piece or [p for p in kt.PIECES if p in T][0]
    ready, sign = np.array(T["ready"]), T["up_sign"]
    c7 = T[piece][6]
    targets = [("hover (contact+15)", c7 + sign * np.radians(15)), ("start (contact+43)", c7 + sign * np.radians(43)),
               ("tip down 40 from ready", ready[6] - sign * np.radians(40)), ("ready", ready[6])]
    path = bp.s2.OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_wrist_test_{s}.csv"
    f = open(path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
    duo = bp.Duo([s], log)
    rest = duo.q(s)
    z = np.zeros(7)
    kp1, kd1 = bp.gains(1.0)
    for arm in duo.arms.values():
        arm.oa.enable_all()
    time.sleep(0.1)
    for arm in duo.arms.values():
        arm.oa.recv_all(2000)
    try:
        duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.5, "ramp")
        W = sp.to_ready(rest, ready, s)
        for A, B, Tm in zip(W[:-1], W[1:], sp.durations(W)):
            duo.move({s: A}, {s: B}, max(Tm, 2.0), "go")
        cur = ready.copy()
        if a.sweep > 0:
            amp = np.radians([0, 0, 0, 0, 25, 25, 35])
            per = np.array([1, 1, 1, 1, 7.0, 5.0, 4.0])
            print(f"{s} at ready: sweeping J5 +-25, J6 +-25, J7 +-35 deg for {a.sweep:.0f} s; replies are checked")
            arm = duo.arms[s]
            last = {"t": 0.0}

            def fn(_, t):
                ramp = min(1.0, t / 3.0, max(0.0, (a.sweep - t) / 3.0))
                x = ramp * amp * np.sin(2 * np.pi * t / per)
                if t - last["t"] > 5:
                    last["t"] = t
                    tm = arm.state()[3][:7]
                    print(f"  {t:5.1f} s  motor temps {tm.astype(int).tolist()}", flush=True)
                    if (tm[4:7] == 0).any():
                        raise RuntimeError(f"wrist motor not replying (temps {tm.tolist()})")
                return ready + x, z, z, kp1, kd1
            duo.run(fn, a.sweep, "sweep")
            print("  sweep finished, no dropout")
            targets = []
        else:
            print(f"{s} at ready; J7 test using {piece} (contact J7 {np.degrees(c7):+.1f} deg)")
        for name, j7 in ([("ready", ready[6])] + targets if targets else []):
            tgt = cur.copy()
            tgt[6] = j7
            duo.move({s: cur}, {s: tgt}, 2.0, "j7")
            rows = duo.run(lambda _, t: (tgt, z, z, kp1, kd1), 1.0, "hold")
            q = duo.q(s)
            tau = np.mean(rows[s][len(rows[s]) // 2:], axis=0)
            print(f"  {name:24s} J7 target {np.degrees(j7):+6.1f}  reached {np.degrees(q[6]):+6.1f}  "
                  f"err {np.degrees(j7 - q[6]):+5.1f} deg  J7 torque {tau[6]:+.2f} N·m")
            cur = tgt
        W = sp.from_ready(cur, rest, s)
        for A, B, Tm in zip(W[:-1], W[1:], sp.durations(W)):
            duo.move({s: A}, {s: B}, max(Tm, 2.0), "back")
        duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.0, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damp 1.5 s (support the arm), then motors off")
        duo.damp()
    finally:
        duo.off()
        f.close()
        print(f"motors disabled\nlog: {path}")


if __name__ == "__main__":
    main()
