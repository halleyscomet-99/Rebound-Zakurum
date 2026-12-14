"""Bring one arm that was left holding near a piece back to its hanging rest along that piece's path, then switch it
off (2026-12-12: stroke_lab_mj was killed mid-run and left the right arm holding above tom2).

  current q -> wrist lifted -> kit_check_ui's route from the waypoint before the hold, reversed -> rest -> damp -> off.
Twin-checked (armour / skirt / other arm; stick margin skipped) before anything is commanded. The arm is taken over
at its current pose with full gains and the gravity integral, so it does not drop.

  python robot/return_rest.py --side right --piece tom2 [--speed 0.6] [--dry]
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
import kit_check_ui as kc_ui  # noqa: E402
import real_song as rs  # noqa: E402

LIFT_DEG = 20.0
HANG = np.radians([-8, 6, 1, 24, -4, 26, 53])     # pose_kit's normal hanging rest (right arm sign)


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", default="right", choices=["right", "left"])
    ap.add_argument("--piece", default="tom2")
    ap.add_argument("--speed", type=float, default=0.6)
    ap.add_argument("--untwist", action="store_true", help="the arm hangs (motors off) twisted: lift out at the "
                    "side, untwist, down to the hanging rest (rs.junction), instead of the piece route")
    ap.add_argument("--dry", action="store_true", help="read the arm and check the path, do not move")
    a = ap.parse_args()
    s = a.side
    log_path = ROOT / f"data/robot/{time.strftime('%Y%m%d_%H%M%S')}_return_rest.csv"
    f = open(log_path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
    ck = kc_ui.Checker(a.speed, log)
    duo = bp.Duo([s], log)
    q_now = duo.q(s)
    rest = HANG * bp.s2.MIRROR[s]
    W, _, _ = ck.route(s, a.piece, rest)
    hanging = a.untwist                 # the arm hangs unpowered but twisted: out at the side, untwist, down to rest
    # never go down to the hold pose (it is only GAP above the planned face, and the real face may be higher): lift the
    # wrist first, then join the route at the waypoint before the hold and drive it backwards
    _, up = rs.load()
    q_lift = q_now.copy()
    q_lift[6] += up[s] * np.radians(LIFT_DEG)
    back = [q_now, q_lift] + list(W[-2::-1])
    if a.untwist:
        back = [q_now] + rs.junction(q_now, rest, s, out_deg=20.0) + [rest]
    print("current q deg", np.degrees(q_now).round(1))
    print("hold   q deg", np.degrees(W[-1]).round(1), " max diff deg", np.degrees(np.abs(q_now - W[-1])).max().round(1))
    try:
        import kitcam as kc
        q_other = np.array(kc.read_arm(kc_ui.OTHER[s]))
    except Exception:  # noqa: BLE001
        q_other = HANG * bp.s2.MIRROR[kc_ui.OTHER[s]]
    import twin_guard as tg
    g = tg.Guard()
    g.baseline({s: rest, kc_ui.OTHER[s]: q_other})
    g.baseline({s: q_now, kc_ui.OTHER[s]: q_other})   # where the real arm is now (kit_check_ui: rest = current)
    g.baseline({s: W[3]})
    g.skip_stick_margin = True
    bad = g.check_path({s: back, kc_ui.OTHER[s]: [q_other] * len(back)}, "return")
    if bad:
        print(f"BLOCKED in the twin: {bad[0]} ({len(bad)} contacts) - not moving")
        return
    print(f"twin: clear ({len(back)} waypoints)")
    if a.dry:
        return
    z = np.zeros(7)
    kp1, kd1 = bp.gains(1.0)
    I = np.zeros(7)
    lim_ff = kc_ui.FF_MAX * bp.TAU_PEAK[:7]
    last = {"t": None}

    def fn_of(Q):
        def fn(_, t):
            qd = Q(t)
            dt = 0.0 if last["t"] is None or t < last["t"] else t - last["t"]
            I[:] = np.clip(I + kc_ui.KI * (qd - duo.q(s)) * dt, -lim_ff, lim_ff)
            last["t"] = t
            return qd, z, I.copy(), kp1, kd1
        return fn
    try:
        if hanging:                     # motors were off: enable, soft ramp at the hanging pose (kit_check_ui)
            for arm_ in duo.arms.values():
                arm_.oa.enable_all()
            time.sleep(0.1)
            for arm_ in duo.arms.values():
                arm_.oa.recv_all(2000)
            duo.run(lambda _, t: (q_now, z, z, kp1 * 0.3, kd1), 1.5, "ramp")
        duo.run(fn_of(lambda t: q_now), 0.5, "take over")
        T, _ = rs.path_dur(back, a.speed)
        Q = rs.polyline(back, T)
        last["t"] = None
        duo.run(fn_of(lambda t: Q[min(int(t * rs.HZ), len(Q) - 1)]), T + 0.3, "return")
        duo.run(lambda _, t: (back[-1], z, I.copy(), kp1 * 0.3, kd1), 1.0, "release")
        print("at rest")
    except RuntimeError as e:
        print(f"safety stop: {e} - damping, support the arm")
        duo.damp()
    finally:
        duo.off()
        f.close()
        print("motors off")


if __name__ == "__main__":
    main()
