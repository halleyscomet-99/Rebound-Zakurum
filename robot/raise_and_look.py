"""Raise one arm along the side path (NOT via the taught ready pose) to a given pose, hold it while the RealSense saves
frames (marker colour tuning), and come back the same way. Guard-checked with clearance margins first.

  python robot/raise_and_look.py --side left --q "-4,-44,35,78,-29,9,-9" [--hold 30]
"""
import argparse
import csv
import time

import cv2
import numpy as np

import bimanual_play as bp
import kitcam as kc
import side_path as sp
import twin_guard as tg
from stick_track_auto import RSThread


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", required=True)
    ap.add_argument("--q", required=True, help="target pose, deg")
    ap.add_argument("--hold", type=float, default=30)
    ap.add_argument("--out-deg", type=float, default=25)
    a = ap.parse_args()
    s, other = a.side, ("left" if a.side == "right" else "right")
    tgt = np.radians([float(x) for x in a.q.split(",")])
    path = bp.s2.OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_raise_{s}.csv"
    f = open(path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
    duo = bp.Duo([s], log)
    rest = duo.q(s)
    q_o = np.array(kc.read_arm(other))
    g = tg.Guard()
    g.kit_margin = tg.KIT_MARGIN_MOVE        # not playing: keep the stick 20 cm off the kit
    g.baseline({s: rest, other: q_o})
    W = sp.waypoints(rest, tgt, s, out_deg=a.out_deg)
    B = sp.waypoints(tgt, rest, s, out_deg=a.out_deg)
    ok = tg.report(g.check_path({s: W, other: [q_o] * len(W)}), "up")
    ok &= tg.report(g.check_path({s: B, other: [q_o] * len(B)}), "down")
    if not ok:
        raise SystemExit("guard: blocked -> not moving")
    cam = RSThread()
    outdir = kc.OUT / "marker_frames"
    outdir.mkdir(exist_ok=True)
    z = np.zeros(7)
    kp1, kd1 = bp.gains(1.0)
    arm = duo.arms[s]
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    try:
        duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.5, "ramp")
        for A, B_, Tm in zip(W[:-1], W[1:], sp.durations(W)):
            if np.abs(B_ - A).max() > 1e-6:
                duo.move({s: A}, {s: B_}, max(Tm, 2.5), "up")
        t0, k = time.monotonic(), 0
        while time.monotonic() - t0 < a.hold:
            duo.run(lambda _, t: (tgt, z, z, kp1, kd1), 2.0, "hold")
            if cam.buf:
                _, img, dep = cam.buf[-1]
                cv2.imwrite(str(outdir / f"{s}_{k:02d}.png"), img)
                np.save(outdir / f"{s}_{k:02d}_depth.npy", dep.astype(np.float32))
                k += 1
        np.save(outdir / f"{s}_q.npy", duo.q(s))
        for A, B_, Tm in zip(B[:-1], B[1:], sp.durations(B)):
            if np.abs(B_ - A).max() > 1e-6:
                duo.move({s: A}, {s: B_}, max(Tm, 2.5), "down")
        duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.0, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damp 1.5 s (support the arm), then motors off")
        duo.damp()
    finally:
        duo.off()
        cam.close()
        f.close()
    print(f"saved {k} frames to {outdir}; log {path}")


if __name__ == "__main__":
    main()
