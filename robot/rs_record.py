"""Record the RealSense colour stream to an mp4, plus a csv of wall-clock time per frame (to line it up with the
robot logs, which use time.monotonic()/wall time). Stops after --dur s or on Ctrl-C / SIGTERM.

  python robot/rs_record.py --dur 90 [--w 848 --h 480 --fps 60]
Out: data/robot/videos/<stamp>_rs.mp4 and <stamp>_rs_times.csv
"""
import argparse
import signal
import time
from pathlib import Path

import cv2
import pyrealsense2 as rs

OUT = Path(__file__).resolve().parent.parent / "data/robot/videos"
stop = False


def _stop(*_):
    global stop
    stop = True


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--dur", type=float, default=90)
    ap.add_argument("--w", type=int, default=848)
    ap.add_argument("--h", type=int, default=480)
    ap.add_argument("--fps", type=int, default=60)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, a.w, a.h, rs.format.bgr8, a.fps)
    pipe.start(cfg)
    vid = cv2.VideoWriter(str(OUT / f"{stamp}_rs.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (a.w, a.h))
    tf = open(OUT / f"{stamp}_rs_times.csv", "w")
    tf.write("frame,wall_time,monotonic\n")
    n, t0 = 0, time.time()
    print(f"recording {a.w}x{a.h}@{a.fps} -> {OUT / (stamp + '_rs.mp4')}", flush=True)
    try:
        while not stop and time.time() - t0 < a.dur:
            fr = pipe.wait_for_frames(2000).get_color_frame()
            if not fr:
                continue
            import numpy as np
            vid.write(np.asanyarray(fr.get_data()))
            tf.write(f"{n},{time.time():.4f},{time.monotonic():.4f}\n")
            n += 1
    finally:
        pipe.stop()
        vid.release()
        tf.close()
        print(f"{n} frames, {n / max(time.time() - t0, 1e-6):.1f} fps", flush=True)


if __name__ == "__main__":
    main()
