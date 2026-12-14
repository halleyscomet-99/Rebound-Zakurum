"""Live view of the robot head camera with AprilTag (tag25h9) detection, for aiming the camera at the kit.

  python robot/head_cam_view.py                  # head camera (/dev/video2, MJPG 1920x1080)
  python robot/head_cam_view.py --cam rs         # the RealSense (robot/kitcam.yaml cameras)
  keys: r = rotate view 90 deg, s = save a frame to data/robot/head_cam/, q = quit
Detected tags: green outline + id. Bottom bar: number of tags and the ids.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data/robot/head_cam"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="head")
    ap.add_argument("--family", default="DICT_APRILTAG_25h9")
    a = ap.parse_args()
    import kitcam as kc
    cam = kc.Camera(a.cam)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.family)), params)
    rot, seen = 0, {}
    win = f"{a.cam} camera"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        try:
            f = cam.frame()
        except RuntimeError:
            time.sleep(0.05)
            continue
        for _ in range(rot):
            f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = det.detectMarkers(g)
        show = f.copy()
        now = time.monotonic()
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                pts = c[0].astype(int)
                cv2.polylines(show, [pts], True, (0, 220, 0), 2)
                ctr = pts.mean(0).astype(int)
                cv2.putText(show, str(int(i)), tuple(ctr + [-8, 8]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                seen[int(i)] = now
        recent = sorted(i for i, t in seen.items() if now - t < 1.0)
        h, w = show.shape[:2]
        cv2.rectangle(show, (0, h - 30), (w, h), (255, 255, 255), -1)
        cv2.putText(show, f"{a.family[5:]}: {len(recent)} tags {recent}   (r rotate, s save, q quit)",
                    (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        cv2.imshow(win, show)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            rot = (rot + 1) % 4
        if k == ord("s"):
            OUT.mkdir(parents=True, exist_ok=True)
            p = OUT / f"{a.cam}_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(p), f)
            print("saved", p)
    cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
