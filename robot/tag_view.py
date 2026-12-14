"""Live camera view with the kit tags marked (id, piece; green = seen) and a list of the pieces NOT seen, for setting
up the camera so it sees every tag. Press q to quit. Moving the camera invalidates the registration: re-register
(robot/cam_register.py) afterwards.

  python robot/tag_view.py [--cam rs]
"""
import argparse

import cv2

import kitcam as kc


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--cam", default="rs")
    a = ap.parse_args()
    cam, det = kc.Camera(a.cam), kc.detector(small=True)
    K, dist = kc.intrinsics(a.cam)
    pieces = kc.CFG["tags"]["pieces"]
    grip = {v: f"{k} gripper" for k, v in (kc.CFG["tags"].get("gripper") or {}).items()}
    cv2.namedWindow("tags", cv2.WINDOW_NORMAL)
    while True:
        img = cam.frame()
        tp = kc.tag_poses(img, K, dist, det)
        for tid, (_, _, c) in tp.items():
            name = pieces[tid]["piece"] if tid in pieces else grip.get(tid, "?")
            cv2.polylines(img, [c.astype(int)], True, (0, 230, 0), 3)
            cv2.putText(img, f"{tid} {name}", tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 0), 2)
        miss = [f"{i} {p['piece']}" for i, p in pieces.items() if i not in tp]
        cv2.putText(img, "NOT SEEN: " + (", ".join(miss) or "none - all tags visible"), (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255) if miss else (0, 200, 0), 3)
        cv2.imshow("tags", img)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
    cam.close()


if __name__ == "__main__":
    main()
