"""Head camera intrinsics from a printed checkerboard (robot/kitcam.yaml: checkerboard).

  python robot/cam_calib.py [--cam head]   # live window; hold the board at many positions / tilts, the whole board in view
  (a realsense camera needs no checkerboard: its factory intrinsics are written when it is opened)
  keys: space = take this view (only when the board is found, drawn in colour), c = calibrate and save, q = quit
Aim for 15-25 views: board near every corner of the image, tilted ~30 deg both ways, near and far.
Out: data/robot/kitcam/<cam>/intrinsics.json (K, dist, image size, RMS reprojection error) + <cam>/calib_views/
"""
import argparse
import time

import cv2
import numpy as np

import kitcam as kc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="head")
    a = ap.parse_args()
    cb = kc.CFG["checkerboard"]
    cols, rows = cb["inner_corners"]
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * cb["square_m"]
    cam = kc.Camera(a.cam)
    views, img_pts, size = [], [], None
    vdir = kc.cam_dir(a.cam) / "calib_views"
    vdir.mkdir(parents=True, exist_ok=True)
    cv2.namedWindow("calib", cv2.WINDOW_NORMAL)
    while True:
        f = cam.frame()
        size = f.shape[1::-1]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(g, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK)
        show = f.copy()
        if found:
            corners = cv2.cornerSubPix(g, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            cv2.drawChessboardCorners(show, (cols, rows), corners, found)
        for c in img_pts:                                # where earlier views were: cover the image
            cv2.circle(show, tuple(c.mean(0).ravel().astype(int)), 6, (255, 0, 255), -1)
        cv2.putText(show, f"{size[0]}x{size[1]}  views {len(img_pts)}  board {'FOUND' if found else '-'}  "
                    "(space take, c calibrate, q quit)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.imshow("calib", show)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" ") and found:
            img_pts.append(corners)
            views.append(obj)
            cv2.imwrite(str(vdir / f"{time.strftime('%H%M%S')}_{len(img_pts):02d}.png"), f)
            print("view", len(img_pts))
        if k == ord("c"):
            if len(img_pts) < 10:
                print("need >= 10 views")
                continue
            rms, K, dist, rv, tv = cv2.calibrateCamera(views, img_pts, size, None, None)
            per = []
            for o, ip, r, t in zip(views, img_pts, rv, tv):
                p, _ = cv2.projectPoints(o, r, t, K, dist)
                per.append(float(np.sqrt(((p - ip) ** 2).sum(-1).mean())))
            fov = [float(np.degrees(2 * np.arctan(size[i] / 2 / K[i, i]))) for i in (0, 1)]
            print(f"RMS {rms:.3f} px (worst view {max(per):.2f}), fx {K[0, 0]:.1f} fy {K[1, 1]:.1f}, "
                  f"cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}, FOV {fov[0]:.0f} x {fov[1]:.0f} deg")
            if rms > 1.0:
                print("RMS > 1 px: remove blurry views (delete files in calib_views is not enough - restart) or "
                      "take more")
            kc.save("intrinsics.json", cam=a.cam, obj=dict(K=K.tolist(), dist=dist.ravel().tolist(), size=list(size), rms=rms,
                                            per_view_rms=per, n_views=len(img_pts), fov_deg=fov,
                                            board=cb, source="checkerboard", t=time.strftime("%F %T")))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
