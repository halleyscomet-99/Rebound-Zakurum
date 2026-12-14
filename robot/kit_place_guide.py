"""Live guide for arranging the real DED-70 like the sim kit (analysis/design_kit.py ->
data/robot/kitcam/ded70_layout_human.yaml). RealSense view with, per piece:
  green ring  = where the face should be (design), drawn in the camera image
  red ring    = where its AprilTag says it is now
  text        = what is left to do: further / nearer (from the robot), robot-left / robot-right, up / down (cm), tilt
                difference (deg); the label turns green when within 2 cm and 4 deg.
The camera registration reads ~14 cm off in x against the robot's real taught hits (2026-12-09,
ded70_layout_contact.yaml = measured + CAM_FIX): the guide draws the design minus that, so following the camera puts
the kit where the ROBOT expects it. Verify afterwards with taught hits.
  python robot/kit_place_guide.py [--layout ...]       q quit, s snapshot; the terminal prints the moves in words
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import kitcam as kc

ROOT = Path(__file__).resolve().parent.parent
CAM_FIX = np.array([-0.143, 0.016, 0.021])      # true = camera-measured + CAM_FIX (ded70_layout_contact.yaml header)
TOL_CM, TOL_DEG = 2.0, 4.0
ZH = {p: p for p in ("snare", "tom1", "tom2", "tom3", "hihat", "crash", "ride")}


HORN = None          # (tip, base) of the head horn H99_Commander_Blade in the robot frame (CAD on body_link0)


def horn_points():
    """Tip and base of the head horn (robot frame) from the CAD robot (sim/robot_cad.py)."""
    import mujoco
    os.environ["KIT_ROBOT_MESH"] = "cad"
    sys.path.insert(0, str(ROOT / "sim"))
    import kit_bimanual as kb
    kit = kb.Kit()
    m = kit.m
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    g = [i for i in range(m.ngeom) if "H99_Commander_Blade" in m.geom(i).name
         and not m.geom(i).name.rsplit("_", 1)[-1].startswith("c")][0]
    a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
    V = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    tip = V[np.argmax(V[:, 2])]
    return tip, V[np.abs(V[:, 2] - (tip[2] - 0.066)) < 0.004].mean(0)


def find_horn(img, guess_x=None):
    """Head-horn tip and base in the image: a thin, bright, vertical ridge (top-hat over a 25 px row) at least 40 px
    tall, in the lower 2/3 of the image, ending on the white dome. -> (tip uv, base uv) or None."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((1, 25), np.uint8))
    m = (th > 10).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    white = (hsv[..., 1] < 60) & (hsv[..., 2] > 170)
    H = img.shape[0]
    best = None
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if h < 40 or w > 22 or h < 4 * w or y < 0.33 * H:
            continue
        below = white[min(y + h, H - 1):min(y + h + 50, H), max(x - 50, 0):x + w + 50]
        if below.size == 0 or below.mean() < 0.5:
            continue
        ys, xs = np.nonzero(lab == i)
        tip = np.array([np.median(xs[ys == ys.min()]), ys.min()], float)
        base = np.array([np.median(xs[ys == ys.max()]), ys.max()], float)
        score = h - (0 if guess_x is None else 0.2 * abs(tip[0] - guess_x))
        if best is None or score > best[0]:
            best = (score, tip, base)
    return None if best is None else (best[1], best[2])


def horn_correct(X, K, imgs, up_imu=None):
    """Camera ORIENTATION from the head horn (+ the IMU gravity, soft): the camera position stays (a bump turns the
    camera on its mount). -> corrected T_world_cam, info."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot
    global HORN
    HORN = HORN or horn_points()
    tipw, basew = HORN
    c, R0 = X[:3, 3], X[:3, :3]

    def proj(R, P):
        q = R.T @ (P - c)
        return (K @ q)[:2] / q[2]
    obs = [find_horn(im, proj(R0, tipw)[0]) for im in imgs]
    obs = [o for o in obs if o is not None]
    if len(obs) < max(2, len(imgs) // 3):
        return X, "horn not found"
    tip, base = np.median([o[0] for o in obs], 0), np.median([o[1] for o in obs], 0)

    def res(w):
        R = R0 @ Rot.from_rotvec(w).as_matrix()
        r = [proj(R, tipw) - tip, [proj(R, basew)[0] - base[0]]]
        if up_imu is not None:
            r.append(3.0 * np.degrees(np.cross(R.T @ np.r_[0, 0, 1.0], up_imu)))
        return np.concatenate(r)
    w = least_squares(res, np.zeros(3)).x
    X1 = X.copy()
    X1[:3, :3] = R0 @ Rot.from_rotvec(w).as_matrix()
    return X1, dict(turn_deg=float(np.degrees(np.linalg.norm(w))), tip=tip, base=base,
                    tip_err_px=float(np.linalg.norm(proj(X1[:3, :3], tipw) - tip)))


def imu_up():
    try:
        from cam_register import gravity_up
        return gravity_up("rs")[0]
    except Exception as e:                       # noqa: BLE001
        print("IMU not read:", e)
        return None


def design_targets(path):
    os.environ.setdefault("KIT_STICK", "cad")
    os.environ.setdefault("KIT_DRUM_MESH", "cad")
    os.environ.setdefault("KIT_GRIP", "v112")
    sys.path.insert(0, str(ROOT / "sim"))
    import kit_bimanual as kb
    L = yaml.safe_load(Path(path).read_text())
    kit = kb.Kit(snare_top=L["snare"]["position"], layout=L)
    out = {}
    for p, t in kit.targets.items():
        n = np.asarray(t["normal"], float)
        out[p] = dict(c=np.asarray(t["top"], float) - CAM_FIX, n=n / np.linalg.norm(n), r=float(t["radius"]))
    return out


def ring(c, n, r, k=40):
    a = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.99 else np.array([1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    th = np.linspace(0, 2 * np.pi, k)
    return c + r * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b)


def project(Pw, Tcw, K, dist):
    Pc = (Tcw[:3, :3] @ Pw.T).T + Tcw[:3, 3]
    if (Pc[:, 2] < 0.05).any():
        return None
    uv, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2).astype(int)


def words(d, dt):
    """d = target - now (world m) -> move instructions."""
    s = []
    for v, pos, neg in ((d[0], "away from the robot", "toward the robot"), (d[1], "to the robot's left", "to the robot's right"), (d[2], "raise", "lower")):
        if abs(v) * 100 >= TOL_CM:
            s.append(f"{pos if v > 0 else neg} {abs(v) * 100:.0f} cm")
    if dt >= TOL_DEG:
        s.append(f"tilt off by {dt:.0f} deg")
    return ", ".join(s) or "OK"


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--layout", default=str(kc.OUT / "ded70_layout_human.yaml"))
    ap.add_argument("--cam", default="rs")
    ap.add_argument("--no-horn", action="store_true", help="no head-horn re-registration of the camera orientation")
    a = ap.parse_args()
    tgt = design_targets(a.layout)
    X0 = kc.T_world_cam(a.cam)
    K, dist = kc.intrinsics(a.cam)
    up = imu_up() if not a.no_horn else None
    cam, det = kc.Camera(a.cam), kc.detector(small=True)
    X, hinfo, t_horn = X0, "off", 0.0
    if not a.no_horn:
        X, hinfo = horn_correct(X0, K, [cam.frame() for _ in range(12)], up)
        print("horn registration:", hinfo if isinstance(hinfo, str) else
              f"camera turned {hinfo['turn_deg']:.1f} deg since the hand-eye, horn tip error {hinfo['tip_err_px']:.1f} px",
              flush=True)
        t_horn = time.monotonic()
    Tcw = kc.inv(X)
    pieces = kc.CFG["tags"]["pieces"]
    est = {}
    last_print = 0.0
    snap = 0
    while True:
        try:
            img = cam.frame()
        except RuntimeError as e:                     # the RealSense dropped out: reset it and reopen
            print("camera:", e, "-> reset and reopen", flush=True)
            try:
                cam.close()
            except Exception:                         # noqa: BLE001
                pass
            import pyrealsense2 as rs
            for dev in rs.context().query_devices():
                dev.hardware_reset()
            time.sleep(8)
            cam = kc.Camera(a.cam)
            continue
        now = time.monotonic()
        if not a.no_horn and now - t_horn > 5.0:        # re-check: a bumped camera is re-registered
            Xn, hi = horn_correct(X0, K, [img] + [cam.frame() for _ in range(4)], up)
            if not isinstance(hi, str):               # horn not found: keep the last registration (measure and draw
                X, hinfo = Xn, hi                     # with the SAME camera pose)
                Tcw = kc.inv(X)
                est.clear()
            t_horn = now
        for tid, (T, err, _) in kc.tag_poses(img, K, dist, det).items():
            info = pieces.get(tid)
            if info is None or err > 2.0:
                continue
            Tw = X @ T
            p = (Tw @ np.r_[info.get("centre_offset_m", [0, 0]), 0.0, 1.0])[:3]
            n = Tw[:3, 2] * (1 if Tw[2, 2] > 0 else -1)
            sh = info.get("centre_shift_m", 0.0)
            if sh:
                away = np.r_[p[:2], 0.0]
                away -= (away @ n) * n
                p = p + sh * away / np.linalg.norm(away)
            pc = info["piece"]
            if pc in est and now - est[pc][2] < 1.0:
                p = 0.7 * est[pc][0] + 0.3 * p                   # smooth
                n = 0.7 * est[pc][1] + 0.3 * n
                n /= np.linalg.norm(n)
            est[pc] = (p, n, now)
        show = img.copy()
        if isinstance(hinfo, dict):
            for k_, col_ in (("tip", (255, 0, 255)), ("base", (255, 0, 255))):
                cv2.drawMarker(show, tuple(int(v) for v in hinfo[k_]), col_, cv2.MARKER_CROSS, 30, 3)
            cv2.putText(show, f"horn: camera turned {hinfo['turn_deg']:.1f} deg (corrected)", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2, cv2.LINE_AA)
        lines = []
        for pc, t in tgt.items():
            uv = project(ring(t["c"], t["n"], t["r"]), Tcw, K, dist)
            if uv is not None:
                cv2.polylines(show, [uv], True, (0, 220, 0), 3, cv2.LINE_AA)
            e = est.get(pc)
            fresh = e is not None and now - e[2] < 1.0
            if fresh:
                uvn = project(ring(e[0], e[1], t["r"]), Tcw, K, dist)
                if uvn is not None:
                    cv2.polylines(show, [uvn], True, (0, 0, 255), 2, cv2.LINE_AA)
                d = t["c"] - e[0]
                dt = float(np.degrees(np.arccos(np.clip(t["n"] @ e[1], -1, 1))))
                ok = np.abs(d).max() * 100 < TOL_CM and dt < TOL_DEG
                txt = (f"{pc}: far {d[0] * 100:+.0f} left {d[1] * 100:+.0f} up {d[2] * 100:+.0f} cm  tilt {dt:.0f}"
                       if not ok else f"{pc}: OK")
                col = (0, 220, 0) if ok else (0, 200, 255)
                lines.append(f"  {ZH[pc]:10s} {words(d, dt)}")
            else:
                txt, col = f"{pc}: tag not seen", (160, 160, 160)
                lines.append(f"  {ZH[pc]:10s} tag not seen")
            if uv is not None:
                x, y = uv.min(0)
                cv2.putText(show, txt, (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(show, txt, (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        cv2.putText(show, "green = target (sim)   red = now (tag)   far = away from the robot, left = robot's left",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("kit placement guide", cv2.resize(show, (1280, 720)))
        if now - last_print > 2.0:
            last_print = now
            print(time.strftime("%H:%M:%S"), "\n" + "\n".join(lines), flush=True)
            cv2.imwrite("/tmp/kit_place_guide.png", cv2.resize(show, (1280, 720)))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            f = kc.OUT / f"place_guide_{time.strftime('%H%M%S')}_{snap}.png"
            cv2.imwrite(str(f), show)
            snap += 1
            print("saved", f)
    cam.close()


if __name__ == "__main__":
    main()
