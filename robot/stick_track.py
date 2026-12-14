"""Measure where the stick TIP really is on each gripper: a coloured marker on the tip, the RealSense (colour + depth,
registered with cam_handeye.py), the arm joints (motors OFF, moved by hand) -> the tip position in link7 (3 numbers per
arm, least squares: tip_world = T_world_link7(q) * p). That one point holds everything the stick model needs (J7 offset,
stick length, sideways offset in the gripper).

  python robot/stick_track.py record --color pink      # live window; hold an arm still in a pose, it samples itself
                                                       # (or press space); ~15 poses per arm, wrist turned differently
  python robot/stick_track.py solve
Colours: pink, green, orange, yellow, blue (HSV presets below; --hsv h1,h2,s,v for your own).
Each marker blob is given to the arm whose model tip projects closest (both arms may be in view).
Out: data/robot/kitcam/stick_tip_samples.json, stick_tip.json (p_link7 per arm + residuals)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import kitcam as kc

PRESET = {"red": [(0, 8), (170, 179)], "pink": [(145, 169)], "green": [(40, 85)], "orange": [(5, 20)], "yellow": [(22, 35)],
          "blue": [(95, 125)]}
OUT = kc.OUT / "stick_tip_samples.json"
RES = kc.OUT / "stick_tip.json"
DBG = Path("/tmp/stick_track_view.png")
TAPE_TO_TIP = 0.025     # m: red tape centre -> the very tip (user, 2026-12-09)


def mask(img, hues, smin=110, vmin=90):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = np.zeros(img.shape[:2], np.uint8)
    for h1, h2 in hues:
        m |= cv2.inRange(hsv, (h1, smin, vmin), (h2, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def blobs(m, depth, K, amin=25):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < amin:
            continue
        z = depth[lab == i]
        z = z[np.isfinite(z) & (z > 0.2)]
        u, v = cen[i]
        zc = float(np.median(z)) if len(z) >= 5 else float("nan")    # thin stick: often no depth -> ray only
        out.append((np.array([(u - K[0, 2]) / K[0, 0] * zc, (v - K[1, 2]) / K[1, 1] * zc, zc]), (u, v),
                    int(st[i, cv2.CC_STAT_AREA])))
    return out


def record(a):
    import os
    import pyrealsense2 as rs
    os.environ.setdefault("KIT_STICK", "cad")
    sys.path.insert(0, str(kc.ROOT / "robot"))
    from live_view import Listener
    hues = PRESET[a.color] if not a.hsv else [tuple(map(int, a.hsv.split(",")[:2]))]
    T_wc = kc.T_world_cam("rs")
    if T_wc is None:
        raise SystemExit("camera not registered (cam_handeye.py)")
    fk = kc.FK()
    lis = {s: Listener(s) for s in ("right", "left")}
    for x in lis.values():
        x.start()
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]])
    S = json.loads(OUT.read_text()) if OUT.exists() else []
    calib = json.loads((kc.ROOT / "data/robot/model_calib.json").read_text())
    p_guess = {s: np.array(json.loads(RES.read_text())[s]["p_link7"]) if RES.exists() else None for s in lis}
    hist = {s: [] for s in lis}
    dbg_t = 0.0
    last_t = {s: 0.0 for s in lis}
    # static red things in the scene (cables, boxes): blobs seen in the first frames are ignored from then on
    bg = []
    for _ in range(15):
        f = align.process(pipe.wait_for_frames())
        bg += [b[1] for b in blobs(mask(np.asanyarray(f.get_color_frame().get_data()), hues), np.zeros((720, 1280)), K)]
    print(f"{len(bg)} static red blobs ignored")

    def ray(uv):
        d = T_wc[:3, :3] @ np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.0])
        return T_wc[:3, 3], d / np.linalg.norm(d)
    print("hold an arm still with the marked tip in view; it samples by itself after 1 s still (q = quit)")
    try:
        while True:
            f = align.process(pipe.wait_for_frames())
            img = np.asanyarray(f.get_color_frame().get_data()).copy()
            depth = np.asanyarray(f.get_depth_frame().get_data()).astype(float) * scale
            B = [b for b in blobs(mask(img, hues), depth, K)
                 if all(np.hypot(b[1][0] - x[0], b[1][1] - x[1]) > 12 for x in bg)]
            show = img.copy()
            now = time.monotonic()
            for s, x in lis.items():
                if np.isnan(x.q).any():
                    continue
                T7 = fk.link7(s, x.q)
                # predicted tip: last solve, else the CAD stick (tip 0.28 m along the rocker x, J7 offset)
                if p_guess[s] is not None:
                    pw = (T7 @ np.r_[p_guess[s], 1])[:3]
                else:
                    th = np.radians(calib["j7_model_minus_real_deg"][s])
                    q = x.q.copy()
                    q[6] += th
                    pw = (fk.link7(s, q) @ np.r_[0.296, -0.02 if s == "right" else 0.008, 0.14, 1])[:3]
                pc = kc.inv(T_wc) @ np.r_[pw, 1]
                uvp = (K @ pc[:3])[:2] / pc[2]
                cv2.circle(show, tuple(uvp.astype(int)), 10, (0, 140, 255), 2)
                if not B:
                    continue
                j = int(np.argmin([np.linalg.norm(np.array(b[1]) - uvp) for b in B]))
                pcam, uv, area = B[j]
                if np.linalg.norm(np.array(uv) - uvp) > a.gate_px:
                    continue
                cv2.circle(show, (int(uv[0]), int(uv[1])), 6, (0, 255, 0) if s == "left" else (255, 0, 0), -1)
                hist[s] = [h for h in hist[s] if now - h[0] < 1.0] + [(now, x.q.copy(), np.array(uv), pcam)]
                still = (len(hist[s]) > 8 and now - hist[s][0][0] > 0.9 and
                         np.degrees(np.ptp([h[1] for h in hist[s]], 0)).max() < 1.2 and
                         np.ptp([h[2] for h in hist[s]], 0).max() < 10)                   # hand-held: 1.2 deg / 10 px
                moved = all(np.degrees(np.abs(np.array(o["q"]) - x.q).max()) > 4 for o in S if o["side"] == s)
                if still and moved and now - last_t[s] > 1.5:
                    uvm = np.mean([h[2] for h in hist[s]], 0)
                    o, dr = ray(uvm)
                    pc_ = np.array([h[3] for h in hist[s]])
                    rec = dict(side=s, q=np.mean([h[1] for h in hist[s]], 0).tolist(), uv=uvm.tolist(),
                               ray_origin=o.tolist(), ray_world=dr.tolist(), area=area, t=time.strftime("%F %T"))
                    ok = np.isfinite(pc_).all(1)
                    if ok.sum() > 4:
                        rec["tip_world_depth"] = (T_wc @ np.r_[pc_[ok].mean(0), 1])[:3].tolist()
                    S.append(rec)
                    # model guess error: distance of the predicted tip from the measured ray
                    v_ = pw - o
                    pw_meas = o + (v_ @ dr) * dr
                    OUT.write_text(json.dumps(S, indent=1))
                    last_t[s] = now
                    print(f"{s}: sample {sum(o['side'] == s for o in S)}  tip {np.round(pw_meas, 3)}  "
                          f"(model guess off by {np.linalg.norm(pw_meas - pw) * 100:.1f} cm)", flush=True)
            n = {s: sum(o["side"] == s for o in S) for s in lis}
            cv2.putText(show, f"samples right {n['right']}  left {n['left']}   (orange = model tip, dot = marker)",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if now - dbg_t > 1.0:                          # status + frame for whoever watches remotely
                dbg_t = now
                st_ = {s_: (f"{np.ptp([h[1] for h in hist[s_]], 0).max() * 57.3:.1f}deg/"
                            f"{np.ptp([h[2] for h in hist[s_]], 0).max():.0f}px" if len(hist[s_]) > 1 else "-")
                       for s_ in lis}
                print(f"status: blobs {[tuple(np.round(b[1]).astype(int)) for b in B][:4]}  jitter {st_}", flush=True)
                cv2.imwrite(str(DBG), cv2.resize(show, None, fx=0.5, fy=0.5))
            cv2.imshow("stick tip", show)
            cv2.imshow("marker mask", cv2.resize(mask(img, hues), None, fx=0.5, fy=0.5))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
    finally:
        pipe.stop()


def solve(_a):
    S = json.loads(OUT.read_text())
    fk = kc.FK()
    res = json.loads(RES.read_text()) if RES.exists() else {}
    for s in ("right", "left"):
        R = [x for x in S if x["side"] == s]
        if len(R) < 4:
            print(f"{s}: {len(R)} samples, need >= 4")
            continue
        A, b = [], []
        for x in R:
            T7 = fk.link7(s, np.array(x["q"]))
            if "ray_world" in x:          # no depth: the tip lies on the camera ray -> (I - d d^T)(R p + t - c) = 0
                c, dr = np.array(x["ray_origin"]), np.array(x["ray_world"])
                Pp = np.eye(3) - np.outer(dr, dr)
                A.append(Pp @ T7[:3, :3])
                b.append(Pp @ (c - T7[:3, 3]))
            else:
                A.append(T7[:3, :3])
                b.append(np.array(x["tip_world"]) - T7[:3, 3])
        A, b = np.concatenate(A), np.concatenate(b)
        keep = np.ones(len(R), bool)
        for _ in range(3):                                   # drop gross outliers (wrong blob)
            idx = np.repeat(keep, 3)
            p = np.linalg.lstsq(A[idx], b[idx], rcond=None)[0]
            e = np.linalg.norm((A @ p - b).reshape(-1, 3), axis=1)
            keep = e < max(0.03, 3 * np.median(e))
        e = np.linalg.norm((A @ p - b).reshape(-1, 3), axis=1)
        r = float(np.linalg.norm(p[[0, 2]]))
        print(f"{s}: tip in link7 {np.round(p, 4)} m  (distance from the J7 axis {r * 100:.1f} cm, along it "
              f"{p[1] * 100:+.1f} cm); residual median {np.median(e[keep]) * 1000:.0f} mm, max "
              f"{e[keep].max() * 1000:.0f} mm, {keep.sum()}/{len(R)} samples used")
        radial = np.array([p[0], 0.0, p[2]]) / r                # the stick points away from the J7 axis (link7 y)
        tip = p + TAPE_TO_TIP * radial
        print(f"   tip (tape + {TAPE_TO_TIP * 100:.1f} cm along the stick): {np.round(tip, 4)} m, "
              f"{np.linalg.norm(tip[[0, 2]]) * 100:.1f} cm from the J7 axis")
        res[s] = dict(p_link7=p.tolist(), tip_link7=tip.tolist(), n=int(keep.sum()),
                      median_mm=float(np.median(e[keep]) * 1000), t=time.strftime("%F %T"))
    RES.write_text(json.dumps(res, indent=1))
    print("saved", RES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("mode", choices=["record", "solve"])
    ap.add_argument("--color", default="pink", choices=list(PRESET))
    ap.add_argument("--hsv", default=None)
    ap.add_argument("--gate-px", type=float, default=250, help="max image distance marker <-> predicted tip")
    a = ap.parse_args()
    record(a) if a.mode == "record" else solve(a)
