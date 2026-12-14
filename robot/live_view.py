"""Live view for every robot run: the MuJoCo twin following the real joints + the RealSense picture (with the twin's
pad rims / sticks drawn on it), recorded to mp4. Start it BEFORE a run, leave it open; it never commands the motors.

  python robot/live_view.py                     # twin + camera (+ overlay if the camera has a hand-eye) + recording
  python robot/live_view.py --no-cam            # twin only (the RealSense is free for cam_handeye / kit_locate)
  python robot/live_view.py --no-rec --layout data/robot/kitcam/ded70_layout_measured.yaml

Joints: a PASSIVE listener on can_right / can_left (raw SocketCAN, decodes the DM motors' feedback frames 0x11-0x17),
so it can run next to bimanual_play / teach_session. When a bus is quiet (> 0.4 s: nobody is driving that arm) it asks
the motors itself with the DM refresh frame (0x7FF .. 0xCC; read-only, motors stay as they are); --no-poll disables it.
Twin: CAD stick mount + CAD pads (KIT_STICK=cad, KIT_DRUM_MESH=cad), J7 shifted by data/robot/model_calib.json.
Out (unless --no-rec): data/robot/videos/<stamp>_live_rs.mp4 + _times.csv, <stamp>_live_q.csv (joints of both arms).
Keys in the camera window: o = overlay on/off, q / Esc = quit (or close the viewer).
"""
import argparse
import json
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("KIT_GRIP", "v112")
os.environ.setdefault("KIT_STICK", "cad")
os.environ.setdefault("KIT_DRUM_MESH", "cad")
os.environ.setdefault("KIT_ROBOT_MESH", "cad")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "robot")]
import kit_bimanual as kb  # noqa: E402
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import yaml  # noqa: E402

BUS = {"right": "can_right", "left": "can_left"}
TYPES = ["DM8009", "DM8009", "DM4340", "DM4340", "DM4310", "DM4310", "DM4310"]
LIM = {"DM8009": (12.5, 45, 54), "DM4340": (12.5, 8, 28), "DM4310": (12.5, 30, 10)}   # pMax, vMax, tMax
FMT = "=IB3x8s"


def u2f(x, lo, hi, bits):
    return x / ((1 << bits) - 1) * (hi - lo) + lo


class Listener(threading.Thread):
    def __init__(self, side, poll=True):
        super().__init__(daemon=True)
        self.side, self.poll = side, poll
        self.q = np.full(7, np.nan)
        self.tau = np.zeros(7)
        self.t_last = 0.0
        self.s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS, 0)
        self.s.settimeout(0.05)
        self.s.bind((BUS[side],))
        self.err = None

    def run(self):
        t_poll = 0.0
        while True:
            now = time.monotonic()
            if self.poll and now - self.t_last > 0.4 and now - t_poll > 0.05:
                t_poll = now
                for i in range(7):
                    try:
                        self.s.send(struct.pack(FMT, 0x7FF, 8, bytes([i + 1, 0, 0xCC, 0, 0, 0, 0, 0])))
                    except OSError as e:          # bus off / adapter hung
                        self.err = str(e)
            try:
                fr = self.s.recv(16)
            except (socket.timeout, OSError):
                continue
            cid, dlc, data = struct.unpack(FMT, fr)
            cid &= 0x1FFFFFFF
            if 0x11 <= cid <= 0x17 and dlc == 8:
                i = cid - 0x11
                pm, vm, tm = LIM[TYPES[i]]
                self.q[i] = u2f((data[1] << 8) | data[2], -pm, pm, 16)
                self.tau[i] = u2f(((data[4] & 0xF) << 8) | data[5], -tm, tm, 12)
                self.t_last = time.monotonic()
                self.err = None


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--layout", default=None, help="kit layout yaml (default: the newest measured one)")
    ap.add_argument("--no-cam", action="store_true")
    ap.add_argument("--no-rec", action="store_true")
    ap.add_argument("--no-poll", action="store_true")
    ap.add_argument("--no-overlay", action="store_true", help="start with the overlay off (e.g. the camera was moved)")
    ap.add_argument("--cam-w", type=int, default=1280)
    ap.add_argument("--cam-h", type=int, default=720)
    a = ap.parse_args()
    kc_out = ROOT / "data/robot/kitcam"
    lay = Path(a.layout) if a.layout else next(p for p in (kc_out / "ded70_layout_contact.yaml", kc_out / "ded70_layout_live.yaml",
                                                           kc_out / "ded70_layout_measured.yaml") if p.exists())
    L = yaml.safe_load(lay.read_text())
    kit = kb.Kit(snare_top=L["snare"]["position"], layout=L)
    m, d = kit.m, mujoco.MjData(kit.m)
    cal = ROOT / "data/robot/model_calib.json"
    off = json.loads(cal.read_text()).get("j7_model_minus_real_deg", {}) if cal.exists() else {}
    off = {s: np.radians(off.get(s, 0.0)) for s in kb.SIDES}
    lis = {s: Listener(s, not a.no_poll) for s in kb.SIDES}
    for x in lis.values():
        x.start()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    vdir = ROOT / "data/robot/videos"
    vdir.mkdir(parents=True, exist_ok=True)
    qlog = None if a.no_rec else open(vdir / f"{stamp}_live_q.csv", "w")
    if qlog:
        qlog.write("wall_time," + ",".join(f"{s}_q{i}" for s in kb.SIDES for i in range(1, 8)) + "\n")

    cam = None
    if not a.no_cam:
        import cv2
        import kitcam as kc
        try:
            import pyrealsense2 as rs
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_stream(rs.stream.color, a.cam_w, a.cam_h, rs.format.bgr8, 30)
            prof = pipe.start(cfg)
            it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]])
            dist = np.array(it.coeffs)
            Twc = kc.T_world_cam("rs")
            cam = dict(pipe=pipe, K=K, dist=dist, Tcw=None if Twc is None else kc.inv(Twc), overlay=Twc is not None and not a.no_overlay)
            if not a.no_rec:
                cam["vid"] = cv2.VideoWriter(str(vdir / f"{stamp}_live_rs.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                             (a.cam_w, a.cam_h))
                cam["tf"] = open(vdir / f"{stamp}_live_rs_times.csv", "w")
                cam["tf"].write("frame,wall_time,monotonic\n")
            cam["n"] = 0
            print(f"camera {a.cam_w}x{a.cam_h}@30, overlay {'on' if cam['overlay'] else 'off (no hand-eye)'}")
        except Exception as e:
            print("camera not available:", e)
            cam = None

    def draw(img):
        Tcw = cam["Tcw"]
        rv, tv = cv2.Rodrigues(Tcw[:3, :3])[0], Tcw[:3, 3]

        def proj(P):
            P = np.atleast_2d(P).astype(np.float64)
            if ((P @ Tcw[:3, :3].T + tv)[:, 2] < 0.05).any():
                return None
            return cv2.projectPoints(P, rv, tv, cam["K"], cam["dist"])[0].reshape(-1, 2).astype(int)
        for p in kb.PIECES:
            tg = kit.targets[p]
            n = tg["normal"]
            u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            ang = np.linspace(0, 2 * np.pi, 48)
            uv = proj(tg["top"] + tg["radius"] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v))
            if uv is not None:
                cv2.polylines(img, [uv], True, (0, 255, 0), 2)
        for s in kb.SIDES:
            if np.isnan(lis[s].q).any():
                continue
            g = kit.stick[s]
            R, h = d.geom_xmat[g].reshape(3, 3), m.geom_size[g][1]
            uv = proj(np.array([d.geom_xpos[g] - R[:, 2] * h, d.geom_xpos[g] + R[:, 2] * h]))
            if uv is not None:
                cv2.line(img, tuple(uv[0]), tuple(uv[1]), (0, 140, 255), 3)
                cv2.circle(img, tuple(uv[1]), 6, (0, 140, 255), -1)

    print("twin: layout", lay.name, "| J7 offsets deg", {s: round(np.degrees(v), 1) for s, v in off.items()})
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = [0.45, 0.0, 0.25]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.7, 180, -30
        t_print = 0.0
        while viewer.is_running():
            for s, x in lis.items():
                if not np.isnan(x.q).any():
                    q = x.q.copy()
                    q[6] += off[s]
                    d.qpos[kit.qi[s]] = q
            mujoco.mj_forward(m, d)
            viewer.sync()
            now = time.time()
            if qlog:
                qlog.write(f"{now:.4f}," + ",".join(f"{v:.5f}" for s in kb.SIDES for v in lis[s].q) + "\n")
            if now - t_print > 5:
                t_print = now
                st = {s: ("OK" if time.monotonic() - x.t_last < 0.5 else f"NO REPLY{' (' + x.err + ')' if x.err else ''}")
                      for s, x in lis.items()}
                print(time.strftime("%T"), st, flush=True)
            if cam:
                fr = cam["pipe"].poll_for_frames()
                if fr:
                    img = np.asanyarray(fr.get_color_frame().get_data()).copy()
                    if "vid" in cam:
                        cam["vid"].write(img)
                        cam["tf"].write(f"{cam['n']},{now:.4f},{time.monotonic():.4f}\n")
                    cam["n"] += 1
                    if cam["overlay"]:
                        draw(img)
                    for i, s in enumerate(kb.SIDES):
                        ok = time.monotonic() - lis[s].t_last < 0.5
                        cv2.putText(img, f"{s}: {'live' if ok else 'NO REPLY'}", (12, 30 + 28 * i),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if ok else (0, 0, 255), 2)
                    if "vid" in cam:
                        cv2.circle(img, (a.cam_w - 25, 25), 9, (0, 0, 255), -1)
                    cv2.imshow("RealSense (o overlay, q quit)", img)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("o") and cam["Tcw"] is not None:
                    cam["overlay"] = not cam["overlay"]
            else:
                time.sleep(0.02)
    if cam:
        cam["pipe"].stop()
        if "vid" in cam:
            cam["vid"].release()
            cam["tf"].close()
            print("video:", vdir / f"{stamp}_live_rs.mp4", f"({cam['n']} frames)")
    if qlog:
        qlog.close()


if __name__ == "__main__":
    main()
