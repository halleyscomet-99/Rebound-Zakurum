"""Check the whole chain on ONE camera image: the sim kit (a layout yaml) and the sim sticks (live joint angles, CAD
stick mount + J7 offsets of data/robot/model_calib.json) projected into the camera with its hand-eye. If the drawn rims
sit on the real pads and the drawn sticks on the real sticks, camera registration, kit layout and stick model agree.

  python robot/kit_overlay.py [--cam rs] [--layout data/robot/kitcam/ded70_layout_measured.yaml] [--no-arms]
Out: data/robot/kitcam/overlay_<stamp>.png  (green = pad / cymbal rims, orange = sticks, white = tag-measured centres)
Arms: motors OFF, joints read over CAN (both arms powered); --no-arms skips them.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

os.environ.setdefault("KIT_GRIP", "v112")
os.environ.setdefault("KIT_STICK", "cad")
os.environ.setdefault("KIT_DRUM_MESH", "cad")
import kitcam as kc  # noqa: E402

sys.path.insert(0, str(kc.ROOT / "sim"))
import kit_bimanual as kb  # noqa: E402
import mujoco  # noqa: E402


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--cam", default="rs")
    ap.add_argument("--layout", default=str(kc.OUT / "ded70_layout_measured.yaml"))
    ap.add_argument("--no-arms", action="store_true")
    ap.add_argument("--j7-offset", default=None, help="right,left deg (model - real); default model_calib.json")
    a = ap.parse_args()
    L = yaml.safe_load(open(a.layout))
    kit = kb.Kit(snare_top=L["snare"]["position"], layout=L)
    m, d = kit.m, mujoco.MjData(kit.m)
    calib = json.load(open(kc.ROOT / "data/robot/model_calib.json")) if (kc.ROOT / "data/robot/model_calib.json").exists() else {}
    off = calib.get("j7_model_minus_real_deg", {"right": 0, "left": 0})
    if a.j7_offset:
        off = dict(zip(("right", "left"), map(float, a.j7_offset.split(","))))
    if not a.no_arms:
        for s in kb.SIDES:
            q = np.array(kc.read_arm(s)[:7], float)
            q[6] += np.radians(off[s])
            d.qpos[kit.qi[s]] = q
    mujoco.mj_forward(m, d)
    cam = kc.Camera(a.cam)
    img = cam.frame()
    cam.close()
    I = json.load(open(kc.cam_dir(a.cam) / "intrinsics.json"))
    K, dist = np.array(I["K"]), np.array(I["dist"])
    Tcw = kc.inv(kc.T_world_cam(a.cam))
    rv, tv = cv2.Rodrigues(Tcw[:3, :3])[0], Tcw[:3, 3]

    def proj(P):
        P = np.atleast_2d(P)
        z = (P @ Tcw[:3, :3].T + tv)[:, 2]
        uv = cv2.projectPoints(P.astype(np.float64), rv, tv, K, dist)[0].reshape(-1, 2)
        return uv[z > 0.05].astype(int)
    out = img.copy()
    for p in kb.PIECES:
        tg = kit.targets[p]
        n = tg["normal"]
        u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        a_ = np.linspace(0, 2 * np.pi, 60)
        ring = tg["top"] + tg["radius"] * (np.cos(a_)[:, None] * u + np.sin(a_)[:, None] * v)
        uv = proj(ring)
        if len(uv) > 2:
            cv2.polylines(out, [uv], True, (0, 255, 0), 2)
            c = proj(tg["top"])
            if len(c):
                cv2.putText(out, p, tuple(c[0] + [8, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if not a.no_arms:
        for s in kb.SIDES:
            g = kit.stick[s]
            R = d.geom_xmat[g].reshape(3, 3)
            h = m.geom_size[g][1]
            ends = np.array([d.geom_xpos[g] - R[:, 2] * h, d.geom_xpos[g] + R[:, 2] * h])
            uv = proj(ends)
            if len(uv) == 2:
                cv2.line(out, tuple(uv[0]), tuple(uv[1]), (0, 140, 255), 3)
                cv2.circle(out, tuple(proj(d.site_xpos[kit.tip[s]])[0]), 7, (0, 140, 255), -1)
    meas = kc.OUT / "kit_measured.json"
    if meas.exists():
        for p, v in json.load(open(meas))["pieces"].items():
            c = proj(np.array(v["centre"]))
            if len(c):
                cv2.drawMarker(out, tuple(c[0]), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
    path = kc.OUT / f"overlay_{time.strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(str(path), out)
    print(path)


if __name__ == "__main__":
    main()
