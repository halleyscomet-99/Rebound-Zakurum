"""Shared pieces of the camera kit localisation (robot/cam_calib.py, cam_handeye.py, stick_calib.py, kit_locate.py).

Config: robot/kitcam.yaml (cameras, tag family and sizes, tag id -> piece). Results: data/robot/kitcam/
  <cam>/intrinsics.json  camera matrix + distortion          (cam_calib.py; realsense: factory, written on open)
  <cam>/handeye.json     T_world_cam                         (cam_handeye.py: gripper tags, or cam_touch.py)
  stick_<side>.json      stick tip in the link7 frame        (stick_calib.py)
  kit_measured.json      pieces in the robot frame           (kit_locate.py, all calibrated cameras)
Robot frame = the MuJoCo v1 bimanual model's world (openarm_mujoco/v1/openarm_bimanual.xml), as sim/ded70_layout.yaml.
Real joint angles are taken to be the model's joint angles for each arm (no mirroring): hand-eye residuals check it.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
OUT = ROOT / "data/robot/kitcam"
CFG = yaml.safe_load(open(ROOT / "robot/kitcam.yaml"))


# ------------------------------------------------------------------ cameras
def cam_names():
    return list(CFG["cameras"])


def cam_dir(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


class Camera:
    """One camera of robot/kitcam.yaml `cameras`: type uvc (OpenCV V4L2, MJPG) or realsense (colour stream; factory
    intrinsics are written to data/robot/kitcam/<name>/intrinsics.json on open, so no checkerboard is needed)."""

    def __init__(self, name="head"):
        c = CFG["cameras"][name]
        self.name, self.type = name, c["type"]
        w, h = c["size"]
        if self.type == "uvc":
            self.cap = cv2.VideoCapture(c["device"], cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # YUYV is limited to 800x600
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            for _ in range(5):
                self.cap.read()
        elif self.type == "realsense":
            import pyrealsense2 as rs
            self.rs = rs
            self.pipe, cfg = rs.pipeline(), rs.config()
            if c.get("serial"):
                cfg.enable_device(str(c["serial"]))
            cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, int(c.get("fps", 30)))
            try:
                prof = self.pipe.start(cfg)
            except RuntimeError:                       # USB 2 link: no 1920x1080 colour; factory intrinsics per size
                print(f"realsense: {w}x{h} not available (USB 2 link?) -> 1280x720")
                cfg = rs.config()
                if c.get("serial"):
                    cfg.enable_device(str(c["serial"]))
                cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
                prof = self.pipe.start(cfg)
            sensor = prof.get_device().first_color_sensor()
            if sensor.supports(rs.option.enable_auto_exposure):
                sensor.set_option(rs.option.enable_auto_exposure, 1)
            it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            K = [[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]]
            dev = prof.get_device()
            (cam_dir(name) / "intrinsics.json").write_text(json.dumps(dict(
                K=K, dist=list(it.coeffs), size=[it.width, it.height], source="realsense factory",
                model=str(it.model), serial=dev.get_info(rs.camera_info.serial_number), t=time.strftime("%F %T")),
                indent=1))
            for _ in range(15):                         # auto exposure settles
                self.pipe.wait_for_frames()
        else:
            raise ValueError(self.type)

    def frame(self):
        if self.type == "realsense":
            f = self.pipe.wait_for_frames().get_color_frame()
            return np.asanyarray(f.get_data()).copy()
        for _ in range(3):                    # drop buffered frames: we want the current one
            self.cap.grab()
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return f

    def close(self):
        if self.type == "realsense":
            self.pipe.stop()
        else:
            self.cap.release()


def intrinsics(name="head"):
    p = OUT / name / "intrinsics.json"
    if not p.exists():
        raise SystemExit(f"no intrinsics for camera '{name}': run robot/cam_calib.py --cam {name} "
                         "(a realsense camera writes them when it is opened)")
    j = json.loads(p.read_text())
    return np.array(j["K"]), np.array(j["dist"])


def T_world_cam(name):
    p = OUT / name / "handeye.json"
    if not p.exists():
        return None
    return np.array(json.loads(p.read_text())["T_world_cam"])


# ------------------------------------------------------------------ tags
def detector(small=False):
    """small=True: settings for small / oblique tags (the gripper tags): more detections, filter by id."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if small:
        for k, v in dict(minMarkerPerimeterRate=0.01, adaptiveThreshWinSizeMin=3, adaptiveThreshWinSizeMax=33,
                         adaptiveThreshWinSizeStep=4, polygonalApproxAccuracyRate=0.05,
                         perspectiveRemovePixelPerCell=8, perspectiveRemoveIgnoredMarginPerCell=0.2,
                         errorCorrectionRate=0.8).items():
            setattr(params, k, v)
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CFG["tags"]["family"])),
                                   params)


def tag_size(tid):
    t = CFG["tags"]
    if tid in (t.get("size_m_by_id") or {}):
        return float(t["size_m_by_id"][tid])
    if t.get("pieces") and tid not in t["pieces"] and t.get("gripper_size_m"):
        return float(t["gripper_size_m"])
    return float(t["size_m"])


def tag_poses(img, K, dist, det=None):
    """{id: (T_cam_tag 4x4, reprojection error px, corners)} for every tag in the image (IPPE square)."""
    det = det or detector()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    corners, ids, _ = det.detectMarkers(g)
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        s = tag_size(int(i)) / 2
        obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)   # aruco corner order
        ok, rv, tv = cv2.solvePnP(obj, c[0].astype(np.float64), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        err = float(np.abs(proj.reshape(-1, 2) - c[0]).max())
        out[int(i)] = (to_T(cv2.Rodrigues(rv)[0], tv.ravel()), err, c[0])
    return out


# ------------------------------------------------------------------ transforms
def to_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return to_T(R.T, -R.T @ t)


# ------------------------------------------------------------------ robot model
class FK:
    """Forward kinematics of the v1 bimanual model: T_world_link7(side, q7)."""

    def __init__(self):
        import mujoco
        import drum_sim as ds
        ds.use_model("v1", "right")
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(ds.MJCF))
        self.d = mujoco.MjData(self.m)
        self.qadr = {s: [self.m.jnt_qposadr[self.m.joint(f"openarm_{s}_joint{i}").id] for i in range(1, 8)]
                     for s in ("left", "right")}

    def link7(self, side, q):
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr[side]] = q[:7]
        self.mj.mj_kinematics(self.m, self.d)
        b = self.m.body(f"openarm_{side}_link7").id
        return to_T(self.d.xmat[b].reshape(3, 3).copy(), self.d.xpos[b].copy())


def read_arm(side):
    """Joint angles of one arm, motors OFF (robot/arm_bringup.Arm)."""
    sys.path.insert(0, str(ROOT / "robot"))
    from arm_bringup import Arm
    arm = Arm({"right": "can_right", "left": "can_left"}[side], False, gripper=False)
    arm.refresh()
    time.sleep(0.05)
    q, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
        raise RuntimeError(f"{side} arm: some motor does not reply")
    return np.array(q[:7], float)


def save(name, obj, cam=None):
    d = cam_dir(cam) if cam else OUT
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=1))
    print("saved", d / name)


def stick_tip(side):
    """Stick tip in the link7 frame (stick_calib.py)."""
    p = OUT / f"stick_{side}.json"
    if not p.exists():
        raise SystemExit(f"no stick calibration for {side}: run robot/stick_calib.py {side} add / solve")
    return np.array(json.loads(p.read_text())["tip_link7"])
