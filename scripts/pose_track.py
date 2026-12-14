"""Body pose (MediaPipe Pose Landmarker, 33 points) live from a camera, or offline over a recorded take.

  python pose_track.py --session 2026-10-15_S01 --take T01_alt_medium          # offline, heavy model
  python pose_track.py --session 2026-10-08_S01 --all                          # every kept take

Offline source: <take>/camera/color.mp4 (+ depth.mkv -> 3-D points) if the take was recorded with the
RealSense, otherwise the session's phone video that covers the take (video/*.sync.json).
Output: <take>/pose.csv, one row per video frame:
  t (shared clock), frame, then for each landmark j: j_x j_y (normalised 0-1 image coords), j_v (visibility),
  and j_X j_Y j_Z (metres, camera frame; only with depth).
"""
import argparse
import os
import subprocess
import threading
import time

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
from ghost_io import ROOT  # noqa: E402

MODELS = ROOT / "models"
NAMES = ["nose", "l_eye_in", "l_eye", "l_eye_out", "r_eye_in", "r_eye", "r_eye_out", "l_ear", "r_ear",
         "mouth_l", "mouth_r", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
         "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb", "l_hip", "r_hip", "l_knee",
         "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel", "l_foot", "r_foot"]
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (15, 17), (15, 19),
         (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20), (23, 25), (24, 26), (25, 27), (26, 28),
         (0, 7), (0, 8)]
ARM = {"right": (12, 14, 16, 20), "left": (11, 13, 15, 19)}  # shoulder, elbow, wrist, index knuckle


def make_landmarker(model="full", video=True):
    from mediapipe.tasks.python import vision, BaseOptions
    path = MODELS / f"pose_landmarker_{model}.task"
    if not path.exists():
        raise SystemExit(f"missing {path}; download from https://storage.googleapis.com/mediapipe-models/"
                         f"pose_landmarker/pose_landmarker_{model}/float16/latest/pose_landmarker_{model}.task")
    opt = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_poses=1, min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3)
    return vision.PoseLandmarker.create_from_options(opt)


def detect(lm, bgr, ts_ms):
    """-> (33, 3) array of x, y (normalised), visibility; or None."""
    import cv2
    import mediapipe as mp
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    r = lm.detect_for_video(img, int(ts_ms))
    if not r.pose_landmarks:
        return None
    return np.array([(p.x, p.y, p.visibility) for p in r.pose_landmarks[0]], float)


def lift_3d(kp, depth, intr):
    """Deproject every landmark with the median depth of a 5x5 patch -> (33, 3) metres (NaN if no depth)."""
    out = np.full((len(kp), 3), np.nan)
    if kp is None or depth is None or not intr:
        return out
    h, w = depth.shape
    for j, (x, y, _) in enumerate(kp):
        u, v = int(round(x * w)), int(round(y * h))
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            continue
        patch = depth[v - 2:v + 3, u - 2:u + 3].astype(float)
        patch = patch[patch > 0]
        if not len(patch):
            continue
        z = np.median(patch) * intr["depth_scale"]
        sx, sy = intr["w"] / w, intr["h"] / h
        out[j] = ((u * sx - intr["ppx"]) / intr["fx"] * z, (v * sy - intr["ppy"]) / intr["fy"] * z, z)
    return out


def angle(a, b, c):
    """Angle at b (degrees) between b->a and b->c; works for 2-D or 3-D points."""
    v1, v2 = np.asarray(a, float) - b, np.asarray(c, float) - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if not np.isfinite(n) or n < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def arm_angles(kp, xyz, arm, aspect):
    """Elbow and wrist angles of the playing arm; 3-D if depth is available, else image-plane."""
    s, e, w, i = ARM[arm]
    if xyz is not None and np.isfinite(xyz[[s, e, w, i]]).all():
        P, dim = xyz, "3D"
    elif kp is not None:
        P, dim = kp[:, :2] * [aspect, 1.0], "2D"
    else:
        return np.nan, np.nan, ""
    return angle(P[s], P[e], P[w]), angle(P[e], P[w], P[i]), dim


def header():
    cols = ["t", "frame"]
    for n in NAMES:
        cols += [f"{n}_x", f"{n}_y", f"{n}_v", f"{n}_X", f"{n}_Y", f"{n}_Z"]
    return cols


def row(t, frame, kp, xyz):
    vals = [f"{t:.6f}", str(frame)]
    for j in range(33):
        if kp is None:
            vals += [""] * 6
        else:
            vals += [f"{kp[j, 0]:.5f}", f"{kp[j, 1]:.5f}", f"{kp[j, 2]:.3f}"]
            vals += ["" if not np.isfinite(v) else f"{v:.4f}" for v in xyz[j]]
    return ",".join(vals)


def load_pose(path):
    """pose.csv -> (t (n,), kp (n, 33, 3) with NaN rows where nothing was detected, xyz (n, 33, 3))."""
    import pandas as pd
    df = pd.read_csv(path)
    kp = np.stack([df[[f"{n}_x", f"{n}_y", f"{n}_v"]].values for n in NAMES], axis=1)
    xyz = np.stack([df[[f"{n}_X", f"{n}_Y", f"{n}_Z"]].values for n in NAMES], axis=1)
    return df.t.values, kp, xyz


class PoseTracker(threading.Thread):
    """Runs on the newest camera frame (skips frames when busy). latest = (frame_idx, t, kp, xyz)."""

    def __init__(self, camera, model="full"):
        super().__init__(daemon=True)
        self.cam, self.model = camera, model
        self.latest = None
        self.stop_flag = threading.Event()
        self.fh = None
        self.lock = threading.Lock()
        self.hz = 0.0
        self.error = None

    def start_recording(self, path):
        with self.lock:
            self.fh = open(path, "w")
            self.fh.write(",".join(header()) + "\n")

    def stop_recording(self):
        with self.lock:
            if self.fh:
                self.fh.close()
            self.fh = None

    def run(self):
        try:
            lm = make_landmarker(self.model)
        except BaseException as e:
            self.error = e
            return
        last, last_ts, n, t_hz = -1, -1, 0, time.time()
        while not self.stop_flag.is_set():
            cur = self.cam.latest
            if cur is None or cur[0] == last:
                time.sleep(0.003)
                continue
            idx, t, bgr, depth = cur
            last = idx
            ts = max(int(t * 1000), last_ts + 1)   # landmarker needs strictly increasing timestamps
            last_ts = ts
            kp = detect(lm, bgr, ts)
            xyz = lift_3d(kp, depth, self.cam.intrinsics) if kp is not None else None
            self.latest = (idx, t, kp, xyz)
            with self.lock:
                if self.fh:
                    self.fh.write(row(t, idx, kp, xyz if xyz is not None else np.full((33, 3), np.nan)) + "\n")
            n += 1
            if time.time() - t_hz > 1:
                self.hz, n, t_hz = n / (time.time() - t_hz), 0, time.time()
        lm.close()

    def close(self):
        self.stop_flag.set()
        if self.is_alive():
            self.join(2)
        self.stop_recording()


# ---------------- offline ----------------
def _depth_reader(path, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray16le", "-"],
                         stdout=subprocess.PIPE)
    n = w * h * 2
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            return
        yield np.frombuffer(buf, np.uint16).reshape(h, w)


def take_video(sd, td):
    """-> dict(path, times (per frame, shared clock) or mapping, depth path, intrinsics) for a take."""
    import json
    from rs_camera import frame_times
    cam = td / "camera"
    if (cam / "color.mp4").exists():
        intr = json.loads((cam / "intrinsics.json").read_text()) if (cam / "intrinsics.json").exists() else None
        return {"path": cam / "color.mp4", "times": frame_times(cam / "frames.csv", intr),
                "depth": cam / "depth.mkv" if (cam / "depth.mkv").exists() else None, "intr": intr, "kind": "realsense"}
    import cv2
    meta = json.loads((td / "meta.json").read_text())
    best, best_ov = None, 0.0
    for sj in sorted((sd / "video").glob("*.sync.json")):
        sy = json.loads(sj.read_text())
        mp4 = sj.with_name(sj.name[: -len(".sync.json")] + ".mp4")
        if not mp4.exists():
            continue
        cap = cv2.VideoCapture(str(mp4))
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
        cap.release()
        # host t -> video t: video_t = a + b * (t0_wall + t - creationdate); keep the video covering most of the take
        vs, ve = (sy["a"] + sy["b"] * (meta["t0_wall"] + t - sy["creationdate_epoch"]) for t in (meta["t_start"], meta["t_stop"]))
        ov = max(0.0, min(ve, dur) - max(vs, 0.0))
        if ov > best_ov:
            best, best_ov = {"path": mp4, "sync": sy, "t0_wall": meta["t0_wall"], "depth": None, "intr": None,
                             "kind": "phone", "t_range": (meta["t_start"], meta["t_stop"])}, ov
    return best
    return None


def process_take(sd, td, model, width=960):
    import cv2
    v = take_video(sd, td)
    if v is None:
        print(f"  {td.name}: no video found, skipped")
        return
    lm = make_landmarker(model)
    cap = cv2.VideoCapture(str(v["path"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dgen = _depth_reader(v["depth"], W, H) if v["depth"] else None
    if v["kind"] == "phone":
        sy = v["sync"]
        to_vid = lambda t: sy["a"] + sy["b"] * (v["t0_wall"] + t - sy["creationdate_epoch"])
        to_host = lambda vt: (vt - sy["a"]) / sy["b"] + sy["creationdate_epoch"] - v["t0_wall"]
        f0 = max(0, int(to_vid(v["t_range"][0] - 1.0) * fps))
        f1 = int(to_vid(v["t_range"][1] + 1.0) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    else:
        f0, f1 = 0, len(v["times"]) - 1
    out = open(td / "pose.csv", "w")
    out.write(",".join(header()) + "\n")
    n_det, f, t0 = 0, f0, time.time()
    while f <= f1:
        ok, bgr = cap.read()
        if not ok:
            break
        depth = next(dgen, None) if dgen else None
        t = v["times"][f] if v["kind"] == "realsense" else to_host(f / fps)
        small = cv2.resize(bgr, (width, int(H * width / W))) if W > width else bgr
        kp = detect(lm, small, f * 1000.0 / fps)
        xyz = lift_3d(kp, depth, v["intr"]) if kp is not None else np.full((33, 3), np.nan)
        out.write(row(t, f, kp, xyz) + "\n")
        n_det += kp is not None
        f += 1
    out.close()
    lm.close()
    n = f - f0
    print(f"  {td.name}: {n} frames from {v['path'].name} ({v['kind']}), person found in {n_det}/{n} "
          f"({100 * n_det / max(n, 1):.0f}%), {n / (time.time() - t0):.0f} fps -> pose.csv")


if __name__ == "__main__":
    import json
    from ghost_io import session_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--take", nargs="*", default=[])
    ap.add_argument("--all", action="store_true", help="every kept take")
    ap.add_argument("--model", default="heavy", choices=["lite", "full", "heavy"])
    a = ap.parse_args()
    sd = session_dir(a.session)
    tds = [sd / "takes" / t for t in a.take]
    if a.all:
        tds = [td for td in sorted((sd / "takes").glob("T*"))
               if json.loads((td / "meta.json").read_text()).get("status") == "keep"]
    for td in tds:
        process_take(sd, td, a.model)
