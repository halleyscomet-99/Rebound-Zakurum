"""RealSense colour (+ aligned depth) capture on the shared ghost_io clock, with optional recording.

  camera = RealSenseCamera(848, 480, 60)          # or FileCamera("some.mp4") to test without a camera
  camera.start(); ...; camera.latest -> (idx, t, bgr, depth_or_None)
  camera.start_recording(take_dir / "camera"); ...; camera.stop_recording()

Recording writes, inside <take>/camera/:
  color.mp4       H.264, one video frame per captured frame (NOT constant rate if frames drop)
  depth.mkv       16-bit depth aligned to colour, lossless FFV1 (gray16le); units = depth_scale metres
  frames.csv      frame,t_host,t_dev_ms,domain,fnum   - row i = video frame i
  intrinsics.json colour intrinsics + depth_scale (deproject pixels to metres)
Use frame_times() to get each frame's time on the shared clock.
"""
import csv
import json
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from ghost_io import now, T0_WALL


class _FfmpegSink(threading.Thread):
    """Pipes raw frames into ffmpeg from its own thread so encoding never stalls capture."""

    def __init__(self, path, w, h, fps, pix_fmt, codec_args):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=240)
        self.dropped = 0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", *codec_args, str(path)], stdin=subprocess.PIPE)
        self.start()

    def put(self, arr):
        try:
            self.q.put_nowait(arr)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def run(self):
        while True:
            arr = self.q.get()
            if arr is None:
                break
            self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.close()
        self.proc.wait()

    def close(self):
        self.q.put(None)
        self.join()


class _Recorder:
    def __init__(self, out, w, h, fps, depth, intrinsics):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.out, self.n = out, 0
        self.color = _FfmpegSink(out / "color.mp4", w, h, fps, "bgr24",
                                 ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"])
        self.depth = _FfmpegSink(out / "depth.mkv", w, h, fps, "gray16le",
                                 ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gray16le"]) if depth else None
        self.fh = open(out / "frames.csv", "w", newline="")
        self.w = csv.writer(self.fh)
        self.w.writerow(["frame", "t_host", "t_dev_ms", "domain", "fnum"])
        if intrinsics:
            (out / "intrinsics.json").write_text(json.dumps(intrinsics, indent=2))

    def write(self, t, bgr, depth, t_dev, domain, fnum):
        # colour and depth must stay frame-aligned: drop both or neither
        if not self.color.put(bgr):
            return
        if self.depth is not None:
            self.depth.put(depth if depth is not None else np.zeros(bgr.shape[:2], np.uint16))
        self.w.writerow([self.n, f"{t:.6f}", f"{t_dev:.3f}", domain, fnum])
        self.n += 1

    def close(self):
        self.color.close()
        if self.depth is not None:
            self.depth.close()
        self.fh.close()
        return {"frames": self.n, "dropped_encoder": self.color.dropped}


class _CameraBase(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.latest = None          # (idx, t, bgr, depth)
        self.idx = 0
        self.error = None
        self.ready = threading.Event()
        self.stop_flag = threading.Event()
        self.intrinsics = None
        self.rec = None
        self.rec_lock = threading.Lock()
        self.fps_meas = 0.0
        self._fps_t = []

    def _publish(self, t, bgr, depth, t_dev, domain, fnum):
        self.latest = (self.idx, t, bgr, depth)
        self.idx += 1
        self._fps_t.append(t)
        if len(self._fps_t) > 60:
            self._fps_t.pop(0)
            self.fps_meas = (len(self._fps_t) - 1) / max(self._fps_t[-1] - self._fps_t[0], 1e-6)
        with self.rec_lock:
            if self.rec:
                self.rec.write(t, bgr, depth, t_dev, domain, fnum)

    def start_recording(self, out):
        with self.rec_lock:
            self.rec = _Recorder(out, self.w, self.h, self.fps, self.has_depth, self.intrinsics)

    def stop_recording(self):
        with self.rec_lock:
            rec, self.rec = self.rec, None
        return rec.close() if rec else None

    def close(self):
        self.stop_recording()
        self.stop_flag.set()
        if self.is_alive():
            self.join(3)


class RealSenseCamera(_CameraBase):
    def __init__(self, w=848, h=480, fps=60, depth=True, serial=None, exposure=None):
        """exposure: manual colour exposure in the sensor's raw units (D400 RGB: 1 unit = 100 us, so 30 = 3 ms);
        None keeps auto exposure. Short exposure = less swing blur but needs bright light."""
        super().__init__()
        self.w, self.h, self.fps, self.has_depth, self.serial = w, h, fps, depth, serial
        self.exposure = exposure
        self.name = "RealSense"

    def run(self):
        try:
            import pyrealsense2 as rs
            ctx = rs.context()
            devs = list(ctx.query_devices())
            if not devs:
                raise RuntimeError("no RealSense found (USB3 cable/port? try realsense-viewer)")
            dev = devs[0]
            self.name = f"{dev.get_info(rs.camera_info.name)} #{dev.get_info(rs.camera_info.serial_number)}"
            usb = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
            if usb.startswith("2"):
                print(f"WARNING: RealSense on USB {usb} - use a USB3 port/cable for 60 fps + depth")
            pipe, cfg = rs.pipeline(), rs.config()
            if self.serial:
                cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, self.w, self.h, rs.format.bgr8, self.fps)
            if self.has_depth:
                cfg.enable_stream(rs.stream.depth, self.w, self.h, rs.format.z16, self.fps)
            prof = pipe.start(cfg)
            align = rs.align(rs.stream.color) if self.has_depth else None
            if self.exposure:
                for sen in prof.get_device().query_sensors():
                    if sen.is_color_sensor() if hasattr(sen, "is_color_sensor") else "RGB" in sen.get_info(rs.camera_info.name):
                        sen.set_option(rs.option.enable_auto_exposure, 0)
                        sen.set_option(rs.option.exposure, float(self.exposure))
            ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            scale = prof.get_device().first_depth_sensor().get_depth_scale() if self.has_depth else None
            self.intrinsics = {"camera": self.name, "usb": usb, "w": ci.width, "h": ci.height, "fx": ci.fx,
                               "fy": ci.fy, "ppx": ci.ppx, "ppy": ci.ppy, "model": str(ci.model),
                               "coeffs": list(ci.coeffs), "depth_scale": scale, "fps": self.fps,
                               "t0_wall": T0_WALL, "exposure": self.exposure}
            self.ready.set()
            while not self.stop_flag.is_set():
                fs = pipe.wait_for_frames(2000)
                t = now()
                if align:
                    fs = align.process(fs)
                c = fs.get_color_frame()
                if not c:
                    continue
                d = fs.get_depth_frame() if align else None
                bgr = np.asanyarray(c.get_data()).copy()
                depth = np.asanyarray(d.get_data()).copy() if d else None
                self._publish(t, bgr, depth, c.get_timestamp(), str(c.get_frame_timestamp_domain()).split(".")[-1],
                              c.get_frame_number())
            pipe.stop()
        except Exception as e:
            self.error = e
            self.ready.set()


class FileCamera(_CameraBase):
    """Plays a video file in real time as if it were a camera (UI / recording tests without hardware)."""

    def __init__(self, path, w=848, loop=True):
        super().__init__()
        import cv2
        self.path, self.loop = str(path), loop
        cap = cv2.VideoCapture(self.path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
        sw, sh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        self.w, self.h = w, int(round(sh * w / sw / 2) * 2)
        self.has_depth = False
        self.name = f"file {Path(path).name}"

    def run(self):
        import cv2
        try:
            cap = cv2.VideoCapture(self.path)
            self.ready.set()
            t_next = time.perf_counter()
            n = 0
            while not self.stop_flag.is_set():
                ok, f = cap.read()
                if not ok:
                    if not self.loop:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                t_next += 1 / self.fps
                dt = t_next - time.perf_counter()
                if dt > 0:
                    time.sleep(dt)
                f = cv2.resize(f, (self.w, self.h), interpolation=cv2.INTER_AREA)
                self._publish(now(), f, None, n * 1000 / self.fps, "file", n)
                n += 1
        except Exception as e:
            self.error = e
            self.ready.set()


def frame_times(frames_csv, intrinsics=None):
    """Time of every recorded frame on the shared clock (seconds, same as emg/midi 't').

    global_time domain: the device timestamp is already in host wall-clock ms (exposure-based), so
    t = t_dev/1000 - t0_wall. Otherwise fit t_host = a + b * t_dev and shift onto the lower envelope
    (earliest arrivals), like the EMG timeline.
    """
    import pandas as pd
    fr = pd.read_csv(frames_csv)
    if len(fr) < 2:
        return fr.t_host.values
    t0_wall = (intrinsics or {}).get("t0_wall")
    if t0_wall and str(fr.domain.iloc[0]).lower() == "global_time":
        return fr.t_dev_ms.values / 1000.0 - t0_wall
    b, a = np.polyfit(fr.t_dev_ms.values, fr.t_host.values, 1)
    fit = a + b * fr.t_dev_ms.values
    return fit + np.percentile(fr.t_host.values - fit, 5)
