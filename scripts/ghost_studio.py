"""GHOST Studio: record and review takes with video + body pose + drum hits + 8-channel EMG.

Live (record with RealSense + Myo + DED-70, built-in metronome, same take list as record_session.py):
  python ghost_studio.py --session 2026-10-15_S01
  python ghost_studio.py --session ... --camera-file some.mp4 --no-myo --no-midi     # UI test, no hardware
Replay a recorded take (RealSense take, or a Week-1 take with a synced phone video):
  python ghost_studio.py --session 2026-10-08_S01 --replay T07_alt_medium_r3

Keys  live:   R record   Space/Enter stop   K keep   X redo (marks this one bad)
      replay: Space play/pause   <- -> previous/next hit   , . one frame   [ ] speed
"""
import argparse
import collections
import json
import os
import queue
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "2")
import cv2  # noqa: E402
# opencv-contrib (pulled in by mediapipe) points Qt at its own plugin folder; let PySide6 use its own
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
import ctypes.util  # noqa: E402
if not ctypes.util.find_library("xcb-cursor"):
    # Qt >= 6.5 needs libxcb-cursor0 (sudo apt install libxcb-cursor0); fall back to a copy in .venv/syslib
    _lib = os.path.join(os.path.dirname(__file__), "..", ".venv", "syslib", "libxcb-cursor.so.0")
    if os.path.exists(_lib):
        ctypes.CDLL(_lib, mode=ctypes.RTLD_GLOBAL)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from emg_proc import FS, CH, OnlineEMG, envelope, cci, load_emg  # noqa: E402
from ghost_io import ROOT, CONFIG, T0_WALL, load_json, save_json, session_dir, now  # noqa: E402
import pose_track as pt  # noqa: E402

GROUP_COL = {"flexor": "#2a78d6", "extensor": "#eb6834", "other": "#8a929c"}
LABEL_COL = {"free": "#1baf7a", "g0": "#1baf7a", "g1": "#8fb83a", "g2": "#d19a1f", "g3": "#7b4fd6",
             "dead": "#7b4fd6", "double": "#2a9fd6", "buzz": "#d14f8a"}
BG, FG, GRID = "#14171c", "#e6e9ee", "#2a2f37"
pg.setConfigOptions(antialias=True, background=BG, foreground=FG)


# ======================================================================
# channel meaning (from this wearing's calibration)
# ======================================================================
def channel_info(sd):
    meta = load_json(sd / "session_meta.json")
    cal = load_json(sd / "calib" / "mvc.json")
    F, E = meta["myo"]["flexor_channels"], meta["myo"]["extensor_channels"]
    mvc = np.array(cal["mvc"])
    tm = {k: np.array(v) / mvc for k, v in cal["task_mean"].items()}
    info = []
    for c in range(8):
        f, e, g = tm["flex"][c], tm["ext"][c], tm["fist"][c]
        group = "flexor" if c in F else "extensor" if c in E else "other"
        if f >= 0.6 and e < 0.5:
            role = "palm side: wrist/finger flexors (bend wrist down, squeeze)"
        elif e >= 0.6 and f < 0.5:
            role = "back side: wrist/finger extensors (lift hand, open fingers)"
        elif f >= 0.6 and e >= 0.6:
            role = "border pod: picks up both flexors and extensors"
        elif g >= 0.6:
            role = "grip-dominant: strong in a fist, weak in single wrist moves"
        else:
            role = "weak in all calibration moves"
        info.append({"ch": c, "group": group, "role": role, "fist": g, "flex": f, "ext": e,
                     "in_cci": c in F + E, "side": e - f})
    return info, F, E, mvc, meta


def upper_info(sd):
    """Biceps/triceps channels + MVC of the upper-arm Myo (calibrate_upper.py), or None."""
    cal = load_json(sd / "calib" / "mvc_upper.json")
    if not cal:
        return None
    return {"mvc": np.array(cal["mvc"]), "bic": cal["biceps_channels"], "tri": cal["triceps_channels"]}


def k_ref(session):
    """lo/hi for k = clip((CCI-lo)/(hi-lo)): median pre-CCI of free / dead hits (as live_stiffness.py)."""
    sp = ROOT / "data" / "processed" / session / "strikes.csv"
    lo, hi = 0.3, 1.0
    if sp.exists():
        st = pd.read_csv(sp)
        st = st[(st.role == "primary") & st.stroke.isin(["free", "dead"])]
        if (st.get("design") == "alt").any():
            st = st[st.design == "alt"]
        if len(st):
            lo, hi = float(st[st.stroke == "free"].pre_cci.median()), float(st[st.stroke == "dead"].pre_cci.median())
    return lo, hi


# ======================================================================
# widgets
# ======================================================================
class VideoView(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setStyleSheet(f"background:#000; color:{FG}")
        self.setText("no video")

    def show_bgr(self, img):
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        q = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        self.setPixmap(QtGui.QPixmap.fromImage(q).scaled(self.size(), QtCore.Qt.KeepAspectRatio,
                                                         QtCore.Qt.SmoothTransformation))


class PodRing(QtWidgets.QWidget):
    """Myo pods around the forearm, coloured by group, filled by current activation (%MVC)."""

    def __init__(self, info):
        super().__init__()
        self.info, self.level = info, np.zeros(8)
        top = int(np.argmax([i["side"] for i in info]))  # most extensor-dominant pod drawn at the top
        self.ang = {c: 90 - (c - top) * 45 for c in range(8)}
        self.setMinimumSize(230, 230)
        self.setToolTip("Myo band seen along the forearm. Pod order is the band's channel order; the most "
                        "extension-dominant pod (from calibration) is drawn at the top.")

    def set_level(self, lv):
        self.level = np.clip(np.nan_to_num(lv), 0, 1)
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy, R = w / 2, h / 2 + 4, min(w, h) / 2 - 38
        p.setPen(QtGui.QPen(QtGui.QColor(GRID), 10))
        p.drawEllipse(QtCore.QPointF(cx, cy), R, R)
        p.setPen(QtGui.QColor("#9aa3ad"))
        f = p.font(); f.setPointSize(8); p.setFont(f)
        p.drawText(QtCore.QRectF(0, 0, w, 16), QtCore.Qt.AlignCenter, "back of forearm (extensors)")
        p.drawText(QtCore.QRectF(0, h - 16, w, 16), QtCore.Qt.AlignCenter, "palm side (flexors)")
        for i in self.info:
            c = i["ch"]
            a = np.radians(self.ang[c])
            x, y = cx + R * np.cos(a), cy - R * np.sin(a)
            col = QtGui.QColor(GROUP_COL[i["group"]])
            fill = QtGui.QColor(col)
            fill.setAlphaF(0.15 + 0.85 * float(self.level[c]))
            p.setPen(QtGui.QPen(col, 2))
            p.setBrush(fill)
            p.drawRoundedRect(QtCore.QRectF(x - 17, y - 13, 34, 26), 6, 6)
            p.setPen(QtGui.QColor("#ffffff"))
            f.setPointSize(9); f.setBold(True); p.setFont(f)
            p.drawText(QtCore.QRectF(x - 17, y - 13, 34, 26), QtCore.Qt.AlignCenter, f"ch{c}")
        f.setBold(False); f.setPointSize(8); p.setFont(f)
        y0 = cy - 22
        for g in ("flexor", "extensor", "other"):
            p.setPen(QtGui.QColor(GROUP_COL[g]))
            p.drawText(QtCore.QRectF(cx - 50, y0, 100, 14), QtCore.Qt.AlignCenter,
                       {"flexor": "flexor group", "extensor": "extensor group", "other": "not in CCI"}[g])
            y0 += 15


class Glossary(QtWidgets.QLabel):
    TEXT = ("<b>EMG raw</b> Myo counts (−128…127), 200 Hz. &nbsp; <b>envelope</b> 20–90 Hz band-pass, 60 Hz notch, "
            "30 ms RMS, ÷ this wearing's MVC → %MVC (100 % = max effort in calibration). &nbsp; "
            "<b>flex / ext</b> mean envelope of the flexor / extensor group. &nbsp; "
            "<b>CCI</b> co-contraction = min/max × (flex+ext): high when both sides are on together. &nbsp; "
            "<b>k</b> stiffness 0…1 = (CCI−lo)/(hi−lo); lo/hi = median CCI before free / dead hits. &nbsp; "
            "<b>velocity</b> DED-70 MIDI 1–127. &nbsp; <b>elbow / wrist</b> joint angles of the playing arm "
            "from pose (3D with depth, else image plane; 180° = straight).")

    def __init__(self):
        super().__init__(self.TEXT)
        self.setWordWrap(True)
        self.setStyleSheet("color:#9aa3ad; font-size:11px; padding:2px 6px")


# ======================================================================
# data sources
# ======================================================================
class Replay:
    """All data of one recorded take, indexed by time on the shared clock."""

    def __init__(self, sd, td, info, F, E, mvc, lohi):
        self.td = td
        self.meta = load_json(td / "meta.json")
        emg = load_emg(td / "emg.csv")
        self.t = emg.t_fit.values
        self.raw = emg[CH].values.astype(float)
        self.env = envelope(self.raw) / mvc
        self.flex, self.ext = self.env[:, F].mean(1), self.env[:, E].mean(1)
        self.cci = cci(self.flex, self.ext)
        lo, hi = lohi
        self.k = np.clip((self.cci - lo) / max(hi - lo, 1e-6), 0, 1)
        mid = pd.read_csv(td / "midi.csv")
        on = mid[mid.type == "note_on"]
        self.hits = pd.DataFrame({"t": on.t.values, "note": on.note.values.astype(int),
                                  "vel": on.velocity.values.astype(int), "label": "", "role": ""})
        sp = ROOT / "data" / "processed" / sd.name / "strikes.csv"
        if sp.exists():
            st = pd.read_csv(sp)
            st = st[st["take"] == td.name]
            for _, r in st.iterrows():
                j = int(np.argmin(np.abs(self.hits.t.values - r.t_onset)))
                if abs(self.hits.t.values[j] - r.t_onset) < 0.05:
                    lab = r.stroke if pd.isna(r.get("grip_level")) else f"g{int(r.grip_level)}"
                    self.hits.loc[j, ["label", "role"]] = [lab, r.role]
        self.beats = pd.read_csv(td / "beats.csv") if (td / "beats.csv").exists() else None
        if self.beats is not None and not self.hits.label.astype(bool).any():
            for j, ht in enumerate(self.hits.t.values):
                b = int(np.argmin(np.abs(self.beats.t.values - ht)))
                self.hits.loc[j, "label"] = str(self.beats.label.values[b])
        self.video = pt.take_video(sd, td)
        self.cap, self.cur, self.frame = None, -10, None
        if self.video:
            self.cap = cv2.VideoCapture(str(self.video["path"]))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            self.nframes = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pose = None
        for name in ("pose.csv", "pose_live.csv"):
            if (td / name).exists():
                self.pose = pt.load_pose(td / name)
                self.pose_src = name
                break
        self.t0 = max(self.t[0], self.meta.get("t_start", self.t[0]))
        self.t1 = min(self.t[-1], self.meta.get("t_stop", self.t[-1]))
        self.offset_ms = 0.0
        self.upper = None
        up = upper_info(sd)
        if up and (td / "emg2.csv").exists():
            e2 = load_emg(td / "emg2.csv")
            env2 = envelope(e2[CH].values.astype(float)) / up["mvc"]
            self.upper = (e2.t_fit.values, env2[:, up["bic"]].mean(1), env2[:, up["tri"]].mean(1))

    def window2(self, a, b):
        if self.upper is None:
            return None
        t, bi, tr = self.upper
        i0, i1 = np.searchsorted(t, [a, b])
        return t[i0:i1], bi[i0:i1], tr[i0:i1]

    def frame_index(self, t):
        t = t - self.offset_ms / 1000
        v = self.video
        if v["kind"] == "realsense":
            return int(np.clip(np.searchsorted(v["times"], t), 0, len(v["times"]) - 1))
        sy = v["sync"]
        return int(round((sy["a"] + sy["b"] * (v["t0_wall"] + t - sy["creationdate_epoch"])) * self.fps))

    def frame_time(self, i):
        v = self.video
        if v["kind"] == "realsense":
            return v["times"][i]
        sy = v["sync"]
        return (i / self.fps - sy["a"]) / sy["b"] + sy["creationdate_epoch"] - v["t0_wall"]

    def get_frame(self, t, width=960):
        if not self.cap:
            return None, None
        i = int(np.clip(self.frame_index(t), 0, self.nframes - 1))
        if i != self.cur:
            if not (self.cur < i <= self.cur + 6):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                self.cur = i - 1
            while self.cur < i:
                ok, f = self.cap.read()
                if not ok:
                    break
                self.cur += 1
                self.frame = f
            if self.frame is not None and self.frame.shape[1] > width:
                h = int(self.frame.shape[0] * width / self.frame.shape[1])
                self.frame = cv2.resize(self.frame, (width, h), interpolation=cv2.INTER_AREA)
        return self.frame, i

    def pose_at(self, t):
        if self.pose is None:
            return None, None
        pt_, kp, xyz = self.pose
        j = int(np.clip(np.searchsorted(pt_, t), 1, len(pt_) - 1))
        j = j - 1 if abs(pt_[j - 1] - t) < abs(pt_[j] - t) else j
        if abs(pt_[j] - t) > 0.1 or np.isnan(kp[j, 0, 0]):
            return None, None
        return kp[j], xyz[j]

    def window(self, a, b):
        i0, i1 = np.searchsorted(self.t, [a, b])
        s = slice(i0, i1)
        return self.t[s], self.raw[s], self.env[s], self.cci[s], self.k[s]


class Live:
    """Myo + MIDI + camera + pose; ring buffers for display, optional recording."""

    def __init__(self, a, mvc, F, E, lohi, upper=None):
        from ghost_io import MyoStream, MidiStream, wait_for_myo
        self.q = queue.Queue()
        self.rec_q = None
        self.F, self.E, self.lohi = F, E, lohi
        self.proc = OnlineEMG(mvc)
        n = int(FS * 12)
        self.buf = {k: collections.deque(maxlen=n) for k in ("t", "raw", "env", "cci", "k")}
        self.offs = collections.deque(maxlen=400)
        self.hits = collections.deque(maxlen=400)
        self.myo = self.midi = self.cam = self.pose = None
        self.status = {}
        if not a.no_myo:
            self.myo = MyoStream(self.q)
            self.myo.start()
            print("Connecting to Myo ...")
            wait_for_myo(self.myo)
        self.myo2, self.upper = None, None
        self.buf2 = {k: collections.deque(maxlen=n) for k in ("t", "bic", "tri")}
        self.offs2 = collections.deque(maxlen=400)
        if a.myo2:
            if upper is None:
                print("WARNING: --myo2 without calib/mvc_upper.json: upper-arm EMG is recorded but not shown "
                      "(run calibrate_upper.py)")
            self.myo2 = MyoStream(self.q, tag="2")
            self.myo2.start()
            print("Connecting to the upper-arm Myo ...")
            wait_for_myo(self.myo2)
            if upper is not None:
                self.upper, self.proc2 = upper, OnlineEMG(upper["mvc"])
        if not a.no_midi:
            try:
                self.midi = MidiStream(self.q, a.port)
            except RuntimeError as e:
                print(f"MIDI: {e}  (continuing without drum hits)")
        if not a.no_camera:
            from rs_camera import RealSenseCamera, FileCamera
            if a.camera_file:
                self.cam = FileCamera(a.camera_file)
            else:
                w, h = map(int, a.res.split("x"))
                self.cam = RealSenseCamera(w, h, a.fps, depth=not a.no_depth, exposure=a.exposure)
            self.cam.start()
            self.cam.ready.wait(15)
            if self.cam.error:
                print(f"Camera: {self.cam.error}  (continuing without video)")
                self.cam = None
            else:
                print(f"Camera: {self.cam.name} {self.cam.w}x{self.cam.h}@{self.cam.fps}")
                if a.pose_model != "off":
                    self.pose = pt.PoseTracker(self.cam, a.pose_model)
                    self.pose.start()

    def pump(self):
        rows, rows2 = [], []
        while True:
            try:
                it = self.q.get_nowait()
            except queue.Empty:
                break
            if self.rec_q is not None:
                self.rec_q.put(it)
            if it[0] == "emg":
                rows.append(it)
            elif it[0] == "emg2":
                rows2.append(it)
            elif it[0] == "midi" and it[2] == "note_on":
                self.hits.append((it[1], it[3], it[4]))
        if rows2 and self.upper is not None:
            for r in rows2:
                self.offs2.append(r[1] - r[2] / FS)
            off2 = min(self.offs2)
            _, env2 = self.proc2.feed(np.array([r[3] for r in rows2], float))
            for j, r in enumerate(rows2):
                self.buf2["t"].append(off2 + r[2] / FS)
                self.buf2["bic"].append(env2[j, self.upper["bic"]].mean())
                self.buf2["tri"].append(env2[j, self.upper["tri"]].mean())
        if not rows:
            return
        x = np.array([r[3] for r in rows], float)
        for r in rows:
            self.offs.append(r[1] - r[2] / FS)
        off = min(self.offs)  # earliest-arrival line: removes BLE burst jitter from the display timeline
        _, env = self.proc.feed(x)
        f, e = env[:, self.F].mean(1), env[:, self.E].mean(1)
        c = cci(f, e)
        lo, hi = self.lohi
        k = np.clip((c - lo) / max(hi - lo, 1e-6), 0, 1)
        for j, r in enumerate(rows):
            self.buf["t"].append(off + r[2] / FS)
            self.buf["raw"].append(x[j])
            self.buf["env"].append(env[j])
            self.buf["cci"].append(c[j])
            self.buf["k"].append(k[j])

    def window(self, a, b):
        if not self.buf["t"]:
            z = np.zeros((0, 8))
            return np.zeros(0), z, z, np.zeros(0), np.zeros(0)
        t = np.fromiter(self.buf["t"], float)
        i0 = np.searchsorted(t, a)
        sl = lambda key: np.array(list(self.buf[key])[i0:])
        return t[i0:], sl("raw"), sl("env"), sl("cci"), sl("k")

    def window2(self, a, b):
        if self.upper is None or not self.buf2["t"]:
            return None
        t = np.fromiter(self.buf2["t"], float)
        i0 = np.searchsorted(t, a)
        return t[i0:], np.array(list(self.buf2["bic"])[i0:]), np.array(list(self.buf2["tri"])[i0:])

    def close(self):
        for d in (self.pose, self.cam, self.myo, self.myo2):
            if d:
                d.close()
        if self.midi:
            self.midi.close()


# ======================================================================
# main window
# ======================================================================
class Studio(QtWidgets.QMainWindow):
    def __init__(self, a):
        super().__init__()
        self.a = a
        self.sd = session_dir(a.session)
        self.info, self.F, self.E, self.mvc, self.smeta = channel_info(self.sd)
        self.arm = self.smeta.get("arm", "right")
        self.lohi = k_ref(a.ref_session or a.session)
        self.W = a.window
        self.replay = self.live = None
        if a.replay:
            self.replay = Replay(self.sd, self.sd / "takes" / a.replay, self.info, self.F, self.E, self.mvc, self.lohi)
            hits = self.replay.hits.t.values
            self.T = (hits[0] - 1.0) if len(hits) else self.replay.t0
            self.playing, self.speed = False, 1.0
        else:
            self.live = Live(a, self.mvc, self.F, self.E, self.lohi, upper_info(self.sd))
            self.cfg = load_json(a.takes)
            self.rec = None
            self.pending = None
        self._build()
        self._last_wall = time.perf_counter()
        self._ymode = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16 if self.replay else 33)

    # ---------------- layout ----------------
    def _build(self):
        self.setWindowTitle(f"GHOST Studio - {self.a.session}" + (f" - {self.a.replay}" if self.a.replay else " - live"))
        self.setStyleSheet(f"QMainWindow, QWidget {{ background:{BG}; color:{FG}; }} "
                           f"QPushButton {{ background:#252a32; border:1px solid #3a414b; padding:4px 10px; border-radius:4px }} "
                           f"QPushButton:checked {{ background:#3b4a63 }} "
                           f"QComboBox, QDoubleSpinBox, QLineEdit {{ background:#252a32; border:1px solid #3a414b; padding:2px 4px }}")
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(6, 6, 6, 4)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        outer.addWidget(split, 1)

        # left: video + hits + CCI/k
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.video = VideoView()
        lv.addWidget(self.video, 5)
        self.p_hits = pg.PlotWidget()
        self.p_cci = pg.PlotWidget()
        for p, lab in ((self.p_hits, "velocity"), (self.p_cci, "CCI / k")):
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setLabel("left", lab)
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            lv.addWidget(p, 1)
        self.p_hits.setYRange(0, 130)
        self.p_cci.setYRange(0, 2)
        self.p_cci.setXLink(self.p_hits)
        self.p_cci.setLabel("bottom", "time (s)")
        self.hit_stems = self.p_hits.plot([], [], pen=pg.mkPen("#7b8591", width=2), connect="pairs")
        self.hit_dots = pg.ScatterPlotItem(size=9, pen=None)
        self.p_hits.addItem(self.hit_dots)
        self.beat_lines = self.p_hits.plot([], [], pen=pg.mkPen("#6b7480", width=1, style=QtCore.Qt.DashLine),
                                           connect="pairs")
        self.c_cci = self.p_cci.plot([], [], pen=pg.mkPen("#e6e9ee", width=1.6), name="CCI")
        self.c_k = self.p_cci.plot([], [], pen=pg.mkPen("#a98bf0", width=2), name="k")
        self.p_cci.addLine(y=self.lohi[0], pen=pg.mkPen("#1baf7a", style=QtCore.Qt.DashLine))
        self.p_cci.addLine(y=self.lohi[1], pen=pg.mkPen("#7b4fd6", style=QtCore.Qt.DashLine))
        leg = pg.LegendItem(offset=(60, 4), labelTextColor=FG)
        leg.setParentItem(self.p_cci.getPlotItem())
        leg.addItem(self.c_cci, "CCI")
        leg.addItem(self.c_k, "k (0–1)")
        self.cursors = []
        split.addWidget(left)

        # right: pod ring + 8 channel strips
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        self.ring = PodRing(self.info)
        top.addWidget(self.ring)
        self.mode_btn = QtWidgets.QComboBox()
        self.mode_btn.addItems(["envelope (%MVC)", "raw (counts)"])
        side = QtWidgets.QVBoxLayout()
        lo, hi = self.lohi
        meta_txt = (f"<b>{self.a.session}</b> · {self.arm} arm<br>"
                    f"flexor group ch{', ch'.join(map(str, self.F))}<br>extensor group ch{', ch'.join(map(str, self.E))}<br>"
                    f"k: lo {lo:.2f} (free) · hi {hi:.2f} (dead)<br>"
                    f"<span style='color:#9aa3ad'>calib numbers = mean %MVC during<br>fist / wrist flexion / wrist extension</span>")
        lab = QtWidgets.QLabel(meta_txt)
        lab.setStyleSheet("font-size:12px")
        side.addWidget(lab)
        side.addWidget(QtWidgets.QLabel("EMG view:"))
        side.addWidget(self.mode_btn)
        side.addStretch(1)
        top.addLayout(side)
        rv.addLayout(top)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(2)
        self.ch_plots, self.ch_curves, self.ch_hits, self.ch_now = [], [], [], []
        for c, inf in enumerate(self.info):
            col = GROUP_COL[inf["group"]]
            grp = {"flexor": "FLEXOR group", "extensor": "EXTENSOR group", "other": "not in CCI"}[inf["group"]]
            txt = (f"<span style='color:{col}; font-size:14px'><b>ch{c}</b></span> "
                   f"<span style='color:{col}'>{grp}</span><br>"
                   f"<span style='font-size:11px'>{inf['role']}</span><br>"
                   f"<span style='color:#9aa3ad; font-size:11px'>calib fist {inf['fist'] * 100:.0f} · "
                   f"flex {inf['flex'] * 100:.0f} · ext {inf['ext'] * 100:.0f} %MVC</span>")
            l = QtWidgets.QLabel(txt)
            l.setWordWrap(True)
            l.setFixedWidth(230)
            grid.addWidget(l, c, 0)
            p = pg.PlotWidget()
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            p.showGrid(x=True, y=False, alpha=0.12)
            p.getAxis("left").setWidth(34)
            p.getAxis("bottom").setStyle(showValues=(c == 7))
            p.setMinimumHeight(52)
            if self.ch_plots:
                p.setXLink(self.ch_plots[0])
            fill = QtGui.QColor(col); fill.setAlpha(70)
            cur = p.plot([], [], pen=pg.mkPen(col, width=1.4), fillLevel=0, brush=fill)
            hl = p.plot([], [], pen=pg.mkPen("#6b7480", width=1), connect="pairs")
            grid.addWidget(p, c, 1)
            nowl = QtWidgets.QLabel("")
            nowl.setFixedWidth(52)
            nowl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            nowl.setStyleSheet(f"color:{col}; font-size:15px; font-weight:bold")
            grid.addWidget(nowl, c, 2)
            self.ch_plots.append(p); self.ch_curves.append(cur); self.ch_hits.append(hl); self.ch_now.append(nowl)
        self.up_plot = None
        if (self.replay and self.replay.upper is not None) or (self.live and self.live.upper is not None):
            up = upper_info(self.sd)
            l = QtWidgets.QLabel(f"<b>upper arm</b> (Myo 2)<br><span style='color:#2a78d6'>biceps ch{up['bic']}</span> · "
                                 f"<span style='color:#eb6834'>triceps ch{up['tri']}</span><br>"
                                 f"<span style='font-size:11px'>elbow flexors vs extensors, %MVC</span>")
            l.setFixedWidth(230)
            grid.addWidget(l, 8, 0)
            p = pg.PlotWidget()
            p.setMouseEnabled(x=False, y=False); p.hideButtons(); p.setMinimumHeight(52)
            p.getAxis("left").setWidth(34); p.setYRange(0, 120, padding=0)
            p.getAxis("left").setTicks([[(v, str(v)) for v in (0, 50, 100)]])
            p.setXLink(self.ch_plots[0])
            self.up_bic = p.plot([], [], pen=pg.mkPen("#2a78d6", width=1.6))
            self.up_tri = p.plot([], [], pen=pg.mkPen("#eb6834", width=1.6))
            grid.addWidget(p, 8, 1)
            self.up_now = QtWidgets.QLabel("")
            self.up_now.setStyleSheet("font-size:12px; font-weight:bold")
            grid.addWidget(self.up_now, 8, 2)
            self.up_plot = p
            self.ch_plots[7].getAxis("bottom").setStyle(showValues=False)
            p.getAxis("bottom").setStyle(showValues=True)
        rv.addLayout(grid, 1)
        split.addWidget(right)
        split.setSizes([900, 700])
        for p in [self.p_hits, self.p_cci] + self.ch_plots:
            ln = pg.InfiniteLine(angle=90, pen=pg.mkPen("#f2c94c", width=1))
            p.addItem(ln, ignoreBounds=True)
            self.cursors.append(ln)
            if not self.replay:
                ln.hide()

        outer.addWidget(Glossary())
        outer.addLayout(self._controls())

    def _controls(self):
        bar = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("")
        self.status.setStyleSheet("color:#9aa3ad")
        if self.replay:
            self.b_play = QtWidgets.QPushButton("Play")
            self.b_play.clicked.connect(self.toggle_play)
            self.speed_box = QtWidgets.QComboBox()
            self.speed_box.addItems(["0.1x", "0.25x", "0.5x", "1x"])
            self.speed_box.setCurrentText("1x")
            self.speed_box.currentTextChanged.connect(lambda s: setattr(self, "speed", float(s[:-1])))
            b_prev, b_next = QtWidgets.QPushButton("◀ hit"), QtWidgets.QPushButton("hit ▶")
            b_prev.clicked.connect(lambda: self.jump_hit(-1))
            b_next.clicked.connect(lambda: self.jump_hit(1))
            self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.slider.setRange(0, 10000)
            self.slider.sliderMoved.connect(self.on_slider)
            off = QtWidgets.QDoubleSpinBox()
            off.setRange(-500, 500); off.setSingleStep(5); off.setSuffix(" ms"); off.setPrefix("video offset ")
            off.setToolTip("Shift video against EMG/MIDI if the hit frame and the MIDI hit do not line up")
            off.valueChanged.connect(lambda v: setattr(self.replay, "offset_ms", v))
            for w in (self.b_play, self.speed_box, b_prev, b_next):
                bar.addWidget(w)
            bar.addWidget(self.slider, 1)
            bar.addWidget(off)
        else:
            self.take_box = QtWidgets.QComboBox()
            for t in self.cfg["takes"]:
                self.take_box.addItem(f"{t['id']} {t['name']}", t)
            self.b_rec = QtWidgets.QPushButton("● Record (R)")
            self.b_rec.clicked.connect(self.start_take)
            self.b_stop = QtWidgets.QPushButton("■ Stop (Space)")
            self.b_stop.clicked.connect(self.stop_take)
            self.b_keep = QtWidgets.QPushButton("Keep (K)")
            self.b_keep.clicked.connect(lambda: self.finish_take("keep"))
            self.b_redo = QtWidgets.QPushButton("Redo (X)")
            self.b_redo.clicked.connect(lambda: self.finish_take("bad"))
            self.note = QtWidgets.QLineEdit()
            self.note.setPlaceholderText("note for this take (optional)")
            self.metro_chk = QtWidgets.QCheckBox("metronome")
            self.metro_chk.setChecked(True)
            for w in (self.take_box, self.metro_chk, self.b_rec, self.b_stop, self.b_keep, self.b_redo):
                bar.addWidget(w)
            bar.addWidget(self.note, 1)
            self._rec_buttons("idle")
        bar.addWidget(self.status)
        return bar

    # ---------------- replay controls ----------------
    def toggle_play(self):
        self.playing = not self.playing
        self.b_play.setText("Pause" if self.playing else "Play")

    def jump_hit(self, d):
        h = self.replay.hits.t.values
        if not len(h):
            return
        j = np.searchsorted(h, self.T + (0.02 if d > 0 else -0.02))
        j = j if d > 0 else j - 1
        if 0 <= j < len(h):
            self.T = h[j] + 0.05   # just after contact: the hit flash is visible
            self.playing = False
            self.b_play.setText("Play")

    def step_frame(self, d):
        r = self.replay
        if r.cap:
            i = int(np.clip(r.frame_index(self.T) + d, 0, r.nframes - 1))
            self.T = r.frame_time(i) + r.offset_ms / 1000 + 1e-4
        else:
            self.T += d / 30

    def on_slider(self, v):
        r = self.replay
        self.T = r.t0 + (r.t1 - r.t0) * v / 10000

    # ---------------- live recording ----------------
    def _rec_buttons(self, state):
        self.b_rec.setEnabled(state == "idle")
        self.b_stop.setEnabled(state == "rec")
        self.b_keep.setEnabled(state == "done")
        self.b_redo.setEnabled(state == "done")
        self.take_box.setEnabled(state == "idle")

    def _take_dir(self, t):
        base = self.sd / "takes" / f"T{t['id']}_{t['name']}"
        d, r = base, 1
        while d.exists():
            r += 1
            d = base.with_name(f"{base.name}_r{r}")
        return d

    def start_take(self):
        from ghost_io import TakeWriter
        from metro import Metronome, n_beats_of, bar_len
        if self.rec:
            return
        L = self.live
        if L.myo and now() - (L.myo.last_emg_t or 0) > 0.5:
            QtWidgets.QMessageBox.warning(self, "No EMG", "The Myo is not streaming (battery / disconnected).\n"
                                          "Close the studio, check the Myo (check_devices.py) and restart.")
            return
        t = self.take_box.currentData()
        d = self._take_dir(t)
        L = self.live
        rq = queue.Queue()
        strikes = []
        writer = TakeWriter(rq, d, on_midi=lambda it: strikes.append(it) if it[2] == "note_on" else None)
        writer.start()
        L.rec_q = rq
        if L.cam:
            L.cam.start_recording(d / "camera")
        if L.pose:
            L.pose.start_recording(d / "pose_live.csv")
        nb = n_beats_of(t)
        metro = None
        if self.metro_chk.isChecked():
            metro = Metronome(60.0 / self.cfg["bpm"], nb, bar_len(t), self.a.count_in)
        self.rec = {"take": t, "dir": d, "writer": writer, "strikes": strikes, "metro": metro, "nb": nb,
                    "t_start": now()}
        if metro:
            metro.start()
        self._rec_buttons("rec")

    def stop_take(self):
        r = self.rec
        if not r or "t_stop" in r:
            return
        r["t_stop"] = now()
        L = self.live
        if r["metro"]:
            r["metro"].stop()
        QtWidgets.QApplication.processEvents()
        time.sleep(0.2)
        L.pump()
        L.rec_q = None
        r["writer"].close()
        r["cam"] = L.cam.stop_recording() if L.cam else None
        if L.pose:
            L.pose.stop_recording()
        self._rec_buttons("done")
        dur = r["t_stop"] - r["t_start"]
        c = r["writer"].counts
        probs = []
        if L.myo and c.get("emg", 0) / max(dur, 1e-6) < 150:
            probs.append(f"EMG {c.get('emg', 0)} samples in {dur:.0f} s ({c.get('emg', 0) / max(dur, 1e-6):.0f} Hz, expect ~200): Myo dropped out")
        if L.midi and dur > 8 and not r["strikes"]:
            probs.append("0 drum hits: the DED-70 / USB-MIDI cable sent nothing (replug it and restart the studio)")
        if probs:
            print("TAKE PROBLEM: " + " | ".join(probs))
            QtWidgets.QMessageBox.warning(self, "Take problem", "\n\n".join(probs) + "\n\nPress X (bad) and fix before re-recording.")

    def finish_take(self, status):
        from metro import write_beats
        r = self.rec
        if not r or "t_stop" not in r:
            return
        t, d, L = r["take"], r["dir"], self.live
        dur = r["t_stop"] - r["t_start"]
        mmeta = None
        if r["metro"]:
            mmeta, rows = r["metro"].summary(t, [s[1] for s in r["strikes"]])
            write_beats(d / "beats.csv", rows)
        cam = None
        if L.cam:
            cam = {"name": L.cam.name, "w": L.cam.w, "h": L.cam.h, "fps": L.cam.fps, **(r["cam"] or {}),
                   "placement": self.smeta.get("camera", "")}
        save_json(d / "meta.json", {
            **t, "session": self.a.session, "bpm": self.cfg["bpm"], "pad": self.cfg["pad"],
            "t_start": r["t_start"], "t_stop": r["t_stop"], "t0_wall": T0_WALL,
            "counts": r["writer"].counts, "emg_hz": r["writer"].counts["emg"] / dur, "n_note_on": len(r["strikes"]),
            "midi_port": L.midi.name if L.midi else None, "midi_reconnects": L.midi.reconnects if L.midi else None, "video": "camera/color.mp4" if L.cam else None,
            "camera": cam, "audio": None, "clap": False, "metronome": mmeta, "recorder": "studio",
            "myo2": bool(L.myo2),
            "myo_mac": getattr(L.myo, "mac", None), "myo_battery": getattr(L.myo, "battery", None),
            "status": status, "note": self.note.text()})
        self.note.clear()
        self.rec = None
        if status == "keep" and self.take_box.currentIndex() < self.take_box.count() - 1:
            self.take_box.setCurrentIndex(self.take_box.currentIndex() + 1)
        self._rec_buttons("idle")

    # ---------------- keys ----------------
    def keyPressEvent(self, ev):
        k = ev.key()
        if self.replay:
            if k == QtCore.Qt.Key_Space:
                self.toggle_play()
            elif k == QtCore.Qt.Key_Left:
                self.jump_hit(-1)
            elif k == QtCore.Qt.Key_Right:
                self.jump_hit(1)
            elif k == QtCore.Qt.Key_Comma:
                self.step_frame(-1)
            elif k == QtCore.Qt.Key_Period:
                self.step_frame(1)
            elif k in (QtCore.Qt.Key_BracketLeft, QtCore.Qt.Key_BracketRight):
                i = self.speed_box.currentIndex() + (1 if k == QtCore.Qt.Key_BracketRight else -1)
                self.speed_box.setCurrentIndex(int(np.clip(i, 0, self.speed_box.count() - 1)))
        else:
            if k == QtCore.Qt.Key_R:
                self.start_take()
            elif k in (QtCore.Qt.Key_Space, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self.stop_take()
            elif k == QtCore.Qt.Key_K:
                self.finish_take("keep")
            elif k == QtCore.Qt.Key_X:
                self.finish_take("bad")

    # ---------------- drawing ----------------
    def cue_text(self):
        """(big text, colour) describing what should be played / what was labelled right now."""
        from metro import label_at, bar_len
        if self.live:
            r = self.rec
            if not r:
                return "", None
            if "t_stop" in r:
                return "STOPPED - Keep (K) or Redo (X)", "#f2c94c"
            m = r["metro"]
            if not m:
                return "RECORDING", "#e5484d"
            b = m.beat_index()
            t = r["take"]
            if b < 0:
                return f"COUNT-IN {m.count_in + b + 1}/{m.count_in}   first: {str(label_at(t, 0)[0]).upper()}", "#f2c94c"
            lab, pos, bar = label_at(t, b)
            if lab is None or b >= r["nb"]:
                return "DONE - press Space", "#f2c94c"
            nxt = label_at(t, (bar + 1) * bar_len(t))[0]
            return (f"NOW {str(lab).upper()} {pos + 1}/{bar_len(t)}   next: {str(nxt).upper() if nxt else 'end'}",
                    LABEL_COL.get(str(lab)))
        h = self.replay.hits
        if len(h):
            j = int(np.argmin(np.abs(h.t.values - self.T)))
            if abs(h.t.values[j] - self.T) < 0.4 and h.label.values[j]:
                return f"hit #{j + 1}  {str(h.label.values[j]).upper()}", LABEL_COL.get(str(h.label.values[j]))
        return "", None

    def live_label(self, ht):
        """Label of the beat nearest to a live hit (from the running take's metronome grid)."""
        from metro import label_at
        r = self.rec
        if not r or not r["metro"] or r["metro"].beat0 is None or ht < r["t_start"] or ht > r.get("t_stop", 1e18):
            return ""
        b = r["metro"].beat_index(ht)
        return str(label_at(r["take"], b)[0]) if 0 <= b < r["nb"] else ""

    def draw_overlay(self, img, kp, xyz, now_t, hits, vals):
        h, w = img.shape[:2]
        sc = w / 960
        hit_px = None
        if kp is not None:
            P = (kp[:, :2] * [w, h]).astype(int)
            vis = kp[:, 2] > 0.3
            arm = pt.ARM[self.arm]
            arm_edges = {(arm[0], arm[1]), (arm[1], arm[2]), (arm[2], arm[3])}
            for i, j in pt.EDGES:
                if vis[i] and vis[j]:
                    on_arm = (i, j) in arm_edges or (j, i) in arm_edges or {i, j} <= {arm[2], arm[3], arm[2] + 2, arm[2] + 6}
                    cv2.line(img, tuple(P[i]), tuple(P[j]), (52, 160, 255) if on_arm else (235, 235, 235),
                             max(1, int((5 if on_arm else 2) * sc)), cv2.LINE_AA)
            for j in range(33):
                if vis[j] and j not in range(1, 11):
                    cv2.circle(img, tuple(P[j]), max(2, int(4 * sc)), (255, 255, 255), -1, cv2.LINE_AA)
            el, wr, dim = pt.arm_angles(kp, xyz, self.arm, w / h)
            vals["elbow"], vals["wrist"], vals["dim"] = el, wr, dim
            s, e, wi, _ = arm
            for jj, ang in ((e, el), (wi, wr)):
                if vis[jj] and np.isfinite(ang):
                    self._label(img, f"{ang:.0f}°", P[jj] + [int(10 * sc), int(-10 * sc)], sc, (52, 160, 255))
            if vis[wi]:
                hit_px = tuple(P[wi])
        # hit flash: recent hits (last 300 ms)
        for ht, note, vel, lab in hits:
            age = now_t - ht
            if 0 <= age < 0.3:
                c = QtGui.QColor(LABEL_COL.get(str(lab), "#f2c94c"))
                bgr = (c.blue(), c.green(), c.red())
                ctr = hit_px or (w // 2, int(h * 0.85))
                cv2.circle(img, ctr, int((18 + 160 * age) * sc), bgr, max(2, int(4 * sc)), cv2.LINE_AA)
                self._label(img, f"HIT vel {vel}" + (f"  {str(lab).upper()}" if lab else ""),
                            (ctr[0] - int(60 * sc), ctr[1] + int(50 * sc)), sc * 1.2, bgr)
        # numbers panel
        lines = [("t", f"{now_t:7.2f} s")]
        for key, lab, fmt in (("k", "k", "{:.2f}"), ("cci", "CCI", "{:.2f}"), ("flex", "flex", "{:.0f} %MVC"),
                              ("ext", "ext", "{:.0f} %MVC"), ("vel", "last vel", "{}"), ("elbow", "elbow", "{:.0f}°"),
                              ("wrist", "wrist", "{:.0f}°")):
            v = vals.get(key)
            if v is not None and not (isinstance(v, float) and not np.isfinite(v)):
                lines.append((lab, fmt.format(v) + (f" ({vals.get('dim')})" if key in ("elbow", "wrist") else "")))
        bw, lh = int(230 * sc), int(22 * sc)
        x0, y0 = w - bw - int(10 * sc), int(10 * sc)
        ov = img.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + bw, y0 + lh * len(lines) + int(10 * sc)), (20, 23, 28), -1)
        cv2.addWeighted(ov, 0.7, img, 0.3, 0, img)
        for n, (lab, txt) in enumerate(lines):
            y = y0 + int(8 * sc) + lh * (n + 1) - int(6 * sc)
            cv2.putText(img, lab, (x0 + int(8 * sc), y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc, (160, 170, 180), 1, cv2.LINE_AA)
            cv2.putText(img, txt, (x0 + int(90 * sc), y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * sc, (240, 240, 240), 1, cv2.LINE_AA)
        if "k" in vals:  # k bar
            kb = float(np.clip(vals["k"], 0, 1))
            yb = y0 + lh * len(lines) + int(14 * sc)
            cv2.rectangle(img, (x0, yb), (x0 + bw, yb + int(12 * sc)), (60, 60, 60), -1)
            cv2.rectangle(img, (x0, yb), (x0 + int(bw * kb), yb + int(12 * sc)), (214, 79, 123), -1)
        cue, col = self.cue_text()
        if cue:
            c = QtGui.QColor(col or "#e6e9ee")
            self._label(img, cue, (int(12 * sc), int(36 * sc)), sc * 1.4, (c.blue(), c.green(), c.red()))
        return img

    @staticmethod
    def _label(img, txt, org, sc, col):
        """Text on a dark box (a thick black outline shifts Hershey glyphs and looks doubled)."""
        fs, th = 0.6 * sc, max(1, int(round(1.6 * sc)))
        (tw, tht), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        x, y = int(org[0]), int(org[1])
        pad = max(3, int(4 * sc))
        x0, y0, x1, y1 = max(x - pad, 0), max(y - tht - pad, 0), min(x + tw + pad, img.shape[1]), min(y + base + pad, img.shape[0])
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(img.dtype)
        cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)

    def tick(self):
        wall = time.perf_counter()
        dt, self._last_wall = wall - self._last_wall, wall
        if self.replay:
            r = self.replay
            if self.playing:
                self.T += dt * self.speed
                if self.T >= r.t1:
                    self.T = r.t1
                    self.toggle_play()
            T = self.T
            a, b = T - 0.6 * self.W, T + 0.4 * self.W
            h = r.hits
            hits = list(zip(h.t.values, h.note.values, h.vel.values, h.label.values))
            if not self.slider.isSliderDown():
                self.slider.setValue(int(10000 * (T - r.t0) / max(r.t1 - r.t0, 1e-6)))
        else:
            L = self.live
            L.pump()
            T = now()
            a, b = T - self.W, T
            hits = [(ht, n, v, self.live_label(ht)) for ht, n, v in L.hits]
        t, raw, env, c, k = (self.replay or self.live).window(a, b)
        # EMG strips
        show_raw = self.mode_btn.currentIndex() == 1
        hw = [x for x in hits if a <= x[0] <= b]
        hx = np.repeat([x[0] for x in hw], 2)
        for ch in range(8):
            p = self.ch_plots[ch]
            if len(t):
                y = raw[:, ch] if show_raw else env[:, ch] * 100
                self.ch_curves[ch].setData(t, y)
                self.ch_curves[ch].setFillLevel(None if show_raw else 0)
            ymax = 128 if show_raw else 120
            if self._ymode != show_raw:
                p.setYRange(-ymax if show_raw else 0, ymax, padding=0)
                p.getAxis("left").setTicks([[(v, str(v)) for v in ((-100, 0, 100) if show_raw else (0, 50, 100))]])
            self.ch_hits[ch].setData(hx, np.tile([-ymax if show_raw else 0, ymax], len(hw)))
            p.setXRange(a, b, padding=0)
        self._ymode = show_raw
        if self.up_plot is not None:
            w2 = (self.replay or self.live).window2(a, b)
            if w2 is not None and len(w2[0]):
                self.up_bic.setData(w2[0], w2[1] * 100)
                self.up_tri.setData(w2[0], w2[2] * 100)
                j2 = min(np.searchsorted(w2[0], T), len(w2[0]) - 1)
                self.up_now.setText(f"<span style='color:#2a78d6'>{w2[1][j2] * 100:.0f}%</span><br>"
                                    f"<span style='color:#eb6834'>{w2[2][j2] * 100:.0f}%</span>")
            self.up_plot.setXRange(a, b, padding=0)
        # values at the cursor
        vals = {}
        if len(t):
            j = min(np.searchsorted(t, T), len(t) - 1)
            e_now = env[j]
            for ch in range(8):
                self.ch_now[ch].setText(f"{e_now[ch] * 100:.0f}%")
            self.ring.set_level(e_now)
            vals.update(k=float(k[j]), cci=float(c[j]), flex=float(e_now[self.F].mean() * 100),
                        ext=float(e_now[self.E].mean() * 100))
            self.c_cci.setData(t, c)
            self.c_k.setData(t, k)
        past = [x for x in hits if x[0] <= T]
        if past:
            vals["vel"] = int(past[-1][2])
        # hits plot
        self.hit_stems.setData(hx, np.ravel([[0, x[2]] for x in hw]) if hw else [])
        self.hit_dots.setData([x[0] for x in hw], [x[2] for x in hw],
                              brush=[pg.mkBrush(LABEL_COL.get(str(x[3]), "#c9ced6")) for x in hw])
        if self.replay is not None and self.replay.beats is not None:
            bt = self.replay.beats.t.values
            bt = bt[(bt >= a) & (bt <= b)]
            self.beat_lines.setData(np.repeat(bt, 2), np.tile([0, 130], len(bt)))
        elif self.live and self.rec and self.rec["metro"] and self.rec["metro"].beat0:
            m = self.rec["metro"]
            ks = np.arange(max(0, int((a - m.beat0) / m.period)), min(self.rec["nb"], int((b - m.beat0) / m.period) + 2))
            bt = m.beat0 + ks * m.period
            self.beat_lines.setData(np.repeat(bt, 2), np.tile([0, 130], len(bt)))
        else:
            self.beat_lines.setData([], [])
        self.p_hits.setXRange(a, b, padding=0)
        for ln in self.cursors:
            ln.setValue(T)
        # video
        frame, kp, xyz = None, None, None
        if self.replay:
            frame, fi = self.replay.get_frame(T)
            kp, xyz = self.replay.pose_at(self.replay.frame_time(fi) + self.replay.offset_ms / 1000) if frame is not None else (None, None)
        elif self.live.cam and self.live.cam.latest:
            frame = self.live.cam.latest[2]
            if self.live.pose and self.live.pose.latest and self.live.pose.latest[0] >= self.live.cam.latest[0] - 3:
                kp, xyz = self.live.pose.latest[2], self.live.pose.latest[3]
        if frame is None and (self.live is not None and self.live.cam is None or self.replay is not None and not self.replay.video):
            frame = np.full((480, 848, 3), 18, np.uint8)   # no camera: keep cue, numbers and hit flash on a blank canvas
        if frame is not None:
            self.video.show_bgr(self.draw_overlay(frame.copy(), kp, xyz, T, hits, vals))
        self.status.setText(self.status_text())

    def status_text(self):
        if self.replay:
            r = self.replay
            v = r.video
            src = f"video: {v['path'].name} ({v['kind']})" if v else "no video for this take"
            pose = f"pose: {r.pose_src}" if r.pose is not None else "pose: none (run pose_track.py)"
            return f"{src} · {pose} · {len(r.hits)} hits · x{self.speed:g}"
        L = self.live
        parts = []
        if L.myo:
            lag = now() - (L.myo.last_emg_t or 0)
            parts.append("Myo OK" if lag < 0.5 else "<span style='color:#e5484d'>EMG DROPOUT</span>")
        else:
            parts.append("no Myo")
        if L.myo2:
            lag2 = now() - (L.myo2.last_emg_t or 0)
            parts.append("Myo2 OK" if lag2 < 0.5 else "<span style='color:#e5484d'>UPPER-ARM DROPOUT</span>")
        if L.midi:
            last = max((h[0] for h in L.hits), default=None)
            parts.append(("MIDI OK" if not L.midi.reconnects else f"MIDI OK (reset x{L.midi.reconnects})") + (f" (last hit {now() - last:.0f}s ago)" if last else " <span style='color:#d19a1f'>(no hits yet)</span>"))
        else:
            parts.append("MIDI off")
        if L.cam:
            parts.append(f"cam {L.cam.fps_meas:.0f} fps")
        if L.pose:
            parts.append(f"pose {L.pose.hz:.0f} Hz" if not L.pose.error else f"pose error {L.pose.error}")
        if self.rec:
            el = (self.rec.get("t_stop") or now()) - self.rec["t_start"]
            parts.append(f"<b>{self.rec['dir'].name}</b> {el:.0f}s · hits {len(self.rec['strikes'])}/{self.rec['nb']}")
        self.status.setTextFormat(QtCore.Qt.RichText)
        return " · ".join(parts)

    def closeEvent(self, ev):
        if self.live:
            if self.rec and "t_stop" not in self.rec:
                self.stop_take()
            if self.rec:
                self.finish_take("keep")   # never lose a recorded take on close; edit status by hand if needed
            self.live.close()
        ev.accept()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--replay", default=None, help="take folder to review instead of recording")
    ap.add_argument("--ref-session", default=None, help="session with strikes.csv for k lo/hi (default: --session)")
    ap.add_argument("--takes", default=str(CONFIG / "takes_w2.json"))
    ap.add_argument("--count-in", type=int, default=4)
    ap.add_argument("--window", type=float, default=5.0, help="seconds of signal on screen")
    ap.add_argument("--res", default="848x480", help="RealSense colour/depth resolution")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--exposure", type=float, default=None, help="manual colour exposure (D400 units of 100 us)")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--camera-file", default=None, help="play a video file instead of the RealSense (testing)")
    ap.add_argument("--pose-model", default="full", choices=["lite", "full", "heavy", "off"])
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--no-myo", action="store_true")
    ap.add_argument("--myo2", action="store_true", help="also record/show the upper-arm Myo (MYO2_TTY / MYO2_MAC)")
    ap.add_argument("--no-midi", action="store_true")
    ap.add_argument("--port", default=None)
    ap.add_argument("--screenshot", default=None, help="save a window screenshot after N s and quit (testing)")
    ap.add_argument("--auto-record", type=float, default=None,
                    help="testing: record take 01 for N s, print stream health every 5 s, mark it bad and quit")
    ap.add_argument("--seek", type=float, default=None, help="replay: start at this take time (s) and play")
    a = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv)
    win = Studio(a)
    win.resize(1680, 1000)
    win.show()
    if a.seek is not None and win.replay:
        win.T = win.replay.t0 + a.seek
        win.toggle_play()
    if a.screenshot:
        path, sec = a.screenshot.rsplit(":", 1) if ":" in a.screenshot else (a.screenshot, "4")
        QtCore.QTimer.singleShot(int(float(sec) * 1000), lambda: (win.grab().save(path), win.close()))
    if a.auto_record and win.live:
        L = win.live

        def health(tag):
            m = L.myo
            print(f"[auto] {tag}: EMG last {now() - (m.last_emg_t or 0):.2f}s ago, thread alive {m.is_alive()}, "
                  f"error {m.error!r}" if m else f"[auto] {tag}", flush=True)

        def finish():
            win.stop_take()
            print(f"[auto] counts {win.rec['writer'].counts}", flush=True)
            win.finish_take("bad")
            win.close()
        QtCore.QTimer.singleShot(3000, lambda: (health("before"), win.start_take()))
        for s in range(5, int(a.auto_record) + 1, 5):
            QtCore.QTimer.singleShot(3000 + s * 1000, lambda s=s: health(f"rec {s}s"))
        QtCore.QTimer.singleShot(int(3000 + a.auto_record * 1000 + 500), finish)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
