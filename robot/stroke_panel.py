"""Stroke panel: pick FREE / DEAD / DOUBLE / BUZZ, tune its numbers (J8 grip included), hit the real drum, save presets
(2026-12-10, user request). Built on robot/stroke_lab_mj.py (multi-joint stroke along the face normal, right arm, tom2).

  python robot/stroke_panel.py            # opens the window; nothing moves until "Connect + go to drum"
Buttons:
  Connect + go to drum   motors on, rest -> above the drum (guard-checked path), gravity sweep, 3 timing taps
  HIT / HIT x3           the selected mode with the current numbers (J8 moves first if its slider changed)
  Save preset            stores the mode's numbers under the typed name (data/robot/stroke_lab/panel_presets.json)
  Back to rest + off     back along the approach path, grip to med, motors off
  STOP (or closing the window) = Back to rest + off; a hardware safety stop (speed / tracking / torque) damps 1.5 s
  and turns the motors off (support the arm).
Every hit is logged to data/robot/stroke_lab/<stamp>_panel_hits.csv (mode, numbers, DED-70 notes).
"""
import csv
import json
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import stroke_lab_mj as mj  # noqa: E402
import stroke_lab as sl  # noqa: E402
import sim2real as s2  # noqa: E402
from arm_bringup import KD_DAMP, KP, KD, NAMES, Arm  # noqa: E402

PRESETS = sl.OUT / "panel_presets.json"
GL = mj._GL
KIND = {"free": "free", "dead": "dead_stiff", "double": "double", "buzz": "buzz"}
# (key, label, lo, hi, step) per mode; H = 0 means "automatic from v"
SPEC = {
    "free": [("v", "speed at the face (m/s)", 0.3, 3.0, 0.05), ("H", "start height (m, 0 = auto)", 0.0, 0.30, 0.01),
             ("k_body", "shoulder/elbow stiffness at contact", 0.03, 1.0, 0.01),
             ("k_wrist", "wrist stiffness at contact", 0.03, 1.0, 0.01),
             ("soft_win", "soft time after contact (s)", 0.02, 0.25, 0.01), ("t_up", "lift time (s)", 0.12, 0.6, 0.01)],
    "dead": [("v", "swing speed (m/s)", 0.3, 3.0, 0.05), ("H", "start height (m, 0 = auto)", 0.0, 0.30, 0.01),
             ("v_end", "face speed / swing speed", 0.2, 1.0, 0.05), ("press", "press into the head (m)", 0.0, 0.04, 0.001),
             ("hold", "hold on the head (s)", 0.1, 1.5, 0.05), ("kp_mul", "arm stiffness x", 0.2, 1.5, 0.05),
             ("kd_mul2", "arm damping x (cap 5)", 0.5, 3.0, 0.1)],
    "double": [("v", "1st hit speed (m/s)", 0.3, 3.0, 0.05), ("H", "start height (m, 0 = auto)", 0.0, 0.30, 0.01),
               ("v2", "2nd hit speed (m/s)", 0.3, 2.5, 0.05), ("ioi", "time between hits (s)", 0.08, 0.30, 0.005),
               ("h2", "lift between hits (m)", 0.02, 0.10, 0.005), ("k_wrist", "wrist stiffness at contact", 0.03, 1.0, 0.01),
               ("t_up", "lift time (s)", 0.12, 0.6, 0.01)],
    "buzz": [("v", "speed at the face (m/s)", 0.3, 3.0, 0.05), ("H", "start height (m, 0 = auto)", 0.0, 0.30, 0.01),
             ("press", "press into the head (m)", 0.0, 0.04, 0.001), ("hold", "hold (s)", 0.1, 1.0, 0.05),
             ("k_arm", "arm stiffness while held", 0.1, 1.0, 0.05), ("kd_mul", "arm damping x", 0.3, 3.0, 0.1)],
}
GRIP_RANGE = (GL["loose_deg"], GL["tight_deg"] + 8.0)      # J8 absolute deg: loose .. "tighter"
DEFAULTS = {   # the final set of 2026-12-10 05:21 (data/robot/stroke_lab/recipes_right_tom2.json)
    "free": dict(v=0.8, H=0.0, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip=GL["med_deg"]),  # med grip (user, 05:45)
    "dead": dict(v=1.1, H=0.07, v_end=0.35, press=0.038, hold=1.0, kp_mul=1.5, kd_mul2=2.7, grip=-41.1),  # user preset 053302
    "double": dict(v=1.2, H=0.0, v2=0.9, ioi=0.13, h2=0.05, k_wrist=0.25, t_up=0.22, grip=GL["med_deg"]),
    "buzz": dict(v=1.2, H=0.0, press=0.02, hold=0.4, k_arm=0.5, kd_mul=0.6, grip=GL["med_deg"]),
}


class Robot:
    """The session (stroke_lab_mj.run_cmd, split into steps). Runs in its own thread; holds the hover pose when idle."""

    def __init__(self, post):
        self.post = post                      # post(kind, text) -> GUI
        self.jobs = queue.Queue()
        self.state = "off"
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    # ---------------------------------------------------------------- helpers
    def track(self, ref, T, tag, kp=None, kd=None, k_of=None, h_of=None):
        kp1, kd1 = KP[:7].copy(), KD[:7].copy()
        if k_of is None and h_of is None:
            return s2.track(self.arm, self.model, ref, T, kp1 if kp is None else kp, kd1 if kd is None else kd,
                            self.use_ff, self.log, tag, dq_max=12.0)
        out, t0 = [], 0.0
        while t0 < T - 1e-9:
            seg = min(0.02, T - t0)
            kpx, kdx = k_of(t0) if k_of else (kp1, kd1)
            if h_of:
                self.model.h = h_of(t0)
            out += s2.track(self.arm, self.model, lambda t, t0=t0: ref(t + t0), seg, kpx, kdx, self.use_ff, self.log,
                            tag, dq_max=12.0)
            t0 += seg
        return out

    @staticmethod
    def hold(q):
        z = np.zeros(7)
        return lambda t: (q, z, z)

    def go(self, A, B, tag):
        T = max(1.5, np.degrees(np.abs(B - A).max()) / sl.SEG_DEG_S)
        self.track(s2.move_ref(A, B, T), T, tag)

    def notes_since(self, t_from):
        out = []
        while not self.midi[0].empty():
            it = self.midi[0].get()
            if it[0] == "midi" and it[2] == "note_on" and it[4] and it[4] > 0:
                out.append((it[1], int(it[3]), int(it[4])))
        return [x for x in out if x[0] > t_from - 0.3]

    def set_grip(self, deg):
        deg = float(np.clip(deg, *GRIP_RANGE))
        tgt = np.radians(deg)
        q0 = s2.GRIP["q"]
        if abs(tgt - q0) < np.radians(0.8):
            return
        s2.GRIP["kp"] = mj.J8_KP_TIGHT if deg > GL["tight_deg"] - 5 else mj.J8_KP
        n_ = max(1, int(abs(tgt - q0) / mj.J8_RAMP / 0.05))
        self.post("status", f"J8 -> {deg:+.1f} deg ...")
        qh = self.arm.state()[0][:7].copy()          # the arm holds where it is while the grip changes
        for i in range(n_):
            s2.GRIP["q"] = q0 + (tgt - q0) * (i + 1) / n_
            self.track(self.hold(qh), 0.05, "j8")
            st = self.arm.state()
            if abs(st[0][7] - s2.GRIP["q"]) > mj.J8_ERR_MAX or abs(st[2][7]) > mj.TAU8_MAX:
                s2.GRIP["q"] = st[0][7]
                self.post("log", f"J8 stopped at {np.degrees(st[0][7]):+.1f} deg (tau {st[2][7]:+.2f} N m): "
                                 "the cam binds there")
                break
        self.track(self.hold(qh), 0.3, "j8")
        st = self.arm.state()
        self.post("log", f"J8 at {np.degrees(st[0][7]):+.1f} deg (asked {deg:+.1f}), tau {st[2][7]:+.2f} N m")

    # ---------------------------------------------------------------- steps
    def connect(self):
        self.post("status", "connecting ...")
        class A_:
            side, piece = "right", "tom2"
        self.sc, self.g, s, self.qc, self.n, self.P, _ = mj.setup(A_)
        self.arm = Arm(sl.CAN["right"], False, gripper=True)
        self.arm.refresh()
        q_all, _, _, tm, tr = self.arm.state()
        if any(tm[i] == 0 and tr[i] == 0 for i in range(8)):
            raise SystemError("some motor (J1-J8) does not reply")
        self.q_rest = q_all[:7].copy()
        if np.degrees(np.abs(self.q_rest[:5])).max() > 25 or np.degrees(np.abs(self.q_rest[5:])).max() > 90:
            raise SystemError(f"the arm is not hanging at rest: {np.degrees(self.q_rest).round(0).tolist()} deg")
        if not GRIP_RANGE[0] - 15 < np.degrees(q_all[7]) < GRIP_RANGE[1] + 15:
            raise SystemError(f"J8 at {np.degrees(q_all[7]):+.1f} deg, outside the recorded range: re-read the levels")
        self.g.baseline({"right": self.q_rest, "left": np.zeros(7)})
        self.q_hover = self.P.q(mj.HOVER)[0]
        self.q_pre = self.P.q(mj.HOVER + 0.12)[0]
        self.path, _ = sl.approach_path(self.sc, self.g, "right", self.q_rest, self.q_pre, np.zeros(7))
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.f = open(sl.OUT / f"{stamp}_panel_log.csv", "w", newline="")
        self.log = csv.writer(self.f)
        self.log.writerow(["phase", "t"] + [f"{p}_{nm}" for p in ("qcmd", "q", "dq", "tau", "ff") for nm in NAMES[:7]]
                          + ["tmos"])
        self.hits_f = open(sl.OUT / f"{stamp}_panel_hits.csv", "w", newline="")
        self.hits = csv.writer(self.hits_f)
        self.hits.writerow(["t", "mode", "params", "j8_deg", "n_notes", "t_ms", "vel", "ioi_ms"])
        self.midi = s2.start_midi()

        class Grav:
            tau0, slope, h = np.zeros(7), np.zeros(7), 0.0

            def tau(self, qd, dqd, ddqd):
                return self.tau0 + self.slope * self.h
        self.model, self.use_ff = Grav(), False
        self.arm.oa.enable_all()
        self.arm.oa.get_gripper().enable_all()
        time.sleep(0.1)
        self.arm.oa.recv_all(2000)
        s2.GRIP["q"], s2.GRIP["kp"] = q_all[7], mj.J8_KP
        self.state = "moving"
        self.track(self.hold(self.q_rest), 1.5, "ramp", kp=KP[:7] * 0.3)
        self.post("status", "going to the drum ...")
        for A, B in zip(self.path[:-1], self.path[1:]):
            self.go(A, B, "approach")
        self.go(self.q_pre, self.q_hover, "to_hover")
        self.post("status", "gravity sweep ...")
        hs = [mj.HOVER + 0.10, mj.HOVER + 0.05, mj.HOVER, mj.HOVER - 0.06]
        pts, qprev = [], self.q_hover
        for h in hs + hs[::-1][1:]:
            qt = self.P.q(h)[0]
            self.track(s2.move_ref(qprev, qt, 0.8), 0.8, "gsweep")
            r = self.track(self.hold(qt), 1.0, "gsweep")
            r = np.array([x[2:2 + 28] for x in r[len(r) // 2:]], dtype=float)
            pts.append((h, r[:, 21:28].mean(0)))
            qprev = qt
        cf = np.polyfit(np.array([x[0] for x in pts]), np.array([x[1] for x in pts]), 1)
        self.model.slope, self.model.tau0, self.model.h = cf[0], cf[1], mj.HOVER
        self.use_ff = True
        self.go(qprev, self.q_hover, "gsweep")
        self.post("status", "timing taps ...")
        lags = []
        for i in range(3):
            res = self.stroke("free", {**mj.DEF, "v": mj.TAP_V}, log=False)
            if not res[0]:
                raise LabError(f"tap {i + 1}: no note")
            lags.append(res[0][0][0])
        self.lag = float(np.median(lags))
        self.post("log", f"ready: system lag {self.lag * 1000:+.0f} ms (subtracted from the note times)")
        self.state = "ready"

    def stroke(self, mode, p, log=True):
        """-> (notes [(t after planned contact s, note, vel)], kind)."""
        kind = KIND.get(mode, mode)
        p = {**mj.DEF, **p}
        if not p.get("H"):
            p["H"] = None
        fh, T, tcs = mj.profile(kind, p, 0.0)
        lag = getattr(self, "lag", 0.0)
        self.notes_since(0)
        t0 = self.midi[1]()
        self.track(lambda t: self.P.q(*fh(t)), T, mode, k_of=lambda t: mj.gains_at(kind, p, t, tcs),
                   h_of=lambda t: fh(t)[0])
        self.track(self.hold(self.q_hover), 0.8, "pause")
        tc = t0 + tcs[0]
        win = p["hold"] + 0.5 if kind.startswith("dead") or kind == "buzz" else 0.6
        hits = [(x[0] - tc - lag, x[1], x[2]) for x in self.notes_since(t0) if -0.2 < x[0] - tc - lag < win]
        if log:
            dts = [round(h[0] * 1000) for h in hits]
            j8 = float(np.degrees(self.arm.state()[0][7]))
            self.hits.writerow([time.strftime("%T"), mode, json.dumps({k: v for k, v in p.items() if v is not None and k != "grip"}),
                                f"{j8:.1f}", len(hits), dts, [h[2] for h in hits], [int(x) for x in np.diff(dts)]])
            self.hits_f.flush()
        return hits, kind

    def back(self):
        self.state = "moving"
        self.post("status", "back to rest ...")
        self.set_grip(GL["med_deg"])
        self.go(self.arm.state()[0][:7], self.q_pre, "back")
        for A, B in zip(self.path[::-1][:-1], self.path[::-1][1:]):
            self.go(A, B, "back")
        self.track(self.hold(self.q_rest), 1.0, "release", kp=KP[:7] * 0.3)
        self.off()

    def off(self):
        try:
            self.arm.oa.disable_all()
            self.arm.oa.get_gripper().disable_all()
            self.arm.oa.recv_all(2000)
        finally:
            for f in ("f", "hits_f"):
                if hasattr(self, f):
                    getattr(self, f).close()
            if hasattr(self, "midi"):
                self.midi[2].close()
            self.state = "off"
            self.post("status", "motors off")

    def damp_off(self, why):
        self.post("log", f"!! {why} -> damping 1.5 s (support the arm), then motors off")
        for _ in range(int(1.5 * 200)):
            self.arm.command(np.zeros(8), KD_DAMP, self.arm.state()[0])
            time.sleep(0.005)
        self.off()

    # ---------------------------------------------------------------- worker loop
    def loop(self):
        while True:
            try:
                job = self.jobs.get(timeout=0.02) if self.state != "ready" else self.jobs.get_nowait()
            except queue.Empty:
                job = None
            try:
                if job is None:
                    if self.state == "ready":
                        self.track(self.hold(self.q_hover), 0.05, "idle")
                    continue
                cmd, arg = job
                if cmd == "connect" and self.state == "off":
                    try:
                        self.connect()
                        self.post("status", "ready")
                    except (SystemError, FileNotFoundError) as e:
                        self.post("log", f"cannot start: {e}")
                        if hasattr(self, "arm") and self.state != "off":
                            self.off()
                        else:
                            self.post("status", "motors off")
                    except LabError as e:
                        self.post("log", f"{e} -> back to rest")
                        self.back()
                elif cmd == "hit" and self.state == "ready":
                    mode, p, n = arg
                    self.state = "moving"
                    self.set_grip(p["grip"])
                    for i in range(n):
                        self.post("status", f"{mode.upper()} {i + 1}/{n}")
                        hits, _ = self.stroke(mode, {k: v for k, v in p.items() if k != "grip"})
                        dts = [round(h[0] * 1000) for h in hits]
                        self.post("result", (mode, len(hits), dts, [h[2] for h in hits]))
                    self.state = "ready"
                    self.post("status", "ready")
                elif cmd == "back" and self.state == "ready":
                    self.back()
            except RuntimeError as e:                    # hardware safety stop from sim2real.track
                self.damp_off(str(e))
            except Exception as e:                       # anything else: try to go home safely
                self.post("log", f"!! {type(e).__name__}: {e}")
                if self.state in ("ready", "moving") and hasattr(self, "path"):
                    try:
                        self.back()
                    except Exception as e2:
                        self.damp_off(str(e2))


class LabError(Exception):
    pass


class Panel:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Stroke panel - right arm, tom2")
        self.q = queue.Queue()
        self.bot = Robot(lambda k, v: self.q.put((k, v)))
        self.presets = json.loads(PRESETS.read_text()) if PRESETS.exists() else {}
        self.vals = {m: dict(DEFAULTS[m]) for m in SPEC}
        self.mode = tk.StringVar(value="free")
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Connect + go to drum", command=lambda: self.bot.jobs.put(("connect", None))).pack(side="left")
        ttk.Button(top, text="Back to rest + off", command=lambda: self.bot.jobs.put(("back", None))).pack(side="left", padx=6)
        self.status = ttk.Label(top, text="motors off", width=40)
        self.status.pack(side="left", padx=10)
        mf = ttk.Frame(self.root, padding=(8, 0))
        mf.pack(fill="x")
        for m in SPEC:
            ttk.Radiobutton(mf, text=m.upper(), variable=self.mode, value=m, command=self.build).pack(side="left", padx=8)
        self.pf = ttk.Frame(self.root, padding=8)
        self.pf.pack(fill="x")
        bf = ttk.Frame(self.root, padding=8)
        bf.pack(fill="x")
        ttk.Button(bf, text="HIT", command=lambda: self.hit(1)).pack(side="left")
        ttk.Button(bf, text="HIT x3", command=lambda: self.hit(3)).pack(side="left", padx=6)
        ttk.Button(bf, text="Reset to defaults", command=self.reset).pack(side="left", padx=6)
        self.name = tk.StringVar(value="")
        ttk.Entry(bf, textvariable=self.name, width=14).pack(side="left", padx=(20, 2))
        ttk.Button(bf, text="Save preset", command=self.save).pack(side="left")
        self.pick = ttk.Combobox(bf, width=18, state="readonly")
        self.pick.pack(side="left", padx=(16, 2))
        ttk.Button(bf, text="Load", command=self.load).pack(side="left")
        self.out = tk.Text(self.root, height=14, width=96, font=("TkFixedFont", 10))
        self.out.pack(fill="both", expand=True, padx=8, pady=8)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.root.after(50, self.poll)

    def build(self):
        for w in self.pf.winfo_children():
            w.destroy()
        m = self.mode.get()
        self.vars = {}
        rows = SPEC[m] + [("grip", "J8 grip (deg; loose -200 .. tight -41)", GRIP_RANGE[0], GRIP_RANGE[1], 0.5)]
        for i, (k, lab, lo, hi, st) in enumerate(rows):
            ttk.Label(self.pf, text=lab, width=38).grid(row=i, column=0, sticky="w")
            v = tk.DoubleVar(value=self.vals[m].get(k, lo))
            s = tk.Scale(self.pf, variable=v, from_=lo, to=hi, resolution=st, orient="horizontal", length=420,
                         showvalue=True, digits=4)
            s.grid(row=i, column=1, sticky="w")
            self.vars[k] = v
        self.pick["values"] = sorted(self.presets.get(m, {}))
        self.pick.set("")

    def current(self):
        m = self.mode.get()
        self.vals[m] = {k: float(v.get()) for k, v in self.vars.items()}
        return m, dict(self.vals[m])

    def hit(self, n):
        if self.bot.state != "ready":
            self.say("not ready (connect first, or wait for the current move)")
            return
        m, p = self.current()
        self.say(f"{m.upper()} x{n}: " + ", ".join(f"{k} {v:g}" for k, v in p.items()))
        self.bot.jobs.put(("hit", (m, p, n)))

    def reset(self):
        self.vals[self.mode.get()] = dict(DEFAULTS[self.mode.get()])
        self.build()

    def save(self):
        m, p = self.current()
        nm = self.name.get().strip() or time.strftime("%H%M%S")
        self.presets.setdefault(m, {})[nm] = p
        PRESETS.write_text(json.dumps(self.presets, indent=1))
        self.say(f"saved preset {m}/{nm} -> {PRESETS}")
        self.build()

    def load(self):
        m, nm = self.mode.get(), self.pick.get()
        if nm:
            self.vals[m] = {**DEFAULTS[m], **self.presets[m][nm]}
            self.build()
            self.say(f"loaded {m}/{nm}")

    def say(self, s):
        self.out.insert("end", time.strftime("%H:%M:%S ") + s + "\n")
        self.out.see("end")

    def poll(self):
        while not self.q.empty():
            k, v = self.q.get()
            if k == "status":
                self.status.config(text=v)
            elif k == "log":
                self.say(v)
            elif k == "result":
                m, n, dts, vel = v
                self.say(f"   -> {m}: {n} note(s)  t {dts} ms  vel {vel}  ioi {[int(x) for x in np.diff(dts)]}")
        self.root.after(50, self.poll)

    def close(self):
        if self.bot.state == "ready":
            self.bot.jobs.put(("back", None))
            self.say("going back to rest before closing ...")
            self.root.after(500, self.wait_close)
        elif self.bot.state == "moving":
            self.say("busy: wait for the move to finish, then close")
        else:
            self.root.destroy()

    def wait_close(self):
        if self.bot.state == "off":
            self.root.destroy()
        else:
            self.root.after(500, self.wait_close)


if __name__ == "__main__":
    Panel().root.mainloop()
