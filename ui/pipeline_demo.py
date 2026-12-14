"""Rebound pipeline demo panel: MIDI -> stick animation (Blender) -> stiffness schedule -> MuJoCo robot.

  python ui/pipeline_demo.py

Left: settings. Right: note highway (all drum notes of the MIDI; the robot plays the snare lane), stick tip
(animation / reference / simulated robot), stiffness k(t), and Kp / Kd per motor at the playhead.
Buttons open Blender (stick animation) and the native MuJoCo viewer (replay of the simulated robot), both
synchronised to the playhead. Back-end: ui/pipeline_core.py (sim/drum_sim.py underneath).
"""
import json
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_core as pc  # noqa: E402

ROOT = pc.ROOT
BLENDER = Path.home() / "Applications/blender-4.2.23-linux-x64/blender"
PY = sys.executable
SOURCES = pc.OUT / "sources.json"
DEFAULT_MIDI = {"funk5": str(ROOT / "data/external/groove/groove/drummer7/eval_session/5_funk-groove5_84_beat_4-4.mid"),
                "soul4": str(ROOT / "data/external/groove/groove/drummer7/eval_session/4_soul-groove4_80_beat_4-4.mid")}
LANES = ["kick", "snare", "hi-hat", "hi-hat open", "tom high", "tom mid", "tom low", "ride", "crash"]
C_ANIM, C_REF, C_SIM, C_K = "#9aa0a6", "#2a78d6", "#eb6834", "#3b8a3e"


def lane_of(note):
    n = pc.GM.get(int(note), "other")
    n = "snare" if n.startswith("snare") else n
    n = "hi-hat" if n in ("hi-hat pedal",) else n
    n = "crash" if n in ("splash", "china") else n
    n = "ride" if n.startswith("ride") else n
    return LANES.index(n) if n in LANES else None


class App:
    def __init__(self, root):
        self.root = root
        root.title("Rebound pipeline demo")
        self.sources = {**DEFAULT_MIDI, **(json.load(open(SOURCES)) if SOURCES.exists() else {})}
        self.res, self.viewer, self.viewer_mjb = None, None, None
        self.t_start, self.speed = None, 0.5
        self.v = {k: tk.StringVar(value=str(v)) for k, v in pc.DEFAULTS.items()}
        self.v["speed"] = tk.StringVar(value="0.5")
        self.status = tk.StringVar(value="Simulate first.")
        self._build_left()
        self._build_right()
        self.root.after(40, self.tick)

    # ---------------- layout ----------------
    def _row(self, parent, label, key, kind="entry", values=None, width=9):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text=label, width=24).pack(side="left")
        if kind == "combo":
            w = ttk.Combobox(f, textvariable=self.v[key], values=values, width=width + 3, state="readonly")
        else:
            w = ttk.Entry(f, textvariable=self.v[key], width=width)
        w.pack(side="left")
        return w

    def _build_left(self):
        L = ttk.Frame(self.root, padding=6)
        L.pack(side="left", fill="y")

        g = ttk.LabelFrame(L, text="1  Input (MIDI)", padding=4)
        g.pack(fill="x", pady=3)
        self.name_box = self._row(g, "piece", "name", "combo", sorted(self.sources))
        ttk.Button(g, text="Load another MIDI file + generate stick animation (Blender, ~1 min)",
                   command=self.new_midi).pack(fill="x", pady=2)
        ttk.Label(g, text="Audio input: not yet (needs drum transcription to MIDI).", foreground="#777").pack(anchor="w")
        self._row(g, "seconds to simulate", "dur")

        g = ttk.LabelFrame(L, text="2  Motion: stick animation", padding=4)
        g.pack(fill="x", pady=3)
        self._row(g, "reference after each hit", "ref_mode", "combo", ["no_recoil", "animator"])
        ttk.Label(g, text="animator = MIDIAnimator's scripted 30 deg recoil\nno_recoil = stay at contact until the "
                          "next windup\n(rebound then comes from physics + impedance)", foreground="#555").pack(anchor="w")
        self._row(g, "stroke size (x animation)", "scale")
        self._row(g, "aim below head (mm)", "aim_mm")
        ttk.Button(g, text="Open stick animation in Blender", command=self.open_blender).pack(fill="x", pady=2)
        ttk.Label(g, text="Drummer rig: not available yet (needs MoCap,\ne.g. MMIP or our own pose capture).",
                  foreground="#777").pack(anchor="w")

        g = ttk.LabelFrame(L, text="3  Stiffness / impedance", padding=4)
        g.pack(fill="x", pady=3)
        self._row(g, "mode", "k_mode", "combo", ["fixed", "midi_rule", "human"])
        self._row(g, "fixed k (0..1)", "k_fixed")
        self._row(g, "human: which notes are dead", "dead_rule", "combo", ["accents", "all_free", "all_dead"])
        self._row(g, "accent = velocity >=", "accent_vel")
        ttk.Label(g, text="fixed: one k.  midi_rule: k = velocity/127 (heuristic).\nhuman: k*(t) templates fitted "
                          "to our human strokes\n(target of the EMG model; old gripper mount).",
                  foreground="#555").pack(anchor="w")

        g = ttk.LabelFrame(L, text="4  MuJoCo settings", padding=4)
        g.pack(fill="x", pady=3)
        self._row(g, "arm", "side", "combo", ["left", "right"])
        self._row(g, "stick mount", "mount", "combo", ["rigid", "pivot"])
        self._row(g, "pivot spring (N·m/rad)", "pivot_k")
        self._row(g, "J7 damping (N·m·s/rad)", "d7")
        self._row(g, "J7 friction (N·m)", "f7")
        self._row(g, "J7 armature (kg·m²)", "a7")
        self._row(g, "pad stiffness (N/m)", "head_k", width=11)
        self._row(g, "pad damping (N·s/m)", "head_b")
        ttk.Label(g, text="J7 values are NOT identified yet (guesses).\nPad: identified on the old mount. "
                          "Control 1 kHz\n(real robot 250 Hz), no latency, torque limit only.",
                  foreground="#a03c12").pack(anchor="w")

        g = ttk.Frame(L, padding=2)
        g.pack(fill="x", pady=4)
        ttk.Button(g, text="Simulate", command=self.simulate).pack(side="left", expand=True, fill="x")
        ttk.Button(g, text="Play (+ MuJoCo window)", command=self.play).pack(side="left", expand=True, fill="x")
        f = ttk.Frame(L)
        f.pack(fill="x")
        ttk.Label(f, text="playback speed", width=24).pack(side="left")
        ttk.Entry(f, textvariable=self.v["speed"], width=9).pack(side="left")
        ttk.Label(L, textvariable=self.status, wraplength=330, foreground="#123f7a").pack(anchor="w", pady=4)
        self.summary = tk.Text(L, width=46, height=9, font=("monospace", 9))
        self.summary.pack(fill="x")

    def _build_right(self):
        R = ttk.Frame(self.root)
        R.pack(side="left", fill="both", expand=True)
        self.fig = plt.figure(figsize=(11.5, 8.2))
        gs = self.fig.add_gridspec(3, 2, width_ratios=[1, 2.3], height_ratios=[1.3, 1, 1], wspace=0.25, hspace=0.45)
        self.ax_hw = self.fig.add_subplot(gs[:, 0])
        self.ax_tip = self.fig.add_subplot(gs[0, 1])
        self.ax_k = self.fig.add_subplot(gs[1, 1], sharex=self.ax_tip)
        self.ax_g = self.fig.add_subplot(gs[2, 1])
        for ax in (self.ax_hw, self.ax_tip, self.ax_k, self.ax_g):
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        self.canvas = FigureCanvasTkAgg(self.fig, master=R)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.cursors = []

    # ---------------- actions ----------------
    def params(self):
        p = {}
        for k, d in pc.DEFAULTS.items():
            s = self.v[k].get()
            p[k] = type(d)(float(s)) if isinstance(d, (int, float)) and not isinstance(d, bool) else s
        return p

    def simulate(self):
        p = self.params()
        self.status.set("simulating ...")

        def work():
            try:
                res = pc.run(p)
                self.root.after(0, lambda: self.show(res))
            except Exception as e:     # noqa: BLE001
                self.root.after(0, lambda: self.status.set(f"error: {e}"))
        threading.Thread(target=work, daemon=True).start()

    def show(self, res):
        self.res = res
        p, r, hits = res["p"], res["r"], res["hits"]
        T = r["t"][-1]
        # note highway: all drum notes of the MIDI (same time shift as the animation: first snare note at 1 s)
        ax = self.ax_hw
        ax.clear()
        midi = pc.load_midi(self.sources[p["name"]]) if p["name"] in self.sources else None
        if midi is not None:
            sn = midi[midi.note.isin([37, 38, 40])]
            shift = 1.0 - sn.t.min()
            midi = midi.assign(t=midi.t + shift)
            midi = midi[(midi.t >= 0) & (midi.t <= T)]
            ln = midi.note.map(lane_of)
            mm = midi[ln.notna()]
            ln = ln[ln.notna()].astype(int)
            col = np.where(ln == 1, "#eb6834", "#9ec5f0")
            ax.scatter(ln, mm.t, s=20 + mm.velocity * 1.6, c=col, marker="s", edgecolors="none")
        for i in range(len(LANES)):
            ax.axvline(i, color="#eeeeee", lw=6, zorder=0)
        ax.set_xticks(range(len(LANES)), LANES, rotation=60, fontsize=8)
        ax.set_xlim(-0.6, len(LANES) - 0.4)
        self.hitline = ax.axhline(0, color="#333333", lw=2)
        ax.set_ylabel("time (s)   - notes fall to the line")
        ax.set_title("1  MIDI (orange = snare, played by the robot;\nsize = velocity)", fontsize=9, loc="left")
        # stick tip
        ax = self.ax_tip
        ax.clear()
        lever = pc.ds.STICK_LEVER
        anim = lever * np.sin(np.radians(res["theta_raw"] * p["scale"])) * 1000
        ax.plot(res["t_stick"], anim, color=C_ANIM, lw=2.5, label="animation (MIDIAnimator)")
        ax.plot(r["t"], np.maximum(r["tip_z_des"], -0.02) * 1000, color=C_REF, lw=1.2, ls="--",
                label=f"robot reference ({p['ref_mode']})")
        ax.plot(r["t"], r["tip_z"] * 1000, color=C_SIM, lw=1.6, label="simulated robot tip")
        for h in hits.t:
            ax.axvline(h, color="#dddddd", lw=0.8, zorder=0)
        ax.set_ylabel("tip above head (mm)")
        ax.set_title("2  stick motion: animation -> reference -> robot (MuJoCo)", fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=3)
        # k(t)
        ax = self.ax_k
        ax.clear()
        ax.plot(r["t"], r["k"], color=C_K, lw=1.8)
        n = res["notes"]
        if "intended" in n and (n.intended != "-").any():
            for _, row in n.iterrows():
                ax.text(row.t, 1.02, row.intended[0].upper(), ha="center", fontsize=7,
                        color="#a03c12" if row.intended == "dead" else "#2a78d6", clip_on=True)
        ax.set_ylim(-0.03, 1.1)
        ax.set_ylabel("stiffness k")
        ax.set_xlabel("time (s)")
        ax.set_title(f"3  stiffness schedule: {p['k_mode']}  (F / D = intended free / dead)", fontsize=9, loc="left")
        self.window = 3.0
        self._draw_gains(0)
        self.cursors = [a.axvline(0, color="#111111", lw=1) for a in (self.ax_tip, self.ax_k)]
        self._set_time(0.0)
        self.canvas.draw_idle()
        s = res["summary"]
        self.summary.delete("1.0", "end")
        self.summary.insert("end", "\n".join(f"{k:32s} {v}" for k, v in s.items()))
        self.summary.insert("end", "\n\nper note: ui/out/last_notes.csv")
        n.to_csv(pc.OUT / "last_notes.csv", index=False)
        self.status.set("done. Press Play.")

    def _draw_gains(self, t):
        res = self.res
        i = int(np.clip(np.searchsorted(res["t_gain"], t), 0, len(res["t_gain"]) - 1))
        ax = self.ax_g
        ax.clear()
        x = np.arange(7)
        kp0 = pc.ds.KP0
        ax.bar(x - 0.2, res["kp"][i] / kp0 * 100, 0.38, color="#2a78d6", label="Kp (% of default)")
        ax.bar(x + 0.2, res["kd"][i] / pc.ds.KD0 * 100, 0.38, color="#9ec5f0", label="Kd (% of default)")
        ax.set_xticks(x, [f"J{j + 1}" + ("*" if j in pc.ds.STRIKE else "") for j in x])
        ax.set_ylim(0, 110)
        ax.set_ylabel("% of default gain")
        ax.set_title(f"4  gains per motor at t = {t:.2f} s   (* = scaled by k: J4 elbow, J7 wrist)  "
                     f"Kp J7 = {res['kp'][i][6]:.1f} N·m/rad", fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    def _set_time(self, t):
        self.ax_hw.set_ylim(t - 0.3, t + 3.0)
        self.hitline.set_ydata([t, t])
        self.ax_tip.set_xlim(t - self.window / 2, t + self.window / 2)
        for c in self.cursors:
            c.set_xdata([t, t])

    def play(self):
        if self.res is None:
            self.status.set("Simulate first.")
            return
        self.speed = float(self.v["speed"].get())
        self.t_start = time.time() + (3.0 if self.viewer is None or self.viewer.poll() is not None
                                      or self.viewer_mjb != self.res["mjb"] else 0.8)
        ctl = pc.OUT / "replay_control.json"
        json.dump(dict(mjb=self.res["mjb"], npz=self.res["npz"], t_start=self.t_start, speed=self.speed,
                       lookat=self.res["lookat"], cam=[0.85, self.res["azimuth"], -10]), open(ctl, "w"))
        if self.viewer is None or self.viewer.poll() is not None or self.viewer_mjb != self.res["mjb"]:
            if self.viewer is not None and self.viewer.poll() is None:
                self.viewer.terminate()
            self.viewer = subprocess.Popen([PY, str(ROOT / "ui/mj_replay.py"), str(ctl)])
            self.viewer_mjb = self.res["mjb"]
        self.status.set(f"playing at {self.speed:g}x (MuJoCo window follows the playhead)")

    def tick(self):
        if self.res is not None and self.t_start is not None:
            t = (time.time() - self.t_start) * self.speed
            T = self.res["r"]["t"][-1]
            if 0 <= t <= T + 0.5:
                self._set_time(min(t, T))
                if int(t * 10) != getattr(self, "_last_g", None):
                    self._last_g = int(t * 10)
                    self._draw_gains(min(t, T))
                self.canvas.draw_idle()
        self.root.after(40, self.tick)

    def open_blender(self):
        name = self.v["name"].get()
        blend = pc.ANIM / f"stick_{name}.blend"
        if not blend.exists():
            self.status.set(f"{blend.name} missing: generate it (Load another MIDI ...)")
            return
        subprocess.Popen([str(BLENDER), str(blend)])
        self.status.set("Blender: press Space to play; timeline markers = notes (v = velocity)")

    def new_midi(self):
        path = filedialog.askopenfilename(initialdir=ROOT / "data/external/groove/groove",
                                          filetypes=[("MIDI", "*.mid *.midi")])
        if not path:
            return
        name = Path(path).stem.split("_")[1][:12].replace("-", "") + Path(path).stem.split("_")[0]
        self.status.set(f"Blender + MIDIAnimator: {name} ... (~1 min)")

        def work():
            cmd = [str(BLENDER), "-b", "--python", str(ROOT / "animation/midi_to_stick.py"), "--", "--midi", path,
                   "--dur", "20", "--name", name, "--save-blend"]
            res = subprocess.run(cmd, capture_output=True, text=True)
            ok = (pc.ANIM / f"stick_{name}.csv").exists() and res.returncode == 0

            def done():
                if ok:
                    self.sources[name] = path
                    json.dump({k: v for k, v in self.sources.items() if k not in DEFAULT_MIDI},
                              open(SOURCES, "w"), indent=1)
                    self.name_box["values"] = sorted(self.sources)
                    self.v["name"].set(name)
                    self.status.set(f"{name} ready. Simulate.")
                else:
                    self.status.set("animation failed: " + (res.stdout + res.stderr)[-300:])
            self.root.after(0, done)
        threading.Thread(target=work, daemon=True).start()


def main():
    pc.OUT.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    App(root)
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
