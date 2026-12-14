"""EMG echo demo (2026-12-10): the human plays N hits on the snare with the Myo on the forearm; the robot answers on tom2
with N hits whose stiffness follows the human's grip tension (k) of each hit.

  python robot/echo_demo.py --session 2026-12-10_S01 --dry     # EMG + MIDI only, prints what the robot would play
  python robot/echo_demo.py --session 2026-12-10_S01           # with the right arm (stroke_panel.Robot)

Start: RELAX 5 s (stick held loosely) -> lo, GRIP HARD 5 s (stick squeezed) -> hi. Then repeat: play N hits on the snare,
the robot echoes them (one stroke after another, it does not copy the rhythm). Ctrl-C ends (robot goes back to rest).

k per hit = mean smoothed CCI (same causal pipeline as emg_live_record.py) over the 150 ms before the hit, scaled by lo/hi.
Stroke for a hit (continuous in k):
  k < 0.5  FREE, arm stiffness at contact 0.1 -> 1.0 (k_body, k_wrist) as k goes 0 -> 0.5
  k >= 0.5 DEAD, from a plain stiff stroke (no press, short hold) to the user's dead preset (panel dead/053302) at k = 1
J8 grip is set once per phrase from the mean k (med -158 deg at mean k <= 0.3 .. -41 deg at >= 0.7): the cam takes
~12 s for the full range at the default 10 deg/s (--j8-rate raises it).
Out: data/raw/<session>/echo/<stamp>/ emg.csv (raw 8 ch), proc.csv (t, cci, cci_s), midi.csv, echo.csv, meta.json
"""
import argparse
import collections
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
sys.path.insert(0, str(ROOT / "scripts"))
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos  # noqa: E402

from emg_proc import FS  # noqa: E402
from ghost_io import MidiStream, MyoStream, load_json, now, session_dir, wait_for_myo  # noqa: E402

SNARE = {37, 38, 40}
SMOOTH_S, PRE_S = 0.5, 0.15


def lerp(a, b, s):
    return a + (b - a) * float(np.clip(s, 0, 1))


def stroke_for(k, free, dead):
    """-> (panel mode, params) for one hit, continuous in k."""
    if k < 0.5:
        s = k / 0.5
        p = dict(free)
        p["k_body"] = lerp(free["k_body"], 1.0, s)
        p["k_wrist"] = lerp(free["k_wrist"], 1.0, s)
        return "free", p
    s = (k - 0.5) / 0.5
    p = dict(dead)
    p["v_end"] = lerp(1.0, dead["v_end"], s)
    p["press"] = lerp(0.0, dead["press"], s)
    p["hold"] = lerp(0.25, dead["hold"], s)
    p["kp_mul"] = lerp(1.0, dead["kp_mul"], s)
    p["kd_mul2"] = lerp(1.0, dead["kd_mul2"], s)
    return "dead", p


def grip_for(kbar, med, tight):
    return lerp(med, tight, (kbar - 0.3) / 0.4)


class Emg(threading.Thread):
    """Myo -> raw log + causal CCI; cci_at(t0, t1) = mean smoothed CCI in a time window."""

    def __init__(self, sd, out):
        super().__init__(daemon=True)
        meta = load_json(sd / "session_meta.json")
        self.mvc = np.array(load_json(sd / "calib" / "mvc.json")["mvc"])
        self.F, self.E = meta["myo"]["flexor_channels"], meta["myo"]["extensor_channels"]
        self.q = queue.Queue()
        self.myo = MyoStream(self.q)
        bp = butter(4, [20 / (FS / 2), 90 / (FS / 2)], btype="band", output="sos")
        self.sos = np.vstack([bp, tf2sos(*iirnotch(60, 30, FS))])
        self.zi = np.repeat(sosfilt_zi(self.sos)[:, :, None], 8, axis=2)
        self.sq = np.zeros((int(round(0.030 * FS)), 8))
        self.hist = collections.deque(maxlen=int(SMOOTH_S * FS))
        self.buf = collections.deque(maxlen=int(20 * FS))          # (t, cci_s)
        self.lock = threading.Lock()
        self.f_emg = open(out / "emg.csv", "w")
        self.f_emg.write("t," + ",".join(f"emg{i}" for i in range(8)) + "\n")
        self.f_proc = open(out / "proc.csv", "w")
        self.f_proc.write("t,cci,cci_s\n")
        self.stop = False

    def run(self):
        self.myo.start()
        wait_for_myo(self.myo)
        while not self.stop:
            rows = []
            try:
                while True:
                    it = self.q.get(timeout=0.02)
                    if it[0] == "emg":
                        rows.append((it[1], it[3]))
            except queue.Empty:
                pass
            if rows:
                self.pump(rows)

    def pump(self, rows):
        t = np.array([r[0] for r in rows])
        x = np.array([r[1] for r in rows], float)
        for ti, xi in zip(t, x):
            self.f_emg.write(f"{ti:.4f}," + ",".join(str(int(v)) for v in xi) + "\n")
        y = np.empty_like(x)
        for ch in range(8):
            y[:, ch], self.zi[:, :, ch] = sosfilt(self.sos, x[:, ch], zi=self.zi[:, :, ch])
        sq = np.vstack([self.sq, y ** 2])
        cs = np.cumsum(sq, axis=0)
        n = len(self.sq)
        rms = np.sqrt((cs[n:] - cs[:-n]) / n)
        self.sq = sq[-n:]
        env = rms / self.mvc
        f, e = env[:, self.F].mean(1), env[:, self.E].mean(1)
        c = np.where(np.maximum(f, e) > 1e-9, np.minimum(f, e) / np.maximum(np.maximum(f, e), 1e-9), 0) * (f + e)
        with self.lock:
            for i in range(len(t)):
                self.hist.append(c[i])
                cs_ = float(np.mean(self.hist))
                self.buf.append((t[i], cs_))
                self.f_proc.write(f"{t[i]:.4f},{c[i]:.4f},{cs_:.4f}\n")

    def cci_at(self, t0, t1):
        with self.lock:
            v = [c for t, c in self.buf if t0 <= t <= t1]
        return float(np.mean(v)) if v else None

    def phase(self, label, sec):
        print(f"\n>>> {label}  ({sec:.0f} s)", flush=True)
        t0 = now()
        while now() - t0 < sec:
            time.sleep(0.25)
            print(f"\r    {sec - (now() - t0):4.1f} s", end="", flush=True)
        print()
        v = self.cci_at(t0 + 0.3 * sec, now())
        if v is None:
            raise SystemExit("no EMG during the calibration phase: is the Myo streaming?")
        return v

    def close(self):
        self.stop = True
        time.sleep(0.1)
        self.myo.close()
        self.f_emg.close()
        self.f_proc.close()


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--session", required=True)
    ap.add_argument("--n", type=int, default=4, help="hits per phrase")
    ap.add_argument("--dry", action="store_true", help="no robot: print the echo only")
    ap.add_argument("--j8-rate", type=float, default=10.0, help="J8 ramp deg/s (default 10, as stroke_lab)")
    ap.add_argument("--gap", type=float, default=1.0, help="s between the human's last hit and the robot's first")
    a = ap.parse_args()

    import stroke_panel as sp
    import stroke_lab_mj as mj
    mj.J8_RAMP = np.radians(a.j8_rate)
    free, dead = dict(sp.DEFAULTS["free"]), dict(sp.DEFAULTS["dead"])
    med, tight = sp.GL["med_deg"], float(dead["grip"])

    sd = session_dir(a.session)
    out = sd / "echo" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    f_midi = open(out / "midi.csv", "w")
    f_midi.write("t,type,note,vel\n")
    f_echo = open(out / "echo.csv", "w")
    f_echo.write("phrase,hit,t_human,k,mode,grip_deg,params,robot_notes,robot_vel\n")

    emg = Emg(sd, out)
    emg.start()
    print("Connecting to Myo ...", flush=True)
    while not emg.myo.ready.is_set():
        time.sleep(0.2)

    results = queue.Queue()
    bot = None
    if a.dry:
        mq = queue.Queue()
        midi = MidiStream(mq)
    else:
        offs = []

        def post(kind, v):
            if kind == "result":
                results.put(v)
            elif kind == "log":
                print("  robot:", v, flush=True)
            elif kind == "status":
                print("  robot status:", v, flush=True)
                if v == "motors off":
                    offs.append(v)
        bot = sp.Robot(post)
        print("Robot: connect + go to the drum (stay clear) ...", flush=True)
        bot.jobs.put(("connect", None))
        while bot.state != "ready":
            time.sleep(0.2)
            if offs:
                emg.close()
                raise SystemExit("robot did not get ready (see the robot lines above)")
        mq = bot.midi[0]

    lo = emg.phase("RELAX - hold the stick loosely, do not play", 5.0)
    hi = emg.phase("GRIP HARD - squeeze the stick, do not play", 5.0)
    print(f"lo {lo:.3f}  hi {hi:.3f}", flush=True)
    if hi <= lo * 1.3:
        print("WARNING: GRIP HARD barely above RELAX; k will be noisy", flush=True)
    (out / "meta.json").write_text(json.dumps(dict(session=a.session, lo=lo, hi=hi, n=a.n, dry=a.dry, pre_s=PRE_S,
                                                   smooth_s=SMOOTH_S, j8_rate=a.j8_rate, free=free, dead=dead), indent=1))

    def drain():
        while not mq.empty():
            mq.get_nowait()

    phrase = 0
    try:
        while True:
            phrase += 1
            drain()
            print(f"\n=== phrase {phrase}: play {a.n} hits on the snare ===", flush=True)
            hits = []
            while len(hits) < a.n:
                try:
                    it = mq.get(timeout=0.05)
                except queue.Empty:
                    continue
                if it[0] != "midi":
                    continue
                f_midi.write(f"{it[1]:.4f},{it[2]},{it[3]},{it[4]}\n")
                if it[2] == "note_on" and it[4] and int(it[3]) in SNARE:
                    th = it[1]
                    time.sleep(0.02)
                    c = emg.cci_at(th - PRE_S, th)
                    k = float(np.clip((c - lo) / max(hi - lo, 1e-6), 0, 1)) if c is not None else 0.0
                    hits.append((th, k))
                    print(f"  you {len(hits)}: k {k:.2f}  " + "#" * int(round(k * 20)), flush=True)
            kbar = float(np.mean([k for _, k in hits]))
            g = grip_for(kbar, med, tight)
            plan = [stroke_for(k, free, dead) for _, k in hits]
            print(f"  robot: grip {g:+.0f} deg (mean k {kbar:.2f})", flush=True)
            time.sleep(a.gap)
            for i, ((th, k), (mode, p)) in enumerate(zip(hits, plan)):
                pp = {kk: round(v, 3) for kk, v in p.items() if kk != "grip"}
                notes, vel = [], []
                if bot is None:
                    print(f"  robot {i + 1}: {mode.upper():4s} k {k:.2f}  {pp}", flush=True)
                else:
                    bot.jobs.put(("hit", (mode, {**p, "grip": g}, 1)))
                    while True:
                        try:
                            _, n, notes, vel = results.get(timeout=0.2)
                            break
                        except queue.Empty:
                            if bot.state == "off":
                                raise SystemExit("robot stopped (see the robot lines above)")
                    print(f"  robot {i + 1}: {mode.upper():4s} k {k:.2f} -> {n} note(s) vel {vel}", flush=True)
                f_echo.write(f"{phrase},{i + 1},{th:.4f},{k:.3f},{mode},{g:.1f},\"{json.dumps(pp)}\","
                             f"\"{notes}\",\"{vel}\"\n")
                f_echo.flush()
            if bot is not None:
                while bot.state != "ready":
                    time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nstopping ...", flush=True)
    finally:
        if bot is not None and bot.state != "off":
            while bot.state == "moving":
                time.sleep(0.1)
            bot.jobs.put(("back", None))
            while bot.state != "off":
                time.sleep(0.2)
        elif bot is None:
            midi.close()
        emg.close()
        f_midi.close()
        f_echo.close()
        print("saved", out, flush=True)


if __name__ == "__main__":
    main()
