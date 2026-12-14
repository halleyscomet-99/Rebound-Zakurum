"""A window to verify every (arm, piece) of the aligned kit on the real robot (2026-12-11, user: "give me a UI to check
that each hand hits each drum correctly").

One button per arm and piece (data/robot/pose_kit_contacts_natural.json). A click = one check, motors on only for it:
  rest -> the piece along the path the real arm drove (robot/real_song.path_in: taught paths, cymbals via the rest)
  -> hold ~GAP above the contact -> two soft taps (pose_kit's tap) with the DED-70 read -> back the same way -> off.
The button turns green when both taps gave this piece's note, orange when something else / one note, red on none or a
stop. STOP (or Esc) damps the arm 1.5 s and switches it off (support the arm). Every path is checked in the twin
(armour / skirt / other arm; stick margin skipped: the real stick was there) before the motors are enabled.

  python robot/kit_check_ui.py [--speed 0.6]
"""
import argparse
import csv
import json
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import bimanual_play as bp  # noqa: E402
import real_song as rs  # noqa: E402

KI = np.array([40, 40, 30, 30, 15, 15, 15.0])     # pose_kit's integral (gravity) term
FF_MAX = 0.5
OTHER = {"right": "left", "left": "right"}
ORDER = ["snare", "tom1", "tom2", "tom3", "hihat", "crash", "ride"]


class Stop(Exception):
    pass


class Checker:
    def __init__(self, speed, log):
        self.speed, self.log = speed, log
        self.stop = threading.Event()
        self.busy = False
        self.midi, self.notes = None, []
        try:
            import mido
            name = next(n for n in mido.get_input_names() if "USB MIDI" in n)
            self.midi = mido.open_input(name, callback=lambda m: self.notes.append((time.monotonic(), m))
                                        if m.type == "note_on" and m.velocity > 0 else None)
        except Exception as e:  # noqa: BLE001
            print(f"MIDI not available ({e}): taps run, notes are not checked", flush=True)

    def route(self, s, p, rest):
        C, up = rs.load()
        P = rs.path_in(C, up, s, p)
        W = [rest] + rs.junction(rest, P[0], s, out_deg=20.0) + P   # the hanging arm may be twisted (J3 / J5):
        # turn it at the side, away from the skirt, before the taught path starts
        return W, C, up

    def check_twin(self, s, W, q_other):
        import twin_guard as tg
        g = tg.Guard()
        g.baseline({s: W[0], OTHER[s]: q_other})
        g.baseline({s: np.radians([-8, 6, 1, 24, -4, 26, 53]) * bp.s2.MIRROR[s]})   # pose_kit's normal hanging rest
        g.baseline({s: W[3]})                # the taught path's own start: a pose the arm hung at when it was taught
        g.skip_stick_margin = True
        k = 3                               # rest -> (out at the side, turn) -> the taught start: its own check, ending
        bad = g.check_path({s: W[:k + 1], OTHER[s]: [q_other] * (k + 1)}, "untwist")   # at a hanging pose; then
        bad += g.check_path({s: W[k:], OTHER[s]: [q_other] * (len(W) - k)}, "check")    # the taught path from it
        return bad

    def run(self, s, p, status):   # noqa: C901
        self.busy = True
        self.stop.clear()
        duo = None
        try:
            status(f"{s} {p}: reading the arms ...")
            duo = bp.Duo([s], self.log)          # motors stay disabled until enable_all below
            rest = duo.q(s)
            try:
                import kitcam as kc
                q_other = np.array(kc.read_arm(OTHER[s]))
            except Exception:  # noqa: BLE001
                q_other = np.radians([-8, 6, 1, 24, -4, 26, 53]) * bp.s2.MIRROR[OTHER[s]]
            W, C, up = self.route(s, p, rest)
            status(f"{s} {p}: twin check of the path ({len(W)} waypoints) ...")
            bad = self.check_twin(s, W, q_other)
            if bad:
                status(f"{s} {p}: BLOCKED in the twin: {bad[0][2]} {bad[0][3]} ({len(bad)} contacts) - not moving")
                return "blocked", []
            z = np.zeros(7)
            kp1, kd1 = bp.gains(1.0)
            I = np.zeros(7)
            lim_ff = FF_MAX * bp.TAU_PEAK[:7]
            tick = {"t": None}

            def track(qfn, T, tag, kp=None, kd=None, integrate=True):
                kp_, kd_ = (kp1, kd1) if kp is None else (kp, kd)

                def fn(_, t):
                    if self.stop.is_set():
                        raise Stop()
                    qd = qfn(t)
                    if integrate and tick["t"] != t:
                        dt = 0.0 if tick["t"] is None or t < tick["t"] else t - tick["t"]
                        I[:] = np.clip(I + KI * (qd - duo.q(s)) * dt, -lim_ff, lim_ff)
                    tick["t"] = t
                    return qd, z, I.copy(), kp_, kd_
                tick["t"] = None
                duo.run(fn, T, tag)

            def follow(W_, tag):
                T, _ = rs.path_dur(W_, self.speed)
                Q = rs.polyline(W_, T)
                track(lambda t: Q[min(int(t * rs.HZ), len(Q) - 1)], T + 0.3, tag)

            for a in duo.arms.values():
                a.oa.enable_all()
            time.sleep(0.1)
            for a in duo.arms.values():
                a.oa.recv_all(2000)
            duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.5, "ramp")
            status(f"{s} {p}: going to {p} along its path ...")
            follow(W, "to " + p)
            hold = W[-1]
            # two soft taps (pose_kit.tap): lift 15 deg, down 8 deg past the hold pose (the face stops the stick)
            u = up[s]
            lift, down = hold.copy(), hold.copy()
            lift[6] += u * np.radians(15)
            down[6] -= u * (rs.GAP + np.radians(8))
            kp, kd = bp.gains(0.5)
            status(f"{s} {p}: tapping twice ...")
            self.notes.clear()
            for _ in range(2):
                for A, B, T in ((hold, lift, 0.6), (lift, down, 0.3), (down, down, 0.2), (down, hold, 0.6)):
                    track(lambda t, A=A, B=B, T=T: A + (B - A) * bp.mj(min(t / T, 1.0)), T, "tap " + p, kp, kd,
                          integrate=False)
            time.sleep(0.2)
            got = [(bp.GM.get(m.note, f"note {m.note}"), m.velocity) for _, m in self.notes]
            status(f"{s} {p}: notes {got if self.midi else '(no MIDI)'}; going back ...")
            follow(W[::-1], "back from " + p)
            duo.run(lambda _, t: (W[0], z, z, kp1 * 0.3, kd1), 1.0, "release")
            if not self.midi:
                return "nomidi", got
            ok = len(got) >= 2 and all(x[0] == p for x in got)
            return ("ok" if ok else "wrong"), got
        except Stop:
            status(f"{s} {p}: STOPPED - the arm damps 1.5 s, support it")
            if duo:
                duo.damp()
            return "stopped", []
        except RuntimeError as e:
            status(f"{s} {p}: safety stop: {e} - damping, support the arm")
            if duo:
                duo.damp()
            return "stopped", []
        finally:
            if duo:
                duo.off()
            self.busy = False


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--speed", type=float, default=0.6, help="rad/s mean joint speed along the paths")
    a = ap.parse_args()
    C, _ = rs.load()
    log_path = ROOT / f"data/robot/{time.strftime('%Y%m%d_%H%M%S')}_kit_check_ui.csv"
    f = open(log_path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
    ck = Checker(a.speed, log)
    res_path = ROOT / "data/robot/kit_check_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    root = tk.Tk()
    root.title("Kit check - each arm on each piece")
    msg = tk.StringVar(value="Click a piece. The arm goes there along its path, taps twice, comes back. "
                             "STOP / Esc = damp + off.")
    COL = {"ok": "#5cb85c", "wrong": "#f0ad4e", "blocked": "#d9534f", "stopped": "#d9534f", "nomidi": "#9bc2e6",
           None: "#dddddd"}
    btn = {}

    def status(t):
        root.after(0, msg.set, t)
        print(t, flush=True)

    def click(s, p):
        if ck.busy:
            return status("busy - wait for the current check to finish (or STOP)")

        def work():
            r, got = ck.run(s, p, status)
            results[f"{s}/{p}"] = dict(result=r, notes=got, t=time.strftime("%F %T"))
            res_path.write_text(json.dumps(results, indent=1))
            root.after(0, paint, s, p)
            status(f"{s} {p}: {r.upper()} {got}")
        threading.Thread(target=work, daemon=True).start()

    def paint(s, p):
        r = results.get(f"{s}/{p}", {})
        notes = ", ".join(f"{n}:{v}" for n, v in r.get("notes", []))
        btn[(s, p)].configure(bg=COL.get(r.get("result")), activebackground=COL.get(r.get("result")),
                              text=f"{p}\n{r.get('result', 'not checked')}\n{notes}")

    tk.Label(root, textvariable=msg, wraplength=820, justify="left", font=("Sans", 12)).grid(
        row=0, column=0, columnspan=8, sticky="w", padx=8, pady=8)
    for r_, s in enumerate(("right", "left")):
        tk.Label(root, text=s.upper() + " arm", font=("Sans", 13, "bold")).grid(row=1 + r_, column=0, padx=8)
        for c_, p in enumerate([p for p in ORDER if p in C.get(s, {})]):
            b = tk.Button(root, width=14, height=4, font=("Sans", 11), command=lambda s=s, p=p: click(s, p))
            b.grid(row=1 + r_, column=1 + c_, padx=4, pady=4)
            btn[(s, p)] = b
            paint(s, p)

    def stop(*_):
        ck.stop.set()
        status("STOP pressed")
    tk.Button(root, text="STOP (Esc)", bg="#d9534f", fg="white", font=("Sans", 14, "bold"), width=20,
              command=stop).grid(row=3, column=0, columnspan=8, pady=10)
    root.bind("<Escape>", stop)
    root.mainloop()
    f.close()


if __name__ == "__main__":
    main()
