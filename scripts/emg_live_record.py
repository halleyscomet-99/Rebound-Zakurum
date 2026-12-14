"""Record a live EMG demo take WITH the raw signal: Myo raw 8 channels + IMU + DED-70 MIDI, plus the same causal
co-contraction pipeline as live_stiffness.py (band-pass 20-90 Hz, 60 Hz notch, 30 ms RMS, / calib/mvc.json,
CCI = lo/hi * (f + e)), with on-screen cues so the phases are clean.

  python emg_live_record.py --session 2026-12-10_S01                      # cued take, ~60 s
  python emg_live_record.py --session 2026-12-10_S01 --udp 127.0.0.1:9100 # also stream 't,k,cci' (robot demo)

Cue plan (one line each on screen, a beep-free visual count): RELAX (stick held loosely, no playing) -> lo,
GRIP HARD (stick squeezed, no playing) -> hi, then play: LOOSE hits, TIGHT hits, ALTERNATE (tight / loose per hit),
RAMP (loose -> tight over the phase), MEDIUM, LOOSE. lo / hi come from the RELAX / GRIP phases of THIS take
(0.5 s trailing mean of CCI, median over the phase), so no keys are needed.

Out: data/raw/<session>/live/<stamp>/ emg.csv (t, emg0..7 raw), imu.csv, midi.csv, proc.csv (t, flex, ext, cci,
cci_s, k), cues.csv (t_start, t_end, cue), meta.json (lo, hi, channels).
"""
import argparse
import collections
import json
import queue
import socket
import time

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

from emg_proc import FS
from ghost_io import MidiStream, MyoStream, load_json, now, session_dir, wait_for_myo

CUES = [("RELAX - hold the stick loosely, do not play", 5.0, "lo"),
        ("GRIP HARD - squeeze the stick, do not play", 5.0, "hi"),
        ("LOOSE hits - let the stick bounce", 8.0, None),
        ("TIGHT hits - press, stick stays on the pad", 8.0, None),
        ("ALTERNATE - tight, loose, tight, loose ...", 10.0, None),
        ("RAMP - start loose, get tighter every hit", 10.0, None),
        ("MEDIUM - half grip", 6.0, None),
        ("LOOSE hits again", 6.0, None)]
SMOOTH_S = 0.5


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--session", required=True)
    ap.add_argument("--udp", default=None, help="host:port: stream 't,k,cci' every update")
    ap.add_argument("--no-midi", action="store_true")
    ap.add_argument("--midi-port", default=None)
    ap.add_argument("--window", type=float, default=4.0, help="s of signal on screen")
    a = ap.parse_args()

    sd = session_dir(a.session)
    meta = load_json(sd / "session_meta.json")
    mvc = np.array(load_json(sd / "calib" / "mvc.json")["mvc"])
    F, E = meta["myo"]["flexor_channels"], meta["myo"]["extensor_channels"]
    out = sd / "live" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    f_emg = open(out / "emg.csv", "w")
    f_emg.write("t," + ",".join(f"emg{i}" for i in range(8)) + "\n")
    f_imu = open(out / "imu.csv", "w")
    f_imu.write("t,data\n")
    f_midi = open(out / "midi.csv", "w")
    f_midi.write("t,type,note,vel\n")
    f_proc = open(out / "proc.csv", "w")
    f_proc.write("t,flex,ext,cci,cci_s,k\n")

    q = queue.Queue()
    myo = MyoStream(q)
    myo.start()
    print("Connecting to Myo ...", flush=True)
    wait_for_myo(myo)
    midi = None
    if not a.no_midi:
        try:
            midi = MidiStream(q, a.midi_port)
            print("MIDI:", midi.name)
        except RuntimeError as e:
            print("MIDI off:", e)
    udp = None
    if a.udp:
        host, port = a.udp.rsplit(":", 1)
        udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port)))

    bp = butter(4, [20 / (FS / 2), 90 / (FS / 2)], btype="band", output="sos")
    sos = np.vstack([bp, tf2sos(*iirnotch(60, 30, FS))])
    st = dict(zi=np.repeat(sosfilt_zi(sos)[:, :, None], 8, axis=2), sq=np.zeros((int(round(0.030 * FS)), 8)),
              lo=0.3, hi=1.0, t0=None)
    n_s = int(SMOOTH_S * FS)
    N = int(a.window * FS)
    buf = {k: collections.deque(maxlen=N) for k in ("t", "raw", "cci", "k")}
    cci_hist = collections.deque(maxlen=n_s)
    phase_vals = collections.defaultdict(list)
    hits = collections.deque(maxlen=64)
    cue_log = []

    def pump(cue_key):
        rows = []
        while not q.empty():
            it = q.get_nowait()
            if it[0] == "emg":
                rows.append((it[1], it[3]))
            elif it[0] == "imu":
                f_imu.write(f"{it[1]:.4f},\"{list(it[2:])}\"\n")
            elif it[0] == "midi":
                f_midi.write(f"{it[1]:.4f},{it[2]},{it[3]},{it[4]}\n")
                if it[2] == "note_on":
                    hits.append(it[1])
        if not rows:
            return
        t = np.array([r[0] for r in rows])
        x = np.array([r[1] for r in rows], float)
        if st["t0"] is None:
            st["t0"] = t[0]
        for ti, xi in zip(t, x):
            f_emg.write(f"{ti:.4f}," + ",".join(str(int(v)) for v in xi) + "\n")
        y = np.empty_like(x)
        for ch in range(8):
            y[:, ch], st["zi"][:, :, ch] = sosfilt(sos, x[:, ch], zi=st["zi"][:, :, ch])
        sq = np.vstack([st["sq"], y ** 2])
        cs = np.cumsum(sq, axis=0)
        n = len(st["sq"])
        rms = np.sqrt((cs[n:] - cs[:-n]) / n)
        st["sq"] = sq[-n:]
        env = rms / mvc
        f, e = env[:, F].mean(1), env[:, E].mean(1)
        c = np.where(np.maximum(f, e) > 1e-9, np.minimum(f, e) / np.maximum(np.maximum(f, e), 1e-9), 0) * (f + e)
        for i in range(len(t)):
            cci_hist.append(c[i])
            cs_ = float(np.mean(cci_hist))
            if cue_key:
                phase_vals[cue_key].append(cs_)
            k = float(np.clip((cs_ - st["lo"]) / max(st["hi"] - st["lo"], 1e-6), 0, 1))
            f_proc.write(f"{t[i]:.4f},{f[i]:.4f},{e[i]:.4f},{c[i]:.4f},{cs_:.4f},{k:.4f}\n")
            buf["t"].append(t[i])
            buf["raw"].append(x[i])
            buf["cci"].append(cs_)
            buf["k"].append(k)
        if udp:
            udp[0].sendto(f"{buf['t'][-1]:.4f},{buf['k'][-1]:.4f},{buf['cci'][-1]:.4f}\n".encode(), udp[1])

    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(10, 1)
    ax_cue = fig.add_subplot(gs[0:1])
    ax_raw = fig.add_subplot(gs[1:7])
    ax_k = fig.add_subplot(gs[7:10], sharex=ax_raw)
    ax_cue.axis("off")
    cue_txt = ax_cue.text(0.5, 0.5, "", ha="center", va="center", fontsize=20, weight="bold")
    lines = [ax_raw.plot([], [], lw=0.6, color=("tab:green" if i in F else "tab:orange" if i in E else "0.6"))[0]
             for i in range(8)]
    ax_raw.set_ylim(-0.5, 8.5)
    ax_raw.set_yticks(range(8))
    ax_raw.set_yticklabels([f"ch{i} " + ("F" if i in F else "E" if i in E else "") for i in range(8)])
    ax_raw.set_title("raw Myo EMG (8 ch, 200 Hz)   green = flexor, orange = extensor")
    lk, = ax_k.plot([], [], color="k", lw=1.5)
    hit_marks = ax_k.vlines([], 0, 1, color="tab:red", lw=1)
    ax_k.set_ylim(-0.05, 1.05)
    ax_k.set_ylabel("k  (0 free .. 1 dead)")
    ax_k.axhline(0.4, ls=":", c="0.5")
    ax_k.axhline(0.6, ls=":", c="0.5")
    plt.tight_layout()
    plt.ion()
    plt.show()

    t_start = time.monotonic()
    ends = np.cumsum([c[1] for c in CUES])
    cur = -1
    try:
        while plt.fignum_exists(fig.number):
            el = time.monotonic() - t_start
            i = int(np.searchsorted(ends, el, side="right"))
            if i >= len(CUES):
                break
            if i != cur:
                if cur >= 0:
                    cue_log[-1][1] = now()
                    key = CUES[cur][2]
                    if key and phase_vals[key]:
                        st[key] = float(np.median(phase_vals[key][int(0.3 * len(phase_vals[key])):]))
                        print(f"{key} = {st[key]:.3f}", flush=True)
                        if key == "hi" and st["hi"] <= st["lo"] * 1.3:
                            print("WARNING: GRIP HARD barely above RELAX; k will be noisy", flush=True)
                cue_log.append([now(), None, CUES[i][0]])
                cur = i
                print(f"[{el:5.1f} s] {CUES[i][0]}", flush=True)
            cue_txt.set_text(f"{CUES[i][0]}   ({ends[i] - el:4.1f} s)")
            cue_txt.set_color("tab:blue" if "LOOSE" in CUES[i][0] or "RELAX" in CUES[i][0] else
                              "tab:red" if "TIGHT" in CUES[i][0] or "GRIP" in CUES[i][0] else "k")
            pump(CUES[i][2])
            if len(buf["t"]) > 10:
                tt = np.array(buf["t"]) - buf["t"][-1]
                raw = np.array(buf["raw"])
                for ch, ln in enumerate(lines):
                    ln.set_data(tt, ch + raw[:, ch] / 256.0)
                lk.set_data(tt, np.array(buf["k"]))
                hit_marks.set_segments([[(h - buf["t"][-1], 0), (h - buf["t"][-1], 1)] for h in hits
                                        if h > buf["t"][-1] - a.window])
                ax_raw.set_xlim(-a.window, 0)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    if cue_log and cue_log[-1][1] is None:
        cue_log[-1][1] = now()
    pump(None)
    for f in (f_emg, f_imu, f_midi, f_proc):
        f.close()
    with open(out / "cues.csv", "w") as f:
        f.write("t_start,t_end,cue\n")
        for s, e, c in cue_log:
            f.write(f"{s:.4f},{e:.4f},\"{c}\"\n")
    (out / "meta.json").write_text(json.dumps(dict(session=a.session, lo=st["lo"], hi=st["hi"], flexor=F, extensor=E,
                                                   smooth_s=SMOOTH_S, fs=FS, cues=CUES), indent=1))
    myo.close()
    if midi:
        midi.close()
    print("saved", out)


if __name__ == "__main__":
    main()
