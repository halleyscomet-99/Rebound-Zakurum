"""SIMULATED forearm EMG stream for demos: a live window plus the same UDP 't,k,cci' lines as
scripts/live_stiffness.py --udp, so robot/demo_free_dead.py --emg-udp (or sim2real teleop) cannot tell the difference.

  python robot/emg_sim_stream.py                       # random relaxed / tense phases, 3-7 s each
  python robot/emg_sim_stream.py --pattern 6           # fixed: 6 s relaxed, 6 s tense, ...
  keys in the window: r = relax now, t = tense now, a = back to automatic

No sensor is involved: the window says SIMULATED. k = 0 relaxed .. 1 full co-contraction. Thresholds drawn at
the demo's mode switch (k < 0.4 free, k > 0.6 dead).
"""
import argparse
import socket
import time

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LO, HI = 0.4, 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--udp", default="127.0.0.1:9100")
    ap.add_argument("--pattern", type=float, default=0.0, help="fixed phase length in s (0 = random 3-7 s)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--window", type=float, default=10.0, help="s of signal on screen")
    a = ap.parse_args()
    host, port = a.udp.rsplit(":", 1)
    sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
    rng = np.random.default_rng(a.seed)

    state = dict(level=0.12, target=0.12, t_next=0.0, manual=None, tense=False)
    t0 = time.monotonic()
    FS = 500                                       # displayed raw EMG rate
    n = int(a.window * FS)
    tt = np.linspace(-a.window, 0, n)
    raw = np.zeros((2, n))
    kk = np.full(int(a.window * 30), np.nan)
    tk = np.linspace(-a.window, 0, kk.size)
    last = [0.0]
    wob = [0.0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.2), gridspec_kw=dict(height_ratios=[1.4, 1]))
    fig.canvas.manager.set_window_title("EMG stream (simulated)")
    fig.suptitle("SIMULATED forearm EMG  ->  stiffness k  ->  stroke type", fontsize=13)
    l1, = ax1.plot(tt, raw[0] + 1.2, color="#2a78d6", lw=0.6)
    l2, = ax1.plot(tt, raw[1] - 1.2, color="#7a5cc4", lw=0.6)
    ax1.set_ylim(-2.6, 2.6)
    ax1.set_yticks([1.2, -1.2], ["flexor", "extensor"])
    ax1.set_xlim(-a.window, 0)
    ax1.set_xticks([])
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    ax2.axhspan(0, LO, color="#2a78d6", alpha=0.08)
    ax2.axhspan(HI, 1.05, color="#eb6834", alpha=0.10)
    ax2.text(-a.window + 0.1, 0.05, "FREE (relaxed grip)", color="#2a78d6", fontsize=10)
    ax2.text(-a.window + 0.1, 0.93, "DEAD (tight grip)", color="#eb6834", fontsize=10)
    lk, = ax2.plot(tk, kk, color="#222", lw=2.2)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlim(-a.window, 0)
    ax2.set_ylabel("k (co-contraction)")
    ax2.set_xlabel("time (s)")
    big = fig.text(0.985, 0.36, "", ha="right", va="center", fontsize=22, weight="bold")
    fig.tight_layout(rect=(0, 0, 0.84, 0.95))

    def on_key(ev):
        if ev.key in ("r", "t"):
            state["manual"] = ev.key == "t"
        elif ev.key == "a":
            state["manual"] = None
            state["t_next"] = 0.0
    fig.canvas.mpl_connect("key_press_event", on_key)

    mode = ["free"]
    while plt.fignum_exists(fig.number):
        t = time.monotonic() - t0
        dt = max(t - last[0], 1e-3)
        last[0] = t
        if state["manual"] is not None:
            state["tense"] = state["manual"]
        elif t >= state["t_next"]:
            state["tense"] = not state["tense"] if state["t_next"] > 0 else False
            dur = a.pattern if a.pattern > 0 else rng.uniform(3.0, 7.0)
            state["t_next"] = t + dur
        target = rng.uniform(0.78, 0.92) if state["tense"] and abs(state["target"] - 0.85) > 0.2 else \
            (rng.uniform(0.08, 0.18) if not state["tense"] and abs(state["target"] - 0.13) > 0.2 else state["target"])
        state["target"] = target
        state["level"] += (target - state["level"]) * min(1.0, dt / 0.35)     # ~0.35 s rise, like a real grip
        wob[0] += dt * (-wob[0] / 0.8) + np.sqrt(dt) * 0.04 * rng.standard_normal()
        k = float(np.clip(state["level"] + wob[0], 0, 1))
        sock.sendto(f"{t:.4f},{k:.4f},{k:.4f}\n".encode(), dest)
        if mode[0] == "free" and k > HI:
            mode[0] = "dead"
        elif mode[0] == "dead" and k < LO:
            mode[0] = "free"

        m = min(int(dt * FS), n)
        if m:
            raw[:, :-m] = raw[:, m:]
            amp = 0.06 + 0.9 * k
            raw[0, -m:] = np.clip(rng.standard_normal(m) * amp * 0.55, -1.1, 1.1)
            raw[1, -m:] = np.clip(rng.standard_normal(m) * amp * 0.45, -1.1, 1.1)
        kk[:-1] = kk[1:]
        kk[-1] = k
        l1.set_ydata(raw[0] + 1.2)
        l2.set_ydata(raw[1] - 1.2)
        lk.set_ydata(kk)
        big.set_text(f"k = {k:.2f}\n{mode[0].upper()}")
        big.set_color("#eb6834" if mode[0] == "dead" else "#2a78d6")
        plt.pause(1 / 30)


if __name__ == "__main__":
    main()
