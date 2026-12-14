"""SIMULATED forearm EMG stream that drives the stroke TYPE and the DYNAMIC of the right hand (2026-12-12 demo).
No sensor: the window says SIMULATED. Two features go out as UDP 't,k,a' lines (~60 Hz):
  k  co-contraction 0..1   -> stroke type   free < 0.25 <= double < 0.5 <= buzz < 0.75 <= dead
  a  activation     0..1   -> dynamic       pp p mp mf f ff (sixths)
Random phases of 3-6 s, each a random (type, dynamic) intent the signals glide to (~0.35 s rise, slow wobble).
robot/stroke_lab_mj.py run --emg-udp 127.0.0.1:9101 reads the latest line before every stroke.

  python robot/emg_sim_strokes.py [--udp 127.0.0.1:9101] [--seed 3]
"""
import argparse
import socket
import time

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KINDS = ["free", "double", "buzz", "dead"]
K_EDGE = [0.25, 0.5, 0.75]
DYN = ["pp", "p", "mp", "mf", "f", "ff"]
COL = {"free": "#2a78d6", "double": "#1baf7a", "buzz": "#b47a10", "dead": "#eb6834"}


def decode(k, a):
    kind = KINDS[int(np.searchsorted(K_EDGE, k))]
    dyn = DYN[min(5, int(a * 6))]
    return kind, dyn


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--udp", default="127.0.0.1:9101")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--window", type=float, default=12.0)
    a_ = ap.parse_args()
    host, port = a_.udp.rsplit(":", 1)
    sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
    rng = np.random.default_rng(a_.seed)
    st = dict(k=0.1, a=0.5, tk=0.1, ta=0.5, t_next=0.0)
    wob = np.zeros(2)
    t0 = time.monotonic()
    FS = 500
    n = int(a_.window * FS)
    tt = np.linspace(-a_.window, 0, n)
    raw = np.zeros((2, n))
    m30 = int(a_.window * 30)
    kk, aa = np.full(m30, np.nan), np.full(m30, np.nan)
    tf = np.linspace(-a_.window, 0, m30)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 6.6), gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    fig.canvas.manager.set_window_title("EMG stream (simulated)")
    fig.suptitle("SIMULATED forearm EMG  ->  stroke type + dynamic  (right hand)", fontsize=13)
    l1, = ax1.plot(tt, raw[0] + 1.2, color="#2a78d6", lw=0.6)
    l2, = ax1.plot(tt, raw[1] - 1.2, color="#7a5cc4", lw=0.6)
    ax1.set_ylim(-2.6, 2.6)
    ax1.set_yticks([1.2, -1.2], ["flexor", "extensor"])
    lo = 0.0
    for kind, hi in zip(KINDS, K_EDGE + [1.05]):
        ax2.axhspan(lo, hi, color=COL[kind], alpha=0.10)
        ax2.text(-a_.window + 0.1, lo + 0.03, kind.upper(), color=COL[kind], fontsize=9)
        lo = hi
    lk, = ax2.plot(tf, kk, color="#222", lw=2.0)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("k co-contraction")
    for i, d in enumerate(DYN):
        ax3.axhline(i / 6, color="#bbb", lw=0.5)
        ax3.text(-a_.window + 0.1, i / 6 + 0.04, d, color="#555", fontsize=9)
    la, = ax3.plot(tf, aa, color="#c0392b", lw=2.0)
    ax3.set_ylim(0, 1.02)
    ax3.set_ylabel("a activation")
    ax3.set_xlabel("time (s)")
    for ax in (ax1, ax2, ax3):
        ax.set_xlim(-a_.window, 0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ax1.set_xticks([])
    ax2.set_xticks([])
    big = fig.text(0.985, 0.45, "", ha="right", va="center", fontsize=24, weight="bold")
    fig.tight_layout(rect=(0, 0, 0.83, 0.95))
    last = [0.0]
    while plt.fignum_exists(fig.number):
        t = time.monotonic() - t0
        dt = max(t - last[0], 1e-3)
        last[0] = t
        if t >= st["t_next"]:                        # a new intent
            ki, di = rng.integers(4), rng.integers(6)
            lo_ = [0.0] + K_EDGE
            hi_ = K_EDGE + [1.0]
            st["tk"] = rng.uniform(lo_[ki] + 0.06, hi_[ki] - 0.06)
            st["ta"] = (di + rng.uniform(0.25, 0.75)) / 6
            st["t_next"] = t + rng.uniform(3.0, 6.0)
        st["k"] += (st["tk"] - st["k"]) * min(1.0, dt / 0.35)
        st["a"] += (st["ta"] - st["a"]) * min(1.0, dt / 0.35)
        wob += dt * (-wob / 0.8) + np.sqrt(dt) * 0.02 * rng.standard_normal(2)
        k = float(np.clip(st["k"] + wob[0], 0, 1))
        a = float(np.clip(st["a"] + wob[1], 0, 1))
        sock.sendto(f"{t:.4f},{k:.4f},{a:.4f}\n".encode(), dest)
        kind, dyn = decode(k, a)
        m = min(int(dt * FS), n)
        if m:
            raw[:, :-m] = raw[:, m:]
            amp = 0.05 + 0.5 * a + 0.4 * k
            raw[0, -m:] = np.clip(rng.standard_normal(m) * amp * 0.6, -1.1, 1.1)
            raw[1, -m:] = np.clip(rng.standard_normal(m) * amp * (0.2 + 0.6 * k), -1.1, 1.1)
        kk[:-1], aa[:-1] = kk[1:], aa[1:]
        kk[-1], aa[-1] = k, a
        l1.set_ydata(raw[0] + 1.2)
        l2.set_ydata(raw[1] - 1.2)
        lk.set_ydata(kk)
        la.set_ydata(aa)
        big.set_text(f"{kind.upper()}\n{dyn}")
        big.set_color(COL[kind])
        plt.pause(1 / 30)


if __name__ == "__main__":
    main()
