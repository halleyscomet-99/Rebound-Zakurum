"""Myo reader in its own process (started by ghost_io.MyoStream, not by hand).

pyomyo parses the BLED112 serial stream one byte at a time in Python. Inside a busy GUI process
(camera encoding, pose, plotting) that thread gets starved, the tty buffer overflows and the
BGAPI stream desyncs: EMG stops for good about 10 s into a take. Here the reader has a whole
process to itself, stamps every sample with time.perf_counter() (CLOCK_MONOTONIC, the same clock
as the parent) and writes text lines to stdout:
  R <battery>                      connected
  E <t> c0 .. c7                   one EMG sample
  I <t> qw qx qy qz ax ay az gx gy gz
  C <n>                            reconnected after a stall (n-th time)
  X <message>                      fatal error
If no EMG arrives for STALL s the link is dropped and re-made.
"""
import argparse
import builtins
import os
import signal
import sys
import time

STALL = 1.5

ap = argparse.ArgumentParser()
ap.add_argument("--tty", default=None)
ap.add_argument("--mac", default=None)
ap.add_argument("--tag", default="")
a = ap.parse_args()

import pyomyo.pyomyo as pm
from pyomyo import Myo, emg_mode

# pyomyo prints chatter to stdout; keep stdout for data
pm.print = lambda *x, **k: None if x and x[0] == "scan response:" else builtins.print(*x, file=sys.stderr, **k)
out = sys.stdout
parent = os.getppid()
state = {"stop": False, "last": None}


def emit(line):
    try:
        out.write(line + "\n")
    except BrokenPipeError:
        state["stop"] = True


def on_emg(emg, moving):
    t = time.perf_counter()
    state["last"] = t
    emit("E %.6f %s" % (t, " ".join(str(int(v)) for v in emg)))


def on_imu(quat, acc, gyro):
    emit("I %.6f %s" % (time.perf_counter(), " ".join(str(int(v)) for v in (*quat, *acc, *gyro))))


def release(m):
    # raw BGAPI connection_disconnect(h) for every handle: the BLED112 keeps links alive otherwise
    try:
        for h in (0, 1, 2):
            m.bt.ser.write(bytes([0, 1, 3, 0, h]))
        m.bt.ser.flush()
    except Exception:
        pass


def connect(m):
    m.bt.ser.timeout = None
    m.connect(pm_addr)
    m.sleep_mode(1)       # never sleep
    col = [255, 100, 0] if a.tag == "2" else [0, 128, 255]   # forearm blue, upper arm orange
    m.set_leds(col, col)
    m.bt.ser.timeout = 0.2  # recv_packet returns None instead of blocking, so stalls are noticed


signal.signal(signal.SIGTERM, lambda *_: state.update(stop=True))
signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C goes to the parent, which stops us cleanly
pm_addr = [int(b, 16) for b in reversed(a.mac.split(":"))] if a.mac else None
m = None
try:
    m = Myo(tty=a.tty, mode=emg_mode.RAW)
    m.add_emg_handler(on_emg)
    m.add_imu_handler(on_imu)
    connect(m)
    m.vibrate(1)
    try:
        bat = m.read_attr(0x11).payload[-1]
    except Exception:
        bat = -1
    emit(f"R {bat}")
    out.flush()
    state["last"] = time.perf_counter()
    n_re, last_flush = 0, time.perf_counter()
    while not state["stop"]:
        m.run()
        tnow = time.perf_counter()
        if tnow - last_flush > 0.01:
            out.flush()
            last_flush = tnow
        if os.getppid() != parent:
            break
        if tnow - state["last"] > STALL:
            n_re += 1
            print(f"Myo{a.tag}: no EMG for {STALL} s -> reconnecting (#{n_re})", file=sys.stderr, flush=True)
            release(m)
            time.sleep(0.3)
            m.bt.ser.reset_input_buffer()
            m.bt.buf = []
            try:
                connect(m)
                emit(f"C {n_re}")
            except Exception as e:
                print(f"Myo{a.tag}: reconnect failed: {e!r}", file=sys.stderr, flush=True)
            state["last"] = time.perf_counter()
except Exception as e:
    emit(f"X {e!r}")
finally:
    if m is not None:
        release(m)
    try:
        out.flush()
    except Exception:
        pass
