"""Live per-channel EMG bars - check electrode contact before calibrating.

  python live_view.py          # Ctrl+C to quit

Relaxed arm: every bar should be short and steady. Tap one pod with a finger:
only that channel spikes -> tells you which pod is which channel.
A channel that never moves when you squeeze = poor contact (wet the skin, tighten).
"""
import queue
import time
import numpy as np
from ghost_io import MyoStream, wait_for_myo

q = queue.Queue()
myo = MyoStream(q)
myo.start()
print("Connecting to Myo ...")
wait_for_myo(myo)
buf = []
try:
    while True:
        time.sleep(0.2)
        while not q.empty():
            it = q.get_nowait()
            if it[0] == "emg":
                buf.append(it[3])
        if len(buf) < 20:
            continue
        x = np.array(buf[-40:], float)
        buf = buf[-40:]
        rms = np.sqrt(((x - x.mean(0)) ** 2).mean(0))
        print("\033[H\033[J" + "EMG RMS (last 0.2 s)   Ctrl+C to quit\n")
        for i, r in enumerate(rms):
            print(f"ch{i} {r:6.1f} |" + "#" * int(min(r, 100) / 2))
except KeyboardInterrupt:
    pass
myo.close()
