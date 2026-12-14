"""Laptop metronome (no extra deps). Run it in a SECOND terminal during recording.

  python metronome.py            # 80 BPM, accent every 4 beats
  python metronome.py --bpm 60

Clicks are rendered into one WAV (sample-accurate timing) and looped with pw-play/aplay.
Ctrl+C to stop.
"""
import argparse
import math
import shutil
import struct
import subprocess
import tempfile
import wave

ap = argparse.ArgumentParser()
ap.add_argument("--bpm", type=float, default=80)
ap.add_argument("--accent", type=int, default=4, help="accent every N beats (0 = none)")
a = ap.parse_args()

SR = 44100
beats = int(a.bpm * 3)  # 3 minutes per loop, longer than any take
period = int(round(SR * 60 / a.bpm))


def click(f, amp):  # 30 ms decaying sine
    n = int(0.03 * SR)
    return b"".join(struct.pack("<h", int(32767 * amp * math.exp(-i / (0.006 * SR)) * math.sin(2 * math.pi * f * i / SR)))
                    for i in range(n))


hi, lo = click(1760, 0.9), click(1320, 0.6)
pcm = bytearray(period * beats * 2)
for b in range(beats):
    c = hi if a.accent and b % a.accent == 0 else lo
    pcm[b * period * 2: b * period * 2 + len(c)] = c

path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
with wave.open(path, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(bytes(pcm))

player = shutil.which("pw-play") or shutil.which("aplay")
print(f"{a.bpm:g} BPM - Ctrl+C to stop")
try:
    while True:
        subprocess.run([player, path], check=True)
except KeyboardInterrupt:
    pass
