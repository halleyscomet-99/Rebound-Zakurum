"""Step 0: verify the Myo dongle and the DED-70 MIDI port. Streams 5 s of each."""
import queue
import time
from serial.tools.list_ports import comports
import mido
from ghost_io import wait_for_myo, MyoStream, MidiStream, now

print("Serial ports:")
for p in comports():
    print("  ", p.device, p.hwid, "<-- Myo dongle" if "2458" in p.hwid else "")
print("MIDI inputs:", mido.get_input_names())

q = queue.Queue()
myo = MyoStream(q)
myo.start()
wait_for_myo(myo)
try:
    midi = MidiStream(q)
    print("Listening on MIDI port:", midi.name)
except RuntimeError as e:
    midi = None
    print("MIDI ERROR:", e)

print("Recording 5 s ... hit the snare pad a few times and clench your fist.")
t_end = now() + 5
emg = imu = 0
while now() < t_end:
    try:
        item = q.get(timeout=0.2)
    except queue.Empty:
        continue
    if item[0] == "emg":
        emg += 1
        if emg % 100 == 0:
            print("  emg", item[3])
    elif item[0] == "imu":
        imu += 1
    else:
        print("  midi", item[2:5])
print(f"EMG {emg / 5:.0f} Hz (expect ~200), IMU {imu / 5:.0f} Hz (expect ~50)")
myo.close()
if midi:
    midi.close()
