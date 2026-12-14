"""Step 3: record the take list. Myo stays connected across all takes.

  python record_session.py --session 2026-10-15_S01 --takes ../config/takes_w2.json
  python record_session.py --session ... --only 02          # redo one take
  python record_session.py --session ... --audio            # also record an audio input
  python record_session.py --session ... --no-metronome     # v1 behaviour: external metronome + clap strikes

v2 (default): the script plays its own metronome and logs every beat on the shared clock, so block /
grip labels come from the logged beat grid, not from when you happened to start. One bar of count-in
(4 clicks), then the take's bars. Takes may define
  "pattern": ["free", "dead"], "block": 4        -> labels cycle every block of beats
  "sequence": ["g0", "g2", ...], "beats_per_bar" -> one label per bar, in the given order
Output: data/raw/<session>/takes/T<id>_<name>[_rN]/{emg,imu,midi}.csv, meta.json (+ beats.csv)
"""
import argparse
import math
import queue
import threading
import time
from ghost_io import (wait_for_myo, MyoStream, MidiStream, AudioStream, TakeWriter, session_dir,
                      load_json, save_json, now, T0_WALL, CONFIG)
from metro import Metronome, PLAYER, label_at, n_beats_of, write_beats

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--takes", default=str(CONFIG / "takes_w2.json"))
ap.add_argument("--only", nargs="*", help="take ids to record, e.g. 01 02")
ap.add_argument("--port", default=None, help="substring of MIDI port name")
ap.add_argument("--audio", action="store_true")
ap.add_argument("--audio-device", default=None)
ap.add_argument("--no-metronome", action="store_true", help="use an external metronome (v1 behaviour)")
ap.add_argument("--count-in", type=int, default=4, help="count-in beats before bar 1")
ap.add_argument("--myo2", action="store_true", help="also record the upper-arm Myo (MYO2_TTY / MYO2_MAC) -> emg2.csv, imu2.csv")
a = ap.parse_args()

sd = session_dir(a.session)
cfg = load_json(a.takes)
takes = [t for t in cfg["takes"] if not a.only or t["id"] in a.only]
if not (sd / "calib" / "mvc.json").exists():
    print("WARNING: no calib/mvc.json yet - run calibrate.py first (same wearing!).")
period = 60.0 / cfg["bpm"]
use_metro = not a.no_metronome
if use_metro and not PLAYER:
    raise SystemExit("No pw-play/aplay found for the built-in metronome; use --no-metronome.")


# ---------- I/O ----------
q = queue.Queue()
myo = MyoStream(q)
myo.start()
print("Connecting to Myo ...")
wait_for_myo(myo)
myo2 = None
if a.myo2:
    myo2 = MyoStream(q, tag="2")
    myo2.start()
    print("Connecting to the upper-arm Myo ...")
    wait_for_myo(myo2)
midi = MidiStream(q, a.port)
print(f"MIDI: {midi.name}")


def drain():
    while not q.empty():
        q.get_nowait()


def wait_enter(stop_evt):
    input()
    stop_evt.set()


def take_dir_for(t):
    base = sd / "takes" / f"T{t['id']}_{t['name']}"
    d, r = base, 1
    while d.exists():
        r += 1
        d = base.with_name(f"{base.name}_r{r}")
    return d


def metro_cue(t, m):
    b = math.floor((now() - m.beat0) / period + 0.5)
    if b < 0:
        return f"   COUNT-IN {a.count_in + b + 1}/{a.count_in}   first: {str(label_at(t, 0)[0]).upper()}"
    lab, pos, bar = label_at(t, b)
    if lab is None:
        return "   DONE - press Enter"
    nb = (bar + 1) * (t.get("beats_per_bar", t.get("block", 4)))
    nxt = label_at(t, nb)[0]
    cue = t.get("labels", {})
    show = lambda x: f"{str(x).upper()}" + (f" ({cue[x]})" if x in cue else "")
    return f"   NOW {show(lab):18s} {pos + 1}/{t.get('beats_per_bar', t.get('block', 4))}   next bar: {show(nxt) if nxt else 'end'}"


def legacy_alt_cue(t, strikes):
    """v1 cue for alternating takes without the built-in metronome."""
    if not strikes:
        return "   >> hit the CLAP"
    if len(strikes) == 1:
        return "   >> wait for the HIGH click, then start " + t["pattern"][0].upper()
    nxt = int((now() - strikes[1][1]) // period) + 1
    lab, pos, _ = label_at(t, nxt)
    return f"   NEXT: {lab.upper():4s} {pos + 1}/{t['block']}" + ("  << SWITCH" if pos == 0 else "")


# ---------- take loop ----------
i = 0
while i < len(takes):
    t = takes[i]
    d = take_dir_for(t)
    nb = n_beats_of(t)
    print("\n" + "=" * 70)
    print(f"TAKE {t['id']}  {t['name']}   ({nb} strokes, {cfg['bpm']} BPM, pad: {cfg['pad']})")
    print(f"  {t['cue']}")
    if "labels" in t:
        for k, txt in t["labels"].items():
            print(f"    {k.upper():5s} = {txt}")
    print(f"  Video file name on phone: {a.session}_{d.name}.mp4")
    if use_metro:
        print(f"  1) start phone video  2) press Enter  ->  {a.count_in} low clicks count-in, then play from the HIGH click")
    else:
        print("  1) start phone video  2) start metronome  3) press Enter  ->  CLAP, play, CLAP")
    input()
    drain()
    strikes = []
    writer = TakeWriter(q, d, on_midi=lambda it: strikes.append(it) if it[2] == "note_on" else None)
    audio = AudioStream(d / "audio.wav", a.audio_device) if a.audio else None
    t_start = now()
    writer.start()
    metro = None
    if use_metro:
        metro = Metronome(period, nb, t.get("beats_per_bar", t.get("block", 4)), a.count_in)
        metro.start()
        print("  RECORDING - play on the clicks; Enter to stop after the last bar.")
    else:
        print("  RECORDING - hard CLAP strike first, then play, then CLAP again, then Enter to stop.")
    stop = threading.Event()
    threading.Thread(target=wait_enter, args=(stop,), daemon=True).start()
    expected = nb if use_metro else nb + 2
    while not stop.is_set():
        el = now() - t_start
        lag = now() - (myo.last_emg_t or 0)
        warn = "  !! EMG DROPOUT - move arm / check Myo" if lag > 0.5 else ""
        if myo2 and now() - (myo2.last_emg_t or 0) > 0.5:
            warn += "  !! UPPER-ARM EMG DROPOUT"
        last_v = strikes[-1][4] if strikes else "-"
        if metro:
            cue = metro_cue(t, metro)
        elif "pattern" in t:
            cue = legacy_alt_cue(t, strikes)
        else:
            cue = ""
        print(f"\r  {el:6.1f}s  hits {len(strikes):3d}/{expected}  vel {last_v!s:>3}{cue}{warn}      ",
              end="", flush=True)
        time.sleep(0.05)
    t_stop = now()
    if metro:
        metro.stop()
    time.sleep(0.2)
    writer.close()
    if audio:
        audio.close()
    print()
    dur = t_stop - t_start
    emg_hz = writer.counts["emg"] / dur
    print(f"  {dur:.1f}s  EMG {emg_hz:.0f} Hz  IMU {writer.counts['imu'] / dur:.0f} Hz  note_on {len(strikes)}")
    if emg_hz < 180:
        print("  WARNING: EMG rate low - possible BLE dropouts.")

    mmeta = None
    if metro:
        # how far hits sit from their nearest logged beat (= player latency + your timing); labels are robust to it
        mmeta, rows = metro.summary(t, [s[1] for s in strikes])
        write_beats(d / "beats.csv", rows)
        med = mmeta["click_to_hit_ms"]
        if med is not None:
            print(f"  hits land {med:+.0f} ms from the logged beats (median){'  <- large: check audio latency' if abs(med) > 120 else ''}")
    if abs(len(strikes) - expected) > 3:
        print(f"  NOTE: expected ~{expected} note_on.")
    ans = input("  [k]eep / [r]edo (this one marked bad) / [q]uit?  note (optional after a space): ").strip()
    key, _, note = ans.partition(" ")
    key = (key or "k")[0].lower()
    save_json(d / "meta.json", {
        **t, "session": a.session, "bpm": cfg["bpm"], "pad": cfg["pad"],
        "t_start": t_start, "t_stop": t_stop, "t0_wall": T0_WALL,
        "counts": writer.counts, "emg_hz": emg_hz, "n_note_on": len(strikes),
        "midi_port": midi.name, "video": f"{a.session}_{d.name}.mp4",
        "audio": "audio.wav" if audio else None,
        "audio_first_t": audio.first_t if audio else None,
        "clap": not use_metro, "metronome": mmeta, "recorder": "v2", "myo2": bool(myo2),
        "status": "bad" if key == "r" else "keep", "note": note})
    if key == "q":
        break
    if key != "r":
        i += 1
    print("  Rest 30 s before the next take (keep the Myo on).")

myo.close()
if myo2:
    myo2.close()
midi.close()
print("Done.")
