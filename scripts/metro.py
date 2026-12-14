"""Built-in metronome + take-label helpers shared by record_session.py (v2) and ghost_studio.py.

beat k (k = 0 is bar 1, beat 1) is at beat0 + k * period, where beat0 = t_play + count_in * period.
t_play is stamped right before the player starts; the player's output latency is not known here, so
after each take the median offset between hits and their nearest beat is stored as click_to_hit_ms.
"""
import math
import shutil
import struct
import subprocess
import tempfile
import wave

from ghost_io import now

SR = 44100
PLAYER = shutil.which("pw-play") or shutil.which("aplay")


def _click(f, amp, ms=30):
    n = int(ms / 1000 * SR)
    return b"".join(struct.pack("<h", int(32767 * amp * math.exp(-i / (0.006 * SR)) * math.sin(2 * math.pi * f * i / SR)))
                    for i in range(n))


CLICK_HI, CLICK_LO, CLICK_CNT = _click(1760, 0.9), _click(1320, 0.6), _click(880, 0.8)


class Metronome:
    """Renders count-in + bars into one WAV (sample-accurate spacing) and logs the beat grid."""

    def __init__(self, period, n_beats, beats_per_bar=4, count_in=4):
        if not PLAYER:
            raise RuntimeError("No pw-play/aplay found for the built-in metronome.")
        self.period, self.count_in, self.n_beats = period, count_in, n_beats
        frames = int(round(SR * period))
        total = count_in + n_beats + 2 * beats_per_bar
        pcm = bytearray(frames * total * 2)
        for b in range(total):
            if b < count_in:
                c = CLICK_CNT
            else:
                c = CLICK_HI if (b - count_in) % beats_per_bar == 0 else CLICK_LO
            pcm[b * frames * 2: b * frames * 2 + len(c)] = c
        self.path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        with wave.open(self.path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(bytes(pcm))
        self.proc, self.t_play, self.beat0 = None, None, None

    def start(self):
        self.t_play = now()
        self.proc = subprocess.Popen([PLAYER, self.path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.beat0 = self.t_play + self.count_in * self.period

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def beat_index(self, t=None):
        """Nearest beat index at time t (negative during the count-in)."""
        return math.floor(((now() if t is None else t) - self.beat0) / self.period + 0.5)

    def summary(self, take, hit_times):
        """meta['metronome'] dict + beats.csv rows for a finished take."""
        res = []
        for ht in hit_times:
            k = round((ht - self.beat0) / self.period)
            if 0 <= k < self.n_beats:
                res.append((ht - (self.beat0 + k * self.period)) * 1000)
        res.sort()
        med = res[len(res) // 2] if res else None
        meta = {"t_play": self.t_play, "beat0": self.beat0, "period": self.period, "count_in": self.count_in,
                "n_beats": self.n_beats, "click_to_hit_ms": med}
        rows = []
        for k in range(self.n_beats):
            lab, pos, _ = label_at(take, k)
            rows.append(f"{k},{self.beat0 + k * self.period:.6f},{lab},{'' if pos is None else pos}")
        return meta, rows


def write_beats(path, rows):
    with open(path, "w") as fh:
        fh.write("beat,t,label,pos\n")
        for r in rows:
            fh.write(r + "\n")


def label_at(t, beat):
    """Label, position in bar/block, and bar/block index for a beat index (beat 0 = bar 1, beat 1)."""
    if "sequence" in t:
        bpb = t.get("beats_per_bar", 4)
        bar = beat // bpb
        return (t["sequence"][bar] if 0 <= bar < len(t["sequence"]) else None), beat % bpb, bar
    if "pattern" in t:
        blk = t["block"]
        return t["pattern"][(beat // blk) % len(t["pattern"])], beat % blk, beat // blk
    return t.get("stroke"), None, None


def n_beats_of(t):
    if "sequence" in t:
        return len(t["sequence"]) * t.get("beats_per_bar", 4)
    return t["n"]


def bar_len(t):
    return t.get("beats_per_bar", t.get("block", 4))
