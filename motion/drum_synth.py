"""Tiny procedural GM drum synth (numpy): the SAME instrument renders the input MIDI and the robot's MIDI, so any
audible difference is the performance (timing, velocity, missed / extra notes), not the sound source.
Not a realistic kit: noise + decaying partials per piece, gain ~ (velocity / 127)^1.6.

  render(notes [N, 3] (t, pitch, vel), sr=44100) -> mono float32;  write(path, y, sr)
"""
import numpy as np

SR = 44100


def _env(n, sr, tau):
    return np.exp(-np.arange(n) / (tau * sr))


def _noise(n, rng):
    return rng.standard_normal(n)


def _hp(x, a=0.9):
    y = np.empty_like(x)
    prev_x = prev_y = 0.0
    for i, v in enumerate(x):              # one-pole high-pass
        prev_y = a * (prev_y + v - prev_x)
        prev_x = v
        y[i] = prev_y
    return y


def _tone(n, sr, f0, f1, tau_f):
    t = np.arange(n) / sr
    f = f1 + (f0 - f1) * np.exp(-t / tau_f)
    return np.sin(2 * np.pi * np.cumsum(f) / sr)


def _voice(pitch, sr, rng):
    if pitch in (35, 36):                                   # kick
        n = int(0.4 * sr)
        return _tone(n, sr, 150, 50, 0.03) * _env(n, sr, 0.12)
    if pitch in (37, 38, 40):                               # snare
        n = int(0.3 * sr)
        return 0.6 * _tone(n, sr, 260, 190, 0.02) * _env(n, sr, 0.05) + 0.7 * _hp(_noise(n, rng), 0.8) * _env(n, sr, 0.07)
    if pitch in (42, 44, 22):                               # closed hi-hat / pedal
        n = int(0.12 * sr)
        return 0.6 * _hp(_noise(n, rng), 0.98) * _env(n, sr, 0.025)
    if pitch in (46, 26):                                   # open hi-hat
        n = int(0.6 * sr)
        return 0.6 * _hp(_noise(n, rng), 0.98) * _env(n, sr, 0.18)
    if pitch in (41, 43, 45, 47, 48, 50, 58):               # toms: lower pitch for lower toms
        f = {41: 90, 43: 100, 58: 100, 45: 125, 47: 140, 48: 165, 50: 185}[pitch]
        n = int(0.5 * sr)
        return _tone(n, sr, 1.6 * f, f, 0.04) * _env(n, sr, 0.18) + 0.15 * _noise(n, rng) * _env(n, sr, 0.01)
    if pitch in (49, 57, 52, 55):                           # crash
        n = int(1.6 * sr)
        x = _hp(_noise(n, rng), 0.95) * _env(n, sr, 0.5)
        return 0.7 * x
    if pitch in (51, 59, 53):                               # ride
        n = int(1.2 * sr)
        t = np.arange(n) / sr
        bell = sum(np.sin(2 * np.pi * f * t) for f in (520, 1290, 2430, 3510)) / 4
        return 0.35 * bell * _env(n, sr, 0.35) + 0.3 * _hp(_noise(n, rng), 0.97) * _env(n, sr, 0.25)
    return np.zeros(1)


_CACHE = {}


def render(notes, sr=SR, tail=1.5, seed=0):
    notes = np.asarray(notes, float).reshape(-1, 3)
    if len(notes) == 0:
        return np.zeros(int(sr), np.float32)
    rng = np.random.default_rng(seed)
    n = int((notes[:, 0].max() + tail) * sr)
    y = np.zeros(n)
    for t, p, v in notes:
        key = int(p)
        if key not in _CACHE:
            _CACHE[key] = _voice(key, sr, rng)
        x = _CACHE[key] * (max(v, 1) / 127.0) ** 1.6
        i = int(t * sr)
        if i < 0 or i >= n:
            continue
        m = min(len(x), n - i)
        y[i:i + m] += x[:m]
    y /= max(1.0, np.abs(y).max() / 0.9)
    return y.astype(np.float32)


def write(path, y, sr=SR):
    import soundfile as sf
    sf.write(str(path), y, sr)
