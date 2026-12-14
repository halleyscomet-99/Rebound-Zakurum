"""Music preprocessing for the motion pipeline: audio and/or MIDI -> frame-aligned features.

  Turns a drum recording (audio) and/or its MIDI into per-frame feature matrices on 1 time grid of
  `fps` (frames per second), so they line up 1:1 with motion frames at the same rate (e.g. MMIP
  mocap is 60 fps). The rate is a parameter: the audio is resampled to a rate that is an exact
  multiple of fps (e.g. 44100 Hz for 60 fps, 44160 Hz for 120 fps), so every hop is a whole number
  of samples and the grid never drifts.

  Audio features, 44 per frame: the Disney-style baseline. Feature TYPES follow Disney 2026
  (Inesta et al., "Generalized Audio-Driven Synthesis of Precise Drummer Motion", Sec. 3.3):
  binary onset, binary beat, continuous amplitude envelope, continuous spectral centroid, 40 MFCCs.
  The paper does not give the algorithms or parameters (library, window, hop, mono/stereo, onset
  detector, beat tracker, envelope method), so those below are OUR choices (librosa):
    0      onset      1 on frames where an onset is detected IN THE AUDIO (librosa onset_detect, peak
                      picking on the spectral-flux onset strength, delta = ONSET_DELTA = 0.02), else 0.
                      On MMIP vs the MIDI: precision 0.99, recall 0.87 (misses are mostly soft ghost notes);
                      held-out Groove audio (1090 files, not used for tuning): P 0.98, R 0.84, F 0.90
    1      beat       1 on frames where librosa's beat tracker (on the audio) puts a beat, else 0.
                      Caveat (motion/exp_music_validation.py, Groove audio vs metronome): right tempo in 61 % of
                      beats; the errors are METRICAL levels (x2 18 %, x4/3 12 %, x1/2 4 %, x2/3 3 %), mostly for
                      songs slower than 90 or faster than 150 BPM. The pulse stays rhythmically consistent.
    2      rms        amplitude envelope as RMS of a ~46 ms window (Disney: method not stated)
    3      centroid   spectral centroid in kHz (brightness: cymbals/snare high, kick low)
    4-43   mfcc_00..39  40 MFCCs (timbre)
  Analysis window ~46 ms (n_fft 2048 at 44.1 kHz), mono mix of the channels.
  Onset and beat come from the AUDIO only, never from the MIDI, so training and inference see the same
  kind of input (audio-conditioned model); the MIDI is kept separately for checks and for the robot.

  Optional extras for ABLATIONS (our experiments, not Disney's method; off by default):
    --extra-onset-strength   append the continuous onset strength as one more column (45 per channel set)
    --stereo lr              the 44 features of the LEFT and of the RIGHT channel (88)
    --stereo ms              the 44 features of MID = (L+R)/2 and of SIDE = (L-R)/2 (88)
  Column names are in `audio_names` (prefix L_/R_ or M_/S_ for stereo).

  MIDI features, 18 per frame (9 drum classes x 2 features):
  0-1    kick           bass drum
  2-3    snare          acoustic/electric snare, side stick
  4-5    hh_closed      closed/pedal hi-hat
  6-7    hh_open        open hi-hat
  8-9    tom_low        low/floor tom
  10-11  tom_mid        mid tom
  12-13  tom_high       high tom
  14-15  crash          crash/splash/china cymbal
  16-17  ride           ride cymbal/bell
  For each drum class, the two features are:
  onset                 1 if a note occurs on the nearest frame, else 0
  velocity              MIDI velocity / 127 (normalized to [0, 1])
  Original MIDI notes are also preserved as [time, pitch, velocity], with exact timestamps
  (not quantized to the frame grid).

INPUT  (at least one of --audio / --midi, or --input-dir)
  --audio  PATH   audio file (wav / mp3 / flac ...)
  --midi   PATH   MIDI file (note_on events; drum pitches in General MIDI)
  --input-dir DIR folder of ONE performance (any dataset): finds its audio (.wav/.flac/.mp3/...) and MIDI
                  (.mid/.midi) at any depth, skipping __MACOSX and hidden files. If it finds more than one
                  audio or MIDI file it stops with the list: give --audio / --midi explicitly then
                  (an explicit --audio / --midi always wins over the folder search)
  --fps    N      frames per second of the output grid (default 60; e.g. 120)
  --frames N      force the number of frames (e.g. = the motion length); default: audio length, or last
                  MIDI note + 1 s when there is no audio
  --stereo MODE   mono (default, 44) | lr (88) | ms (88)
  --extra-onset-strength   add the continuous onset strength column(s)
  --out    PATH   output .npz (default: data/processed/audio_features/<name>_<fps>hz[_tags].npz next to motion/)
  --plot          also save <out>.png: 8 s of the features with the MIDI hits, for a visual check

OUTPUT  (.npz)
  fps, t [T]                    frame times (s)
  audio [T, D], audio_names     D = 44 (default), 45, 88 or 90 (only if audio was given)
  midi  [T, 18], midi_names     (only if MIDI was given)
  notes [N, 3]                  time (s), pitch, velocity of every MIDI note_on (only if MIDI was given)
  sr, hop                       audio rate actually used and samples per frame
  stereo, extra_onset_strength  the options used
  When audio AND MIDI are given (checks, not features):
  onset_P, onset_R, onset_F     audio onset detection vs MIDI note times (+-50 ms, chords merged)
  onset_offset_ms               median (detected - MIDI) time of the matched onsets
  tempo_audio, tempo_midi       BPM from the audio beat tracker / from the MIDI notes themselves
                                (autocorrelation of the note train; the set_tempo in a MIDI file is only
                                meaningful if the drummer played to that click, which is NOT the case in MMIP)

RUN
  python motion/music_preprocessing.py --input-dir data/external/MMIP/Drums_03_09_24_18_11_57 --fps 60 --plot
  python motion/music_preprocessing.py --audio other/recording.wav --midi other/notes.mid    # any dataset
  python motion/music_preprocessing.py --audio song.wav --fps 120            # audio only
  python motion/music_preprocessing.py --midi groove.mid --fps 60            # MIDI only
  python motion/music_preprocessing.py --input-dir ... --stereo ms --extra-onset-strength   # ablation features
Needs: numpy, librosa, soundfile, mido (+ matplotlib for --plot).
"""
import argparse
from pathlib import Path

import numpy as np

KIT = ["kick", "snare", "hh_closed", "hh_open", "tom_low", "tom_mid", "tom_high", "crash", "ride"]
# General MIDI drum pitch -> index in KIT (Groove MIDI Dataset 9-class mapping, Gillick et al. 2019)
PITCH = {36: 0, 35: 0, 38: 1, 40: 1, 37: 1, 42: 2, 22: 2, 44: 2, 46: 3, 26: 3, 43: 4, 58: 4, 41: 4, 47: 5, 45: 5,
         50: 6, 48: 6, 49: 7, 52: 7, 55: 7, 57: 7, 51: 8, 53: 8, 59: 8}
BASE_NAMES = ["onset", "beat", "rms", "centroid_khz"] + [f"mfcc_{i:02d}" for i in range(40)]
MIDI_NAMES = [f"{k}_{c}" for k in KIT for c in ("onset", "vel")]
WIN_S = 0.046                   # analysis window ~46 ms (= 2048 samples at 44.1 kHz)
ONSET_DELTA = 0.02              # peak-picking threshold of librosa onset_detect; chosen on the 14 MMIP takes
                                # (motion/exp_music_features.py): F 0.92 vs 0.86 at librosa's default 0.07, P 0.99
MATCH_S = 0.05                  # onset evaluation tolerance (+-50 ms, the usual MIREX value)


def grid_rate(fps, sr_native=44100):
    """Audio rate to use: the multiple of fps closest to the native rate, so hop = sr / fps is an integer."""
    hop = max(1, round(sr_native / fps))
    return hop * fps, hop


def load_audio(path, fps, stereo="mono"):
    """-> list of (channel name prefix, mono signal), sr, hop."""
    import librosa
    import soundfile as sf
    try:
        sr_native = sf.info(str(path)).samplerate
    except Exception:            # formats soundfile cannot read (e.g. some mp3): assume 44.1 kHz
        sr_native = 44100
    sr, hop = grid_rate(fps, sr_native)
    y, _ = librosa.load(str(path), sr=sr, mono=False)
    y = np.atleast_2d(y)
    if stereo == "mono" or y.shape[0] == 1:
        if stereo != "mono":
            print(f"[music_preprocessing] {path} has one channel: --stereo {stereo} falls back to mono")
        return [("", y.mean(0))], sr, hop
    L, R = y[0], y[1]
    if stereo == "lr":
        return [("L_", L), ("R_", R)], sr, hop
    if stereo == "ms":
        return [("M_", (L + R) / 2), ("S_", (L - R) / 2)], sr, hop
    raise ValueError(f"stereo must be mono, lr or ms, not {stereo}")


def audio_features(y, sr, hop, extra_strength=False, delta=ONSET_DELTA):
    """One mono signal at sr, hop = sr / fps -> [T, 44] (+1 if extra_strength); frame i is centred on
    sample i * hop (time i / fps)."""
    import librosa
    n_fft = int(2 ** np.round(np.log2(WIN_S * sr)))
    strength = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_fft=n_fft)
    on = librosa.onset.onset_detect(onset_envelope=strength, sr=sr, hop_length=hop, delta=delta, units="frames")
    onset = np.zeros_like(strength)
    onset[on[on < len(onset)]] = 1.0
    _, beats = librosa.beat.beat_track(onset_envelope=strength, sr=sr, hop_length=hop)
    beat = np.zeros_like(strength)
    beat[beats[beats < len(beat)]] = 1.0
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    cen = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, n_fft=n_fft, hop_length=hop)
    n = min(len(strength), len(rms), len(cen), mfcc.shape[1])
    cols = [onset[:n], beat[:n], rms[:n], cen[:n] / 1000.0, mfcc[:, :n].T]
    if extra_strength:
        cols.append(strength[:n])
    return np.c_[tuple(cols)].astype(np.float32)


def load_midi(path):
    """-> notes [N, 3]: time (s, tempo changes included), pitch, velocity of every note_on with velocity > 0."""
    import mido
    t, out = 0.0, []
    for msg in mido.MidiFile(str(path)):       # iterating a MidiFile gives delta times in seconds
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            out.append((t, msg.note, msg.velocity))
    return np.array(out, float).reshape(-1, 3)


def midi_features(notes, fps, T):
    """notes -> [T, 18]; each note sets onset = 1 and velocity on the frame nearest its time."""
    M = np.zeros((T, 2 * len(KIT)), np.float32)
    unknown = set()
    for t, p, v in notes:
        k, i = PITCH.get(int(p)), int(round(t * fps))
        if k is None:
            unknown.add(int(p))
            continue
        if 0 <= i < T:
            M[i, 2 * k] = 1.0
            M[i, 2 * k + 1] = max(M[i, 2 * k + 1], v / 127.0)
    return M, sorted(unknown)


def merge_onsets(times, gap=0.03):
    """Note times -> onset times, notes closer than `gap` (a chord: kick + hi-hat) counted once."""
    times = np.sort(times)
    if len(times) == 0:
        return times
    keep = np.r_[True, np.diff(times) > gap]
    return times[keep]


def onset_scores(det, ref, tol=MATCH_S):
    """Greedy one-to-one matching within +-tol -> precision, recall, F, median offset (det - ref) in ms."""
    det, ref = np.sort(det), np.sort(ref)
    used = np.zeros(len(det), bool)
    offs = []
    j0 = 0
    for r in ref:
        while j0 < len(det) and det[j0] < r - tol:
            j0 += 1
        best, bj = tol + 1, -1
        j = j0
        while j < len(det) and det[j] <= r + tol:
            if not used[j] and abs(det[j] - r) < best:
                best, bj = abs(det[j] - r), j
            j += 1
        if bj >= 0:
            used[bj] = True
            offs.append(det[bj] - r)
    tp = len(offs)
    P = tp / max(len(det), 1)
    R = tp / max(len(ref), 1)
    F = 2 * P * R / max(P + R, 1e-12)
    return P, R, F, (1000 * float(np.median(offs)) if offs else np.nan)


def tempo_from_notes(times, lo=60, hi=200, fps=100):
    """BPM of a note train: autocorrelation peak of the (smoothed) onset impulse train within [lo, hi] BPM,
    resolving the usual double/half ambiguity toward the strongest periodicity."""
    import librosa
    T = int(np.ceil((times.max() + 1) * fps))
    x = np.zeros(T)
    x[np.round(times * fps).astype(int)] = 1.0
    x = np.convolve(x, np.hanning(7), mode="same")
    return float(librosa.feature.tempo(onset_envelope=x, sr=fps, hop_length=1, start_bpm=120, max_tempo=hi)[0])


def fit_length(A, T):
    """Cut or pad (repeat the last row) to T frames."""
    if len(A) >= T:
        return A[:T]
    return np.r_[A, np.repeat(A[-1:], T - len(A), 0)]


def process(audio=None, midi=None, fps=60, frames=None, stereo="mono", extra_onset_strength=False,
            delta=ONSET_DELTA):
    """Main entry for other code. Returns a dict with the OUTPUT fields listed in the module docstring."""
    if audio is None and midi is None:
        raise ValueError("give audio and/or midi")
    out = dict(fps=float(fps), stereo=stereo, extra_onset_strength=bool(extra_onset_strength))
    A = notes = None
    if audio is not None:
        chans, sr, hop = load_audio(audio, fps, stereo)
        feats, names = [], []
        for pre, y in chans:
            f = audio_features(y, sr, hop, extra_onset_strength, delta)
            feats.append(f)
            names += [pre + n for n in BASE_NAMES + (["onset_strength"] if extra_onset_strength else [])]
        n = min(len(f) for f in feats)
        A = np.concatenate([f[:n] for f in feats], 1)
        out.update(sr=sr, hop=hop, audio_names=np.array(names))
    if midi is not None:
        notes = load_midi(midi)
        out.update(notes=notes, midi_names=np.array(MIDI_NAMES))
    if frames is not None:
        T = int(frames)
    elif A is not None:
        T = len(A)
    else:
        T = int(np.ceil((notes[:, 0].max() + 1.0) * fps)) if len(notes) else int(fps)
    out["t"] = np.arange(T) / fps
    if A is not None:
        out["audio"] = fit_length(A, T)
    if notes is not None:
        out["midi"], out["unknown_pitches"] = midi_features(notes, fps, T)
    if A is not None and notes is not None and len(notes):
        names = list(out["audio_names"])
        ref = merge_onsets(notes[:, 0])
        det = out["t"][out["audio"][:, names.index(names[0].split("onset")[0] + "onset")] > 0]
        P, R, F, off = onset_scores(det, ref)
        bcol = out["audio"][:, names.index(names[0].split("onset")[0] + "beat")]
        ibi = np.diff(out["t"][bcol > 0])
        out.update(onset_P=P, onset_R=R, onset_F=F, onset_offset_ms=off,
                   tempo_audio=60.0 / float(np.median(ibi)) if len(ibi) else np.nan,
                   tempo_midi=tempo_from_notes(notes[:, 0]))
    return out


AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff")
MIDI_EXT = (".mid", ".midi")


def find_pair(d, need=("audio", "MIDI")):
    """Find the ONE audio file and the ONE MIDI file of a performance folder (any depth; skips __MACOSX and
    hidden files). Dataset-agnostic: no knowledge of any dataset's layout. If a folder holds more than one
    candidate of a kind, raise instead of guessing (pass --audio / --midi explicitly then).
    need: the kinds still to find (a kind given explicitly is not searched, so its ambiguity does not matter).
    -> (audio path or None, midi path or None)."""
    files = [p for p in Path(d).rglob("*")
             if p.is_file() and "__MACOSX" not in p.parts and not p.name.startswith(".")]
    out = []
    for kind, ext in (("audio", AUDIO_EXT), ("MIDI", MIDI_EXT)):
        c = sorted(p for p in files if p.suffix.lower() in ext)
        if kind not in need:
            out.append(None)
            continue
        if len(c) > 1:
            raise ValueError(f"{d}: {len(c)} {kind} files, cannot tell which belongs to the performance; "
                             f"pass it explicitly (--{'audio' if kind == 'audio' else 'midi'} PATH):\n  "
                             + "\n  ".join(map(str, c)))
        out.append(c[0] if c else None)
    return tuple(out)


def report(o):
    T = len(o["t"])
    lines = [f"grid: {T} frames at {o['fps']:g} fps = {T / o['fps']:.2f} s"]
    if "audio" in o:
        A, names = o["audio"], list(o["audio_names"])
        lines.append(f"audio: {A.shape} ({o['stereo']}{', + onset strength' if o['extra_onset_strength'] else ''}), "
                     f"sr {o['sr']} Hz, hop {o['hop']} samples (= {o['hop'] / o['sr'] * 1000:.3f} ms, "
                     f"frame {1000 / o['fps']:.3f} ms), finite {np.isfinite(A).all()}")
        on, bt = names.index(names[0].split("onset")[0] + "onset"), names.index(names[0].split("onset")[0] + "beat")
        lines.append(f"  onsets {int(A[:, on].sum())}, beats {int(A[:, bt].sum())}, "
                     f"rms {A[:, on + 2].min():.3f}-{A[:, on + 2].max():.3f}, centroid {A[:, on + 3].mean():.2f} kHz mean")
    if "midi" in o:
        n, M = o["notes"], o["midi"]
        per = {k: int(M[:, 2 * i].sum()) for i, k in enumerate(KIT)}
        lines.append(f"midi: {len(n)} notes, {int(M[:, 0::2].sum())} onset cells on the grid; per class {per}")
        if o["unknown_pitches"]:
            lines.append(f"  pitches not in the 9-class map (ignored): {o['unknown_pitches']}")
    if "onset_F" in o:
        lines.append(f"onset check (audio onsets vs MIDI, +-50 ms, chords merged): P {o['onset_P']:.2f} "
                     f"R {o['onset_R']:.2f} F {o['onset_F']:.2f}, median offset {o['onset_offset_ms']:+.1f} ms")
        lines.append(f"tempo check: audio beat tracker {o['tempo_audio']:.0f} BPM, MIDI notes {o['tempo_midi']:.0f} BPM"
                     + ("" if abs(o["tempo_audio"] / o["tempo_midi"] - 1) < 0.04 else
                        "  <- differ: check the beat feature of this file"))
    return "\n".join(lines)


def plot(o, path, t0=None, dur=8.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, fps = o["t"], o["fps"]
    if t0 is None:          # a busy stretch: most MIDI notes (or 10 % into the file)
        if "notes" in o and len(o["notes"]):
            nt = o["notes"][:, 0]
            starts = np.arange(0, max(t[-1] - dur, 0) + 1e-9, 1.0)
            t0 = float(starts[np.argmax([((nt >= s) & (nt < s + dur)).sum() for s in starts])]) if len(starts) else 0.0
        else:
            t0 = 0.1 * t[-1]
    s = (t >= t0) & (t < t0 + dur)
    c0 = 0                  # plot the first channel set (mono, L or M)
    rows = (["onset", "rms", "centroid", "mfcc"] if "audio" in o else []) + (["midi"] if "midi" in o else [])
    fig, axs = plt.subplots(len(rows), 1, figsize=(12, 1.6 * len(rows) + 0.6), sharex=True, squeeze=False)
    axs = axs[:, 0]
    hits = o["notes"][(o["notes"][:, 0] >= t0) & (o["notes"][:, 0] < t0 + dur), 0] if "notes" in o else []
    for ax, r in zip(axs, rows):
        if r == "onset":
            A = o["audio"]
            ax.vlines(t[s][A[s, c0] > 0], 0, 1, color="#2a78d6", lw=1.4, label="audio onset (binary)")
            ax.vlines(t[s][A[s, c0 + 1] > 0], 0, 0.5, color="#eb6834", lw=1.4, label="beat (binary)")
            ax.set_ylim(0, 1.1)
            ax.set_yticks([])
            ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
            ax.set_ylabel("onset / beat")
        elif r == "rms":
            ax.plot(t[s], o["audio"][s, c0 + 2], color="#2a78d6", lw=1)
            ax.set_ylabel("rms")
        elif r == "centroid":
            ax.plot(t[s], o["audio"][s, c0 + 3], color="#2a78d6", lw=1)
            ax.set_ylabel("centroid\n(kHz)")
        elif r == "mfcc":
            ax.imshow(o["audio"][s, c0 + 4:c0 + 44].T, aspect="auto", origin="lower", cmap="Greys",
                      extent=[t[s][0], t[s][-1] + 1 / fps, 0, 40])
            ax.set_ylabel("MFCC 0-39")
        elif r == "midi":
            M = o["midi"][s]
            for k in range(len(KIT)):
                on = M[:, 2 * k] > 0
                ax.scatter(t[s][on], np.full(on.sum(), k), s=8 + 40 * M[on, 2 * k + 1], color="#333")
            ax.set_yticks(range(len(KIT)))
            ax.set_yticklabels(KIT, fontsize=7)
            ax.set_ylabel("MIDI")
        if r != "midi":
            for h in hits:
                ax.axvline(h, color="#bbb", lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[-1].set_xlabel("time (s)")
    title = f"{o['fps']:g} fps grid, {o['stereo']}"
    if "onset_F" in o:
        title += (f"; grey lines = MIDI notes; onset F {o['onset_F']:.2f}, offset {o['onset_offset_ms']:+.1f} ms; "
                  f"tempo audio {o['tempo_audio']:.0f} / MIDI notes {o['tempo_midi']:.0f} BPM")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--audio")
    ap.add_argument("--midi")
    ap.add_argument("--input-dir", help="folder of ONE performance: finds its audio and MIDI file inside")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--stereo", choices=["mono", "lr", "ms"], default="mono")
    ap.add_argument("--extra-onset-strength", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    audio, midi = a.audio, a.midi
    if a.input_dir:
        need = tuple(k for k, given in (("audio", audio), ("MIDI", midi)) if not given)
        try:
            wav, mid = find_pair(a.input_dir, need)
        except ValueError as e:
            ap.error(str(e))
        audio, midi = audio or wav, midi or mid
    if audio is None and midi is None:
        ap.error("give --audio and/or --midi, or --input-dir")
    name = Path(a.input_dir).name if a.input_dir else Path(audio or midi).stem
    tags = ("" if a.stereo == "mono" else f"_{a.stereo}") + ("_os" if a.extra_onset_strength else "")
    out = Path(a.out) if a.out else (Path(__file__).resolve().parent.parent / "data/processed/audio_features"
                                     / f"{name}_{a.fps:g}hz{tags}.npz")
    print(f"audio: {audio}\nmidi:  {midi}")
    o = process(audio, midi, a.fps, a.frames, a.stereo, a.extra_onset_strength)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: v for k, v in o.items() if k != "unknown_pitches"})
    print(report(o))
    print(f"saved {out}")
    if a.plot:
        plot(o, out.with_suffix(".png"))
        print(f"plot  {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
