"""Build the V2 training set from MMIP: per take, 60 Hz frames of
  motion   [T, 93]  Hips position (3, m, relative to the take's mean) + 15 local bone rotations in 6D (90)
  audio    [T, 44]  Disney-style features from motion/music_preprocessing.py (binary onset, binary beat, RMS
                    envelope, spectral centroid, 40 MFCC)
  midi     [T, 18]  9 drum classes (Groove mapping) x (onset 0/1, velocity/127) on the frame nearest each note
  notes    [N, 3]   raw events (time s, MIDI pitch, velocity), not quantised
plus the fixed bone offsets (for FK) and the take's hand-tip trajectories. Mocap frame 0 = audio sample 0 = MIDI
t 0 (checked in docs/mmip_check.md); motion/music_preprocessing.py puts audio frame i at i / 60 s = mocap frame i.

  python motion/mmip_dataset.py            # all takes -> data/processed/mmip_v2/<take>.npz + checks.txt
Checks printed per take: FK reconstruction error (rotations + offsets -> exported joint positions) and how well
the binary audio onsets match the MIDI notes (F, +-50 ms) with their median offset.
"""
import sys
from pathlib import Path

import mido
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skeleton import BODY, PARENT, fk, mat_to_6d, sixd_to_mat, world_to_local  # noqa: E402
import music_preprocessing as mp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/processed/mmip"
RAW = ROOT / "data/external/mmip"
OUT = ROOT / "data/processed/mmip_v2"
FPS = 60

# Groove MIDI Dataset 9-class reduction (Gillick et al. 2019)
KIT = ["kick", "snare", "hh_closed", "hh_open", "tom_low", "tom_mid", "tom_high", "crash", "ride"]
PITCH = {36: 0, 35: 0, 38: 1, 40: 1, 37: 1, 42: 2, 22: 2, 44: 2, 46: 3, 26: 3, 43: 4, 58: 4, 41: 4, 47: 5, 45: 5,
         50: 6, 48: 6, 49: 7, 52: 7, 55: 7, 57: 7, 51: 8, 53: 8, 59: 8}


def midi_notes(path):
    t, out = 0.0, []
    for msg in mido.MidiFile(path):                  # iterating a MidiFile yields delta times in seconds
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            out.append((t, msg.note, msg.velocity))
    return np.array(out)


def midi_frames(notes, T):
    M = np.zeros((T, 2 * len(KIT)), np.float32)
    for t, p, v in notes:
        k = PITCH.get(int(p))
        i = int(round(t * FPS))
        if k is None or i >= T:
            continue
        M[i, 2 * k] = 1.0
        M[i, 2 * k + 1] = max(M[i, 2 * k + 1], v / 127.0)
    return M


FLIP = np.diag([1.0, -1.0, -1.0])       # 180 deg about the bone x axis


def canonical_frames(P, Rw):
    """One bone-axis convention for every take: bone y axis from the joint toward its child (Blender's head ->
    tail); the hand's y axis along the forearm direction. 13 of 14 MMIP FBX files have every bone from Spine1 on
    reversed (y toward the parent); 18_11_57 has the standard direction, so its local rotations were ~180 deg away
    from the other takes' and the exported hand "tip" pointed back toward the elbow in the 13 takes. A bone whose
    y axis points the wrong way gets R <- R @ diag(1, -1, -1) (x axis kept, as measured); joint positions are
    unchanged (the offsets are recomputed from the new frames)."""
    Rw = Rw.copy()
    for j in range(1, len(BODY)):
        child = [c for c in range(len(BODY)) if PARENT[c] == j]
        d = P[:, child[0]] - P[:, j] if child else P[:, j] - P[:, PARENT[j]]
        if np.einsum("ti,ti->t", Rw[:, j, :, 1], d).mean() < 0:
            Rw[:, j] = Rw[:, j] @ FLIP
    return Rw


def build(take):
    z = np.load(SRC / f"{take}.npz")
    assert list(z["body_names"]) == BODY and (z["body_parent"] == PARENT).all()
    P, Rw, tip = z["body_pos"], z["body_rot"], z["hand_tip"]
    ok = np.isfinite(Rw).all((1, 2, 3)) & np.isfinite(P).all((1, 2))
    T = int(np.argmin(ok)) if not ok.all() else len(P)     # 19_01_44 has one bad key on its last frame
    assert ok[:T].all() and not ok[T:].any(), f"{take}: bad frames inside the take"
    P, Rw = P[:T], canonical_frames(P[:T], Rw[:T])
    offsets = np.zeros((len(BODY), 3))
    for j in range(1, len(BODY)):
        offsets[j] = np.einsum("tji,tj->ti", Rw[:, PARENT[j]], P[:, j] - P[:, PARENT[j]]).mean(0)
    hand_len = float(np.linalg.norm(tip[0, 1] - P[0, BODY.index("LeftHand")]))   # 0.03 m (short MMIP hand bone)
    tip = np.stack([P[:, BODY.index(h)] + Rw[:, BODY.index(h), :, 1] * hand_len
                    for h in ("RightHand", "LeftHand")], 1)        # canonical tip: 3 cm past the wrist
    Rl = world_to_local(Rw)
    root0 = P[:, 0].mean(0)
    motion = np.c_[P[:, 0] - root0, mat_to_6d(Rl).reshape(T, -1)].astype(np.float32)

    # check: motion vector -> FK -> joint positions
    X, _, tips = fk(motion[:, :3].astype(float) + root0, sixd_to_mat(motion[:, 3:].reshape(T, -1, 6).astype(float)),
                    offsets, hand_len)
    fk_err = float(np.abs(X - P).max() * 1000)
    tip_err = float(np.abs(tips - tip).max() * 1000)

    d = next(RAW.glob(f"Drums_03_09_24_{take}"))
    mid = next(p for p in d.iterdir() if p.suffix.lower() == ".mid")
    notes = midi_notes(mid)
    audio = mp.process(d / "Drums.wav", None, FPS, T)["audio"]     # Disney-style 44-D, binary onset
    midi = midi_frames(notes, T)
    det = np.flatnonzero(audio[:, 0] > 0) / FPS
    _, _, onset_f, off = mp.onset_scores(det, mp.merge_onsets(notes[:, 0]))
    np.savez_compressed(OUT / f"{take}.npz", motion=motion, audio=audio, midi=midi, notes=notes,
                        offsets=offsets, root0=root0, hand_len=hand_len, hand_tip=tip.astype(np.float32),
                        fps=FPS, kit=np.array(KIT), body=np.array(BODY), parent=PARENT)
    return (f"{take}: {T} frames ({T / FPS / 60:.1f} min), {len(notes)} notes, FK err {fk_err:.3f} mm, "
            f"hand-tip err {tip_err:.3f} mm, audio onsets vs MIDI F {onset_f:.2f}, offset {off:+.1f} ms")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    takes = sys.argv[1:] or sorted(p.stem for p in SRC.glob("*.npz"))
    lines = [build(t) for t in takes]
    for line in lines:
        print(line)
    (OUT / "checks.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
