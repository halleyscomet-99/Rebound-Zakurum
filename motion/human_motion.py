"""HumanMotion: the one interface between "where the drummer motion comes from" and everything downstream.

V1 (replay):    HumanMotion.from_mmip(take)                      the recorded MMIP motion
V2 (generated): HumanMotion.from_array(motion, notes, like=take)  a generator output in the same 93-D format
Downstream (branch 3A human animation, branch 3B robot retargeting) only uses this class, so swapping the
source changes nothing after it.

motion [T, 93] at 60 Hz = Hips position (3, relative to root0) + 15 local bone rotations in 6D (skeleton.BODY).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skeleton import BODY, HAND, fk, sixd_to_mat

DATA = Path(__file__).resolve().parent.parent / "data/processed" / __import__("os").environ.get("MMIP_DATA", "mmip_v2")


@dataclass
class HumanMotion:
    motion: np.ndarray          # [T, 93]
    notes: np.ndarray           # [N, 3] time s, MIDI pitch, velocity
    offsets: np.ndarray         # [B, 3] bone offsets (the skeleton the motion is played on)
    root0: np.ndarray           # [3]
    hand_len: float
    fps: float = 60.0
    source: str = ""

    @classmethod
    def from_mmip(cls, take):
        z = np.load(DATA / f"{take}.npz")
        n = int(np.asarray(z["valid"]).sum()) if "valid" in z else len(z["motion"])   # cut padded end frames
        return cls(z["motion"][:n].astype(float), z["notes"], z["offsets"], z["root0"], float(z["hand_len"]),
                   float(z["fps"]), f"mmip:{take}")

    @classmethod
    def from_array(cls, motion, notes, like, source="generated"):
        """A generated motion, played on the skeleton of MMIP take `like` (all takes share one drummer)."""
        z = np.load(DATA / f"{like}.npz")
        return cls(np.asarray(motion, float), np.asarray(notes), z["offsets"], z["root0"], float(z["hand_len"]),
                   60.0, source)

    def __len__(self):
        return len(self.motion)

    def fk(self):
        """-> joint positions [T, B, 3], world rotations [T, B, 3, 3], hand tips [T, 2, 3] (right, left)."""
        T = len(self.motion)
        Rl = sixd_to_mat(self.motion[:, 3:].reshape(T, len(BODY), 6))
        return fk(self.motion[:, :3] + self.root0, Rl, self.offsets, self.hand_len)

    def joint(self, name, X=None):
        X = self.fk()[0] if X is None else X
        return X[:, BODY.index(name)]


__all__ = ["HumanMotion", "BODY", "HAND"]
