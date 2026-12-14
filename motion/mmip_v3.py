"""mmip_v3 = mmip_v2 with two fixed, take-independent corrections (mmip_v2 is left untouched).

1. Start frame. 13 of 14 FBX exports begin with the armature REST pose (T-pose, Hips at the origin) on frame 0;
   the recorded motion starts on frame 1 (18_11_57 was exported from its first keyed frame and has no rest frame).
   Detected as a Hips step > 0.5 m between frames 0 and 1; frame 0 is replaced by frame 1 (motion and hand tips),
   so the number of frames and every timestamp (mocap frame i = audio frame i = i / 60 s) are unchanged.
2. Root translation drift. The Hips XY position is fitted by a straight line over the take (from the first clean
   frame); the drift p_corr(t) = p_raw(t) - v (t - t_ref), t_ref = first clean frame, is removed from the Hips and
   from the stored hand tips (the whole skeleton is translated, as the drift is). Z and all rotations unchanged.
   The same rule for all 14 takes, no per-take parameter. Normal takes have |v| < 15 mm/min, so they barely change;
   20_01_10, 20_19_42, 20_22_43 have 340-580 mm/min with R^2 = 1.00 (analysis/diag_root_drift.py).
   This only corrects the root translation: the drift takes still show 150-320 mm change of the snare-hit hand
   position relative to the Hips (normal takes 15-90 mm), which this does not touch.
root0 (the take centre) is recomputed from the corrected Hips; motion[:, :3] stays Hips - root0.

  python motion/mmip_v3.py        -> data/processed/mmip_v3/<take>.npz + checks.txt
Checks per take: frame count, FK (motion -> hand tips) vs the stored tips, Hips XY slope before / after, the
snare-hit hand-tip drift in world coordinates before / after, kinematic-hit vs MIDI-note timing offset.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
sys.path.insert(0, str(ROOT / "analysis"))
import skeleton as sk  # noqa: E402

SRC = ROOT / "data/processed/mmip_v2"
OUT = ROOT / "data/processed/mmip_v3"
FPS = 60


def snare_drift(tip, notes, s0):
    """World drift (mm) of the left-hand snare-hit position: last fifth vs first fifth of the snare hits."""
    import diag_root_drift as dr
    h = dr.snare_hits(tip, notes)
    h = h[(h[:, 0] >= s0 + FPS) & (h[:, 1] == 1)]
    p = tip[h[:, 0], 1]
    n = max(len(p) // 5, 1)
    return float(np.linalg.norm(p[-n:].mean(0) - p[:n].mean(0)) * 1000)


def timing_offset(tip, notes):
    """Median offset (ms) of kinematic hits (either hand) vs hand MIDI notes, matched within +-50 ms."""
    import demo_groove as dg
    import music_preprocessing as mp
    import train_bilstm as tb
    hand = notes[~np.isin(notes[:, 1].astype(int), tb.FEET)]
    kb, _ = dg.kin_hits(tip)
    return mp.onset_scores(kb / FPS, mp.merge_onsets(hand[:, 0]), tol=0.05)[3]


def build(take):
    z = dict(np.load(SRC / f"{take}.npz"))
    m, tip, root0 = z["motion"].astype(float), z["hand_tip"].astype(float), z["root0"].astype(float)
    T = len(m)
    H = m[:, :3] + root0
    rest = np.linalg.norm(H[1] - H[0]) > 0.5
    if rest:
        m[0], tip[0], H[0] = m[1], tip[1], H[1]
    s0 = int(rest)
    t = np.arange(T) / FPS
    A = np.stack([t[s0:], np.ones(T - s0)], 1)
    v = np.linalg.lstsq(A, H[s0:, :2], rcond=None)[0][0]          # m/s, XY
    shift = np.zeros((T, 3))
    shift[:, :2] = (t - t[s0])[:, None] * v[None]
    Hc, tipc = H - shift, tip - shift[:, None]
    root0c = Hc.mean(0)
    mc = m.copy()
    mc[:, :3] = Hc - root0c
    # checks
    R = sk.sixd_to_mat(mc[:, 3:].reshape(T, len(sk.BODY), 6))
    _, _, tips = sk.fk(mc[:, :3] + root0c, R, z["offsets"].astype(float), float(z["hand_len"]))
    fk_err = float(np.abs(tips - tipc).max() * 1000)
    v_after = np.linalg.lstsq(A, Hc[s0:, :2], rcond=None)[0][0]
    out = dict(z, motion=mc.astype(np.float32), hand_tip=tipc.astype(np.float32), root0=root0c)
    np.savez_compressed(OUT / f"{take}.npz", **out)
    r = dict(take=take, frames_v2=T, frames_v3=len(mc), rest_frame_replaced=bool(rest),
             drift_mm_per_min=float(np.linalg.norm(v) * 60000), drift_total_mm=float(np.linalg.norm(v) * (t[-1] - t[s0]) * 1000),
             slope_after_mm_per_min=float(np.linalg.norm(v_after) * 60000), fk_tip_err_mm=fk_err,
             snare_drift_v2_mm=snare_drift(tip, z["notes"], s0), snare_drift_v3_mm=snare_drift(tipc, z["notes"], s0),
             hips_xy_std_v2_mm=float(np.linalg.norm(H[s0:, :2].std(0)) * 1000),
             hips_xy_std_v3_mm=float(np.linalg.norm(Hc[s0:, :2].std(0)) * 1000),
             hit_offset_ms=timing_offset(tipc, z["notes"]),
             audio_same=bool(np.array_equal(z["audio"], out["audio"])), notes_same=bool(np.array_equal(z["notes"], out["notes"])))
    return r


def main():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [build(p.stem) for p in sorted(SRC.glob("*.npz"))]
    df = pd.DataFrame(rows).set_index("take")
    pd.set_option("display.width", 250)
    txt = df.round(2).to_string()
    txt += ("\n\nNotes: frames_v2 == frames_v3 (no frame removed). 19_01_44: the FBX export has one non-finite key on "
            "its last frame; motion/mmip_dataset.py already cut that trailing frame in v2 (13392 of 13393 frames, audio "
            "computed for the same 13392 frames), v3 keeps it so. hit_offset_ms: median time of the kinematic hit "
            "(stick-tip height minimum after a downstroke) minus the hand MIDI note, after correction.")
    print(txt)
    (OUT / "checks.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
