"""Step 2 ablation: MIDI velocity -> impact speed mapping (linear / nonlinear) x fixed speed / speed interval,
proximal-distal retargeting (pd) and the rule baseline (none); default adaptive gains, pivot damping 0.1, recalibrated.

  V1 linear 0.4-1.5 m/s, fixed     V2 linear, +-15 % interval
  V3 nonlinear (gamma 1.8) 0.2-1.5, fixed     V4 nonlinear, +-15 % interval
Each run's velocities are read back through ITS curve (the drum module's curve is set to match the mapping).
Accuracy: F1, precision, recall, timing, vel corr, vel MAE (MIDI), dynamic range (p90 - p10 of the played velocity
vs the input's), ghost-note success (input vel < 40: played, and played < 60), double strikes.
Liveliness at the TCP vs the human hand over the same window: lift p10 / contrast / shape corr, distal share.

  MMIP_DATA=mmip_v3.1 .venv/bin/python analysis/velocity_ablation.py -> analysis/report/velocity_ablation/{runs.csv, summary.txt}
"""
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis"), str(ROOT / "sim")]
import expressiveness_transfer as et  # noqa: E402
import liveliness as lv  # noqa: E402
import sticking as st  # noqa: E402

RT = ROOT / "motion/out/kit/rt"
OUT = ROOT / "analysis/report/velocity_ablation"
VAR = {"V1": (0.4, 1.0), "V2": (0.4, 1.0), "V3": (0.2, 1.8), "V4": (0.2, 1.8)}


def distal_share(kit, tr, hits):
    m, d = kit.m, mujoco.MjData(kit.m)
    jp = np.zeros((3, m.nv))
    t = tr[:, 0]
    dt = np.median(np.diff(t))
    out = []
    for h, s, c in ((0, "right", 7), (1, "left", 14)):
        q = tr[:, c:c + 7]
        qd = np.gradient(q, dt, axis=0)
        for tk in hits[hits.hand == h].t.values:
            i = int(np.searchsorted(t, tk - 0.004))
            if not 0 < i < len(t):
                continue
            d.qpos[kit.qi[s]] = q[i]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jp, None, kit.tip[s])
            J = jp[:, kit.vi[s]]
            va, vw = J[2, :4] @ qd[i, :4], J[2, 4:] @ qd[i, 4:]
            if va + vw < -0.1:
                out.append(vw / (va + vw))
    return float(np.median(out)) if out else np.nan


def failure_modes(ref, out, tol=0.02, win=0.15):
    """Per target: missed / weak (|vel err| > 20) / ok; per extra robot note (not within tol of a target on its piece):
    double (same side+piece, 20-150 ms AFTER one of that side's targets on the piece), premature (20-150 ms BEFORE one),
    unintended (no target of that side on that piece within 150 ms: a stray hit while moving)."""
    import kit_retarget as kr
    r = dict(missed=0, weak=0, double=0, premature=0, unintended=0)
    for t in ref.itertuples():
        c = out[(out.piece == t.piece) & (np.abs(out.t - t.t) <= tol)]
        if not len(c):
            r["missed"] += 1
        elif abs(float(kr.vel_of(c.v_imp.max())) - t.vel) > 20:
            r["weak"] += 1
    for o in out.itertuples():
        same = ref[ref.piece == o.piece]
        if len(same) and np.abs(same.t - o.t).min() <= tol:
            continue
        mine = same[same.hand == (0 if o.side == "right" else 1)]
        d = o.t - mine.t.values
        if ((d > tol) & (d < win)).any():
            r["double"] += 1
        elif ((d < -tol) & (d > -win)).any():
            r["premature"] += 1
        else:
            r["unintended"] += 1
    n = len(ref)
    return {f"fm_{k}": v / n for k, v in r.items()}


def main():
    import kit_bimanual as kb
    import kit_retarget as kr
    import train_bilstm as tb
    import gain_schedule as gs
    OUT.mkdir(parents=True, exist_ok=True)
    D = tb.load()
    kit = kb.Kit(kb.chosen())
    human = {}
    rows = []
    pat = sys.argv[1] if len(sys.argv) > 1 else "*_rt_*_V?.npz"
    out_dir = OUT / (sys.argv[2] if len(sys.argv) > 2 else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(RT.glob(pat)):
        take, t0, mode, var, sfx = re.match(r"(\d+_\d+_\d+)_(\d+)_rt_(\w+?)_(V\d)(.*)", f.stem).groups()
        var = var + sfx
        kr.V_LO, kr.V_GAMMA = VAR[var[:2]]
        hits = pd.read_csv(f"{RT / f.stem}_hits.csv")
        out = pd.read_csv(f"{RT / f.stem}_out.csv")
        z = np.load(f)
        ref = hits[hits.hand >= 0]
        notes = out[out.v_imp >= kr.V_TRIG].copy()
        notes["vel"] = kr.vel_of(notes.v_imp)
        sc, per, pairs = kr.scores(ref[["t", "piece", "vel"]], notes)
        row = dict(take=take, mode=mode, var=var, **{k: sc[k] for k in ("F1", "precision", "recall", "timing_abs_ms",
                                                                         "vel_corr", "vel_mae")})
        row["range_in"] = float(np.subtract(*np.percentile(ref.vel, [90, 10])))
        row["range_out"] = float(np.subtract(*np.percentile(notes.vel, [90, 10]))) if len(notes) else np.nan
        # ghost notes: matched (a note within TOL on the piece) and played soft
        gh = ref[ref.vel < 40]
        ok = 0
        for r in gh.itertuples():
            c = notes[(notes.piece == r.piece) & (np.abs(notes.t - r.t) <= kr.TOL)]
            ok += int(len(c) > 0 and c.vel.min() < 60)
        row["ghost_n"], row["ghost_ok"] = len(gh), ok / max(len(gh), 1)
        row["double_per_note"] = gs.evaluate(hits, out, z["trace"], kit)["double_per_note"]
        row.update(failure_modes(ref, notes))
        # liveliness at the TCP vs the human hand
        if take not in human:
            d = D[take]
            ev = st.events(d["notes"])
            tips = st.tips_of(d, d["motion"].astype(float))
            human[take] = lv.hand_strokes(tips, 60, ev, [lb["hands"] for lb in st.label(tips, ev)], float(t0), float(t0) + 20)
        tr = z["trace"]
        ex = et.fk_heights(kit, tr[:, 0], {"right": tr[:, 7:14], "left": tr[:, 14:21]})
        S = et.side_strokes(tr[:, 0], {s: v[1] for s, v in ex.items()}, ref)
        mt = lv.metrics(S, human[take])
        row.update(tcp_lift_p10_mm=mt["lift_p10_mm"], tcp_contrast=mt["lift_contrast"], tcp_shape_corr=mt["shape_corr"],
                   distal_share=distal_share(kit, tr, ref))
        rows.append(row)
        print(f.stem, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "runs.csv", index=False)
    cols = [c for c in df.columns if c not in ("take", "mode", "var")]
    hm = pd.concat(human.values())
    txt = ("Velocity mapping ablation (mean over 3 segments); human hand over the same windows: lift p10 "
           f"{np.percentile(hm.lift, 10) * 1000:.1f} mm, contrast {np.percentile(hm.lift, 90) / np.percentile(hm.lift, 10):.1f}\n\n"
           + df.groupby(["mode", "var"])[cols].mean().round(3).to_string() + "\n\nper segment\n"
           + df.set_index(["take", "mode", "var"])[cols].round(3).to_string() + "\n")
    print(txt)
    (out_dir / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
