"""Is the O4 velocity scatter a stick-pivot resonance? Re-simulate saved plans (no re-planning) with the pivot
stiffness k in K (natural frequency sqrt(k / I) / 2 pi = 5.5 / 7.8 / 11 / 15.6 Hz) and the damping scaled with sqrt(k)
so the damping ratio stays 0.31 -- only the natural frequency moves. Per target note (first contact within 20 ms):
velocity error; grouped by the interval to the previous note of the same hand (stroke rate 1 / gap). Resonance predicts
the worst error where 2 / gap (the second harmonic of the stroke rate) ~ f_n, i.e. the error peak moves with k.

  .venv/bin/python sim/pivot_resonance.py -> sim/out/kit/pivot_resonance/{notes.csv, summary.txt}
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis"), str(ROOT / "sim")]
OUT = ROOT / "sim/out/kit/pivot_resonance"
SEGS = ["18_30_52_60", "19_01_44_198", "19_45_55_60"]
K = (4.0, 8.0, 16.0, 32.0)


def job(a):
    seg, var, k = a
    import kit_bimanual as kb
    import kit_retarget as kr
    kb.PIVOT = (k, 0.1 * np.sqrt(k / 8.0), kb.PIVOT[2])
    kit = kb.Kit(kb.chosen())
    src = ROOT / f"motion/out/kit/rt/{seg}_rt_pd_V1_{var}"
    z = np.load(f"{src}.npz")
    hits = pd.read_csv(f"{src}_hits.csv")
    ev, _, _, _ = kr.simulate(kit, z["tt"], {"right": z["q_right"], "left": z["q_left"]})
    notes = kr.robot_notes(ev)
    rows = []
    for h, s in ((0, "right"), (1, "left")):
        g = hits[hits.hand == h].sort_values("t")
        prev = np.r_[np.nan, g.t.values[:-1]]
        for r, tp in zip(g.itertuples(), prev):
            c = notes[(notes.side == s) & (notes.piece == r.piece) & (np.abs(notes.t - r.t) <= kr.TOL)].sort_values("t")
            rows.append(dict(seg=seg, var=var, k=k, side=s, piece=r.piece, vel=r.vel, gap=r.t - tp,
                             played=len(c) > 0, vel_out=float(kr.vel_of(c.v_imp.iloc[0])) if len(c) else np.nan))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, v, k) for s in SEGS for v in ("O1", "O4") for k in K]
    with Pool(12) as p:
        df = pd.DataFrame(sum(p.map(job, jobs), []))
    df.to_csv(OUT / "notes.csv", index=False)
    df["err"] = df.vel_out - df.vel
    df["bad"] = (~df.played) | (df.err.abs() > 20)
    df["rate_hz"] = pd.cut(1 / df.gap, [0, 2.5, 3.5, 4.5, 6, 20], labels=["<2.5", "2.5-3.5", "3.5-4.5", "4.5-6", ">6"])
    I = 3.32e-3
    txt = ("Pivot resonance check: share of target notes missed or |velocity error| > 20 MIDI, by stroke rate of that "
           "hand (1 / gap) and pivot stiffness k (damping ratio fixed 0.31; f_n = " +
           ", ".join(f"{k:g}: {np.sqrt(k / I) / 2 / np.pi:.1f} Hz" for k in K) + ")\n")
    for v in ("O1", "O4"):
        x = df[df["var"] == v]
        txt += f"\n[{v}] bad share\n" + x.pivot_table(index="rate_hz", columns="k", values="bad", aggfunc="mean",
                                                       observed=True).round(3).to_string()
        txt += f"\n[{v}] velocity corr (played notes)\n" + x[x.played].groupby("k").apply(
            lambda g: np.corrcoef(g.vel, g.vel_out)[0, 1], include_groups=False).round(3).to_string() + "\n"
    txt += "\nnotes per rate bin\n" + df[(df["var"] == "O4") & (df.k == 8)].rate_hz.value_counts().sort_index().to_string() + "\n"
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
