"""Excerpt bench for collision-aware planning: short song windows (real Bi-LSTM motion, robot sticking) where the
free-tip planners (N4 / N4c / R3) produced most unintended contacts (2026-11-30: ride -> tom2, crash -> hihat).
A synthetic single-transition bench (sim/transition_bench.py) did not reproduce the song failures, so the bench is
the song itself, cut to 4 s.

  .venv/bin/python sim/excerpt_bench.py <variant>  -> sim/out/kit/excerpt_bench/<variant>.csv
  .venv/bin/python sim/excerpt_bench.py summary
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sim/out/kit/excerpt_bench"
EXCERPTS = [("19_45_55", 74.5), ("18_30_52", 68.5), ("18_30_52", 72.0), ("19_01_44", 206.0)]
DUR = 4.0


def job(args):
    take, t0 = args
    import numpy as np
    import kit_bimanual as kb
    import kit_retarget as kr
    import sticking as st
    import sticking_robot as sr
    import train_bilstm as tb
    import velocity_ablation as va
    D = tb.load()
    d = D[take]
    kit = kb.Kit(kb.chosen())
    ev = st.events(d["notes"])
    A = sr.plan_robot(ev, sr.load_tmin(str(ROOT / "sim/out/kit/k8_v20_g1/transition_matrix.csv")))[0]
    motion = kr.generate(D, take, "midi_hand_tv", ev, A)
    r = kr.run(d["notes"], kit, lambda e: A, t0, DUR, motion=motion, d=d, iters=60)
    ref = r["hits"][r["hits"].hand >= 0]
    notes = r["out"][r["out"].v_imp >= kr.V_TRIG].copy()
    notes["vel"] = kr.vel_of(notes.v_imp)
    sc, _, _ = kr.scores(ref[["t", "piece", "vel"]], notes)
    fm = va.failure_modes(ref, notes)
    n = len(ref)
    return dict(take=take, t0=t0, n=n, F1=sc["F1"], vel_corr=sc["vel_corr"], vel_mae=sc["vel_mae"],
                **{k[3:]: round(v * n) for k, v in fm.items()},
                coll=sum(v for k, v in r["res"]["other_collisions"].items() if "stick" in k))


def main(var):
    sys.path[:0] = [str(ROOT / "analysis")]
    import objective_ablation as oa
    os.environ.update(oa.BASE)
    os.environ.update({**oa.VARIANTS.get(var, {}), **(oa.VARIANTS["N4"] if var.startswith("C1") else {}),
                       **({"KIT_EXIT_H": var.split("_")[1] if "_" in var else "0.03"} if var.startswith("C1") else {})})
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
    sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "motion")]
    import kit_retarget as kr
    kr.RETARGET = "pd"
    import pandas as pd
    from multiprocessing import Pool
    with Pool(len(EXCERPTS)) as pool:
        df = pd.DataFrame(pool.map(job, EXCERPTS))
    OUT.mkdir(parents=True, exist_ok=True)
    df.assign(var=var).to_csv(OUT / f"{var}.csv", index=False)
    print(df.to_string())


def summary():
    import pandas as pd
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))])
    s = df.groupby("var")[["n", "missed", "weak", "double", "premature", "unintended", "coll"]].sum()
    s["F1_mean"] = df.groupby("var").F1.mean()
    s["vel_corr_mean"] = df.groupby("var").vel_corr.mean()
    txt = f"Excerpt bench ({len(EXCERPTS)} x {DUR:.0f} s song windows; counts summed)\n\n" + s.round(3).to_string() + "\n"
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else main(sys.argv[1])
