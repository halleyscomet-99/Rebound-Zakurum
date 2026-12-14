"""Phase-dependent gain scheduling sweep (rule-based adaptive impedance, baseline C of the impedance study).

Re-simulates SAVED plans (motion/out/kit/rt/<seg>_rt_<mode>.npz; planning is the slow part, simulation ~5 s) with
  Kp_j(t) = Kp_j(x1) * alpha_j(t),  Kd_j(t) = Kd_j(x1) * beta_j(t)
  alpha = pre outside the impacts, post in [t_hit, t_hit + win], 10 ms cosine ramps; beta = sqrt(alpha) (damping ratio
  kept) or constant sqrt(pre); joints all / wrist (J5-J7) / arm (J1-J4)
Metrics per run: F1 / precision / recall, double strikes (extra notes on the same piece 25-150 ms after a target, the
second-strike failure), timing, velocity corr / MAE, rebound height (max tip rise above the face 20-150 ms after the
impact, median, mm), torque saturation. Plans were made with the x2 calibration (lag compensation), so a different
pre-impact gain shifts the timing a little: re-calibrate for the chosen schedule.

  .venv/bin/python sim/gain_schedule.py [--modes none pd] -> sim/out/kit/gain_schedule/{runs.csv, summary.txt}
"""
import argparse
import itertools
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis"), str(ROOT / "sim")]
RT = ROOT / "motion/out/kit/rt"
OUT = ROOT / "sim/out/kit/gain_schedule"
SEGS = ["19_01_44_198", "18_30_52_60", "19_45_55_60"]
_KIT = None


def kit():
    global _KIT
    if _KIT is None:
        import kit_bimanual as kb
        _KIT = kb.Kit(kb.chosen())
    return _KIT


def evaluate(hits, out_ev, trace, kitobj):
    import kit_retarget as kr
    ref = hits[hits.hand >= 0]
    notes = kr.robot_notes(out_ev)
    sc, _, _ = kr.scores(ref[["t", "piece", "vel"]], notes)
    dbl = 0
    for (p, s), g in notes.groupby(["piece", "side"]) if len(notes) else []:
        rt = ref[ref.piece == p].t.values
        for t in g.t.values:
            dtr = t - rt
            dtr = dtr[dtr > 0.025]
            if len(dtr) and dtr.min() < 0.15 and np.abs(t - rt).min() > kr.TOL:
                dbl += 1
    reb = []
    t = trace[:, 0]
    for h, col in ((0, 3), (1, 6)):
        for r in ref[ref.hand == h].itertuples():
            i0 = np.searchsorted(t, r.t)
            sel = (t > r.t + 0.02) & (t < r.t + 0.15)
            if sel.any() and i0 < len(t):
                reb.append((trace[sel, col].max() - trace[i0, col]) * 1000)
    return dict(F1=sc["F1"], precision=sc["precision"], recall=sc["recall"], timing_abs_ms=sc["timing_abs_ms"],
                timing_mean_ms=sc["timing_mean_ms"], vel_corr=sc["vel_corr"], vel_mae=sc["vel_mae"],
                double=dbl, double_per_note=dbl / len(ref), rebound_mm=float(np.median(reb)) if reb else np.nan)


def job(args):
    import kit_retarget as kr
    seg, mode, sched = args
    src = RT / f"{seg}_rt_{mode}"
    z = np.load(f"{src}.npz")
    hits = pd.read_csv(f"{src}_hits.csv")
    hit_t = {s: np.sort(hits[(hits.hand == h)].t.values) for h, s in ((0, "right"), (1, "left"))}
    K = kit()
    ev, other, use, _ = kr.simulate(K, z["tt"], {"right": z["q_right"], "left": z["q_left"]}, sched=sched, hit_t=hit_t)
    tr = use.pop("trace")
    row = dict(seg=seg, mode=mode, **{k: (v if not isinstance(v, (list, tuple)) else "".join(map(str, v)))
                                      for k, v in sched.items()})
    row.update(evaluate(hits, ev, tr, K))
    row["sat_frac"] = max(use[s]["sat_frac"] for s in ("right", "left"))
    row["collisions"] = int(sum(v for k, v in other.items() if "stick" in "|".join(k)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["none", "pd"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    scheds = [dict(pre=p, post=p, win=0.05, joints=tuple(range(7))) for p in (1.0, 1.5, 2.0)]      # constant
    for pre, post, win in itertools.product((1.0, 1.5, 2.0), (0.25, 0.5, 0.75), (0.02, 0.035, 0.05, 0.075)):
        if post < pre:
            scheds.append(dict(pre=pre, post=post, win=win, joints=tuple(range(7))))
    for pre, post, win, beta, jn in itertools.product((2.0,), (0.25, 0.5), (0.035, 0.05), ("const",),
                                                      ((0, 1, 2, 3, 4, 5, 6),)):
        scheds.append(dict(pre=pre, post=post, win=win, beta=beta, joints=jn))
    for pre, post, win, jn in itertools.product((2.0,), (0.25, 0.5), (0.035, 0.05), ((4, 5, 6), (0, 1, 2, 3))):
        scheds.append(dict(pre=pre, post=post, win=win, joints=jn))
    jobs = [(s, m, sc) for s in SEGS for m in a.modes for sc in scheds]
    print(len(scheds), "schedules x", len(SEGS) * len(a.modes), "plans =", len(jobs), "runs", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            rows.append(r)
            if i % 50 == 0:
                print(i, flush=True)
    df = pd.DataFrame(rows)
    df["beta"] = df.get("beta", pd.Series(index=df.index)).fillna("matched")
    df.to_csv(OUT / "runs.csv", index=False)
    summarize(df)


def summarize(df):
    keys = ["mode", "pre", "post", "win", "beta", "joints"]
    M = ["F1", "precision", "recall", "double_per_note", "timing_abs_ms", "vel_corr", "vel_mae", "rebound_mm", "sat_frac",
         "collisions"]
    g = df.groupby(keys)[M].mean().reset_index()
    txt = "Phase-dependent gain scheduling (mean over 3 segments); gains relative to the x1 robot defaults\n"
    for mode, sub in g.groupby("mode"):
        txt += f"\n[{mode}] constant gains (post = pre)\n" + sub[sub.post == sub.pre].round(3).to_string(index=False)
        txt += f"\n[{mode}] best 12 schedules by F1\n" + sub.sort_values("F1", ascending=False).head(12).round(3).to_string(index=False)
        txt += f"\n[{mode}] effect of post-impact gain (pre 2, all joints, matched damping), mean over windows\n" + \
            sub[(sub.pre == 2.0) & (sub.joints == "0123456") & (sub.beta == "matched")].groupby("post")[M].mean().round(3).to_string()
        txt += f"\n[{mode}] effect of the window (pre 2, post <= 0.5, all joints, matched)\n" + \
            sub[(sub.pre == 2.0) & (sub.post <= 0.5) & (sub.joints == "0123456") & (sub.beta == "matched")].groupby("win")[M].mean().round(3).to_string()
        txt += f"\n[{mode}] which joints (pre 2, post <= 0.5)\n" + \
            sub[(sub.pre == 2.0) & (sub.post <= 0.5)].groupby(["joints", "beta"])[M].mean().round(3).to_string() + "\n"
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize(pd.read_csv(OUT / "runs.csv", dtype={"joints": str}))
    else:
        main()
