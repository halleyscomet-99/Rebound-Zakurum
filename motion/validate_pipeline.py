"""Layered validation of audio -> human motion -> OpenArm (MuJoCo): is each step right, on its own reference?

Three inputs go through the IDENTICAL retargeting + trajectory optimisation + MuJoCo simulation, on the same notes
(the left snare hits labelled from the REAL motion) and the same 15 s segment (densest left-snare window) of every
MMIP take:
  A  real     the recorded motion of the take                        -> validates the conversion itself
  B  bilstm   the Bi-LSTM leave-one-take-out output (never saw the take)  -> the thing being evaluated
  B' bilstm_own  same generated motion, but the hand of each note labelled from the GENERATED hands (full system:
              notes it gives to the wrong hand are missed, see own_missed / own_extra vs the real labels)
  C  none     a constant mean pose: no human motion, the stroke comes only from MIDI + the velocity envelope (lower
              bound: what the robot does without any human motion prior)
Per run: sim scores (hits, timing, rebound), actuator use, optimiser fit, and how close the ROBOT stick-tip path is
to the one obtained from the real motion (A), away from the hits (>= 60 ms from any hit, where the contact
constraint does not force the path): RMSE (mm), correlation of the height and of the 3-D velocity.
Also the plausibility of B's joint angles: share of frames whose arm-bone rotation angle lies outside the range of
the real MMIP drummer (0.5-99.5 percentile over all 14 takes).

  python motion/validate_pipeline.py              -> analysis/report/validation/{runs.csv, summary.txt}
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "3")             # 6 workers x 3 threads; default threading oversubscribes the CPU
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
TAG = os.environ.get("MODEL_TAG", "")           # Bi-LSTM checkpoint tag, e.g. _v3 (trained on mmip_v3)
OUT = ROOT / "analysis/report/validation" / (os.environ.get("MMIP_DATA", "mmip_v2") + TAG
                                              + os.environ.get("VALIDATE_TAG", ""))
DUR = 15.0


def predictions():
    """Bi-LSTM LOTO prediction for every take (cached .npy)."""
    import torch
    import demo_groove as dg
    import train_bilstm as tb
    D = tb.load()
    out = {}
    for k in D:
        p = tb.MODELS / f"{k}_aligned{TAG}_pred.npy"
        if not p.exists():
            net = tb.Net(44).to(tb.DEV)
            net.load_state_dict(torch.load(tb.MODELS / f"{k}_aligned{TAG}.pt", map_location=tb.DEV))
            np.save(p, dg.generate(net.eval(), dg.norm_stats(D, k), D[k]["audio"]).astype(np.float32))
        out[k] = str(p)
    return out


def run(job):
    """Cached per job in OUT/cache so an interrupted run resumes."""
    c = OUT / "cache" / f"{job[0]}_{job[1]}.pkl"
    if c.exists():
        return pickle.loads(c.read_bytes())
    tic = time.time()
    res = _run(job)
    c.parent.mkdir(parents=True, exist_ok=True)
    c.write_bytes(pickle.dumps(res))
    print(f"done {job[0]} {job[1]}  {time.time() - tic:.0f}s  hits {res[0]['sim_hit']}/{res[0]['sim_notes']}", flush=True)
    return res


def _run(job):
    take, src, pred_path = job
    import retarget_mmip as rm
    from human_motion import HumanMotion
    a = rm.build_parser().parse_args([])
    src, _, alpha = src.partition("@")          # "bilstm@1.1": amplitude ablation (rm.plan --alpha)
    a.alpha = float(alpha) if alpha else 1.0
    real = HumanMotion.from_mmip(take)
    hits = rm.left_snare_hits(real.fk()[2], real.notes)
    ht = hits[:, 0]
    starts = np.arange(5, ht.max() - DUR, 1.0)
    a.t0, a.dur = float(starts[np.argmax([((ht >= s) & (ht < s + DUR)).sum() for s in starts])]), DUR
    if src == "real":
        hm = real
    elif src in ("bilstm", "bilstm_own"):
        hm = HumanMotion.from_array(np.load(pred_path), real.notes, like=take)
    else:                                  # constant mean pose of the other 13 takes
        z = [np.load(rm.DATA / f"{k}.npz")["motion"] for k in
             sorted(p.stem for p in rm.DATA.glob("*.npz")) if k != take]
        mean = np.concatenate(z).mean(0)
        hm = HumanMotion.from_array(np.tile(mean, (len(real), 1)), real.notes, like=take)
    own = {}
    if src == "bilstm_own":
        oh = rm.left_snare_hits(hm.fk()[2], real.notes)
        seg = lambda h: set(np.round(h[(h[:, 0] >= a.t0) & (h[:, 0] < a.t0 + DUR), 0], 3)) if len(h) else set()
        rs, gs = seg(hits), seg(oh)
        own = dict(own_real_notes=len(rs), own_missed=len(rs - gs), own_extra=len(gs - rs))
        hits = oh
    pl = rm.plan(hm, a, hits_all=hits)
    r, notes, _, use = rm.execute(pl, a.k)
    s = rm.pc.summary(notes)
    q = pl["q"]
    jerk = float(np.abs(np.diff(q, 3, axis=0)).mean() * rm.HZ ** 3)
    tau_ratio = float(np.max(np.array(use["peak_tau"]) / np.array(use["tau_limit"])))
    return dict(take=take, src=job[1], alpha=a.alpha, t0=a.t0,
                **{k: use[k] for k in ("plan_speed_over_frac", "exec_speed_over_frac", "tip_follow_rms_mm")}, **own, robot_jerk=jerk, peak_tau_ratio=tau_ratio,
                **{f"sim_{k}": v for k, v in s.items()},
                **{f"plan_{k}": v for k, v in pl["info"].items()},
                sat_max=max(use["sat_frac"]), peak_speed_over=float(np.max(np.array(use["peak_speed"]) /
                                                                           np.array(use["speed_limit"]))),
                track_err_max=max(use["track_err_rad"])), dict(tt=pl["tt"], tip=pl["tip"], elb=pl["elb"],
                                                                hits=pl["hits"].t.values,
                                                                r_t=r["t"], r_z=r["tip_z"])


def similarity(ref, x):
    """Robot stick-tip path of x vs of the real-motion run, frames >= 60 ms from any hit."""
    tt = ref["tt"]
    far = np.abs(tt[:, None] - ref["hits"][None]).min(1) >= 0.06 if len(ref["hits"]) else np.ones(len(tt), bool)
    far &= (tt >= 0.5) & (tt <= tt[-1] - 0.5)
    a, b = ref["tip"][far], x["tip"][far]
    va, vb = np.gradient(ref["tip"], axis=0)[far], np.gradient(x["tip"], axis=0)[far]
    corr = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if u.std() > 1e-9 and v.std() > 1e-9 else 0.0
    ea, eb = ref["elb"][far], x["elb"][far]
    return dict(elb_rmse_mm=float(np.sqrt(((ea - eb) ** 2).sum(1).mean()) * 1000),
                elb_vel_corr=corr(np.gradient(ref["elb"], axis=0)[far].ravel(), np.gradient(x["elb"], axis=0)[far].ravel()),
                tip_rmse_mm=float(np.sqrt(((a - b) ** 2).sum(1).mean()) * 1000),
                tip_z_corr=corr(a[:, 2], b[:, 2]), tip_vel_corr=corr(va.ravel(), vb.ravel()),
                **prehit(ref, x))


def prehit(ref, x, w0=0.10, w1=0.05):
    """Executed stick-tip downward speed 100-50 ms before each hit (m/s), and its error to the real-motion run
    on the same hits (the hits are the real take's, so they match one to one)."""
    def speeds(p):
        t, z = np.asarray(p["r_t"]), np.asarray(p["r_z"])
        v = -np.gradient(z, t)
        return np.array([v[(t >= h - w0) & (t < h - w1)].mean() for h in p["hits"]])
    vr, vx = speeds(ref), speeds(x)
    if len(vr) != len(vx) or not len(vr):
        return dict(prehit_speed=float(np.mean(vx)) if len(vx) else np.nan, prehit_ratio=np.nan, prehit_err=np.nan)
    return dict(prehit_speed=float(vx.mean()), prehit_ratio=float(vx.mean() / vr.mean()),
                prehit_err=float(np.abs(vx - vr).mean()))


def angle_check(preds):
    import train_bilstm as tb
    import skeleton as sk
    D = tb.load()
    ang = lambda m: np.degrees(np.arccos(np.clip((np.trace(sk.sixd_to_mat(
        m[:, 3:].reshape(len(m), 15, 6).astype(float))[:, tb.ARM_BONES], axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    real = np.concatenate([ang(D[k]["motion"]) for k in D])
    lo, hi = np.percentile(real, 0.5, 0), np.percentile(real, 99.5, 0)
    gen = np.concatenate([ang(np.load(preds[k])) for k in D])
    out = ((gen < lo) | (gen > hi)).mean(0)
    names = [sk.BODY[i] for i in tb.ARM_BONES]
    return {n: float(v) for n, v in zip(names, out)}, float(((real < lo) | (real > hi)).mean())


def main():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    preds = predictions()
    srcs = os.environ.get("VALIDATE_SRCS", "real,bilstm,bilstm_own,none").split(",")
    jobs = [(k, s, preds[k]) for k in sorted(preds) for s in srcs]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(run, jobs))
    rows, paths = [], {}
    for (row, path) in res:
        paths[(row["take"], row["src"])] = path
        rows.append(row)
    for row in rows:
        row.update(similarity(paths[(row["take"], "real")], paths[(row["take"], row["src"])]))
    df = pd.DataFrame(rows)
    df["hit_rate"] = df.sim_hit / df.sim_notes
    df.to_csv(OUT / "runs.csv", index=False)
    cols = ["prehit_speed", "prehit_ratio", "prehit_err", "plan_speed_over_frac", "exec_speed_over_frac",
            "tip_follow_rms_mm", "sim_notes", "hit_rate", "sim_timing_mae_ms", "sim_on_head_ms", "sim_rebound_mm", "sat_max",
            "peak_speed_over", "track_err_max", "plan_tip_err_hit_mm", "plan_tip_err_all_mm", "plan_height_from_human",
            "tip_rmse_mm", "tip_z_corr", "tip_vel_corr", "elb_rmse_mm", "elb_vel_corr", "robot_jerk",
            "peak_tau_ratio", "sim_press_N", "own_real_notes", "own_missed", "own_extra"]
    cols = [c for c in cols if c in df]
    g = df.groupby("src")[cols]
    txt = ("MEDIAN over 14 takes\n" + g.median().round(3).T.to_string() + "\n\nMEAN\n" + g.mean().round(3).T.to_string())
    piv = df.pivot(index="take", columns="src", values=["tip_rmse_mm", "tip_vel_corr", "elb_rmse_mm", "elb_vel_corr",
                                                         "hit_rate"])
    for m in ("tip_rmse_mm", "tip_vel_corr", "elb_rmse_mm", "elb_vel_corr") if {"bilstm", "none"} <= set(srcs) else ():
        d = piv[(m, "bilstm")] - piv[(m, "none")]
        better = (d < 0).sum() if m.endswith("rmse_mm") else (d > 0).sum()
        txt += f"\n{m}: bilstm - none  median {d.median():+.3f}  bilstm closer to real in {better}/14 takes"
    txt += "\n\nPER TAKE\n" + piv.round(3).to_string()
    out_share, real_share = angle_check(preds) if "bilstm" in srcs else ({}, 0.0)
    txt += ("\n\nJOINT ANGLES (B): share of frames outside the real drummer's 0.5-99.5 % range per arm bone "
            f"(real data itself: {real_share:.3f} by construction)\n" +
            "\n".join(f"  {k:14s} {v:.3f}" for k, v in out_share.items()))
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
