"""Can passive stick rebound extend the stroke rate the arm can play? Rigid J7 mount vs a sprung pivot (MuJoCo).

Same model, controller, pad (identified contact, data/robot/contact_v1_left.json) and actuator limits as
sim/rebound_authority.py: OpenDrummer right arm, only the wrist J7 swings, the other joints hold POSE.
Task = one hand of a sticking pattern at 16th-note interval D (s); target note times per hand:
  singles   R L R L  -> this hand every 2D                       (reference task)
  doubles   R R L L  -> this hand at t, t + D, then t + 4D, ...   (the double-stroke task)
Conditions
  A_singles   rigid mount, every note an active wrist stroke
  A_doubles   rigid mount, every note an active wrist stroke (both notes of each pair)
  B_doubles   pivot (passive hinge on the J7 axis, torsion spring k_piv, damping b_piv), ONE active wrist stroke
              per pair; the wrist reference never moves down again before the next pair, so the second note can
              only come from the stick bouncing on the pivot spring (passive rebound, no second drive)
Active stroke (same family for every condition): min-jerk down from the top (contact - lift) to contact +
overshoot, timed so the reference crosses the contact angle at the note time; then (hold, B only) min-jerk up to
the top. Free parameters per run, searched on a grid for every condition and D (the rigid arm is optimised as
much as the pivot): lift, overshoot, down-duration fraction; B also k_piv and the hold at the bottom.
The stick's weight about the pivot is cancelled (spring preload), as in sim/fulcrum_sim.py.

Per run (contacts = force onsets > 0.5 N; contacts within 8 ms merge into one; a contact counts as an AUDIBLE
hit when the tip arrives with >= V_AUDIBLE = 0.3 m/s; the sound comes from the impact speed, and a stick
pressing on the head makes force onsets with ~0 speed)
  hit_rate, timing_mae_ms   one-to-one match of audible contacts to target notes within +-20 ms
  extra_per_note            audible contacts not matched to a note (chatter, buzz)
  v_hit / v_cv              tip speed just before each matched contact (loudness proxy) and its spread;
  v2_over_v1                (doubles) second-note speed / first-note speed
  tau_rms, tau_p95, sat     wrist J7 torque RMS / 95th percentile (N m) and share of time at the limit
  work_J                    wrist mechanical work integral |tau dq| (J)
  impact_tau_Nm             peak |J7 torque| within 30 ms after each contact (shock seen by the wrist; clipped at
                            the 7 N m limit) ; impact_cmd_Nm the same for the DEMANDED torque before the limit;
                            impact_impulse_mNms the J7 torque impulse over those 30 ms (mN m s)
Robustness (--robust): the nominal best run of each operating point, re-simulated without re-tuning under every
combination of head stiffness x {0.5, 1, 2}, head damping x {0.5, 1, 2}, J7 damping {0.1, 0.9} and (pivot only)
pivot damping {0.0005, 0.002, 0.008} x pivot friction {0, 0.002, 0.008} N m.
Pass (per D): hit_rate >= 0.95, timing_mae <= 10 ms, extra_per_note <= 0.10, every hit v within +-35 % of
V_TARGET. Max sustainable rate = smallest D that passes (reported as notes per second per hand in the pair).

  .venv/bin/python sim/stroke_rate_sweep.py                 # grid search, -> sim/out/stroke_rate/
  .venv/bin/python sim/stroke_rate_sweep.py --quick         # coarse grid, 3 intervals (smoke test)
"""
import argparse
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drum_sim as ds  # noqa: E402
import mujoco  # noqa: E402
import rebound_authority as ra  # noqa: E402

OUT = ds.OUT / "stroke_rate"
J_CONTACT = ra.J_CONTACT
V_AUDIBLE = 0.3                    # m/s: slower arrivals (pressing chatter) are not counted as notes
V_TARGET = 1.5                     # tip speed at contact (m/s), mid-forte for this pad (rebound_authority v_in 1.2-1.8)
N_PAIRS = 6                        # pairs (doubles) / 12 notes (singles) after a lead-in
LEAD = 0.4
TOL = 0.020
D_GRID = [0.200, 0.150, 0.125, 0.100, 0.083, 0.071, 0.0625, 0.055, 0.050]
D_QUICK = [0.150, 0.100, 0.071]


def targets(task, D):
    if task == "singles":
        return LEAD + 2 * D * np.arange(2 * N_PAIRS)
    t1 = LEAD + 4 * D * np.arange(N_PAIRS)
    return np.sort(np.r_[t1, t1 + D])


def s_at(frac):
    """min-jerk phase s where the normalised position reaches frac."""
    s = np.linspace(0, 1, 20001)
    return float(s[np.argmax(10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5 >= frac)])


def wrist_plan(drive_t, lift, over, dfrac, hold, first_gap=0.3):
    """Segments of the wrist reference (stroke coordinates, + = tip down). None if the timing is infeasible."""
    top, bot = J_CONTACT - lift, J_CONTACT + over
    sc = s_at(lift / (lift + over))
    segs, prev_end, prev_t = [], 0.0, None
    for i, t in enumerate(drive_t):
        gap = first_gap if prev_t is None else t - prev_t
        gap_next = drive_t[i + 1] - t if i + 1 < len(drive_t) else gap
        Td = dfrac * min(gap, gap_next)            # the part after the contact must end before the next note
        ts = t - sc * Td
        if prev_t is not None:
            up0 = prev_end + hold
            if ts - up0 < 0.015:
                return None
            segs.append((up0, ts, bot, top))                      # up
        elif ts < 0.05:
            return None
        segs.append((ts, ts + Td, top, bot))                      # down through the contact angle
        prev_end, prev_t = ts + Td, t
    segs.append((prev_end + hold, prev_end + hold + 0.25, bot, top))
    return segs, top


def make_ref(segs, top):
    w, sg = ds.WRIST, ds.WRIST_DOWN

    def ref(t):
        j, dj, ddj = top, 0.0, 0.0
        for a, b, p0, p1 in segs:
            if t < a:
                break
            j, dj, ddj = ds.min_jerk(t, a, b, p0, p1) if t <= b else (p1, 0.0, 0.0)
        qd, dqd, ddqd = ds.POSE.copy(), np.zeros(7), np.zeros(7)
        qd[w], dqd[w], ddqd[w] = ds.POSE[w] + sg * j, sg * dj, sg * ddj
        return qd, dqd, ddqd
    return ref


_MODELS = {}


def model(variant, k_piv, b_piv, d7, head_scale, f_piv=0.002):
    key = (variant, k_piv, b_piv, d7, head_scale, f_piv)
    if key not in _MODELS:
        _MODELS.clear()                 # ~0.6 GB per compiled model (+ its no-contact copy): keep only one
        ds._NC.clear()
        ds.use_model("od", "right")
        ds.STRIKE = [ds.WRIST]
        hk, hb = ra.HEAD.get("head_k", 3e4), ra.HEAD.get("head_b", 8.0)
        ra.HEAD.update(head_k=hk * head_scale[0], head_b=hb * head_scale[1])
        _MODELS[key] = ra.build(variant, k_piv=k_piv or 0.5, b_piv=b_piv, d7=d7, f_piv=f_piv)
        ra.HEAD.update(head_k=hk, head_b=hb)
    return _MODELS[key]


def score(r, tgt):
    t, f, z = r["t"], r["force"], r["tip_z"]
    on = f > 0.5
    on_i = list(np.flatnonzero(np.diff(on.astype(int)) == 1) + 1)
    merged = []
    for i in on_i:
        if merged and t[i] - t[merged[-1]] < 0.008:
            continue
        merged.append(i)
    # approach speed = mean downward tip speed over the 3 ms before the onset; the sound comes from the impact
    # speed, so an onset is an audible hit only if the tip arrives with >= V_AUDIBLE (pressing chatter: ~0)
    vh = np.array([(z[max(i - 7, 0)] - z[max(i - 1, 0)]) / (t[max(i - 1, 0)] - t[max(i - 7, 0)] + 1e-9)
                   for i in merged]) if merged else np.zeros(0)
    aud = [k for k in range(len(merged)) if vh[k] >= V_AUDIBLE]
    used, err, v, imp, imp_cmd, impulse = set(), [], [], [], [], []
    for tg in tgt:
        c = [k for k in aud if abs(t[merged[k]] - tg) <= TOL and k not in used]
        if not c:
            err.append(np.nan); v.append(np.nan)
            continue
        k = min(c, key=lambda k: abs(t[merged[k]] - tg))
        used.add(k)
        err.append(t[merged[k]] - tg); v.append(vh[k])
        w = (t >= t[merged[k]]) & (t < t[merged[k]] + 0.03)
        imp.append(np.abs(r["tau"][w, ds.WRIST]).max())
        imp_cmd.append(np.abs(r["tau_cmd"][w, ds.WRIST]).max())                 # before the 7 N m limit
        impulse.append(np.abs(r["tau"][w, ds.WRIST]).sum() * (t[1] - t[0]))     # wrist torque impulse, 30 ms
    err, v = np.array(err), np.array(v)
    seg = (t >= tgt[0] - 0.2) & (t <= tgt[-1] + 0.2)
    tau, q = r["tau"][seg, ds.WRIST], r["q"][seg, ds.WRIST]
    hit = ~np.isnan(err)
    return dict(hit_rate=float(hit.mean()), timing_mae_ms=float(np.nanmean(np.abs(err)) * 1000) if hit.any() else np.nan,
                extra_per_note=float((len(aud) - len(used)) / len(tgt)),
                v_hit=float(np.nanmean(v)) if hit.any() else np.nan,
                v_cv=float(np.nanstd(v) / np.nanmean(v)) if hit.sum() > 1 else np.nan,
                v_min_over_target=float(np.nanmin(v) / V_TARGET) if hit.any() else np.nan,
                v_max_over_target=float(np.nanmax(v) / V_TARGET) if hit.any() else np.nan,
                v2_over_v1=float(np.nanmean(v[1::2]) / np.nanmean(v[0::2])) if len(v) > 1 and hit.any() else np.nan,
                v1=float(np.nanmean(v[0::2])) if np.isfinite(v[0::2]).any() else np.nan,
                v2=float(np.nanmean(v[1::2])) if len(v) > 1 and np.isfinite(v[1::2]).any() else np.nan,
                tau_rms=float(np.sqrt((tau ** 2).mean())), tau_p95=float(np.percentile(np.abs(tau), 95)),
                sat=float((np.abs(tau) >= ds.TAU_MAX[ds.WRIST] - 1e-6).mean()),
                work_J=float(np.abs(tau[:-1] * np.diff(q)).sum()),
                impact_tau_Nm=float(np.mean(imp)) if imp else np.nan,
                impact_cmd_Nm=float(np.mean(imp_cmd)) if imp_cmd else np.nan,
                impact_impulse_mNms=float(np.mean(impulse) * 1000) if impulse else np.nan)


def run(job):
    cond, D, lift, over, dfrac, k_piv, hold_f, extra = job
    variant = "pivot" if cond.startswith("B") else "rigid"
    task = "singles" if cond.endswith("singles") else "doubles"
    tgt = targets(task, D)
    drive = tgt if variant == "rigid" else tgt[0::2]
    plan = wrist_plan(drive, lift, over, dfrac, hold_f * D)
    base = dict(cond=cond, D=D, lift=lift, over=over, dfrac=dfrac, k_piv=k_piv, hold_f=hold_f, **extra)
    if plan is None:
        return {**base, "feasible": False}
    m = model(variant, k_piv, extra.get("b_piv", 0.002), extra.get("d7", 0.9),
              (extra.get("head_k_scale", 1.0), extra.get("head_b_scale", 1.0)), extra.get("f_piv", 0.002))
    on_step = None
    if variant == "pivot":
        jid = m.joint("pivot").id
        dof, sb = m.jnt_dofadr[jid], m.body("stick_body").id

        def on_step(m_, d_, rec):        # cancel the stick's weight about the pivot (spring preload)
            g = np.array([0, 0, -9.81 * m_.body_mass[sb]])
            d_.qfrc_applied[dof] = -np.dot(np.cross(d_.xipos[sb] - d_.xanchor[jid], g), d_.xaxis[jid])
    r, _ = ds.simulate(m, make_ref(*plan), tgt[-1] + 0.45, lambda t: 1.0,
                       passive=("pivot",) if variant == "pivot" else (), on_step=on_step)
    return {**base, "feasible": True, **score(r, tgt)}


def passes(df):
    return ((df.hit_rate >= 0.95) & (df.timing_mae_ms <= 10) & (df.extra_per_note <= 0.10)
            & (df.v_min_over_target >= 0.65) & (df.v_max_over_target <= 1.35))


def jobs_for(quick):
    Ds = D_QUICK if quick else D_GRID
    lifts = [0.15, 0.3, 0.5] if not quick else [0.2, 0.4]
    overs = [0.05, 0.15, 0.3] if not quick else [0.1, 0.25]
    dfracs = [0.3, 0.5, 0.7] if not quick else [0.4, 0.6]
    kp = [0.3, 1.0, 3.0, 10.0] if not quick else [1.0, 3.0]
    holds = [0.0, 0.5, 1.0] if not quick else [0.0, 1.0]
    J = []
    for D, l, o, f in itertools.product(Ds, lifts, overs, dfracs):
        J += [("A_singles", D, l, o, f, None, 0.0, {}), ("A_doubles", D, l, o, f, None, 0.0, {})]
        J += [("B_doubles", D, l, o, f, k, h, {}) for k, h in itertools.product(kp, holds)]
    return J


ROBUST_POINTS = [(0.083, 0.3), (0.0625, 1.0), (0.055, 3.0)]      # (D, k_piv): B passes timing here (nominal)


def robust_jobs():
    import pandas as pd
    df = pd.read_csv(OUT / "runs.csv")
    df = df[df.feasible == True].copy()  # noqa: E712
    df["cost"] = (df.timing_mae_ms.fillna(50) + 100 * (1 - df.hit_rate) + 50 * df.extra_per_note
                  + 30 * df.v_cv.fillna(1))
    J = []
    for D, kp in ROBUST_POINTS:
        for cond in ("A_singles", "A_doubles", "B_doubles"):
            g = df[(df.cond == cond) & np.isclose(df.D, D)]
            if cond == "B_doubles":
                g = g[np.isclose(g.k_piv, kp)]
            b = g.sort_values("cost").iloc[0]
            pert = itertools.product((0.5, 1.0, 2.0), (0.5, 1.0, 2.0), (0.1, 0.9),
                                     *(((0.0005, 0.002, 0.008), (0.0, 0.002, 0.008)) if cond == "B_doubles"
                                       else (((0.002,), (0.002,)))))
            for hk, hb, d7, bp, fp in pert:
                J.append((cond, D, b.lift, b.over, b.dfrac, kp if cond == "B_doubles" else None, b.hold_f,
                          dict(head_k_scale=hk, head_b_scale=hb, d7=d7, b_piv=bp, f_piv=fp, point_kpiv=kp)))
    return J


def robust_summary(rr):
    import pandas as pd
    rr = rr.copy()
    rr["timing_ok"] = (rr.hit_rate >= 0.95) & (rr.timing_mae_ms <= 10) & (rr.extra_per_note <= 0.10)
    rr["nominal"] = ((rr.head_k_scale == 1) & (rr.head_b_scale == 1) & (rr.d7 == 0.9) & (rr.b_piv == 0.002)
                     & (rr.f_piv == 0.002))
    M = ["timing_ok", "hit_rate", "timing_mae_ms", "extra_per_note", "v2_over_v1", "impact_tau_Nm", "impact_cmd_Nm",
         "impact_impulse_mNms", "sat", "tau_rms"]
    txt = "ROBUSTNESS: nominal-optimal runs re-simulated under combined contact perturbations (no re-tuning)\n"
    for (D, kp), g in rr.groupby(["D", "point_kpiv"]):
        txt += f"\nD = {D * 1000:.0f} ms (B with k_piv {kp:g}); runs: " + ", ".join(
            f"{c} {len(x)}" for c, x in g.groupby("cond")) + "\n"
        txt += "nominal:\n" + g[g.nominal].groupby("cond")[M].mean().round(3).to_string() + "\n"
        txt += "all perturbations, mean [min..max] of share timing_ok and of impact torques:\n"
        for c, x in g.groupby("cond"):
            txt += (f"  {c:10s} timing_ok {x.timing_ok.mean():.2f}  v2/v1 {x.v2_over_v1.median():.2f}  "
                    f"impact_cmd {x.impact_cmd_Nm.mean():.1f} [{x.impact_cmd_Nm.min():.1f}..{x.impact_cmd_Nm.max():.1f}] N m  "
                    f"impulse {x.impact_impulse_mNms.mean():.0f} [{x.impact_impulse_mNms.min():.0f}.."
                    f"{x.impact_impulse_mNms.max():.0f}] mN m s  sat {x.sat.mean():.3f}\n")
        # paired by contact perturbation (head_k, head_b, d7): B (worst over pivot params) vs A_doubles
        key = ["head_k_scale", "head_b_scale", "d7"]
        a = g[g.cond == "A_doubles"].set_index(key)
        b = g[g.cond == "B_doubles"].groupby(key)[["impact_cmd_Nm", "impact_impulse_mNms"]].max()
        j = b.join(a[["impact_cmd_Nm", "impact_impulse_mNms"]], rsuffix="_A")
        txt += (f"  B (worst pivot params) below A_doubles: impact_cmd in {(j.impact_cmd_Nm < j.impact_cmd_Nm_A).sum()}"
                f"/{len(j)} contact settings, impulse in {(j.impact_impulse_mNms < j.impact_impulse_mNms_A).sum()}/{len(j)}\n")
    return txt


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--robust", action="store_true", help="contact-parameter robustness of the nominal best runs")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.robust:
        J = robust_jobs()
        J.sort(key=lambda j: (j[0], j[5] or 0, tuple(sorted(j[7].items()))))
        print(f"{len(J)} robustness runs on {a.workers} workers", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            rr = pd.DataFrame(list(ex.map(run, J, chunksize=6)))
        rr.to_csv(OUT / "robust.csv", index=False)
        txt = robust_summary(rr)
        print(txt)
        (OUT / "robust_summary.txt").write_text(txt)
        return
    J = jobs_for(a.quick)
    print(f"{len(J)} runs on {a.workers} workers", flush=True)
    # jobs sorted by model, in chunks, so a worker rebuilds the model rarely
    J.sort(key=lambda j: (j[0].startswith("B"), j[5] or 0, j[1]))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = []
        for i, r in enumerate(ex.map(run, J, chunksize=25)):
            rows.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(J)}", flush=True)
    df = pd.DataFrame(rows)
    tag = "_quick" if a.quick else ""
    df.to_csv(OUT / f"runs{tag}.csv", index=False)
    df = df[df.feasible].copy()
    df["pass"] = passes(df)
    # best run per (condition, D): passing first, then timing error + penalties
    df["cost"] = (df.timing_mae_ms.fillna(50) + 100 * (1 - df.hit_rate) + 50 * df.extra_per_note
                  + 30 * (df.v_cv.fillna(1)) + 20 * (df.v_hit / V_TARGET - 1).abs().fillna(1) + 1000 * ~df["pass"])
    best = df.sort_values("cost").groupby(["cond", "D"]).head(1).sort_values(["cond", "D"], ascending=[True, False])
    cols = ["cond", "D", "pass", "hit_rate", "timing_mae_ms", "extra_per_note", "v_hit", "v_cv", "v2_over_v1",
            "tau_rms", "tau_p95", "sat", "work_J", "impact_tau_Nm", "lift", "over", "dfrac", "k_piv", "hold_f"]
    best[cols].to_csv(OUT / f"best{tag}.csv", index=False)
    txt = "BEST RUN PER CONDITION AND 16th INTERVAL D\n" + best[cols].round(3).to_string(index=False) + "\n\n"
    txt += "MAX SUSTAINABLE RATE (smallest passing D; doubles: notes/s of this hand inside a pair = 1/D)\n"
    for c, g in best.groupby("cond"):
        ok = g[g["pass"]]
        txt += f"  {c:10s} " + (f"D = {ok.D.min() * 1000:.0f} ms ({60 / (4 * ok.D.min()):.0f} BPM 16ths)" if len(ok)
                               else "no D passes") + f"   passing D: {sorted((ok.D * 1000).round().astype(int))}\n"
    print(txt)
    (OUT / f"summary{tag}.txt").write_text(txt)


if __name__ == "__main__":
    main()
