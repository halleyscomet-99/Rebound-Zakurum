"""Optimisation-objective ablation: WHICH term of the trajectory optimiser keeps the TCP up / the wrist still?

Starting point O1 = the E2 proximal-distal planner (pd, dynamics-aware descent, TCP target off in the descents,
TIP_FREE 0.3, linear V1 mapping). One change per variant; bounds (joint ranges), the joint-speed penalty, the
impact-speed residual and the simulation (contacts, torque limits) are kept everywhere:

  O1  full planner (E2)
  O2  no heuristic tip-apex floor  H >= v tau / 2.5   (K -> inf; the descent shape still has to reach v)
  O3  no posture prior (IK pose of the piece being played)
  O4  wrist J5-J7 regularisation / 10 (posture prior and acceleration penalty)
  O5  explicit stick-elevation TRAJECTORY target (the stick turns by tip lift - grip lift over the lever)
  O6  minimal: tip + impact speed only in the descents, TCP target everywhere, no posture prior, no floor

Per hand, at the optimiser's solution x* (sum of squares 0.5 |r_b|^2 per residual block b):
  cost_b          0.5 |r_b|^2
  wrist_grad_b    share of the block's gradient g_b = J_b^T r_b on J5-J7
  tcp_resist_b    first-order cost change of block b along the Gauss-Newton step that puts the TCP ON the human
                  hand height (delta_t = -e_t Jc_t / |Jc_t|^2, every frame of the played window), normalised by the
                  sum of |changes|: > 0 = the block resists bringing the TCP to the human height
  tcp_above_mm    median TCP height above its target in the free phase; floor_on = share of strokes whose tip apex
                  was raised by the heuristic floor; at_bound = share of (frame, joint) at a joint-range bound
  elev_ptp_deg    median per-stroke range of the stick elevation (the wrist stroke)

  MMIP_DATA=mmip_v3.1 .venv/bin/python analysis/objective_ablation.py run <take> <t0> <O1..O6>
  MMIP_DATA=mmip_v3.1 .venv/bin/python analysis/objective_ablation.py summary
     -> motion/out/kit/rt/<take>_<t0>_rt_pd_V1_<O>.{npz,_hits.csv,_out.csv}, analysis/report/objective_ablation/
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis/report/objective_ablation"
RT = ROOT / "motion/out/kit/rt"
BASE = dict(KIT_TCP_OFF_DESC="1", KIT_TAU_MODE="dyn", KIT_TIP_FREE="0.3", KIT_V_LO="0.4")
VARIANTS = {
    "O1": {},
    "O2": dict(KIT_H_FLOOR_K="1e6"),
    "O3": dict(KIT_WPOST_J="0"),
    "O4": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1"),
    "O5": dict(KIT_ELEV_TRACK="30"),
    "O6": dict(KIT_TIP_FREE="0", KIT_TCP_OFF_DESC="0", KIT_WPOST_J="0", KIT_H_FLOOR_K="1e6"),
    # N series (planner restructuring): N1 = O1, N2 = O4
    "N3": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_TIP_FREE="0"),
    "N4": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_TIP_FREE="0",
               KIT_TCP_DESC_W="0.3"),
    # R3: wrist acceleration relaxed only in the descents (phase-dependent), else the N4 targets
    "R3": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_DESC_J="1,1,1,1,0.1,0.1,0.1", KIT_TIP_FREE="0",
               KIT_TCP_DESC_W="0.3"),
    # the free tip must not sink back onto the face: profile-relative clearance (min(15 mm, half the planned height))
    "N4c": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_TIP_FREE="0",
                KIT_TCP_DESC_W="0.3", KIT_PD_CLEAR="1"),
    "R3c": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_DESC_J="1,1,1,1,0.1,0.1,0.1", KIT_TIP_FREE="0",
                KIT_TCP_DESC_W="0.3", KIT_PD_CLEAR="1"),
    # C1: N4 / R3 + source-drum departure waypoints (60 mm along the struck piece's normal; excerpt bench 2026-11-30)
    "C1": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_TIP_FREE="0",
               KIT_TCP_DESC_W="0.3", KIT_EXIT_H="0.06"),
    # P1: mixed arm + wrist strokes (wrist regularisation between O1 (x1) and O4 (x0.1))
    "P1a": dict(KIT_WPOST_J="1,1,1,1,0.3,0.3,0.3", KIT_WACC_J="1,1,1,1,0.3,0.3,0.3"),
    "P1b": dict(KIT_WPOST_J="1,1,1,1,0.5,0.5,0.5", KIT_WACC_J="1,1,1,1,0.5,0.5,0.5"),
    # D series (follow-through / press depth after the impact; O4 otherwise): 0 / 5 / 10 (= O4) / 25 mm cap
    "D3": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.0"),
    "D1": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.005"),
    "D4": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.025"),
    # D9: D4 + reference release (back at the face 20 ms after the press)
    "D9": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.025",
               KIT_RELEASE="0.02"),
    # D10: D9 + source-drum departure waypoints (ride -> tom2 drag-off was 21 of 26 unintended notes in D9)
    "D10": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.025",
                KIT_RELEASE="0.02", KIT_EXIT_H="0.06"),
    # ride -> tom2 fixes on the frozen D9 (ride_departure_diagnosis: plan collides, tip first, pivot ~0, other hand busy)
    "T1": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.025",
               KIT_RELEASE="0.02", KIT_LAT_FLIP="ride"),
    "T2": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.025",
               KIT_RELEASE="0.02", KIT_AVOID="ride"),
    "T2b": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.025",
                KIT_RELEASE="0.02", KIT_AVOID="ride", KIT_AVOID_MODE="d"),
    "T2c": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_J="1,1,1,1,0.1,0.1,0.1", KIT_AIM="0.025",
                KIT_RELEASE="0.02", KIT_AVOID="ride", KIT_AVOID_MODE="u"),
    "C1R": dict(KIT_WPOST_J="1,1,1,1,0.1,0.1,0.1", KIT_WACC_DESC_J="1,1,1,1,0.1,0.1,0.1", KIT_TIP_FREE="0",
                KIT_TCP_DESC_W="0.3", KIT_EXIT_H="0.06"),
}
BLOCKS = ["tip", "elev", "post", "acc", "vel", "tcp", "v_hit"]


def diagnose(kit, plan, hits, tt):
    import numpy as np
    pr = plan["problem"]
    N = pr.N
    x = plan["q"].ravel()
    r = pr.residuals(x)
    J = pr.residuals(x, True)
    sizes = [N * 3, N, N * 7, (N - 2) * 7, (N - 1) * 7, N, len(pr.hit_idx)]
    e = pr.tcpz - pr.tcp_ref
    Jc = pr.Jc
    ts = hits.t.values
    win = (tt >= ts[0]) & (tt <= ts[-1])
    free = win & (pr.w_tip < pr.w["tip"] * 0.99)
    desc = win & ~free
    step = -e[:, None] * Jc / np.maximum((Jc ** 2).sum(1, keepdims=True), 1e-9)
    out, a = {}, 0
    dc = {"free": {}, "desc": {}}
    for name, n in zip(BLOCKS, sizes):
        rb, Jb = r[a:a + n], J[a:a + n]
        a += n
        g = (Jb.T @ rb).reshape(N, 7)
        out[f"cost_{name}"] = float(0.5 * rb @ rb)
        out[f"wrist_grad_{name}"] = float(np.linalg.norm(g[:, 4:]) / max(np.linalg.norm(g), 1e-12))
        for ph, m in (("free", free), ("desc", desc)):
            dc[ph][name] = float((g[m] * step[m]).sum())
    for ph in dc:
        tot = sum(abs(v) for v in dc[ph].values()) or 1.0
        out.update({f"resist_{ph}_{k}": v / tot for k, v in dc[ph].items()})
    for ph, m in (("free", free), ("desc", desc)):
        out[f"tcp_above_{ph}_mm"] = float(np.median(e[m]) * 1000) if m.any() else np.nan
        out[f"tcp_above_{ph}_p90_mm"] = float(np.percentile(e[m], 90) * 1000) if m.any() else np.nan
    import liveliness as lv
    for nm, z in (("plan", pr.tcpz), ("ref", pr.tcp_ref)):
        S = lv.strokes(tt, z, ts, hits.vel.values, hits.piece.values)
        out[f"lift_p10_{nm}_mm"] = float(np.percentile(S.lift, 10) * 1000)
        out[f"contrast_{nm}"] = float(np.percentile(S.lift, 90) / max(np.percentile(S.lift, 10), 1e-4))
    q, lo, hi = plan["q"], plan["lo"].reshape(N, 7), plan["hi"].reshape(N, 7)
    atb = (np.abs(q - lo) < 2e-3) | (np.abs(q - hi) < 2e-3)
    out["at_bound_arm"], out["at_bound_wrist"] = float(atb[win, :4].mean()), float(atb[win, 4:].mean())
    fl = plan.get("floor_on")
    out["floor_on"] = float(np.mean(fl)) if fl is not None and len(fl) else np.nan
    _, u, _, _ = pr._fk(q)
    el = np.degrees(np.arcsin(np.clip(-(u * pr.Nn).sum(1), -1, 1)))
    rngs = [np.ptp(el[(tt > ts[k - 1]) & (tt <= ts[k])]) for k in range(1, len(ts))
            if ((tt > ts[k - 1]) & (tt <= ts[k])).sum() > 2]
    out["elev_ptp_deg"] = float(np.median(rngs)) if rngs else np.nan
    return out


def run(take, t0, var):
    os.environ.update(BASE)
    os.environ.update(VARIANTS[var])
    os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
    import numpy as np
    sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis"), str(ROOT / "sim")]
    import kit_bimanual as kb
    import kit_retarget as kr
    import sticking as st
    import sticking_robot as sr
    import train_bilstm as tb
    D = tb.load()
    d = D[take]
    kit = kb.Kit(kb.chosen())
    ev = st.events(d["notes"])
    A = sr.plan_robot(ev, sr.load_tmin(str(ROOT / "sim/out/kit/k8_v20_g1/transition_matrix.csv")))[0]
    kr.RETARGET = "pd"
    motion = kr.generate(D, take, "midi_hand_tv", ev, A)
    r = kr.run(d["notes"], kit, lambda e: A, float(t0), 20.0, motion=motion, d=d, iters=60)
    tag = f"{take}_{int(float(t0))}_rt_pd_V1_{var}"
    r["hits"].to_csv(RT / f"{tag}_hits.csv", index=False)
    r["out"].to_csv(RT / f"{tag}_out.csv", index=False)
    P = r["plans"]
    np.savez(RT / f"{tag}.npz", tt=r["tt"], q_right=P["right"]["q"], q_left=P["left"]["q"], h_right=P["right"]["h"],
             h_left=P["left"]["h"], trace=r["trace"])
    hits = r["hits"]
    diag = {}
    for h, s in ((0, "right"), (1, "left")):
        g = hits[hits.hand == h].sort_values("t")
        diag[s] = diagnose(kit, P[s], g.assign(t=kr.compensate(g).t_plan.values), r["tt"])
        diag[s]["info"] = {k: v for k, v in P[s]["info"].items() if not isinstance(v, list)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(take=take, t0=t0, var=var, scores=r["res"]["scores"], diag=diag,
                   coll=r["res"]["other_collisions"]), open(OUT / f"{tag}.json", "w"), indent=1, default=float)
    print(json.dumps(r["res"]["scores"]), flush=True)


def summary():
    import numpy as np
    import pandas as pd
    rows = []
    for f in sorted(OUT.glob(sys.argv[2] if len(sys.argv) > 2 else "*_rt_pd_V1_O?.json")):
        j = json.load(open(f))
        for s, dg in j["diag"].items():
            rows.append(dict(take=j["take"], var=j["var"], side=s, **{k: v for k, v in dg.items() if k != "info"}))
    df = pd.DataFrame(rows)
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    df.to_csv(OUT / f"diag{tag}.csv", index=False)
    g = df.groupby("var")
    res = {}
    for ph in ("free", "desc"):
        res[ph] = g[[f"resist_{ph}_{b}" for b in BLOCKS]].mean()
        res[ph].columns = BLOCKS
    cost = g[[f"cost_{b}" for b in BLOCKS]].mean()
    cost.columns = BLOCKS
    wr = g[[f"wrist_grad_{b}" for b in BLOCKS]].mean()
    wr.columns = BLOCKS
    oth = g[["tcp_above_free_mm", "tcp_above_free_p90_mm", "tcp_above_desc_mm", "tcp_above_desc_p90_mm",
             "lift_p10_ref_mm", "contrast_ref", "lift_p10_plan_mm", "contrast_plan", "floor_on", "at_bound_arm",
             "at_bound_wrist", "elev_ptp_deg"]].mean().T
    txt = ("Optimisation-objective ablation (planner only; mean over 3 segments x 2 hands)\n\n"
           "which term RESISTS putting the TCP on the human hand height (first-order cost change along that step, "
           "normalised; > 0 resists)\n[free phase]\n" + res["free"].round(3).to_string()
           + "\n[descent + impact windows (TCP target off in E2)]\n" + res["desc"].round(3).to_string()
           + "\n\ncost per term at the solution (0.5 |r|^2)\n" + cost.round(2).to_string()
           + "\n\nshare of each term's gradient on the wrist J5-J7\n" + wr.round(2).to_string()
           + "\n\nTCP above its target (median / p90, mm, free phase vs descents); per-stroke TCP lift p10 and "
             "contrast p90/p10 of the TARGET (ref) and of the PLAN; heuristic floor active (share of strokes); joints "
             "at range bounds; stick elevation range per stroke (deg)\n" + oth.round(3).to_string() + "\n")
    print(txt)
    (OUT / f"summary{tag}.txt").write_text(txt)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:5])
    else:
        summary()
