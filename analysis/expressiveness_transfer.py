"""Expressiveness transfer: WHERE in the pipeline does the human's liveliness get lost?

Same per-stroke metrics (analysis/liveliness.py) at every stage, on the bimanual song-test segments
(motion/out/kit/<seg>_robot1_midi_hand_tv.*):

  S1 human        MMIP mocap hand, human hands                                   [hand]
  S2a generated   held-out MIDI Bi-LSTM, human (oracle) hands                     [hand]
  S2b generated   same model, the ROBOT's hand assignment as input                [hand]
  S3 retargeted   drum-local stick-tip height target h(t) = rule profile (+) G_Z x generated  [stick tip]
  S4 optimised    FK of the optimised q_ref (120 Hz)                              [stick tip, TCP]
  S5 executed     MuJoCo, 250 Hz                                                  [stick tip, TCP]

Hand <-> TCP (the grip point) are the physically comparable points; stick-tip stages are compared on the
scale-free metrics (correlations, contrast, phase, shape, CV) only. S1 / S2a strokes use the human's hands, S2b..S5
the robot's (so S2a -> S2b isolates the hand-assignment change).

  MMIP_DATA=mmip_v3.1 .venv/bin/python analysis/expressiveness_transfer.py -> analysis/report/expressiveness_transfer/
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis"), str(ROOT / "sim")]
import liveliness as lv  # noqa: E402
import sticking as st  # noqa: E402
import sticking_robot as sr  # noqa: E402

OUT = ROOT / "analysis/report/expressiveness_transfer"
SEGS = [("19_01_44", 198), ("18_30_52", 60), ("19_45_55", 60)]
COND = "midi_hand_tv"
MATRIX_USED = ROOT / "sim/out/kit/k8_v20_g1/transition_matrix.csv"   # the matrix the song tests were run with
COLS = ["n", "lift_med_mm", "lift_p10_mm", "lift_contrast", "vel_lift_rho", "gap_lift_rho", "apex_phase_med",
        "accent_antic", "shape_corr", "shape_nrmse", "diversity", "jerk_med", "W_lift", "W_phase"]


def fk_heights(kit, tt, Q):
    """Q: {side: [T, 7]} -> {side: (tip z, tcp z)}."""
    m, d = kit.m, mujoco.MjData(kit.m)
    out = {s: (np.zeros(len(tt)), np.zeros(len(tt))) for s in Q}
    for i in range(len(tt)):
        for s, q in Q.items():
            d.qpos[kit.qi[s]] = q[i]
        mujoco.mj_kinematics(m, d)
        for s in Q:
            out[s][0][i] = d.site_xpos[kit.tip[s]][2]
            out[s][1][i] = d.xpos[kit.tcp[s]][2]
    return out


def side_strokes(t, z_by_side, hits):
    out = []
    for h, s in ((0, "right"), (1, "left")):
        g = hits[hits.hand == h].sort_values("t")
        if len(g) >= 3 and s in z_by_side:
            out.append(lv.strokes(t, z_by_side[s], g.t.values, g.vel.values, g.piece.values))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    import kit_bimanual as kb
    import kit_retarget as kr
    import train_bilstm as tb
    OUT.mkdir(parents=True, exist_ok=True)
    D = tb.load()
    kit = kb.Kit(kb.chosen())
    Tmin = sr.load_tmin(MATRIX_USED)
    rows = []
    rt = len(sys.argv) > 1 and sys.argv[1] == "rt"        # the retargeting ablation (motion/out/kit/rt)
    out_dir = OUT / "rt" if rt else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    for take, t0 in SEGS:
        if rt:
            srcs = {m: ROOT / f"motion/out/kit/rt/{take}_{t0}_rt_{m}" for m in ("none", "rule", "expressive", "pd_elevdesc", "pd")}
        else:
            srcs = {"": ROOT / f"motion/out/kit/{take}_{t0}_robot1_{COND}"}
        z = np.load(f"{list(srcs.values())[-1]}.npz")
        hits = pd.read_csv(f"{list(srcs.values())[-1]}_hits.csv")
        hits = hits[hits.hand >= 0]
        lead = float((hits.t - (hits.t_abs - t0)).median())
        dur = float(z["tt"][-1]) - 2 * lead
        d = D[take]
        ev = st.events(d["notes"])
        t1 = t0 + dur
        # S1 / S2a: human hands, absolute time
        tips = st.tips_of(d, d["motion"].astype(float))
        hum_hands = [lb["hands"] for lb in st.label(tips, ev)]
        S = {"S1 human [hand]": lv.hand_strokes(tips, 60, ev, hum_hands, t0, t1)}
        P = st.tips_of(d, np.load(ROOT / f"motion/out/bilstm_midi/{take}_{COND}_pred.npy").astype(float))
        S["S2a generated, human hands [hand]"] = lv.hand_strokes(P, 60, ev, hum_hands, t0, t1)
        # S2b: generated with the robot's hands (the song test's input)
        rob_hands = sr.plan_robot(ev, Tmin, lam_style=1.0)[0]
        G = st.tips_of(d, kr.generate(D, take, COND, ev, rob_hands).astype(float))
        S["S2b generated, robot hands [hand]"] = lv.hand_strokes(G, 60, ev, rob_hands, t0, t1)
        # S2c: the same generated hand, but on EXACTLY the robot's strokes (all its hits, incl. 2-note events): the
        # TCP target the retargeting sees -- S2b uses single-note events only, a different stroke set
        t60 = np.arange(len(G)) / 60
        S["S2c generated, on the robot's strokes [hand]"] = pd.concat(
            [lv.strokes(t60, G[:, h, 2], g.t_abs.values, g.vel.values, g.piece.values)
             for h in (0, 1) for g in [hits[hits.hand == h].sort_values("t")] if len(g) >= 3], ignore_index=True)
        # S3..S5: robot time base (hits.t)
        for mode, src in srcs.items():
            sfx = f" ({mode})" if mode else ""
            z = np.load(f"{src}.npz")
            hits = pd.read_csv(f"{src}_hits.csv")
            hits = hits[hits.hand >= 0]
            tt = z["tt"]
            if len(z["h_right"]):
                S["S3 retargeted target [tip]" + sfx] = side_strokes(tt, {"right": z["h_right"], "left": z["h_left"]}, hits)
            plan = fk_heights(kit, tt, {"right": z["q_right"], "left": z["q_left"]})
            S["S4 optimised q_ref [tip]" + sfx] = side_strokes(tt, {s: v[0] for s, v in plan.items()}, hits)
            S["S4 optimised q_ref [TCP]" + sfx] = side_strokes(tt, {s: v[1] for s, v in plan.items()}, hits)
            tr = z["trace"]
            S["S5 executed [tip]" + sfx] = side_strokes(tr[:, 0], {"right": tr[:, 3], "left": tr[:, 6]}, hits)
            ex = fk_heights(kit, tr[:, 0], {"right": tr[:, 7:14], "left": tr[:, 14:21]})
            S["S5 executed [TCP]" + sfx] = side_strokes(tr[:, 0], {s: v[1] for s, v in ex.items()}, hits)
        ref = S["S1 human [hand]"]
        for name, sk in S.items():
            rows.append(dict(seg=f"{take}@{t0}", stage=name, **lv.metrics(sk, ref)))
        print(take, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stages.csv", index=False)
    order = list(dict.fromkeys(df.stage))
    txt = ("Expressiveness transfer: same per-stroke metrics at every pipeline stage (3 song-test segments, "
           f"motion = {COND})\n[hand] / [TCP] are comparable in mm; [tip] only on scale-free columns\n\n"
           "MEAN over segments\n" + df.groupby("stage")[COLS].mean().loc[order].round(3).to_string()
           + "\n\nper segment\n" + df.set_index(["seg", "stage"])[COLS].round(3).to_string() + "\n")
    print(txt)
    (out_dir / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
