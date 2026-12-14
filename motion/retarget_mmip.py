"""Branch 3B: human drummer motion -> OpenArm (OpenDrummer, left arm, stick on J7) joint trajectory.

Input: one MMIP take (data/processed/mmip_v2, from motion/mmip_dataset.py) = the human arm motion + MIDI.
Later the same input comes from the motion generator (V2); this script does not care where it came from.

1. Hit events: snare notes (38/40/37) played by the LEFT hand (the hand moving down faster just before the
   note; MIDI has no hand labels).
2. Task targets in the robot frame (x forward, y left, z up):
     stick tip   P*(t) = pad_point + G M (h(t) - h_snare - e(t))
       h = human left hand tip, M = human drummer frame -> robot frame, G = diag(g_xy, g_xy, g_z) (the robot
       stick tip moves more than a human hand: g_z > 1 is a design choice, MMIP has no stick to copy),
       e(t) = per-hit landing error interpolated between left snare hits, so every left snare hit lands exactly
       on the robot pad point (the "virtual drum" constraint) while the motion in between stays human.
       Off-hit frames are kept >= `clear` above the head. MMIP has the hand, not the stick, and a hand moves far
       less than a stick tip, so each stroke also gets a MINIMUM preparatory tip height from its MIDI velocity
       (louder -> higher; Dahl 2004, preparatory height grows with dynamic level), capped by the time to the
       previous left hit; the target height is the higher of the human-derived one and this envelope.
       Timing: the tip is on the head SURFACE at the note time and `aim_mm` below it one frame later.
     elbow       E*(t) = elbow_rest + g_e M (human elbow(t) - human elbow at snare)   (soft, "natural")
3. Trajectory optimisation over all frames at 120 Hz (scipy least squares, sparse Jacobian from MuJoCo):
     min  w_tip |tip(q_t) - P*_t|^2  (x w_hit at hit frames)  + w_elb |elbow(q_t) - E*_t|^2
        + w_post |q_t - q_contact|^2 + w_acc |ddq_t|^2 + w_vel max(0, |dq_t| - v_max)^2
     s.t. joint ranges (bounds).
4. Execute: cubic spline -> (q, dq, ddq) -> ds.simulate (1 kHz MIT control, torque limits, fixed k) ->
   per-note scores (ui/pipeline_core.score). Reports joint speed / torque use against the limits.

  python motion/retarget_mmip.py --take 18_11_57 --t0 30 --dur 15
Out: motion/out/retarget_<take>_<t0>.{npz,png,csv} and an .mjb/.npz pair for ui/mj_replay.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "ui"))
sys.path.insert(0, str(ROOT / "motion"))
import drum_sim as ds  # noqa: E402
import pipeline_core as pc  # noqa: E402
from human_motion import BODY, HumanMotion  # noqa: E402

DATA = ROOT / "data/processed" / __import__("os").environ.get("MMIP_DATA", "mmip_v2")
OUT = ROOT / "motion/out"
HZ = 120
SNARE = (38, 40, 37)
# joint speed limits (rad/s) for the penalty. J7 = DM4310 no-load 20.9 rad/s; others are conservative
# PLACEHOLDERS until checked against the motor datasheets (J1-J2 DM8009, J3-J4 DM4340, J5-J6 DM4310).
VMAX = np.array([4.0, 4.0, 5.0, 5.0, 12.0, 12.0, 16.0])
# posture weights per joint: keep the shoulder calm, let the elbow / wrist / J7 do the strokes
W_POST = np.array([3.0, 3.0, 1.0, 0.5, 0.5, 0.5, 0.1])


def stroke_envelope(tt, ht, hv, h_lo, h_hi, v_tip=1.2, a=0.6):
    """Minimum tip height before each hit: a bump from the previous left hit (or 0.5 s before) up to
    H(v) = h_lo + (h_hi - h_lo) v/127 at fraction a of the gap, then down to 0 at the hit. H is capped so the
    descent fits in the time available at tip speed v_tip (m/s)."""
    env = np.zeros_like(tt)
    for k, (t1, v) in enumerate(zip(ht, hv)):
        t0 = ht[k - 1] if k else t1 - 0.5
        t0 = max(t0, t1 - 0.6)
        gap = t1 - t0
        H = min(h_lo + (h_hi - h_lo) * v / 127, v_tip * (1 - a) * gap)
        sel = (tt > t0) & (tt <= t1)
        s_ = (tt[sel] - t0) / gap
        b = np.where(s_ < a, (1 - np.cos(np.pi * s_ / a)) / 2, (1 + np.cos(np.pi * (s_ - a) / (1 - a))) / 2)
        env[sel] = np.maximum(env[sel], H * b)
    return env


def left_snare_hits(tip, notes):
    """tip: hand tips [T, 2, 3] (right, left) at 60 Hz."""
    vz = np.gradient(tip[:, :, 2], axis=0) * 60
    out = []
    for t, p, v in notes:
        i = int(round(t * 60))
        if int(p) in SNARE and 4 <= i < len(tip) - 2:
            down = -vz[i - 4:i].mean(0)                 # (right, left)
            if down[1] > down[0]:
                out.append((t, v))
    return np.array(out)


def human_frame(P):
    """Drummer frame from the mean shoulder line: rows = forward, left, up (world z up)."""
    left = (P[:, BODY.index("LeftArm")] - P[:, BODY.index("RightArm")]).mean(0)
    left[2] = 0
    left /= np.linalg.norm(left)
    up = np.array([0, 0, 1.0])
    return np.stack([np.cross(left, up), left, up])


def resample(x, t_src, t_new):
    return CubicSpline(t_src, x, axis=0)(t_new)


class Problem:
    def __init__(self, m, P_tip, P_elb, hit_idx, q_nom, w):
        self.m, self.d = m, mujoco.MjData(m)
        self.qi, self.vi = ds.arm_idx(m)
        self.site = m.site("tip").id
        self.elb = m.body(ds.ARM[3].replace("joint4", "link4")).id
        self.P_tip, self.P_elb, self.q_nom, self.w = P_tip, P_elb, q_nom, w
        self.N = len(P_tip)
        self.w_tip = np.full(self.N, w["tip"])
        self.w_tip[hit_idx] *= w["hit"]
        self.dt = 1 / HZ

    def _fk(self, q):
        N, d, m = self.N, self.d, self.m
        tip, elb = np.empty((N, 3)), np.empty((N, 3))
        Jt, Je = np.empty((N, 3, 7)), np.empty((N, 3, 7))
        jp = np.zeros((3, m.nv))
        for t in range(N):
            d.qpos[self.qi] = q[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            tip[t], elb[t] = d.site_xpos[self.site], d.xpos[self.elb]
            mujoco.mj_jacSite(m, d, jp, None, self.site)
            Jt[t] = jp[:, self.vi]
            mujoco.mj_jacBody(m, d, jp, None, self.elb)
            Je[t] = jp[:, self.vi]
        return tip, elb, Jt, Je

    def residuals(self, x, jac=False):
        N, w, dt = self.N, self.w, self.dt
        q = x.reshape(N, 7)
        tip, elb, Jt, Je = self._fk(q)
        r_tip = (self.w_tip[:, None] * (tip - self.P_tip)).ravel()
        r_elb = (w["elb"] * (elb - self.P_elb)).ravel()
        r_post = (w["post"] * W_POST * (q - self.q_nom)).ravel()
        acc = (q[2:] - 2 * q[1:-1] + q[:-2]) / dt ** 2
        r_acc = (w["acc"] * acc).ravel()
        vel = (q[1:] - q[:-1]) / dt
        over = np.maximum(np.abs(vel) - VMAX, 0)
        r_vel = (w["vel"] * over).ravel()
        r = np.concatenate([r_tip, r_elb, r_post, r_acc, r_vel])
        if not jac:
            return r
        blocks = []
        idx = np.arange(N * 7).reshape(N, 7)
        rows3 = np.arange(N * 3).reshape(N, 3)
        # tip / elbow: residual row (t, a) depends on q_t
        R = np.repeat(rows3[:, :, None], 7, 2)
        C = np.repeat(idx[:, None, :], 3, 1)
        blocks.append(sparse.coo_matrix(((self.w_tip[:, None, None] * Jt).ravel(), (R.ravel(), C.ravel())),
                                        shape=(N * 3, N * 7)))
        blocks.append(sparse.coo_matrix(((w["elb"] * Je).ravel(), (R.ravel(), C.ravel())), shape=(N * 3, N * 7)))
        blocks.append(sparse.diags(np.tile(w["post"] * W_POST, N)).tocoo())
        ra = np.arange((N - 2) * 7)
        ca = idx[1:-1].ravel()
        s = w["acc"] / dt ** 2
        blocks.append(sparse.coo_matrix((np.r_[np.full(len(ra), s), np.full(len(ra), -2 * s), np.full(len(ra), s)],
                                         (np.r_[ra, ra, ra], np.r_[ca - 7, ca, ca + 7])), shape=((N - 2) * 7, N * 7)))
        rv = np.arange((N - 1) * 7)
        g = (w["vel"] / dt) * np.sign(vel).ravel() * (over.ravel() > 0)
        cv = idx[:-1].ravel()
        blocks.append(sparse.coo_matrix((np.r_[g, -g], (np.r_[rv, rv], np.r_[cv + 7, cv])), shape=((N - 1) * 7, N * 7)))
        return sparse.vstack(blocks).tocsr()


def plan(hm, args, hits_all=None):
    """hm: HumanMotion (MMIP replay or generator output). hits_all [N, 2] (time, velocity): the left snare hits to
    play; default = labelled from hm's own hands (pass the real take's hits to compare inputs on the same notes)."""
    P, _, tips = hm.fk()
    if hits_all is None:
        hits_all = left_snare_hits(tips, hm.notes)
    M = human_frame(P)
    h_tip = tips[:, 1]
    h_elb = P[:, BODY.index("LeftForeArm")]
    ht_all = hits_all[:, 0]
    sel = ht_all <= len(P) / 60 - 0.1
    hits_all, ht_all = hits_all[sel], ht_all[sel]
    i_h = np.round(ht_all * 60).astype(int)
    h_snare, e_snare = np.median(h_tip[i_h], 0), np.median(h_elb[i_h], 0)
    t60 = np.arange(len(P)) / 60
    err = h_tip[i_h] - h_snare                       # landing error of each human left snare hit
    e_t = np.stack([np.interp(t60, ht_all, err[:, k]) for k in range(3)], 1)

    # robot: the pad sits where the tip is at the contact pose
    ds.use_model("od", "left")
    p = {**pc.DEFAULTS, "aim_mm": args.aim_mm}
    mir = pc.MIRROR["left"]
    q_c = ds.POSE.copy()
    q_c[ds.WRIST] = ds.POSE[ds.WRIST] + ds.WRIST_DOWN * pc.J_CONTACT
    q_c = q_c * mir
    m = pc.build_model(p, q_c)
    d = mujoco.MjData(m)
    ds.set_arm(m, d, q_c)
    mujoco.mj_forward(m, d)
    pad_pt = d.site("tip").xpos.copy()
    elb_rest = d.body("openarm_left_link4").xpos.copy()
    head = m.geom("head").id
    head_top = d.geom_xpos[head][2] + m.geom_size[head][1]

    # segment, at HZ
    t0, t1 = args.t0, args.t0 + args.dur
    tt = np.arange(t0 - 0.5, t1 + 0.5, 1 / HZ)
    tip_h = resample(h_tip - h_snare - e_t, t60, tt)
    elb_h = resample(h_elb - e_snare, t60, tt)
    fade = np.clip(np.minimum(tt - (t0 - 0.5), (t1 + 0.5) - tt) / 0.5, 0, 1)[:, None]   # 0 at the padded ends
    # --alpha (ablation): scale the human motion about the per-hit contact anchor h_snare + e(t), which is
    # continuous (interpolated between hits), so the scaled path has no jumps; hits still land on the pad
    tip_h, elb_h = tip_h * fade * args.alpha, elb_h * fade * args.alpha
    G = np.diag([args.g_xy, args.g_xy, args.g_z])
    P_tip = pad_pt + tip_h @ (G @ M).T
    P_elb = elb_rest + elb_h @ (args.g_e * M).T
    in_seg = (ht_all >= t0) & (ht_all < t1)
    hits = pd.DataFrame(dict(t=ht_all[in_seg] - (t0 - 0.5), velocity=hits_all[in_seg, 1].astype(int)))
    hit_idx = np.round(hits.t.values * HZ).astype(int)
    near = np.zeros(len(tt), bool)
    for i in hit_idx:
        near[max(i - 1, 0):i + 3] = True
    surf = pad_pt[2] + args.aim_mm / 1000            # tip-site height when the stick touches the head surface
    env = stroke_envelope(tt - (t0 - 0.5), hits.t.values, hits.velocity.values, args.h_lo, args.h_hi)
    human_z = P_tip[:, 2].copy()
    P_tip[:, 2] = np.maximum(P_tip[:, 2], surf + env)
    seg = (tt >= t0) & (tt < t1)
    human_share = float((human_z[seg] >= surf + env[seg]).mean())      # frames where the human sets the height
    P_tip[~near, 2] = np.maximum(P_tip[~near, 2], surf + args.clear)
    P_tip[hit_idx] = pad_pt
    P_tip[hit_idx, 2] = surf                         # on the head surface at the note time ...
    nx = np.minimum(hit_idx + 1, len(tt) - 1)
    P_tip[nx] = pad_pt                               # ... and aim_mm below it one frame later (the press)

    w = dict(tip=100.0, hit=args.w_hit, elb=100.0 * args.w_elb, post=args.w_post, acc=args.w_acc, vel=args.w_vel)
    pr = Problem(m, P_tip, P_elb, hit_idx, q_c, w)
    rng = m.jnt_range[[m.joint(n).id for n in ds.ARM]]
    lo, hi = np.tile(rng[:, 0] + 0.02, len(tt)), np.tile(rng[:, 1] - 0.02, len(tt))
    x0 = np.clip(np.tile(q_c, len(tt)), lo, hi)
    tic = time.time()
    sol = least_squares(lambda x: pr.residuals(x), x0, jac=lambda x: pr.residuals(x, True), bounds=(lo, hi),
                        method="trf", tr_solver="lsmr", max_nfev=args.iters, x_scale=1.0, verbose=0)
    q = sol.x.reshape(len(tt), 7)
    tip, elb, _, _ = pr._fk(q)
    info = dict(opt_s=round(time.time() - tic, 1), nfev=sol.nfev, cost=float(sol.cost), status=int(sol.status),
                tip_err_hit_mm=float(np.linalg.norm(tip[hit_idx] - P_tip[hit_idx], axis=1).mean() * 1000),
                tip_err_all_mm=float(np.linalg.norm(tip - P_tip, axis=1).mean() * 1000),
                elbow_err_mm=float(np.linalg.norm(elb - P_elb, axis=1).mean() * 1000),
                n_hits=int(len(hits)), n_left_snare_take=int(len(ht_all)),
                height_from_human=round(human_share, 2))
    return dict(m=m, p=p, q=q, tt=tt - (t0 - 0.5), hits=hits, P_tip=P_tip, tip=tip, P_elb=P_elb, elb=elb,
                head_top=head_top, q_c=q_c, info=info, tip_h=tip_h)


def execute(pl, k):
    q, tt = pl["q"], pl["tt"]
    sp = CubicSpline(tt, q, axis=0)
    dsp, ddsp = sp.derivative(1), sp.derivative(2)

    def ref(t):
        t = min(max(t, tt[0]), tt[-1])
        return sp(t), dsp(t), ddsp(t)
    frames, nxt = [], [0.0]

    def on_step(m_, d_, rec_):
        if d_.time >= nxt[0]:
            frames.append((d_.time, d_.qpos.copy()))
            nxt[0] += 1 / 60
    r, _ = ds.simulate(pl["m"], ref, float(tt[-1]), lambda t: k, on_step=on_step)
    notes = pc.score(r, pl["hits"])
    dq = np.array([dsp(t) for t in tt])
    use = dict(peak_speed=np.abs(dq).max(0).round(2).tolist(), speed_limit=VMAX.tolist(),
               peak_tau=np.abs(r["tau"]).max(0).round(2).tolist(), tau_limit=ds.TAU_MAX.tolist(),
               sat_frac=(np.abs(r["tau"]) >= ds.TAU_MAX - 1e-6).mean(0).round(3).tolist(),
               track_err_rad=np.abs(r["q"] - r["q_des"]).max(0).round(3).tolist(),
               plan_speed_over_frac=float((np.abs(dq) > VMAX).any(1).mean()),
               exec_speed_over_frac=float((np.abs(np.gradient(np.asarray(r["q"]), np.asarray(r["t"]), axis=0))
                                           > VMAX).any(1).mean()),
               tip_follow_rms_mm=float(np.sqrt(np.mean((np.asarray(r["tip_z"]) - np.asarray(r["tip_z_des"])) ** 2))
                                       * 1000))
    return r, notes, frames, use


def figure(pl, r, notes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    tt = pl["tt"]
    ax = axs[0]
    ax.plot(tt, (pl["P_tip"][:, 2] - pl["head_top"]) * 1000, color="#999", lw=1, label="target (human hand, scaled)")
    ax.plot(tt, (pl["tip"][:, 2] - pl["head_top"]) * 1000, color="#2a78d6", lw=1.3, label="planned robot tip")
    ax.plot(r["t"][::5], r["tip_z"][::5] * 1000, color="#eb6834", lw=1, label="simulated tip (MuJoCo)")
    for _, h in pl["hits"].iterrows():
        ax.axvline(h.t, color="#ccc", lw=0.6, zorder=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("tip height above head (mm)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax = axs[1]
    names = ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]
    for j in range(7):
        ax.plot(tt, pl["q"][:, j], lw=1, label=names[j])
    ax.set_ylabel("planned q (rad)")
    ax.legend(frameon=False, fontsize=8, ncol=7, loc="upper right")
    ax = axs[2]
    ax.plot(r["t"][::5], r["force"][::5], color="#555", lw=0.8)
    h = notes[notes.hit]
    ax.scatter(h.t + h.err_ms / 1000, np.full(len(h), -5), marker="^", color="#2a78d6", s=14, label="hit")
    mi = notes[~notes.hit]
    ax.scatter(mi.t, np.full(len(mi), -5), marker="x", color="#d62a2a", s=18, label="miss")
    ax.set_ylabel("contact force (N)")
    ax.set_xlabel("time in segment (s)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for a in axs:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.suptitle("MMIP human left hand -> OpenArm left arm (trajectory optimisation, then MuJoCo)", x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", default="18_11_57")
    ap.add_argument("--t0", type=float, default=None, help="segment start (s); default: densest left-snare window")
    ap.add_argument("--dur", type=float, default=15.0)
    ap.add_argument("--g-xy", type=float, default=0.5)
    ap.add_argument("--g-z", type=float, default=1.5)
    ap.add_argument("--g-e", type=float, default=0.5)
    ap.add_argument("--clear", type=float, default=0.015)
    ap.add_argument("--h-lo", type=float, default=0.04, help="min stroke height at velocity 0 (m)")
    ap.add_argument("--h-hi", type=float, default=0.20, help="min stroke height at velocity 127 (m)")
    ap.add_argument("--aim-mm", type=float, default=10.0)
    ap.add_argument("--w-hit", type=float, default=10.0)
    ap.add_argument("--w-elb", type=float, default=0.2)
    ap.add_argument("--w-post", type=float, default=0.3)
    ap.add_argument("--w-acc", type=float, default=2e-3)
    ap.add_argument("--w-vel", type=float, default=3.0)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--k", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=1.0, help="ablation: human motion amplitude about the contact anchor")
    ap.add_argument("--motion", default=None, help="generated motion [T, 93] .npy for --take (V2); default: MMIP replay")
    return ap


def main():
    a = build_parser().parse_args()
    hm = HumanMotion.from_mmip(a.take)
    if a.motion:                       # generator output, played on the take's skeleton with the take's MIDI
        hm = HumanMotion.from_array(np.load(a.motion), hm.notes, like=a.take, source=f"generated:{a.motion}")
    if a.t0 is None:
        ht = left_snare_hits(hm.fk()[2], hm.notes)[:, 0]
        starts = np.arange(5, ht.max() - a.dur, 1.0)
        a.t0 = float(starts[np.argmax([((ht >= s) & (ht < s + a.dur)).sum() for s in starts])])
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"retarget_{a.take}_{int(a.t0)}" + ("_gen" if a.motion else "")
    pl = plan(hm, a)
    print("plan:", pl["info"])
    tic = time.time()
    r, notes, frames, use = execute(pl, a.k)
    s = pc.summary(notes)
    print(f"sim ({time.time() - tic:.0f}s):", s)
    print("limits:", use)
    notes.to_csv(OUT / f"{tag}_notes.csv", index=False)
    figure(pl, r, notes, OUT / f"{tag}.png")
    mujoco.mj_saveModel(pl["m"], str(OUT / f"{tag}.mjb"), None)
    np.savez(OUT / f"{tag}_replay.npz", t=np.array([f[0] for f in frames]), qpos=np.array([f[1] for f in frames]))
    np.savez(OUT / f"{tag}.npz", t=pl["tt"], q=pl["q"], tip=pl["tip"], P_tip=pl["P_tip"], hits_t=pl["hits"].t.values)
    json.dump(dict(args=vars(a), plan=pl["info"], sim=s, limits=use), open(OUT / f"{tag}_summary.json", "w"),
              indent=1, default=float)
    print(OUT / f"{tag}.png")


if __name__ == "__main__":
    main()
