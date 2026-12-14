"""A more upright stick at the same strike point (user 2026-12-11: "the stick could hit standing up - why sideways?").

From a user-aligned contact pose, the stick direction is turned toward straight down in its own vertical plane, in
steps, while the stick tip stays where it is (5-constraint least squares in the twin, like robot/null_move.py; the
twin's absolute pose is off by cm but the change is relative). Real joint limits from the twin model, the right J7
hard stop kept 12 deg clear.

  python robot/tilt_pose.py --side right --piece tom2 --pitch 45     # print the pose path (twin only)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pitch_of(u):
    """stick pitch below horizontal (deg): u is the unit vector from the hand to the tip."""
    return float(np.degrees(np.arcsin(-u[2])))


def tilt(g, s, q0, target_pitch, step=2.0, heading=None, n_steps=24):
    """-> (W real-q path, pitches, max tip drift mm). The tip stays, the stick pitch goes to target_pitch.
    heading=None: the stick turns down in its own vertical plane (2026-12-11; on tom2 this lifts the hand above the
    drum, "ice-pick" grip). heading="forward" (user 2026-12-12, option D): the stick's horizontal direction also turns,
    in n_steps, to the shoulder->tip direction, so it points forward from the hand like a drummer's grip."""
    m, d = g.m, g.d

    def fk(q):
        g.set({s: q})
        mujoco.mj_kinematics(m, d)
        return d.site_xpos[g.kit.tip[s]].copy(), g.kit.stick_u(d, s).copy()
    t0, u0 = fk(q0)
    p0 = pitch_of(u0)
    lo, hi = g.kit.rng[s][:, 0] + 0.03, g.kit.rng[s][:, 1] - 0.03
    lo, hi = lo - g.off[s] * np.eye(7)[6], hi - g.off[s] * np.eye(7)[6]   # model J7 range -> real J7
    if s == "right":
        lo[6] = max(lo[6], np.radians(-27.5 + 12))     # the real J7 hard stop
    h = np.array([u0[0], u0[1], 0.0])
    h /= np.linalg.norm(h)
    if heading is not None:             # "forward" = 1.0, or a float: that share of the turn to the forward heading
        frac = 1.0 if heading == "forward" else float(heading)
        sh = d.xpos[m.body(f"openarm_{s}_link1").id]
        h_t = np.array([t0[0] - sh[0], t0[1] - sh[1], 0.0])
        h_t /= np.linalg.norm(h_t)
        h_t = (1 - frac) * h + frac * h_t
        ks = np.linspace(0, 1, n_steps + 1)[1:]
        targets = [(p0 + (target_pitch - p0) * k, (1 - k) * h + k * h_t) for k in ks]
    else:
        targets = [(pt, h) for pt in list(np.arange(p0 + step, target_pitch, step)) + [target_pitch]]
    W, P, q, drift = [q0.copy()], [p0], q0.copy(), 0.0
    for pt, hh in targets:
        a = np.radians(pt)
        hh = hh / np.linalg.norm(hh)
        u_t = np.cos(a) * hh + np.array([0, 0, -np.sin(a)])

        def f(x):
            tp, u = fk(x)
            return np.r_[300 * (tp - t0), 60 * (u - u_t), 0.3 * (x - q)]
        q = least_squares(f, np.clip(q, lo, hi), bounds=(lo, hi)).x
        tp, u = fk(q)
        drift = max(drift, np.linalg.norm(tp - t0) * 1000)
        W.append(q.copy())
        P.append(pitch_of(u))
    return W, P, drift



def like(g, s, q_now, q_ref, tip_fn, skirt_min=0.05, w_u=5.0, steps=10, u_ref=None, clear_fn=None, clear_min=0.02):
    """A pose shaped like q_ref (user 2026-12-12: "the 12-10 double pose, the way a human drums") whose tip lands where
    q_now's tip is. Continuation from q_ref: the tip target walks from q_ref's tip to q_now's, the stick direction is
    held near q_ref's (w_u), the joints are pulled softly to q_ref, the skirt is kept >= skirt_min.
    tip_fn(q) -> the calibrated real tip (stroke_lab.tip7). -> (q, tip error m, stick direction change deg)."""
    m, d = g.m, g.d

    def u_of(q):
        g.set({s: q})
        mujoco.mj_kinematics(m, d)
        return g.kit.stick_u(d, s).copy()
    t_now, t_ref = tip_fn(q_now), tip_fn(q_ref)
    u_ref = u_of(q_ref) if u_ref is None else np.asarray(u_ref, float)   # given: e.g. the other hand's, mirrored
    lo, hi = g.kit.rng[s][:, 0] + 0.03, g.kit.rng[s][:, 1] - 0.03
    lo, hi = lo - g.off[s] * np.eye(7)[6], hi - g.off[s] * np.eye(7)[6]
    if s == "right":
        lo[6] = max(lo[6], np.radians(-27.5 + 12))
    q = np.clip(q_ref.copy(), lo, hi)
    for k in np.linspace(0, 1, steps + 1)[1:]:
        tgt = (1 - k) * t_ref + k * t_now

        def f(x):
            r = [300 * (tip_fn(x) - tgt), w_u * (u_of(x) - u_ref), 0.5 * (x - q_ref),
                 [200 * max(0.0, skirt_min - g.skirt_clear({s: x})[s][0])]]
            if clear_fn is not None:     # the stick shaft (rising along its stroke line) clear of the kit
                r.append([400 * max(0.0, clear_min - clear_fn(x))])
            return np.concatenate([np.ravel(v) for v in r])
        q = least_squares(f, np.clip(q, lo, hi), bounds=(lo, hi), diff_step=1e-3).x
    ang = float(np.degrees(np.arccos(np.clip(u_of(q) @ u_ref, -1, 1))))
    return q, float(np.linalg.norm(tip_fn(q) - t_now)), ang


def shaft_clear_fn(s, piece, side_other_q, lifts=(0.0, 0.04, 0.08, 0.12), tip_fn=None):
    """-> clear(q): smallest distance from the stick to the kit (twin_guard's aligned layout) with the tip lifted
    straight up by each of `lifts` (m) from q's tip, the target head's face excluded at lift 0 (the tip touches it).
    The lift is approximated by J7 only (the wrist), which is how the stroke line starts."""
    import twin_guard as tg
    G = tg.Guard()
    m, d = G.m, G.d
    o = "left" if s == "right" else "right"
    st = m.geom(f"stick_{s}").id
    kit = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(("ded70", "head"))]
    target_head = G.kit.geom[piece]
    import real_song as rs
    _, up = rs.load()

    def clear(q):
        best = 1.0
        for k, dl in enumerate(lifts):
            x = q.copy()
            x[6] += up[s] * dl / 0.30           # ~0.30 m tip lever about J7
            G.set({s: x, o: side_other_q})
            mujoco.mj_forward(m, d)
            ft = np.zeros(6)
            for i in kit:
                if k == 0 and i == target_head:
                    continue
                best = min(best, mujoco.mj_geomDistance(m, d, st, i, 0.1, ft))
        return best
    return clear


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", default="right")
    ap.add_argument("--piece", default="tom2")
    ap.add_argument("--pitch", type=float, default=45.0)
    a = ap.parse_args()
    import real_song as rs
    import twin_guard as tg
    C, up = rs.load()
    g = tg.Guard()
    qc = rs.contact(C, up, a.side, a.piece)
    W, P, dr = tilt(g, a.side, qc, a.pitch)
    print(f"{a.side} {a.piece}: stick pitch {P[0]:.0f} -> {P[-1]:.0f} deg below horizontal, tip drift {dr:.1f} mm")
    for q, p in zip(W[::3] + [W[-1]], P[::3] + [P[-1]]):
        print(f"  pitch {p:5.1f}  q {np.degrees(q).round(0).astype(int).tolist()}  skirt "
              f"{g.skirt_clear({a.side: q})[a.side][0] * 1000:.0f} mm")


if __name__ == "__main__":
    main()
