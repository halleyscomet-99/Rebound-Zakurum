"""Move a joint away from its hard stop while the stick stays put (2026-12-11, user: "near a hard stop, IK the
other joints so the gripper reaches the same place, and avoid collisions").

The stick tip position and the stick direction (5 constraints) are held while one joint is stepped to a target;
the other six follow by IK from the previous step (continuation, so the arm moves smoothly). Twin kinematics only:
the absolute twin pose is off by a few cm (unverified), but the constraint is relative (same tip / direction as the
real pose), so the stick of the real arm stays where it was to the extent the twin's link geometry is right.

  null_path(g, side, q0, joint, target_deg, lims) -> list of real-q waypoints, max tip / direction drift
"""
import mujoco
import numpy as np
from scipy.optimize import least_squares


def null_path(g, s, q0, j, target_deg, lo, hi, step_deg=1.0):
    m, d = g.m, g.d

    def fk(q):
        g.set({s: q})
        mujoco.mj_kinematics(m, d)
        return d.site_xpos[g.kit.tip[s]].copy(), g.kit.stick_u(d, s).copy()

    t0, u0 = fk(q0)
    vals = np.radians(np.arange(np.degrees(q0[j]), target_deg, np.sign(target_deg - np.degrees(q0[j])) * step_deg)[1:])
    vals = np.r_[vals, np.radians(target_deg)]
    W, q, drift = [q0.copy()], q0.copy(), 0.0
    free = [k for k in range(7) if k != j]
    for v in vals:
        def f(x):
            qq = q.copy()
            qq[free] = x
            qq[j] = v
            a, u = fk(qq)
            return np.r_[300 * (a - t0), 60 * (u - u0), 0.3 * (x - q[free])]
        x = least_squares(f, q[free], bounds=(lo[free], hi[free])).x
        q = q.copy()
        q[free] = x
        q[j] = v
        a, u = fk(q)
        drift = max(drift, np.linalg.norm(a - t0) * 1000, np.degrees(np.arccos(np.clip(u @ u0, -1, 1))))
        W.append(q)
    return W, drift
