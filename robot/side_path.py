"""Rest <-> working pose by way of the side: the arm swings OUT first (J2 abduction), moves the other joints while
it is out, then swings in, so the forearm / gripper never sweeps in front of the robot's armour skirt (user request
2026-12-08). Joint ranges (openarm v1): right J2 [-10, 190] deg -> + is outward; left J2 [-190, 10] -> - is outward.

  waypoints(q_from, q_to, side) -> [q_from, A, B, q_to]
    A = q_from with J2 at least OUT_DEG further out than q_from
    B = q_to   with J2 at least OUT_DEG further out than q_from (or q_to's own J2 if that is further out)
"""
import numpy as np

OUT_DEG = 25.0
OUT = {"right": 1.0, "left": -1.0}


def waypoints(q_from, q_to, side, out_deg=OUT_DEG):
    s, d = OUT[side], np.radians(out_deg)
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    j2 = s * max(s * q_from[1] + d, s * q_to[1])          # far enough out for both ends
    A, B = q_from.copy(), q_to.copy()
    A[1] = B[1] = j2
    return [q_from, A, B, q_to]


def durations(wps, vel=0.35, t_min=2.0):
    """Segment times: the largest joint change / vel (rad/s), at least t_min."""
    return [max(t_min, float(np.abs(b - a).max()) / vel) for a, b in zip(wps[:-1], wps[1:])]


def approach(q_rest, q_contact, q_start, side, up_sign, hover_deg=15.0, out_deg=OUT_DEG, side_deg=20.0):
    """rest -> playing start without crossing a rim (user, 2026-12-08: the lifted stick caught the tom3 rim while the
    arm swung in). The stick stays nearly level (J7 = contact + hover_deg up) while the arm moves, the arm arrives
    OUTSIDE the piece (J2 side_deg further out than the contact), swings in above the head, and only then lifts:
      [rest, A: rest J2 out, B: hover pose J2 out, H: hover pose, start]"""
    s = OUT[side]
    q_rest, q_contact, q_start = (np.asarray(x, float) for x in (q_rest, q_contact, q_start))
    H = q_contact.copy()
    H[6] += up_sign * np.radians(hover_deg)
    j2 = s * max(s * q_rest[1] + np.radians(out_deg), s * q_contact[1] + np.radians(side_deg))
    A, B = q_rest.copy(), H.copy()
    A[1] = B[1] = j2
    return [q_rest, A, B, H, q_start]


def retreat(q_now, q_contact, q_rest, side, up_sign, hover_deg=15.0, out_deg=OUT_DEG, side_deg=20.0):
    """approach() backwards, starting from wherever the arm is above that piece."""
    W = approach(q_rest, q_contact, q_now, side, up_sign, hover_deg, out_deg, side_deg)
    return W[::-1]


def to_ready(q_rest, q_ready, side, out_deg=OUT_DEG):
    """hanging -> ready with the wrist turned LAST (2026-12-08: J7 turning 56 -> 141 deg while the arm still hung
    made the stick catch the robot's own body): side path to the ready arm pose keeping the hanging J7, then J7."""
    q_rest, q_ready = np.asarray(q_rest, float), np.asarray(q_ready, float)
    R7 = q_ready.copy()
    R7[6] = q_rest[6]
    return waypoints(q_rest, R7, side, out_deg) + [q_ready]


def from_ready(q_ready, q_rest, side, out_deg=OUT_DEG):
    """to_ready() backwards: the wrist turns back first, at the raised arm pose, then the side path down."""
    return to_ready(q_rest, q_ready, side, out_deg)[::-1]
