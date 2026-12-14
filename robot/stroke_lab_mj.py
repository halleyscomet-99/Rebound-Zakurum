"""Stroke lab, MULTI-JOINT strokes + J8 grip (2026-12-10, after stroke_lab.py: user "too quiet, adjust J8, use multiple
joints, not one").

Stroke geometry: the calibrated stick tip moves along the piece's face normal, h = height above the face. The joint path
q(h) is solved once (resolved rate, weighted pseudo-inverse: elbow J4 and wrist J6 / J7 do most of the work, the
shoulder a little, J5 almost nothing; null space pulls towards the contact pose), so every joint moves together like a
forearm + wrist stroke. The reference is h(t):
  up to the stroke's apex H (min-jerk), down to the face arriving at speed v (Hermite), then per kind
  free    reverses at contact (rebound-like start), back to H in t_up; wrist J5-J7 soft (k_wrist) around contact
  dead    continues to -press (m below the face), holds `hold` s stiff (kd x dead_kd), lifts slowly
  double  first hit, short lift to h2, second hit at ioi s with speed v2, then like free
  buzz    continues to -press and holds with medium gains (k_arm on all joints, kd x kd_mul)
J8 (V11.2 grip cam): homed to its open hard stop at the start (slow, |tau| <= 0.6 N m), then set per stroke group to
`grip` deg past the stop (ramped 10 deg/s between strokes, never during one). GRIP levels below are from the
2026-12-04 bench notes (stop ~ -35, pad contact ~ +4 => contact ~ 39 deg past the stop) [UNVERIFIED].
Gravity feed-forward: holding torques of all 7 joints measured at 4 heights along q(h), linear in h.

  python robot/stroke_lab_mj.py plan --grid B     # twin only: path q(h), clearance, the grid
  python robot/stroke_lab_mj.py run  --grid B     # real right arm on tom2 (live_view open, user present)
Out: data/robot/stroke_lab/<stamp>_mj_{log.csv, strokes.csv, summary.json}
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import stroke_lab as sl  # noqa: E402  (sets KIT_STICK / KIT_STICK_CAL, imports sim2real, drum_sim)
import sim2real as s2  # noqa: E402
import drum_sim as ds  # noqa: E402
from arm_bringup import KD, KD_DAMP, KP, NAMES, Arm  # noqa: E402

W_JOINT = np.array([0.3, 0.6, 0.2, 2.5, 0.05, 0.5, 0.8])   # share of the motion (larger = moves more)
H_MIN, H_MAX, H_STEP = -0.04, 0.34, 0.002
HOVER = 0.12                    # m above the face between strokes
# J8 ABSOLUTE angles (deg) set by the user's hand feel, motor off (data/robot/j8_bench/grip_levels_can_right.json)
_GL = json.loads((ROOT / "data/robot/j8_bench/grip_levels_can_right.json").read_text())
GRIP = {"loose": _GL["loose_deg"], "med": _GL["med_deg"], "tight": _GL["tight_deg"],
        "tighter": _GL["tight_deg"] + 8.0,
        "medloose": _GL["med_deg"] - 20.0}
_GLL = json.loads((ROOT / "data/robot/j8_bench/grip_levels_can_left.json").read_text())
# left: tighter = MORE NEGATIVE (user feel 2026-12-12); medloose = halfway between loose and med
GRIP_LEFT = {"loose": _GLL["loose_deg"], "med": _GLL["med_deg"], "tight": _GLL["tight_deg"],
             "tighter": _GLL["tight_deg"] - 8.0, "medloose": 0.5 * (_GLL["loose_deg"] + _GLL["med_deg"])}      # between med and loose (user: free grip a bit looser)      # user: "dead can be a bit tighter" (J8 stops itself if it binds)
J8_ERR_MAX = np.radians(6.0)    # J8 tracking error during a grip change -> stop the change there
J8_KP, J8_KD, J8_RAMP = 10.0, 0.3, np.radians(10.0)
J8_KP_TIGHT = 20.0              # dead grip: twice the J8 gain (up to TAU8_MAX = 2 N m before the change stops)
TAU8_MAX = 2.0
KD_CAP = 5.0                    # MIT kd range of the DM motors
CONTACT_SHIFT_M = 0.0           # the encoder-measured tip at the first notes of both runs sat at -6..+6 mm: twin face OK
class LabStop(Exception):
    """A planned stop that is not a hardware fault: the arm retreats to rest instead of damping down."""


TAP_V = 1.3                     # check taps (m/s): v0.8 taps did not always trigger the DED-70

GRIDS = {
    "B": [("free", 2, dict(v=1.0, grip="loose")), ("free", 2, dict(v=1.8, grip="loose")),
          ("free", 2, dict(v=2.6, grip="loose")), ("free", 2, dict(v=1.8, grip="med")),
          ("dead", 2, dict(v=1.8, press=0.01, grip="tight")), ("dead", 2, dict(v=1.8, press=0.02, grip="tight")),
          ("dead", 2, dict(v=1.8, press=0.02, grip="loose")),
          ("double", 2, dict(v=1.8, v2=1.2, ioi=0.13, h2=0.05, grip="loose")),
          ("buzz", 2, dict(v=1.5, press=0.02, grip="med")), ("buzz", 2, dict(v=1.5, press=0.04, grip="tight"))],
    "C": [("dead", 2, dict(v=1.8, press=0.01, grip="tight")), ("dead", 2, dict(v=1.8, press=0.02, grip="tight")),
          ("free", 2, dict(v=1.0, grip="med")), ("free", 2, dict(v=1.8, grip="med")), ("free", 2, dict(v=2.6, grip="med")),
          ("dead", 2, dict(v=1.8, press=0.02, grip="med")),
          ("double", 2, dict(v=1.8, v2=1.2, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 2, dict(v=1.5, press=0.02, grip="med")),
          ("free", 2, dict(v=1.8, grip="loose")), ("buzz", 2, dict(v=1.5, press=0.02, grip="loose"))],
    "D": [("dead_absorb", 2, dict(v=1.8, press=0.0, grip="tight")),
          ("dead_press", 2, dict(v=1.8, press=0.005, grip="tight")),
          ("dead_slow", 2, dict(v=1.8, v_end=0.5, press=0.0, grip="tight")),
          ("free", 2, dict(v=3.0, grip="med"))],
    "E": [("free", 1, dict(v=1.2, grip="med")), ("dead_slow", 1, dict(v=1.2, v_end=0.5, press=0.0, grip="tight")),
          ("free", 1, dict(v=1.2, grip="med")), ("dead_slow", 1, dict(v=1.2, v_end=0.5, press=0.0, grip="tight")),
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.02, grip="med"))],
    "F": [("free", 1, dict(v=1.2, k_body=0.3, soft_win=0.10, grip="med")),
          ("dead_stiff", 1, dict(v=2.4, v_end=0.5, press=0.005, hold=0.6, kp_mul=1.0, kd_mul2=2.5, grip="tighter")),
          ("free", 1, dict(v=1.2, k_body=0.3, soft_win=0.10, grip="med")),
          ("dead_stiff", 1, dict(v=2.4, v_end=0.5, press=0.005, hold=0.6, kp_mul=1.0, kd_mul2=2.5, grip="tighter")),
          ("free", 1, dict(v=1.2, k_body=0.3, soft_win=0.10, grip="med")),
          ("dead_stiff", 1, dict(v=2.4, v_end=0.5, press=0.005, hold=0.6, kp_mul=1.0, kd_mul2=2.5, grip="tighter"))],
    "G": [("free", 1, dict(v=1.0, k_body=0.2, k_wrist=0.2, soft_win=0.12, t_up=0.35, grip="med")),
          ("dead_stiff", 1, dict(v=1.2, v_end=0.5, press=0.005, hold=0.6, kp_mul=1.0, kd_mul2=2.5, grip="tighter")),
          ("free", 1, dict(v=1.0, k_body=0.2, k_wrist=0.2, soft_win=0.12, t_up=0.35, grip="med")),
          ("dead_stiff", 1, dict(v=1.2, v_end=0.5, press=0.005, hold=0.6, kp_mul=1.0, kd_mul2=2.5, grip="tighter")),
          ("free", 1, dict(v=1.0, k_body=0.2, k_wrist=0.2, soft_win=0.12, t_up=0.35, grip="med")),
          ("dead_stiff", 1, dict(v=1.2, v_end=0.5, press=0.005, hold=0.6, kp_mul=1.0, kd_mul2=2.5, grip="tighter"))],
    "H": [("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("dead_stiff", 1, dict(v=1.0, H=0.06, v_end=0.7, press=0.015, hold=1.0, kp_mul=1.5, kd_mul2=2.5,
                                 grip="tighter")),
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("dead_stiff", 1, dict(v=1.0, H=0.06, v_end=0.7, press=0.015, hold=1.0, kp_mul=1.5, kd_mul2=2.5,
                                 grip="tighter")),
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("dead_stiff", 1, dict(v=1.0, H=0.06, v_end=0.7, press=0.015, hold=1.0, kp_mul=1.5, kd_mul2=2.5,
                                 grip="tighter"))],
    "I": [("free", 1, dict(v=0.8, k_body=0.05, k_wrist=0.05, soft_win=0.15, t_up=0.25, grip="loose")),
          ("dead_stiff", 1, dict(v=1.4, H=0.08, v_end=0.8, press=0.025, hold=1.0, kp_mul=1.5, kd_mul2=2.5, grip="tighter")),
          ("free", 1, dict(v=0.8, k_body=0.05, k_wrist=0.05, soft_win=0.15, t_up=0.25, grip="loose")),
          ("dead_stiff", 1, dict(v=1.4, H=0.08, v_end=0.8, press=0.025, hold=1.0, kp_mul=1.5, kd_mul2=2.5, grip="tighter")),
          ("free", 1, dict(v=0.8, k_body=0.05, k_wrist=0.05, soft_win=0.15, t_up=0.25, grip="loose")),
          ("dead_stiff", 1, dict(v=1.4, H=0.08, v_end=0.8, press=0.025, hold=1.0, kp_mul=1.5, kd_mul2=2.5, grip="tighter"))],
    "J": [("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("dead_stiff", 1, dict(v=1.2, H=0.07, v_end=0.75, press=0.02, hold=1.0, kp_mul=1.5, kd_mul2=2.5, grip="tighter")),
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("dead_stiff", 1, dict(v=1.2, H=0.07, v_end=0.75, press=0.02, hold=1.0, kp_mul=1.5, kd_mul2=2.5, grip="tighter")),
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.02, grip="med"))],
    "K": [  # video mix: dead = user preset panel dead/053302
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("dead_stiff", 1, dict(v=1.1, H=0.07, v_end=0.35, press=0.038, hold=1.0, kp_mul=1.5, kd_mul2=2.7, grip="tighter")),
          ("dead_stiff", 1, dict(v=1.1, H=0.07, v_end=0.35, press=0.038, hold=1.0, kp_mul=1.5, kd_mul2=2.7, grip="tighter")),
          ("double", 1, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("double", 1, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 1, dict(v=1.2, press=0.02, grip="med")),
          ("buzz", 1, dict(v=1.2, press=0.02, grip="med")),
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="medloose")),
          ("dead_stiff", 1, dict(v=1.1, H=0.07, v_end=0.35, press=0.038, hold=1.0, kp_mul=1.5, kd_mul2=2.7, grip="tighter")),
          ("double", 1, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 1, dict(v=1.2, press=0.02, grip="med"))],
    "L": [  # video mix 2: free grip med (user), dead = preset 053302
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med")),
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med")),
          ("dead_stiff", 1, dict(v=1.1, H=0.07, v_end=0.35, press=0.038, hold=1.0, kp_mul=1.5, kd_mul2=2.7, grip="tighter")),
          ("dead_stiff", 1, dict(v=1.1, H=0.07, v_end=0.35, press=0.038, hold=1.0, kp_mul=1.5, kd_mul2=2.7, grip="tighter")),
          ("double", 1, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("double", 1, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 1, dict(v=1.2, press=0.02, grip="med")),
          ("buzz", 1, dict(v=1.2, press=0.02, grip="med")),
          ("free", 1, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med")),
          ("dead_stiff", 1, dict(v=1.1, H=0.07, v_end=0.35, press=0.038, hold=1.0, kp_mul=1.5, kd_mul2=2.7, grip="tighter")),
          ("double", 1, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 1, dict(v=1.2, press=0.02, grip="med"))],
    "M": [  # 2026-12-12 buzz sweep (user: buzz lost since 12-10): press depth at med, then looser grips; free as control
          ("buzz", 2, dict(v=1.2, press=0.01, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.02, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.02, grip="medloose")),
          ("buzz", 2, dict(v=1.2, press=0.02, grip="loose")),
          ("free", 2, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med"))],
    "N": [  # 2026-12-12: the two buzz settings that gave even ~75 ms bounces, combined and deeper
          ("buzz", 2, dict(v=1.2, press=0.03, grip="medloose")),
          ("buzz", 2, dict(v=1.2, press=0.04, grip="medloose")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="med"))],
    "P": [  # 2026-12-12 first look at a new pose (any arm, J8 kept): free, double, buzz, no grip changes
          ("free", 2, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med")),
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="med"))],
    "Q": [  # 2026-12-12 free + buzz only, J8 kept
          ("free", 2, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="med"))],
    "L": [  # 2026-12-12 left arm, first run with its own grip levels
          ("free", 2, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="loose")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="medloose")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="med")),
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med"))],
    "L2": [  # 2026-12-12 left tom1: stiffer free (arm fell back at +600 ms), cleaner double
          ("free", 2, dict(v=0.8, k_body=0.3, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="loose")),
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="tight")),
          ("double", 2, dict(v=1.2, v2=0.6, ioi=0.13, h2=0.05, grip="med"))],
    "L3": [  # 2026-12-12 left tom1 double: faster, higher lift-off after each hit (both hits bounced once)
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.08, up1=1.0, up2=1.0, t_up=0.18, grip="tight"))],
    "R3": [  # 2026-12-12 right arm, a new pose: free, double, the best buzz (medloose, 3 cm)
          ("free", 2, dict(v=0.8, k_body=0.1, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med")),
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="medloose"))],
    "L4": [  # 2026-12-12 left arm, a new pose: grid L with the stiffer free (k_body 0.3, fixed tom1's fall-back)
          ("free", 2, dict(v=0.8, k_body=0.3, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="loose")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="medloose")),
          ("buzz", 2, dict(v=1.2, press=0.03, grip="med")),
          ("double", 2, dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med"))],
    "E": [  # 2026-12-12 --emg-udp: the extremes the live EMG demo can ask for (ff), for the plan's speed checks
          ("free", 1, dict(v=0.8 * 1.3, k_body=0.3, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med")),
          ("double", 1, dict(v=1.2 * 1.3, v2=1.2 * 1.3 * 0.75, ioi=0.13, h2=0.05, grip="med")),
          ("buzz", 1, dict(v=1.2 * 1.3, press=0.03, grip="med")),
          ("dead", 1, dict(v=2.2, press=0.01, grip="med"))],
    "tap": [],
}

# --emg-udp: stroke type from co-contraction k, dynamic from activation a (robot/emg_sim_strokes.py, SIMULATED)
EMG_KINDS, EMG_KEDGE = ["free", "double", "buzz", "dead"], [0.25, 0.5, 0.75]
EMG_DYN = ["pp", "p", "mp", "mf", "f", "ff"]
EMG_VSCALE = dict(pp=0.55, p=0.7, mp=0.85, mf=1.0, f=1.15, ff=1.3)
EMG_BASE = {"free": dict(v=0.8, k_body=0.3, k_wrist=0.1, soft_win=0.15, t_up=0.3, grip="med"),
            "double": dict(v=1.2, v2=0.9, ioi=0.13, h2=0.05, grip="med"),
            "buzz": dict(v=1.2, press=0.03, grip="med"),
            "dead": dict(v=1.7, press=0.01, grip="med")}       # one grip for all: no J8 change between strokes


def emg_stroke(k, a):
    kind = EMG_KINDS[int(np.searchsorted(EMG_KEDGE, k))]
    dyn = EMG_DYN[min(5, int(a * 6))]
    p = dict(EMG_BASE[kind])
    p["v"] = min(p["v"] * EMG_VSCALE[dyn], 2.2)
    if kind == "double":
        p["v2"] = 0.75 * p["v"]
    return kind, dyn, p
DEF = dict(H=None, k_body=1.0, v_end=1.0, kp_mul=0.3, kd_mul2=3.0, v=1.0, press=0.015, hold=0.4, t_up=0.22, k_wrist=0.25, soft_win=0.06, dead_kd=2.0, k_arm=0.5,
           kd_mul=0.6, v2=1.0, ioi=0.13, h2=0.05, grip="loose")


def apex_of(v):
    return float(np.clip(0.08 + 0.07 * v, 0.12, 0.30))


def tau_of(v, H):
    return float(np.clip(1.2 * H / max(v, 0.3), 0.10, 0.25))


# ------------------------------------------------------------------ geometry
def joint_path(g, s, qc, n):
    """q(h) for h in [H_MIN, H_MAX] (m along the face normal n from the contact tip), resolved rate."""
    p0 = sl.tip7(g, s, qc)
    hs = np.arange(0.0, H_MAX + 1e-9, H_STEP)
    hs_dn = np.arange(0.0, H_MIN - 1e-9, -H_STEP)
    Wm = np.diag(W_JOINT)

    def jac(q):
        p = sl.tip7(g, s, q)
        J = np.zeros((3, 7))
        for i in range(7):
            x = q.copy()
            x[i] += 1e-4
            J[:, i] = (sl.tip7(g, s, x) - p) / 1e-4
        return p, J

    def walk(hgrid):
        q, out = qc.copy(), [qc.copy()]
        for h in hgrid[1:]:
            for _ in range(3):
                p, J = jac(q)
                e = (p0 + n * h) - p
                Jw = Wm @ J.T @ np.linalg.inv(J @ Wm @ J.T + 1e-6 * np.eye(3))
                null = (np.eye(7) - Jw @ J) @ (0.05 * (qc - q))
                q = q + Jw @ e + null
            out.append(q.copy())
        return np.array(out)
    up, dn = walk(hs), walk(hs_dn)
    H = np.r_[hs_dn[::-1], hs[1:]]
    Q = np.r_[dn[::-1], up[1:]]
    err = max(np.linalg.norm(sl.tip7(g, s, Q[i]) - (p0 + n * H[i])) for i in range(0, len(H), 10))
    return H, Q, err


class Path_:
    def __init__(self, H, Q):
        self.H, self.Q = H, Q
        self.dQ = np.gradient(Q, H, axis=0)
        self.ddQ = np.gradient(self.dQ, H, axis=0)

    def q(self, h, dh=0.0, ddh=0.0):
        h = float(np.clip(h, self.H[0], self.H[-1]))
        q = np.array([np.interp(h, self.H, self.Q[:, j]) for j in range(7)])
        d1 = np.array([np.interp(h, self.H, self.dQ[:, j]) for j in range(7)])
        d2 = np.array([np.interp(h, self.H, self.ddQ[:, j]) for j in range(7)])
        return q, d1 * dh, d2 * dh * dh + d1 * ddh


# ------------------------------------------------------------------ height profiles
def mj(t, t0, T, a, b):
    return ds.min_jerk(t, t0, t0 + T, a, b)


def herm(t, t0, T, h0, h1, v0, v1):
    """cubic Hermite in time: h(t0)=h0, h(t0+T)=h1, slopes v0, v1 (m/s) -> (h, dh, ddh)."""
    s = np.clip((t - t0) / T, 0, 1)
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    e00, e10, e01, e11 = 12 * s - 6, 6 * s - 4, -12 * s + 6, 6 * s - 2
    h = h00 * h0 + h10 * T * v0 + h01 * h1 + h11 * T * v1
    dh = (d00 * h0 + d10 * T * v0 + d01 * h1 + d11 * T * v1) / T
    ddh = (e00 * h0 + e10 * T * v0 + e01 * h1 + e11 * T * v1) / T ** 2
    return h, dh, ddh


def profile(kind, p, c0):
    """h(t) for one stroke from HOVER and back; c0 = contact height offset (calibration). -> f(t), T, tc list."""
    v, H = p["v"], (p["H"] if p.get("H") else apex_of(p["v"]))
    tau = tau_of(v, H)
    t_lift = 0.35
    tc = t_lift + tau                                     # planned contact
    segs = [(0.0, t_lift, lambda t: mj(t, 0.0, t_lift, HOVER + c0, H + c0)),
            (t_lift, tc, lambda t: herm(t, t_lift, tau, H + c0, c0, 0.0, -v * p.get("v_end", 1.0)))]
    tcs = [tc]
    if kind == "free":
        tu = p["t_up"]
        segs.append((tc, tc + tu, lambda t: herm(t, tc, tu, c0, HOVER + c0, 0.3 * v, 0.0)))
        T = tc + tu
    elif kind == "double":
        ioi, v2, h2 = p["ioi"], p["v2"], p["h2"]
        tm = tc + 0.45 * ioi
        tc2 = tc + ioi
        u1, u2 = p.get("up1", 0.5), p.get("up2", 0.3)  # lift-off speed after each hit, x the hit speed
        segs += [(tc, tm, lambda t: herm(t, tc, tm - tc, c0, h2 + c0, u1 * v, 0.0)),
                 (tm, tc2, lambda t: herm(t, tm, tc2 - tm, h2 + c0, c0, 0.0, -v2)),
                 (tc2, tc2 + p["t_up"], lambda t: herm(t, tc2, p["t_up"], c0, HOVER + c0, u2 * v2, 0.0))]
        tcs.append(tc2)
        T = tc2 + p["t_up"]
    else:                                                 # dead / buzz
        pr, hold = p["press"], p["hold"]
        segs += [(tc, tc + 0.04, lambda t: herm(t, tc, 0.04, c0, c0 - pr, -v, 0.0)),
                 (tc + 0.04, tc + hold, lambda t: (c0 - pr, 0.0, 0.0)),
                 (tc + hold, tc + hold + 0.5, lambda t: mj(t, tc + hold, 0.5, c0 - pr, HOVER + c0))]
        T = tc + hold + 0.5

    def f(t):
        for a, b, fn in segs:
            if t <= b:
                return fn(max(t, a))
        return segs[-1][2](segs[-1][1])
    return f, T, tcs


def gains_at(kind, p, t, tcs):
    kp, kd = KP[:7].copy(), KD[:7].copy()
    tc = tcs[0]
    if kind in ("free", "double"):
        if any(c - 0.04 <= t <= c + p["soft_win"] for c in tcs):
            fr = 0.08 + 0.92 * p["k_wrist"]
            kp[6:] *= fr
            kd[6:] *= np.sqrt(fr)
            if kind == "free":                            # the rest of the arm relaxes too (user, 2026-12-10)
                kp[:6] *= p["k_body"]
                kd[:6] *= np.sqrt(p["k_body"])
    elif kind == "dead":
        if t >= tc - 0.04:
            kd *= min(p["dead_kd"], 3.0)
    elif kind.startswith("dead_"):                       # absorb: soft and heavily damped from contact on, all joints
        if t >= tc - 0.01:
            kp *= p["kp_mul"]
            kd *= p["kd_mul2"]
    elif kind == "buzz":
        if t >= tc - 0.04:
            fr = 0.08 + 0.92 * p["k_arm"]
            kp *= fr
            kd *= np.sqrt(fr) * float(np.clip(p["kd_mul"], 0.3, 3.0))
    kd = np.minimum(kd, KD_CAP)
    return kp, kd


# ------------------------------------------------------------------ plan
def setup(a):
    sc, g = sl.twin()
    s = a.side
    if getattr(a, "natural", False):
        # the kit as the user placed it (2026-12-11): the user-aligned contact pose (pose_kit_contacts_natural.json,
        # hold - GAP), the stroke line = the direction a small J7 lift moves the tip there (no measured normal)
        import real_song as rs
        C, upd = rs.load()
        qc = rs.contact(C, upd, s, a.piece)
        a.qc_aligned = qc.copy()
        if getattr(a, "pose_ref", None):              # the arm shaped like a reference pose (12-10), same tip point
            import tilt_pose as tp
            qr, u_ref = np.radians(a.pose_ref), None
            if s == "left":          # --pose-ref is a RIGHT pose: joints mirrored, and the stick direction mirrored in
                import mujoco       # space (the left stick mount is not the right one mirrored)
                g.set({"right": qr})
                mujoco.mj_kinematics(g.m, g.d)
                u_ref = g.kit.stick_u(g.d, "right") * np.array([1.0, -1.0, 1.0])
                qr = qr * s2.MIRROR["left"]
            if a.pose_blend < 1.0:   # stick direction only part of the way from the aligned pose's to the reference's
                import mujoco
                g.set({s: qr if u_ref is None else qc})
                mujoco.mj_kinematics(g.m, g.d)
                if u_ref is None:
                    u_ref = g.kit.stick_u(g.d, s).copy()
                g.set({s: qc})
                mujoco.mj_kinematics(g.m, g.d)
                u0_ = g.kit.stick_u(g.d, s).copy()
                u_ref = (1 - a.pose_blend) * u0_ + a.pose_blend * u_ref
                u_ref /= np.linalg.norm(u_ref)
                qr = (1 - a.pose_blend) * qc + a.pose_blend * qr
            qc, terr, dang = tp.like(g, s, qc, qr, lambda q: sl.tip7(g, s, q), u_ref=u_ref)
            print(f"pose like {a.pose_ref}: q {np.degrees(qc).round(0).astype(int).tolist()}, tip error "
                  f"{terr * 1000:.1f} mm, stick direction {dang:.1f} deg from the reference, skirt "
                  f"{g.skirt_clear({s: qc})[s][0] * 1000:.0f} mm")
        elif getattr(a, "pitch", None):                  # a more upright stick, same tip point (robot/tilt_pose.py)
            import tilt_pose as tp
            Wt, Pt, dr = tp.tilt(g, s, qc, a.pitch, heading=a.forward)
            print(f"upright stick: pitch {Pt[0]:.0f} -> {Pt[-1]:.0f} deg below horizontal (tip drift {dr:.1f} mm), "
                  f"q {np.degrees(Wt[-1]).round(0).astype(int).tolist()}")
            qc = Wt[-1]
        t0 = sl.tip7(g, s, qc)
        x = qc.copy()
        x[6] += upd[s] * 1e-3
        n = sl.tip7(g, s, x) - t0
        n /= np.linalg.norm(n)
        H, Q, err = joint_path(g, s, qc, n)
        return sc, g, s, qc, n, Path_(H, Q), err
    qc, up = sl.contact_pose(g, s, a.piece)
    K = json.loads((ROOT / "data/robot/kitcam/kit_measured.json").read_text())["pieces"][a.piece]
    n = np.array(K["normal"], float)
    n /= np.linalg.norm(n)
    H, Q, err = joint_path(g, s, qc, n)
    return sc, g, s, qc, n, Path_(H, Q), err


def plan_cmd(a):
    sc, g, s, qc, n, P, err = setup(a)
    o = "left" if s == "right" else "right"
    g.baseline({s: np.zeros(7), o: np.zeros(7)})
    disks = sc.kit_disks()
    print(f"q(h) path {P.H[0]:+.2f}..{P.H[-1]:+.2f} m, tip error <= {err * 1000:.1f} mm")
    for h in (-0.02, 0.0, 0.039, 0.12, 0.2, 0.3):
        q = P.q(h)[0]
        bad = [b for b in g.clearance_bad({s: q, o: np.zeros(7)}) if b[1] != "stick-kit"]
        print(f"  h {h:+.3f}  q {np.degrees(q).round(0).astype(int).tolist()}  kit gap "
              f"{sc.kit_gap(g, s, q, disks)[0] * 1000:4.0f} mm  {'ARMOUR ' + str(bad) if bad else ''}")
    print("joint travel 0 -> 0.25 m (deg):", np.degrees(P.q(0.25)[0] - P.q(0.0)[0]).round(0).astype(int).tolist())
    tot = 0.0
    for kind, k, p0 in GRIDS[a.grid]:
        p = {**DEF, **p0}
        f, T, tcs = profile(kind, p, CONTACT_SHIFT_M)
        ts = np.linspace(0, T, 600)
        dq = max(np.abs(P.q(*f(t))[1]).max() for t in ts)
        print(f"  {kind:6s} v {p['v']:.1f} m/s apex {apex_of(p['v']):.2f} m  T {T:.2f} s  peak joint speed "
              f"{dq:.1f} rad/s  grip {p['grip']}")
        tot += k * (T + a.pause)
    print(f"grid {a.grid}: {sum(x[1] for x in GRIDS[a.grid])} strokes, ~{tot:.0f} s + J8 changes")
    return sc, g, s, qc, n, P


# ------------------------------------------------------------------ run
def run_cmd(a):
    global GRIP
    if a.side == "left":
        if not a.natural:
            raise SystemExit("left arm: only with --natural")
        GRIP = GRIP_LEFT
    sc, g, s, qc, n, P = plan_cmd(a)
    o = "left" if s == "right" else "right"
    arm = Arm(sl.CAN[s], a.fd, gripper=True)
    arm.refresh()
    q_all, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(8)):
        raise SystemExit("some motor (J1-J8) does not reply")
    q_rest = q_all[:7].copy()
    if not a.natural and (np.degrees(np.abs(q_rest[:5])).max() > 25 or np.degrees(np.abs(q_rest[5:])).max() > 90):
        raise SystemExit(f"the arm is not hanging at rest: q {np.degrees(q_rest).round(0).tolist()} deg")
    print(f"rest q {np.degrees(q_rest).round(1).tolist()} deg, J8 {np.degrees(q_all[7]):+.1f} deg")
    g.baseline({s: q_rest, o: np.zeros(7)})
    c0 = CONTACT_SHIFT_M
    q_hover = P.q(HOVER + c0)[0]
    q_pre = P.q(min(HOVER + c0 + 0.12, P.H[-1]))[0]
    if a.natural:   # the user's taught path to this piece (kit_check_ui route, twin-checked), then up the stroke line
        import kit_check_ui as ku
        try:
            import kitcam as kc
            q_o = np.array(kc.read_arm(o))
        except Exception:                              # noqa: BLE001
            q_o = np.radians([-8, 6, 1, 24, -4, 26, 53]) * s2.MIRROR[o]
        ck = ku.Checker.__new__(ku.Checker)
        W, _, _ = ck.route(s, a.piece, q_rest)
        if getattr(a, "pitch", None) or getattr(a, "pose_ref", None):
            # up the ALIGNED pose's stroke line to the hover, turn the stick upright there / go over to the new pose
            import tilt_pose as tp     # (tip held), then over to the upright pose's stroke line
            t0a = sl.tip7(g, s, a.qc_aligned)
            x_ = a.qc_aligned.copy()
            x_[6] += (1.0 if s == "right" else -1.0) * 1e-3
            na = sl.tip7(g, s, x_) - t0a
            Ha, Qa, _ = joint_path(g, s, a.qc_aligned, na / np.linalg.norm(na))
            q_up = Path_(Ha, Qa).q(HOVER + a.tilt_up)[0]
            if a.pose_ref:
                Wt = [q_up]
            else:
                Wt, _, _ = tp.tilt(g, s, q_up, a.pitch, heading=a.forward)
            W = W + [q_up] + Wt[1:]
        path = W + [q_pre]
        bad = ck.check_twin(s, path, q_o)
        if getattr(a, "pose_ref", None):              # the move to the new pose is not taught: stick vs kit checked too
            import twin_guard as tg_
            g2 = tg_.Guard()
            g2.baseline({s: q_rest, o: q_o})
            bad += g2.check_path({s: [q_up, q_pre], o: [q_o, q_o]}, "to the new pose")
        bad += [b for h in (P.H[0], 0.0, 0.1, 0.2, P.H[-1])
                for b in g.clearance_bad({s: P.q(h)[0], o: q_o}) if b[1] != "stick-kit" and b[0] == s]
        # only this arm (user OK 2026-12-11): the other arm hangs still here; its own stick was 96 mm from the armour
        if bad:
            raise SystemExit(f"twin check: {bad[:3]} - not moving")
        print(f"route: taught path to {a.piece} ({len(W)} waypoints) + up the stroke line: clear in the twin")
        if a.route_speed:
            import real_song as rs_
            print(f"route time at {a.route_speed} rad/s: {rs_.path_dur(path, a.route_speed)[0]:.1f} s each way")
    else:
        path, _ = sl.approach_path(sc, g, s, q_rest, q_pre, np.zeros(7))
    if a.dry:
        print("--dry: twin checks done, motors not enabled")
        return
    sl.OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    f = open(sl.OUT / f"{stamp}_mj_log.csv", "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "t"] + [f"{p}_{nm}" for p in ("qcmd", "q", "dq", "tau", "ff") for nm in NAMES[:7]] + ["tmos"])
    cam = None if a.no_video else subprocess.Popen([sys.executable, str(ROOT / "robot/rs_record.py"), "--dur", "1200"],
                                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    midi = s2.start_midi()
    clock = midi[1]
    kp1, kd1 = KP[:7].copy(), KD[:7].copy()
    zero = np.zeros(7)

    class Grav:
        tau0 = np.zeros(7)
        slope = np.zeros(7)

        def tau(self, qd, dqd, ddqd):
            return self.tau0 + self.slope * self.h

        h = 0.0
    model = Grav()
    use_ff = [False]
    rows = []

    def save():
        """strokes.csv + summary.json; called after every stroke too, so a killed run keeps its notes"""
        with open(sl.OUT / f"{stamp}_mj_strokes.csv", "w", newline="") as fo:
            if rows:
                w = csv.DictWriter(fo, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        (sl.OUT / f"{stamp}_mj_summary.json").write_text(json.dumps(dict(
            side=s, piece=a.piece, grid=a.grid, face_h=c0, grip_levels=GRIP, w_joint=W_JOINT.tolist(),
            pitch=a.pitch, route_speed=a.route_speed, j8_ramp=a.j8_ramp, strokes=rows), indent=1, default=float))
    j8 = {"stop": None, "q": q_all[7], "sign": 1}

    def track(ref, T, tag, kp=None, kd=None, k_of=None, h_of=None):
        """s2.track with the J8 target in s2.GRIP and per-tick gains / gravity height."""
        if k_of is None and h_of is None:
            return s2.track(arm, model, ref, T, kp1 if kp is None else kp, kd1 if kd is None else kd, use_ff[0],
                            log, tag, dq_max=a.dq_max)
        out, t0 = [], 0.0
        dt = 0.02                                         # gains / gravity height updated every 20 ms
        while t0 < T - 1e-9:
            seg = min(dt, T - t0)
            kpx, kdx = k_of(t0) if k_of else (kp1, kd1)
            model.h = h_of(t0) if h_of else model.h
            out += s2.track(arm, model, lambda t, t0=t0: ref(t + t0), seg, kpx, kdx, use_ff[0], log, tag,
                            dq_max=a.dq_max)
            t0 += seg
        return out

    def hold(q):
        return lambda t: (q, zero, zero)

    def go(A, B, tag):
        T = max(1.5, np.degrees(np.abs(B - A).max()) / sl.SEG_DEG_S)
        track(s2.move_ref(A, B, T), T, tag)

    def go_path(W_, tag):
        """the whole route: per-segment moves (>= 1.5 s each, default) or, with --route-speed, one min-jerk progress
        along the joint-space polyline at that mean speed (kit_check_ui's follow)."""
        if not a.route_speed:
            for A, B in zip(W_[:-1], W_[1:]):
                go(A, B, tag)
            return
        import real_song as rs_
        T, _ = rs_.path_dur(W_, a.route_speed)
        Q = rs_.polyline(W_, T)
        n_ = len(Q) - 1
        track(lambda t: (Q[min(int(t * rs_.HZ), n_)], zero, zero), T, tag)
        track(hold(W_[-1]), 0.3, tag)

    def set_grip(level, cur_q):
        """ramp J8 to `level` deg past the open stop while the arm holds cur_q."""
        if a.keep_grip:                                # the user set the stick grip by hand: J8 held where it is
            return
        tgt = np.radians(GRIP[level])
        q0 = s2.GRIP["q"]
        s2.GRIP["kp"] = J8_KP_TIGHT if level == "tighter" else J8_KP      # user: "J8 with more force" for dead
        n_ = max(1, int(abs(tgt - q0) / (np.radians(a.j8_ramp) if a.j8_ramp else J8_RAMP) / 0.05))
        for i in range(n_):
            s2.GRIP["q"] = q0 + (tgt - q0) * (i + 1) / n_
            track(hold(cur_q), 0.05, "j8")
            st = arm.state()
            if abs(st[0][7] - s2.GRIP["q"]) > J8_ERR_MAX or abs(st[2][7]) > TAU8_MAX:
                s2.GRIP["q"] = st[0][7]
                print(f"  J8 stopped at {np.degrees(st[0][7]):+.1f} deg (tau {st[2][7]:+.2f}, target "
                      f"{GRIP[level]:+.1f}): grip change limited", flush=True)
                break
        track(hold(cur_q), 0.3, "j8")
        tau8 = arm.state()[2][7]
        print(f"  J8 -> {level} ({np.degrees(arm.state()[0][7]):+.1f} deg, target {GRIP[level]:+.1f}), "
              f"tau {tau8:+.2f} N m", flush=True)
        if abs(tau8) > TAU8_MAX:
            raise RuntimeError(f"J8 torque {tau8:+.2f} N m above {TAU8_MAX}")

    def notes_since(t_from):
        out = []
        while not midi[0].empty():
            it = midi[0].get()
            if it[0] == "midi" and it[2] == "note_on" and it[4] and it[4] > 0:
                out.append((it[1], int(it[3]), int(it[4])))
        return [x for x in out if x[0] > t_from - 0.3]

    arm.oa.enable_all()
    arm.oa.get_gripper().enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    s2.GRIP["q"], s2.GRIP["kp"] = q_all[7], J8_KP
    try:
        track(hold(q_rest), 1.5, "ramp", kp=kp1 * 0.3)
        print(f"J8 at {np.degrees(q_all[7]):+.1f} deg (levels {GRIP})", flush=True)
        if not a.keep_grip and min(abs(np.degrees(q_all[7]) - v) for v in GRIP.values()) > 15:
            raise RuntimeError("J8 is not near any recorded grip level: re-read the levels (power cycle?)")

        go_path(path, "approach")
        go(q_pre, q_hover, "to_hover")
        # gravity: hold 4 heights, all 7 joints
        hs = [HOVER + c0 + 0.10, HOVER + c0 + 0.05, HOVER + c0, HOVER + c0 - 0.06]
        pts, qprev = [], q_hover
        for h in hs + hs[::-1][1:]:
            qt = P.q(h)[0]
            track(s2.move_ref(qprev, qt, 0.8), 0.8, "gsweep")
            r = track(hold(qt), 1.0, "gsweep")
            r = np.array([x[2:2 + 28] for x in r[len(r) // 2:]], dtype=float)
            pts.append((h, r[:, 21:28].mean(0)))
            qprev = qt
        hh = np.array([x[0] for x in pts])
        TT = np.array([x[1] for x in pts])
        cf = np.polyfit(hh, TT, 1)
        model.slope, model.tau0 = cf[0], cf[1]
        model.h = HOVER + c0
        use_ff[0] = True
        print("gravity tau(h) slope", np.round(cf[0], 2), "offset", np.round(cf[1], 2), flush=True)
        go(qprev, q_hover, "gsweep")

        def stroke(kind, p, tag):
            fh, T, tcs = profile(kind, p, c0)

            def ref(t):
                return P.q(*fh(t))
            t0 = clock()
            track(ref, T, tag, k_of=lambda t: gains_at(kind, p, t, tcs), h_of=lambda t: fh(t)[0])
            track(hold(q_hover), a.pause, "pause")
            return t0, tcs

        try:
            # timing taps: the face height stays the twin's (encoder check 2026-12-10); the taps only measure the system
            # lag (arm tracking + DED-70), which then is subtracted from every stroke's note times
            tap = {**DEF, "v": TAP_V}
            lags = []
            for i in range(3):
                notes_since(0)
                t0, tcs = stroke("free", tap, f"tap{i + 1}")
                time.sleep(0.05)
                hits = [x for x in notes_since(t0) if -0.25 < x[0] - (t0 + tcs[0]) < 0.4]
                if not hits:
                    raise LabStop(f"tap {i + 1}: no note at {TAP_V} m/s")
                lags.append(hits[0][0] - (t0 + tcs[0]))
                print(f"  tap {i + 1}: v{hits[0][2]} at {lags[-1] * 1000:+.0f} ms", flush=True)
            lag = float(np.median(lags))
            if not -0.04 < lag < 0.08:
                raise LabStop(f"tap lag {lag * 1000:+.0f} ms outside -40..+80 ms")
            print(f"system lag {lag * 1000:+.0f} ms (subtracted below)", flush=True)
            q_hover = P.q(HOVER + c0)[0]
            cur = None
            def emg_seq():                          # live: the latest EMG line decides the next stroke
                import socket
                host, port = a.emg_udp.rsplit(":", 1)
                sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sk.bind((host, int(port)))
                sk.setblocking(False)
                t_end, last = time.monotonic() + a.emg_dur, None
                while time.monotonic() < t_end:
                    try:
                        while True:
                            last = sk.recv(256).decode().strip().split(",")
                    except BlockingIOError:
                        pass
                    if last is None:
                        print("  waiting for the EMG stream ...", flush=True)
                        track(hold(q_hover), 0.5, "pause")            # the arm held, not left alone
                        continue
                    kind_, dyn_, p_ = emg_stroke(float(last[1]), float(last[2]))
                    print(f"  EMG k {float(last[1]):.2f} a {float(last[2]):.2f} -> {kind_.upper()} {dyn_} "
                          f"(v {p_['v']:.2f} m/s)", flush=True)
                    yield kind_, 1, p_
                    track(hold(q_hover), a.pause, "pause")
                sk.close()
            for kind, k, p0 in (emg_seq() if a.emg_udp else GRIDS[a.grid]):
                p = {**DEF, **p0}
                if p["grip"] != cur:
                    set_grip(p["grip"], q_hover)
                    cur = p["grip"]
                for r in range(k):
                    notes_since(0)
                    tag = f"{kind}{r + 1}"
                    print(f"{kind.upper():6s} {r + 1}/{k} {p0}", flush=True)
                    t0, tcs = stroke(kind, p, tag)
                    time.sleep(0.05)
                    tc = t0 + tcs[0]
                    win = p["hold"] + 0.5 if kind.startswith("dead") or kind == "buzz" else 0.6
                    hits = [x for x in notes_since(t0) if -0.2 < x[0] - tc - lag < win]
                    dts = [round((h[0] - tc - lag) * 1000) for h in hits]
                    vs = [h[2] for h in hits]
                    ioi = [int(x) for x in np.diff(dts)] if len(dts) > 1 else []
                    tau8 = float(arm.state()[2][7])
                    print(f"       notes {len(hits)}  t {dts} ms  vel {vs}  pitch {[h[1] for h in hits]}  ioi {ioi}  tau8 {tau8:+.2f}", flush=True)
                    rows.append(dict(kind=kind, rep=r + 1, **p, n_notes=len(hits), t_ms=dts, vel=vs, ioi_ms=ioi,
                                     tau8=tau8))
                    save()
                    if abs(tau8) > TAU8_MAX:
                        raise RuntimeError(f"J8 torque {tau8:+.2f} N m")
        except LabStop as e:                             # not a hardware fault: retreat, do not drop the arm
            print(f"\n!! {e} -> back to rest along the approach path", flush=True)
            q_hover = P.q(HOVER + c0)[0]
            go(arm.state()[0][:7], q_hover, "retreat")
        set_grip("med", q_hover)
        go(arm.state()[0][:7], q_pre, "back")
        go_path(path[::-1], "back")
        track(hold(q_rest), 1.0, "release", kp=kp1 * 0.3)
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damping 1.5 s (support the arm), then motors off", flush=True)
        for _ in range(int(1.5 * 200)):
            arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
            time.sleep(0.005)
    finally:
        arm.oa.disable_all()
        arm.oa.get_gripper().disable_all()
        arm.oa.recv_all(2000)
        f.close()
        midi[2].close()
        if cam:
            cam.terminate()
        print("motors disabled (J8 too: the cam keeps its last position)")
    save()
    print("saved", sl.OUT / f"{stamp}_mj_strokes.csv")


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--side", default="right", choices=["right", "left"],
                    help="left: only with --natural (grip levels: data/robot/j8_bench/grip_levels_can_left.json)")
    ap.add_argument("--piece", default="tom2")
    ap.add_argument("--grid", default="C", choices=list(GRIDS))
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--midi-lat", type=float, default=0.008)
    ap.add_argument("--dq-max", type=float, default=12.0, help="safety stop above this joint speed (rad/s)")
    ap.add_argument("--fd", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--contact-shift", type=float, default=None, help="m: the face is this much above the planned "
                    "contact (2026-12-11: taps landed ~15 ms earlier than on 12-10 -> face ~2 cm higher)")
    ap.add_argument("--pitch", type=float, default=None, help="with --natural: stick pitch (deg below horizontal) at "
                    "the strike, same tip point (the aligned poses have ~20 deg)")
    ap.add_argument("--dry", action="store_true", help="run: read the arm and check the route in the twin, no motion")
    ap.add_argument("--forward", type=float, default=None, help="with --pitch: share (0-1) of the turn of the stick's "
                    "horizontal direction to point forward from the hand (shoulder->tip); default: only down in its plane")
    ap.add_argument("--tilt-up", type=float, default=0.12, help="m above the hover where the stick is turned (--pitch)")
    ap.add_argument("--pose-ref", type=float, nargs=7, default=None, help="with --natural: deg, shape the arm like "
                    "this pose (e.g. the 12-10 tom2 double pose 22 22 -23 35 22 5 55) at the aligned tip point")
    ap.add_argument("--emg-udp", default=None, help="run: strokes chosen live from a (simulated) EMG stream, "
                    "e.g. 127.0.0.1:9101 (robot/emg_sim_strokes.py); --grid E for the plan checks")
    ap.add_argument("--emg-dur", type=float, default=60.0, help="with --emg-udp: s of live strokes")
    ap.add_argument("--pose-blend", type=float, default=1.0, help="with --pose-ref: 0..1, how far the stick direction and "
                    "joints go from the aligned pose toward the reference (1 = all the way)")
    ap.add_argument("--route-speed", type=float, default=None, help="rad/s: drive the approach / back route as one "
                    "min-jerk polyline at this mean speed (default: per-segment moves, >= 1.5 s each)")
    ap.add_argument("--j8-ramp", type=float, default=None, help="deg/s for J8 grip changes (default 10)")
    ap.add_argument("--keep-grip", action="store_true", help="never change J8: every stroke at the grip the user set")
    ap.add_argument("--natural", action="store_true", help="the kit as placed now: user-aligned contact pose and "
                    "the taught path (data/robot/pose_kit_contacts_natural.json)")
    a = ap.parse_args()
    global CONTACT_SHIFT_M
    if a.contact_shift is not None:
        if abs(a.contact_shift) > 0.04:
            ap.error("--contact-shift within +-0.04 m")
        CONTACT_SHIFT_M = a.contact_shift
    for _, _, p in GRIDS[a.grid]:
        if p.get("v", 0) > 3.0 or p.get("press", 0) > 0.04:
            ap.error("v above 3 m/s or press above 4 cm")
    plan_cmd(a) if a.cmd == "plan" else run_cmd(a)


if __name__ == "__main__":
    main()
