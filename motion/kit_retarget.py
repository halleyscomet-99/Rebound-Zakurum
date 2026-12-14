"""Drum MIDI -> both OpenArm arms playing the DED-70 kit in MuJoCo -> the MIDI the robot actually produced.

Pipeline (hands only; kick / hi-hat pedal = accompaniment, not played)
  1. events + sticking: hand notes -> events (analysis/sticking.events), hand per note from a sticking (rule,
     planner with the robot transition limits, or given); each (hand, note) -> a DED-70 piece (kit_bimanual.CLASS_PIECE)
  2. drum-local stick-tip targets, per hand (the plan in the thesis notes):
        p_tip(t) = s(t) + h(t) n(t)
     s(t), n(t): the strike point / face normal of the current piece; between two hits the anchor moves to the
     next piece while the stick is up (minimum-jerk over the middle of the gap)
     h(t): height above the face. Each stroke: down to the face at the note time with the impact speed of its
     velocity (V_LO..V_HI m/s, linear in MIDI velocity: a DESIGN mapping, the same one reads the robot's hits back),
     `aim` below the face 15 ms later (the press), then up again; the apex between two hits is the larger of
       the velocity envelope   H(v) = H_LO + (H_HI - H_LO) v / 127   (capped by the time available) and
       the human profile       G_Z x (height of the generated human hand above its height at the hits)
     The human profile (Bi-LSTM, MIDI-conditioned, given this sticking) shapes WHEN the stick lifts and how high,
     i.e. the style; the anchor guarantees WHERE and WHEN it lands; after the press the reference only rises, so the
     rebound itself is left to the physics (stick hinge, head, arm impedance).
  3. trajectory optimisation per arm (scipy least squares at 120 Hz, as motion/retarget_mmip.py):
        tip -> p_tip (x w_hit at the note frames), stick elevation above the face -> ELEV (soft),
        posture, joint acceleration, joint-speed limit; joint ranges as bounds
  4. MuJoCo: both arms at once, MIT mode at 250 Hz with the real gains + inverse-dynamics feed-forward, torque
     limits; every stick contact with a head / cymbal is recorded (time, piece, peak force, impact speed), and every
     other collision (stick vs rack / other stick / arm, arm vs arm)
  5. robot MIDI: contacts -> notes (onset = contact start, merged within 30 ms per stick and piece; velocity from
     the measured impact speed through the inverse of the design mapping) -> compare with the input
        per piece: precision / recall / F1 within +-20 ms; timing error; velocity correlation

  python motion/kit_retarget.py --take 19_01_44 --t0 198 --dur 20 [--motion bilstm|none] [--sticking rule|planner|human]
Out: motion/out/kit/<tag>.{json,npz,mid} (+ _input.mid)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "motion"), str(ROOT / "analysis")]
import kit_bimanual as kb  # noqa: E402

OUT = ROOT / "motion/out/kit"
HZ = 120
CTRL_HZ = 250
SIDES = kb.SIDES
R_, L_ = 0, 1                       # sticking.py hand indices
SIDE_OF = {R_: "right", L_: "left"}
# The DED-70 module's trigger sensitivity / velocity curve is set so the robot's comfortable range spans MIDI 1..127
# (0.5..2.0 m/s made every MMIP note -- median velocity 124 -- a ~3 m/s planned stroke; 2026-11-29)
V_LO, V_HI = 0.4, 1.5               # impact speed (m/s) at MIDI velocity 0 / 127 (design mapping)
H_LO, H_HI = 0.01, 0.12             # minimum apex (m) at velocity 0 / 127
AIM = float(os.environ.get("KIT_AIM", 0.010))
# T2: local collision constraint against the SOURCE / passed-over pieces (ride_departure_diagnosis 2026-11-30: all 10
# D9 ride -> tom2 departures already collide in the PLAN, tip first, pivot ~0). One-sided: points along the stick
# (tip, -AVOID_PTS m) must stay >= AVOID_D above the face of the listed pieces while over their disk (+2 cm), only in
# the free phase between own hits (t_k + 40 ms ... t_k+1 - 30 ms), never when the next hit is on that piece.
AVOID = [p for p in os.environ.get("KIT_AVOID", "").split(",") if p]
AVOID_D = float(os.environ.get("KIT_AVOID_D", 0.015))
AVOID_PTS = (0.0, 0.1, 0.2)
# "h": height above the face plane while over the disk (T2; gives up 2 cm under the face -> a tip that slid past the
# rim was released); "d": true point-to-disk distance (cylinder of the piece's geom) at 5 points along the stick (T2b)
AVOID_MODE = os.environ.get("KIT_AVOID_MODE", "h")
# "u": over the disk footprint always the height above the top face (never released, never pushed underneath), outside
# it the distance to the rim (T2c; "d" pushed tips that had slid under the face further down and the shaft through it)
if AVOID_MODE in ("d", "u"):
    AVOID_PTS = (0.0, 0.05, 0.1, 0.15, 0.2)
W_AVOID = 300.0   # press: at most this far below the face 15 ms after the note (D series: KIT_AIM)


def aim_of(v):
    """Press depth after the impact: continues the descent at the impact speed (v x PRESS_S), at most AIM. A fixed
    10 mm press in 15 ms is itself 0.67 m/s, a floor under every soft stroke (calibration 2026-11-29: planned 0.25 m/s
    landed at 0.35-0.39)."""
    return min(AIM, max(float(v), 0.05) * PRESS_S)
PRESS_S = 0.015
# Dead strokes (opt-in, 2026-12-10, showcase): KIT_DEAD_HOLD="right:0.10" keeps that hand's tip pressed on the face
# this long after each hit (at most 35 % of the gap to the next one) before it rises; default none (E4 unchanged).
DEAD_HOLD = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("KIT_DEAD_HOLD", "").split(",") if ":" in kv}
CUR_SIDE = None
DEAD_DEPTH = float(os.environ.get("KIT_DEAD_DEPTH", 0.002))   # m below the face while held (pressing deeper chatters)


def dead_at(hits, k):
    """Hold time (s) after hit k: the side's KIT_DEAD_HOLD, or KIT_DEAD_HOLD "all:<s>" for hits flagged `dead`."""
    if "dead" in hits.columns:
        return DEAD_HOLD.get("all", DEAD_HOLD.get(CUR_SIDE, 0.0)) if bool(hits.dead.values[k]) else 0.0
    return DEAD_HOLD.get(CUR_SIDE, 0.0)
G_Z = 2.0                           # human hand height -> stick-tip height
TOL = 0.020                         # onset matching tolerance (s)


CAL_PATH = Path(os.environ["KIT_CAL"]) if os.environ.get("KIT_CAL") else ROOT / "sim/out/kit/calib.json"
CAL = json.load(open(CAL_PATH)) if CAL_PATH.exists() else None      # sim/kit_calibrate.py (None = uncompensated)
# KIT_CAL=<sim/out/kit/calib/<method>.json>: per-method, per-piece calibration (sim/calibrate_method.py, 2026-12-01)
CYMBALS = ("hihat", "crash", "ride")


def compensate(hits):
    """Feed-forward: plan each hit `lag` earlier and with the planned speed that yields the target speed."""
    if CAL is None:
        return hits.assign(t_plan=hits.t, v_plan=v_of(hits.vel))
    if CAL.get("kind") == "per_piece_isotonic":
        vt = v_of(hits.vel)
        vp, lag = np.empty(len(hits)), np.empty(len(hits))
        for i, (p, v) in enumerate(zip(hits.piece.values, np.atleast_1d(vt))):
            c = CAL["pieces"][p]
            vo, vpl = np.asarray(c["v_out"]), np.asarray(c["v_plan"])
            vo, idx = np.unique(vo, return_index=True)            # strictly increasing for the inverse
            vpl = vpl[idx]
            if len(vo) < 2:
                vp[i] = v
            elif v < vo[0]:
                vp[i] = vpl[0] + (v - vo[0]) * (vpl[1] - vpl[0]) / (vo[1] - vo[0])
            elif v > vo[-1]:
                vp[i] = vpl[-1] + (v - vo[-1]) * (vpl[-1] - vpl[-2]) / (vo[-1] - vo[-2])
            else:
                vp[i] = np.interp(v, vo, vpl)
            vp[i] = np.clip(vp[i], 0.1, 3.0)
            lag[i] = c["c"] + c["d"] * vp[i]
        return hits.assign(t_plan=hits.t - lag, v_plan=vp)
    kind = np.where(hits.piece.isin(CYMBALS), "cymbal", "pad")
    a = np.array([CAL[k]["a"] for k in kind])
    b = np.array([CAL[k]["b"] for k in kind])
    c = np.array([CAL[k]["c"] for k in kind])
    d = np.array([CAL[k]["d"] for k in kind])
    vp = np.clip((v_of(hits.vel) - a) / b, 0.1, 3.0)
    return hits.assign(t_plan=hits.t - (c + d * vp), v_plan=vp)


V_LO = float(os.environ.get("KIT_V_LO", V_LO))
V_GAMMA = float(os.environ.get("KIT_V_GAMMA", 1.0))     # MIDI velocity -> impact speed curve exponent (1 = linear); the drum module's curve is set to match
V_TOL = float(os.environ.get("KIT_V_TOL", 0.0))       # impact-speed interval: the optimiser may pick any speed within +-V_TOL of the target (0 = fixed)


def v_of(vel):
    return V_LO + (V_HI - V_LO) * (np.clip(np.asarray(vel, float), 0, 127) / 127) ** V_GAMMA


def vel_of(v):
    x = np.clip((np.asarray(v, float) - V_LO) / (V_HI - V_LO), 0, None)
    return np.clip(np.round(x ** (1 / V_GAMMA) * 127), 1, 127)


# ------------------------------------------------------------------ 1. notes -> hits per hand
def hand_hits(ev, assign):
    """ev: sticking.events; assign: per event {class: hand} -> DataFrame t, cls, piece, vel, hand (0 R / 1 L).
    Classes of 3+ class events without a hand are returned with hand -1 (unplayable, reported)."""
    rows = []
    for (t, cs, v), a in zip(ev, assign):
        for c in cs:
            rows.append(dict(t=t, cls=c, piece=kb.CLASS_PIECE[c], vel=v, hand=a.get(c, -1)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. drum-local targets
def _hermite(s, p0, m0, p1, m1):
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def _mj(s):
    s = np.clip(s, 0, 1)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def height_profile(tt, hits, human_h=None, rest_h=0.12):
    """h(t) for one hand. hits: rows (t, vel) sorted. human_h: same-length array (m above the face, already scaled)
    or None. Returns h, apex per stroke."""
    h = np.full(len(tt), rest_h)
    ts, vs = hits.t.values, hits.vel.values
    vp = hits.v_plan.values if "v_plan" in hits else v_of(vs)
    apex = []
    for k in range(len(ts)):
        t1, v1 = ts[k], vp[k]
        t0 = ts[k - 1] + PRESS_S if k else t1 - 0.6
        gap = t1 - t0
        Hv = H_LO + (H_HI - H_LO) * vs[k] / 127
        # descent time ~ 45 % of the gap; the apex must allow the impact speed: H >= v tau / 3 (monotone Hermite)
        tau = min(0.45 * gap, 0.25)
        H = max(Hv, v1 * tau / 2.5)
        H = min(H, max(0.03, 0.5 * gap))                   # fast notes: small (wrist) strokes, as humans do
        sel_h = (tt > t0) & (tt < t1 - tau)
        if human_h is not None and sel_h.any():
            H = max(H, float(np.max(human_h[sel_h])))
        t_ap = t1 - tau
        # rise: from -AIM (the press) at t0 to the apex at t_ap (min-jerk); descent: Hermite to 0 with slope -v
        rise = (tt > t0) & (tt <= t_ap)
        if k == 0:
            h[rise] = rest_h + (H - rest_h) * _mj((tt[rise] - t0) / max(t_ap - t0, 1e-3))
        else:
            base = -aim_of(vp[k - 1])
            shape = _mj((tt[rise] - t0) / max(t_ap - t0, 1e-3))
            if human_h is not None:                         # the human's own timing of the lift, bounded by the stroke
                hh = np.clip(human_h[rise] / max(H, 1e-3), 0, 1)
                shape = np.clip(0.5 * shape + 0.5 * hh, 0, 1)
                shape[-1] = 1.0
            h[rise] = base + (H - base) * shape
        dn = (tt > t_ap) & (tt <= t1)
        s = (tt[dn] - t_ap) / tau
        h[dn] = _hermite(s, H, 0.0, 0.0, -v1 * tau)
        pr = (tt > t1) & (tt <= t1 + PRESS_S)
        dmax = DEAD_DEPTH if dead_at(hits, k) > 0 else aim_of(v1)
        h[pr] = -min(aim_of(v1), dmax) * (tt[pr] - t1) / PRESS_S
        apex.append(H)
    if len(ts):
        last = tt > ts[-1] + PRESS_S
        h[last] = -aim_of(vp[-1]) + (rest_h + aim_of(vp[-1])) * _mj((tt[last] - ts[-1] - PRESS_S) / 0.4)
    return h, np.array(apex)


RETARGET = "pd"   # "rule": the original rule profile (human only raises H); "expressive": see below;
#                   "pd": proximal-distal -- expressive stick-tip profile, held tightly only around each stroke's
#                   descent + impact, while the TCP (the grip point = the human's hand) follows the generated hand
#                   height 1:1; the wrist supplies the rest of the stick's travel (as a drummer's wrist / fingers do:
#                   MMIP hands lift ~9 mm on strokes the stick plays at velocity ~120)
G_HAND = float(os.environ.get("KIT_G_HAND", 1.0))          # human hand height -> TCP height
# opt-in (2026-12-10, real-feasible plans): cap the tip apex above the face and the hand lift above the hit height (m);
# the 56 bpm practice plan lifted the right hand ~50 cm between backbeats and folded the stick into the torso
H_MAX = float(os.environ.get("KIT_H_MAX", "inf"))
HAND_MAX = float(os.environ.get("KIT_HAND_MAX", "inf"))
W_TCP = float(os.environ.get("KIT_W_TCP", 30.0))          # weight of the TCP height target (tip weight 100)
TIP_FREE = float(os.environ.get("KIT_TIP_FREE", 0.1))        # tip / elevation weight multiplier away from the descents
PD_TCP_OFF_DESCENT = bool(int(os.environ.get("KIT_TCP_OFF_DESC", 0)))
PD_CLEAR = bool(int(os.environ.get("KIT_PD_CLEAR", 0)))   # clearance on/off (did not help in the first tests)
H_CLEAR = 0.015       # m: pd free-phase clearance of the tip above the face
W_CLEAR = 300.0       # weight of the clearance residual (per m)
ELEV_AT_HITS = True   # pd: hold the stick elevation only at the impacts (False: over the whole descent)
TAU_MIN = float(os.environ.get("KIT_TAU_MIN", 0.05))               # s: shortest descent (apex -> impact) the arm can execute


def height_profile_expressive(tt, hits, human_h, rest_h=0.12):
    """Expressiveness-preserving h(t) (2026-11-29 transfer analysis: the rule profile -- apex >= the velocity rule,
    descent at a fixed 45 % of the gap, human only raising H -- cut the human's big/small contrast from ~16 to ~4
    and moved the apex late). Per stroke k (hit k-1 -> hit k):
      apex height  H = the generated hand's lift x G_Z, raised only to the PHYSICAL floor (a monotone descent that
                   reaches v_plan needs H >= v tau / 2.5) and capped at max(0.03, 0.6 gap)
      apex time    the generated hand's own apex, kept >= TAU_MIN before the hit
      rise shape   the generated hand's normalised profile (press -> apex); descent Hermite to the impact speed
    Falls back to the rule profile where the model gives no lift."""
    if human_h is None:
        return height_profile(tt, hits, None, rest_h)
    h = np.full(len(tt), rest_h)
    ts, vs = hits.t.values, hits.vel.values
    vp = hits.v_plan.values if "v_plan" in hits else v_of(vs)
    vp = np.array(vp, float)                      # a copy: the interval below edits it
    apex, taps, floor_on = [], [], []
    tmin_sel = 0.03 if TAU_MODE == "dyn" else TAU_MIN
    types = stroke_types(tt, ts, human_h) if TAU_MODE == "type" else None
    for k in range(len(ts)):
        t1, v1 = ts[k], vp[k]
        t0 = ts[k - 1] + PRESS_S if k else t1 - 0.6
        if k and dead_at(hits, k - 1) > 0:               # dead stroke: stay pressed, then rise
            hold = min(dead_at(hits, k - 1), 0.35 * (t1 - ts[k - 1]))
            h[(tt > t0) & (tt <= t0 + hold)] = -min(aim_of(vp[k - 1]), DEAD_DEPTH)   # resting ON the face
            t0 += hold
        gap = t1 - t0
        tmin_k = TAU_TYPE[types[k]] if types is not None else TAU_MIN
        sel = (tt > t0) & (tt < t1 - (tmin_sel if TAU_MODE == "dyn" else tmin_k))
        if k == 0 or not sel.any() or human_h[sel].max() < 1e-3:
            tau = min(0.45 * gap, 0.25)
            H = max(H_LO + (H_HI - H_LO) * vs[k] / 127, v1 * tau / H_FLOOR_K)
            t_ap = t1 - tau
            hh = None
        else:
            i = int(np.argmax(np.where(sel, human_h, -1)))
            Hh = float(human_h[i])
            if TAU_MODE == "dyn":
                # dynamics-aware temporal retargeting: keep the human's apex time unless the robot needs a longer
                # descent for this apex height and impact speed (stroke feasibility map: T_min ~ 1.2 H / v, >= 50 ms);
                # if the gap cannot hold that, lower the preparation height instead
                need = max(0.05, TDYN_K * max(Hh, v1 * 0.05 / H_FLOOR_K) / max(v1, 0.1))
                latest = t0 + 0.3 * (t1 - t0)
                t_ap = min(float(tt[i]), t1 - need)
                if t_ap < latest:
                    t_ap = latest
                    Hh = min(Hh, max(v1 * (t1 - t_ap) / TDYN_K, 0.006))
            else:
                t_ap = float(np.clip(tt[i], t0 + 0.3 * (t1 - tmin_k - t0), t1 - tmin_k))
            tau = t1 - t_ap
            if V_TOL > 0:              # the speed the human's own lift + descent time imply, kept within the interval
                v1 = float(np.clip(2.5 * float(human_h[i]) / tau, v1 * (1 - V_TOL), v1 * (1 + V_TOL)))
                vp[k] = v1
            H = max(Hh, v1 * tau / H_FLOOR_K, 0.006)
            floor_on.append(bool(v1 * tau / H_FLOOR_K > Hh))
            hh = human_h
        H = min(H, max(0.03, 0.6 * gap, v1 * tau / H_FLOOR_K))
        H = min(H, max(H_MAX, v1 * tau / H_FLOOR_K))       # opt-in apex cap (KIT_H_MAX; default inf)
        taps.append(t_ap)
        rise = (tt > t0) & (tt <= t_ap)
        mj = _mj((tt[rise] - t0) / max(t_ap - t0, 1e-3))
        if k == 0:
            h[rise] = rest_h + (H - rest_h) * mj
        else:
            shape = mj if hh is None else np.clip(0.7 * np.clip(hh[rise] / max(hh[rise].max(), 1e-4), 0, 1) + 0.3 * mj, 0, 1)
            if len(shape):
                shape[-1] = 1.0
            a0 = min(aim_of(vp[k - 1]), DEAD_DEPTH) if dead_at(hits, k - 1) > 0 else aim_of(vp[k - 1])
            h[rise] = -a0 + (H + a0) * shape
            if RELEASE > 0:
                # reference release: back at the face within RELEASE s after the press, whatever the human shape
                # (D4 re-contacts 70-150 ms after the hit with the reference still ~19 mm into the face)
                floor_ = -a0 * np.clip(1 - (tt[rise] - t0) / RELEASE, 0, 1)
                h[rise] = np.maximum(h[rise], np.minimum(floor_, H))
        dn = (tt > t_ap) & (tt <= t1)
        h[dn] = _hermite((tt[dn] - t_ap) / tau, H, 0.0, 0.0, -v1 * tau)
        pr = (tt > t1) & (tt <= t1 + PRESS_S)
        dmax = DEAD_DEPTH if dead_at(hits, k) > 0 else aim_of(v1)
        h[pr] = -min(aim_of(v1), dmax) * (tt[pr] - t1) / PRESS_S
        apex.append(H)
    if len(ts):
        last = tt > ts[-1] + PRESS_S
        h[last] = -aim_of(vp[-1]) + (rest_h + aim_of(vp[-1])) * _mj((tt[last] - ts[-1] - PRESS_S) / 0.4)
    LAST_PROFILE["t_ap"] = np.array(taps)
    LAST_PROFILE["floor_on"] = np.array(floor_on)
    return h, np.array(apex)


LAST_PROFILE = {}


def _vec7(name, default=1.0):
    v = os.environ.get(name)
    if v is None:
        return np.full(7, default)
    v = [float(x) for x in v.split(",")]
    return np.full(7, v[0]) if len(v) == 1 else np.array(v)


# optimiser-objective ablation hooks (analysis/objective_ablation.py); the defaults reproduce the planner as it was
H_FLOOR_K = float(os.environ.get("KIT_H_FLOOR_K", 2.5))   # tip apex floor H >= v tau / K (the heuristic floor)
WPOST_J = _vec7("KIT_WPOST_J")                            # per-joint multiplier of the posture prior
WACC_J = _vec7("KIT_WACC_J")                              # per-joint multiplier of the acceleration penalty
ELEV_TRACK = float(os.environ.get("KIT_ELEV_TRACK", 0))   # >0: explicit stick-elevation TRAJECTORY target, this weight
RELEASE = float(os.environ.get("KIT_RELEASE", 0))          # >0: the reference returns to the face this long after the press
PIVOT_AWARE = os.environ.get("KIT_PIVOT_AWARE", "")       # "v": impact speed = rigid + predicted pivot share (P3a)
PIVOT_STAB = float(os.environ.get("KIT_PIVOT_STAB", 0))    # >0: weight of the predicted pivot rate at the impacts (P2)
PIVOT_WIN = float(os.environ.get("KIT_PIVOT_WIN", 0.15))   # s of arm motion before each hit driving the prediction
PIVOT_DT = float(os.environ.get("KIT_PIVOT_DT", 0.004))     # predicted contact = planned hit + this (sim: median 4.3 ms)
PIVOT_DTF = float(os.environ.get("KIT_PIVOT_DTF", 0.002))   # integration grid of the pivot prediction (s)
_OPS = {}


def pivot_ops(N, dt, i, delta, win, dtf, margin=12):
    """Linear operators of the executor's trajectory (CubicSpline through uniform knots, not-a-knot) on the grid
    t_c - win ... t_c (t_c = i dt + delta): q = S0 Q[ks], qd = S1 Q[ks], qdd = S2 Q[ks]. Local knots ks (margin
    knots beyond the window on both sides: the spline's dependence on a knot decays ~0.27 per knot)."""
    tc = i * dt + delta
    tf = np.arange(tc - win, tc + 1e-9, dtf)[1:]
    lo = max(int(np.floor(tf[0] / dt)) - margin, 0)
    hi = min(int(np.ceil(tc / dt)) + margin, N - 1)
    keyc = (hi - lo, round((tf[0] - lo * dt) * 1e6), round(dtf * 1e6), len(tf), lo == 0, hi == N - 1)
    ks = np.arange(lo, hi + 1)
    if keyc not in _OPS:
        sp = CubicSpline(ks * dt - lo * dt, np.eye(len(ks)), axis=0)
        x = tf - lo * dt
        _OPS[keyc] = (sp(x), sp(x, 1), sp(x, 2))
    return (ks,) + _OPS[keyc]
EXIT_H = float(os.environ.get("KIT_EXIT_H", 0))           # >0: source-drum departure waypoints on drum changes (m)
TCP_DESC_W = os.environ.get("KIT_TCP_DESC_W")             # pd: TCP target weight multiplier in the descents (None: KIT_TCP_OFF_DESC)
WACC_DESC_J = _vec7("KIT_WACC_DESC_J")                    # per-joint acceleration multiplier IN the descents (x WACC_J)
TAU_MODE = os.environ.get("KIT_TAU_MODE", "fixed")   # fixed (TAU_MIN) | type (per inferred stroke type) | dyn
TAU_TYPE = dict(Tap=0.06, Up=0.06, Down=0.10, Full=0.12)   # D: from MMIP medians of t_down (0.11 / 0.12 / 0.16 / 0.19)
TDYN_K = float(os.environ.get("KIT_TDYN_K", 1.2))     # E: T_min = TDYN_K x H / v (sim/stroke_feasibility.py)


def stroke_types(tt, ts, human_h):
    """Full / Down / Tap / Up per hit from the generated lift before and after it (vs this hand's median lift)."""
    pre = np.array([human_h[(tt > ts[k - 1]) & (tt <= ts[k])].max() if k and ((tt > ts[k - 1]) & (tt <= ts[k])).any()
                    else 0.0 for k in range(len(ts))])
    post = np.r_[pre[1:], 0.0]
    thr = np.median(pre[1:]) if len(pre) > 1 else 0.0
    hp, hq = pre > thr, post > thr
    return np.select([hp & hq, hp & ~hq, ~hp & ~hq], ["Full", "Down", "Tap"], "Up")


def pd_weights(kit, side, tt, hits, qn_piece, hand_h):
    """Per-frame tip / elevation weight multipliers (1 over [hit - descent, hit + 20 ms], TIP_FREE elsewhere) and the
    TCP height target: the TCP height of the piece's IK pose at each hit (interpolated) + G_HAND x hand height."""
    m, d = kit.m, mujoco.MjData(kit.m)
    zc = {}
    for p, q in qn_piece.items():
        d.qpos[kit.qi[side]] = q
        mujoco.mj_kinematics(m, d)
        zc[p] = d.xpos[kit.tcp[side]][2]
    ts = hits.t.values
    scale = np.full(len(tt), TIP_FREE)
    taps = LAST_PROFILE.get("t_ap")
    for k, t1 in enumerate(ts):
        gap = t1 - ts[k - 1] if k else 0.6
        start = taps[k] if taps is not None and len(taps) == len(ts) else t1 - max(TAU_MIN, min(0.4 * gap, 0.25))
        scale[(tt >= start) & (tt <= t1 + 0.02)] = 1.0
    scale[tt < ts[0]] = 1.0
    scale[tt > ts[-1] + 0.02] = 1.0
    ref = np.interp(tt, ts, [zc[p] for p in hits.piece]) + np.minimum(G_HAND * np.clip(hand_h, 0, None), HAND_MAX)
    wt = np.where((tt >= ts[0]) & (tt <= ts[-1]), W_TCP, 0.0)
    if TCP_DESC_W is not None:        # a weaker human pull in the descents
        wt = np.where(scale >= 1.0, wt * float(TCP_DESC_W), wt)
    elif PD_TCP_OFF_DESCENT:          # the descent + impact belong to the distal target: no proximal pull there
        wt = np.where(scale >= 1.0, 0.0, wt)
    # stick elevation only AT the impacts (+-8 ms): a fixed elevation through the descent forbids the wrist stroke --
    # the stick's angle change IS the distal part of the stroke (rt ablation 2026-11-29: TCP contrast 6 vs hand 16)
    el = np.full(len(tt), TIP_FREE if ELEV_AT_HITS else 1.0)
    if ELEV_AT_HITS:
        for t1 in ts:
            el[np.abs(tt - t1) <= 0.008] = 1.0
        el[tt < ts[0]] = el[tt > ts[-1] + 0.02] = 1.0
    else:
        el = scale
    # clearance in the free phase: the weakly held tip may not sink onto the face between the strokes
    # (pd V1 2026-11-29: 31 extra notes on 77, 60-300 ms after a hit, mostly the tilted ride)
    clear = np.where(scale < 1.0, H_CLEAR, 0.0)
    desc = (scale >= 1.0) & (tt >= ts[0]) & (tt <= ts[-1] + 0.02)
    acc_scale = np.where(desc[:, None], WACC_DESC_J, 1.0)
    return dict(tip_scale=scale, elev_scale=el, tcp_ref=ref, w_tcp=wt, clear=clear, acc_scale=acc_scale)


def departure_waypoints(kit, side, tt, hits, P, tip_scale):
    """C1 (collision-aware planning, cheap control): on every drum CHANGE k -> k+1, the tip leaves the piece it just
    struck along THAT piece's normal (not the interpolated anchor's): EXIT_H / 2 above its strike point at t_k + 40 ms
    and EXIT_H at t_k + 35 % of the gap, each held +-1 frame with the full tip weight. Edits P / tip_scale in place."""
    ts, pcs = hits.t.values, hits.piece.values
    n = 0
    for k in range(len(ts) - 1):
        if pcs[k] == pcs[k + 1]:
            continue
        tg = kit.target(pcs[k], side)
        p0, nrm = np.asarray(tg["point"]), np.asarray(tg["normal"])
        gap = ts[k + 1] - ts[k]
        for dt_, hh in ((0.04, 0.5 * EXIT_H), (0.35 * gap, EXIT_H)):
            if dt_ >= 0.6 * gap:
                continue
            i = int(round((ts[k] + dt_ - tt[0]) * HZ))
            for j in range(max(i - 1, 0), min(i + 2, len(tt))):
                P[j] = p0 + (hh + kb.STICK_R) * nrm
                tip_scale[j] = 1.0
            n += 1
    return n


def _schedule(tt, ts):
    """Per frame: index k of the hit being left and the min-jerk weight (0 -> 1) toward hit k + 1 (10 ... 85 % of the gap)."""
    k = np.clip(np.searchsorted(ts, tt, side="right") - 1, 0, len(ts) - 1)
    w = np.zeros(len(tt))
    for i in range(len(ts) - 1):
        sel = (tt > ts[i]) & (tt <= ts[i + 1])
        a, b = ts[i] + 0.1 * (ts[i + 1] - ts[i]), ts[i] + 0.85 * (ts[i + 1] - ts[i])
        w[sel] = _mj((tt[sel] - a) / max(b - a, 1e-3))
    return k, w


def posture(tt, hits, qn_piece):
    """Posture prior: the IK pose of the piece being played, blended to the next one on the anchor's schedule
    (a smooth prior; a prior that jumps between the two IK poses makes the optimiser produce jerky joint paths)."""
    Qp = np.array([qn_piece[p] for p in hits.piece])
    k, w = _schedule(tt, hits.t.values)
    k1 = np.minimum(k + 1, len(Qp) - 1)
    return (1 - w)[:, None] * Qp[k] + w[:, None] * Qp[k1]


def anchors(tt, hits, kit, side=None):
    """Strike point s(t) and face normal n(t): at each hit its piece; moves to the next piece over the middle of
    the gap (10 % ... 85 %) while the stick is up."""
    P = np.array([kit.target(p, side)["point"] for p in hits.piece])
    N = np.array([kit.target(p, side)["normal"] for p in hits.piece])
    S, Nn = np.repeat(P[:1], len(tt), 0), np.repeat(N[:1], len(tt), 0)
    ts = hits.t.values
    for k in range(1, len(ts)):
        a, b = ts[k - 1] + 0.1 * (ts[k] - ts[k - 1]), ts[k - 1] + 0.85 * (ts[k] - ts[k - 1])
        sel = tt > ts[k - 1]
        w = _mj((tt[sel] - a) / max(b - a, 1e-3))[:, None]
        S[sel] = (1 - w) * P[k - 1] + w * P[k]
        Nn[sel] = (1 - w) * N[k - 1] + w * N[k]
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    return S, Nn


# ------------------------------------------------------------------ 3. trajectory optimisation
class Problem:
    def __init__(self, kit, side, P_tip, Nn, hit_idx, w, q_nom, tip_scale=None, elev_scale=None, tcp_ref=None,
                 w_tcp=None, hit_v=None, v_tol=0.0, S=None, clear=None, sin_e=None, acc_scale=None, avoid=None):
        """tip_scale / elev_scale: per-frame multipliers of the tip / elevation weights; tcp_ref [N] + w_tcp [N]:
        a soft target of the TCP (grip point) height (the proximal-distal retargeting)."""
        self.kit, self.side, self.m = kit, side, kit.m
        self.d = mujoco.MjData(kit.m)
        self.qi, self.vi = kit.qi[side], kit.vi[side]
        self.P, self.Nn, self.w, self.q_nom = P_tip, Nn, w, q_nom
        self.N = len(P_tip)
        self.w_tip = np.full(self.N, w["tip"]) * (1.0 if tip_scale is None else tip_scale)
        self.w_tip[hit_idx] = w["tip"] * w["hit"]
        self.w_el = w["elev"] * (np.ones(self.N) if elev_scale is None else elev_scale)
        self.tcp_ref, self.w_tcp = tcp_ref, w_tcp
        # distal target: the stick tip's speed INTO the face at each hit (central difference), within +-v_tol x v
        self.hit_idx = np.clip(np.asarray(hit_idx), 1, self.N - 2)
        self.hit_v, self.v_tol = (None if hit_v is None else np.asarray(hit_v, float)), v_tol
        # clearance: where clear[t] > 0 the tip must stay >= clear[t] above the face (one-sided; the free phase of pd)
        self.S, self.clear = S, clear
        self.avoid = avoid or []          # [(mask [N], top, normal, radius)]
        self.sin_e = np.sin(np.radians(kb.ELEV)) if sin_e is None else sin_e
        self.piv = None
        if (PIVOT_AWARE or PIVOT_STAB > 0) and self.hit_v is not None:
            gj = self.m.joint(f"grip_{side}").id
            self.piv = dict(pa=self.m.jnt_qposadr[gj], pv=self.m.jnt_dofadr[gj], d=mujoco.MjData(self.m),
                            W=max(int(round(PIVOT_WIN * HZ)), 2))
        # per (frame, joint) acceleration weight: WACC_J everywhere x acc_scale (phase-dependent, e.g. descents)
        self.wacc = np.tile(WACC_J, (self.N - 2, 1)) * (1.0 if acc_scale is None else acc_scale[1:-1])
        self.dt = 1 / HZ

    def _fk(self, q):
        m, d, kit, s = self.m, self.d, self.kit, self.side
        N = self.N
        tip, u = np.empty((N, 3)), np.empty((N, 3))
        Jt, Jr = np.empty((N, 3, 7)), np.empty((N, 3, 7))
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        jc = np.zeros((3, m.nv))
        self.tcpz, self.Jc = np.empty(N), np.empty((N, 7))
        self.Jpiv = np.zeros((N, 3))
        for t in range(N):
            d.qpos[self.qi] = q[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            tip[t] = d.site_xpos[kit.tip[s]]
            u[t] = kit.stick_u(d, s)
            mujoco.mj_jacSite(m, d, jp, None, kit.tip[s])
            mujoco.mj_jacBody(m, d, jc, jr, kit.tcp[s])
            Jt[t], Jr[t] = jp[:, self.vi], jr[:, self.vi]
            self.tcpz[t], self.Jc[t] = d.xpos[kit.tcp[s]][2], jc[2, self.vi]
            if self.piv is not None:
                self.Jpiv[t] = jp[:, self.piv["pv"]]
        return tip, u, Jt, Jr

    def residuals(self, x, jac=False):
        N, w, dt = self.N, self.w, self.dt
        q = x.reshape(N, 7)
        self._q = q
        tip, u, Jt, Jr = self._fk(q)
        el = -(u * self.Nn).sum(1) - self.sin_e
        r = np.concatenate([(self.w_tip[:, None] * (tip - self.P)).ravel(), self.w_el * el,
                            (w["post"] * kb_wpost() * (q - self.q_nom)).ravel(),
                            (w["acc"] * self.wacc * (q[2:] - 2 * q[1:-1] + q[:-2]) / dt ** 2).ravel(),
                            (w["vel"] * np.maximum(np.abs((q[1:] - q[:-1]) / dt) - kb.VMAX, 0)).ravel()]
                           + ([self.w_tcp * (self.tcpz - self.tcp_ref)] if self.tcp_ref is not None else [])
                           + ([self._vres(tip)[0]] if self.hit_v is not None else [])
                           + ([self._cres(tip)[0]] if self.clear is not None else [])
                           + ([self._ares(tip, u)[0]] if self.avoid else [])
                           + ([PIVOT_STAB * self._pivot(q)["om"]] if self.piv is not None and PIVOT_STAB > 0 else []))
        if not jac:
            return r
        idx = np.arange(N * 7).reshape(N, 7)
        rows3 = np.arange(N * 3).reshape(N, 3)
        R3, C3 = np.repeat(rows3[:, :, None], 7, 2), np.repeat(idx[:, None, :], 3, 1)
        blocks = [sparse.coo_matrix(((self.w_tip[:, None, None] * Jt).ravel(), (R3.ravel(), C3.ravel())),
                                    shape=(N * 3, N * 7))]
        du = np.cross(np.transpose(Jr, (0, 2, 1)), u[:, None, :])            # [N, 7, 3]: omega_j x u
        de = -(du * self.Nn[:, None, :]).sum(2) * self.w_el[:, None]          # [N, 7]
        blocks.append(sparse.coo_matrix((de.ravel(), (np.repeat(np.arange(N), 7), idx.ravel())), shape=(N, N * 7)))
        blocks.append(sparse.diags(np.tile(w["post"] * kb_wpost(), N)).tocoo())
        ra, ca = np.arange((N - 2) * 7), idx[1:-1].ravel()
        s = (w["acc"] * self.wacc / dt ** 2).ravel()
        blocks.append(sparse.coo_matrix((np.r_[s, -2 * s, s],
                                         (np.r_[ra, ra, ra], np.r_[ca - 7, ca, ca + 7])), shape=((N - 2) * 7, N * 7)))
        vel = (q[1:] - q[:-1]) / dt
        over = np.maximum(np.abs(vel) - kb.VMAX, 0)
        rv, cv = np.arange((N - 1) * 7), idx[:-1].ravel()
        g = (w["vel"] / dt) * np.sign(vel).ravel() * (over.ravel() > 0)
        blocks.append(sparse.coo_matrix((np.r_[g, -g], (np.r_[rv, rv], np.r_[cv + 7, cv])), shape=((N - 1) * 7, N * 7)))
        if self.tcp_ref is not None:
            blocks.append(sparse.coo_matrix(((self.w_tcp[:, None] * self.Jc).ravel(),
                                             (np.repeat(np.arange(N), 7), idx.ravel())), shape=(N, N * 7)))
        if self.hit_v is not None:
            _, g = self._vres(tip)
            vals, rr, cc = [], [], []
            for r_, (i, gi) in enumerate(zip(self.hit_idx, g)):
                n = self.Nn[i]
                for j, sgn in ((i + 1, 1.0), (i - 1, -1.0)):
                    vals.append(gi * sgn * (-(n @ Jt[j])) / (2 * dt))
                    rr.append(np.full(7, r_))
                    cc.append(idx[j])
            if self.piv is not None and PIVOT_AWARE == "v":
                P_ = self._pivot(q)
                for r_, gi in enumerate(g):
                    for j, coef in P_["dom"][r_]:
                        vals.append(gi * P_["jn"][r_] * coef)
                        rr.append(np.full(7, r_))
                        cc.append(idx[j])
            blocks.append(sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rr), np.concatenate(cc))),
                                            shape=(len(self.hit_idx), N * 7)))
        if self.clear is not None:
            _, act = self._cres(tip)
            g = -W_CLEAR * act[:, None] * np.einsum("tk,tkj->tj", self.Nn, Jt)
            blocks.append(sparse.coo_matrix((g.ravel(), (np.repeat(np.arange(N), 7), idx.ravel())), shape=(N, N * 7)))
        if self.avoid:
            _, act = self._ares(tip, u)                    # [A, P, N] (x direction of the distance gradient)
            for a in range(len(self.avoid)):
                for pi_, off in enumerate(AVOID_PTS):
                    # x = tip - off u: d(e.x)/dq_j = e.Jt_j - off e.(omega_j x u); e = the distance direction
                    e = self._adir[a][pi_]
                    g = -W_AVOID * act[a, pi_][:, None] * (np.einsum("tkj,tk->tj", Jt, e) - off * np.einsum("tjk,tk->tj", du, e))
                    blocks.append(sparse.coo_matrix((g.ravel(), (np.repeat(np.arange(N), 7), idx.ravel())),
                                                    shape=(N, N * 7)))
        if self.piv is not None and PIVOT_STAB > 0:
            P_ = self._pivot(q)
            vals, rr, cc = [], [], []
            for r_ in range(len(self.hit_idx)):
                for j, coef in P_["dom"][r_]:
                    vals.append(PIVOT_STAB * coef)
                    rr.append(np.full(7, r_))
                    cc.append(idx[j])
            blocks.append(sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rr), np.concatenate(cc))),
                                            shape=(len(self.hit_idx), N * 7)))
        return sparse.vstack(blocks).tocsr()

    def _ares(self, tip, u):
        """Local avoidance: per piece, per stick point, (d_safe - height above the face) where active (over the disk,
        above the cymbal's underside, in the masked free phase, closer than d_safe)."""
        R, A = [], np.zeros((len(self.avoid), len(AVOID_PTS), self.N))
        self._adir = []
        for a, (mask, top, n, rad, ctr, half) in enumerate(self.avoid):
            dirs = []
            for pi_, off in enumerate(AVOID_PTS):
                x = tip - off * u
                if AVOID_MODE in ("d", "u"):
                    v = x - ctr
                    ax = v @ n
                    radial = v - ax[:, None] * n
                    rho = np.linalg.norm(radial, axis=1)
                    er = radial / np.maximum(rho, 1e-9)[:, None]
                    cpt = ctr + np.minimum(rho, rad)[:, None] * er + np.clip(ax, -half, half)[:, None] * n
                    dv = x - cpt
                    dist = np.linalg.norm(dv, axis=1)
                    inside = dist < 1e-9                                  # in the disk: escape through the nearer face
                    e = np.where(inside[:, None], np.sign(ax + 1e-12)[:, None] * n, dv / np.maximum(dist, 1e-9)[:, None])
                    h = np.where(inside, -(half - np.abs(ax)), dist) - kb.STICK_R
                    if AVOID_MODE == "u":
                        over = rho < rad
                        e = np.where(over[:, None], n[None], e)
                        h = np.where(over, ax - half - kb.STICK_R, h)
                    act = mask & (h < AVOID_D)
                else:
                    v = x - top
                    h = v @ n - kb.STICK_R
                    rr = np.linalg.norm(v - (v @ n)[:, None] * n, axis=1)
                    act = mask & (rr < rad + 0.02) & (h < AVOID_D) & (h > -0.02)
                    e = np.repeat(n[None], self.N, 0)
                dirs.append(e)
                A[a, pi_] = act
                R.append(W_AVOID * act * (AVOID_D - h))
            self._adir.append(dirs)
        return np.concatenate(R), A

    def _cres(self, tip):
        h = ((tip - self.S) * self.Nn).sum(1) - kb.STICK_R
        act = ((self.clear > 0) & (h < self.clear)).astype(float)
        return W_CLEAR * act * (self.clear - h), act

    def _pivot(self, q):
        """Passive-pivot prediction at each hit (P2 / P3a). Second-order pivot I th'' + b th' + k th = u driven by
        the arm, u = -(M[p, arm] qdd + bias_p - gravcomp_p), from rest PIVOT_WIN before the predicted contact
        t_c = t_hit + PIVOT_DT. The arm motion is the SAME continuous trajectory the executor follows (CubicSpline
        through the 120 Hz knots, not-a-knot; kit_retarget.simulate): q, qd, qdd on a PIVOT_DTF grid are linear
        operators of the local knots (pivot_ops). Zero-order hold on that grid; M row, bias and I frozen at the
        current iterate -> om(t_c) = sum_n c_n u_n, linear in the knots through qdd. dom: per hit, (knot frame,
        d om / d q_knot [7]); jn: d(tip speed into the face) / d om at the hit."""
        key = q.tobytes()
        if getattr(self, "_pkey", None) == key:
            return self._pval
        from scipy.linalg import expm
        P, m = self.piv, self.m
        d, pa, pv = P["d"], P["pa"], P["pv"]
        k, b = kb.PIVOT[0], kb.PIVOT[1]
        if "ops" not in P:
            P["ops"] = [pivot_ops(self.N, self.dt, i, PIVOT_DT, PIVOT_WIN, PIVOT_DTF) for i in self.hit_idx]
        e = np.zeros(m.nv)
        e[pv] = 1.0
        col = np.zeros(m.nv)
        om, th, jn, dom = [], [], [], []
        for i, (ks, S0, S1, S2) in zip(self.hit_idx, P["ops"]):
            Ql = q[ks]
            Qf, Qd, Qdd = S0 @ Ql, S1 @ Ql, S2 @ Ql
            M_, U_ = np.empty((len(Qf), 7)), np.empty(len(Qf))
            for n in range(len(Qf)):
                d.qpos[:] = 0
                d.qvel[:] = 0
                d.qpos[self.qi] = Qf[n]
                d.qvel[self.vi] = Qd[n]
                mujoco.mj_forward(m, d)
                mujoco.mj_mulM(m, d, col, e)
                M_[n] = col[self.vi]
                U_[n] = -(col[self.vi] @ Qdd[n] + d.qfrc_bias[pv] - d.qfrc_gravcomp[pv])
            In = col[pv]
            A = np.array([[0.0, 1.0], [-k / In, -b / In]])
            Ad = expm(A * PIVOT_DTF)
            Bd = np.linalg.solve(A, (Ad - np.eye(2))) @ np.array([0.0, 1.0 / In])
            c = np.zeros((len(Qf), 2))                     # the sample AT t_c does not act before t_c
            G = Bd.copy()
            for n in range(len(Qf) - 2, -1, -1):
                c[n] = G
                G = Ad @ G
            x = c.T @ U_
            # d om / d knot = - sum_n c_n[1] S2[n, knot] M_n
            Gk = -(S2 * c[:, 1:2]).T @ M_                  # [knots, 7]
            th.append(x[0])
            om.append(x[1])
            jn.append(float(-(self.Nn[i] @ self.Jpiv[i])))
            dom.append(list(zip(ks, Gk)))
        self._pkey, self._pval = key, dict(om=np.array(om), th=np.array(th), jn=np.array(jn), dom=dom)
        return self._pval

    def _vres(self, tip):
        """Impact-speed residual outside its band (+-v_tol x v) and its derivative factor (w x sign, 0 inside).
        P3a (PIVOT_AWARE == "v"): the speed is the rigid stick's + the predicted pivot share."""
        i = self.hit_idx
        v = -((tip[i + 1] - tip[i - 1]) * self.Nn[i]).sum(1) / (2 * self.dt)       # speed into the face
        if self.piv is not None and PIVOT_AWARE == "v":
            P_ = self._pivot(self._q)
            v = v + P_["jn"] * P_["om"]
        e = v - self.hit_v
        band = self.v_tol * self.hit_v
        over = np.sign(e) * np.maximum(np.abs(e) - band, 0)
        g = self.w["v_hit"] * (np.abs(e) > band).astype(float)        # d(over)/de = 1 outside the band
        return self.w["v_hit"] * over, g


def kb_wpost():
    return np.array([3.0, 3.0, 1.0, 0.5, 0.5, 0.5, 0.2]) * WPOST_J


W = dict(tip=100.0, hit=10.0, elev=3.0, post=0.1, acc=2e-2, vel=3.0, v_hit=8.0)
W["vel"] = float(os.environ.get("KIT_W_VEL", W["vel"]))   # opt-in: a harder joint-speed limit (real-feasible plans)   # v_hit: 0.125 m/s ~ 1 mm at a hit (30 missed fast hi-hat hits, 2026-11-29)


def plan_torque(kit, side, q):
    """Inverse-dynamics torque of a planned path (no contact), / TAU_MAX: p99 per joint and share of frames over."""
    ff = FF(kit.m)
    sp = CubicSpline(np.arange(len(q)) / HZ, q, axis=0)
    tq = []
    for i in range(len(q)):
        t = i / HZ
        ff.d.qpos[:] = 0
        ff.d.qvel[:] = 0
        ff.d.qacc[:] = 0
        ff.d.qpos[kit.qi[side]], ff.d.qvel[kit.vi[side]], ff.d.qacc[kit.vi[side]] = sp(t), sp(t, 1), sp(t, 2)
        mujoco.mj_inverse(ff.m, ff.d)
        tq.append(np.abs(ff.d.qfrc_inverse[kit.vi[side]]) / kb.TAU_MAX)
    tq = np.array(tq)
    return dict(tau_p99=np.quantile(tq, 0.99, 0).round(2).tolist(), over_frac=float((tq > 1).any(1).mean()))


def plan_hand(kit, side, hits, tt, human_h=None, iters=60, q_seed=None):
    """-> dict(q [N,7], P_tip, tip, info) for one hand; hits: DataFrame t, piece, vel (this hand only)."""
    if len(hits) == 0:
        q = np.tile(kb.q_nominal(side), (len(tt), 1))
        return dict(q=q, P_tip=None, info=dict(n_hits=0))
    hits = compensate(hits).assign(t=lambda x: x.t_plan)
    global CUR_SIDE
    CUR_SIDE = side
    h, apex = (height_profile if RETARGET == "rule" else height_profile_expressive)(tt, hits, human_h)
    S, Nn = anchors(tt, hits, kit, side)
    P = S + (h + kb.STICK_R)[:, None] * Nn
    hit_idx = np.clip(np.round((hits.t.values - tt[0]) * HZ).astype(int), 0, len(tt) - 1)
    # posture prior: the IK pose of the piece being played / approached
    qn_piece = {p: kb.ik(kit, side, kit.target(p, side)["point"], kit.target(p, side)["normal"],
                         q0=kb.TAUGHT.get((side, p)), qn=kb.TAUGHT.get((side, p)),
                         w_post=0.2 if (side, p) in kb.TAUGHT else 0.02, elev=kb.ELEV_PIECE.get(p))[0]
                for p in hits.piece.unique()}
    # hit elevation per frame (KIT_ELEV_PADS: steeper on the rimmed pads), on the posture schedule
    Ep = np.sin(np.radians([kb.ELEV_PIECE.get(p, kb.ELEV) for p in hits.piece]))
    k_, w_ = _schedule(tt, hits.t.values)
    sin_e0 = (1 - w_) * Ep[k_] + w_ * Ep[np.minimum(k_ + 1, len(Ep) - 1)]
    q_nom = posture(tt, hits, qn_piece)
    kw = {}
    if RETARGET == "pd" and human_h is not None:
        kw = pd_weights(kit, side, tt, hits, qn_piece, human_h / G_Z)
        kw["S"] = S
        if EXIT_H > 0:
            P = P.copy()
            n_exit = departure_waypoints(kit, side, tt, hits, P, kw["tip_scale"])
            LAST_PROFILE["n_exit"] = n_exit
        # clearance follows the planned profile: at least half of it (a fixed 15 mm fought the small strokes and the
        # rise out of the press: recall 0.81-0.90)
        kw["clear"] = np.where((kw["clear"] > 0) & (h > 0.004), np.minimum(H_CLEAR, 0.5 * h), 0.0) if PD_CLEAR else None
        if ELEV_TRACK > 0:
            # explicit stick angle: the tip rises h, the grip G_HAND x hand height -> the stick turns by the difference
            # over the grip -> tip lever (geometry of the piece's IK pose; not a measured human stick angle)
            d_ = mujoco.MjData(kit.m)
            d_.qpos[kit.qi[side]] = qn_piece[hits.piece.iloc[0]]
            mujoco.mj_kinematics(kit.m, d_)
            lev = float(np.linalg.norm(d_.site_xpos[kit.tip[side]] - d_.xpos[kit.tcp[side]]))
            se = sin_e0 + (h - G_HAND * np.clip(human_h / G_Z, 0, None)) / lev
            kw["sin_e"] = np.clip(se, np.sin(np.radians(kb.ELEV_LO)), np.sin(np.radians(60)))
            kw["elev_scale"] = np.full(len(tt), ELEV_TRACK / W["elev"])
        elif kb.ELEV_PIECE:
            kw["sin_e"] = sin_e0
    if AVOID and RETARGET == "pd":
        ts, pcs = hits.t.values, hits.piece.values
        av = []
        for p in AVOID:
            mask = np.zeros(len(tt), bool)
            for k in range(len(ts) - 1):
                if pcs[k + 1] != p:
                    mask |= (tt > ts[k] + 0.04) & (tt < ts[k + 1] - 0.03)
            tg = kit.targets[p]
            gid = kit.geom[p]
            av.append((mask, tg["top"], tg["normal"], tg["radius"], kit.d.geom_xpos[gid].copy(), kit.m.geom_size[gid][1]))
        kw["avoid"] = av
    pr = Problem(kit, side, P, Nn, hit_idx, W, q_nom, hit_v=hits.v_plan.values, v_tol=V_TOL, **kw)
    lo = np.tile(kit.rng[side][:, 0] + 0.02, len(tt))
    hi = np.tile(kit.rng[side][:, 1] - 0.02, len(tt))
    x0 = np.clip((q_seed if q_seed is not None else q_nom).ravel(), lo, hi)
    tic = time.time()
    sol = least_squares(pr.residuals, x0, jac=lambda x: pr.residuals(x, True), bounds=(lo, hi), method="trf",
                        tr_solver="lsmr", max_nfev=iters, x_scale=1.0)
    q = sol.x.reshape(len(tt), 7)
    tip, u, _, _ = pr._fk(q)
    elev = np.degrees(np.arcsin(np.clip(-(u * Nn).sum(1), -1, 1)))
    info = dict(opt_s=round(time.time() - tic, 1), nfev=int(sol.nfev), n_hits=int(len(hits)),
                tip_err_hit_mm=float(np.linalg.norm(tip[hit_idx] - P[hit_idx], axis=1).mean() * 1000),
                tip_err_hit_max_mm=float(np.linalg.norm(tip[hit_idx] - P[hit_idx], axis=1).max() * 1000),
                tip_err_all_mm=float(np.linalg.norm(tip - P, axis=1).mean() * 1000),
                elev_hit_deg=float(np.median(elev[hit_idx])),
                speed_over_frac=float((np.abs(np.diff(q, axis=0)) * HZ > kb.VMAX).any(1).mean()),
                apex_mm=float(np.median(apex) * 1000), **{"plan_" + k: v for k, v in plan_torque(kit, side, q).items()})
    return dict(q=q, P_tip=P, tip=tip, h=h, info=info, hit_idx=hit_idx, problem=pr, x0=x0, lo=lo, hi=hi,
                floor_on=LAST_PROFILE.get("floor_on"))


# ------------------------------------------------------------------ 4. MuJoCo, both arms
class FF:
    """Inverse dynamics without contacts (the plan passes below the faces)."""

    def __init__(self, m):
        import copy
        self.m = copy.copy(m)
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.d = mujoco.MjData(self.m)


def gain_profile(t, hit_t, sched):
    """Phase-dependent gain multiplier (relative to the base kb.KP / kb.KD) of one arm at time t.
    sched: dict(pre, post, win, ramp=0.01, beta="matched"|"const", joints=(0..6)). Around each planned hit t_k:
    pre outside, post in [t_k, t_k + win], cosine ramps of `ramp` s out of and back into pre (the drop starts AT the
    impact; the recovery ends by t_k + win + ramp). -> (alpha [7], beta [7])."""
    a = sched["pre"]
    if len(hit_t):
        k = np.searchsorted(hit_t, t, side="right") - 1
        if k >= 0:
            dt = t - hit_t[k]
            r, w = sched.get("ramp", 0.01), sched["win"]
            if 0 <= dt < r:
                x = 0.5 - 0.5 * np.cos(np.pi * dt / r)
                a = sched["pre"] + (sched["post"] - sched["pre"]) * x
            elif r <= dt < w:
                a = sched["post"]
            elif w <= dt < w + r:
                x = 0.5 - 0.5 * np.cos(np.pi * (dt - w) / r)
                a = sched["post"] + (sched["pre"] - sched["post"]) * x
    alpha = np.full(7, sched["pre"])
    j = list(sched.get("joints", range(7)))
    alpha[j] = a
    beta = np.sqrt(alpha) if sched.get("beta", "matched") == "matched" else np.full(7, np.sqrt(sched["pre"]))
    return alpha, beta


# Default execution: phase-dependent gains (rule-based adaptive impedance, sim/gain_schedule.py 2026-11-29: x2 before the
# impact, x0.25 for 50 ms after it, damping ratio kept; with pivot damping 0.1 double strikes 22.7 % -> 3.7 %)
SCHED = dict(pre=2.0, post=0.25, win=0.05)


def simulate(kit, tt, Q, render=None, fps=60, cam=None, on_frame=None, sched="default", hit_t=None,
             imp=None, contact_off=None, log=False):
    """Q: {side: [N, 7]} at tt. -> contacts DataFrame, other-collision log, per-side torque use, frames.
    sched: phase-dependent gains (gain_profile; "default" = SCHED, None = constant kb.KP / kb.KD) around the impacts:
    the planned hits hit_t {side: times} if given, else each stick's own contact onsets (impact detection, as the
    real arm would from the motor current); multipliers are relative to the x1 robot defaults (kb.KP / GAIN_BASE).
    The trace carries, after the arm q, the pivot angle and rate of each stick (right, left).

    Optional (EMG-1, 2026-12-02; all None / False = the frozen E4 behaviour, bit-identical):
    imp(t, ctx) -> dict, called every control step (250 Hz, zero-order hold), may return
        "arm":   {side: (alpha [7], beta [7])} gain multipliers as gain_profile's (replaces sched for that side)
        "pivot": {side: (k, b) or (k, b, friction)} pivot stiffness N m/rad, damping N m s/rad, friction N m
      ctx: t; hit {side: impact onsets so far (detected) or the given hit_t}; on {side: onset of the stick's latest
      contact or nan}; off {side: first loss of that contact or nan (nan while in contact)}; q_piv, dq_piv {side}.
      Time-based schedules use t (and their own planned hit times), contact-based ones use on / off.
      Runs on a copy of kit.m (kit.m is not changed). Stiffness changes are logged with the energy they inject,
      dE = 0.5 (k_new - k_old) theta^2 (a time-varying spring is not passive).
    contact_off: (t_from, piece) -> from t_from on, the geoms of that piece collide with nothing (no-contact
      counterfactual; pass the same explicit hit_t / imp in both rollouts so the control is identical).
    log: use["log"] = per control step arrays (t, alpha, k, b, theta, dtheta, spring / damper torque, dE_k, tau_cmd
      before / tau after the clip, max stick contact normal force since the last step); events get v_sep (tip speed
      along the face normal at the first loss of contact, + = away from the face) and t_sep."""
    m = kit.m
    if isinstance(sched, str):
        sched = SCHED
    detect = sched is not None and hit_t is None
    if detect:
        hit_t = {s: [] for s in SIDES}
    grip_q = [m.jnt_qposadr[m.joint(f"grip_{s}").id] if _has(m, f"grip_{s}") else None for s in SIDES]
    grip_v = [m.jnt_dofadr[m.joint(f"grip_{s}").id] if _has(m, f"grip_{s}") else None for s in SIDES]
    m = kit.m
    if imp is not None or contact_off is not None:
        import copy
        m = copy.deepcopy(kit.m)
    piv_j = {s: m.joint(f"grip_{s}").id for s in SIDES if _has(m, f"grip_{s}")}
    piv = {s: [float(m.jnt_stiffness[j]), float(m.dof_damping[m.jnt_dofadr[j]]),
               float(m.dof_frictionloss[m.jnt_dofadr[j]])] for s, j in piv_j.items()}
    c_on = {s: np.nan for s in SIDES}
    c_off = {s: np.nan for s in SIDES}
    fmax = {s: 0.0 for s in SIDES}
    L = {k: [] for k in ("t", "alpha", "k", "b", "theta", "dtheta", "tau_spring", "tau_damper", "dE_k", "tau_cmd",
                         "tau", "f_contact")} if log else None
    off_done = contact_off is None
    d = mujoco.MjData(m)
    ff = FF(m)
    sp = {s: CubicSpline(tt, Q[s], axis=0) for s in SIDES}
    dsp = {s: sp[s].derivative(1) for s in SIDES}
    ddsp = {s: sp[s].derivative(2) for s in SIDES}
    arm_q = np.r_[kit.qi["right"], kit.qi["left"]]
    arm_v = np.r_[kit.vi["right"], kit.vi["left"]]
    arm_a = np.r_[kit.ai["right"], kit.ai["left"]]
    passive = {m.joint(f"grip_{s}").id for s in SIDES if _has(m, f"grip_{s}")}
    others = [j for j in range(m.njnt) if m.jnt_dofadr[j] not in set(arm_v) and j not in passive
              and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    o_q = np.array([m.jnt_qposadr[j] for j in others], int)
    o_v = np.array([m.jnt_dofadr[j] for j in others], int)
    o_a = np.array([m.actuator(f"tau_{m.joint(j).name}").id for j in others], int)
    for s in SIDES:
        d.qpos[kit.qi[s]] = Q[s][0]
    mujoco.mj_forward(m, d)
    KP, KD, TM = np.tile(kb.KP, 2), np.tile(kb.KD, 2), np.tile(kb.TAU_MAX, 2)
    stick_side = {kit.stick[s]: s for s in SIDES}
    piece_g = kit.piece_of_geom
    tip_v = {s: np.zeros(6) for s in SIDES}
    on = {}                                     # (side, piece) -> current contact event dict
    events, other = [], {}
    tau_use = {s: [] for s in SIDES}
    trace = []
    next_ctrl, next_fr, frames = tt[0], tt[0], []
    d.time = tt[0]
    T1 = tt[-1]
    while d.time < T1:
        if d.time >= next_ctrl - 1e-9:
            t = d.time
            qd = np.r_[sp["right"](t), sp["left"](t)]
            dqd = np.r_[dsp["right"](t), dsp["left"](t)]
            ddqd = np.r_[ddsp["right"](t), ddsp["left"](t)]
            f = ff.d
            f.qpos[:] = d.qpos
            f.qvel[:] = 0
            f.qacc[:] = 0
            f.qpos[arm_q], f.qvel[arm_v], f.qacc[arm_v] = qd, dqd, ddqd
            mujoco.mj_inverse(ff.m, f)
            if sched is not None:
                ab = [gain_profile(t, np.asarray(hit_t[s_]), sched) for s_ in SIDES]
                KP = np.tile(kb.KP / kb.GAIN_BASE, 2) * np.r_[ab[0][0], ab[1][0]]
                KD = np.tile(kb.KD / np.sqrt(kb.GAIN_BASE), 2) * np.r_[ab[0][1], ab[1][1]]
            dE = {s_: 0.0 for s_ in SIDES}
            if imp is not None:
                th = {s_: d.qpos[m.jnt_qposadr[j]] - m.qpos_spring[m.jnt_qposadr[j]] for s_, j in piv_j.items()}
                u = imp(t, dict(t=t, hit=hit_t, on=dict(c_on), off=dict(c_off), q_piv=th,
                                dq_piv={s_: d.qvel[m.jnt_dofadr[j]] for s_, j in piv_j.items()}))
                if u.get("arm"):
                    if sched is None:
                        ab = [(np.full(7, kb.GAIN_BASE), np.full(7, np.sqrt(kb.GAIN_BASE))) for _ in SIDES]
                    ab = [tuple(np.asarray(x, float) for x in u["arm"].get(s_, ab[i])) for i, s_ in enumerate(SIDES)]
                    KP = np.tile(kb.KP / kb.GAIN_BASE, 2) * np.r_[ab[0][0], ab[1][0]]
                    KD = np.tile(kb.KD / np.sqrt(kb.GAIN_BASE), 2) * np.r_[ab[0][1], ab[1][1]]
                for s_, p in (u.get("pivot") or {}).items():
                    j = piv_j[s_]
                    dE[s_] = 0.5 * (float(p[0]) - piv[s_][0]) * th[s_] ** 2
                    piv[s_] = [float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else piv[s_][2]]
                    m.jnt_stiffness[j] = piv[s_][0]
                    m.dof_damping[m.jnt_dofadr[j]] = piv[s_][1]
                    m.dof_frictionloss[m.jnt_dofadr[j]] = piv[s_][2]
            tau_cmd = KP * (qd - d.qpos[arm_q]) + KD * (dqd - d.qvel[arm_v]) + f.qfrc_inverse[arm_v]
            tau = np.clip(tau_cmd, -TM, TM)
            d.ctrl[arm_a] = tau
            if log:
                th = [d.qpos[m.jnt_qposadr[piv_j[s_]]] - m.qpos_spring[m.jnt_qposadr[piv_j[s_]]] for s_ in SIDES]
                dth = [d.qvel[m.jnt_dofadr[piv_j[s_]]] for s_ in SIDES]
                L["t"].append(t)
                L["alpha"].append(KP / np.tile(kb.KP / kb.GAIN_BASE, 2))
                L["k"].append([piv[s_][0] for s_ in SIDES])
                L["b"].append([piv[s_][1] for s_ in SIDES])
                L["theta"].append(th)
                L["dtheta"].append(dth)
                L["tau_spring"].append([-piv[s_][0] * th[i] for i, s_ in enumerate(SIDES)])
                L["tau_damper"].append([-piv[s_][1] * dth[i] for i, s_ in enumerate(SIDES)])
                L["dE_k"].append([dE[s_] for s_ in SIDES])
                L["tau_cmd"].append(tau_cmd)
                L["tau"].append(tau)
                L["f_contact"].append([fmax[s_] for s_ in SIDES])
                fmax = {s_: 0.0 for s_ in SIDES}
            if len(o_a):
                d.ctrl[o_a] = np.clip(60 * (0 - d.qpos[o_q]) - 1.5 * d.qvel[o_v] + d.qfrc_bias[o_v], -20, 20)
            trace.append(np.r_[d.time, d.site_xpos[kit.tip["right"]], d.site_xpos[kit.tip["left"]], d.qpos[arm_q],
                               [d.qpos[i] if i is not None else 0.0 for i in grip_q],
                               [d.qvel[i] if i is not None else 0.0 for i in grip_v]])
            tau_use["right"].append(np.abs(tau[:7]) / kb.TAU_MAX)
            tau_use["left"].append(np.abs(tau[7:]) / kb.TAU_MAX)
            next_ctrl += 1.0 / CTRL_HZ
        if not off_done and d.time >= contact_off[0] - 1e-9:
            for g, pg in piece_g.items():
                if pg == contact_off[1]:
                    m.geom_contype[g] = m.geom_conaffinity[g] = 0
            off_done = True
        mujoco.mj_step(m, d)
        now = {}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            s_ = stick_side.get(g1) or stick_side.get(g2)
            pg = piece_g.get(g1, piece_g.get(g2))
            if s_ and pg is not None and stick_side.get(g1 if pg == piece_g.get(g2) else g2) is not None:
                fc = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, fc)
                key = (s_, pg)
                now[key] = now.get(key, 0.0) + abs(fc[0])
            elif c.dist < -0.001:
                b1, b2 = m.body(m.geom_bodyid[g1]).name, m.body(m.geom_bodyid[g2]).name
                same_arm = any(b1.startswith(f"openarm_{x}") and b2.startswith(f"openarm_{x}") for x in SIDES)
                if not (b1.startswith("ded70") and b2.startswith("ded70")) and not same_arm:
                    k = tuple(sorted((b1, b2)))
                    other[k] = other.get(k, 0) + 1
        for key, fval in now.items():
            if fval < 0.5:
                continue
            s_, pg = key
            if key not in on:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, kit.tip[s_], tip_v[s_], 0)
                n = kit.targets[pg]["normal"]
                on[key] = dict(side=s_, piece=pg, t=d.time, peak_N=fval, v_imp=float(-(tip_v[s_][3:] @ n)), t_end=d.time)
                if detect and on[key]["v_imp"] >= V_TRIG and (not hit_t[s_] or d.time - hit_t[s_][-1] > 0.03):
                    hit_t[s_].append(d.time)
                c_on[s_], c_off[s_] = d.time, np.nan
            else:
                on[key]["peak_N"] = max(on[key]["peak_N"], fval)
                on[key]["t_end"] = d.time
                if "t_sep" in on[key]:                  # contact back within the 2 ms grace: still one event
                    del on[key]["t_sep"]
                    c_off[s_] = np.nan
            fmax[s_] = max(fmax[s_], fval)
        for key in list(on):
            if key not in now or now[key] < 0.5:
                if "t_sep" not in on[key]:
                    s_ = key[0]
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, kit.tip[s_], tip_v[s_], 0)
                    on[key]["t_sep"] = d.time
                    on[key]["v_sep"] = float(tip_v[s_][3:] @ kit.targets[key[1]]["normal"])
                    c_off[s_] = d.time
                if d.time - on[key]["t_end"] > 0.002:
                    events.append(on.pop(key))
        if render is not None and d.time >= next_fr:
            render.update_scene(d, camera=cam)
            img = render.render().copy()
            frames.append(on_frame(img, d.time) if on_frame else img)
            next_fr += 1 / fps
    events += list(on.values())
    ev = pd.DataFrame(events, columns=["side", "piece", "t", "peak_N", "v_imp", "t_end"] +
                      (["t_sep", "v_sep"] if log else []))
    use = {s: dict(tau_p99=np.quantile(np.array(tau_use[s]), 0.99, axis=0).round(2).tolist(),
                   sat_frac=float((np.array(tau_use[s]) >= 0.999).any(1).mean())) for s in SIDES}
    use["trace"] = np.array(trace)    # t, tip right xyz, tip left xyz, q right, q left, pivot q R L, pivot qd R L (250 Hz)
    use["hit_t"] = {s: list(hit_t[s]) for s in SIDES} if hit_t is not None else None   # detected or given
    if log:
        use["log"] = {k: np.array(v) for k, v in L.items()}   # per control step; [., 2] = right, left; [., 14] = arm
    return ev, other, use, frames


def _has(m, name):
    try:
        m.joint(name)
        return True
    except KeyError:
        return False


# ------------------------------------------------------------------ 5. robot MIDI + scores
V_TRIG = 0.1          # m/s: a contact that starts slower than this toward the face is a scrape, not a stroke


def robot_notes(ev):
    """Contact events -> notes: only IMPACTS (approach speed >= V_TRIG along the face normal; a piezo trigger does not
    fire on the stick shaft sliding off a tilted cymbal); per (side, piece) starts closer than 30 ms are one note."""
    out = []
    ev = ev[ev.v_imp >= V_TRIG]
    for (s, p), g in ev.sort_values("t").groupby(["side", "piece"]):
        last = -1.0
        for r in g.itertuples():
            if r.t - last < 0.03:
                out[-1]["peak_N"] = max(out[-1]["peak_N"], r.peak_N)
                last = r.t
                continue
            out.append(dict(t=r.t, piece=p, side=s, v_imp=r.v_imp, vel=int(vel_of(max(r.v_imp, 0))), peak_N=r.peak_N))
            last = r.t
    return pd.DataFrame(out, columns=["t", "piece", "side", "v_imp", "vel", "peak_N"]).sort_values("t")


def match(ref, out, tol=TOL):
    """Greedy one-to-one per piece. ref: t, piece, vel; out: t, piece, vel -> pairs list and per-piece counts."""
    pairs, rows = [], []
    for p in kb.PIECES:
        r = ref[ref.piece == p].sort_values("t")
        o = out[out.piece == p].sort_values("t")
        used = np.zeros(len(o), bool)
        tp = 0
        for rr in r.itertuples():
            dt = np.abs(o.t.values - rr.t)
            dt[used] = np.inf
            j = int(np.argmin(dt)) if len(dt) else -1
            if j >= 0 and dt[j] <= tol:
                used[j] = True
                tp += 1
                pairs.append(dict(piece=p, t_ref=rr.t, t_out=o.t.values[j], vel_ref=rr.vel, vel_out=o.vel.values[j]))
        rows.append(dict(piece=p, n_ref=len(r), n_out=len(o), tp=tp))
    return pd.DataFrame(pairs), pd.DataFrame(rows)


def scores(ref, out):
    pairs, per = match(ref, out)
    tp, nr, no = per.tp.sum(), per.n_ref.sum(), per.n_out.sum()
    P, R = tp / max(no, 1), tp / max(nr, 1)
    per["F1"] = 2 * per.tp / (per.n_ref + per.n_out).clip(lower=1)
    s = dict(n_ref=int(nr), n_out=int(no), precision=float(P), recall=float(R), F1=float(2 * P * R / max(P + R, 1e-9)))
    if len(pairs):
        e = (pairs.t_out - pairs.t_ref) * 1000
        s.update(timing_mean_ms=float(e.mean()), timing_abs_ms=float(e.abs().mean()),
                 timing_p95_ms=float(e.abs().quantile(0.95)),
                 vel_corr=float(np.corrcoef(pairs.vel_ref, pairs.vel_out)[0, 1]) if pairs.vel_ref.std() > 0 else np.nan,
                 vel_mae=float((pairs.vel_ref - pairs.vel_out).abs().mean()))
    return s, per, pairs


GM = {"snare": 38, "tom1": 48, "tom2": 45, "tom3": 43, "hihat": 42, "crash": 49, "ride": 51}


def write_midi(notes, path, extra=None):
    """notes: t, piece, vel (+ extra: t, pitch, vel, e.g. the feet) -> GM drum MIDI (channel 10)."""
    import mido
    rows = [(float(r.t), GM[r.piece], int(r.vel)) for r in notes.itertuples()]
    if extra is not None:
        rows += [(float(t), int(p), int(v)) for t, p, v in extra]
    msgs = []
    for t, p, v in rows:
        msgs.append((t, mido.Message("note_on", channel=9, note=p, velocity=max(1, min(127, v)))))
        msgs.append((t + 0.05, mido.Message("note_off", channel=9, note=p, velocity=0)))
    msgs.sort(key=lambda x: x[0])
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))
    last = 0.0
    for t, msg in msgs:
        tr.append(msg.copy(time=int(round((t - last) * 960))))
        last = t
    mf.save(str(path))


# ------------------------------------------------------------------ driver
def human_heights(pred_motion, d, tt_abs, hits_by_hand):
    """Bi-LSTM (or real) hand tip height above its height at the hand's own hits (interpolated anchor), x G_Z."""
    import sticking as st
    tips = st.tips_of(d, pred_motion.astype(float))           # [T, 2, 3] at 60 Hz (right, left)
    t60 = np.arange(len(tips)) / 60
    out = {}
    for h, side in SIDE_OF.items():
        z = tips[:, h, 2]
        ht = hits_by_hand[side].t.values
        if len(ht) < 2:
            out[side] = None
            continue
        idx = np.clip(np.round(ht * 60).astype(int), 0, len(z) - 1)
        anchor = np.interp(t60, ht, z[idx])
        out[side] = np.clip(G_Z * np.interp(tt_abs, t60, z - anchor), 0, None)
    return out


def run(notes, kit, assign_fn, t0, dur, motion=None, d=None, iters=60, render=None, cam=None, on_frame=None):
    """notes: MIDI notes [N, 3] (t, pitch, vel) of the whole piece; plays [t0, t0 + dur)."""
    import sticking as st
    sel = (notes[:, 0] >= t0) & (notes[:, 0] < t0 + dur)
    ev_all = st.events(notes)
    assign_all = assign_fn(ev_all)
    keep = [i for i, e in enumerate(ev_all) if t0 <= e[0] < t0 + dur]
    ev = [ev_all[i] for i in keep]
    hits = hand_hits(ev, [assign_all[i] for i in keep])
    hits["t_abs"] = hits.t
    hits["t"] = hits.t - t0 + 0.8                          # 0.8 s lead-in
    tt = np.arange(0, dur + 1.6, 1 / HZ)
    by = {SIDE_OF[h]: hits[hits.hand == h].sort_values("t").reset_index(drop=True) for h in (R_, L_)}
    hum = human_heights(motion, d, tt + t0 - 0.8, {s: g.assign(t=g.t_abs) for s, g in by.items()}) \
        if motion is not None else {s: None for s in SIDES}
    plans = {}
    for s in SIDES:
        plans[s] = plan_hand(kit, s, by[s], tt, hum[s], iters=iters)
        print(s, plans[s]["info"], flush=True)
    tic = time.time()
    ev_sim, other, use, frames = simulate(kit, tt, {s: plans[s]["q"] for s in SIDES}, render=render, cam=cam,
                                          on_frame=on_frame)
    sim_s = time.time() - tic
    out = robot_notes(ev_sim)
    ref = hits[hits.hand >= 0][["t", "piece", "vel", "hand"]].copy()
    sc, per, pairs = scores(ref, out)
    sc_all, _, _ = scores(hits[["t", "piece", "vel"]], out)
    # wrong-stick hits: a note matched but played by the other stick
    trace = use.pop("trace", None)
    res = dict(scores=sc, recall_incl_unplayable=sc_all["recall"], n_unplayable=int((hits.hand < 0).sum()),
               per_piece=per.to_dict("records"), plan={s: plans[s]["info"] for s in SIDES}, torque=use,
               other_collisions={"|".join(k): v for k, v in sorted(other.items(), key=lambda x: -x[1])[:15]},
               sim_s=round(sim_s, 1))
    return dict(res=res, hits=hits, out=out, ev_sim=ev_sim, plans=plans, tt=tt, frames=frames, pairs=pairs, trace=trace)


def generate(D, take, cond, ev, hands):
    """Held-out MIDI Bi-LSTM motion for `take` (the fold model that never saw it), with the given sticking as input."""
    import torch
    import train_bilstm as tb
    import train_bilstm_midi as tm
    d = dict(D[take])
    d["ev"] = ev
    nm = {k: np.array(v, np.float32) for k, v in json.load(open(tm.MODELS / f"{take}_{cond}.json")).items()}
    tb.DEV = "cpu"                                         # the GPU may be busy training
    net = tb.Net(len(nm["a_mu"]))
    net.load_state_dict(torch.load(tm.MODELS / f"{take}_{cond}.pt", map_location="cpu"))
    net.eval()
    x = (tm.make_x(d, cond, hands) - nm["a_mu"]) / nm["a_sd"]
    return tb.predict(net, x.astype(np.float32)) * nm["m_sd"] + nm["m_mu"]


def assign_factory(name, D=None, test=None):
    import sticking as st
    if name == "rule":
        return st.rule
    if name.startswith("robot"):                      # rule-guided, robot-aware (sim T_min hard constraint)
        import sticking_robot as sr
        lam = float(name[5:] or 1.0)
        Tmin = sr.load_tmin()
        return lambda ev: sr.plan_robot(ev, Tmin, lam_style=lam)[0]
    if name == "planner":
        return lambda ev: st.plan(ev, lambda i, c, h: -np.log(PRIOR[c][h]))
    raise ValueError(name)


PRIOR = {c: np.array([0.5, 0.5]) for c in kb.CLASS_PIECE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", default="19_01_44")
    ap.add_argument("--t0", type=float, default=198.0)
    ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--sticking", default="rule")
    ap.add_argument("--motion", default="none", help="none | <cond> of motion/out/bilstm_midi (held-out pred)")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--tag", default="")
    ap.add_argument("--retarget", default=RETARGET, help="pd | expressive | rule (retargeting ablation)")
    ap.add_argument("--grip", default="pivot", help="pivot (placeholder DM4310 pivot, default) | v112 (V11.2 passive "
                    "rocker, CAD estimates: kit_bimanual.V112); v112:k=5,friction=0.6 overrides")
    a = ap.parse_args()
    if a.grip.startswith("v112"):
        over = dict(kv.split("=") for kv in a.grip.split(":", 1)[1].split(",")) if ":" in a.grip else {}
        print("grip: V11.2 rocker (ESTIMATES, unmeasured):", kb.use_v112(**{k: float(v) for k, v in over.items()}))
    import train_bilstm as tb
    D = tb.load()
    d = D[a.take]
    kit = kb.Kit(kb.chosen())
    import sticking as st
    ev_all = st.events(d["notes"])
    assign_all = assign_factory(a.sticking)(ev_all)          # computed once, reused by the motion model and the plan
    motion = None
    if a.motion != "none":                                     # held-out Bi-LSTM, conditioned on THIS sticking
        motion = generate(D, a.take, a.motion, ev_all, assign_all)
    globals()["RETARGET"] = a.retarget
    r = run(d["notes"], kit, lambda ev: assign_all, a.t0, a.dur, motion=motion, d=d, iters=a.iters)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{a.take}_{int(a.t0)}_{a.sticking}_{a.motion}" + (f"_{a.retarget}" if a.motion != "none" else "")
    json.dump(r["res"], open(OUT / f"{tag}.json", "w"), indent=1, default=float)
    np.savez(OUT / f"{tag}.npz", tt=r["tt"], q_right=r["plans"]["right"]["q"], q_left=r["plans"]["left"]["q"],
             trace=r["trace"] if r["trace"] is not None else np.zeros(0),
             h_right=r["plans"]["right"].get("h", np.zeros(0)), h_left=r["plans"]["left"].get("h", np.zeros(0)))
    r["hits"].to_csv(OUT / f"{tag}_hits.csv", index=False)
    r["out"].to_csv(OUT / f"{tag}_out.csv", index=False)
    write_midi(r["hits"][r["hits"].hand >= 0].assign(t=r["hits"].t - 0.8), OUT / f"{tag}_input.mid")
    write_midi(r["out"].assign(t=r["out"].t - 0.8), OUT / f"{tag}.mid")
    print(json.dumps(r["res"]["scores"], indent=1, default=float))
    print(pd.DataFrame(r["res"]["per_piece"]).to_string())
    print(r["res"]["other_collisions"], r["res"]["torque"])


if __name__ == "__main__":
    main()
