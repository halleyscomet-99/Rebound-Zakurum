"""The showcase re-arranged for the REAL kit as aligned on 2026-12-11 (data/robot/pose_kit_contacts_natural.json).

Why a new player: the kit is wherever the user put it, and the twin is ~10 cm off, so nothing here is planned in the
twin's kit. Every hit pose is a pose the real stick was MIDI-checked at (pose_kit), every stroke is a J7 stroke around
it (robot/bimanual_play.Plan, the stroke that worked on the real arm), and every way to a cymbal is the path the real
arm drove (user rule, 2026-12-11: "to the cymbal strike point follow the go-home rule"): out of the current piece back
along its taught path to the hanging rest, then in along the cymbal's taught path (relimb + lifted end included).
Between drums the whole arm moves directly (min-jerk, stick lifted), as bimanual_play.

Arrangement (user chose "change the arrangement", 2026-12-11): the cymbals are grouped into sections so every switch
to / from a cymbal has time for its paths; the other arm plays on meanwhile.

  python robot/real_song.py plan            # timeline + checks (twin guard), no robot
  python robot/real_song.py video           # twin video of the plan: analysis/report/showcase/real2/
  python robot/real_song.py play [--slow 2] [--midi]   # REAL robot (both arms); --slow stretches time
Units: rad, s. Twin geometry / stand positions: unverified. Speeds: see TRANSIT_VEL / bimanual_play defaults.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import bimanual_play as bp  # noqa: E402
import kit_teach as kt  # noqa: E402

CONTACTS = ROOT / "data/robot/pose_kit_contacts_natural.json"
OUT = ROOT / "analysis/report/showcase/real2"
HZ = bp.HZ
GAP = np.radians(6.0)                  # pose_kit holds the stick this far above the contact
HOV = np.radians(30.0)                 # pose_kit's hover lift
TRANSIT_VEL = 1.0                      # rad/s, mean joint speed (max-norm) along a taught path (peak ~1.5x)
REST_VEL = 0.6                         # rad/s between two hanging rest poses (paths start at slightly different ones)
SETTLE = 0.6                           # s: hold pose <-> playing (lifted) pose at a piece
VIA = {("right", "snare"): "tom2", ("left", "snare"): "tom2"}   # no own path: through this piece's approach
# (the left snare was aligned by replaying the left tom2 path; right tom3 got its own taught approach on
# 2026-12-11: through the tom2 path it hit tom2 both ways)
BPM = 90.0
PITCH = dict(snare=38, hihat=42, tom1=48, tom2=45, tom3=43, crash=49, ride=51)
STROKE = SimpleNamespace(contact_up=0.0, k_free=0.15, k_free_right=None, k_free_left=None, lift_min=25.0,
                         lift_max=60.0, lift_move=35.0, overshoot=0.20, t_down=0.40, t_up=0.30, wrist_vel=10.0,
                         move_vel=1.3, min_ioi=0.22, dyn_overshoot=False, grip_k=0.7, soft_lead=0.04,
                         soft_win=0.03, elbow=0.0, elbow_lead=0.06)


# ------------------------------------------------------------------ poses and paths (real joint angles)
def load():
    C = json.loads(CONTACTS.read_text())
    up = {s: kt.load()[s]["up_sign"] for s in C}
    return C, up


NEW_POSES = ROOT / "data/robot/pose_new_20261212.json"
NEW = {}       # (side, piece) -> contact q of a MIDI-checked new pose (opt-in: --new-poses); empty = the taught kit


def contact(C, up, s, p, taught=False):
    if not taught and (s, p) in NEW:
        return NEW[(s, p)].copy()
    q = np.array(C[s][p]["q_hold"], float)
    q[6] -= up[s] * GAP
    if CYM.get("deep") and p in ("crash", "ride") and "q_contact" in C[s][p]:   # OFF: real 08:45 the deeper
        # crash contact caught the stick on the cymbal on the lift (left J7 blocked, safety stop)
        qc = float(C[s][p]["q_contact"][6])      # the MIDI-confirmed contact (left crash: hold + 6 deg = 62.9 vs
        if (qc - q[6]) * -up[s] > 0:             # 65.2 confirmed -> 1 of 3 crashes sounded, real 2026-12-12 08:35)
            q[6] = qc
    return q


def lifted(q, up, deg):
    q = q.copy()
    q[6] += up * np.radians(deg)
    return q


def path_in(C, up, s, p):
    """rest -> the hold pose of p (stick GAP above the contact) along what the real arm drove."""
    if (s, p) in VIA:                                  # the via piece's hand-guided approach, then this piece's
        v = C[s][VIA[(s, p)]]                          # hover and hold (as pose_kit drove it)
        W = trim([np.array(w, float) for w in v["approach"]])
        return W + [lifted(contact(C, up, s, p), up[s], np.degrees(HOV)),
                    lifted(contact(C, up, s, p), up[s], np.degrees(GAP))]
    rec = C[s][p]
    hold = contact(C, up, s, p) + np.r_[0, 0, 0, 0, 0, 0, up[s] * GAP]
    if "path" in rec:                                  # a taught strike (cymbal): pose_kit --approach-from logic
        W = np.array(rec["path"], float)
        if rec.get("lift_last"):
            deg, frac = rec["lift_last"]
            seg = np.abs(np.diff(W, axis=0)).max(1)
            cum = np.r_[0.0, np.cumsum(seg)] / max(seg.sum(), 1e-9)
            x = np.clip((cum - (1 - frac)) / (frac * 0.5), 0, 1)
            end = W[-1].copy()
            W[:, 6] += up[s] * np.radians(deg) * bp.mj(x)
            W = np.vstack([W, end])
        W = [w for w in W]
        if rec.get("relimb"):
            W += [np.array(w) for w in rec["relimb"][1:]]
        if np.abs(W[-1] - hold).max() > 1e-6:
            W.append(hold)
        return W
    W = [np.array(w, float) for w in rec["approach"]]  # hand-guided to above the piece, then pose_kit's own part
    W = trim(W)
    if (s, p) in NEW:          # the taught way in to above the piece, then over to the new pose's hover (stroke_lab_mj)
        return W + [lifted(contact(C, up, s, p, taught=True), up[s], np.degrees(HOV)),
                    lifted(contact(C, up, s, p), up[s], np.degrees(HOV)), hold]
    return W + [lifted(contact(C, up, s, p), up[s], np.degrees(HOV)), hold]


_UP_CACHE = {}


def straight_up(s, q0, dz, dout=0.04):
    """q with the stick tip dz m straight up (and dout m outward, away from the middle) from q0's tip, the stick
    direction kept: damped least squares in the twin (stroke_lab tip)."""
    key = (s, tuple(np.round(q0, 5)), dz, dout)
    if key in _UP_CACHE:
        return _UP_CACHE[key].copy()
    import mujoco
    import stroke_lab as sl
    from scipy.optimize import least_squares
    _, g = sl.twin()

    def tip_u(q):
        g.set({s: q})
        mujoco.mj_kinematics(g.m, g.d)
        return sl.tip7(g, s, q), g.kit.stick_u(g.d, s).copy()
    t0, u0 = tip_u(q0)
    tgt = t0 + np.array([0.0, (1 if s == "left" else -1) * dout, dz])
    r = least_squares(lambda q: np.r_[300 * (tip_u(q)[0] - tgt), 3 * (tip_u(q)[1] - u0), 0.3 * (q - q0)], q0,
                      xtol=1e-8, max_nfev=300)
    err = np.linalg.norm(tip_u(r.x)[0] - tgt)
    if err > 0.01:
        raise SystemExit(f"straight_up: {s} tip {err * 1000:.0f} mm off the target")
    _UP_CACHE[key] = r.x.copy()
    return r.x


CYM = {"on": False}       # --cym-demo
NATURAL = {"on": False}   # --natural-way: rest <-> the first / last piece in one smooth move (2026-12-12, user:
# the taught ways on / off stage looked "twisted": 680-830 deg of joint travel vs ~230-280 for one waypoint)
_GUARD_AL = {}


def natural_way(s, q_rest, p, q_other):
    """rest -> [ready] -> hover over p -> hold: the shortest one-waypoint way (ready = a blend of rest and hover,
    J2 out / J4 bent a little) that keeps the stick >= 30 mm from the aligned kit, and the armour / skirt / the other
    arm (hanging at q_other) clear, in the twin. None: nothing clear -> the taught path."""
    import contextlib
    import io
    import itertools
    import twin_guard as tg
    if "g" not in _GUARD_AL:
        import real_song_video as rv
        lay = OUT / "render_layout_aligned.yaml"
        OUT.mkdir(parents=True, exist_ok=True)
        if not lay.exists():
            rv.aligned_layout(lay)
        _GUARD_AL["g"] = tg.Guard(layout=lay)
    G = _GUARD_AL["g"]
    C, up = load()
    o = "left" if s == "right" else "right"
    G.known, G.known_clear, G.rest_poses = {}, {}, {}
    G.baseline({s: q_rest, o: q_other})
    G.baseline({s: CANON_REST[s]})
    sg = 1 if s == "right" else -1
    hold = contact(C, up, s, p) + np.r_[0, 0, 0, 0, 0, 0, up[s] * GAP]

    def blocked(W, km):
        G.kit_margin = km
        with contextlib.redirect_stdout(io.StringIO()):
            return G.check_path({s: W, o: [q_other] * len(W)}, "")
    best = None
    hh_left = s == "left" and p == "hihat"
    # the arm may hang turned (real 07:25: left J6 -25 deg) and nothing is clear from there: then first over to the
    # planned hanging rest (out at the side, as junction), which was clear
    canon = CANON_REST[s]
    pre_c = [q_rest, *junction(q_rest, canon, s, out_deg=20.0), canon]
    starts = [(q_rest, [])]
    if np.degrees(np.abs(q_rest - canon).max()) > 3 and not blocked(pre_c, 0.03):
        starts.append((canon, pre_c[:-1]))
    for q_start, pre in starts:
        best = _search(q_start, pre, hh_left, hold, blocked, C, up, s, p, sg)
        if best is not None:
            break
    G.kit_margin = 0.0
    return None if best is None else best[1]


CANON_REST = {"right": np.radians([-5, 8, -19, 21, 21, 1, 51]), "left": np.radians([7, -1, -13, 16, 3, -3, 3])}


def _search(q_start, pre, hh_left, hold, blocked, C, up, s, p, sg):
    import itertools
    best = None   # its J7 lift swings the stick under tom1 (> ~28 deg hit it): straight up
    for lift, al, dj2, dj4 in itertools.product((0.20, 0.32) if hh_left else (40, 60, 80), (0.3, 0.5, 0.7),
                                                (0, 15, 30, 45, 60), (0, 25, 50)):
        hov = straight_up(s, hold, lift) if hh_left else lifted(contact(C, up, s, p), up[s], lift)
        r = q_start + al * (hov - q_start)
        r[1] += sg * np.radians(dj2)
        r[3] += np.radians(dj4)
        W = pre + [q_start, r, hov]
        L = sum(np.abs(np.diff(np.array(W + [hold]), axis=0)).sum(1))
        if best is not None and L >= best[0]:
            continue
        if blocked(W, 0.03) or blocked([hov, hold], 0.0):
            continue
        best = (L, W + [hold])
    return best


def junction(A, B, s, out_deg=15.0):
    """between two hanging rest poses (the taught paths start at slightly different ones): out to the side a little
    first, turn J3 / J5 / J7 there, back in (the direct turn passed the wrist within 4 cm of the skirt in the twin)."""
    o = np.radians(out_deg) * (1 if s == "right" else -1)
    A2, B2 = A.copy(), B.copy()
    A2[1] += o
    B2[1] += o
    return [A2, B2]


def trim(W):
    """a replayed approach starts with the pose the arm happened to be in then (a jump): not part of the path."""
    while len(W) > 2 and np.abs(W[1] - W[0]).max() > np.radians(25):
        W = W[1:]
    return W


def path_dur(W, vel):
    L = sum(np.abs(b - a).max() for a, b in zip(W[:-1], W[1:]))
    return max(1.0, L / vel * 1.5), L


def polyline(W, T):
    """q on the HZ grid along the polyline W in T s: one min-jerk progress over the joint-space arc length."""
    W = np.array(W)
    seg = np.abs(np.diff(W, axis=0)).max(1)
    cum = np.r_[0.0, np.cumsum(seg)]
    n = max(2, int(round(T * HZ)))
    sx = cum[-1] * bp.mj(np.arange(n) / (n - 1))
    out = np.empty((n, 7))
    for j in range(7):
        out[:, j] = np.interp(sx, cum, W[:, j])
    return out


# ------------------------------------------------------------------ arrangement
def compose(n1=5, n2=4, n3=7):
    """-> {side: [(t, piece, vel), ...]}: t in s from bar 1 beat 1. n1 / n2 / n3: bars of the solo sections that cover
    a transit (left -> hi-hat, right -> ride, left -> crash); plan() lengthens them until the paths fit."""
    b = 60.0 / BPM

    def T(bar, beat):
        return round(((bar - 1) * 4 + (beat - 1)) * b, 4)
    R, L = [], []
    # bar 1: crash (L) + snare (R) together; then the left goes crash -> rest -> hi-hat while the right plays alone
    L += [(T(1, 1), "crash", 118)]
    R += [(T(1, 1), "snare", 112), (T(1, 2.5), "tom2", 96), (T(1, 3), "tom2", 108)]
    for k in range(5):                                 # bar 2: snare crescendo (each piece change has >= 2 beats:
        R.append((T(2, 1 + 0.5 * k), "snare", 50 + 15 * k))   # the arm moves 30-50 deg between these poses)
    bar = 3
    for i in range(n1):                                # right alone, two-bar pattern: tom3 bar, snare bar
        if i % 2 == 0:
            R += [(T(bar, 1), "tom3", 104), (T(bar, 1.5), "tom3", 64), (T(bar, 2), "tom3", 90),
                  (T(bar, 2.5), "tom3", 60)]
        else:
            R += [(T(bar, 1), "snare", 116), (T(bar, 1.5), "snare", 40), (T(bar, 2.5), "snare", 70)]
        bar += 1
    for i in range(4):                                 # groove A: hi-hat 8ths (L), backbeat + ghost (R)
        for k in range(8):
            L.append((T(bar, 1 + 0.5 * k), "hihat", 92 if k % 2 == 0 else 58))
        R += [(T(bar, 2), "snare", 116), (T(bar, 3.5), "snare", 34), (T(bar, 4), "snare", 116)]
        bar += 1
    for i in range(n2):                                # the right goes to the ride; the left alone: hi-hat / snare
        if i == n2 - 1:
            L += [(T(bar, 1), "tom1", 90), (T(bar, 1.5), "tom1", 96), (T(bar, 2), "tom1", 100),
                  (T(bar, 4), "tom2", 110)]
        else:
            L += [(T(bar, 1), "hihat", 96), (T(bar, 1.5), "hihat", 60), (T(bar, 3), "snare", 116)]
            if i < n2 - 2:
                L.append((T(bar, 3.5), "snare", 40))
        bar += 1
    for i in range(4):                                 # groove B: ride quarters (R), backbeat (L)
        for k in range(4):
            R.append((T(bar, 1 + k), "ride", 100 if k % 2 == 0 else 80))
        L += [(T(bar, 2), "snare", 118), (T(bar, 4), "snare", 118)]
        bar += 1
    for i in range(n3):                                # the left goes to the crash; the ride alone
        for k in range(8):
            R.append((T(bar, 1 + 0.5 * k), "ride", (110 if k % 4 == 0 else 84) if k % 2 == 0 else 56))
        bar += 1
    L.append((T(bar, 1), "crash", 124))                # last bar: crash + ride, the end
    R.append((T(bar, 1), "ride", 124))
    return {"right": R, "left": L}


SPECIAL = {}            # {(side, music t): "double" | "buzz"}: the right hand's fills (left: free strokes only)
# J7-only shapes after the first contact, after robot/demo_free_dead.py's double / dead and the 2026-12-10 stroke lab
# (right tom2 pad: double 2 notes ~130 ms apart, buzz 4-5 notes every ~75-80 ms). UNVERIFIED on the snare / toms.
PITCH = {"hihat": (42, 46, 44), "snare": (38, 40, 37), "tom1": (48, 50), "tom2": (45, 47), "tom3": (43, 58),
         "crash": (49, 55), "ride": (51, 59, 53)}   # DED-70 MIDI notes per piece (head / rim / edge)
BUZZ_LAB = dict(press=0.088, t_set=0.04, hold=0.40, k=0.5, k_arm=0.5, amp=0.0, freq=13.0)
# --new-poses: stroke_lab_mj's buzz (2026-12-12, 4-5 even ~75 ms bounces on tom2 / tom3): pressed 3 cm (0.088 rad at
# 0.34 m/rad), held 0.4 s, NO motor vibration - medium stiffness on all joints lets the stick bounce by itself
LIFT_END_HIHAT_LEFT = 25.0   # --new-poses: the left hihat's last lift (deg); > ~28 deg swings the stick into tom1
DOUBLE = dict(lift2=0.20, ov2=0.08, t_mu=0.07, t_md=0.08)
BUZZ = dict(press=0.06, t_set=0.05, hold=0.35, k=1.0, k_arm=0.6, amp=0.06, freq=13.0)   # actuated buzz (stroke lab
# "buzzv"): the J7 motor does not bounce by itself (real demo 08:06: the encoder sat at the contact angle 60-100 ms
# after every hit, and a soft press gave 2 notes) -> pressed, J7 stiff, vibrating amp rad ABOVE the press at freq Hz   # press 0.06 rad ~ 18 mm at the tip (stroke
# lab buzz: 0.02 m, all joints k_arm 0.5); J1-J6 at k_arm while pressed
ARM_K = 0.6             # J1-J6 stiffness while playing (x gains): a relaxed arm; gravity stays fed forward
MULTI = True            # multi-joint strokes (robot/mj_stroke.py); False = J7-only wrist strokes
REBOUND = dict(on=False, win=0.15, min_win=0.08, kd=0.3, catch=0.12, k_arm=0.3, arm_win=0.12, e=0.7)
# on=False: no passive J7 release - the motor + gripper do not bounce (they sat on the head = a "dead" look); the
# rebound is PLANNED instead: the upswing leaves the head at e x the impact speed (a bounce), slowing to the top   # free strokes: J7 released at contact (damping only) while the stick
# rebounds (rising), up to win s; then the plan takes over from the apex (offset decays in catch s)


def compose_short(bars=8):
    """short excerpt (user 2026-12-11: no long piece; fills: right buzz + double, left free only). No cymbal at
    all: the left keeps hihat 8ths, the right plays the snare backbeat with buzz / double fills and a tom2 -> tom3
    ending. Every right piece change has >= 2 beats."""
    b = 60.0 / BPM
    SPECIAL.clear()

    def T(bar, beat):
        return round(((bar - 1) * 4 + (beat - 1)) * b, 4)
    R, L = [], []
    for bar in range(1, bars + 1):                     # hihat lift ~27 deg only: higher hit tom1 (real runs
        for k in range(8):                             # 06:47 and 07:28: every down-beat lifted > ~28 deg did)
            if bar == bars - 1 and k > 2:              # bar 7 after beat 2: over to tom1
                break
            if bar == bars:
                break
            L.append((T(bar, 1 + 0.5 * k), "hihat", 8))
    L += [(T(bars - 1, 4), "tom1", 100), (T(bars, 1), "tom1", 110), (T(bars, 3), "tom1", 120),
          (T(bars + 1, 1), "hihat", 8)]                # the fill: left tom1, right tom2 / tom3; end: back on the hihat     # <= 64: a high hihat lift hit tom1 (real run 2026-12-11 06:47)
    fills = {2: {4: "double"}, 4: {2: "buzz"}, 6: {4: "double"}}
    for bar in range(1, bars - 1):
        for beat in (2, 4):
            kind = fills.get(bar, {}).get(beat)
            R.append((T(bar, beat), "snare", 72 if kind == "buzz" else 112))
            if kind:
                SPECIAL[("right", T(bar, beat))] = kind
    # --new-poses: snare -> the new tom2 pose needs ~1.45 s, so no snare on bar 7 beat 2 (it dropped the tom2)
    R += ([] if ("right", "tom2") in NEW else [(T(bars - 1, 2), "snare", 104)]) + [(T(bars - 1, 4), "tom2", 104),
          (T(bars, 2), "tom2", 108), (T(bars, 4), "tom3", 112), (T(bars + 1, 1), "tom3", 124)]
    SPECIAL[("right", T(bars, 2))] = "double"
    return {"right": R, "left": L}


def compose_new(bars=6):
    """--new-poses arrangement (2026-12-12): the short excerpt's groove for `bars` bars, then the fills on the new
    poses with room for the lifted ways over the taught poses (~2.5-5 s each): right snare -> tom2 (double) -> tom3
    (buzz, the pose that gave 5 bounces), left hihat -> tom1 -> hihat."""
    b = 60.0 / BPM
    SPECIAL.clear()

    def T(bar, beat):
        return round(((bar - 1) * 4 + (beat - 1)) * b, 4)
    R, L = [], []
    for bar in range(1, bars + 2):                     # hihat 8ths, up to bar 7 beat 1.5 (the lifted way to the
        for k in range(8):                             # new tom1 pose takes ~4.4 s)
            if bar == bars + 1 and k > 1:
                break
            L.append((T(bar, 1 + 0.5 * k), "hihat", 8))
    fills = {2: {4: "double"}, 4: {2: "buzz"}, 6: {4: "double"}}
    for bar in range(1, bars + 1):
        for beat in (2, 4):
            kind = fills.get(bar, {}).get(beat)
            R.append((T(bar, beat), "snare", 72 if kind == "buzz" else 112))
            if kind:
                SPECIAL[("right", T(bar, beat))] = kind
    e = bars + 4                                       # three bars for the ways in, then the tom fill
    R += [(T(e, 1), "tom2", 108), (T(e, 3), "tom2", 112)]
    SPECIAL[("right", T(e, 1))] = "double"
    L += [(T(e, 2), "tom1", 104), (T(e, 4), "tom1", 116)]
    R += [(T(e + 4, 1), "tom3", 72), (T(e + 4, 3), "tom3", 112), (T(e + 5, 1), "tom3", 124)]
    SPECIAL[("right", T(e + 4, 1))] = "buzz"
    for bar in (e + 3, e + 4):                         # left back on the hihat under the tom3 ending (from beat 2:
        for k in range(8):                             # the lifted way back from tom1 takes ~3.6 s)
            if bar == e + 3 and k < 2:
                continue
            L.append((T(bar, 1 + 0.5 * k), "hihat", 8))
    L.append((T(e + 5, 1), "hihat", 8))
    return {"right": R, "left": L}


CYM_GAPS = {"g1": 4, "g2": 2, "g4": 2, "g3": 8}     # bars: cymbals -> drums transit, the left's hihat -> crash transit (lengthened
                                  # by main() until every way fits)


def compose_cym(g1=None, g3=None):
    """cymbal demo (2026-12-12): ride (right) + crash (left) intro, both arms home and in to the drums (cymbal rule:
    via the taught paths), the groove with right fills, the new-pose tom fill (right), the left back to the crash
    meanwhile, and both end together: crash + tom3."""
    g1 = CYM_GAPS["g1"] if g1 is None else g1
    g3 = CYM_GAPS["g3"] if g3 is None else g3
    b = 60.0 / BPM
    SPECIAL.clear()

    def T(bar, beat):
        return round(((bar - 1) * 4 + (beat - 1)) * b, 4)
    R, L = [], []
    for bar in range(1, 5):                            # intro: ride quarters (8ths at this tempo: J7 ~10 rad/s),
        for k in range(4):                             # crash on bars 1 and 3
            R.append((T(bar, 1 + k), "ride", 100 if k % 2 == 0 else 80))
    L += [(T(1, 1), "crash", 118), (T(3, 1), "crash", 112)]
    G = 5 + g1                                         # the groove: hihat (left), snare 2 and 4 with fills (right)
    for bar in range(G, G + 4):
        for k in range(8):
            L.append((T(bar, 1 + 0.5 * k), "hihat", 8))
        for beat in (2, 4):
            R.append((T(bar, beat), "snare", 112))
    SPECIAL[("right", T(G + 1, 4))] = "double"
    SPECIAL[("right", T(G + 3, 2))] = "buzz"
    R = [(t, p, 72 if SPECIAL.get(("right", t)) == "buzz" else v) for t, p, v in R]
    e = G + 4 + CYM_GAPS["g2"]                         # the right: tom2 (double), tom3 (buzz) while the left goes
    R += [(T(e, 1), "tom2", 108), (T(e, 3), "tom2", 112)]                       # hihat -> home -> crash
    SPECIAL[("right", T(e, 1))] = "double"
    e3 = e + 1 + CYM_GAPS["g4"]
    R += [(T(e3, 1), "tom3", 72), (T(e3, 3), "tom3", 112)]
    SPECIAL[("right", T(e3, 1))] = "buzz"
    end = max(e3 + 2, G + 4 + g3)
    for bar in range(e3 + 1, end):                     # tom3 quarters until the left is on the crash
        for beat in (1, 2, 3, 4):
            R.append((T(bar, beat), "tom3", 100 if beat == 1 else 80))
    R.append((T(end, 1), "tom3", 124))
    L.append((T(end, 1), "crash", 124))
    return {"right": R, "left": L}


def compose_demo():
    """stroke demo (user 2026-12-11): right hand on the snare - free x2, double x2, buzz x2, free; left hand rests."""
    b = 60.0 / BPM
    SPECIAL.clear()
    R = []
    for k, kind in enumerate(["free", "free", "double", "double", "buzz", "buzz", "free"]):
        t = round(2 * k * b, 4)                        # every 2 beats
        R.append((t, "snare", 72 if kind == "buzz" else 112))
        if kind != "free":
            SPECIAL[("right", t)] = kind
    return {"right": R, "left": []}


def fill_overlay(P, s, seg_t0, slow):
    """reshape the right hand's double / buzz contacts in a built bp.Plan (w, q[:, 6], k, ka) after the first
    contact."""
    out = []
    P.ka = np.full(len(P.q), ARM_K)
    done = set()
    for i, (t, _, p, v) in enumerate(P.ev):
        kind = SPECIAL.get((s, round(t / slow, 4)))
        if not kind:
            continue
        tc = t - seg_t0
        Ln = P.L[i + 1] if i + 1 < len(P.ev) else P.L_end
        nxt = (P.ev[i + 1][0] - P.ts[i + 1] - seg_t0) if i + 1 < len(P.ev) else tc + 1.0
        if i + 1 < len(P.ev) and P.ev[i + 1][2] != p:
            nxt -= P.t_move(p, P.ev[i + 1][2])         # the move to the next piece starts after the upswing
        avail = nxt - tc
        if kind == "double":
            d = DOUBLE
            l2, ov, tmu, tmd = d["lift2"], d["ov2"], d["t_mu"] * slow, d["t_md"] * slow
            x = np.linspace(0, 1, 2001)
            cross = x[np.argmax(l2 + (-ov - l2) * bp.mj(x) <= 0)] * tmd
            t2 = tc + tmu + cross                      # the second contact
            rest_up = min(P.a.t_up, avail - (t2 - tc))
            if rest_up < 0.15:
                out.append((t / slow, kind, "no time after it: played as a free stroke"))
                continue

            def w(tt):
                if tt < tc + tmu:
                    return l2 * bp.mj((tt - tc) / tmu)
                if tt < t2:
                    return l2 + (-ov - l2) * bp.mj((tt - tc - tmu) / tmd)
                return Ln * bp.mj((tt - t2) / rest_up)
            t_end, soft_end = t2 + rest_up, t2 + P.a.soft_win
            k_soft = P.k_free
        else:
            d = BUZZ        # BUZZ_LAB (no vibration) gave 1 note on tom3 in the song (real run 07:01): back to BUZZ
            tset, hold, pr = d["t_set"] * slow, d["hold"] * slow, d["press"]
            rest_up = min(P.a.t_up, avail - hold)
            if rest_up < 0.2:
                out.append((t / slow, kind, "no time after it: played as a free stroke"))
                continue

            amp, wf = d["amp"], 2 * np.pi * d["freq"]

            def w(tt):
                if tt < tc + tset:
                    return -pr * bp.mj((tt - tc) / tset)
                if tt < tc + hold:
                    x = tt - tc - tset
                    env = min(1.0, x / 0.03, (tc + hold - tt) / 0.03)
                    return -pr + amp * env * 0.5 * (1 - np.cos(wf * x))
                return -pr + (Ln + pr) * bp.mj((tt - tc - hold) / rest_up)
            t_end, soft_end = tc + hold + rest_up, tc + hold
            k_soft = d["k"]
        i0, i1 = int(round(tc * HZ)), int(round(t_end * HZ))
        base = P.P[p][6]
        done.add(i)
        for j in range(i0, min(i1, len(P.q))):
            P.w[j] = w(j / HZ)
            P.q[j, 6] = base + P.sign * P.w[j]
        P.k[int(round((tc - P.a.soft_lead) * HZ)):int(round(soft_end * HZ))] = k_soft
        if kind == "buzz":
            P.ka[int(round((tc - P.a.soft_lead) * HZ)):int(round(soft_end * HZ))] = d["k_arm"]
        out.append((t / slow, kind, "ok"))
    for i, (t, _, p, v) in enumerate(P.ev):          # FREE strokes: a rebound-like upswing - fastest right
        if i in done:                                  # after the contact, slowing to the top (ease-out), and the
            continue                                   # whole arm loose for a moment after the hit
        tc = t - seg_t0
        Ln = P.L[i + 1] if i + 1 < len(P.ev) else P.L_end
        tu = P.tu[i]
        i0, i1 = int(round(tc * HZ)), min(int(round((tc + tu) * HZ)), len(P.q))
        v_imp = max(0.0, (P.w[i0 - 2] - P.w[i0]) * HZ / 2)        # rad/s down into the head
        v0 = min(REBOUND["e"] * v_imp, 2.5 * Ln / tu)              # leaves the head like a bounce
        x = (np.arange(i0, i1) / HZ - tc) / tu
        P.w[i0:i1] = (x ** 3 - 2 * x ** 2 + x) * tu * v0 + (-2 * x ** 3 + 3 * x ** 2) * Ln   # Hermite 0 -> Ln
        P.q[i0:i1, 6] = P.P[p][6] + P.sign * P.w[i0:i1]
        P.ka[max(0, i0 - int(0.02 * HZ)):i0 + int(REBOUND["arm_win"] * HZ)] = REBOUND["k_arm"]
    P.dq = np.gradient(P.q, 1 / HZ, axis=0)
    return out


def segments(notes, side=None):
    """split one arm's notes into playing segments: a new segment wherever a cymbal is entered or left, and
    (--new-poses) wherever a new-pose piece is entered or left (that way goes over the taught pose, lifted)."""
    cym = {"crash", "ride"}
    segs, cur = [], []
    for e in sorted(notes):
        new_ch = cur and e[1] != cur[-1][1] and ((side, e[1]) in NEW or (side, cur[-1][1]) in NEW)
        if cur and (new_ch or (e[1] in cym) != (cur[-1][1] in cym) or (e[1] in cym and e[1] != cur[-1][1])):
            segs.append(cur)
            cur = []
        cur.append(e)
    return segs + [cur]


# ------------------------------------------------------------------ timeline
def build(rest, lead=None, slow=1.0, verbose=True, n=(5, 4, 7), short=False, demo=False):
    """-> dict(t, q {side: (n, 7)}, k {side}, tc {side}, notes, info): the whole performance on the HZ grid, music
    t = 0 at index lead*HZ. rest: {side: current q} (the start). slow: every time x slow (practice)."""
    C, up = load()
    N = compose_cym() if CYM["on"] else compose_demo() if demo else \
        (compose_new() if NEW else compose_short()) if short else compose(*n)
    out = {}
    for s in N:
        if not N[s]:                                   # this arm rests where it hangs
            out[s] = dict(parts=[], back=np.array([rest[s]]), need=[], P_last=None, contacts=[])
            continue
        segs = segments(N[s], s)
        # the playing pieces and their stroke plans
        taught = {s: {p: contact(C, up, s, p).tolist() for p in C[s]}}
        taught[s]["up_sign"] = up[s]
        stroke = SimpleNamespace(**vars(STROKE))
        for k_ in ("t_down", "min_ioi"):              # t_up not slowed: lift away at once (no re-hit)
            setattr(stroke, k_, getattr(STROKE, k_) * slow)
        stroke.wrist_vel = STROKE.wrist_vel             # the down-swing is not slowed (loudness = tip speed)
        stroke.move_vel = STROKE.move_vel / slow
        lift_move0 = stroke.lift_move
        parts = []                                     # (kind, t_start_music, array) with music time
        cur_q, cur_piece = rest[s], None
        need, contacts = [], []
        for si, sg in enumerate(segs):
            sg = [(t * slow, p, v) for t, p, v in sg]
            p0 = sg[0][1]
            # the way to this segment's first piece
            nw = natural_way(s, cur_q, p0, rest["left" if s == "right" else "right"]) \
                if cur_piece is None and NATURAL["on"] and p0 not in ("crash", "ride") else None
            if cur_piece is None and NATURAL["on"] and nw is None and p0 not in ("crash", "ride"):
                print(f"  {s}: natural way on to {p0}: nothing clear in the twin -> the taught path")
            if nw is not None:
                W = nw
                print(f"  {s}: natural way on to {p0}: {len(W)} waypoints")
            elif cur_piece is None:
                in_W = path_in(C, up, s, p0)
                twist = np.degrees(np.abs(cur_q - in_W[0])[[2, 4, 5] if CYM["on"] else [2, 4]]).max()
                W = [cur_q] + (junction(cur_q, in_W[0], s, out_deg=20.0) if twist > 30 or CYM["on"] else []) + in_W
                # untwist (--cym-demo: always - the left hanging at J6 -21 deg hit the side tasset going direct)
                # J3 / J5 at the side only when the hanging arm is turned far from the path start
            elif cur_piece != p0 and ((s, cur_piece) in NEW or (s, p0) in NEW) \
                    and {cur_piece, p0}.isdisjoint({"crash", "ride"}):
                # 2026-12-12 real run: left hihat -> the new tom1 pose directly drove the stick into tom1. Now
                # lifted over the taught pose of each new-pose piece (the way the old song moved, which worked)
                def via(p_):
                    if s == "left" and p_ == "hihat":  # its J7 lift swings the stick under tom1: down to the
                        hh = contact(C, up, s, p_) + np.r_[0, 0, 0, 0, 0, 0, up[s] * GAP]   # hold, then
                        return [hh, straight_up(s, hh, 0.32)]                              # straight up
                    out_ = [lifted(contact(C, up, s, p_), up[s], np.degrees(HOV))]
                    if (s, p_) in NEW:                 # left: higher over its taught pose (the stick
                        hv = np.degrees(HOV) + (20.0 if s == "left" else 0.0)    # crosses tom1's face there)
                        out_.append(lifted(contact(C, up, s, p_, taught=True), up[s], hv))
                    return out_
                W = [cur_q] + via(cur_piece) + via(p0)[::-1] + [contact(C, up, s, p0) + np.r_[0, 0, 0, 0, 0, 0, up[s] * GAP]]
            elif cur_piece == p0 or {cur_piece, p0}.isdisjoint({"crash", "ride"}):
                W = [cur_q, contact(C, up, s, p0) + np.r_[0, 0, 0, 0, 0, 0, up[s] * GAP]]
            else:
                out_W = path_in(C, up, s, cur_piece)[::-1]
                in_W = path_in(C, up, s, p0)
                W = [cur_q] + out_W + junction(out_W[-1], in_W[0], s) + in_W
            vel = TRANSIT_VEL / slow
            Tw, Lw = path_dur(W, vel)
            ev = [(t, s, p, v) for t, p, v in sg]
            stroke.lift_move = (LIFT_END_HIHAT_LEFT if NEW and s == "left" and sg[-1][1] == "hihat"
                                and all(x[1] == "hihat" for x in sg) else lift_move0)
            while True:                                # bimanual_play allows a 50 ms upswing before a move: that
                P = bp.Plan(s, ev, taught, stroke)     # whips the wrist (~20 rad/s); need >= 0.15 s, else drop
                short_ = [i for i in range(len(P.ev) - 1) if P.tu[i] < 0.15 * slow]   # the next note
                if not short_:
                    break
                drop = P.ev[short_[0] + 1]
                print(f"  {s}: DROPPED {drop[2]} at {drop[0] / slow:.2f} s: no time for a calm upswing + move")
                ev = [e for e in ev if e != drop]
            t_first = P.ev[0][0] - P.ts[0] if P.ev else sg[0][0]
            seg_t0 = t_first - SETTLE - 0.3            # the stroke plan starts lifted over its first piece
            T = (P.ev[-1][0] if P.ev else sg[-1][0]) - seg_t0 + P.a.t_up + 0.4
            P.build(-seg_t0, T)                        # contact i at segment time ev_t - seg_t0
            for t_, kind_, how in fill_overlay(P, s, seg_t0, slow):
                if verbose:
                    print(f"  {s}: {kind_:6s} at {t_:6.2f} s: {how}")
            if MULTI and P.ev:
                import mj_stroke as ms
                info = ms.apply(P, s)
                if verbose:
                    for p_, (r_, err_) in info.items():
                        if p_ in {e[2] for e in P.ev}:
                            print(f"  {s} {p_}: multi-joint stroke, tip {r_:.2f} m/rad, solve error {err_ * 1000:.1f} mm")
                    sh = ms.share(P)
                    print(f"  {s}: joint travel J1-J7 (deg) {sh.round(0).astype(int).tolist()}")
            if P.dropped:
                for t_, p_, why in P.dropped:
                    print(f"  {s}: DROPPED {p_} at {t_ / slow:.2f} s: {why}")
            hold = W[-1]
            settle = polyline([hold, P.q[0]], SETTLE)
            parts.append(("way", seg_t0 - SETTLE - Tw, polyline(W, Tw), 1.0, Lw))
            parts.append(("settle", seg_t0 - SETTLE, settle, 1.0, 0))
            parts.append(("play", seg_t0, P.q, np.c_[P.k, P.ka], 0))
            contacts += [(e[0], e[2]) for e in P.ev]       # (real time after the music start, piece)
            need.append((si, p0, Tw, seg_t0 - SETTLE - Tw))
            cur_q = P.q[-1]
            cur_piece = (P.ev[-1][2] if P.ev else p0)
        # back home at the end: down to the hold pose of the last piece, its path out
        nb = natural_way(s, rest[s], cur_piece, rest["left" if s == "right" else "right"]) \
            if NATURAL["on"] and cur_piece and cur_piece not in ("crash", "ride") else None
        if NATURAL["on"] and cur_piece and nb is None and cur_piece not in ("crash", "ride"):
            print(f"  {s}: natural way off from {cur_piece}: nothing clear in the twin -> the taught path")
        if nb is not None:
            back = [cur_q] + nb[::-1]
            print(f"  {s}: natural way off from {cur_piece}: {len(nb)} waypoints")
        else:
            pin = path_in(C, up, s, cur_piece)
            back = [cur_q, contact(C, up, s, cur_piece) + np.r_[0, 0, 0, 0, 0, 0, up[s] * GAP]] + pin[::-1] \
                + (junction(pin[0], rest[s], s, out_deg=20.0) if CYM["on"] else []) + [rest[s]]
        Tb, Lb = path_dur(back, TRANSIT_VEL / slow)
        out[s] = dict(parts=parts, back=polyline(back, Tb), need=need, P_last=cur_piece, contacts=contacts)
    # music t0: the earliest "way" of either arm starts at lead (>= 1 s after the start)
    t_min = min(p[1] for s in out for p in out[s]["parts"])
    lead = (1.0 - t_min) if lead is None else lead
    t_end = max(p[1] + len(p[2]) / HZ for s in out for p in out[s]["parts"])
    n_play = int(round((lead + t_end) * HZ)) + 1
    res = dict(q={}, k={}, lead=lead, gaps={}, notes=N, slow=slow)
    for s, o in out.items():
        q = np.full((n_play, 7), np.nan)
        k = np.ones((n_play, 2))                       # J7 stiffness k, J1-J6 stiffness k_arm
        last_end = 0
        gaps = []
        for pi, (kind, t0, arr, kk, _) in enumerate(o["parts"]):
            i0 = int(round((lead + t0) * HZ))
            if i0 < last_end and last_end - i0 > 0.05 * HZ:
                gaps.append((kind, (last_end - i0) / HZ, pi // 3))
            if i0 < last_end:
                i0 = last_end                          # overlap: the plan is infeasible here (reported)
            i1 = min(i0 + len(arr), n_play)
            q[i0:i1] = arr[:i1 - i0]
            k[i0:i1] = kk if np.isscalar(kk) else kk[:i1 - i0]
            last_end = i1
        # holes (waiting): hold the previous pose; the start before the first way: the rest pose
        if not o["parts"]:
            q[:] = rest[s]
        first = np.argmax(~np.isnan(q[:, 0]))
        q[:first] = rest[s]
        for i in range(first, n_play):
            if np.isnan(q[i, 0]):
                q[i] = q[i - 1]
        res["q"][s] = np.vstack([q, o["back"]])
        res["k"][s] = np.r_[k, np.ones((len(o["back"]), 2))]
        res["gaps"][s] = gaps
        if verbose:
            for si, p0, Tw, tw in o["need"]:
                print(f"  {s}: way to {p0:6s} {Tw:5.1f} s, starts at music t {tw / slow:+6.1f} s")
            for kind, late, _ in gaps:
                print(f"  {s}: !! {kind} starts {late:.2f} s late (not enough time before it)")
    sec = {("left", 1): 0, ("right", 1): 1, ("left", 2): 2}     # which solo section covers each transit
    res["late_seg"] = next((sec.get((s, w), 0) for s in res["gaps"] for _, _, w in res["gaps"][s]), None)
    n = max(len(v) for v in res["q"].values())
    for s in res["q"]:
        q = res["q"][s]
        res["q"][s] = np.vstack([q, np.repeat(q[-1:], n - len(q), 0)])
        res["k"][s] = np.r_[res["k"][s], np.ones((n - len(res["k"][s]), 2))]
    res["t"] = np.arange(n) / HZ
    for s in out:                                      # the contacts are where the notes are (time-base check)
        res.setdefault("contacts", {})[s] = out[s]["contacts"]
    return res


def guard_check(res, rest):
    """twin check of the whole performance, split at the hanging poses the arms pass (rests, taught path starts):
    the skirt rule lets a path leave / reach a hanging pose, so each piece between two of them is its own path."""
    import twin_guard as tg
    g = tg.Guard()
    g.baseline(rest)
    C, up = load()
    hang = {s: [rest[s], np.radians([-8, 6, 1, 24, -4, 26, 53]) * bp.s2.MIRROR[s]] for s in rest}
    for s in rest:
        for p in C[s]:
            hang[s].append(path_in(C, up, s, p)[0])
        for w in hang[s]:
            g.baseline({s: w})
    step = HZ // 20
    nq = len(res["q"]["right"])
    g.skip_stick_margin = True          # the real stick was at every hit pose and along every taught path
    bad = []
    for s in res["q"]:                  # each arm alone, cut at the exact ticks it is at a hanging pose
        keep, cuts = set(range(0, nq, step)) | {nq - 1}, {0, nq - 1}
        for w in hang[s]:
            dist = np.abs(res["q"][s] - w).max(1)
            m = np.where(dist < np.radians(0.5))[0]
            keep |= set(m.tolist())
            cuts |= set(m.tolist())
        idx = np.array(sorted(keep))
        cut = sorted(set(int(np.searchsorted(idx, c)) for c in cuts))
        Qs = res["q"][s][idx]
        for a_, b_ in zip(cut[:-1], cut[1:]):
            if b_ - a_ < 1:
                continue
            for x in g.check_path({s: list(Qs[a_:b_ + 1])}, "song"):
                bad.append((int(idx[x[0] + a_]) // step,) + tuple(x[1:]))
    taught = {s: np.array([w for p in C[s] for w in path_in(C, up, s, p)]) for s in rest}

    def on_taught(x):                   # a skirt point ON a hand-taught path the real arm already went along, still
        sd = x[3].split()[0]            # >= 50 mm from the skirt: accepted (user-guided paths, like the stick margin)
        if x[2] != "skirt" or x[-1] < 50:
            return False
        qx = res["q"][sd][x[0] * step]
        return np.degrees(np.abs(taught[sd] - qx).max(1)).min() < 1.0
    acc = [x for x in bad if on_taught(x)]
    bad = [x for x in bad if not on_taught(x)]
    if acc:
        print(f"guard: {len(acc)} skirt point(s) on hand-taught paths accepted (>= 50 mm), min "
              f"{min(x[-1] for x in acc)} mm")
    Q = {s: list(res["q"][s][::step]) for s in res["q"]}     # both arms together: the arms against each other
    bad += [x for x in g.check_path(Q, "song") if x[2] != "skirt"]
    g.skip_stick_margin = False
    ok = tg.report(bad, "song (twin: armour / other arm / skirt; stick margin skipped)")
    if bad:
        ts = sorted(set(round(b[0] / 20, 1) for b in bad))
        print("  blocked at t (s):", ts[:12], "..." if len(ts) > 12 else "")
    return ok, bad


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("what", choices=["plan", "video", "play"])
    ap.add_argument("--slow", type=float, default=1.0)
    ap.add_argument("--midi", action="store_true")
    ap.add_argument("--no-midi", action="store_true", help="play even without the DED-70 MIDI input")
    ap.add_argument("--demo", action="store_true", help="stroke demo: right snare free x2, double x2, buzz x2, free")
    ap.add_argument("--long", action="store_true", help="the full re-arrangement (~100 s, cymbal switches); "
                    "default: the short excerpt (ride + snare / toms, ~25 s)")
    ap.add_argument("--cam", default="real", choices=["real", "operator"], help="video: the RealSense's fixed view, "
                    "or a moving camera operator (orbits, pushes in, follows the playing hand)")
    ap.add_argument("--cym-demo", action="store_true", help="ride + crash demo (compose_cym); with --new-poses")
    ap.add_argument("--natural-way", action="store_true", help="on / off stage in one smooth twin-checked move "
                    "(stick >= 30 mm from the aligned kit) instead of the taught paths")
    ap.add_argument("--new-poses", action="store_true", help="right tom2 / tom3, left tom1 at the 2026-12-12 MIDI-checked "
                    "12-10-like poses (data/robot/pose_new_20261212.json); the rest as taught")
    a = ap.parse_args()
    sys.modules.setdefault("real_song", sys.modules[__name__])   # real_song_video reads NEW / SPECIAL from here
    NATURAL["on"] = a.natural_way
    CYM["on"] = a.cym_demo
    if a.new_poses:
        for s_, d_ in json.loads(NEW_POSES.read_text())["poses"].items():
            for p_, r_ in d_.items():
                NEW[(s_, p_)] = np.array(r_["q_contact"], float)
        global OUT
        OUT = OUT.parent / "real3"
        print("new poses:", sorted(NEW))
    duo, log_f = None, None
    if a.what in ("plan", "video"):
        rest = {"right": np.radians([-5, 8, -19, 21, 21, 1, 51]), "left": np.radians([7, -1, -13, 16, 3, -3, 3])}
    else:                                              # play: start from where the arms really hang (motors off)
        import csv
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_path = ROOT / f"data/robot/{stamp}_real_song.csv"
        log_f = open(log_path, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
        duo = bp.Duo(["right", "left"], log)
        rest = {s: duo.q(s) for s in ("right", "left")}
        for s in rest:
            print(f"{s} now {np.degrees(rest[s]).round().astype(int).tolist()}")
    n = [5, 4, 7]
    for _ in range(12 if a.long else 0):                 # lengthen the solo sections until every transit fits
        res = build(rest, slow=a.slow, verbose=False, n=tuple(n))
        late = {s: [x for x in res["gaps"][s] if x[1] > 0] for s in res["gaps"]}
        if not any(late.values()):
            break
        which = res["late_seg"]
        n[which] += 1
    for _ in range(16 if a.cym_demo else 0):           # lengthen the cymbal demo's transit sections
        res = build(rest, slow=a.slow, verbose=False, short=True)
        late = [(s, x[2]) for s in res["gaps"] for x in res["gaps"][s] if x[1] > 0]
        if not late:
            break
        key = {("left", 1): "g1", ("right", 1): "g1", ("right", 2): "g2", ("right", 3): "g4", ("left", 2): "g3"}
        for s_, w_ in set(late):           # segments: right ride / snare / tom2 / tom3, left crash / hihat / crash
            CYM_GAPS[key.get((s_, w_), "g1")] += 1
    if a.cym_demo:
        print(f"cymbal demo gaps (bars): {CYM_GAPS}")
    res = build(rest, slow=a.slow, n=tuple(n), short=not a.long, demo=a.demo)
    print(f"solo sections (bars): {n}")
    T = len(res["t"]) / HZ
    print(f"total {T:.1f} s (music starts at {res['lead']:.1f} s)")
    for s in res["q"]:
        dq = np.abs(np.gradient(res["q"][s], 1 / HZ, axis=0))
        print(f"  {s}: peak J1-J6 {dq[:, :6].max():.2f} rad/s, J7 {dq[:, 6].max():.1f} rad/s; "
              f"J7 range {np.degrees(res['q'][s][:, 6].min()):.0f}..{np.degrees(res['q'][s][:, 6].max()):.0f} deg")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "real_song_plan.npz", t=res["t"], q_right=res["q"]["right"], q_left=res["q"]["left"],
             k_right=res["k"]["right"], k_left=res["k"]["left"], lead=res["lead"], slow=res["slow"])
    ok, _ = guard_check(res, rest)
    print("guard:", "clear" if ok else "BLOCKED")
    if a.what == "video":
        import real_song_video as rv
        rv.render(res, OUT / (("cym_demo_" if a.cym_demo else "") + ("real_song_twin_operator.mp4" if a.cam == "operator"
                                                                     else "real_song_twin.mp4")),
                  camera=a.cam)
    if a.what == "play":
        if not ok:
            duo.off()
            raise SystemExit("twin check failed: not moving")
        play(duo, res, rest, a, log_path)
        log_f.close()


def play(duo, res, rest, a, log_path):
    """both arms along the planned performance: PD at the plan's J7 stiffness k(t) (gains(k)), plus pose_kit's
    integral (gravity) term on J1-J6; MIDI recorded and scored against the planned contacts. Ctrl-C: damp, off."""
    from kit_check_ui import KI, FF_MAX
    sides = ("right", "left")
    n = len(res["t"])
    Q = res["q"]
    DQ = {s: np.gradient(Q[s], 1 / HZ, axis=0) for s in sides}
    dq_max = {s: 3.0 + 1.5 * np.abs(DQ[s]).max() for s in sides}
    lim = FF_MAX * bp.TAU_PEAK[:7]
    I = {s: np.zeros(7) for s in sides}
    last = {s: None for s in sides}
    z = np.zeros(7)
    kp1, kd1 = bp.gains(1.0)
    notes, midi = [], None
    try:
        import mido
        name = next(x for x in mido.get_input_names() if "USB MIDI" in x)
        midi = mido.open_input(name, callback=lambda m: notes.append((time.monotonic(), m)))
        print("MIDI:", name)
    except Exception as e:                             # noqa: BLE001
        print("MIDI: none (", repr(e), ")")
        if not a.no_midi:                              # a run without the drum recording is wasted (2026-12-11 07:5x)
            duo.off()
            raise SystemExit("the DED-70 USB MIDI is not connected - not moving (plug it in, or --no-midi)")
    t_play = None
    try:
        for arm in duo.arms.values():
            arm.oa.enable_all()
        time.sleep(0.1)
        for arm in duo.arms.values():
            arm.oa.recv_all(2000)
        print("MOTORS ON")
        duo.run(lambda s, t: (rest[s], z, z, kp1 * 0.3, kd1), 1.5, "ramp")

        free_at = {s: set() for s in sides}            # contact ticks of FREE strokes: rebound release there
        up = {s: (1.0 if s == "right" else -1.0) for s in sides}
        for s in sides:
            for t_, _p in res["contacts"][s]:
                if SPECIAL.get((s, round(t_ / res["slow"], 4)), "free") == "free":
                    free_at[s].add(int(round((res["lead"] + t_) * HZ)))
        st = {s: dict(free_from=None, rel=(0, 0.0), cache=(-1, None), n_free=[]) for s in sides}
        RB = REBOUND

        def fn(s, t):
            i = min(int(t * HZ), n - 1)
            S = st[s]
            if S["cache"][0] == i:                     # duo.run asks twice per tick
                return S["cache"][1]
            kp, kd = bp.gains(res["k"][s][i, 0])
            ka = res["k"][s][i, 1]
            kp[:6] *= ka
            kd[:6] *= np.sqrt(ka)
            qd, dqd = Q[s][i].copy(), DQ[s][i].copy()
            q, dq = duo.arms[s].state()[:2]
            dt = 0.0 if last[s] is None else (i - last[s]) / HZ
            e = (qd - q[:7]) * dt
            e[6] = 0.0                                 # no integral on the striking wrist
            I[s][:] = np.clip(I[s] + KI * e, -lim, lim)
            last[s] = i
            if RB["on"] and i in free_at[s]:           # rebound: J7 let go at contact (damping only) while the
                S["free_from"] = i                     # stick rises off the head, then caught at its apex
            if S["free_from"] is not None:
                el = (i - S["free_from"]) / HZ
                rising = up[s] * dq[6] > 0.3
                if el < RB["min_win"] or (rising and el < RB["win"]):
                    qd[6], dqd[6] = q[6], 0.0
                    kp[6], kd[6] = 0.0, bp.KD[6] * RB["kd"]
                else:
                    S["rel"] = (i, q[6] - Q[s][i, 6])
                    S["n_free"].append(el)
                    S["free_from"] = None
            r0, off = S["rel"]
            if S["free_from"] is None and off and i - r0 < 4 * RB["catch"] * HZ:
                qd[6] += off * np.exp(-(i - r0) / (RB["catch"] * HZ))
            out = (qd, dqd, I[s].copy(), kp, kd)
            S["cache"] = (i, out)
            return out
        t_play = time.monotonic()
        print(f"playing {n / HZ:.1f} s (music starts at {res['lead']:.1f} s)")
        duo.run(fn, n / HZ, "play", dq_max)
        for s in sides:
            if st[s]["n_free"]:
                print(f"{s}: rebound release {np.mean(st[s]['n_free']) * 1000:.0f} ms on average "
                      f"({len(st[s]['n_free'])} strokes)")
        duo.run(lambda s, t: (Q[s][-1], z, I[s], kp1 * 0.3, kd1), 1.0, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> both arms damp 1.5 s (support them), then motors off")
        duo.damp()
    finally:
        duo.off()
        print(f"motors disabled\nlog: {log_path}")
    if midi is None or t_play is None:
        return
    time.sleep(0.3)
    midi.close()
    hits = [(tm - t_play - res["lead"], m.note, m.velocity) for tm, m in notes
            if m.type == "note_on" and m.velocity > 0]
    plan = sorted((t, s, p) for s in sides for t, p in res["contacts"][s])
    used, lat, miss = set(), [], []
    for tc, s, p in plan:
        c = [i for i, (t, nt, _) in enumerate(hits) if i not in used and -0.10 < t - tc < 0.20
             and (p not in PITCH or nt in PITCH[p])]    # same piece only (2026-12-12: hihat took the snare's)
        if not c:
            miss.append((round(tc, 2), s, p))
            continue
        i = min(c, key=lambda i: abs(hits[i][0] - tc))
        used.add(i)
        lat.append(hits[i][0] - tc)
    print(f"MIDI: {len(hits)} notes, planned hits {len(plan)}, matched {len(lat)}, missed {len(miss)}, "
          f"extra {len(hits) - len(used)}" + (f"; latency median {np.median(lat) * 1000:.0f} ms" if lat else ""))
    for x in miss[:12]:
        print("   missed", x)
    with open(Path(str(log_path).replace(".csv", "_midi.json")), "w") as f:
        json.dump(dict(hits=hits, plan=plan, missed=miss), f)
    save_mid([(t + res["lead"], nn, v) for t, nn, v in hits], Path(str(log_path).replace(".csv", ".mid")))


def save_mid(hits, path):
    """the DED-70 notes as a standard MIDI file (drum channel 10, 120 BPM grid: 960 ticks per second)."""
    import mido
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    ev = []
    for t, nn, v in hits:
        tk = int(round(max(t, 0) * 960))
        ev += [(tk, 1, nn, v), (tk + 48, 0, nn, 0)]
    now = 0
    for tk, on, nn, v in sorted(ev, key=lambda e: (e[0], e[1])):
        tr.append(mido.Message("note_on" if on else "note_off", note=nn, velocity=v, channel=9, time=tk - now))
        now = tk
    mf.save(path)
    print(f"MIDI file: {path}")


if __name__ == "__main__":
    main()
