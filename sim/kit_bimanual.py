"""Both OpenArm v1 arms + the full DED-70 kit in MuJoCo: model, strike targets, IK, reachability, kit placement.

Robot: official OpenArm v1 bimanual MJCF; every arm joint torque-driven (MIT mode with the real gains, 250 Hz, see
play()). Stick: 40 cm, 50 g, held at each hand's TCP along its z axis, hanging from a passive hinge about the wrist-
pitch (J7) axis with the IDENTIFIED grip (data/robot/contact_v1_left.json: k 1.1 N m/rad, b 0.0017, friction 0.22 N m)
-- a PLACEHOLDER for the V1 gripper (its CAD replaces the hinge later; only `_stick()` changes).
Kit: sim/ded70.py with every head / cymbal collidable and the identified head contact (223500 N/m, 74 N s/m).
Kit placement: the DED-70 layout fixes every piece relative to the snare; where the snare sits relative to the
robot is chosen by place() (grid search: as many (arm, piece) pairs reachable as possible, with margin).

Strike target of a piece: on its face, STRIKE_R x radius from the centre toward the robot (pads near the centre,
cymbals on the bow / edge), the stick tip touching the face, the stick tilted ELEV deg above the face plane.
ik(): least squares over the 7 joints (tip position hard, stick elevation soft, posture soft), several starts, then a
collision check (arm links, sticks, kit); `reach` = tip error < 5 mm, elevation within [3, 40] deg, no collision.

  .venv/bin/python sim/kit_bimanual.py place        -> sim/out/kit/placement.csv (grid), best snare position
  .venv/bin/python sim/kit_bimanual.py reach        -> sim/out/kit/reach.csv  (arm x piece at the chosen place)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ded70  # noqa: E402
import drum_sim as ds  # noqa: E402

ROOT = Path(__file__).resolve().parent
MJCF = ds.MJCF.parent.parent / "v1" / "openarm_bimanual.xml"
OUT = ROOT / "out" / "kit"
SIDES = ("right", "left")
STICK_L, STICK_R, STICK_M = 0.40, 0.007, 0.05
# MIT gains for kit playing: 2 x robot/arm_bringup.py (openarm_zmq defaults), kd x sqrt(2); still far inside the
# DM motors' MIT range (kp <= 500). x1 lagged fast strokes by 10-20 ms (2026-11-29 gain test).
GAIN_BASE = 2.0
KP = GAIN_BASE * np.array([70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0])
KD = np.sqrt(GAIN_BASE) * np.array([3.5, 3.0, 2.5, 2.5, 1.0, 0.8, 0.8])
TAU_MAX = np.array([40, 40, 27, 27, 7, 7, 7.0])
# joint speed limits (rad/s): J7 DM4310 no-load 20.9; others conservative placeholders as in retarget_mmip
VMAX = np.array([4.0, 4.0, 5.0, 5.0, 12.0, 12.0, 16.0])
# opt-in (2026-12-10, user: plan only what the real arm can play): KIT_VMAX="j1,..,j7" rad/s, e.g. the fastest the real
# arm has done in robot/stroke_lab_mj.py (5.5 rad/s) with margin on the big joints; the E4 default stays above
if os.environ.get("KIT_VMAX"):
    VMAX = np.array([float(x) for x in os.environ["KIT_VMAX"].split(",")])
PIECES = {"snare": "head", "tom1": "ded70_tom1_head", "tom2": "ded70_tom2_head", "tom3": "ded70_tom3_head",
          "hihat": "ded70_hihat_cymbal", "crash": "ded70_crash_cymbal", "ride": "ded70_ride_cymbal"}
BODY_OF = {"snare": "pad", **{p: f"ded70_{p}" for p in PIECES if p != "snare"}}
# MMIP drum classes (music_preprocessing.KIT) -> DED-70 piece
CLASS_PIECE = {"snare": "snare", "hh_closed": "hihat", "hh_open": "hihat", "tom_high": "tom1", "tom_mid": "tom2",
               "tom_low": "tom3", "crash": "crash", "ride": "ride"}
STRIKE_R = {"snare": 0.25, "tom1": 0.25, "tom2": 0.25, "tom3": 0.25, "hihat": 0.45, "crash": 0.6, "ride": 0.45}
if os.environ.get("KIT_STRIKE_R_PADS"):      # opt-in: strike the pads nearer the centre (CAD rim 25 mm high)
    STRIKE_R.update({p: float(os.environ["KIT_STRIKE_R_PADS"]) for p in ("snare", "tom1", "tom2", "tom3")})
# cymbals 0.65 / 0.75 / 0.55 -> 0.45 / 0.6 / 0.45 (2026-11-29): with the side offset the hi-hat point sat ~1.5 cm from the
# edge and a 3 cm tracking error after the soft post-impact window slid the stick past it (25 missed right-hand hits)
ELEV, ELEV_LO, ELEV_HI = 12.0, 3.0, 40.0
# KIT_ELEV (opt-in): the DED70 CAD pads have a rim 25 mm above the head - at 12 deg the shaft lands on the rim
ELEV = float(os.environ.get("KIT_ELEV", ELEV))
# KIT_ELEV_PADS (opt-in): the hit elevation on the pads only (the cymbals have no rim and keep ELEV)
ELEV_PIECE = ({p: float(os.environ["KIT_ELEV_PADS"]) for p in ("snare", "tom1", "tom2", "tom3")}
              if os.environ.get("KIT_ELEV_PADS") else {})
LAT_FLIP = set(p for p in os.environ.get("KIT_LAT_FLIP", "").split(",") if p)   # T1 (2026-11-30), default off
SIDE_OFFSET = 0.3                 # x radius: left hand strikes left of centre, right hand right of it
# nominal arm pose (right; left mirrored): upper arm forward-down, elbow bent, wrist neutral
Q_NOM = np.array([0.4, 0.15, 0.0, 1.2, 0.0, 0.0, 0.0])
MIRROR = np.array([-1, -1, -1, 1, -1, -1, -1.0])        # left = mirror of right (as robot/sim2real.MIRROR)
SNARE_DEFAULT = [0.55, 0.0, 0.10]
CAM = dict(lookat=[0.38, 0.0, 0.30], distance=1.45, azimuth=150, elevation=-28)   # front-left, above


def arm_joints(side):
    return [f"openarm_{side}_joint{i}" for i in range(1, 8)]


# CAD stick mount (KIT_STICK=cad, 2026-12-09; default off = E4 geometry). From the V11.2 CAD assembly
# (~/Downloads/Rebound_Current_MuJoCo/Rebound.xml, "Rebound_Current"): the stick is PERPENDICULAR to the forearm,
# through the rocker axis (parallel to J7), tip 280 mm out along +x of our link7, rocker origin at `pos` in our link7
# frame (mean over poses; the two models' J7 placement differs by up to ~15 mm in y). The E4 mount (stick along the
# hand_tcp z, i.e. coaxial with the forearm) is ~43 cm off at the tip. Frame "stick_mount_<side>": z = towards the tip,
# y = rocker axis, so every tcp-z based helper (stick_u, elevation) works unchanged.
CAD_MOUNT = {"right": [0.0161, -0.0181, 0.1411], "left": [0.0159, 0.0060, 0.1376]}
STICK_MOUNT = None


def use_cad_stick():
    """Mount the stick as in the CAD (call before build() / Kit())."""
    global STICK_MOUNT
    STICK_MOUNT = CAD_MOUNT
    return STICK_MOUNT


if os.environ.get("KIT_STICK", "") == "cad":
    use_cad_stick()

# Camera-measured stick (KIT_STICK_CAL=1 with KIT_STICK=cad, 2026-12-10; default off): robot/stick_calib.py measured the
# real tip at fixed points of link7 (data/robot/stick_calib.json "tip_link7", rigid fit, ~2 cm rms). The rocker origin
# stays at CAD_MOUNT; the stick is turned (the rocker axis kept as close to link7 y as possible) and its tip length set
# so the tip site lands on the measured point.
CAL_MOUNT = None


def use_stick_cal(path=None):
    global CAL_MOUNT
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "data/robot/stick_calib.json"
    J = json.loads(path.read_text())
    CAL_MOUNT = {}
    for side in SIDES:
        piv = np.array(CAD_MOUNT[side])
        v = np.array(J[side]["tip_link7"]) - piv
        z = v / np.linalg.norm(v)
        y = np.array([0, 1.0, 0]) - z * z[1]
        y /= np.linalg.norm(y)
        CAL_MOUNT[side] = (piv.tolist(), np.column_stack([np.cross(y, z), y, z]), float(np.linalg.norm(v)))
    return CAL_MOUNT


if os.environ.get("KIT_STICK", "") == "cad" and os.environ.get("KIT_STICK_CAL", "") not in ("", "0"):
    use_stick_cal(None if os.environ["KIT_STICK_CAL"] == "1" else os.environ["KIT_STICK_CAL"])


def _stick(spec, side, grip):
    """Stick at the TCP along its z (OpenArm v1 hand_tcp: z points out of the fingers), or as in the CAD."""
    if STICK_MOUNT is not None:
        R = np.column_stack([(0, 0, -1), (0, 1, 0), (1, 0, 0)]).astype(float)   # mount x, y, z in link7
        pos = STICK_MOUNT[side]
        if CAL_MOUNT is not None:
            pos, R, _ = CAL_MOUNT[side]
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, np.ascontiguousarray(R).flatten())
        ee = spec.body(f"openarm_{side}_link7").add_body(name=f"stick_mount_{side}", pos=pos,
                                                          quat=qt.tolist())
        for g in spec.geoms:                       # the v1 hand / fingers are not on the robot (V11.2 gripper instead)
            b = g.parent.name if hasattr(g, "parent") and g.parent is not None else ""
            if b.startswith((f"openarm_{side}_hand", f"openarm_{side}_left_finger", f"openarm_{side}_right_finger")):
                g.contype, g.conaffinity = 0, 0
    else:
        ee = spec.body(f"openarm_{side}_hand_tcp")
    p0, p1 = [0, 0, STICK_SPAN[0]], [0, 0, STICK_SPAN[1]]
    if CAL_MOUNT is not None and STICK_MOUNT is not None:
        p1 = [0, 0, CAL_MOUNT[side][2]]
    if grip is None:
        ee.add_geom(name=f"stick_{side}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[STICK_R, 0, 0], mass=STICK_M,
                    fromto=[*p0, *p1], rgba=[0.85, 0.7, 0.45, 1])
        ee.add_site(name=f"tip_{side}", pos=p1)
        return
    sb = ee.add_body(name=f"stick_{side}_body", gravcomp=STICK_GRAVCOMP)
    jt = sb.add_joint(name=f"grip_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, pos=[0, 0, 0],
                      axis=[0, 1, 0] if STICK_MOUNT is not None else _J7_AXIS[side],
                      stiffness=grip[0], damping=grip[1], frictionloss=grip[2],
                      armature=PIVOT_ARMATURE if tuple(grip) == PIVOT else 0.0)
    if PIVOT_RANGE is not None:
        jt.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        jt.range = [-PIVOT_RANGE, PIVOT_RANGE]
    sb.add_geom(name=f"stick_{side}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[STICK_R, 0, 0], mass=STICK_M,
                fromto=[*p0, *p1], rgba=[0.85, 0.7, 0.45, 1])
    sb.add_site(name=f"tip_{side}", pos=p1)
    for b in (f"openarm_{side}_left_finger", f"openarm_{side}_right_finger", f"openarm_{side}_hand",
              f"openarm_{side}_link7", f"openarm_{side}_link6"):
        spec.add_exclude(bodyname1=f"stick_{side}_body", bodyname2=b)


def _j7_axes():
    m = mujoco.MjModel.from_xml_path(str(MJCF))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    out = {}
    for s in SIDES:
        R = d.xmat[m.body(f"openarm_{s}_hand_tcp").id].reshape(3, 3)
        out[s] = (R.T @ d.xaxis[m.joint(f"openarm_{s}_joint7").id]).tolist()
    return out


_J7_AXIS = _j7_axes()


# PLACEHOLDER pivot until the V1 gripper CAD is imported: a DM4310 in MIT mode holding the stick about the wrist-pitch
# axis (kp 8 N m/rad, kd 0.01, gear friction 0.05 N m, reflected rotor inertia 1e-3 kg m^2, cf. sim/dm4310_pivot_check).
# kp 8: at kp 2 the stick + pivot resonate at ~5.6 Hz and fast singles (< 0.24 s per hand) lag and miss; kp 8 plays
# 0.12 s singles with some "whip" gain, kp 30 / a rigid stick play them too softly (2026-11-29 check, snare, right arm).
# The identified FINGER grip (k 1.1, friction 0.22 N m) has a stiction band of 0.2 rad: a fast lateral swing knocks the
# stick ~16 cm up and friction keeps it there, so the full-kit pipeline does not use it ("identified" still can).
# V11.2 passive rocker (2026-12-07, kit_bimanual.use_v112()): CAD-derived ESTIMATES, NOT MEASURED (P0/P1 pending;
# analysis/report/hardware/v112_geometry.txt). Rocker axis parallel to J7, +/-16 deg limit, no motor: the stick is held
# by the TPU pads' rocking stiffness + friction at the current clamp (pads ~0.42 mm compressed each = J8 at full
# close, how the robot is set up on 2026-12-07). Stick: 405 mm, axis 125 mm from the butt (tip 280 mm out),
# 48 g. Assumption: the rocker axis sits at the old hand_tcp origin (replace with robot/stick_calib.py's tip).
V112 = dict(k=3.3, b=0.02, friction=1.0, range_deg=16.0, butt=0.125, tip=0.280, R=0.00718, M=0.048)
PIVOT = (8.0, 0.1, 0.05)   # damping 0.01 -> 0.1 (2026-11-29): with the phase-dependent gains, double strikes 12 % -> 3.7 %
PIVOT_ARMATURE = 1e-3
STICK_SPAN = (-0.02, STICK_L - 0.02)   # stick along the tcp z, from the grip point (m)
PIVOT_RANGE = None                     # rad, symmetric joint limit of the grip hinge (None = unlimited)
STICK_GRAVCOMP = 1.0                   # 1: the DM4310 pivot holds the stick's weight; 0: passive rocker
GRIP_MODEL = "pivot"


def use_v112(**over):
    """Switch the grip to the V11.2 passive rocker (estimates, see V112). Call before build() / Kit()."""
    global PIVOT, PIVOT_ARMATURE, STICK_SPAN, PIVOT_RANGE, STICK_GRAVCOMP, STICK_R, STICK_M, STICK_L, GRIP_MODEL
    v = {**V112, **over}
    PIVOT, PIVOT_ARMATURE = (v["k"], v["b"], v["friction"]), 0.0
    STICK_SPAN, PIVOT_RANGE = (-v["butt"], v["tip"]), np.radians(v["range_deg"])
    STICK_GRAVCOMP, STICK_R, STICK_M, STICK_L = 0.0, v["R"], v["M"], v["butt"] + v["tip"]
    GRIP_MODEL = "v112"
    return v


if os.environ.get("KIT_GRIP", "").startswith("v112"):     # e.g. KIT_GRIP=v112 or v112:k=5,friction=0.6
    _g = os.environ["KIT_GRIP"]
    use_v112(**({k: float(v) for k, v in (kv.split("=") for kv in _g.split(":", 1)[1].split(","))} if ":" in _g else {}))


def build(snare_top=SNARE_DEFAULT, layout=None, grip="pivot", contact=None, dt=0.0005):
    c = contact or ds.load_contact()
    if grip == "identified":
        grip = c["grip"]
    elif grip == "pivot":
        grip = PIVOT
    spec = mujoco.MjSpec.from_file(str(MJCF))
    spec.option.timestep = dt
    for act in list(spec.actuators):
        spec.delete(act)
    for j in [j.name for j in spec.joints]:
        spec.add_actuator(name=f"tau_{j}", target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrllimited=True,
                          ctrlrange=[-50, 50])
    for s in SIDES:
        _stick(spec, s, grip)
    if os.environ.get("KIT_ROBOT_MESH", "") == "cad":      # CAD armour / head / skirt (+ collision), sim/robot_cad.py
        import robot_cad
        robot_cad.add(spec)
    L = layout or ded70.load_layout()
    L = {**L, "snare": {**L["snare"], "position": list(map(float, snare_top))}}
    ded70.add_ded70(spec, snare_top, head_solref=[-c["head_k"], -c["head_b"]], layout=L)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], pos=[0, 0, L["floor_z"]],
                            rgba=[0.3, 0.32, 0.35, 1], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0.6, 0.0, 1.5], dir=[-0.3, 0, -1], diffuse=[0.8, 0.8, 0.8])
    spec.worldbody.add_light(pos=[1.5, -1.0, 1.0], dir=[-1, 0.6, -0.6], diffuse=[0.4, 0.4, 0.4])
    return spec.compile()


class Kit:
    """Compiled model + index helpers + strike targets."""

    def __init__(self, snare_top=SNARE_DEFAULT, **kw):
        self.snare_top = np.asarray(snare_top, float)
        self.m = build(snare_top, **kw)
        m = self.m
        self.d = mujoco.MjData(m)
        mujoco.mj_forward(m, self.d)
        self.qi = {s: np.array([m.jnt_qposadr[m.joint(n).id] for n in arm_joints(s)]) for s in SIDES}
        self.vi = {s: np.array([m.jnt_dofadr[m.joint(n).id] for n in arm_joints(s)]) for s in SIDES}
        self.ai = {s: np.array([m.actuator(f"tau_{n}").id for n in arm_joints(s)]) for s in SIDES}
        self.rng = {s: m.jnt_range[[m.joint(n).id for n in arm_joints(s)]] for s in SIDES}
        self.tip = {s: m.site(f"tip_{s}").id for s in SIDES}
        self.stick = {s: m.geom(f"stick_{s}").id for s in SIDES}
        self.tcp = {s: m.body(f"stick_mount_{s}" if STICK_MOUNT is not None else f"openarm_{s}_hand_tcp").id
                    for s in SIDES}
        self.geom = {p: m.geom(g).id for p, g in PIECES.items()}
        self.piece_of_geom = {v: k for k, v in self.geom.items()}
        self.targets = {p: self._target(p) for p in PIECES}
        self.arm_bodies = {s: {b for b in range(m.nbody) if m.body(b).name.startswith(f"openarm_{s}")
                               or m.body(b).name == f"stick_{s}_body"} for s in SIDES}

    def _target(self, p):
        m, d = self.m, self.d
        b = m.body(BODY_OF[p]).id
        g = self.geom[p]
        R = d.xmat[b].reshape(3, 3)
        n = R[:, 2]
        top = d.geom_xpos[g] + n * m.geom_size[g][1]
        rad = m.geom_size[g][0]
        toward = np.array([-1.0, 0, 0]) - n * (-n[0])          # robot direction projected on the face
        toward /= np.linalg.norm(toward)
        pt = top + toward * STRIKE_R[p] * rad
        return dict(point=pt, normal=n, top=top, radius=rad, toward=toward)

    def target(self, piece, side=None):
        """Strike target of `piece` for `side`: on a piece both hands may play, each hand strikes its own half
        (offset SIDE_OFFSET x radius sideways), so the two sticks never aim at the same point."""
        tg = self.targets[piece]
        if side is None:
            return tg
        lat = np.cross(tg["normal"], tg["toward"])          # in the face, perpendicular to the robot direction
        lat *= np.sign(lat[1]) if abs(lat[1]) > 1e-6 else 1.0   # +y = robot's left
        sgn = 1.0 if side == "left" else -1.0
        if piece in LAT_FLIP:                               # T1: this hand strikes the other half of the piece
            sgn = -sgn
        return {**tg, "point": tg["point"] + sgn * SIDE_OFFSET * tg["radius"] * lat}

    def stick_u(self, d, s):
        """Unit vector from the TCP towards the tip (world)."""
        return d.xmat[self.tcp[s]].reshape(3, 3)[:, 2].copy()


# nominal pose for the CAD stick mount: mean of the 5 taught real contacts (2026-12-09, J7 shifted by the fitted
# offsets of data/robot/model_calib.json, left mirrored); E4's Q_NOM was made for the old coaxial stick
Q_NOM_CAD = np.radians([-4.3, 38.4, 20.7, 64.6, -30.7, 5.2, -12.7])


# real taught contact poses {(side, piece): q} (robot/kit_teach.py). Empty = off (default, E4 unchanged); filled by a
# caller (analysis/song_showcase.py) -> the posture prior / IK seed of each piece is the pose that really hits it
TAUGHT = {}


def q_nominal(side):
    own = [q for (s, _), q in TAUGHT.items() if s == side]
    if own:
        return np.mean(own, 0)
    return (Q_NOM_CAD if STICK_MOUNT is not None else Q_NOM) * (MIRROR if side == "left" else 1.0)


def ik(kit, side, point, normal, q0=None, elev=None, w_post=0.02, starts=None, aim=0.0, qn=None):
    """Joint angles putting side's stick tip on `point` (+ stick radius along `normal`, minus aim below the face),
    the stick `elev` deg above the face plane. Returns (q, info)."""
    m = kit.m
    d = mujoco.MjData(m)
    qi, vi = kit.qi[side], kit.vi[side]
    lo, hi = kit.rng[side][:, 0] + 0.02, kit.rng[side][:, 1] - 0.02
    goal = point + normal * (STICK_R - aim)
    qn = q_nominal(side) if qn is None else np.asarray(qn, float)
    elev = ELEV if elev is None else elev
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    sin_e = np.sin(np.radians(elev))

    def fk(q):
        d.qpos[qi] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

    def res(q):
        fk(q)
        u = kit.stick_u(d, side)
        return np.r_[100 * (d.site_xpos[kit.tip[side]] - goal), 2.0 * (-u @ normal - sin_e) * 1.0,
                     w_post * (q - qn)]

    def jac(q):
        fk(q)
        mujoco.mj_jacSite(m, d, jp, None, kit.tip[side])
        mujoco.mj_jacBody(m, d, None, jr, kit.tcp[side])
        u = kit.stick_u(d, side)
        du = np.cross(jr[:, vi].T, u).T                     # d u / d q = omega x u
        return np.r_[100 * jp[:, vi], 2.0 * (-(normal @ du))[None], w_post * np.eye(7)]
    best = None
    for qs in (starts or [q0 if q0 is not None else qn, qn, qn + np.r_[0.3, 0, 0, -0.3, 0, 0, 0] * (MIRROR if side == "left" else 1),
                          qn + np.r_[-0.2, 0.2, 0.3, 0.3, 0, 0, 0] * (MIRROR if side == "left" else 1)]):
        if qs is None:
            continue
        r = least_squares(res, np.clip(qs, lo, hi), jac=jac, bounds=(lo, hi), method="trf", max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    q = best.x
    fk(q)
    err = float(np.linalg.norm(d.site_xpos[kit.tip[side]] - goal) * 1000)
    e = float(np.degrees(np.arcsin(np.clip(-kit.stick_u(d, side) @ normal, -1, 1))))
    return q, dict(tip_err_mm=err, elev_deg=e)


def collisions(kit, qs, allow=()):
    """Contacts at the arm poses qs {side: q}: list of (body1, body2) except stick-tip / allowed piece pairs."""
    m = kit.m
    d = mujoco.MjData(m)
    for s, q in qs.items():
        d.qpos[kit.qi[s]] = q
    mujoco.mj_forward(m, d)
    out = []
    allow_g = {kit.geom[p] for p in allow}
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        if c.dist > -0.002:                      # touching (the tip on its target face) is fine
            continue
        if {g1, g2} & set(kit.stick.values()) and {g1, g2} & allow_g:
            continue
        out.append((m.body(m.geom_bodyid[g1]).name, m.body(m.geom_bodyid[g2]).name, round(float(c.dist) * 1000, 1)))
    return out


def reach_table(kit, park=None):
    """Every (arm, piece): IK at the strike target, the other arm parked at its nominal pose."""
    rows, sols = [], {}
    for s in SIDES:
        other = [o for o in SIDES if o != s][0]
        for p, tg in kit.targets.items():
            q, info = ik(kit, s, tg["point"], tg["normal"])
            col = collisions(kit, {s: q, other: (park or {}).get(other, q_nominal(other))}, allow=(p,))
            ok = info["tip_err_mm"] < 5 and ELEV_LO <= info["elev_deg"] <= ELEV_HI and not col
            rows.append(dict(side=s, piece=p, reach=bool(ok), **info, collisions=";".join(f"{a}|{b}" for a, b, _ in col),
                             margin=float(np.min(np.r_[q - kit.rng[s][:, 0], kit.rng[s][:, 1] - q]))))
            sols[(s, p)] = q
    return rows, sols


# which arm should reach what (a human right-handed layout: crossed hi-hat; toms either hand)
WANT = {"right": ["snare", "tom1", "tom2", "tom3", "hihat", "crash", "ride"],
        "left": ["snare", "tom1", "tom2", "hihat", "crash"]}


def _place_one(xyz):
    kit = Kit(list(xyz))
    rr, _ = reach_table(kit)
    ok = [r for r in rr if r["reach"]]
    row = dict(x=xyz[0], y=xyz[1], z=xyz[2], n_want=sum(r["reach"] for r in rr if r["piece"] in WANT[r["side"]]),
               n_all=len(ok), margin=min([r["margin"] for r in ok] or [0]),
               margin_mean=float(np.mean([r["margin"] for r in ok] or [0])),
               elev_mean=float(np.mean([r["elev_deg"] for r in ok] or [0])),
               missing=";".join(f"{r['side'][0]}:{r['piece']}" for r in rr
                                if r["piece"] in WANT[r["side"]] and not r["reach"]))
    print(row, flush=True)
    return row


def place(grid=None):
    import itertools
    from multiprocessing import Pool
    import pandas as pd
    xs, ys, zs = grid or (np.arange(0.35, 0.71, 0.05), np.arange(-0.10, 0.11, 0.05), np.arange(0.05, 0.46, 0.05))
    with Pool(12) as pool:
        rows = pool.map(_place_one, list(itertools.product(xs, ys, zs)))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "placement.csv", index=False)
    best = df.sort_values(["n_want", "n_all", "margin_mean"], ascending=False).iloc[0]
    json.dump(dict(snare_top=[float(best.x), float(best.y), float(best.z)], n_want=int(best.n_want),
                   n_all=int(best.n_all)), open(OUT / "placement.json", "w"), indent=1)
    print("best", best.to_dict())


def chosen():
    p = OUT / "placement.json"
    return json.load(open(p))["snare_top"] if p.exists() else SNARE_DEFAULT


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["place", "reach", "snap"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == "place":
        place()
        return
    kit = Kit(chosen())
    rows, sols = reach_table(kit)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reach.csv", index=False)
    print(df.round(2).to_string())
    np.savez(OUT / "reach_q.npz", **{f"{s}_{p}": q for (s, p), q in sols.items()})
    if a.mode == "snap":
        snapshot(kit, sols)


def snapshot(kit, sols, path=None):
    """One image per piece: both arms at that piece if both reach it, else the reaching arm."""
    import matplotlib.pyplot as plt
    m = kit.m
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = CAM["lookat"]
    cam.distance, cam.azimuth, cam.elevation = CAM["distance"], CAM["azimuth"], CAM["elevation"]
    imgs = []
    for p in PIECES:
        for s in SIDES:
            d.qpos[:] = 0
            d.qpos[kit.qi[s]] = sols[(s, p)]
            o = [x for x in SIDES if x != s][0]
            d.qpos[kit.qi[o]] = q_nominal(o)
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            imgs.append(r.render().copy())
    rows = [np.concatenate(imgs[i:i + 2], 1) for i in range(0, len(imgs), 2)]
    grid = np.concatenate([np.concatenate(rows[i:i + 2], 1) if i + 1 < len(rows) else
                           np.concatenate([rows[i], np.zeros_like(rows[i])], 1) for i in range(0, len(rows), 2)], 0)
    plt.imsave(path or OUT / "reach.png", grid)


if __name__ == "__main__":
    main()
