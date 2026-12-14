"""Place the real kit under the robot's own sim hit poses (2026-12-09, user: "put the arms where the sim hits each piece,
I place the drum marker under the stick tip"). No camera / layout involved: the drums end up wherever the REAL stick
tip is at the commanded pose, so the real playback of the same plan lands on them.

Per arm, per piece (analysis/report/showcase/human_poses.json, sim joints; real = sim - the J7 offset of
data/robot/model_calib.json, the same conversion the playback uses):
  rest -> side path (J2 out) -> HOVER (the hit pose with the stick lifted LIFT_DEG) -> the hit pose -> HOLD until Enter
  (the user places the piece so its face just touches the tip) -> record the measured q -> hover -> next piece hover
  -> ... -> hover -> side path -> rest.
Every path is twin-guard checked (armour, the other arm, clearance margins) before the motors are enabled.

  python robot/pose_kit.py --side left [--pieces snare,crash] [--check]
  --design natural (opt-in, 2026-12-10): the real-feasible showcase kit (analysis/report/showcase/natural_poses_design.json,
  data/robot/kitcam/ded70_layout_natural.yaml); guard on that layout; saved to data/robot/pose_kit_contacts_natural.json
"""
import argparse
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np
import yaml

import bimanual_play as bp
import kit_teach as kt
import side_path as sp
import twin_guard as tg

ROOT = Path(__file__).resolve().parent.parent
POSES = ROOT / "analysis/report/showcase/human_poses.json"
LAYOUT = ROOT / "data/robot/kitcam/ded70_layout_human.yaml"
OUT = ROOT / "data/robot/pose_kit_contacts.json"
LIFT_DEG = 30.0
OVER_J1, OVER_J4 = 10.0, 15.0   # deg on the travel pose (over()): crash tip ~13 cm higher and ~12 cm nearer the body
KI = np.array([40, 40, 30, 30, 15, 15, 15.0])   # N·m/(rad·s): integral (gravity) term, the wrist sagged 17 deg at
FF_MAX = 0.5                                     # the raised crash pose (J6 kp 10 vs 2.8 N·m); ff <= FF_MAX*peak
MAX_ADJ_DEG = 8.0        # one adjust command may turn any joint at most this much
J4_MAX_DEG = 75.0     # the real LEFT elbow stops at ~80 deg (2026-12-11, by hand and twice under the motors)
GAP_DEG = 6.0            # the arm holds the stick this much (J7) above the designed contact: the tip never rests on a face
HELP = ("  Commands (type + Enter): u/d = tip up/down, f/b = away/toward the robot, l/r = robot's left/right "
        "[cm, default 2]; su/sd = stick pitch up/down [deg, default 3]; t [deg] = tap twice (press deg past this pose, "
        "default 11 = the 6 deg gap + 5) and read the drum module. Empty Enter = accept this pose.")
ORDER = {"left": ["snare", "crash", "hihat"], "right": ["tom1", "tom2", "tom3", "ride"]}
NATURAL = dict(poses=ROOT / "analysis/report/showcase/natural_poses_design.json",
               layout=ROOT / "data/robot/kitcam/ded70_layout_natural.yaml",
               out=ROOT / "data/robot/pose_kit_contacts_natural.json",
               order={"left": ["hihat", "crash", "tom1", "tom2", "snare"], "right": ["snare", "tom3", "tom2", "ride"]})



def over(q, up):
    """Travel pose above a piece: upper arm OVER_J1 further up, elbow bent OVER_J4 more (the hand high and nearer the
    body; turning the stick up as well brought it within 2 cm of the head in the twin):
    the arm reaches a piece from above, clear of the rack's posts and bars (user, 2026-12-09: the stick hit a rack
    post on the way to the crash)."""
    h = np.array(q, float).copy()
    h[0] += up * np.radians(OVER_J1)                   # upper arm further forward / up (up = +1 right, -1 left)
    h[3] = min(h[3] + np.radians(OVER_J4), np.radians(J4_MAX_DEG))
    return h


J2_OUT_DEG = 36.0      # joint_route: the arm swings at least this far out (J2) before anything else moves


def smooth_path(W, n=120, sigma=0.03):
    """A hand-guided path moves one joint after another (jerky played back, user 2026-12-11): resample it by joint-space
    arc length to n points and Gaussian-smooth it (sigma = fraction of the length), ends pinned. -> (path, max
    deviation from the taught polyline in deg)."""
    W = np.array([np.asarray(w, float) for w in W])
    seg = np.abs(np.diff(W, axis=0)).max(1)
    cum = np.r_[0.0, np.cumsum(seg)]
    if cum[-1] < 1e-6:
        return [w for w in W], 0.0
    u = np.linspace(0, cum[-1], n)
    R = np.stack([np.interp(u, cum, W[:, j]) for j in range(W.shape[1])], 1)
    k = max(1, int(sigma * n))
    x = np.arange(-3 * k, 3 * k + 1)
    ker = np.exp(-0.5 * (x / k) ** 2)
    ker /= ker.sum()
    pad = np.r_[np.repeat(R[:1], 3 * k, 0), R, np.repeat(R[-1:], 3 * k, 0)]
    S = np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(R.shape[1])], 1)
    w = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (3.0 * k), 0, 1)[:, None]   # blend: ends exact
    S = R + (S - R) * w
    S[0], S[-1] = W[0], W[-1]
    return [q for q in S], float(np.degrees(np.abs(S - R).max()))


def shortcut_path(W, g, side, tol=0.04, n_chk=12, seg_ok=None):
    """Drop the detours of a hand-guided path (user 2026-12-11: "remove the unnecessary motions"): greedily join
    waypoint i to the farthest j whose straight joint-space segment keeps the stick tip, the wrist and the elbow within
    tol (m) of where the taught path had them between i and j - the shortcut stays inside the corridor the user
    cleared of the real drums. -> (path, number of waypoints dropped)."""
    import mujoco
    m, d = g.m, g.d
    bodies = [m.body(f"openarm_{side}_link{k}").id for k in (4, 7)]

    def pts(q):
        g.set({side: q})
        mujoco.mj_kinematics(m, d)
        return np.vstack([d.site_xpos[g.kit.tip[side]]] + [d.xpos[b] for b in bodies])

    W = [np.asarray(w, float) for w in W]
    dense, idx = [], []                       # the taught path densified (1 deg steps) with its waypoint index
    for i, (A, B) in enumerate(zip(W[:-1], W[1:])):
        k = max(1, int(np.degrees(np.abs(B - A).max())))
        for x in np.linspace(0, 1, k, endpoint=False):
            dense.append(pts(A + (B - A) * x))
            idx.append(i)
    dense.append(pts(W[-1]))
    idx.append(len(W) - 1)
    dense, idx = np.array(dense), np.array(idx)

    def ok(i, j):
        if seg_ok is not None and not seg_ok(W[i], W[j]):
            return False
        ref = dense[(idx >= i) & (idx <= j)]
        for x in np.linspace(0, 1, n_chk):
            P = pts(W[i] + (W[j] - W[i]) * x)
            if (np.linalg.norm(ref - P[None], axis=2).min(0) > tol).any():
                return False
        return True

    out, i = [W[0]], 0                        # forward extension: ~len(W) checks (backward search took minutes)
    while i < len(W) - 1:
        j = i + 1
        while j + 1 < len(W) and ok(i, j + 1):
            j += 1
        out.append(W[j])
        i = j
    return out, len(W) - len(out)


def joint_route(rest, target, side="right"):
    """Joint-by-joint route (2026-12-10, after the right wrist hit the skirt on a side_path route): J2 out first (away
    from the skirt); a twisted hanging arm (J3 and J5 turned against each other) is untwisted there (J3 -> 0, J5 takes
    the difference: the hand stays put); then J1, J3, J4 and the wrist (J5-J7) one after another. -> (route, back),
    back ends at the untwisted rest."""
    out = 1.0 if side == "right" else -1.0      # J2 sign of "away from the body" (sim2real.MIRROR)
    W = [np.array(rest, float)]
    q = W[-1].copy()
    q[1] = out * np.radians(J2_OUT_DEG)          # further out only at the end: J2 79 first pressed the upper arm
                                                # into the shoulder armour in the twin (left hihat)
    W.append(q)
    if abs(q[2]) > np.radians(30):
        q = q.copy()
        q[4] += q[2]
        q[2] = 0.0
        W.append(q)
    untwisted = len(W) == 3
    # the wrist (stick direction) BEFORE the elbow: bending the elbow with the stick still in its hanging direction swung
    # the left stick up into a drum (2026-12-11, left hihat); J2 back in to the target last (ride: 12 deg);
    # the elbow before the shoulder: lifting J1 with a straight arm overloaded J1 (18 N m) and the wrist (left tom2)
    for grp in ([4, 5, 6], [3], [0], [2], [1]):
        q = q.copy()
        q[grp] = target[grp]
        if np.abs(q - W[-1]).max() > 1e-9:
            W.append(q)
    rest_u = W[2].copy() if untwisted else W[0].copy()
    rest_u[1] = rest[1]
    back = W[1:][::-1] + [rest_u]
    return W, back


def out_from(q):
    """Side-path swing-out from a raised pose: already far out (|J2| > 40 deg) -> no extra swing (an extra 25 deg
    lifts the arm into the shoulder armour / spikes)."""
    return 0.0 if abs(np.degrees(q[1])) > 40 else sp.OUT_DEG


def record_path(duo, s, keep_deg=4.0, still_s=None):
    """Motors OFF: sample the arm while the user guides it; Enter ends (still_s: or holding the arm still for still_s
    seconds after it has moved >= 20 deg - the user's hands stay on the arm). -> waypoints (a new one every keep_deg)."""
    import select
    import sys
    arm = duo.arms[s]
    print("\nTEACH: motors are OFF. Guide the arm by hand from where it hangs, along a path clear of everything, to "
          "the pose with the stick tip ~3 cm above the strike point. Hold it there and press Enter.", flush=True)
    if still_s:
        print(f"TEACH (hands on the arm): bring it to the pose, clear of every drum; then hold the arm still "
              f"{still_s:.0f} s - the motors take over after the checks (keep holding until MOTORS ON NOW).",
              flush=True)
    W = []
    anchor, t_still = None, None
    while True:
        arm.refresh()
        q = arm.state()[0][:7].copy()
        if not W or np.degrees(np.abs(q - W[-1]).max()) >= keep_deg:
            W.append(q)
        if select.select([sys.stdin], [], [], 0.05)[0]:
            sys.stdin.readline()
            break
        if still_s and np.degrees(np.abs(q - W[0]).max()) >= 20.0:
            if anchor is None or np.degrees(np.abs(q - anchor).max()) > 1.5:
                anchor, t_still = q, time.monotonic()
            elif time.monotonic() - t_still >= still_s:
                print("\a", end="", flush=True)
                break
    arm.refresh()
    W.append(arm.state()[0][:7].copy())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    keep = ROOT / "data/robot/teach_paths"
    keep.mkdir(parents=True, exist_ok=True)
    (keep / f"{stamp}_{s}.json").write_text(json.dumps([w.tolist() for w in W]))
    print(f"TEACH: {len(W)} waypoints recorded (saved). Keep holding the arm - the motors take over in 2 s.",
          flush=True)
    time.sleep(2.0)
    arm.refresh()
    q2 = arm.state()[0][:7].copy()
    if still_s and np.degrees(np.abs(q2 - W[-1]).max()) > 4.0:
        raise SystemExit(f"TEACH: the arm moved {np.degrees(np.abs(q2 - W[-1]).max()):.0f} deg after the beep "
                         "(let go too early?) - nothing moves; run again and keep holding until MOTORS ON NOW")
    if not still_s:
        W.append(q2)
    return W


def tilt_of(piece):
    L = yaml.safe_load(LAYOUT.read_text())
    it = L["snare"] if piece == "snare" else (L["pads"].get(piece) or L["cymbals"].get(piece))
    return it["tilt_deg"]


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", required=True, choices=["left", "right"])
    ap.add_argument("--pieces", default=None, help="comma list (default: all of this arm's pieces)")
    ap.add_argument("--check", action="store_true", help="guard check only, no motors")
    ap.add_argument("--saved", action="store_true", help="start from the pose saved last time (pose_kit_contacts.json)")
    ap.add_argument("--teach", action="store_true",
                    help="one piece: motors OFF, the user guides the arm by hand from rest to ~3 cm above the piece "
                         "(Enter); the robot then drives that recorded path, holds there (adjust / tap), and drives it back")
    ap.add_argument("--design", default="human", choices=["human", "natural"])
    ap.add_argument("--poses", default=None, help="with --design natural: poses json {side: {piece: {q}}} (twin q), "
                    "e.g. analysis/report/showcase/real1/align_poses.json (median planned hit poses)")
    ap.add_argument("--teach-approach", action="store_true",
                    help="one piece: motors OFF, the user guides the arm from rest to ABOVE the piece (clear of the "
                         "drums) and holds it still 3 s; the robot then goes to the design hover / hit pose, holds "
                         "(adjust / tap), and drives the taught path back")
    ap.add_argument("--teach-still", action="store_true",
                    help="with --teach: the recording ends when the arm is held still 3 s (no Enter; the user's hands "
                         "stay on the arm); the path is smoothed / shortcut like --teach-approach")
    ap.add_argument("--approach-from", metavar="PIECE",
                    help="one piece: no teaching - drive the path the user taught for PIECE (saved in the contacts "
                         "file), then to this piece's hover / hit pose like --teach-approach")
    ap.add_argument("--route", default="side", choices=["side", "joints"],
                    help="joints: joint_route() (J2 out, untwist, J1, J3, J4, wrist) to / from one piece")
    ap.add_argument("--pre-bend", type=float, default=0.0,
                    help="deg: first bend the elbow (J4) this much from where the arm hangs, and end there before "
                         "returning (the hanging elbow can rest inside the side tasset in the twin)")
    a = ap.parse_args()
    global POSES, LAYOUT, OUT, ORDER
    guard_layout = None
    if a.design == "natural":
        POSES, LAYOUT, OUT, ORDER = NATURAL["poses"], NATURAL["layout"], NATURAL["out"], NATURAL["order"]
        if a.poses:
            POSES = Path(a.poses).resolve()
        guard_layout = LAYOUT
    s, other = a.side, ("left" if a.side == "right" else "right")
    P = json.loads(POSES.read_text())
    if a.design == "natural":                  # {side: {piece: {q}}} -> {piece: {side, q}} of this arm
        P = {p: dict(side=s, q=v["q"]) for p, v in P[s].items()}
    off = json.loads((ROOT / "data/robot/model_calib.json").read_text())["j7_model_minus_real_deg"]
    pieces = a.pieces.split(",") if a.pieces else [p for p in ORDER[s] if P.get(p, {}).get("side") == s]
    up = kt.load()[s]["up_sign"]
    hit = {p: np.array(P[p]["q"]) - np.r_[0, 0, 0, 0, 0, 0, np.radians(off[s])] for p in pieces}
    if a.saved and OUT.exists():
        sv = json.loads(OUT.read_text()).get(s, {})
        for p in pieces:
            if p in sv:            # saved q_hold is the shown pose (GAP_DEG above the contact)
                hit[p] = np.array(sv[p]["q_hold"])
                hit[p][6] -= up * np.radians(GAP_DEG)
                print(f"  {p}: starting from the saved pose", flush=True)
    hov = {}
    for p in pieces:
        hov[p] = hit[p].copy()
        hov[p][6] += up * np.radians(LIFT_DEG)

    log_path = bp.s2.OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_pose_kit_{s}.csv"
    f = open(log_path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
    duo = bp.Duo([s], log)
    rest = duo.q(s)
    try:
        q_o = np.array(bp.kc.read_arm(other)) if hasattr(bp, "kc") else None
    except RuntimeError:
        q_o = None
    if q_o is None:
        import kitcam as kc
        try:
            q_o = np.array(kc.read_arm(other))
        except RuntimeError:
            q_o = np.radians([-8, 6, 1, 24, -4, 26, 53]) * bp.s2.MIRROR[other]
            print(f"{other} arm not readable: assuming it hangs at rest")

    taught_path = None
    approach = None
    if a.approach_from:
        if len(pieces) != 1:
            raise SystemExit("--approach-from: one piece at a time")
        rec = json.loads(OUT.read_text())[s][a.approach_from]
        saved = rec["approach"] if "approach" in rec else rec["path"]
        approach = [duo.q(s)] + [np.array(w) for w in saved]
        if rec.get("lift_last"):             # keep the stick raised over the last part, then lower it onto the piece
            deg, frac = rec["lift_last"]      # (2026-12-11: the exact reverse pressed the stick onto the ride's
            W = np.array(approach)            # edge on the way in - the way back slid off it upward)
            seg = np.abs(np.diff(W, axis=0)).max(1)
            cum = np.r_[0.0, np.cumsum(seg)] / max(seg.sum(), 1e-9)
            x = np.clip((cum - (1 - frac)) / (frac * 0.5), 0, 1)        # ramps in over the first half of the part
            W[:, 6] += up * np.radians(deg) * bp.mj(x)
            approach = [w for w in W] + [np.array(approach[-1])]        # then lower the stick to the taught pose
        if rec.get("relimb"):                 # then off the joint stop with the stick held still (robot/null_move.py)
            approach += [np.array(w) for w in rec["relimb"][1:]]
            print(f"  + {rec.get('relimb_note', 'relimb')}", flush=True)
        if "approach" not in rec and rec.get("q_hold") is not None:   # the pose the user accepted (after adjusting)
            qh = np.array(rec["q_hold"])      # (a hold from before the relimb was computed is its start: skip it)
            if not (rec.get("relimb") and np.abs(qh - np.array(rec["relimb"][0])).max() < 1e-6):
                approach.append(qh)
        if "approach" not in rec:             # a taught strike pose (--teach, e.g. the crash): the path IS the way
            p0 = pieces[0]                    # home reversed (user 2026-12-11: "to the cymbal strike point follow
            hov[p0] = approach[-1].copy()     # the go-home rule"); no robot-made hover segment at all
            hit[p0] = approach[-1].copy()
            hit[p0][6] -= up * np.radians(GAP_DEG)
        print(f"path: the {a.approach_from} path taught by hand ({len(saved)} waypoints), then to {pieces[0]}",
              flush=True)
        rest = approach[0]
    if a.teach_approach:
        if len(pieces) != 1:
            raise SystemExit("--teach-approach: one piece at a time")
        raw = record_path(duo, s, still_s=3.0)
        approach, dev = smooth_path(raw)
        print(f"taught path smoothed: max {dev:.1f} deg from the taught one", flush=True)
        rest = approach[0]
    if a.teach:
        if len(pieces) != 1:
            raise SystemExit("--teach: one piece at a time")
        taught_path = record_path(duo, s, still_s=3.0 if a.teach_still else None)
        if a.teach_still:
            end = taught_path[-1]
            taught_path, _ = smooth_path(taught_path)
            taught_path[-1] = end
        hit[pieces[0]] = taught_path[-1].copy()
        hit[pieces[0]][6] -= up * np.radians(GAP_DEG)
        rest = taught_path[0]

    start = rest.copy()
    start[3] += bp.s2.MIRROR[s][3] * np.radians(a.pre_bend)
    pre = [rest] if a.pre_bend else []
    # the whole route as waypoint segments
    route = pre + sp.waypoints(start, over(hov[pieces[0]], up), s)
    for i, p in enumerate(pieces):
        if i:
            route += [over(hov[pieces[i - 1]], up), over(hov[p], up)]
        route += [hov[p], hit[p], hov[p]]
    route += [over(hov[pieces[-1]], up)]
    back = sp.waypoints(over(hov[pieces[-1]], up), start, s, out_deg=out_from(hov[pieces[-1]])) + pre
    g = tg.Guard(guard_layout)
    g.baseline({s: rest, other: q_o})
    g.baseline({s: np.radians([-8, 6, 1, 24, -4, 26, 53]) * bp.s2.MIRROR[s]})   # the normal hanging rest (a pose
    # the robot is known to be in) - the arm may have been set down elsewhere after a stop
    if taught_path is not None and a.teach_still:    # same corridor shortcut; the taught end pose stays exact
        g.skip_stick_margin = True
        sc, nd = shortcut_path(taught_path, g, s,
                               seg_ok=lambda A, B: not g.check_path({s: [A, B], other: [q_o, q_o]}, "shortcut"))
        sc, _ = smooth_path(sc, sigma=0.02)
        sc[-1] = taught_path[-1]
        if not g.check_path({s: sc, other: [q_o] * len(sc)}, "shortcut"):
            print(f"taught path shortcut: {nd} of {len(taught_path)} waypoints dropped", flush=True)
            taught_path = sc
        g.skip_stick_margin = False
        import mujoco
        g.set({s: taught_path[-1]})
        mujoco.mj_kinematics(g.m, g.d)
        u = g.kit.stick_u(g.d, s)
        print(f"taught pose: tip {np.round(g.d.site_xpos[g.kit.tip[s]], 2).tolist()} (robot frame; floor z -0.13), "
              f"stick {np.degrees(np.arcsin(np.clip(-u[2], -1, 1))):+.0f} deg below horizontal", flush=True)
    if approach is not None and not a.approach_from:   # drop the detours of the hand-guided path (a saved path
        # is already the one the real arm drove back: replayed exactly, user 2026-12-11)
        g.skip_stick_margin = True
        seg_ok = lambda A, B: not g.check_path({s: [A, B], other: [q_o, q_o]}, "shortcut")
        sc, nd = shortcut_path(approach, g, s, seg_ok=seg_ok)
        sc, _ = smooth_path(sc, sigma=0.02)
        if not g.check_path({s: sc, other: [q_o] * len(sc)}, "shortcut"):
            print(f"taught path shortcut: {nd} of {len(approach)} waypoints dropped (tip / wrist / elbow within 4 cm "
                  "of the taught path)", flush=True)
            approach = sc
        else:
            print("taught path shortcut failed the guard: the smoothed taught path is used", flush=True)
        g.skip_stick_margin = False
    ok = True
    if taught_path is not None:
        route, back = taught_path, taught_path[::-1]
    elif approach is not None:
        p0 = pieces[0]
        route = approach + [hov[p0], hit[p0], hov[p0], approach[-1]]
        back = approach[::-1]
    elif a.route == "joints":
        if len(pieces) != 1:
            raise SystemExit("--route joints: one piece at a time")
        p0 = pieces[0]
        jr, jb = joint_route(rest, over(hov[p0], up), s)
        g.baseline({s: jb[-1]})                   # the untwisted rest: the hand hangs where it hangs now
        route = jr + [hov[p0], hit[p0], hov[p0], over(hov[p0], up)]
        back = jb
    checks = (("route", route), ("back", back))
    if approach is not None:                  # the hand-guided part without the 10 cm stick margin (the real stick
        p0 = pieces[0]                        # has been there); the robot's own part with every check
        checks = (("taught path", approach), ("taught path back", approach[::-1]),
                  ("robot part", [approach[-1], hov[p0], hit[p0], hov[p0], approach[-1]]))
    for name, W in checks:
        g.skip_stick_margin = ((approach is not None and name.startswith("taught"))
                               or (taught_path is not None and a.teach_still))
        ok &= tg.report(g.check_path({s: W, other: [q_o] * len(W)}, name), f"{s} {name}")
    g.skip_stick_margin = False
    if not ok:
        raise SystemExit("guard: blocked -> not moving")
    for p in pieces:
        print(f"  {p}: real q {np.round(np.degrees(hit[p])).astype(int).tolist()} deg")
    if a.check:
        f.close()
        return print("--check: motors not enabled")

    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    z = np.zeros(7)
    kp1, kd1 = bp.gains(1.0)
    arm = duo.arms[s]
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)

    I = np.zeros(7)
    tick = {"t": None}
    lim_ff = FF_MAX * bp.TAU_PEAK[:7]

    def track(qfn, T, tag, kp=None, kd=None, integrate=True):
        """PD + an integral (gravity) feed-forward, updated once per control tick (Duo.run calls fn twice)."""
        kp_, kd_ = (kp1, kd1) if kp is None else (kp, kd)

        def fn(_, t):
            qd = qfn(t)
            if integrate and tick["t"] != t:
                dt = 0.0 if tick["t"] is None or t < tick["t"] else t - tick["t"]
                I[:] = np.clip(I + KI * (qd - duo.q(s)) * dt, -lim_ff, lim_ff)
            tick["t"] = t
            return qd, z, I.copy(), kp_, kd_
        tick["t"] = None
        duo.run(fn, T, tag)

    def follow(W, tag, speed=0.3, t_min=2.5):
        """One smooth move along the waypoint polyline W (a taught path): arc length in joint space (max-norm),
        eased start / stop (bp.mj on the overall progress), constant speed between (2026-12-11, user: the
        segment-by-segment path back was jerky)."""
        W = [np.asarray(w, float) for w in W]
        seg = np.array([np.abs(b - a).max() for a, b in zip(W[:-1], W[1:])])
        if seg.sum() < 1e-6:
            return
        cum = np.r_[0.0, np.cumsum(seg)]
        T = max(t_min, cum[-1] / speed * 1.5)            # the eased profile peaks at 1.5x the mean speed

        def at(t):
            sx = cum[-1] * bp.mj(min(t / T, 1.0))
            i = min(int(np.searchsorted(cum, sx, side="right")) - 1, len(W) - 2)
            x = 0.0 if seg[i] < 1e-9 else (sx - cum[i]) / seg[i]
            return W[i] + (W[i + 1] - W[i]) * np.clip(x, 0.0, 1.0)
        track(at, T, tag)

    def go(A, B, tag, t_min=2.5):
        if np.abs(B - A).max() > 1e-6:
            T = max(t_min, float(np.abs(B - A).max()) / 0.3)
            track(lambda t: A + (B - A) * bp.mj(min(t / T, 1.0)), T, tag)

    import queue
    lines = queue.Queue()

    def reader():
        while True:
            lines.put(input())
    threading.Thread(target=reader, daemon=True).start()

    def hold_until_enter(q, piece):
        """Hold q; commands adjust it (twin IK, guard-checked, slow move); empty line = accept. -> final q"""
        print(HELP, flush=True)
        while True:
            try:
                cmd = lines.get_nowait().strip().lower()
            except queue.Empty:
                track(lambda t: q, 0.3, "hold")
                continue
            if not cmd:
                return q
            if cmd.split()[0] == "t":
                tap(q, piece, float(cmd.split()[1]) if len(cmd.split()) > 1 else GAP_DEG + 5.0)
                continue
            print(f"  > {cmd}", flush=True)
            try:
                q2 = adjust(q, cmd)
            except ValueError as e:
                print("  ?", e, flush=True)
                continue
            big = np.degrees(np.abs(q2 - q)).max()
            if big > MAX_ADJ_DEG:          # 2026-12-09: a "2 cm" move swung J1 by 31 deg and the arm hit something
                print(f"  refused: that would turn a joint by {big:.0f} deg (> {MAX_ADJ_DEG:.0f}); use a smaller step "
                      f"or move the piece instead", flush=True)
                continue
            bad = g.check_path({s: [q, q2], other: [q_o, q_o]}, "adjust")
            if not tg.report(bad, f"{piece} adjust"):
                print("  not moved", flush=True)
                continue
            go(q, q2, "adjust " + piece)
            q = q2
            print(f"  now q {np.round(np.degrees(q)).astype(int).tolist()} deg  (sim tip moved, see the twin)", flush=True)

    midi_in, hits, last_contact, last_taps = None, [], {}, {}
    try:
        import mido
        name = next(n for n in mido.get_input_names() if "USB MIDI" in n)
        midi_in = mido.open_input(name, callback=lambda msg: hits.append((time.monotonic(), msg))
                                  if msg.type == "note_on" and msg.velocity > 0 else None)
        print("MIDI:", name, flush=True)
    except (StopIteration, OSError, ImportError) as e:
        print("MIDI not available:", e, flush=True)

    def tap(q, piece, press_deg):  # noqa: C901
        """Two soft wrist strokes from the hold pose: lift 15 deg, down to press_deg past the hold pose (the face
        stops the stick), back. Reports the drum module's notes."""
        kp, kd = bp.gains(0.5)
        lift = q.copy()
        lift[6] += up * np.radians(15)
        down = q.copy()
        down[6] -= up * np.radians(press_deg)
        lim = np.radians(88)
        if abs(down[6]) > lim or abs(lift[6]) > lim:
            down[6], lift[6] = np.clip(down[6], -lim, lim), np.clip(lift[6], -lim, lim)
            print(f"  wrist limit: the tap stroke is clipped at +-88 deg", flush=True)
        seg = [(q, lift, 0.6), (lift, down, 0.3), (down, down, 0.2), (down, q, 0.6)]
        del hits[:]
        t0 = time.monotonic()
        for _ in range(2):
            for i, (A, B, T) in enumerate(seg):
                track(lambda t, A=A, B=B, T=T: A + (B - A) * bp.mj(min(t / T, 1.0)), T, "tap " + piece, kp, kd,
                      integrate=False)        # the face stops the stick: do not wind the integral up against it
                if i == 2:                       # pressed against the face: the measured pose is the contact pose
                    last_contact[piece] = duo.q(s).tolist()
        time.sleep(0.2)
        got = [(round(tt - t0, 2), bp.GM.get(m_.note, f"note {m_.note}"), m_.velocity) for tt, m_ in hits]
        last_taps[piece] = got
        print(f"  tap x2: {len(got)} MIDI hit(s) {got}" if midi_in else "  tap x2 done (no MIDI)", flush=True)
        if midi_in and got and all(x[1] == piece for x in got) and len(got) >= 2:
            print(f"  OK: both taps hit {piece}", flush=True)

    def adjust(q, cmd):
        import mujoco
        from scipy.optimize import least_squares
        k, _, v = cmd.partition(" ")
        v = float(v) if v else (3.0 if k in ("su", "sd") else 2.0)
        if k in ("su", "sd"):                       # stick pitch only (J7), deg
            q2 = q.copy()
            q2[6] += up * np.radians(v if k == "su" else -v)
            return q2
        dirs = {"u": [0, 0, 1], "d": [0, 0, -1], "f": [1, 0, 0], "b": [-1, 0, 0], "l": [0, 1, 0], "r": [0, -1, 0]}
        if k not in dirs:
            raise ValueError(f"unknown command {cmd!r}")
        m, d = g.m, g.d
        g.set({s: q})
        mujoco.mj_kinematics(m, d)
        goal = d.site_xpos[g.kit.tip[s]] + np.array(dirs[k]) * v / 100
        u0 = g.kit.stick_u(d, s).copy()
        idx = [0, 1, 2, 3, 6]

        def res(x):
            qq = q.copy()
            qq[idx] = x
            g.set({s: qq})
            mujoco.mj_kinematics(m, d)
            j7 = abs(qq[6])                       # keep the wrist (J7) >= 15 deg off its +-90 deg limit: lift with the arm
            return np.r_[100 * (d.site_xpos[g.kit.tip[s]] - goal), 30 * (g.kit.stick_u(d, s) - u0), 6.0 * (x - q[idx]),
                         20 * max(0.0, j7 - np.radians(75))]
        lo, hi = g.kit.rng[s][idx, 0] + 0.02, g.kit.rng[s][idx, 1] - 0.02
        x = least_squares(res, np.clip(q[idx], lo, hi), bounds=(lo, hi)).x
        q2 = q.copy()
        q2[idx] = x
        return q2

    try:
        if (approach is not None and not a.approach_from) or a.teach_still:   # the user still holds the arm: damp,
            print("MOTORS ON NOW (damping) - keep holding 2 s", flush=True)   # following the measured pose
            duo.run(lambda _, t: (duo.q(s), z, z, kp1 * 0.05, kd1), 1.0, "catch", dq_max={s: 6.0})
        q_now = duo.q(s)
        duo.run(lambda _, t: (q_now, z, z, kp1 * 0.3, kd1), 1.5, "ramp")   # hold where the arm is (taught: the end)
        if approach is not None:             # the user brought the arm above the piece: design hover -> show -> hold
            p = pieces[0]
            show = hit[p].copy()
            show[6] += up * np.radians(GAP_DEG)
            if a.approach_from:
                follow([q_now] + approach[1:], "taught path " + a.approach_from)
                q_now = approach[-1]
            go(q_now, hov[p], "to hover " + p)
            go(hov[p], show, "lower " + p)
            print(f"\n=== {p} === held ~3 cm above the strike point. Place the piece, 't' = tap twice, adjust if "
                  "needed, empty Enter = done (back up, then the taught path back)", flush=True)
            q_ok = hold_until_enter(show, p)
            if a.approach_from and np.abs(hov[p] - approach[-1]).max() < 1e-9:   # replay of a taught strike:
                keep = {k: v for k, v in json.loads(OUT.read_text())[s][a.approach_from].items()   # keep its path /
                        if k in ("path", "relimb", "relimb_note", "lift_last", "confirmed")}       # relimb / lift
            else:
                keep = {"approach": [w.tolist() for w in approach]}
            res.setdefault(s, {})[p] = dict(**keep, q_hold=q_ok.tolist(), q_contact=last_contact.get(p),
                                            taps=last_taps.get(p), q_design=hit[p].tolist(),
                                            t=time.strftime("%F %T"))
            OUT.write_text(json.dumps(res, indent=1))
            if np.abs(hov[p] - approach[-1]).max() < 1e-9:   # taught strike pose: straight back the way it came
                follow([q_ok] + approach[::-1], "path back", speed=0.5)
                duo.run(lambda _, t: (approach[0], z, z, kp1 * 0.3, kd1), 1.0, "release")
                return
            lift = q_ok.copy()
            lift[6] += up * np.radians(LIFT_DEG - GAP_DEG)
            go(q_ok, lift, "lift " + p)
            if np.abs(lift - hov[p]).max() > 1e-6:
                go(lift, hov[p], "back to hover " + p)
            follow([hov[p]] + approach[::-1], "path back", speed=0.5)
            duo.run(lambda _, t: (approach[0], z, z, kp1 * 0.3, kd1), 1.0, "release")
            return
        if taught_path is not None:          # the user brought the arm here: hold / adjust / tap, drive the path back
            p = pieces[0]
            go(q_now, taught_path[-1], "settle " + p, t_min=1.0)
            print(f"\n=== {p} === held where you left it. Adjust if needed, 't' = tap twice, empty Enter = done "
                  "(drives the same path back)", flush=True)
            q_ok = hold_until_enter(taught_path[-1], p)
            res.setdefault(s, {})[p] = dict(q_hold=q_ok.tolist(), q_contact=last_contact.get(p), taps=last_taps.get(p),
                                            path=[w.tolist() for w in taught_path], t=time.strftime("%F %T"))
            OUT.write_text(json.dumps(res, indent=1))
            follow([q_ok] + taught_path[::-1], "path back")
            duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.0, "release")
            return
        W = jr if a.route == "joints" else pre + sp.waypoints(start, over(hov[pieces[0]], up), s)
        for A, B in zip(W[:-1], W[1:]):
            go(A, B, "up")
        cur = over(hov[pieces[0]], up)
        for p in pieces:
            if np.abs(cur - over(hov[p], up)).max() > 1e-6:
                go(cur, over(hov[p], up), "over to " + p)
            go(over(hov[p], up), hov[p], "down onto " + p)
            show = hit[p].copy()
            show[6] += up * np.radians(GAP_DEG)
            go(hov[p], show, "lower " + p)
            cur = show
            pad = p not in ("hihat", "crash", "ride")
            print(f"\n=== {p} ===\n  The tip is held ~3 cm above where it would hit. Adjust the pose if needed (commands below), "
                  "place the piece ~3 cm under the tip (no contact), then 't' to tap twice and check; repeat until both taps "
                  "hit, then empty Enter. Placement: "
                  + ("tag centre under the tip (tip within 1 cm of the centre, toward the robot)" if pad
                     else "tip 5-7 cm from the cymbal centre, on the robot's side")
                  + f"; face tilted about {tilt_of(p):.0f} deg toward the robot", flush=True)
            q_ok = hold_until_enter(show, p)
            res.setdefault(s, {})[p] = dict(q_hold=q_ok.tolist(), q_contact=last_contact.get(p), taps=last_taps.get(p),
                                            q_design=hit[p].tolist(), t=time.strftime("%F %T"))
            hit[p] = q_ok
            hov[p] = q_ok.copy()
            hov[p][6] += up * np.radians(LIFT_DEG)
            OUT.write_text(json.dumps(res, indent=1))
            go(q_ok, hov[p], "lift " + p)
            go(hov[p], over(hov[p], up), "up from " + p)
            cur = over(hov[p], up)
        if a.route == "joints":                     # back along the guard-checked route (adjusts: first to its top)
            if np.abs(cur - jb[0]).max() > 1e-6:
                go(cur, jb[0], "back to the checked route")
            W = jb
        else:
            W = sp.waypoints(cur, start, s, out_deg=out_from(cur)) + pre
        for A, B in zip(W[:-1], W[1:]):
            go(A, B, "down")
        q_end = W[-1]                                # joints route: the untwisted rest, not the start pose
        duo.run(lambda _, t: (q_end, z, z, kp1 * 0.3, kd1), 1.0, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damp 1.5 s (support the arm), then motors off")
        duo.damp()
    finally:
        duo.off()
        if midi_in:
            midi_in.close()
        f.close()
    print(f"saved {OUT}; log {log_path}")


if __name__ == "__main__":
    main()
