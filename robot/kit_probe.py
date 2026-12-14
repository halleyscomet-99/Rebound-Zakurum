"""MIDI contact probing: find each piece's real strike pose from the camera-measured kit (robot/kit_locate.py), so
robot/bimanual_play.py can play without teaching. HARDWARE-UNTESTED.

Per (arm, piece), the other arm hanging:
  1. hover: IK (V11.2 stick, CAD estimate) puts the stick tip --hover m above the piece's strike point (sim target on
     the measured face), the stick ELEV deg above the face and the J7 axis parallel to the face, so J7 swings the tip
     DOWN onto the head (the stroke joint of demo_free_dead / bimanual_play);
  2. gravity: hold 1 s, the measured torque becomes the feedforward;
  3. taps: J7 only, tip-down by 4, 6, 8 ... --max-tap deg (0.2 s down, 0.3 s up); the first tap the DED-70 reports
     is the contact (its deepest J7 minus 1 deg); none up to --max-tap: the hover drops 4 cm and the taps restart
     (twice at most), else the piece is reported as not found.
Every joint path (rest -> out to the side -> hover, hover -> lifted -> next hover, back) is checked for collisions in
MuJoCo with the measured kit first; a path that collides is not driven.
Out: data/robot/kit_probed.json in kit_teach.py's format ({side: {piece: q7, up_sign}}) + the MIDI note per piece.

  python robot/kit_probe.py --dry                                  # IK + collision checks only
  python robot/kit_probe.py --side right --pieces tom2,tom3,ride   # real (one arm per run)
  python robot/kit_probe.py --side left  --pieces hihat,snare,tom1,crash
  python robot/bimanual_play.py --taught-file data/robot/kit_probed.json --pattern alt --dry
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KIT_GRIP", "v112")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "robot"), str(ROOT / "sim")]
import kit_bimanual as kb  # noqa: E402
import kitcam as kc  # noqa: E402
import side_path as sp  # noqa: E402

OUT = ROOT / "data/robot/kit_probed.json"
DEFAULT = {"right": ["tom2", "tom3", "ride"], "left": ["hihat", "snare", "tom1", "crash"]}


def play_posture(side):
    """The right arm's real playing posture (demo_free_dead --teach contact, 2026-12-04), mirrored for the left."""
    q = np.array(json.loads((ROOT / "data/robot/demo_taught_right.json").read_text())["contact"])
    return q * (kb.MIRROR if side == "left" else 1)


def load_kit():
    L = yaml.safe_load((kc.OUT / "ded70_layout_measured.yaml").read_text())
    return kb.Kit(snare_top=L["snare"]["position"], layout=L)


class Probe:
    def __init__(self, kit, side, q_other):
        self.k, self.side, self.q_other = kit, side, np.asarray(q_other, float)
        self.d = mujoco.MjData(kit.m)
        self.l7 = kit.m.body(f"openarm_{side}_link7").id
        j7 = kit.m.joint(kb.arm_joints(side)[6]).id
        self.ax7 = kit.m.jnt_axis[j7].copy()

    def fk(self, q):
        self.d.qpos[self.k.qi[self.side]] = q
        mujoco.mj_kinematics(self.k.m, self.d)
        return self.d.site_xpos[self.k.tip[self.side]].copy()

    def axis7(self):
        return self.d.xmat[self.l7].reshape(3, 3) @ self.ax7

    def hover(self, piece, h, q0=None):
        tg = self.k.target(piece, self.side)
        p, n = tg["point"], tg["normal"]
        goal = p + n * (kb.STICK_R + h)
        sin_e = np.sin(np.radians(kb.ELEV))
        qn = play_posture(self.side)
        lo, hi = self.k.rng[self.side][:, 0] + 0.03, self.k.rng[self.side][:, 1] - 0.03

        def res(q):
            tip = self.fk(q)
            u = self.k.stick_u(self.d, self.side)
            return np.r_[100 * (tip - goal), 2 * (-u @ n - sin_e), 3 * (self.axis7() @ n), 0.3 * (q - qn)]
        best = None
        mir = kb.MIRROR if self.side == "left" else 1
        for qs in [q0, qn, qn + np.r_[0.3, 0, 0, -0.3, 0, 0, 0] * mir, qn + np.r_[-0.3, 0, 0, 0.3, 0, 0, 0] * mir,
                   qn + np.r_[0, 0, 0, 0, 0, 0, 1.0], qn + np.r_[0, 0, 0, 0, 0, 0, -1.0]]:
            if qs is None:
                continue
            r = least_squares(res, np.clip(qs, lo, hi), bounds=(lo, hi), max_nfev=400)
            if best is None or r.cost < best.cost:
                best = r
        q = best.x
        tip = self.fk(q)
        dq = np.zeros(7)
        dq[6] = 0.01
        dz = (self.fk(q + dq) - tip) @ n / 0.01                   # tip height change per rad of J7
        self.fk(q)
        info = dict(err_mm=float(np.linalg.norm(tip - goal) * 1000), ax7_dot_n=float(self.axis7() @ n),
                    dz_per_rad=float(dz), down_sign=int(-np.sign(dz)), point=p.tolist(), normal=n.tolist())
        return q, info

    def collide(self, q, allow=()):
        return kb.collisions(self.k, {self.side: q, kb.other(self.side) if hasattr(kb, "other") else
                                      [s for s in kb.SIDES if s != self.side][0]: self.q_other}, allow=allow)

    def path_ok(self, wps, base, n=25):
        """Collisions along min-jerk joint paths between waypoints, beyond those already present at `base`; robot
        self-contacts shallower than 5 mm are model slack (the hanging pose is approximate), not counted."""
        known = {c[:2] for c in self.collide(base)}

        def real(c):
            selfc = c[0].startswith("openarm") and c[1].startswith("openarm")
            return c[:2] not in known and not (selfc and c[2] > -5)
        for a, b in zip(wps[:-1], wps[1:]):
            for x in np.linspace(0, 1, n):
                s = 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5
                new = [c for c in self.collide(a + (b - a) * s) if real(c)]
                if new:
                    return False, new[:3]
        return True, []


def plan(side, pieces, q_rest, q_other, hover_h):
    k = load_kit()
    P = Probe(k, side, q_other)
    out, q0 = {}, None
    for p in pieces:
        q, info = P.hover(p, hover_h, q0)
        bad = []
        if info["err_mm"] > 10:
            bad.append(f"IK tip error {info['err_mm']:.0f} mm")
        if abs(info["dz_per_rad"]) < 0.15:
            bad.append(f"J7 barely lowers the tip ({info['dz_per_rad']:+.2f} m/rad)")
        col = P.collide(q)
        if col:
            bad.append(f"collides at the hover: {col[:2]}")
        # the approach: high above the piece with the tip turned up, then straight down (no sweep through the kit)
        stack = []
        for h in (0.30, 0.18):
            qh_, ih_ = P.hover(p, h, q)
            if ih_["err_mm"] > 10:
                bad.append(f"no IK {h:.2f} m above")
            stack.append(qh_)
        up = stack[0].copy()
        up[6] -= info["down_sign"] * np.radians(25)                 # stick turned up, away from the kit (more: the
                                                                    # butt, 12.5 cm behind the pivot, hits the shoulder)
        out[p] = dict(q=q, info=info, bad=bad, up=up, approach=[up, stack[0], stack[1], q])
        q0 = q
        print(f"{side} {p:6s}: hover tip err {info['err_mm']:4.1f} mm, J7 axis.n {info['ax7_dot_n']:+.2f}, "
              f"tip {info['dz_per_rad']:+.2f} m per rad of J7, q", np.round(np.degrees(q), 0),
              ("  !! " + "; ".join(bad)) if bad else "")
    # the joint path: rest -> side -> first hover -> (lift) -> next ... -> side -> rest
    good = [p for p in pieces if not out[p]["bad"]]
    route = []
    prev = q_rest
    for i, p in enumerate(good):
        q = out[p]["q"]
        appr = out[p]["approach"]
        if i == 0:
            wps = sp.waypoints(prev, appr[0], side)[:-1] + appr      # out to the side, up above the piece, down
        else:
            wps = [prev] + out[good[i - 1]]["approach"][::-1][1:] + appr   # back up the way it came, over, down
        ok, why = P.path_ok([np.asarray(w) for w in wps], q_rest)
        if not ok:
            print(f"  !! path to {p} collides in the model: {why} - {p} skipped")
            continue
        route.append((p, wps))
        prev = q
    # the way back retraces the whole forward route (every segment of it passed the check)
    fwd = [np.asarray(route[0][1][0])] if route else [prev]
    for _, wps in route:
        fwd += [np.asarray(w) for w in wps[1:]]
    back = fwd[::-1]
    ok, why = P.path_ok([np.asarray(w) for w in back], q_rest)
    if not ok:
        print(f"  !! the way back collides in the model: {why}")
    return out, route, back, ok


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", choices=["right", "left"])
    ap.add_argument("--pieces", help="comma list (default: right tom2,tom3,ride; left hihat,snare,tom1,crash)")
    ap.add_argument("--hover", type=float, default=0.06, help="tip above the strike point at the hover (m)")
    ap.add_argument("--max-tap", type=float, default=30.0, help="largest J7 tap (deg)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sides = [a.side] if a.side else ["right", "left"]
    if not a.dry and len(sides) != 1:
        ap.error("real probing: one --side per run")
    meas = json.loads((kc.OUT / "kit_measured.json").read_text())
    print("kit measured", meas["t"], "pieces", sorted(meas["pieces"]))
    hang = {"right": np.zeros(7), "left": np.zeros(7)}
    if not a.dry:
        for s in kb.SIDES:
            hang[s] = kc.read_arm(s)
    else:
        hang["left"] = np.radians([8.4, -3.7, 12.9, 27.0, 10.9, -27.9, 18.9])      # hanging, read 2026-12-08
        hang["right"] = hang["left"] * np.array([-1, -1, -1, 1, -1, -1, -1])
    for side in sides:
        pieces = (a.pieces.split(",") if a.pieces else DEFAULT[side])
        other = [s for s in kb.SIDES if s != side][0]
        out, route, back, back_ok = plan(side, pieces, hang[side], hang[other], a.hover)
        print(f"{side}: route {[p for p, _ in route]}, way back {'ok' if back_ok else 'COLLIDES'}")
        if not a.dry:
            if not back_ok or not route:
                raise SystemExit("not driving: no collision-free route")
            run(side, out, route, back, hang[side], a)


def run(side, out, route, back, q_rest, a):
    import sim2real as s2
    from arm_bringup import KD, KD_DAMP, KP, Arm
    midi = s2.start_midi()
    q_midi = midi[0]
    arm = Arm({"right": "can_right", "left": "can_left"}[side], False, gripper=False)
    arm.refresh()
    q_now, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
        raise SystemExit("some motor does not reply")
    if np.degrees(np.abs(q_now[:7] - q_rest)).max() > 3:
        raise SystemExit("the arm moved since the plan")
    kp, kd = KP[:7].copy(), KD[:7].copy()

    class FF:
        tau_ = np.zeros(7)

        def tau(self, *_):
            return self.tau_
    ff = FF()
    log = csv.writer(open(kc.OUT / f"probe_{side}_{time.strftime('%H%M%S')}.csv", "w", newline=""))
    hold = lambda x: (lambda t: (x, np.zeros(7), np.zeros(7)))   # noqa: E731

    def go(wps, tag, use_ff=False):
        for x, y, T in zip(wps[:-1], wps[1:], sp.durations([np.asarray(w) for w in wps])):
            s2.track(arm, ff, s2.move_ref(np.asarray(x), np.asarray(y), T), T, kp, kd, use_ff, log, tag)

    def drain():
        notes = []
        while not q_midi.empty():
            it = q_midi.get()
            if it[0] == "midi" and it[2] == "note_on" and it[4] > 0:
                notes.append((it[3], it[4]))
        return notes
    cams = {}
    try:
        cams["rs"] = kc.Camera("rs")
    except Exception as e:                         # pictures are a diagnostic only
        print("no RealSense pictures:", e)

    def snap(name):
        import cv2
        for cn, c in cams.items():
            d_ = kc.OUT / "probe_pics"
            d_.mkdir(exist_ok=True)
            cv2.imwrite(str(d_ / f"{time.strftime('%H%M%S')}_{name}_{cn}.jpg"), c.frame())
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    R = res.setdefault(side, {})
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    found = []
    try:
        s2.track(arm, ff, hold(q_rest), 1.5, kp * 0.3, kd, False, log, "ramp")
        for p, wps in route:
            go(wps, f"to_{p}", use_ff=bool(found))
            qh = np.asarray(out[p]["q"])
            ds_ = out[p]["info"]["down_sign"]
            rows = s2.track(arm, ff, hold(qh), 1.0, kp, kd, False, log, "grav")
            snap(f"{side}_{p}_hover")
            ff.tau_ = np.mean([r[23:30] for r in rows[len(rows) // 2:]], axis=0).astype(float)
            hit, h_drop = None, 0
            while hit is None and h_drop <= 2:
                base = qh.copy()
                for amp in np.arange(4.0, a.max_tap + 0.1, 2.0):
                    tgt = base.copy()
                    tgt[6] += ds_ * np.radians(amp)
                    drain()
                    td = max(0.2, 1.875 * np.radians(amp) / 2.5)              # peak J7 speed <= 2.5 rad/s
                    r1 = s2.track(arm, ff, s2.move_ref(base, tgt, td), td, kp, kd, True, log, f"tap{amp:.0f}",
                                  dq_max=4.0)
                    r2 = s2.track(arm, ff, s2.move_ref(tgt, base, td * 1.5), td * 1.5, kp, kd, True, log, "up",
                                  dq_max=4.0)
                    s2.track(arm, ff, hold(base), 0.25, kp, kd, True, log, "pause")
                    notes = drain()
                    if notes:
                        q7 = np.array([float(r[15]) for r in r1 + r2])
                        deep = q7[np.argmax(ds_ * q7)]
                        c = base.copy()
                        c[6] = deep - ds_ * np.radians(1.0)
                        hit = dict(q=c, amp=float(amp), notes=notes)
                        break
                if hit is None:
                    h_drop += 1
                    if h_drop > 2:
                        break
                    P = Probe(load_kit(), side, np.zeros(7))
                    qn, info = P.hover(p, a.hover - 0.04 * h_drop, qh)
                    print(f"  {p}: no hit up to {a.max_tap:.0f} deg -> hover {a.hover - 0.04 * h_drop:.2f} m")
                    s2.track(arm, ff, s2.move_ref(qh, qn, 2.0), 2.0, kp, kd, True, log, "lower")
                    qh = qn
            snap(f"{side}_{p}_{'hit' if hit else 'nohit'}")
            if hit:
                R[p] = hit["q"].tolist()
                R["up_sign"] = -ds_
                R.setdefault("midi_note", {})[p] = int(hit["notes"][0][0])
                R.setdefault("t", {})[p] = time.strftime("%F %T")
                OUT.write_text(json.dumps(res, indent=1))
                found.append(p)
                print(f"  {p}: HIT at tap {hit['amp']:.0f} deg (note {hit['notes'][0][0]}, vel {hit['notes'][0][1]}); "
                      f"contact J7 {np.degrees(hit['q'][6]):+.1f} deg")
            else:
                print(f"  {p}: not found")
            # continue from where the arm is (the hover, possibly lowered)
            route_next = [(pp, w) for pp, w in route if pp not in found and pp != p]
            if route_next:
                nxt = route_next[0]
                w = list(nxt[1])
                w[0] = qh
                route[route.index(nxt)] = (nxt[0], w)
            back[0] = qh
        go(back, "back", use_ff=False)
        s2.track(arm, ff, hold(q_rest), 1.0, kp * 0.3, kd, False, log, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damping 1.5 s (support the arm), then motors off")
        for _ in range(300):
            arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
            time.sleep(0.005)
    finally:
        arm.oa.disable_all()
        arm.oa.recv_all(2000)
        midi[2].close()
        for c in cams.values():
            c.close()
    print(f"{side}: found {found}; saved {OUT}")


if __name__ == "__main__":
    main()
