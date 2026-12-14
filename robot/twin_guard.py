"""Collision guard for real-robot runs: every commanded joint path is replayed in the MuJoCo twin (CAD armour + CAD
kit + CAD stick, sim/robot_cad.py, sim/ded70_cad.py) BEFORE the motors are enabled; a path through the armour (or the
other arm) is refused.

  python robot/twin_guard.py --pose right:ready,left:ready          # check single poses (data/robot/kit_taught.json)
  from twin_guard import Guard;  g = Guard();  bad = g.check_path({"right": [qA, qB, ...], "left": [...]})

Real joint angles in; the twin adds the J7 offsets of data/robot/model_calib.json (unverified until checked with
robot/kit_overlay.py). Contacts are classified:
  armour   any arm link or stick inside the CAD torso / skirt / head / shoulder shields      -> BLOCK
  arms     one arm (or its stick) inside the other                                          -> BLOCK
  kit      a link or the stick shaft inside a pad rim, cymbal, rack tube                     -> warning
  (the stick TIP region on a drum head / cymbal = playing, ignored)
Kit layout: data/robot/kitcam/ded70_layout_measured.yaml (robot/kit_locate.py), else the 2026-12-09 fitted one.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("KIT_GRIP", "v112")
os.environ.setdefault("KIT_STICK", "cad")
os.environ.setdefault("KIT_DRUM_MESH", "cad")
os.environ.setdefault("KIT_ROBOT_MESH", "cad")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
import kit_bimanual as kb  # noqa: E402
import mujoco  # noqa: E402
import yaml  # noqa: E402

KC = ROOT / "data/robot/kitcam"
PEN = 0.004            # m: deeper than this counts (CAD hull pieces, CAD vs real: allow a few mm)
WORSE = 5.0            # mm: a contact already there at the path's start pose (the real arm IS there, e.g. the hanging
                       # left upper arm "in" the CAD side tasset by 5-10 mm) blocks only if it gets this much deeper
STEP_DEG = 2.0         # path resolution
# CLEARANCE (2026-12-09: a stick knocked a chest plate off while the twin's stick passed the skirt at 1.8 cm - the
# twin's stick is still 10-20 cm off the real one): moving parts must keep this far from the armour
STICK_MARGIN = 0.10    # m, the stick (uncertain until robot/stick_track.py has measured the real tip)
LINK_MARGIN = 0.03     # m, arm links 3..7 (unless the real robot already sits closer: baseline())
# 2026-12-09: the stick hit a drum on a side-path move whose twin stick kept 9 cm from the snare rim. For moves that
# are not playing (routes, poses), set Guard.kit_margin: the stick must stay this far from every drum / cymbal.
KIT_MARGIN_MOVE = 0.20
# SKIRT (opt-in, 2026-12-10): the right wrist hit the real skirt (tassets) on a route whose twin wrist kept 5 cm from
# the CAD skirt (the real one stands further out / is wider). GUARD_SKIRT_M=0.08: arm links 3..7 and the stick must keep
# this far from either skirt, except where the path starts closer and is moving away (never closer again).
SKIRT_M = float(os.environ.get("GUARD_SKIRT_M", 0.0))
# the upper arm / elbow (links 3, 4) may come closer: the hanging elbow rests on the real skirt where the twin says 1 mm
# (the CAD skirt is right there); the twin distance of links 3, 4 counts this much extra (m)
SKIRT_ELBOW_BONUS = float(os.environ.get("GUARD_SKIRT_ELBOW_BONUS", 0.0))


def layout_path():
    for p in (KC / "ded70_layout_contact.yaml", KC / "ded70_layout_live.yaml", KC / "ded70_layout_measured.yaml", KC / "ded70_layout_cadfit.yaml"):
        if p.exists():
            return p


class Guard:
    def __init__(self, layout=None):
        lay = Path(layout) if layout else layout_path()
        L = yaml.safe_load(lay.read_text())
        self.layout = lay
        self.kit = kb.Kit(snare_top=L["snare"]["position"], layout=L)
        m = self.m = self.kit.m
        self.d = mujoco.MjData(m)
        cal = ROOT / "data/robot/model_calib.json"
        off = json.loads(cal.read_text()).get("j7_model_minus_real_deg", {}) if cal.exists() else {}
        self.off = {s: np.radians(off.get(s, 0.0)) for s in kb.SIDES}
        self.side_of = {}
        for b in range(m.nbody):
            n = m.body(b).name
            for s in kb.SIDES:
                if n.startswith(f"openarm_{s}_") or n == f"stick_{s}_body" or n == f"stick_mount_{s}":
                    self.side_of[b] = s
        torso = m.body("openarm_body_link0").id
        self.armour = {g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == torso}
        for s in kb.SIDES:                      # the shoulder shield / screen on link1 counts as armour too
            self.armour |= {g for g in range(m.ngeom) if m.geom_contype[g] and
                            m.geom_bodyid[g] == m.body(f"openarm_{s}_link1").id and m.geom(g).name.startswith("cad_")}
        self.heads = set(self.kit.geom.values())
        self.sticks = set(self.kit.stick.values())
        self.known = {}          # contacts at poses the real robot is known to be in (baseline(): its rest pose)
        self.known_clear = {}    # side -> link clearance at the baseline pose
        self.rest_poses = {}     # side -> [baseline q]: a path may leave / arrive at these near the skirt
        self.kit_margin = 0.0    # > 0: the stick must keep this far from the kit (non-playing moves)
        self.skip_stick_margin = False   # True only while checking a path the user guided by hand (pose_kit
        # --teach-approach, user OK 2026-12-11): the real stick has already been there; contacts / skirt still count
        sticks = set(self.kit.stick.values())
        sb = {m.geom_bodyid[x] for x in sticks}
        self.kit_geoms = np.array([x for x in range(m.ngeom) if m.geom_contype[x] and x not in sticks
                                   and m.geom_bodyid[x] not in sb
                                   and not m.body(m.geom_bodyid[x]).name.startswith("openarm")])
        self.skirt = np.array(sorted(g for g in self.armour if "Tasset" in m.geom(g).name))
        self.moving = {s: [g for g in range(m.ngeom) if m.geom_contype[g] and
                           m.geom_bodyid[g] in {m.body(f"openarm_{s}_link{i}").id for i in range(3, 8)}]
                       for s in kb.SIDES}

    def baseline(self, qs):
        """Register a pose the real robot IS in (e.g. hanging at rest): its contacts are tolerated (+WORSE mm)."""
        for s_, q_ in qs.items():
            self.rest_poses.setdefault(s_, []).append(np.asarray(q_, float).copy())
        for kind, a, b, dep in self.contacts(qs):
            self.known[(a, b)] = max(dep, self.known.get((a, b), -1e9))
        c = self.clearance(qs)
        for s in qs:
            k = self.known_clear.get(s, (9.0, 9.0, 9.0))
            self.known_clear[s] = (min(k[0], c[s][0]), min(k[1], c[s][1]), min(k[2], c[s][2]))

    def clearance(self, qs=None):
        """{side: (stick clearance, link clearance)} to the armour (m, negative = inside) at qs (or as last set)."""
        m, d = self.m, self.d
        if qs is not None:
            self.set(qs)
            mujoco.mj_forward(m, d)
        ft = np.zeros(6)
        out = {}
        arm = np.array(sorted(self.armour))
        apos, arad = d.geom_xpos[arm], m.geom_rbound[arm]
        for s in kb.SIDES:
            res = []
            for geoms, margin in (([self.kit.stick[s]], STICK_MARGIN), (self.moving[s], LINK_MARGIN)):
                best = 9.0
                for g in geoms:
                    near = arm[np.linalg.norm(apos - d.geom_xpos[g], axis=1) - arad - m.geom_rbound[g] < margin + 0.02]
                    for c in near:
                        best = min(best, mujoco.mj_geomDistance(m, d, g, int(c), margin + 0.05, ft))
                res.append(best)
            if self.kit_margin > 0:
                kp_, kr = d.geom_xpos[self.kit_geoms], m.geom_rbound[self.kit_geoms]
                st_ = self.kit.stick[s]
                near = self.kit_geoms[np.linalg.norm(kp_ - d.geom_xpos[st_], axis=1) - kr - m.geom_rbound[st_]
                                      < self.kit_margin + 0.02]
                res.append(min([mujoco.mj_geomDistance(m, d, st_, int(c), self.kit_margin + 0.05, ft)
                                for c in near] or [9.0]))
            else:
                res.append(9.0)
            out[s] = tuple(res)
        return out

    def skirt_clear(self, qs=None):
        """{side: (m, link name)}: nearest distance of links 3..7 and the stick to either skirt (tassets); links 3, 4
        get SKIRT_ELBOW_BONUS added."""
        m, d = self.m, self.d
        if qs is not None:
            self.set(qs)
            mujoco.mj_forward(m, d)
        ft = np.zeros(6)
        apos, arad = d.geom_xpos[self.skirt], m.geom_rbound[self.skirt]
        out = {}
        for s in kb.SIDES:
            best = (9.0, "")
            for g in self.moving[s] + [self.kit.stick[s]]:
                near = self.skirt[np.linalg.norm(apos - d.geom_xpos[g], axis=1) - arad - m.geom_rbound[g] < 0.15]
                for c in near:
                    x = mujoco.mj_geomDistance(m, d, g, int(c), 0.2, ft)
                    if m.body(m.geom_bodyid[g]).name.endswith(("link3", "link4")):
                        x += SKIRT_ELBOW_BONUS
                    if x < best[0]:
                        best = (x, m.body(m.geom_bodyid[g]).name)
            out[s] = best
        return out

    def skirt_bad(self, Qs, tag):
        """Qs: list of {side: q} along a path. [(tag, "skirt", side link, "skirt", clearance mm)] where a side is closer
        than SKIRT_M AND closer than both somewhere before and somewhere after on this path: a path may leave a pose near
        the skirt (rest) or arrive at one, moving away / toward it monotonically, but never dip toward it in between."""
        if SKIRT_M <= 0 or not Qs:
            return []
        C = [self.skirt_clear(qs) for qs in Qs]
        bad = []
        for s in Qs[0]:
            x = np.array([c[s][0] for c in C])
            def known(q):
                return any(np.degrees(np.abs(q - r).max()) < 3.0 for r in self.rest_poses.get(s, []))
            # the best clearance so far from the start / from here to the end; an end that is not a baseline
            # (rest) pose gets no leave / arrive allowance (2026-12-10: the route that hit ENDED near the skirt)
            pre = np.maximum.accumulate(x) if known(Qs[0][s]) else np.full(len(x), 9.0)
            post = np.maximum.accumulate(x[::-1])[::-1] if known(Qs[-1][s]) else np.full(len(x), 9.0)
            for i in np.where((x < SKIRT_M) & (x < pre - 0.005) & (x < post - 0.005))[0]:
                bad.append((tag(int(i)), "skirt", f"{s} {C[i][s][1]}", "skirt", round(x[i] * 1000)))
        return bad

    def clearance_bad(self, qs):
        """[(side, part, clearance m)] closer to the armour than the margins allow."""
        bad = []
        for s, (cs, cl, ck) in self.clearance(qs).items():
            if s not in qs:
                continue
            k = self.known_clear.get(s, (9.0, 9.0, 9.0))
            if cs < STICK_MARGIN and cs < k[0] - 0.005 and not self.skip_stick_margin:  # closer than at rest and the margin
                bad.append((s, "stick", round(cs, 3)))
            if ck < self.kit_margin and ck < k[2] - 0.005:
                bad.append((s, "stick-kit", round(ck, 3)))
            if cl < LINK_MARGIN and cl < k[1] - 0.005:
                bad.append((s, "arm", round(cl, 3)))
        return bad

    def set(self, qs):
        for s, q in qs.items():
            q = np.asarray(q, float).copy()
            q[6] += self.off[s]
            self.d.qpos[self.kit.qi[s]] = q

    def contacts(self, qs):
        """[(kind, name1, name2, depth_mm)] at the real joint angles qs {side: q} (other arm: as last set)."""
        m, d = self.m, self.d
        self.set(qs)
        mujoco.mj_forward(m, d)
        out = []
        for c in d.contact[:d.ncon]:
            if c.dist > -PEN:
                continue
            g1, g2 = c.geom1, c.geom2
            s1, s2 = self.side_of.get(m.geom_bodyid[g1]), self.side_of.get(m.geom_bodyid[g2])
            if s1 is None and s2 is None:
                continue
            if (g1 in self.sticks and g2 in self.heads) or (g2 in self.sticks and g1 in self.heads):
                continue                                    # playing
            if g1 in self.armour or g2 in self.armour:
                kind = "armour"
            elif s1 and s2 and s1 != s2:
                kind = "arms"
            else:
                kind = "kit"
            nm = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name   # noqa: E731
            out.append((kind, nm(g1), nm(g2), round(-c.dist * 1000, 1)))
        return out

    def check_path(self, W, label=""):
        """W: {side: [q waypoints]} (equal lengths, linear joint moves between them, as bimanual_play.Duo.move).
        Returns [(segment, fraction, kind, a, b, depth_mm)] for every BLOCKING contact, prints kit warnings."""
        sides = list(W)
        n = len(W[sides[0]])
        bad, warn = [], {}
        base = dict(self.known)
        for kind, a, b, dep in self.contacts({s: np.asarray(W[s][0], float) for s in sides}):
            base[(a, b)] = max(dep, base.get((a, b), -1e9))
        for k in range(n - 1):
            A = {s: np.asarray(W[s][k], float) for s in sides}
            B = {s: np.asarray(W[s][k + 1], float) for s in sides}
            span = max(np.degrees(np.abs(B[s] - A[s]).max()) for s in sides)
            for x in np.linspace(0, 1, max(2, int(np.ceil(span / STEP_DEG)) + 1)):
                qx = {s: A[s] + (B[s] - A[s]) * x for s in sides}
                for s_, part, cl in self.clearance_bad(qx):
                    bad.append((k, round(float(x), 2), "clearance", f"{s_} {part}", "armour", round(cl * 1000)))
                for kind, a, b, dep in self.contacts(qx):
                    if kind == "kit":
                        warn.setdefault((a, b), (k, x, dep))
                    elif dep > base.get((a, b), -1e9) + WORSE or (a, b) not in base:
                        if (a, b) in base and dep <= base[(a, b)] + WORSE:
                            continue
                        bad.append((k, round(float(x), 2), kind, a, b, dep))
        Qs, tags = [], []
        for k in range(n - 1):
            A = {s: np.asarray(W[s][k], float) for s in sides}
            B = {s: np.asarray(W[s][k + 1], float) for s in sides}
            span = max(np.degrees(np.abs(B[s] - A[s]).max()) for s in sides)
            for x in np.linspace(0, 1, max(2, int(np.ceil(span / STEP_DEG)) + 1)):
                Qs.append({s: A[s] + (B[s] - A[s]) * x for s in sides})
                tags.append((k, round(float(x), 2)))
        bad += [(t[0], t[1]) + b[1:] for b in self.skirt_bad(Qs, lambda i: tags[i]) for t in [b[0]]]
        for (a, b), (k, x, dep) in warn.items():
            print(f"  guard {label}: kit contact {a} / {b} ({dep} mm) in segment {k} at {x:.0%}")
        return bad

    def check_traj(self, Q, every=4):
        """Q: {side: (N, 7) array on the control grid}; checks every `every`-th sample. Blocking contacts only."""
        sides = list(Q)
        n = min(len(Q[s]) for s in sides)
        bad = []
        base = dict(self.known)
        for kind, a, b, dep in self.contacts({s: Q[s][0] for s in sides}):
            base[(a, b)] = max(dep, base.get((a, b), -1e9))
        for i in range(0, n, every):
            for s_, part, cl in self.clearance_bad({s: Q[s][i] for s in sides}):
                bad.append((i, "clearance", f"{s_} {part}", "armour", round(cl * 1000)))
            for kind, a, b, dep in self.contacts({s: Q[s][i] for s in sides}):
                if kind != "kit" and dep > base.get((a, b), -1e9) + WORSE:
                    bad.append((i, kind, a, b, dep))
        idx = list(range(0, n, every))
        bad += self.skirt_bad([{s: Q[s][i] for s in sides} for i in idx], lambda j: idx[j])
        return bad


def report(bad, what):
    if not bad:
        print(f"guard: {what}: clear of the armour and the other arm")
        return True
    seen = {}
    for b in bad:
        seen.setdefault(b[-4:-1], b)
    print(f"guard: {what}: {len(bad)} blocking contacts, e.g.")
    for key, b in list(seen.items())[:8]:
        print("   ", b)
    return False


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--pose", required=True, help="side:name[,side:name] from kit_taught.json")
    a = ap.parse_args()
    T = json.loads((ROOT / "data/robot/kit_taught.json").read_text())
    g = Guard()
    print("layout", g.layout.name)
    qs = {}
    for item in a.pose.split(","):
        s, name = item.split(":")
        qs[s] = np.array(T[s][name])
    for c in g.contacts(qs):
        print(c)


if __name__ == "__main__":
    main()
