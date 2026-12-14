"""Wrist-stroke contact pose for robot/stroke_lab.py: the calibrated tip on the piece 3 cm from its centre towards the
shoulder, J7 moving the tip along the face normal, stick ~15 deg to the face, near the natural pose, armour clear.
  python robot/stroke_lab_pose.py right tom2   -> data/robot/stroke_lab/contact_right_tom2.json
"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy.optimize import least_squares
import mujoco, stroke_lab as sl
sc, g = sl.twin(); s = sys.argv[1] if len(sys.argv) > 1 else "right"; piece = sys.argv[2] if len(sys.argv) > 2 else "tom2"
C = json.load(open(sl.ROOT / "data/robot/stick_calib.json"))[s]["tip_link7"]
qn, up = sl.contact_pose(g, s, piece, natural=True)
K = json.load(open(sl.ROOT / "data/robot/kitcam/kit_measured.json"))["pieces"][piece]
c, n = np.array(K["centre"]), np.array(K["normal"]); n /= np.linalg.norm(n)
o = "left" if s == "right" else "right"
g.baseline({s: np.zeros(7), o: np.zeros(7)})
P = np.eye(3) - np.outer(n, n)
def frame(q):
    g.set({s: q}); mujoco.mj_kinematics(g.m, g.d); b = g.m.body(f"openarm_{s}_link7").id
    R = g.d.xmat[b].reshape(3, 3); return R, g.d.xpos[b]
def feats(q):
    R, p = frame(q); tip = R @ C + p
    q2 = q.copy(); q2[6] += 1e-3; R2, p2 = frame(q2); j7 = (R2 @ C + p2 - tip) / 1e-3
    u = R @ np.asarray(C); u /= np.linalg.norm(u)
    elev = np.degrees(np.arcsin(np.clip(-(u @ n), -1, 1)))
    return tip, j7, elev
rob = c - 0.03 * (P @ (c - np.r_[0, -0.2 if s == "right" else 0.2, c[2]])) / max(np.linalg.norm(P @ (c - np.r_[0, -0.2 if s == "right" else 0.2, c[2]])), 1e-9)
target = rob                                         # 3 cm from the centre towards the robot's shoulder
def res(q):
    tip, j7, elev = feats(q)
    nj = np.linalg.norm(j7) + 1e-9
    return np.r_[40 * (tip - target), 2.0 * P @ j7 / nj, 1.0 * (1 - (j7 @ n) / nj * up), 0.05 * (elev - 15),
                 0.3 * (q[:6] - qn[:6])]
best = None
for seed in range(12):
    q0 = qn + (np.random.default_rng(seed).normal(0, 0.25, 7) if seed else 0)
    r = least_squares(res, q0, bounds=(qn - np.radians(70), qn + np.radians(70)))
    tip, j7, elev = feats(r.x)
    nj = np.linalg.norm(j7); bad = g.clearance_bad({s: r.x, o: np.zeros(7)})
    gap = sc.kit_gap(g, s, sl.lifted(r.x, up, 37), sc.kit_disks())
    ok = not [b for b in bad if b[1] != "stick-kit"]
    score = r.cost + (0 if ok else 100)
    print(seed, "cost %.3f" % r.cost, "tip err %.0f mm" % (1000 * np.linalg.norm(tip - target)), "J7 normal %.2f tang %.2f" % (j7 @ n * up, np.linalg.norm(P @ j7)),
          "elev %.0f" % elev, "armour ok" if ok else bad[:2], "lift37 gap %.0f mm %s" % (1000 * gap[0], gap[1]), "q", np.degrees(r.x).round(0).tolist())
    if best is None or score < best[0]: best = (score, r.x)
json.dump(dict(side=s, piece=piece, q=best[1].tolist(), up=up), open(sl.OUT / f"contact_{s}_{piece}.json", "w"), indent=1)
