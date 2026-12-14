"""Camera pose in the robot frame from a tag fixed on each V11.2 gripper (robot/kitcam.yaml tags.gripper), motors OFF.

  python robot/cam_handeye.py right [--cam rs]   # live window; hold the right arm still in a pose, space = sample
  python robot/cam_handeye.py left  [--cam rs]
  python robot/cam_handeye.py solve [--cam rs]   # all samples of both arms together
(the camera must see the gripper tags; if it cannot, register it with robot/cam_touch.py instead)

AUTOMATIC (the robot moves itself, HARDWARE-UNTESTED):
  python robot/cam_handeye.py seed right         # motors OFF: hold the right arm in ONE pose with the stick tip >= 30 cm
                                                 # above everything and the gripper tag facing the camera, then run
  python robot/cam_handeye.py auto right --cam rs   # motors ON: rest -> seed, then --n poses around it (wrist turned
                                                 # +-25 deg, J1-J4 a few deg), a sample at each, back to rest
  python robot/cam_handeye.py solve --cam rs
Per arm take 8-12 samples: the gripper tag clearly visible, the wrist turned / tilted differently each time (rotation
variety matters more than position), the arm held still while the sample is taken (it reads 5 frames + joints twice).
Unknowns: T_world_cam (shared) and T_link7_tag per arm; least squares on the tag corner reprojection over all samples.
Out: data/robot/kitcam/<cam>/handeye_samples.json, handeye.json (+ residuals; > 2-3 px mean = a bad sample or joint signs)
"""
import json
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import kitcam as kc

def collect(side, cam_name):
    SAMPLES = kc.cam_dir(cam_name) / "handeye_samples.json"
    cam = kc.Camera(cam_name)
    K, dist = kc.intrinsics(cam_name)
    tid = kc.CFG["tags"]["gripper"].get(side)
    if tid is None:
        raise SystemExit(f"set tags.gripper.{side} in robot/kitcam.yaml")
    S = json.loads(SAMPLES.read_text()) if SAMPLES.exists() else []
    det = kc.detector()
    cv2.namedWindow("handeye", cv2.WINDOW_NORMAL)
    while True:
        f = cam.frame()
        tp = kc.tag_poses(f, K, dist, det)
        show = f.copy()
        if tid in tp:
            cv2.polylines(show, [tp[tid][2].astype(int)], True, (0, 220, 0), 2)
        n = sum(s["side"] == side for s in S)
        cv2.putText(show, f"{side} gripper tag {tid}: {'SEEN' if tid in tp else 'not seen'}   samples {n}  "
                    "(space sample, q quit)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.imshow("handeye", show)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            q1 = kc.read_arm(side)
            cs = []
            for _ in range(5):
                tp = kc.tag_poses(cam.frame(), K, dist, det)
                if tid in tp:
                    cs.append(tp[tid][2])
            q2 = kc.read_arm(side)
            if len(cs) < 4:
                print("tag not seen in the sample frames")
                continue
            move = np.degrees(np.abs(q2 - q1).max())
            jit = float(np.abs(np.array(cs) - np.mean(cs, 0)).max())
            if move > 0.5 or jit > 1.5:
                print(f"moved during the sample (joints {move:.2f} deg, corners {jit:.1f} px): hold still, again")
                continue
            S.append(dict(side=side, q=((q1 + q2) / 2).tolist(), corners=np.mean(cs, 0).tolist(), tag=tid,
                          t=time.strftime("%F %T")))
            SAMPLES.write_text(json.dumps(S, indent=1))
            print(f"sample {n + 1}: q", np.round(np.degrees((q1 + q2) / 2), 1))
    cv2.destroyAllWindows()


def seed(side, cam_name="rs", wait=0.0):
    """wait > 0: watch the camera and the (motors-off) joints for up to `wait` s; save as soon as a gripper tag is
    seen and the arm has been still for 1.5 s (records which tag id this arm carries)."""
    if not wait:
        q = kc.read_arm(side)
        kc.save(f"seed_{side}.json", dict(q=q.tolist(), t=time.strftime("%F %T")))
        return print(f"{side} seed:", np.round(np.degrees(q), 1))
    sys.path.insert(0, str(kc.ROOT / "robot"))
    from arm_bringup import Arm
    arm = Arm({"right": "can_right", "left": "can_left"}[side], False, gripper=False)
    cam, det = kc.Camera(cam_name), kc.detector()
    K, dist = kc.intrinsics(cam_name)
    own = (kc.CFG["tags"].get("gripper") or {}).get(side)
    gids = {own} if own is not None else set(range(35)) - set(kc.CFG["tags"].get("pieces") or {})
    hist, t_end, last = [], time.monotonic() + wait, 0
    arm.refresh(3)
    q_start = arm.state()[0][:7].copy()             # the arm must be lifted away from here before a pose counts
    print(f"waiting up to {wait:.0f} s: hold the {side} arm still above the kit, gripper tag facing the camera")
    try:
        while time.monotonic() < t_end:
            arm.refresh(2)
            q = arm.state()[0][:7].copy()
            seen = [t for t in kc.tag_poses(cam.frame(), K, dist, det) if t in gids]
            now = time.monotonic()
            hist = [h for h in hist if now - h[0] < 1.5] + [(now, q, tuple(seen))]
            if now - last > 2:
                print(f"  gripper tags seen {seen or '-'}")
                last = now
            still = np.degrees(np.ptp([h[1] for h in hist], 0)).max() < 0.5
            ids = {i for h in hist for i in h[2]}
            frac = np.mean([len(h[2]) > 0 for h in hist])
            moved = np.degrees(np.abs(q - q_start)).max() > 15
            if len(ids) == 1 and still and moved and now - hist[0][0] > 1.2 and frac >= 0.3:
                tid = ids.pop()
                kc.save(f"seed_{side}.json", dict(q=q.tolist(), tag=tid, t=time.strftime("%F %T")))
                print(f"{side} seed saved: tag {tid} on this gripper (seen in {frac:.0%} of frames); q",
                      np.round(np.degrees(q), 1))
                return tid
            if len(ids) > 1:
                hist = hist[-1:]
    finally:
        cam.close()
    raise SystemExit("no still pose with exactly one gripper tag visible")


class CamThread:
    """Grabs frames continuously (the arm loop must not stop for the camera): latest() = frames since a time."""

    def __init__(self, name):
        import threading
        self.cam, self.buf, self.run = kc.Camera(name), [], True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.run:
            f = self.cam.frame()
            self.buf = (self.buf + [(time.monotonic(), f)])[-40:]

    def since(self, t):
        return [f for tt, f in self.buf if tt >= t]

    def close(self):
        self.run = False
        self.th.join(2)
        self.cam.close()


def kit_tags(cam, K, dist, det, n=5):
    """Mean corners of the kit tags over the latest n frames (a fixed camera sees them at fixed pixels)."""
    pcs = set(kc.CFG["tags"].get("pieces") or {})
    acc = {}
    for f in cam.since(time.monotonic() - 0.5)[-n:] if hasattr(cam, "since") else [cam.frame()]:
        for t, (_, _, c) in kc.tag_poses(f, K, dist, det).items():
            if t in pcs:
                acc.setdefault(t, []).append(c)
    return {t: np.mean(v, 0) for t, v in acc.items()}


def auto(side, cam_name, n):
    import csv
    sys.path.insert(0, str(kc.ROOT / "robot"))
    import sim2real as s2
    from arm_bringup import KD, KD_DAMP, KP, Arm
    sp = kc.OUT / f"seed_{side}.json"
    if not sp.exists():
        raise SystemExit(f"no seed pose: run  robot/cam_handeye.py seed {side}  first (motors off)")
    qs = np.array(json.loads(sp.read_text())["q"])
    tid = json.loads(sp.read_text()).get("tag") or (kc.CFG["tags"].get("gripper") or {}).get(side)
    if tid is None:
        raise SystemExit(f"set tags.gripper.{side} in robot/kitcam.yaml")
    print(f"{side} gripper tag {tid}")
    K, dist = kc.intrinsics(cam_name)
    det, det_g = kc.detector(), kc.detector(small=True)
    rng = np.random.default_rng(int(time.time()))                 # new poses on every run (samples accumulate)
    lim = np.radians([6, 5, 8, 8, 15, 12, 15])                    # J1..J7 offsets around the seed (small: the
                                                                  # gripper tag is small and must stay facing)
    poses = [qs] + [qs + rng.uniform(-1, 1, 7) * lim for _ in range(n - 1)]
    SAMPLES = kc.cam_dir(cam_name) / "handeye_samples.json"
    S = json.loads(SAMPLES.read_text()) if SAMPLES.exists() else []
    cam = CamThread(cam_name)
    arm = Arm({"right": "can_right", "left": "can_left"}[side], False, gripper=False)
    arm.refresh()
    q_rest, _, _, tm, tr = arm.state()
    if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
        raise SystemExit("some motor does not reply")
    q_rest = q_rest[:7].copy()
    far = np.degrees(np.abs(q_rest - qs)).max()
    print(f"rest -> seed: largest joint move {far:.0f} deg")
    if far > 100:
        raise SystemExit("rest more than 100 deg from the seed")
    if far < 15:
        raise SystemExit("the arm is not hanging (it is within 15 deg of the seed): lower it to its rest first - the "
                         "start pose is also where it returns and turns the motors off")
    ref_kit = kit_tags(cam, K, dist, det)                        # camera-moved check
    print("kit tags at start:", sorted(ref_kit))
    model, kp, kd = s2.Model(), KP[:7].copy(), KD[:7].copy()
    f = open(kc.cam_dir(cam_name) / f"handeye_auto_{side}_{time.strftime('%H%M%S')}.csv", "w", newline="")
    log = csv.writer(f)
    hold = lambda x: (lambda t: (x, np.zeros(7), np.zeros(7)))   # noqa: E731
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    got = 0
    try:
        s2.track(arm, model, hold(q_rest), 1.5, kp * 0.3, kd, False, log, "ramp")
        import side_path as sp_
        wp = sp_.waypoints(q_rest, qs, side)                   # out to the side first (armour skirt)
        for a_, b_, T_ in zip(wp[:-1], wp[1:], sp_.durations(wp)):
            s2.track(arm, model, s2.move_ref(a_, b_, T_), T_, kp, kd, False, log, "go")
        prev = qs
        for i, q in enumerate(poses):
            s2.track(arm, model, s2.move_ref(prev, q, 1.5), 1.5, kp, kd, False, log, "move")
            t_still = time.monotonic() + 0.6
            rows = s2.track(arm, model, hold(q), 1.2, kp, kd, False, log, "hold")
            prev = q
            qm = np.array([r[9:16] for r in rows[len(rows) // 2:]], float)
            frs = cam.since(t_still)
            cs = [tp[tid][2] for fr in frs for tp in [kc.tag_poses(fr, K, dist, det_g)] if tid in tp]
            if len(cs) < max(4, 0.4 * len(frs)):
                print(f"pose {i + 1}/{n}: tag {tid} in {len(cs)}/{len(frs)} frames - skipped")
                continue
            jit = float(np.abs(np.array(cs) - np.mean(cs, 0)).max())
            if jit > 2.5 or np.degrees(np.ptp(qm, 0)).max() > 0.3:
                print(f"pose {i + 1}/{n}: not still (corners {jit:.1f} px) - skipped")
                continue
            kt_ = kit_tags(cam, K, dist, det)
            shift = [np.linalg.norm(kt_[t] - ref_kit[t], axis=1).mean() for t in kt_ if t in ref_kit]
            if shift and np.median(shift) > 3.0:
                raise RuntimeError(f"the camera moved (kit tags shifted {np.median(shift):.1f} px): samples from "
                                   "before and after cannot be mixed - fix the camera, clear, start again")
            S.append(dict(side=side, q=qm.mean(0).tolist(), corners=np.mean(cs, 0).tolist(), tag=tid, auto=True,
                          kit={int(t): v.tolist() for t, v in kt_.items()}, t=time.strftime("%F %T")))
            SAMPLES.write_text(json.dumps(S, indent=1))
            got += 1
            print(f"pose {i + 1}/{n}: sample ({len(cs)} frames)")
        s2.track(arm, model, s2.move_ref(prev, qs, 1.5), 1.5, kp, kd, False, log, "move")
        wp = sp_.waypoints(qs, q_rest, side)
        for a_, b_, T_ in zip(wp[:-1], wp[1:], sp_.durations(wp)):
            s2.track(arm, model, s2.move_ref(a_, b_, T_), T_, kp, kd, False, log, "back")
        s2.track(arm, model, hold(q_rest), 1.0, kp * 0.3, kd, False, log, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damping 1.5 s (support the arm), then motors off")
        for _ in range(300):
            arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
            time.sleep(0.005)
    finally:
        arm.oa.disable_all()
        arm.oa.recv_all(2000)
        cam.close()
        f.close()
    print(f"{side}: {got} new samples ({sum(s['side'] == side for s in S)} in total for this arm); "
          "aim for >= 8 per arm, then solve")


def solve(cam_name):
    K, dist = kc.intrinsics(cam_name)
    S = json.loads((kc.cam_dir(cam_name) / "handeye_samples.json").read_text())
    fk = kc.FK()
    sides = sorted({s["side"] for s in S})
    W = [fk.link7(s["side"], np.array(s["q"])) for s in S]
    C = [np.array(s["corners"]) for s in S]
    obj = {}
    for s in S:
        h = kc.tag_size(s["tag"]) / 2
        obj[s["tag"]] = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])

    def unpack(x):
        X = kc.to_T(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])            # T_world_cam
        Y = {sd: kc.to_T(Rotation.from_rotvec(x[6 + 6 * i:9 + 6 * i]).as_matrix(), x[9 + 6 * i:12 + 6 * i])
             for i, sd in enumerate(sides)}                                     # T_link7_tag
        return X, Y

    def res(x):
        X, Y = unpack(x)
        Xi = kc.inv(X)
        r = []
        for s, Wi, c in zip(S, W, C):
            T = Xi @ Wi @ Y[s["side"]]
            p, _ = cv2.projectPoints(obj[s["tag"]], cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, dist)
            r.append((p.reshape(-1, 2) - c).ravel())
        return np.concatenate(r)

    # initial guesses: tag rotation on link7 from the 24 axis-aligned rotations, 5 cm offset; X from the first sample
    rots = Rotation.create_group("O")
    best = None
    for R in rots:
        x0 = []
        Y0 = kc.to_T(R.as_matrix(), np.zeros(3))
        s0 = S[0]
        ok, rv, tv = cv2.solvePnP(obj[s0["tag"]], C[0], K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        X0 = W[0] @ Y0 @ kc.inv(kc.to_T(cv2.Rodrigues(rv)[0], tv.ravel()))
        x0 = np.r_[Rotation.from_matrix(X0[:3, :3]).as_rotvec(), X0[:3, 3]]
        for _ in sides:
            x0 = np.r_[x0, R.as_rotvec(), 0, 0, 0]
        r = least_squares(res, x0, loss="soft_l1", f_scale=3.0)
        if best is None or r.cost < best.cost:
            best = r
    X, Y = unpack(best.x)
    e = np.abs(best.fun.reshape(len(S), -1)).reshape(len(S), 4, 2)
    per = np.sqrt((e ** 2).sum(-1)).mean(1)
    for s, p in zip(S, per):
        print(f"  {s['side']:5} {s['t']}  {p:5.2f} px{'   <-- check' if p > 3 else ''}")
    print(f"mean {per.mean():.2f} px, max {per.max():.2f} px over {len(S)} samples")
    print("camera position in the robot frame (m):", np.round(X[:3, 3], 3),
          " looking along", np.round(X[:3, 2], 2))
    for sd in sides:
        print(f"{sd} tag in link7 (m):", np.round(Y[sd][:3, 3], 3))
    kc.save("handeye.json", cam=cam_name, obj=dict(method="gripper tags", T_world_cam=X.tolist(), T_link7_tag={k: v.tolist() for k, v in Y.items()},
                                 mean_px=float(per.mean()), max_px=float(per.max()), n=len(S),
                                 t=time.strftime("%F %T")))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("what", choices=["right", "left", "solve", "seed", "auto"])
    ap.add_argument("side", nargs="?", choices=["right", "left"])
    ap.add_argument("--cam", default="rs")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--wait", type=float, default=0.0, help="seed: wait up to this many s for a still, visible pose")
    a = ap.parse_args()
    if a.what in ("seed", "auto") and not a.side:
        ap.error(f"{a.what} <right|left>")
    if a.what == "solve":
        solve(a.cam)
    elif a.what == "seed":
        seed(a.side, a.cam, a.wait)
    elif a.what == "auto":
        auto(a.side, a.cam, a.n)
    else:
        collect(a.what, a.cam)
