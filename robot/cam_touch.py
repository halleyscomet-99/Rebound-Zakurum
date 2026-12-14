"""Register a camera to the robot frame by touching tag centres with the stick tip (motors OFF). Use it for a camera
that cannot see the grippers (e.g. the head camera); it needs robot/stick_calib.py first.

  python robot/cam_touch.py add right 2      # right stick tip resting on the CENTRE of tag 2, arm held still
  python robot/cam_touch.py add left 5       # the same tag may be touched by both arms; >= 4 different tags in total,
  ...                                        # spread out (not on one line), more is better
  python robot/cam_touch.py solve --cam rs   # arms out of the way: the camera measures every touched tag, then
  python robot/cam_touch.py solve --cam head # a rigid fit (Kabsch) robot point <-> camera point, per camera
Robot point = the stick tip (sphere centre, stick_<side>.json) = tag centre + stick radius along the face normal.
The touches are shared by all cameras (data/robot/kitcam/touch_samples.json); each camera only needs to see >= 3 of
the touched tags. Residual < ~5 mm per point is good; one large residual = a touch off the centre or a wrong tag id.
  python robot/cam_touch.py from-ref --cam head --ref rs
                                             # no touching: register a camera from tags another registered camera
                                             # sees too (each tag is a full 6-DoF pose; 1 shared tag is enough,
                                             # 2+ give a check). For the head camera, which sees only tom1 / tom2.
Out: data/robot/kitcam/<cam>/handeye.json (method "touch" or "from <ref>")
"""
import argparse
import json
import time

import numpy as np

import kitcam as kc

SAMPLES = kc.OUT / "touch_samples.json"


def kabsch(A, B):
    """R, t minimising |R a + t - b| (a: camera points, b: robot points)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def add(side, tid):
    import sys
    sys.path.insert(0, str(kc.ROOT / "sim"))
    import kit_bimanual as kb
    tip = kc.stick_tip(side)
    q1 = kc.read_arm(side)
    time.sleep(0.3)
    q2 = kc.read_arm(side)
    if np.degrees(np.abs(q2 - q1).max()) > 0.5:
        raise SystemExit("the arm moved while reading: hold it still and add again")
    T = kc.FK().link7(side, (q1 + q2) / 2)
    p = T[:3, :3] @ tip + T[:3, 3]
    S = json.loads(SAMPLES.read_text()) if SAMPLES.exists() else []
    S.append(dict(side=side, tag=int(tid), q=((q1 + q2) / 2).tolist(), tip_world=p.tolist(), stick_r=kb.V112["R"],
                  t=time.strftime("%F %T")))
    kc.OUT.mkdir(parents=True, exist_ok=True)
    SAMPLES.write_text(json.dumps(S, indent=1))
    print(f"touch {len(S)}: {side} tip on tag {tid} at {np.round(p, 3)} (robot frame); tags so far:",
          sorted({s['tag'] for s in S}))


def solve(cam_name, frames=30):
    S = json.loads(SAMPLES.read_text())
    K, dist = kc.intrinsics(cam_name)
    cam, det = kc.Camera(cam_name), kc.detector()
    obs = {}
    for _ in range(frames):
        for tid, (T, err, _) in kc.tag_poses(cam.frame(), K, dist, det).items():
            if err < 2.0:
                obs.setdefault(tid, []).append(T)
        time.sleep(0.03)
    cam.close()
    A, B, used = [], [], []
    for s in S:
        Ts = obs.get(s["tag"])
        if not Ts or len(Ts) < frames // 3:
            continue
        c = np.median([T[:3, 3] for T in Ts], 0)
        n = np.mean([T[:3, 2] for T in Ts], 0)
        n /= np.linalg.norm(n)
        if n @ c > 0:                       # face normal must point toward the camera
            n = -n
        A.append(c + n * s["stick_r"])
        B.append(s["tip_world"])
        used.append(s)
    seen = sorted({s["tag"] for s in used})
    if len(seen) < 3:
        raise SystemExit(f"camera {cam_name} sees only touched tags {seen}: need >= 3 different ones")
    A, B = np.array(A), np.array(B)
    R, t = kabsch(A, B)
    r = np.linalg.norm(A @ R.T + t - B, axis=1) * 1000
    for s, e in zip(used, r):
        print(f"  {s['side']:5} tag {s['tag']:3d}  {e:5.1f} mm{'   <-- check' if e > 8 else ''}")
    print(f"{cam_name}: rms {np.sqrt((r ** 2).mean()):.1f} mm over {len(r)} touches on {len(seen)} tags; "
          f"camera at {np.round(t, 3)} looking along {np.round(R[:, 2], 2)}")
    kc.save("handeye.json", cam=cam_name, obj=dict(method="touch", T_world_cam=kc.to_T(R, t).tolist(),
                                                     rms_mm=float(np.sqrt((r ** 2).mean())), n=len(r), tags=seen,
                                                     t=time.strftime("%F %T")))


def measure(cam_name, frames=30):
    """{tid: [T_cam_tag]} over `frames` frames (only tags seen in >= 1/3 of them)."""
    K, dist = kc.intrinsics(cam_name)
    cam, det = kc.Camera(cam_name), kc.detector()
    obs = {}
    for _ in range(frames):
        for tid, (T, err, _) in kc.tag_poses(cam.frame(), K, dist, det).items():
            if err < 2.0:
                obs.setdefault(tid, []).append(T)
        time.sleep(0.03)
    cam.close()
    return {t: L for t, L in obs.items() if len(L) >= frames // 3}


def mean_T(Ts):
    from scipy.spatial.transform import Rotation
    return kc.to_T(Rotation.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix(),
                   np.median([T[:3, 3] for T in Ts], 0))


def from_ref(cam_name, ref):
    Xr = kc.T_world_cam(ref)
    if Xr is None:
        raise SystemExit(f"reference camera {ref} is not registered")
    A, B = measure(cam_name), measure(ref)
    shared = sorted(set(A) & set(B) - set((kc.CFG["tags"].get("gripper") or {}).values()))
    if not shared:
        raise SystemExit(f"no tag seen by both {cam_name} ({sorted(A)}) and {ref} ({sorted(B)})")
    Xs = {t: Xr @ mean_T(B[t]) @ kc.inv(mean_T(A[t])) for t in shared}       # T_world_cam per shared tag
    X = mean_T(list(Xs.values()))
    from scipy.spatial.transform import Rotation
    for t, Xt in Xs.items():
        print(f"  tag {t:3d}: {np.linalg.norm(Xt[:3, 3] - X[:3, 3]) * 1000:5.1f} mm, "
              f"{np.degrees(Rotation.from_matrix(Xt[:3, :3].T @ X[:3, :3]).magnitude()):4.2f} deg from the mean")
    # what matters: the shared tag centres as seen through the new registration vs the reference
    err = [np.linalg.norm((X @ mean_T(A[t]))[:3, 3] - (Xr @ mean_T(B[t]))[:3, 3]) * 1000 for t in shared]
    print(f"{cam_name} from {ref}: {len(shared)} shared tags {shared}, tag centre disagreement "
          f"{np.mean(err):.1f} mm; camera at {np.round(X[:3, 3], 3)} looking along {np.round(X[:3, 2], 2)}")
    if len(shared) == 1:
        print("  only 1 shared tag: no cross-check; a small tag angle error grows with distance")
    kc.save("handeye.json", cam=cam_name, obj=dict(method=f"from {ref}", T_world_cam=X.tolist(), tags=shared,
                                                     tag_err_mm=float(np.mean(err)), t=time.strftime("%F %T")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=["add", "solve", "clear", "from-ref"])
    ap.add_argument("side", nargs="?")
    ap.add_argument("tag", nargs="?", type=int)
    ap.add_argument("--cam", default="rs")
    ap.add_argument("--ref", default="rs")
    a = ap.parse_args()
    if a.cmd == "add":
        if a.side not in ("right", "left") or a.tag is None:
            raise SystemExit("add <right|left> <tag id>")
        add(a.side, a.tag)
    elif a.cmd == "from-ref":
        from_ref(a.cam, a.ref)
    elif a.cmd == "clear":
        SAMPLES.unlink(missing_ok=True)
        print("cleared")
    else:
        solve(a.cam)
