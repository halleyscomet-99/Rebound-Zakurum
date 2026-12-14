"""Camera -> robot registration WITHOUT moving the robot: the RealSense depth cloud of the robot's own body (torso,
display skirt, head, shoulder covers + screen: rigid, from the CAD, sim/robot_cad.py) is aligned to the twin at the
current joint angles (trimmed ICP). Run it whenever the camera may have moved (e.g. before every session).

  python robot/cam_register.py [--cam rs] [--dry]
Initial guess: the kit tags seen now vs. the last kit_measured.json (>= 3 tags; the kit may have moved a few cm, ICP
fixes that), else the current handeye.json. Arms: motors OFF, joints read over CAN (they define where the shoulder
covers are; the upper arms / forearms are left out of the fit).
Out: data/robot/kitcam/<cam>/handeye.json (method "icp body"; the previous one is copied to old/), and an overlay.
Accuracy check: the ICP inlier RMS (~5 mm is good) and the kit tags' reprojection vs. the model in the overlay.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

os.environ.setdefault("KIT_GRIP", "v112")
os.environ.setdefault("KIT_STICK", "cad")
os.environ.setdefault("KIT_DRUM_MESH", "cad")
os.environ.setdefault("KIT_ROBOT_MESH", "cad")
import kitcam as kc  # noqa: E402

sys.path.insert(0, str(kc.ROOT / "sim"))
import mujoco  # noqa: E402
import kit_bimanual as kb  # noqa: E402

BODY = ["openarm_body_link0", "openarm_right_link1", "openarm_left_link1"]
VOX = 0.006
PEDESTAL = ("pedestal", "hfsb6", "hblfsdw6", "hfbl30a6")     # aluminium stand + base plate (near the floor)


def voxel(P, v=VOX):
    k = np.floor(P / v).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return P[i]


def model_points(q):
    """Surface points (world) of the rigid body parts of the twin at the real joint angles q {side: q}."""
    kit = kb.Kit(kb.chosen())
    m, d = kit.m, mujoco.MjData(kit.m)
    cal = kc.ROOT / "data/robot/model_calib.json"
    off = json.loads(cal.read_text()).get("j7_model_minus_real_deg", {}) if cal.exists() else {}
    for s, v in q.items():
        v = np.asarray(v, float).copy()
        v[6] += np.radians(off.get(s, 0.0))
        d.qpos[kit.qi[s]] = v
    mujoco.mj_kinematics(m, d)
    ids = {m.body(b).id for b in BODY}
    P = []
    for g in range(m.ngeom):
        if (m.geom_bodyid[g] in ids and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and
                m.geom(g).name.startswith("cad_") and m.geom_contype[g] == 0 and         # visual mesh, not a hull piece
                not any(k in m.geom(g).name for k in PEDESTAL)):
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            F = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            T = V[F]                                       # sample faces by area
            area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
            n = np.maximum(1, (area / (VOX * VOX / 2)).astype(int))
            idx = np.repeat(np.arange(len(F)), n)
            r = np.random.default_rng(0).random((len(idx), 2))
            r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
            pts = T[idx, 0] + r[:, :1] * (T[idx, 1] - T[idx, 0]) + r[:, 1:] * (T[idx, 2] - T[idx, 0])
            R = d.geom_xmat[g].reshape(3, 3)
            P.append(pts @ R.T + d.geom_xpos[g])
    return voxel(np.concatenate(P))


def gravity_up(cam_name):
    """Unit 'up' (against gravity) in the colour camera frame from the D435i accelerometer."""
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.accel)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    prof = pipe.start(cfg)
    A = []
    while len(A) < 300:
        for fr in pipe.wait_for_frames():
            if fr.is_motion_frame():
                v = fr.as_motion_frame().get_motion_data()
                A.append([v.x, v.y, v.z])
    ex = prof.get_stream(rs.stream.accel).get_extrinsics_to(prof.get_stream(rs.stream.color))
    pipe.stop()
    a = np.array(np.array(ex.rotation).reshape(3, 3).T @ np.mean(A, 0))
    return a / np.linalg.norm(a), float(np.std(np.linalg.norm(A, axis=1)))


def grab(cam_name, n=15):
    import pyrealsense2 as rs
    c = kc.CFG["cameras"][cam_name]
    pipe, cfg = rs.pipeline(), rs.config()
    if c.get("serial"):
        cfg.enable_device(str(c["serial"]))
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    for _ in range(20):
        pipe.wait_for_frames()
    D, img = [], None
    for _ in range(n):
        f = align.process(pipe.wait_for_frames())
        D.append(np.asanyarray(f.get_depth_frame().get_data()).astype(float) * scale)
        img = np.asanyarray(f.get_color_frame().get_data()).copy()
    it = f.get_color_frame().profile.as_video_stream_profile().get_intrinsics()
    pipe.stop()
    D = np.array(D)
    D[D == 0] = np.nan
    depth = np.nanmedian(D, 0)
    K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]])
    return depth, img, K, np.array(it.coeffs)


def cloud(depth, K, zmax=2.2):
    v, u = np.indices(depth.shape)
    z = depth
    ok = np.isfinite(z) & (z > 0.25) & (z < zmax)
    x = (u[ok] - K[0, 2]) / K[0, 0] * z[ok]
    y = (v[ok] - K[1, 2]) / K[1, 1] * z[ok]
    return voxel(np.c_[x, y, z[ok]])


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ S @ U.T
    return R, cb - R @ ca


def yaw_only(R, up_cam):
    """The rotation closest to R that maps the measured 'up' (camera frame) to world +z."""
    z = np.array([0, 0, 1.0])
    v = R @ up_cam                                   # where R sends 'up'; tilt it back onto +z
    ax = np.cross(v, z)
    sn, c = np.linalg.norm(ax), v @ z
    if sn < 1e-9:
        return R
    ax /= sn
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return (np.eye(3) + sn * K + (1 - c) * K @ K) @ R


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def icp(Pc, M, T0, dists=(0.30, 0.18, 0.10, 0.06, 0.035, 0.02, 0.012, 0.008), it=15, up=None):
    """Camera points Pc, model points M (world): T_world_cam minimising the trimmed point-to-point distance.
    up: the camera's measured 'up' -> only yaw + translation are fitted (roll / pitch from the IMU)."""
    tree = cKDTree(M)
    T = T0.copy()
    if up is not None:
        T[:3, :3] = yaw_only(T[:3, :3], up)
    for dmax in dists:
        for _ in range(it):
            W = Pc @ T[:3, :3].T + T[:3, 3]
            dd, j = tree.query(W, distance_upper_bound=dmax)
            ok = np.isfinite(dd)
            if ok.sum() < 200:
                raise RuntimeError(f"ICP: only {ok.sum()} points within {dmax * 100:.0f} cm of the robot model")
            R, t = kabsch(W[ok], M[j[ok]])
            T = kc.to_T(R, t) @ T
            if up is not None:
                c = (Pc[ok] @ T[:3, :3].T + T[:3, 3]).mean(0)          # re-level about the inlier centroid
                R2 = yaw_only(T[:3, :3], up)
                T[:3, 3] = c - R2 @ Pc[ok].mean(0) if False else T[:3, 3] + (T[:3, :3] - R2) @ Pc[ok].mean(0)
                T[:3, :3] = R2
    W = Pc @ T[:3, :3].T + T[:3, 3]
    dd, _ = tree.query(W, distance_upper_bound=0.01)
    ok = np.isfinite(dd)
    return T, dict(inliers=int(ok.sum()), rms_mm=float(np.sqrt(np.mean(dd[ok] ** 2)) * 1000),
                   model_pts=len(M), cam_pts=len(Pc))


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--cam", default="rs")
    ap.add_argument("--dry", action="store_true", help="do not write handeye.json")
    ap.add_argument("--horn-px", default=None, help="u,v of the horn tip in the colour image (when not detected)")
    ap.add_argument("--anchor", default=None, help="u,v,x,y,z: a colour pixel on the robot and its rough robot-frame "
                    "point (m); with --facing, the initial guess (--init anchor)")
    ap.add_argument("--facing", choices=["forward", "backward"], default="backward",
                    help="--init anchor: the camera looks along the robot's forward (+x, from behind) or backward "
                         "(-x, from in front of the robot)")
    ap.add_argument("--init", choices=["tags", "handeye", "horn", "anchor"], default="tags",
                    help="initial guess: kit tags vs kit_measured.json (default; wrong when the kit was moved) or the "
                         "current handeye.json (the camera roughly where it was) or the head horn (its tip pixel + "
                         "depth <-> the CAD tip; roll / pitch from the IMU; facing the robot's forward)")
    a = ap.parse_args()
    q = {s: kc.read_arm(s) for s in kb.SIDES}
    M = model_points(q)
    depth, img, K, dist = grab(a.cam)
    Pc = cloud(depth, K)
    # initial guess from the kit tags vs. their last measured positions
    T0, how = None, ""
    meas = kc.OUT / "kit_measured.json"
    if meas.exists() and a.init == "tags":
        tp = kc.tag_poses(img, K, dist)
        W = json.loads(meas.read_text())["pieces"]
        pairs = [(tp[i][0][:3, 3], np.array(W[c["piece"]]["centre"])) for i, c in kc.CFG["tags"]["pieces"].items()
                 if i in tp and c["piece"] in W]
        if len(pairs) >= 3:
            R, t = kabsch(np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
            T0, how = kc.to_T(R, t), f"{len(pairs)} kit tags vs the last kit_measured.json"
    up, sd = gravity_up(a.cam)
    if T0 is None and a.init == "horn":
        import kit_place_guide as kg
        o = (np.array([float(x) for x in a.horn_px.split(",")]), None) if a.horn_px else kg.find_horn(img)
        if o is None:
            raise SystemExit("horn not found in the image")
        u, v = o[0]
        win = depth[int(v) + 2:int(v) + 12, int(u) - 2:int(u) + 3]   # just below the tip (the tip itself is thin)
        z = float(np.nanmedian(win))
        pc = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
        tipw = kg.horn_points()[0] - np.array([0, 0, 0.005])
        zc = up / np.linalg.norm(up)                           # world z in camera coords
        fwd = np.array([0, 0, 1.0]) - zc * zc[2]               # camera optical axis, levelled = robot forward (+x)
        xc = fwd / np.linalg.norm(fwd)
        yc = np.cross(zc, xc)
        R = np.vstack([xc, yc, zc])                            # rows: world axes in camera coords -> R_world_cam
        T0 = kc.to_T(R, tipw - R @ pc)
        how = f"the head horn (tip px {np.round(o[0])}, depth {z:.3f} m) + IMU, facing forward"
    if T0 is None and a.init == "anchor":
        u, v, x, y, zw = (float(t) for t in a.anchor.split(","))
        zd = float(np.nanmedian(depth[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4]))
        pc = np.array([(u - K[0, 2]) / K[0, 0] * zd, (v - K[1, 2]) / K[1, 1] * zd, zd])
        zc = up / np.linalg.norm(up)
        fwd = np.array([0, 0, 1.0]) - zc * zc[2]
        xc = fwd / np.linalg.norm(fwd) * (1 if a.facing == "forward" else -1)   # world +x in camera coords
        yc = np.cross(zc, xc)
        R = np.vstack([xc, yc, zc])
        T0 = kc.to_T(R, np.array([x, y, zw]) - R @ pc)
        how = f"anchor pixel ({u:.0f},{v:.0f}) depth {zd:.3f} m <-> ({x},{y},{zw}), camera facing {a.facing}"
    if T0 is None:
        T0, how = kc.T_world_cam(a.cam), "the current handeye.json"
    h = Pc @ up                                              # drop the floor: the lowest dense horizontal layer
    hist, edges = np.histogram(h, bins=np.arange(h.min(), h.max() + 0.02, 0.02))
    low = np.argmax(hist[:max(1, len(hist) // 3)])
    floor = edges[low]
    Pc = Pc[h > floor + 0.05]
    print(f"floor removed: {np.sum(h <= floor + 0.05)} points (layer {floor:.2f} m along up)")
    print(f"initial guess from {how}; IMU up in the camera {np.round(up, 3)} (accel noise {sd:.2f} m/s2)")
    best = None
    for dyaw in np.radians(np.arange(-60, 61, 15)):           # yaw multi-start about the initial guess
        Ts = T0.copy()
        Ts[:3, :3] = rz(dyaw) @ yaw_only(T0[:3, :3], up)
        c = np.array([0.0, 0.0, 0.5])                           # turn about the robot's chest, not the world origin
        Ts[:3, 3] = rz(dyaw) @ (T0[:3, 3] - c) + c
        try:
            T_, inf_ = icp(Pc, M, Ts, up=up)
        except RuntimeError:
            continue
        print(f"  start yaw {np.degrees(dyaw):+4.0f}: {inf_['inliers']} inliers, RMS {inf_['rms_mm']:.1f} mm")
        if best is None or inf_["inliers"] > best[1]["inliers"]:
            best = (T_, inf_)
    T, info = best
    dT = np.linalg.inv(T0) @ T
    ang = np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
    print(f"ICP: {info['inliers']} camera points on the robot body within 1 cm, RMS {info['rms_mm']:.1f} mm "
          f"(model {info['model_pts']} pts, camera {info['cam_pts']} pts); moved {np.linalg.norm(dT[:3, 3]) * 100:.1f} "
          f"cm / {ang:.1f} deg from the initial guess")
    if a.dry:
        return
    out = kc.cam_dir(a.cam) / "handeye.json"
    if out.exists():
        (kc.OUT / "old").mkdir(exist_ok=True)
        shutil.copy(out, kc.OUT / "old" / f"handeye_{a.cam}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps(dict(method="icp body (cam_register.py)", T_world_cam=T.tolist(),
                                   T_link7_tag=old.get("T_link7_tag", {}), icp=info, init=how,
                                   t=time.strftime("%F %T")), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
