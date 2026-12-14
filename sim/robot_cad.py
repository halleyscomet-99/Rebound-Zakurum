"""The real robot's shape (armour, head, skirt, V11.2 grippers) from the CAD model, on the sim arm (KIT_ROBOT_MESH=cad,
default off = E4 model unchanged).

Source: ~/Downloads/Rebound_Current_MuJoCo/Rebound.xml (README: CAD-derived visual / kinematic model, no collision).
Every CAD geom is copied onto the matching body of the OpenArm v1 sim model (BASE -> openarm_body_link0, R1..R7 ->
openarm_right_link1..7, R8 / rocker / follower -> link7, the same for L), with the constant body-to-body transform at
q = 0 (the two models' link frames differ only by fixed rotations, 2026-12-09). The CAD wood stick is skipped (the sim
has its own, kit_bimanual KIT_STICK=cad). The old v1 visual geoms (incl. the v1 hand / fingers) are hidden.
Collision: the ARMOUR collides (torso / skirt / head on BASE, shoulder shields on link1; convex hull per part), so
the planner and kit_bimanual.collisions() see "go around the skirt"; arm links keep the v1 collision geoms.
"""
import os
from pathlib import Path

import mujoco
import numpy as np

# 2026-12-09: display skirt + Waveshare V4 screen on the right shoulder (R1), as the robot is set up now;
# REBOUND_CAD=~/Downloads/Rebound_Current_MuJoCo/Rebound.xml for the old tasset skirt, .../Rebound_Screen_V3.xml for V3
CAD_XML = Path(os.environ.get("REBOUND_CAD",
                              Path.home() / "Downloads/Rebound_Display_Skirt_Spiked_Shoulder_Screen_MuJoCo/Rebound.xml"))
# 2026-12-09 (later): + the three-spike display pauldron on L1 (L97_Spike_1..3); the previous default was
# ~/Downloads/Rebound_Display_Skirt_Screen_MuJoCo/Rebound.xml
SKIP = ("REF_Wood_stick",)
ARMOUR_LINK1 = ("Shield", "Pauldron", "12_Inner", "91_Play", "92_Play")
MAXHULL = 32
PIECE = 0.05          # m: collision pieces of a curved part (a convex hull of a whole curved skirt plate fills its
                      # inside: the hanging arm "hit" the side tasset); each piece gets its own hull


def _split(V, F, size=PIECE, cap=40):
    """Faces of one mesh in spatially compact groups (k-means on face centroids)."""
    c = V[F].mean(1)
    k = int(min(cap, max(1, np.ceil(np.linalg.norm(np.ptp(V, 0)) / size))))
    if k == 1:
        return [F]
    rng = np.random.default_rng(0)
    cen = c[rng.choice(len(c), k, replace=False)]
    for _ in range(12):
        lab = np.argmin(((c[:, None] - cen[None]) ** 2).sum(-1), 1)
        cen = np.array([c[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
    return [F[lab == j] for j in range(k) if (lab == j).sum() >= 4]


def _map(cad_body):
    if cad_body == "BASE":
        return "openarm_body_link0"
    side = {"R": "right", "L": "left"}[cad_body[0]]
    rest = cad_body[1:].lstrip("_")
    if rest.isdigit():
        return f"openarm_{side}_link{min(int(rest), 7)}"
    return f"openarm_{side}_link7"                        # rocker, follower


def _T(xmat, xpos):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(xmat).reshape(3, 3), xpos
    return T


def _q2m(q):
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, np.asarray(q, float))
    return M.reshape(3, 3)


def add(spec, collide=True):
    """Add the CAD robot to a sim spec built from the v1 bimanual MJCF (before compile)."""
    C = mujoco.MjModel.from_xml_path(str(CAD_XML))
    dc = mujoco.MjData(C)
    mujoco.mj_kinematics(C, dc)
    ref = spec.copy() if hasattr(spec, "copy") else None
    mo = (ref or spec).compile()
    do = mujoco.MjData(mo)
    mujoco.mj_kinematics(mo, do)
    # hide the v1 visuals of the mapped bodies (collision geoms stay; group 3 in the OpenArm MJCF)
    mapped = {_map(C.body(b).name) for b in range(1, C.nbody)}
    for g in spec.geoms:
        if g.parent.name in mapped or g.parent.name.startswith(("openarm_left_hand", "openarm_right_hand",
                                                                 "openarm_left_left", "openarm_left_right",
                                                                 "openarm_right_left", "openarm_right_right")):
            if g.contype == 0 and g.conaffinity == 0:
                g.rgba = [0, 0, 0, 0]
            elif collide:                              # the CAD hulls below collide instead (v1 capsules are fat)
                g.contype, g.conaffinity = 0, 0
    rel = {}
    for b in range(1, C.nbody):
        ours = _map(C.body(b).name)
        ob = mo.body(ours).id
        rel[b] = np.linalg.inv(_T(do.xmat[ob], do.xpos[ob])) @ _T(dc.xmat[b], dc.xpos[b])
    n = 0
    for g in range(C.ngeom):
        name = C.geom(g).name
        if C.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or any(s in name for s in SKIP):
            continue
        b = C.geom_bodyid[g]
        cb = C.body(b).name
        mid = C.geom_dataid[g]
        va, nv = C.mesh_vertadr[mid], C.mesh_vertnum[mid]
        fa, nf = C.mesh_faceadr[mid], C.mesh_facenum[mid]
        mname = f"cad_{cb}_{n}"
        V, F = C.mesh_vert[va:va + nv], C.mesh_face[fa:fa + nf]
        spec.add_mesh(name=mname, uservert=V.ravel().tolist(), userface=F.ravel().tolist())
        Tg = rel[b] @ _T(_q2m(C.geom_quat[g]), C.geom_pos[g])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Tg[:3, :3].ravel())
        armour = collide and not cb.endswith(("7", "8", "Rocker", "Follower"))   # torso, skirt, head, screen, arm
        # covers; the wrist / gripper parts next to the stick stay visual (the stick is excluded from link7 anyway)
        body = spec.body(_map(cb))
        body.add_geom(name=f"cad_{name}_{n}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                      pos=Tg[:3, 3].tolist(), quat=q.tolist(), rgba=C.geom_rgba[g].tolist(),
                      contype=0, conaffinity=0, group=1, mass=0, density=0)
        if armour:
            for j, Fj in enumerate(_split(V, F)):
                used, inv = np.unique(Fj, return_inverse=True)
                Vj, Fj = V[used], inv.reshape(-1, 3)
                if len(Vj) < 4:
                    continue
                X = Vj - Vj.mean(0)
                sv, ax = np.linalg.svd(X, full_matrices=False)[1:]
                if sv[-1] / np.sqrt(len(Vj)) < 5e-4:          # flat piece: give it 2 mm of thickness
                    Vj = np.r_[Vj, Vj + 0.002 * ax[-1]]
                    Fj = np.r_[Fj, Fj + len(used)]
                cm = spec.add_mesh(name=f"{mname}_c{j}", uservert=Vj.ravel().tolist(), userface=Fj.ravel().tolist())
                cm.maxhullvert = MAXHULL
                body.add_geom(name=f"cad_{name}_{n}_c{j}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=cm.name,
                              pos=Tg[:3, 3].tolist(), quat=q.tolist(), rgba=[0.9, 0.2, 0.2, 0.3], group=3,
                              contype=1, conaffinity=1, mass=0, density=0)
        n += 1
    if collide:                       # armour vs the arm's own first links (bolted together / always touching)
        for s in ("left", "right"):
            for k in (0, 1, 2):
                spec.add_exclude(bodyname1="openarm_body_link0", bodyname2=f"openarm_{s}_link{k}")
            for i in range(1, 8):                  # one arm's own links: covers overlap their neighbours in the CAD
                for k in range(i + 2, min(i + 4, 8)):
                    spec.add_exclude(bodyname1=f"openarm_{s}_link{i}", bodyname2=f"openarm_{s}_link{k}")
    return n
