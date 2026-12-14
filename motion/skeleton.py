"""Upper-body skeleton of the MMIP drummer: rotation representation and forward kinematics.

Joint motion is stored as LOCAL bone rotations (each bone relative to its parent; the root Hips relative to the
world) in the continuous 6D form (first two columns of the rotation matrix, Zhou et al. 2019), plus the Hips
position. FK with the fixed bone offsets gives every joint position; on MMIP the skeleton is rigid, so FK from
the exported rotations reproduces the exported positions exactly (checked in mmip_dataset.py).
"""
import numpy as np

BODY = ["Hips", "Spine1", "Spine2", "Spine3", "Spine4", "Neck", "Head",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
PARENT = np.array([-1, 0, 1, 2, 3, 4, 5, 4, 7, 8, 9, 4, 11, 12, 13])
HAND = {"right": BODY.index("RightHand"), "left": BODY.index("LeftHand")}


def mat_to_6d(R):
    """[..., 3, 3] -> [..., 6]"""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def sixd_to_mat(x):
    """[..., 6] -> [..., 3, 3] by Gram-Schmidt (works on network outputs that are not exactly orthonormal)."""
    a, b = x[..., :3], x[..., 3:]
    c0 = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (c0 * b).sum(-1, keepdims=True) * c0
    c1 = b / np.linalg.norm(b, axis=-1, keepdims=True)
    c2 = np.cross(c0, c1)
    return np.stack([c0, c1, c2], axis=-1)


def world_to_local(Rw):
    """World bone rotations [T, B, 3, 3] -> local (parent-relative) rotations."""
    Rl = Rw.copy()
    for j in range(1, len(PARENT)):
        Rl[:, j] = np.swapaxes(Rw[:, PARENT[j]], -1, -2) @ Rw[:, j]
    return Rl


def fk(root_pos, Rl, offsets, hand_len=None):
    """root_pos [T, 3], local rotations [T, B, 3, 3], offsets [B, 3] (child head in the parent bone frame).
    Returns joint positions [T, B, 3], world rotations [T, B, 3, 3] and, if hand_len is given, the two hand
    tips [T, 2, 3] (R, L) at hand_len along each hand bone's y axis."""
    T, B = Rl.shape[:2]
    Rw = np.empty_like(Rl)
    X = np.empty((T, B, 3))
    Rw[:, 0], X[:, 0] = Rl[:, 0], root_pos
    for j in range(1, B):
        p = PARENT[j]
        Rw[:, j] = Rw[:, p] @ Rl[:, j]
        X[:, j] = X[:, p] + Rw[:, p] @ offsets[j]
    if hand_len is None:
        return X, Rw
    tips = np.stack([X[:, HAND[s]] + Rw[:, HAND[s], :, 1] * hand_len for s in ("right", "left")], axis=1)
    return X, Rw, tips
