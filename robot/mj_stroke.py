"""Multi-joint strokes for robot/real_song.py (user 2026-12-11: "not only the wrist: several joints together - that
is the point of the research"). After robot/stroke_lab_mj.py: per piece, the calibrated stick tip moves on a straight
line through the contact point along the direction a small J7 lift moves it (the wrist stroke's tangent there);
the joint path q(h) along that line is solved once by weighted resolved rate (stroke_lab_mj.W_JOINT: elbow J4 most,
wrist J6 / J7 and shoulder some, J5 almost none), null space pulled to the taught contact pose.

A bimanual_play.Plan's J7 lift w(t) (rad) becomes the tip height h = w * r (r = tip metres per J7 radian at the
contact pose), so the timing, lift heights and tip speeds stay those of the wrist plan; every joint follows q(h).
Contact poses are the user-aligned real ones; only the directions come from the twin (UNVERIFIED away from contact).
"""
import numpy as np

import stroke_lab as sl
import stroke_lab_mj as slm

slm.H_MIN = -0.06                      # room for the overshoot past the face (0.15 rad x ~0.3 m)
# shares (larger = moves more): stroke_lab_mj had [0.3, 0.6, 0.2, 2.5, 0.05, 0.5, 0.8] -> the wrist hardly moved and
# the shoulder / elbow swung the elbow towards the skirt; here elbow + wrist about equal, shoulder a little
slm.W_JOINT = np.array([0.1, 0.5, 0.05, 3.0, 0.02, 0.6, 3.0])   # 15 cm lift ~ wrist 12, elbow 8, shoulder 2 deg
W_PIECE = {("right", "snare"): np.array([0.3, 0.5, 0.3, 4.0, 0.02, 0.6, 2.0])}   # 15 cm: J4 9, J7 11, J1 3, J6 5 deg
KEEP_SKIRT = {("right", "snare")}   # right snare: plain elbow bending brings link5 to the skirt (66 mm at contact,
# 39 mm at a 30 cm lift) -> the synergy also keeps the skirt distance constant (shoulder J1 / J3 swing the elbow along
# the skirt instead of into it), so the elbow can still take its share
_G = None
_CACHE = {}


def guard():
    global _G
    if _G is None:
        _, _G = sl.twin()
    return _G


def piece_path(s, qc, up, piece=None):
    """-> (H, Q, r, err): q(h) for this contact pose, tip m per J7 rad, max tip error of the solve."""
    key = (s, tuple(np.round(qc, 5)), up, piece, tuple(slm.W_JOINT))
    if key in _CACHE:
        return _CACHE[key]
    g = guard()
    t0 = sl.tip7(g, s, qc)
    q = qc.copy()
    q[6] += up * 1e-3
    d = (sl.tip7(g, s, q) - t0) / 1e-3
    r = float(np.linalg.norm(d))
    H, Q, err = synergy(g, s, qc, d / r, W_PIECE.get((s, piece), slm.W_JOINT), (s, piece) in KEEP_SKIRT)
    Q = Q + (qc - Q[np.argmin(np.abs(H))])          # exactly the real contact pose at h = 0
    _CACHE[key] = (H, Q, r, err)
    return _CACHE[key]


_SG = None


def _skirt_guard():
    global _SG
    if _SG is None:
        import twin_guard as tg
        _SG = tg.Guard()
    return _SG


def synergy(g, s, qc, n, w, keep_skirt=False):
    """q(h) = qc + h * v: ONE fixed joint synergy v = weighted least-norm joint motion that moves the tip 1 m along n
    at the contact pose (wrist J7 most, elbow J4 ~1/3 of it, shoulder a little). The joints keep this ratio through
    the whole stroke (a straight tip line instead hands the motion over to the shoulder once the wrist has turned).
    err: how far the tip strays from the line at h = 0.15 m (the path is an arc, not a line)."""
    p0 = sl.tip7(g, s, qc)
    J = np.zeros((3, 7))
    for i in range(7):
        x = qc.copy()
        x[i] += 1e-4
        J[:, i] = (sl.tip7(g, s, x) - p0) / 1e-4
    Wm = np.diag(w)
    A, b = J, n
    if keep_skirt:
        import twin_guard as tg
        tgg = _skirt_guard()
        c0 = tgg.skirt_clear({s: qc})[s][0]
        c = np.zeros(7)
        for i in range(7):
            x = qc.copy()
            x[i] += 1e-3
            c[i] = (tgg.skirt_clear({s: x})[s][0] - c0) / 1e-3
        A, b = np.vstack([J, c]), np.r_[n, 0.02]     # the skirt distance grows a little as the stick rises
    v = Wm @ A.T @ np.linalg.inv(A @ Wm @ A.T + 1e-6 * np.eye(len(b))) @ b
    H = np.arange(slm.H_MIN, slm.H_MAX + 1e-9, slm.H_STEP)
    Q = qc[None] + H[:, None] * v[None]
    err = float(np.linalg.norm(sl.tip7(g, s, qc + 0.15 * v) - (p0 + 0.15 * n)))
    return H, Q, err


def walk(g, s, qc, n):
    """q(h) along tip = p0 + n h, weighted least-norm steps (slm.W_JOINT), NO null-space pull: stroke_lab_mj's pull
    towards the contact pose slowly handed the wrist's share back to the shoulder / elbow (J7 6 deg for 15 cm)."""
    p0 = sl.tip7(g, s, qc)
    Wm = np.diag(slm.W_JOINT)

    def jac(q):
        p = sl.tip7(g, s, q)
        J = np.zeros((3, 7))
        for i in range(7):
            x = q.copy()
            x[i] += 1e-4
            J[:, i] = (sl.tip7(g, s, x) - p) / 1e-4
        return p, J

    def go(hgrid):
        q, out = qc.copy(), [qc.copy()]
        for h in hgrid[1:]:
            for _ in range(2):
                p, J = jac(q)
                Jw = Wm @ J.T @ np.linalg.inv(J @ Wm @ J.T + 1e-6 * np.eye(3))
                q = q + Jw @ ((p0 + n * h) - p)
            out.append(q.copy())
        return np.array(out)
    hs = np.arange(0.0, slm.H_MAX + 1e-9, slm.H_STEP)
    hd = np.arange(0.0, slm.H_MIN - 1e-9, -slm.H_STEP)
    up, dn = go(hs), go(hd)
    H = np.r_[hd[::-1], hs[1:]]
    Q = np.r_[dn[::-1], up[1:]]
    err = max(np.linalg.norm(sl.tip7(g, s, Q[i]) - (p0 + n * H[i])) for i in range(0, len(H), 10))
    return H, Q, err


def q_of(H, Q, h):
    h = np.clip(h, H[0], H[-1])
    return np.stack([np.interp(h, H, Q[:, j]) for j in range(7)], 1)


LEAD = 0.05            # s: shoulder + elbow (J1-J4) run this far AHEAD of the wrist - the whip: the forearm starts
# down first and the wrist snaps after it; after the hit the forearm is already rising


def apply(P, s):
    """replace P.q (J7-only wrist plan) by the multi-joint one from P.w and the piece blend (iA, iB, s)."""
    paths = {p: piece_path(s, np.asarray(P.P[p], float), P.sign, p) for p in P.pieces}
    q = np.zeros_like(P.q)
    for j, p in enumerate(P.pieces):
        H, Q, r, _ = paths[p]
        nl = int(LEAD * 200)
        w_lead = np.r_[P.w[nl:], np.full(nl, P.w[-1])]
        for idx, wt in ((P.iA == j, 1 - P.s), (P.iB == j, P.s)):
            if idx.any():
                qa = q_of(H, Q, P.w[idx] * r)              # the wrist (J5-J7) on time
                qb = q_of(H, Q, w_lead[idx] * r)           # the arm (J1-J4) LEAD s ahead
                qa[:, :4] = qb[:, :4]
                q[idx] += wt[idx, None] * qa
    P.q = q
    P.dq = np.gradient(q, 1 / 200.0, axis=0)          # bimanual_play.HZ
    return {p: (paths[p][2], paths[p][3]) for p in paths}


def share(P):
    """joint travel share over the plan (deg of motion per joint): how much each joint takes part."""
    return np.degrees(np.abs(np.diff(P.q, axis=0)).sum(0))
