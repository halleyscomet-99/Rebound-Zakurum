"""Back-end of the pipeline demo: MIDI -> stick reference -> stiffness schedule -> MuJoCo -> per-note scores.

Stick reference modes
  animator   : MIDIAnimator stick angle as is (windup 60 deg -> hit -> SCRIPTED recoil 30 deg -> rest 20 deg)
  no_recoil  : same windups and hits, but after each hit the reference stays at the contact angle until the
               next windup starts. Whatever the stick does after contact is then physics + impedance, not the
               animation (this is what free vs dead needs).
Stiffness modes (k in [0,1]; Kp = Kp0 (0.08 + 0.92 k), Kd = Kd0 sqrt(0.08 + 0.92 k) on the striking joints)
  fixed      : one k for the whole piece
  midi_rule  : heuristic baseline, per note k = MIDI velocity / 127 (louder -> stiffer), switching halfway
               between notes. Not from a specific paper.
  human      : human-derived k*(t) templates per stroke (mf_free / mf_dead from analysis/report/match_human,
               fitted to our recorded human stick motion, 2026-11-05_S01, OLD gripper mount) placed at every
               note; which notes are dead is set by `dead_rule`. This is the target the EMG model learns to
               predict; on live EMG the model output would replace these templates.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
import drum_sim as ds  # noqa: E402
import mujoco  # noqa: E402

ANIM = ROOT / "animation" / "out"
OUT = ROOT / "ui" / "out"
J_CONTACT = 0.20
MIRROR = {"right": np.ones(7), "left": np.array([-1, -1, -1, 1, -1, -1, -1.0])}
HUMAN = json.load(open(ROOT / "analysis/report/match_human/human_curves.json"))
T_CONTACT_IN_TEMPLATE = 0.46          # contact time inside the 7-knot stroke window (s)
GM = {35: "kick", 36: "kick", 37: "snare (side stick)", 38: "snare", 40: "snare (rim)", 22: "hi-hat", 26: "hi-hat",
      42: "hi-hat", 44: "hi-hat pedal", 46: "hi-hat open", 43: "tom low", 45: "tom mid", 47: "tom mid", 48: "tom high",
      50: "tom high", 49: "crash", 57: "crash", 51: "ride", 59: "ride", 53: "ride bell", 55: "splash", 52: "china"}

DEFAULTS = dict(name="funk5", side="left", dur=10.0, scale=0.5, aim_mm=10.0, ref_mode="no_recoil",
                k_mode="fixed", k_fixed=0.3, dead_rule="accents", accent_vel=90,
                d7=0.1, f7=0.1, a7=0.002, head_k=2.235e5, head_b=74.22,
                mount="rigid", pivot_k=0.3, pivot_b=0.002)


def load_midi(path):
    """All drum notes of a MIDI file (time s, note, velocity) - for the note highway."""
    import mido
    t, rows = 0.0, []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            rows.append((t, msg.note, msg.velocity))
    return pd.DataFrame(rows, columns=["t", "note", "velocity"])


def stick_theta(stick, hits, mode):
    th = stick.theta_deg.values.copy()
    if mode != "no_recoil":
        return th
    t = stick.t.values
    ht = hits.t.values
    for i, h in enumerate(ht):
        i0 = int(np.searchsorted(t, h))
        if i + 1 < len(ht):
            i1 = int(np.searchsorted(t, ht[i + 1]))
            ipk = i0 + int(np.argmax(th[i0:i1]))                      # windup peak before the next hit
            seg = th[i0:ipk + 1]
            imin = i0 + int(np.argmin(seg[: max(1, len(seg) - 1)])) if len(seg) > 2 else i0
            # last local minimum before the peak = where the windup starts
            d = np.diff(th[i0:ipk + 1])
            rising = np.flatnonzero(d <= 0)
            imin = i0 + int(rising[-1]) + 1 if len(rising) else i0
            th[i0:imin] = 0.0
            if ipk > imin:
                w = (t[ipk] - t[imin:ipk + 1]) / max(t[ipk] - t[imin], 1e-9)
                th[imin:ipk + 1] = th[imin:ipk + 1] - th[imin] * w
        else:
            th[i0:] = 0.0
    return th


def k_schedule(p, hits):
    ht, hv = hits.t.values, hits.velocity.values
    edges = np.r_[-np.inf, (ht[1:] + ht[:-1]) / 2, np.inf]
    if p["k_mode"] == "fixed":
        return lambda t: p["k_fixed"], None
    if p["k_mode"] == "midi_rule":
        def f(t):
            i = int(np.clip(np.searchsorted(edges, t) - 1, 0, len(ht) - 1))
            return float(hv[i] / 127)
        return f, None
    # human k* templates
    kn = np.array(HUMAN["knots_s"]) - T_CONTACT_IN_TEMPLATE
    free, dead = np.array(HUMAN["curves"]["mf_free"]), np.array(HUMAN["curves"]["mf_dead"])
    if p["dead_rule"] == "all_free":
        is_dead = np.zeros(len(ht), bool)
    elif p["dead_rule"] == "all_dead":
        is_dead = np.ones(len(ht), bool)
    else:                       # accents followed by a gap: the stroke "stops" the phrase
        gap = np.r_[np.diff(ht), np.inf]
        is_dead = (hv >= p["accent_vel"]) & (gap > 0.35)

    def f(t):
        i = int(np.clip(np.searchsorted(edges, t) - 1, 0, len(ht) - 1))
        c = dead if is_dead[i] else free
        return float(np.interp(t - ht[i], kn, c))
    return f, is_dead


def build_model(p, contact_q):
    spec = ds.build(as_spec=True, head_k=p["head_k"], head_b=p["head_b"], contact_q=contact_q,
                    pad_raise=p["aim_mm"] / 1000)
    if p["mount"] == "pivot":
        ee = spec.body(ds.EE)
        g, s = spec.geom("stick"), spec.site("tip")
        fromto, tip = list(g.fromto), list(s.pos)
        spec.delete(g)
        spec.delete(s)
        sb = ee.add_body(name="stick_body")
        axis = [0, -1, 0] if p["side"] == "left" else [0, 1, 0]
        sb.add_joint(name="pivot", type=mujoco.mjtJoint.mjJNT_HINGE, pos=[0.0, ds.STICK_P0[1], 0.0], axis=axis,
                     stiffness=p["pivot_k"], damping=p["pivot_b"], frictionloss=0.002, range=[-0.6, 0.6],
                     limited=True)
        sb.add_geom(name="stick", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[ds.STICK_R, 0, 0], mass=ds.STICK_M,
                    fromto=fromto, rgba=[0.85, 0.7, 0.45, 1])
        sb.add_site(name="tip", pos=tip)
        for i in (5, 6, 7):
            spec.add_exclude(bodyname1="stick_body", bodyname2=f"openarm_{p['side']}_link{i}")
    m = spec.compile()
    dof = m.joint(ds.ARM[ds.WRIST]).dofadr[0]
    m.dof_damping[dof], m.dof_frictionloss[dof], m.dof_armature[dof] = p["d7"], p["f7"], p["a7"]
    return m


def run(p, progress=None):
    """Simulate with parameters p. Returns a dict with everything the UI shows; also writes ui/out/*.mjb/.npz."""
    p = {**DEFAULTS, **p}
    stick = pd.read_csv(ANIM / f"stick_{p['name']}.csv")
    hits = pd.read_csv(ANIM / f"stick_{p['name']}_hits.csv")
    stick, hits = stick[stick.t <= p["dur"] + 0.6], hits[hits.t <= p["dur"]].reset_index(drop=True)
    ds.use_model("od", p["side"])
    mir = MIRROR[p["side"]]
    th = stick_theta(stick, hits, p["ref_mode"])
    t = stick.t.values
    dt = float(np.median(np.diff(t)))
    w, sg = ds.WRIST, ds.WRIST_DOWN
    q = np.tile(ds.POSE, (len(t), 1))
    q[:, w] = ds.POSE[w] + sg * (J_CONTACT - np.radians(th) * p["scale"])
    q = q * mir
    dq = np.gradient(q, dt, axis=0)
    ddq = np.gradient(dq, dt, axis=0)
    kk = max(1, int(round(0.010 / dt)))
    ddq = np.apply_along_axis(lambda c: np.convolve(c, np.ones(kk) / kk, mode="same"), 0, ddq)

    def ref(tt):
        i = min(int(tt / dt), len(t) - 1)
        return q[i], dq[i], ddq[i]
    contact_q = ds.POSE.copy()
    contact_q[w] = ds.POSE[w] + sg * J_CONTACT
    contact_q = contact_q * mir
    m = build_model(p, contact_q)
    kf, is_dead = k_schedule(p, hits)
    T = min(float(t[-1]), float(hits.t.values[-1]) + 0.6)

    frames, nxt = [], [0.0]

    def on_step(m_, d_, rec_):
        if d_.time >= nxt[0]:
            frames.append((d_.time, d_.qpos.copy()))
            nxt[0] += 1 / 60
    passive = ("pivot",) if p["mount"] == "pivot" else ()
    r, _ = ds.simulate(m, ref, T, kf, passive=passive, on_step=on_step)

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{p['name']}_{p['mount']}_{p['ref_mode']}_{p['k_mode']}"
    mjb, npz = OUT / f"{tag}.mjb", OUT / f"{tag}.npz"
    mujoco.mj_saveModel(m, str(mjb), None)
    np.savez(npz, t=np.array([f[0] for f in frames]), qpos=np.array([f[1] for f in frames]))
    d0 = mujoco.MjData(m)
    d0.qpos[ds.arm_idx(m)[0]] = contact_q
    mujoco.mj_forward(m, d0)
    tip, elbow = d0.site("tip").xpos.copy(), d0.body(f"openarm_{p['side']}_link4").xpos.copy()

    notes = score(r, hits, is_dead)
    kp = np.array([ds.gains(float(k))[0] for k in r["k"][::20]])
    kd = np.array([ds.gains(float(k))[1] for k in r["k"][::20]])
    return dict(p=p, r=r, hits=hits, notes=notes, theta=th, theta_raw=stick.theta_deg.values, t_stick=t,
                kp=kp, kd=kd, t_gain=r["t"][::20], mjb=str(mjb), npz=str(npz),
                lookat=((tip + elbow) / 2).tolist(), azimuth=-90 if p["side"] == "left" else 90,
                summary=summary(notes))


def score(r, hits, is_dead=None, tol=0.05):
    """Per MIDI note: hit?, timing error, first-contact time on the head, rebound of the tip above the
    higher of the reference tip path and the head surface after the first contact (physical bounce, not the
    animation's recoil, not the --aim offset below the head), extra contacts."""
    t, f, z, zd = r["t"], r["force"], r["tip_z"], r["tip_z_des"]
    on = f > 0.5
    onsets = np.flatnonzero(np.diff(on.astype(int)) == 1) + 1
    ht = hits.t.values
    rows, used = [], set()
    for i, (h, v) in enumerate(zip(ht, hits.velocity.values)):
        nxt = ht[i + 1] if i + 1 < len(ht) else h + 0.6
        row = dict(note=i + 1, t=round(h, 3), velocity=int(v), intended="dead" if (is_dead is not None and is_dead[i]) else
                   ("free" if is_dead is not None else "-"))
        c = [j for j in onsets if abs(t[j] - h) <= tol and j not in used]
        if not c:
            rows.append({**row, "hit": False})
            continue
        j = min(c, key=lambda j: abs(t[j] - h))
        used.add(j)
        end = j + int(np.argmax(~on[j:])) if (~on[j:]).any() else len(t) - 1
        win = (t > t[end]) & (t < min(t[j] + 0.15, nxt - 0.03))
        n_extra = int(sum(1 for o in onsets if t[j] < t[o] < min(t[j] + 0.15, nxt - tol)))
        rows.append({**row, "hit": True, "err_ms": round((t[j] - h) * 1000, 1),
                     "on_head_ms": round((t[end] - t[j]) * 1000, 1),
                     "rebound_mm": round(float(max((z[win] - np.maximum(zd[win], 0)).max(), 0) * 1000) if win.any() else 0.0, 1),
                     "peak_N": round(float(f[(t >= t[j]) & (t < t[j] + 0.03)].max()), 1),
                     "press_N": round(float(f[(t >= t[j] + 0.05) & (t < min(t[j] + 0.15, nxt - 0.03))].mean()), 1)
                     if nxt - h > 0.1 else np.nan})
    return pd.DataFrame(rows)


def summary(n):
    h = n[n.hit] if "hit" in n else n.iloc[0:0]
    s = dict(notes=len(n), hit=int(len(h)), timing_mae_ms=round(float(h.err_ms.abs().mean()), 1) if len(h) else None,
             on_head_ms=round(float(h.on_head_ms.mean()), 1) if len(h) else None,
             rebound_mm=round(float(h.rebound_mm.mean()), 1) if len(h) else None,
             press_N=round(float(h.press_N.mean()), 1) if len(h) else None)
    if "intended" in n and (n.intended == "dead").any() and len(h):
        for lab in ("free", "dead"):
            g = h[h.intended == lab]
            if len(g):
                s[f"{lab}: rebound_mm / press_N"] = f"{g.rebound_mm.mean():.1f} / {g.press_N.mean():.1f}"
    return s


if __name__ == "__main__":
    import time
    for over in (dict(), dict(k_mode="human"), dict(mount="pivot", k_mode="human"), dict(ref_mode="animator")):
        t0 = time.time()
        out = run(over)
        print(over, f"{time.time() - t0:.1f}s", out["summary"])
