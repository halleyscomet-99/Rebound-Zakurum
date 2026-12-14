"""Twin video of a robot/real_song.py plan: both arms in the guard's kit model (same twin as the safety check), seen
from the real camera's line of sight, the struck piece's shell flashing briefly, no text, and a synthesized click track of the planned
notes (not a recording; the buzz is drawn as 5 decaying notes ~75 ms apart, the double as 2 notes ~130 ms apart,
as measured on the right tom2 pad on 2026-12-10 - UNVERIFIED on these pieces).

  python robot/real_song.py video          # plans, checks, then calls render()
"""
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import mujoco  # noqa: E402
import twin_guard as tg  # noqa: E402

FPS, W, H = 30, 1280, 720
SR = 44100
TONE = {"snare": (190, 0.6), "tom1": (150, 0.2), "tom2": (120, 0.2), "tom3": (95, 0.2), "hihat": (0, 1.0),
        "crash": (0, 0.9), "ride": (0, 0.7)}       # (tone Hz, noise share)


def synth(events, T):
    """events: [(t, piece, vel)] -> mono int16."""
    y = np.zeros(int((T + 1) * SR))
    rng = np.random.default_rng(1)
    for t, p, v in events:
        f0, nz = TONE.get(p, (150, 0.3))
        n = int((0.08 if p == "hihat" else 0.35) * SR)
        tt = np.arange(n) / SR
        env = np.exp(-tt / (0.03 if p == "hihat" else 0.12))
        x = (1 - nz) * np.sin(2 * np.pi * f0 * tt * (1 + 0.5 * np.exp(-tt / 0.02))) + nz * rng.standard_normal(n)
        if p == "hihat":
            x = np.diff(np.r_[0, x])
        i = int(t * SR)
        if i < 0:
            continue
        seg = y[i:i + n]
        seg += (v / 127) * env[:len(seg)] * x[:len(seg)]
    y /= max(1e-6, np.abs(y).max()) / 0.8
    return (y * 32767).astype(np.int16)


WHO = {"snare": "right", "tom2": "right", "tom3": "right", "ride": "right", "tom1": "left", "hihat": "left",
       "crash": "left"}                            # whose aligned contact pose places each piece in the render


def aligned_layout(out_yaml, base=None, it=3):
    """a kit layout for the render with every piece's strike point at the stick tip of its user-aligned contact
    pose (the twin kit is ~10 cm off the real one; real joint angles are right). Offsets are world-frame deltas."""
    import yaml
    import real_song as rs
    C, up = rs.load()
    base = Path(base) if base else tg.layout_path()
    L = yaml.safe_load(base.read_text())
    group = {p: g_ for g_ in ("pads", "cymbals") for p in L.get(g_, {})}
    for _ in range(it):
        Path(out_yaml).write_text(yaml.safe_dump(L))
        g = tg.Guard(layout=out_yaml)
        delta = {}
        for p, s in WHO.items():
            if p not in C[s]:
                continue
            g.set({s: rs.contact(C, up, s, p)})
            mujoco.mj_kinematics(g.m, g.d)
            delta[p] = g.d.site_xpos[g.kit.tip[s]] - g.kit.targets[p]["point"]
        ds_ = delta.get("snare", np.zeros(3))
        L["snare"]["position"] = (np.array(L["snare"]["position"]) + ds_).round(4).tolist()
        for p, dp in delta.items():
            if p in group:
                o = L[group[p]][p]
                o["offset"] = (np.array(o["offset"]) + dp - ds_).round(4).tolist()
    Path(out_yaml).write_text(yaml.safe_dump(L))
    return {p: round(float(np.linalg.norm(v)) * 1000) for p, v in delta.items()}


FLASH_S, FLASH_AMT = 0.15, 0.55
FLASH_RGBA = np.array([0.92, 0.92, 0.94, 1.0])
HANDEYE = Path(__file__).resolve().parent.parent / "data/robot/kitcam/rs/handeye.json"


def real_cam_view(lookat=(0.28, -0.20, 0.50), dist=1.5):
    """Free camera with the real RealSense's viewing direction (handeye.json T_world_cam), framed on robot + kit."""
    import json
    T = np.array(json.loads(HANDEYE.read_text())["T_world_cam"])
    z = T[:3, 2]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth, cam.elevation = np.degrees(np.arctan2(z[1], z[0])), np.degrees(np.arcsin(z[2]))
    return cam


def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def operator_shots(T, lead, beat, a0):
    """camera-operator keyframes (video t, azimuth deg, elevation deg, distance m, lookat bias toward the active hand 0..1)
    around the base azimuth a0 (the real RealSense's view = the front)."""
    bar = 4 * beat
    m0 = lead
    K = [(0.0, a0 - 55, -12, 2.6, 0.0),                 # wide, from the side: the arms reach for the kit
         (max(1.0, m0 - 4), a0 - 20, -18, 2.0, 0.0),
         (m0, a0, -20, 1.6, 0.2),                       # music: front, medium
         (m0 + 2 * bar, a0 + 25, -24, 1.35, 0.6),       # over to the right hand (snare fills)
         (m0 + 4 * bar, a0 + 35, -16, 1.15, 0.7),       # close, low: the buzz / doubles
         (m0 + 5.5 * bar, a0 - 30, -22, 1.4, 0.6),      # swing to the left (hihat, tom1 fill)
         (m0 + 6.5 * bar, a0 + 10, -30, 1.3, 0.5),      # high over the toms for the ending fill
         (m0 + 8 * bar, a0 + 40, -14, 1.2, 0.7),        # tom2 -> tom3, low on the right
         (m0 + 9 * bar, a0 + 10, -18, 2.0, 0.2),        # pull back while the arms go home
         (T, a0 - 15, -14, 2.6, 0.0)]
    import real_song as rs
    if rs.NEW:                                        # the --new-poses arrangement (compose_new): 6 bars groove,
        K = [(0.0, a0 - 55, -12, 2.6, 0.0),            # 3 bars of ways, tom fill (bar 10), ways, tom3 ending (14-15)
             (max(1.0, m0 - 4), a0 - 20, -18, 2.0, 0.0),
             (m0, a0, -20, 1.6, 0.2),
             (m0 + 2 * bar, a0 + 25, -24, 1.35, 0.6),   # right-hand snare fills
             (m0 + 4 * bar, a0 + 35, -16, 1.15, 0.7),   # the buzz, close and low
             (m0 + 6 * bar, a0 + 5, -30, 1.55, 0.3),    # both arms go over to the toms: high and wide
             (m0 + 8.6 * bar, a0 - 20, -22, 1.2, 0.6),  # tom2 double / tom1 fill, from the left-front
             (m0 + 10 * bar, a0 - 10, -24, 1.3, 0.5),
             (m0 + 12.5 * bar, a0 + 40, -14, 1.1, 0.8),  # tom3 buzz ending, low on the right
             (m0 + 14.3 * bar, a0 + 35, -15, 1.15, 0.7),
             (m0 + 15.5 * bar, a0 + 10, -18, 2.0, 0.2),  # pull back while the arms go home
             (T, a0 - 15, -14, 2.6, 0.0)]
    K = sorted(k for k in K if k[0] <= T)
    if K[-1][0] < T:
        K.append((T,) + tuple(K[-1][1:]))
    return K


def operator_cam(K, t):
    for (t0, *v0), (t1, *v1) in zip(K[:-1], K[1:]):
        if t <= t1:
            x = _ease((t - t0) / max(t1 - t0, 1e-6))
            return [a + (b - a) * x for a, b in zip(v0, v1)]
    return list(K[-1][1:])


def render(res, out, notes_only_kept=True, camera="real"):
    import real_song as rs
    lay = Path(out).with_name("render_layout_aligned.yaml")
    moved = aligned_layout(lay)
    print("render kit: pieces moved to the aligned strike points (last correction mm):", moved)
    g = tg.Guard(layout=lay)
    m, d = g.m, g.d
    # the visible shell of each piece (the strike geoms in g.kit.geom are invisible collision discs)
    shell = {p: [j for j in range(m.ngeom) if m.geom_bodyid[j] == m.geom_bodyid[gid] and m.geom_type[j] == 7
                 and m.geom_rgba[j][3] > 0] for p, gid in g.kit.geom.items()}
    rgba0 = {j: m.geom_rgba[j].copy() for js in shell.values() for j in js}
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    ren = mujoco.Renderer(m, H, W)
    cam = real_cam_view()
    lead, slow = res["lead"], res["slow"]
    n = len(res["t"])
    T = n / rs.HZ
    # the hits with their kind, on the video time axis
    hits = []
    for s in ("right", "left"):
        for t, p in res["contacts"][s]:
            kind = rs.SPECIAL.get((s, round(t / slow, 4)), "free")
            hits.append((lead + t, s, p, kind))
    vel = {(s, round(t, 4)): v for s in res["notes"] for t, _, v in res["notes"][s]}
    audio = []
    for tv, s, p, kind in hits:
        v = vel.get((s, round((tv - lead) / slow, 4)), 90)
        if kind == "double":
            audio += [(tv, p, v), (tv + 0.13 * slow, p, v * 0.8)]
        elif kind == "buzz":
            audio += [(tv + k * 0.075, p, v * 0.85 ** k) for k in range(5)]
        else:
            audio.append((tv, p, v))
    wav = Path(out).with_suffix(".wav")
    with wave.open(str(wav), "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(synth(audio, T).tobytes())
    raw = Path(out).with_name(Path(out).stem + "_silent.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", str(raw)],
                         stdin=subprocess.PIPE)
    beat = 60.0 / rs.BPM * slow
    if camera == "operator":                     # a camera operator: orbits, pushes in, follows the playing hand
        K = operator_shots(T, lead, beat, cam.azimuth)
        base = np.array(cam.lookat, float)
        sticks = {sd: m.geom(f"stick_{sd}").id for sd in ("right", "left")}
        act = {sd: 0.0 for sd in sticks}
        look = base.copy()
        hit_t = {sd: sorted(h[0] for h in hits if h[1] == sd) for sd in sticks}
    for fi in range(int(T * FPS)):
        t = fi / FPS
        i = min(int(t * rs.HZ), n - 1)
        g.set({s: res["q"][s][i] for s in ("right", "left")})
        mujoco.mj_forward(m, d)
        lit = {}                                 # the struck piece's shell brightens briefly, easing out
        for h in hits:
            if 0 <= t - h[0] < FLASH_S:
                lit[h[2]] = max(lit.get(h[2], 0.0), (1.0 - (t - h[0]) / FLASH_S) ** 2)
        for pc, js in shell.items():
            a = FLASH_AMT * lit.get(pc, 0.0)
            for j in js:
                m.geom_rgba[j] = rgba0[j] + a * (FLASH_RGBA - rgba0[j])
        if camera == "operator":
            az, el, dist, bias = operator_cam(K, t)
            for sd in sticks:                    # how busy each hand is now (hits in the last ~1.5 s)
                busy = sum(1 for x in hit_t[sd] if 0 <= t - x < 1.5)
                act[sd] += (min(busy, 4) / 4 - act[sd]) * (1 / FPS) / 0.6
            tip = {sd: d.geom_xpos[sticks[sd]] for sd in sticks}
            w = np.array([act["right"] + 1e-3, act["left"] + 1e-3])
            hand = (w[0] * tip["right"] + w[1] * tip["left"]) / w.sum()
            tgt = base + bias * (hand - base) * np.array([1.0, 1.0, 0.6])
            look += (tgt - look) * (1 / FPS) / 0.8      # the operator's pan lags ~0.8 s (smooth)
            cam.lookat[:] = look
            cam.azimuth = az + 1.2 * np.sin(0.37 * t) + 0.5 * np.sin(1.1 * t)    # a little hand-held drift
            cam.elevation = el + 0.6 * np.sin(0.53 * t + 1.0)
            cam.distance = dist * (1 + 0.01 * np.sin(0.29 * t))
        ren.update_scene(d, camera=cam)
        img = ren.render().copy()
        p.stdin.write(img.tobytes())
    p.stdin.close()
    p.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-i", str(wav), "-c:v", "copy",
                    "-c:a", "aac", "-shortest", str(out)], check=True)
    raw.unlink()
    print(f"video: {out}")
