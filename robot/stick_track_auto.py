"""The robot moves one arm itself through poses above its taught pieces while the RealSense tracks the red tape on the
stick tip (robot/stick_track.py does the fit). Path: hanging -> side path -> taught READY -> hover over each taught
piece -> small wrist / arm variations (tip always >= 30 deg of wrist lift above the contact) -> back the same way.
Every path is checked in the twin first (robot/twin_guard.py); motors are enabled only after that.

  python robot/stick_track_auto.py --side left [--n 8] [--check]
  python robot/stick_track.py solve
"""
import argparse
import csv
import json
import threading
import time

import numpy as np

import bimanual_play as bp
import kit_teach as kt
import kitcam as kc
import side_path as sp
import stick_track as st


class RSThread:
    def __init__(self):
        import pyrealsense2 as rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        prof = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]])
        self.buf, self.go = [], True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.go:
            f = self.align.process(self.pipe.wait_for_frames())
            img = np.asanyarray(f.get_color_frame().get_data()).copy()
            dep = np.asanyarray(f.get_depth_frame().get_data()).astype(float) * self.scale
            self.buf = (self.buf + [(time.monotonic(), img, dep)])[-30:]

    def since(self, t):
        return [(img, dep) for tt, img, dep in self.buf if tt >= t]

    def close(self):
        self.go = False
        self.th.join(2)
        self.pipe.stop()


def poses_for(T, side, n, rng):
    """Hover poses over each taught piece of this arm + random variations (wrist lift only upward)."""
    sign = T["up_sign"]
    out = []
    for p in kt.PIECES:
        if p not in T or p in ("crash", "ride"):
            continue
        base = np.array(T[p])
        for k in range(n):
            q = base.copy()
            q[6] += sign * np.radians(rng.uniform(32, 55) if k else 40)
            if k:
                q[:6] += np.radians(rng.uniform(-1, 1, 6) * [6, 4, 6, 8, 15, 12])
            out.append((p, q))
    return out


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--side", required=True, choices=["right", "left"])
    ap.add_argument("--n", type=int, default=8, help="poses per taught piece")
    ap.add_argument("--check", action="store_true", help="guard check only, no motors")
    a = ap.parse_args()
    s = a.side
    T = kt.load()[s]
    if "ready" not in T:
        raise SystemExit(f"{s}: no taught ready pose")
    P = poses_for(T, s, a.n, np.random.default_rng(int(time.time())))
    ready = np.array(T["ready"])
    log_path = bp.s2.OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_stick_track_{s}.csv"
    f = open(log_path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
    duo = bp.Duo([s], log)
    rest = duo.q(s)
    first = P[0][1]
    go = sp.to_ready(rest, ready, s) + sp.approach(ready, np.array(T[P[0][0]]), first, s, T["up_sign"])[1:]
    path = go + [q for _, q in P[1:]]
    back = sp.retreat(P[-1][1], np.array(T[P[-1][0]]), ready, s, T["up_sign"]) + sp.from_ready(ready, rest, s)[1:]
    import twin_guard as tg
    g = tg.Guard()
    g.kit_margin = tg.KIT_MARGIN_MOVE        # not playing: keep the stick 20 cm off the kit
    other = "left" if s == "right" else "right"
    try:
        q_other = np.array(kc.read_arm(other))
    except RuntimeError:                   # the other arm is not powered / its bus hangs: assume it hangs at rest
        q_other = np.radians([-8, 6, 1, 24, -4, 26, 53]) * bp.s2.MIRROR[other]
        print(f"{other} arm not readable: assuming it hangs at rest {np.round(np.degrees(q_other))} deg")
    g.baseline({s: rest, other: q_other})
    ok = True
    for name, W in (("go + poses", path), ("back", back)):
        ok &= tg.report(g.check_path({s: W, other: [q_other] * len(W)}, name), f"{s} {name}")
    if not ok:
        raise SystemExit("guard: path blocked -> not moving")
    print(f"{s}: {len(P)} poses over {sorted({p for p, _ in P})}")
    if a.check:
        return print("--check: motors not enabled")
    cam = RSThread()
    fk = kc.FK()
    T_wc = kc.T_world_cam("rs")
    S = json.loads(st.OUT.read_text()) if st.OUT.exists() else []
    prev = json.loads(st.RES.read_text()).get(s) if st.RES.exists() else None
    z = np.zeros(7)
    kp1, kd1 = bp.gains(1.0)
    arm = duo.arms[s]
    arm.oa.enable_all()
    time.sleep(0.1)
    arm.oa.recv_all(2000)
    got = 0
    try:
        duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.5, "ramp")
        for A, B, Tm in zip(go[:-1], go[1:], sp.durations(go)):
            duo.move({s: A}, {s: B}, max(Tm, 2.0), "go")
        cur = first
        for i, (p, q) in enumerate(P):
            if i:
                duo.move({s: cur}, {s: q}, max(1.5, np.degrees(np.abs(q - cur).max()) / 25), "pose")
                cur = q
            t_still = time.monotonic() + 0.5
            duo.run(lambda _, t: (q, z, z, kp1, kd1), 1.3, "hold")
            qm = duo.q(s)
            frames = cam.since(t_still)
            T7 = fk.link7(s, qm)
            if prev:
                pred = (T7 @ np.r_[prev["p_link7"], 1])[:3]
            else:
                pred = None
            pts = []
            for img, dep in frames:
                B_ = st.blobs(st.mask(img, st.PRESET["red"]), dep, cam.K)
                if not B_:
                    continue
                W = [(T_wc @ np.r_[b[0], 1])[:3] for b in B_]
                # the tape moves with the arm: the blob within 0.6 m of the wrist (link7), nearest the prediction
                cand = [w for w in W if np.linalg.norm(w - T7[:3, 3]) < 0.6]
                if not cand:
                    continue
                ref = pred if pred is not None else T7[:3, 3]
                pts.append(min(cand, key=lambda w: np.linalg.norm(w - ref)))
            if len(pts) < 5 or np.ptp(pts, 0).max() > 0.01:
                print(f"pose {i + 1}/{len(P)} ({p}): tape {'not seen' if len(pts) < 5 else 'unsteady'} "
                      f"({len(pts)}/{len(frames)} frames) - skipped", flush=True)
                continue
            w = np.median(pts, 0)
            S.append(dict(side=s, q=qm.tolist(), tip_world=w.tolist(), auto=True, piece=p, t=time.strftime("%F %T")))
            st.OUT.write_text(json.dumps(S, indent=1))
            got += 1
            print(f"pose {i + 1}/{len(P)} ({p}): tape at {np.round(w, 3)}, {np.linalg.norm(w - T7[:3, 3]) * 100:.0f} cm "
                  f"from the wrist", flush=True)
        back = sp.retreat(cur, np.array(T[P[-1][0]]), ready, s, T["up_sign"]) + sp.from_ready(ready, rest, s)[1:]
        for A, B, Tm in zip(back[:-1], back[1:], sp.durations(back)):
            duo.move({s: A}, {s: B}, max(Tm, 2.0), "back")
        duo.run(lambda _, t: (rest, z, z, kp1 * 0.3, kd1), 1.0, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> damp 1.5 s (support the arm), then motors off")
        duo.damp()
    finally:
        duo.off()
        cam.close()
        f.close()
    print(f"{s}: {got} samples this run ({sum(x['side'] == s for x in S)} in total); log {log_path}")


if __name__ == "__main__":
    main()
