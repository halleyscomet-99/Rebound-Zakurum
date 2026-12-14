"""Locate the DED-70 pieces from their AprilTags with every registered camera (robot/kitcam.yaml cameras that have
data/robot/kitcam/<cam>/handeye.json, from cam_handeye.py or cam_touch.py).

  python robot/kit_locate.py                 # all registered cameras, 30 frames each
  python robot/kit_locate.py --cams rs       # only these
Per tag the camera with the smaller frame-to-frame spread (then the closer one) is used; a tag seen by two cameras
also prints their disagreement (> ~10 mm = a registration problem).
Each tag lies flat on its piece (robot/kitcam.yaml tags.pieces: id -> piece, centre_offset_m in the tag frame).
Out (data/robot/kitcam/):
  kit_measured.json          per piece: face centre, face normal (robot frame), tag id, frame-to-frame spread
  ded70_layout_measured.yaml the same as a sim/ded70_layout.yaml (snare position absolute, others as offsets), so the
                             MuJoCo twin / IK can use the real kit: copy it over sim/ded70_layout.yaml or pass its path
Accuracy: position error ~ (camera distance) x (hand-eye angle error); the strike height is refined later by MIDI
contact probing, so do not trust the z values to better than ~1-2 cm.
"""
import argparse
import copy
import json
import time

import numpy as np
import yaml

import kitcam as kc


def tilt_rotate(n):
    """ded70.face_quat parameters whose face normal is n: tilt from vertical, lean direction from -x (deg)."""
    n = n / np.linalg.norm(n)
    tilt = np.degrees(np.arccos(np.clip(n[2], -1, 1)))
    rot = 0.0 if tilt < 0.5 else np.degrees(np.arctan2(-n[1], -n[0]))
    return float(tilt), float(rot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--cams", nargs="*", help="default: every camera with a handeye.json")
    ap.add_argument("--small", action="store_true", help="small / oblique tag detector settings (snare, tom3 seen "
                    "flat from behind the robot)")
    ap.add_argument("--keep", action="store_true", help="pieces not seen keep their previous kit_measured.json entry "
                    "(marked stale), e.g. a tag hidden behind the shoulder screen")
    ap.add_argument("--min-frac", type=float, default=1 / 3, help="a tag must be seen in this share of the frames")
    a = ap.parse_args()
    cams = a.cams or [c for c in kc.cam_names() if kc.T_world_cam(c) is not None]
    if not cams:
        raise SystemExit("no registered camera: run cam_handeye.py or cam_touch.py first")
    pieces = kc.CFG["tags"].get("pieces") or {}
    grip = set((kc.CFG["tags"].get("gripper") or {}).values())
    est = {}                                                 # tid -> [(cam, centre, normal, n, spread, dist)]
    for cn in cams:
        X = kc.T_world_cam(cn)
        if X is None:
            raise SystemExit(f"camera {cn} is not registered")
        K, dist = kc.intrinsics(cn)
        cam, det = kc.Camera(cn), kc.detector(small=a.small)
        obs = {}
        for _ in range(a.frames):
            for tid, (T, err, _) in kc.tag_poses(cam.frame(), K, dist, det).items():
                if err < 2.0:
                    obs.setdefault(tid, []).append((X @ T, np.linalg.norm(T[:3, 3])))
            time.sleep(0.03)
        cam.close()
        for tid, L in obs.items():
            if len(L) < a.frames * a.min_frac:              # flickering detection: not trusted
                continue
            off = np.r_[pieces.get(tid, {}).get("centre_offset_m", [0, 0]), 0.0, 1.0]
            P = np.array([(T @ off)[:3] for T, _ in L])
            N = np.array([T[:3, 2] for T, _ in L])
            p, n = np.median(P, 0), np.mean(N, 0)
            n /= np.linalg.norm(n)
            if n[2] < 0:                     # tag z points out of the print toward the camera; the face normal is up
                n = -n
            sh = pieces.get(tid, {}).get("centre_shift_m", 0.0)
            if sh:                           # tag on the strike zone: the centre is `sh` further from the robot,
                away = np.r_[p[:2], 0.0]     # in the face plane (2026-12-09: cymbals, measured ~5 cm)
                away -= (away @ n) * n
                p = p + sh * away / np.linalg.norm(away)
                P = P + sh * away / np.linalg.norm(away)
            spread = float(np.percentile(np.linalg.norm(P - p, axis=1), 90) * 1000)
            est.setdefault(tid, []).append((cn, p, n, len(L), spread, float(np.median([d for _, d in L]))))
    out = {}
    print(f"{'id':>3} {'piece':6} {'cam':5} {'seen':>4}  centre x y z (m)        normal              spread mm  "
          "dist m  other cams")
    for tid in sorted(est):
        E = sorted(est[tid], key=lambda e: (round(e[4] / 2), e[5]))          # spread (2 mm bins), then distance
        cn, p, n, nf, spread, dcam = E[0]
        other = "  ".join(f"{e[0]} {np.linalg.norm(e[1] - p) * 1000:.0f} mm" for e in E[1:])
        info = pieces.get(tid, {})
        name = info.get("piece", "gripper" if tid in grip else "?")
        print(f"{tid:3d} {name:6} {cn:5} {nf:4d}  {np.round(p, 3)}  {np.round(n, 2)}  {spread:5.1f}  {dcam:5.2f}  {other}")
        if "piece" in info:
            out[info["piece"]] = dict(centre=p.tolist(), normal=n.tolist(), tag=tid, cam=cn, n_frames=nf,
                                      spread90_mm=spread, others={e[0]: e[1].tolist() for e in E[1:]})
    if a.keep and (kc.OUT / "kit_measured.json").exists():
        prev = json.loads((kc.OUT / "kit_measured.json").read_text())["pieces"]
        for p_, v in prev.items():
            if p_ not in out:
                out[p_] = {**v, "stale": v.get("stale", v.get("t", "previous run"))}
                print(f"  {p_}: not seen now, kept the previous measurement")
    missing = [p for p in ("snare", "tom1", "tom2", "tom3", "hihat", "crash", "ride") if p not in out]
    if missing:
        print("not located:", ", ".join(missing))
    if not out:
        return print("no assigned piece seen: fill tags.pieces in robot/kitcam.yaml with the ids above")
    kc.save("kit_measured.json", dict(pieces=out, cams=cams, t=time.strftime("%F %T"), frames=a.frames))

    # as a ded70 layout (body centres = face centre - half thickness along the normal)
    import ded70
    import kit_bimanual as kb
    L = copy.deepcopy(ded70.load_layout())
    m = kb.build()
    half = {p: float(m.geom_size[m.geom(g).id][1]) for p, g in kb.PIECES.items()}
    if "snare" not in out:
        return print("snare not located: no layout written (the layout is relative to the snare)")
    s = np.array(out["snare"]["centre"])
    t, r = tilt_rotate(np.array(out["snare"]["normal"]))
    L["snare"].update(position=[round(float(v), 4) for v in s], tilt_deg=round(t, 1), rotate_deg=round(r, 1))
    L["kit_rotate_deg"] = 0
    for grp in ("pads", "cymbals"):
        for p in L[grp]:
            if p in out:
                n = np.array(out[p]["normal"])
                c = np.array(out[p]["centre"]) - n * half[p]
                t, r = tilt_rotate(n)
                L[grp][p] = dict(offset=[round(float(v), 4) for v in c - s], tilt_deg=round(t, 1), rotate_deg=round(r, 1))
    path = kc.OUT / "ded70_layout_measured.yaml"
    path.write_text("# written by robot/kit_locate.py " + time.strftime("%F %T") + " (pieces not seen keep the "
                    "default offsets)\n" + yaml.safe_dump(L, sort_keys=False))
    print("saved", path)


if __name__ == "__main__":
    main()
