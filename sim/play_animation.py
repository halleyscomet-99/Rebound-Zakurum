"""Play a Blender joint trajectory on the simulated OpenArm v2 with a stiffness schedule.

Animation supplies the motion (animation/out/drum_traj.csv + drum_hits.csv from blender_drum.py),
k supplies the stiffness:
  python sim/play_animation.py --k 0.1                       # constant k
  python sim/play_animation.py --k-map full=0.1 tap=0.9      # k per stroke type (switches halfway between hits)
  python sim/play_animation.py --k-csv my_k.csv              # k(t) from a file with columns t,k (e.g. from EMG)
  python sim/play_animation.py --compare 0 1 --video         # same animation at k=0 and k=1, side by side

The pad is placed where the stick tip is at the first hit marker, raised by --aim metres (the
animated path then passes that far "through" the head, as a player aims below it).
Per-hit results -> sim/out/anim_hits_<tag>.csv; video -> sim/out/anim_<tag>.mp4
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import drum_sim as ds

ANIM = Path(__file__).resolve().parent.parent / "animation" / "out"


def load_reference(traj_csv):
    tr = pd.read_csv(traj_csv)
    t = tr.t.values
    q = tr[ds.ARM].values
    dt = np.median(np.diff(t))
    dq = np.gradient(q, dt, axis=0)
    # the hit keys are sharp (velocity reversal): smooth acceleration over 10 ms for the feedforward term
    ddq = np.gradient(dq, dt, axis=0)
    w = max(1, int(round(0.010 / dt)))
    ker = np.ones(w) / w
    ddq = np.apply_along_axis(lambda c: np.convolve(c, ker, mode="same"), 0, ddq)

    def ref(tt):
        i = min(int(tt / dt), len(t) - 1)
        return q[i], dq[i], ddq[i]
    return ref, t[-1], q, t


def k_schedule(a, hits):
    if a.k_csv:
        kc = pd.read_csv(a.k_csv)
        return lambda tt: float(np.interp(tt, kc.t.values, kc.k.values))
    if a.k_map:
        km = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.k_map}
        ht, hs = hits.t.values, hits.stroke.values
        edges = np.r_[-np.inf, (ht[1:] + ht[:-1]) / 2, np.inf]

        def f(tt):
            i = int(np.searchsorted(edges, tt)) - 1
            return km.get(hs[min(max(i, 0), len(hs) - 1)], 0.5)
        return f
    return lambda tt: a.k


def per_hit(r, hits):
    rows = []
    t = r["t"]
    ht = hits.t.values
    for j, (h, s) in enumerate(zip(ht, hits.stroke.values)):
        t_end = ht[j + 1] - 0.1 if j + 1 < len(ht) else h + 0.6
        w = (t >= h - 0.1) & (t < t_end)
        sub = {k: v[w] for k, v in r.items()}
        met = ds.metrics(sub)
        met["contact"] = met.pop("hit")
        rows.append({"hit": j + 1, "t": h, "stroke": s, "k": float(np.interp(h, t, r["k"])), **met})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default=str(ANIM / "drum_traj.csv"))
    ap.add_argument("--hits", default=str(ANIM / "drum_hits.csv"))
    ap.add_argument("--aim", type=float, default=0.02)
    ap.add_argument("--k", type=float, default=0.5)
    ap.add_argument("--k-map", nargs="*")
    ap.add_argument("--k-csv")
    ap.add_argument("--compare", type=float, nargs="*", help="run these constant k values side by side")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    ref, T, q, t = load_reference(a.traj)
    hits = pd.read_csv(a.hits)
    contact_q = q[int(np.argmin(np.abs(t - hits.t.values[0])))]
    m = ds.build(contact_q=contact_q, pad_raise=a.aim)
    ds.OUT.mkdir(parents=True, exist_ok=True)
    runs = []
    if a.compare:
        for kv in a.compare:
            runs.append((f"k={kv:g}", lambda tt, kv=kv: kv))
    else:
        tag = "kcsv" if a.k_csv else ("kmap" if a.k_map else f"k={a.k:g}")
        runs.append((tag, k_schedule(a, hits)))
    ren = None
    if a.video:
        import mujoco
        ren = mujoco.Renderer(m, 480, 640)
    vids = {}
    cols = ["hit", "stroke", "k", "peak_force_N", "first_contact_ms", "n_contacts_300ms", "rebound_rel_mm",
            "on_head_frac_150ms"]
    for tag, kf in runs:
        r, frames = ds.simulate(m, ref, T, kf, render=ren)
        tab = per_hit(r, hits)
        tab.to_csv(ds.OUT / f"anim_hits_{tag}.csv", index=False)
        print(f"\n== {tag} ==")
        print(tab[[c for c in cols if c in tab]].round(2).to_string(index=False))
        vids[tag] = (frames, r)
    if a.video:
        import cv2
        ren.close()
        n = min(len(v[0]) for v in vids.values())
        tags = list(vids)
        name = "anim_" + "_vs_".join(tags) + ".mp4"
        w = cv2.VideoWriter(str(ds.OUT / name), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640 * len(tags), 480))
        for i in range(n):   # 60 fps sim frames at 30 fps = 2x slow motion
            row = []
            for tg in tags:
                fr, r = vids[tg]
                im = cv2.cvtColor(fr[i], cv2.COLOR_RGB2BGR)
                ti = i / 60
                j = min(int(ti / 0.0005), len(r["t"]) - 1)
                cv2.putText(im, f"{tg}   k now {r['k'][j]:.2f}", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(im, f"t {ti:5.2f} s   force {r['force'][j]:5.1f} N", (14, 64), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (230, 230, 230), 1, cv2.LINE_AA)
                row.append(im)
            w.write(np.hstack(row))
        w.release()
        print(f"saved {ds.OUT / name} (2x slow motion)")


if __name__ == "__main__":
    main()
