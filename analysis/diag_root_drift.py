"""Is the Hips translation of some MMIP takes mocap drift?  Diagnosis only, nothing is modified.

A seated drummer hits a FIXED snare. For every snare note, the striking hand-tip position (world, from the FBX
export data/processed/mmip/<take>.npz, no processing in between) at the note frame is the snare position as the
mocap sees it. If it moves with the Hips over the take, the whole skeleton is translating in the mocap frame while
the real body stays on the stool -> root drift. If the snare-hit position is stable while the Hips moves, the
drummer really moved relative to the kit.
Also: hand tips relative to the Hips (posture), the first frames (start jump) and slow trends per take.

  python analysis/diag_root_drift.py   -> analysis/report/root_drift/{diag.csv, summary.txt, hips_xyz.png,
                                           snare_hits.png, start.png}
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
OUT = ROOT / "analysis/report/root_drift"
SNARE = {38, 40, 37}
FPS = 60


def snare_hits(tip, notes):
    """(frame, hand) per snare note: the hand whose tip moved down fastest in the 4 frames before the note."""
    vz = np.gradient(tip[:, :, 2], axis=0) * FPS
    out = []
    for t, p, v in notes:
        i = int(round(t * FPS))
        if int(p) in SNARE and 4 <= i < len(tip) - 2:
            out.append((i, int(np.argmax(-vz[i - 4:i].mean(0)))))
    return np.array(out)


def slope(t, y):
    """Least-squares slope (per minute) and the R^2 of a straight line."""
    A = np.stack([t, np.ones_like(t)], 1)
    c, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((y - A @ c) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return c[0] * 60, r2


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    takes = sorted(p.stem for p in (ROOT / "data/processed/mmip_v2").glob("*.npz"))
    rows, series = [], {}
    for k in takes:
        z = np.load(ROOT / f"data/processed/mmip/{k}.npz")
        notes = np.load(ROOT / f"data/processed/mmip_v2/{k}.npz")["notes"]
        hips = z["body_pos"][:, 0]                    # world, m
        tip = z["hand_tip"]                           # [T, 2, 3] right, left
        T = len(hips)
        t = np.arange(T) / FPS
        step = np.linalg.norm(np.diff(hips, axis=0), axis=1)
        jump = np.flatnonzero(step > 0.05)            # > 5 cm in one frame (3 m/s)
        s0 = int(jump[-1] + 1) if len(jump) and jump[-1] < 5 * FPS else 0     # start of clean data
        h = snare_hits(tip, notes)
        h = h[h[:, 0] >= s0 + FPS]
        hp = tip[h[:, 0], h[:, 1]]                    # world snare-hit tip positions
        rel = hp - hips[h[:, 0]]                      # same, relative to the Hips
        th = h[:, 0] / FPS
        r = dict(take=k, minutes=T / FPS / 60, start_jumps=len(jump[jump < 5 * FPS]), clean_from_frame=s0,
                 start_jump_m=float(step[:max(s0, 1)].max()), later_jumps=len(jump[jump >= 5 * FPS]),
                 n_snare=len(h))
        for ax, name in enumerate("xyz"):
            r[f"hips_{name}_range_mm"] = float(np.ptp(hips[s0:, ax]) * 1000)
            r[f"hips_{name}_slope_mm_min"], r[f"hips_{name}_r2"] = slope(t[s0:], hips[s0:, ax] * 1000)
            r[f"snare_{name}_slope_mm_min"], r[f"snare_{name}_r2"] = slope(th, hp[:, ax] * 1000)
            r[f"snare_{name}_std_mm"] = float(hp[:, ax].std() * 1000)
            r[f"snare_rel_{name}_std_mm"] = float(rel[:, ax].std() * 1000)
            r[f"snare_rel_{name}_slope_mm_min"], _ = slope(th, rel[:, ax] * 1000)
        r["snare_drift_mm"] = float(np.linalg.norm(hp[-len(hp) // 5:].mean(0) - hp[:len(hp) // 5].mean(0)) * 1000)
        r["hips_drift_mm"] = float(np.linalg.norm(hips[T - T // 5:].mean(0) - hips[s0:s0 + T // 5].mean(0)) * 1000)
        r["snare_rel_drift_mm"] = float(np.linalg.norm(rel[-len(rel) // 5:].mean(0) - rel[:len(rel) // 5].mean(0))
                                        * 1000)
        rows.append(r)
        series[k] = dict(t=t, hips=hips, s0=s0, th=th, hp=hp, rel=rel, step=step)
        print(k, {kk: round(v, 1) for kk, v in r.items() if kk in ("hips_drift_mm", "snare_drift_mm",
                                                                    "snare_rel_drift_mm", "start_jump_m",
                                                                    "clean_from_frame", "later_jumps")}, flush=True)
    df = pd.DataFrame(rows).set_index("take")
    df.to_csv(OUT / "diag.csv")

    # plots
    sus = ["20_01_10", "20_19_42", "20_22_43"]
    ref = ["18_55_20", "19_45_55"]
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for k in takes:
        s = series[k]
        c = "#d1495b" if k in sus else "#bbbbbb"
        for ax, i in zip(axs, range(3)):
            y = (s["hips"][s["s0"]:, i] - s["hips"][s["s0"]:, i].mean()) * 1000
            ax.plot(s["t"][s["s0"]:], y, color=c, lw=1.4 if k in sus else 0.8, label=k if k in sus and i == 0 else None)
    for ax, n in zip(axs, "xyz"):
        ax.set_ylabel(f"Hips {n} (mm, minus mean)")
        ax.grid(alpha=0.3)
    axs[0].legend()
    axs[0].set_title("Hips position, start jump removed (grey: the other 11 takes)")
    axs[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(OUT / "hips_xyz.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(len(sus + ref), 2, figsize=(11, 2.4 * len(sus + ref)), sharex="col")
    for row, k in enumerate(sus + ref):
        s = series[k]
        for col, (key, lab) in enumerate([("hp", "snare-hit tip, WORLD"), ("rel", "snare-hit tip, relative to Hips")]):
            ax = axs[row, col]
            for i, (n, c) in enumerate(zip("xyz", ["#2a78d6", "#e08a00", "#3a9a5b"])):
                y = (s[key][:, i] - s[key][:, i].mean()) * 1000
                ax.plot(s["th"], y, ".", ms=2.5, color=c, label=n)
            hx = (s["hips"][:, 0] - s["hips"][s["s0"]:, 0].mean()) * 1000 if col == 0 else None
            if hx is not None:
                ax.plot(s["t"][s["s0"]:], hx[s["s0"]:], "-", color="#888", lw=0.8, label="Hips x")
            ax.set_title(f"{k}: {lab}", fontsize=9)
            ax.set_ylabel("mm")
            ax.grid(alpha=0.3)
            if row == 0:
                ax.legend(fontsize=7, ncol=4)
    for ax in axs[-1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(OUT / "snare_hits.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.2))
    for k in takes:
        s = series[k]
        ax.semilogy(np.arange(1, 3 * FPS + 1) / FPS, s["step"][:3 * FPS] * FPS + 1e-3, lw=0.8,
                    color="#d1495b" if k in sus else "#888")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("Hips speed (m/s)")
    ax.set_title("First 3 s of every take: Hips speed")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "start.png", dpi=110)
    plt.close(fig)

    cols = ["minutes", "start_jumps", "clean_from_frame", "start_jump_m", "later_jumps", "n_snare", "hips_drift_mm",
            "snare_drift_mm", "snare_rel_drift_mm", "hips_x_slope_mm_min", "hips_x_r2", "snare_x_slope_mm_min",
            "snare_rel_x_slope_mm_min", "snare_x_std_mm", "snare_rel_x_std_mm", "hips_y_slope_mm_min",
            "snare_y_slope_mm_min", "snare_rel_y_slope_mm_min"]
    txt = df[cols].round(2).to_string()
    print(txt)
    (OUT / "summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
