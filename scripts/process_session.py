"""Steps 4-5: per-strike features + the free-vs-dead box plot.

  python scripts/process_session.py --session 2026-10-08_S01

Output: data/processed/<session>/strikes.csv, data/figures/<session>_*.png
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from ghost_io import ROOT, session_dir, load_json
from emg_proc import load_emg, envelope, cci, CH
from beats import beat_index, grid_phase, block_label

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--rms-ms", type=float, default=30)
ap.add_argument("--snare-note", type=int, default=None)
ap.add_argument("--pair-ms", type=float, default=250, help="onsets closer than this = same motion (double/buzz)")
a = ap.parse_args()

sd = session_dir(a.session)
meta = load_json(sd / "session_meta.json")
mvc_info = load_json(sd / "calib" / "mvc.json")
if mvc_info is None:
    raise SystemExit("No calib/mvc.json - run calibrate.py first.")
mvc = np.maximum(np.array(mvc_info["mvc"]), 1e-9)
flex = meta["myo"]["flexor_channels"] or mvc_info["flexor_channels"]
ext = meta["myo"]["extensor_channels"] or mvc_info["extensor_channels"]
# second Myo (upper arm, biceps/triceps), optional: same host clock as emg.csv
up_info = load_json(sd / "calib" / "mvc_upper.json")
snare = a.snare_note or meta["ded70"].get("study_note") or meta["ded70"]["note_map"].get("snare")

out = ROOT / "data" / "processed" / a.session
fig_dir = ROOT / "data" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)


def win_mean(t, x, t0, t1):
    m = (t >= t0) & (t < t1)
    return float(x[m].mean()) if m.any() else np.nan


LAG = np.arange(-0.6, 0.4, 0.005)
traces = {}
rows = []
for td in sorted((sd / "takes").glob("T*")):
    tm = load_json(td / "meta.json")
    if tm is None or tm.get("status") != "keep":
        print(f"skip {td.name} ({'no meta' if tm is None else tm.get('status')})")
        continue
    emg = load_emg(td / "emg.csv")
    imu = pd.read_csv(td / "imu.csv")
    midi = pd.read_csv(td / "midi.csv")
    on = midi[midi["type"] == "note_on"].reset_index(drop=True)
    note = snare if snare is not None else int(on["note"].mode()[0])
    if not (on["note"] == note).any() and len(on):
        alt_note = int(on["note"].mode()[0])
        print(f"WARNING {td.name}: no hits on study note {note}; using note {alt_note} (different pad!)")
        note = alt_note
    on = on[on["note"] == note].reset_index(drop=True)
    if len(on) < 3:
        print(f"skip {td.name}: only {len(on)} onsets on note {note}")
        continue

    t = emg["t_fit"].values
    env = envelope(emg[CH].values, rms_ms=a.rms_ms) / mvc
    f, e = env[:, flex].mean(axis=1), env[:, ext].mean(axis=1)
    c = cci(f, e)
    ti = imu["t"].values
    up = None
    if up_info is not None and (td / "emg2.csv").exists():
        emg2 = load_emg(td / "emg2.csv")
        env2 = envelope(emg2[CH].values, rms_ms=a.rms_ms) / np.maximum(np.array(up_info["mvc"]), 1e-9)
        bi, tr = env2[:, up_info["biceps_channels"]].mean(1), env2[:, up_info["triceps_channels"]].mean(1)
        up = (emg2["t_fit"].values, bi, tr, cci(bi, tr))
    gyro = np.linalg.norm(imu[["gx", "gy", "gz"]].values, axis=1)

    ts = on["t"].values
    metro = tm.get("metronome")
    graded = "sequence" in tm
    alt = tm["stroke"] == "alt" or graded
    if metro:
        # recorder v2: labels straight from the logged beat grid (no clap, no offset needed)
        period = metro["period"]
        bidx = np.round((ts - metro["beat0"]) / period).astype(int)
        if graded:
            bpb = tm.get("beats_per_bar", 4)
            bar = bidx // bpb
            lab = np.array([tm["sequence"][b] if 0 <= b < len(tm["sequence"]) else "none" for b in bar])
            pos = bidx % bpb
        else:
            lab, pos = block_label(bidx, tm["pattern"], tm["block"])
            lab = np.where((bidx >= 0) & (bidx < metro["n_beats"]), lab, "none")
    elif alt:
        # beat grid from primary strikes (claps excluded); labels come from timing, not counting
        period = 60.0 / tm.get("bpm", 80)
        core = ts[1:-1]
        prim = core[np.r_[True, np.diff(core) * 1000 >= a.pair_ms]]
        bidx = beat_index(grid_phase(prim, period), ts, period) + tm.get("label_offset", 0)
        lab, pos = block_label(bidx, tm["pattern"], tm["block"])
        # independent (EMG-free) label check: dead strokes jolt the forearm right after contact
        gi = (ti[None, :] >= prim[:, None]) & (ti[None, :] < prim[:, None] + 0.08)
        g_early = np.array([gyro[r].max() if r.any() else np.nan for r in gi])
        pb = beat_index(grid_phase(prim, period), prim, period)
        aucs = []
        for off in range(tm["block"] * len(tm["pattern"])):
            lb, _ = block_label(pb + off, tm["pattern"], tm["block"])
            x, y = g_early[lb == "free"], g_early[lb == "dead"]
            x, y = x[~np.isnan(x)], y[~np.isnan(y)]
            aucs.append(mannwhitneyu(y, x)[0] / (len(x) * len(y)) if len(x) > 2 and len(y) > 2 else np.nan)
        best = int(np.nanargmax(aucs))
        used = tm.get("label_offset", 0)
        msg = "OK" if best == used else f"<-- IMU suggests label_offset={best}; set it in meta.json if the video agrees"
        print(f"{td.name}: label_offset={used}, IMU check AUC by offset {np.round(aucs, 2).tolist()}  {msg}")
    for k, t_on in enumerate(ts):
        if t_on - 0.15 < t[0] or t_on + 0.10 > t[-1]:
            continue
        ioi_prev = t_on - ts[k - 1] if k > 0 else np.inf
        ioi_next = ts[k + 1] - t_on if k + 1 < len(ts) else np.inf
        role = "clap" if tm.get("clap", True) and k in (0, len(ts) - 1) else (
            "secondary" if ioi_prev * 1000 < a.pair_ms else "primary")
        if alt and lab[k] == "none":
            role = "outside"  # before the count-in ended or after the last bar
        m_sw = (ti >= t_on - 0.15) & (ti < t_on)
        rows.append({
            "session": a.session, "take": td.name, "dynamic": tm["dynamic"], "pad_note": note,
            "stroke": str(lab[k]) if alt else tm["stroke"],
            "design": tm.get("design") or ("graded" if graded else ("alt" if alt else "blocked")),
            "grip_level": int(str(lab[k])[1:]) if graded and str(lab[k]).startswith("g") else np.nan,
            "beat_idx": int(bidx[k]) if alt else np.nan,
            "pos_in_block": int(pos[k]) if alt else np.nan,
            "k": k, "role": role, "t_onset": t_on, "midi_velocity": int(on["velocity"][k]),
            "pre_cci": win_mean(t, c, t_on - 0.100, t_on - 0.020),
            "post_cci": win_mean(t, c, t_on, t_on + 0.080),
            "pre_flex": win_mean(t, f, t_on - 0.100, t_on - 0.020),
            "pre_ext": win_mean(t, e, t_on - 0.100, t_on - 0.020),
            "peak_flexor": float(f[(t >= t_on - 0.15) & (t < t_on)].max()),
            "swing_gyro_peak": float(gyro[m_sw].max()) if m_sw.any() else np.nan,
            "swing_gyro_peak_400": float(gyro[(ti >= t_on - 0.4) & (ti < t_on)].max())
                                   if ((ti >= t_on - 0.4) & (ti < t_on)).any() else np.nan,
            # tonic tension well before the swing: separates "tense the whole take" from anticipatory grip
            "baseline_cci": win_mean(t, c, t_on - 0.600, t_on - 0.300),
            **({"pre_bic": win_mean(up[0], up[1], t_on - 0.100, t_on - 0.020),
                "pre_tri": win_mean(up[0], up[2], t_on - 0.100, t_on - 0.020),
                "pre_cci_up": win_mean(up[0], up[3], t_on - 0.100, t_on - 0.020),
                "post_cci_up": win_mean(up[0], up[3], t_on, t_on + 0.080)} if up is not None else {}),
            "ioi_prev_ms": ioi_prev * 1000, "ioi_next_ms": ioi_next * 1000,
            "rebound_interval_ms": ioi_next * 1000 if ioi_next * 1000 < a.pair_ms else np.nan,
        })

    for r in rows:
        if r["take"] == td.name and r["role"] == "primary" and r["stroke"] in ("free", "dead"):
            o = r["t_onset"]
            if o + LAG[0] > t[0] and o + LAG[-1] < t[-1]:
                g = f'{r["stroke"]}_{r["dynamic"]}_{r["design"]}'
                traces.setdefault(g, []).append([np.interp(o + LAG, t, f), np.interp(o + LAG, t, e),
                                                 np.interp(o + LAG, t, c), np.interp(o + LAG, ti, gyro)])

    # sanity plot per take: envelopes + CCI + onsets
    fig, ax = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
    ax[0].plot(t, f, label="flexor"); ax[0].plot(t, e, label="extensor"); ax[0].legend(loc="upper right")
    ax[1].plot(t, c, color="k", lw=0.8, label="CCI"); ax[1].legend(loc="upper right")
    for x in ts:
        for axx in ax:
            axx.axvline(x, color="r", alpha=0.3, lw=0.8)
    ax[0].set_title(f"{a.session} {td.name}"); ax[1].set_xlabel("t [s]")
    fig.tight_layout(); fig.savefig(fig_dir / f"{a.session}_{td.name}_overview.png", dpi=110); plt.close(fig)

df = pd.DataFrame(rows)
df.to_csv(out / "strikes.csv", index=False)
print(f"\n{len(df)} strikes -> {out / 'strikes.csv'}")
if df.empty:
    raise SystemExit
print(df[df.role != "clap"].groupby(["take", "role"])[["midi_velocity", "pre_cci", "post_cci"]].median().round(3))

# ---------- THE figure: free vs dead pre-activation CCI ----------
p = df[(df.role == "primary") & df.stroke.isin(["free", "dead"])].copy()
if not p.empty:
    p["group"] = p.stroke + "_" + p.dynamic + "_" + p.design
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    p.boxplot(column="pre_cci", by="group", ax=axs[0]); axs[0].set_title("pre-activation CCI (-100..-20 ms)")
    p.boxplot(column="post_cci", by="group", ax=axs[1]); axs[1].set_title("post-contact CCI (0..80 ms)")
    for axx in axs:
        axx.tick_params(axis="x", rotation=30)
    fig.suptitle(a.session); fig.tight_layout()
    fig.savefig(fig_dir / f"{a.session}_free_vs_dead_box.png", dpi=130); plt.close(fig)
    def auc_of(col, dyn, des):
        q = p[(p.dynamic == dyn) & (p.design == des)]
        fr = q[q.stroke == "free"][col].dropna()
        de = q[q.stroke == "dead"][col].dropna()
        if len(fr) < 3 or len(de) < 3:
            return None
        U, pv = mannwhitneyu(de, fr)
        return U / (len(de) * len(fr)), pv, fr.median(), de.median()  # P(dead > free)

    for des, dyn in sorted(set(zip(p.design, p.dynamic))):
        r = auc_of("pre_cci", dyn, des)
        if r is None:
            continue
        print(f"\n[{des} {dyn}] pre_cci  free median {r[2]:.3f}  dead median {r[3]:.3f}  AUC {r[0]:.2f}  p={r[1]:.2g}")
        # confound check: a good free/dead contrast should differ in EMG, NOT in swing or tonic tension.
        # |AUC - 0.5| > 0.3 means the feature alone separates the strokes -> not matched.
        print("   confound check (want AUC near 0.5):")
        for col in ["midi_velocity", "swing_gyro_peak", "swing_gyro_peak_400", "baseline_cci"]:
            rc = auc_of(col, dyn, des)
            if rc is None:
                continue
            flag = "  <-- NOT MATCHED" if abs(rc[0] - 0.5) > 0.3 else ""
            print(f"     {col:20s} free {rc[2]:7.2f}  dead {rc[3]:7.2f}  AUC {rc[0]:.2f}{flag}")
    print("Decision rule: AUC >= ~0.85 clear separation -> proceed W2; 0.65-0.85 overlap -> try "
          "--rms-ms 25 / reposition / more samples; ~0.5 -> take the figure to the advisors.")

# ---------- onset-aligned median traces (free vs dead) ----------
if traces:
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for g in sorted(traces):
        arr = np.nanmedian(np.array(traces[g]), axis=0)
        ls = "-" if g.endswith("_alt") else ":"
        for i in range(4):
            ax[i].plot(LAG * 1000, arr[i], ls, label=f"{g} (n={len(traces[g])})")
    for axx, ttl in zip(ax, ["flexor env (MVC)", "extensor env (MVC)", "CCI", "|gyro| forearm [deg/s]"]):
        axx.set_ylabel(ttl); axx.axvline(0, color="k", lw=0.8); axx.axvspan(-100, -20, color="grey", alpha=0.15)
        axx.grid(alpha=0.3)
    ax[0].legend(fontsize=7, ncol=2); ax[-1].set_xlabel("time from MIDI onset [ms]  (solid = alternating, dotted = blocked)")
    fig.suptitle(f"{a.session} onset-aligned medians"); fig.tight_layout()
    fig.savefig(fig_dir / f"{a.session}_onset_aligned.png", dpi=110); plt.close(fig)

# ---------- bonus: rebound interval vs pre-CCI (doubles / buzz) ----------
r = df[(df.role == "primary") & df.rebound_interval_ms.notna()]
if len(r) > 3:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for s, g in r.groupby("stroke"):
        ax.scatter(g.pre_cci, g.rebound_interval_ms, label=s, alpha=0.7)
    rho = r[["pre_cci", "rebound_interval_ms"]].corr(method="spearman").iloc[0, 1]
    ax.set_xlabel("pre-activation CCI"); ax.set_ylabel("rebound interval [ms]")
    ax.set_title(f"Spearman rho = {rho:.2f}  (n={len(r)})"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / f"{a.session}_rebound_vs_cci.png", dpi=130); plt.close(fig)
    print(f"rebound interval vs pre_cci: Spearman rho {rho:.2f} (n={len(r)})")
print(f"Figures in {fig_dir}")
