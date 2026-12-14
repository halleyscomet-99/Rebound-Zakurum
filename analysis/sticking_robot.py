"""Rule-guided, robot-aware hand assignment: the rule is the style prior, the sim-validated transition matrix the
HARD constraint.

  constraint   for consecutive notes of one hand:  t_j - t_i >= T_min^h(piece_i, piece_j, level(v_j))
               (sim/transition_matrix.py: sustained alternation, sim-validated; level soft < 60 <= medium < 100 <= loud)
  options      per event, each note -> right / left / DROPPED (not played; reported explicitly, never silent)
  no crossing  (hard, default) the left hand's piece may not be right of the right hand's: in the bimanual simulation
               crossed sticks collided thousands of steps per 20 s (2026-11-29), the per-arm matrix cannot see that
  cost         lam_style * [hand != rule's hand]  (+ lam_cross * crossing if hard_cross=False)
               + lam_move * lateral travel (m)  +  DROP per dropped note
  search       beam search (width 128) over events; options that break the constraint are not expanded
Compared on the 14 MMIP takes (hands only) against the motion-derived reference hands (motion-derived reference labels,
not ground truth): rule / human sticking checked against the same matrix, and the robot-aware planner at several
lam_style. Metrics: coverage (notes playable), dropped, agreement with the reference (confident labels), agreement
with the rule, crossing rate, per take mean and std.

  MMIP_DATA=mmip_v3.1 .venv/bin/python analysis/sticking_robot.py -> analysis/report/sticking_robot/{per_take.csv,summary.txt}
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis"), str(ROOT / "sim")]
import sticking as st  # noqa: E402

OUT = ROOT / "analysis/report/sticking_robot"
MATRIX = ROOT / "sim/out/kit/transition_matrix.csv"
R, L = st.R, st.L
SIDE = {R: "right", L: "left"}
PIECE = {"snare": "snare", "hh_closed": "hihat", "hh_open": "hihat", "tom_high": "tom1", "tom_mid": "tom2",
         "tom_low": "tom3", "crash": "crash", "ride": "ride"}
DROP = 50.0
BEAM = 128


def level(v):
    return "soft" if v < 60 else ("medium" if v < 100 else "loud")


def load_tmin(path=MATRIX, col="T_sim"):
    df = pd.read_csv(path)
    T = {}
    for r in df.itertuples():
        v = getattr(r, col)
        v = float(v) if np.isfinite(v) else np.inf
        T[(r.side, r.pi, r.pj, r.level)] = T[(r.side, r.pj, r.pi, r.level)] = v
    return T


def y_of(piece):
    return {p: st.POS[c][1] for c, p in PIECE.items()}[piece]


def plan_robot(ev, Tmin, lam_style=1.0, lam_cross=0.5, lam_move=0.2, rule_hands=None, hard_cross=True):
    """-> per event {class: hand} (dropped classes absent) and the list of (event, class) dropped."""
    rule_hands = rule_hands or st.rule(ev)
    # state: per hand (piece, time); start: right at hihat side? no: both free, at their side's snare
    start = ((None, -9.0), (None, -9.0))
    beams = [(0.0, start, [], [])]
    for i, (t, cs, v) in enumerate(ev):
        lev = level(v)
        cls = cs[:2] if len(cs) > 1 else cs
        extra = cs[2:]                                     # 3+ class events: the rest cannot be played
        # options: every assignment of the (<= 2) classes to R / L / drop, at most one class per hand
        opts = []
        choices = [R, L, None]
        for a in choices:
            if len(cls) == 1:
                opts.append({cls[0]: a})
                continue
            for b in choices:
                if a is not None and a == b:
                    continue
                opts.append({cls[0]: a, cls[1]: b})
        new = []
        for cost, state, hist, drops in beams:
            for o in opts:
                s = list(state)
                c = DROP * len(extra)
                ok = True
                for cl, h in o.items():
                    if h is None:
                        c += DROP
                        continue
                    p_new = PIECE[cl]
                    p_old, t_old = s[h]
                    if p_old is not None:
                        need = Tmin.get((SIDE[h], p_old, p_new, lev), np.inf)
                        if t - t_old < need - 1e-9:
                            ok = False
                            break
                        c += lam_move * abs(y_of(p_new) - y_of(p_old))
                    elif not np.isfinite(Tmin.get((SIDE[h], p_new, p_new, lev), np.inf)):
                        ok = False
                        break
                    c += lam_style * float(rule_hands[i].get(cl, h) != h)
                    s[h] = (p_new, t)
                if not ok:
                    continue
                if s[R][0] is not None and s[L][0] is not None and y_of(s[L][0]) < y_of(s[R][0]) - 0.02:
                    if hard_cross:            # crossed sticks collide on the robot (bimanual sim): not allowed
                        continue
                    c += lam_cross
                dr = [(i, cl) for cl, h in o.items() if h is None] + [(i, cl) for cl in extra]
                new.append((cost + c, tuple(s), hist + [{cl: h for cl, h in o.items() if h is not None}], drops + dr))
        new.sort(key=lambda x: x[0])
        # keep diversity: best per (state) signature
        seen, beams = set(), []
        for b in new:
            key = (b[1][R][0], round(b[1][R][1], 3), b[1][L][0], round(b[1][L][1], 3))
            if key in seen:
                continue
            seen.add(key)
            beams.append(b)
            if len(beams) >= BEAM:
                break
    best = beams[0]
    return best[2], best[3]


def check(ev, assign, Tmin):
    """Robot feasibility of a given assignment: notes violating T_min (or unassigned) count as not playable."""
    last = {R: (None, -9.0), L: (None, -9.0)}
    n = bad = cross = 0
    for (t, cs, v), a in zip(ev, assign):
        n += len(cs)
        bad += len(cs) - len(a)
        for cl, h in a.items():
            p_new = PIECE[cl]
            p_old, t_old = last[h]
            need = Tmin.get((SIDE[h], p_old or p_new, p_new, level(v)), np.inf)
            if t - t_old < need - 1e-9:
                bad += 1
            last[h] = (p_new, t)
        if last[R][0] and last[L][0] and y_of(last[L][0]) < y_of(last[R][0]) - 0.02:
            cross += 1
    return dict(coverage=(n - bad) / n, cross_rate=cross / len(ev), n_notes=n)


def agree(assign, ref, conf_only=True):
    k = n = 0
    for a, lb in zip(assign, ref):
        if conf_only and not lb["conf"]:
            continue
        for cl, h in lb["hands"].items():
            if cl in a:
                n += 1
                k += int(a[cl] == h)
    return k / max(n, 1)


def agree_rule(assign, rh):
    k = n = 0
    for a, r in zip(assign, rh):
        for cl, h in a.items():
            n += 1
            k += int(r.get(cl) == h)
    return k / max(n, 1)


def main():
    import train_bilstm as tb
    OUT.mkdir(parents=True, exist_ok=True)
    Tmin = load_tmin()
    D = tb.load()
    rows = []
    for k, d in D.items():
        ev = st.events(d["notes"])
        lab = st.label(st.tips_of(d, d["motion"].astype(float)), ev)
        rh = st.rule(ev)
        human = [lb["hands"] for lb in lab]
        A = {"human": (human, None), "rule": (rh, None)}
        for lam in (0.3, 1.0, 3.0, 10.0):
            A[f"robot_lam{lam:g}"] = plan_robot(ev, Tmin, lam_style=lam, rule_hands=rh)
        for name, (a, drops) in A.items():
            c = check(ev, a, Tmin)
            rows.append(dict(take=k, method=name, agree_ref=agree(a, lab), agree_rule=agree_rule(a, rh),
                             dropped=(len(drops) / c["n_notes"]) if drops is not None else np.nan, **c))
        print(k, {r["method"]: (round(r["coverage"], 3), round(r["agree_ref"], 3)) for r in rows if r["take"] == k},
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_take.csv", index=False)
    df["normal"] = ~df["take"].isin(["20_01_10", "20_19_42", "20_22_43"])
    M = ["coverage", "dropped", "agree_ref", "agree_rule", "cross_rate"]
    order = list(dict.fromkeys(df.method))
    txt = "constraint: sim-validated T_min (sim/out/kit/transition_matrix.csv); reference hands = motion-derived labels\n"
    for name, sub in (("11 normal takes", df[df.normal]), ("all 14 takes", df)):
        g = sub.groupby("method")[M]
        txt += f"\nMEAN over {name}\n{g.mean().loc[order].round(3).to_string()}\n"
        txt += f"\nSTD over {name}\n{g.std().loc[order].round(3).to_string()}\n"
    txt += "\nper take coverage\n" + df.pivot(index="take", columns="method", values="coverage")[order].round(3).to_string()
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
