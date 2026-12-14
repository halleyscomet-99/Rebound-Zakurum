"""Which hand plays which note? Sticking from MIDI, compared on the 14 MMIP takes (hands only; feet = accompaniment).

Ground truth: the drummer's hand per note, labelled from the REAL motion (tips at 60 Hz, index 0 right, 1 left).
Hand notes within 30 ms form one event (its set of drum classes).
  1 class:  the hand whose tip reverses at the note: score = mean downward speed over the 67 ms before + mean
            upward speed over the 67 ms after, best frame within +-50 ms of the note (sync slack); confident when
            the best score >= 0.6 m/s and the relative difference between the hands >= 0.3. (A first version used
            only the downward speed before the note, as retarget_mmip.left_snare_hits; it labelled the hi-hat with
            the right hand in only ~55 % of the notes in several takes, the reversal score in 80-100 %.)
  2 classes: both hands; which is which = the assignment whose hand tips are closer to the classes' mean
            striking positions (from this take's confident 1-class events)
  3+ classes: not playable by two hands; the two classes nearest the hands are labelled, the rest counted as
            unplayable (reported, never silently dropped)
Methods (all leave-one-take-out where anything is learned)
  rule        cymbals (hi-hat, crash, ride) right, snare left, toms alternate; a note whose hand played < 100 ms
              ago goes to the other hand if that one is free; 2-class events: cymbal right, else the drum further
              left (DED-70 layout) left
  classifier  gradient boosting per note on MIDI context (class, intervals, neighbouring classes, velocity,
              the other class of a 2-class event); 2-class conflicts resolved by probability
  planner     beam search (width 64) over events minimising travel + speed + crossing + style on the robot's
              DED-70 layout; hard constraint: one hand cannot play again within MIN_GAP
                style = -log p(hand | class) from the training takes        (planner_prior)
                style = -log p_classifier(hand | context)                   (planner_clf)
  bilstm_own  the hands of the Bi-LSTM leave-one-take-out motion, labelled exactly like the real motion
  human       the ground truth itself, scored for robot feasibility
Metrics
  acc            share of confident labelled notes with the drummer's hand
  coverage       share of hand notes assigned without violating a hard constraint (same hand again < MIN_GAP,
                 or required hand speed > V_MAX between two drums), and not in a 3+ class event
  travel_m       hand travel per note on the DED-70 layout (m)
  v_req_p95      95th percentile of the required hand speed between consecutive notes of a hand (m/s)
  cross_rate     share of events where the left hand's drum is right of the right hand's (y_L < y_R - 2 cm)
MIN_GAP and V_MAX are ASSUMED robot limits (singles passed down to 50 ms in sim/stroke_rate_sweep.py; the
lateral speed limit is not measured yet). Planner weights are fixed by hand, not tuned on the test takes.

  MMIP_DATA=mmip_v3.1 .venv/bin/python analysis/sticking.py   -> analysis/report/sticking/{per_take.csv,summary.txt}
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MMIP_DATA", "mmip_v3.1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "motion"), str(ROOT / "analysis")]
import music_preprocessing as mp  # noqa: E402
import skeleton as sk  # noqa: E402
import train_bilstm as tb  # noqa: E402

OUT = ROOT / "analysis/report/sticking"
TAG = "_v31"
R, L = 0, 1
FEET = (35, 36, 44)
CYMBAL = {"hh_closed", "hh_open", "crash", "ride"}
# class -> DED-70 piece offset from the snare (kit frame: x away from the robot, y to the robot's left), sim/ded70_layout
POS = {"snare": (0, 0, 0), "hh_closed": (0.02, 0.28, 0.10), "hh_open": (0.02, 0.28, 0.10),
       "tom_high": (0.18, 0.08, 0.12), "tom_mid": (0.18, -0.18, 0.12), "tom_low": (0.0, -0.42, -0.03),
       "crash": (0.24, 0.30, 0.32), "ride": (0.20, -0.50, 0.26)}
POS = {k: np.array(v, float) for k, v in POS.items()}
HOME = {R: np.array([0.0, -0.12, 0.1]), L: np.array([0.0, 0.12, 0.1])}
CLASSES = list(POS)
MIN_GAP, V_MAX = 0.06, 2.5
W = dict(travel=1.0, speed=1.0, cross=0.5, style=0.3)
BEAM = 64


# ---------------------------------------------------------------- events and ground truth
def events(notes):
    """[(t, [classes...], vel)] hand notes merged within 30 ms (class order: first occurrence)."""
    hand = notes[~np.isin(notes[:, 1].astype(int), FEET)]
    hand = hand[np.argsort(hand[:, 0])]
    out = []
    for t, p, v in hand:
        c = mp.PITCH.get(int(p))
        if c is None:
            continue
        name = mp.KIT[c]
        if out and t - out[-1][0] < 0.03:
            if name not in out[-1][1]:
                out[-1][1].append(name)
            out[-1][2].append(v)
        else:
            out.append((t, [name], [v]))
    return [(t, cs, float(np.mean(vs))) for t, cs, vs in out]


def tips_of(d, motion):
    Rm = sk.sixd_to_mat(motion[:, 3:].reshape(len(motion), len(sk.BODY), 6).astype(float))
    return sk.fk(motion[:, :3], Rm, d["offsets"].astype(float), d["hand_len"])[2]


def label(tips, ev):
    """-> list per event: dict(hands {class: hand}, conf bool, unplayable n)."""
    vz = np.gradient(tips[:, :, 2], axis=0) * 60
    T = len(tips)
    down = []
    for t, cs, _ in ev:
        i = int(round(t * 60))
        if not 7 <= i < T - 7:
            down.append(np.zeros(2))
            continue
        sc = [-vz[j - 4:j].mean(0) + vz[j:j + 4].mean(0) for j in range(i - 3, i + 4)]
        down.append(sc[int(np.argmax([x.max() for x in sc]))])
    # class striking positions from confident single-class events
    pos = {}
    for (t, cs, _), dn in zip(ev, down):
        if len(cs) == 1 and dn.max() >= 0.6:
            h = int(np.argmax(dn))
            i = min(T - 1, int(round(t * 60)))
            pos.setdefault(cs[0], []).append(tips[i, h, :2])
    pos = {k: np.mean(v, 0) for k, v in pos.items()}
    lab = []
    for (t, cs, _), dn in zip(ev, down):
        i = min(T - 1, int(round(t * 60)))
        if len(cs) == 1:
            h = int(np.argmax(dn))
            conf = dn.max() >= 0.6 and (dn.max() - dn.min()) / (abs(dn).sum() + 1e-6) >= 0.3
            lab.append(dict(hands={cs[0]: h}, conf=bool(conf), unplayable=0))
            continue
        cand = [c for c in cs if c in pos] or cs
        if len(cand) < 2:
            cand = cs
        best = None
        for a in range(len(cand)):
            for b in range(len(cand)):
                if a == b:
                    continue
                cost = sum(np.linalg.norm(tips[i, h, :2] - pos[c]) if c in pos else 0.0
                           for h, c in ((R, cand[a]), (L, cand[b])))
                if best is None or cost < best[0]:
                    best = (cost, cand[a], cand[b])
        lab.append(dict(hands={best[1]: R, best[2]: L}, conf=len(cs) == 2 and all(c in pos for c in cs),
                        unplayable=len(cs) - 2))
    return lab


# ---------------------------------------------------------------- methods
def rule(ev):
    out, last, tom_hand = [], {R: -9.0, L: -9.0}, R
    for t, cs, _ in ev:
        if len(cs) == 1:
            c = cs[0]
            if c in CYMBAL:
                h = R
            elif c == "snare":
                h = L
            else:
                h, tom_hand = tom_hand, 1 - tom_hand
            if t - last[h] < 0.1 and t - last[1 - h] >= 0.1:
                h = 1 - h
            hands = {c: h}
        else:
            a, b = cs[0], cs[1]
            if (b in CYMBAL) and not (a in CYMBAL):
                a, b = b, a
            if (a in CYMBAL) != (b in CYMBAL):
                hands = {a: R, b: L}
            else:
                hands = {a: R, b: L} if POS[a][1] <= POS[b][1] else {a: L, b: R}
        for h in hands.values():
            last[h] = t
        out.append(hands)
    return out


def features(ev):
    """One row per (event, class) of the first two classes."""
    rows = []
    for i, (t, cs, v) in enumerate(ev):
        prev = ev[i - 1] if i else None
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        for j, c in enumerate(cs[:2]):
            same = [e[0] for e in ev[max(0, i - 20):i] if c in e[1]]
            r = dict(ev=i, cls=c, vel=v, n_cls=min(len(cs), 3), dt_prev=t - prev[0] if prev else 2.0,
                     dt_next=nxt[0] - t if nxt else 2.0, dt_same=t - same[-1] if same else 2.0)
            for k in CLASSES:
                r[f"is_{k}"] = float(c == k)
                r[f"prev_{k}"] = float(prev is not None and k in prev[1])
                r[f"next_{k}"] = float(nxt is not None and k in nxt[1])
                r[f"other_{k}"] = float(len(cs) > 1 and k in cs[:2] and k != c)
            rows.append(r)
    return pd.DataFrame(rows)


def classifier_probs(train, test_ev):
    """train: list of (events, labels) -> p(right) per (event, class) row of test_ev."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = [], []
    for ev, lab in train:
        f = features(ev)
        hv = [lab[r.ev]["hands"].get(r.cls, -1) if lab[r.ev]["conf"] else -1 for r in f.itertuples()]
        f["y"] = hv
        f = f[f.y >= 0]
        X.append(f.drop(columns=["ev", "cls", "y"]))
        y.append(f.y.to_numpy())
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
    clf.fit(pd.concat(X), np.concatenate(y))
    ft = features(test_ev)
    p = clf.predict_proba(ft.drop(columns=["ev", "cls"]))
    pr = p[:, list(clf.classes_).index(R)]
    return {(r.ev, r.cls): float(q) for r, q in zip(ft.itertuples(), pr)}


def classify(ev, pR):
    out = []
    for i, (t, cs, _) in enumerate(ev):
        if len(cs) == 1:
            out.append({cs[0]: R if pR[(i, cs[0])] >= 0.5 else L})
        else:
            a, b = cs[0], cs[1]
            out.append({a: R, b: L} if pR[(i, a)] + (1 - pR[(i, b)]) >= (1 - pR[(i, a)]) + pR[(i, b)]
                       else {a: L, b: R})
    return out


def prior(train):
    cnt = {c: np.ones(2) for c in CLASSES}
    for ev, lab in train:
        for e, lb in zip(ev, lab):
            if lb["conf"]:
                for c, h in lb["hands"].items():
                    cnt[c][h] += 1
    return {c: v / v.sum() for c, v in cnt.items()}


def plan(ev, style):
    """Beam search. style(i, cls, hand) -> cost. State: per hand (position, last time)."""
    beams = [(0.0, (HOME[R], -9.0), (HOME[L], -9.0), [])]
    for i, (t, cs, _) in enumerate(ev):
        opts = [{cs[0]: R}, {cs[0]: L}] if len(cs) == 1 else [{cs[0]: R, cs[1]: L}, {cs[0]: L, cs[1]: R}]
        new = []
        for cost, sR, sL, hist in beams:
            for o in opts:
                st = {R: sR, L: sL}
                c = 0.0
                for cl, h in o.items():
                    p, tl = st[h]
                    dist = float(np.linalg.norm(POS[cl] - p))
                    dt = t - tl
                    if dt < MIN_GAP:
                        c += 1000.0
                    c += W["travel"] * dist + W["speed"] * max(0.0, dist / max(dt, 1e-3) - 1.5) ** 2
                    c += W["style"] * style(i, cl, h)
                    st[h] = (POS[cl], t)
                if st[L][0][1] < st[R][0][1] - 0.02:
                    c += W["cross"]
                new.append((cost + c, st[R], st[L], hist + [o]))
        new.sort(key=lambda x: x[0])
        beams = new[:BEAM]
    return beams[0][3]


# ---------------------------------------------------------------- scoring
def score(ev, assign, lab):
    st = {R: (HOME[R], -9.0), L: (HOME[L], -9.0)}
    n = ok = 0
    acc_n = acc_k = 0
    travel, vreq, cross = 0.0, [], 0
    for (t, cs, _), a, lb in zip(ev, assign, lab):
        n += len(cs)
        bad = len(cs) - len(a)
        for cl, h in a.items():
            p, tl = st[h]
            dist = float(np.linalg.norm(POS[cl] - p))
            dt = t - tl
            v = dist / max(dt, 1e-3)
            if tl > 0:
                vreq.append(v)
            if dt < MIN_GAP or v > V_MAX:
                bad += 1
            travel += dist
            st[h] = (POS[cl], t)
            if lb["conf"] and cl in lb["hands"]:
                acc_n += 1
                acc_k += int(lb["hands"][cl] == h)
        ok += len(cs) - bad
        if st[L][0][1] < st[R][0][1] - 0.02:
            cross += 1
    return dict(acc=acc_k / max(acc_n, 1), coverage=ok / n, travel_m=travel / n,
                v_req_p95=float(np.percentile(vreq, 95)) if vreq else np.nan, cross_rate=cross / len(ev),
                n_notes=n, n_conf=acc_n)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = tb.load()
    EV = {k: events(D[k]["notes"]) for k in D}
    LAB = {k: label(tips_of(D[k], D[k]["motion"].astype(float)), EV[k]) for k in D}
    rows = []
    for k in D:
        ev, lab = EV[k], LAB[k]
        train = [(EV[j], LAB[j]) for j in D if j != k]
        pri = prior(train)
        pR = classifier_probs(train, ev)
        pred_lab = label(tips_of(D[k], np.load(tb.MODELS / f"{k}_aligned{TAG}_pred.npy").astype(float)), ev)

        def keep2(a):                       # human / bilstm labels of 3+ class events: the two labelled classes
            return a["hands"]
        A = {"human": [keep2(x) for x in lab],
             "rule": rule(ev),
             "classifier": classify(ev, pR),
             "planner_prior": plan(ev, lambda i, c, h: -np.log(pri[c][h])),
             "planner_clf": plan(ev, lambda i, c, h: -np.log(max(1e-3, pR[(i, c)] if h == R
                                                                 else 1 - pR[(i, c)]))),
             "bilstm_own": [keep2(x) for x in pred_lab]}
        for name, a in A.items():
            rows.append(dict(take=k, method=name, **score(ev, a, lab)))
        print(k, {r["method"]: round(r["acc"], 3) for r in rows if r["take"] == k}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_take.csv", index=False)
    M = ["acc", "coverage", "travel_m", "v_req_p95", "cross_rate"]
    order = ["human", "rule", "classifier", "planner_prior", "planner_clf", "bilstm_own"]
    DRIFT = ["20_01_10", "20_19_42", "20_22_43"]           # root drift: motion labels unreliable
    df["normal"] = ~df["take"].isin(DRIFT)
    tab = df[df.normal].groupby("method")[M].mean().loc[order]
    tab_all = df.groupby("method")[M].mean().loc[order]
    n = df[df.method == "human"]
    unpl = sum(lb["unplayable"] for k in D for lb in LAB[k])
    txt = (f"14 MMIP takes, {int(n.n_notes.sum())} hand notes ({unpl} in 3+ class events, unplayable by two hands), "
           f"{int(n.n_conf.sum())} with a confident hand label\n"
           f"assumed limits: same hand >= {MIN_GAP * 1000:.0f} ms apart, hand speed <= {V_MAX} m/s; "
           f"planner weights {W}\n\nMEAN over the 11 normal takes\n{tab.round(3).to_string()}\n\n"
           f"MEAN over all 14 takes\n{tab_all.round(3).to_string()}\n\n"
           f"acc per take\n{df.pivot(index='take', columns='method', values='acc')[order].round(3).to_string()}\n")
    print(txt)
    (OUT / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
