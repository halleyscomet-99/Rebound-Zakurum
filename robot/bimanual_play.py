"""Bimanual drumming on the real OpenArm from TAUGHT poses (robot/kit_teach.py), no camera. HARDWARE-UNTESTED.

Each arm has 1+ taught pieces (contact pose: stick tip resting on the head) and its J7 lift sign (`kit_teach.py <side>
up`). A hit = the stroke that worked on the right arm (robot/demo_free_dead.py --taught --soft-late): J7 lifts, swings
down aiming `--overshoot` rad past the head, turns straight back up at the contact angle; J7 is soft only from 40 ms
before to `--soft-win` s after contact (no rocker spring-back double), stiff otherwise. J1-J6 hold the piece's pose.
Louder = higher lift (MIDI velocity -> lift between --lift-min and --lift-max). Between two pieces of the same arm the
whole arm moves (min-jerk, wrist lifted >= --lift-move); a note that leaves too little time is dropped (printed).
Gravity: before playing, each arm holds every one of its pieces at two lifts and the measured torques become the
feedforward (as demo_free_dead's sweep). Both arms run in one 200 Hz loop.

  python robot/kit_teach.py right tom2 ; python robot/kit_teach.py right up      # teach first (motors OFF)
  python robot/kit_teach.py left tom1  ; python robot/kit_teach.py left up
  python robot/bimanual_play.py --pattern alt --dry          # plan only: hits kept / dropped, speeds, plot
  python robot/bimanual_play.py --pattern alt --bpm 70       # real robot
  python robot/bimanual_play.py --pattern groove --bpm 80 --midi
  python robot/bimanual_play.py --midi-file song.mid --start 0 --dur 20
Patterns: alt (R/L 8ths), unison (both on quarters), groove (R 8ths + accents, L backbeat, fill), dyn (crescendo /
decrescendo, alternating), tour (every taught piece twice, alternating arms).
Ctrl-C: both arms damp 1.5 s, then motors off. --midi: DED-70 hits matched to the planned ones (late / missed /
double).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "robot"))
import sim2real as s2  # noqa: E402
from arm_bringup import KD, KD_DAMP, KP, TAU_PEAK, Arm  # noqa: E402
import kit_teach as kt  # noqa: E402

HZ = 200
SIDES = ("right", "left")
GM = {35: None, 36: None, 37: "snare", 38: "snare", 40: "snare", 42: "hihat", 44: "hihat", 46: "hihat",
      48: "tom1", 50: "tom1", 45: "tom2", 47: "tom2", 41: "tom3", 43: "tom3", 49: "crash", 55: "crash", 57: "crash",
      51: "ride", 53: "ride", 59: "ride"}
_X = np.linspace(0, 1, 4001)
_S = 10 * _X ** 3 - 15 * _X ** 4 + 6 * _X ** 5


def mj(x):
    x = np.clip(x, 0, 1)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


# ------------------------------------------------------------------ score
def pattern(name, R, L, bpm, bars):
    """[(t, side, piece, vel)] from the taught pieces R (right) and L (left); t from 0."""
    e8 = 60.0 / bpm / 2
    ev = []
    if name == "alt":
        for i in range(8 * bars):
            ev.append((i * e8, SIDES[i % 2], (R if i % 2 == 0 else L)[0], 100))
    elif name == "unison":
        for i in range(4 * bars):
            ev += [(i * 2 * e8, "right", R[0], 100), (i * 2 * e8, "left", L[0], 100)]
    elif name == "dyn":
        n = 8 * bars
        for i in range(n):
            v = int(35 + 90 * (1 - abs(2 * i / (n - 1) - 1)))
            ev.append((i * e8, SIDES[i % 2], (R if i % 2 == 0 else L)[0], v))
    elif name == "groove":
        for b in range(bars):
            t0 = b * 8 * e8
            if b == bars - 1 and bars > 1:                       # fill: alternate through every taught piece
                for i in range(8):
                    side = SIDES[i % 2]
                    P = R if side == "right" else L
                    ev.append((t0 + i * e8, side, P[(i // 2) % len(P)], 70 + 7 * i))
                continue
            for i in range(8):
                ev.append((t0 + i * e8, "right", R[0], 115 if i % 2 == 0 else 70))
            for i in (2, 6):
                ev.append((t0 + i * e8, "left", L[0], 120))
        ev.append((bars * 8 * e8, "right", R[0], 120))
        ev.append((bars * 8 * e8, "left", L[0], 120))
    elif name == "tour":
        t = 0.0
        for k in range(max(len(R), len(L))):
            for side, P in (("right", R), ("left", L)):
                if k < len(P):
                    ev += [(t, side, P[k], 100), (t + 4 * e8, side, P[k], 100)]
                    t += 2 * e8
            t += 6 * e8
    else:
        raise SystemExit(f"unknown pattern {name}")
    return ev


def midi_events(path, taught, start, dur):
    import mido
    ev, t = [], 0.0
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and start <= t < start + dur:
            p = GM.get(msg.note)
            if p:
                ev.append((t - start, p, msg.velocity))
    out, last = [], {s: -9.0 for s in SIDES}
    for t, p, v in ev:
        who = [s for s in SIDES if p in taught[s]]
        if not who:
            continue
        s = min(who, key=lambda s: last[s])                      # the arm that is free longest
        out.append((t, s, p, v))
        last[s] = t
    skipped = len(ev) - len(out)
    if skipped:
        print(f"MIDI: {skipped} notes on pieces not taught to either arm skipped")
    return out


# ------------------------------------------------------------------ plan one arm
class Plan:
    def __init__(self, side, events, taught, a):
        self.side, self.a = side, a
        self.P = {p: np.array(taught[side][p]) for p in taught[side] if p in kt.PIECES}
        self.sign = taught[side]["up_sign"]
        for p_ in self.P:              # a loose grip lets the stick hang lower than when it was taught: aim higher
            self.P[p_][6] += self.sign * np.radians(a.contact_up)
        kf = getattr(a, f"k_free_{side}", None)
        self.k_free = a.k_free if kf is None else kf
        ev = sorted([e for e in events if e[1] == side], key=lambda e: e[0])
        self.dropped = []
        while True:                                               # drop until every gap is feasible
            self.ev = ev
            bad = self._derive()
            if bad is None:
                break
            self.dropped.append((ev[bad][0], ev[bad][2], self._why))
            ev = ev[:bad] + ev[bad + 1:]

    def t_move(self, p, q):
        return 0.0 if p == q else 0.25 + np.abs(self.P[p] - self.P[q]).max() / self.a.move_vel

    def _derive(self):
        a, ev = self.a, self.ev
        lmin, lmax, lmv = np.radians([a.lift_min, a.lift_max, a.lift_move])
        n = len(ev)
        self.L, self.td, self.ts, self.tu = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        self.ov = np.full(n, a.overshoot)
        for i, (t, _, p, v) in enumerate(ev):
            if a.dyn_overshoot:
                self.ov[i] = a.overshoot * (0.35 + 0.65 * np.clip(v / 127, 0, 1))
            ov = self.ov[i]
            gp = t - ev[i - 1][0] if i else np.inf
            if i and gp < a.min_ioi:
                self._why = f"{gp * 1000:.0f} ms after the previous hit (< --min-ioi)"
                return i
            L = lmin + (lmax - lmin) * np.clip(v / 127, 0, 1)
            if i and ev[i - 1][2] != p:
                L = max(L, lmv)
            td = min(a.t_down, 0.6 * gp)
            L = min(L, a.wrist_vel * td / 1.875 - ov)             # min-jerk peak speed = 1.875 * amplitude / T
            if L < np.radians(6):
                self._why = "no time for a lift"
                return i
            if i and ev[i - 1][2] != p:
                td = max(td, 1.875 * (L + ov) / a.wrist_vel)
            x = _X[np.argmax(_S >= L / (L + ov))]
            self.L[i], self.td[i], self.ts[i] = L, td, x * td
        self.L_end = np.radians(a.lift_move)
        for i in range(n):
            if i + 1 < n:
                hold = ev[i + 1][0] - self.ts[i + 1] - ev[i][0]          # contact -> next down start
                mv = self.t_move(ev[i][2], ev[i + 1][2])
                tu = min(a.t_up, hold - mv)
                if tu < 0.05:
                    self._why = (f"{(ev[i + 1][0] - ev[i][0]) * 1000:.0f} ms after the previous hit, "
                                 + (f"needs ~{(mv + self.ts[i + 1] + 0.05) * 1000:.0f} ms to move from "
                                    f"{ev[i][2]}" if mv else "too fast"))
                    return i + 1
            else:
                tu = a.t_up
            self.tu[i] = tu
        return None

    def build(self, t0, T, start_piece=None):
        """q(t), dq, J7 stiffness k(t), and blend (iA, iB, s) for the feedforward, on the global grid."""
        t = np.arange(int(T * HZ)) / HZ
        ev, n = self.ev, len(self.ev)
        pieces = list(self.P)
        if n == 0:
            p0 = start_piece or pieces[0]
            iA = np.full(len(t), pieces.index(p0))
            w = np.full(len(t), self.L_end)
            self.w, self.iA, self.iB, self.s = w, iA, iA.copy(), np.zeros(len(t))
            q = np.tile(self.P[p0], (len(t), 1))
            q[:, 6] += self.sign * w
            self.q, self.k = q, np.ones(len(t))
            self.contact_ticks = set()
            self.dq = np.gradient(q, 1 / HZ, axis=0)
            return
        tc = np.array([e[0] for e in ev]) + t0
        w = np.full(len(t), self.L[0])
        iA = np.full(len(t), pieces.index(ev[0][2]))
        iB, s = iA.copy(), np.zeros(len(t))
        k = np.full(len(t), self.a.grip_k)
        for i in range(n):
            ds_ = tc[i] - self.ts[i]
            m = (t >= ds_) & (t < tc[i])
            w[m] = self.L[i] + (-self.ov[i] - self.L[i]) * mj((t[m] - ds_) / self.td[i])
            Ln = self.L[i + 1] if i + 1 < n else self.L_end
            m = (t >= tc[i]) & (t < tc[i] + self.tu[i])
            w[m] = Ln * mj((t[m] - tc[i]) / self.tu[i])
            nxt = tc[i + 1] - self.ts[i + 1] if i + 1 < n else t[-1] + 1
            m = (t >= tc[i] + self.tu[i]) & (t < nxt)
            w[m] = Ln
            m = (t >= ds_) & (t < nxt)
            iA[m] = pieces.index(ev[i][2])
            iB[m], s[m] = iA[m], 0.0
            if i + 1 < n and ev[i + 1][2] != ev[i][2]:          # move during the hold window
                a0, a1 = tc[i] + self.tu[i], nxt
                m = (t >= a0) & (t < a1)
                iB[m] = pieces.index(ev[i + 1][2])
                s[m] = mj((t[m] - a0) / (a1 - a0))
            m = (t >= tc[i] - self.a.soft_lead) & (t < tc[i] + self.a.soft_win)
            k[m] = self.k_free
        Pm = np.array([self.P[p] for p in pieces])
        q = (1 - s)[:, None] * Pm[iA] + s[:, None] * Pm[iB]
        q[:, 6] += self.sign * w
        if self.a.elbow > 0:            # whip: forearm (J4) rises with the stick and drops ~lead s ahead of the wrist
            nl = int(self.a.elbow_lead * HZ)
            wl = np.r_[w[nl:], np.full(nl, w[-1])]
            q[:, 3] += np.radians(self.a.elbow) * np.clip(wl / np.radians(self.a.lift_max), 0, 1.2)
        self.contact_ticks = set(int(round(x * HZ)) for x in tc)
        self.w, self.iA, self.iB, self.s, self.k, self.q = w, iA, iB, s, k, q
        self.dq = np.gradient(q, 1 / HZ, axis=0)
        self.tc, self.pieces = tc, pieces

    def ff(self, G):
        """G[piece] = (tau7 at lift w1, w1, dtau7/dw on J7)."""
        F = np.zeros((len(self.w), 7))
        for j, p in enumerate(self.pieces if hasattr(self, "pieces") else list(self.P)):
            tau, w1, b = G[p]
            f = np.tile(tau, (len(self.w), 1))
            f[:, 6] += b * (self.w - w1)
            wt = np.where(self.iA == j, 1 - self.s, 0) + np.where(self.iB == j, self.s, 0)
            F += wt[:, None] * f
        return F

    def report(self):
        a = self.a
        print(f"{self.side}: J7 contact stiffness k {self.k_free:.2f}")
        print(f"{self.side}: {len(self.ev)} hits kept, {len(self.dropped)} dropped; pieces {list(self.P)}")
        for t, p, why in self.dropped[:8]:
            print(f"   dropped {p} at {t:.2f} s: {why}")
        if len(self.dropped) > 8:
            print(f"   ... {len(self.dropped) - 8} more")
        if self.ev:
            print(f"   lift {np.degrees(self.L.min()):.0f}..{np.degrees(self.L.max()):.0f} deg, peak wrist speed "
                  f"{np.abs(self.dq[:, 6]).max():.1f} rad/s, peak J1-J6 speed {np.abs(self.dq[:, :6]).max():.2f} rad/s")


# ------------------------------------------------------------------ robot
def gains(k):
    kp, kd = KP[:7].copy(), KD[:7].copy()
    frac = 0.08 + float(np.clip(k, 0, 1)) * 0.92
    kp[6] *= frac
    kd[6] *= np.sqrt(frac)
    return kp, kd


class Duo:
    def __init__(self, sides, log):
        self.arms = {s: Arm(kt.CAN[s], False, gripper=False) for s in sides}
        self.log = log
        for s, arm in self.arms.items():
            arm.refresh()
            q, _, _, tm, tr = arm.state()
            if any(tm[i] == 0 and tr[i] == 0 for i in range(7)):
                raise SystemExit(f"some motor on {kt.CAN[s]} does not reply")

    def q(self, s):
        return self.arms[s].state()[0][:7].copy()

    def run(self, fn, T, tag, dq_max=None):
        """fn(side, t) -> (qd, dqd, ff, kp, kd), every arm every tick for T s. Returns {side: rows of tau}."""
        rows = {s: [] for s in self.arms}
        t0 = time.monotonic()
        while True:
            t = time.monotonic() - t0
            if t > T:
                break
            for s, arm in self.arms.items():
                qd, dqd, ff, kp, kd = fn(s, t)
                arm.command(np.r_[kp, 0], np.r_[kd, 0], np.r_[qd, 0], np.r_[dqd, 0], np.r_[ff, 0])
            for s, arm in self.arms.items():
                qd, dqd, ff, kp, kd = fn(s, t)
                q, dq, tau, tm, _ = arm.state()
                rows[s].append(tau[:7].copy())
                self.log.writerow([tag, s, f"{t:.4f}", *np.round(qd, 5), *np.round(q[:7], 5), *np.round(tau[:7], 4),
                                   *np.round(ff, 4)])
                err = np.abs(q[:7] - qd)
                lim = dq_max[s] if dq_max else 3.0
                bad = (err > s2.err_limit(kp)) | (np.abs(dq[:7]) > lim) | (np.abs(tau[:7]) > 0.8 * TAU_PEAK[:7])
                if bad.any():
                    i = int(np.argmax(bad))
                    raise RuntimeError(f"safety stop, {s} J{i + 1} during {tag}: q {np.degrees(q[i]):+.1f} vs "
                                       f"target {np.degrees(qd[i]):+.1f} deg, dq {dq[i]:+.2f}, tau {tau[i]:+.2f}")
            time.sleep(max(0.0, 1.0 / HZ - (time.monotonic() - t0 - t)))
        return rows

    def move(self, A, B, T, tag, ff=None):
        z = np.zeros(7)

        def fn(s, t):
            x = mj(t / T)
            kp, kd = gains(1.0)
            return A[s] + (B[s] - A[s]) * x, z, (ff[s] if ff else z), kp, kd
        return self.run(fn, T, tag)

    def damp(self):
        for _ in range(int(1.5 * HZ)):
            for arm in self.arms.values():
                arm.command(np.zeros(8), KD_DAMP, arm.state()[0])
            time.sleep(1 / HZ)

    def off(self):
        for arm in self.arms.values():
            arm.oa.disable_all()
            arm.oa.recv_all(2000)


def lifted(plan, p, w):
    q = plan.P[p].copy()
    q[6] += plan.sign * w
    return q


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--pattern", default="alt")
    ap.add_argument("--midi-file")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--bpm", type=float, default=70)
    ap.add_argument("--bars", type=int, default=4)
    ap.add_argument("--sides", default="right,left", help="right,left | right | left")
    ap.add_argument("--lift-min", type=float, default=15, help="deg, at velocity 0")
    ap.add_argument("--lift-max", type=float, default=50, help="deg, at velocity 127 (<= 55)")
    ap.add_argument("--lift-move", type=float, default=35, help="deg: wrist lift while the arm changes piece")
    ap.add_argument("--overshoot", type=float, default=0.20, help="rad the downswing aims past the head (<= 0.35)")
    ap.add_argument("--t-down", type=float, default=0.40, help="longest downswing (s)")
    ap.add_argument("--t-up", type=float, default=0.30, help="longest upswing (s)")
    ap.add_argument("--wrist-vel", type=float, default=7.0, help="peak planned J7 speed (rad/s, <= 9)")
    ap.add_argument("--move-vel", type=float, default=1.0, help="peak J1-J6 speed between pieces (rad/s, <= 1.5)")
    ap.add_argument("--min-ioi", type=float, default=0.22, help="shortest time between two hits of one arm (s)")
    ap.add_argument("--k-free", type=float, default=0.15, help="J7 stiffness around contact")
    ap.add_argument("--k-free-right", type=float, help="J7 stiffness around contact, right arm only (default --k-free)")
    ap.add_argument("--k-free-left", type=float, help="J7 stiffness around contact, left arm only (default --k-free)")
    ap.add_argument("--free-win", type=float, default=0.0,
                    help="free stroke: after contact J7 follows its own angle (damping only) until the rebound's apex, "
                         "at most this many s (0 = off, the E4-era behaviour; try 0.25)")
    ap.add_argument("--catch", type=float, default=0.08, help="s for the plan to take over again after the apex")
    ap.add_argument("--arm-k", type=float, default=1.0, help="J1-J6 stiffness while playing (x gains; loose arm 0.3-0.5)")
    ap.add_argument("--grip-k", type=float, default=1.0, help="J7 stiffness away from contact (loose grip 0.3-0.6)")
    ap.add_argument("--dyn-overshoot", action="store_true",
                    help="louder notes aim further past the head (overshoot x 0.35..1 by velocity): audible accents")
    ap.add_argument("--free-kd", type=float, default=0.5, help="J7 damping x this during the free window")
    ap.add_argument("--elbow", type=float, default=0.0,
                    help="deg the forearm (J4) rises with a full lift and drops ahead of the wrist (whip; 0..12)")
    ap.add_argument("--elbow-lead", type=float, default=0.06, help="s the forearm leads the wrist")
    ap.add_argument("--contact-up", type=float, default=0.0,
                    help="deg: every taught contact angle is raised by this much (loose V11.2 grip: the stick hangs "
                         "lower than when taught, hits come early)")
    ap.add_argument("--pieces", help="use only these taught pieces, e.g. tom3,snare (gravity sweep included)")
    ap.add_argument("--soft-lead", type=float, default=0.04)
    ap.add_argument("--soft-win", type=float, default=0.03)
    ap.add_argument("--move-time", type=float, default=6.0, help="rest -> start pose (s)")
    ap.add_argument("--lead-in", type=float, default=1.5, help="s between the start pose and the first hit")
    ap.add_argument("--midi", action="store_true", help="record the DED-70 and match its hits to the plan")
    ap.add_argument("--dry", action="store_true", help="plan + plot only, no robot")
    ap.add_argument("--check", action="store_true", help="read the arms (motors off), run the guard, stop")
    ap.add_argument("--guard", choices=["block", "warn", "off"], default="block",
                    help="twin collision check of every path before the motors are enabled (robot/twin_guard.py): "
                         "block = refuse a path through the armour / the other arm")
    ap.add_argument("--taught-file", help="poses file (default robot/kit_teach.py's data/robot/kit_taught.json; "
                    "robot/kit_probe.py writes data/robot/kit_probed.json)")
    a = ap.parse_args()
    if not (0 <= a.elbow <= 12 and 0 <= a.free_win <= 0.35 and 0 <= a.free_kd <= 2 and 0.25 <= a.arm_k <= 1
            and 0.2 <= a.grip_k <= 1 and 0.02 <= a.catch <= 0.3):
        ap.error("--elbow 0..12 deg, --free-win 0..0.35 s, --free-kd 0..2, --arm-k 0.25..1, --grip-k 0.2..1, "
                 "--catch 0.02..0.3")
    if not (a.lift_max <= 55 and a.overshoot <= 0.35 and a.wrist_vel <= 9 and a.move_vel <= 1.5 and a.min_ioi >= 0.15):
        ap.error("a limit is above the allowed maximum (lift 55, overshoot 0.35, wrist-vel 9, move-vel 1.5, "
                 "min-ioi >= 0.15)")
    sides = a.sides.split(",")
    taught = json.loads(Path(a.taught_file).read_text()) if a.taught_file else kt.load()
    if a.pieces:
        keep = set(a.pieces.split(","))
        taught = {s: {k: v for k, v in S.items() if k not in kt.PIECES or k in keep} for s, S in taught.items()}
    for s in sides:
        if "up_sign" not in taught.get(s, {}) or not any(p in taught[s] for p in kt.PIECES):
            raise SystemExit(f"{s}: teach at least one piece and `up` first (robot/kit_teach.py {s} <piece> / up)")
    R = [p for p in kt.PIECES if p in taught.get("right", {})]
    L = [p for p in kt.PIECES if p in taught.get("left", {})]
    if a.midi_file:
        ev = midi_events(a.midi_file, {s: [p for p in kt.PIECES if p in taught.get(s, {})] for s in SIDES},
                         a.start, a.dur)
    else:
        ev = pattern(a.pattern, R or L, L or R, a.bpm, a.bars)
    ev = [e for e in ev if e[1] in sides]
    plans = {s: Plan(s, ev, taught, a) for s in sides}
    T = a.lead_in + max([e[0] for e in ev] + [0]) + a.t_up + 1.0
    for s, p in plans.items():
        p.build(a.lead_in, T)
        p.report()
    first = {s: (p.ev[0][2] if p.ev else list(p.P)[0]) for s, p in plans.items()}
    if a.dry:
        return dry_plot(plans, a)

    OUT = s2.OUT
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_bimanual_play.csv"
    f = open(path, "w", newline="")
    log = csv.writer(f)
    log.writerow(["phase", "side", "t"] + [f"{x}{i}" for x in ("qd", "q", "tau", "ff") for i in range(1, 8)])
    duo = Duo(sides, log)
    rest = {s: duo.q(s) for s in sides}
    start = {s: plans[s].q[0] for s in sides}
    for s in sides:
        far = np.degrees(np.abs(rest[s] - start[s])).max()
        print(f"{s}: largest joint move rest -> start {far:.0f} deg")
        if far > 100:
            raise SystemExit(f"{s}: rest pose more than 100 deg from the start pose")
    dq_max = {s: 3.0 + 1.5 * np.abs(plans[s].dq).max() for s in sides}
    import side_path as sp_
    ready = {s: np.array(taught[s]["ready"]) if "ready" in taught[s] else None for s in sides}
    on_piece = {s: np.degrees(np.abs(rest[s] - plans[s].P[first[s]])).max() < 6 for s in sides}

    def go_route():
        W = {}
        for s in sides:       # hanging -> (side path) -> taught ready pose -> approach the first piece
            if on_piece[s]:   # the stick already rests on the first piece: lift the wrist where it is
                W[s] = [rest[s], start[s]]
            elif ready[s] is None:
                W[s] = sp_.approach(rest[s], plans[s].P[first[s]], start[s], s, plans[s].sign)
            else:
                W[s] = (sp_.to_ready(rest[s], ready[s], s)
                        + sp_.approach(ready[s], plans[s].P[first[s]], start[s], s, plans[s].sign)[1:])
        nW = max(len(w) for w in W.values())
        return {s: w + [w[-1]] * (nW - len(w)) for s, w in W.items()}

    last = {s: (plans[s].ev[-1][2] if plans[s].ev else first[s]) for s in sides}

    def back_route(cur):
        W = {}
        for s in sides:
            if on_piece[s] and last[s] == first[s]:
                W[s] = [cur[s], rest[s]]
            elif ready[s] is None:
                W[s] = sp_.retreat(cur[s], plans[s].P[last[s]], rest[s], s, plans[s].sign)
            else:
                W[s] = (sp_.retreat(cur[s], plans[s].P[last[s]], ready[s], s, plans[s].sign)
                        + sp_.from_ready(ready[s], rest[s], s)[1:])
        nW = max(len(w) for w in W.values())
        return {s: w + [w[-1]] * (nW - len(w)) for s, w in W.items()}

    if a.guard != "off":     # replay every path in the twin (CAD armour + kit) before any motor is enabled
        import twin_guard as tg
        g = tg.Guard()
        g.baseline({s: rest[s] for s in sides})       # the arms really hang there now
        print(f"guard: twin with {g.layout.name}, J7 offsets {[round(np.degrees(v)) for v in g.off.values()]} deg")
        w1 = np.radians(a.lift_move)
        ok = tg.report(g.check_path(go_route(), "go"), "go route")
        GS = {s: [start[s]] + [lifted(plans[s], p, w) for p in plans[s].P for w in (w1, w1 / 2)] for s in sides}
        nG = max(len(v) for v in GS.values())
        ok &= tg.report(g.check_path({s: v + [v[-1]] * (nG - len(v)) for s, v in GS.items()}, "gsweep"),
                        "gravity sweep")
        ok &= tg.report(g.check_traj({s: plans[s].q for s in sides}), "playing")
        ok &= tg.report(g.check_path(back_route({s: plans[s].q[-1] for s in sides}), "back"), "back route")
        if not ok and a.guard == "block":
            raise SystemExit("guard: a path goes through the armour / the other arm -> not running "
                             "(fix the poses, or --guard warn if the twin is known to be wrong here)")
    if a.check:
        raise SystemExit("--check: paths checked, motors were not enabled")
    midi = s2.start_midi() if a.midi else None
    z = np.zeros(7)
    for arm in duo.arms.values():
        arm.oa.enable_all()
    time.sleep(0.1)
    for arm in duo.arms.values():
        arm.oa.recv_all(2000)
    t_play = None
    try:
        kp1, kd1 = gains(1.0)
        duo.run(lambda s, t: (rest[s], z, z, kp1 * 0.3, kd1), 1.5, "ramp")
        # out to the side first (armour skirt), stick nearly level, arrive outside the piece, swing in, then lift
        for s in sides:
            if on_piece[s]:
                print(f"{s}: starts resting on {first[s]} -> lifts in place")
        W = go_route()
        nW = len(W[sides[0]])
        for k in range(nW - 1):
            T_ = max(max(sp_.durations(W[s])[k] for s in sides), a.move_time / 4)
            duo.move({s: W[s][k] for s in sides}, {s: W[s][k + 1] for s in sides}, T_, "go")
        # gravity: every piece of every arm at two lifts (stiff), the measured torque = what holding it needs
        w1, w2 = np.radians(a.lift_move), np.radians(a.lift_move) / 2
        steps = {s: [(p, w) for p in plans[s].P for w in (w1, w2)] for s in sides}
        meas = {s: {} for s in sides}
        cur = dict(start)
        for k in range(max(len(v) for v in steps.values())):
            tgt = {s: (lifted(plans[s], *steps[s][k]) if k < len(steps[s]) else cur[s]) for s in sides}
            duo.move(cur, tgt, 1.0, "gsweep")
            rows = duo.run(lambda s, t: (tgt[s], z, z, kp1, kd1), 1.0, "gsweep")
            for s in sides:
                if k < len(steps[s]):
                    meas[s][steps[s][k]] = np.mean(rows[s][len(rows[s]) // 2:], axis=0)
            cur = tgt
        G, FF = {}, {}
        for s in sides:
            G[s] = {}
            for p in plans[s].P:
                t1, t2 = meas[s][(p, w1)], meas[s][(p, w2)]
                G[s][p] = (t1, w1, (t1[6] - t2[6]) / (w1 - w2))
                print(f"{s} {p}: hold tau J1-J7 {np.round(t1, 2)}, J7 slope {G[s][p][2]:+.2f} N·m/rad")
            FF[s] = plans[s].ff(G[s])
        duo.move(cur, start, 1.0, "gsweep", ff={s: FF[s][0] for s in sides})
        print(f"playing {sum(len(p.ev) for p in plans.values())} hits, {T:.1f} s")
        n = len(plans[sides[0]].q)
        t_play = midi[1]() if midi else None

        # free stroke: from the planned contact J7 follows its own angle (damping only) until the stick's rebound
        # stops rising (apex) or --free-win s; then the plan resumes from there (offset decays in --catch s)
        st = {s: {"free_from": None, "rel": (0, 0.0), "cache": (-1, None), "n_free": [], "apex": []} for s in sides}

        def play(s, t):
            i = min(int(t * HZ), n - 1)
            S, P = st[s], plans[s]
            if S["cache"][0] == i:
                return S["cache"][1]
            kp, kd = gains(P.k[i])
            kp[:6] *= a.arm_k
            kd[:6] *= np.sqrt(a.arm_k)
            qd, dqd = P.q[i].copy(), P.dq[i].copy()
            if a.free_win > 0:
                if i in P.contact_ticks:
                    S["free_from"] = i
                if S["free_from"] is not None:
                    q, dq = duo.arms[s].state()[:2]
                    el = (i - S["free_from"]) / HZ
                    rising = P.sign * dq[6] > 0.3
                    if el < 0.03 or (rising and el < a.free_win):
                        qd[6], dqd[6] = q[6], 0.0
                        kp[6], kd[6] = 0.0, KD[6] * a.free_kd
                    else:
                        S["rel"] = (i, q[6] - P.q[i, 6])
                        S["n_free"].append(el)
                        S["apex"].append(np.degrees(P.sign * (q[6] - P.P[P.ev[0][2]][6])) if P.ev else 0)
                        S["free_from"] = None
                r0, off = S["rel"]
                if S["free_from"] is None and off and i - r0 < 4 * a.catch * HZ:
                    qd[6] += off * np.exp(-(i - r0) / (a.catch * HZ))
            out = (qd, dqd, FF[s][i], kp, kd)
            S["cache"] = (i, out)
            return out
        duo.run(play, n / HZ, "play", dq_max)
        for s in sides:
            if st[s]["n_free"]:
                print(f"{s}: free rebound {np.mean(st[s]['n_free']) * 1000:.0f} ms on average "
                      f"(max {max(st[s]['n_free']) * 1000:.0f}), released at {np.mean(st[s]['apex']):.0f} deg above contact")
        cur = {s: duo.q(s) for s in sides}
        W = back_route(cur)
        nW = len(W[sides[0]])
        for k in range(nW - 1):
            T_ = max(max(sp_.durations(W[s])[k] for s in sides), a.move_time / 4)
            duo.move({s: W[s][k] for s in sides}, {s: W[s][k + 1] for s in sides}, T_, "back")
        duo.run(lambda s, t: (rest[s], z, z, kp1 * 0.3, kd1), 1.0, "release")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n!! {e or 'Ctrl-C'} -> both arms damp 1.5 s (support them), then motors off")
        duo.damp()
    finally:
        duo.off()
        f.close()
        print(f"motors disabled\nlog: {path}")
    if midi and t_play is not None:
        score(midi, plans, t_play, a.lead_in, path)


def score(midi, plans, t_play, lead, log_path=None):
    q, _, stream = midi
    time.sleep(0.3)
    stream.close()
    hits = []
    while not q.empty():
        item = q.get()
        if item[0] == "midi" and item[2] == "note_on" and item[4] > 0:
            hits.append((item[1] - t_play, item[3], item[4]))
    plan = sorted((tc, s, p) for s, P in plans.items() for tc, p in zip(P.tc, [e[2] for e in P.ev]))
    used, lat, miss, dbl, per = set(), [], 0, 0, []
    for tc, s, p in plan:
        c = [i for i, (t, *_) in enumerate(hits) if i not in used and -0.10 < t - tc < 0.20]
        if not c:
            miss += 1
            continue
        i = c[0]
        used.add(i)
        lat.append(hits[i][0] - tc)
        dbl += sum(1 for j, (t, *_) in enumerate(hits) if j not in used and 0.02 < t - hits[i][0] < 0.15)
        per.append({"side": s, "piece": p, "t_plan": round(float(tc), 4), "latency_ms": round((hits[i][0] - tc) * 1000, 1),
                    "note": int(hits[i][1]), "vel": int(hits[i][2]),
                    "extra_within_150ms": [{"dt_ms": round((t - hits[i][0]) * 1000, 1), "note": int(n_), "vel": int(v_)}
                                           for j, (t, n_, v_) in enumerate(hits)
                                           if j not in used and 0.02 < t - hits[i][0] < 0.15]})
    if log_path is not None:
        out = Path(str(log_path).replace(".csv", "_midi.json"))
        out.write_text(json.dumps({"k_free": {s_: P.k_free for s_, P in plans.items()}, "hits": per,
                                   "all_notes": [[round(t, 4), int(n_), int(v_)] for t, n_, v_ in hits]}, indent=1))
        for s_ in plans:
            H = [h for h in per if h["side"] == s_]
            if H:
                print(f"  {s_} (k {plans[s_].k_free:.2f}): {len(H)} matched, velocity mean {np.mean([h['vel'] for h in H]):.0f} "
                      f"(min {min(h['vel'] for h in H)}, max {max(h['vel'] for h in H)}), "
                      f"hits followed by a double {sum(1 for h in H if h['extra_within_150ms'])}")
        print("  per-hit MIDI:", out)
    print(f"\nDED-70: {len(hits)} notes for {len(plan)} planned hits: matched {len(lat)}, missed {miss}, "
          f"extra within 150 ms (double) {dbl}, unmatched {len(hits) - len(used)}; latency median "
          f"{np.median(lat) * 1000 if lat else float('nan'):+.0f} ms, spread (p90-p10) "
          f"{(np.percentile(lat, 90) - np.percentile(lat, 10)) * 1000 if len(lat) > 2 else float('nan'):.0f} ms")


def dry_plot(plans, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(plans), 1, figsize=(11, 2.6 * len(plans)), sharex=True, squeeze=False)
    for (s, P), x in zip(plans.items(), ax[:, 0]):
        t = np.arange(len(P.w)) / HZ
        x.plot(t, np.degrees(P.w), color="#2a78d6", lw=1.5, label="wrist lift (deg, < 0 = aimed past the head)")
        x.fill_between(t, -15, 60, where=P.k < 1, color="#eb6834", alpha=0.3, lw=0, label="J7 soft")
        if P.ev:
            for tc, e in zip(P.tc, P.ev):
                x.text(tc, 58, e[2], fontsize=7, ha="center", va="top", color="#555")
        mv = P.s > 0
        x.fill_between(t, -15, 60, where=mv, color="#3a9e5f", alpha=0.15, lw=0, label="moving to the next piece")
        x.axhline(0, color="#888", lw=0.8)
        x.set_ylabel(f"{s}")
        x.set_ylim(-15, 60)
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[-1, 0].set_xlabel("time (s)")
    out = s2.OUT / "bimanual_play_dry.png"
    s2.OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print("plot:", out)


if __name__ == "__main__":
    main()
