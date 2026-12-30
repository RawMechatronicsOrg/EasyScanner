"""Frames the board gives no pose of, by the tracker that went on without it (../boardless, `easyscanner-host --boardless`).

Its poses stand on its own map, a little off from the board as it is solved here, and drifting. Where a frame has both,
the step from the one to the other is known; between such frames it is interpolated, past the last of them carried on.
How good that is, is measured on stretches of such frames kept back. Not good enough, or not to be measured: no frame is
added, and the report says why. Of a pair each phone has a tracker and a map of its own; both are judged so, and what is left of
them is one pose of the two.
"""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from camera import rotation
from shared.film import objects
from shared.space import ortho

SURE = 1.0  # mm: what the tracker may think it is off by
NEAR = 15  # frames on each side the step is taken from
GOOD, WORST = 0.8, 1.5  # mm at the median and in 95 of 100, on stretches kept back. 0.59 and 0.91 gave a cloud as good as the board's
APART = 1.0  # s: a shorter stretch kept back says nothing
FEWEST = 40  # frames with the board and the tracker's own pose


class Told:
    """The tracker's poses by the frames' times, in the engine's board frame, from the logs of one run or several; when the
    board was in doubt: (from, to), ns; where a new map begins. After a loss it goes on in a part of the way of its own: that
    counts once it is laid on the map, by where it was laid, and a part that never was does not."""

    def __init__(self, paths, board_height):
        self.at, self.doubt, self.anew = {}, [], []
        self.laid = set()  # the times of parts begun anew after a loss: how well they were laid on the map no stretch kept back tells
        for path in paths:
            base, first, events, parts = None, None, [], {}
            for r in objects(path):
                if "event" in r:
                    if "turned by hand" in r["event"]:
                        events.append((r.get("since_ns"), r["t_s"]))
                    elif r["event"] == "joined":
                        A, b = np.array(r["r"], float), np.array(r["t"], float)      # X_map = A X_part + b
                        for ts, R, t, px in parts.pop(r["part"], []):
                            self.at[ts] = R @ A.T, t - R @ A.T @ b, px
                            self.laid.add(ts)
                    elif "given up" in r["event"]:
                        parts.clear()
                elif "r" in r:
                    base, first = r["ts_ns"] - r["t_s"] * 1e9, first or r["ts_ns"]
                    # while it learns, and where it was lost, it only repeats the board's pose: that says nothing of its map
                    if (r["sure_mm"] or 9) > SURE:
                        continue
                    if r["pose"] == "map":
                        self.at[r["ts_ns"]] = r["r"], r["t"], r["px"] or 9.0
                    elif r["pose"] == "apart":
                        parts.setdefault(r["part"], []).append((r["ts_ns"], np.array(r["r"], float), np.array(r["t"], float), r["px"] or 9.0))
            if first:
                # nobody knows since when: since the run began
                self.doubt += [(first - 1 if s is None else s, base + t * 1e9) for s, t in events]
                self.anew += [first, *(base + t * 1e9 for _, t in events)]
        self.turn, self.up = np.diag([1.0, -1, -1]), np.array([0, board_height, 0])

    def poses(self, ts):
        """(which of the times have one, R, t, px)"""
        has = np.array([int(v) in self.at for v in ts], bool)
        got = [self.at[int(v)] for v in np.asarray(ts)[has]]
        R = np.array([g[0] for g in got], float).reshape(-1, 3, 3)
        t = np.array([g[1] for g in got], float).reshape(-1, 3)
        return has, R @ self.turn, t + R @ self.up, np.array([g[2] for g in got], float)

    def doubted(self, ts):
        # t_s is rounded
        return np.any([(ts > a) & (ts < b + 1e6) for a, b in self.doubt], axis=0) if self.doubt else np.zeros(len(ts), bool)

    def stretch(self, ts):
        """Which map each time is of: a run has its own, and another after the board was turned by hand."""
        return np.searchsorted(np.sort(self.anew), ts, side="right")


def _steps(R, t, Rm, tm, mid):
    """From the map's world to the board's for frames with both poses: (n, 6) turn and shift about `mid`."""
    A = np.einsum("nji,njk->nik", R, Rm)
    b = np.einsum("nji,nj->ni", R, tm - t)
    return np.c_[[cv2.Rodrigues(a)[0].ravel() for a in A], A @ mid + b - mid]


def _between(ts, part, to, to_part, step, before=False):
    """The step at the times `to` from the frames at `ts`: the medians of the nearest on either side, in between by time
    (`before`: only of those before it). -> steps, and whether each had both sides"""
    out, both = np.full((len(to), 6), np.nan), np.zeros(len(to), bool)
    for i, (x, p) in enumerate(zip(to, to_part)):
        k = np.where(part == p)[0]
        n = np.searchsorted(ts[k], x)
        sides = [s for s in (k[max(n - NEAR, 0):n], k[n:n + NEAR][:0 if before else NEAR]) if len(s) >= 5]
        if not sides:
            continue
        at, v = [np.median(ts[s]) for s in sides], [np.median(step[s], 0) for s in sides]
        a = 0.0 if len(v) == 1 else np.clip((x - at[0]) / max(at[1] - at[0], 1), 0, 1)
        out[i], both[i] = (1 - a) * v[0] + a * v[-1], len(v) == 2
    return out, both


def _moved(Rm, tm, step, mid):
    """The map's poses in the board's world."""
    A = rotation(step[:, :3])
    b = step[:, 3:] + mid - A @ mid
    R = np.einsum("nij,nkj->nik", Rm, A)
    return R, tm - np.einsum("nij,nj->ni", R, b)


def fill(cap, told, frame, R, t, solid, mid, report, doubt=False):
    """Poses for the capture's frames without a solid one. `frame`, R, t: those the board gave one of, `solid`: whether it
    is good enough for the laser. `mid`: a place on the board, mm; `doubt`: frames in which somebody else says the board may have
    been moved. -> (frames, R, t, px) to put in their place"""
    ts = cap.ts.astype(float)
    has, Rm, tm, px = told.poses(cap.ts)
    m = np.full(len(ts), -1)
    m[has] = np.arange(has.sum())
    part = told.stretch(ts)
    by = np.full(len(ts), -1)
    by[frame[solid]] = np.where(solid)[0]
    doubt = told.doubted(ts) | doubt
    both, want = np.where((by >= 0) & has & ~doubt)[0], np.where((by < 0) & has & ~doubt)[0]
    report.update(without_board=0, board_in_doubt=int(doubt.sum()))
    none = np.zeros(0, int), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0)
    if not len(want):
        return none
    if len(both) < FEWEST:
        report.update(without_board_why=f"the board is seen in {len(both)} frames the tracker went without it: too few to judge it by")
        return none
    step = _steps(R[by[both]], t[by[both]], Rm[m[both]], tm[m[both]], mid)
    # stretches as long as the longest gap are kept back, or, where the board is not seen for so long, a third of the time it is
    # (from one sight of the board to the next: a frame the tracker is not sure in ends no gap)
    edge = np.r_[0, np.where(np.diff(np.searchsorted(both, want)) > 0)[0] + 1, len(want)]
    gap = max(ts[want[b - 1]] - ts[want[a]] for a, b in zip(edge[:-1], edge[1:])) / 1e9
    seen = np.r_[0, np.cumsum(np.minimum(np.diff(ts[both]) / 1e9, 0.5))]
    long = float(min(max(gap, APART), seen[-1] / 3))
    back = (seen // long).astype(int) % 2 == 1
    s, inside = _between(ts[both], part[both], ts[want], part[want], step)
    take = np.zeros(len(want), bool)
    for name, before, of in (("", False, inside), ("_open", True, ~inside)):  # a gap the board ends, and one it does not
        of = of & np.isfinite(s[:, 0])
        if not of.any():
            continue
        guess, two = _between(ts[both][~back], part[both][~back], ts[both][back], part[both][back], step[~back], before)
        ok = np.isfinite(guess[:, 0]) & (two | before)
        if ok.sum() < 10:
            report.update({f"without_board{name}_why": "no stretch with the board to judge the tracker by"})
            continue
        d = guess[ok] - step[back][ok]
        # over a thing 200 mm across: the shift, and what the turn moves its far side by
        off = np.linalg.norm(d[:, 3:], axis=1) + 100 * np.linalg.norm(d[:, :3], axis=1)
        report.update({f"without_board{name}_kept_back_mm": [float(np.median(off)), float(np.percentile(off, 95))]})
        if np.median(off) <= GOOD and np.percentile(off, 95) <= WORST:
            take |= of
    report.update(without_board_kept_back_s=round(long, 1), without_board_longest_s=round(float(gap), 1), without_board=int(take.sum()))
    want, s = want[take], s[take]
    report.update(without_board_in_parts=sum(int(v) in told.laid for v in cap.ts[want]))
    Rn, tn = _moved(Rm[m[want]], tm[m[want]], s, mid)
    return want, Rn, tn, px[m[want]]


def fill_all(cap, told, poses, mid, report):
    """`fill` for a capture of one phone or two. `told`: a Told, or None, for each phone; `poses`: the board's. Of a pair a flash
    has one pose, from both trackers where both have one and they agree."""
    if len(told) == 1:
        return fill(cap, told[0], poses.frame, poses.R, poses.t, poses.solid(), mid, report)
    flash, solid, rig = np.unique(cap.flash, return_inverse=True)[1].ravel(), poses.solid(), poses.placed()
    G, of = flash.max() + 1, [np.where(cap.phone == k)[0] for k in (0, 1)]
    doubt = np.zeros(G, bool)
    for k, i in enumerate(of):
        if told[k]:
            doubt[flash[i]] |= told[k].doubted(cap.own[i].astype(float))
    # the rig's pose of every flash by each tracker: its turn, where it has the place `mid`, px; and what each is worth
    A, x, px, w, each = np.zeros((2, G, 3, 3)), np.full((2, G, 3), np.nan), np.zeros((2, G)), np.zeros((2, G)), {}
    for k, i in enumerate(of):
        if not told[k]:
            continue
        mine, r = poses.phone == k, {}
        f, R, t, p = fill(SimpleNamespace(ts=cap.own[i]), told[k], np.searchsorted(i, poses.frame[mine]), poses.R[mine], poses.t[mine], solid[mine], mid, r, doubt[flash[i]])
        each["ab"[k]] = r
        if len(f):
            g = flash[i[f]]
            R, t = rig.whole(np.full(len(f), k), R, t)
            A[k, g], x[k, g], px[k, g] = R, R @ mid + t, p
            w[k, g] = 1 / max(max(v[0] for q, v in r.items() if q.endswith("_mm")), 0.05) ** 2  # by how well it did on what was kept back
    # further apart than both can be wrong, measured as in `fill`: one of them is, or it was no one flash
    w[:, np.linalg.norm(x[0] - x[1], axis=1) + 100 * np.linalg.norm(A[0] - A[1], axis=(1, 2)) / 2**0.5 > 2 * WORST] = 0
    all_, has = w.sum(0), w.any(0)
    w[:, has] /= all_[has]
    f = np.where(has[flash])[0]
    R = np.array([ortho(a) for a in np.einsum("kg,kgij->gij", w[:, has], A[:, has])]).reshape(-1, 3, 3)
    t = np.einsum("kg,kgi->gi", w[:, has], np.nan_to_num(x[:, has])) - R @ mid
    at = np.cumsum(has)[flash[f]] - 1
    R, t = rig.camera(cap.phone[f], R[at], t[at])
    used = [r for r in each.values() if r["without_board"]] or list(each.values())
    report.update({q: max(r[q] for r in used if q in r) for q in dict.fromkeys(q for r in used for q in r)})
    report.update(without_board=len(f), without_board_by_phone={k: r["without_board"] for k, r in each.items()})
    return f, R, t, (w * px).sum(0)[flash[f]]


def find(capture, given=None):
    """The tracker's log of a capture: `given`, or the live run's own beside it."""
    p = Path(given) if given else Path(f"{capture}.engine") / "boardless.jsonl"
    if given and not p.exists():
        raise SystemExit(f"{p}: no such file")
    return p if p.exists() else None
