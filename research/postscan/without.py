"""Frames the board gives no pose of, by the tracker that went on without it (../boardless, `easyscanner-host --boardless`).

Its poses stand on its own map, a little off from the board as it is solved here, and drifting. Where a frame has both,
the step from the one to the other is known; between such frames it is interpolated. How good that is, is measured on
stretches of such frames kept back, as long as the gaps to be filled. Not good enough: no frame is added.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from camera import rotation

SURE = 1.0  # mm: what the tracker may think it is off by
NEAR = 15  # frames on each side the step is taken from
GOOD = 0.6  # mm at the median, on stretches kept back
APART = 1.0  # s without the board that make a gap


class Told:
    """The tracker's poses by the frames' times, in the engine's board frame, from the logs of one run or several; when the
    board was in doubt: (from, to), ns; where a new map begins."""

    def __init__(self, paths, board_height):
        self.at, self.doubt, self.anew = {}, [], []
        for path in paths:
            base, first, events = None, None, []
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if "event" in r:
                    if "turned by hand" in r["event"]:
                        events.append((r.get("since_ns"), r["t_s"]))
                elif "r" in r:
                    base, first = r["ts_ns"] - r["t_s"] * 1e9, first or r["ts_ns"]
                    if r["pose"] == "board" or (r["sure_mm"] or 9) <= SURE:
                        self.at[r["ts_ns"]] = r["r"], r["t"], r["px"] or 9.0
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
        return np.any([(ts > a) & (ts < b) for a, b in self.doubt], axis=0) if self.doubt else np.zeros(len(ts), bool)

    def stretch(self, ts):
        """Which map each time is of: a run has its own, and another after the board was turned by hand."""
        return np.searchsorted(np.sort(self.anew), ts, side="right")


def _steps(R, t, Rm, tm, mid):
    """From the map's world to the board's for frames with both poses: (n, 6) turn and shift about `mid`."""
    A = np.einsum("nji,njk->nik", R, Rm)
    b = np.einsum("nji,nj->ni", R, tm - t)
    return np.c_[[cv2.Rodrigues(a)[0].ravel() for a in A], A @ mid + b - mid]


def _between(ts, part, to, to_part, step):
    """The step at the times `to` from the frames at `ts`: the medians of the nearest on either side, in between by time."""
    out = np.full((len(to), 6), np.nan)
    for i, (x, p) in enumerate(zip(to, to_part)):
        k = np.where(part == p)[0]
        if len(k) < NEAR:
            continue
        n = np.searchsorted(ts[k], x)
        sides = [s for s in (k[max(n - NEAR, 0):n], k[n:n + NEAR]) if len(s) >= 5]
        if not sides:
            continue
        at, v = [np.median(ts[s]) for s in sides], [np.median(step[s], 0) for s in sides]
        a = 0.0 if len(v) == 1 else np.clip((x - at[0]) / max(at[1] - at[0], 1), 0, 1)
        out[i] = (1 - a) * v[0] + a * v[-1]
    return out


def _moved(Rm, tm, step, mid):
    """The map's poses in the board's world."""
    A = rotation(step[:, :3])
    b = step[:, 3:] + mid - A @ mid
    R = np.einsum("nij,nkj->nik", Rm, A)
    return R, tm - np.einsum("nij,nj->ni", R, b)


def fill(cap, told, frame, R, t, solid, mid, report):
    """Poses for the capture's frames without a solid one. `frame`, R, t: those the board gave one of, `solid`: whether it
    is good enough for the laser. `mid`: a place on the board, mm. -> (frames, R, t, px) to put in their place"""
    ts = cap.ts.astype(float)
    has, Rm, tm, px = told.poses(cap.ts)
    m = np.full(len(ts), -1)
    m[has] = np.arange(has.sum())
    part = told.stretch(ts)
    by = np.full(len(ts), -1)
    by[frame[solid]] = np.where(solid)[0]
    both = np.where((by >= 0) & has)[0]
    want = np.where((by < 0) & has & ~told.doubted(ts))[0]
    report.update(without_board=0, board_in_doubt=int(told.doubted(ts).sum()))
    none = np.zeros(0, int), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0)
    if len(both) < 100 or not len(want):
        return none
    step = _steps(R[by[both]], t[by[both]], Rm[m[both]], tm[m[both]], mid)
    # as long as the gaps are, so long are the stretches kept back; half of the time is left
    edge = np.r_[0, np.where(np.diff(want) > 1)[0] + 1, len(want)]
    gaps = np.array([ts[want[b - 1]] - ts[want[a]] for a, b in zip(edge[:-1], edge[1:])]) / 1e9
    long = float(np.clip(np.max(gaps), APART, 30))
    back = ((ts[both] - ts[0]) / 1e9 // long).astype(int) % 2 == 1
    guess = _between(ts[both][~back], part[both][~back], ts[both][back], part[both][back], step[~back])
    ok = np.isfinite(guess[:, 0])
    if not ok.any():
        return none
    d = guess[ok] - step[back][ok]
    # over a thing 200 mm across: the shift, and what the turn moves its far side by
    off = np.linalg.norm(d[:, 3:], axis=1) + 100 * np.linalg.norm(d[:, :3], axis=1)
    report.update(without_board_kept_back_mm=[float(np.median(off)), float(np.percentile(off, 95))], without_board_kept_back_s=round(long, 1))
    if np.median(off) > GOOD:
        return none
    s = _between(ts[both], part[both], ts[want], part[want], step)
    ok = np.isfinite(s[:, 0])
    want, s = want[ok], s[ok]
    Rn, tn = _moved(Rm[m[want]], tm[m[want]], s, mid)
    report.update(without_board=len(want))
    return want, Rn, tn, px[m[want]]


def find(capture, given=None):
    """The tracker's log of a capture: `given`, or the live run's own beside it."""
    p = Path(given) if given else Path(f"{capture}.engine") / "boardless.jsonl"
    if given and not p.exists():
        raise SystemExit(f"{p}: no such file")
    return p if p.exists() else None
