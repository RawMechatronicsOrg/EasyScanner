"""The camera's pose in every frame, from the printed board as it really lies.

A plain fit to the flat print is wrong by what the sheet is bent. Here each corner's real place is an unknown along
with every pose (and the lens, where frames kept back say that is better). World: the engine's board frame, mm, z up.
"""

from functools import lru_cache

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

import camera  # noqa: F401  (it puts research/ on the path)
import pair
import without
from shared import charuco

GOOD = 1.2  # px: a corner further off is no crossing (the object's edge, a shadow)

_detector = lru_cache(charuco.Board.detector)


def corners(im, board):
    """(numbers, pixels, sharpness) of the board's crossings in a picture, or None."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    got = charuco.corners(g, _detector(board))
    if got is None:
        return None
    ids, r = got
    steep = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8)
    sharp = [np.percentile(steep[b0:b0 + 19, a:a + 19], 98) / max(float(np.ptp(np.percentile(g[b0:b0 + 19, a:a + 19], [5, 95]))), 8)
             for a, b0 in np.maximum(r.astype(int) - 9, 0)]
    return ids, r, float(np.median(sharp)) if sharp else 0.0


class Poses:
    """frame: numbers in the capture; R, t: world to camera; phone: whose, 0 or 1 of a pair; cam: each phone's lens; corners:
    their real places; rms, seen per frame, of a pair per flash: both have one pose; own: how many corners were found in the
    frame itself; without: the pose is not the board's but the tracker's (without.py): rms is then of its points, seen is 0. rig: of
    a pair, (3, 4), where b's camera is in a's: x_a = rig[:, :3] x_b + rig[:, 3]."""

    def __init__(self, **k):
        self.without, self.phone, self.rig = np.zeros(len(k["frame"]), bool), np.zeros(len(k["frame"]), int), np.zeros((0, 4))
        self.own = np.full(len(k["frame"]), 99)
        self.__dict__.update(k)
        self.cam = np.atleast_2d(self.cam)
        self.C = -np.einsum("nji,nj->ni", self.R, self.t)

    def placed(self):
        """The rig of a pair as solved here, or None."""
        return pair.Rig(self.rig[:, :3], self.rig[:, 3]) if len(self.rig) else None

    def apart(self):
        """mm between the two cameras of a pair; 0: one phone."""
        return float(np.linalg.norm(self.rig[:, 3])) if len(self.rig) else 0.0

    def lens(self, k):
        """Of the pose k; of poses k (9, len(k)), its numbers for each."""
        return self.cam.T[:, self.phone[k]]

    def well_seen(self, corners):
        """Frames with so many good corners, or nearly half of the board's where the board has few."""
        return self.seen >= min(corners, 0.45 * len(self.corners))

    def solid(self):
        """Frames whose pose is good enough for the laser's points."""
        return (self.rms < 0.6) & self.well_seen(12) | self.without

    def save(self, path):
        np.savez(path, **{k: v for k, v in self.__dict__.items() if k != "C"})

    @classmethod
    def load(cls, path):
        return cls(**dict(np.load(path)))

    def paper(self):
        """Height of the paper at (n, 2) places, from the corners."""
        X = self.corners[self.known]
        f = RBFInterpolator(X[:, :2], X[:, 2], kernel="thin_plate_spline", smoothing=1.0)
        return lambda xy: f(np.asarray(xy, float))


def _alone(cap, X0, found, report):
    """What pair.solve gives, for one phone: each frame is a moment of its own."""
    frame, R, t, fi, pi, uv = charuco.begin(X0, found, cap.lens[0])
    if len(frame) < 30:
        raise SystemExit(f"the board was found in {len(frame)} frames of {len(cap)}: too few for poses")
    # is the lens better left as the phone calibrated it? A fifth of the corners is kept back and asked
    few = np.unique(np.linspace(0, len(frame) - 1, 400).astype(int))
    sub = np.isin(fi, few)
    f2, back = np.searchsorted(few, fi[sub]), np.random.default_rng(1).random(sub.sum()) < 0.2
    kept = {}
    for lens in (False, True):
        e = np.linalg.norm(charuco.bundle(f2, pi[sub], uv[sub], R[few], t[few], cap.lens[0], X0, lens, back)[4][back], axis=1)
        kept[lens] = float(np.sqrt((np.minimum(e, GOOD) ** 2).mean()))
    lens = kept[True] < kept[False]
    R, t, cam, X, e = charuco.bundle(fi, pi, uv, R, t, cap.lens[0], X0, lens)
    report.update(kept_back_px=kept[lens], kept_back_px_other=kept[not lens], lens="refined" if lens else "as calibrated")
    return frame, np.arange(len(frame)), R, t, fi, pi, e, cam[None], X, None


def solve(cap, found, report, told=None):
    """`found`: what `corners` gave for each frame of the capture; `told`: each phone's tracker's poses, or None, for
    the frames without a board."""
    X0 = cap.board.drawn()
    frame, moment, R, t, fi, pi, e, cam, X, rig = _alone(cap, X0, found, report) if len(cap.lens) == 1 else pair.solve(cap, X0, found, report, GOOD)
    e = np.linalg.norm(e, axis=1)
    good = e < GOOD
    known = np.bincount(pi[good], minlength=len(X0)) >= 20
    known &= np.linalg.norm(X - X0, axis=1) < 6
    R, t, X, size = charuco.laid(R, t, X, X0, known)
    known &= np.linalg.norm((X - X0)[:, :2], axis=1) < 1.5  # under the object's edge no crossing is one
    # to the engine's frame: y up the sheet, z up from it
    turn, H = np.diag([1.0, -1, -1]), cap.board_size[1]
    places = X * [1, -1, -1] + [0, H, 0]
    n = np.bincount(moment[fi[good]], minlength=len(frame))
    rms = np.sqrt(np.bincount(moment[fi[good]], e[good] ** 2, len(frame)) / np.maximum(n, 1))
    # how sharp a picture without the board is, is not known: it gives points, not colour
    p = Poses(frame=frame, R=R @ turn, t=t + R @ np.array([0, H, 0]), cam=cam, corners=places, known=known, rms=rms[moment], seen=n[moment],
              sharp=np.array([found[f][2] if found[f] else 0.0 for f in frame]), phone=cap.phone[frame], own=np.array([len(found[f][0]) if found[f] else 0 for f in frame]),
              rig=np.zeros((0, 4)) if rig is None else np.c_[rig.r, size * rig.t])
    if told and any(told):
        f, Rw, tw, px = without.fill_all(cap, told, p, np.array([*cap.board_size, 0]) / 2, report)
        stay = ~np.isin(p.frame, f)
        o = np.argsort(np.r_[p.frame[stay], f], kind="stable")
        put = lambda a, b: np.concatenate([a[stay], b])[o]
        blurred = np.array([found[i][2] if found[i] else 0.0 for i in f])
        none = np.zeros(len(f), int)
        p = Poses(frame=put(p.frame, f), R=put(p.R, Rw), t=put(p.t, tw), cam=cam, corners=places, known=known, rms=put(p.rms, px), seen=put(p.seen, none),
                  sharp=put(p.sharp, blurred), without=put(p.without, np.ones(len(f), bool)), phone=put(p.phone, cap.phone[f]), own=put(p.own, none), rig=p.rig)
    report.update(frames=len(cap), posed=len(p.frame), corner_px_median=float(np.median(e)), corners_good=float(good.mean()),
                  corner_px_rms=float(np.sqrt((e[good] ** 2).mean())), board_bent_mm=[float(v) for v in (places[known, 2].min(), places[known, 2].max())])
    return p
