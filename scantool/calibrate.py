"""The lens and the laser's plane for a room, both from one film: the board from near, its corners in the picture's corners, then the
laser's line led over walls and shelves up to a metre and a half away, the board in view now and then.

  python calibrate.py CAPTURE --calibrations DIR --out DIR

The guide's own steps look at the board alone. It hardly reaches the picture's corners, where a room fills them, and it is near, where a
plane that leans by a centimetre in a metre looks right. Here the pictures tell where everything stands, by what they have in common, and
the lens with it (nine numbers); the board among it gives the metres. The laser has no say in that. Then its line is held against the
places so found, on the board and on whatever is flat beside it, near and far, and its plane laid through them.

CAPTURE is a film of the scan tool, flashed and with the laser on: also a walk that begins at the board will do. DIR of `--calibrations`
holds what was calibrated before: the lens to begin with and boardless.json. `--out` gets live_intrinsics.json, laser_plane.json and
boardless.json that belong together, and calibration.json, how good they are by what had no say in them. What lay there before is kept
in a folder beside. Where something is missing that is said, and nothing is written.
"""

import argparse
import copy
import json
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

if __name__ == "__main__":  # many pairs of pictures are looked at at once, each by one thread: more in each stand in each other's way
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.interpolate import RBFInterpolator  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "research"), str(HERE.parent / "research" / "boardless")]
from gyro import Gyro  # noqa: E402
from shared import charuco  # noqa: E402
from shared.film import GYRO, Film, pictures, records, sensor  # noqa: E402
from shared.lens import bend, project, slopes  # noqa: E402
from shared.space import exp, skew  # noqa: E402
from walk import Finder, Rays  # noqa: E402

EVERY, MOST = 0.5, 400  # s, one picture for each, and no more than so many of a film
FEATURES, FEW = 3500, 700  # of a picture; so many of them tell whether two pictures far apart in time show the same
NEXT, THIRD = (1, 2, 3, 4, 6, 8, 12), 3  # each picture is held against these after it, and every third against every third
SURE = 0.5, 0.15  # px: a feature, a corner of the board
FEWEST = 30  # places known in a picture that is given a pose
HOLD = np.array([30, 30, 30, 30, 0.3, 2, 0.02, 0.02, 4.0])  # how far the lens may go from the first one: hardly a hold, it only stays a lens
PRINT = 0.002  # m: the corners of a print are where they were drawn, give or take
BESIDE, APART = 70, 40  # px: what lies so near to a place of the line tells how far that is; from one place to the next
STRETCH = 20.0  # s: the pictures keep the metre so long; where the board is out of view each such stretch has a size of its own
CORNER = 0.8  # of the way from the picture's middle to its sides, both ways: beyond it is a corner
AT = 0.03, 0.25, 0.5, 0.75, 0.97  # of the line's length in the picture: where its ranges are told


class Missing(Exception):
    """What the film lacks, each in a sentence for the person."""

    def __init__(self, *what):
        super().__init__("; ".join(what))
        self.what = list(what)


@dataclass
class Picture:
    t: float  # s of the film, when the flash was
    line: np.ndarray  # the laser's, px (n, 2)
    ids: np.ndarray  # of the board's corners, and where they are, px
    corners: np.ndarray
    px: np.ndarray  # features, the strongest first
    d: np.ndarray


# ── the film ──


def _begin(told, board, first, every):
    global _looks
    cv2.setNumThreads(1)
    find = Finder(Rays(told))
    if told.get("anywhere"):
        find.band[:] = True
    _looks = find, board.detector(), cv2.SIFT_create(FEATURES, contrastThreshold=0.01, edgeThreshold=10, enable_precise_upscale=True), first, every


def _looked_at(job):
    """Of one file of the film the stillest and sharpest of its lit pictures (`lit`: when each was, ns after its beginning) of each piece of `every` seconds, and what is in it."""
    video, lit = job
    find, detector, sift, first, every = _looks

    def taken(ts, x):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        line = find(x)[0][:, :2]
        free = np.full(g.shape, 255, np.uint8)  # the line goes with the camera: nothing on it is a place
        if len(line):
            u = np.arange(int(line[0, 0]), int(line[-1, 0]) + 1)
            cv2.polylines(free, [np.c_[u, np.interp(u, *line.T)].astype(np.int32).reshape(-1, 1, 2)], False, 0, 29)
        k, d = sift.detectAndCompute(g, free)
        ids, corners = charuco.corners(g, detector) or (np.zeros(0, int), np.zeros((0, 2)))
        o = np.argsort([-q.response for q in k]).astype(int)
        return Picture((ts + lit[ts] - first) / 1e9, line.astype(np.float32), ids, corners, np.array([k[i].pt for i in o], np.float32).reshape(-1, 2), d[o].astype(np.uint8) if len(o) else np.zeros((0, 128), np.uint8))

    out, best, old, window = [], None, None, None
    for _, r, x in pictures(video, lambda _, r: r["ts_ns"] in lit):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        s = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        window = cv2.createHanningWindow(s.shape[::-1], cv2.CV_32F) if window is None else window
        move = 0.0 if old is None else 4 * float(np.hypot(*cv2.phaseCorrelate(old, s, window)[0]))
        good = np.log(cv2.Laplacian(cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.CV_32F).var() + 1) - min(move, 300) / 60
        old, k = s, int((r["ts_ns"] - first) / 1e9 // every)
        if best and best[0] != k:
            out.append(taken(*best[2:]))
            best = None
        if best is None or good > best[1]:
            best = k, good, r["ts_ns"], x
    return [*out, taken(*best[2:])] if best else out


def looked(film, told, start=0.0, until=None, procs=4):
    """The pictures to go by, in the film's order. `told`: the lens, the laser's plane and the size to look with; `anywhere` in it: the line may be
    wherever it likes."""
    lit = {t: m["flash_at_ns"] for t, m in film.metas.items() if "flash_at_ns" in m}
    if not lit or not film.board:
        raise Missing("No picture of this film was lit by a flash: it takes one of the scan tool.")
    first = min(film.metas)
    lit = {t: f for t, f in lit.items() if start <= (t - first) / 1e9 < (np.inf if until is None else until)}
    jobs = [(v, here) for v in film.videos if (here := {t: lit[t] for r in records(v) if (t := r["ts_ns"]) in lit})]
    if not jobs:
        raise Missing("The film is empty there.")
    every = max(EVERY, (max(lit) - min(lit)) / 1e9 / MOST)
    with ProcessPoolExecutor(procs, get_context("spawn"), _begin, (told, film.board, first, every)) as pool:
        P = [x for part in pool.map(_looked_at, jobs) for x in part]
    if len(P) < ENOUGH:
        raise Missing(f"The film has {len(P)} pictures to go by.")
    return P


def turning(folder, first, told):
    """The phone's gyroscope by the pictures' clock; `told`: how it sits in the phone, of boardless.json. None where the film has none."""
    ns, w = sensor(folder, GYRO)
    return Gyro(np.c_[(ns - first) / 1e9, w], told["axes"], told["late_s"], told["bias"]) if len(ns) > 100 else None


# ── what the pictures have in common ──


def rays(px, lens, rounds=15):
    """Pixels as points of the plane z = 1, to the end: OpenCV stops after five rounds, and with some lenses it is 16 px off in a corner then."""
    p = ((np.asarray(px, float).reshape(-1, 2) - lens[2:4]) / lens[:2]).T
    q, h, seen = p.copy(), 1e-6, lambda x, y: np.stack(bend(x, y, lens[4:]))
    for _ in range(rounds):
        off = seen(*q) - p
        (a, c), (b, d) = (seen(q[0] + h, q[1]) - off - p) / h, (seen(q[0], q[1] + h) - off - p) / h
        step = np.stack([d * off[0] - b * off[1], a * off[1] - c * off[0]]) / (a * d - b * c)
        q = q - step.clip(-0.2, 0.2)
        if not len(px) or np.abs(step).max() < 1e-9:
            break
    return q.T


def along(q):
    return np.c_[q, np.ones(len(q))]


def many(p, n=0):
    return np.bincount(p, minlength=n)


def matches(P, lens, threads=4):
    """(picture, picture, feature, feature, whether it fits two views of one thing) of all that two pictures have in common by themselves."""
    D = [np.sqrt(p.d / np.maximum(p.d.sum(1, keepdims=True, dtype=np.float32), 1)).astype(np.float32) for p in P]
    q = [rays(p.px, lens) for p in P]

    def alike(i, j, most=None):
        a, b = D[i][:most], D[j][:most]
        if min(len(a), len(b)) < 15:
            return np.zeros((0, 2), int)
        s, at = a @ b.T, np.arange(len(a))
        k = s.argmax(1)
        one = s[at, k]
        s[at, k] = -1
        r, r2 = np.arccos(np.minimum(one, 1)), np.arccos(np.minimum(s.max(1), 1))
        s[at, k] = one
        ok = np.flatnonzero((r < 0.8 * r2) & (r < 0.7))
        ok = ok[s[:, k[ok]].argmax(0) == ok]  # and the other way round
        return np.c_[ok, k[ok]]

    def pair(ij):
        i, j = ij
        if j - i > NEXT[-1] and len(alike(i, j, FEW)) < 8:
            return None
        m = alike(i, j)
        if len(m) < 15:
            return None
        _, ok = cv2.findEssentialMat(q[i][m[:, 0]], q[j][m[:, 1]], np.eye(3), cv2.USAC_MAGSAC, 0.999, 3 / lens[0])
        return None if ok is None or ok.sum() < 15 else np.c_[np.full(len(m), i), np.full(len(m), j), m, ok.ravel() > 0]

    cv2.setNumThreads(1)
    n = len(P)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if j - i in NEXT or i % THIRD == 0 == j % THIRD]
    with ThreadPoolExecutor(threads) as pool:
        got = [m for m in pool.map(pair, pairs) if m is not None]
    return np.concatenate(got) if got else np.zeros((0, 5), int)


def off_line(m, first, q, R, t, f):
    """How far each match is from what the two poses allow, px (Sampson's distance)."""
    a, b = m[:, 0], m[:, 1]
    x, y = along(q[first[a] + m[:, 2]]), along(q[first[b] + m[:, 3]])
    M = R[b] @ R[a].transpose(0, 2, 1)
    s = t[b] - np.einsum("nij,nj->ni", M, t[a])
    ex, ey = np.cross(s, np.einsum("nij,nj->ni", M, x)), np.einsum("nji,nj->ni", M, np.cross(y, s))
    return f * np.abs((y * ex).sum(1)) / np.sqrt((ex[:, :2] ** 2).sum(1) + (ey[:, :2] ** 2).sum(1) + 1e-12)


def tracks(m, first):
    """Which features are one place: (feature, place), no picture twice in one."""
    n = first[-1]
    a, b = first[m[:, 0]] + m[:, 2], first[m[:, 1]] + m[:, 3]
    label = connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1]
    many = np.bincount(np.r_[a, b], minlength=n)
    k = np.flatnonzero(many)
    pic = np.searchsorted(first, k, "right") - 1
    o = np.lexsort((-many[k], pic, label[k]))  # of a picture that is in it twice the feature with the most matches
    k, pic = k[o], pic[o]
    keep = np.r_[True, (np.diff(label[k]) != 0) | (np.diff(pic) != 0)][: len(k)]
    twice = np.bincount(label[k][~keep], minlength=n)
    k = k[keep]
    size = np.bincount(label[k], minlength=n)
    k = k[(size[label[k]] >= 3) & (twice[label[k]] <= 0.2 * size[label[k]])]  # in many pictures twice: several places run together
    return k, np.unique(label[k], return_inverse=True)[1]


def placed(r, c, p, n, loose, f, rounds=10):
    """Points nearest to the rays (`r` from `c`) that see them, those far off weighing little: where, how far off each ray is, px, and
    the widest angle between the rays of each, deg."""
    M = np.eye(3) - r[:, :, None] * r[:, None]
    w, by = np.ones(len(r)), sparse.csr_matrix((np.ones(len(p)), (p, np.arange(len(p)))), (n, len(p)))
    v = np.einsum("nij,nj->ni", M, c)
    for i in range(rounds):
        A = (by @ (M * w[:, None, None]).reshape(-1, 9)).reshape(-1, 3, 3)
        X = np.linalg.solve(A + 1e-9 * np.eye(3), (by @ (v * w[:, None]))[..., None])[..., 0]
        d = X[p] - c
        far = (d * r).sum(1)
        e = f * np.linalg.norm(d - far[:, None] * r, axis=1) / np.maximum(far, 0.05)
        w = np.where(far > 0.05, 1 / (1 + (e / (loose * (3 if i < 4 else 1))) ** 2), 1e-3) / np.maximum(far, 0.1) ** 2
    mean = by @ r
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    wide = np.zeros(n)
    np.maximum.at(wide, p, 2 * np.degrees(np.arccos(np.clip((r * mean[p]).sum(1), -1, 1))))
    return X, np.where(far > 0.05, e, 1e9), wide


# ── all of it solved together ──


def solve(R, t, X, cam, pt, uv, sure, lens, drawn, free=True, rounds=40, loose=3.0):
    """Every camera, every place and (`free`) the lens at once. The first places are the board's corners, where they were `drawn`, m, give or
    take PRINT: they are what gives the metre and the zero. A sighting further off than `loose` times its `sure`, px, has little say.
    -> R, t, X, lens, how far off each sighting is (n, 2; px)"""
    o = np.lexsort((pt, cam))
    back = np.argsort(o)
    cam, pt, uv, sure = cam[o], pt[o], uv[o], sure[o]
    N, M, B, lens, first = len(R), len(X), len(drawn), np.array(lens, float), np.array(lens, float)
    rows, prior, to, one = np.searchsorted(cam, np.arange(N + 1)), np.zeros((M, 1)), np.zeros((M, 3)), np.eye(3)
    prior[:B], to[:B] = 1 / PRINT**2, drawn
    by_cam, by_pt = (sparse.csr_matrix((np.ones(len(i)), (i, np.arange(len(i)))), (n, len(i))) for i, n in ((cam, N), (pt, M)))
    add = lambda by, a: (by @ a.reshape(len(a), -1)).reshape(-1, *a.shape[1:])  # noqa: E731
    on = lambda A, x: np.einsum("nij,nj->ni", A, x)  # noqa: E731

    def errors(R, t, X, lens):
        y = on(R[cam], X[pt])
        z = y + t[cam]
        px, J, Jl = slopes(np.c_[z[:, :2], np.maximum(z[:, 2], 0.02)], lens)
        return (px - uv) / sure[:, None], y, J / sure[:, None, None], Jl / sure[:, None, None]

    def cost(e, X, lens):
        return (loose**2 * np.log1p((e**2).sum(1) / loose**2)).sum() + (prior * (X - to) ** 2).sum() + (((lens - first) / HOLD) ** 2).sum()

    now_at, got = (R, t, X, lens), errors(R, t, X, lens)
    now, damp = cost(got[0], X, lens), 1e-4
    for _ in range(rounds):
        (R, t, X, lens), (e, y, J, Jl) = now_at, got
        w = 1 / (1 + (e**2).sum(1) / loose**2)
        Jc, Jp = np.concatenate([-J @ skew(y), J], 2), J @ R[cam]
        wc, wp, wl = ((A * w[:, None, None]).transpose(0, 2, 1) for A in (Jc, Jp, Jl))
        U, V, W = add(by_cam, wc @ Jc), add(by_pt, wp @ Jp) + prior[:, :, None] * one, wc @ Jp
        gc, gp = -add(by_cam, on(wc, e)), -add(by_pt, on(wp, e)) - prior * (X - to)
        Ul, Vl, L, gl = add(by_cam, wc @ Jl), add(by_pt, wp @ Jl), (wl @ Jl).sum(0) + np.diag(1 / HOLD**2), -on(wl, e).sum(0) - (lens - first) / HOLD**2
        Wt, i = sparse.bsr_matrix((W, pt, rows), (6 * N, 3 * M)).T, np.arange(6 * N).reshape(N, 6)
        while True:
            Vi = np.linalg.inv(V * (1 + damp * one) + 1e-9 * one)
            Y = sparse.bsr_matrix((W @ Vi[pt], pt, rows), (6 * N, 3 * M))
            S, g = -(Y @ Wt).toarray(), gc.ravel() - Y @ gp.ravel()
            S[i[:, :, None], i[:, None]] += U * (1 + damp * np.eye(6)) + 1e-9 * np.eye(6)
            if free:
                Sl, VV = Ul.reshape(-1, 9) - Y @ Vl.reshape(-1, 9), Vi @ Vl
                S = np.block([[S, Sl], [Sl.T, L * (1 + damp * np.eye(9)) - np.einsum("nki,nkj->ij", Vl, VV)]])
                g = np.r_[g, gl - np.einsum("nki,nk->i", VV, gp)]
            dx = cho_solve(cho_factor(S, check_finite=False), g, check_finite=False)
            dc, dl = dx[: 6 * N].reshape(N, 6), dx[6 * N :] if free else np.zeros(9)
            dp = on(Vi, gp - (Wt @ dc.ravel()).reshape(-1, 3) - Vl @ dl)
            new = exp(dc[:, :3]) @ R, t + dc[:, 3:], X + dp, lens + dl
            got = errors(*new)
            c = cost(got[0], *new[2:])
            if c < now or damp > 1e6:
                break
            damp *= 6
        if not c < now:
            break
        now_at, small, now, damp = new, now - c < 1e-6 * now, c, max(damp / 5, 1e-9)
        if small:
            break
    R, t, X, lens = now_at
    return R, t, X, lens, (errors(*now_at)[0] * sure[:, None])[back]


class Scene:
    """Where every picture was taken from, what stands around, and the lens: m, in the board's frame."""

    def __init__(self, P, m, board, lens, gyro=None, size=(1440, 1080)):
        """`gyro`: boardless.gyro.Gyro by the pictures' clock."""
        self.wide_high = size
        self.P, self.m, self.board, self.lens, self.gyro = P, m, board, np.array(lens, float), gyro
        self.drawn, self.t_s = board.drawn() / 1000, np.array([p.t for p in P])
        self.first = np.cumsum([0, *(len(p.px) for p in P)])
        self.px, self.pic = np.concatenate([p.px for p in P]).astype(float), np.repeat(np.arange(len(P)), np.diff(self.first))
        self.R, self.t, self.there = np.tile(np.eye(3), (len(P), 1, 1)), np.zeros((len(P), 3)), np.zeros(len(P), bool)
        self.bcam, self.bpt, self.buv = np.repeat(np.arange(len(P)), [len(p.ids) for p in P]), np.concatenate([p.ids for p in P]).astype(int), np.concatenate([p.corners.reshape(-1, 2) for p in P])
        self.print, self.q = self.drawn, rays(self.px, self.lens)

    def world(self, k):
        """The rays of the features `k` in the board's frame, and where they begin."""
        i = self.pic[k]
        r = np.einsum("nji,nj->ni", self.R[i], along(self.q[k]))
        return r / np.linalg.norm(r, axis=1, keepdims=True), -np.einsum("nji,nj->ni", self.R[i], self.t[i])

    def begin(self):
        """A pose for each picture: by the board where it is in view, from there on by what is known already, picture by picture."""
        which, R, T, *_ = charuco.begin(self.drawn * 1000, [(p.ids, p.corners) for p in self.P], self.lens)
        if len(which) < 3:
            raise Missing("The board is hardly in the film: without it nothing says how large anything is. Begin at it, and show it again now and then.")
        self.R[which], self.t[which], self.there[which] = R, T / 1000, True
        self.grow()

    def grow(self):
        k, p = tracks(self.m[self.m[:, 4] > 0], self.first)
        solved, tried = self.there.sum(), np.zeros(len(self.P), int)
        while len(k) and not self.there.all():
            s = self.there[self.pic[k]]
            w = (many(p[~s], p.max() + 1) > 0)[p]  # what no picture without a pose shows is of no use here
            old, new = np.flatnonzero(s & w), np.flatnonzero(~s)
            if not len(old):
                break
            r, c = self.world(k[old])
            X, e, wide = placed(r, c, p[old], p.max() + 1, 2, self.lens[0], 6)
            new = new[((many(p[old][e < 6], len(X)) >= 2) & (wide > 1.5))[p[new]]]
            shows = many(self.pic[k[new]], len(self.P)) * (tried < 3)
            if shows.max() < FEWEST:
                break
            for i in np.flatnonzero(shows >= max(FEWEST, 0.5 * shows.max())):
                j = new[self.pic[k[new]] == i]
                ok, rv, tv, good = cv2.solvePnPRansac(X[p[j]], self.q[k[j]], np.eye(3), None, iterationsCount=300, reprojectionError=5 / self.lens[0], flags=cv2.SOLVEPNP_EPNP)
                if ok and good is not None and len(good) >= max(25, 0.35 * len(j)):
                    j = j[good[:, 0]]
                    rv, tv = cv2.solvePnPRefineLM(X[p[j]], self.q[k[j]], np.eye(3), None, rv, tv)
                    R = cv2.Rodrigues(rv)[0]
                    if self.turns_so(i, R):
                        self.R[i], self.t[i], self.there[i] = R, tv[:, 0], True
                tried[i] += 1
            if self.there.sum() > 1.25 * solved:  # what is laid on what was laid drifts: put straight now and then
                self.settle(5, free=False, rounds=6, sure=True)
                solved = self.there.sum()

    def turns_so(self, i, R):
        """Whether the phone turned to there since the nearest picture that has a pose, by its gyroscope: one shelf looks like another."""
        k = np.flatnonzero(self.there)
        j = k[np.abs(self.t_s[k] - self.t_s[i]).argmin()]
        a, b = self.t_s[[j, i]]
        if self.gyro is None or not self.gyro.covers(min(a, b), max(a, b)):
            return abs(a - b) < STRETCH
        off = R @ self.R[j].T @ self.gyro.turn(a, b).T
        return np.degrees(np.arccos(np.clip((np.trace(off) - 1) / 2, -1, 1))) < 3 + 0.05 * abs(a - b)

    def common(self, within, loose, sure=False):
        """(features, places, where they are, how far off each sighting is, px) of what the pictures have in common that lies within so many px of what
        the poses allow. `sure`: only by matches that fitted two views from the start."""
        m = self.m[self.there[self.m[:, 0]] & self.there[self.m[:, 1]]]
        m = m[m[:, 4] > 0] if sure else m
        k, p = tracks(m[off_line(m, self.first, self.q, self.R, self.t, self.lens[0]) < within], self.first)
        if not len(k):
            raise Missing("The pictures have nothing in common to go by.")
        r, c = self.world(k)
        X, e, wide = placed(r, c, p, p.max() + 1, loose, self.lens[0])
        good = e < 3 * loose
        good &= ((many(p[good], len(X)) >= 3) & (wide > 1.5))[p]
        return k[good], p[good], X, e[good]

    def settle(self, loose, free=True, rounds=40, sure=False):
        """All of it once more, with what fits within so many px."""
        k, p, X, _ = self.common(2 * loose, loose, sure)
        k, p = (x[self.chosen(k, p)] for x in (k, p))
        good = (many(p, len(X)) >= 3)[p]
        self.there &= many(np.r_[self.pic[k[good]], self.bcam], len(self.P)) >= FEWEST
        good &= self.there[self.pic[k]]
        good &= (many(p[good], len(X)) >= 2)[p]
        k, (ids, j) = k[good], np.unique(p[good], return_inverse=True)
        no, b, s = np.cumsum(self.there) - 1, self.there[self.bcam], len(self.drawn)
        self.cam, self.pt, self.uv = np.r_[self.bcam[b], self.pic[k]], np.r_[self.bpt[b], s + j], np.r_[self.buv[b], self.px[k]]
        self.R[self.there], self.t[self.there], X, self.lens, e = solve(self.R[self.there], self.t[self.there], np.r_[self.print, X[ids]], no[self.cam], self.pt, self.uv,
                                                                       np.repeat([SURE[1], SURE[0]], [b.sum(), len(k)]), self.lens, self.drawn, free, rounds, loose / SURE[0])
        self.print, self.e = X[:s], np.linalg.norm(e, axis=1)
        self.seen = many(self.pt[self.pt < s], s) >= 3  # the corners of the board that the pictures place
        self.q = rays(self.px, self.lens)
        for i in np.unique(self.cam[self.pt < s]):  # one that has the board elsewhere is wrong itself, or the board was moved
            self.there[i] &= np.median(self.e[(self.cam == i) & (self.pt < s)]) < max(3, loose)

    def chosen(self, k, p, cell=120, most=2):
        """Of these sightings the ones to go by: in each part of a picture the `most` whose places are in the most pictures. Else the middle,
        where most of them are, would say what the lens is, and the corners would have to put up with it."""
        at = self.pic[k] * 10000 + (self.px[k, 0] // cell).astype(int) * 100 + (self.px[k, 1] // cell).astype(int)
        o = np.lexsort((np.random.default_rng(0).random(len(k)), -many(p)[p].clip(max=10), at))
        rank = np.empty(len(k), int)
        rank[o] = np.arange(len(k)) - np.searchsorted(at[o], at[o])
        return rank < most

    def solved(self):
        """From coarse to fine. The corners of the picture come in as the lens gets better: what the first one has far off there is right."""
        self.begin()
        self.settle(5, free=False, rounds=15, sure=True)
        self.settle(5, rounds=20)
        self.grow()
        for loose, rounds in ((3, 20), (1.5, 40)):
            self.settle(loose, rounds=rounds)
        return self

    def half(self, which, of=10.0):
        """The same from every other `of` seconds of the film alone."""
        s = copy.copy(self)
        s.R, s.t, s.there = self.R.copy(), self.t.copy(), self.there & ((self.t_s // of).astype(int) % 2 == which)
        for loose in (3, 1.5):
            s.settle(loose, rounds=25)
        return s


# ── how far the laser's line is ──


def on_board(s):
    """Places of the line on the board: rows (picture, u, v, 1/z, how sure of it)."""
    X, out, size = s.print[s.seen], [], np.array(s.board.size) / 1000
    lift = RBFInterpolator(X[:, :2], X[:, 2], smoothing=0.5e-6, neighbors=20)
    for i in np.flatnonzero(s.there & (many(s.bcam, len(s.P)) >= 12)):
        px = s.P[i].line[::12].astype(float)
        if len(px) < 5:
            continue
        r, c = along(rays(px, s.lens)) @ s.R[i], -s.R[i].T @ s.t[i]
        h, on = np.zeros(len(px)), np.zeros(len(px), bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            for _ in range(3):
                z = (h - c[2]) / r[:, 2]  # the ray's third number before the camera is 1: this is the depth
                x = c + z[:, None] * r
                on = (z > 0.1) & (x[:, :2] > 0.012).all(1) & (x[:, :2] < size - 0.012).all(1)
                h = np.zeros(len(px))
                h[on] = lift(x[on, :2]) if on.any() else 0
        on &= np.abs(r[:, 2]) / np.linalg.norm(r, axis=1) > 0.3
        out.append(np.c_[np.full(on.sum(), i), px[on], 1 / z[on], np.full(on.sum(), 0.001)])
    return np.concatenate(out) if out else np.zeros((0, 5))


def beside(s):
    """The same on whatever is flat: where places lie on both sides of the line in one plane, which has 1/depth straight over the picture."""
    k, p, X, e = s.common(4, 1.0)
    fine = e < 2
    k, p = k[fine], p[fine]
    r, c = s.world(k)
    far = np.linalg.norm(X[p] - c, axis=1)
    A = np.zeros((len(X), 3, 3))
    np.add.at(A, p, (np.eye(3) - r[:, :, None] * r[:, None]) / (0.5 * far / s.lens[0])[:, None, None] ** 2)
    C, f, out = np.linalg.inv(A + 1e-6 * np.eye(3)), s.lens[0], []
    of, near = [np.zeros(0, int)] * len(s.P), many(p, len(X)) >= 4
    for i in np.unique(s.pic[k]):
        of[i] = p[s.pic[k] == i]
    for i in np.flatnonzero(s.there):
        px = s.P[i].line.astype(float)
        if len(px) < 60:
            continue
        ids = np.unique(np.concatenate([of[j] for j in range(max(0, i - 3), min(len(s.P), i + 4)) if abs(s.t_s[j] - s.t_s[i]) < 1.6]))
        ids = ids[near[ids]]
        x = X[ids] @ s.R[i].T + s.t[i]
        ids, x = ids[x[:, 2] > 0.1], x[x[:, 2] > 0.1]
        v = X[ids] + s.R[i].T @ s.t[i]
        d = np.linalg.norm(v, axis=1)
        sure = np.sqrt(np.einsum("ni,nij,nj->n", v, C[ids], v)) / d**2
        ids, x, sure = ids[sure < 0.006], x[sure < 0.006], sure[sure < 0.006]
        if len(ids) < 6:
            continue
        at, q = f * x[:, :2] / x[:, 2:], f * rays(px, s.lens)
        every = np.arange(12, len(px) - 12, APART)
        for m, js in zip(every, cKDTree(at).query_ball_point(q[every], BESIDE)):
            if len(js) < 6 or px[m + 6, 0] - px[m - 6, 0] > 16:
                continue
            g, A = 1 / x[js, 2], np.c_[np.ones(len(js)), (at[js] - q[m]) / BESIDE]
            s0 = np.hypot(0.0025, sure[js]) * np.median(g)
            w = 1 / s0**2
            for _ in range(6):
                H = (A * w[:, None]).T @ A + 1e-9 * np.eye(3)
                h = np.linalg.solve(H, (A * w[:, None]).T @ g)
                off = (g - A @ h) / s0
                w = 1 / s0**2 / (1 + (off / 2) ** 2) ** 2
            on = np.abs(off) < 3
            if on.sum() < 6 or on.mean() < 0.8 or h[0] <= 0:
                continue
            way = q[m + 10] - q[m - 10]
            side = (at[js][on] - q[m]) @ [-way[1], way[0]] / np.linalg.norm(way)
            unsure = np.sqrt(np.linalg.inv(H)[0, 0] * max(1, (off[on] ** 2).mean())) / h[0]
            if min((side > 4).sum(), (side < -4).sum()) >= 2 and unsure < 0.004:
                out.append((i, *np.median(px[m - 3 : m + 4], 0), h[0], unsure))
    return np.array(out).reshape(-1, 5)


class Line:
    """Places of the laser's line whose distance the pictures tell, and its plane by them: a (3,), 1/z = a . (x, y, 1), 1/m."""

    def __init__(self, s):
        b, w = on_board(s), beside(s)
        row = np.concatenate([b, w])
        self.i, self.px, self.iz, self.sure = row[:, 0].astype(int), row[:, 1:3], row[:, 3], np.hypot(0.003, row[:, 4])
        self.on_board, self.q, self.t = np.arange(len(row)) < len(b), along(rays(self.px, s.lens)), s.t_s[self.i]
        self.lens = s.lens
        if len(row) < 60:
            raise Missing("The laser’s line was hardly ever on anything flat with a pattern beside it: lead it over shelves, boxes, posters, the board.")
        self.stretch = np.unique((self.t // STRETCH).astype(int), return_inverse=True)[1]
        shows = np.array([len(np.unique(self.i[(self.stretch == k) & self.on_board])) for k in range(self.stretch.max() + 1)])
        self.held = np.where(shows >= 3, 0.001, 0.007)  # how sure the metre of each stretch is
        self.a = self.plane()

    def plane(self, k=None, rounds=25):
        k = np.arange(len(self.iz)) if k is None else k
        q, z, s = self.q[k], 1 / self.iz[k], self.stretch[k]
        w0 = np.minimum(1, 5 / many(self.i[k])[self.i[k]]) / self.sure[k] ** 2
        J = np.c_[q * z[:, None], -1.0 * (s[:, None] == np.arange(len(self.held)))]
        hold, w = np.r_[np.zeros(3), 1 / self.held**2], w0
        for _ in range(rounds):
            x = np.linalg.solve((J * w[:, None]).T @ J + np.diag(hold) + 1e-9 * np.eye(len(hold)), (J * w[:, None]).T @ np.ones(len(z)))
            e = J @ x - 1
            w = w0 / (1 + (e / (2 * max(0.004, 1.5 * np.median(np.abs(e))))) ** 2) ** 2
        return x[:3]

    def unsure(self, px, block=5.0, rounds=60):
        """How far the ranges at these pixels go when pieces of the film are drawn anew: a share of them (one standard deviation)."""
        b = np.unique((self.t // block).astype(int), return_inverse=True)[1]
        of, rng, r0 = [np.flatnonzero(b == j) for j in range(b.max() + 1)], np.random.default_rng(0), ranges(px, self.lens, self.a)
        return np.std([ranges(px, self.lens, self.plane(np.concatenate([of[j] for j in rng.integers(0, len(of), len(of))]))) / r0 - 1 for _ in range(rounds)], 0)


def ranges(px, lens, a):
    """How far along their rays the laser's plane is at these pixels, m."""
    q = along(rays(px, lens))
    return np.linalg.norm(q, axis=1) / (q @ a)


def told_plane(j):
    """(3,) of a laser_plane.json."""
    return 1000 * np.array(j["n"], float) / j["d"]


def across(lens, a, size, z=1.0, at=AT):
    """Pixels where the line is on something `z` m away, from one end of it in the picture to the other."""
    a = a - [0, 0, 1 / z]
    n = np.linalg.norm(a[:2])
    s = np.linspace(-1.2, 1.2, 2401)
    q = -a[2] * a[:2] / n**2 + s[:, None] * np.array([a[1], -a[0]]) / n
    px = project(along(q[(q**2).sum(1) < 1]), lens)
    px = px[((px >= 0) & (px <= np.array(size) - 1)).all(1)]
    px = px[np.argsort(px @ ([1, 0] if np.ptp(px[:, 0]) > np.ptp(px[:, 1]) else [0, 1]))]
    return px[(np.array(at) * (len(px) - 1)).astype(int)]


def turned(p, lens, a):
    """The line's points of a picture along the laser's plane `a` and across it, on the plane z = 1."""
    way = np.array([[a[1], -a[0]], [a[0], a[1]]]) / np.linalg.norm(a[:2])
    return (rays(p.line.astype(float), lens) @ (way * np.sign(way[0, np.abs(way[0]).argmax()])).T).T


def ends_of(P, a, lens):
    """From where to where the line reaches, as a rule."""
    return np.quantile([turned(p, lens, a)[0][[0, -1]] for p in P if len(p.line) > 60] or np.zeros((1, 2)), [0.1, 0.9])


def straight(P, a, lenses, ends=None):
    """On something flat the line is straight, whatever the laser's plane and wherever the camera: how far its two ends are beside what its middle says, px,
    through each of `lenses`, by the pictures where the first of them has the middle straight. A witness of the lens that nothing here was fitted to.
    -> for each lens (first end, last end), and by how many pictures each"""
    used, off, ends = 0, [([], []) for _ in lenses], ends_of(P, a, lenses[0]) if ends is None else ends
    lo, hi, rim = ends[0] + 0.12 * np.ptp(ends), ends[1] - 0.12 * np.ptp(ends), 0.07 * np.ptp(ends)
    for p in P:
        if len(p.line) < 60:
            continue
        for i, lens in enumerate(lenses):
            s, h = turned(p, lens, a)
            m = (s > lo) & (s < hi)
            if i == 0 and (m.sum() < 0.5 * (hi - lo) * lens[0] or np.ptp(s[m]) < 0.8 * (hi - lo)):
                break
            on = m.copy()
            for _ in range(4):
                c = np.polyfit(s[on], h[on], 1)
                e = lens[0] * (h - np.polyval(c, s))
                on = m & (np.abs(e) < 2.7)
                if on.sum() < 0.5 * m.sum():
                    break
            if i == 0 and (on.sum() < 0.93 * m.sum() or np.median(np.abs(e[m])) > 0.8):
                break
            for at, k in zip(off[i], (s < lo - rim, s > hi + rim)):
                k &= np.abs(e) < 7
                at.append(np.median(e[k]) if k.sum() >= 12 else np.nan)
        else:
            used += 1
    off = np.array(off, float).reshape(len(lenses), 2, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an end that no picture has
        return np.nanmedian(off, 2) if used else np.full((len(lenses), 2), np.nan), np.isfinite(off[0]).sum(1)


# ── how good it is, and what the film lacks ──

def shows(s):
    """In how many pictures each part of the picture (4 rows, 6 columns) has something the solve went by."""
    w, h = s.wide_high
    k = np.unique(s.cam * 24 + (s.uv[:, 1] * 4 / h).astype(int).clip(0, 3) * 6 + (s.uv[:, 0] * 6 / w).astype(int).clip(0, 5)) if len(s.cam) else np.zeros(0, int)
    return many(k % 24, 24).reshape(4, 6)


def apart(a, b, size):
    """How far off each other two lenses are over the picture as far as its CORNERs, px (4, 6), but for what a turn of the camera makes up for."""
    w, h = size
    v, u = np.meshgrid((1 + CORNER * np.linspace(-1, 1, 4)) * h / 2, (1 + CORNER * np.linspace(-1, 1, 6)) * w / 2, indexing="ij")
    px = np.c_[u.ravel(), v.ravel()]
    q = along(rays(px, a))
    d, w3 = np.zeros((24, 2)), np.zeros(3)
    for _ in range(4):
        x = q @ exp(w3).T
        at, J, _ = slopes(x, b)
        A = -(J @ skew(x))
        d = at - px
        w3 = w3 - np.linalg.lstsq(A.reshape(-1, 3), d.ravel(), rcond=None)[0]
    return np.linalg.norm(d, axis=1).reshape(4, 6)


ENOUGH = 10  # pictures: that show the board well; that have something in a corner of the picture; that have an end of the line on something flat
NEAR, FAR = 0.6, 1.0  # m: the line was so near and so far
UNSURE, SLIP = 0.005, 0.015  # the most that the ranges at 1 m may be unsure, of 1; that the second half of the film may have them off the first
BENT = 1.5  # px that an end of the line may be off straight before it is said. By itself it is no reason to refuse: with a right lens it is 1.5 to 2 in up to four of ten films
HALVES, LENS = 0.01, 3.0  # that every other 10 s of the film may have them off the rest, and the lens, px: all of it together is unsure by about half of that


def so_many(n):
    return f"{n} picture{'' if n == 1 else 's'}"


def judged(s, line, old_lens, old_a, log=print):
    """(what is known of how good the lens and the plane are, what the film lacks)"""
    size, lacks, notes = s.wide_high, [], []
    if abs(s.lens[4]) > 0.4 or abs(s.lens[5]) > 1.2:  # android/core/algo/src/config.rs, intrinsics_plausible: the engine leaves such a file alone
        lacks.append("The lens came out as none is: the board, or a pattern, has to be seen from more sides and in all parts of the picture.")
    area = shows(s)
    boards = int((many(s.bcam[s.there[s.bcam]], len(s.P)) >= 20).sum())
    if boards < ENOUGH:
        lacks.append(f"The board is seen well in {so_many(boards)} only, {ENOUGH} at least are needed: hold it in view longer, from near and from a metre.")
    out = s.uv / size * 2 - 1
    for y, row in ((-1, "upper"), (1, "lower")):
        for x, column in ((-1, "left"), (1, "right")):
            if (n := len(np.unique(s.cam[(out * [x, y] > CORNER).all(1)]))) < ENOUGH:
                lacks.append(f"Too little came into the {row} {column} corner of the picture as it is filmed ({so_many(n)}, {ENOUGH} are needed): bring the board there, near, or anything with a pattern.")
    z, flat = 1 / line.iz, np.unique(line.i)
    for few, word in (((z > FAR), f"further away than {FAR:.0f} m: lead it over things a metre to a metre and a half away"), ((z < NEAR), f"nearer than {NEAR} m: come so near to the board or a shelf, too")):
        if (n := len(np.unique(line.i[few]))) < ENOUGH:
            lacks.append(f"The line lay on something flat with a pattern in {so_many(n)} only, {ENOUGH} are needed, that was {word}.")
    ends = across(s.lens, line.a, size, 1.0, (0.12, 0.88))
    way = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    u, words = (line.px - ends[0]) @ way, ("left", "right") if abs(way[0]) > abs(way[1]) else ("upper", "lower")
    for word, k in zip(words, (u < 0, u > (ends[1] - ends[0]) @ way)):
        if (n := len(np.unique(line.i[k]))) < ENOUGH:
            lacks.append(f"The {word} end of the line lay on something flat with a pattern beside it in {so_many(n)} only, {ENOUGH} are needed: turn the phone so that it does.")
    out = {"pictures": len(s.P), "placed": int(s.there.sum()), "board_pictures": boards, "line_pictures": len(flat), "line_m": np.quantile(z, [0.05, 0.5, 0.95]), "area": area.tolist(), "sightings_px": float(np.median(s.e))}
    log(f"{len(s.P)} pictures, {s.there.sum()} of them placed; the line on flat things in {len(flat)}, {np.quantile(z, 0.05):.2f} to {np.quantile(z, 0.95):.2f} m away")
    halves = []
    for k in (0, 1):
        try:
            h = s.half(k)
            halves.append((h.lens, Line(h).a))
        except (Missing, np.linalg.LinAlgError):
            pass
    out["ranges"] = []
    for m in (0.5, 1.0, 2.0):
        px = across(s.lens, line.a, size, m)
        r = {"at_m": m, "px": px, "unsure": line.unsure(px), "before": ranges(px, old_lens, old_a) / ranges(px, s.lens, line.a) - 1 if old_a is not None else None}
        r["halves"] = ranges(px, *halves[0]) / ranges(px, *halves[1]) - 1 if len(halves) == 2 else None
        out["ranges"].append(r)
    r = out["ranges"][1]
    first, last = (ranges(r["px"], s.lens, line.plane(np.flatnonzero(k))) for k in (line.t < np.median(line.t), line.t >= np.median(line.t)))
    r["since"] = last / first - 1
    if np.abs(r["since"]).max() > SLIP:
        lacks.append(f"In the second half of the film the laser is {1000 * np.abs(r['since']).max():.0f} mm at 1 m from where it was in the first: it has moved on the phone. Fasten it, and film again.")
    if r["unsure"].max() > UNSURE:
        lacks.append(f"The laser's ranges at 1 m are unsure by {1000 * r['unsure'].max():.0f} mm at an end of the line: film longer, with the line on more things.")
    if r["halves"] is None:
        lacks.append("One half of the film alone does not do, so nothing vouches for the whole: film longer, the board in view now and then.")
    else:
        out["lens_halves_px"] = apart(halves[0][0], halves[1][0], size)
        if np.abs(r["halves"]).max() > HALVES:
            lacks.append(f"The two halves of the film have the laser {1000 * np.abs(r['halves']).max():.0f} mm apart at 1 m. Does it sit firmly on the phone? Was the board or anything else moved?")
        if out["lens_halves_px"].max() > LENS:
            lacks.append(f"The two halves of the film have the lens {out['lens_halves_px'].max():.1f} px apart at the picture's rim: bring the board or a pattern into all its corners.")
    bend, n = straight(s.P, line.a, [s.lens, old_lens])
    out |= {"bent_px": bend[0], "bent_px_before": bend[1], "bent_pictures": n}
    for word, e, m in zip(words, bend[0], n):
        if abs(e) > BENT:
            notes.append(f"On flat things the {word} end of the line is still {abs(e):.1f} px off straight, by {so_many(m)}: what it says is less sure there. More of the film with that end on something flat makes it better.")
    out |= {"lens_moved_px": apart(old_lens, s.lens, size)}
    gone = np.flatnonzero(~s.there)
    for k in np.split(gone, np.flatnonzero(np.diff(gone) > 1) + 1):
        if len(k) and np.ptp(s.t_s[k]) > 5:
            notes.append(f"From {s.t_s[k[0]]:.0f} to {s.t_s[k[-1]]:.0f} s of the film nobody can tell where the camera was, so that is not used: too fast, or a blank wall.")
    return out | {"notes": notes}, lacks


# ── what is left of it ──


def files(s, line, before, size):
    """{name: what is in it} of the three files, as the guide's own steps write them. `before`: what they held."""
    lens = dict(zip(("fx", "fy", "cx", "cy"), s.lens[:4].tolist())) | {"dist": s.lens[4:].tolist(), "width": int(size[0]), "height": int(size[1])}
    d = 1000 / np.linalg.norm(line.a)
    e = d - 1000 / line.iz[:, None] * line.q @ (line.a * d / 1000)  # mm, of the places from the plane
    corners = [x if seen else old for x, seen, old in zip((1000 * s.print).tolist(), s.seen, before["boardless.json"]["board"]["corners"])]
    return {
        "live_intrinsics.json": before["live_intrinsics.json"] | lens | {"calibrated": True, "rms_px": float(np.median(s.e))},
        "laser_plane.json": {"n": (line.a * d / 1000).tolist(), "d": float(d), "rms_mm": float(1.4826 * np.median(np.abs(e))), "n_points": len(e), "frame": "opencv_camera_mm", "camera_id": before["live_intrinsics.json"].get("camera_id", "0")},
        "boardless.json": before["boardless.json"] | {"camera": lens, "board": before["boardless.json"]["board"] | {"corners": corners}},
    }


def keep(out, what):
    """Writes the files `what` into `out`; those that lay there go into a folder beside them. -> that folder, or None"""
    out.mkdir(parents=True, exist_ok=True)
    old, kept = [n for n in what if (out / n).is_file()], None
    if old:
        day, i = time.strftime("before-%Y-%m-%d"), 1
        while (kept := out / (day if i == 1 else f"{day}-{i}")).exists():
            i += 1
        kept.mkdir()
        for n in old:
            shutil.copy2(out / n, kept / n)
    for n, x in what.items():
        (out / n).with_suffix(".new").write_text(json.dumps(x, indent=1, default=lambda v: v.tolist()) + "\n", encoding="utf8")
    try:
        for n in what:
            (out / n).with_suffix(".new").replace(out / n)
    except OSError:  # another program holds one of them open. They belong together: all of them or none
        for n in what:
            (out / n).with_suffix(".new").unlink(missing_ok=True)
            if n in old and (out / n).read_bytes() != (kept / n).read_bytes():
                shutil.copy2(kept / n, out / n)
            elif n not in old:
                (out / n).unlink(missing_ok=True)
        raise
    return kept


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", type=Path)
    p.add_argument("--calibrations", required=True, type=Path, help="the folder with live_intrinsics.json, boardless.json and, as a rule, laser_plane.json of before")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--from", dest="start", type=float, default=0.0, metavar="S", help="of the film: leave out what was before")
    p.add_argument("--until", type=float, metavar="S")
    p.add_argument("--procs", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)), help="how many processes work at once")
    p.add_argument("--anyway", action="store_true", help="write the files even if something is missing: for trials")
    return p


def main():
    p = parser()
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for f in (a.capture / "engine.jsonl", a.calibrations / "live_intrinsics.json", a.calibrations / "boardless.json"):
        if not f.is_file():
            p.error(f"{f} is not there" + ("" if f.parent == a.capture else ": calibrate with the guide first, on the board"))
    began, say = time.time(), lambda x: print(f"{time.time() - began:4.0f} s  {x}", flush=True)
    before = {n: json.loads((a.calibrations / n).read_text(encoding="utf8")) if n != "laser_plane.json" or (a.calibrations / n).is_file() else None for n in ("live_intrinsics.json", "laser_plane.json", "boardless.json")}
    try:
        what, report, lacks = calibrated(a.capture, before, a.start, a.until, a.procs, say)
    except Missing as e:
        what, report, lacks = None, {}, e.what
    for x in report.get("notes", []):
        say(x)
    if lacks:
        print("\nNot good enough, and nothing was changed. What is missing:" if not (a.anyway and what) else "\nWhat is missing:")
        for x in lacks:
            print("-", x)
        if not (a.anyway and what):
            raise SystemExit(1)
    try:
        kept = keep(a.out, what | {"calibration.json": report | {"missing": lacks, "film": a.capture.name}})
    except OSError as e:
        raise SystemExit(f"Another program holds one of the files in {a.out}, and nothing was changed: {e}")
    print(f"\nWritten to {a.out}" + (f"; what was there is in {kept.name}" if kept else ""))


def calibrated(capture, before, start=0.0, until=None, procs=4, say=print):
    """-> ({file: what is in it}, what is known of how good they are, what is missing)"""
    film, j = Film(capture), before["live_intrinsics.json"]
    size, lens = (j["width"], j["height"]), np.array([j["fx"], j["fy"], j["cx"], j["cy"], *(list(j["dist"]) + [0] * 5)[:5]], float)
    plane = before["laser_plane.json"]
    P = looked(film, {"lens": j, "laser_plane": plane or {"n": [0, 0, 1], "d": 1}, "size": size, "anywhere": plane is None}, start, until, procs)
    say(f"{len(P)} pictures of the film looked at, the board in {sum(len(p.ids) >= 10 for p in P)}")
    m = matches(P, lens, procs)
    say(f"{len(m)} times two of them have a place in common")
    s = Scene(P, m, film.board, lens, turning(film.folder, min(film.metas), before["boardless.json"]["gyroscope"]), size).solved()
    say(f"solved: {len(s.cam)} sightings, {np.median(s.e):.2f} px off at the median")
    line = Line(s)
    old = told_plane(plane) if plane else None
    report, lacks = judged(s, line, lens, old, say)
    pc = lambda x: " ".join(f"{100 * v:+6.2f}" for v in x)  # noqa: E731
    for r in report["ranges"]:
        say(f"at {r['at_m']} m, from one end of the line to the other: unsure by {' '.join(f'{100 * v:5.2f}' for v in r['unsure'])} %" + (f"; two halves of the film apart {pc(r['halves'])} %" if r["halves"] is not None else "") + (f"; as it was, off by {pc(r['before'])} %" if r["before"] is not None else ""))
    say(f"on flat things the ends of the line are {report['bent_px'][0]:+.1f} and {report['bent_px'][1]:+.1f} px off straight, as it was {report['bent_px_before'][0]:+.1f} and {report['bent_px_before'][1]:+.1f}")
    return files(s, line, before, size), report, lacks


if __name__ == "__main__":
    main()
