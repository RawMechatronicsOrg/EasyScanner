"""The things in a room: each once, with a name, its bounds, what it stands on and how likely it moves. For research/room/THINGS.md's things.json and things.bin.

    things = Things(points, eyes, names.certain)    # the finished room's points (Skin.cloud) and where the pictures were taken from
    for picture in pictures:                    # in the order of time
        things.see(picture, *names(rgb))        # names.py: its pieces, shares of the names for each, how much each is to be believed
    things.write(folder)

A thing is a heap of cubes of 25 mm. In each picture those of its cubes that should be seen there are looked for (what stands before them hides them) and
drawn into it; a piece that covers the same part of the picture is the same thing. So a thing that comes back into sight after minutes is met where it was
left. At the end every point of the room asks all pictures that see it whose it is.
Walls, floor and ceiling are told by the room's surface alone: a net calls a blank wall by what stands before it, and a piece drawn about a frame has
the wall in it that is seen through. World: the builder's, metres, z down.
"""

import json
import os
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from names import NAMES
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

CUBE, FINE = 0.025, 0.015  # m: a thing's cubes, and those that the room's points are gathered in
NEAR, FAR = 0.25, 3.0  # m, of a picture's depth that is used
CELL = 2  # pixels of the depth: a piece and a thing are held against each other so fine
OTHER = len(NAMES) - 1
ROOM = NAMES[:3]  # wall, floor, ceiling
NOBODY, PART, PIECE = -1, -2, -10  # what a piece of a picture became, where it is no thing: not used; part of a larger one; a part of thing k (PIECE - k). The room's own: -3 - which
SHEET, SHEETS = 0.035, 0.05  # m, half the thickness of the room's planes: to take them out of the pieces, and to call the points
FEWEST = 20  # small cubes of surface, 45 cm2: less is no thing
VISIT_S = 8.0  # not seen for so long, and seen again: another visit

# Of each kind: the longest side of such things, m, least and most; half of them stand elsewhere after so many days; and `on`: hangs on a wall, lies on
# the floor, holds what is in it, bears what lies on it. Sides are general knowledge, wide: a shelf of 20 cm is a box that stands in a shelf. Days: 2500 and 700 and 60 from tables
# of others; the 2 for all that is carried about is measured, two walks two days apart: 20 of 36 stood elsewhere, of what hardly moves none of 17. One workshop.
Kind = namedtuple("Kind", "least most half on")
KINDS = {
    "wall": Kind(0, 99, 2500, "bears"), "floor": Kind(0, 99, 2500, "bears"), "ceiling": Kind(0, 99, 2500, "bears"), "door": Kind(0.5, 2.4, 2500, "wall bears"), "window": Kind(0.4, 2.6, 2500, "wall bears"),
    "blind": Kind(0.4, 2.6, 2500, "wall bears"), "sill": Kind(0.5, 3, 2500, "bears"), "radiator": Kind(0.35, 2.2, 2500, "wall"), "shelf": Kind(0.5, 3, 700, "bears holds"), "table": Kind(0.45, 3, 700, "bears"),
    "chair": Kind(0.4, 1.4, 2, ""), "box": Kind(0.05, 1, 2, "holds"), "container": Kind(0.06, 0.8, 2, "holds"), "toolbox": Kind(0.2, 0.8, 2, "holds"), "panel": Kind(0.2, 2, 60, "wall bears"), "paper": Kind(0.03, 1.1, 2, "wall floor"),
    "marker board": Kind(0.04, 0.8, 2, "wall floor"), "monitor": Kind(0.3, 1.1, 60, ""), "keyboard": Kind(0.25, 0.6, 2, ""), "computer": Kind(0.3, 0.75, 60, ""), "printer": Kind(0.3, 0.8, 60, ""), "3D printer": Kind(0.25, 0.9, 60, ""),
    "speaker": Kind(0.12, 0.6, 60, ""), "lamp": Kind(0.15, 1.6, 60, ""), "tool": Kind(0.05, 0.8, 2, "wall"), "cable": Kind(0.08, 3, 2, "wall"), "bag": Kind(0.1, 1, 2, "holds"), "bottle": Kind(0.05, 0.5, 2, ""), "clothes": Kind(0.12, 1.7, 2, "wall floor"),
    "electronics": Kind(0.03, 1.3, 2, "wall"), "wood": Kind(0.15, 2.7, 2, ""), "rug": Kind(0.35, 3, 60, "floor bears"), "mechanism": Kind(0.1, 2, 60, ""), "other": Kind(0, 99, 2, "wall"),
}


def able(what):
    return np.array([what in KINDS[n].on for n in NAMES])


WALL, FLOOR, BEARS = able("wall"), able("floor"), able("bears")


@dataclass
class Picture:
    """Upright, as settle.py puts it into the room: its corrected `depth` (h, w), m, some 252 x 189, `K` of that (settle.Frame.K), and `pose`, world to that upright camera, 4 x 4:
    frame.upright @ mend.pose(frame.n, frame.pose). The picture that names.py is given shows the same, cut and turned alike. What the laser's line stains need not be told."""

    n: int
    t: float
    depth: np.ndarray
    K: np.ndarray
    pose: np.ndarray


def alike(p, q):
    """How much two are called the same, 0 to 1, by their shares of the names. That neither is called anything says nothing."""
    p, q = p[..., :OTHER], q[..., :OTHER]
    return (p * q).sum(-1) / np.sqrt((p * p).sum(-1) * (q * q).sum(-1)).clip(1e-9)


def seen(X, pic, near=0.035, more=0.025):
    """Which of the points X (n, 3) the picture sees: their numbers, pixels (u, v) and depths. They are seen where its depth is theirs."""
    K, P, (h, w) = pic.K, pic.pose, pic.depth.shape
    Y = X @ P[:3, :3].T + P[:3, 3]
    i = np.flatnonzero((Y[:, 2] > NEAR) & (Y[:, 2] < FAR))
    z = Y[i, 2]
    u, v = np.round(Y[i, 0] / z * K[0, 0] + K[0, 2]).astype(int), np.round(Y[i, 1] / z * K[1, 1] + K[1, 2]).astype(int)
    k = (u >= 2) & (v >= 2) & (u < w - 2) & (v < h - 2)
    i, u, v, z = i[k], u[k], v[k], z[k]
    k = np.abs(pic.depth[v, u] - z) < near + more * z
    return i[k], u[k], v[k], z[k]


def planes(P, N):
    """The room's own planes among points P with normals N, by the surface alone. The floor is the lowest wide level, the ceiling the highest; a wall is a
    wide upright plane, there where nothing was seen behind it: behind the front of a shelf is what stands in it.
    -> of each point 0 wall, 1 floor, 2 ceiling, -1 neither, and how far it is from that plane, m; and the walls: [(direction into the room, how far)]"""
    of, off, area = np.full(len(P), -1), np.zeros(len(P)), 0.8 * FINE**2  # m2 of surface to a point, about

    def peaks(x, least):
        h = ndimage.uniform_filter1d(np.histogram(x, np.arange(-9, 9, 0.02))[0].astype(float), 3) * 3 * area
        while h.max() > least:
            i = int(h.argmax())
            yield float(np.median(x[np.abs(x + 9 - 0.02 * i - 0.01) < SHEET]))
            h[max(0, i - 6):i + 7] = 0

    def told(on, which, d):
        of[on], off[on] = which, np.abs(d[on])

    for which, side, pick, least in ((1, N[:, 2] < -0.8, max, 0.5), (2, N[:, 2] > 0.8, min, 0.25)):
        at = [z for z in peaks(P[side, 2], least)]
        if at:
            told(side & (np.abs(P[:, 2] - pick(at)) < SHEETS), which, P[:, 2] - pick(at))
    level = [np.median(P[of == k, 2]) if (of == k).any() else None for k in (1, 2)]
    if None not in level and level[0] - level[1] < 1.5:  # a table top is no floor: only the larger of two levels that near is believed
        of[of == (1 if (of == 1).sum() < (of == 2).sum() else 2)] = -1
    side = np.abs(N[:, 2]) < 0.3
    if side.sum() < 100:
        return of, off, []
    turn, walls = np.angle(np.exp(4j * np.arctan2(N[side, 1], N[side, 0])).mean()) / 4, []
    for k in range(4):
        d = np.array([np.cos(turn + k * np.pi / 2), np.sin(turn + k * np.pi / 2)])
        f, x = side & (N[:, :2] @ d > 0.8), P[:, :2] @ d
        cell = np.floor(np.c_[P[:, :2] @ [-d[1], d[0]], P[:, 2]] / 0.1).astype(int)
        cell -= cell.min(0)
        cell = cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1]
        for x0 in peaks(x[f], 0.8):
            on = f & (np.abs(x - x0) < SHEET) & (of < 0)
            here, behind = (np.bincount(cell[m], minlength=cell.max() + 1) for m in (on, (x < x0 - 0.1) & (x > x0 - 1.5)))
            on &= (behind < 0.2 * here)[cell]
            # a plane behind a greater wall and alike turned is the blind of a window in its niche, a door in its frame
            if on.sum() * area > 0.7 and not any(e @ d > 0.9 and 0.04 < abs(y - x0) < 0.5 for e, y in walls):
                walls.append((d, x0))
                told(on, 0, x - x0)
    return of, off, walls


def facing(P, eyes):
    """Normals of the points P (n, 3), each to the side it was seen from: the nearest of `eyes`."""
    _, k = cKDTree(P).query(P, 16, workers=3)
    X = P[k] - P[k].mean(1, keepdims=True)
    N = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]
    to = eyes[cKDTree(eyes).query(P)[1]] - P
    return N * np.where((N * to).sum(1) < 0, -1, 1)[:, None]


class Cubes:
    """Which cubes belong to which thing: how often each was in the thing's piece, and how often it was seen beside it."""

    def __init__(self, low, high):
        self.low, self.dim = np.asarray(low, float), np.ceil((np.asarray(high) - low) / CUBE).astype(np.int64) + 1
        self.all = int(self.dim.prod())
        self.key, self.hit, self.miss = np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32)  # key: thing * all + cube, in order

    def of(self, X):
        """The numbers of the cubes that the points X lie in, -1 beyond the room."""
        i = np.floor((X - self.low) / CUBE).astype(np.int64)
        return np.where(((i >= 0) & (i < self.dim)).all(1), (i[:, 0] * self.dim[1] + i[:, 1]) * self.dim[2] + i[:, 2], -1)

    def tell(self, key, hit, miss):
        k, at = np.unique(np.concatenate([self.key, key]), return_inverse=True)
        self.hit, self.miss = (np.bincount(at, np.concatenate([a, b]), len(k)).astype(np.float32) for a, b in ((self.hit, hit), (self.miss, miss)))
        self.key = k

    def now(self):
        """(thing, cube, its middle) of all that are held to belong to one."""
        k = self.key[self.hit > 0.7 * self.miss]
        c = k % self.all
        return k // self.all, c, self.low + (np.stack([c // (self.dim[1] * self.dim[2]), c // self.dim[2] % self.dim[1], c % self.dim[2]], 1) + 0.5) * CUBE

    def rename(self, to):
        """`to`: the new number of each thing."""
        k, h, m = to[self.key // self.all] * self.all + self.key % self.all, self.hit, self.miss
        self.key, self.hit, self.miss = np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32)
        self.tell(k, h, m)


class Pairs(dict):
    """How often something was true of two things."""

    def count(self, ids, true):
        for i, j in np.argwhere(np.triu(true, 1)):
            k = int(ids[i]), int(ids[j])
            self[k] = self.get(k, 0) + 1


class Things:
    def __init__(self, points, eyes, certain=None):
        """`points` (n, 3): the finished room's, in the order of things.bin; `eyes` (m, 3): where its pictures were taken from; `certain`: how a name's share
        tells how likely it is right, names.py has it for its nets. Without it that stays unsaid."""
        self.certain = certain
        self.points = np.asarray(points, np.float32)
        i = np.floor(self.points / FINE).astype(np.int64)
        i -= i.min(0)
        d = i.max(0) + 1
        _, self.of, many = np.unique((i[:, 0] * d[1] + i[:, 1]) * d[2] + i[:, 2], return_inverse=True, return_counts=True)
        self.P = np.stack([np.bincount(self.of, a) / many for a in self.points.T], 1)  # of the points in one small cube one
        self.N = facing(self.P, np.asarray(eyes, float))
        self.flat, off, self.walls = planes(self.P, self.N)
        self.cubes = Cubes(self.P.min(0) - 0.1, self.P.max(0) + 0.1)
        self.own = np.zeros(self.cubes.dim, np.uint8)  # cubes that are the room's own, and those beside them: 1 wall, 2 floor, 3 ceiling
        for k in range(3):
            a = np.zeros(self.cubes.dim, bool)
            a.ravel()[self.cubes.of(self.P[(self.flat == k) & (off < SHEET)])] = True
            self.own[ndimage.binary_dilation(a, ndimage.generate_binary_structure(3, 1)) & (self.own == 0)] = k + 1
        self.views, self.said, self.next = {}, {}, 0  # thing: [(picture, t, shares, weight, where from)]; thing: sum of shares by weight, and of the weights
        self.same, self.within, self.joint, self.apart = Pairs(), Pairs(), Pairs(), Pairs()
        self.pictures = []  # [Picture, its pieces as they were used, what each became, the name of every pixel]

    def called(self, i):
        """The shares of thing i's names by all its views till now."""
        return self.said[i][:-1] / self.said[i][-1]

    # ── a picture ──

    def see(self, pic, masks, p, trust, every):
        """`masks` (n, any size) of the picture's pieces, `p` (n, names) the shares of the names for each, `trust` (n,) 0 to 1; `every` (any size): the name of
        every pixel, its number, -1: not known."""
        h, w = pic.depth.shape
        M = np.stack([cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5 for m in masks]) if len(masks) else np.zeros((0, h, w), bool)
        k = M.sum((1, 2)) >= 40
        M, p, trust = M[k], np.asarray(p, float)[k], np.asarray(trust, float)[k]
        got = self._see(pic, M, p, trust) if len(M) else np.zeros(0, int)
        self.pictures.append([pic, (np.packbits(M), M.shape), got, cv2.resize(np.asarray(every, np.int8), (w, h), interpolation=cv2.INTER_NEAREST)])
        if len(self.pictures) % 10 == 0:
            self.join()

    def _see(self, pic, M, p, trust):
        """-> what each piece became. What of the room's own planes is in a piece goes out of it (M is changed)."""
        D, K = pic.depth, pic.K
        g = np.zeros_like(D)  # the edge of a thing is smeared between it and what is behind it
        g[1:-1, 1:-1] = np.maximum(np.abs(D[2:, 1:-1] - D[:-2, 1:-1]), np.abs(D[1:-1, 2:] - D[1:-1, :-2]))
        good = (D > NEAR) & (D < FAR) & (g < 0.06 * D)
        good[:2] = good[-2:] = good[:, :2] = good[:, -2:] = False
        v, u = np.nonzero(good)
        z = D[v, u]
        cube = np.full(D.shape, -1, np.int64)
        cube[v, u] = self.cubes.of((np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1) - pic.pose[:3, 3]) @ pic.pose[:3, :3])
        got, top = self._parts(M, p), p.argmax(1)
        k = (got == NOBODY) & (p[:, :3].sum(1) > 0.5)
        got[k] = -3 - p[k, :3].argmax(1)  # called wall, floor or ceiling: no thing, and only where no plane was found is it asked what the net says
        own = np.where(cube >= 0, self.own.ravel()[np.maximum(cube, 0)], 0)
        for i in np.flatnonzero(got == NOBODY):
            on = np.bincount(own[M[i] & (cube >= 0)], minlength=4)
            k = int(on[1:].argmax())
            if on[k + 1] > 0.6 * max(1, on.sum()):  # it lies in the room's own surface: a thing only if it is called one that hangs or lies there
                small = NAMES[top[i]] in ("electronics", "tool", "cable", "other") and p[i].max() < 0.35
                if not (WALL if k == 0 else FLOOR)[top[i]] or small:
                    got[i] = -3 - k
            else:  # it stands before it: what is seen of the wall through it or past it is not it
                M[i] &= own == 0
        live, area = np.flatnonzero(got == NOBODY), M.sum((1, 2))
        if not len(live):
            return got
        flat = np.full(D.shape, -1)  # whose each pixel is: the smaller lies before the greater
        for i in live[np.argsort(-area[live])]:
            flat[M[i]] = i
        thing, c, X = self.cubes.now()
        k, u, v, z = seen(X, pic)
        ok = good[v, u]
        k, u, v, z = k[ok], u[ok], v[ok], z[ok]
        thing, c = thing[k], c[k]
        here, at = np.unique(thing, return_inverse=True)
        A, B = self._drawn(M[live], good, here, at, u, v, CUBE / 2 * K[0, 0] / z)
        both, a, b = B @ A.T, A.sum(1), B.sum(1)
        of_thing, of_piece, iou = both / np.maximum(b[:, None], 1), both / np.maximum(a[None], 1), both / np.maximum(a[None] + b[:, None] - both, 1)
        Q = np.stack([self.called(i) for i in here]) if len(here) else np.zeros((0, len(NAMES)))
        agree = alike(Q[:, None], p[live][None])
        fit = iou + 0.12 * (agree - 0.5)
        fit[(iou < 0.22) & ~((of_thing > 0.6) & (of_piece > 0.35)) | (b[:, None] < 6)] = -1
        taken, used = np.full(len(here), -1), np.zeros(len(live), bool)
        for i, j in zip(*np.unravel_index(np.argsort(-fit, axis=None), fit.shape)):
            if fit[i, j] < 0.16:
                break
            if taken[i] < 0 and not used[j]:
                taken[i], used[j], got[live[j]] = j, True, here[i]
        # a piece that lies on a thing it was not taken for: a part of it, or something of its own
        for j in np.flatnonzero(~used) if len(here) else ():
            i = int(np.argmax(of_piece[:, j] - 0.2 * (fit[:, j] < 0)))
            if of_piece[i, j] > 0.75 and (agree[i, j] > 0.75 or top[live[j]] == OTHER and not BEARS[Q[i].argmax()]):
                got[live[j]] = PIECE - here[i]
        if len(here) > 1:
            has, over, less = taken >= 0, B @ B.T, np.minimum(b[:, None], b[None])
            under = (np.where(has[None], of_thing[:, taken], 0) > 0.75) & ~has[:, None] & has[None] & (b[:, None] > 10)
            self.apart.count(here, has[:, None] & has[None])
            self.joint.count(here, under | under.T)
            self.same.count(here, (over > 0.4 * (b[:, None] + b[None] - over)) & (less > 8))
            self.within.count(here, (over > 0.6 * less) & (less > 8))
        eye, tell = -pic.pose[:3, :3].T @ pic.pose[:3, 3], []
        for m in live[got[live] > PIECE]:
            mine = np.unique(cube[(flat == m) & (cube >= 0)])
            if got[m] == NOBODY:
                if len(mine) < 6:
                    got[m] = PART
                    continue
                got[m], self.next = self.next, self.next + 1
                self.views[got[m]], self.said[got[m]] = [], 0
            i, k = got[m], (thing == got[m]) & ~M[m][v, u]  # what of it is seen and was left out by the piece
            tell += [(i * self.cubes.all + mine, 1, 0), (i * self.cubes.all + c[k], 0, 1)]
            rim = M[m][:3].any() or M[m][-3:].any() or M[m][:, :3].any() or M[m][:, -3:].any()
            weight = max(1e-3, float(np.sqrt(min(area[m], 6000) / 6000) * trust[m] * (0.45 if rim else 1)))
            self.views[i].append((pic.n, pic.t, p[m], weight, eye))
            self.said[i] = self.said[i] + weight * np.r_[p[m], 1]
        if tell:
            self.cubes.tell(np.concatenate([k for k, _, _ in tell]), *(np.concatenate([np.full(len(t[0]), t[i], np.float32) for t in tell]) for i in (1, 2)))
        return got

    @staticmethod
    def _parts(M, p):
        """What is a part of a greater piece of the same picture, and is called the same or nothing, is no thing of its own."""
        F, area, top, got = M.reshape(len(M), -1).astype(np.float32), M.sum((1, 2)), p.argmax(1), np.full(len(M), NOBODY)
        both = F @ F.T
        for i in np.argsort(area):
            for j in np.argsort(-area):
                if area[j] > area[i] and got[j] != PART and both[i, j] > 0.8 * area[i]:
                    if alike(p[i], p[j]) > 0.7 or top[i] == OTHER and not BEARS[top[j]] or both[i, j] > 0.75 * area[j]:
                        got[i] = PART
                        break
        return got

    @staticmethod
    def _drawn(M, good, here, at, u, v, r):
        """The pieces and the things' cubes that are seen, both in cells of the picture: (pieces, cells), (things, cells)."""
        h, w = good.shape
        H, W = -(-h // CELL), -(-w // CELL)
        small = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)  # noqa: E731
        B = np.zeros((len(here), H, W), np.float32)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                B[at, ((v + a * r) / CELL).clip(0, H - 1).astype(int), ((u + b * r) / CELL).clip(0, W - 1).astype(int)] = 1
        return np.stack([small(m & good) for m in M]).reshape(len(M), H * W), (B * (small(good) > 0.4)).reshape(len(here), H * W)

    # ── which of them are one ──

    def join(self):
        """Things that turned out to be one: in one place; one in the other and called as it; both under one piece again and again."""
        pairs, to = {k: [d.get(k, 0) for d in (self.same, self.within, self.joint, self.apart)] for k in {*self.same, *self.within, *self.joint}}, {}
        for (i, j), (s, w, a, b) in sorted(pairs.items(), key=lambda x: -x[1][0] - x[1][2]):
            i, j = self._goes(to, i), self._goes(to, j)
            if i == j or i not in self.views or j not in self.views:
                continue
            p, q = self.called(i), self.called(j)
            like, name, other = alike(p, q), p.argmax(), q.argmax()
            enough = 0.9 if BEARS[name] or BEARS[other] else 0.75
            if s >= 2 and s > 3 * b and like > 0.5 or w >= 3 and w > 3 * b and name == other != OTHER and like > enough or a >= 3 and a > 4 * b and like > enough:
                self._one(to, i, j)
        self._rename(to)

    @staticmethod
    def _goes(to, i):
        while i in to:
            i = to[i]
        return i

    def _one(self, to, i, j):
        to[j] = i
        self.views[i] = sorted(self.views[i] + self.views.pop(j), key=lambda v: v[1])
        self.said[i] = self.said[i] + self.said.pop(j)

    def _rename(self, to):
        if not to:
            return
        new = np.array([self._goes(to, i) for i in range(self.next)])
        self.cubes.rename(new)
        for p in self.pictures:
            p[2] = np.array([new[i] if i >= 0 else PIECE - new[PIECE - i] if i <= PIECE else i for i in p[2]], int)
        for d in (self.same, self.within, self.joint, self.apart):
            old = dict(d)
            d.clear()
            for (i, j), c in old.items():
                i, j = sorted((int(new[i]), int(new[j])))
                if i != j:
                    d[i, j] = d.get((i, j), 0) + c

    def votes(self):
        """Every point of the room asks the pictures that see it whose it is. -> points, whose (the room's own: `next` + which), how often; how often each was seen"""
        key, many, sight = [], [], np.zeros(len(self.P))
        for pic, (bits, shape), got, _ in self.pictures:
            flat = np.full(pic.depth.shape, -1)
            if len(got):
                M = np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape).astype(bool)
                for i in np.argsort(-M.sum((1, 2))):
                    if got[i] not in (NOBODY, PART):
                        flat[M[i]] = got[i] if got[i] >= 0 else PIECE - got[i] if got[i] <= PIECE else self.next - 3 - got[i]
            i, u, v, _ = seen(self.P, pic, 0.025, 0.02)
            sight[i] += 1
            w = flat[v, u]
            key.append((i[w >= 0] * (self.next + 3) + w[w >= 0]).astype(np.int64))
            if len(key) > 40:
                key = [np.concatenate(key)]
        key, many = np.unique(np.concatenate(key), return_counts=True) if key else (np.zeros(0, np.int64), np.zeros(0))
        return key // (self.next + 3), key % (self.next + 3), many, sight

    def doubles(self, point, whose, many):
        """Things that claim the same points of the surface are one: met anew as another, or a part that is called as the whole."""
        k, to = (whose < self.next) & (many >= 2), {}
        A = csr_matrix((np.ones(k.sum(), np.float32), (point[k], whose[k])), shape=(len(self.P), self.next))
        co, n = (A.T @ A).tocoo(), np.asarray(A.sum(0)).ravel()
        k = (co.row < co.col) & (np.minimum(n[co.row], n[co.col]) >= 12)
        both, less = co.data / (n[co.row] + n[co.col] - co.data), co.data / np.minimum(n[co.row], n[co.col])
        for both, less, i, j in sorted(zip(both[k], less[k], co.row[k], co.col[k]), reverse=True):
            i, j = self._goes(to, int(i)), self._goes(to, int(j))
            if less <= 0.4 or i == j or i not in self.views or j not in self.views:
                continue
            i, j = (j, i) if n[i] < n[j] else (i, j)
            p, q = self.called(i), self.called(j)
            a, b = p.argmax(), q.argmax()
            if both > 0.5 or less > 0.7 and a == b != OTHER and alike(p, q) > 0.75 or less > 0.9 and (b == OTHER or b < 3) and not BEARS[a] and len(self.views[j]) < 0.3 * len(self.views[i]):
                self._one(to, i, j)
        self._rename(to)
        return bool(to)

    # ── at the end ──

    def finish(self):
        """-> of each point of the room its thing's number, and the things as THINGS.md has them."""
        self.join()
        point, whose, many, sight = self.votes()
        if self.doubles(point, whose, many):
            point, whose, many, sight = self.votes()
        # whose most of them say it is, if that is three in ten of those that see it
        o = np.lexsort((many, point))
        o = o[np.r_[point[o][1:] != point[o][:-1], True]] if len(o) else o
        o = o[(many[o] >= 2) & (many[o] > 0.3 * sight[point[o]])]
        of = np.full(len(self.P), NOBODY)
        of[point[o]] = whose[o]
        self._room(of)
        self._by_name(of, point, whose, many)
        label, out = np.full(len(self.P), NOBODY), []
        for i in sorted(self.views, key=lambda i: self.views[i][0][1]):
            k = np.flatnonzero(of == i)
            if len(k) < FEWEST or len(self.views[i]) < 2:
                continue
            heap = heaps(self.P[k])
            size = np.bincount(heap)
            k = k[size[heap] >= max(FEWEST // 2, 0.1 * size.max())]
            label[k] = len(out)
            out.append(self._told(len(out), i, k))
        for j, name in enumerate(ROOM):
            k = of == self.next + j
            if k.any():
                label[k] = len(out)
                out.append({"id": len(out), "name": name, "second": None, "certainty": None, "views": None, "visits": None, "seen_s": None, "bounds": None})
        for t, (parent, by) in zip(out, parents(self.P, self.N, label, out, self.walls)):
            t["parent"], t["by"] = parent, by
        for t in out:
            half = KINDS[t["name"]].half
            t["group"], t["moves"] = "fixed" if half >= 2000 else "hardly" if half >= 60 else "often", {"week": round(moves(out, t["id"]), 2), "seen": None}
            t["shape"] = t["refused"] = None
        return label[self.of], out

    def _room(self, of):
        """What lies in a plane of the room is the room, whatever it was called, if that is not something that hangs or lies there; `of` is changed."""
        for i in np.unique(of[(of >= 0) & (of < self.next)]):
            m, p = of == i, self.called(i)
            on, name = np.bincount(self.flat[m] + 1, minlength=4)[1:], p.argmax()
            k, area = int(on.argmax()), on.max() * 0.8 * FINE**2
            hangs = (WALL if k == 0 else FLOOR)[name] and (area < 0.35 or p.max() > 0.3) and (area < 1.5 or NAMES[name] in ("door", "window", "blind", "panel") and p.max() > 0.3)
            if on[k] > 0.6 * m.sum() and not hangs:
                of[m] = np.where(self.flat[m] == k, self.next + k, NOBODY)
        free = (of == NOBODY) | (of >= self.next)
        of[free] = np.where(self.flat[free] >= 0, self.next + self.flat[free], np.where(of[free] == self.next, self.next, NOBODY))

    def _by_name(self, of, point, whose, many):
        """What no thing holds is asked by name, in all pictures that see it. Is it wall, floor or ceiling, then it is that: the planes do not reach all of them. Else it is
        the thing of that name that claims it most, though too few pictures say so for it to have it by itself. `of` is changed."""
        free = np.flatnonzero(of == NOBODY)
        said, at = np.zeros((len(free), len(NAMES)), np.int32), np.full(len(of), -1)
        at[free] = np.arange(len(free))
        for pic, _, _, every in self.pictures:
            i, u, v, _ = seen(self.P[free], pic, 0.025, 0.02)
            k = every[v, u] >= 0
            np.add.at(said, (i[k], every[v[k], u[k]]), 1)
        most = said.argmax(1)
        sure = said.max(1) > 0.5 * said.sum(1)
        of[free] = np.where(sure & (most < 3), self.next + most, NOBODY)
        k = (at[point] >= 0) & (whose < self.next)
        q, i, n = at[point[k]], whose[k], many[k]
        called = np.full(self.next + 1, -1)
        for j in self.views:
            called[j] = self.called(j).argmax()
        k = sure[q] & (called[i] == most[q])
        q, i, n = q[k], i[k], n[k]
        o = np.lexsort((n, q))
        of[free[q[o]]] = i[o]  # the last that is written is the one with most

    def _told(self, number, i, k):
        v, b = self.views[i], bounds(self.P[k])
        p = by_all(v, np.median(self.P[k], 0), max(b["size"]))
        first, second = np.argsort(-p)[:2]
        sure = self.certain and round(float(1 / (1 + np.exp(-(self.certain[0] * p[first] + self.certain[1])))), 2)
        t = np.array([x[1] for x in v])
        return {"id": number, "name": NAMES[first], "second": NAMES[second], "certainty": sure,
                "views": len(v), "visits": int(1 + (np.diff(t) > VISIT_S).sum()), "seen_s": [round(float(t[0]), 1), round(float(t[-1]), 1)], "bounds": b}

    def write(self, folder):
        return write(folder, *self.finish())


def write(folder, label, things):
    """things.json and things.bin beside the room.ply whose points these are. -> how many things"""
    count = np.bincount(label[label >= 0], minlength=len(things))
    order = "id name second certainty group moves parent by views visits seen_s count bounds shape refused".split()
    up = np.array([1, -1, -1])  # room.ply has z up
    for t in things:
        t["count"] = int(count[t["id"]])
        if t["bounds"]:
            a = -t["bounds"].pop("angle") / 2
            t["bounds"] = {"centre": [round(float(x), 3) for x in t["bounds"]["centre"] * up], "size": [round(float(x), 3) for x in t["bounds"]["size"]], "turn": [0.0, 0.0, round(float(np.sin(a)), 5), round(float(np.cos(a)), 5)]}
    told = {"version": 1, "room": "room.ply", "points": len(label), "things": [{k: t[k] for k in order} for t in things]}
    files = {"things.bin": np.where(label < 0, 65535, label).astype("<u2").tobytes(), "things.json": json.dumps(told, ensure_ascii=False, indent=1, allow_nan=False).encode()}
    for name, b in files.items():
        (Path(folder) / f"{name}.new").write_bytes(b)
    for name in files:  # whole, or as they were before
        os.replace(Path(folder) / f"{name}.new", Path(folder) / name)
    return len(things)


def heaps(X, gap=0.06):
    """Which heap each of the points X is of, heaps parted by more than `gap`."""
    i = np.floor(X / (gap / 2)).astype(int)
    i -= i.min(0) - 1
    g = np.zeros(i.max(0) + 2, bool)
    g[tuple(i.T)] = True
    return ndimage.label(ndimage.binary_dilation(g, np.ones((3, 3, 3))), np.ones((3, 3, 3)))[0][tuple(i.T)] - 1


def bounds(X):
    """The upright box about points, turned about z by `angle`; the outermost hundredth is left out."""
    lo, hi = np.quantile(X, [0.01, 0.99], 0)
    k = ((X >= lo) & (X <= hi)).all(1)
    (x, y), (a, b), turn = cv2.minAreaRect((X[k] if k.sum() > 8 else X)[:, :2].astype(np.float32))
    return {"centre": np.array([x, y, (lo[2] + hi[2]) / 2]), "size": np.array([a, b, hi[2] - lo[2]]), "angle": np.radians(turn)}


def by_all(views, middle, longest):
    """The shares of the names by all `views` of a thing at `middle`. A view is a direction, steps of 15 degrees, near and far: thirty pictures from one place
    are one witness. A name that does not go with the longest side, m, counts less."""
    d = np.stack([v[4] for v in views]) - middle
    r = np.linalg.norm(d, axis=1).clip(1e-6)
    k = np.unique(np.c_[np.degrees(np.arctan2(d[:, 1], d[:, 0])) // 15, np.degrees(np.arcsin(d[:, 2] / r)) // 15, r > 1.2], axis=0, return_inverse=True)[1].ravel()
    p, w, n = np.stack([v[2] for v in views]), np.array([v[3] for v in views]), k.max() + 1
    best = np.zeros(n)
    np.maximum.at(best, k, w)
    by = np.stack([np.bincount(k, w * a, n) for a in p.T], 1) / np.bincount(k, w, n)[:, None]
    p = (best[:, None] * by).sum(0)
    p[:3] = 0
    for i, m in enumerate(NAMES):
        least, most = KINDS[m][:2]
        p[i] *= 0.15 if longest > 2.2 * most else 0.5 if longest > 1.25 * most else 0.2 if longest < 0.6 * least else 0.5 if longest < least else 1  # two side by side may be joined
    return p / p.sum()


def moves(things, i, days=7, met=()):
    """The chance that thing i stands elsewhere after so many days: by its kind, and with what it stands on or in."""
    t = things[i]
    p = 1 - 0.5 ** (days / KINDS[t["name"]].half)
    if t["by"] in ("stands on", "in") and t["parent"] not in met:
        p = 1 - (1 - p) * (1 - moves(things, t["parent"], days, (*met, i)))
    return p


def parents(P, N, label, things, walls=()):
    """What each thing stands on, hangs on or is in: [(number, how) or (None, None)]. Not told where its foot was not seen, or nothing level under it."""
    at = [np.flatnonzero(label == t["id"]) for t in things]
    room = {t["name"]: t["id"] for t in things if t["bounds"] is None}
    trees, size = [cKDTree(P[k]) if len(k) > 60 else None for k in at], [np.prod(t["bounds"]["size"]) if t["bounds"] else np.inf for t in things]
    tops = [levels(P[k], N[k]) if len(k) > 60 and (t["bounds"] or t["name"] == "floor") else [] for k, t in zip(at, things)]
    out = [(None, None)] * len(things)
    for t in things:
        i, X = t["id"], P[at[t["id"]]]
        if not t["bounds"] or len(X) < 12:
            continue
        kind, foot = KINDS[t["name"]], float(np.quantile(X[:, 2], 0.96))
        under = X[X[:, 2] > foot - max(0.05, 0.35 * np.ptp(X[:, 2]))][:, :2]
        reach = [(0.08, 0.12) if b["name"] == "floor" else (0.03, 0.045) for b in things]  # to the floor further: its own cubes went out of the pieces, and a foot with them
        on = [(abs(z - foot), j) for j, some in enumerate(tops) if j != i and len(at[j]) > 0.5 * len(X) for z, xy in some if -reach[j][0] <= z - foot <= reach[j][1] and inside(xy, under) > 0.5]
        holds = [(size[j], j) for j, b in enumerate(things) if j != i and "holds" in KINDS[b["name"]].on and size[i] < 0.3 * size[j] and b["bounds"] and lies_in(X, b["bounds"]) > 0.8]
        hang = None
        if "wall" in kind.on or not on:  # its back at a board over most of it, or at a wall's plane over a good part
            boards = [j for j, b in enumerate(things) if b["name"] == "panel" and j != i and trees[j] is not None and len(at[j]) > len(X) and (trees[j].query(X, distance_upper_bound=0.045)[0] < 0.045).mean() > 0.6]
            off = [X[:, :2] @ d - x for d, x in walls]
            hang = boards[0] if boards else room.get("wall") if any(np.quantile(a, 0.1) > -0.05 and (a < 0.045).mean() > 0.3 and np.quantile(a, 0.9) < 0.35 for a in off) else None
        if holds and t["name"] not in ("shelf", "table", "door", "window"):
            out[i] = min(holds)[1], "in"
        elif hang is not None and t["name"] not in ("table", "shelf"):
            out[i] = hang, "hangs on"
        elif on:
            out[i] = min(on)[1], "stands on"
    for i, (j, _) in enumerate(out):  # of two that stand on each other the higher one does
        if j is not None and out[j][0] == i:
            out[i if P[at[i], 2].mean() > P[at[j], 2].mean() else j] = None, None
    return out


def levels(P, N):
    """The level tops among a thing's points: [(height, the points on it seen from above)]."""
    P, out = P[N[:, 2] < -0.8], []
    if len(P) < 20:
        return out
    low = P[:, 2].min() - 0.02
    h = ndimage.uniform_filter1d(np.histogram(P[:, 2], np.arange(low, P[:, 2].max() + 0.03, 0.01))[0].astype(float), 3) * 3
    while h.max() > 20:
        i = int(h.argmax())
        k = np.abs(P[:, 2] - low - 0.01 * i - 0.005) < 0.025
        if k.any():
            out.append((float(np.median(P[k, 2])), P[k, :2]))
        h[max(0, i - 5):i + 6] = 0
    return out


def inside(xy, at, reach=0.06):
    """The share of the points `at` within the outline of the points `xy`: what stands on a top hides it from below."""
    if len(xy) < 3:
        return 0.0
    hull = cv2.convexHull(xy.astype(np.float32))
    return float(np.mean([cv2.pointPolygonTest(hull, (float(a), float(b)), True) > -reach for a, b in np.unique((at / 0.03).round(), axis=0) * 0.03]))


def lies_in(X, b):
    """The share of the points X within the bounds `b`."""
    c, s = np.cos(b["angle"]), np.sin(b["angle"])
    Y = (X - b["centre"]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return float((np.abs(Y) < b["size"] / 2 + 0.03).all(1).mean())
