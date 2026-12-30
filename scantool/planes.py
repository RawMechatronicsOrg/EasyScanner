"""What is flat in a finished room: floor, ceiling, walls and every larger plane, each with its outline; and for one thing whose points are known a
plain shape: a plane, a box or a cylinder. What of it was measured and what the shape only completes is told apart; so is how far laser that had
no say in it is off, and how sure it is. What does not fit is refused, and why.

The grid says where to look and what is empty, the laser where exactly. By form alone a box is not believed: of real things too many that are
none look like one. Somebody else (a net's name) says that it is a box or round; then only the fit is in question.

A plane is no better than the grid where the laser passed (it was tried as a ruler for the depth: nothing gained, or worse): use it to tell what
stands where, not to mend the room. Places are the grid's, z down; shapes come out in the frame of room.ply: x, -y, -z."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

KNOWN = 2.0  # of a cube's weight: less is hearsay
CELL = 0.03  # m: cells of a plane's own picture
NEAR, ALIKE = 0.02, 0.88  # m, cosine: so near a plane, and facing so much as it does, a point is of it
PIECE_S, GROUP = 5.0, 0.15  # s, m: the laser's points so near each other in time and place are one opinion, for they have their error in common
VISIT_S = 15.0  # lines so far apart in time are of two visits, each with an error of the way of its own:
WAY, TURN = 0.008, 0.012  # m, rad: so large
BEND = 0.006  # m: and a plane is bent by it, which over its extent looks like a tilt: with this two sigma held in 97 of 100 between two walks
WRONG = 0.02  # m: laser that had no say in it is further off at the median: then the plane is not there
UPRIGHT, LEVEL = np.sin(np.radians(6)), np.cos(np.radians(3))
FLIP = np.array([1, -1, -1.0])  # to the frame of room.ply

ON, DEEP, RIM = 0.022, 0.035, 0.014  # m: a face is measured where the surface is no further; is not there where it was seen to be empty so deep; ends where it falls off so much
SURE = 0.35, 4.0, 18.0  # empty is believed with this share of the weight before the face, never under the second, always over the third: behind a
# surface only a picture with a wrong depth says anything, and nobody outvotes it
EDGE = 0.012  # m, one sigma: an end that is known only by where the surface stops
WIDER, LEAST = 1.5, 0.015  # a box's sizes are off by more than its ends say, m: so two sigma held in 92 to 95 of 100 made-up boxes
MISFIT = dict(box=4.3, cylinder=3.5)  # of place (8 mm) and facing (20 deg) together, over a thing's points: what parts a body from what is none best. With names that
# are right in four of five, some 7 or 8 bodies in 100 then are none (made-up rooms); wider, a ball passes for a tube


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def frame_of(n, up):
    """Two directions in the plane of normal n: level and upward where it stands."""
    if abs(n @ up) < 0.8:
        v = unit(up - (up @ n) * n)
        return np.stack([np.cross(v, n), v])
    u = np.eye(3)[np.argmin(np.abs(n))]
    u = unit(u - (u @ n) * n)
    return np.stack([u, np.cross(n, u)])


class Cloud:
    """Points and which way they face, here and on the card."""

    def __init__(self, P, N, device):
        self.P, self.N = np.asarray(P, float).reshape(-1, 3), np.asarray(N, float).reshape(-1, 3)
        self.p, self.n = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (self.P, self.N))

    def on(self, n, d, near=NEAR, alike=ALIKE, free=None):
        """Numbers of those that lie on the plane n @ x = d and face as it does."""
        n = torch.as_tensor(n, dtype=torch.float32, device=self.p.device)
        k = ((self.p @ n - d).abs() < near) & (self.n @ n > alike)
        return torch.nonzero(k if free is None else k & free)[:, 0].cpu().numpy()


class Scene:
    """A finished room. `room`: fuse.Room; `laser`, `held`: points (n, 3) m, the time and the range of each: those that made the room, and those
    kept back from it; `eyes` (n, 3): where the cameras were; `up`: about."""

    def __init__(self, room, laser=None, held=None, eyes=None, up=(0, 0, -1.0)):
        self.far, self.weight, self.size, self.band, self.device = room.far, room.weight, room.size, room.band, room.far.device
        self.low, self.up = torch.as_tensor(room.low, dtype=torch.float32, device=self.device), unit(np.asarray(up, float))
        self.top = torch.tensor(self.far.shape, device=self.device) - 1
        P = torch.as_tensor(room.surface(KNOWN)[0], dtype=torch.float32, device=self.device)
        N, ok = self.normals(P)
        if eyes is not None and len(P):
            ok = ok & self._faced(P, N, torch.as_tensor(np.asarray(eyes, np.float32), device=self.device))
        self.surface = Cloud(P[ok].cpu().numpy(), N[ok].cpu().numpy(), self.device)
        self.laser, self.piece, self.off = self._points(laser, 3.0)
        self.held = self._points(held, 1.8, thin=False)[0]

    def _points(self, a, most, thin=True):
        """Of the laser one point for each cm and piece of time: a line that stood still is not a hundred opinions. -> Cloud, piece, sigma in m"""
        if a is None or not len(a[0]):
            return Cloud(np.zeros((0, 3)), np.zeros((0, 3)), self.device), np.zeros(0, int), np.zeros(0)
        X, t, z = (np.asarray(k, float) for k in a)
        ok = (z > 0.2) & (z < most)
        X, t, z = X[ok], (t[ok] / PIECE_S).astype(int), z[ok]
        if thin and len(X):
            _, k = np.unique(np.c_[np.floor(X / 0.01).astype(int), t], axis=0, return_index=True)
            X, t, z = X[k], t[k], z[k]
        N, ok = self.normals(torch.as_tensor(X, dtype=torch.float32, device=self.device))
        return Cloud(X, torch.where(ok[:, None], N, 0).cpu().numpy(), self.device), t, 0.004 + 0.008 * z**2  # the way's error, and a part of a pixel that grows with the range

    @torch.inference_mode()
    def normals(self, X, reach=2):
        """Which way the surface near X (n, 3) faces, out of the matter: a plane through what the cubes about it say, those only that know. -> (n, 3),
        whether it can be told"""
        r = torch.arange(-reach, reach + 1, device=self.device)
        o = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).view(-1, 3)
        o = o[(o**2).sum(1) <= (reach + 0.3) ** 2]
        near, M = torch.exp(-(o**2).sum(1) / (2 * 1.2**2)), torch.cat([torch.ones((len(o), 1), device=self.device), o.float()], 1)
        MM, out, sure = torch.einsum("ki,kj->kij", M, M).view(len(o), 16), [X[:0]], [torch.zeros(0, dtype=torch.bool, device=self.device)]
        for x in X.split(50_000):
            i = ((x - self.low) / self.size - 0.5).round().long()[:, None] + o
            inside = ((i >= 0) & (i <= self.top)).all(-1)
            k = tuple(torch.minimum(i.clamp(min=0), self.top).unbind(-1))
            f = self.far[k].float()
            w = near * inside * (self.weight[k] > KNOWN) * (f.abs() < 0.97)
            g = torch.linalg.solve((w @ MM).view(-1, 4, 4) + 0.02 * torch.eye(4, device=self.device), ((w * f) @ M)[..., None])[:, 1:, 0]
            out.append(torch.nn.functional.normalize(g, dim=1)), sure.append((w.sum(1) > 2) & (g.norm(dim=1) > 0.08))
        return torch.cat(out), torch.cat(sure)

    @torch.inference_mode()
    def _faced(self, P, N, eyes, many=150):
        """Whether some camera was before each point's face: a sheet that shows its back to all of them lies between two wrong depths."""
        eyes, out = eyes[torch.linspace(0, len(eyes) - 1, min(many, len(eyes)), device=self.device).long()], []
        for p, n in zip(P.split(50_000), N.split(50_000)):
            v = eyes[None] - p[:, None]
            r = v.norm(dim=2)
            out.append((((v * n[:, None]).sum(2) > 0.1 * r) & (r < 3.5)).any(1))
        return torch.cat(out)

    @torch.inference_mode()
    def at(self, X, between=True):
        """How far the surface is at X (.., 3), m, NaN where not all cubes about it know (`between`), or as the nearest cube has it; and that one's weight."""
        q = (torch.as_tensor(np.asarray(X, np.float32), device=self.device).view(-1, 3) - self.low) / self.size
        i = q.floor().long()
        ok = ((i >= 0) & (i <= self.top)).all(1)
        k = tuple(torch.where(ok[:, None], i, 0).unbind(1))
        w = torch.where(ok, self.weight[k].float(), 0.0)
        if between:
            q, d, all_known = q - 0.5, 0.0, torch.ones_like(ok)
            i = q.floor().long()
            for a in range(8):
                o = torch.tensor([a >> 2 & 1, a >> 1 & 1, a & 1], device=self.device)
                j, share = i + o, torch.where(o.bool(), q - i, 1 - (q - i)).prod(1)
                inside = ((j >= 0) & (j <= self.top)).all(1)
                j = tuple(torch.where(inside[:, None], j, 0).unbind(1))
                d, all_known = d + share * self.far[j].float(), all_known & inside & (self.weight[j] > KNOWN)
            d = torch.where(all_known, d, torch.nan)
        else:
            d = self.far[k].float()
        shape = np.shape(X)[:-1]
        return (d * self.band).view(shape).cpu().numpy(), w.view(shape).cpu().numpy()


# ── planes ──


@dataclass
class Plane:
    """n @ x = d, n towards the room; its own picture: cells of CELL from `corner` along `axes`."""

    n: np.ndarray
    d: float
    X: np.ndarray = None  # points of the surface that are of it
    axes: np.ndarray = None  # (2, 3)
    corner: np.ndarray = None  # (2,)
    on: np.ndarray = None  # (v, u) bool: here the surface was measured, on it
    body: np.ndarray = None  # what is taken for the plane: `on`, closed, less what was seen to be empty
    under: np.ndarray = None  # and with what is hidden within it: a table goes on below what stands on it
    cov: np.ndarray = None  # of the tilts along the axes (rad) and of its place (m) at `middle`
    middle: np.ndarray = None
    visits: int = 0
    name: str = None  # floor, ceiling, wall: by where it is

    @property
    def area(self):
        return float(self.on.sum() * CELL**2)

    def dist(self, X):
        return X @ self.n - self.d

    def draw(self, X, up, margin=2):
        """Its picture made anew, as large as X need."""
        self.axes = frame_of(self.n, up)
        q = X @ self.axes.T
        self.corner = np.floor(q.min(0) / CELL) * CELL - margin * CELL
        w, h = np.ceil((q.max(0) - self.corner) / CELL).astype(int) + margin
        self.on = np.zeros((h, w), bool)
        i, j, ok = self.cell(X)
        self.on[i[ok], j[ok]] = True

    def cell(self, X):
        q = np.floor((X @ self.axes.T - self.corner) / CELL).astype(int)
        h, w = self.on.shape
        ok = (q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)
        return np.where(ok, q[:, 1], 0), np.where(ok, q[:, 0], 0), ok

    def within(self, X, what=None):
        i, j, ok = self.cell(X)
        return ok & (self.body if what is None else what)[i, j]

    def spot(self, q):
        """Its own places (n, 2) in the room."""
        return np.asarray(q) @ self.axes + self.d * self.n

    def cells(self):
        """The middle of every cell in the room, (v, u, 3)."""
        v, u = np.mgrid[: self.on.shape[0], : self.on.shape[1]]
        return self.spot(np.stack([u, v], -1).reshape(-1, 2) * CELL + self.corner + CELL / 2).reshape(*self.on.shape, 3)

    def sure(self, X):
        """One sigma of its place at X (n, 3), m."""
        J = np.c_[(X - self.middle) @ self.axes.T, np.ones(len(X))]
        return np.sqrt(np.einsum("ni,ij,nj->n", J, self.cov, J))


def _next_to(X, w, face):
    """The plane next to points of weight w, facing as `face` does."""
    m = (w[:, None] * X).sum(0) / w.sum()
    n = np.linalg.eigh((w[:, None] * (X - m)).T @ (X - m))[1][:, 0]
    n = n if n @ face > 0 else -n
    return n, float(n @ m)


def _piece(cloud, n, d, free, up):
    """The largest piece in one of what lies on a plane. -> numbers, cells"""
    i = cloud.on(n, d, free=free)
    if len(i) < 12:
        return i[:0], 0
    q = np.floor(cloud.P[i] @ frame_of(n, up).T / CELL).astype(int)
    q -= q.min(0)
    at = np.zeros(q.max(0) + 1, bool)
    at[q[:, 0], q[:, 1]] = True
    label, _ = ndimage.label(at, np.ones((3, 3)))
    size = np.bincount(label[at], minlength=2)
    size[0] = 0
    return i[label[q[:, 0], q[:, 1]] == np.argmax(size)], int(size.max())


@torch.inference_mode()
def find(cloud, up, least=0.03, tries=192, most=400, seed=0):
    """All planes with so much (m2) in one piece: a plane through a point and what is about it, looked at in the whole cloud; the largest are taken, their
    points are out, and again."""
    rng, P, N, dev = np.random.default_rng(seed), cloud.p, cloud.n, cloud.p.device
    free, few, out, poor = torch.ones(len(P), dtype=torch.bool, device=dev), int(np.ceil(least / CELL**2)), [], 0
    draw = lambda k, m: k[torch.as_tensor(rng.integers(0, len(k), min(m, len(k))), device=dev)]  # noqa: E731
    while len(out) < most and poor < 3:
        f = torch.nonzero(free)[:, 0]
        if len(f) < 50:
            break
        s, b = draw(f, tries), draw(f, 40_000)
        near = ((torch.cdist(P[s], P[b]) < 0.12) & (N[s] @ N[b].T > 0.8)).float()
        n = torch.nn.functional.normalize(near @ N[b] + N[s], dim=1)
        d = (n * (near @ P[b] + P[s]) / (near.sum(1, keepdim=True) + 1)).sum(1)
        order = torch.argsort(-(((n @ P[b].T - d[:, None]).abs() < NEAR) & (n @ N[b].T > ALIKE)).float().sum(1)).cpu().numpy()
        n, d, found = n.cpu().numpy().astype(float), d.cpu().numpy().astype(float), 0
        got = sorted(((_piece(cloud, n[k], d[k], free, up)[1], k) for k in order[:16]), reverse=True)
        for size, k in got[:8]:
            if size < few or size < 0.5 * got[0][0]:
                break
            p = Plane(n[k], d[k])
            for _ in range(5):
                i, size = _piece(cloud, p.n, p.d, free, up)
                if size < few:
                    break
                was = p
                p = Plane(*_next_to(cloud.P[i], np.ones(len(i)), p.n))
                if was.n @ p.n > 0.99999 and abs(was.d - p.d) < 5e-4:
                    break
            if size < few:
                continue
            p.X = cloud.P[i]
            p.draw(p.X, up)
            out.append(p)
            # with it goes what lies about its sheet so near that it can be nothing of its own
            gone = cloud.on(p.n, p.d, 1.6 * NEAR, 0.7, free)
            free[torch.as_tensor(np.union1d(gone[p.within(cloud.P[gone], ndimage.binary_dilation(p.on))], i), device=dev)] = False
            found += 1
        poor = 0 if found else poor + 1
    return out


def _joined(ps, up, angle=np.cos(np.radians(5)), step=0.03):
    """Pieces of one plane put together: each lies on the other's plane where it is, and they are next to each other."""
    out = []
    for p in sorted(ps, key=lambda p: -p.on.sum()):
        for q in out:
            e = np.abs(q.dist(p.X)) if p.n @ q.n > angle else None
            if e is None or np.median(e) > step or np.quantile(e, 0.9) > 1.6 * step or np.isinf(cKDTree(q.X[::3]).query(p.X[::3], distance_upper_bound=0.12)[0]).all():
                continue
            q.X = np.concatenate([q.X, p.X])
            q.n, q.d = _next_to(q.X, np.ones(len(q.X)), q.n)
            q.draw(q.X, up)
            break
        else:
            out.append(p)
    return out


def _opinions(scene, p, L):
    """The middle of the laser's points L of one piece of time and one spot; the grid's, less sure, where no laser came. -> X, sigma"""
    def middles(X, key):
        q = np.floor(X @ p.axes.T / GROUP).astype(int)
        _, first, k, m = np.unique(np.c_[q, key], axis=0, return_index=True, return_inverse=True, return_counts=True)
        k = k.ravel()
        return np.stack([np.bincount(k, X[:, a]) / m for a in range(3)], 1), k, m, q[first]

    out, sig, spots = np.zeros((0, 3)), np.zeros(0), set()
    if len(L) >= 8:
        X, k, m, q = middles(scene.laser.P[L], scene.piece[L])
        keep = m >= 3
        out, sig, spots = X[keep], np.maximum(0.004, np.bincount(k, scene.off[L]) / m)[keep], set(map(tuple, q[keep]))
    X, k, m, q = middles(p.X, np.zeros(len(p.X), int))
    lone = np.array([tuple(a) not in spots for a in q]) & (m >= 3) if len(spots) >= 4 else m >= 1
    return np.concatenate([out, X[lone]]), np.r_[sig, np.full(lone.sum(), 0.015)]


def _settle(scene, p):
    """The plane where the laser has it, how sure, and its picture: what was measured and what is taken for it."""
    def crossed():
        i = scene.laser.on(p.n, p.d, 0.035, 0.75)
        return i[p.within(scene.laser.P[i], ndimage.binary_dilation(p.on))]

    for _ in range(3):
        L = crossed()
        X, s = _opinions(scene, p, L)
        w = 1 / s**2
        for _ in range(5):
            n, d = _next_to(X, w, p.n)
            w = 1 / (s**2 * (1 + ((X @ n - d) / (2.5 * s)) ** 2))
        q = Plane(n, d)
        q.draw(np.concatenate([p.X, scene.laser.P[L]]), scene.up)
        i = scene.surface.on(n, d, 1.25 * NEAR)
        i = i[q.within(scene.surface.P[i], ndimage.binary_dilation(q.on))]
        if len(i) < 0.4 * len(p.X):  # the laser says another thing than the grid: it stays where the grid has it
            break
        q.X, m = scene.surface.P[i], scene.surface.P[i].mean(0)
        still = n @ p.n > 0.999999 and abs(q.dist(m) - p.dist(m)) < 2e-4
        p.n, p.d, p.X, p.axes, p.corner, p.on = q.n, q.d, q.X, q.axes, q.corner, q.on
        if still:
            break
    L = crossed()
    X, s = _opinions(scene, p, L)
    p.middle, t = X.mean(0), np.unique(scene.piece[L]) * PIECE_S
    p.visits = 1 + int((np.diff(t) > VISIT_S).sum()) if len(t) else 0
    # every opinion is one, and how far they are apart they tell themselves; what a visit has wrong as a whole they do not
    s = s * max(1.0, 1.4826 * np.median(np.abs(p.dist(X)) / s))
    J = np.c_[(X - p.middle) @ p.axes.T, np.ones(len(X))] / s[:, None]
    p.cov = np.linalg.inv(J.T @ J + np.diag([11, 11, 1.0])) + np.diag([TURN**2, TURN**2, WAY**2]) / max(p.visits, 1)
    i, j, ok = p.cell(np.concatenate([p.X, scene.laser.P[L]]))
    p.on = np.zeros_like(p.on)
    p.on[i[ok], j[ok]] = True
    p.cov += np.diag([*(BEND / np.maximum((p.X @ p.axes.T).std(0), 0.02)) ** 2, BEND**2 * min(1, 0.3 / np.sqrt(p.area))])
    c = p.cells()
    (a, wa), (b, wb) = scene.at(c, False), scene.at(c - 0.02 * p.n, False)
    empty = ndimage.binary_opening((a > 0.025) & (wa > KNOWN) & (b > 0) & (wb > KNOWN) & ~p.on, np.ones((2, 2)))
    body = ndimage.binary_closing(np.pad(p.on, 4), iterations=3)[4:-4, 4:-4] & ~empty
    p.body = ndimage.binary_opening(body, np.ones((2, 2))) | (p.on & body)
    p.under = ndimage.binary_fill_holes(p.body) & ~empty
    return p


def planes(scene, least=0.05, seed=0):
    """All planes of a room with so much of them seen, m2, the largest first; floor, ceiling and walls are named."""
    ps = [_settle(scene, p) for p in _joined(find(scene.surface, scene.up, min(least, 0.03), seed=seed), scene.up)]
    ps = sorted((p for p in ps if p.area >= least), key=lambda p: -p.area)
    P = scene.surface.P
    P = P[np.random.default_rng(0).permutation(len(P))[:60_000]]
    for name, side in (("floor", 1), ("ceiling", -1)):  # level, large, and next to nothing of the room is beyond them: a ceiling hardly looked at is none
        h = side * (P @ scene.up)
        some = [p for p in ps if side * (p.n @ scene.up) > LEVEL and p.area > 0.3 and np.mean(h < side * (p.middle @ scene.up) - 0.12) < 0.03]
        if some:
            some[0].name = name
    for p in ps:
        if abs(p.n @ scene.up) < UPRIGHT and p.area > 0.4:
            a, b = np.quantile(p.X @ p.axes[0], [0.01, 0.99])
            u = P @ p.axes[0]
            if b - a > 0.7 and np.mean(p.dist(P[(u > a) & (u < b)]) < -0.12) < 0.05:
                p.name = "wall"
    return ps


# ── bodies ──


class Box:
    """Axes: the rows of R, right-handed; from `low` to `high` along each, m; `ends` (3, 2): how the place of each face is known: face, edge, support, open."""

    kind = "box"

    def __init__(self, R, low, high):
        self.R, self.low, self.high = R, low.astype(float), high.astype(float)
        self.ends, self.sigma, self.faces = [["open", "open"] for _ in range(3)], np.full((3, 2), np.inf), []

    @property
    def size(self):
        return self.high - self.low

    @property
    def centre(self):
        return (self.low + self.high) / 2 @ self.R

    def off(self, X):
        """How far X are from its skin, outside positive, m; which way that faces; whether they are before a face and not at its rim, nor where it stands."""
        q = X @ self.R.T
        e = np.stack([self.low - q, q - self.high], 2)
        k = e.reshape(-1, 6).argmax(1)
        a, s = k // 2, k % 2
        rest = e.max(2)
        far = np.where((rest > 0).any(1), np.linalg.norm(np.maximum(rest, 0), axis=1), rest.max(1))
        rest[np.arange(len(q)), a] = -1
        return far, self.R[a] * (2 * s - 1)[:, None], (rest < -0.01).all(1) & ~np.array([[h == "support" for h in e] for e in self.ends])[a, s]

    def skin(self, step=0.015):
        """[(name, places (n, 3), normal of each, m2, whether it stands on something there)]"""
        out = []
        for a in range(3):
            o = [k for k in range(3) if k != a]
            g = [np.linspace(self.low[k], self.high[k], max(2, round(self.size[k] / step)) * 2 + 1)[1::2] for k in o]
            q = np.zeros((len(g[0]), len(g[1]), 3))
            q[..., o[0]], q[..., o[1]] = g[0][:, None], g[1]
            for s in (0, 1):
                q[..., a] = self.high[a] if s else self.low[a]
                X = q.reshape(-1, 3) @ self.R
                out.append(("-+"[s] + "xyz"[a], X, np.broadcast_to(self.R[a] * (2 * s - 1), X.shape), float(np.prod(self.size[o])), self.ends[a][s] == "support"))
        return out

    def inside(self, margin=0.045, step=0.02):
        if min(self.size) < 0.06:
            return np.zeros((0, 3))
        g = [np.arange(a + margin, b - margin + 1e-9, step) if b - a > 2 * margin + step else np.array([(a + b) / 2]) for a, b in zip(self.low, self.high)]
        return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3) @ self.R

    def deep(self):
        """Whether it is known how deep it is: two faces were measured, or one and what it stands on. One face with nobody knows what behind it is a plane."""
        return len(self.faces) > 1 or any("face" in e and "support" in e for e in self.ends)

    def shape(self, seen):
        sure = np.maximum(LEAST, WIDER * np.hypot(*self.sigma.T))
        return dict(kind="box", centre=_out(self.centre), size=self.size.round(4).tolist(), turn=Rotation.from_matrix((self.R * FLIP).T).as_quat().round(5).tolist(), faces=seen,
                    sure_mm=dict(size=[_mm(a) for a in sure]), sure_deg=1.5)  # made-up boxes: 0.5 deg off at the median, 2 to 3 at 90 %


class Cylinder:
    """From `foot` along `axis` for `length`, of radius r, m; `ends`: how foot and top are known."""

    kind = "cylinder"

    def __init__(self, foot, axis, r, length, arc):
        self.foot, self.axis, self.r, self.length, self.arc, self.ends = foot, axis, float(r), float(length), arc, ["edge", "edge"]

    @property
    def size(self):
        return np.array([2 * self.r, 2 * self.r, self.length])

    def off(self, X):
        q = X - self.foot
        z = q @ self.axis
        p = q - z[:, None] * self.axis
        rho = np.linalg.norm(p, axis=1)
        e = np.stack([rho - self.r, np.maximum(-z, z - self.length)], 1)
        end, low = e[:, 1] > e[:, 0], z < self.length / 2
        n = np.where(end[:, None], np.where(low, -1, 1)[:, None] * self.axis, p / np.maximum(rho, 1e-6)[:, None])
        stands = np.where(low, self.ends[0] == "support", self.ends[1] == "support")
        return np.where((e > 0).any(1), np.linalg.norm(np.maximum(e, 0), axis=1), e.max(1)), n, np.where(end, (e[:, 0] < -0.01) & ~stands, e[:, 1] < -0.01)

    def ring(self, m):
        u, v = frame_of(self.axis, np.array([0.6, 0.5, 0.62]))
        a = (np.arange(m) + 0.5) / m * 2 * np.pi
        return np.cos(a)[:, None] * u + np.sin(a)[:, None] * v

    def skin(self, step=0.015):
        n, z = self.ring(max(12, round(2 * np.pi * self.r / step))), (np.arange(h := max(2, round(self.length / step))) + 0.5) / h * self.length
        out = [("side", (self.foot + self.r * n[None] + z[:, None, None] * self.axis).reshape(-1, 3), np.tile(n, (h, 1)), 2 * np.pi * self.r * self.length, False)]
        k = np.arange(-self.r + step / 2, self.r, step)
        q = np.stack(np.meshgrid(k, k), -1).reshape(-1, 2)
        q = q[(q**2).sum(1) < (self.r - 0.3 * step) ** 2] @ frame_of(self.axis, np.array([0.6, 0.5, 0.62]))
        for name, at, s, how in (("foot", 0, -1, self.ends[0]), ("top", self.length, 1, self.ends[1])):
            out.append((name, self.foot + at * self.axis + q, np.broadcast_to(s * self.axis, q.shape), np.pi * self.r**2, how == "support"))
        return out

    def inside(self, margin=0.045, step=0.02):
        if self.r < 0.035:
            return np.zeros((0, 3))
        k = np.arange(-self.r, self.r + 1e-9, step)
        q = np.stack(np.meshgrid(k, k), -1).reshape(-1, 2)
        q = q[(q**2).sum(1) < max(self.r - margin, 0.004) ** 2] @ frame_of(self.axis, np.array([0.6, 0.5, 0.62]))
        z = np.arange(margin, max(self.length - margin, margin + 1e-6), step)
        return (self.foot + q[:, None] + z[:, None] * self.axis).reshape(-1, 3)

    def deep(self):
        return self.ends.count("open") < 2

    def shape(self, seen):
        r = np.hypot(0.004, 0.004 / max(1 - np.cos(np.radians(min(self.arc, 180)) / 2), 0.05))  # the less of the round is seen, the less is known of how wide it is
        length = np.inf if "open" in self.ends else np.hypot(*(0.006 if e == "support" else EDGE for e in self.ends))
        return dict(kind="cylinder", centre=_out(self.foot + self.axis * self.length / 2), axis=(self.axis * FLIP).round(5).tolist(), radius=round(self.r, 4), height=round(self.length, 4), arc_deg=self.arc, seen=seen,
                    sure_mm=dict(radius=_mm(r), height=_mm(length)), sure_deg=None)


def _says(scene, X, n, sharp=False):
    """What the grid says of places X (.., 3) of a face with normals n: 1 the surface is here, 2 and faces as it does, -1 it is not, for what should be matter was seen to be
    empty, 0 nobody knows: hidden, or something is before it. `sharp`: for where a face ends: a side that nobody saw runs down from the rim like a skirt."""
    (a, b, c), (wa, wb, _) = scene.at(np.stack([X - 0.010 * n, X - DEEP * n, X + 0.012 * n]))
    w = np.clip(SURE[0] * scene.at(X + 0.05 * n, False)[1], *SURE[1:])
    with np.errstate(invalid="ignore"):
        gone = (b > 0.010) & (wb > w) | (a > (RIM - 0.010 if sharp else 0.028)) & (wa > w)
        on = np.abs(a + 0.010) < RIM if sharp else (np.abs(a + 0.010) < ON) | ((c > 0) & (c - 0.012 < ON))
        faces = c - a > 0.011  # half as fast as straight away from it
    return np.where(gone, -1, np.where(on, 1 + faces, 0))


def _axes(n0, n1, up, bent=np.cos(np.radians(8))):
    """Three square directions next to two normals; one of them is up if it is nearly so."""
    if max(abs(n0 @ up), abs(n1 @ up)) > bent:
        x = n1 if abs(n0 @ up) > abs(n1 @ up) else n0
        x = unit(x - (x @ up) * up)
        return np.stack([x, np.cross(up, x), up])
    if max(abs(n0 @ up), abs(n1 @ up)) < 0.14:
        n0, n1 = (unit(a - (a @ up) * up) for a in (n0, n1))
    s = unit(n0 + n1)  # what they lack to a right angle is shared by both
    t = unit(n0 - n1 - ((n0 - n1) @ s) * s)
    x, y = unit(s + t), unit(s - t)
    return np.stack([x, y, np.cross(x, y)])


def _end(scene, box, axis, side, most, reach=0.12):
    """Where a box ends along an axis, by its measured faces that go along it: before the end there is surface, beyond it there is none. It is not
    beyond `most`. The laser's points on these faces have the last word: they are sharp where the grid is round. -> place, how known, sigma"""
    sign = 1 if side else -1
    first, last = (box.low[axis], box.high[axis]) if side else (-box.high[axis], -box.low[axis])  # from here on all grows towards the end
    g = np.arange(first + 0.02, min(last + reach, sign * most + 0.05) + 1e-9, 0.01)
    if len(g) < 6:
        return None
    on, gone, crossed = np.zeros(len(g)), np.zeros(len(g)), []
    for k, s in box.faces:
        if k == axis:
            continue
        o, n = 3 - k - axis, box.R[k] * (2 * s - 1)
        inset = min(0.015, 0.2 * box.size[o])
        h = np.linspace(box.low[o] + inset, box.high[o] - inset, int(np.clip(box.size[o] / 0.02, 3, 40)))
        q = np.zeros((len(g), len(h), 3))
        q[..., axis], q[..., o], q[..., k] = sign * g[:, None], h, box.high[k] if s else box.low[k]
        say = _says(scene, q @ box.R, n, sharp=True)
        on, gone = on + box.size[o] * (say > 0).mean(1), gone + box.size[o] * (say < 0).mean(1)
        x = scene.laser.P[scene.laser.on(n, (2 * s - 1) * (box.high[k] if s else box.low[k]), 0.012, -2)] @ box.R.T
        crossed.append(sign * x[(x[:, o] > box.low[o]) & (x[:, o] < box.high[o]), axis])
    may = max(int(np.searchsorted(g, sign * most + 0.01)), 3)
    gain = np.cumsum(on - gone)[:may]
    k = int(np.argmax(gain))
    full = on[: k + 1].mean() + 1e-9
    if len(g) > k + 3 and gone[k + 1 : k + 6].mean() > 0.35 * full:
        e, sig = g[k] + 0.005, float(np.hypot(EDGE, 0.01 * np.ptp(np.flatnonzero(gain > gain[k] - 0.06 * full)) / 4))
        x = np.concatenate(crossed)
        x = x[(x > e - 0.04) & (x < min(e + 0.03, sign * most + 0.02))]
        return (sign * e, "edge", sig) if len(x) < 12 else (sign * float(np.quantile(x, 0.95)), "edge", max(0.007, 0.6 * sig))
    some = np.flatnonzero(on[:may] > 0.5 * np.median(on[: k + 1]))  # it goes on, or nobody saw how it ends: at least so far
    return sign * (g[some[-1]] if len(some) else g[k] + 0.005), "open", np.inf


def _box(scene, patches, X, stands):
    """The box that has these planes (two or three square to each other, or one) for sides and goes no further than the thing's points X."""
    n = [p.n for p in patches]
    if len(n) > 1:
        R = _axes(n[0], n[1], scene.up)
    else:  # its turn about its normal is told by its outline: the least rectangle about it
        u = frame_of(n[0], scene.up)
        q, g = patches[0].X @ u.T, np.radians(np.arange(0, 90, 3))
        b = min(g, key=lambda b: np.prod(np.diff(np.quantile(q @ np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]]), [0.03, 0.97], 0), axis=0)))
        x = np.cos(b) * u[0] + np.sin(b) * u[1]
        R = np.stack([x, np.cross(n[0], x), n[0]])
    q = X @ R.T
    box = Box(R, *np.quantile(q, [0.02, 0.98], 0))
    for p in sorted(patches, key=lambda p: -len(p.X)):
        a = int(np.argmax(np.abs(R @ p.n)))
        s = int(R[a] @ p.n > 0)
        if (a, s) not in box.faces:
            box.faces.append((a, s))
            m = p.X.mean(0)
            (box.high if s else box.low)[a], box.ends[a][s], box.sigma[a, s] = float((m - p.dist(m) * p.n) @ R[a]), "face", 0.006
    free, reach = [(a, s) for a in range(3) for s in (0, 1) if (a, s) not in box.faces], np.quantile(q, [0.01, 0.99], 0) + [[-0.01], [0.01]]
    lone = all(k == box.faces[0][0] for k, _ in box.faces)
    for _ in range(3):
        old = np.r_[box.low, box.high]
        for a, s in free:
            if all(k == a for k, _ in box.faces):
                continue  # what is seen of it says nothing of this way
            e = _end(scene, box, a, s, reach[s, a])
            if e is None or (e[0] - (box.low[a] if s else box.high[a])) * (2 * s - 1) < 0.02:
                return None
            (box.high if s else box.low)[a], box.ends[a][s], box.sigma[a, s] = e
        if np.abs(np.r_[box.low, box.high] - old).max() < 0.006:
            break
    # what it stands on, or leans to, ends it, and tells it better than an edge; for a lid alone it is the only word
    for a, s in free:
        out = R[a] * (2 * s - 1)
        c = box.centre + out * box.size[a] / 2
        for p in sorted(stands, key=lambda p: abs(p.dist(c))):
            gap = float(p.dist(c))
            if p.n @ out < -0.97 and -0.03 < gap < (1.3 if lone and a == box.faces[0][0] else 0.3 if box.ends[a][s] == "open" else 0.045) and p.within((c - gap * p.n)[None], p.under)[0]:
                (box.high if s else box.low)[a] += gap * (2 * s - 1)
                box.ends[a][s], box.sigma[a, s] = "support", float(np.hypot(p.sure(c[None])[0], 0.005))
                break
    return None if min(box.size) < 0.015 else box


@torch.inference_mode()
def _rounds(cloud, up, tries=3000, keep=6, seed=0):
    """Axes and radii that a thing's points hint at: the normals of two points meet on the axis. -> [(point of the axis, axis, r)]"""
    rng, X, N = np.random.default_rng(seed), cloud.p, cloud.n
    if len(X) < 40:
        return []
    up = torch.as_tensor(up, dtype=torch.float32, device=X.device)
    # a point, and one near by that faces another way
    i, C = (torch.as_tensor(rng.integers(0, len(X), k), device=X.device) for k in (tries, min(4000, len(X))))
    D, c = torch.cdist(X[i], X[C]), N[i] @ N[C].T
    fit = (D > 0.02) & (D < 0.25) & (c < 0.9) & (c > -0.6)
    i, fit = i[fit.any(1)], fit[fit.any(1)]
    if not len(i):
        return []
    j = C[torch.multinomial(fit.float(), 1, generator=torch.Generator(X.device).manual_seed(seed))[:, 0]]
    a = torch.nn.functional.normalize(torch.linalg.cross(N[i], N[j]), dim=1)
    a = torch.where((a @ up)[:, None] < 0, -a, a)
    a = torch.where((a @ up)[:, None] > 0.94, up, a)  # what stands nearly upright stands so, and what lies nearly level lies so
    a = torch.where((a @ up)[:, None] < 0.26, torch.nn.functional.normalize(a - (a @ up)[:, None] * up, dim=1), a)
    side = lambda x: x - (x * a).sum(1, keepdim=True) * a  # noqa: E731
    m, n = (torch.nn.functional.normalize(side(N[k]), dim=1) for k in (i, j))
    d, e = side(X[j] - X[i]), n - m
    r = (d * e).sum(1) / (e**2).sum(1).clamp_min(1e-3)
    ok = (r > 0.02) & (r < 0.3) & ((d - r[:, None] * e).norm(dim=1) < 0.015)
    i, a, r, c = i[ok], a[ok], r[ok], (X[i] - r[:, None] * m)[ok]
    u = torch.nn.functional.normalize(torch.linalg.cross(a, torch.tensor([0.61, 0.5, 0.612], device=X.device).expand(len(a), 3)), dim=1)
    v, score = torch.linalg.cross(a, u), torch.zeros(len(i), device=X.device)
    for k in torch.arange(len(i), device=X.device).split(200):
        q = X[None] - c[k, None]
        z = (q * a[k, None]).sum(2)
        q = q - z[..., None] * a[k, None]
        rho = q.norm(dim=2).clamp_min(1e-6)
        hit = (((rho - r[k, None]).abs() < 0.010 + 0.03 * r[k, None]) & ((q * N[None]).sum(2) > 0.85 * rho) & (z.abs() < 0.15)).float()
        # the round in 24 parts: what counts is how far about it goes, not how many points
        at = ((torch.atan2((q * v[k, None]).sum(2), (q * u[k, None]).sum(2)) / (2 * np.pi) + 0.5) * 24).long().clamp(0, 23)
        score[k] = (torch.zeros((len(k), 24), device=X.device).scatter_add_(1, at, hit) > 2).float().sum(1) * hit.sum(1).sqrt()
    c, a, r = (x.cpu().numpy().astype(float) for x in (c, a, r))
    out = []
    for b in torch.argsort(-score)[:300].tolist():  # the best that are not the same
        if all(np.linalg.norm(np.cross(c[b] - p, a[b])) > 0.03 or abs((c[b] - p) @ a[b]) > 0.2 or abs(r[b] - q) > 0.02 for p, _, q in out):
            out.append((c[b], a[b], r[b]))
        if len(out) == keep:
            break
    return out


def _cylinder(scene, X, N, start, stands):
    """The cylinder next to a start (point of the axis, axis, r) by the thing's points: by how far they are from it, which a circle fitted to their squares is not."""
    (c, a, r), up = start, scene.up
    upright, lying = abs(a @ up) > 0.999, abs(a @ up) < 0.02
    for step in range(12):
        z = (X - c) @ a
        p = X - c - z[:, None] * a
        rho = np.linalg.norm(p, axis=1)
        k = (np.abs(rho - r) < max(0.010 + 0.03 * r, 0.02 - 0.001 * step)) & ((p * N).sum(1) > 0.8 * rho)
        h = np.floor(z[k] / 0.03).astype(int)  # along the axis what hangs together
        if len(h) < 25:
            return None
        low = h.min()
        label, _ = ndimage.label(ndimage.binary_closing(np.pad(np.bincount(h - low) >= 3, 2))[2:-2])
        if not label.any():
            return None
        k[k] = label[h - low] == (label[np.clip(-low, 0, len(label) - 1)] or np.argmax(np.bincount(label[label > 0])))
        if k.sum() < 25:
            return None
        e, n = rho[k] - r, p[k] / rho[k, None]
        w = 1 / (1 + (e / 0.008) ** 2)
        # moved aside, made wider, turned: five numbers; three where it is known to stand upright
        u, v = frame_of(a, np.array([0.6, 0.5, 0.62]))
        J = np.c_[n @ u, n @ v, np.ones(k.sum())]
        if not upright:
            J = np.c_[J, z[k] * (n @ u), z[k] * (n @ v)]
        g = np.linalg.solve((J * w[:, None]).T @ J + np.diag([1e-3] * 3 + [1e-2] * (J.shape[1] - 3)), (J * w[:, None]).T @ e)
        c, r = c + g[0] * u + g[1] * v, r + g[2]
        if not upright:
            a = unit(a + g[3] * u + g[4] * v)
            a = unit(a - (a @ up) * up) if lying else a
        if not 0.015 < r < 0.35:
            return None
        if np.abs(g[:3]).max() < 2e-4:
            break
    z = (X[k] - c) @ a
    low, high = np.quantile(z, [0.01, 0.99])
    p, (u, v) = X[k] - c - z[:, None] * a, frame_of(a, np.array([0.6, 0.5, 0.62]))
    arc = int((np.bincount(np.floor((np.arctan2(p @ v, p @ u) / (2 * np.pi) + 0.5) * 36).astype(int).clip(0, 35), minlength=36) >= 2).sum() * 10)
    cyl = Cylinder(c + low * a, a, r, high - low, arc)
    for at, s in ((0, -1), (1, 1)):
        m = cyl.foot + a * cyl.length * at
        for b in stands:
            gap = float(b.dist(m))
            if b.n @ (a * s) < -0.97 and -0.03 < gap < 0.06 and b.within((m - gap * b.n)[None], b.under)[0]:
                cyl.foot, cyl.length, cyl.ends[at] = cyl.foot - (0 if at else gap) * a, cyl.length + gap, "support"
                break
        else:  # is a ring beyond the end seen to be empty?
            with np.errstate(invalid="ignore"):
                if (scene.at(m + a * s * 0.035 + r * cyl.ring(36))[0] > 0.015).mean() < 0.35 * arc / 360:
                    cyl.ends[at] = "open"
    return cyl


def _judged(scene, body, X, N):
    """What speaks against a body, None if it is let through; its misfit; what was seen of each face, and of all."""
    skin, seen, area, measured, on, gone = body.skin(), {}, 0.0, 0.0, 0.0, 0.0
    say = np.split(_says(scene, *(np.concatenate([s[k] for s in skin]) for k in (1, 2))), np.cumsum([len(s[1]) for s in skin])[:-1])
    for (name, _, _, m2, stands), k in zip(skin, say):
        seen[name] = 0.0 if stands else round(float((k > 1).mean()), 2)  # at the rim of a hidden face the surface beside it is near as well
        if not stands:
            area, measured, on, gone = area + m2, measured + m2 * (k > 1).mean(), on + m2 * (k > 0).mean(), gone + m2 * (k < 0).mean()
    Q, empty = body.inside(), 0.0
    if len(Q):
        before = scene.at(np.concatenate([s[1] + 0.05 * s[2] for s in skin if not s[4]]), False)[1]
        d, w = scene.at(Q)
        with np.errstate(invalid="ignore"):
            empty = float(((d > 0) & (w > np.clip(SURE[0] * np.median(before), *SURE[1:]))).mean())
    d, n, _ = body.off(X)
    turn = np.degrees(np.arccos(np.clip((n * N).sum(1), -1, 1)))
    misfit = float(np.minimum((d / 0.008) ** 2 + (turn / 20) ** 2, 9).mean())
    e = _before(body, scene.laser)
    wrong = gone / max(on + gone, 1e-9)
    why = [text for bad, text in (
        (wrong > 0.15, f"{wrong:.0%} of what is known of its faces was seen to be empty"), (empty > 0.08, f"{empty:.0%} of its inside was seen to be empty"),
        ((np.abs(d) < ON).mean() < 0.7, f"only {(np.abs(d) < ON).mean():.0%} of the thing lies on it"), (len(e) >= 20 and np.median(e) > 0.016, f"the laser is {1000 * np.median(e) if len(e) else 0:.0f} mm off it"),
        (misfit > MISFIT[body.kind], f"place and facing do not fit, {misfit:.1f}"), (body.kind == "cylinder" and body.arc < 100, f"only {getattr(body, 'arc', 0)} deg of its round seen"), (not body.deep(), "nobody saw how deep it is")) if bad]
    return "; ".join(why[:3]) or None, misfit, seen, round(float(measured / area), 2)


def _before(body, cloud, near=0.05):
    """How far the laser's points before a body's faces, and facing as they do, are from it, m."""
    if not len(cloud.P):
        return np.zeros(0)
    d, n, ok = body.off(cloud.P)
    return np.abs(d[ok & (np.abs(d) < near) & ((cloud.N * n).sum(1) > 0.7)])


def shape_of(points, normals, scene, kind=None, stands=(), seed=0):
    """One thing's shape: `points`, `normals` (n, 3) of the surface, a few of them may be its neighbours'; `kind`: "box" or "cylinder" where its name says
    so, None where it does not: then it is a plane or nothing; `stands`: the room's planes. -> (shape as THINGS.md has it, None) or (None, why not)"""
    X, N = np.asarray(points, float).reshape(-1, 3), np.asarray(normals, float).reshape(-1, 3)
    whole, keep = (X, N), np.ones(len(X), bool)
    for p in stands if kind else ():  # what it stands on is not of it
        k = (np.abs(p.dist(X)) < 0.018) & (N @ p.n > 0.85) & (p.area > 0.15) & p.within(X)
        if 0 < k.mean() < 0.6:
            keep &= ~k
    X, N = X[keep], N[keep]
    if len(X) >= 40:  # nor is what hangs loose
        q = np.floor(X / 0.03).astype(int)
        q -= q.min(0)
        grid = np.zeros(q.max(0) + 1, bool)
        grid[tuple(q.T)] = True
        k = ndimage.label(grid, np.ones((3, 3, 3)))[0][tuple(q.T)]
        X, N = (a[k == np.argmax(np.bincount(k))] for a in (X, N))
    if len(X) < 40:
        return None, "too few points"
    cloud, why = Cloud(X, N, scene.device), None
    if kind:
        if kind == "box":
            ps = find(cloud, scene.up, max(0.0027, 0.05 * len(X) * scene.size**2 / 1.5), 64, 12, seed)
            behind = lambda a, b: np.quantile(a.dist(b.X[::3]), 0.8) < 0.02  # noqa: E731
            two = [(a, b) for a in range(len(ps)) for b in range(a + 1, len(ps)) if abs(ps[a].n @ ps[b].n) < 0.31 and behind(ps[a], ps[b]) and behind(ps[b], ps[a])]
            three = [(a, b, c) for a, b in two for c in range(b + 1, len(ps)) if (a, c) in two and (b, c) in two]
            tried = [_box(scene, [ps[a] for a in t], X, stands) for t in [*three, *two, *((a,) for a in range(min(len(ps), 3)))]]
        else:
            tried = [_cylinder(scene, X, N, s, stands) for s in _rounds(cloud, scene.up, seed=seed)]
        got = sorted(((*_judged(scene, b, X, N), b) for b in tried if b is not None), key=lambda a: a[1])
        for no, _, seen, all_seen, b in got:
            if no is None:
                e = _before(b, scene.held)
                if len(e) >= 100 and np.median(e) > WRONG:
                    why = f"{kind}: laser that had no say in it is {1000 * np.median(e):.0f} mm off"
                    break
                return b.shape(seen if kind == "box" else all_seen) | dict(error_mm=_error(e)), None
        why = why or (f"{kind}: {got[0][0]}" if got else f"no {kind} found in it")
    # nearly all of it on one plane?
    X, N = whole
    ps = find(Cloud(X, N, scene.device), scene.up, max(0.008, 0.1 * len(X) * scene.size**2 / 1.5), 64, 3, seed)
    if ps:
        p = _settle(scene, max(ps, key=lambda p: len(p.X)))
        if ((np.abs(p.dist(X)) < ON) & (N @ p.n > 0.8)).mean() >= 0.75 and (got := shapes(p, scene, least=0.004)):
            return got[0], None
    return None, why or "no one plane, and nothing says that it is a box or round"


# ── told ──


def _out(X):
    return (np.asarray(X) * FLIP).round(4).tolist()


def _mm(x):
    return round(1000 * float(x), 1) if np.isfinite(x) else None


def _error(e):
    return dict(median=_mm(np.median(e)), p90=_mm(np.quantile(e, 0.9)), points=len(e)) if len(e) >= 100 else None


def shapes(p, scene, least=0.05):
    """A plane as THINGS.md has it, one for each piece of its outline of so much m2, the largest first; none where the laser that was kept back denies it."""
    i = np.flatnonzero(np.abs(p.dist(scene.held.P)) < 0.1)
    e = np.abs(p.dist(scene.held.P[i[p.within(scene.held.P[i], p.on)]]))
    if len(e) >= 100 and np.median(e) > WRONG:
        return []
    out = []
    lines, tree = cv2.findContours(np.kron(p.body.astype(np.uint8), np.ones((2, 2), np.uint8)), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)  # twice as fine, or a strip one cell wide has no inside
    line = lambda c: p.spot((cv2.approxPolyDP(c, 1.2, True)[:, 0] + 0.5) * CELL / 2 + p.corner)  # noqa: E731
    for k, c in enumerate(lines):
        if tree[0, k, 3] >= 0 or cv2.contourArea(c) <= 16:
            continue
        holes = [d for j, d in enumerate(lines) if tree[0, j, 3] == k and cv2.contourArea(d) > 16]
        m = np.zeros(p.body.shape, np.uint8)
        cv2.fillPoly(m, [c // 2], 1)
        for d in holes:
            cv2.fillPoly(m, [d // 2], 0)
        m = m > 0
        if m.sum() * CELL**2 < least or not (m & p.on).any():
            continue
        middle = p.spot(np.argwhere(m).mean(0)[None, ::-1] * CELL + p.corner + CELL / 2)
        out.append((m.sum(), dict(kind="plane", centre=_out(middle[0]), normal=(p.n * FLIP).round(5).tolist(), outline=_out(line(c)), holes=[_out(line(d)) for d in holes], seen=round(float((m & p.on).sum() / m.sum()), 2),
                                  error_mm=_error(e), sure_mm=dict(distance=_mm(p.sure(middle)[0])), sure_deg=round(float(np.degrees(np.sqrt((p.cov[0, 0] + p.cov[1, 1]) / 2))), 1))))
    return [s for _, s in sorted(out, key=lambda a: -a[0])]
