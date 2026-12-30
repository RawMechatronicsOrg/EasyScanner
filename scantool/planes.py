"""What is flat in a finished room: floor, ceiling, walls and every larger plane, each with its outline, what of it was measured, how far laser that had no
say in it is off, and how sure it is. bodies.py fits boxes and tubes to single things with the same tools.

The grid says where to look and what is empty, the laser where exactly. A plane is no better than the grid where the laser passed (it was tried as a ruler for
the depth: nothing gained, or worse): use it to tell what stands where, not to mend the room. Places are the grid's, z down; shapes come out in the frame
of room.ply: x, -y, -z."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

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
