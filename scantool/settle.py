"""The room put together once more, by what the whole walk knows: every frame moved to where the places known again (places.py) put it,
and the net's depth put right by all the laser's lines of the walk, not by those of the last seconds. Then a wall seen twice stands
there once, and what the laser had not yet crossed when it was first seen is where the laser found it later."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from walk import TURNS

APART_S, MANY = 0.09, 3000  # of the frames so many seconds apart are kept to be put together again: more only cost; beyond MANY ever fewer
NEAR_S = 6.0  # lines so near in time say how far the net's depth is off as a whole
FEWEST = 60  # points of the laser in a picture
GRID = 7, 9, 5  # nodes across the shorter side of a picture, along the longer, and in depth: what is stretched, here and there, near and far
MOST = 6000  # points for them
OFF = 0.13  # of the depth: what is further off is behind something, or before it
FRAMES = 1 << 40  # more than a walk has


def between(R, t, w, R2, t2):
    """Poses a share `w` of the way from one to the other: the camera on a straight line, its turn even."""
    c, c2 = (-np.einsum("nji,nj->ni", a, b) for a, b in ((R, t), (R2, t2)))
    r = Rotation.from_rotvec(w[:, None] * Rotation.from_matrix(np.einsum("nij,nkj->nik", R2, R)).as_rotvec()).as_matrix() @ R
    return r, -np.einsum("nij,nj->ni", r, (1 - w)[:, None] * c + w[:, None] * c2)


class Mend:
    """What the tracker's poses are to be moved by, from one picture that was solved for to the next; after the last as that one.
    `begins`: the frames at which the tracker began a map anew, at the board. What the map before was off by is none of its business.
    With no board it can also go back to an earlier map: `legs` has the map's number for each stretch, one more than `begins`; and a map of which
    no picture was solved for lies as a whole where `lies` has it: {number: what its poses are to be moved by}."""

    def __init__(self, n=(), told=(), new=(), begins=(), legs=None, lies=None):
        self.n, self.begins, self.legs, self.lies = np.asarray(n, int), begins, legs, lies or {}
        # `told` world to `new` world, seen from the camera: new = told @ by
        self.by = np.linalg.inv(np.asarray(told)) @ np.asarray(new) if len(self.n) else np.zeros((0, 4, 4))

    def lying(self, lies, stay=None):
        """The same with other places for the maps that no picture was solved for in. `stay`: only of these maps the solved pictures hold on: the others lie
        elsewhere now, as a whole."""
        m = Mend((), (), (), self.begins, self.legs, lies)
        k = slice(None) if stay is None else np.isin(self.leg(self.n), list(stay))
        m.n, m.by = self.n[k], self.by[k]
        return m

    def leg(self, n):
        """The maps that the frames `n` are in."""
        of = np.searchsorted(np.array(self.begins, int), n, "right")
        return of if self.legs is None else np.array(self.legs, int)[of]

    def poses(self, n, told):
        told = np.asarray(told, float).reshape(-1, 4, 4)
        n = np.asarray(n, int)
        of = self.leg(n)
        rest = np.array([t @ self.lies[k] if k in self.lies else t for t, k in zip(told, of.tolist())]).reshape(-1, 4, 4) if self.lies else told
        if not len(self.n):
            return rest.copy()
        maps = self.leg(self.n)
        o = np.lexsort((self.n, maps))
        maps, at = maps[o], maps[o] * FRAMES + self.n[o]
        low, high = np.searchsorted(maps, of, "left"), np.searchsorted(maps, of, "right") - 1  # the pictures of the same map
        j = np.clip(np.searchsorted(at, of * FRAMES + n), low, np.maximum(low, high))
        i, bare = np.maximum(j - 1, low), high < low
        i, j = (o[np.where(bare, 0, k)] for k in (i, j))
        w = ((n - self.n[i]) / np.maximum(self.n[j] - self.n[i], 1)).clip(0, 1)
        a, b = told @ self.by[i], told @ self.by[j]
        out = np.tile(np.eye(4), (len(n), 1, 1))
        out[:, :3, :3], out[:, :3, 3] = between(a[:, :3, :3], a[:, :3, 3], w, b[:, :3, :3], b[:, :3, 3])
        return np.where(bare[:, None, None], rest, out)

    def pose(self, n, told):
        return self.poses([n], told)[0]

    def moves(self, n, told):
        """How far it moves these cameras, m."""
        c = lambda P: -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])  # noqa: E731
        return np.linalg.norm(c(self.poses(n, told)) - c(np.asarray(told, float).reshape(-1, 4, 4)), axis=1)


@dataclass
class Frame:
    """A picture as the card gave it back: upright, at half its size."""
    n: int
    t: float
    depth: np.ndarray  # the net's, <u2, 1/4000 m
    sure: np.ndarray
    rgb: np.ndarray
    K: np.ndarray
    pose: np.ndarray  # world to camera as the tracker told it, the camera as it lay
    upright: np.ndarray  # (4, 4): that camera's pose to the upright picture's
    line: np.ndarray  # pixels (n, 2) of this picture that the laser's line stains
    who: int

    def stain(self):
        s = np.zeros(self.depth.shape, np.uint8)
        if len(self.line) > 1:
            cv2.polylines(s, [self.line.round().astype(np.int32)], False, 1, 4)
        return s

    def lying(self, depth, stain):
        """The upright picture's `depth` as the camera lay, without what the laser's line stains."""
        k = int(np.argmin([np.abs(self.upright[:3, :3] - T).sum() for T in TURNS]))  # the pictures of one job are all turned as the last of them
        return np.rot90(np.where(stain > 0, 0, depth), k).copy()


class Past:
    """What is kept of a walk to put it together again."""

    def __init__(self):
        self.frames, self.lines, self.last = [], [], -1e9

    def line(self, n, t, X, pose):
        """The laser's points of a frame, (m, 3) before the camera, m."""
        if len(X):
            self.lines.append((n, t, X.astype(np.float32), pose))

    def put(self, frame, always=False):
        """The cards answer out of turn, so what is too near another in time is known only roughly."""
        if always or abs(frame.t - self.last) >= APART_S * max(1, len(self.frames) / MANY) ** 2:
            frame.depth, frame.sure = frame.depth.copy(), frame.sure.copy()  # they are part of all that the card gave at once
            self.frames.append(frame)
            self.last = frame.t


class Ruler:
    """All the laser's lines of a walk where `mend` puts them."""

    def __init__(self, lines, mend, device="cuda:0", cube=0.01):
        self.device = device
        n, t, at = np.array([a[0] for a in lines]), np.array([a[1] for a in lines]), np.repeat(np.arange(len(lines)), [len(a[2]) for a in lines])
        P = mend.poses(n, np.array([a[3] for a in lines]))
        X = np.concatenate([a[2] for a in lines])
        X = np.einsum("nji,nj->ni", P[at, :3, :3], X - P[at, :3, 3]).astype(np.float32)
        o = np.argsort(t[at], kind="stable")
        self.t, self.near = t[at][o], torch.from_numpy(X[o]).to(device)
        # the same place measured many times is one point
        i = torch.floor(self.near / cube).long()
        i -= i.min(0).values
        s = i.max(0).values + 1
        _, k, m = torch.unique((i[:, 0] * s[1] + i[:, 1]) * s[2] + i[:, 2], return_inverse=True, return_counts=True)
        self.all = torch.zeros((len(m), 3), device=device).index_add_(0, k, self.near) / m[:, None]

    def _seen(self, X, K, P, shape):
        """Pixels and depths of those of the points X that fall into a picture."""
        P = torch.as_tensor(P, dtype=torch.float32, device=self.device)
        Y = X @ P[:3, :3].T + P[:3, 3]
        z = Y[:, 2].clamp(min=1e-3)
        u, v = Y[:, 0] / z * K[0, 0] + K[0, 2], Y[:, 1] / z * K[1, 1] + K[1, 2]
        k = (Y[:, 2] > 0.2) & (Y[:, 2] < 4) & (u > 1) & (v > 1) & (u < shape[1] - 2) & (v < shape[0] - 2)
        return torch.stack([u, v], 1)[k], z[k]

    @torch.inference_mode()
    def right(self, depths, Ks, Ps, ts):
        """The net's depths (n, h, w), m, taken at `ts`, put right. -> depths, and how far the points are from each (of 1; infinite: there were
        too few of them)"""
        d = torch.as_tensor(np.asarray(depths, np.float32), device=self.device)
        shape = d.shape[1:]
        cut = [np.searchsorted(self.t, [t - NEAR_S, t + NEAR_S]) for t in ts]
        near = [self._seen(self.near[a:b], K, P, shape) for (a, b), K, P in zip(cut, Ks, Ps)]
        every = [self._seen(self.all, K, P, shape) for K, P in zip(Ks, Ps)]
        one, off = _whole(d, *_level(near, 3000, self.device))
        poor = off > 0.08
        if poor.any():
            two, by = _whole(d, *_level(every, 3000, self.device))
            use = poor & (by < 0.12)
            one, off = torch.where(use[:, None, None], two, one), torch.where(use, by, torch.where(poor, torch.inf, off))
        d = one
        for stiff in (0.6, 0.25):
            d, by, enough = _here_and_there(d, *_level(every, MOST, self.device), stiff)
            off = torch.where(torch.isfinite(off) & enough, by, off)
        return d, off.cpu().numpy()


def _level(seen, most, dev):
    """Points of several pictures, `most` of each at most, made one array: pixels (n, m, 2), depths, which of them are there."""
    m = max(1, min(most, max(len(z) for _, z in seen)))
    uv, z, there = torch.zeros((len(seen), m, 2), device=dev), torch.ones((len(seen), m), device=dev), torch.zeros((len(seen), m), dtype=torch.bool, device=dev)
    for i, (a, b) in enumerate(seen):
        k = torch.randint(0, len(b), (m,), device=dev) if len(b) > m else slice(None)
        n = min(m, len(b))
        uv[i, :n], z[i, :n], there[i, :n] = a[k], b[k], True
    return uv, z, there


def _middle(x, there):
    return torch.nanmedian(torch.where(there, x, torch.nan), 1).values.nan_to_num(torch.inf)


def _at(d, uv):
    """Each picture's depth at its pixels."""
    i = uv[..., 1].long() * d.shape[2] + uv[..., 0].long()
    return d.flatten(1).gather(1, i)


def _whole(d, uv, z, there):
    """As lines.put_right, of several pictures: 1/z is a multiple of the net's 1/depth, a shift, a tilt and a slight bend."""
    h, w = d.shape[1:]

    def terms(q, u, v):
        x, y = u / w * 2 - 1, v / h * 2 - 1
        return torch.stack([1 / q.clamp(min=1e-3), torch.ones_like(q), x, y, x * y, x * x, y * y], -1)

    p = _at(d, uv)
    there = there & (p > 1e-3)
    n = there.sum(1)
    M, y, weight = terms(p, uv[..., 0], uv[..., 1]), 1 / z, there.float()
    hold = torch.diag(torch.tensor([1e-3, 1, 1, 1, 1, 1, 1], device=d.device)) * (1e-3 * n.clamp(min=1))[:, None, None]
    for _ in range(8):
        A = (M * weight[..., None]).transpose(1, 2)
        k = torch.linalg.solve_ex(A @ M + hold, A @ y[..., None])[0][..., 0]  # without the check: it would be a question to the card, and `hold` keeps it from failing
        e = y - (M @ k[..., None])[..., 0]
        s = 1.4826 * _middle(e.abs(), there)[:, None] + 1e-3
        weight = there / (1 + (e / (2 * s)) ** 2) ** 2
    v, u = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    out = 1 / (terms(d, u.expand_as(d), v.expand_as(d)) @ k[:, None, :, None])[..., 0].clamp(min=0.05)
    return out, torch.where((n >= FEWEST) & (k[:, 0] > 0), _middle(e.abs() * z, there), torch.inf)


def _here_and_there(d, uv, z, there, stiff):
    """The depths stretched by a coarse grid over the picture and the depth, as the points want it: a thing near and the wall behind it are
    off by different shares. `stiff`: how much each node holds on to the next. -> depths, how far off the points are then, and
    whether there were enough of them: else a depth is as it was"""
    many, h, w = d.shape
    dev = d.device
    p = _at(d, uv).clamp(min=0.05)
    e = torch.log(z / p)
    there = there & (e.abs() < OFF)
    enough = there.sum(1) >= 200
    n = GRID if h > w else (GRID[1], GRID[0], GRID[2])
    lo, hi = torch.quantile(torch.log(d[:, ::4, ::4].flatten(1).clamp(min=0.2)), torch.tensor([0.02, 0.98], device=dev), dim=1)[..., None]
    hi = torch.maximum(hi, lo + 0.15)
    corner = torch.tensor([[a >> 2 & 1, a >> 1 & 1, a & 1] for a in range(8)], device=dev)
    size, end = n[0] * n[1] * n[2], torch.tensor(n, device=dev) - 1.001

    def nodes(u, v, q):
        """The eight nodes about each point, and its share in them."""
        c = torch.stack([u / (w - 1) * (n[0] - 1), v / (h - 1) * (n[1] - 1), (torch.log(q.clamp(min=0.05)) - lo) / (hi - lo) * (n[2] - 1)], -1)
        c = torch.minimum(c.clamp(min=0), end)
        i = c.long()
        f = (c - i)[..., None, :]
        j = i[..., None, :] + corner
        return (j[..., 0] * n[1] + j[..., 1]) * n[2] + j[..., 2], torch.where(corner.bool(), f, 1 - f).prod(-1)

    i, share = nodes(uv[..., 0], uv[..., 1], p)
    share = share * there[..., None]
    A0 = stiff * _springs(n, dev) + 0.02 * torch.eye(size, device=dev)
    of = torch.arange(many, device=dev)[:, None, None]
    count = torch.zeros(many * size, device=dev).index_add_(0, (of * size + i).flatten(), share.flatten())
    m = (share / (1 + count[of * size + i] / 8)).sum(-1)  # a node hears its points as a few, however many they are
    weight, pairs = there.float(), ((of[..., None] * size + i[..., None]) * size + i[..., None, :]).flatten()
    for _ in range(3):
        a = (m * weight)[..., None] * share
        A = torch.zeros(many * size * size, device=dev).index_add_(0, pairs, (a[..., None] * share[..., None, :]).flatten()).view(many, size, size)
        b = torch.zeros(many * size, device=dev).index_add_(0, (of * size + i).flatten(), (a * e[..., None]).flatten()).view(many, size, 1)
        g = torch.cholesky_solve(b, torch.linalg.cholesky_ex(A + A0)[0]).view(-1)
        r = e - (share * g[of * size + i]).sum(-1)
        s = 1.4826 * _middle(r.abs(), there)[:, None] + 0.004
        weight = there / (1 + (r / (2 * s)) ** 2) ** 2
    v, u = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    i, share = nodes(u.flatten().expand(many, -1), v.flatten().expand(many, -1), d.flatten(1))
    out = d * torch.exp((share * g[of * size + i]).sum(-1)).view_as(d)
    return torch.where(enough[:, None, None], out, d), _middle(r.abs(), there), enough


_SPRINGS = {}


def _springs(n, dev):
    """Each node held to those beside it; to those nearer and farther half as much."""
    if (n, dev) not in _SPRINGS:
        at = torch.arange(n[0] * n[1] * n[2]).view(n)
        L = torch.zeros((at.numel(), at.numel()))
        for axis, k in enumerate((1.0, 1.0, 0.5)):
            a, b = (at.narrow(axis, s, n[axis] - 1).flatten() for s in (0, 1))
            k = torch.full((len(a),), k)
            for x, y, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                L.index_put_((x, y), sign * k, True)
        _SPRINGS[n, dev] = L.to(dev)
    return _SPRINGS[n, dev]


def trust(off):
    """What a picture's depth weighs in the room by how far it is from the laser's points (of 1)."""
    return min(1.0, (0.02 / max(off, 0.005)) ** 2)


def again(room, frames, mend, ruler, told=lambda done: None, each=lambda frame, depth, line: None, at_once=12):
    """`frames` put into `room` along `mend`, their depths by `ruler`; `told` how many there are so far, now and then;
    `each`: what else is to be done with a frame, its depth and what of it the laser's line stains. -> how many went in"""
    used = 0
    P = mend.poses([f.n for f in frames], np.array([f.pose for f in frames])) if frames else []
    P = [f.upright @ p for f, p in zip(frames, P)]
    for k in _alike(frames, at_once):
        depths, off = ruler.right([frames[i].depth.astype(np.float32) / 4000 for i in k], [frames[i].K for i in k], [P[i] for i in k], [frames[i].t for i in k])
        for i, d, o in zip(k, depths.cpu().numpy(), off):
            if np.isfinite(o):
                f = frames[i]
                line = f.stain()
                room.add(d, f.sure, f.rgb, f.K, P[i], f.who, trust=trust(o), stain=line)
                each(f, d, line)
                used += 1
        told(k[-1] + 1)
    return used


def _alike(frames, most):
    """Their numbers in turn, in bunches of pictures that lie the same way."""
    k = []
    for i, f in enumerate(frames):
        if k and (len(k) == most or f.depth.shape != frames[k[0]].depth.shape):
            yield k
            k = []
        k.append(i)
    if k:
        yield k
