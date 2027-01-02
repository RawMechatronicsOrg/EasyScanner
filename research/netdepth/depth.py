"""A net's depth pictures put right by the laser that is left, and made one surface.

`whole`: each picture by one size and one shift. `tied`: what the picture is still off by at the laser's points, carried from them into the
gap (kriging: how far a miss tells of its neighbours is read off the misses themselves), so near a line it lies on it, and far from all
lines it is as `whole` has it. `close`: the same by the grid of the room's session. `Volume`: the pictures averaged into one surface, with how
much they differ there."""

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter

import common  # noqa: F401
from cloud import voxel_mean

CARD = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

FEWEST = 25  # points of the laser in a picture, on the surface it shows
EDGE = 0.012  # of the depth: a step within a pixel's neighbours is an outline, and the depth there of neither side


def _put(a):
    return torch.as_tensor(np.asarray(a), device=CARD).float()


class Pictures:
    """Depth pictures of a scan as the net gave them, half size, and their cameras in the board's frame."""

    def __init__(self, scan, net, size=504, frames=None):
        c, z = np.load(scan.dir / f"cut-{size}.npz"), np.load(scan.dir / f"{net}-{size}.npz")
        i = slice(None) if frames is None else frames
        self.D = z["depth"][i].astype(np.float32) / 50
        self.K = c["K"][i].copy()
        self.K[:, :2] /= 2  # pixel 2 i of the whole picture is pixel i here
        M = scan.mesh
        self.R, self.t = c["R"][i] @ M.R, c["t"][i] - np.einsum("nij,j->ni", c["R"][i] @ M.R, M.o)
        self.C = -np.einsum("nji,nj->ni", self.R, self.t)
        s = np.stack([maximum_filter(d, 3) - minimum_filter(d, 3) for d in self.D])
        # over a slant of 72 degrees the depth moves this much in two pixels all the same
        self.good = (s < np.maximum(EDGE, 3.1 * 2 / self.K[:, 0, 0])[:, None, None] * self.D) & (self.D > 1)
        stain = np.stack([binary_dilation(a, iterations=2)[::2, ::2] for a in c["stain"][i]])
        self.good &= ~stain
        v, u = np.mgrid[0:self.D.shape[1], 0:self.D.shape[2]]
        self.ray = np.stack([(u - self.K[0, 0, 2]) / self.K[0, 0, 0], (v - self.K[0, 1, 2]) / self.K[0, 1, 1], np.ones(u.shape)], -1)
        self.f0 = self.K[0, 0, 0]

    def __len__(self):
        return len(self.D)

    def rays(self, k):
        return self.ray * [self.f0 / self.K[k, 0, 0], self.f0 / self.K[k, 1, 1], 1]

    def world(self, k, d):
        return (self.rays(k) * d[..., None] - self.t[k]) @ self.R[k]


class Told:
    """The laser's points that are left, and which of them each picture sees. `mesh_scene`: what may hide them, of the measured alone: the
    smooth sheet over a hollow would hide all that is in it."""

    def __init__(self, P, n, mesh_scene, pictures, apart=1.5):
        self.P, self.n, _ = voxel_mean(P, apart, n)
        self.n /= np.maximum(np.linalg.norm(self.n, axis=1, keepdims=True), 1e-9)
        self.seen = []
        for k in range(len(pictures)):
            v = pictures.C[k] - self.P
            far = np.linalg.norm(v, axis=1)
            Y = self.P @ pictures.R[k].T + pictures.t[k]
            uv = Y[:, :2] / Y[:, 2:] * pictures.K[k][[0, 1], [0, 1]] + pictures.K[k][:2, 2]
            h, w = pictures.D.shape[1:]
            i = np.where(((v * self.n).sum(1) / far > 0.3) & (uv > 2).all(1) & (uv < [w - 3, h - 3]).all(1))[0]
            r = np.c_[np.broadcast_to(pictures.C[k], (len(i), 3)), -v[i] / far[i, None]].astype(np.float32)
            t = mesh_scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy()
            i = i[t > far[i] - 2.0]
            px = np.round(uv[i]).astype(int)
            ok = pictures.good[k][px[:, 1], px[:, 0]]
            self.seen.append((i[ok], px[ok], Y[i[ok], 2]))


def whole(pictures, told, k):
    """-> depth put right by one size and one shift of 1/depth, and the misses left at the laser's points, mm; None with too few"""
    i, px, z = told.seen[k]
    if len(i) < FEWEST:
        return None
    d = pictures.D[k][px[:, 1], px[:, 0]].astype(float)
    s = np.median(z) * np.median(1 / d)
    M, y, w = np.stack([1 / d, np.full(len(d), 1 / np.median(d))], 1), 1 / z, np.ones(len(d))
    hold = 0.02 * len(d) * np.diag([1.0, 1.0]) * np.median(1 / d) ** 2  # to the size alone, where the points do not tell a shift
    for _ in range(12):
        A = (M * w[:, None]).T
        a = np.linalg.solve(A @ M + hold, A @ y + hold @ [1 / s, 0])
        e = (y - M @ a) * z * z
        w = 1 / (1 + (e / (3 * max(1.4826 * np.median(np.abs(e)), 0.2))) ** 2) ** 2
    if a[0] <= 0:
        return None
    out = 1 / np.maximum(a[0] / np.maximum(pictures.D[k], 1) + a[1] / np.median(d), 1e-4)
    left = z - out[px[:, 1], px[:, 0]]
    return (out.astype(np.float32), left) if (np.abs(left) < 8).sum() >= FEWEST else None


class Misses:
    """How far a miss tells of its neighbours: covariance s2 exp(-(r / reach)), and a part of its own. From pairs of points of the same picture."""

    def __init__(self, pictures, told, wholes):
        r, g, v = [], [], []
        rng = np.random.default_rng(0)
        for k, w in enumerate(wholes):
            if w is None:
                continue
            i, _, _ = told.seen[k]
            e = w[1]
            ok = np.abs(e) < 8
            i, e = i[ok], e[ok]
            a, b = rng.integers(0, len(i), (2, 4000))
            r.append(np.linalg.norm(told.P[i[a]] - told.P[i[b]], axis=1))
            g.append(e[a] * e[b])
            v.append(e**2)
        r, g, self.all = np.concatenate(r), np.concatenate(g), float(np.concatenate(v).mean())
        bins = np.array([1, 2, 3, 4.5, 6.5, 9, 13, 18, 25])
        c = np.array([g[(r > a) & (r <= b)].mean() for a, b in zip(bins[:-1], bins[1:])])
        m = (bins[:-1] + bins[1:]) / 2
        best = min(((c - s * np.exp(-m / q)) ** 2 @ np.exp(-m / 10), q, s) for q in (2, 3, 4, 5.5, 7.5, 10, 14, 20) for s in np.linspace(0.1, 1.0, 19) * self.all)
        self.reach, self.size = best[1], best[2]
        self.own = max(self.all - self.size, 0.02 * self.all)


def tied(pictures, told, k, w, misses, most=600, step=4):
    """-> depth, and the spread the kriging expects, both for the whole picture"""
    i, px, _ = told.seen[k]
    e, d = w[1], w[0]
    ok = np.abs(e) < 8  # further off is another surface than the picture shows there
    i, e, px = i[ok], e[ok], px[ok]
    if len(i) > most:
        j = np.random.default_rng(k).permutation(len(i))[:most]
        i, e, px = i[j], e[j], px[j]
    X = pictures.world(k, d)
    P, G = _put(X[px[:, 1], px[:, 0]]).double(), _put(X[::step, ::step]).double()
    h, w_ = G.shape[:2]
    like = lambda a: misses.size * torch.exp(-torch.cdist(a, P) / misses.reach)  # noqa: E731
    c = torch.linalg.cholesky(like(P) + misses.own * torch.eye(len(P), device=CARD, dtype=torch.float64))
    r = like(G.reshape(-1, 3))
    add = r @ torch.cholesky_solve(_put(e).double()[:, None], c)[:, 0]
    spread = (misses.size - (torch.linalg.solve_triangular(c, r.T, upper=False) ** 2).sum(0)).clamp(min=0).sqrt()
    u, v = np.meshgrid(np.arange(d.shape[1], dtype=np.float32) / step, np.arange(d.shape[0], dtype=np.float32) / step)
    up = lambda m: cv2.remap(m.view(h, w_).float().cpu().numpy(), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # noqa: E731
    return d + up(add), up(spread)


def close(pictures, told, k, w, levels=(24, 12, 6, 3), deep=0.03, gate=0.08, let=0.03):
    """As the room's session ties a depth to the laser (its `fine`, settings f3): the misses are spread over a grid of picture and depth,
    blurred, level by level finer; what is far from all points stays as it was."""
    i, px, z = told.seen[k]
    d, z, u, v = _put(w[0] / 1000), _put(z / 1000), _put(px[:, 0]), _put(px[:, 1])
    h, wd = d.shape
    v0, u0 = torch.meshgrid(torch.arange(h, device=CARD).float(), torch.arange(wd, device=CARD).float(), indexing="ij")
    at = torch.as_tensor(px[:, 1].astype(np.int64) * wd + px[:, 0], device=CARD)
    corner = torch.tensor([[a >> 2 & 1, a >> 1 & 1, a & 1] for a in range(8)], device=CARD)
    for p in levels:
        q = torch.log(d.clamp(min=0.1))
        n = int(h / p) + 3, int(wd / p) + 3, int(3.2 / deep) + 3
        e = torch.log(z / d.flatten()[at].clamp(min=0.05))
        s = (e.abs() < gate) / (1 + (e / (2 * let + p / 24 * let)) ** 2)

        def nodes(u, v, q):
            c = torch.stack([v / p + 1, u / p + 1, ((q + 2.4) / deep).clamp(0, n[2] - 3) + 1], -1)
            a = c.long()
            f, j = (c - a)[:, None], a[:, None] + corner
            return (j[..., 0] * n[1] + j[..., 1]) * n[2] + j[..., 2], torch.where(corner.bool(), f, 1 - f).prod(-1)
        a, g = nodes(u, v, q.flatten()[at])
        x = torch.zeros((2, n[0] * n[1] * n[2]), device=CARD)
        x[0].index_add_(0, a.flatten(), (g * (s * e)[:, None]).flatten())
        x[1].index_add_(0, a.flatten(), (g * s[:, None]).flatten())
        x = x.view(2, *n)
        for axis in (1, 2, 3):
            y, m = x * 2, x.shape[axis]
            y.narrow(axis, 1, m - 1).add_(x.narrow(axis, 0, m - 1))
            y.narrow(axis, 0, m - 1).add_(x.narrow(axis, 1, m - 1))
            x = y / 4
        x = x.reshape(2, -1)
        a, g = nodes(u0.flatten(), v0.flatten(), q.flatten())
        d = d * torch.exp((x[0][a] * g).sum(1) / ((x[1][a] * g).sum(1) + 1 / 16)).view_as(d)
    return (d * 1000).cpu().numpy()


class Volume:
    """Depth pictures averaged: at each place how far before or behind the surface they say it is."""

    def __init__(self, lo, hi, h=0.8, thick=3.0):
        self.lo, self.h, self.thick = np.asarray(lo, float) - 4, h, thick
        self.dim = tuple((np.ceil((np.asarray(hi) + 4 - self.lo) / h).astype(int) + 1).tolist())
        g = torch.meshgrid(*(torch.arange(n, device=CARD).float() * h + float(o) for n, o in zip(self.dim, self.lo)), indexing="ij")
        self.X = torch.stack(g, -1).view(-1, 3)
        self.S, self.S2, self.W, self.N, self.G = torch.zeros((5, len(self.X)), device=CARD)

    def add(self, pictures, k, d, spread=None):
        X = pictures.world(k, d)
        n = np.zeros_like(X)
        n[1:-1, 1:-1] = np.cross(X[1:-1, 2:] - X[1:-1, :-2], X[2:, 1:-1] - X[:-2, 1:-1])
        v = X - pictures.C[k]
        cos = np.abs((n * v).sum(-1)) / np.maximum(np.linalg.norm(n, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
        # what is subtracted is measured along the camera's axis, not along the ray
        cos = np.minimum(cos * np.linalg.norm(pictures.rays(k), axis=-1), 1)
        good = pictures.good[k] & (cos > 0.25)
        K, Y = pictures.K[k], self.X @ _put(pictures.R[k]).T + _put(pictures.t[k])
        q = Y[:, 2].clamp(min=1)
        u, v = torch.round(Y[:, 0] / q * K[0, 0] + K[0, 2]).long(), torch.round(Y[:, 1] / q * K[1, 1] + K[1, 2]).long()
        i = torch.where((u >= 0) & (v >= 0) & (u < d.shape[1]) & (v < d.shape[0]) & (Y[:, 2] > 1))[0]
        at = v[i] * d.shape[1] + u[i]
        i, at = (a[torch.as_tensor(good, device=CARD).flatten()[at]] for a in (i, at))
        c = _put(cos).flatten()[at]
        s = (_put(d).flatten()[at] - q[i]) * c
        self.N[i[s > self.thick]] += 1  # looked through
        on = s.abs() <= self.thick
        i, at, s, w = i[on], at[on], s[on], c[on] ** 2
        self.S[i] += w * s
        self.S2[i] += w * s * s
        self.W[i] += w
        if spread is not None:
            self.G[i] += w * _put(spread).flatten()[at]

    def surface(self, least=2.0):
        """-> points, normals (outwards), how many pictures agree on it, how far they are apart there, what the kriging expected; triangles"""
        from scipy.ndimage import map_coordinates
        from skimage.measure import marching_cubes
        S, S2, W, N, G = (a.view(self.dim).cpu().numpy() for a in (self.S, self.S2, self.W, self.N, self.G))
        m = S / np.maximum(W, 1e-6)
        known = (W > least) & (W > 0.7 * N)
        v, f, _, _ = marching_cubes(np.where(known, m, 1.0), 0.0, mask=known)
        P = v * self.h + self.lo
        t = P[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n = np.stack([np.bincount(f.ravel(), np.repeat(n[:, i], 3), len(v)) for i in range(3)], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        g = np.stack(np.gradient(m), -1)
        i = np.round(v).astype(int)
        n *= np.where((g[tuple(i.T)] * n).sum(1) < 0, -1, 1)[:, None]  # outwards is where it is before the surface
        at = lambda a: map_coordinates(a, v.T, order=1)
        w = np.maximum(at(W), 1e-6)
        s = np.sqrt(np.maximum(at(S2) / w - (at(S) / w) ** 2, 0))
        return P, n, w, s, at(G) / w, f
