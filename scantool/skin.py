"""The room's surface as fine points in the colours of the full pictures, a piece at a time as the room changes.

The grid of `fuse.py` says where the surface is; between its cubes it is smooth, so points three times as close lie on it as well.
Their colour comes from the one picture that shows them best: near, straight and with nothing before them. Pictures are not equally
bright, the lamp moves with the phone; so of a picture only what is finer than a cube is taken, and how bright the place is on
the whole is told by the grid, where all pictures are averaged.
"""

import threading

import numpy as np
import torch

from fuse import BLOCK, NOBODY
from wire import KIND

FINE = 3  # points along a cube
COARSE = 16  # px of the full picture averaged for its brightness: about a cube, 1 m away
OF_EACH = 8  # pictures asked for a piece
AWAY = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1e6], [0, 0, 0, 1]])  # the pose of a picture that is not to be asked: it has all of the room behind it


def packed(n):
    """Directions (k, 3) as two bytes each: folded onto an octahedron."""
    n = n / n.abs().sum(1, keepdim=True).clamp_min(1e-9)
    xy = torch.where(n[:, 2:] < 0, (1 - n[:, [1, 0]].abs()) * torch.where(n[:, :2] < 0, -1.0, 1.0), n[:, :2])
    return ((xy * 0.5 + 0.5) * 255).round().clamp(0, 255).byte()


def apart(P, most):
    """Which `most` of the pictures taken from P (n, 4, 4) stay, in turn: again and again one of the two that show the same best goes, that which has another near it. So what was seen once
    keeps its pictures, however long ago that was."""
    ahead, eye = P[:, 2, :3], -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])
    far = np.linalg.norm(eye[:, None] + 1.2 * ahead[:, None] - eye - 1.2 * ahead, axis=2) + np.linalg.norm(eye[:, None] - eye, axis=2)  # of what they look at, and of where from
    far[np.diag_indices(len(P))], gone = np.inf, []
    far[P[:, 2, 3] < AWAY[2, 3] / 2] += 1e3  # of those that nobody knows yet where they belong there is nothing to be said
    for _ in range(len(P) - most):
        i, j = np.unravel_index(np.argmin(far), far.shape)
        k = i if np.partition(far[i], 1)[1] < np.partition(far[j], 1)[1] else j
        far[k], far[:, k] = np.inf, np.inf
        gone.append(k)
    return np.setdiff1d(np.arange(len(P)), gone).tolist()


class Pictures:
    """Full pictures kept on the card, each with the depth found for it and where it was taken from."""

    def __init__(self, size, depth_shape, most, device):
        (w, h), self.most, self.count, self.lock = size, most, 0, threading.Lock()
        self.full = torch.zeros((most, 3, h, w), dtype=torch.uint8, device=device)
        self.rough = torch.zeros((most, 3, h // COARSE, w // COARSE), device=device)
        self.depth = torch.zeros((most, *depth_shape), device=device)
        self.R, self.t = torch.zeros((most, 3, 3), device=device), torch.zeros((most, 3), device=device)
        self.w, self.h = w, h
        self.n, self.P = [], np.zeros((most, 4, 4))  # of each its frame's number, and its pose once more, on the processor

    def put(self, rgb, K, depth, K_depth, pose, n=0):
        """`rgb` (h, w, 3) bytes; `depth` (h, w) m, 0 where the picture is not to be asked. Those that others can stand for best make room."""
        with self.lock:
            self._put(rgb, K, depth, K_depth, pose)
            self.n.append(n)

    def _put(self, rgb, K, depth, K_depth, pose):
        if self.count == self.most:
            stay = apart(self.P, self.most * 2 // 3)
            for a in (self.full, self.rough, self.depth, self.R, self.t, self.P):
                for i, j in enumerate(stay):  # in place: a copy of all would not fit
                    if i != j:
                        a[i] = a[j]
            self.count, self.n = len(stay), [self.n[j] for j in stay]
        i, dev = self.count, self.full.device
        x = torch.from_numpy(rgb).to(dev).permute(2, 0, 1)
        self.full[i] = x
        self.rough[i] = torch.nn.functional.avg_pool2d(x[None].float(), COARSE)[0]
        self.depth[i] = torch.from_numpy(depth).to(dev)
        self.P[i], P = pose, torch.tensor(np.asarray(pose), dtype=torch.float32, device=dev)
        self.R[i], self.t[i] = P[:3, :3], P[:3, 3]
        self.K, self.K_depth = (torch.tensor(np.asarray(k), dtype=torch.float32, device=dev) for k in (K, K_depth))
        self.count += 1

    def move(self, poses, depths=None):
        """`poses` (as many as there are, 4, 4): where they were taken from after all; `depths`: {frame's number: what was found for it}."""
        with self.lock:
            self.P[:len(poses)], P = poses, torch.tensor(np.asarray(poses), dtype=torch.float32, device=self.full.device)
            self.R[:len(P)], self.t[:len(P)] = P[:, :3, :3], P[:, :3, 3]
            for i, n in enumerate(self.n):
                if depths and n in depths:
                    self.depth[i] = torch.from_numpy(depths[n]).to(self.full.device)

    def one(self):
        """A full picture from the middle of the walk, (h, w, 3) BGR, and the pose it was taken from."""
        with self.lock:
            there = [i for i, z in enumerate(self.t[:self.count, 2].tolist()) if z > AWAY[2, 3] / 2] or [0]
            i = there[len(there) // 2]
            P = np.eye(4)
            P[:3, :3], P[:3, 3] = self.R[i].cpu().numpy(), self.t[i].cpu().numpy()
            return self.full[i].permute(1, 2, 0).flip(2).cpu().numpy(), P

    def _look(self, a, f, u, v):
        """Between the pixels of a[f] at (u, v): (n, 3)."""
        h, w = a.shape[2:]
        u, v = u.clamp(0, w - 1.001), v.clamp(0, h - 1.001)
        x, y = u.long(), v.long()
        p, q = (u - x)[:, None], (v - y)[:, None]
        g = lambda i, j: a[f, :, y + j, x + i].float()
        return (g(0, 0) * (1 - p) + g(1, 0) * p) * (1 - q) + (g(0, 1) * (1 - p) + g(1, 1) * p) * q

    def detail(self, X, N, piece, middles, facing):
        """How much brighter each point (n, 3) is than what is about it, by the picture that shows it best; `piece`: which piece it is
        of, `middles`, `facing` (pieces, 3). -> (n, 3), and whether there was such a picture"""
        with self.lock:  # none is moved meanwhile
            return self._detail(X, N, piece, middles, facing)

    def _detail(self, X, N, piece, middles, facing):
        n = self.count
        if not n:
            return torch.ones_like(X), torch.zeros(len(X), dtype=torch.bool, device=X.device)
        R, t = self.R[:n], self.t[:n]
        eye = -torch.einsum("fji,fj->fi", R, t)

        def worth(cos, z, u, v, m):
            inside = (u > m) & (v > m) & (u < self.w - 1 - m) & (v < self.h - 1 - m) & (z > 0.25) & (z < 3)
            return torch.where(inside, cos.clamp_min(0) / z.clamp_min(0.35), 0.0)

        def seen(Y):
            z = Y[..., 2].clamp_min(1e-3)
            return Y[..., 0] / z * self.K[0, 0] + self.K[0, 2], Y[..., 1] / z * self.K[1, 1] + self.K[1, 2]

        # for a piece the pictures that may do, then of those the best for each point
        Y = torch.einsum("fij,bj->bfi", R, middles) + t[None]
        d = torch.nn.functional.normalize(eye[None] - middles[:, None], dim=2)
        some = worth(((d * facing[:, None]).sum(2) + 0.3), Y[..., 2], *seen(Y), -120).topk(min(OF_EACH, n), 1).indices[piece]  # (points, of each)
        Y = torch.einsum("nfij,nj->nfi", R[some], X) + t[some]
        u, v = seen(Y)
        z = Y[..., 2]
        cos = (torch.nn.functional.normalize(eye[some] - X[:, None], dim=2) * N[:, None]).sum(2)
        w = worth(cos, z, u, v, 4)
        k = self.K_depth
        h, wd = self.depth.shape[1:]
        zz = z.clamp_min(1e-3)
        x, y = (Y[..., 0] / zz * k[0, 0] + k[0, 2]).round().long().clamp(0, wd - 1), (Y[..., 1] / zz * k[1, 1] + k[1, 2]).round().long().clamp(0, h - 1)
        w = torch.where((self.depth[some, y, x] - z).abs() < 0.015 + 0.03 * z, w, 0.0)  # nothing stands before it
        w, best = w.max(1)
        i = torch.arange(len(X), device=X.device)
        f, u, v = some[i, best], u[i, best], v[i, best]
        fine, rough = self._look(self.full, f, u, v), self._look(self.rough, f, (u + 0.5) / COARSE - 0.5, (v + 0.5) / COARSE - 0.5)
        return torch.where((w > 0)[:, None], ((fine + 8) / (rough + 8)).clamp(0.2, 5), 1.0), w > 0


class Skin:
    def __init__(self, room, pictures):
        self.room, self.pictures, self.lock, self.drawing = room, pictures, threading.Lock(), threading.Lock()
        self.dim = room.blocks
        self.pieces, self.version, self.points = {}, 0, 0  # number of a piece: (version, bytes)
        self.weight = {}  # and how well its surface was seen: the weight of its cubes, at the mean
        dev = room.device
        # a fine point's place among the cubes about it, one more than a piece on each side
        at = (torch.arange(BLOCK * FINE + 1, device=dev) + 0.5) / FINE - 0.5 + 1
        i = at.floor().long().clamp(0, BLOCK)
        self.W = torch.zeros((len(at), BLOCK + 2), device=dev)
        self.W[torch.arange(len(at)), i], self.W[torch.arange(len(at)), i + 1] = 1 - (at - i), at - i
        self.span = (BLOCK + 2) * room.size  # what the two bytes of a place go over, from one cube before the piece
        self.around = torch.arange(-1, BLOCK + 1, device=dev)

    def _between(self, V):
        """(b, 18, 18, 18, ...) at the fine places: (b, 49, 49, 49, ...)."""
        for _ in range(3):  # each time the first of the three is done and goes to the end
            V = torch.tensordot(V, self.W, ([1], [1]))
        return V if V.dim() == 4 else V.permute(0, 2, 3, 4, 1)

    @torch.inference_mode()
    def _draw(self, ids, least):
        r, dev = self.room, self.room.device
        nx, ny, nz = self.dim
        b = torch.stack([ids // (ny * nz), ids // nz % ny, ids % nz], 1)
        ax = [b[:, a, None] * BLOCK + self.around for a in range(3)]
        there = [(x >= 0) & (x < n) for x, n in zip(ax, r.dim)]  # the last pieces reach out of the grid
        ax = [x.clamp(0, n - 1) for x, n in zip(ax, r.dim)]
        g = ax[0][:, :, None, None], ax[1][:, None, :, None], ax[2][:, None, None, :]
        far = r.far[g].float()
        weight = r.weight[g]
        some = ((weight > least) & there[0][:, :, None, None] & there[1][:, None, :, None] & there[2][:, None, None, :]).float()
        who = r.who[g]
        has = (who != NOBODY).float()
        F, S = self._between(far), self._between(some) > 0.999
        C, H = self._between(r.colour[g].float() * has[..., None]), self._between(has)
        n = BLOCK * FINE
        f = F[:, :n, :n, :n]
        G = torch.stack([F[:, 1:, :n, :n] - f, F[:, :n, 1:, :n] - f, F[:, :n, :n, 1:] - f], -1)
        most = G.abs().max(-1).values
        X, N, at = [], [], []
        for a in range(3):
            j = [slice(None), *(slice(1, None) if k == a else slice(0, n) for k in range(3))]
            e = F[tuple(j)]
            ok = (f * e <= 0) & (f != e) & ((f - e).abs() < 1.5 / FINE) & S[:, :n, :n, :n] & S[tuple(j)] & (G[..., a].abs() >= most)
            i = torch.nonzero(ok)
            k = tuple(i.T)
            p = i[:, 1:].float()
            p[:, a] += f[k] / (f[k] - e[k])
            X.append((p + 0.5) / FINE), N.append(G[k]), at.append(i)
        X, N, at = torch.cat(X), torch.nn.functional.normalize(torch.cat(N), dim=1), torch.cat(at)
        if not len(X):
            return at[:, 0], X, N, X, at[:, 0], at[:, 0]
        piece, k = at[:, 0], tuple(at.T)
        world = r.low + (b[piece] * BLOCK + X) * r.size
        count = torch.bincount(piece, minlength=len(ids)).clamp_min(1)[:, None]
        mean = lambda a: torch.zeros((len(ids), 3), device=dev).index_add_(0, piece, a) / count
        more, _ = self.pictures.detail(world, N, piece, mean(world), torch.nn.functional.normalize(mean(N), dim=1))
        c = (C[k] / H[k][:, None].clamp_min(1e-3)) * more
        cube = (at[:, 1:] // FINE + 1).T
        return piece, X, N, c, who[(piece, *cube)], weight[(piece, *cube)]

    def update(self, most=256, least=2.0, all_of_it=False):
        """Draws again what has changed most; -> how many pieces are left that have changed."""
        with self.drawing:
            return self._update(most, least, all_of_it)

    def finish(self):
        """All there is drawn once more."""
        with self.drawing:
            some = self.room.drawn() if hasattr(self.room, "drawn") else slice(None)  # a room that is mostly air says where there is something: to look through the air takes minutes
            self.room.changed.view(-1)[some] += 1
            if self.pieces:  # and what was drawn once and may be gone since
                self.room.changed.view(-1)[torch.tensor(list(self.pieces), device=self.room.device)] += 1
        while self.update(all_of_it=True):
            pass

    def turn_to(self, room, before=lambda: None):
        """Another room is drawn from now on, the pieces of the one before anew or not at all; `before` is done while nothing is drawn."""
        with self.drawing:
            before()
            self.room = room
            if self.pieces:
                room.changed.view(-1)[torch.tensor(list(self.pieces), device=room.device)] += 1000

    def _update(self, most, least, all_of_it):
        changed = self.room.changed.flatten()
        ids = torch.nonzero(changed > (0 if all_of_it else 40))[:, 0]
        if not len(ids):  # split would give one part all the same, and a room that gave its memory back has nothing to look at
            return 0
        left = max(0, len(ids) - most)
        if left:
            ids = ids[changed[ids].topk(most).indices]
        changed[ids] = 0
        for part in ids.split(48):
            piece, X, N, c, who, weight = self._draw(part, least)
            # as KIND has them, and behind it how well each was seen and its piece: so the card is asked once
            p = ((X + 1) / (BLOCK + 2) * 65535).round().clamp(0, 65535).int().to(torch.uint16)
            r = torch.cat([p.view(torch.uint8), packed(N), c.clamp(0, 255).byte(), who.byte()[:, None], weight.clamp(0, 255).byte()[:, None], piece.int()[:, None].view(torch.uint8)], 1).cpu().numpy()
            piece, weight, r = r[:, KIND.itemsize + 1:].copy().view("<i4")[:, 0], r[:, KIND.itemsize], r[:, :KIND.itemsize].copy().view(KIND)[:, 0]
            r, n = r[np.argsort(piece, kind="stable")], np.bincount(piece, minlength=len(part))
            weight = np.bincount(piece, weight, len(part)) / np.maximum(n, 1)
            ends = np.cumsum(n)
            with self.lock:
                self.weight |= zip(part.tolist(), weight.tolist())
                for i, a, b in zip(part.tolist(), ends - n, ends):
                    self.version += 1
                    self.points += int(b - a) - len(self.pieces.get(i, (0, b""))[1]) // KIND.itemsize
                    self.pieces[i] = self.version, r[a:b].tobytes()
        return left

    def seldom(self):
        """The pieces that were seen little, or None where the room does not say what that is."""
        if (little := getattr(self.room, "little", None)) is None:
            return None
        with self.lock:
            return [i for i, (_, b) in self.pieces.items() if b and self.weight[i] < little]

    def since(self, version, most=6_000_000):
        """What a page that has all up to `version` lacks: the version it has then, and (number, points, points' bytes) one after
        another, the oldest first, not much over `most` bytes."""
        with self.lock:
            new = sorted((v, i, b) for i, (v, b) in self.pieces.items() if v > version)
        out, size = [], 0
        for v, i, b in new:
            out += [np.array([i, len(b) // KIND.itemsize], "<i4").tobytes(), b]
            size, version = size + len(b), v
            if size > most:
                break
        return version, b"".join(out)

    def cloud(self):
        """All of it: places (n, 3) m, colours (n, 3)."""
        P, C = [], []
        low = self.room.low.cpu().numpy()
        for i, (_, b) in list(self.pieces.items()):
            r = np.frombuffer(b, KIND)
            at = np.array([i // (self.dim[1] * self.dim[2]), i // self.dim[2] % self.dim[1], i % self.dim[2]]) * BLOCK * self.room.size
            P.append((low + at - self.room.size + r["p"] / 65535 * self.span).astype(np.float32)), C.append(r["c"])
        return (np.concatenate(P), np.concatenate(C)) if P else (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8))
