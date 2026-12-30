"""The room as sums, so that a picture or a line of the laser that was put in can be taken out again, to the last bit.

As in fuse.py each small cube knows how far the nearest surface is, by all that saw it. But fuse.Room keeps a mean, with a weight that
ends at 60, and what went in cannot come out. Here a cube keeps sums in whole numbers: they have no rounding, so it does not matter in
which order things come and go, and with the same things in it the room is always the same.

What a pixel says counts by how far off it may be, and the laser's own points are in the grid beside the pictures, louder (worth.py).
How often a cube was looked at is kept apart from that: it tells whether there is a surface at all, the other where it is.

The card is shared with a net, and each time something is asked back of it the net's work is waited for. So here nothing is asked: which pieces of the room a picture
can see is worked out on the processor, and what of them it does not see is told nothing, instead of being looked for.

What is given up: a thing that was carried away stays until the pictures that saw it are taken out. The colour is one for eight cubes
(30 mm); what is finer comes from the full pictures (skin.py) anyway. So a cube takes 15 bytes, as in fuse.py. (Which card found a
thing is told by who was last there: that alone is not taken back.)"""

import itertools

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from fuse import BLOCK, FAR, NEAR, NOBODY, plain
from worth import laser

ONE = 10.0  # mm: a pixel or a point so far off counts 1, one half as far off four times that
COUNT = 256  # a count of 1 in whole numbers
BAND = 100  # and a distance of one band
LOW = 28  # bits of the lower sum: room for 90 000 pictures of the surest pixels
STEPS = 16  # of a pixel's worth to the double, in its byte; 160 is a count of 1
SIDE = 8  # cubes along the pieces that a picture is asked for
BEFORE = 8.0  # bands before each point of the laser that are told to be empty, 0.3 m: its light came through there
AT_ONCE = 6000  # of those: 3 million cubes, some ms of the card, then others may have it
METRE = 4000  # of a kept depth
FEW = 50  # points of the surface: what hangs together in fewer is a speck


def worth_of(off):
    """How far off pixels may be, mm, as the byte that is kept of it."""
    return (160 + 2 * STEPS * torch.log2(ONE / off)).round().clamp(1, 255).to(torch.uint8)


class Put:
    """How a picture lies in the room: with it the picture can be taken out."""
    __slots__ = ("depth", "worth", "pose", "trust", "pieces")

    def __init__(self, depth, worth, pose, trust):
        self.depth, self.worth, self.pose, self.trust = depth, worth, pose, trust  # (h, w) <u2, 0: not to be asked; (h, w) bytes; world to camera; how much it is looked by
        self.pieces = None  # of the room that it has something to say of: Sums.pieces_of


class _Of:
    """A grid that is worked out for the cubes that are asked for: what fuse.Room has as `far`, `weight`, `colour`, `who`."""

    def __init__(self, room, what):
        self.what, self.shape, self.device = what, torch.Size(room.dim), room.device

    def __getitem__(self, k):
        return self.what(k)

    def half(self):
        """All of it in half precision, as a tensor's: what label.py keeps of a room. A slab at a time, for the card may be full."""
        return torch.cat([self[x:x + BLOCK].half() for x in range(0, self.shape[0], BLOCK)])


class Sums:
    """`low`, `high`: the corners of the room, m; `size`: a cube's side."""

    def __init__(self, low, high, size=0.015, device="cuda:0"):
        self.corner, self.size, self.device, self.band = [float(a) for a in low], size, torch.device(device), 2.5 * size
        self.low = torch.tensor(self.corner, dtype=torch.float32, device=device)
        self.blocks = [-(-int(np.ceil((b - a) / size - 1e-6)) // BLOCK) for a, b in zip(low, high)]
        self.dim = [n * BLOCK for n in self.blocks]
        # how sure, and that times how far, in one number: the card adds to both in one go
        self.both = torch.zeros(self.dim, dtype=torch.int64, device=device)
        self.looked = torch.zeros(self.dim, dtype=torch.int32, device=device)
        self.half = [n // 2 for n in self.dim]
        self.tint = torch.zeros((*self.half, 4), dtype=torch.int32, device=device)  # three colours, and how many
        self.card = torch.full((int(np.prod(self.half)) + 1,), NOBODY, dtype=torch.uint8, device=device)  # who told of it last; the last is for what is not to be told
        self.changed = torch.zeros(self.blocks, device=device)
        self.before = BEFORE  # not to be changed while a line is in the room
        self.says = torch.tensor([COUNT * 2.0 ** ((k - 160) / STEPS) for k in range(256)], device=device).round().clamp(1, 1 << 14).int()
        a = torch.arange(SIDE, device=device)
        of = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1).view(-1, 3)
        self.step, self.off, self.n_pieces = self._at(*of.T), of.float() * size, [n // SIDE for n in self.dim]
        self.round = SIDE * size * 3**0.5 / 2 + 1e-3  # from a piece's middle to its corner, and a little
        # the same on the processor: pieces of eight pieces, their places and middles
        self.big = np.stack(np.meshgrid(*(np.arange(n) for n in self.blocks), indexing="ij"), -1).reshape(-1, 3) * (BLOCK // SIDE)
        self.big_at = (np.array(self.corner) + (self.big + 1) * SIDE * size).astype(np.float32)
        self.eight = np.stack(np.meshgrid(*[np.arange(2)] * 3, indexing="ij"), -1).reshape(-1, 3)
        two = lambda k: tuple(i // 2 for i in k)  # noqa: E731
        self.far, self.weight = _Of(self, lambda k: self._far(self.both[k])), _Of(self, lambda k: self.looked[k].float() / COUNT)
        self.colour = _Of(self, lambda k: (c := self.tint[two(k)].float())[..., :3] / c[..., 3:].clamp_min(1))
        self.who = _Of(self, lambda k: torch.where(self.tint[two(k)][..., 3] > 0, self.card[:-1].view(self.half)[two(k)], NOBODY))

    def _at(self, x, y, z):
        return (x * self.dim[1] + y) * self.dim[2] + z

    @staticmethod
    def _far(both):
        """In bands; 1 where nothing is known."""
        sure = both & (1 << LOW) - 1
        return torch.where(sure > 0, (both >> LOW).float() / (sure.clamp_min(1).float() * BAND), 1.0)

    def _tell(self, i, count, d):
        self.both.view(-1).index_add_(0, i, (count * (d * BAND).round().int()).long() * (1 << LOW) + count)

    # ── pictures ──

    @torch.inference_mode()
    def ready(self, depths, sures):
        """Depths (n, h, w), m, on the card, as they are kept: 0 where they are not to be asked. As fuse.Room.add has it."""
        d, s = depths.float(), sures.float()
        good = plain(d) & (s >= torch.quantile(s[:, ::4, ::4].flatten(1), 0.1, dim=1)[:, None, None])
        return torch.where(good, (d * METRE).round(), 0).to(torch.uint16)

    @staticmethod
    def first(depth, sure, off):
        """The same on the processor for one picture as it comes, whose depth is `off` (of 1) from the lines of the last seconds: (depth, worth) as they are kept.
        Little is known yet of where it is off, so it does not count much."""
        d = np.asarray(depth, np.float32)
        good = plain(d) & (sure >= np.quantile(sure[::4, ::4], 0.1))
        worth = 160 + 2 * STEPS * np.log2(ONE / np.clip(1500 * max(off, 0.01) * d, 3, 200))
        return np.where(good, np.round(d * METRE), 0).astype(np.uint16), worth.round().clip(1, 255).astype(np.uint8)

    def pieces_of(self, depth, K, pose):
        """Which pieces a picture has something to say of, by number. First eight together are asked, then each of them. Some too many do no harm."""
        (h, w), P, S = depth.shape, (K @ pose[:3]).astype(np.float32), SIDE * self.size
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        slant = [np.hypot(k, e) for k, c, m in ((fx, cx, w), (fy, cy, h)) for e in (c + 1, m - c + 1)]

        def inside(X, r):
            """Balls about X: where they are in the picture, and which are in its cone at all."""
            x, y, z = (X @ P[:, :3].T + P[:, 3]).T
            ok = (z > NEAR / 2 - r) & (z < FAR + self.band + r)
            for s, side in zip(slant, (x + z, (w + 1) * z - x, y + z, (h + 1) * z - y)):
                ok &= side > -r * s
            return ok, (x, y, z)
        b = (self.big[inside(self.big_at, 2 * self.round)[0]][:, None] + self.eight).reshape(-1, 3)
        ok, q = inside((np.array(self.corner) + (b + 0.5) * S).astype(np.float32), self.round)
        b, (x, y, z) = b[ok], (a[ok] for a in q)
        # not behind the farthest thing there: the picture in tiles of 16, 32, ... px, each with those about it
        a = np.maximum(z, 0.12)
        level = np.ceil(np.log2(max(fx, fy) * self.round / a / 16)).clip(0, 4).astype(int)
        u, v, most = (x / a).clip(0, w - 1).astype(int), (y / a).clip(0, h - 1).astype(int), np.zeros(len(b), np.float32)
        t = np.pad(depth, ((0, -h % 256), (0, -w % 256)))
        for i, side in enumerate((16, 2, 2, 2, 2)):
            t = t.reshape(t.shape[0] // side, side, t.shape[1] // side, side).max((1, 3))
            wide = np.pad(t, 1)
            wide = np.max([wide[1 + i_:wide.shape[0] - 1 + i_, 1 + j_:wide.shape[1] - 1 + j_] for i_ in (-1, 0, 1) for j_ in (-1, 0, 1)], 0)
            k = level == i
            most[k] = wide[v[k] // (16 << i), u[k] // (16 << i)] / METRE
        b = b[(z - self.round < most + self.band) & (most > 0)]
        return ((b[:, 0] * self.n_pieces[1] + b[:, 1]) * self.n_pieces[2] + b[:, 2]).astype(np.int32)

    @torch.inference_mode()
    def move(self, frames, puts, signs):
        """`frames` (settle.Frame), all of one shape, into the room (sign 1) or out of it (-1) as `puts` have them. Two threads may do so at a time: sums do not mind.

        Each number is worked out by itself and not by a product of matrices: the rounding of those depends on what else is in the bunch."""
        if not frames:
            return
        dev, n, (h, w) = self.device, len(frames), puts[0].depth.shape
        row = w + 2
        for f, p in zip(frames, puts):
            if p.pieces is None:
                p.pieces = self.pieces_of(p.depth, f.K, p.pose)
        D, V, tint = (_up(np.stack(x), dev) for x in ([p.depth for p in puts], [p.worth for p in puts], [tint_of(f) for f in frames]))
        Q = _card([p.pose for p in puts], dev)
        P = _card([f.K @ p.pose[:3] for f, p in zip(frames, puts)], dev)  # with the lens in it a cube costs two divisions
        K = _card([[f.K[0, 0], f.K[1, 1], f.K[0, 2], f.K[1, 2]] for f in frames], dev)
        trust, sign, who = _card([p.trust * COUNT for p in puts], dev), _up(np.array(signs, np.int32), dev)[:, None, None], _up(np.array([f.who for f in frames], np.uint8), dev)
        which, piece = _up(np.repeat(np.arange(n), [len(p.pieces) for p in puts]), dev), _up(np.concatenate([p.pieces for p in puts]).astype(np.int64), dev)
        D = D.float() / METRE
        small = D[:, : h // 2 * 2 : 2, : w // 2 * 2 : 2]
        looked = (trust[:, None, None] / D.clamp_min(0.4) ** 2).round().clamp_min(1).int() * sign
        # a frame of nothing about each picture: what falls beside it needs no question
        D, V, looked = (torch.nn.functional.pad(x, (1, 1, 1, 1), value=v).view(-1) for x, v in ((torch.where(D > 0, D, -9.0), -9.0), (self.says[V.long()] * sign, 0), (looked, 0)))
        off = [a.T for a in _turn(self.off[:, None], P[None])]
        for f, b in zip(which.split(AT_ONCE), piece.split(AT_ONCE)):
            b = torch.stack([b // (self.n_pieces[1] * self.n_pieces[2]), b // self.n_pieces[2] % self.n_pieces[1], b % self.n_pieces[2]], 1)
            x, y, z = (o[f] + (a + P[f, i, 3])[:, None] for i, (o, a) in enumerate(zip(off, _turn(self.low + (b * SIDE + 0.5) * self.size, P[f]))))
            behind = z <= NEAR / 2
            u, v = x.div_(z).round_().clamp_(-1, w).add_(1), y.div_(z).round_().clamp_(-1, h).add_(1)
            p = v.mul_(row).add_(u).nan_to_num_(0).int().add_((f * ((h + 2) * row)).int()[:, None])
            d = D[p].sub_(z).masked_fill_(behind, -9)
            there = (d > -self.band).int()
            i = (self._at(*(b * SIDE).T)[:, None] + self.step).view(-1)
            self._tell(i, V[p].mul_(there).view(-1), d.div_(self.band).clamp_(-1, 1).view(-1))
            self.looked.view(-1).index_add_(0, i, looked[p].mul_(there).view(-1))
        self._tint(small, tint, K, Q, sign, who)

    def _tint(self, D, tint, K, Q, sign, who):
        """The colours of pictures at half their size, where their surface is and a little before and behind it. The last, for it says what is to be drawn anew."""
        n, h, w = D.shape
        v, u = torch.meshgrid(torch.arange(h, device=D.device) * 2 + 0.5, torch.arange(w, device=D.device) * 2 + 0.5, indexing="ij")
        ray = (u - K[:, 2, None, None]) / K[:, 0, None, None], (v - K[:, 3, None, None]) / K[:, 1, None, None]
        size, half = 2 * self.size, torch.tensor(self.half, device=D.device)
        good, back, t = (D > 0) & (tint.sum(-1) > 0), Q[:, None, None, :3, :3].transpose(-1, -2), torch.cat([tint.int(), torch.ones_like(tint[..., :1], dtype=torch.int32)], -1)
        for s in (-0.5, 0.0, 0.5):
            z = D + s * size
            X = torch.stack([ray[0] * z - Q[:, 0, 3, None, None], ray[1] * z - Q[:, 1, 3, None, None], z - Q[:, 2, 3, None, None]], -1)
            q = torch.floor((torch.stack(_turn(X, back), -1) - self.low) / size).long()
            ok = good & ((q >= 0) & (q < half)).all(-1)
            i = torch.where(ok, (q[..., 0] * self.half[1] + q[..., 1]) * self.half[2] + q[..., 2], 0)
            self.tint.view(-1, 4).index_add_(0, i.view(-1), (t * (sign * ok)[..., None]).view(-1, 4))
            self.card[torch.where(ok & (sign > 0), i, len(self.card) - 1).view(-1)] = who[:, None, None].expand(n, h, w).reshape(-1)
        q = torch.where(ok[..., None], q, 0) // (BLOCK // 2)
        self.changed.view(-1).index_add_(0, ((q[..., 0] * self.blocks[1] + q[..., 1]) * self.blocks[2] + q[..., 2]).view(-1), ok.float().view(-1))

    # ── the laser ──

    @torch.inference_mode()
    def lines(self, Y, of, poses, signs, loud, focal=410.0, apart=2):
        """Lines of the laser into the room (1) or out of it (-1): their points Y (m, 3) before the camera, m, on the card, of the line `of` (m,); each line's pose,
        world to camera, and how `loud` it is beside a pixel. They are told along their rays, a band behind the point and `before` it. They say where the surface
        is, not that there is one.
        `focal`, `apart`: px, of the picture they were found in and from one point to the next: so many fall into one cube."""
        dev = self.device
        P, z, n = _card(poses, dev)[of], Y[:, 2], torch.tensor(self.dim, device=dev)
        count = (COUNT * _card(loud, dev)[of] * (ONE / laser(z)) ** 2 * (z * apart / (focal * self.size)).clamp(max=1) / 2).round().clamp_min(1).int() * _up(np.array(signs, np.int32), dev)[of]
        s = torch.arange(-5, int(round(5 * self.before)) + 1, device=dev) * (self.size / 2)  # half a cube at a time
        for i in range(0, len(s), 12):
            z_ = z[:, None] - s[i:i + 12]
            q = torch.stack(_turn(Y[:, None] * (z_ / z[:, None])[..., None] - P[:, None, :3, 3], P[:, None, :3, :3].transpose(-1, -2)), -1)
            q = torch.floor((q - self.low) / self.size).long()
            d = (z[:, None] - (_turn(self.low + (q + 0.5) * self.size, P[:, None])[2] + P[:, None, 2, 3])) / self.band
            ok = ((q >= 0) & (q < n)).all(-1) & (d > -1) & (z_ > 0.15)
            self._tell(torch.where(ok, self._at(*q.unbind(-1)), 0).view(-1), (count[:, None] * ok).view(-1), d.clamp(-1, 1).view(-1))
        q = torch.floor((torch.stack(_turn(Y - P[:, :3, 3], P[:, :3, :3].transpose(-1, -2)), -1) - self.low) / self.size).long()
        ok = ((q >= 0) & (q < n)).all(-1)
        q = torch.where(ok[:, None], q, 0) // BLOCK  # what is to be drawn anew
        self.changed.view(-1).index_add_(0, (q[:, 0] * self.blocks[1] + q[:, 1]) * self.blocks[2] + q[:, 2], ok.float())

    # ── what is asked of it ──

    def kept(self):
        """All of it, in the computer's memory: with it `back` makes the room what it was, and needs nothing of the card."""
        return [a.to("cpu", copy=True) for a in (self.both, self.looked, self.tint, self.card, self.changed)]

    def back(self, kept):
        for a, b in zip((self.both, self.looked, self.tint, self.card, self.changed), kept):
            a.copy_(b)

    def clear(self):
        self.card.fill_(NOBODY)
        for a in (self.both, self.looked, self.tint, self.changed):
            a.zero_()

    @torch.inference_mode()
    def at(self, X):
        """As fuse.Room.at: of the places X (n, 3), m, how far the surface is, and the weight of that, 0 where nobody looked."""
        i = torch.floor((torch.as_tensor(X, dtype=torch.float32, device=self.device) - self.low) / self.size).long()
        dim = torch.tensor(self.dim, device=self.device)
        ok, i = ((i >= 0) & (i < dim)).all(1), tuple(i.clamp(min=0).minimum(dim - 1).T)
        return self.far[i].cpu().numpy(), torch.where(ok, self.weight[i], 0.0).cpu().numpy()

    @torch.inference_mode()
    def surface(self, least=2.0, most=None):
        """As fuse.Room.surface, a part of the room at a time, so that it takes little memory beside."""
        P, C = [torch.zeros((0, 3), device=self.device)], [torch.zeros((0, 3), device=self.device)]
        for axis, i, _, a, b in self._between(least):
            at = self.low + (i + 0.5) * self.size
            at[:, axis] += a / (a - b) * self.size
            P.append(at), C.append(self.colour[tuple(i.T)])
        P, C = torch.cat(P), torch.cat(C)
        if most and len(P) > most:
            k = torch.randperm(len(P), device=self.device)[:most]
            P, C = P[k], C[k]
        return P.cpu().numpy(), C.clamp(0, 255).byte().cpu().numpy(), np.zeros(len(P), np.uint8)

    def _between(self, least):
        """Where the surface passes from one cube to the next, along one axis after the other and a part of the room at a time: (axis, the one (n, 3), the other, how far the
        surface is from each)."""
        for axis in range(3):
            for x in range(0, self.dim[0], 96):
                y = min(x + 96 + (axis == 0), self.dim[0])
                f, w, m = self.both[x:y] >> LOW, self.looked[x:y], (y - x if axis == 0 else self.dim[axis]) - 1
                i = torch.nonzero((torch.minimum(w.narrow(axis, 0, m), w.narrow(axis, 1, m)) > least * COUNT) & ((f.narrow(axis, 0, m) < 0) != (f.narrow(axis, 1, m) < 0)))
                i[:, 0] += x
                j = i.clone()
                j[:, axis] += 1
                a, b = self.far[tuple(i.T)], self.far[tuple(j.T)]
                ok = (a * b < 0) & (a.abs() + b.abs() < 1.5)
                yield axis, i[ok], j[ok], a[ok], b[ok]

    @torch.inference_mode()
    def tidy(self, few=FEW, least=2.0):
        """The specks out of the finished room: where fewer than `few` points of the surface hang together it is as if nobody had looked. The last that is done to it, for
        after that nothing can be taken out any more. -> how many points"""
        I, J = (np.concatenate(x) for x in zip(*((i.cpu().numpy(), j.cpu().numpy()) for _, i, j, _, _ in self._between(least))))
        wide = np.array(self.dim) + 2  # with a rim: at the end of a row the next does not begin
        at, of, points = np.unique(((I[:, 0] + 1) * wide[1] + I[:, 1] + 1) * wide[2] + I[:, 2] + 1, return_inverse=True, return_counts=True)
        one, two = [], []
        for x, y, z in list(itertools.product((-1, 0, 1), repeat=3))[14:]:  # each two that touch, once
            next_ = at + (x * wide[1] + y) * wide[2] + z
            k = np.searchsorted(at, next_).clip(max=max(len(at) - 1, 0))
            there = np.flatnonzero(at[k] == next_)
            one.append(there), two.append(k[there])
        one, two = np.concatenate(one), np.concatenate(two)
        _, heap = connected_components(coo_matrix((np.ones(len(one), np.int8), (one, two)), (len(at), len(at))), directed=False)
        speck = (np.bincount(heap, points) < few)[heap][of.reshape(-1)]
        for K in (I[speck], J[speck]):
            self.looked[tuple(torch.from_numpy(K.T).to(self.device))] = 0
        return int(speck.sum())

    def unlike(self, other):
        """In how many cubes two rooms are not the same."""
        return int((self.both != other.both).sum()) + int((self.looked != other.looked).sum()) + int((self.tint != other.tint).any(-1).sum())


def _up(x, dev):
    """An array to the card. From memory that stays where it is the card takes it by itself, and nobody waits."""
    x = torch.from_numpy(np.ascontiguousarray(x))
    if torch.device(dev).type != "cuda":
        return x
    try:
        return x.pin_memory().to(dev, non_blocking=True)
    except torch.OutOfMemoryError:
        raise
    except RuntimeError:  # there is no such memory for the moment
        return x.to(dev)


def _card(x, dev):
    return _up(np.asarray(x, np.float32), dev)


def _turn(X, R):
    """R @ X, number by number."""
    return [X[..., 0] * R[..., i, 0] + X[..., 1] * R[..., i, 1] + X[..., 2] * R[..., i, 2] for i in range(3)]


def tint_of(f):
    """A picture's colours at half its size, (h / 2, w / 2, 3): black where the laser's line stains it. Kept with the picture: it goes in and out with the same."""
    if getattr(f, "tint", None) is None:
        h, w = (n // 2 for n in f.depth.shape)
        four = lambda x: x[:2 * h, :2 * w].reshape(h, 2, w, 2, *x.shape[2:])  # noqa: E731
        c, s = four(np.asarray(f.rgb, np.uint16)).sum((1, 3)) // 4, four(f.stain()).any((1, 3))
        f.tint = np.where(s[..., None], 0, np.maximum(c, 1)).astype(np.uint8)
    return f.tint
