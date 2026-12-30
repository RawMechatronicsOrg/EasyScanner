"""The room as sums, so that a picture or a line of the laser that was put in can be taken out again, to the last bit; and only where there is something.

As in fuse.py each small cube knows how far the nearest surface is, by all that saw it. But fuse.Room keeps a mean, with a weight that
ends at 60, and what went in cannot come out. Here a cube keeps sums in whole numbers: they have no rounding, so it does not matter in
which order things come and go, and with the same things in it the room is always the same.

What a pixel says counts by how far off it may be, and the laser's own points are in the grid beside the pictures, louder (worth.py).
How often a cube was looked at is kept apart from that: it tells whether there is a surface at all, the other where it is.

Nine tenths of a room are air. So there are cubes only in the pieces of 8 x 8 x 8 where some picture or line has its surface, a tenth of the whole: such a piece is
begun by the first of them and given back after the last. But what looks through a piece has to be told as well, or sheets that are not there stay, and most of that comes before the
piece is begun or after. Therefore it is told to coarser cells that are everywhere the light went, and a cube is what both say. Which of the two a picture tells of a piece hangs on that
picture alone and on nothing that was there before: so here too the order does not matter, and nothing has to be told again when a piece is begun.

The card is shared with a net, and each time something is asked back of it the net's work is waited for. So here nothing is asked: which pieces a picture tells,
and where on the card these are, is worked out on the processor.

What is given up: a thing that was carried away stays until the pictures that saw it are taken out. The colour is one for eight cubes
(30 mm); what is finer comes from the full pictures (skin.py) anyway. So a cube takes 14 bytes. (Which card found a
thing is told by who was last there: that alone is not taken back.)"""

import itertools
import threading
import time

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
SIDE = 8  # cubes along a piece
CELL, REGION = 2, 4  # cubes along a cell of the light; pieces along what it is kept by, half a metre. With cells of 4 cubes edges are lost already
CUBES, TINTS, CELLS = SIDE**3, (SIDE // 2) ** 3, (SIDE // CELL) ** 3  # of a piece
PIECES, REGIONS = 1 << 14, 1 << 10  # by so many the room grows: 120 MB, what a walk of four minutes needs; and that of the light, 34 MB
SPARE_GB = 0.5  # of the card that others need while the room grows: the solve, the net's answers, what is drawn
AGAIN_S = 5.0  # after a full card it is tried again
BEFORE = 8.0  # bands before each point of the laser that are told to be empty, 0.3 m: its light came through there
AT_ONCE = 6000  # pieces: 3 million cubes, some ms of the card, then others may have it
METRE = 4000  # of a kept depth
ABOUT, AGREE = 2, 0.010  # cubes to every side that a cube of the finished room is eased by, where they say the same of the surface to so many m
FEW = 50  # points of the surface: what hangs together in fewer is a speck
DARK = np.array([-1], np.int32)  # behind the pieces of a line whose light was not told: the card had no space for all of it
AIR = (BAND << LOW) + 1  # what one count of light says of a cube: a band and more before the surface


def worth_of(off):
    """How far off pixels may be, mm, as the byte that is kept of it."""
    return (160 + 2 * STEPS * torch.log2(ONE / off)).round().clamp(1, 255).to(torch.uint8)


class Put:
    """How a picture lies in the room: with it the picture can be taken out."""
    __slots__ = ("depth", "worth", "pose", "trust", "near", "clear", "lacks", "outside")

    def __init__(self, depth, worth, pose, trust):
        self.depth, self.worth, self.pose, self.trust = depth, worth, pose, trust  # (h, w) <u2, 0: not to be asked; (h, w) bytes; world to camera; how much it is looked by
        self.near = self.clear = None  # the pieces its surface is in, and those it looks through: Sums.pieces_of
        self.lacks, self.outside = False, 0.0  # the card was full: not all of the first were told; the share of it that lies outside the room


class Pool:
    """Numbers on the card for those of many places that have something to tell, a row for each. A place gets its row with the first that tells it something and gives it back after
    the last: by then all that went in has come out, so it holds zeros. New rows come `step` at a time beside those that are there, for another thread may be writing."""

    def __init__(self, places, step, device, **kinds):
        self.step, self.device, self.kinds = step, device, kinds  # kinds: name=(numbers in a row, what kind of)
        self.row, self.uses, self.free, self.parts, self.full = np.full(places, -1, np.int32), np.zeros(places, np.int32), np.zeros(0, np.int32), [], -np.inf
        self.on_card = torch.full((places,), -1, dtype=torch.int32, device=device)  # `row`, for who reads

    def take(self, lists, spare=0.0):
        """Each of `lists` (places, each once) tells its places something. -> of each those that have a row: all, unless the card is full."""
        every = np.concatenate(lists)
        new = np.unique(every[self.row[every] < 0])
        if len(new):
            while len(self.free) < len(new) and self._grow(spare):
                pass
            some = new[:len(self.free)]
            self.row[some], self.free = self.free[:len(some)], self.free[len(some):]
            self.on_card[_up(some.astype(np.int64), self.device)] = _up(self.row[some], self.device)
            if len(some) < len(new):
                lists = [k[self.row[k] >= 0] for k in lists]
                every = np.concatenate(lists)
        np.add.at(self.uses, every, 1)
        return lists

    def roomy(self):
        """Whether it is worth it to ask for rows."""
        return len(self.free) > 0 or time.monotonic() - self.full > AGAIN_S

    def leave(self, lists):
        """They are taken out again, and the card has been told so."""
        every = np.concatenate(lists)
        np.subtract.at(self.uses, every, 1)
        gone = np.unique(every[self.uses[every] == 0])
        if len(gone):
            self.free = np.r_[self.row[gone], self.free]
            self.row[gone] = -1
            self.on_card[_up(gone.astype(np.int64), self.device)] = -1

    def _grow(self, spare):
        if not self.roomy():
            return False
        try:
            if self.device.type == "cuda" and torch.cuda.mem_get_info(self.device)[0] + torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device) < (spare if self.parts else 0) * 2**30 + self.step_bytes():  # the first it gets anyway
                raise torch.OutOfMemoryError("others need the rest")
            with torch.inference_mode(False):  # whoever comes may write into them
                self.parts.append({k: torch.zeros((self.step + 1, *n), dtype=kind, device=self.device) for k, (n, kind) in self.kinds.items()})  # the last is for what is not to be told
        except torch.OutOfMemoryError:
            self.full = time.monotonic()
            return False
        self.free = np.r_[self.free, np.arange(self.step, dtype=np.int32) + self.step * (len(self.parts) - 1)]
        return True

    def step_bytes(self):
        """That it grows by."""
        return self.step * sum(int(np.prod(n)) * torch.empty(0, dtype=kind).element_size() for n, kind in self.kinds.values())

    def pairs(self, lists, place=lambda k: k):
        """Who tells what to which row, for the card: (a part of the rows, which of `lists`, what it has there, the row), AT_ONCE at most each time."""
        which, k = np.repeat(np.arange(len(lists)), [len(x) for x in lists]), np.concatenate(lists)
        row = self.row[place(k)]
        part = row // self.step
        if len(self.parts) > 1:
            o = np.argsort(part, kind="stable")
            which, k, row, part = which[o], k[o], row[o], part[o]
        ends, up = np.searchsorted(part, np.arange(len(self.parts) + 1)), _up(np.stack([which, k, row % self.step]).astype(np.int64), self.device)
        for part, a, b in zip(self.parts, ends, ends[1:]):
            for i in range(a, b, AT_ONCE):
                yield part, *up[:, i:min(i + AT_ONCE, b)]

    def read(self, place, i, *names):
        """The numbers `i` of the rows of `place`, 0 where it has none."""
        row, out = self.on_card[place].long(), []
        for name in names:
            n, kind = self.kinds[name]
            got = torch.zeros((*row.shape, *n[1:]), dtype=kind, device=self.device)
            for p, part in enumerate(list(self.parts)):
                here = row // self.step == p if len(self.parts) > 1 else row >= 0
                got = torch.where(here.view(*here.shape, *[1] * (len(n) - 1)), part[name][torch.where(here, row - p * self.step, self.step), i], got)
            out.append(got)
        return out

    def clear(self):
        self.row.fill(-1), self.uses.fill(0), self.on_card.fill_(-1)
        self.free = np.arange(self.step * len(self.parts), dtype=np.int32)
        for part in self.parts:
            for a in part.values():
                a.zero_()

    def kept(self):
        return self.row.copy(), self.uses.copy(), self.free.copy(), [{k: a.to("cpu", copy=True) for k, a in part.items()} for part in self.parts]

    def back(self, kept):
        self.clear()
        n = self.step * len(kept[3])
        self.row, self.uses, self.free = kept[0].copy(), kept[1].copy(), np.r_[kept[2], self.free[n:]]
        self.on_card.copy_(torch.from_numpy(self.row))
        for part, was in zip(self.parts, kept[3]):
            for k, a in was.items():
                part[k].copy_(a)

    def unlike(self, other, names):
        """In how many numbers it is not the same as another."""
        out = 0
        for k in np.array_split(p := np.flatnonzero((self.row >= 0) | (other.row >= 0)), len(p) // 2000 + 1):
            for name in names:
                i = torch.arange(self.kinds[name][0][0], device=self.device)
                a, b = (x.read(torch.from_numpy(k).to(self.device)[:, None], i, name)[0] for x in (self, other))
                out += int((a != b).view(*a.shape[:2], -1).any(-1).sum())
        return out


class _Of:
    """A grid that is worked out for the cubes that are asked for: what fuse.Room has as `far`, `weight`, `colour`, `who`."""

    def __init__(self, room, what):
        self.what, self.shape, self.device = what, torch.Size(room.dim), room.device

    def __getitem__(self, k):
        """By three tensors of whole numbers, or by slices."""
        if not isinstance(k, tuple) or not torch.is_tensor(k[0]):
            k = (k if isinstance(k, tuple) else (k,)) + (slice(None),) * 3
            k = torch.meshgrid(*(torch.arange(n, device=self.device)[s] for n, s in zip(self.shape, k)), indexing="ij")
        return self.what(*k)


class Grid:
    """Cubes in pieces of 8 x 8 x 8, of which only some are there. Who has them says which (`there`), and how far the surface is from each and its weight (`read`)."""

    def _grid(self, low, size, dim, device):
        self.corner, self.size, self.device, self.band, self.dim = [float(a) for a in low], size, torch.device(device), 2.5 * size, dim
        self.low, self.n_pieces = torch.tensor(self.corner, dtype=torch.float32, device=device), [-(-n // SIDE) for n in dim]
        self.far, self.weight = _Of(self, lambda *k: self.read(*k)[0]), _Of(self, lambda *k: self.read(*k)[1])

    def _inside(self, x, y, z, m=1):
        """Whether boxes of m cubes a side are in the room."""
        return (x >= 0) & (y >= 0) & (z >= 0) & (x < self.dim[0] // m) & (y < self.dim[1] // m) & (z < self.dim[2] // m)

    def piece(self, x, y, z):
        return (x * self.n_pieces[1] + y) * self.n_pieces[2] + z

    def places(self, k):
        """Of pieces by number where they are, (n, 3)."""
        _, ny, nz = self.n_pieces
        return np.stack([k // (ny * nz), k // nz % ny, k % nz], -1)

    @torch.inference_mode()
    def at(self, X):
        """As fuse.Room.at: of the places X (n, 3), m, how far the surface is, and the weight of that, 0 where nobody looked."""
        i = torch.floor((torch.as_tensor(X, dtype=torch.float32, device=self.device) - self.low) / self.size).long()
        return tuple(a.cpu().numpy() for a in self.read(*i.T))

    def _between(self, least, at_once=3000):
        """Where the surface passes from one cube to the next, along one axis after the other and some pieces at a time: (axis, the one (n, 3), the other, how far the
        surface is from each)."""
        ids = self.there()
        k, there = self.places(ids), np.zeros(np.array(self.n_pieces) + 1, bool)
        there[tuple(k.T)] = True
        for axis in range(3):
            before = k.copy()
            before[:, axis] -= 1  # -1 is the last, where nothing is
            alone = torch.from_numpy(~there[tuple(before.T)]).to(self.device)  # nobody else tells how it goes on from the piece before
            for part, first in zip(torch.from_numpy(k * SIDE).to(self.device).split(at_once), alone.split(at_once)):
                a = torch.arange(SIDE, device=self.device)
                g = [part[:, i, None] + (torch.arange(-1, SIDE + 1, device=self.device) if i == axis else a) for i in range(3)]
                far, weight = self.read(g[0][:, :, None, None], g[1][:, None, :, None], g[2][:, None, None, :])
                a, b, wa, wb = (x.narrow(axis + 1, s, SIDE + 1) for x in (far, weight) for s in (0, 1))
                ok = (a * b < 0) & (a.abs() + b.abs() < 1.5) & (torch.minimum(wa, wb) > least)
                ok.narrow(axis + 1, 0, 1).logical_and_(first[:, None, None, None])
                i = torch.nonzero(ok)
                k_ = tuple(i.T)
                one = part[i[:, 0]] + i[:, 1:]
                one[:, axis] -= 1
                two = one.clone()
                two[:, axis] += 1
                yield axis, one, two, a[k_], b[k_]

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


class Sums(Grid):
    """`low`, `high`: the corners of the room, m; `size`: a cube's side. However large that is, it takes 4 bytes for each piece of 12 cm in it, and 7 KB for each that has a surface."""

    def __init__(self, low, high, size=0.015, device="cuda:0"):
        self.blocks = [-(-int(np.ceil((b - a) / size - 1e-6)) // BLOCK) for a, b in zip(low, high)]
        self._grid(low, size, [n * BLOCK for n in self.blocks], device)
        dev = self.device
        # both: how sure, and that times how far, in one number: the card adds to both in one go; tint: three colours, and how many; card: who told of it last
        self.fine = Pool(int(np.prod(self.n_pieces)), PIECES, dev, both=((CUBES,), torch.int64), looked=((CUBES,), torch.int32), tint=((TINTS, 4), torch.int32), card=((TINTS,), torch.uint8))
        self.n_regions = [-(-n // REGION) for n in self.n_pieces]
        self.light = Pool(int(np.prod(self.n_regions)), REGIONS, dev, sure=((REGION**3 * CELLS,), torch.int32), looked=((REGION**3 * CELLS,), torch.int32))
        self.lock = threading.Lock()  # held while places get their rows or give them back: nothing of the card is waited for then
        self.changed = torch.zeros(self.blocks, device=dev)
        self.before = BEFORE  # not to be changed while a line is in the room
        self.says = torch.tensor([COUNT * 2.0 ** ((k - 160) / STEPS) for k in range(256)], device=dev).round().clamp(1, 1 << 14).int()
        self.off, self.cell_off = (torch.from_numpy(_steps(n) * (SIDE // n) + (SIDE // n - 1) / 2).to(dev).float() * size for n in (SIDE, SIDE // CELL))  # from a piece's first cube
        self.cube, self.cell = torch.arange(CUBES, device=dev), torch.arange(CELLS, device=dev)
        self.rays = {}  # of pictures' pixels, on the processor
        tint = lambda *k: self._tints(*(i // 2 for i in k))  # noqa: E731
        self.colour = _Of(self, lambda *k: (c := tint(*k)[0].float())[..., :3] / c[..., 3:].clamp_min(1))
        self.who = _Of(self, lambda *k: torch.where((c := tint(*k))[0][..., 3] > 0, c[1], NOBODY))

    # ── what is asked of it ──

    def there(self):
        return np.flatnonzero(self.fine.row >= 0)

    def drawn(self):
        """The pieces of BLOCK cubes, as `changed` has them, that a surface may be in: those with cubes, and those next to them, for it is drawn between the last cube of the one and the first of the other."""
        k, all_ = self.places(self.there()) * SIDE, np.array(self.blocks)
        k = np.unique(np.concatenate([(k + step * (SIDE + 1) - 1) // BLOCK for step in _steps(2)]), axis=0)
        x, y, z = k[((k >= 0) & (k < all_)).all(1)].T
        return torch.from_numpy((x * all_[1] + y) * all_[2] + z).to(self.device)

    def seen(self):
        """The pieces of which anything can be known at all."""
        r, a = np.flatnonzero(self.light.row >= 0), np.array(self.n_regions)
        k = (np.stack([r // (a[1] * a[2]), r // a[2] % a[1], r % a[2]], -1)[:, None] * REGION + _steps(REGION)).reshape(-1, 3)
        return np.union1d(self.there(), self.piece(*k[(k < self.n_pieces).all(1)].T))

    def sums(self, x, y, z):
        """Of cubes by their places in the grid: how sure and how far, in one number; how often they were looked at. 0 for those outside."""
        ok = self._inside(x, y, z)
        x, y, z = (torch.where(ok, i, 0) for i in (x, y, z))
        both, looked = self.fine.read(self.piece(x // SIDE, y // SIDE, z // SIDE), (x % SIDE * SIDE + y % SIDE) * SIDE + z % SIDE, "both", "looked")
        sure, seen = self.light.read(*self._lit(x // CELL, y // CELL, z // CELL), "sure", "looked")
        return torch.where(ok, both + sure.long() * AIR, 0), torch.where(ok, looked + seen, 0)

    def _lit(self, x, y, z):
        """A cell's region, and its number in that: piece by piece."""
        n, wide = SIDE // CELL, REGION * SIDE // CELL
        (rx, ry, rz), (x, y, z) = (i // wide for i in (x, y, z)), (i % wide for i in (x, y, z))
        return (rx * self.n_regions[1] + ry) * self.n_regions[2] + rz, (((x // n * REGION + y // n) * REGION + z // n) * n + x % n) * n * n + y % n * n + z % n

    def _tints(self, x, y, z):
        n = SIDE // 2
        return self.fine.read(self.piece(x // n, y // n, z // n), (x % n * n + y % n) * n + z % n, "tint", "card")

    def read(self, x, y, z):
        """How far the surface is from cubes, in bands, 1 where nothing is known; how often they were looked at."""
        both, looked = self.sums(x, y, z)
        return self._far(both), looked.float() / COUNT

    @staticmethod
    def _far(both):
        sure = both & (1 << LOW) - 1
        return torch.where(sure > 0, (both >> LOW).float() / (sure.clamp_min(1).float() * BAND), 1.0)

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
        """Which pieces, by number and in turn, a picture has its surface in, or a band about it; which others it looks through; and the share of the first that lies outside the room."""
        near, there = self._along_rays(depth, K, pose, 2, lambda z: z[:, None] + np.linspace(-self.band - self.size, self.band, 4, dtype=np.float32))
        clear, _ = self._along_rays(depth, K, pose, 6, lambda z: np.where((s := np.arange(NEAR / 2, FAR, SIDE * self.size / 1.5, np.float32)) < z[:, None] - self.band, s, np.nan))
        return near, np.setdiff1d(clear, near, True), 1 - there

    def _along_rays(self, depth, K, pose, every, how):
        """The pieces that something is in along the rays of every so many pixels: `how` tells for each of their depths how far along it, m, NaN where not. -> numbers; what
        share of all lies in the room"""
        key = every, *depth.shape, K.tobytes()
        if key not in self.rays:
            v, u = np.mgrid[every // 2:depth.shape[0]:every, every // 2:depth.shape[1]:every]
            self.rays = {**self.rays, key: np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)]).reshape(3, -1).astype(np.float32)}
        z = depth[every // 2::every, every // 2::every].reshape(-1)
        some, S, up = np.flatnonzero(z), np.float32(SIDE * self.size), 64  # a whole number is cut off towards 0: so all is above that
        z = how(z[some].astype(np.float32) / METRE)
        ok = np.flatnonzero(z == z)
        z, some = z.reshape(-1)[ok], some[ok // z.shape[1]]
        ray = _turn(self.rays[key].T, pose[:3, :3].astype(np.float32).T / S)
        at = (np.array(_turn(-pose[:3, 3], pose[:3, :3].T)) - self.corner) / S + up
        q = [(ray[a][some] * z + np.float32(at[a])).astype(np.int32) - up for a in range(3)]
        n = len(z)
        if not n or any(a.min() < 0 or a.max() >= m for a, m in zip(q, self.n_pieces)):
            ok = np.logical_and.reduce([(a >= 0) & (a < m) for a, m in zip(q, self.n_pieces)])
            q = [a[ok] for a in q]
        if not len(q[0]):
            return np.zeros(0, np.int32), float(n == 0)
        low, high = ([int(f(a)) for a in q] for f in (np.min, np.max))
        wide = [b - a + 1 for a, b in zip(low, high)]
        mark = np.zeros(wide, bool)
        mark.reshape(-1)[((q[0] - low[0]) * wide[1] + q[1] - low[1]) * wide[2] + q[2] - low[2]] = True
        return self.piece(*(i + a for i, a in zip(np.nonzero(mark), low))).astype(np.int32), len(q[0]) / n

    @torch.inference_mode()
    def move(self, frames, puts, signs):
        """`frames` (settle.Frame), all of one shape, into the room (sign 1) or out of it (-1) as `puts` have them. Two threads may do so at a time: sums do not mind.

        Each number is worked out by itself and not by a product of matrices: the rounding of those depends on what else is in the bunch."""
        if not frames:
            return
        dev, n, (h, w) = self.device, len(frames), puts[0].depth.shape
        row = w + 2
        for f, p in zip(frames, puts):
            if p.near is None:
                p.near, p.clear, p.outside = self.pieces_of(p.depth, f.K, p.pose)
        new = [p for p, s in zip(puts, signs) if s > 0]
        with self.lock:
            if new:
                lit = self._light(self._region(np.concatenate([p.clear for p in new])))
                for p, k in zip(new, self.fine.take([p.near for p in new], SPARE_GB)):
                    p.near, p.lacks = k, len(k) < len(p.near)
                    if not lit:  # what it could not tell now it must not take back later, when there may be a row
                        there = self.light.row[self._region(p.clear)] >= 0
                        p.clear, p.lacks = p.clear[there], p.lacks or not there.all()
            near, clear = list(self.fine.pairs([p.near for p in puts])), list(self.light.pairs([p.clear for p in puts], self._region))
            keys = _up(np.concatenate([p.near.astype(np.int64) + i * len(self.fine.row) for i, p in enumerate(puts)]), dev), _up(self.fine.row[np.concatenate([p.near for p in puts])], dev)
        D, V, tint = (_up(np.stack(x), dev) for x in ([p.depth for p in puts], [p.worth for p in puts], [tint_of(f) for f in frames]))
        Q = _card([p.pose for p in puts], dev)
        P = _card([f.K @ p.pose[:3] for f, p in zip(frames, puts)], dev)  # with the lens in it a cube costs two divisions
        K = _card([[f.K[0, 0], f.K[1, 1], f.K[0, 2], f.K[1, 2]] for f in frames], dev)
        trust, sign, who = _card([p.trust * COUNT for p in puts], dev), _up(np.array(signs, np.int32), dev)[:, None, None], _up(np.array([f.who for f in frames], np.uint8), dev)
        D = D.float() / METRE
        small = D[:, : h // 2 * 2 : 2, : w // 2 * 2 : 2]
        looked = (trust[:, None, None] / D.clamp_min(0.4) ** 2).round().clamp_min(1).int() * sign
        # a frame of nothing about each picture: what falls beside it needs no question
        D, V, looked = (torch.nn.functional.pad(x, (1, 1, 1, 1), value=v).view(-1) for x, v in ((torch.where(D > 0, D, -9.0), -9.0), (self.says[V.long()] * sign, 0), (looked, 0)))

        def seen(off, f, b):
            """Of the pieces b by the pictures f, `off` in each: the pixel each is behind, and how far that is behind it, m"""
            b = torch.stack([b // (self.n_pieces[1] * self.n_pieces[2]), b // self.n_pieces[2] % self.n_pieces[1], b % self.n_pieces[2]], 1)
            x, y, z = (o[f] + (a + P[f, i, 3])[:, None] for i, (o, a) in enumerate(zip(off, _turn(self.low + (b * SIDE + 0.5) * self.size, P[f]))))
            behind = z <= NEAR / 2
            u, v = x.div_(z).round_().clamp_(-1, w).add_(1), y.div_(z).round_().clamp_(-1, h).add_(1)
            p = v.mul_(row).add_(u).nan_to_num_(0).int().add_((f * ((h + 2) * row)).int()[:, None])
            return p, D[p].sub_(z).masked_fill_(behind, -9)
        off = [a.T for a in _turn(self.off[:, None], P[None])]
        for part, f, b, i in near:
            p, d = seen(off, f, b)
            there, i = (d > -self.band).int(), (i[:, None] * CUBES + self.cube).view(-1)
            part["both"].view(-1).index_add_(0, i, _both(V[p].mul_(there), d.div_(self.band).clamp_(-1, 1)).view(-1))
            part["looked"].view(-1).index_add_(0, i, looked[p].mul_(there).view(-1))
        off = [a.T for a in _turn(self.cell_off[:, None], P[None])]
        for part, f, b, i in clear:
            p, d = seen(off, f, b)
            there, i = (d > self.band).int(), ((i * REGION**3 + self._in_region(b))[:, None] * CELLS + self.cell).view(-1)
            part["sure"].view(-1).index_add_(0, i, V[p].mul_(there).view(-1))
            part["looked"].view(-1).index_add_(0, i, looked[p].mul_(there).view(-1))
        self._tint(small, tint, K, Q, sign, who, keys)
        if len(new) < n:
            with self.lock:
                self.fine.leave([p.near for p, s in zip(puts, signs) if s < 0])

    def _region(self, k):
        """The region that pieces are in, by number."""
        x, y, z = (self.places(k) // REGION).T
        return (x * self.n_regions[1] + y) * self.n_regions[2] + z

    def _in_region(self, b):
        _, ny, nz = self.n_pieces
        return (b // (ny * nz) % REGION * REGION + b // nz % ny % REGION) * REGION + b % nz % REGION

    def _light(self, regions):
        """The cells of these regions are there from now on. They are few: they stay, and nobody counts who tells them. -> whether all of them are; else the card is full"""
        k = np.unique(regions)
        k = k[self.light.row[k] < 0]
        return not len(k) or len(self.light.take([k])[0]) == len(k)

    def roomy(self):
        """Whether it is worth it to try again what the card had no space for."""
        return self.fine.roomy() and self.light.roomy()

    def _found(self, keys, which, x, y, z):
        """Among the pairs of who tells and the piece it tells, `keys` (the pairs in turn, the piece's row): the row of the piece in which each of these places (in pieces) is, and whether it is told."""
        at, row = keys
        if not len(at):
            return torch.zeros_like(x), torch.zeros_like(x, dtype=torch.bool)
        k = which * len(self.fine.row) + self.piece(x, y, z)
        i = torch.searchsorted(at, k).clamp_(max=len(at) - 1)
        return row[i], at[i] == k

    def _tint(self, D, tint, K, Q, sign, who, keys):
        """The colours of pictures at half their size, where their surface is and a little before and behind it. The last, for it says what is to be drawn anew."""
        n, h, w = D.shape
        v, u = torch.meshgrid(torch.arange(h, device=D.device) * 2 + 0.5, torch.arange(w, device=D.device) * 2 + 0.5, indexing="ij")
        ray = (u - K[:, 2, None, None]) / K[:, 0, None, None], (v - K[:, 3, None, None]) / K[:, 1, None, None]
        size, wide = 2 * self.size, SIDE // 2
        z = D + torch.tensor([-0.5, 0.0, 0.5]).mul(size).view(3, 1, 1, 1).to(D.device, non_blocking=True)
        X = torch.stack([ray[0] * z - Q[:, 0, 3, None, None], ray[1] * z - Q[:, 1, 3, None, None], z - Q[:, 2, 3, None, None]], -1)
        q = torch.floor((torch.stack(_turn(X, Q[:, None, None, :3, :3].transpose(-1, -2)), -1) - self.low) / size).long().unbind(-1)
        ok = (D > 0) & (tint.sum(-1) > 0) & self._inside(*q, 2)
        q = [torch.where(ok, a, 0) for a in q]
        row, told = self._found(keys, torch.arange(n, device=D.device)[:, None, None], *(a // wide for a in q))
        ok, i = ok & told, (q[0] % wide * wide + q[1] % wide) * wide + q[2] % wide
        t, who = torch.cat([tint.int(), torch.ones_like(tint[..., :1], dtype=torch.int32)], -1), who[:, None, None].expand(3, n, h, w).reshape(-1)
        for p, part in enumerate(list(self.fine.parts)):
            here = ok & (row // self.fine.step == p)
            r = torch.where(here, row - p * self.fine.step, self.fine.step) * TINTS + i
            part["tint"].view(-1, 4).index_add_(0, r.view(-1), (t * (sign * here)[..., None]).view(-1, 4))
            part["card"].view(-1)[torch.where(here & (sign > 0), r, self.fine.step * TINTS).view(-1)] = who
        self._change(*(a[2] // (BLOCK // 2) for a in q), ok[2])

    def _change(self, x, y, z, ok):
        """These pieces of BLOCK cubes are to be drawn anew."""
        self.changed.view(-1).index_add_(0, ((x * self.blocks[1] + y) * self.blocks[2] + z).view(-1), ok.float().view(-1))

    # ── the laser ──

    def _along(self, points, poses):
        """Which pieces lines (their points before the camera, m, on the processor) have a point in, or a band about it: of each line their numbers in turn; and the regions their light
        comes through."""
        many, P = np.array([len(X) for X in points]), np.asarray(poses, np.float32)
        of, X = np.repeat(np.arange(len(many), dtype=np.int64), many), np.concatenate(points).astype(np.float32)
        fourth = (np.arange(len(X)) - np.r_[0, np.cumsum(many)[:-1]][of]) % 4 == 0
        k = X[:, 2] < FAR
        of, X, fourth = of[k], X[k], fourth[k]
        # number by number: numpy's own products may round the end of an array otherwise than its middle, and then it would matter what else is in the bunch
        R = P[:, :3, :3].transpose(0, 2, 1)
        ray, at, S = np.stack(_turn(X, R[of]), 1), (np.stack(_turn(-P[:, :3, 3], R), 1) - np.float32(self.corner))[of], SIDE * self.size
        z, key = X[:, 2:], []
        for s in np.linspace(-self.band, self.band + self.size, 4, dtype=np.float32):
            q = np.floor((ray[fourth] * (1 - s / z[fourth]) + at[fourth]) / S).astype(np.int64)
            k = (of[fourth] * len(self.fine.row) + self.piece(*q.T))[((q >= 0) & (q < self.n_pieces)).all(1)]
            key.append(k[np.diff(k, prepend=-1) != 0])
        who, k = np.divmod(np.unique(np.concatenate(key)), len(self.fine.row))
        near = np.split(k.astype(np.int32), np.searchsorted(who, np.arange(1, len(many))))
        # the light of a point is shorter than a region is wide: it lies in those of its two ends and what is between them; and most points lie as the one before
        wide, tip = np.float32(1 / (REGION * S)), ray * np.maximum(1 - np.float32((self.before + 1) * self.band) / z, 0)
        a, b = ((np.floor(((f(ray, tip) + at) + e) * wide)).astype(np.int32) for f, e in ((np.minimum, np.float32(-1e-3)), (np.maximum, np.float32(1e-3))))
        k = np.r_[True, ((a[1:] != a[:-1]) | (b[1:] != b[:-1])).any(1)][:len(a)]
        q, lit = (a[k], b[k]), np.zeros(self.n_regions, bool)
        for i in _steps(2):
            x = np.stack([q[c][:, axis] for axis, c in enumerate(i)], 1)
            lit[tuple(x[((x >= 0) & (x < self.n_regions)).all(1)].T)] = True
        return near, np.flatnonzero(lit)

    @torch.inference_mode()
    def lines(self, Y, of, poses, signs, loud, points=None, near=None, focal=410.0, apart=2):
        """Lines of the laser into the room (1) or out of it (-1): their points Y (m, 3) before the camera, m, on the card, of the line `of` (m,); each line's pose,
        world to camera, and how `loud` it is beside a pixel. They are told along their rays, a band behind the point and `before` it. They say where the surface
        is, not that there is one: so what is further off than a picture is asked for tells nothing.
        `points`: of each the same points, on the processor. `near`: a list with the pieces that each of those that go out was told to when it went in; those of the others are put into it.
        `focal`, `apart`: px, of the picture they were found in and from one point to the next: so many fall into one cube.
        -> of each line whether it lacks something: the card was full"""
        dev, signs, near = self.device, np.array(signs, np.int32), [None] * len(signs) if near is None else near
        points = points or np.split(Y.cpu().numpy(), np.flatnonzero(np.diff(of.cpu().numpy())) + 1)
        if len(todo := [i for i, k in enumerate(near) if k is None]):
            some, regions = self._along([points[i] for i in todo], np.asarray(poses)[todo])
            for i, k in zip(todo, some):
                near[i] = k
        with self.lock:
            if len(todo) and not self._light(regions):  # it says where the surface is all the same. That its light was not told is kept with it: nor is it to be taken back
                for i in todo:
                    if (self.light.row[self._along([points[i]], np.asarray(poses)[[i]])[1]] < 0).any():
                        near[i] = np.r_[near[i], DARK]
            dark = np.array([len(k) > 0 and k[-1] < 0 for k in near], bool)
            told, new, lacks = [k[:-1] if x else k for k, x in zip(near, dark)], np.flatnonzero(signs > 0), dark & (signs > 0)
            if len(new):
                for i, k in zip(new, self.fine.take([told[i] for i in new], SPARE_GB)):
                    lacks[i] |= len(k) < len(told[i])
                    told[i], near[i] = k, np.r_[k, DARK] if dark[i] else k
            every, which = np.concatenate(told), np.repeat(np.arange(len(told), dtype=np.int64), [len(k) for k in told])
            keys = _up(which * len(self.fine.row) + every.astype(np.int64), dev), _up(self.fine.row[every], dev)
        P, z, sign = _card(poses, dev)[of], Y[:, 2], _up(signs, dev)[of]
        count = (COUNT * _card(loud, dev)[of] * (ONE / laser(z)) ** 2 * (z * apart / (focal * self.size)).clamp(max=1) / 2).round().clamp_min(1).int() * sign
        bright = _up(~dark, dev)[of][:, None]

        # each point's ray and eye in the room, from its corner; how deep its places are before the camera
        ray, eye = (torch.stack(_turn(a, P[:, :3, :3].transpose(-1, -2)), -1)[:, None] for a in (Y / z[:, None], -P[:, :3, 3]))
        eye, (ax, ay, az) = eye - self.low, P[:, 2, :3, None].unbind(1)
        low = (P[:, 2, 0] * self.low[0] + P[:, 2, 1] * self.low[1] + P[:, 2, 2] * self.low[2] + P[:, 2, 3] - z)[:, None]

        def along(s, m):
            """The points moved by s towards the camera: in which box of m cubes a side each is then, how far the middle of that is before the point, in bands, and whether it is to be
            told: in the room, and not further from that middle than half a cube, for a box hears what a cube in its middle would."""
            z_, size = z[:, None] - s, m * self.size
            q = (ray * z_[..., None]).add_(eye).div_(size)
            i = q.floor()
            ok = (z_ > 0.15) & (z[:, None] < FAR)
            if m > 1:
                ok &= ((q - i).sub_(0.5).abs_() <= 0.5 / m).all(-1)
            x, y, k = i.unbind(-1)
            d = ((x + 0.5) * ax).add_((y + 0.5) * ay).add_((k + 0.5) * az).mul_(size).add_(low).div_(-self.band)
            x, y, k = i.long().unbind(-1)
            ok &= self._inside(x, y, k, m)
            return *(torch.where(ok, a, 0) for a in (x, y, k)), d, ok
        clear = self.band + 3**0.5 / 2 * CELL * self.size  # a cell whose middle is so far before the point is all a band before it
        until, half = int(np.ceil(2 * clear / self.size)), self.size / 2  # half a cube at a time
        for s in torch.arange(-5, until + 1, device=dev).mul(half).split(8):
            x, y, k, d, ok = along(s, 1)
            row, found = self._found(keys, of[:, None], x // SIDE, y // SIDE, k // SIDE)
            cube, found = (x % SIDE * SIDE + y % SIDE) * SIDE + k % SIDE, ok & found & (d > -1)
            for p, part in enumerate(list(self.fine.parts)):
                here = found & (row // self.fine.step == p)
                part["both"].view(-1).index_add_(0, (torch.where(here, row - p * self.fine.step, self.fine.step) * CUBES + cube).view(-1), _both(count[:, None] * here, d.clamp(-1, 1)).view(-1))
        for s in torch.arange(until - 3, int(round(5 * self.before)) + 1, 2, device=dev).mul(half).split(8):  # a whole one here, that counts twice
            x, y, k, d, ok = along(s, CELL)
            region, cell = self._lit(x, y, k)
            row, ok = self.light.on_card[region].long(), ok & (d > clear / self.band) & bright
            for p, part in enumerate(list(self.light.parts)):
                here = ok & (row // self.light.step == p)
                part["sure"].view(-1).index_add_(0, (torch.where(here, row - p * self.light.step, self.light.step) * REGION**3 * CELLS + cell).view(-1), (2 * count[:, None] * here).view(-1))
        if (signs < 0).any():
            with self.lock:
                self.fine.leave([k for k, x in zip(told, signs) if x < 0])
        q = torch.floor((torch.stack(_turn(Y - P[:, :3, 3], P[:, :3, :3].transpose(-1, -2)), -1) - self.low) / self.size).long().unbind(-1)
        ok = self._inside(*q)
        self._change(*(torch.where(ok, a, 0) // BLOCK for a in q), ok)
        return lacks

    # ── all of it ──

    def kept(self):
        """All of it, in the computer's memory: with it `back` makes the room what it was, and needs nothing of the card."""
        with self.lock:
            return self.fine.kept(), self.light.kept(), self.changed.to("cpu", copy=True)

    def back(self, kept):
        with self.lock:
            self.fine.back(kept[0]), self.light.back(kept[1]), self.changed.copy_(kept[2])

    def clear(self):
        with self.lock:
            self.fine.clear(), self.light.clear(), self.changed.zero_()

    def bytes(self):
        """Of the card, that it has now."""
        return sum(a.nbytes for pool in (self.fine, self.light) for a in (pool.on_card, *(a for part in pool.parts for a in part.values()))) + self.changed.nbytes

    def bounds(self):
        """The corners of what is in it, m, or None."""
        if not len(k := self.places(self.there())):
            return None
        return self.corner + k.min(0) * SIDE * self.size, self.corner + (k.max(0) + 1) * SIDE * self.size

    @torch.inference_mode()
    def ease(self, at_once=10000):
        """The laser's points, louder than the pictures about them, stand out of the finished room as ridges of 1 to 3 mm. So each cube near the surface is told, once, what those about
        it say of the plane through it, each by how sure it is, and only those that agree with it: another sheet, an edge or a thin thing has no say. -> how many cubes"""
        about = torch.from_numpy(_steps(2 * ABOUT + 1) - ABOUT).to(self.device)
        o, middle = about.float(), len(about) // 2
        near = torch.exp(-(o**2).sum(1) / (2 * (0.6 * ABOUT + 0.2) ** 2))
        inner, slope, agree = torch.from_numpy(_steps(SIDE)).to(self.device), self.size / self.band, AGREE / self.band
        cubes = [torch.zeros((0, 3), dtype=torch.long, device=self.device)]
        for k in torch.from_numpy(self.places(self.there()) * SIDE).to(self.device).split(2000):
            q = (k[:, None] + inner).view(-1, 3)
            both = self.sums(*q.unbind(-1))[0]
            cubes.append(q[((both & (1 << LOW) - 1) > 0) & (self._far(both).abs() < 0.95)])
        cubes, said = torch.cat(cubes), []
        for q in cubes.split(at_once):
            both = self.sums(*(q[:, None] + about).unbind(-1))[0]
            sure, far = (both & (1 << LOW) - 1).float(), self._far(both)
            ok = (sure > 0) & (far.abs() < 0.98)
            # which way the surface looks: the plane of all of them, where the loud ones count less
            w = sure.sqrt() * near * ok
            n = w.sum(1, keepdim=True).clamp_min(1e-6)
            d = o - ((w[..., None] * o).sum(1) / n)[:, None]
            A = torch.einsum("nk,nki,nkj->nij", w, d, d) / n[..., None] + 0.05 * torch.eye(3, device=self.device)
            s = torch.linalg.solve(A, torch.einsum("nk,nki,nk->ni", w, d, far - (w * far).sum(1, keepdim=True) / n) / n)
            # how far the surface is from the middle one, by each. They count along the light that told them: of a wall seen at a slant the distance grows faster than to the wall itself
            steep = s.norm(dim=1, keepdim=True).clamp_min(1e-6)
            here = far - s / steep @ o.T * steep.clamp(slope, 3 * slope)
            w = sure * near * (ok & ((here - far[:, middle, None]).abs() < agree))
            new = ((w * here).sum(1) / w.sum(1).clamp_min(1e-6)).clamp(-1, 1)
            of = both[:, middle] & (1 << LOW) - 1
            said.append((of.double() * new.double() * BAND).round().long() * (1 << LOW) + of)
        if said:  # all at once: none hears what another was told
            self.write(cubes, both=torch.cat(said))
        return len(cubes)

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
        self.write(torch.from_numpy(np.concatenate([I[speck], J[speck]])).to(self.device), looked=0)  # of each two at least one is in a piece that has cubes
        return int(speck.sum())

    @torch.inference_mode()
    def write(self, q, both=None, looked=None):
        """Cubes q (n, 3), each once, are to say this from now on, as `sums` reads it, whatever light came through them. For the finished room: after that nothing can be taken out any more.
        -> which of them could be told: those in pieces that have cubes"""
        ok = self._inside(*q.unbind(-1))
        x, y, z = torch.where(ok[:, None], q, 0).unbind(-1)
        row, cube = torch.where(ok, self.fine.on_card[self.piece(x // SIDE, y // SIDE, z // SIDE)], -1).long(), (x % SIDE * SIDE + y % SIDE) * SIDE + z % SIDE
        sure, seen = self.light.read(*self._lit(x // CELL, y // CELL, z // CELL), "sure", "looked")
        told = []
        for p, part in enumerate(self.fine.parts):
            here = row // self.fine.step == p
            for name, new, light in (("both", both, sure.long() * AIR), ("looked", looked, seen)):
                if new is not None:
                    told.append((part[name], (row[here] - p * self.fine.step, cube[here]), (new - light)[here]))
        for a, i, new in told:  # all of it is worked out before: should the card be full, nothing was told yet
            a[i] = new
        return row >= 0

    def unlike(self, other):
        """In how many cubes two rooms are not the same, and in how many cells of their light."""
        return self.fine.unlike(other.fine, ("both", "looked", "tint")) + self.light.unlike(other.light, ("sure", "looked"))


def _steps(n):
    """The places in a cube of n x n x n, the last axis first: (n^3, 3)."""
    return np.stack(np.meshgrid(*[np.arange(n, dtype=np.int64)] * 3, indexing="ij"), -1).reshape(-1, 3)


def _both(count, d):
    return (count * (d * BAND).round().int()).long() * (1 << LOW) + count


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
