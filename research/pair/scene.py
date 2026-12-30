"""A scene that is known exactly, as a picture, as a distance and as a surface: boxes, cylinders and a printed board that does
not lie flat, lit by a flash, by the room and by a sheet of laser light.

World: the frame of a scan's .ply (docs/SCAN_SESSION.md): the board's corner, x along the sheet, y up it, z out of it, mm.
A pose (R, t) here is of that frame: x_cam = R x + t. `to_engine` makes it one of the engine's board frame.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # only what is drawn needs it; the board, the mount and the hand's way do not
    torch = None

sys.path.append(str(Path(__file__).resolve().parent.parent))
from shared.charuco import Board  # noqa: E402
from shared.lens import rays  # noqa: E402
from shared.space import exp  # noqa: E402

BOARD = Board(8, 10, 45.0, 33.3, 5)
MARGIN = 12.0  # mm of white paper about the print
PIECE = 400_000  # rays at a time
BOARD_PART, OBJECT, AROUND = 0, 1, 2
FLIP = np.diag([1.0, -1.0, -1.0])


def to_engine(R, t):
    """A pose of this world as one of the engine's board frame, y down the sheet and z into the table."""
    return R @ FLIP, R @ np.array([0, BOARD.size[1], 0]) + t


def _bend(x, y):
    m = torch if torch and torch.is_tensor(x) else np
    return 1.15 * m.sin(x / 95 + 0.4) * m.cos(y / 120) + 0.35 * m.sin(y / 60 + x / 210)


def _level():
    """The plane nearest to the bent sheet at the board's corners: the sheet is told from it, as the solve of all poses lays it."""
    X = BOARD.drawn()
    A = np.c_[X[:, :2], np.ones(len(X))]
    return np.linalg.lstsq(A, _bend(X[:, 0], X[:, 1]), rcond=None)[0]


LEVEL = _level()


def paper(x, y):
    """The sheet's height, mm: at the board's corners it is level and zero on the whole."""
    return _bend(x, y) - LEVEL[0] * x - LEVEL[1] * y - LEVEL[2]


def corners():
    """Where the board's corners really are, in the engine's board frame (n, 3)."""
    X = BOARD.drawn()
    X[:, 2] = -paper(X[:, 0], BOARD.size[1] - X[:, 1])
    return X


@dataclass
class Solid:
    """A box, or a cylinder about its own z (`half`: radius, radius, half its length)."""

    centre: tuple
    half: tuple
    turn: tuple = (0, 0, 0)  # rotation vector, deg
    colour: tuple = (0.5, 0.5, 0.5)
    grain: float = 0.25  # how much its colour varies
    round: bool = False
    part: int = AROUND
    shades: bool = True
    texel: float = 0.4  # mm
    R: np.ndarray = field(init=False)

    def __post_init__(self):
        self.R = exp(np.radians(self.turn))


def _on(base, turn, solids):
    """The solids of one body, put at `base` and turned by `turn` deg about the upright."""
    A = exp(np.radians([0, 0, turn]))
    for s in solids:
        s.centre, s.R, s.part = tuple(A @ np.array(s.centre) + base), A @ s.R, OBJECT
    return solids


def box(x0, x1, y0, y1, z0, z1, **k):
    return Solid(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2), **k)


def body():
    """What is scanned: two steps, a slot 12 mm wide and 43 deep, a lid that hangs over, a standing and a lying cylinder."""
    pale, clay, slate, sand = (0.52, 0.47, 0.42), (0.55, 0.3, 0.22), (0.28, 0.33, 0.42), (0.6, 0.54, 0.38)
    return _on((178.0, 228.0, 0.0), 22, [
        box(-62, 62, -42, 42, -3, 12, colour=pale), box(-62, -12, -42, 42, 11, 30, colour=pale), box(-62, -36, -42, 42, 29, 52, colour=clay),
        box(4, 19, -42, 6, 11, 55, colour=slate), box(31, 46, -42, 6, 11, 55, colour=slate),
        box(12, 34, 20, 38, 11, 41, colour=sand), box(-8, 60, 14, 44, 40, 48, colour=sand),
        Solid((86, -4, 26), (15, 15, 29), colour=clay, round=True), Solid((-23, 0, 39), (9, 9, 34), turn=(90, 0, 0), colour=slate, round=True)])


def table(top, w=1500, h=1500, **k):
    cx, cy = BOARD.size[0] / 2, BOARD.size[1] / 2
    return box(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2, top - 40, top, colour=(0.42, 0.35, 0.27), grain=0.3, shades=False, **k)


def desk(top):
    """The table and what lies about the board: things that a tracker holds to when the board is out of sight."""
    return [
        table(top), box(420, 590, 60, 330, top, top + 26, turn=(0, 0, -8), colour=(0.6, 0.6, 0.57), grain=0.4), box(-210, -70, 250, 420, top, top + 48, turn=(0, 0, 17), colour=(0.3, 0.38, 0.5), grain=0.5),
        box(40, 250, 500, 620, top, top + 70, turn=(0, 0, 6), colour=(0.55, 0.45, 0.3), grain=0.45), box(90, 300, -170, -70, top, top + 34, turn=(0, 0, -4), colour=(0.5, 0.25, 0.22), grain=0.45),
        Solid((-120, 60, top + 45), (38, 38, 45), colour=(0.62, 0.6, 0.55), grain=0.35, round=True), Solid((450, 460, top + 60), (33, 33, 60), colour=(0.35, 0.5, 0.42), grain=0.4, round=True),
        box(-330, -180, -120, 40, top, top + 90, turn=(0, 0, 30), colour=(0.4, 0.4, 0.44), grain=0.45), box(610, 760, 380, 560, top, top + 110, turn=(0, 0, -20), colour=(0.5, 0.42, 0.36), grain=0.5)]


def room(top):
    """A room of 4.2 by 3.6 m about the table, mm; the table is 740 high."""
    f, w = top - 740, dict(grain=0.35, texel=1.6, shades=False)
    x0, x1, y0, y1, z1 = -1500, 2700, -1300, 2300, f + 2500
    return [
        table(top, 900, 900), box(x0, x1, y0, y1, f - 100, f, colour=(0.35, 0.27, 0.2), **w), box(x0, x1, y0, y1, z1, z1 + 100, colour=(0.7, 0.7, 0.68), **w),
        box(x0 - 100, x0, y0, y1, f, z1, colour=(0.55, 0.52, 0.45), **w), box(x1, x1 + 100, y0, y1, f, z1, colour=(0.45, 0.5, 0.55), **w),
        box(x0, x1, y0 - 100, y0, f, z1, colour=(0.58, 0.5, 0.46), **w), box(x0, x1, y1, y1 + 100, f, z1, colour=(0.5, 0.55, 0.48), **w),
        # a cupboard, shelves with things on them, a chest, a round bin, pictures on the walls
        box(x0, x0 + 450, 700, 1700, f, f + 1900, colour=(0.45, 0.33, 0.22), grain=0.4, texel=0.8), box(1500, 2600, y1 - 320, y1, f + 700, f + 730, colour=(0.6, 0.55, 0.5), grain=0.3, texel=0.8),
        box(1500, 2600, y1 - 320, y1, f + 1200, f + 1230, colour=(0.6, 0.55, 0.5), grain=0.3, texel=0.8), box(1600, 1820, y1 - 280, y1 - 40, f + 730, f + 1010, colour=(0.5, 0.25, 0.2), grain=0.5, texel=0.8),
        box(1900, 2010, y1 - 260, y1 - 30, f + 730, f + 1080, colour=(0.25, 0.35, 0.5), grain=0.5, texel=0.8), Solid((2250, y1 - 170, f + 850), (90, 90, 120), colour=(0.6, 0.55, 0.3), grain=0.5, texel=0.8, round=True),
        box(1700, 2100, y1 - 250, y1 - 60, f + 1230, f + 1450, colour=(0.35, 0.45, 0.35), grain=0.5, texel=0.8), box(x1 - 550, x1, -900, 200, f, f + 850, colour=(0.52, 0.42, 0.3), grain=0.4, texel=0.8),
        Solid((x1 - 280, -400, f + 1010), (110, 110, 160), colour=(0.4, 0.42, 0.5), grain=0.5, texel=0.8, round=True), Solid((1200, y0 + 260, f + 300), (190, 190, 300), colour=(0.5, 0.5, 0.5), grain=0.5, texel=0.8, round=True),
        box(-600, 300, y0, y0 + 25, f + 1100, f + 1750, colour=(0.4, 0.35, 0.5), grain=0.6, texel=0.8), box(x1 - 25, x1, 700, 1500, f + 1100, f + 1700, colour=(0.6, 0.4, 0.3), grain=0.6, texel=0.8),
        box(-1200, -700, y0 + 60, y0 + 560, f, f + 480, turn=(0, 0, 12), colour=(0.35, 0.3, 0.28), grain=0.45, texel=0.8)]


def solids(kind):
    """`board` (nothing on it), `desk`, `room`: the last two with the body on the board."""
    w, h = BOARD.size
    x, y = np.meshgrid(np.linspace(-MARGIN, w + MARGIN, 60), np.linspace(-MARGIN, h + MARGIN, 60))
    top = float(paper(x, y).min()) - 0.2
    return {"board": lambda: desk(top), "desk": lambda: desk(top) + body(), "room": lambda: room(top) + body()}[kind]()


class _Sizes:
    """A picture (h, w) in ever smaller sizes, each half of the last, asked at any places at the size a pixel has there."""

    def __init__(self, picture, sizes):
        g, all_, at, shape = picture, [], [], []
        for _ in range(sizes):
            at.append(sum(map(len, all_))), shape.append(g.shape), all_.append(g.ravel())
            g = F.avg_pool2d(g[None, None], 2)[0, 0]
        self.flat, self.start, self.shape = torch.cat(all_), torch.tensor(at, device=g.device), torch.tensor(shape, device=g.device)

    def at(self, xy, size, again):
        """`xy` (n, 2): pixels of the largest; `size`: how many of them one is to take in; `again`: beyond its edge it begins anew."""
        level = torch.log2(size.clamp(min=1)).clamp(max=len(self.start) - 1.001)
        low, out = level.long(), 0
        for l, share in ((low, 1 - (level - low)), (low + 1, level - low)):
            p = (xy + 0.5) / (1 << l)[:, None] - 0.5
            i, hw, start = p.floor().long(), self.shape[l], self.start[l]
            a = p - i
            for dx in (0, 1):
                for dy in (0, 1):
                    x, y = i[:, 0] + dx, i[:, 1] + dy
                    x, y = (x % hw[:, 1], y % hw[:, 0]) if again else (torch.minimum(x.clamp(min=0), hw[:, 1] - 1), torch.minimum(y.clamp(min=0), hw[:, 0] - 1))
                    w = (a[:, 0] if dx else 1 - a[:, 0]) * (a[:, 1] if dy else 1 - a[:, 1])
                    out = out + share * w * self.flat[start + y * hw[:, 1] + x]
        return out


class Scene:
    """`tile`: the side of the grain's picture, a power of two. All solids go through the card in one step: many small steps are
    slow, slower still where others use the card."""

    def __init__(self, kind, seed=0, device="cpu", tile=4096):
        self.kind, self.dv = kind, torch.device(device)
        self.solids = sorted(solids(kind), key=lambda s: s.round)
        self.boxes = sum(not s.round for s in self.solids)
        rng = np.random.default_rng(seed)
        put = self.put = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dv)
        # the paper goes last, as a solid without a size
        self.R, self.c, self.h = put([s.R for s in self.solids] + [np.eye(3)]), put([s.centre for s in self.solids] + [[0, 0, 0]]), put([s.half for s in self.solids] + [[1, 1, 1]])
        self.colour, self.grain, self.texel = put([s.colour for s in self.solids] + [[1, 1, 0.97]]), put([s.grain for s in self.solids] + [0]), put([s.texel for s in self.solids] + [1])
        self.is_round = torch.tensor([s.round for s in self.solids] + [False], device=self.dv)
        self.every = np.arange(len(self.solids))
        # each in a ball, to know which are in the picture
        self.balls = np.array([[*s.centre, np.linalg.norm(s.half)] for s in self.solids])
        self.offset = put(rng.uniform(0, tile, (len(self.solids) + 1, 3, 2)))
        # grain of every size, 1/f, and patches with hard edges
        f = torch.fft.rfftfreq(tile, device=self.dv)[None] ** 2 + torch.fft.fftfreq(tile, device=self.dv)[:, None] ** 2
        def cloud(power, low):
            g = torch.fft.irfft2(torch.fft.rfft2(put(rng.standard_normal((tile, tile), np.float32))) / (f + low**2) ** (power / 2), s=(tile, tile))
            return (g - g.mean()) / g.std()
        self.tiles = _Sizes(0.6 * cloud(1.0, 1 / 700) + 0.5 * torch.tanh(9 * cloud(1.8, 1 / 60)) + 0.35 * torch.tanh(9 * (cloud(1.8, 1 / 18) - 1.2)), 6)
        self.ppm, (w, h) = 6, BOARD.size
        sheet = np.pad(BOARD.cv().generateImage((int(w) * self.ppm, int(h) * self.ppm)).astype(np.float32) / 255, int(MARGIN * self.ppm), constant_values=1.0)
        self.sheet = _Sizes(put(0.035 + 0.745 * sheet), 4)
        self.level = [float(x) for x in LEVEL]

    # ── rays ──

    def near(self, R, t, spare=1.35):
        """The numbers of the solids that are in the picture of a camera at that pose, or beside it: the others cost only time."""
        c, r = self.balls[:, :3] @ R.T + t, self.balls[:, 3]
        # half the picture's diagonal is 0.84 of the depth
        aside = np.hypot(c[:, 0], c[:, 1]) - r * np.hypot(1, spare)
        return self.every[(c[:, 2] > -r) & (aside < spare * np.maximum(c[:, 2], 0))]

    def _slabs(self, o, d, which):
        """Where the rays o + s d (n, 3) go into each solid of `which` and out of it, (n, solids); o may be one for all."""
        near, far = [], []
        for k, part in ((False, which[which < self.boxes]), (True, which[which >= self.boxes])):
            if not len(part):
                continue
            R, c, h = self.R[part], self.c[part], self.h[part]
            a, b, side = None, None, []
            for ax in range(3):
                v, u = d @ R[:, :, ax].T + 1e-10, o @ R[:, :, ax].T - (c * R[:, :, ax]).sum(1)
                if k and ax < 2:
                    side.append((u, v))
                    continue
                m, e = -u / v, (h[:, ax] / v).abs()
                a, b = (m - e, m + e) if a is None else (torch.maximum(a, m - e), torch.minimum(b, m + e))
            if k:
                (u0, v0), (u1, v1) = side
                q = v0 * v0 + v1 * v1 + 1e-12
                p = (u0 * v0 + u1 * v1) / q
                s = p * p - (u0 * u0 + u1 * u1 - h[:, 0] ** 2) / q
                r = s.clamp(min=0).sqrt()
                a, b = torch.maximum(a, torch.where(s > 0, -p - r, 1e9)), torch.minimum(b, -p + r)
            near.append(a), far.append(b)
        return torch.cat(near, 1), torch.cat(far, 1)

    def cast(self, o, d, which=None):
        """(how far along each ray the first surface is; whose it is: a solid's number, that of the paper last, or -1: nothing)."""
        which = self.every if which is None else which
        near, far = self._slabs(o, d, which)
        best, who = torch.where((near > 1) & (near < far), near, 1e9).min(1)
        who = torch.tensor(which, device=self.dv)[who]
        dz = d[:, 2] + 1e-10
        s = -o[:, 2] / dz
        for _ in range(5):
            s = (paper(o[:, 0] + s * d[:, 0], o[:, 1] + s * d[:, 1]) - o[:, 2]) / dz
        x, y, (w, h) = o[:, 0] + s * d[:, 0], o[:, 1] + s * d[:, 1], BOARD.size
        hit = (s > 1) & (s < best) & (x > -MARGIN) & (y > -MARGIN) & (x < w + MARGIN) & (y < h + MARGIN)
        best = torch.where(hit, s, best)
        return best, torch.where(hit, len(self.solids), torch.where(best < 1e8, who, -1))

    def shaded(self, P, light, which=None):
        """Whether something stands between the points P and the light, a place or one for each."""
        which = self.every if which is None else which
        near, far = self._slabs(P, light - P, np.array([i for i in which if self.solids[i].shades], int))
        return ((near < far) & (far > 0) & (near < 1)).any(1)

    # ── what is there ──

    def look(self, P, who):
        """The surface's normal at places on it, and what the grain goes by there: mm along the face, and which face."""
        R = self.R[who]
        q = torch.einsum("nij,ni->nj", R, P - self.c[who])
        a = q.abs() / self.h[who]
        side = q[:, :2].norm(dim=1) / self.h[who, 0]
        turned = self.is_round[who] & (side > a[:, 2])
        a = torch.where(self.is_round[who, None], torch.stack([0 * side, 0 * side, a[:, 2]], 1), a)
        ax = a.argmax(1)
        m = q.sign() * F.one_hot(ax, 3)
        m = torch.where(turned[:, None], torch.stack([q[:, 0], q[:, 1], 0 * side], 1), m)
        uv = torch.stack([torch.where(ax == 0, q[:, 1], q[:, 0]), torch.where(ax == 2, q[:, 1], q[:, 2])], 1)
        # round a cylinder it is wound
        uv = torch.where(turned[:, None], torch.stack([torch.atan2(q[:, 1], q[:, 0]) * self.h[who, 0], q[:, 2]], 1), uv)
        x, y = P[:, 0], P[:, 1]
        slope = torch.stack([-1.15 / 95 * torch.cos(x / 95 + 0.4) * torch.cos(y / 120) - 0.35 / 210 * torch.cos(y / 60 + x / 210) + self.level[0],
                             1.15 / 120 * torch.sin(x / 95 + 0.4) * torch.sin(y / 120) - 0.35 / 60 * torch.cos(y / 60 + x / 210) + self.level[1], torch.ones_like(x)], 1)
        N = torch.where((who == len(self.solids))[:, None], slope, torch.einsum("nij,nj->ni", R, m))
        return F.normalize(N, dim=1), uv, torch.where(turned, 0, ax)

    def paint(self, P, who, uv, face, size):
        """What share of red, green and blue the places send back; `size`: a pixel's width there, mm."""
        t = self.texel[who]
        g = self.tiles.at(uv / t[:, None] + self.offset[who, face], size / t, True)
        (_, h), m = BOARD.size, MARGIN
        print_ = self.sheet.at(torch.stack([P[:, 0] + m, h + m - P[:, 1]], 1) * self.ppm - 0.5, size * self.ppm, False)
        own = (self.colour[who] * torch.exp(self.grain[who] * g)[:, None]).clamp(0.02, 0.85)
        return torch.where((who == len(self.solids))[:, None], print_[:, None] * self.colour[-1], own)

    # ── what is true ──

    def distance(self, P):
        """How far the points (n, 3) are from the surface of all of it, mm; below zero: inside."""
        P = self.put(P)
        best = torch.full((len(P),), float("inf"), device=self.dv)
        for i in range(len(self.solids)):
            best = torch.minimum(best, self._outside(i, P))
        return torch.minimum(best, self._over_paper(P)).cpu().numpy()

    def _outside(self, i, P):
        q = (P - self.c[i]) @ self.R[i]
        if self.solids[i].round:
            q = torch.stack([q[:, :2].norm(dim=1) - self.h[i][0], q[:, 2].abs() - self.h[i][2]], 1)
        else:
            q = q.abs() - self.h[i]
        return q.clamp(min=0).norm(dim=1) + q.amax(1).clamp(max=0)

    def _over_paper(self, P):
        (w, h), m = BOARD.size, MARGIN
        x, y = P[:, 0].clamp(-m, w + m), P[:, 1].clamp(-m, h + m)
        z = P[:, 2] - paper(x, y)
        aside = (P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2
        # beside the sheet its edge is no thing to be under
        return torch.where(aside > 0, (aside + z**2).sqrt(), z)

    def surface(self, steps=(1.5, 0.7, 5.0), near=None):
        """Samples of all the surface that is not inside something: places, normals, the part each is of, mm2 it stands for.
        `steps`: mm between them, by part; `near`: only so far from the board's middle."""
        P, N, part, mm2 = [], [], [], []
        def put(p, n, k, a):
            P.append(p), N.append(np.broadcast_to(n, p.shape)), part.append(np.full(len(p), k)), mm2.append(np.full(len(p), a))
        def grid(a, b, step):
            n = max(1, int(np.ceil(2 * a / step))), max(1, int(np.ceil(2 * b / step)))
            g = np.stack(np.meshgrid(*((np.arange(k) + 0.5) / k * 2 * s - s for k, s in zip(n, (a, b))), indexing="ij"), -1).reshape(-1, 2)
            return g, 4 * a * b / len(g)
        for s in self.solids:
            h, step = s.half, steps[s.part]
            for ax in ((2,) if s.round else (0, 1, 2)):
                u, v = [k for k in range(3) if k != ax]
                g, a = grid(h[u], h[v], step)
                if s.round:
                    g = g[np.hypot(*g.T) < h[0]]
                for side in (-1, 1):
                    p, n = np.zeros((len(g), 3)), np.zeros(3)
                    p[:, [u, v]], p[:, ax], n[ax] = g, side * h[ax], side
                    put(p @ s.R.T + s.centre, n @ s.R.T, s.part, a)
            if s.round:
                g, a = grid(np.pi * h[0], h[2], step)
                n = np.stack([np.cos(g[:, 0] / h[0]), np.sin(g[:, 0] / h[0]), 0 * g[:, 0]], 1)
                put((n * h[0] + g[:, 1:] * [[0, 0, 1]]) @ s.R.T + s.centre, n @ s.R.T, s.part, a)
        w, h = BOARD.size
        g, a = grid(w / 2 + MARGIN, h / 2 + MARGIN, steps[BOARD_PART])
        g += [w / 2, h / 2]
        p = np.c_[g, paper(*g.T)]
        put(p, self.look(self.put(p), torch.full((len(p),), len(self.solids), device=self.dv))[0].cpu().numpy(), BOARD_PART, a)
        P, N, part, mm2 = (np.concatenate(x) for x in (P, N, part, mm2))
        # a little off its own surface it is outside of everything, or it is covered
        ok = self.distance(P + 0.05 * N) > 0.04
        if near is not None:
            ok &= np.linalg.norm(P[:, :2] - [w / 2, h / 2], axis=1) < near
        return P[ok], N[ok], part[ok].astype(np.uint8), mm2[ok]


@dataclass
class Light:
    """All in the camera's frame, mm. `sheet`: (n, d) of the laser's plane, or None: it is off. `reach`: how far the flash
    carries before it falls off as 1 over the square: in a room the walls send it on."""

    lamps: np.ndarray
    laser: np.ndarray
    sheet: tuple | None
    reach: float = 150.0
    room: float = 0.1  # the room's light against the flash's, over the whole exposure


class Eye:
    """A camera: its lens (shared/lens.py) and what it makes of what it sees."""

    def __init__(self, scene, lens, w, h, seed=0):
        self.s, self.lens, self.w, self.h = scene, np.asarray(lens, float), w, h
        def look(step):
            u, v = np.meshgrid(np.arange(0, w, step) + (step - 1) / 2, np.arange(0, h, step) + (step - 1) / 2)
            return scene.put(rays(np.stack([u, v], -1), self.lens, 40))
        self.full, self.rough = look(1), look(4)
        self.noise = torch.Generator(scene.dv).manual_seed(seed)
        x = torch.arange(-3.0, 4, device=scene.dv)
        g = torch.exp(-(x**2) / (2 * 0.75**2))
        self.psf = (g / g.sum())
        self.fall = (1 + (self.full[..., :2] ** 2).sum(-1)) ** -1.5

    def _seen(self, o, d, focal, which):
        """Of rays (n, 3): where they end, the normals there turned to them, the colours, how far along, and which meet anything."""
        s, who = self.s.cast(o, d, which)
        hit, who = who >= 0, who.clamp(min=0)
        P = o + s[:, None] * d
        N, uv, face = self.s.look(P, who)
        lean = -(N * d).sum(1) / d.norm(dim=1)
        return P, N * lean.sign()[:, None], self.s.paint(P, who, uv, face, s / focal / lean.abs().clamp(min=0.15).sqrt()), s, hit

    def flash(self, R, t, light, E=0.62):
        """The picture of one moment, light as it comes, (h, w, 3)."""
        d = self.full.reshape(-1, 3)
        # in pieces: the card may be shared, and all at once takes more of it than there is
        return torch.cat([self._lit(R, t, light, E, x, f) for x, f in zip(d.split(PIECE), self.fall.ravel().split(PIECE))]).reshape(self.h, self.w, 3)

    def _lit(self, R, t, light, E, d, fall):
        put, s = self.s.put, self.s
        Rt, C = put(R), put(-R.T @ t)
        which = s.near(R, t)
        P, N, c, z, hit = self._seen(C[None], d @ Rt, self.lens[0], which)
        to = lambda x: put((np.asarray(x) - t) @ R)  # noqa: E731
        e, lamps = 0, np.atleast_2d(light.lamps)
        for lamp in lamps:
            v = to(lamp) - P
            far = v.norm(dim=1)
            e = e + (N * v).sum(1).clamp(min=0) / far * ~s.shaded(P + 0.05 * N, to(lamp), which) * (350**2 + light.reach**2) / (far**2 + light.reach**2)
        lit = c * (e * hit * E / len(lamps) * fall)[:, None]
        if light.sheet is not None:
            n, d = light.sheet
            off = (P @ put(R.T @ n)) + float(n @ t - d)
            k = torch.nonzero(hit & (off.abs() < 8))[:, 0]
            P, N, c, z, off, v = P[k], N[k], c[k], z[k], off[k], to(light.laser) - P[k]
            far = v.norm(dim=1)
            # the sheet's thickness, and what a pixel takes in of it
            thick = 0.35 + 0.00045 * far
            wide = (thick**2 + (0.35 * z / self.lens[0]) ** 2).sqrt()
            # laser light on a rough surface is grainy
            grain = (1 + 0.45 * torch.randn(len(k), generator=self.noise, device=s.dv)).clamp(min=0)
            g = torch.exp(-(off**2) / (2 * wide**2)) * thick / wide * ((N * v).sum(1) / far).clamp(min=0) ** 0.5
            g = 1.15 * g * (350 / far) * grain * ~s.shaded(P + 0.05 * N, to(light.laser), which)
            lit = lit.index_add(0, k, g[:, None] * (0.25 + 0.75 * c) * put([-0.06, 1.0, 0.72]))
        return lit

    def ambient(self, R, C, light, E=0.62):
        """The room's light over the exposure, a row at its own time: `R` (k, h / 4, 3, 3), `C` (k, h / 4, 3) for k moments of it.
        It is smeared by the hand's way: every fourth ray will do."""
        put, k, (h, w) = self.s.put, len(R), self.rough.shape[:2]
        d = torch.einsum("khij,hwi->khwj", put(R), self.rough).reshape(-1, 3)
        r, c = R[k // 2, h // 2], C[k // 2, h // 2]
        _, N, colour, _, hit = self._seen(put(C)[:, :, None].expand(k, h, w, 3).reshape(-1, 3), d, self.lens[0] / 4, self.s.near(r, -r @ c, 1.6))
        im = colour * (light.room * E * hit * (0.75 + 0.35 * N[:, 2] + 0.15 * N[:, 0]))[:, None]
        return F.interpolate(im.reshape(k, h, w, 3).mean(0).permute(2, 0, 1)[None], scale_factor=4, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)

    def develop(self, light):
        """Light as the camera's picture: 0 to 255, RGB, noise and all."""
        x = light.permute(2, 0, 1)[None].clamp(min=0) + 0.0015
        k = self.psf[None, None, None].expand(3, 1, 1, 7)
        x = F.conv2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), k, groups=3)
        x = F.conv2d(x, k.transpose(2, 3), groups=3)[0].clamp(0, 1)
        x = 255 * torch.where(x < 0.0031308, 12.92 * x, 1.055 * x.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
        grey = torch.randn(x.shape[1:], generator=self.noise, device=self.s.dv)
        own = torch.randn(x.shape, generator=self.noise, device=self.s.dv)
        return (x + (1.2 + 0.02 * x).sqrt() * (0.8 * grey + 0.6 * own)).clamp(0, 255)


def yuv(rgb):
    """A picture (3, h, w) of 0 to 255 as the bytes of yuv420p, BT.709 in the limited range, as a phone's encoder tells its own."""
    r, g, b = rgb
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    u, v = ((b - y) / 1.8556, (r - y) / 1.5748)
    half = lambda x: F.avg_pool2d(x[None, None], 2)[0, 0]  # noqa: E731
    parts = 16 + y * 219 / 255, 128 + half(u) * 224 / 255, 128 + half(v) * 224 / 255
    return torch.cat([p.round().clamp(0, 255).byte().ravel() for p in parts]).cpu().numpy().tobytes()
