"""What on_cloud.py starts from: the walk's pictures on the card, where each of them may be believed, and the finished room's cloud as flat gaussians, with what its cubes of 15 mm lost."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

import gsplat_msvc  # noqa: F401
from gsplat import rasterization

WIDTHS = 0.006, 0.016, 0.045  # m: what is lost of the pictures where the gaussians stand a third of that apart...
SPACES = 0.004, 0.005, 0.0125, 0.022  # m: ...and how far apart they stand: from left to right where less than LOST would be
LOST = 0.06  # of the brightness
GUESS = 0.008  # m: how far apart those start that are only guessed
STAIN = 57  # px of 1440 across: the laser's line itself takes a fifth of that, but its glow shifts the colours by a percent up to here


# ---- pictures, lenses, turned gaussians

def smaller(K, f):
    """The lens for a picture whose every f x f pixels became one; pixel centres at whole numbers in both."""
    K = K.clone()
    K[..., :2, :] /= f
    K[..., :2, 2] += 0.5 / f - 0.5
    return K


def flat(P, Q, S, O, C, view, K, w, h, mode="RGB+ED"):
    """gsplat, but with pixel centres at whole numbers: it has them at halves."""
    K = K.clone()
    K[..., :2, 2] += 0.5
    return rasterization(P, Q, S, O, C, view[None], K[None], w, h, near_plane=0.05, render_mode=mode)


def drawn(P, N, view, K, w, h, C=None, size=0.0035):
    """The cloud itself in a picture: what C (n, c) tells (h, w, c), the depth, how much is there."""
    n = len(P)
    S, O = torch.tensor([size, size, 0.001], device=P.device).expand(n, 3), torch.full((n,), 0.95, device=P.device)
    o, a, _ = flat(P, turned(N), S, O, torch.zeros(n, 1, device=P.device) if C is None else C, view, K, w, h)
    return o[0, ..., :-1], o[0, ..., -1], a[0, ..., 0]


def turned(N):
    """The quaternions (w x y z) that lay a gaussian's third axis along each normal."""
    q = torch.stack([1 + N[:, 2], -N[:, 1], N[:, 0], torch.zeros_like(N[:, 0])], 1)
    q[N[:, 2] < -0.9999] = torch.tensor([0, 1.0, 0, 0], device=N.device)  # straight back: a half turn about x
    return F.normalize(q, dim=1)


def axes(q):
    """The three axes (n, 3) of turned gaussians."""
    w, x, y, z = q.unbind(1)
    return (torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1), torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1),
            torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1))


def blurred(x, r):
    """The mean of (c, h, w) over (2 r + 1)^2 pixels."""
    return F.avg_pool2d(x[None], 2 * r + 1, 1, r, count_include_pad=False)[0]


def larger(x, size):
    """A map (h, w) at another size, nothing mixed."""
    return F.interpolate(x[None, None].float(), size, mode="nearest")[0, 0]


def normals_of(d, K):
    """Of a picture's depths (h, w) the places before the camera (h, w, 3), the normals to it, and where the depth runs smooth."""
    h, w = d.shape
    v, u = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    X = torch.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    # to the neighbour on the side where the depth changes less: a bar may be two pixels wide
    right, down, left, up = (torch.full_like(X, 9.0) for _ in range(4))
    right[:, :-1], down[:-1] = X[:, 1:] - X[:, :-1], X[1:] - X[:-1]
    left[:, 1:], up[1:] = right[:, :-1], down[:-1]
    a, b = (torch.where((p.norm(dim=-1) < q.norm(dim=-1))[..., None], p, q) for p, q in ((right, left), (down, up)))
    n = F.normalize(torch.linalg.cross(b, a), dim=-1)
    n = torch.where((n * X).sum(-1, keepdim=True) > 0, -n, n)
    return X, n, (a.norm(dim=-1) < 0.03 * d + 0.005) & (b.norm(dim=-1) < 0.03 * d + 0.005) & (d > 0)


def chosen(low, deep, z, y=None, x=None):
    """A small map `low` (c, h, w) read for a larger picture whose depth is z (H, W), or at its own rows y and columns x (n,) for depths z (n,): between the four nearest places, but at an edge from
    the side that z belongs to, by `deep` (h, w), the small map's depths. Else what lies beside a near thing would get that thing's light: a pale rim. -> (H, W, c) or (n, c)"""
    _, h, w = low.shape
    if y is None:
        v, u = torch.meshgrid(torch.arange(z.shape[0], device=z.device), torch.arange(z.shape[1], device=z.device), indexing="ij")
        y, x = (v + 0.5) * h / z.shape[0] - 0.5, (u + 0.5) * w / z.shape[1] - 0.5
    i, j, out, total = y.floor(), x.floor(), 0, 0
    for a in (0, 1):
        for b in (0, 1):
            r, s = (i + a).long().clamp(0, h - 1), (j + b).long().clamp(0, w - 1)
            g = ((1 - (y - i - a).abs()) * (1 - (x - j - b).abs()) + 1e-3) * (1e-4 + torch.exp(-(((deep[r, s] - z) / (0.02 + 0.03 * z)) ** 2)))
            out, total = out + low[:, r, s] * g, total + g
    return (out / total).movedim(0, -1)


class Stain:
    """Where the laser's line colours a picture, on the card. As frames.Finder and Scene.stained, but in the picture without the lens."""

    def __init__(self, plane, K, w, h):
        dev, (n, d) = K.device, plane
        self.w, self.h, self.d, self.scale = w, h, d, w / 1440
        v, u = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
        self.over = (u - K[0, 2]) / K[0, 0] * n[0] + (v - K[1, 2]) / K[1, 1] * n[1] + n[2]  # d / depth of each pixel, were the line there
        self.band = (self.over > d / 9) & (self.over < d / 0.28)
        g = torch.exp(-0.5 * torch.arange(-3, 4, device=dev, dtype=torch.float32) ** 2)
        self.g = (g / g.sum())[None, None]

    def found(self, x):
        """`x` (h, w, 3) RGB, bytes: of each column the row of the line, NaN where there is none."""
        y = F.pad(x.float().permute(2, 0, 1)[:, None], (3, 3, 3, 3), mode="replicate")
        y = F.conv2d(F.conv2d(y, self.g[:, :, None]), self.g[:, :, :, None])[:, 0]
        e = torch.minimum(y[1], y[2] * 1.25 + 10) - y[0]
        r = max(4, round(20 * self.scale))
        e = torch.where(self.band, e - F.avg_pool2d(e[None, None], (2 * r + 1, 1), 1, (r, 0), count_include_pad=False)[0, 0], 0)
        peak, v = e.max(0)
        at = (v[None] + torch.arange(-14, 15, device=x.device)[:, None]).clamp(0, self.h - 1)
        near = e.gather(0, at)
        k = (near[9:20] - 0.3 * peak).clamp(min=0)
        v = (k * at[9:20]).sum(0) / k.sum(0).clamp(min=1e-6)
        v = torch.where((peak > 14) & ((near > 0.5 * peak).sum(0) <= 11), v, torch.nan)
        # a column whose line is not on a run of others is noise
        off = (F.pad(v[None, None], (6, 6), value=torch.nan)[0, 0].unfold(0, 13, 1) - v[:, None]).abs()
        return torch.where((off.isfinite().sum(1) >= 6) & (torch.nanmedian(off, 1).values.nan_to_num(99) < 5), v, torch.nan)

    def __call__(self, x, line, net):
        """The stained part (h, w) of a picture. `line` (n, 2): u, v of what is known of it; `net`: the picture's own depth, 0 unknown: where the laser's plane meets it, there the line is, however
        faint."""
        at, i = self.found(x), torch.arange(self.w, device=x.device)
        u = line[:, 0].round().long()
        k = (u >= 0) & (u < self.w)
        at[u[k]] = line[k, 1]
        # over short gaps from one found column to the next
        a = torch.where(at.isfinite(), i, -1).cummax(0).values
        b = torch.where(at.isfinite(), i, self.w).flip(0).cummin(0).values.flip(0)
        short = (a >= 0) & (b < self.w) & (b - a < max(8, round(40 * self.scale)))
        a, b = a.clamp(min=0), b.clamp(max=self.w - 1)
        y = torch.where(short, at[a] + (at[b] - at[a]) * (i - a) / (b - a).clamp(min=1), torch.nan)
        m, k = torch.zeros(self.h, self.w, device=x.device), torch.nonzero(y.isfinite())[:, 0]
        m[y[k].round().long().clamp(0, self.h - 1), k] = 1
        z = larger(net, (self.h, self.w))
        side = z * self.over - self.d
        m[:-1] += ((side[:-1] * side[1:] <= 0) & (z[:-1] > 0) & (z[1:] > 0) & ((z[1:] - z[:-1]).abs() < 0.1 * z[:-1])).float()
        r = max(2, round(max(5, round(STAIN * self.scale)) / 2))
        s = max(1, r // 3)
        return F.max_pool2d(m[None, None], (2 * r + 1, 2 * s + 1), 1, (r, s))[0, 0] > 0


class Album:
    """A scene's pictures, bytes as filmed: small ones (a pixel of `f` x `f`; whole ones where they are small enough) on the card, whole ones in the machine's memory. `ok`: where a small one may be
    believed. `lit`: the light on what it shows (3) and its trust, at half the size of the small ones, by the depths `deep`; `line`: the laser's u, v, depth and the room's normal there."""

    def __init__(self, scene, dev, light, whole=True, threads=5):
        cv2.setNumThreads(1)
        self.scene, self.dev, self.w, self.h, n = scene, dev, scene.w, scene.h, len(scene)
        f = self.f = 2 if scene.w > 800 else 1
        self.K, self.view = (torch.tensor(x, dtype=torch.float32, device=dev) for x in (scene.K, scene.pose))
        self.table, self._rgb = light.opened(torch.arange(256, device=dev)[:, None].expand(256, 3).float()), torch.arange(3, device=dev)  # what opened number a byte is
        size, edge = (n, scene.h // f, scene.w // f), max(3, round(9 * scene.w / 1440)) | 1
        self.small, self.ok = torch.empty((*size, 3), dtype=torch.uint8, device=dev), torch.empty(size, dtype=torch.bool, device=dev)
        self.whole = np.empty((n, scene.h, scene.w, 3), np.uint8) if whole and f > 1 else None
        inside = torch.from_numpy(cv2.erode(scene.inside.astype(np.uint8), np.ones((edge, edge)))).to(dev) > 0
        stain = Stain(scene.plane(), self.K, self.w, self.h)

        def one(i):
            return i, cv2.remap(scene.film(i), *scene.maps, cv2.INTER_LINEAR)[:, :, ::-1].copy(), scene.line(i)[:, :2].astype(np.float32)
        with ThreadPoolExecutor(threads) as ex:
            for i, x, line in ex.map(one, range(n)):
                if self.whole is not None:
                    self.whole[i] = x
                x = torch.from_numpy(x).to(dev)
                bad = stain(x, torch.from_numpy(line).to(dev), self.net(i, 2)) | ~inside
                self.ok[i] = F.max_pool2d(bad[None, None].float(), 3, 1, 1)[0, 0, ::f, ::f] < 0.5
                self.small[i] = F.avg_pool2d(x.permute(2, 0, 1)[None].float(), f)[0].permute(1, 2, 0).round().byte()
        self.clean = self.ok.cpu()  # by the lens and the laser's line alone
        half = n, self.h // (2 * f), self.w // (2 * f)
        self.lit, self.deep = torch.zeros((*half, 4), dtype=torch.float16, device=dev), torch.zeros(half, dtype=torch.float16, device=dev)
        self.guess, self.line = torch.zeros(half, dtype=torch.bool, device=dev), [None] * n

    def __len__(self):
        return len(self.small)

    def number(self, i, whole=False):
        """Picture i as opened numbers (h, w, 3), and where it may be believed (h, w), 0 or 1."""
        x, ok = self.small[i], self.ok[i].float()
        if whole and self.whole is not None:
            x, ok = torch.from_numpy(self.whole[i]).to(self.dev), larger(ok, (self.h, self.w))
        return self.table[x.long(), self._rgb], ok

    def lens(self, f):
        return smaller(self.K, f), self.w // f, self.h // f

    def net(self, i, f):
        """The picture's own depth, at 1 / f of the size; 0: not known."""
        d, k = self.scene.depth(i)
        d, k = torch.from_numpy(d).to(self.dev), torch.tensor(k, dtype=torch.float32, device=self.dev)
        K, w, h = self.lens(f)
        u, v = (((torch.arange(n, device=self.dev) - K[c, 2]) / K[c, c] * k[c, c] + k[c, 2]).round().long() for c, n in ((0, w), (1, h)))
        there = ((v >= 0) & (v < d.shape[0]))[:, None] & ((u >= 0) & (u < d.shape[1]))[None]
        return torch.where(there, d[v.clamp(0, d.shape[0] - 1)][:, u.clamp(0, d.shape[1] - 1)], 0)

    def believe(self, i, z, a):
        """`ok` of picture i anew: only where its own depth is that of what is drawn, z (h, w) m where a (h, w) says that something is there, or that of a guess. -> the shares there, believed."""
        net, there, far = self.net(i, 2 * self.f), a > 0.6, 0.03 + 0.04 * z
        bad = ~((there & ((net == 0) | ((net - z).abs() < far))) | self.guess[i])
        # a strip along the outline of a thing is only the place of the outline: that the pictures shall teach. What is not there at all is broad
        r = max(1, round(net.shape[1] / 180))
        core = -F.max_pool2d(-F.pad(bad[None, None].float(), (r, r, r, r), value=1.0), 2 * r + 1, 1)
        ok = F.max_pool2d(core, 2 * r + 1, 1, r)[0, 0] < 0.5
        self.ok[i] = (larger(ok, self.ok.shape[1:]) > 0.5) & self.clean[i].to(self.dev)
        return float(there.float().mean()), float(ok.float().mean())


# ---- what the cubes lost, and what they have wrongly

class Looks:
    """What the pictures' own depths say of places: is something there, or does one see through?"""

    def __init__(self, album):
        self.dev, self.nets, self.K = album.dev, [], []
        for i in range(len(album)):
            d, k = album.scene.depth(i)
            self.nets.append(torch.from_numpy(d).to(album.dev))
            self.K.append(torch.tensor(k, dtype=torch.float32, device=album.dev))

    def votes(self, X, views, far=None, wide=0.015, behind=0.03):
        """For places X (n, 3): in how many pictures the depth is there, and in how many it passes well behind (all of 3 x 3 pixels do). `far`: from how far each may be judged (m): a thin thing is not
        in the depth of a picture taken from far away, and would be voted out. -> also how near the nearest that has it was, and how far apart those were that have it (m)"""
        n, dev = len(X), self.dev
        yes, through, best = torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.full((n,), 9.0, device=dev)
        low, high = torch.full((n, 3), 99.0, device=dev), torch.full((n, 3), -99.0, device=dev)
        for view, net, k in zip(views, self.nets, self.K):
            h, w = net.shape
            y = X @ view[:3, :3].T + view[:3, 3]
            z = y[:, 2]
            u, v = (y[:, 0] / z * k[0, 0] + k[0, 2]).round().long(), (y[:, 1] / z * k[1, 1] + k[1, 2]).round().long()
            i = torch.nonzero((z > 0.12) & (u >= 0) & (v >= 0) & (u < w) & (v < h) & (True if far is None else z < far))[:, 0]
            u, v, z = u[i], v[i], z[i]
            d, least = net[v, u], -F.max_pool2d(-torch.where(net > 0, net, 99.0)[None, None], 3, 1, 1)[0, 0][v, u]
            there = (d > 0) & ((d - z).abs() < wide + 0.02 * z)
            yes[i] += there.float()
            through[i] += ((d > 0) & (least > z + behind * (1 + z))).float()
            i, eye = i[there], -view[:3, :3].T @ view[:3, 3]
            best[i], low[i], high[i] = torch.minimum(best[i], z[there]), torch.minimum(low[i], eye), torch.maximum(high[i], eye)
        return yes, through, best, (high - low).norm(dim=1)

    @torch.no_grad()
    def through(self, X, views):
        """Which of the places hang in the air: most pictures that look there from near enough see something well behind, and hardly one sees anything there."""
        best = self.votes(X, views)[2]
        yes, through, _, _ = self.votes(X, views, torch.where(best < 9, 1.5 * best + 0.2, 9.0))
        return through > 1.5 * yes + 2


def one_each(P, side, score):
    """Of the points in each cube of `side` the one with the highest score: its number, and each point's cube."""
    c = torch.floor((P - P.min(0).values) / side).long()
    _, cube = torch.unique(c[:, 0] * 4_000_000_000 + c[:, 1] * 60_000 + c[:, 2], return_inverse=True)
    n = int(cube.max()) + 1
    top = torch.full((n,), -1e9, device=P.device).scatter_reduce_(0, cube, score, "amax")
    k = torch.nonzero(score >= top[cube])[:, 0]
    pick = torch.zeros(n, device=P.device, dtype=torch.long)
    pick[cube[k]] = k
    return pick, cube


def settled(a, weight, near=0.025):
    """Places and normals (n, 3 + 3 + more) drawn together, across the surface, with those within `near` whose normals are alike."""
    X = a[:, :3].cpu().numpy()
    d, i = cKDTree(X).query(X, k=24, distance_upper_bound=near, workers=3)
    there = np.isfinite(d)
    i, d = torch.from_numpy(np.where(there, i, 0)).to(a.device), torch.from_numpy(np.where(there, d, 1e3).astype(np.float32)).to(a.device)
    n = F.normalize(a[:, 3:6], dim=1)
    g = torch.exp(-0.5 * (d / (near / 2)) ** 2) * ((n[i] * n[:, None]).sum(-1) > 0.4) * weight[i]
    g = g / g.sum(1, keepdim=True).clamp(min=1e-6)
    m = F.normalize((n[i] * g[..., None]).sum(1), dim=1)
    across = (((a[:, :3][i] - a[:, None, :3]) * g[..., None]).sum(1) * m).sum(1, keepdim=True)
    return torch.cat([a[:, :3] + across * m, m, a[:, 6:]], 1)


@torch.no_grad()
def mended(album, looks, P, N, space=0.005, say=print):
    """The cloud (places P, normals N) without what most pictures look through, and with what at least three of them, from different places, see before it: thin bars, arms of lamps. And what each is:
    0 of the cloud, 1 new, 2 a guess, where only two pictures agree and by the breadth of a hand: the training begins it faint and moves it or lets it go."""
    views, t0, n0, more = list(album.view), time.time(), len(P), []
    keep = ~looks.through(P, views)
    P, N = P[keep], N[keep]
    for i, (view, net, k) in enumerate(zip(views, looks.nets, looks.K)):
        h, w = net.shape
        _, z, a = drawn(P, N, view, k, w, h, size=0.004)
        X, n, smooth = normals_of(net, k)
        m = smooth & (net > 0.12) & (net < 3.0) & (net < torch.where(a > 0.5, z, 99.0) - 0.025 - 0.025 * net)
        K, ww, hh = album.lens(album.f)
        y = X[m]
        u, v = ((y[:, c] / y[:, 2] * K[c, c] + K[c, 2]).round().long().clamp(0, s - 1) for c, s in ((0, ww), (1, hh)))
        more.append(torch.cat([(y - view[:3, 3]) @ view[:3, :3], n[m] @ view[:3, :3], y[:, 2:]], 1)[album.ok[i][v, u]])
        if i % 40 == 39 or i == len(views) - 1:  # of each 5 mm the one that the nearest picture has
            a = torch.cat(more)
            more = [a[one_each(a[:, :3], space, -a[:, 6])[0]] if len(a) else a]
    a, new, guess = more[0], more[0][:0], more[0][:0]
    if len(a):
        yes, through, _, apart = looks.votes(a[:, :3], views, 1.5 * a[:, 6] + 0.2, wide=0.02)
        good = (yes >= 3) & (through < 0.7 * yes) & (apart > 0.08)
        new, yes, a = a[good], yes[good], a[~good]
        if len(new):
            for _ in range(3):  # onto one surface: each to the middle of those round it that look its way, along its normal
                new = settled(new, yes)
            new = new[one_each(new[:, :3], space, yes)[0]]
        yes, through, _, apart = looks.votes(a[:, :3], views, 1.5 * a[:, 6] + 0.2, wide=0.03, behind=0.05)
        good = (yes >= 2) & (through <= yes) & (apart > 0.05)
        if good.any():
            guess = settled(a[good], yes[good])
            guess = guess[one_each(guess[:, :3], GUESS, yes[good])[0]]
    say(f"{n0 - len(P)} of the cloud's {n0} points looked through; {len(new)} more that it lacks, {len(guess)} guessed; {time.time() - t0:.0f} s", flush=True)
    kind = torch.cat([torch.full((len(x),), k, device=P.device) for x, k in ((P, 0.0), (new, 1.0), (guess, 2.0))])
    return torch.cat([P, new[:, :3], guess[:, :3]]), F.normalize(torch.cat([N, new[:, 3:6], guess[:, 3:6]]), dim=1), kind


# ---- the cloud as gaussians

def lost(x, z, focal):
    """What of a picture (h, w, 3) is finer than each of WIDTHS on the surface z away: its share of the brightness, (3, h, w)."""
    x = torch.log(0.04 + F.avg_pool2d(x.permute(2, 0, 1)[None], 3, 1, 1, count_include_pad=False)[0].clamp(min=0))
    smooth, out = torch.stack([blurred((x - blurred(x, r)) ** 2, r).mean(0).sqrt() for r in (1, 2, 4, 8, 16, 32)]), []  # (6, h, w)
    for wide in WIDTHS:
        px = wide * focal / z.clamp(min=0.2)
        k = torch.log2((px / 2).clamp(1, 32))
        a = k.floor().long().clamp(max=4)
        lo, hi = smooth.gather(0, a[None])[0], smooth.gather(0, a[None] + 1)[0]
        out.append(torch.where(px < 2, 0, lo + (k - a) * (hi - lo)))
    return torch.stack(out)


@torch.no_grad()
def looked(album, light, P, N, kind, say=print):
    """The cloud in every picture. Finds where each may be believed and the light on what it shows; and of each point what would be lost by coarser gaussians (n, 3), how large a pixel on it is
    from where it was seen best (m), how many pictures saw it, and its colour with the light taken out. A guess hides nothing, and is seen where the picture's own depth is there."""
    dev, t0, n, known = album.dev, time.time(), len(P), kind < 1.5
    (K, w, h), (Kh, wh, hh) = album.lens(2 * album.f), album.lens(album.f)
    sums, colour, best = torch.zeros(n, 3, device=dev), torch.zeros(n, 3, device=dev), torch.full((n,), 9.0, device=dev)
    weight, count, dye, share = torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev), []
    for i, view in enumerate(album.view):
        m, z, a = drawn(P[known], N[known], view, K, w, h, N[known])
        net, of = album.net(i, 2 * album.f), a > 0.6
        if not known.all():
            _, g, b = drawn(P[~known], N[~known], view, K, w, h, size=0.0056)
            album.guess[i] = (net > 0) & (b > 0.6) & ((net - g).abs() < 0.03 + 0.04 * net) & ~(of & ((net - z).abs() < 0.03 + 0.04 * z))
        share.append(album.believe(i, z, a))
        # the light goes by the room as it was found, now and for good: were it to go by what the splat draws, every wrong depth would turn into a colour
        of = of & ~album.guess[i]
        room, m = torch.where(of, z, net), torch.where(of[..., None], m @ view[:3, :3].T, normals_of(torch.where(of, z, net), K)[1])
        E, sure = light.on(i, room, m, K)
        album.lit[i], album.deep[i] = torch.cat([E, sure[..., None]], -1).half(), room.half()
        line = torch.tensor(album.scene.line(i), dtype=torch.float32, device=dev)
        r, s = (((line[:, c] + 0.5) / (2 * album.f) - 0.5).round().long().clamp(0, m.shape[1 - c] - 1) for c in (1, 0))
        album.line[i] = torch.cat([line, m[r, s]], 1)
        # what each point looks like here
        x, good = album.number(i)
        near, own, X = larger(z, (hh, wh)), larger(net, (hh, wh)), P @ view[:3, :3].T + view[:3, 3]
        u, v = ((X[:, c] / X[:, 2] * Kh[c, c] + Kh[c, 2]).round().long() for c in (0, 1))
        k = torch.nonzero((X[:, 2] > 0.1) & (u >= 0) & (v >= 0) & (u < wh) & (v < hh))[:, 0]
        u, v, deep, c = u[k], v[k], X[k, 2], -(F.normalize(X[k], dim=1) * (N[k] @ view[:3, :3].T)).sum(1)
        there = ((near[v, u] - deep).abs() < 0.01 + 0.015 * deep) & (c > 0.15)
        there = torch.where(known[k], there, (own[v, u] > 0) & ((own[v, u] - deep).abs() < 0.02 + 0.02 * deep) & (c > 0.1)) & (good[v, u] > 0.5)
        k, u, v, deep, c = (q[there] for q in (k, u, v, deep, c))
        g = c / deep**2
        sums.index_add_(0, k, (lost(x, near, float(Kh[0, 0]))[:, v, u] * g).T)
        weight.index_add_(0, k, g)
        count.index_add_(0, k, torch.ones_like(g))
        best[k] = torch.minimum(best[k], deep / album.K[0, 0])
        lit = chosen(torch.cat([E, sure[..., None]], -1).permute(2, 0, 1), room, deep, (v + 0.5) * h / hh - 0.5, (u + 0.5) * w / wh - 0.5)
        y = x[v, u].clamp(0, 1)
        g = g * g * torch.where(y.amax(1) > 0.95, 0.01, 1) * (lit[:, 3] ** 2).clamp(min=1e-5)  # the near ones say most, what is burnt out or in shadow next to nothing
        colour.index_add_(0, k, (y / lit[:, :3].clamp(min=0.1)).clamp(max=1.3) * g[:, None])
        dye.index_add_(0, k, g)
    share = 100 * np.mean(share, 0)
    say(f"the cloud covers {share[0]:.0f} % of a picture, {share[1]:.0f} % may be believed; {time.time() - t0:.0f} s", flush=True)
    return sums / weight.clamp(min=1e-6)[:, None], best, count, colour / dye.clamp(min=1e-9)[:, None]


@torch.no_grad()
def thinned(P, N, kind, rough, best, count, C, spaces=SPACES, say=print):
    """The cloud as fewer points where there is little to see: apart as `spaces` has it. What no picture shows, or none that may be believed there, is left out: nothing would hold it. -> places,
    normals, colours, distance to the next, size of a pixel there, how much there is to see (0 to 1: where there is much the pictures know better than the cloud where the surface is, on a plain wall
    they know nothing), and which are guesses."""
    n0, seen = len(P), count > 0
    P, N, kind, rough, best, C = (x[seen] for x in (P, N, kind, rough, best, C))
    level = torch.where(rough[:, 0] > LOST, 0, torch.where(rough[:, 1] > LOST, 1, torch.where(rough[:, 2] > LOST, 2, 3)))
    level = torch.maximum(level, ((best > 0.0016) & (level == 0)).long())  # no finer than some pixel saw it
    lively, out, told = torch.maximum(((rough[:, 1] - 0.03) / 0.06).clamp(0, 1), 0.8 * (kind == 1)), [], []
    for i, space in enumerate(spaces):
        k = torch.nonzero((level == i) & (kind < 1.5))[:, 0]
        if not len(k):
            continue
        p, n, c, b, y = P[k], N[k], C[k], best[k], lively[k]
        if space > 0.0051:  # the cloud's points stand 5 mm apart: here one for each cube, the mean of its points that look the same way
            pick, cube = one_each(p, space, torch.rand(len(p), device=p.device))
            w = ((n * n[pick[cube]]).sum(1) > 0.8).float()
            a, much = torch.zeros(len(pick), 10, device=p.device), torch.zeros(len(pick), device=p.device).index_add_(0, cube, w)
            a = a.index_add_(0, cube, torch.cat([p, n, c, y[:, None]], 1) * w[:, None]) / much[:, None]
            p, n, c, b, y = a[:, :3], F.normalize(a[:, 3:6], dim=1), a[:, 6:9], b[pick], a[:, 9]
        out.append((p, n, c, torch.full((len(p),), space, device=p.device), b, y))
        told.append(f"{len(p)} every {1000 * space:.4g} mm")
    k = torch.nonzero(kind > 1.5)[:, 0]
    out.append((P[k], N[k], C[k], torch.full((len(k),), GUESS, device=P.device), best[k], torch.ones(len(k), device=P.device)))
    out = [torch.cat(x) for x in zip(*out)]
    say(f"{n0} points ({100 * float(seen.float().mean()):.0f} % seen) became {len(out[0])}: " + ", ".join(told) + f", {len(k)} guesses", flush=True)
    return *out, torch.arange(len(out[0]), device=P.device) >= len(out[0]) - len(k)
