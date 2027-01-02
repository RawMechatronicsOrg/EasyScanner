"""The light of the lamps that move with the phone, found from the walk itself and the finished room, and taken out of its pictures.

    light = Light.fit(scene, device)               from the pictures, their depths and the room's cloud; some 4 minutes for 450 pictures
    light.save(path); Light.load(path, device)
    E, trust = light.on(i, z, K=K)                 the light in picture i of the scene, (h, w, 3), and how far to believe it, 0..1; z, K: the depth and lens of a picture of that size
    E, trust = light.on(None, z, n, K, pose)       in a picture the light was not found from
    light.opened(film)                             the film's bytes, RGB, as *opened* numbers, and light.closed(opened) back to (byte - 16) / 219
    light.even, light.even_sure                    (n, 3) the even colours of the cloud's points, opened, and (n,) how sure each is
    light.normal                                   (n, 3) the cloud's normals, smoothed: slant is light

A surface of colour c gives back c times the light on it: straight from the lamp, beam(direction) * cos / distance ** 2, where the lamp is seen; what the room's other
surfaces throw back of the lamp's light; and what comes from all round, everywhere the same. The phone draws a number for it by a curve of its own. All of that is the same for
the whole walk: one lamp, one exposure, one room. What a picture is still off by is a smooth field over it.
*Opened* numbers are light to the power 1 / POWER, a screen's curve: they can be shown as they are, and light multiplies in them exactly, opened(film) = even * E before clipping.
Even is as from a metre away, straight on, in no shadow, under white lamps.

What it can not do. One walk places the lamp to some 3 cm only: four fits of two walks with one rig gave 74 to 124 mm to the side and 57 to 79 down, and one place in the middle
told both walks as well. Dark wood and leather come out a little olive. A gloss, a screen, a lamp that was on and what it lights are not told apart from paint: where the film
disagrees with the room's colours, trust is low, and that is all. Of the plainly dark places on white wall the geometry explained a third (one walk), the rest is left to that same
trust. gsplat draws the room's surface."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

POWER = 2.2  # of the opened numbers
TOP = 0.97  # a number above it may be burnt out
WIDE, HIGH = 1.1, 0.9  # the beam is told for directions from the lamp up to x / z = WIDE, y / z = HIGH
LOW = np.log(0.004)  # the table of the curve begins at this number, and is even in its log
MANY = 400
FADE = 0.06  # of a picture's width: over so much it fades towards what is not believed
DIM = 0.11  # an opened number under it says little of the hue: the darkest of the three colours falls too low there, we do not know why
CLUSTER = 0.012  # m: how far the five LEDs are from their middle


def blur(x, k):
    """Mean over k x k of (n, h, w), what is outside left out."""
    one = torch.ones_like(x[:1])
    f = lambda a: F.avg_pool2d(a[None], (k, k), 1, k // 2, count_include_pad=False)[0]
    return f(x) / f(one)


def widest(x, k):
    return F.max_pool2d(x[None, None], k, 1, k // 2)[0, 0]


def sample(a, u, v, mode="bilinear"):
    """a (c, h, w) at pixels u, v (n,) -> (n, c)"""
    h, w = a.shape[1:]
    return F.grid_sample(a[None], torch.stack([u * 2 / (w - 1) - 1, v * 2 / (h - 1) - 1], -1)[None, None], mode=mode, align_corners=True, padding_mode="border")[0, :, 0].T


def smooth(P, N, device, reach=0.10, most=32, apart=0.015):
    """The cloud's normals (n, 3), smoothed: at a slant three degrees are a tenth of the light. Where two walls meet, the room's cubes round the corner, and the normals there look between
    them: so each place takes one of the planes that are about it and pass through it, the one that the most of flat surface says. In a corner some take the wrong wall, and thin round things
    lose a little (4 degrees off instead of 3 on a rod of 4 cm): `Light.firm` tells where a normal was turned far."""
    from scipy.spatial import cKDTree
    P, N = np.asarray(P, np.float32), torch.as_tensor(np.asarray(N, np.float32), device=device)
    key = np.floor((P - P.min(0)) / apart).astype(np.int64)
    some = np.unique((key[:, 0] * 4096 + key[:, 1]) * 4096 + key[:, 2], return_index=True)[1]
    tree, X, A = cKDTree(P[some]), torch.as_tensor(P[some], device=device), N[torch.as_tensor(some, device=device)]

    def about(at, most):
        d, k = tree.query(at, most, distance_upper_bound=reach, workers=-1)
        there = np.isfinite(d)
        return tuple(torch.as_tensor(a, device=device) for a in (np.where(there, k, 0), np.where(there, d, 9.0).astype(np.float32)))

    def chosen(at, own, k, d):
        """For places `at` with normals `own` the mean of those of their neighbours k, d off, that lie in one plane through them."""
        B, there = A[k], d < 9
        off, like = ((at[:, None] - X[k]) * B).sum(-1), (B * own[:, None]).sum(-1)  # how far the place is from each one's plane; how alike they look
        w = flat[k] * (like > 0.4) + 0.1 * torch.exp(-(1 - like) / 0.02)  # where nothing is flat, on a rod, only those that look its own way
        w = there * w * torch.exp(-0.5 * (off / 0.006) ** 2 - 0.5 * (d / (0.5 * reach)) ** 2)
        alike = torch.exp(-(1 - B @ B.transpose(1, 2)) / 0.02)
        best = ((alike @ w[..., None])[..., 0] * (w > 1e-4)).argmax(1)
        with_ = alike[torch.arange(len(at), device=device), best]
        plane = (w * flat[k] * with_).sum(1, keepdim=True) > 0.02
        w = w * torch.where(plane, with_, torch.exp(-(1 - like) / 0.02))
        return F.normalize((B * w[..., None]).sum(1) + 1e-3 * own, dim=1)

    k, d = about(P[some], most)
    part = torch.arange(len(X), device=device).split(20_000)
    same = torch.cat([(torch.exp(-(1 - (A[k[i]] * A[i, None]).sum(-1)) / 0.02) * (d[i] < 9)).sum(1) / (d[i] < 9).sum(1).clamp(min=1) for i in part])
    flat = ((same - 0.3) / 0.3).clamp(0, 1)  # so many of those about it look the same way
    for _ in range(2):
        A = torch.cat([chosen(X[i], A[i], k[i], d[i]) for i in part])
    return torch.cat([chosen(torch.as_tensor(P[a:a + 100_000], device=device), N[a:a + 100_000], *about(P[a:a + 100_000], 8)) for a in range(0, len(P), 100_000)])


def normals(Y):
    """Of places (h, w, 3) that lie as in a picture: by the nearer of the neighbours to each side."""
    def step(d):
        a, b = Y - Y.roll(1, d), Y.roll(-1, d) - Y
        return torch.where((a[..., 2:].abs() < b[..., 2:].abs()), a, b)
    return F.normalize(torch.cross(step(1), step(0), dim=-1), dim=-1)


def planes(d, K, reach=3, rounds=3):
    """The surface at each pixel of a depth map (h, w), 0 where none, as the plane that fits what is about it: its depth there, and its normal (3, h, w) before the camera. One over the depth
    of a plane goes evenly over a picture, however much it slants, so what belongs to it is told by that, and not by how near it is."""
    (h, w), dev = d.shape, d.device
    y = torch.where(d > 0, 1 / d.clamp(min=0.05), 0.0)
    at = torch.arange(-reach, reach + 1, device=dev).float()
    dv, du = (a.reshape(-1, 1, 1) for a in torch.meshgrid(at, at, indexing="ij"))
    near = F.unfold(F.pad(y[None, None], (reach,) * 4, mode="replicate"), 2 * reach + 1).reshape(-1, h, w)
    step = lambda dim: (lambda p, q: torch.where(p.abs() < q.abs(), p, q))(y - y.roll(1, dim), y.roll(-1, dim) - y)  # to the side where it goes on
    a, b, c = step(1), step(0), y
    allowed = (0.01 + 0.01 * d) * y**2 + 1e-4  # a centimetre and a hundredth
    for _ in range(rounds):
        g = torch.exp(-0.5 * ((near - a * du - b * dv - c) / allowed) ** 2) * (near > 0)
        s = lambda x: (g * x).sum(0)
        A = torch.stack([s(du * du), s(du * dv), s(du), s(du * dv), s(dv * dv), s(dv), s(du), s(dv), s(torch.ones_like(g))], -1).reshape(h, w, 3, 3) + 1e-3 * torch.eye(3, device=dev)
        r = torch.stack([s(du * near) + 1e-3 * a, s(dv * near) + 1e-3 * b, s(near) + 1e-3 * c], -1)
        a, b, c = torch.linalg.solve(A, r[..., None])[..., 0].unbind(-1)
    v, u = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    n = -torch.stack([a * float(K[0, 0]), b * float(K[1, 1]), c - a * (u - float(K[0, 2])) - b * (v - float(K[1, 2]))])
    return torch.where(d > 0, 1 / c.clamp(min=0.05), 0.0), F.normalize(n, dim=0)


class Film:
    """The pictures without the lens, at half the size where they are large, and where the laser's line or nothing is in them. Kept in memory: 1.3 MB each."""

    def __init__(self, scene, threads=4, keep=None):
        self.step = max(1, round(scene.w / 720))
        self.w, self.h = scene.w // self.step, scene.h // self.step
        self.K = scene.K.copy()
        self.K[:2] /= self.step
        self.K[:2, 2] += 0.5 / self.step - 0.5
        n = len(scene)
        if keep and keep.is_file():
            z = np.load(keep)
            self.rgb, self.top, self.bad = z["rgb"], z["top"], np.unpackbits(z["bad"], axis=-1, count=self.w).astype(bool)
            return
        self.rgb, self.top, self.bad = np.empty((n, self.h, self.w, 3), np.uint8), np.empty((n, self.h, self.w), np.uint8), np.empty((n, self.h, self.w), bool)
        cv2.setNumThreads(1)
        scene.plane(), scene.stained(0)
        wide = int(round(57 * scene.w / 1440)) | 1  # the line's green halo is wider than what the eye calls the line

        def one(i):
            film = scene.film(i)
            x = cv2.remap(film, *scene.maps, cv2.INTER_LINEAR)[:, :, ::-1]
            small = lambda a, how: cv2.resize(a, (self.w, self.h), interpolation=how) if self.step > 1 else a
            self.rgb[i] = small(x, cv2.INTER_AREA)
            self.top[i] = small(cv2.dilate(x.max(2), np.ones((self.step,) * 2, np.uint8)), cv2.INTER_NEAREST)
            self.bad[i] = small((scene.stained(i, wide, film) | ~scene.inside).astype(np.uint8), cv2.INTER_AREA) > 0
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(n)))
        if keep:
            np.savez(keep, rgb=self.rgb, top=self.top, bad=np.packbits(self.bad, axis=-1))


def shade(z, K, lamp, grid=None, pose=None, near=0.012, thick=0.06, leds=3, size=CLUSTER, reach=0.12):
    """Of each pixel of a depth map (h, w) the part of the lamp that it sees, 0..1. A ray from it to the lamp is followed through the same depth map: it is held up where it passes behind a
    surface that is there by no more than `thick`. `grid` (label.Left) with the picture's `pose`: once the ray is out of the picture, by what the room has there."""
    dev, (h, w) = z.device, z.shape
    v, u = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    f = float(K[0, 0])
    X = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    there, out = z > 0, torch.zeros_like(z)
    base = max(float(lamp[:2].norm()), 0.02)
    # steps of a pixel of the map along the way of the ray: q pixels on, it is at depth 1 / (1 / z + q / (f * base))
    q = [1.0]
    while q[-1] < f * base / reach:
        q.append(q[-1] + float(np.clip(0.02 * f * base * (0.5 + q[-1] / (f * base)) ** 2, 0.8, 2.5)))  # nearer by 2 cm or on by a pixel
    q = torch.tensor(q, device=dev)
    ring = [(0.0, 0.0)] if leds < 2 else [(np.cos(a) * size, np.sin(a) * size) for a in np.arange(leds) * 2 * np.pi / leds]
    if grid is not None:
        R, t = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (pose[:3, :3], pose[:3, 3]))
    for dx, dy in ring:
        L = lamp + torch.tensor([dx, dy, 0.0], dtype=torch.float32, device=dev)
        dark = torch.zeros_like(there)
        for part in q.split(24):
            s = part[:, None, None] * z / (f * base + part[:, None, None] * z)  # of the way to the lamp
            P = X + s[..., None] * (L - X)
            deep = P[..., 2]
            a, b = P[..., 0] / deep.clamp(min=0.02) * K[0, 0] + K[0, 2], P[..., 1] / deep.clamp(min=0.02) * K[1, 1] + K[1, 2]
            inside = (deep > 0.05) & (a > -0.5) & (b > -0.5) & (a < w - 0.5) & (b < h - 0.5)
            if not inside.any():
                break
            m = z[b.round().long().clamp(0, h - 1), a.round().long().clamp(0, w - 1)]
            behind = deep - m
            dark |= (inside & (m > 0) & (behind > near + 0.012 * z) & (behind < thick + 1.0 * deep * deep / (f * base))).any(0)
        if grid is not None:
            d = L - X
            r = d.norm(dim=-1)
            for k in torch.arange(0.05, 3.0, 0.012, device=dev).split(24):
                k = k[:, None, None]
                on = (k < r - reach) & there
                if not on.any():
                    break
                P = X + (k / r)[..., None] * d
                deep = P[..., 2].clamp(min=0.02)
                a, b = P[..., 0] / deep * K[0, 0] + K[0, 2], P[..., 1] / deep * K[1, 1] + K[1, 2]
                on = on & ((P[..., 2] < 0.05) | (a < 0) | (b < 0) | (a > w - 1) | (b > h - 1))  # inside, the picture's own depth knows better
                i = torch.floor(((P - t) @ R - grid.low) / grid.size).long()
                far, weight = grid.read(*i.unbind(-1))
                dark |= (on & (far < -0.35) & (weight > 2)).any(0)
        out += ~dark
    return torch.where(there, out / len(ring), 1.0)


class Light:
    patches = normal = None

    def __init__(self, device):
        self.device = torch.device(device)

    # the model
    def _begin(self, pictures, K, w, h):
        P = lambda *s: torch.zeros(*s, device=self.device)
        self.K, self.w, self.h = torch.as_tensor(K, dtype=torch.float32, device=self.device), w, h  # of the scene's full pictures
        self.lamp = P(3)
        self.beam = P(1, 1, 9, 11)
        self.gain, self.round_ = P(pictures), P(pictures) - 2.0  # ln; ln of what comes from all round
        self.bend, self.gamma = P(17), torch.tensor(2.0, device=self.device)  # the curve is number ** gamma, bent
        self.back, self.patches = torch.tensor(-9.0, device=self.device), None  # ln of how much of the light that surfaces throw back counts; those surfaces
        self.white = torch.ones(3, device=self.device)
        self.at = torch.linspace(LOW, 0.0, MANY, device=self.device)

    def curve(self):
        """ln light for each ln number of the table; 0 at the film's white."""
        p = torch.exp(self.at) ** 0.5 * (len(self.bend) - 1)
        a = p.long().clamp(max=len(self.bend) - 2)
        y, dt = self.gamma * self.at + self.bend[a] + (self.bend[a + 1] - self.bend[a]) * (p - a), self.at[1] - self.at[0]
        step = (F.softplus((y[1:] - y[:-1]) / dt, beta=10) * dt).clamp(min=2e-4)
        return torch.cat([-step.flip(0).cumsum(0).flip(0), torch.zeros_like(step[:1])])

    def _open(self, x, T):
        """ln light of numbers x, and how much of ln number one of ln light is."""
        q = ((torch.log(x.clamp(min=0.005)) - LOW) / (self.at[1] - self.at[0])).clamp(0, MANY - 1.001)
        a = q.long()
        return T[a] + (T[a + 1] - T[a]) * (q - a), (self.at[1] - self.at[0]) / (T[a + 1] - T[a])

    def _close(self, y, T):
        """ln number for ln light."""
        j = torch.searchsorted(T.detach().contiguous(), y.detach().contiguous()).clamp(1, MANY - 1)
        return self.at[j - 1] + (self.at[1] - self.at[0]) * (y - T[j - 1]) / (T[j] - T[j - 1])

    def direct(self, Y, n):
        """What comes straight from the lamp on a white surface at Y (..., 3) before the camera, normal n; 1 a metre off, straight on, in the middle of the beam."""
        d = Y - self.lamp
        r = d.norm(dim=-1)
        q = d[..., :2] / d[..., 2:].clamp(min=0.02) / torch.tensor([WIDE, HIGH], device=Y.device)
        b = F.grid_sample(self.beam, q.reshape(1, 1, -1, 2), mode="bicubic", align_corners=True, padding_mode="border").reshape(r.shape)
        return torch.exp(b) * (-(d * n).sum(-1) / r).clamp(min=0) / r**2

    def cloud(self, scene):
        """The cloud's places and smooth normals, on the card."""
        P, N, _ = scene.cloud()
        if self.normal is None or len(self.normal) != len(P):
            self.normal = smooth(P, N, self.device)
            turned = 1 - (self.normal * torch.as_tensor(N, dtype=torch.float32, device=self.device)).sum(1)
            self.firm = torch.exp(-((turned / 0.06) ** 2))  # how sure the slant of each is: 20 degrees from what the room says are a third
        return torch.as_tensor(P, dtype=torch.float32, device=self.device), self.normal

    # from the walk
    @classmethod
    def fit(cls, scene, device="cuda:0", film=None, points=60000, say=print):
        """`scene`: the pictures (len, w, h, K, maps, inside, pose, film(i), stained(i, wide, film), depth(i)) and the room (cloud(), cubes(device)); `film`: the pictures if they are read
        already."""
        s, film = cls(device), film or Film(scene)
        s._begin(len(scene), scene.K, scene.w, scene.h)
        P, N = s.cloud(scene)
        k = torch.as_tensor(np.sort(np.random.default_rng(0).permutation(len(P))[:points]), device=s.device)
        o = s.sights(scene, film, P[k], N[k])
        say(f"{len(o['i'])} sights of {points} places in {len(scene)} pictures")
        s._solve(o, 700, say)
        s._shadows(scene)
        o["seen"], sure = s._seen(o)
        o = {a: b[sure] for a, b in o.items()}
        # is it worth it to work out what the walls throw back? asked of pictures that have no say
        was, new, begun, quiet = s.lamp.clone(), o["i"] % 5 == 2, s._state(), lambda *_: None
        s._solve(o, 400, quiet, first=False, use=~new)
        without, plain = s._told_new(o, new), s._state()
        s._state(begun)
        s._surfaces({a: b[~new] for a, b in o.items()}, P, N, k)
        o["back"] = torch.zeros(len(o["i"]), device=s.device)
        for i in o["i"].unique().tolist():
            j = torch.nonzero(o["i"] == i)[:, 0]
            o["back"][j] = s._thrown(scene.pose[i], o["Y"][j], o["n"][j])
        s._solve(o, 400, quiet, first=False, use=~new)
        with_ = s._told_new(o, new)
        say(f"pictures kept back are told {100 * without:.2f} % off without what the walls throw back, {100 * with_:.2f} % with it")
        if with_ >= without:
            s._state(plain)
            s.patches = None
        s._solve(o, 400, say, first=False)
        s._thrown_maps(scene)
        if float((s.lamp - was).norm()) > 0.006:
            s._shadows(scene)
        s.even, s.even_sure = s.colours(scene, film)
        s._believe(scene, film)
        s._balance()
        s._light_maps(scene, film)
        s._kept = None
        return s

    def _state(self, was=None):
        """What `_solve` finds, to keep, or set to what was kept."""
        names = ("lamp", "beam", "gain", "round_", "bend", "gamma", "back")
        if was is None:
            return {a: getattr(self, a).clone() for a in names}
        for a, b in was.items():
            setattr(self, a, b.clone())

    @torch.no_grad()
    def _told_new(self, o, new):
        """How far off the numbers of the sights `new`, of pictures that had no say, are told from the others' colours, mean, a miss over 20 % counting as that."""
        w = (~new).float()
        for _ in range(3):
            e = (torch.exp(self.told(o, w, True)[0]) - 1).abs().mean(1)
            w = ~new / (1 + (e / 0.08) ** 2) ** 2
        g, r, own = self.gain, self.round_, torch.zeros(len(self.gain), dtype=torch.bool, device=self.device)
        own[o["i"][new]] = True
        self.gain, self.round_ = torch.where(own, g[~own].median(), g), torch.where(own, r[~own].median(), r)
        e = (torch.exp(self.told(o, w)[0]) - 1).abs().mean(1)
        self.gain, self.round_ = g, r
        known = torch.bincount(o["k"][~new], minlength=int(o["k"].max()) + 1)[o["k"]] >= 4
        return float(e[new & known].clamp(max=0.2).mean())

    @torch.no_grad()
    def sights(self, scene, film, P, N, rough=0.03, least=6):
        """The places P as the pictures show them where they are plain, neither stained nor burnt out: i (picture), k (place), Y, n (before the camera), x (numbers), uv (0..1 over the
        picture)."""
        dev, out = self.device, []
        P, N = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (P, N))
        wide = lambda px: int(round(px * film.w / 720)) | 1
        for i in range(len(scene)):
            x = ((torch.from_numpy(film.rgb[i]).to(dev).float() - 16) / 219).permute(2, 0, 1)
            m, m2 = blur(x, wide(7)), blur(x * x, wide(7))
            uneven = (m2 - m * m).clamp(min=0).sqrt().mean(0)
            bad = widest(torch.from_numpy(film.bad[i]).to(dev).float(), wide(5)) > 0
            bad |= widest(torch.from_numpy(film.top[i]).to(dev).float(), wide(5)) > 16 + 219 * TOP
            k, Y, n, u, v, _ = self.visible(scene, film, i, P, N)
            a, b = u.round().long(), v.round().long()
            ok = ~bad[b, a] & (uneven[b, a] < rough) & (m[:, b, a].amin(0) > 0.02)
            k, Y, n, a, b = k[ok], Y[ok], n[ok], a[ok], b[ok]
            out.append((torch.full_like(k, i), k, Y, n, blur(x, wide(5))[:, b, a].T, torch.stack([a / (film.w - 1), b / (film.h - 1)], 1)))
        o = dict(zip(("i", "k", "Y", "n", "x", "uv"), (torch.cat(a) for a in zip(*out))))
        enough = torch.bincount(o["k"], minlength=len(P))[o["k"]] >= least
        return {a: b[enough] for a, b in o.items()} | {"seen": torch.ones(int(enough.sum()), device=dev)}

    @torch.no_grad()
    def visible(self, scene, film, i, P, N, close=(0.025, 0.012), steep=0.15):
        """Which of the places P picture i shows, by its own depth, away from the edges of nearer things: k, Y, n, u, v (px of the film), cosine to the eye."""
        dev = self.device
        pose = torch.as_tensor(scene.pose[i], dtype=torch.float32, device=dev)
        d, Kd = scene.depth(i)
        d = torch.from_numpy(np.ascontiguousarray(d)).to(dev)
        z = P @ pose[2, :3] + pose[2, 3]
        k = torch.nonzero(z > 0.15)[:, 0]
        Y = P[k] @ pose[:3, :3].T + pose[:3, 3]
        q = Y[:, :2] / Y[:, 2:]
        u, v = q[:, 0] * film.K[0, 0] + film.K[0, 2], q[:, 1] * film.K[1, 1] + film.K[1, 2]
        a, b = (q[:, 0] * Kd[0, 0] + Kd[0, 2]).round().long(), (q[:, 1] * Kd[1, 1] + Kd[1, 2]).round().long()
        ok = (u > 4) & (v > 4) & (u < film.w - 5) & (v < film.h - 5) & (a > 0) & (b > 0) & (a < d.shape[1] - 1) & (b < d.shape[0] - 1)
        k, Y, u, v, a, b = (t[ok] for t in (k, Y, u, v, a, b))
        n = N[k] @ pose[:3, :3].T
        c = -(n * Y).sum(1) / Y.norm(dim=1)
        least = -widest(-torch.where(d > 0, d, 99.0), 3)
        z = Y[:, 2]
        ok = ((d[b, a] - z).abs() < close[0] + close[1] * z) & (least[b, a] > z - 2.5 * (close[0] + close[1] * z)) & (c > steep)
        return tuple(t[ok] for t in (k, Y, n, u, v, c))

    def _light(self, o):
        """ln of the light on each sight."""
        back = torch.exp(self.back) * o["back"] if self.patches is not None else 0
        return torch.log(o["seen"] * self.direct(o["Y"], o["n"]) + back + torch.exp(self.round_[o["i"]])) + self.gain[o["i"]]

    @torch.no_grad()
    def _patches(self, P, N, k, colour, size=0.12):
        """The room's surfaces as patches of `size` m: place, normal, area, how much of the light they throw back. P, N: the whole cloud; colour (m,): the light that places k of it give
        back, of what falls on them."""
        P, N = (torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in (P, N))
        side = N.abs().argmax(1)
        key = torch.floor((P - P.amin(0)) / size).long()
        key = ((key[:, 0] * 4096 + key[:, 1]) * 4096 + key[:, 2]) * 6 + side * 2 + (N.gather(1, side[:, None])[:, 0] > 0)
        _, of = torch.unique(key, return_inverse=True)
        n = int(of.max()) + 1
        many = torch.zeros(n, device=self.device).index_add_(0, of, torch.ones(len(P), device=self.device))
        mean = lambda a: torch.zeros(n, 3, device=self.device).index_add_(0, of, a) / many[:, None]
        c, w = torch.zeros(n, device=self.device).index_add_(0, of[k], colour), torch.zeros(n, device=self.device).index_add_(0, of[k], torch.ones_like(colour))
        white = colour.quantile(0.9)
        c = torch.where(w > 0, c / w.clamp(min=1), colour.median()) / white * 0.8  # the walls are white
        some = many > 20
        return mean(P)[some], F.normalize(mean(N), dim=1)[some], (many * 0.005**2)[some].clamp(max=1.5 * size**2), c.clamp(0.02, 0.9)[some], size

    @torch.no_grad()
    def _thrown(self, pose, Y, n):
        """What the patches, lit by the lamp of a camera at `pose`, throw on surfaces at Y (m, 3), normal n, before it: in the measure of `direct`. What stands between them is not asked. A
        small gain: pictures that had no say were told 4.5 % off instead of 4.8, and 5.2 instead of 5.3, on two walks. In a made-up room that has no such light it was still found, by 0.04 %:
        chance, and harmless there."""
        P, N, area, c, size = self.patches
        R, t = (torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in (pose[:3, :3], pose[:3, 3]))
        P, N = P @ R.T + t, N @ R.T
        lit = self.direct(P, N) * (P[:, 2] > 0.05)  # what is behind the phone gets none
        k = lit * c * area > 1e-7
        P, N, B, out = P[k], N[k], (lit * c * area)[k] / np.pi, []
        for y, m in zip(Y.split(4096), n.split(4096)):
            d = P[None] - y[:, None]
            r2 = (d**2).sum(-1)
            out.append((B * (d * m[:, None]).sum(-1).clamp(min=0) * -(d * N[None]).sum(-1).clamp(max=0) / (r2 * (r2 + 0.25 * size**2))).sum(1))
        return torch.cat(out)

    @torch.no_grad()
    def _thrown_map(self, z, K, pose, n=None):
        """The same for a depth map (h, w), smooth."""
        h, w = z.shape
        v, u = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing="ij")
        Y = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(z)], -1).float() * z.clamp(min=0.1)[..., None]
        n = normals(Y) if n is None else n
        n = torch.where((n * Y).sum(-1, keepdim=True) > 0, -n, n)
        a = self._thrown(pose, Y.reshape(-1, 3), n.reshape(-1, 3)).reshape(h, w)
        there = (z > 0).float()
        return blur((a * there)[None], 5)[0] / blur(there[None], 5)[0].clamp(min=0.05)

    @torch.no_grad()
    def _surfaces(self, o, P, N, k):
        """The patches that throw light back, with the colours of the places k of the cloud as they are found by now."""
        w = torch.ones(len(o["i"]), device=self.device)
        for _ in range(3):
            e, c = self.told(o, w)
            w = 1 / (1 + (e.abs().mean(1) / 0.08) ** 2) ** 2
        C = torch.full((len(k),), float("nan"), device=self.device)
        C[o["k"]] = torch.exp(c.mean(1))
        some = torch.nonzero(C.isfinite())[:, 0]
        self.patches, self.back = self._patches(P, N, k[some], C[some]), torch.tensor(0.0, device=self.device)

    @torch.no_grad()
    def _thrown_maps(self, scene):
        self.thrown = []
        for i in range(len(scene) if self.patches is not None else 0):
            z, K = scene.depth(i)
            z = torch.from_numpy(np.ascontiguousarray(z)).to(self.device)
            self.thrown.append((torch.exp(self.back) * self._thrown_map(z, K, scene.pose[i], planes(z, K)[1].permute(1, 2, 0))).half().cpu())

        if self.thrown:
            self.usual = float(torch.cat([x.float().reshape(-1)[::97] for x in self.thrown]).median())

    def _thrown_at(self, i, q):
        if not getattr(self, "thrown", None):
            return torch.zeros(len(q), device=self.device)
        K = self.Kd[i]
        return sample(self.thrown[i].to(self.device).float()[None], q[:, 0] * K[0, 0] + K[0, 2], q[:, 1] * K[1, 1] + K[1, 2])[:, 0]

    def told(self, o, w, alone=False):
        """ln number told for each sight (n, 3), less that of the film, the place's colour being the mean of its sights with weights w; `alone`: of its other sights."""
        T = self.curve()
        y, slope = self._open(o["x"], T)
        s, W, n = self._light(o)[:, None], w[:, None] * slope.detach() ** 2, int(o["k"].max()) + 1
        add = lambda a: torch.zeros(n, a.shape[1], device=a.device).index_add(0, o["k"], a)
        A, B = add(W * (y - s))[o["k"]], add(W)[o["k"]]
        c = (A - W * (y - s)) / (B - W).clamp(min=1e-9) if alone else A / B.clamp(min=1e-9)
        return self._close((c + s).clamp(max=0), T) - torch.log(o["x"].clamp(min=0.005)), c

    def _solve(self, o, steps, say, first=True, use=None):
        """The model fitted to the sights `o` (those of `use`), robustly, by the number of green. `first`: from nothing, with a gain and an all-round light for each picture, so that nothing
        holds the lamp back. Then one lamp, one exposure, one room: what a picture is given of its own tells the known places no better, and new pictures up to three times worse."""
        steady, one = (0.03, 1e-3) if first else (30.0, 1.0)
        free = [self.lamp, self.beam, self.gain, self.round_, self.bend, self.gamma] + [self.back] * (self.patches is not None)
        for p in free:
            p.requires_grad_(True)
        speed = (0.004, 0.02, 0.02, 0.02, 0.02, 0.02, 0.03)
        opt = torch.optim.Adam([dict(params=[p], lr=lr * (1 if first else 0.4)) for p, lr in zip(free, speed)])
        go = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.2)
        use = torch.ones(len(o["i"]), device=self.device) if use is None else use.float()
        some = torch.nonzero((use > 0) & (o["k"] % max(1, round(float(use.sum()) / 300_000)) == 0))[:, 0]  # whole places
        o, use = {a: b[some] for a, b in o.items()}, use[some]
        o["x"] = o["x"][:, 1:2]  # green tells the light as well as all three
        w, was = use, self.lamp.clone()
        bent = lambda a: ((a[2:] - 2 * a[1:-1] + a[:-2]) ** 2).mean()
        for t in range(steps):
            e, _ = self.told(o, w)
            off = e.detach().abs().mean(1)
            near = max(float((off[:200_000] * (w[:200_000] > 0)).median()) * 4, 0.012, 0.3 * (1 - 2 * t / steps) if first else 0)
            w = use / (1 + (off / near) ** 2) ** 2
            g, r = self.gain, self.round_
            loss = (w[:, None] * e**2).sum() / use.sum() / 3 / near**2 + 1e-2 * bent(self.bend) + 3e-2 * (bent(self.beam[0, 0]) + bent(self.beam[0, 0].T))
            loss = loss + steady * (g**2).mean() + g.mean() ** 2 + one * ((r - r.mean()) ** 2).mean()
            loss = loss + 3e-3 * (self.beam**2).mean() + self.beam[0, 0, 3:6, 4:7].mean() ** 2 + 2e-3 * (self.lamp[2] / 0.02) ** 2  # the lamp stands beside the lens
            if not first:  # what the walls throw back could else be told by a lamp a little further off
                loss = loss + 2e-3 * (((self.lamp - was) / 0.004) ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            go.step()
        for p in free:
            p.requires_grad_(False)
        place, all_round = [round(1000 * v) for v in self.lamp.tolist()], float(torch.exp(self.round_).median())
        say(f"the lamp stands {place} mm from the lens; from all round comes {all_round:.3f} (median); the gain differs by {float(self.gain.std()):.3f}")

    @torch.no_grad()
    def _shadows(self, scene):
        """Of each picture, at the size of its depth: the part of the lamp each pixel sees."""
        self.shades, self.Kd, grid = [], [], scene.cubes(self.device)
        for i in range(len(scene)):
            z, K = scene.depth(i)
            z = torch.from_numpy(np.ascontiguousarray(z)).to(self.device)
            self.shades.append((shade(z, torch.as_tensor(K, dtype=torch.float32, device=self.device), self.lamp, grid, scene.pose[i]) * 255).byte().cpu())
            self.Kd.append(K)

    def _shade_at(self, i, q, spread=0):
        """The part of the lamp seen in picture i along rays q (n, 2) (x / z, y / z); `spread`: with the least and the most round about."""
        a, K = self.shades[i].to(self.device).float() / 255, self.Kd[i]
        u, v = q[:, 0] * K[0, 0] + K[0, 2], q[:, 1] * K[1, 1] + K[1, 2]
        s = sample(a[None], u, v)[:, 0]
        return (s, -sample(widest(-a, spread)[None], u, v)[:, 0], sample(widest(a, spread)[None], u, v)[:, 0]) if spread else s

    @torch.no_grad()
    def _seen(self, o):
        s, sure = torch.ones(len(o["i"]), device=self.device), torch.ones(len(o["i"]), dtype=torch.bool, device=self.device)
        for i in range(len(self.shades)):
            k = torch.nonzero(o["i"] == i)[:, 0]
            if len(k):
                a, lo, hi = self._shade_at(i, o["Y"][k, :2] / o["Y"][k, 2:], 5)
                s[k], sure[k] = a, hi - lo < 0.05
        return s, sure

    # what others ask
    def opened(self, film):
        """The film's bytes (..., 3), RGB, as opened numbers: 1 at the film's white."""
        y, _ = self._open(((film.float() - 16) / 219).clamp(0, 1), self.curve())
        return torch.exp(y / POWER)

    def closed(self, opened):
        """The inverse: the film's numbers, (byte - 16) / 219, for opened ones (..., 3); what is over the film's white is 1."""
        return torch.exp(self._close(POWER * torch.log(opened.clamp(min=1e-3)).clamp(max=0), self.curve()))

    @torch.no_grad()
    def _balance(self, wall=0.8, tint=0.25):
        """What is white: of the brighter half of the room's surfaces the hue that comes most often, so the walls'. It is drawn at `wall`, and only `tint` of its hue is left, the lamps being
        greenish and nothing telling them from the paint; no colour is moved against another by more than a third."""
        C = self.even[self.even_sure > 0.5]
        b = C.mean(1)
        C = C[(b > b[:2_000_000].median()) & (b < 3 * b[:2_000_000].median())]
        hue = torch.log(C.clamp(min=1e-3)) - torch.log(C.mean(1, keepdim=True).clamp(min=1e-3))
        at = ((hue[:, [0, 2]] + 0.8) / 0.04).long().clamp(0, 39)
        many = torch.bincount(at[:, 0] * 40 + at[:, 1], minlength=1600)
        top = int(blur(many.reshape(1, 40, 40).float(), 3)[0].argmax())
        c = C[((at - torch.tensor([top // 40, top % 40], device=self.device)).abs() <= 1).all(1)].median(0)[0]
        g = c / c.mean()
        self.white = c / wall / g**tint
        self.white = self.white.mean() * (self.white / self.white.mean()).clamp(0.75, 1.33)
        self.even = self.even / self.white

    def even_light(self, i, Y, n, seen=1.0, back=0.0):
        """What the opened even colour is multiplied by, at places before picture i's camera."""
        gain, all_round = (self.gain[i], self.round_[i]) if i is not None else (self.gain.median(), self.round_.median())
        return torch.exp((torch.log(seen * self.direct(Y, n) + back + torch.exp(all_round)) + gain) / POWER)

    @torch.no_grad()
    def _each(self, scene, film, P, N):
        """Of every picture its sights of the places: i, k, opened film, light if nothing stood in the lamp's way, the light from all round's part of that, the part of the lamp seen by the
        geometry (and least, most round about), weight by how straight and near; and where on the film. Looked for once, then kept beside the card."""
        if getattr(self, "_kept", None) and len(self._kept) == len(scene) and self._kept_of == len(P):
            for i, *a in self._kept:
                k, x, straight, all_round, seen, lo, hi, w, u, v = (b.to(self.device) for b in a)
                yield i, k.long(), x.float(), straight, all_round, (seen, lo, hi), w, u, v
            return
        T, kept = self.curve(), []
        for i in range(len(scene)):
            k, Y, n, u, v, c = self.visible(scene, film, i, P, N)
            x = ((torch.from_numpy(film.rgb[i]).to(self.device).float() - 16) / 219).permute(2, 0, 1)
            off = torch.from_numpy(film.bad[i] | (film.top[i] > 16 + 219 * TOP)).to(self.device).float()
            ok = sample(widest(off, 3)[None], u, v)[:, 0] == 0
            k, Y, n, u, v, c = (a[ok] for a in (k, Y, n, u, v, c))
            film_ = torch.exp(self._open(sample(x, u, v).clamp(0.005, 1), T)[0])  # light
            straight, all_round = self.direct(Y, n) * torch.exp(self.gain[i]), (self._thrown_at(i, Y[:, :2] / Y[:, 2:]) + torch.exp(self.round_[i])) * torch.exp(self.gain[i])
            sound = ~(film.bad[i] | (film.top[i] > 16 + 219 * TOP))
            sound[[0, -1]], sound[:, [0, -1]] = False, False
            far = torch.from_numpy(cv2.distanceTransform(sound.astype(np.uint8), cv2.DIST_L2, 3) / (FADE * film.w)).to(self.device).float()  # where its say ends at once there is a seam
            shade_, w = self._shade_at(i, Y[:, :2] / Y[:, 2:], 3), c / Y[:, 2].clamp(min=0.4) ** 2 * sample(far[None].clamp(0.02, 1), u, v)[:, 0]
            kept.append((i, *(a.cpu() for a in (k.int(), film_.half(), straight, all_round, *shade_, w, u, v))))
            yield i, k, film_, straight, all_round, shade_, w, u, v
        self._kept, self._kept_of = kept, len(P)

    @torch.no_grad()
    def colours(self, scene, film):
        """The even colours of the cloud's points, the mean of the pictures that see them, near, straight and unspoilt ones counting most and what disagrees left out, and how sure each is,
        0..1. Twice each picture is also asked for the smooth part of what it is still off by, a field over it (self.rest), and that is taken out: else its borders are seen
        on the walls. Where no picture tells, today's colour in the light of those round it."""
        P, N = self.cloud(scene)
        self.rest, C = torch.zeros(len(scene), 7, 9, device=self.device), None
        for again in (0, 1, 2):
            for _ in range(1 if again else 3):
                A, S, lit = torch.zeros(len(P), 3, device=self.device), torch.zeros(len(P), device=self.device), torch.zeros(len(P), device=self.device)
                for i, k, x, straight, all_round, (seen, lo, _), w, u, v in self._each(scene, film, P, N):
                    o = (x / (seen * straight + all_round)[:, None]) ** (1 / POWER) / torch.exp(self._rest_at(i, u / (film.w - 1), v / (film.h - 1)))[:, None]
                    w = w * torch.where(lo > 0.95, 1.0, 0.01)
                    if C is not None:
                        w = w / (1 + ((o - C[k]).abs().mean(1) / (0.08 * C[k].mean(1) + 0.01)) ** 2) ** 2
                    lit.index_add_(0, k, w * (lo > 0.95))
                    w = w / (1 + (DIM**POWER / x.amin(1).clamp(min=1e-6)) ** (2 / POWER))  # the best lit tell the hue
                    A.index_add_(0, k, w[:, None] * o), S.index_add_(0, k, w)
                C = A / S.clamp(min=1e-12)[:, None]
            if again < 2:
                self._ask_rest(scene, film, P, N, C, (lit / 0.3).clamp(0, 1))
        sure = (lit / 0.3).clamp(0, 1) * self.firm  # what is only seen in shadow is not known: the least mistake in a shadow is a large one in the colour
        return self._filled(P, C, sure, scene.cloud()[2]), sure

    def _rest_at(self, i, a, b):
        """ln of what picture i is off by as a whole, at a, b (0..1 over the picture)."""
        if i is None or getattr(self, "rest", None) is None:
            return torch.zeros_like(a)
        return F.grid_sample(self.rest[i][None, None], torch.stack([a * 2 - 1, b * 2 - 1], -1)[None, None].float(), mode="bicubic", align_corners=True, padding_mode="border")[0, 0, 0]

    def _ask_rest(self, scene, film, P, N, C, sure, h=36, w=48):
        """The smooth field over each picture, 7 x 9 knots, ln of opened numbers, that brings it to the common colours; about 1 %. On how even white walls come out it does nothing beyond
        chance (0.98 % with it, 1.03 without, the worst tenth 8.8 both). It is here so that the light agrees with each picture a splat learns from; whether that helps the splat was not
        measured."""
        dev, one = self.device, lambda n: torch.eye(n, device=self.device)
        b, a = torch.meshgrid(torch.linspace(-1, 1, h, device=dev), torch.linspace(-1, 1, w, device=dev), indexing="ij")
        B = F.grid_sample(one(63).reshape(63, 1, 7, 9), torch.stack([a, b], -1)[None].expand(63, -1, -1, -1), mode="bicubic", align_corners=True, padding_mode="border").reshape(63, -1).T
        bent = lambda n: one(n)[2:] - 2 * one(n)[1:-1] + one(n)[:-2]
        rough = torch.cat([torch.kron(bent(7), one(9)), torch.kron(one(7), bent(9))])
        hold = 3 * rough.T @ rough + one(63)  # measured in cells that tell: what only a few of them say is not carried far
        for i, k, x, straight, all_round, (seen, lo, _), _, u, v in self._each(scene, film, P, N):
            a, b = u / (film.w - 1), v / (film.h - 1)
            e = torch.log((x / (seen * straight + all_round)[:, None]).clamp(min=1e-6)).mean(1) / POWER - torch.log(C[k].clamp(min=1e-3)).mean(1) - self._rest_at(i, a, b)
            g = sure[k] * (lo > 0.95) / (1 + (e / 0.05) ** 2) ** 2
            at = (b * (h - 1)).round().long() * w + (a * (w - 1)).round().long()
            n, m, many = (torch.zeros(h * w, device=dev).index_add_(0, at, y) for y in (g, g * e, torch.ones_like(g)))
            say = (n / 10).clamp(max=1) * n / many.clamp(min=1)
            self.rest[i] += torch.linalg.solve((B * say[:, None]).T @ B + hold, B.T @ (say * m / n.clamp(min=1e-6))).reshape(7, 9)
        self.rest -= self.rest.mean()

    def _filled(self, P, C, sure, today):
        """What no picture tells well: today's colour, made as bright as the sure ones about it say."""
        from scipy.spatial import cKDTree
        old = torch.exp(self._open(((torch.as_tensor(np.asarray(today), device=self.device).float() - 16) / 219).clamp(0.005, 1), self.curve())[0] / POWER)
        good, poor = torch.nonzero(sure > 0.6)[:, 0], torch.nonzero(sure < 1)[:, 0]
        if not len(poor) or len(good) < 100:
            return C
        good = good[torch.as_tensor(np.random.default_rng(0).permutation(len(good))[:300_000], device=self.device)]
        more = torch.log(C[good].clamp(min=1e-3) / old[good].clamp(min=1e-3)).clamp(-1.5, 1.5).cpu().numpy()
        _, k = cKDTree(P[good].cpu().numpy()).query(P[poor].cpu().numpy(), 6, workers=-1)
        told, s, C = old[poor] * torch.exp(torch.as_tensor(np.median(more[k], 1), device=self.device).float()), sure[poor][:, None], C.clone()
        C[poor] = s * C[poor] + (1 - s) * told
        return C

    @torch.no_grad()
    def _believe(self, scene, film):
        """How far each picture's light is to be believed, at half the film's size, bytes: not where the laser stains it, where it is burnt out, at a shadow's edge, or where the film is
        plainly darker or brighter than told by the room's even colours C over a patch: a shadow that the geometry missed, a gloss, a glow, a thing that moved."""
        P, N = self.cloud(scene)
        h, w = film.h // 2, film.w // 2
        self.trust, C, sure = [None] * len(scene), self.even, self.even_sure
        for i, k, x, straight, all_round, (seen, lo, hi), _, u, v in self._each(scene, film, P, N):
            off = torch.log(((x + 2e-3) / (C[k] ** POWER * (seen * straight + all_round)[:, None] + 2e-3))).mean(1).clamp(-2, 2) - POWER * self._rest_at(i, u / (film.w - 1), v / (film.h - 1))
            near = lambda a, r: blur(a[None], r)[0]
            at = (v / 2).long().clamp(max=h - 1) * w + (u / 2).long().clamp(max=w - 1)
            g = sure[k] * (lo > 0.95)
            A, S = (torch.zeros(h * w, device=self.device).index_add_(0, at, a).reshape(h, w) for a in (g * off, g))
            r = int(round(9 * w / 360)) | 1
            m = near(A, r) / near(S, r).clamp(min=1e-3) * (near(S, r) > 0.05)
            told = 1 / (1 + (m.abs() / 0.18) ** 4)
            q = self._rays(w, h, film)
            _, lo, hi = self._shade_at(i, q, 3)
            edge = 1 - 0.95 * ((hi - lo) > 0.05).float() - 0.3 * (hi < 0.5).float()
            bad = torch.from_numpy(film.bad[i] | (film.top[i] > 16 + 219 * TOP)).to(self.device).float()
            bad = widest(F.interpolate(bad[None, None], (h, w), mode="area")[0, 0], 3) > 0
            self.trust[i] = (255 * told * edge.reshape(h, w) * ~bad).byte().cpu()

    def _rays(self, w, h, film):
        """x / z, y / z of the pixels of a w x h picture that covers the film."""
        v, u = torch.meshgrid((torch.arange(h, device=self.device) + 0.5) * film.h / h - 0.5, (torch.arange(w, device=self.device) + 0.5) * film.w / w - 0.5, indexing="ij")
        return torch.stack([(u.reshape(-1) - film.K[0, 2]) / film.K[0, 0], (v.reshape(-1) - film.K[1, 2]) / film.K[1, 1]], 1).float()

    @torch.no_grad()
    def _drawn(self, pose, K, w, h, size=0.004):
        """The room's surface as a camera sees it, its cloud drawn as discs: depth, normal before the camera, how much is there."""
        from gsplat import rasterization
        dev = self.device
        z = torch.tensor([0, 0, 1.0], device=dev).expand(len(self.place), 3)
        q = torch.cat([1 + (z * self.normal).sum(1, keepdim=True), torch.linalg.cross(z, self.normal)], 1)
        q[q[:, 0] < 1e-4] = torch.tensor([0, 1.0, 0, 0], device=dev)
        V, k = torch.as_tensor(pose, dtype=torch.float32, device=dev), torch.as_tensor(K, dtype=torch.float32, device=dev).clone()
        k[:2, 2] += 0.5
        wide = torch.clamp((self.place @ V[2, :3] + V[2, 3]) / k[0, 0] * 0.7, min=size)  # nothing falls between two pixels
        disc, solid = torch.stack([wide, wide, wide / 5], 1), torch.full((len(q),), 0.95, device=dev)
        o, a, _ = rasterization(self.place, F.normalize(q, dim=1), disc, solid, self.normal @ V[:3, :3].T, V[None], k[None], w, h, near_plane=0.05, render_mode="RGB+ED")
        return o[0, ..., 3], F.normalize(o[0, ..., :3], dim=-1), a[0, ..., 0]

    @torch.no_grad()
    def _surface(self, pose, K, w, h, own=None):
        """Depth and normal of what stands before a camera (h, w): the room's surface, which is smooth; where `own`, the picture's own depth there and its normals, tells of something else,
        that: things too thin for the room."""
        z, n, a = self._drawn(pose, K, w, h)
        if own is None:
            return z, n, a > 0.8
        own, m = own
        room = (a > 0.8) & ((own <= 0) | ((z - own).abs() < 0.04 + 0.03 * z))
        slant = -(F.normalize(m, dim=-1) * self._ray(K, w, h)).sum(-1)
        return torch.where(room, z, own), torch.where(room[..., None], n, m), (room | (own > 0)) & (room | (slant > 0.15))  # a coarse depth map does not tell the light on what is seen at a slant

    def _own(self, scene, i, q):
        """The picture's own depth and its normals along rays q (n, 2). Its map is coarse: enlarged as it is, each step of it would face the camera and the slant be lost."""
        d, k = scene.depth(i)
        z, n = planes(torch.from_numpy(np.ascontiguousarray(d)).to(self.device), k)
        d = torch.from_numpy(np.ascontiguousarray(d)).to(self.device)
        a, b = q[:, 0] * k[0, 0] + k[0, 2], q[:, 1] * k[1, 1] + k[1, 2]
        near, soft = sample(d[None], a, b, "nearest")[:, 0], sample(z[None], a, b)[:, 0]
        m, flat = F.normalize(sample(n, a, b), dim=1), sample(n, a, b, "nearest")
        same = (m * flat).sum(1, keepdim=True) > 0.9
        return torch.where((near - soft).abs() < 0.03 * near, soft, near), torch.where(same, m, flat)

    def _ray(self, K, w, h):
        v, u = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing="ij")
        return F.normalize(torch.stack([(u - float(K[0, 2])) / float(K[0, 0]), (v - float(K[1, 2])) / float(K[1, 1]), torch.ones_like(u)], -1).float(), dim=-1)

    @torch.no_grad()
    def _light_maps(self, scene, film):
        """ln of the light over every picture, at half the film's size, on the surface that is there, and that surface's depth: what `on` answers from."""
        self.place = self.cloud(scene)[0]
        h, w = film.h // 2, film.w // 2
        K = np.array([[film.K[0, 0] * w / film.w, 0, (film.K[0, 2] + 0.5) * w / film.w - 0.5], [0, film.K[1, 1] * h / film.h, (film.K[1, 2] + 0.5) * h / film.h - 0.5], [0, 0, 1.0]])
        self.K_map, self.ln, self.deep, q = K, [], [], self._rays(w, h, film)
        b, a = torch.meshgrid((torch.arange(h, device=self.device) + 0.5) / h, (torch.arange(w, device=self.device) + 0.5) / w, indexing="ij")
        for i in range(len(scene)):
            d, m = self._own(scene, i, q)
            z, n, there = self._surface(scene.pose[i], K, w, h, (d.reshape(h, w), m.reshape(h, w, 3)))
            Y = torch.cat([q, torch.ones_like(q[:, :1])], 1).reshape(h, w, 3) * z.clamp(min=0.1)[..., None]
            E = self.even_light(i, Y, n, self._shade_at(i, q).reshape(h, w), self._thrown_at(i, q).reshape(h, w)) * torch.exp(self._rest_at(i, a.reshape(-1), b.reshape(-1))).reshape(h, w)
            self.ln.append(torch.log(E).half().cpu()), self.deep.append(z.half().cpu())
            self.trust[i] = torch.where(there.cpu(), self.trust[i], self.trust[i] // 8)

    @torch.no_grad()
    def on(self, i, z=None, n=None, K=None, pose=None):
        """The light in picture i (its place in the scene, not its number). -> E (h, w, 3), opened(film) = even * E before clipping; trust (h, w), 0..1. K is that of a picture of the size of
        z. How far and how slanted a surface is, the finished room tells, not z: what floats before a wall would else be lit as if it hung there, and learned darker. z (h, w), m, only
        chooses, at an edge, which of the surfaces beside each other is meant; None: a picture of half the film's size, none chosen. i None: a picture that the light was not found from. A
        typical picture's gain and all-round light, on the room's surface as `pose` (4, 4), world to camera, sees it, on z (with n, or told from it) where the room has none or no pose is
        given; trust is then low only at the edges of shadows."""
        dev = self.device
        if i is None:
            return self._on_other(z.to(dev).float(), n, K, pose)
        L, D, t = self.ln[i].to(dev).float(), self.deep[i].to(dev).float(), self.trust[i].to(dev).float() / 255
        if z is None:
            return torch.exp(L)[..., None] * self.white, t * (D > 0)
        h, w = z.shape
        K, z = torch.as_tensor(K if K is not None else self.K * torch.tensor([[w / self.w], [h / self.h], [1.0]], device=dev), dtype=torch.float32, device=dev), z.to(dev).float()
        v, u = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
        k = self.K_map
        a, b = ((u - K[0, 2]) / K[0, 0] * k[0, 0] + k[0, 2]).reshape(-1), ((v - K[1, 2]) / K[1, 1] * k[1, 1] + k[1, 2]).reshape(-1)
        A, B, d = a.floor(), b.floor(), z.reshape(-1)
        S = W = 0.0
        for x in (0, 1):
            for y in (0, 1):
                j = (B + y).long().clamp(0, L.shape[0] - 1) * L.shape[1] + (A + x).long().clamp(0, L.shape[1] - 1)
                e = D.reshape(-1)[j]
                m = (1 - (a - A - x).abs()).clamp(min=1e-3) * (1 - (b - B - y).abs()).clamp(min=1e-3) * (torch.exp(-0.5 * ((e - d) / (0.02 + 0.015 * d)) ** 2) + 1e-4) * ((e > 0) + 1e-6)
                S, W = S + m * L.reshape(-1)[j], W + m
        inside = (a > -0.5) & (b > -0.5) & (a < L.shape[1] - 0.5) & (b < L.shape[0] - 0.5)
        return torch.exp((S / W).reshape(h, w))[..., None] * self.white, (sample(t[None], a, b)[:, 0] * inside).reshape(h, w) * (z > 0)

    def _on_other(self, z, n, K, pose):
        h, w = z.shape
        K = torch.as_tensor(K if K is not None else self.K * torch.tensor([[w / self.w], [h / self.h], [1.0]], device=self.device), dtype=torch.float32, device=self.device)
        v, u = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing="ij")
        ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(z)], -1).float()
        n = normals(ray * z.clamp(min=0.1)[..., None]) if n is None else F.normalize(n.to(self.device).float(), dim=-1)
        n = torch.where((n * ray).sum(-1, keepdim=True) > 0, -n, n)
        if pose is not None:
            deep, m, there = self._surface(pose, K, w, h)
            z, n = torch.where(there, deep, z), torch.where(there[..., None], m, n)
        s = max(1, round(w / 250))  # as the shadows of the others, on a small map
        small, k = z[::s, ::s].contiguous(), torch.diag(torch.tensor([1 / s, 1 / s, 1.0], device=self.device)) @ K
        a = shade(small, k, self.lamp)
        for _ in range(2):  # a drawn depth is rough, and every rough spot would throw a shadow: only what is dark over a patch counts
            a = blur(a[None], 2 * max(1, small.shape[1] // 90) + 1)[0]
        a = ((a - 0.3) / 0.3).clamp(0, 1)
        large = lambda x, how: F.interpolate(x[None, None], (h, w), mode=how)[0, 0]
        back = 0.0
        if self.patches is not None and pose is not None:
            back = large(torch.exp(self.back) * self._thrown_map(small, k, pose, n[::s, ::s].contiguous()), "bilinear")
        elif self.patches is not None:
            back = self.usual
        E = self.even_light(None, ray * z.clamp(min=0.1)[..., None], n, large(a, "nearest"), back)
        return E[..., None] * self.white, (1 - 0.95 * large((widest(a, 3) + widest(-a, 3) > 0.05).float(), "nearest")) * (z > 0)

    def save(self, path):
        path = Path(path)
        torch.save({k: v for k, v in self.__dict__.items() if k not in ("_kept", "_kept_of", "thrown")}, path.with_suffix(".new"))
        path.with_suffix(".new").replace(path)  # nobody reads half of it

    @classmethod
    def load(cls, path, device="cuda:0"):
        s = cls(device)
        put = lambda v: v.to(device) if torch.is_tensor(v) else tuple(put(a) for a in v) if isinstance(v, tuple) else v
        s.__dict__.update({k: put(v) for k, v in torch.load(path, map_location="cpu", weights_only=False).items() if k != "device"})
        return s
