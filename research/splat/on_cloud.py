"""A gaussian splat on top of a finished room.

    python on_cloud.py ROOM [--out FOLDER]        ROOM: what scantool's `build.py --seen` left (seen.npz, room.bin, room.json); nothing else, no COLMAP. On Windows: run_gsplat.bat on_cloud.py ROOM

The room's cloud knows where the surfaces are, so nothing is looked for in space: flat gaussians lie on the cloud, many where the pictures show detail, few and large where a wall is plain. How hard
one is held to the cloud goes by how little the pictures can tell there: on a plain wall it hardly moves, where there is much to see it may go far. What the cloud lacks, thin bars and arms, comes
from the pictures' own depths. The light that went with the phone is taken out by light.py, by the distance and slant of the ROOM, not of the splat: else every wrong depth would turn into a
colour. Each picture's place is put right by a small turn and shift. Where nobody looked there stays a hole.

Leaves in FOLDER (ROOM/splat): splat.pt; room-splat.ply for viewers (y down, the floor at 0, through the phone's curve); light.pt; splat.json; sheet.jpg (filmed, as filmed, in even
light, depth, from 30 cm aside). For others: `load`, `draw`, `as_filmed`, `settle`.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from light import Light
from scene import Scene
from start import SPACES, Album, Looks, axes, blurred, chosen, flat, looked, mended, thinned, turned

THIN = 0.12  # a gaussian's third axis, of the smaller of the other two
ACROSS = 0.006, 0.25  # m: how far a gaussian may leave the cloud across the surface, on a plain wall and where there is much to see
TILT = 0.04, 0.5  # and how far it may lean, the tangent of half the angle
PACE = 0.15  # how fast it moves on a plain wall, of the speed where there is much to see
BIG = 0.06  # m: no gaussian is larger
SPEED = dict(shift=1.5e-4, size=5e-3, turn=2e-3, alpha=2e-2, colour=2e-3, thick=5e-3)  # of learning; at the end a thirtieth of it
DOUBT = (4e-3,) * 3 + (8e-3,) * 3  # rad, m: how far a picture's place may be off
GROW = 12, 0.7, 0.08  # so often, in this part of the steps, so many of the gaussians become two
AGAIN = 0.25, 0.5, 0.85  # of the steps: when it is seen anew where the pictures may be believed, and what hangs in the air is taken out
LET_GO = 0.15  # of the steps, after which shadows and what glows are let go of
LEAST = 0.4  # a picture of which less than that agrees with the room is left out: things stood otherwise then, or its place is wrong


# ---- what others use

def draw(splat, pose, K, w, h, normals=False):
    """The room in even light: opened colours (h, w, 3), depth (h, w) m, how much is there (h, w). `pose`: world to camera; `K`: pixel centres at whole numbers."""
    pose, K = (torch.as_tensor(x, dtype=torch.float32, device=splat["means"].device) for x in (pose, K))
    c = torch.cat([splat["colours"], splat["normals"]], 1) if normals else splat["colours"]
    o, a, _ = flat(splat["means"], splat["quats"], splat["scales"], splat["opacities"], c, pose, K, w, h)
    return o[0, ..., :3], o[0, ..., -1], a[0, ..., 0], *([o[0, ..., 3:6]] if normals else [])


def as_filmed(splat, light, i, pose, K, w, h, film=None, ok=None):
    """As picture `i` of the walk would show it (None: one the light was not found from): opened numbers (h, w, 3), clipped at 1; the even colours, the depth, how much is there. `film`: the
    picture's own opened numbers, to work its gain out by, where `ok`."""
    pose, K = (torch.as_tensor(x, dtype=torch.float32, device=splat["means"].device) for x in (pose, K))
    even, z, a, n = draw(splat, pose, K, w, h, normals=True)
    E, trust = light.on(i, z, n @ pose[:3, :3].T, K, pose)
    im = even * E
    if film is not None:
        im = im * gain(im, film, trust * (a > 0.5) * (1 if ok is None else ok))
    return im.clamp(max=1), even, z, a


def load(folder, dev="cuda:0"):
    """(splat, light, the walk's poses as they were put right (n, 4, 4)) of what this script left."""
    s = torch.load(Path(folder) / "splat.pt", map_location=dev, weights_only=False)
    return {k: s[k] for k in ("means", "quats", "scales", "opacities", "colours", "normals")}, Light.load(Path(folder) / "light.pt", dev), s["poses"]


@torch.no_grad()
def settle(splat, light, pose, K, w, h, film, ok, rounds=10):
    """The place of a picture that the splat never saw, put right against the splat, which stays as it is."""
    way, K = Way(torch.as_tensor(pose)[None], splat["means"].device), torch.as_tensor(K, dtype=torch.float32, device=splat["means"].device)
    for r in range(rounds):
        im, _, z, a = as_filmed(splat, light, None, way.now(0), K, w, h, film, ok)
        way.solve(0, im, film, z, ok * (a > 0.8), K, 1.0, 3 if r < 4 else 1)
    return way.now(0)


# ---- a picture drawn against the filmed one

def gain(im, x, m):
    """The one number that brings a drawn picture nearest to a filmed one, by where both are neither burnt out nor doubted."""
    k = m[..., None] * (x < 0.93) * (im > 0.004)
    return ((x * im * k).sum() + 1e-4) / ((im * im * k).sum() + 1e-4)


def field(im, x, m, g, hold=0.15, cells=(9, 12)):
    """A gain that differs slowly over the picture (h, w, 1): what the light has not told. It is held to `g`, the picture's one gain, by `hold` of what the picture says."""
    k = m[..., None] * (x < 0.93) * (im > 0.004)
    a, b = (F.avg_pool2d(F.pad(F.adaptive_avg_pool2d((y * k).sum(-1)[None, None], cells), (1, 1, 1, 1)), 3, 1) for y in (x * im, im * im))
    r = hold * b.mean() + 1e-5
    return F.interpolate(((a + r * g) / (b + r)).clamp(0.5 * g, 2 * g), im.shape[:2], mode="bicubic", align_corners=False)[0, 0][..., None]


def ssim(x, y):
    """(h, w): how alike the brightness of two pictures (h, w, 3) is round each pixel."""
    g = torch.exp(-((torch.arange(11, device=x.device, dtype=torch.float32) - 5) ** 2) / 4.5)
    g, x, y = (g / g.sum())[None, None], x.mean(-1), y.mean(-1)
    z = torch.stack([x, y, x * x, y * y, x * y])[:, None]
    mx, my, xx, yy, xy = F.conv2d(F.conv2d(z, g[:, :, None], padding=(0, 5)), g[:, :, :, None], padding=(5, 0))[:, 0]
    return ((2 * mx * my + 1e-4) * (2 * (xy - mx * my) + 9e-4)) / ((mx**2 + my**2 + 1e-4) * (xx - mx**2 + yy - my**2 + 9e-4))


def off(im, x, m, like=0.2):
    """How far a drawn picture is from a filmed one where m counts."""
    y = torch.where(m[..., None] > 0.05, x, im.detach())
    return ((1 - like) * ((im - x).abs().mean(-1) * m).sum() + like * ((1 - ssim(im, y)) * m).sum()) / (m.sum() + 1)


def shaded(im, x, m):
    """1 where film and drawing agree over a patch, to 0 where the film is much darker (a shadow) or much brighter (it glows, it shines): what is small, as letters are, does not count."""
    r = max(3, im.shape[0] // 70)
    a, b, c = (blurred(y.permute(2, 0, 1), r).mean(0) for y in (x.clamp(0, 1) * m[..., None], im.clamp(0, 1) * m[..., None], m[..., None]))
    q = torch.log((a / c.clamp(min=1e-3) + 0.02) / (b / c.clamp(min=1e-3) + 0.02))
    return ((0.45 - q.abs()) / 0.25).clamp(0.02, 1)


# ---- what is learned

class Way:
    """The pictures' places: small turns and shifts of what the room's builder found, each solved for when its picture comes up."""

    def __init__(self, views, dev):
        self.first, self.doubt = torch.as_tensor(views, dtype=torch.float32, device=dev), torch.tensor(DOUBT, device=dev)
        self.x = torch.zeros(len(self.first), 6, device=dev)

    def now(self, i):
        x, o = self.x[i], torch.zeros((), device=self.x.device)
        A = torch.stack([o, -x[2], x[1], x[3], x[2], o, -x[0], x[4], -x[1], x[0], o, x[5], o, o, o, o]).view(4, 4)
        return torch.linalg.matrix_exp(A) @ self.first[i]

    @torch.no_grad()
    def solve(self, i, im, x, z, m, K, rate=0.7, soft=1, line=None):
        """Gauss-Newton: how the camera must turn and shift for the drawn picture, whose depth is z, to lie on the filmed one. `line`: the laser's u, v, depth and the room's normal there."""
        a, b, k = im.mean(-1), x.mean(-1), (m > 0.05).float()
        # only what is finer than a 25th of the picture: a light that is told a little wrong must not turn the camera
        wide = max(5, a.shape[1] // 50)
        much = blurred(k[None], wide)[0].clamp(min=1e-3)
        a, b = (blurred((y - blurred((y * k)[None], wide)[0] / much)[None], soft)[0] for y in (a, b))
        gx, gy = torch.zeros_like(a), torch.zeros_like(a)
        gx[:, 1:-1], gy[1:-1] = (a[:, 2:] - a[:, :-2]) / 2, (a[2:] - a[:-2]) / 2
        k = torch.nonzero((m > 0.05) & (z > 0.1) & (gx.abs() + gy.abs() > 0.004))
        if len(k) < 500:
            return
        v, u = k.unbind(1)
        gx, gy, d, e, m = gx[v, u] * K[0, 0], gy[v, u] * K[1, 1], z[v, u], (b - a)[v, u], m[v, u]
        px, py = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        gz = -(gx * px + gy * py)
        # the point (px, py, 1) d moves by turn x point + shift; the picture's number stays with the point
        J = -torch.stack([gz * py - gy, gx - gz * px, gy * px - gx * py, gx / d, gy / d, gz / d], 1)
        g = (m / (1 + (e / 0.04) ** 2))[:, None]
        A, y = (J * g).T @ J, (J * g).T @ e
        if line is not None:
            # the laser's ranges: with a surface whose normal is n the depth along a ray grows by n (turn x point + shift) / n ray; 6 mm of it weigh as 0.03 of a number, and ten columns err together
            u, v, l, n = line[:, 0], line[:, 1], line[:, 2], line[:, 3:]
            d = z[v.round().long(), u.round().long()]
            ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], 1)
            c = (n * ray).sum(1)
            ok = (c < -0.2) & (d > 0.1) & ((l - d).abs() < 0.05)
            X, n, c, e = (ray * d[:, None])[ok], n[ok], c[ok], (l - d)[ok]
            J = torch.cat([torch.linalg.cross(X, n), n], 1) / c[:, None]
            g = (2.5 / (1 + (e / 0.015) ** 2))[:, None]
            A, y = A + (J * g).T @ J, y + (J * g).T @ e
        prior = 0.1 / self.doubt**2  # as if a hundred pixels erred together, by 0.03; the pull is to where the builder had it
        d = torch.linalg.solve(A + torch.diag(prior), y - prior * self.x[i])
        self.x[i] += rate * d * min(1.0, float(1 / (d / self.doubt).abs().max().clamp(min=1e-9)))

    def told(self):
        t, s = 57.3 * self.x[:, :3].norm(dim=1), 1000 * self.x[:, 3:].norm(dim=1)
        return f"turned by {float(t.quantile(0.5)):.2f} deg (90 %: {float(t.quantile(0.9)):.2f}), shifted by {float(s.quantile(0.5)):.1f} mm ({float(s.quantile(0.9)):.1f})"


class Leaves:
    """The gaussians: each belongs to a place on the cloud and is told by how it differs from lying there flat."""

    def __init__(self, P, N, C, space, pixel, lively, guess):
        n, zero = len(P), torch.zeros(len(P), 3, device=P.device)
        self.fixed = dict(P=P, Q=turned(N), space=space, pixel=pixel, lively=lively)
        self.par = dict(shift=zero, size=torch.log(0.62 * space)[:, None].repeat(1, 2), turn=zero.clone(), alpha=torch.where(guess, -0.5, 2.0), colour=C.clone(),
                        thick=torch.full((n,), math.log(THIN), device=P.device))
        self.opt = torch.optim.Adam([dict(params=[self.par[k].requires_grad_(True)], lr=v, name=k) for k, v in SPEED.items()], eps=1e-15, fused=True)
        self.asked, self.times = torch.zeros(n, device=P.device), torch.zeros(n, device=P.device)

    def __len__(self):
        return len(self.fixed["P"])

    def shift(self, k=slice(None)):
        """How far each has gone along the surface (2) and across it (1), m. On a plain wall slowly: only the pictures' noise would move it there, and Adam steps by one length whatever the pull."""
        s, y, x = self.fixed["space"][k, None], self.fixed["lively"][k, None], self.par["shift"][k]
        along, across = 1.2 * s + 0.4 * ACROSS[1] * y * y, ACROSS[0] + (ACROSS[1] - ACROSS[0]) * y * y
        x = x * (PACE + (1 - PACE) * y)
        return torch.cat([along * torch.tanh(x[:, :2] / along), across * torch.tanh(x[:, 2:] / across)], 1)

    def plain(self):
        """As gsplat takes them. The normals look to where the pictures were taken."""
        Q, p, s = self.fixed["Q"], self.par, self.shift()
        a, b, c = axes(Q)
        # Q * (1, turn): first turned a little where it lies, then laid on the surface
        w, v, t = Q[:, :1], Q[:, 1:], p["turn"]
        q = F.normalize(torch.cat([w - (v * t).sum(1, keepdim=True), w * t + v + torch.linalg.cross(v, t)], 1), dim=1)
        size = torch.exp(p["size"])
        return dict(means=self.fixed["P"] + a * s[:, :1] + b * s[:, 1:2] + c * s[:, 2:], quats=q, scales=torch.cat([size, size.amin(1, keepdim=True) * torch.exp(p["thick"])[:, None]], 1),
                    opacities=torch.sigmoid(p["alpha"]), colours=p["colour"], normals=axes(q)[2])

    def step(self, rate):
        for g in self.opt.param_groups:
            g["lr"] = SPEED[g["name"]] * rate
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            f, p = self.fixed, self.par
            # no smaller than what a pixel saw, no larger than BIG or three times what it was laid out for
            lo, hi = torch.log(0.35 * f["pixel"])[:, None], torch.log((1.8 * f["space"]).clamp(max=BIG))[:, None]
            p["size"].copy_(p["size"].maximum(lo).minimum(hi.maximum(lo)))
            p["thick"].copy_(p["thick"].clamp(min=math.log(THIN)).minimum(math.log(THIN) * (1 - f["lively"])))
            lean = (TILT[0] + (TILT[1] - TILT[0]) * f["lively"])[:, None]
            p["turn"].copy_(torch.cat([p["turn"][:, :2].maximum(-lean).minimum(lean), p["turn"][:, 2:].clamp(-0.6, 0.6)], 1))
            p["colour"].clamp_(min=0)

    @torch.no_grad()
    def grow(self, most, share, drop=None):
        """Where the pictures pull hardest a gaussian becomes two, side by side on the same surface, at most `share` of all and `most` in all. What has faded goes, and `drop`."""
        f, p = self.fixed, self.par
        large, second = torch.exp(p["size"]).max(1)
        gone = p["alpha"] < -3.0 if drop is None else (p["alpha"] < -3.0) | drop
        may = (large > 0.9 * f["pixel"]) & (self.times > 2) & ~gone
        n = max(0, min(int(share * len(self)), most - len(self) + int(gone.sum())))
        k = torch.topk(torch.where(may, self.asked / self.times.clamp(min=1), -1), n).indices
        k = k[may[k]]
        # the longer axis as it lies now, in the surface's own two directions
        (a, b, _), t = axes(f["Q"][k]), 2 * torch.atan(p["turn"][k, 2]) + math.pi / 2 * second[k]
        d = torch.stack([torch.cos(t), torch.sin(t)], 1) * 0.55 * large[k][:, None]
        at, size, shift = self.shift(k)[:, :2], p["size"][k].clone(), p["shift"][k].clone()
        size[torch.arange(len(k)), second[k]] -= math.log(1.7)
        shift[:, :2] = 0
        both = {**{x: v[k] for x, v in f.items()}, **{x: v[k] for x, v in p.items()}, "size": size, "shift": shift, "space": torch.minimum(torch.exp(size).amax(1) / 0.62, f["space"][k])}
        new = [both | dict(P=f["P"][k] + a * (at + s * d)[:, :1] + b * (at + s * d)[:, 1:]) for s in (-1, 1)]
        keep = ~gone
        keep[k] = False
        self.fixed = {x: torch.cat([v[keep], *(q[x] for q in new)]) for x, v in f.items()}
        for g in self.opt.param_groups:
            x, old = g["name"], g["params"][0]
            now, was = torch.cat([old[keep], *(q[x] for q in new)]).requires_grad_(True), self.opt.state.pop(old, None)
            if was:  # of the new ones' past nothing is known
                self.opt.state[now] = dict(step=was["step"], **{m: torch.cat([was[m][keep], torch.zeros_like(now[int(keep.sum()):])]) for m in ("exp_avg", "exp_avg_sq")})
            g["params"][0] = p[x] = now
        self.asked, self.times = (torch.zeros(len(self), device=keep.device) for _ in range(2))


# ---- the training

class Training:
    def __init__(self, album, looks, leaves):
        self.album, self.looks, self.s, self.way = album, looks, leaves, Way(album.view, album.dev)
        self.last = np.full((len(album), 2), np.nan)  # of each picture, when it last came up: how far off the colours, mm off the laser

    def step(self, i, whole, part):
        """One picture. `part`: of all steps, how many are done."""
        s, album, f = self.s, self.album, 1 if whole else self.album.f
        (x, ok), (K, w, h), p = album.number(i, whole), album.lens(f), s.plain()
        o, a, notes = flat(p["means"], p["quats"], p["scales"], p["opacities"], p["colours"], self.way.now(i), K, w, h)
        notes["means2d"].retain_grad()
        even, z, a = o[0, ..., :3], o[0, ..., 3], a[0, ..., 0]
        with torch.no_grad():
            lit = chosen(album.lit[i].float().permute(2, 0, 1), album.deep[i].float(), z)
            im, m = even * lit[..., :3], ok * lit[..., 3]
            g = gain(im, x, m * (a > 0.5)).clamp(0.3, 3) ** 0.95  # a little nearer to one, or all would drift together
            lit = lit[..., :3] * field(im, x, m * (a > 0.5) * (shaded(im * g, x, m) if part > LET_GO else 1), g)
        im = even * lit
        im = torch.where((x > 0.97) & (im > x), x, im)  # above the film's white anything may be
        if part > LET_GO:
            m = m * shaded(im.detach(), x, m)
        loss = off(im, x, m) + 0.05 * ((1 - a) * ok).mean()
        line, far = album.line[i], None
        u, v = ((line[:, c] + 0.5) / f - 0.5 for c in (0, 1))
        inside = (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2)
        if inside.sum() > 20:
            line = torch.cat([u[:, None], v[:, None], line[:, 2:]], 1)[inside]
            at = torch.stack([(2 * line[:, 0] + 1) / w - 1, (2 * line[:, 1] + 1) / h - 1], -1)
            far = (F.grid_sample(z[None, None], at[None, None], align_corners=False)[0, 0, 0] - line[:, 2]).abs() / line[:, 2]
            loss = loss + 0.05 * (far / (far + 0.02)).mean()
        # flat and on the cloud where the pictures tell nothing; and where they do, what nothing asks for fades
        ids = notes["gaussian_ids"]
        y = s.fixed["lively"][ids]
        loss = loss + 1e-3 * ((1.02 - y) * ((s.par["turn"][ids, :2] / 0.05) ** 2).mean(1)).mean()
        loss = loss + 1e-3 * ((1.02 - y) * (s.par["shift"][ids, 2] * (PACE + (1 - PACE) * y) / 0.006) ** 2).mean() + 2e-3 * (torch.sigmoid(s.par["alpha"][ids]) * y).mean()
        loss.backward()
        with torch.no_grad():
            self.last[i] = float(((im - x).abs().mean(-1) * m).sum() / (m.sum() + 1)), np.nan if far is None else 1000 * float((far * line[:, 2]).median())
            s.asked.index_add_(0, ids, notes["means2d"].grad.reshape(-1, 2).norm(dim=1) * (w * h * f))
            s.times.index_add_(0, ids, torch.ones_like(y))
        s.step(0.03**part)
        if part >= 0.05:
            self.way.solve(i, im.detach(), x, z.detach(), m * (a.detach() > 0.8), K, 0.7 if part < 0.5 else 0.4, 1, None if far is None else line)

    @torch.no_grad()
    def again(self, say):
        """Where the pictures may be believed, by where the gaussians are now; and which of these hang in the air."""
        p, views, (K, w, h) = self.s.plain(), [self.way.now(i) for i in range(len(self.album))], self.album.lens(2 * self.album.f)
        share = np.mean([self.album.believe(i, *draw(p, view, K, w, h)[1:])[1] for i, view in enumerate(views)])
        drop = self.looks.through(p["means"], views)
        say(f"{100 * share:.0f} % of the pictures may be believed; {int(drop.sum())} gaussians taken out that they look through", flush=True)
        return drop

    def run(self, steps, half, most, say=print):
        share = [float(self.album.ok[i].float().mean()) / max(float(self.album.clean[i].float().mean()), 1e-3) for i in range(len(self.album))]
        some, order, t0 = np.flatnonzero(np.array(share) > LEAST), [], time.time()
        say(f"{len(share) - len(some)} of {len(share)} pictures left out: under {100 * LEAST:.0f} % of them agrees with the room", flush=True)
        if not len(some):
            raise SystemExit("no picture agrees with the room: it stood otherwise then, or the pictures are of another room")
        again = {int(x * steps) for x in AGAIN}
        grow = {int(x * steps) for x in np.linspace(0.06, GROW[1], GROW[0])} | again
        for step in range(steps):
            order, part = order or list(np.random.permutation(some)), step / steps
            i = int(order.pop())
            for wait in range(60, -1, -1):
                try:
                    self.step(i, part >= half, part)
                    break
                except torch.OutOfMemoryError:  # another program has taken the card's memory: it may give it back
                    if not wait:
                        raise
                    if wait == 60:
                        say("the card is full, or this run's share of it is (--memory): waiting for 5 minutes at most", flush=True)
                    self.s.opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    time.sleep(5)
            if step in grow:
                self.s.grow(most, GROW[2] if part <= GROW[1] else 0, self.again(say) if step in again else None)
                torch.cuda.empty_cache()  # the set grows, and the old sizes would fill the card
            if step % max(500, steps // 8) == 0 or step == steps - 1:
                q = np.nanmedian(self.last, axis=0)
                say(f"{step:6d} {time.time() - t0:5.0f} s  {len(self.s)} gaussians; colour off by {q[0]:.4f}, {q[1]:.1f} mm off the laser; the pictures {self.way.told()}", flush=True)


# ---- what is left

def floor(P, N):
    """The height (z, down) of the lowest large level surface."""
    z = P[N[:, 2] < -0.95, 2].cpu().numpy()
    if len(z) < 100:
        return float(P[:, 2].max())
    h, e = np.histogram(z, np.arange(z.min(), z.max() + 0.02, 0.01))
    h = np.convolve(h, [1, 1, 1], "same")
    return float(np.median(z[np.abs(z - e[np.flatnonzero(h > 0.25 * h.max()).max()] - 0.005) < 0.02]))


@torch.no_grad()
def white_of(s, album, light, number=0.8):
    """What the even colours are to be multiplied by for the brighter surfaces, the walls most likely, to have the phone's number `number`. One factor for the three colours: a blue wall stays blue."""
    K, w, h = album.lens(2 * album.f)
    some = torch.cat([draw(s, album.view[i], K, w, h)[0].reshape(-1, 3)[::17] for i in range(0, len(album), max(1, len(album) // 40))])
    return (light.opened(torch.full((1, 3), 16 + 219 * number, device=album.dev))[0].mean() / torch.quantile(some.mean(1), 0.8).clamp(min=0.05)).expand(3)


def write_ply(s, down, white, light, file):
    """As every viewer of splats reads it: y down, the floor at 0, in even light, and through the phone's curve, for opened numbers would show black things grey."""
    G = torch.tensor([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]], device=s["means"].device)  # from z down to y down
    w, x, y, z = s["quats"].unbind(1)
    q = math.sqrt(0.5) * torch.stack([w + x, x - w, y + z, z - y], 1)  # a quarter turn back about x, then its own
    X, k = s["means"] @ G.T - torch.tensor([0, down, 0], device=G.device), s["opacities"] > 0.02
    c = (light.closed(s["colours"] * white) - 0.5) / 0.28209479177387814
    a = torch.cat([X, s["normals"] @ G.T, c, torch.logit(s["opacities"].clamp(1e-4, 1 - 1e-4))[:, None], torch.log(s["scales"]), q], 1)[k].cpu().numpy().astype("<f4")
    names = ["x", "y", "z", "nx", "ny", "nz", *(f"f_dc_{i}" for i in range(3)), "opacity", *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n"
    Path(file).write_bytes(head.encode() + a.tobytes())


def level(eye, ahead):
    """The view from a place, upright; z is down."""
    z = ahead / np.linalg.norm(ahead)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    v = np.eye(4)
    v[:3, :3] = np.stack([x, np.cross(z, x), z])
    v[:3, 3] = -v[:3, :3] @ eye
    return v


@torch.no_grad()
def sheet(s, album, light, poses, white, file, rows=8):
    """Filmed, as filmed, in even light, depth; and upright from 30 cm beside the walk, where nobody stood."""
    (K, w, h), out, scene = album.lens(album.f), [], album.scene
    wide = torch.tensor([[0.58 * w, 0, (w - 1) / 2], [0, 0.58 * w, (h - 1) / 2], [0, 0, 1]], device=album.dev)
    shown = lambda x: (x.clamp(0, 1) * 255).byte().cpu().numpy()  # noqa: E731
    for i in np.unique(np.linspace(min(4, len(album) - 1), max(len(album) - 5, 0), rows).astype(int)):
        x, ok = album.number(i)
        im, even, z, _ = as_filmed(s, light, int(i), poses[i], K, w, h, x, ok)
        side = draw(s, level(scene.eye[i] + 0.3 * scene.pose[i, 0, :3], scene.pose[i, 2, :3] + [1e-3, 0, 0]), wide, w, h)[0]
        deep = cv2.applyColorMap(shown(z / 3), cv2.COLORMAP_TURBO)[:, :, ::-1]
        out.append(np.hstack([shown(x * 1.5), shown(im * 1.5), shown(light.closed(even * white)), deep, shown(light.closed(side * white))]))
    cv2.imwrite(str(file), np.vstack(out)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("room", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--light", type=Path, help="the light.pt of an earlier run on this room, to save its minutes")
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--half", type=float, default=0.6, help="the part of the steps on pictures of half the size")
    p.add_argument("--most", type=int, default=1_800_000, help="gaussians at most")
    p.add_argument("--spaces", type=float, nargs=4, default=[1000 * x for x in SPACES], help="mm: how far apart they start, from much detail to none")
    p.add_argument("--memory", type=float, default=0.5, help="the part of the card's memory to stay within")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out, dev, t0 = a.out or a.room / "splat", torch.device("cuda:0"), time.time()
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.memory)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    scene = Scene(a.room)
    print(f"{len(scene)} pictures of {scene.w} x {scene.h}; the film's black and white are taken to be at {'0 and 255' if scene.full else '16 and 235'}", flush=True)
    light = Light.load(a.light, dev) if a.light else Light.fit(scene, dev)
    light.save(out / "light.new.pt")  # beside an earlier run's until this one is through
    torch.cuda.empty_cache()
    t1 = time.time()
    album = Album(scene, dev, light, whole=a.half < 1)
    P, N = (torch.tensor(x, dtype=torch.float32, device=dev) for x in scene.cloud()[:2])
    down, looks = floor(P, N), Looks(album)
    P, N, kind = mended(album, looks, P, N)
    leaves = Leaves(*thinned(P, N, kind, *looked(album, light, P, N, kind), [x / 1000 for x in a.spaces]))
    del P, N, kind
    torch.cuda.empty_cache()
    t2 = time.time()
    print(f"{len(album)} pictures; the light took {t1 - t0:.0f} s, the start {t2 - t1:.0f}", flush=True)
    t = Training(album, looks, leaves)
    t.run(a.steps, a.half, a.most)
    with torch.no_grad():
        s, poses = {k: v.detach() for k, v in leaves.plain().items()}, torch.stack([t.way.now(i) for i in range(len(album))])
    white = white_of(s, album, light)
    torch.save({**{k: v.cpu() for k, v in s.items()}, "poses": poses.cpu(), "numbers": scene.n, "white": white.cpu(), "floor": down}, out / "splat.pt")
    os.replace(out / "light.new.pt", out / "light.pt")
    write_ply(s, down, white, light, out / "room-splat.ply")
    sheet(s, album, light, poses, white, out / "sheet.jpg")
    q = np.nanmedian(t.last, axis=0)
    told = dict(gaussians=len(leaves), pictures=len(album), steps=a.steps, seconds=round(time.time() - t0), seconds_light=round(t1 - t0), seconds_start=round(t2 - t1),
                gigabytes=round(torch.cuda.max_memory_allocated() / 2**30, 2), colour_off=round(float(q[0]), 4), laser_mm=round(float(q[1]), 1), poses=t.way.told(),
                white=[round(float(x), 3) for x in white], floor=round(down, 3))
    (out / "splat.json").write_text(json.dumps(told, indent=1))
    print(json.dumps(told), flush=True)


if __name__ == "__main__":
    main()
