"""Many rough depths of one room put together: a grid of small cubes over it, each knowing how far the nearest surface is, by
all pictures that saw it. What one picture has wrong the others outvote."""

import numpy as np
import torch

NEAR, FAR = 0.25, 3.0  # m: nearer the lens is not sharp, further the depth is a guess
MOST = 60.0  # of a cube's weight: what is seen later still counts
NOBODY = 255
BLOCK = 16  # cubes along a side of the pieces the room is drawn in
SLAB = 64  # cubes along x that are looked through at once for the surface: of the whole grid it would take as much memory again


def plain(d):
    """Which of the depths `d` (.., h, w), m, numpy's or torch's, are to be believed: neither too near nor too far, not at the picture's rim, and not where a
    thing ends, for its edge is smeared between it and what is behind it."""
    good, most = (d > NEAR) & (d < FAR), torch.maximum if torch.is_tensor(d) else np.maximum
    good[..., 1:-1, 1:-1] &= most(abs(d[..., 2:, 1:-1] - d[..., :-2, 1:-1]), abs(d[..., 1:-1, 2:] - d[..., 1:-1, :-2])) < 0.06 * d[..., 1:-1, 1:-1]
    good[..., :2, :] = good[..., -2:, :] = good[..., :2] = good[..., -2:] = False
    return good


class Room:
    """`low`, `high`: the corners of the room, m; `size`: a cube's side; `kind`: of the numbers kept of each cube. It takes 15 bytes as they are
    and 11 as torch.float16, which has the surface to a hundredth of a mm all the same."""

    # a piece whose surface has less weight than this was seen little, as by six pictures from a metre away, and is worth another visit: with the laser's lines of whole visits held
    # back, on both workshop walks, 35 to 87 % of the points in such pieces lay over 30 mm from the surface, and 6 to 9 % in those of 40 and more. It is a tenth to a seventh of the surface
    little = 6.0

    def __init__(self, low, high, size=0.02, device="cuda:0", kind=torch.float32):
        self.corner = [float(a) for a in low]
        self.low, self.size, self.device = torch.tensor(low, dtype=torch.float32, device=device), size, device
        self.dim = [int(np.ceil((b - a) / size)) for a, b in zip(low, high)]
        self.far = torch.ones(self.dim, dtype=kind, device=device)  # to the surface, in units of `band`, before it positive
        self.weight = torch.zeros(self.dim, dtype=kind, device=device)
        self.colour = torch.zeros((*self.dim, 3), dtype=torch.float16, device=device)
        self.who = torch.full(self.dim, NOBODY, dtype=torch.uint8, device=device)
        self.band = 2.5 * size
        self.blocks = [-(-n // BLOCK) for n in self.dim]
        self.changed = torch.zeros(self.blocks, device=device)  # cubes near the surface that were told something new, by piece

    def clear(self):
        self.far.fill_(1)
        self.who.fill_(NOBODY)
        for a in (self.weight, self.colour, self.changed):
            a.zero_()

    @torch.inference_mode()
    def at(self, X):
        """What is known of the places X (n, 3), m: how far the surface is, as `far`, and the weight of that, 0 where nobody looked."""
        i = torch.floor((torch.as_tensor(X, dtype=torch.float32, device=self.device) - self.low) / self.size).long()
        dim = torch.tensor(self.dim, device=self.device)
        ok = ((i >= 0) & (i < dim)).all(1)
        i = tuple(i.clamp(min=0).minimum(dim - 1).T)
        return self.far[i].float().cpu().numpy(), torch.where(ok, self.weight[i].float(), 0.0).cpu().numpy()

    @torch.inference_mode()
    def add(self, depth, sure, rgb, K, pose, who=0, trust=1.0, stain=None):
        """`depth` (h, w) m, `sure` (h, w), `rgb` (h, w, 3) bytes, K of these, pose world to camera, all as numpy has them; `stain`
        (h, w): where the colour is not the thing's own, the laser's line. -> cubes told something

        The card is shared with a net: each time something is asked back of it, the net's work is waited for. So what can be
        known here is worked out here, and the card is asked once."""
        depth, K, P, (h, w) = np.asarray(depth, np.float32), np.asarray(K, float), np.asarray(pose, float), np.shape(depth)
        good = plain(depth) & (sure >= np.quantile(sure[::4, ::4], 0.1))
        if not good.any():
            return 0
        far = float(np.quantile(depth[good][::7], 0.99)) + self.band
        z = np.array([far, far, far, far, 0.0])
        Y = np.stack([(np.array([0, w, 0, w, 0]) - K[0, 2]) / K[0, 0] * z, (np.array([0, 0, h, h, 0]) - K[1, 2]) / K[1, 1] * z, z], 1)
        X = (Y - P[:3, 3]) @ P[:3, :3]
        low = np.floor((X.min(0) - self.corner) / self.size).astype(int)
        high = np.ceil((X.max(0) - self.corner) / self.size).astype(int)
        s = tuple(slice(max(int(i), 0), min(int(j), n)) for i, j, n in zip(low, high, self.dim))
        if any(k.start >= k.stop for k in s):
            return 0
        dev = self.device
        # behind each other in one piece of memory, so that it goes over in one go
        told = torch.from_numpy(np.stack([np.where(good, depth, 0), *np.moveaxis(np.asarray(rgb, np.float32), 2, 0), np.zeros_like(depth) if stain is None else np.asarray(stain, np.float32)])).to(dev)
        D, tint, clean = told[0].flatten(), told[1:4].flatten(1).T, told[4].flatten() == 0
        x, y, zz = (self.corner[i] + (torch.arange(k.start, k.stop, device=dev, dtype=torch.float32) + 0.5) * self.size for i, k in enumerate(s))
        c = [P[i, 0] * x[:, None, None] + P[i, 1] * y[None, :, None] + (P[i, 2] * zz + P[i, 3])[None, None] for i in range(3)]
        q = c[2].clamp_min(1e-3)
        pu, pv = (c[0] / q * K[0, 0] + K[0, 2]).round(), (c[1] / q * K[1, 1] + K[1, 2]).round()
        ok = (c[2] > NEAR * 0.5) & (pu >= 0) & (pv >= 0) & (pu < w) & (pv < h)
        p = (pv.clamp(0, h - 1) * w + pu.clamp(0, w - 1)).long()
        d = D[p.flatten()].view_as(q) - c[2]
        i = torch.nonzero((ok & (d > -self.band) & (D[p.flatten()].view_as(q) > 0)).flatten())[:, 0]  # the one question
        p, d = p.flatten()[i], (d.flatten()[i] / self.band).clamp(max=1)
        ny, nz = s[1].stop - s[1].start, s[2].stop - s[2].start
        at = i // (ny * nz) + s[0].start, i // nz % ny + s[1].start, i % nz + s[2].start
        i = (at[0] * self.dim[1] + at[1]) * self.dim[2] + at[2]
        F, W, C, N = self.far.view(-1), self.weight.view(-1), self.colour.view(-1, 3), self.who.view(-1)
        new, old = trust / D[p].clamp_min(0.4) ** 2, W[i].float()
        F[i] = ((F[i].float() * old + d * new) / (old + new)).to(F.dtype)
        near = d.abs() < 0.8
        b = (at[0] // BLOCK * self.blocks[1] + at[1] // BLOCK) * self.blocks[2] + at[2] // BLOCK
        self.changed.view(-1).index_add_(0, b, near.float())
        near &= clean[p]
        # the first colour is taken whole: until then the cube was before the surface
        k = torch.where(N[i] == NOBODY, 1.0, new / (old + new)) * near
        C[i] = torch.lerp(C[i].float(), tint[p], k[:, None]).half()
        N[i] = torch.where(near, torch.tensor(who, dtype=torch.uint8, device=dev), N[i])
        W[i] = (old + new).clamp_max(MOST).to(W.dtype)
        return len(i)

    @torch.inference_mode()
    def surface(self, least=2.0, most=None):
        """Points of the surface where it passes between two cubes: places (n, 3) m, colours (n, 3), who saw each last."""
        P, C, N = [], [], []
        for axis in range(3):
            n = self.dim[axis]
            a, b = (self.far.narrow(axis, k, n - 1) for k in (0, 1))
            wa, wb = (self.weight.narrow(axis, k, n - 1) for k in (0, 1))
            i = []
            for x in range(0, len(a), SLAB):
                p, q = (y[x:x + SLAB].float() for y in (a, b))
                k = torch.nonzero((p * q < 0) & (torch.minimum(wa[x:x + SLAB], wb[x:x + SLAB]) > least) & (p.abs() + q.abs() < 1.5))
                k[:, 0] += x
                i.append(k)
            i = torch.cat(i)
            if not len(i):
                continue
            k = tuple(i.T)
            p, q = a[k].float(), b[k].float()
            f = p / (p - q)
            at = self.low + (i + 0.5) * self.size
            at[:, axis] += f * self.size
            P.append(at), C.append(self.colour.narrow(axis, 0, n - 1)[k].float()), N.append(self.who.narrow(axis, 0, n - 1)[k])
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros(0, np.uint8)
        P, C, N = torch.cat(P), torch.cat(C), torch.cat(N)
        if most and len(P) > most:
            k = torch.randperm(len(P), device=self.device)[:most]
            P, C, N = P[k], C[k], N[k]
        return P.cpu().numpy(), C.clamp(0, 255).byte().cpu().numpy(), N.cpu().numpy()
