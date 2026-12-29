"""Many rough depths of one room put together: a grid of small cubes over it, each knowing how far the nearest surface is, by
all pictures that saw it. What one picture has wrong the others outvote."""

import numpy as np
import torch

NEAR, FAR = 0.25, 3.0  # m: nearer the lens is not sharp, further the depth is a guess
MOST = 60.0  # of a cube's weight: what is seen later still counts
NOBODY = 255


class Room:
    """`low`, `high`: the corners of the room, m; `size`: a cube's side."""

    def __init__(self, low, high, size=0.02, device="cuda:0"):
        self.low, self.size, self.device = torch.tensor(low, dtype=torch.float32, device=device), size, device
        self.dim = [int(np.ceil((b - a) / size)) for a, b in zip(low, high)]
        self.far = torch.ones(self.dim, device=device)  # to the surface, in units of `band`, before it positive
        self.weight = torch.zeros(self.dim, device=device)
        self.colour = torch.zeros((*self.dim, 3), dtype=torch.float16, device=device)
        self.who = torch.full(self.dim, NOBODY, dtype=torch.uint8, device=device)
        self.band = 2.5 * size

    @torch.inference_mode()
    def add(self, depth, sure, rgb, K, pose, who=0, trust=1.0):
        """`depth` (h, w) m, `sure` (h, w), `rgb` (h, w, 3) bytes, K of these, pose world to camera."""
        dev, (h, w) = self.device, depth.shape
        K, P = torch.tensor(np.asarray(K), dtype=torch.float32, device=dev), torch.tensor(np.asarray(pose), dtype=torch.float32, device=dev)
        # the edge of a thing is smeared between it and what is behind it
        g = torch.zeros_like(depth)
        g[1:-1, 1:-1] = torch.maximum((depth[2:, 1:-1] - depth[:-2, 1:-1]).abs(), (depth[1:-1, 2:] - depth[1:-1, :-2]).abs())
        good = (depth > NEAR) & (depth < FAR) & (g < 0.06 * depth) & (sure >= sure.flatten().quantile(0.1))
        good[:2] = good[-2:] = good[:, :2] = good[:, -2:] = False
        if not good.any():
            return 0
        far = float(depth[good].quantile(0.99) if good.sum() < 2**24 else depth[good].max()) + self.band
        u, v = torch.tensor([0.0, w, 0, w, 0], device=dev), torch.tensor([0.0, 0, h, h, 0], device=dev)
        z = torch.tensor([far, far, far, far, 0.0], device=dev)
        Y = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        X = (Y - P[:3, 3]) @ P[:3, :3]
        a = ((X.min(0).values - self.low) / self.size).floor().int().tolist()
        b = ((X.max(0).values - self.low) / self.size).ceil().int().tolist()
        s = tuple(slice(max(i, 0), min(j, n)) for i, j, n in zip(a, b, self.dim))
        if any(k.start >= k.stop for k in s):
            return 0
        x, y, zz = (self.low[i] + (torch.arange(k.start, k.stop, device=dev) + 0.5) * self.size for i, k in enumerate(s))
        R, t = P[:3, :3], P[:3, 3]
        c = [R[i, 0] * x[:, None, None] + R[i, 1] * y[None, :, None] + (R[i, 2] * zz + t[i])[None, None] for i in range(3)]
        q = c[2].clamp_min(1e-3)
        pu, pv = (c[0] / q * K[0, 0] + K[0, 2]).round().long(), (c[1] / q * K[1, 1] + K[1, 2]).round().long()
        ok = (c[2] > NEAR * 0.5) & (pu >= 0) & (pv >= 0) & (pu < w) & (pv < h)
        i = torch.nonzero(ok.flatten())[:, 0]
        p = pv.flatten()[i] * w + pu.flatten()[i]
        d = depth.flatten()[p] - c[2].flatten()[i]
        ok = good.flatten()[p] & (d > -self.band)
        i, p, d = i[ok], p[ok], d[ok]
        far_, weight, colour, who_ = self.far[s], self.weight[s], self.colour[s], self.who[s]
        flat = lambda a: a.reshape(-1, *a.shape[3:])
        new = trust / depth.flatten()[p].clamp_min(0.4) ** 2
        d1 = (d / self.band).clamp(max=1)
        F, W, C, N = flat(far_).clone(), flat(weight).clone(), flat(colour).clone(), flat(who_).clone()
        sum_ = W[i] + new
        F[i] = (F[i] * W[i] + d1 * new) / sum_
        near = d1.abs() < 0.8
        j = i[near]
        k = torch.where(N[j] == NOBODY, 1.0, (new / sum_)[near])[:, None]  # the first colour is taken whole: until then it was before the surface
        C[j] = (C[j] * (1 - k) + rgb.reshape(-1, 3)[p[near]].float() * k).half()
        N[j] = who
        W[i] = sum_.clamp_max(MOST)
        self.far[s], self.weight[s], self.colour[s], self.who[s] = F.view_as(far_), W.view_as(weight), C.view_as(colour), N.view_as(who_)
        return len(i)

    @torch.inference_mode()
    def surface(self, least=2.0, most=None):
        """Points of the surface where it passes between two cubes: places (n, 3) m, colours (n, 3), who saw each last."""
        P, C, N = [], [], []
        for axis in range(3):
            n = self.dim[axis]
            a, b = (self.far.narrow(axis, k, n - 1) for k in (0, 1))
            w = torch.minimum(self.weight.narrow(axis, 0, n - 1), self.weight.narrow(axis, 1, n - 1))
            i = torch.nonzero((a * b < 0) & (w > least) & (a.abs() + b.abs() < 1.5))
            if not len(i):
                continue
            k = tuple(i.T)
            f = a[k] / (a[k] - b[k])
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
