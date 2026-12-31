"""Points drawn on the card as one frame's lens saw them: the nearest wins. A few lines of torch, for this study; the good renderer is FAF's."""

import numpy as np
import torch


class Cloud:
    """`X` (n, 3) m, `N` its normals, `C` its colours; `size` m: how far its points lie apart."""

    def __init__(self, X, N, C, size=0.005, device="cuda:0"):
        put = lambda a, t: torch.as_tensor(np.ascontiguousarray(a), device=device).to(t)  # noqa: E731
        self.X, self.N, self.C, self.size, self.device = put(X, torch.float32), put(N, torch.float32), put(C, torch.uint8), size, device

    def __len__(self):
        return len(self.X)

    @torch.inference_mode()
    def seen(self, pose, lens, near=0.12, far=12.0, both_sides=False):
        """Pixels (m, 2), depths (m,) and numbers (m,) of the points in view."""
        P = torch.tensor(np.asarray(pose), dtype=torch.float32, device=self.device)
        Y = self.X @ P[:3, :3].T + P[:3, 3]
        z = Y[:, 2]
        ok = (z > near) & (z < far)
        x, y = Y[:, 0] / z.clamp_min(1e-6), Y[:, 1] / z.clamp_min(1e-6)
        r2 = x * x + y * y
        ok &= r2 < lens.most**2
        if not both_sides:  # what is seen from behind is a wall's far side
            ok &= ((self.N @ P[:3, :3].T) * Y).sum(1) < 0
        k1, k2, p1, p2, k3 = (float(v) for v in lens.dist)
        g = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        u = (x * g + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) * float(lens.f[0]) + float(lens.c[0])
        v = (y * g + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) * float(lens.f[1]) + float(lens.c[1])
        ok &= (u > -8) & (v > -8) & (u < lens.w + 7) & (v < lens.h + 7)
        i = torch.nonzero(ok)[:, 0]
        return torch.stack([u[i], v[i]], 1), z[i], i

    def _grown(self, a, key, h, w, wide, most):
        """Points as single pixels `a` (n, 2) of an (h, w) picture, `key` with the depth in front; then each pixel takes the nearest of those about it that are wide
        enough to reach it, up to `most` px off. `wide`: px of a point 1 m away."""
        none = torch.iinfo(torch.int64).max
        best = torch.full((h * w + 1,), none, dtype=torch.int64, device=self.device)
        inside = (a >= 0).all(1) & (a[:, 0] < w) & (a[:, 1] < h)
        best.scatter_reduce_(0, torch.where(inside, a[:, 1] * w + a[:, 0], h * w), key, "amin")
        one = torch.full((h + 2 * most, w + 2 * most), none, dtype=torch.int64, device=self.device)
        one[most:-most, most:-most] = best[:-1].view(h, w)
        best = one[most:-most, most:-most].clone()
        for y in range(-most, most + 1):
            for x in range(-most, most + 1):
                off = max(abs(x), abs(y))
                if off:
                    k = one[most + y:most + y + h, most + x:most + x + w]
                    best = torch.where(k < int(wide / (2 * off) * 1e5) << 32, torch.minimum(best, k), best)
        return best

    @torch.inference_mode()
    def draw(self, pose, lens, grow=1.25, most=4, **how):
        """-> which point is seen in each pixel (h, w), -1 where none is, and how far it is, m (0)."""
        uv, z, i = self.seen(pose, lens, **how)
        key, (h, w), wide = ((z * 1e5).long() << 32) | i, (lens.h, lens.w), float(lens.f.mean()) * self.size * grow
        best = self._grown(uv.round().long(), key, h, w, wide, most)
        near = torch.nonzero(z < wide / (2 * most))[:, 0]
        if len(near):  # so near that a point is wider than that: a quarter as fine is enough for them
            a = self._grown(((uv[near] - 1.5) / 4).round().long(), key[near], -(-h // 4), -(-w // 4), wide / 4, most)
            a = a.repeat_interleave(4, 0).repeat_interleave(4, 1)[:h, :w]
            best = torch.where(best >= int(wide / (2 * most) * 1e5) << 32, torch.minimum(a, best), best)  # between them nothing behind shows
        some = best != torch.iinfo(torch.int64).max
        return torch.where(some, best & 0xFFFFFFFF, -1), torch.where(some, (best >> 32).float() / 1e5, 0.0)

    def colours(self, who):
        """The colour of each pixel's point (h, w, 3), black where there is none."""
        return torch.where((who >= 0)[..., None], self.C[who.clamp_min(0)], 0).byte()
