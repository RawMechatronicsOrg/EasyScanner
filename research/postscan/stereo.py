"""Stereo of the same frames (PatchMatch on the graphics card): for the places the laser did not reach, and as a second
opinion on those it did. The laser is masked out of the pictures. The search starts from the laser's surface, but not in
every third block of 15 mm: there it starts from anywhere, and there the two are compared."""

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from camera import sigma
from cloud import voxel_mean
from views import each_sees

AT_MOST = 110  # reference views
ENOUGH = 10  # of them see each place, where only some places are asked for


def _blind(P):
    """Blocks in which stereo is not told where the laser's surface is. P: (..., 3) mm, numpy or torch."""
    return ((P // 15).sum(-1) % 3) == 0


def _neighbours(k, C, mid, n=8):
    a, b = C[k] - mid, C - mid
    ra, rb = np.linalg.norm(a), np.linalg.norm(b, axis=1)
    turn = np.degrees(np.arccos(np.clip(b @ a / ra / rb, -1, 1)))
    s = np.exp(-((turn - 13) ** 2) / 98 - np.log(rb / ra) ** 2 / 0.08) * (turn > 3)
    out = []
    for i in np.argsort(-s):
        if s[i] < 0.05 or len(out) == n:
            break
        if all(np.linalg.norm(C[i] - C[j]) > 18 for j in out):
            out.append(int(i))
    return out


class Stereo:
    """`only`: the faces to look for, by every second pixel each way, which is quick; None: all of the object, by every pixel."""

    def __init__(self, views, mesh, dv, only=None):
        self.v, self.dv, self.mesh, self.only, self.step = views, dv, mesh, only, 1 if only is None else 2
        put = self.put = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dv)
        self.K, self.R, self.t, self.C = put(views.K), put(views.R), put(views.t), views.C
        self.w, self.h = views.size
        g = torch.empty(len(views), self.h, self.w, dtype=torch.float16, device=dv)
        for k in range(len(views)):
            c = torch.tensor(np.array(views.pictures[k]), device=dv).float()
            g[k] = torch.where(torch.tensor(np.array(views.masked[k]), device=dv), float("nan"), c[..., 0] * 0.25 + c[..., 1] * 0.5 + c[..., 2] * 0.25)
        self.g, self.scene = g, mesh.scene()
        lo, hi = mesh.V.min(0), mesh.V.max(0)
        self.lo, self.hi, self.mid = put(lo - [6, 6, 0.5]), put(hi + [6, 6, 5]), np.r_[(lo + hi)[:2] / 2, hi[2] / 2]
        o = torch.arange(-6.0, 7, 2, device=dv)
        self.patch = torch.stack(torch.meshgrid(o, o, indexing="xy"), -1).reshape(-1, 2)
        self.near = torch.exp(-(self.patch**2).sum(1) / (2 * 4.5**2))
        self.focal, self.centre = self.K[:, [0, 1], [0, 1]], self.K[:, [0, 1], [2, 2]]

    def ray(self, k, px):
        return torch.cat([(px - self.centre[k]) / self.focal[k], torch.ones_like(px[..., :1])], -1)

    def cost(self, k, others, px, d, n, chunk=60000):
        """1 - likeness of the patch about px on the plane (depth d, normal n, camera frame) in the other views: the best
        four of them, weighed."""
        out, weigh = [], self.put([0.35, 0.3, 0.2, 0.15])
        for s in range(0, len(px), chunk):
            p, dd, nn = px[s:s + chunk], d[s:s + chunk], n[s:s + chunk]
            q = p[:, None] + self.patch
            r = self.ray(k, q)
            z = (nn * self.ray(k, p)).sum(1, keepdim=True) * dd[:, None] / (r * nn[:, None]).sum(2).clamp(max=-1e-3)
            X = (r * z[..., None] - self.t[k]) @ self.R[k]
            a = self.g[k][q[..., 1].long().clamp(0, self.h - 1), q[..., 0].long().clamp(0, self.w - 1)].float()
            seen, a, each = ~torch.isnan(a), torch.nan_to_num(a), []
            for j in others:
                Y = X @ self.R[j].T + self.t[j]
                uv = Y[..., :2] / Y[..., 2:].clamp(min=1) * self.focal[j] + self.centre[j]
                b = F.grid_sample(self.g[j][None, None].float(), torch.stack([uv[..., 0] * 2 / (self.w - 1) - 1, uv[..., 1] * 2 / (self.h - 1) - 1], -1)[None],
                                  align_corners=True, padding_mode="border")[0, 0]
                ok = seen & ~torch.isnan(b) & (uv > 3).all(-1) & (uv[..., 0] < self.w - 4) & (uv[..., 1] < self.h - 4)
                b, w = torch.nan_to_num(b), self.near * ok
                t = w.sum(1).clamp(min=1e-3)
                da, db = a - ((w * a).sum(1) / t)[:, None], b - ((w * b).sum(1) / t)[:, None]
                va, vb = (w * da * da).sum(1) / t, (w * db * db).sum(1) / t
                c = 1 - (w * da * db).sum(1) / t / torch.sqrt((va + 1.2) * (vb + 1.2))
                each.append(torch.where((ok.sum(1) > 30) & (z > 0).all(1), c, 2.0))
            best = torch.topk(torch.stack(each, 1), 4, 1, largest=False)[0]
            out.append((best * weigh).sum(1))
        return torch.cat(out)

    def depth(self, k):
        """(depth, normal, cost) pictures of view k about the object; None if it has too few neighbours."""
        others = _neighbours(k, self.C, self.mid)
        if len(others) < 4:
            return None
        y, x = torch.meshgrid(torch.arange(self.h, device=self.dv), torch.arange(self.w, device=self.dv), indexing="ij")
        r = self.ray(k, torch.stack([x, y], -1).float())
        d, eye = r @ self.R[k], self.put(self.C[k])
        a, b = (self.lo - eye) / d, (self.hi - eye) / d
        first, last = torch.minimum(a, b).max(-1)[0], torch.maximum(a, b).min(-1)[0]
        met = self.scene.cast_rays(o3d.core.Tensor(torch.cat([eye.expand_as(d), d], -1).cpu().numpy()))
        th, tn = self.put(met["t_hit"].numpy()), self.put(met["primitive_normals"].numpy()) @ self.R[k].T
        hit = torch.isfinite(th)
        about = hit if self.only is None else hit & torch.tensor(self.only[np.minimum(met["primitive_ids"].numpy(), len(self.only) - 1).astype(np.int64)], device=self.dv)
        on = (last > first) & (first > 30) & (F.max_pool2d(about.float()[None, None], 41, 1, 20)[0, 0] > 0) & ~torch.isnan(self.g[k])
        on[:9], on[-9:], on[:, :9], on[:, -9:] = False, False, False, False
        if self.step > 1:
            on &= (x % self.step == 0) & (y % self.step == 0)
        ys, xs = torch.where(on)
        n_ = len(ys)
        if n_ < 2000 / self.step**2:
            return None
        px, slot = torch.stack([xs, ys], 1).float(), torch.full((self.h, self.w), -1, device=self.dv, dtype=torch.long)
        slot[ys, xs] = torch.arange(n_, device=self.dv)
        lo, hi, r0 = first[ys, xs], last[ys, xs], r[ys, xs]
        view = -r0 / r0.norm(dim=1, keepdim=True)
        rnd = lambda *s: torch.randn(*s, device=self.dv)
        unit = lambda v: v / v.norm(dim=1, keepdim=True)
        # half of the pixels start from the laser's surface, half from anywhere: it may be wrong. In the blind blocks all do
        D, N = lo + (hi - lo) * torch.rand(n_, device=self.dv), unit(rnd(n_, 3) * 0.9 + view * 1.2)
        half = hit[ys, xs] & ((xs + ys) // self.step % 2 == 0) & ~_blind(eye + d[ys, xs] * torch.nan_to_num(th[ys, xs], posinf=0)[:, None])
        D, N = torch.where(half, torch.nan_to_num(th[ys, xs], posinf=0) + rnd(n_) * 0.5, D), torch.where(half[:, None], tn[ys, xs], N)
        N = torch.where(((N * view).sum(1) < 0.1)[:, None], view, N)
        c = self.cost(k, others, px, D, N)

        def attempt(d1, n1, where=None):
            ok = (d1 > lo - 1) & (d1 < hi + 1) & ((n1 * view).sum(1) > 0.12)
            i = torch.where(ok if where is None else ok & where)[0]
            if len(i):
                q = self.cost(k, others, px[i], d1[i], n1[i])
                i, q = i[q < c[i]], q[q < c[i]]
                c[i], D[i], N[i] = q, d1[i], n1[i]

        for it in range(7):
            step = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(5, 0), (-5, 0), (0, 5), (0, -5)] if it < 5 else [])
            for dx, dy in step:
                j = slot[(ys + dy * self.step).clamp(0, self.h - 1), (xs + dx * self.step).clamp(0, self.w - 1)]
                n1 = N[j.clamp(min=0)]
                attempt((n1 * r0[j.clamp(min=0)]).sum(1) * D[j.clamp(min=0)] / (n1 * r0).sum(1).clamp(max=-1e-3), n1, j >= 0)
            s = 3.0 * 0.45**it
            attempt(D + rnd(n_) * s, N)
            attempt(D, unit(N + rnd(n_, 3) * 0.5 * 0.7**it))
            attempt(D + rnd(n_) * s * 0.3, unit(N + rnd(n_, 3) * 0.25 * 0.7**it))
        full = lambda v, fill: torch.full((self.h, self.w, *v.shape[1:]), fill, device=self.dv).index_put_((ys, xs), v)
        return full(D, 0.0), full(N, 0.0).half(), full(c, 2.0).half()

    def points(self):
        """What at least three depth pictures agree on: points, normals, how many agree."""
        ids = np.unique(np.linspace(0, len(self.v) - 1, min(AT_MOST, len(self.v))).astype(int)) if self.only is None else self.lookers()
        maps = {}
        for k in ids:
            m = self.depth(int(k))
            if m is not None:
                maps[int(k)] = tuple(x.cpu() for x in m)
        out = []
        for k, m in maps.items():
            D, N, c = (x.to(self.dv) for x in m)
            y, x = torch.where((c < 0.42) & (D > 0))
            X = self._world(k, x, y, D[y, x])
            n = N[y, x].float() @ self.R[k]
            votes, along = torch.zeros(len(X), device=self.dv), torch.zeros(len(X), device=self.dv)
            for j in sorted(maps, key=lambda j: np.linalg.norm(self.C[j] - self.C[k]))[1:15]:
                Dj, Nj, cj = (x.to(self.dv) for x in maps[j])
                Y = X @ self.R[j].T + self.t[j]
                uv = torch.round((Y[:, :2] / Y[:, 2:].clamp(min=1) * self.focal[j] + self.centre[j]) / self.step).long() * self.step
                g = (uv >= 0).all(1) & (uv[:, 0] < self.w) & (uv[:, 1] < self.h) & (Y[:, 2] > 0)
                u, v = uv[:, 0].clamp(0, self.w - 1), uv[:, 1].clamp(0, self.h - 1)
                gap = self._world(j, u, v, Dj[v, u]) - X
                e = (gap * n).sum(1)
                ok = g & (Dj[v, u] > 0) & (cj[v, u] < 0.45) & (e.abs() < 0.35) & (gap.norm(dim=1) < 0.8) & (((Nj[v, u].float() @ self.R[j]) * n).sum(1) > 0.8)
                votes, along = votes + ok, along + torch.where(ok, e, 0.0)
            ok = votes >= 3
            P = (X + (along / (votes + 1))[:, None] * n)[ok]
            out.append(torch.cat([P, n[ok], votes[ok, None]], 1).cpu().numpy())
        return np.concatenate(out).astype(float) if out else np.zeros((0, 7))

    def lookers(self):
        """The views that see most of the faces asked for, until ENOUGH see each."""
        v = self.v
        sees = np.zeros((len(v), len(self.only)), bool)
        for k, f in enumerate(each_sees(self.mesh, v.R, v.t, v.K, [v.size] * len(v), 0.25)):
            sees[k, f] = True
        sees, area = sees[:, self.only], self.mesh.area[self.only]
        want, out = np.full(sees.shape[1], ENOUGH), []
        while len(out) < AT_MOST:
            gain = sees @ (area * (want > 0))
            gain[out] = 0
            k = int(gain.argmax())
            if gain[k] < 0.02 * area.sum():
                break
            out.append(k)
            want -= sees[k]
        return np.sort(np.array(out, int))

    def _world(self, k, x, y, d):
        return (self.ray(k, torch.stack([x, y], 1).float()) * d[:, None] - self.t[k]) @ self.R[k]


def run(views, mesh, laser, dv, report, only=None):
    """`only`: as Stereo takes it. laser: (points, normals, raw points behind each) in the object's frame. -> points and normals in it; none when
    the two disagree by more than either can be wrong."""
    a = Stereo(views, mesh, dv, only).points()
    a = a[(a[:, 6] >= 4) & (a[:, 2] > 0.3)]
    if len(a) < 2000:
        report.update(stereo_points=len(a), stereo_used=False)
        return np.zeros((0, 3)), np.zeros((0, 3))
    # by every second pixel of half as many views they lie thin: there one will do, five views agree on it already
    P, N, _ = voxel_mean(a[:, :3], 0.45, a[:, 3:6], least=5 if only is None else 1)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    lo, hi = mesh.V.min(0) - 1.5, mesh.V.max(0) + 1.5
    ok = (P > lo).all(1) & (P < hi).all(1)
    P, N = P[ok], N[ok]
    q, u, count = laser
    q, u = q[count > 60], u[count > 60]
    d, i = cKDTree(q).query(P)
    r = ((P - q[i]) * u[i]).sum(1)
    beside = _blind(P) & (np.sqrt(np.maximum(d**2 - r**2, 0)) < 0.8) & (np.abs(r) < 5) & (P[:, 2] > 2)
    agrees = beside & (np.abs(r) < 1.0) & ((N * u[i]).sum(1) > 0.8)
    if beside.sum() < 300:
        report.update(stereo_points=len(P), stereo_used=False, compared_on=int(beside.sum()))
        return P[:0], N[:0]
    bias, spread, share = float(np.median(r[agrees])), sigma(r[agrees] - np.median(r[agrees])), float(agrees.sum() / beside.sum())
    used = abs(bias) < 0.3 and spread < 0.5 and share > 0.6
    report.update(stereo_points=len(P), stereo_minus_laser_mm=bias, stereo_laser_spread_mm=spread, stereo_agrees=share, compared_on=int(beside.sum()),
                  stereo_used=bool(used))
    return (P, N) if used else (P[:0], N[:0])
