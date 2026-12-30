"""A plain shape for one thing of a room whose points are known: a box, a tube, or the one plane it lies in. What was measured of each face and what the
shape only completes is told apart. What does not fit is refused, and why.

By form alone neither is believed: of real things too many that are no box look like one. Somebody else (a net's name) says that it is a box or round;
then only the fit is in question."""

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial.transform import Rotation

from planes import FLIP, WRONG, Cloud, _error, _mm, _out, _settle, find, frame_of, shapes, unit

ON, DEEP, RIM = 0.022, 0.035, 0.014  # m: a face is measured where the surface is no further; is not there where it was seen to be empty so deep; ends where it falls off so much
SURE = 0.35, 4.0, 18.0  # empty is believed with this share of the weight before the face, never under the second, always over the third: behind a
# surface only a picture with a wrong depth says anything, and nobody outvotes it
EDGE = 0.012  # m, one sigma: an end that is known only by where the surface stops
HIDDEN = 0.10  # m, the same where all of what is beyond the end is hidden: what stands before a thing makes it stop as well
WIDER, LEAST = 1.5, 0.015  # a box's sizes are off by more than its ends say, m: so two sigma held in 92 to 95 of 100 made-up boxes
MISFIT = dict(box=4.3, cylinder=3.5)  # of place (8 mm) and facing (20 deg) together, over a thing's points: what parts a body from what is none best. With names that
# are right in four of five, some 7 or 8 bodies in 100 then are none (made-up rooms); wider, a ball passes for a tube


class Box:
    """Axes: the rows of R, right-handed; from `low` to `high` along each, m; `ends` (3, 2): how the place of each face is known: face, edge, support, open."""

    kind = "box"

    def __init__(self, R, low, high):
        self.R, self.low, self.high = R, low.astype(float), high.astype(float)
        self.ends, self.sigma, self.faces = [["open", "open"] for _ in range(3)], np.full((3, 2), np.inf), []

    @property
    def size(self):
        return self.high - self.low

    @property
    def centre(self):
        return (self.low + self.high) / 2 @ self.R

    def off(self, X):
        """How far X are from its skin, outside positive, m; which way that faces; whether they are before a face and not at its rim, nor where it stands."""
        q = X @ self.R.T
        e = np.stack([self.low - q, q - self.high], 2)
        k = e.reshape(-1, 6).argmax(1)
        a, s = k // 2, k % 2
        rest = e.max(2)
        far = np.where((rest > 0).any(1), np.linalg.norm(np.maximum(rest, 0), axis=1), rest.max(1))
        rest[np.arange(len(q)), a] = -1
        return far, self.R[a] * (2 * s - 1)[:, None], (rest < -0.01).all(1) & ~np.array([[h == "support" for h in e] for e in self.ends])[a, s]

    def skin(self, step=0.015):
        """[(name, places (n, 3), normal of each, m2, whether it stands on something there)]"""
        out = []
        for a in range(3):
            o = [k for k in range(3) if k != a]
            g = [np.linspace(self.low[k], self.high[k], max(2, round(self.size[k] / step)) * 2 + 1)[1::2] for k in o]
            q = np.zeros((len(g[0]), len(g[1]), 3))
            q[..., o[0]], q[..., o[1]] = g[0][:, None], g[1]
            for s in (0, 1):
                q[..., a] = self.high[a] if s else self.low[a]
                X = q.reshape(-1, 3) @ self.R
                out.append(("-+"[s] + "xyz"[a], X, np.broadcast_to(self.R[a] * (2 * s - 1), X.shape), float(np.prod(self.size[o])), self.ends[a][s] == "support"))
        return out

    def inside(self, margin=0.045, step=0.02):
        if min(self.size) < 0.06:
            return np.zeros((0, 3))
        g = [np.arange(a + margin, b - margin + 1e-9, step) if b - a > 2 * margin + step else np.array([(a + b) / 2]) for a, b in zip(self.low, self.high)]
        return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3) @ self.R

    def deep(self):
        """Whether it is known how large it is: two of its three sizes at least. One face with nobody knows what behind it is a plane."""
        return np.isfinite(self.sure()).sum() > 1

    def sure(self):
        """One sigma of each size, m; endless where that is more than a quarter of it, for then nobody knows it."""
        s = np.maximum(LEAST, WIDER * np.hypot(*self.sigma.T))
        return np.where(s > np.maximum(self.size / 4, 0.02), np.inf, s)

    def shape(self, seen):
        return dict(kind="box", centre=_out(self.centre), size=self.size.round(4).tolist(), turn=Rotation.from_matrix((self.R * FLIP).T).as_quat().round(5).tolist(), faces=seen,
                    sure_mm=dict(size=[_mm(a) for a in self.sure()]), sure_deg=1.5)  # made-up boxes: 0.5 deg off at the median, 2 to 3 at 90 %


class Cylinder:
    """From `foot` along `axis` for `length`, of radius r, m; `ends`: how foot and top are known."""

    kind = "cylinder"

    def __init__(self, foot, axis, r, length, arc):
        self.foot, self.axis, self.r, self.length, self.arc, self.ends = foot, axis, float(r), float(length), arc, ["edge", "edge"]

    @property
    def size(self):
        return np.array([2 * self.r, 2 * self.r, self.length])

    def off(self, X):
        q = X - self.foot
        z = q @ self.axis
        p = q - z[:, None] * self.axis
        rho = np.linalg.norm(p, axis=1)
        e = np.stack([rho - self.r, np.maximum(-z, z - self.length)], 1)
        end, low = e[:, 1] > e[:, 0], z < self.length / 2
        n = np.where(end[:, None], np.where(low, -1, 1)[:, None] * self.axis, p / np.maximum(rho, 1e-6)[:, None])
        stands = np.where(low, self.ends[0] == "support", self.ends[1] == "support")
        return np.where((e > 0).any(1), np.linalg.norm(np.maximum(e, 0), axis=1), e.max(1)), n, np.where(end, (e[:, 0] < -0.01) & ~stands, e[:, 1] < -0.01)

    def ring(self, m):
        u, v = frame_of(self.axis, np.array([0.6, 0.5, 0.62]))
        a = (np.arange(m) + 0.5) / m * 2 * np.pi
        return np.cos(a)[:, None] * u + np.sin(a)[:, None] * v

    def skin(self, step=0.015):
        n, z = self.ring(max(12, round(2 * np.pi * self.r / step))), (np.arange(h := max(2, round(self.length / step))) + 0.5) / h * self.length
        out = [("side", (self.foot + self.r * n[None] + z[:, None, None] * self.axis).reshape(-1, 3), np.tile(n, (h, 1)), 2 * np.pi * self.r * self.length, False)]
        k = np.arange(-self.r + step / 2, self.r, step)
        q = np.stack(np.meshgrid(k, k), -1).reshape(-1, 2)
        q = q[(q**2).sum(1) < (self.r - 0.3 * step) ** 2] @ frame_of(self.axis, np.array([0.6, 0.5, 0.62]))
        for name, at, s, how in (("foot", 0, -1, self.ends[0]), ("top", self.length, 1, self.ends[1])):
            out.append((name, self.foot + at * self.axis + q, np.broadcast_to(s * self.axis, q.shape), np.pi * self.r**2, how == "support"))
        return out

    def inside(self, margin=0.045, step=0.02):
        if self.r < 0.035:
            return np.zeros((0, 3))
        k = np.arange(-self.r, self.r + 1e-9, step)
        q = np.stack(np.meshgrid(k, k), -1).reshape(-1, 2)
        q = q[(q**2).sum(1) < max(self.r - margin, 0.004) ** 2] @ frame_of(self.axis, np.array([0.6, 0.5, 0.62]))
        z = np.arange(margin, max(self.length - margin, margin + 1e-6), step)
        return (self.foot + q[:, None] + z[:, None] * self.axis).reshape(-1, 3)

    def deep(self):
        return self.ends.count("open") < 2

    def shape(self, seen):
        r = np.hypot(0.004, 0.004 / max(1 - np.cos(np.radians(min(self.arc, 180)) / 2), 0.05))  # the less of the round is seen, the less is known of how wide it is
        length = np.inf if "open" in self.ends else np.hypot(*(0.006 if e == "support" else EDGE for e in self.ends))
        return dict(kind="cylinder", centre=_out(self.foot + self.axis * self.length / 2), axis=(self.axis * FLIP).round(5).tolist(), radius=round(self.r, 4), height=round(self.length, 4), arc_deg=self.arc, seen=seen,
                    sure_mm=dict(radius=_mm(r), height=_mm(length)), sure_deg=None)


def _says(scene, X, n, sharp=False):
    """What the grid says of places X (.., 3) of a face with normals n: 1 the surface is here, 2 and faces as it does, -1 it is not, for what should be matter was seen to be
    empty, 0 nobody knows: hidden, or something is before it. `sharp`: for where a face ends: a side that nobody saw runs down from the rim like a skirt."""
    (a, b, c), (wa, wb, _) = scene.at(np.stack([X - 0.010 * n, X - DEEP * n, X + 0.012 * n]))
    w = np.clip(SURE[0] * scene.at(X + 0.05 * n, False)[1], *SURE[1:])
    with np.errstate(invalid="ignore"):
        gone = (b > 0.010) & (wb > w) | (a > (RIM - 0.010 if sharp else 0.028)) & (wa > w)
        on = np.abs(a + 0.010) < RIM if sharp else (np.abs(a + 0.010) < ON) | ((c > 0) & (c - 0.012 < ON))
        faces = c - a > 0.011  # half as fast as straight away from it
    return np.where(gone, -1, np.where(on, 1 + faces, 0))


def _axes(n0, n1, up, bent=np.cos(np.radians(8))):
    """Three square directions next to two normals; one of them is up if it is nearly so."""
    if max(abs(n0 @ up), abs(n1 @ up)) > bent:
        x = n1 if abs(n0 @ up) > abs(n1 @ up) else n0
        x = unit(x - (x @ up) * up)
        return np.stack([x, np.cross(up, x), up])
    if max(abs(n0 @ up), abs(n1 @ up)) < 0.14:
        n0, n1 = (unit(a - (a @ up) * up) for a in (n0, n1))
    s = unit(n0 + n1)  # what they lack to a right angle is shared by both
    t = unit(n0 - n1 - ((n0 - n1) @ s) * s)
    x, y = unit(s + t), unit(s - t)
    return np.stack([x, y, np.cross(x, y)])


def _end(scene, box, axis, side, most, reach=0.12):
    """Where a box ends along an axis, by its measured faces that go along it: before the end there is surface, beyond it there is none. It is not
    beyond `most`. The laser's points on these faces have the last word: they are sharp where the grid is round. -> place, how known, sigma"""
    sign = 1 if side else -1
    first, last = (box.low[axis], box.high[axis]) if side else (-box.high[axis], -box.low[axis])  # from here on all grows towards the end
    g = np.arange(first + 0.02, min(last + reach, sign * most + 0.05) + 1e-9, 0.01)
    if len(g) < 6:
        return None
    on, gone, crossed = np.zeros(len(g)), np.zeros(len(g)), []
    for k, s in box.faces:
        if k == axis:
            continue
        o, n = 3 - k - axis, box.R[k] * (2 * s - 1)
        inset = min(0.015, 0.2 * box.size[o])
        h = np.linspace(box.low[o] + inset, box.high[o] - inset, int(np.clip(box.size[o] / 0.02, 3, 40)))
        q = np.zeros((len(g), len(h), 3))
        q[..., axis], q[..., o], q[..., k] = sign * g[:, None], h, box.high[k] if s else box.low[k]
        say = _says(scene, q @ box.R, n, sharp=True)
        on, gone = on + box.size[o] * (say > 0).mean(1), gone + box.size[o] * (say < 0).mean(1)
        x = scene.laser.P[scene.laser.on(n, (2 * s - 1) * (box.high[k] if s else box.low[k]), 0.012, -2)] @ box.R.T
        crossed.append(sign * x[(x[:, o] > box.low[o]) & (x[:, o] < box.high[o]), axis])
    may = max(int(np.searchsorted(g, sign * most + 0.01)), 3)
    gain = np.cumsum(on - gone)[:may]
    k = int(np.argmax(gain))
    full = on[: k + 1].mean() + 1e-9
    if len(g) > k + 3 and (part := gone[k + 1 : k + 6].mean() / full) > 0.35:
        e, sig = g[k] + 0.005, float(np.linalg.norm([EDGE, 0.01 * np.ptp(np.flatnonzero(gain > gain[k] - 0.06 * full)) / 4, HIDDEN * max(1 - part, 0)]))
        x = np.concatenate(crossed)
        x = x[(x > e - 0.04) & (x < min(e + 0.03, sign * most + 0.02))]
        return (sign * e, "edge", sig) if len(x) < 12 else (sign * float(np.quantile(x, 0.95)), "edge", max(0.007, 0.6 * sig))
    some = np.flatnonzero(on[:may] > 0.5 * np.median(on[: k + 1]))  # it goes on, or nobody saw how it ends: at least so far
    return sign * (g[some[-1]] if len(some) else g[k] + 0.005), "open", np.inf


def _box(scene, patches, X, stands):
    """The box that has these planes (two or three square to each other, or one) for sides and goes no further than the thing's points X."""
    n = [p.n for p in patches]
    if len(n) > 1:
        R = _axes(n[0], n[1], scene.up)
    else:  # its turn about its normal is told by its outline: the least rectangle about it
        u = frame_of(n[0], scene.up)
        q, g = patches[0].X @ u.T, np.radians(np.arange(0, 90, 3))
        b = min(g, key=lambda b: np.prod(np.diff(np.quantile(q @ np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]]), [0.03, 0.97], 0), axis=0)))
        x = np.cos(b) * u[0] + np.sin(b) * u[1]
        R = np.stack([x, np.cross(n[0], x), n[0]])
    q = X @ R.T
    box = Box(R, *np.quantile(q, [0.02, 0.98], 0))
    for p in sorted(patches, key=lambda p: -len(p.X)):
        a = int(np.argmax(np.abs(R @ p.n)))
        s = int(R[a] @ p.n > 0)
        if (a, s) not in box.faces:
            box.faces.append((a, s))
            m = p.X.mean(0)
            (box.high if s else box.low)[a], box.ends[a][s], box.sigma[a, s] = float((m - p.dist(m) * p.n) @ R[a]), "face", 0.006
    free, reach = [(a, s) for a in range(3) for s in (0, 1) if (a, s) not in box.faces], np.quantile(q, [0.01, 0.99], 0) + [[-0.01], [0.01]]
    lone = all(k == box.faces[0][0] for k, _ in box.faces)
    for _ in range(3):
        old = np.r_[box.low, box.high]
        for a, s in free:
            if all(k == a for k, _ in box.faces):
                continue  # what is seen of it says nothing of this way
            e = _end(scene, box, a, s, reach[s, a])
            if e is None or (e[0] - (box.low[a] if s else box.high[a])) * (2 * s - 1) < 0.02:
                return None
            (box.high if s else box.low)[a], box.ends[a][s], box.sigma[a, s] = e
        if np.abs(np.r_[box.low, box.high] - old).max() < 0.006:
            break
    # what it stands on, or leans to, ends it, and tells it better than an edge; for a lid alone it is the only word
    for a, s in free:
        out = R[a] * (2 * s - 1)
        c = box.centre + out * box.size[a] / 2
        for p in sorted(stands, key=lambda p: abs(p.dist(c))):
            gap = float(p.dist(c))
            if p.n @ out < -0.97 and -0.03 < gap < (1.3 if lone and a == box.faces[0][0] else 0.3 if box.ends[a][s] == "open" else 0.045) and p.within((c - gap * p.n)[None], p.under)[0]:
                (box.high if s else box.low)[a] += gap * (2 * s - 1)
                box.ends[a][s], box.sigma[a, s] = "support", float(np.hypot(p.sure(c[None])[0], 0.005))
                break
    return None if min(box.size) < 0.015 else box


@torch.inference_mode()
def _rounds(cloud, up, tries=3000, keep=6, seed=0):
    """Axes and radii that a thing's points hint at: the normals of two points meet on the axis. -> [(point of the axis, axis, r)]"""
    rng, X, N = np.random.default_rng(seed), cloud.p, cloud.n
    if len(X) < 40:
        return []
    up = torch.as_tensor(up, dtype=torch.float32, device=X.device)
    # a point, and one near by that faces another way
    i, C = (torch.as_tensor(rng.integers(0, len(X), k), device=X.device) for k in (tries, min(4000, len(X))))
    D, c = torch.cdist(X[i], X[C]), N[i] @ N[C].T
    fit = (D > 0.02) & (D < 0.25) & (c < 0.9) & (c > -0.6)
    i, fit = i[fit.any(1)], fit[fit.any(1)]
    if not len(i):
        return []
    j = C[torch.multinomial(fit.float(), 1, generator=torch.Generator(X.device).manual_seed(seed))[:, 0]]
    a = torch.nn.functional.normalize(torch.linalg.cross(N[i], N[j]), dim=1)
    a = torch.where((a @ up)[:, None] < 0, -a, a)
    a = torch.where((a @ up)[:, None] > 0.94, up, a)  # what stands nearly upright stands so, and what lies nearly level lies so
    a = torch.where((a @ up)[:, None] < 0.26, torch.nn.functional.normalize(a - (a @ up)[:, None] * up, dim=1), a)
    side = lambda x: x - (x * a).sum(1, keepdim=True) * a  # noqa: E731
    m, n = (torch.nn.functional.normalize(side(N[k]), dim=1) for k in (i, j))
    d, e = side(X[j] - X[i]), n - m
    r = (d * e).sum(1) / (e**2).sum(1).clamp_min(1e-3)
    ok = (r > 0.02) & (r < 0.3) & ((d - r[:, None] * e).norm(dim=1) < 0.015)
    i, a, r, c = i[ok], a[ok], r[ok], (X[i] - r[:, None] * m)[ok]
    u = torch.nn.functional.normalize(torch.linalg.cross(a, torch.tensor([0.61, 0.5, 0.612], device=X.device).expand(len(a), 3)), dim=1)
    v, score = torch.linalg.cross(a, u), torch.zeros(len(i), device=X.device)
    for k in torch.arange(len(i), device=X.device).split(200):
        q = X[None] - c[k, None]
        z = (q * a[k, None]).sum(2)
        q = q - z[..., None] * a[k, None]
        rho = q.norm(dim=2).clamp_min(1e-6)
        hit = (((rho - r[k, None]).abs() < 0.010 + 0.03 * r[k, None]) & ((q * N[None]).sum(2) > 0.85 * rho) & (z.abs() < 0.15)).float()
        # the round in 24 parts: what counts is how far about it goes, not how many points
        at = ((torch.atan2((q * v[k, None]).sum(2), (q * u[k, None]).sum(2)) / (2 * np.pi) + 0.5) * 24).long().clamp(0, 23)
        score[k] = (torch.zeros((len(k), 24), device=X.device).scatter_add_(1, at, hit) > 2).float().sum(1) * hit.sum(1).sqrt()
    c, a, r = (x.cpu().numpy().astype(float) for x in (c, a, r))
    out = []
    for b in torch.argsort(-score)[:300].tolist():  # the best that are not the same
        if all(np.linalg.norm(np.cross(c[b] - p, a[b])) > 0.03 or abs((c[b] - p) @ a[b]) > 0.2 or abs(r[b] - q) > 0.02 for p, _, q in out):
            out.append((c[b], a[b], r[b]))
        if len(out) == keep:
            break
    return out


def _cylinder(scene, X, N, start, stands):
    """The cylinder next to a start (point of the axis, axis, r) by the thing's points: by how far they are from it, which a circle fitted to their squares is not."""
    (c, a, r), up = start, scene.up
    upright, lying = abs(a @ up) > 0.999, abs(a @ up) < 0.02
    for step in range(12):
        z = (X - c) @ a
        p = X - c - z[:, None] * a
        rho = np.linalg.norm(p, axis=1)
        k = (np.abs(rho - r) < max(0.010 + 0.03 * r, 0.02 - 0.001 * step)) & ((p * N).sum(1) > 0.8 * rho)
        h = np.floor(z[k] / 0.03).astype(int)  # along the axis what hangs together
        if len(h) < 25:
            return None
        low = h.min()
        label, _ = ndimage.label(ndimage.binary_closing(np.pad(np.bincount(h - low) >= 3, 2))[2:-2])
        if not label.any():
            return None
        k[k] = label[h - low] == (label[np.clip(-low, 0, len(label) - 1)] or np.argmax(np.bincount(label[label > 0])))
        if k.sum() < 25:
            return None
        e, n = rho[k] - r, p[k] / rho[k, None]
        w = 1 / (1 + (e / 0.008) ** 2)
        # moved aside, made wider, turned: five numbers; three where it is known to stand upright
        u, v = frame_of(a, np.array([0.6, 0.5, 0.62]))
        J = np.c_[n @ u, n @ v, np.ones(k.sum())]
        if not upright:
            J = np.c_[J, z[k] * (n @ u), z[k] * (n @ v)]
        g = np.linalg.solve((J * w[:, None]).T @ J + np.diag([1e-3] * 3 + [1e-2] * (J.shape[1] - 3)), (J * w[:, None]).T @ e)
        c, r = c + g[0] * u + g[1] * v, r + g[2]
        if not upright:
            a = unit(a + g[3] * u + g[4] * v)
            a = unit(a - (a @ up) * up) if lying else a
        if not 0.015 < r < 0.35:
            return None
        if np.abs(g[:3]).max() < 2e-4:
            break
    z = (X[k] - c) @ a
    low, high = np.quantile(z, [0.01, 0.99])
    p, (u, v) = X[k] - c - z[:, None] * a, frame_of(a, np.array([0.6, 0.5, 0.62]))
    arc = int((np.bincount(np.floor((np.arctan2(p @ v, p @ u) / (2 * np.pi) + 0.5) * 36).astype(int).clip(0, 35), minlength=36) >= 2).sum() * 10)
    cyl = Cylinder(c + low * a, a, r, high - low, arc)
    for at, s in ((0, -1), (1, 1)):
        m = cyl.foot + a * cyl.length * at
        for b in stands:
            gap = float(b.dist(m))
            if b.n @ (a * s) < -0.97 and -0.03 < gap < 0.06 and b.within((m - gap * b.n)[None], b.under)[0]:
                cyl.foot, cyl.length, cyl.ends[at] = cyl.foot - (0 if at else gap) * a, cyl.length + gap, "support"
                break
        else:  # is a ring beyond the end seen to be empty?
            with np.errstate(invalid="ignore"):
                if (scene.at(m + a * s * 0.035 + r * cyl.ring(36))[0] > 0.015).mean() < 0.35 * arc / 360:
                    cyl.ends[at] = "open"
    return cyl


def _judged(scene, body, X, N):
    """What speaks against a body, None if it is let through; its misfit; what was seen of each face, and of all."""
    skin, seen, area, measured, on, gone = body.skin(), {}, 0.0, 0.0, 0.0, 0.0
    say = np.split(_says(scene, *(np.concatenate([s[k] for s in skin]) for k in (1, 2))), np.cumsum([len(s[1]) for s in skin])[:-1])
    for (name, _, _, m2, stands), k in zip(skin, say):
        seen[name] = 0.0 if stands else round(float((k > 1).mean()), 2)  # at the rim of a hidden face the surface beside it is near as well
        if not stands:
            area, measured, on, gone = area + m2, measured + m2 * (k > 1).mean(), on + m2 * (k > 0).mean(), gone + m2 * (k < 0).mean()
    Q, empty = body.inside(), 0.0
    if len(Q):
        before = scene.at(np.concatenate([s[1] + 0.05 * s[2] for s in skin if not s[4]]), False)[1]
        d, w = scene.at(Q)
        with np.errstate(invalid="ignore"):
            empty = float(((d > 0) & (w > np.clip(SURE[0] * np.median(before), *SURE[1:]))).mean())
    d, n, _ = body.off(X)
    turn = np.degrees(np.arccos(np.clip((n * N).sum(1), -1, 1)))
    misfit = float(np.minimum((d / 0.008) ** 2 + (turn / 20) ** 2, 9).mean())
    e = _before(body, scene.laser)
    wrong = gone / max(on + gone, 1e-9)
    why = [text for bad, text in (
        (wrong > 0.15, f"{wrong:.0%} of what is known of its faces was seen to be empty"), (empty > 0.08, f"{empty:.0%} of its inside was seen to be empty"),
        ((np.abs(d) < ON).mean() < 0.7, f"only {(np.abs(d) < ON).mean():.0%} of the thing lies on it"), (len(e) >= 20 and np.median(e) > 0.016, f"the laser is {1000 * np.median(e) if len(e) else 0:.0f} mm off it"),
        (misfit > MISFIT[body.kind], f"place and facing do not fit, {misfit:.1f}"), (body.kind == "cylinder" and body.arc < 100, f"only {getattr(body, 'arc', 0)} deg of its round seen"), (not body.deep(), "nobody saw how large it is")) if bad]
    return "; ".join(why[:3]) or None, misfit, seen, round(float(measured / area), 2)


def _before(body, cloud, near=0.05):
    """How far the laser's points before a body's faces, and facing as they do, are from it, m."""
    if not len(cloud.P):
        return np.zeros(0)
    d, n, ok = body.off(cloud.P)
    return np.abs(d[ok & (np.abs(d) < near) & ((cloud.N * n).sum(1) > 0.7)])


def shape_of(points, normals, scene, kind=None, stands=(), seed=0):
    """One thing's shape: `points`, `normals` (n, 3) of the surface, a few of them may be its neighbours'; `kind`: "box" or "cylinder" where its name says
    so, None where it does not: then it is a plane or nothing; `stands`: the room's planes. -> (shape as THINGS.md has it, None) or (None, why not)"""
    X, N = np.asarray(points, float).reshape(-1, 3), np.asarray(normals, float).reshape(-1, 3)
    whole, keep = (X, N), np.ones(len(X), bool)
    for p in stands if kind else ():  # what it stands on is not of it
        k = (np.abs(p.dist(X)) < 0.018) & (N @ p.n > 0.85) & (p.area > 0.15) & p.within(X)
        if 0 < k.mean() < 0.6:
            keep &= ~k
    X, N = X[keep], N[keep]
    if len(X) >= 40:  # nor is what hangs loose
        q = np.floor(X / 0.03).astype(int)
        q -= q.min(0)
        grid = np.zeros(q.max(0) + 1, bool)
        grid[tuple(q.T)] = True
        k = ndimage.label(grid, np.ones((3, 3, 3)))[0][tuple(q.T)]
        X, N = (a[k == np.argmax(np.bincount(k))] for a in (X, N))
    if len(X) < 40:
        return None, "too few points"
    cloud, why = Cloud(X, N, scene.device), None
    if kind:
        if kind == "box":
            ps = find(cloud, scene.up, max(0.0027, 0.05 * len(X) * scene.size**2 / 1.5), 64, 12, seed)
            behind = lambda a, b: np.quantile(a.dist(b.X[::3]), 0.8) < 0.02  # noqa: E731
            two = [(a, b) for a in range(len(ps)) for b in range(a + 1, len(ps)) if abs(ps[a].n @ ps[b].n) < 0.31 and behind(ps[a], ps[b]) and behind(ps[b], ps[a])]
            three = [(a, b, c) for a, b in two for c in range(b + 1, len(ps)) if (a, c) in two and (b, c) in two]
            tried = [_box(scene, [ps[a] for a in t], X, stands) for t in [*three, *two, *((a,) for a in range(min(len(ps), 3)))]]
        else:
            tried = [_cylinder(scene, X, N, s, stands) for s in _rounds(cloud, scene.up, seed=seed)]
        got = sorted(((*_judged(scene, b, X, N), b) for b in tried if b is not None), key=lambda a: a[1])
        for no, _, seen, all_seen, b in got:
            if no is None:
                e = _before(b, scene.held)
                if len(e) >= 100 and np.median(e) > WRONG:
                    why = f"{kind}: laser that had no say in it is {1000 * np.median(e):.0f} mm off"
                    break
                return b.shape(seen if kind == "box" else all_seen) | dict(error_mm=_error(e)), None
        why = why or (f"{kind}: {got[0][0]}" if got else f"no {kind} found in it")
    # nearly all of it on one plane?
    X, N = whole
    ps = find(Cloud(X, N, scene.device), scene.up, max(0.008, 0.1 * len(X) * scene.size**2 / 1.5), 64, 3, seed)
    if ps:
        p = _settle(scene, max(ps, key=lambda p: len(p.X)))
        if ((np.abs(p.dist(X)) < ON) & (N @ p.n > 0.8)).mean() >= 0.75 and (got := shapes(p, scene, least=0.004)):
            return got[0], None
    return None, why or "no one plane, and nothing says that it is a box or round"
