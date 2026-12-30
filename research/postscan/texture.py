"""The object's own colour, from many frames: the laser cut out, the lamp's light and shadows undone by a lamp whose
place the white paper gives, frames laid on each other by the picture itself. Works on the graphics card, 7 GB of 16 at most."""

import cv2
import numpy as np
import open3d as o3d
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu

from exposure import SURE

PAPER = 0.82  # what white paper gives back
FEWEST = 12  # views of a phone, to find its lamp by
BURNT = 1e-4  # what a burnt pixel counts for: where there is no other it is still the best there is


def card(share=0.45):
    from gpukit.device import gpu, require_vram
    d = gpu()
    require_vram(6)  # better now than in the middle
    torch.set_default_dtype(torch.float32)
    torch.cuda.set_per_process_memory_fraction(share, d)
    return d


def screen(x):
    return torch.where(x < 0.0031308, 12.92 * x, 1.055 * x.clamp(min=0) ** (1 / 2.4) - 0.055)


def blur(x, s):
    k = int(3 * s) | 1
    g = torch.exp(-((torch.arange(k, device=x.device) - k // 2).float() ** 2) / (2 * s * s))
    g = (g / g.sum()).view(1, 1, 1, -1).expand(x.shape[1], 1, 1, -1)
    x = F.conv2d(x, g, padding=(0, k // 2), groups=x.shape[1])
    return F.conv2d(x, g.transpose(2, 3), padding=(k // 2, 0), groups=x.shape[1])


def sample(img, uv, mode="bilinear"):
    s = torch.tensor([2 / (img.shape[3] - 1), 2 / (img.shape[2] - 1)], device=img.device)
    return F.grid_sample(img, (uv * s - 1)[None, None], mode=mode, align_corners=True, padding_mode="border")[0, :, 0]


def unwrap(mesh, size=2048):
    """(faces, 3, 2) in 0..1, v up."""
    m = o3d.t.geometry.TriangleMesh(o3d.core.Tensor(mesh.V.astype(np.float32)), o3d.core.Tensor(mesh.F.astype(np.int64)))
    m.compute_uvatlas(size=size, gutter=6.0, max_stretch=0.1667, parallel_partitions=8)
    return m.triangle.texture_uvs.numpy().astype(float)


class Lamp:
    """Light of the lamps (and of the room) on white paper anywhere in the camera's frame, from a flash of `ms`. p: place (mm), a share
    from all round, a steady one, log brightness of a millisecond, two of falling off to the picture's corners, and what the room
    gives however long the flash is, in milliseconds of it."""

    def __init__(self, p, ms=1.0):
        self.p, self.ms = np.append(p, np.zeros(9 - len(p))).astype(float), ms

    def lit(self, ms):
        return Lamp(self.p, ms)

    def log_white(self, X, N, xp=np):
        p = self.p if xp is np else [float(v) for v in self.p]
        L = (np.asarray(p[:3]) if xp is np else torch.tensor(p[:3], device=X.device)) - X
        d = (L**2).sum(-1) ** 0.5
        c = (N * L).sum(-1) / d
        r2 = (X[..., 0] ** 2 + X[..., 1] ** 2) / X[..., 2] ** 2
        return xp.log((xp.clip(c, 0, 1) + abs(p[3])) / (d / 300) ** 2 + abs(p[4]) + abs(p[8]) / self.ms) + p[5] + np.log(self.ms) + p[6] * r2 + p[7] * r2**2


def find_lamps(cap, views, mesh, height, report):
    """[(Lamp, white)] of each phone: the same lamp stands elsewhere in the other's camera, and white is another number there."""
    of = [np.where(views.phone == k)[0] for k in range(len(cap.lens))]
    if len(of) == 1:
        return [find_lamp(cap, views, mesh, height, report, of[0])]
    each = [{} for _ in of]
    got = [find_lamp(cap, views, mesh, height, r, i) if len(i) >= FEWEST else None for i, r in zip(of, each)]
    report.update({k: [r.get(k) for r in each] for k in each[int(got[0] is None)]})
    report["lamp"] = "found" if all(r.get("lamp") == "found" for r, i in zip(each, of) if len(i)) else "taken at the camera"
    return [g or got[1 - k] for k, g in enumerate(got)]


def find_lamp(cap, views, mesh, height, report, which):
    """From the white of the board: the only thing in the picture whose colour is known. The lamp is that of a flash of 1 ms.
    `which`: the views to look in, all of one camera."""
    how, camera = views.exposure, which[0]
    w, h = cap.board_size
    print_ = cap.board.cv().generateImage((int(w * 2), int(h * 2)))
    white = cv2.erode((print_ > 200).astype(np.uint8), np.ones((9, 9), np.uint8))
    y, x = np.where(white > 0)
    i = np.random.default_rng(0).permutation(len(x))[:4000]
    P = np.stack([x[i] / 2, h - y[i] / 2], 1)
    P = mesh.object_frame(np.c_[P, height(P)])
    s = mesh.scene()
    P = P[s.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy() > 8]
    up = np.array([0, 0, 1.0])
    rows, step = [], max(1, len(which) // 120)
    for i in range(0, len(which), step):
        k = which[i]
        Y = P @ views.R[k].T + views.t[k]
        uv = Y[:, :2] / Y[:, 2:] * views.K[k][[0, 1], [0, 1]] + views.K[k][[0, 1], [2, 2]]
        ok = (Y[:, 2] > 30) & (uv > 6).all(1) & (uv < np.array(views.size) - 7).all(1)
        j, (a, b) = np.where(ok)[0], np.round(uv[ok]).astype(int).T
        j, a, b = (v[~views.masked[k][b, a]] for v in (j, a, b))
        c = views.pictures[k][b, a][:, ::-1] / 255.0
        rows.append(np.c_[np.full(len(j), i), j, Y[j], np.broadcast_to(views.R[k] @ up, (len(j), 3)), c])
    A = np.concatenate(rows)
    rgb = how.light(camera, torch.tensor(A[:, 8:])).numpy()
    ok = how.curves[camera].part(torch.tensor(A[:, 8:])).numpy().max(1) < 0.97
    A, rgb = A[ok], rgb[ok]
    X, N, y, ms = A[:, 2:5], A[:, 5:8], np.log(rgb @ [0.25, 0.5, 0.25] + 1e-3), how.ms[which[A[:, 0].astype(int)]]
    back = (A[:, 0] // step).astype(int) % 5 == 0
    rng = np.random.default_rng(0)
    use = rng.permutation(np.where(~back)[0])[:30000]
    lit = np.ones(len(A), bool)
    start = np.array([0, 0, 0, 0.1, 0.05, -1.2 - np.log(how.typical), 0, 0, 0])
    shape = [3, 4, 5, 6, 7] + [8] * how.several  # one length alone does not tell the room's light from the lamp's

    def fit(free, starts):
        def f(q):
            p = start.copy()
            p[free] = q
            return Lamp(p, ms[u]).log_white(X[u], N[u]) - y[u]
        u = use[lit[use]]
        r = min((least_squares(f, s0[free], loss="soft_l1", f_scale=0.12, x_scale=np.array([50, 50, 50, 0.1, 0.05, 1, 0.3, 0.3, 0.02])[free])
                 for s0 in starts), key=lambda r: r.cost)
        p = start.copy()
        p[free] = r.x
        return p

    def shift(dx, dy):
        s0 = start.copy()
        s0[:2] = dx, dy
        return s0

    far = lambda p: float(1.4826 * np.median(np.abs((lambda e: e - np.median(e))(Lamp(p, ms).log_white(X, N) - y)[back & lit])))
    eye = fit(shape, [start])
    lamp = eye
    for _ in range(2):
        lamp = fit([0, 1, 2] + shape, [shift(*d) for d in ((0, 0), (90, 0), (-90, 0), (0, 90), (0, -90))] if lamp is eye else [lamp])
        # what the object keeps the lamp from is no evidence of the lamp
        k = which[A[:, 0].astype(int)]
        C = np.einsum("nji,nj->ni", views.R[k], lamp[:3] - views.t[k])
        Q = P[A[:, 1].astype(int)]
        d = C - Q
        r = np.linalg.norm(d, axis=1, keepdims=True)
        lit = ~s.test_occlusions(o3d.core.Tensor(np.c_[Q + up * 0.5, d / r].astype(np.float32))).numpy()
    a, b = far(eye), far(lamp)
    best = lamp if b < a else eye
    white = np.median((rgb / np.exp(Lamp(best, ms).log_white(X, N))[:, None])[lit], 0)
    report.update(lamp="found" if b < a else "taken at the camera", lamp_mm=[round(float(v)) for v in best[:3]], paper_left_over=min(a, b),
                  paper_left_over_other=max(a, b), white_rgb=[float(v) for v in white])
    if how.several:
        report.update(room_ms=float(abs(best[8])))
    return Lamp(best), white


class Baker:
    """`light`: (Lamp, white paper's RGB under it) for each view, the lamp lit for as long as it was in that view; views.exposure
    (exposure.py) says how light is read off a picture and which pixels are believed."""

    def __init__(self, mesh, uv, size, views, light, dv):
        self.mesh, self.uv, self.size, self.views, self.light, self.dv, self.how = mesh, uv, size, views, light, dv, views.exposure
        self.scene = mesh.scene()
        self.cache, self.gains, self.shadows = {}, {}, True
        flat = np.concatenate([uv.reshape(-1, 2), np.zeros((len(uv) * 3, 1))], 1)
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(o3d.core.Tensor(flat.astype(np.float32)), o3d.core.Tensor(np.arange(len(flat)).reshape(-1, 3).astype(np.uint32)))
        a = (np.arange(size) + 0.5) / size
        ray = np.zeros((size, size, 6), np.float32)
        ray[..., 0], ray[..., 1], ray[..., 2], ray[..., 5] = a[None], (1 - a)[:, None], 1, -1
        r = s.cast_rays(o3d.core.Tensor(ray))
        ok = np.isfinite(r["t_hit"].numpy())
        self.face = r["primitive_ids"].numpy()[ok].astype(np.int64)
        w = r["primitive_uvs"].numpy()[ok]
        self.bary = np.c_[1 - w.sum(1), w]
        self.ok = torch.tensor(ok, device=dv)
        f = mesh.F[self.face]
        self.P = self.put((mesh.V[f] * self.bary[..., None]).sum(1))
        self.N = F.normalize(self.put((mesh.N[f] * self.bary[..., None]).sum(1)), dim=1)
        e = uv[:, 1:] - uv[:, :1]
        self.per_mm = size * float(np.sqrt(np.abs(np.linalg.det(e)).sum() / 2 / mesh.area.sum()))

    def put(self, a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dv)

    def rays(self, k):
        """What every pixel of view k meets: depth, face, barycentric."""
        v, (w, h) = self.views, self.views.size
        a, b = np.meshgrid(np.arange(w), np.arange(h))
        K = v.K[k]
        d = np.stack([(a - K[0, 2]) / K[0, 0], (b - K[1, 2]) / K[1, 1], np.ones(a.shape)], -1) @ v.R[k]
        r = self.scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(v.C[k], d.shape), d], -1).astype(np.float32)))
        z = r["t_hit"].numpy()
        return z, np.isfinite(z), r["primitive_ids"].numpy().astype(np.int64), r["primitive_uvs"].numpy()

    def view(self, k, fresh=False):
        """(linear picture, depth, trust 0..1), kept on the card as bytes."""
        if fresh or k not in self.cache:
            v = self.views
            z, hit, face, w = met = self.rays(k)
            D = torch.where(torch.tensor(hit, device=self.dv), self.put(np.where(hit, z, 0)), 1e4)
            top, low = F.max_pool2d(D[None, None], 5, 1, 2), -F.max_pool2d(-D[None, None], 5, 1, 2)
            bad = (top - low > 3.5) | (F.max_pool2d((D > 9e3).float()[None, None], 9, 1, 4) > 0) | torch.tensor(np.array(v.masked[k]), device=self.dv)[None, None]
            if self.shadows:
                K, h = v.K[k], torch.tensor(hit, device=self.dv)
                y, x = torch.where(h)
                q = D[h]
                X = torch.stack([(x - K[0, 2]) / K[0, 0] * q, (y - K[1, 2]) / K[1, 1] * q, q], 1)
                X = (X - self.put(v.t[k])) @ self.put(v.R[k])
                d = F.normalize(self.put((self.light[k][0].p[:3] - v.t[k]) @ v.R[k]) - X, dim=1)
                dark = self.scene.test_occlusions(o3d.core.Tensor(torch.cat([X + d * 1.2, d], 1).cpu().numpy())).numpy()
                s = torch.zeros_like(D)
                s[h] = torch.tensor(dark, device=self.dv).float()
                bad |= F.max_pool2d(-F.max_pool2d(-s[None, None], 3, 1, 1), 7, 1, 3) > 0
            trust = -F.max_pool2d(-(~bad).float(), 3, 1, 1)
            self.cache[k] = torch.tensor(np.array(v.pictures[k])[..., ::-1].copy(), device=self.dv), D, (trust[0, 0] * 255).byte()
            if fresh:
                return self._light(k) + (met,)
        return self._light(k)

    def raw(self, k):
        return (self.cache[k][0].float() / 255).permute(2, 0, 1)[None]

    def _light(self, k):
        _, D, tr = self.cache[k]
        return self.how.light(k, self.raw(k)), D, tr.float()[None, None] / 255

    def seen(self, k, D, trust):
        """Texels view k shows: which, where in it, cosine, distance, trust."""
        v, (w, h) = self.views, self.views.size
        Y = self.P @ self.put(v.R[k]).T + self.put(v.t[k])
        K = v.K[k]
        uv = torch.stack([Y[:, 0] / Y[:, 2] * K[0, 0] + K[0, 2], Y[:, 1] / Y[:, 2] * K[1, 1] + K[1, 2]], 1)
        d = self.put(v.C[k]) - self.P
        r = d.norm(dim=1)
        c = (d * self.N).sum(1) / r
        i = torch.where((Y[:, 2] > 30) & (c > 0.17) & (uv > 6).all(1) & (uv[:, 0] < w - 7) & (uv[:, 1] < h - 7))[0]
        t = sample(trust, uv[i])[0]
        ok = ((sample(D[None, None], uv[i], "nearest")[0] - Y[i, 2]).abs() < 0.7 / c[i].clamp(min=0.25) + 0.2) & (t > 0.6)
        i = i[ok]
        return i, uv[i], c[i], r[i], t[ok]

    def given(self, k, i):
        """The lamp's light on white at texels i in view k (n, 1)."""
        R, t = self.put(self.views.R[k]), self.put(self.views.t[k])
        return torch.exp(self.light[k][0].log_white(self.P[i] @ R.T + t, self.N[i] @ R.T, torch))[:, None]

    def own(self, k, I, i, uv, mode="bicubic"):
        """The cloth's own reflectance at texels i as view k has it."""
        c = sample(I, uv, mode).T.clamp(min=0) * self.put(PAPER / self.light[k][1]) / self.given(k, i)
        if k in self.gains:
            c = c * torch.exp(sample(F.interpolate(self.gains[k], size=I.shape[2:], mode="bilinear", align_corners=False), uv).T)
        return c

    def average(self, views, power=3.0, rounds=2):
        """Weighted mean over the views, straight and near ones first; each further round leaves out what disagrees. -> it, and how
        well each texel was looked at; lit: how well it was lit in what looked at it"""
        n, T = len(self.P), None
        for _ in range(rounds):
            A, Q, S = torch.zeros(n, 3, device=self.dv), torch.zeros(n, device=self.dv), torch.zeros(n, device=self.dv)
            for k in views:
                I, D, tr = self.view(k)
                i, uv, c, r, t = self.seen(k, D, tr)
                x = self.own(k, I, i, uv)
                near, sharp = np.median(np.linalg.norm(self.views.C, axis=1)), float(self.views.sharp[k] / np.median(self.views.sharp))
                w = (c * (near / r) ** 2 * sharp**2).clamp(min=1e-3) ** power * t
                b, off = self.worth(k, uv), 0.12**2
                if self.how.weigh:
                    off = off + 2 * SURE**2 * (1 / b - 1)  # the noise alone may put it so far off
                if T is not None:
                    w = w * torch.exp(-(((x - T[i]).abs() / (T[i] + 0.02)).mean(1) ** 2) / off)
                Q[i] += w
                w = w * b
                A[i] += w[:, None] * x
                S[i] += w
            T, self.lit = (A / S.clamp(min=1e-14 if self.how.weigh else 1e-9)[:, None]).clamp(min=1e-4), S / Q.clamp(min=1e-9)
        return T, Q

    def foretell(self):
        """How far off the numbers of pictures that had no say, every fifth, are told from the colours the others give: levels of 255."""
        back, miss, many = range(2, len(self.views.R), 5), 0.0, 0
        rest = [k for k in range(len(self.views.R)) if k not in back]
        T, Q = self.average(rest, 2.5, 2)[0], self.average(rest, 2.5, 1)[1]  # where they looked, also where they do not agree: that is to be paid for
        for k in back:
            I, D, tr = self.view(k)
            i, uv, *_ = self.seen(k, D, tr)
            i, uv = i[Q[i] > 0.05], uv[Q[i] > 0.05]
            told = self.how.curves[k].value(T[i] * self.given(k, i) * self.put(self.light[k][1] / PAPER))
            miss += 255 * float((told - sample(self.raw(k), uv).T).abs().mean(1).sum())
            many += len(i)
        return miss / max(many, 1)

    def worth(self, k, uv):
        """What the pixels of view k at uv count for by how they were lit; all the same where that is not asked."""
        if not self.how.weigh:
            return torch.ones(len(uv), device=self.dv)
        x = self.raw(k)
        return sample(self.how.worth(k, x) * self.how.sound(k, x).clamp(min=BURNT), uv)[0]

    def even(self, views, T, sig=6):
        """A smooth log gain over each picture (kept at an eighth of its size) that brings it to the common texture."""
        w, h = (s // 8 for s in self.views.size)
        for k in views:
            I, D, tr = self.view(k)
            i, uv, *_ = self.seen(k, D, tr)
            e, b = torch.log((T[i] + 0.004) / (self.own(k, I, i, uv, "bilinear") + 0.004)).clamp(-1.2, 1.2), self.worth(k, uv)
            j = (uv[:, 1] / 8).long().clamp(max=h - 1) * w + (uv[:, 0] / 8).long().clamp(max=w - 1)
            n, all_ = (torch.zeros(h * w, device=self.dv).index_add_(0, j, v) for v in (b, torch.ones_like(b)))
            g = torch.zeros(h * w, 3, device=self.dv).index_add_(0, j, b[:, None] * e) / n.clamp(min=1e-6)[:, None]
            q = (n / all_.clamp(min=1)).view(1, 1, h, w)  # a place that is burnt out does not tell what is beside it how bright it is
            q, g = blur(q, sig), blur((g.T.reshape(1, 3, h, w)) * q, sig)
            g = g / q.clamp(min=2e-3) * (q > 2e-3)
            self.gains[k] = self.gains.get(k, 0) + g

    def image(self, X, fill=0.0):
        o = torch.full((self.size, self.size, X.shape[1]), fill, device=self.dv)
        o[self.ok] = X
        return o.permute(2, 0, 1)[None]

    def likeness(self, A, B, bands):
        """Correlation of two textures, band by band (from, to in line pairs per mm); 0 where there is too little."""
        (Ta, Qa), (Tb, Qb) = A, B
        q = (Qa > 0.05) & (Qb > 0.05)
        m = self.image(q.float()[:, None])
        a, b = (self.image(torch.log(T.mean(1, keepdim=True) + 0.01) * q[:, None]) for T in (Ta, Tb))
        core = (-F.max_pool2d(-m, 25, 1, 12))[0, 0] > 0
        if core.sum() < 5000:
            return [0.0] * len(bands)
        low = lambda x, s: blur(x, s) / blur(m, s).clamp(min=0.05)
        out = []
        for lo, hi in bands:
            u, v = ((low(x, 0.19 / hi * self.per_mm) - low(x, 0.19 / lo * self.per_mm))[0, 0][core] for x in (a, b))
            c = float(torch.corrcoef(torch.stack([u, v]))[0, 1])
            out.append(c if np.isfinite(c) else 0.0)
        return out

    def align(self, T, views):
        """Each view moved (six numbers, held near its pose from the board) until the common texture, drawn from its
        place, lies on its picture. -> shifts on the object, px"""
        v, (w, h) = self.views, self.views.size
        img = self.image(torch.log(T.mean(1, keepdim=True) + 0.01))
        ink = self.image(torch.ones(len(T), 1, device=self.dv))
        uvc, out = self.put(self.uv), []
        for k in views:
            fx, fy, cx, cy = v.K[k][[0, 1, 0, 1], [0, 1, 2, 2]]
            I, D, tr, (z, hit, face, wt) = self.view(k, fresh=True)
            I = I * float(self.how.typical / self.how.ms[k])
            if self.how.weigh:
                tr = tr * self.how.sound(k, self.raw(k))
            lum = torch.log((I * self.put([0.25, 0.5, 0.25]).view(1, 3, 1, 1)).sum(1, keepdim=True).clamp(min=0) + 0.01)
            hit = torch.tensor(hit, device=self.dv)
            b = self.put(wt)[hit]
            q = uvc[torch.tensor(face, device=self.dv)[hit]]
            q = q[:, 0] * (1 - b.sum(1, keepdim=True)) + q[:, 1] * b[:, :1] + q[:, 2] * b[:, 1:]
            xy = torch.stack([q[:, 0] * self.size - 0.5, (1 - q[:, 1]) * self.size - 0.5], 1)
            drawn, there = torch.zeros(1, 1, h, w, device=self.dv), torch.zeros(1, 1, h, w, device=self.dv)
            drawn[0, 0][hit], there[0, 0][hit] = sample(img, xy)[0], (sample(ink, xy)[0] > 0.98).float()
            there = there * (tr > 0.6)

            def band(x):
                low = blur(x * there, 7.0) / blur(there, 7.0).clamp(min=1e-2)
                return blur((x - low) * there, 0.9) / blur(there, 0.9).clamp(min=0.3) * there

            A, B = band(drawn), band(lum)
            y, x = torch.where((-F.max_pool2d(-there, 5, 1, 2))[0, 0] > 0)
            if len(y) < 4000:
                out.append(0.0)
                continue
            gx = ((A.roll(-1, 3) - A.roll(1, 3)) / 2)[0, 0][y, x]
            gy = ((A.roll(-1, 2) - A.roll(1, 2)) / 2)[0, 0][y, x]
            a, d = A[0, 0][y, x], D[y, x]
            X = torch.stack([(x - cx) / fx * d, (y - cy) / fy * d, d], 1)
            J = torch.stack([gx * fx / d, gy * fy / d, -(gx * fx * X[:, 0] + gy * fy * X[:, 1]) / d**2], 1)
            J = torch.cat([torch.cross(X, J, dim=1), J], 1)
            dR, dt = np.eye(3), np.zeros(3)
            place = lambda: (lambda Y: torch.stack([Y[:, 0] / Y[:, 2] * fx + cx, Y[:, 1] / Y[:, 2] * fy + cy], 1))(X @ self.put(dR).T + self.put(dt))
            for _ in range(12):
                uv = place()
                e = sample(B, uv, "bicubic")[0] - a
                ok = sample(there, uv)[0] > 0.95
                s = 1.48 * float(e[ok].abs().median()) + 1e-6
                g = ok / (1 + (e / (2 * s)) ** 2) ** 2
                H = ((J * g[:, None]).T @ J).double().cpu().numpy()
                r = ((J * g[:, None]).T @ e).double().cpu().numpy()
                hold = np.r_[np.full(3, 1 / 4e-4**2), np.full(3, 1 / 0.12**2)] * s * s * 10  # what the board says of the pose
                now = np.r_[(dR - dR.T)[[2, 0, 1], [1, 2, 0]] / 2, dt]
                q = -np.linalg.solve(H + np.diag(hold), r + hold * now)
                turn = _turn(q[:3])
                dR, dt = turn @ dR, turn @ dt + q[3:]
                if np.abs(q[3:]).max() < 2e-3 and np.abs(q[:3]).max() < 5e-6:
                    break
            if np.isfinite(dR).all() and np.isfinite(dt).all() and np.linalg.norm(dt) < 2:
                out.append(float((place() - torch.stack([x, y], 1)).norm(dim=1).median()))
                v.R[k], v.t[k] = dR @ v.R[k], dR @ v.t[k] + dt
            else:
                out.append(0.0)
        self.forget()
        return np.array(out)

    def forget(self):
        self.cache.clear()
        torch.cuda.empty_cache()


def _turn(w):
    a = np.linalg.norm(w) + 1e-15
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / a
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


BANDS = ((0.5, 1), (1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 4))


def weigh(baker, report):
    """Whether pixels count by how they were lit: only if pictures that had no say are then told better."""
    miss = {}
    for baker.how.weigh in (False, True):
        miss[baker.how.weigh] = baker.foretell()
    baker.how.weigh = miss[True] < miss[False]
    report.update(by_exposure=baker.how.weigh, kept_back_levels=miss[True], kept_back_levels_all_alike=miss[False])


def align_views(baker, report):
    """Two thirds of the frames, each laid on the texture of the other. The last third has no part in it and judges: kept
    if the first two make a texture that is more like its own. Then it is laid on theirs."""
    v = baker.views
    parts = [list(range(h, len(v), 3)) for h in range(3)]
    judge = baker.average(parts[2], 2.0, 1)
    alike = lambda: float(np.mean(baker.likeness(baker.average(parts[0] + parts[1], 2.0, 1), judge, BANDS[:2])))
    first = last = alike()
    moved = []
    for _ in range(2):
        keep = v.R.copy(), v.t.copy()
        T = [baker.average(p, 2.0, 1)[0] for p in parts[:2]]
        step = np.r_[baker.align(T[1], parts[0]), baker.align(T[0], parts[1])]
        now = alike()
        if now < last + 0.002:
            v.R[:], v.t[:] = keep
            baker.forget()
            break
        last, moved = now, moved + [float(np.median(step))]
    report.update(third_alike_before=first, third_alike=last, moved_px=moved, frames_laid_by_the_picture=bool(moved))
    if moved:
        baker.align(baker.average(parts[0] + parts[1], 2.0, 1)[0], parts[2])


def match(baker, report):
    """What both phones see of the object is brought to one colour: how white each draws is told by the paper only as well as its lamp
    was found."""
    of = [np.where(baker.views.phone == k)[0].tolist() for k in (0, 1)]
    if min(map(len, of)) < FEWEST:
        return
    (A, p), (B, q) = (baker.average(i, 2.0, 1) for i in of)
    ok = (p > 0.05) & (q > 0.05)
    if ok.sum() < 5000:
        return
    d = torch.log(B[ok] + 0.01) - torch.log(A[ok] + 0.01)
    by = d.median(0)[0].double().cpu().numpy()
    white = [baker.light[i[0]][1] * np.exp(s * by) for i, s in zip(of, (-0.5, 0.5))]
    for i, w in zip(of, white):
        for k in i:
            baker.light[k] = baker.light[k][0], w
    report.update(phones_colours_apart=[round(float(v), 3) for v in np.exp(by) - 1], phones_colours_apart_after=float((d - d.median(0)[0]).abs().median()))


def bake(baker, report):
    """-> RGB (screen colours), and where nobody saw the surface (0/255), both size x size"""
    m, dv, views = baker.mesh, baker.dv, list(range(len(baker.views)))
    T, _ = baker.average(views, 2.5, 1)
    baker.even(views, T)
    T, _ = baker.average(views, 2.5, 2)
    baker.even(views, T)
    halves = [baker.average(views[h::2], 4.0, 1) for h in (0, 1)]
    alike = baker.likeness(*halves, [b for b in BANDS if b[1] < baker.per_mm / 2])
    real = max([b[1] for b, c in zip(BANDS, alike) if c > 0.7], default=0.0)
    report.update(halves_alike_by_band=[round(c, 3) for c in alike], finest_real_pairs_per_mm=real, texels_per_mm=round(baker.per_mm, 1))
    del halves
    T, Q = baker.average(views, 4.0, 3)
    burnt = (baker.lit < 10 * BURNT) & (Q > 0.02)
    baker.shadows = False
    baker.forget()
    gains, baker.gains = baker.gains, {}
    T2, Q2 = baker.average(views, 3.0, 2)
    baker.gains, baker.shadows = gains, True
    baker.forget()
    has2 = Q2 > 1e-4
    mix = torch.where(has2, ((Q - 0.02) / 0.2).clamp(0, 1), 1.0)[:, None]
    D = torch.where((Q > 0.02)[:, None], mix * T + (1 - mix) * T2, T2)
    have = (Q > 0.02) | has2
    strong = Q > 0.25
    # the slow part of the colour lives on the mesh, so that a chart's edge is none: where light was weak or nobody
    # looked, it is carried over from beside
    f = torch.tensor(m.F.astype(np.int64), device=dv)[torch.tensor(baker.face, device=dv)]
    w = baker.put(baker.bary)
    logs = torch.log(D.clamp(min=2e-3))
    e = np.unique(np.sort(np.concatenate([m.F[:, [0, 1]], m.F[:, [1, 2]], m.F[:, [2, 0]]]), 1), axis=0)
    G = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(m.V),) * 2)
    L = sp.diags(np.asarray(G.sum(1)).ravel()) - G

    def slow(trust):
        a = torch.zeros(len(m.V), 3, device=dv, dtype=torch.float64)
        b = torch.zeros(len(m.V), device=dv, dtype=torch.float64)
        for j in range(3):
            q = (w[:, j] * trust).double()
            a.index_add_(0, f[:, j], q[:, None] * logs.double())
            b.index_add_(0, f[:, j], q)
        a, b = a.cpu().numpy(), b.cpu().numpy()
        s = 1 / np.median(b[b > 0])
        x = splu((sp.diags(b * s + 1e-7) + 3 * L + 0.06 * (L @ L)).tocsc()).solve(a * s)
        return (baker.put(x)[f] * w[..., None]).sum(1)

    good, all_ = slow(strong.float()), slow(have.float() * (0.05 + 0.95 * strong.float()))
    detail = torch.where(have[:, None], (logs - all_).clamp(-1.2, 0.9), 0.0)
    grey = detail.mean(1, keepdim=True)
    detail = grey + (detail - grey) * (Q / 0.25).clamp(0, 1)[:, None]  # of weak light the brightness is believed, not the hue
    hole = (baker.ok & ~(baker.image(have.float()[:, None])[0, 0] > 0)).cpu().numpy().astype(np.uint8)
    fade = cv2.distanceTransform(1 - hole, cv2.DIST_L2, 5) / baker.per_mm if hole.any() else np.full(hole.shape, 9.0)
    img = baker.image(good + detail * baker.put(np.clip((fade - 0.5) / 1.3, 0, 1))[baker.ok][:, None])
    ink = baker.image(torch.ones(len(D), 1, device=dv))
    p = baker.per_mm
    low = lambda s: blur(img * ink, s * p) / blur(ink, s * p).clamp(min=0.02)
    # the contrast lens and codec took from fine detail, given back as far as the two halves of the film agree on it
    fine, mid = 0.9 * min(real / 2.5, 1), 0.35 * min(real / 1.5, 1)
    a, b, c = low(0.055), low(0.17), low(0.4)
    img = low(0.045) + fine * (a - b).mean(1, keepdim=True).clamp(-0.12, 0.12) + mid * (b - c).mean(1, keepdim=True).clamp(-0.15, 0.15)
    rgb = _pad(screen(torch.exp(img).clamp(0, 1)), ink)
    unseen = baker.image((~have | torch.tensor(m.unseen[baker.face], device=dv)).float()[:, None])[0, 0]
    side = ~m.under[baker.face]
    share = (m.area[baker.face] / np.bincount(baker.face, minlength=len(m.F))[baker.face])[side]
    for name, q in (("colour_seen_well", strong), ("colour_never_seen", ~have), ("colour_only_burnt", burnt)):
        report[name] = float((share * q.cpu().numpy()[side]).sum() / share.sum())
    rgb = (rgb[0].permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
    return _mend(rgb), (unseen * 255).byte().cpu().numpy()


def _pad(x, ink, rounds=24):
    """The charts' colours carried into the gaps between them, the rest filled with the mean."""
    mean = (x * ink).sum((2, 3), keepdim=True) / ink.sum()
    x = x * ink
    for _ in range(rounds):
        a, b = F.avg_pool2d(x, 3, 1, 1), F.avg_pool2d(ink, 3, 1, 1)
        new = (ink < 0.5) & (b > 0.01)
        x, ink = torch.where(new, a / b.clamp(min=1e-3), x), torch.where(new, 1.0, ink)
    return torch.where(ink > 0.5, x, mean)


def _mend(rgb):
    """Lone texels unlike everything about them (slivers of triangles)."""
    m = cv2.medianBlur(rgb, 5)
    odd = np.abs(rgb.astype(int) - m).max(2) > 22
    _, lab, st, _ = cv2.connectedComponentsWithStats(odd.astype(np.uint8), connectivity=8)
    small = st[:, 4] <= 6
    small[0] = False
    q = cv2.dilate(small[lab].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rgb = rgb.copy()
    rgb[q] = m[q]
    return rgb
