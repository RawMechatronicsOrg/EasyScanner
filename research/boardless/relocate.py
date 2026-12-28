"""The way back once lost: the new picture against pictures kept earlier, without knowing where to look.

The gyroscope still tells how the camera is turned when it no longer tells where it is. That is used twice.
Pieces of the picture are straightened to how the table's plane would look from above, turned to the map's
axes, so a view from the other side of 40 degrees has nearly the same piece; and with the turn known two
matches give the place, so a few right ones among many wrong ones are enough. Kept pictures are matched with
each other by their own poses, which gives their features places in the map.
"""

import cv2
import numpy as np

from geom import centre, project, skew, solve_pose
from patches import align, pyramid



# ── features ──


def table(cam, px, R, most=3.0):
    """How a step on the table's plane, in the map's axes, moves a pixel at `px`: (n, 2, 2) of area 1."""
    z = cam.rays(px)
    n = len(z)
    J = np.zeros((n, 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = 1
    J[:, :, 2] = -z
    U, s, Vt = np.linalg.svd(J @ R[:, :2])
    # seen nearly along itself the plane tells nothing: what is there stands up from it
    r = np.minimum(s[:, 0] / np.maximum(s[:, 1], 1e-6), most) ** 0.5
    return U @ (np.stack([r, 1 / r], 1)[:, :, None] * Vt)


_N = 16
_g = np.arange(_N + 2) - (_N + 1) / 2
_GX, _GY = (a.ravel() for a in np.meshgrid(_g, _g))


def _pool():
    """How much each of 16 x 16 samples adds to each of 4 x 4 cells."""
    c = (np.arange(_N) - (_N - 1) / 2) / 4
    w = np.maximum(0, 1 - np.abs(c[None] - (np.arange(4) - 1.5)[:, None]))
    w *= np.exp(-(c**2) / 8)
    return np.einsum("ax,by->baxy", w, w).transpose(0, 1, 3, 2).reshape(16, -1).astype(np.float32)


_POOL = _pool()


def describe(pyr, scales, px, wide, A):
    """SIFT's histogram of slopes on the pieces about `px`, `wide` px across, sampled along `A`: (n, 128), unit length.
    `pyr` is the picture at each of `scales`."""
    n = len(px)
    B = A * (wide / _N)[:, None, None]
    level = np.abs(np.log(np.array(scales)[None] * (wide / _N)[:, None] / 1.4)).argmin(1)
    out = np.zeros((n, _N + 2, _N + 2), np.float32)
    for v in np.unique(level):
        k, s = np.nonzero(level == v)[0], scales[v]
        x = ((px[k, :1] + B[k, 0, :1] * _GX + B[k, 0, 1:] * _GY) + 0.5) * s - 0.5
        y = ((px[k, 1:] + B[k, 1, :1] * _GX + B[k, 1, 1:] * _GY) + 0.5) * s - 0.5
        out[k] = cv2.remap(pyr[v], x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, _N + 2, _N + 2)
    gx = (out[:, 1:-1, 2:] - out[:, 1:-1, :-2]).reshape(n, -1)
    gy = (out[:, 2:, 1:-1] - out[:, :-2, 1:-1]).reshape(n, -1)
    # a slope counts for the directions near its own: the cube is a soft choice, divided by the square it adds as the slope
    scale = 1 / (gx * gx + gy * gy + 1e-3)
    h = np.zeros((n, 16, 8), np.float32)
    for k, a in enumerate(np.arange(8) * np.pi / 4):
        c = np.maximum(0, gx * np.float32(np.cos(a)) + gy * np.float32(np.sin(a)))
        h[:, :, k] = (c * c * c * scale) @ _POOL.T
    h = h.reshape(n, -1)
    h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-6
    h = np.sqrt(np.minimum(h, 0.2))
    return h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-6)


def blank(grey, clear, rim=12):
    """The picture with the inside of what is hidden made plain: work saved, and nothing found there. Its edge is
    kept `rim` px away from where features are allowed."""
    inside = cv2.erode(cv2.bitwise_not(clear), np.ones((2 * rim + 1,) * 2, np.uint8), borderValue=255)
    out = grey.copy()
    out[inside > 0] = int(cv2.mean(grey, clear)[0])
    return out


def even(grey, wide=61):
    """The picture divided by its surroundings' brightness: black cables far from the flash are as good as white paper near it."""
    g = grey.astype(np.float32)
    m = cv2.blur(g, (wide, wide))
    return np.clip(100 * (g + 4) / (m + 4), 0, 255).astype(np.uint8)


class Corners:
    """Corners at five scales, described on pieces straightened by the turn `R`."""

    def __init__(self, cam, most=1500, block=5, strong=2e-4, wide=26.0, scales=5, step=0.7071):
        self.cam, self.most, self.block, self.strong, self.wide = cam, most, block, strong, wide
        self.scales = [step**k for k in range(scales)]

    def find(self, grey, clear):
        """(px, scale, how strong) of the best corners, on the picture evened."""
        full = even(blank(grey, clear), 121)
        out, self.pyr = [], []
        for s in self.scales:
            im = full if s == 1 else cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            self.pyr.append(im)
            e = cv2.cornerMinEigenVal(im, self.block, ksize=3)
            m = clear if s == 1 else cv2.resize(clear, im.shape[::-1], interpolation=cv2.INTER_NEAREST)
            y, x = np.nonzero((e == cv2.dilate(e, np.ones((7, 7), np.uint8))) & (m > 0) & (e > self.strong))
            ok = (x > 0) & (y > 0) & (x < im.shape[1] - 1) & (y < im.shape[0] - 1)
            x, y = x[ok], y[ok]
            c, l, r, u, d = e[y, x], e[y, x - 1], e[y, x + 1], e[y - 1, x], e[y + 1, x]
            at = np.stack([x + 0.5 * (l - r) / np.minimum(l - 2 * c + r, -1e-12), y + 0.5 * (u - d) / np.minimum(u - 2 * c + d, -1e-12)], 1)
            out.append(np.c_[(at + 0.5) / s - 0.5, np.full(len(x), s), c])
        k = np.concatenate(out)
        return k[np.argsort(-k[:, 3])[: self.most]]

    def __call__(self, grey, clear, R=None):
        k = self.find(grey, clear)
        px = k[:, :2]
        if not len(k):
            return px, np.zeros((0, 128), np.float32)
        A = table(self.cam, px, R) if R is not None else np.tile(np.eye(2), (len(k), 1, 1))
        return px, describe(self.pyr, self.scales, px, self.wide / k[:, 2], A)


def nearest(a, b, ratio=0.85):
    """Pairs (i, j) each the other's nearest, the second nearest further by `ratio`."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), int)
    s = a @ b.T
    j = s.argmax(1)
    i = np.arange(len(a))
    top = s[i, j]
    s[i, j] = -2
    second = s.max(1)
    s[i, j] = top
    ok = (s.argmax(0)[j] == i) & (np.sqrt(np.maximum(2 - 2 * top, 0)) < ratio * np.sqrt(np.maximum(2 - 2 * second, 0)))
    return np.stack([i[ok], j[ok]], 1)


# ── geometry ──


def off_line(cam, pa, pb, a, b):
    """How far each b is from the line its a can be seen on, px; and the depths of the crossing in both pictures."""
    R = pb[0] @ pa[0].T
    t = pb[1] - R @ pa[1]
    za, zb = np.c_[cam.rays(a), np.ones(len(a))] @ R.T, np.c_[cam.rays(b), np.ones(len(b))]
    line = np.cross(np.broadcast_to(t, za.shape), za)
    d = cam.f * np.abs((line * zb).sum(1)) / np.maximum(np.linalg.norm(line[:, :2], axis=1), 1e-9)
    # depth_b zb = depth_a za + t
    M = np.stack([za, -zb], 2)
    s = np.linalg.solve(M.transpose(0, 2, 1) @ M + 1e-12 * np.eye(2), -(M.transpose(0, 2, 1) @ t)[..., None])[..., 0]
    return d, s


def by_turn(cam, X, px, R, tries=400, near=12.0, seed=0):
    """The place that most of the matches agree on when the camera is turned by `R`: (t, which agree)."""
    z, Y = cam.rays(px), X @ R.T
    n = len(X)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(n, size=tries), rng.integers(n - 1, size=tries)
    j += j >= i
    # each match: t_x - u t_z = u Y_z - Y_x, and the same for v
    A = np.zeros((n, 2, 3))
    A[:, 0, 0] = A[:, 1, 1] = 1
    A[:, :, 2] = -z
    b = z * Y[:, 2:] - Y[:, :2]
    AA, Ab = np.einsum("nki,nkj->nij", A, A), np.einsum("nki,nk->ni", A, b)
    H = AA[i] + AA[j] + 1e-9 * np.eye(3)
    t = np.linalg.solve(H, (Ab[i] + Ab[j])[..., None])[..., 0]
    # a few hundred matches tell the best place as well as all of them
    some = rng.permutation(n)[:400]

    def miss2(t, k):
        P = Y[k] + t[:, None]
        q = 1 / np.where(P[:, :, 2] > 30, P[:, :, 2], np.nan)
        e2 = cam.f**2 * ((P[:, :, 0] * q - z[k, 0]) ** 2 + (P[:, :, 1] * q - z[k, 1]) ** 2)
        return np.where(np.isfinite(e2), e2, np.inf)

    # near misses count less, so of two places with as many the closer one wins
    best = t[int(np.maximum(0, 1 - miss2(t, some) / near**2).sum(1).argmax())]
    return best, miss2(best[None], np.arange(n))[0] < near**2


def held(off):
    """What a turn good to `off` degrees tells of a pose, as `solve_pose` takes it."""
    return np.diag([1 / np.radians(off) ** 2] * 3 + [1e-8] * 3)


def by_matches(cam, X, px, R=None, need=10, off=1.0):
    """The pose from matches of which many are wrong: (pose, which agree within 3 px, 6x6 information), or None.
    `R`: the camera's turn, good to `off` degrees."""
    if len(X) < need:
        return None
    if R is None:
        z = cam.rays(px)
        ok, r, t, _ = cv2.solvePnPRansac(X, z.reshape(-1, 1, 2) * cam.f, np.diag([cam.f, cam.f, 1.0]), None, iterationsCount=2000, reprojectionError=5.0, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        if not ok:
            return None
        pose, prior = (cv2.Rodrigues(r)[0], t.ravel()), None
        good = np.linalg.norm(project(cam, pose, X) - px, axis=1) < 5
    else:
        t, good = by_turn(cam, X, px, R)
        pose, prior = (R, t), held(off)
    for near in (8.0, 4.0, 3.0):
        if good.sum() < need:
            return None
        pose, _, H = solve_pose(cam, X[good], px[good], pose, prior=None if prior is None else ((R, t), prior), robust_px=2.0)
        good = np.linalg.norm(project(cam, pose, X) - px, axis=1) < near
    return (pose, good, H) if good.sum() >= need else None


def unsure(pose, H, X, px=1.0):
    """How far off the pose may put what is mapped, mm: the worst corner of the box about the points X, at `px` of noise."""
    box = np.percentile(X, [10, 90], axis=0)
    Y = np.stack(np.meshgrid(*box.T, indexing="ij"), -1).reshape(-1, 3) @ pose[0].T + pose[1]
    J = np.concatenate([-skew(Y), np.broadcast_to(np.eye(3), (8, 3, 3))], 2)
    return px * float(np.sqrt(np.einsum("nij,jk,nik->n", J, np.linalg.inv(H), J).max()))


# ── the pictures kept, and the way back ──


class Relocator:
    """`add` pictures whose pose is known as they come (the tracker's keyframes), `find` the pose of one that has none."""

    def __init__(self, cam, features=None, match=nearest, alike=0.92, look=10, need=12):
        self.cam, self.features, self.match = cam, features or Corners(cam), match
        # how like a feature must be when only its place speaks for it; how many kept pictures are tried; fewest matches
        self.alike, self.look, self.need = alike, look, need
        self.kept = []

    def add(self, grey, clear, pose):
        px, d = self.features(grey, clear, pose[0])
        n = len(px)
        new = dict(pose=pose, c=centre(pose), pyr=pyramid(grey), px=px, d=d, H=np.zeros((n, 3, 3)), b=np.zeros((n, 3)), seen=np.zeros(n, int), X=np.zeros((n, 3)), placed=np.zeros(n, bool))
        self._ray(new, np.arange(n), new, px)
        apart = np.array([np.linalg.norm(k["c"] - new["c"]) for k in self.kept])
        # near enough to look alike, far enough apart to tell how deep a thing is
        for i in [i for i in np.argsort(apart) if 12 < apart[i] < 150][:5]:
            old = self.kept[i]
            m = self._along_lines(new, old)
            for a, b, i, j in ((new, old, m[:, 0], m[:, 1]), (old, new, m[:, 1], m[:, 0])):
                i, px = self._laid(a, b, i, b["px"][j])
                self._ray(a, i, b, px)
            self._place(old)
        self._place(new)
        self.kept.append(new)

    def _along_lines(self, a, b, near=2.5):
        """Matches of two kept pictures: of what lies on the line a feature must be on, the most alike."""
        if not len(a["px"]) or not len(b["px"]):
            return np.zeros((0, 2), int)
        R = b["pose"][0] @ a["pose"][0].T
        t = b["pose"][1] - R @ a["pose"][1]
        za, zb = np.c_[self.cam.rays(a["px"]), np.ones(len(a["px"]))] @ R.T, np.c_[self.cam.rays(b["px"]), np.ones(len(b["px"]))]
        line = np.cross(np.broadcast_to(t, za.shape), za)
        line /= np.maximum(np.linalg.norm(line[:, :2], axis=1, keepdims=True), 1e-9)
        s = a["d"][:, :128] @ b["d"][:, :128].T
        s[self.cam.f * np.abs(line @ zb.T) > near] = -1
        j = s.argmax(1)
        i = np.arange(len(j))
        ok = (s[i, j] > self.alike) & (s.argmax(0)[j] == i)
        m = np.stack([i[ok], j[ok]], 1)
        _, depth = off_line(self.cam, a["pose"], b["pose"], a["px"][m[:, 0]], b["px"][m[:, 1]])
        return m[(depth > 100).all(1) & (depth < 1500).all(1)]

    def _laid(self, a, b, i, at):
        """Where the pieces about the features `i` of `a` lie in `b`, from `at` on: (those that do, px)."""
        if not len(i):
            return i, at
        z = np.c_[self.cam.rays(a["px"][i]), np.ones(len(i))]
        _, depth = off_line(self.cam, a["pose"], b["pose"], a["px"][i], at)
        X = (z * depth[:, :1] - a["pose"][1]) @ a["pose"][0]
        px, alike = align([(np.arange(len(i)), a["pyr"], a["px"][i], self._bent(a["pose"], b["pose"], X))], b["pyr"], at, levels=(1, 0))
        e, _ = off_line(self.cam, a["pose"], b["pose"], a["px"][i], px)
        ok = (alike > 0.75) & (np.linalg.norm(px - at, axis=1) < 5) & (e < 1.5)
        return i[ok], px[ok]

    def _ray(self, to, i, of, px):
        """The features `i` of `to` were seen by the picture `of` at `px`."""
        d = np.c_[self.cam.rays(px), np.ones(len(px))] @ of["pose"][0]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        # 1 px of error at the usual 350 mm
        P = (self.cam.f / 350) ** 2 * (np.eye(3) - d[:, :, None] * d[:, None, :])
        to["H"][i] += P
        to["b"][i] += P @ of["c"]
        to["seen"][i] += 1

    def _place(self, k):
        k["placed"][:] = False
        i = np.nonzero(k["seen"] > 1)[0]
        if not len(i):
            return
        # known across the ray to a third of a mm, along it to a few
        i = i[np.linalg.eigvalsh(k["H"][i])[:, 0] > 1 / 6.0**2]
        X = np.linalg.solve(k["H"][i], k["b"][i][..., None])[..., 0]
        ok = np.linalg.norm(project(self.cam, k["pose"], X) - k["px"][i], axis=1) < 2.5
        k["X"][i[ok]], k["placed"][i[ok]] = X[ok], True

    def find(self, grey, clear, turn=None, off=1.0):
        """The pose of a picture, or None. `turn`: the camera's rotation in the map's frame, good to `off` degrees."""
        self.said = dict(matches=0, first=0, agree=0, fit=0, share=0.0, rms=np.nan, mm=np.nan)
        near = self._likely(turn)
        if not near:
            return None
        # without a turn the pieces are straightened by the last picture's: a hand does not turn a phone over in a second
        px, d = self.features(grey, clear, self.kept[-1]["pose"][0] if turn is None else turn)
        X, at = [], []
        for k in near:
            p = np.nonzero(k["placed"])[0]
            m = self.match(d, k["d"][p])
            at.append(m[:, 0])
            X.append(k["X"][p[m[:, 1]]])
        X, at = np.concatenate(X), np.concatenate(at)
        self.said["matches"] = len(X)
        got = by_matches(self.cam, X, px[at], turn, need=5, off=off)
        if got is None:
            return None
        self.said["first"] = len(np.unique(at[got[1]]))
        pose = self._again(near, px, d, got[0], turn, off)
        return pose and self._exact(near, grey, clear, pose, turn, off)

    def _likely(self, turn):
        have = [k for k in self.kept if k["placed"].sum() > 8]
        if turn is None:
            return have[-self.look :]
        # those that looked the same way; turned about its axis a picture is as good
        return sorted(have, key=lambda k: -k["pose"][0][2] @ turn[2])[: self.look]

    def _again(self, near, px, d, pose, turn, off):
        """With a first pose every placed feature is looked for near where it must be: more matches, or it was wrong."""
        X = np.concatenate([k["X"][k["placed"]] for k in near])
        s = np.concatenate([k["d"][k["placed"], :128] for k in near]) @ d[:, :128].T
        i, j = np.nonzero(s > self.alike)
        s = s[i, j]
        for r in (10.0, 5.0, 2.5):
            k = np.nonzero(np.linalg.norm(project(self.cam, pose, X)[i] - px[j], axis=1) < r)[0]
            # one place of the map for each feature of the picture: the most alike
            k = k[np.argsort(-s[k])]
            k = k[np.unique(j[k], return_index=True)[1]]
            if len(k) < self.need:
                return None
            prior = None if turn is None else ((turn, turn @ pose[0].T @ pose[1]), held(off))
            pose, e, H = solve_pose(self.cam, X[i[k]], px[j[k]], pose, prior=prior, robust_px=1.0)
        self.said["agree"] = len(k)
        return pose

    def _exact(self, near, grey, clear, pose, turn, off, most=400):
        """The pose by the pieces themselves, laid over the new picture: ten times as exact as corners, and a test of the pose."""
        # each kept picture's share of the points, spread by chance
        rng = np.random.default_rng(0)
        X, refs, at = [], [], 0
        pyr = pyramid(grey)
        for k in near:
            p = np.nonzero(k["placed"])[0]
            q = project(self.cam, pose, k["X"][p])
            on = (q > 12).all(1) & (q[:, 0] < self.cam.w - 13) & (q[:, 1] < self.cam.h - 13)
            on[on] = clear[q[on, 1].astype(int), q[on, 0].astype(int)] > 0
            p = p[on]
            p = p[rng.permutation(len(p))[: most // len(near)]]
            if len(p):
                X.append(k["X"][p])
                refs.append((np.arange(at, at + len(p)), k["pyr"], k["px"][p], self._bent(k["pose"], pose, k["X"][p])))
                at += len(p)
        if at < self.need:
            return None
        X = np.concatenate(X)
        for r in (12.0, 4.0):
            uv = project(self.cam, pose, X)
            got, alike = align(refs, pyr, uv)
            ok = (alike > 0.75) & (np.linalg.norm(got - uv, axis=1) < r)
            if ok.sum() < self.need:
                return None
            prior = None if turn is None else ((turn, turn @ pose[0].T @ pose[1]), held(off))
            pose, e, H = solve_pose(self.cam, X[ok], got[ok], pose, prior=prior, robust_px=1.0)
        fit = e < 1.5
        self.said |= dict(fit=int(fit.sum()), share=float(fit.sum() / len(X)), rms=float(np.sqrt(np.mean(e[fit] ** 2))) if fit.any() else np.nan, mm=unsure(pose, H, X))
        return pose if fit.sum() >= self.need else None

    def _bent(self, a, b, X):
        """How a step on a plane like the table's through X, seen from pose `a`, looks from `b`: (n, 2, 2)."""
        J = [np.stack([project(self.cam, p, X + d) - project(self.cam, p, X - d) for d in np.eye(3)[:2]], 2) for p in (a, b)]
        A = J[1] @ np.linalg.inv(J[0] + 1e-9 * np.eye(2))
        A[~(np.abs(np.log(np.abs(np.linalg.det(A)) + 1e-9)) < 1)] = np.eye(2)
        return A
