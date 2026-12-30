"""The object among the laser's points, and its surface: the passes made to agree, then averaged along the normal."""

import cv2
import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from camera import grouped_median, sigma

CELL = 2.0  # mm of the map that tells the object from the paper
LOW = 2.5  # mm over the paper: from here on it is the object
nb.set_num_threads(max(1, nb.config.NUMBA_NUM_THREADS // 2))


class Ground:
    """Where the object stands: `inside(P)` for points over its cells, `height(xy)` of the paper."""

    def __init__(self, mask, origin, height):
        self.mask, self.origin, self.height = mask, np.asarray(origin, float), height
        self.bounds = np.argwhere(mask)

    def cells(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / CELL).astype(int)

    def inside(self, P):
        c = self.cells(np.nan_to_num(P[:, :2], nan=-1e6))
        ok = (c >= 0).all(1) & (c < self.mask.shape).all(1) & np.isfinite(P[:, 2])
        ok[ok] = self.mask[c[ok, 0], c[ok, 1]]
        return ok

    def over(self, P):
        return P[:, 2] - self.height(P[:, :2])


def find_object(P, seconds, height, board_size, report, tallest=400.0):
    """The biggest thing that stands on the board. Something that was there for a moment (a hand) does not count, nor what reaches in
    from beside it (a keyboard)."""
    w, h = board_size
    origin = np.array([-20.0, -20.0])
    shape = tuple((np.array([w, h]) + 40).astype(int) // int(CELL) + 1)
    ok = np.isfinite(P).all(1) & (P[:, 0] > -20) & (P[:, 0] < w + 20) & (P[:, 1] > -20) & (P[:, 1] < h + 20)
    P, seconds = P[ok], seconds[ok]
    z = P[:, 2] - height(P[:, :2])
    ok = (z > -5) & (z < tallest)
    P, z, seconds = P[ok], z[ok], seconds[ok]
    c = np.floor((P[:, :2] - origin) / CELL).astype(np.int64)
    key = c[:, 0] * 100000 + c[:, 1]
    top = np.zeros(shape)
    high = z > LOW
    # a cell is the object's if points stand over the paper there in several separate seconds, and most of them do
    each = np.unique(key[high] * 100000 + seconds[high].astype(np.int64))
    cells, times = np.unique(each // 100000, return_counts=True)
    total, up = (np.bincount(np.searchsorted(np.unique(key), key), v) for v in (None, high.astype(float)))
    share = dict(zip(np.unique(key).tolist(), (up / total).tolist()))
    k, m, _ = grouped_median(key[high], z[high], 5)
    lasting = dict(zip(cells.tolist(), times.tolist()))
    for q, v in zip(k.tolist(), m.tolist()):
        if lasting.get(q, 0) >= 3 and share[q] > 0.3:
            top[q // 100000, q % 100000] = v
    im = cv2.morphologyEx((top > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, middle = cv2.connectedComponentsWithStats(im, connectivity=8)
    if n < 2:
        raise SystemExit("nothing stands on the board: no laser points over the paper that lasted")
    bulk = np.bincount(lab.ravel(), top.ravel(), n)
    middle = (middle[:, ::-1] + 0.5) * CELL + origin
    bulk[((middle < 0) | (middle > [w, h])).any(1)] = bulk[0] = 0
    big = int(bulk.argmax())
    if st[big, cv2.CC_STAT_AREA] * CELL**2 < 60:
        raise SystemExit("nothing bigger than a few millimetres stands on the board")
    mask = cv2.morphologyEx((lab == big).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    report.update(object_cells_cm2=float((lab == big).sum() * CELL**2 / 100),
                  also_on_the_board=int(((bulk > 0.02 * bulk[big]) & (np.arange(n) != big)).sum()))
    return Ground(mask, origin, height)


class PaperMap:
    """The paper's height by the laser itself, 4 mm cells: what the passes are compared with on the board."""

    def __init__(self, P):
        c = np.floor(P[:, :2] / 4).astype(np.int64) + 20
        ok = (c >= 0).all(1) & (c < 400).all(1)
        k, m, _ = grouped_median(c[ok, 0] * 400 + c[ok, 1], P[ok, 2], 30)
        g, w = np.zeros((400, 400)), np.zeros((400, 400))
        g[k // 400, k % 400], w[k // 400, k % 400] = m, 1
        self.g = gaussian_filter(g, 1) / np.maximum(gaussian_filter(w, 1), 1e-3)

    def __call__(self, P):
        from scipy.ndimage import map_coordinates
        return map_coordinates(self.g, [P[:, 0] / 4 + 19.5, P[:, 1] / 4 + 19.5], order=1, mode="nearest")


@nb.njit(parallel=True, cache=True)
def _offsets(centre, normal, P, view, start, order, lo, dim, cell, wide, thick, rounds):
    """For each centre the place along its normal where the raw points about it gather, of those seen from that side: a
    millimetre behind them may lie the other side of a wall. How many; their spread."""
    n = len(centre)
    out, count, spread = np.empty(n), np.zeros(n), np.zeros(n)
    for i in nb.prange(n):
        c, u = centre[i], normal[i]
        a = ((c - lo) / cell).astype(np.int64)
        o, g, m = np.empty(6000), np.empty(6000), 0
        for x in range(max(a[0] - 1, 0), min(a[0] + 2, dim[0])):
            for y in range(max(a[1] - 1, 0), min(a[1] + 2, dim[1])):
                for z in range(max(a[2] - 1, 0), min(a[2] + 2, dim[2])):
                    h = (x * dim[1] + y) * dim[2] + z
                    for j in range(start[h], start[h + 1]):
                        v = view[order[j]]
                        if v[0] * u[0] + v[1] * u[1] + v[2] * u[2] <= 0:
                            continue
                        q = P[order[j]] - c
                        d = q[0] * u[0] + q[1] * u[1] + q[2] * u[2]
                        r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - d * d
                        if r2 < 6.25 * wide * wide and abs(d) < 2.0 and m < 6000:
                            o[m], g[m] = d, np.exp(-r2 / (2 * wide * wide))
                            m += 1
        if m < 15:
            out[i] = np.nan
            continue
        off = 0.0
        for _ in range(rounds):
            s = t = 0.0
            for j in range(m):
                w = g[j] * np.exp(-((o[j] - off) ** 2) / (2 * thick * thick))
                s, t = s + w * o[j], t + w
            if t > 0:
                off = s / t
        s = t = 0.0
        for j in range(m):
            w = g[j] * np.exp(-((o[j] - off) ** 2) / (2 * thick * thick))
            s, t = s + w * (o[j] - off) ** 2, t + w
        out[i], count[i], spread[i] = off, m, np.sqrt(s / max(t, 1e-9))
    return out, count, spread


def voxel_mean(P, size, *more, least=1, apart=0):
    """Means of the points, and of what comes with them, in cubes of `size` that hold at `least` so many; in a cube those that
    differ in `apart` (0..5) on their own."""
    v = np.floor((P - P.min(0)) / size).astype(np.int64)
    key = ((v[:, 0] * 1000003 + v[:, 1]) * 1000003 + v[:, 2]) * 6 + apart
    o = np.argsort(key)
    s = np.r_[0, np.where(np.diff(key[o]))[0] + 1]
    n = np.diff(np.r_[s, len(o)])
    cube = np.unique(key[o[s]] // 6, return_inverse=True)[1].ravel()
    ok = np.bincount(cube, n)[cube] >= least
    return [np.add.reduceat(a[o], s, axis=0)[ok] / n[ok][:, None] for a in (P, *more)] + [n[ok]]


def surfels(P, view, size, wide, rounds=3, k=24):
    """The surface under a thick cloud: points on it, normals (towards where they were seen from), raw points behind each,
    their spread. `size`: spacing, `wide`: what is averaged over, mm."""
    lo, cell = P.min(0) - 1, 2.6 * wide
    dim = np.ceil((P.max(0) + 1 - lo) / cell).astype(np.int64)
    h = ((P - lo) / cell).astype(np.int64)
    h = (h[:, 0] * dim[1] + h[:, 1]) * dim[2] + h[:, 2]
    order = np.argsort(h, kind="stable")
    start = np.searchsorted(h[order], np.arange(dim.prod() + 1))
    c, v, _ = voxel_mean(P, size, view, least=3, apart=_side(view))
    for r in range(rounds):
        D, I = cKDTree(c).query(c, k=min(k, len(c)), workers=-1)
        w = (np.exp(-(D**2) / (2 * 1.4**2)) * ((v[I] * v[:, None]).sum(2) > 0))[:, :, None]
        q = c[I] - (c[I] * w).sum(1, keepdims=True) / w.sum(1, keepdims=True)
        u = np.linalg.eigh(np.einsum("nki,nkj->nij", q * w, q))[1][:, :, 0]
        u *= np.where((u * v).sum(1) < 0, -1.0, 1.0)[:, None]
        off, n, s = _offsets(c, u, P, view, start, order, lo, dim, cell, wide, 0.6 if r else 1.0, 8)
        ok = np.isfinite(off)
        c, v, u, n, s = c[ok] + off[ok, None] * u[ok], v[ok], u[ok], n[ok], s[ok]
        if r < rounds - 1:  # the shell has thinned: one point a cube again
            i = np.unique(np.c_[np.floor(c / size).astype(np.int64), _side(u)], axis=0, return_index=True)[1]
            c, v = c[i], v[i]
    return c, u, n, s


def _side(u):
    """Which of the six ways each looks the most."""
    k = np.abs(u).argmax(1)
    return 2 * k + (u[np.arange(len(u)), k] > 0)


def agree(line, ground, report, rounds=5):
    """Shift each frame's line until it lies on the paper and on the other passes. First by the paper alone, judged on
    the object, which had no say: if the object does not gain, nothing is shifted."""
    P = line.points()
    ob, fin = ground.inside(P), np.isfinite(P).all(1)
    w = ground.over(np.nan_to_num(P))
    ob &= (w > -3) & fin
    bd = fin & ~ground.inside(P) & (np.abs(w) < 7)
    bd &= (P[:, 0] > 5) & (P[:, 1] > 5)
    every, ib = np.where(ob)[0], np.where(bd)[0]
    # the shifts are a frame's two numbers: a million points are enough to find them
    io, ib = every[::max(1, len(every) // 700000)], ib[::max(1, len(ib) // 500000)]
    C = line.poses.C

    def look(size=0.9, wide=0.7):
        Q, Qb = line.points(part=io), line.points(part=ib)
        J, Jb = line.points(1.0, io) - Q, line.points(1.0, ib) - Qb
        v = C[line.k[io]] - Q
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        ok = np.isfinite(Q).all(1) & np.isfinite(J).all(1)
        c, n, _, _ = surfels(Q[ok], v[ok], size, wide)
        d, i = cKDTree(c).query(np.nan_to_num(Q), workers=-1)
        r, j = ((Q - c[i]) * n[i]).sum(1), (J * n[i]).sum(1)
        ok &= (d < 2.5) & (np.abs(r) < 2.5) & ((v * n[i]).sum(1) > 0)  # not the other side of a wall
        paper = PaperMap(Qb[np.isfinite(Qb).all(1)])
        rb, jb = Qb[:, 2] - paper(np.nan_to_num(Qb)), Jb[:, 2]
        okb = np.isfinite(rb) & np.isfinite(jb) & (np.abs(rb) < 4)
        return (io[ok], r[ok], j[ok]), (ib[okb], rb[okb], jb[okb])

    before, paper = look()
    report.update(passes_spread_before_mm=sigma(before[1]), frame_bias_before_mm=line.frame_bias(line.k[before[0]], before[1]))
    for _ in range(3):
        i, r, j = paper
        line.solve(line.k[i], r, j, line.side[i], np.ones(len(r)))
        obj, paper = look()
    b0, b1 = report["frame_bias_before_mm"], line.frame_bias(line.k[obj[0]], obj[1])
    report.update(frame_bias_by_paper_alone_mm=b1, line_shifted=bool(b1 < 0.97 * b0))
    if not report["line_shifted"]:
        line.shift[:] = line.slope[:] = 0
        obj = before
    else:
        for _ in range(rounds):
            i, r, j = (np.concatenate([a, b]) for a, b in zip(obj, paper))
            weight = np.r_[np.ones(len(obj[0])), np.full(len(paper[0]), 0.4)]
            line.solve(line.k[i], r, j, line.side[i], weight)
            obj, paper = look()
    report.update(passes_spread_mm=sigma(obj[1]), frame_bias_mm=line.frame_bias(line.k[obj[0]], obj[1]))
    phone = line.poses.phone[line.k[obj[0]]]
    if len(line.poses.cam) > 1:
        a, b = (obj[1][phone == k] for k in (0, 1))
        report.update(object_points_by_phone=[len(a), len(b)], phones_apart_mm=float(np.median(b) - np.median(a)) if min(len(a), len(b)) > 300 else None)
    return every


def smooth(c, n, count):
    """Two scales: over plain cloth the wide average, which takes the grooves single passes left; where the wide and
    the narrow one disagree by more than those grooves are deep there is a shape, and the narrow one stays."""
    def level(wide, thick, rounds):
        p, u = c.copy(), n.copy()
        for _ in range(rounds):
            D, I = cKDTree(p).query(p, k=min(40, len(p)), workers=-1)
            o = np.einsum("nki,ni->nk", p[I] - p[:, None], u)
            w = np.exp(-(D**2) / (2 * wide**2) - o**2 / (2 * thick**2)) * np.minimum(count[I], 300)
            w *= np.clip((np.einsum("nki,ni->nk", u[I], u) - 0.8) / 0.2, 0, 1) ** 2
            w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
            p = p + (0.8 * (w * o).sum(1))[:, None] * u
            u = np.einsum("nk,nki->ni", w, u[I])
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        return p, u

    (a, na), (b, nb_) = level(0.65, 0.15, 2), level(1.4, 0.35, 4)
    apart = np.abs(((a - b) * na).sum(1))
    I = cKDTree(c).query(c, k=min(30, len(c)), workers=-1)[1]
    plain = np.clip((0.12 - np.percentile(apart[I], 75, axis=1)) / 0.06, 0, 1)[I].mean(1)[:, None]
    u = na + (nb_ - na) * plain
    return a + (b - a) * plain, u / np.linalg.norm(u, axis=1, keepdims=True)
