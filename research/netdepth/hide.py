"""Gaps made in a scan: laser points taken away in bands, in spots and in whole passes, and what they showed kept as the truth. All in
the board's frame, mm."""

import numpy as np
from scipy.spatial import cKDTree

import common  # noqa: F401  (paths, few threads)
import cloud
import stages

WIDTHS = (5, 10, 20, 40)
LAYOUTS = [*(("bands", w, 0) for w in WIDTHS), *(("spots", w, 0) for w in WIDTHS), ("passes", 0, 0), *(("bands", w, 1) for w in WIDTHS), ("passes", 0, 1)]


def surface(raw, eye, ground):
    """postscan's surface of these raw points, its last step: -> P, n, raw points behind each, their spread"""
    size, wide = stages._scale(raw, ground)
    v = eye - raw
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    c, n, count, spread = cloud.surfels(raw, v, size, wide, rounds=4)
    over = ground.over(c)
    ok = (count > 20) & (over > 1.0) & ~((over < 1.7) & (n[:, 2] > 0.75)) & ground.inside(c)
    c, n, count, spread = c[ok], n[ok], count[ok], spread[ok]
    lab, many = stages.islands(c, 3.6 * size)
    ok = many[lab] >= 60
    c, n, count, spread = c[ok], n[ok], count[ok], spread[ok]
    c, n = cloud.smooth(c, n, count)
    return c, n, count, spread


class Truth:
    """What all the laser's points show, where two halves of the passes, each alone, show the same."""

    def __init__(self, scan):
        s = scan.surface
        self.raw, self.eye, self.frame = s["raw"].astype(float), s["eye"].astype(float), s["raw_frame"]
        self.over = scan.ground.over(self.raw)
        f = scan.dir / "truth.npz"
        if not f.exists():
            P, n, count, spread = surface(self.raw, self.eye, scan.ground)
            half = passes(self.frame, 15) % 2 == 0
            off = np.full((2, len(P)), np.nan)
            for i, part in enumerate((half, ~half)):
                a, u, _, _ = surface(self.raw[part], self.eye[part], scan.ground)
                d, j = cKDTree(a).query(P, 4)
                j = np.take_along_axis(j, np.argmax((u[j] * n[:, None]).sum(2) > 0.7, 1)[:, None], 1)[:, 0]
                e = ((a[j] - P) * n).sum(1)
                off[i] = np.where((np.linalg.norm(a[j] - P, axis=1) < 1.2) & ((u[j] * n).sum(1) > 0.7), e, np.nan)
            np.savez(f, P=P, n=n, count=count, spread=spread, off=off)
        z = np.load(f)
        self.P, self.n, self.count = z["P"], z["n"], z["count"]
        self.apart = z["off"][0] - z["off"][1]  # of the two halves
        self.sure = (np.abs(self.apart) < 0.6) & (self.count > 40)


def passes(frame, long=15):
    """The number of the pass each raw point is of: so many frames in a row."""
    k = np.unique(frame, return_inverse=True)[1].ravel()
    return k // long


def hidden(T, kind, width, seed, scan):
    """Which of the raw points on the object are taken away."""
    rng = np.random.default_rng([seed, int(width), len(kind)])
    on = T.over > 1.0
    if kind == "bands":  # slabs across the object
        a, up = rng.uniform(0, np.pi), rng.uniform(-0.6, 0.6)
        way = np.array([np.cos(a) * np.cos(up), np.sin(a) * np.cos(up), np.sin(up)])
        period = width + max(8.0, 0.4 * width)
        return on & (((T.raw @ way + rng.uniform(0, period)) % period) < width)
    if kind == "spots":
        P = T.P[rng.permutation(len(T.P))]
        took = []
        for p in P[:3000]:
            if not took or np.linalg.norm(np.array(took) - p, axis=1).min() > width + max(6.0, 0.4 * width):
                took.append(p)
        return on & (cKDTree(np.array(took)).query(T.raw, workers=1)[0] < width / 2)
    k = passes(T.frame, 5)  # half a second each: most of them taken away
    keep = rng.permutation(k.max() + 1)[: max(3, round(0.05 * (k.max() + 1)))]
    return on & ~np.isin(k, keep)
