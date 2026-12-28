"""Step 4. Points where the pictures give none: a blank wall has no features, but the laser's line crosses it. And the room
set upright.

    python seed.py <work folder>

Leaves room.npz, all that the training needs: y down, x along a wall, the floor at y = 0, metres.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay, cKDTree

import screens
from common import Work, read

FALL = 0.58      # how the flash's light falls with the distance, as train.py takes it
KNOWN = {}


def colours(work, name, g, x):
    """The frame's colours at pixels g, as they would be from a metre away."""
    im = cv2.GaussianBlur(work.undistorted(name), (0, 0), 4)[:, :, ::-1]
    return im[g[:, 1].astype(int), g[:, 0].astype(int)].astype(float) * np.linalg.norm(x, axis=1).clip(0.3, 4)[:, None] ** FALL


def grid(work, glow, R, t, step):
    g = np.stack(np.meshgrid(np.arange(step // 2, work.w, step), np.arange(step // 2, work.h, step)), -1).reshape(-1, 2).astype(float)
    return g[~screens.mask(work, glow, R, t)[g[:, 1].astype(int), g[:, 0].astype(int)]]


def across(job):
    """Between the line and the points of one frame the surface is taken flat: 1/z linear over each triangle of them."""
    folder, name, R, t, uv, z, glow = job
    cv2.setNumThreads(1)
    work = Work(folder)
    none = np.zeros((0, 3)), np.zeros((0, 3))
    u, _, r, q = work.line(name)
    if len(u) > 60:
        k = np.arange(6, len(u) - 6, 24)
        k = k[(np.abs(r[k + 6] - r[k - 6]) < 0.03 * r[k]) & (u[k + 6] - u[k - 6] < 20) & (r[k] > 0.3) & (r[k] < 3.5)]
        uv, z = np.r_[uv, work.flat(q[k])], np.r_[z, r[k]]
    if len(uv) < 12:
        return none
    mesh = Delaunay(uv + np.random.default_rng(0).normal(0, 0.01, uv.shape))
    g = grid(work, glow, R, t, 20)
    s = mesh.find_simplex(g)
    g, s = g[s >= 0], s[s >= 0]
    corner = z[mesh.simplices[s]]
    flat = corner.max(1) < 1.22 * corner.min(1)
    g, s, corner = g[flat], s[flat], corner[flat]
    b = np.einsum("nij,nj->ni", mesh.transform[s, :2], g - mesh.transform[s, 2])
    b = np.c_[b, 1 - b.sum(1)]
    zi = 1 / (b / corner).sum(1)
    x = np.c_[(g - work.flat([0, 0])) / [work.K[0, 0], work.K[1, 1]] * zi[:, None], zi]
    return (x - t) @ R, colours(work, name, g, x)


def start(file):
    cv2.setNumThreads(1)
    KNOWN["x"] = np.load(file)


def beyond(job):
    """What is known of the room put into one frame; where nothing falls, the flat piece through the forty nearest goes on."""
    folder, name, R, t, glow = job
    work = Work(folder)
    none = np.zeros((0, 3)), np.zeros((0, 3)), 0.0
    x = KNOWN["x"] @ R.T + t
    x = x[(x[:, 2] > 0.12) & (x[:, 2] < 6)]
    uv = work.flat(x[:, :2] / x[:, 2:])
    k = ((uv > -60) & (uv < [work.w + 60, work.h + 60])).all(1)
    uv, z = uv[k], x[k, 2]
    if len(uv) < 60:
        return none
    # the nearest in each cell, and nothing that lies behind the surface round it
    cell = ((uv + 60) // 24).astype(int)
    cell = cell[:, 1] * 10000 + cell[:, 0]
    o = np.lexsort((z, cell))
    first = np.r_[True, np.diff(cell[o]) != 0]
    uv, z = uv[o][first], z[o][first]
    _, j = cKDTree(uv).query(uv, k=9, distance_upper_bound=90)
    around = np.where(j < len(z), z[np.minimum(j, len(z) - 1)], np.nan)
    front = z < 1.12 * np.nanquantile(around, 0.3, axis=1)
    uv, z = uv[front], z[front]
    if len(uv) < 60:
        return none
    g = grid(work, glow, R, t, 24)
    if not len(g):
        return none
    d, j = cKDTree(uv).query(g, k=40)
    bare = d[:, 0] > 30
    empty = bare.mean()
    g, d, j = g[bare], d[bare, 0], j[bare]
    if not len(g):
        return none
    y, q = 1 / z[j], (uv[j] - g[:, None]) / 300
    A, w = np.concatenate([q, np.ones((*q.shape[:2], 1))], 2), np.ones(y.shape)
    for _ in range(4):
        M = np.einsum("nki,nk,nkj->nij", A, w, A) + np.diag([2e-2, 2e-2, 1e-9])
        v = np.linalg.solve(M, np.einsum("nki,nk,nk->ni", A, w, y)[..., None])[..., 0]
        r = np.abs(np.einsum("nki,ni->nk", A, v) - y) / y
        w = 1 / (1 + (r / 0.02) ** 2)
    c = q - q.mean(1, keepdims=True)
    thin = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", c, c) / q.shape[1])[:, 0]      # all on one line: no plane
    zi, middle = 1 / v[:, 2], np.median(z[j], 1)
    ok = (np.median(r, 1) < 0.02) & ((r < 0.05).mean(1) > 0.7) & (thin > 0.004) & (zi > 0.6 * middle) & (zi < 1.7 * middle) & (d < 420)
    g, zi = g[ok], zi[ok]
    x = np.c_[(g - work.flat([0, 0])) / [work.K[0, 0], work.K[1, 1]] * zi[:, None], zi]
    return (x - t) @ R, colours(work, name, g, x), empty


def agreed(parts, cell, frames, known, away):
    """The middle of what the frames say of each cell, where so many frames speak of it and nothing known is so near."""
    x, c = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    f = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)])
    if not len(x):
        return x, c
    _, i, n = np.unique(np.floor(x / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    i = i.ravel()
    by = np.bincount(np.unique(np.c_[i, f], axis=0)[:, 0], minlength=len(n))
    x, c = (np.stack([np.bincount(i, a[:, k]) / n for k in range(3)], 1)[by >= frames] for a in (x, c))
    k = cKDTree(known).query(x, workers=8)[0] > away
    return x[k], c[k]


def down(R, X):
    """The direction in which floor and table tops lie flattest and along which the walls stand; and the walls' own."""
    d = R[:, 0].mean(0)      # the phone was held upright: down is to the right of its pictures, more or less
    d /= np.linalg.norm(d)
    some = X[np.random.default_rng(0).choice(len(X), min(30000, len(X)), False)]
    j = cKDTree(X).query(some, k=24, distance_upper_bound=0.12, workers=8)[1]
    near = X[j[(j < len(X)).all(1)]]
    _, s, v = np.linalg.svd(near - near.mean(1, keepdims=True), full_matrices=False)
    n = v[s[:, 2] < 0.12 * s[:, 1], 2]
    for lim in (25, 15, 8, 5, 4, 3):
        a = np.degrees(np.arccos(np.abs(n @ d).clip(0, 1)))
        level, wall = n[a < lim], n[a > 90 - lim]
        if len(level) + len(wall) < 20:
            break
        # where all the walls face one way they leave it free to tilt: then it stays as it was
        M = level.T @ level / max(len(level), 1) - wall.T @ wall / max(len(wall), 1) + 0.02 * np.outer(d, d)
        e = np.linalg.eigh(M)[1][:, -1]
        d = e * np.sign(e @ d)
    a = np.cross(d, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b, wall = np.cross(d, a), n[np.abs(n @ d) < 0.06]
    turn = np.histogram(np.degrees(np.arctan2(wall @ b, wall @ a)) % 90, bins=90, range=(0, 90))[0]
    k = np.radians(np.argmax(np.convolve(np.r_[turn, turn[:2]], [1, 1, 1], "valid")) + 1.5)
    print(f"{len(n)} flat places, {len(level)} of them level and {len(wall)} upright")
    return d, np.cos(k) * a + np.sin(k) * b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    work = Work(a.work)
    s, seen = read(work / "scene.npz"), read(work / "seen.npz")
    names, R, t, X, glow = [str(n) for n in s["names"]], s["R"], s["t"], s["X"], s["screens"]
    jobs, line = [], []
    for i, n in enumerate(names):
        k = (seen["cam"] == i) & (seen["px"] < 2.5)
        jobs.append((a.work, n, R[i], t[i], work.flat(seen["uv"][k]), (X[seen["pt"][k]] @ R[i].T + t[i])[:, 2], glow))
        u, _, z, q = work.line(n)
        if len(z) > 60:
            k = np.arange(6, len(z) - 6, 6)
            k = k[(np.abs(z[k + 6] - z[k - 6]) < 0.03 * z[k]) & (z[k] > 0.3) & (z[k] < 3.5)]
            line.append((np.c_[q[k], np.ones(len(k))] * z[k, None] - t[i]) @ R[i])
    with ProcessPoolExecutor(8) as ex:
        x, c = agreed(list(ex.map(across, jobs, chunksize=8)), 0.02, 3, X, 0.012)
    print(f"{len(x)} points between the line and what is round it")
    for _ in range(3):
        known = np.concatenate([X, x, *line])
        np.save(work / "known.npy", known)
        with ProcessPoolExecutor(8, initializer=start, initargs=(work / "known.npy",)) as ex:
            parts = list(ex.map(beyond, [(a.work, n, R[i], t[i], glow) for i, n in enumerate(names)], chunksize=8))
        empty = 100 * np.array([p[2] for p in parts])
        x2, c2 = agreed(parts, 0.03, 2, known, 0.015)
        print(f"  empty: {np.median(empty):.1f} % of a frame (median), 90 % of the frames under {np.quantile(empty, 0.9):.1f} %; {len(x2)} points added")
        x, c = np.concatenate([x, x2]), np.concatenate([c, c2])
    (work / "known.npy").unlink()
    d, along = down(R, np.concatenate([X, x]))
    along = along - d * (along @ d)
    along /= np.linalg.norm(along)
    A = np.stack([along, d, np.cross(along, d)])
    every = np.concatenate([X, x]) @ A.T
    level, edge = np.histogram(every[:, 1], bins=np.arange(every[:, 1].min(), every[:, 1].max(), 0.01))
    k = np.argmax(np.where(edge[:-1] > np.quantile(every[:, 1], 0.9), level, 0))
    floor = np.median(every[np.abs(every[:, 1] - edge[k] - 0.005) < 0.015, 1])
    zero = np.array([np.median(every[:, 0]), floor, np.median(every[:, 2])])
    R2 = R @ A.T
    t2 = t + R2 @ zero
    np.savez(work / "room.npz", names=names, R=R2, t=t2, X=X @ A.T - zero, C=s["C"], seeds=x @ A.T - zero, seed_colours=c.clip(0, 255),
             screens=(glow.reshape(-1, 3) @ A.T - zero).reshape(-1, 4, 3))
    high = np.einsum("nji,nj->ni", R2, t2)[:, 1]
    print(f"{len(x)} points in all; the phone went {high.min():.2f} to {high.max():.2f} m over the floor")


if __name__ == "__main__":
    main()
