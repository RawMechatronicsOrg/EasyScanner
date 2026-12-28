"""The bundle adjustment: the kept pictures' poses and the points' places found together from all their sightings.

Every sighting pulls on the pose of its picture and on the place of its point. The points are many but do not
pull on each other, so they are eliminated and what is left to solve is six numbers a picture.
"""

import numpy as np

from geom import exp, log, ortho


def _sum(at, a, n):
    """Sums of the rows of `a` by their number `at` (< n)."""
    flat = a.reshape(len(a), -1)
    return np.stack([np.bincount(at, flat[:, k], n) for k in range(flat.shape[1])], 1).reshape(n, *a.shape[1:])


def look(f, R, T, X, z, k, p):
    """Errors (n, 2; px) of the sightings of the points `p` along the rays `z` from the pictures `k`, and the points in their cameras."""
    Y = np.einsum("nij,nj->ni", R[k], X[p]) + T[k]
    return f * (Y[:, :2] / np.maximum(Y[:, 2:], 1.0) - z), Y


def slopes(f, R, Y, k):
    """d(px)/d(turn, shift of the camera) (n, 2, 6) and d(px)/d(place) (n, 2, 3)."""
    iz = 1 / np.maximum(Y[:, 2], 1.0)
    J = np.zeros((len(Y), 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = f * iz
    J[:, :, 2] = -f * Y[:, :2] * (iz**2)[:, None]
    x, y, z = Y.T
    turn = np.stack([J[:, :, 2] * y[:, None] - J[:, :, 1] * z[:, None], J[:, :, 0] * z[:, None] - J[:, :, 2] * x[:, None], J[:, :, 1] * x[:, None] - J[:, :, 0] * y[:, None]], 2)
    return np.concatenate([turn, J], 2), J @ R[k]


def adjust(f, R, T, free, X, H0, z, W, k, p, turns=(), iters=5, robust=2.0):
    """`R`, `T`: the pictures' poses, those of `free` may move. `X`: the points, `H0` (3x3 each) how firmly each is held
    where it is. Sighting i is of point p[i] by picture k[i] along the ray z[i] (x/z, y/z), with the information W[i] (1/px2).
    `turns`: (a, b, G, w), the picture b was turned by G from the picture a, known with the information w (1/rad2).
    Returns R, T, X, each point's information (3x3, 1/mm2) and each sighting's error in its own sigmas."""
    R, T, X, X0 = R.copy(), T.copy(), X.copy(), X.copy()
    n, slot = len(X), np.full(len(R), -1)
    slot[free] = np.arange(len(free))
    m, s = len(free), slot[k]
    moves = s >= 0
    for it in range(iters + 1):
        r, Y = look(f, R, T, X, z, k, p)
        e2 = np.einsum("ni,nij,nj->n", r, W, r)
        w = W / (1 + e2 / robust**2)[:, None, None]
        Jc, Jx = slopes(f, R, Y, k)
        wJx = w @ Jx
        Hx = _sum(p, Jx.transpose(0, 2, 1) @ wJx, n) + H0
        if it == iters:
            return R, T, X, Hx, np.sqrt(e2)
        gx = _sum(p, np.einsum("nki,nk->ni", wJx, r), n) + np.einsum("nij,nj->ni", H0, X - X0)
        Hi = np.linalg.inv(Hx)
        dc = np.zeros((m, 6))
        if m:
            Jm, wJm = Jc[moves], w[moves] @ Jc[moves]
            Hc = _sum(s[moves], Jm.transpose(0, 2, 1) @ wJm, m) + 1e-6 * np.eye(6)
            gc = _sum(s[moves], np.einsum("nki,nk->ni", wJm, r[moves]), m)
            # what each picture and each point share; most share nothing, but for a few dozen pictures this is quick
            C = _sum(s[moves] * n + p[moves], wJm.transpose(0, 2, 1) @ Jx[moves], m * n).reshape(m, n, 6, 3)
            CH = np.einsum("mnij,njk->mnik", C, Hi)
            S = -(CH.transpose(0, 2, 1, 3).reshape(6 * m, -1) @ C.transpose(0, 2, 1, 3).reshape(6 * m, -1).T)
            blocks = S.reshape(m, 6, m, 6)
            blocks[np.arange(m), :, np.arange(m)] += Hc
            for a, b, G, tie in turns:
                e, a, b = log(R[b] @ (G @ R[a]).T), slot[a], slot[b]
                for c, D in ((a, -G), (b, np.eye(3))):
                    if c >= 0:
                        blocks[c, :3, c, :3] += tie * np.eye(3)
                        gc[c, :3] += tie * D.T @ e
                if a >= 0 and b >= 0:
                    blocks[a, :3, b, :3] -= tie * G.T
                    blocks[b, :3, a, :3] -= tie * G
            dc = -np.linalg.solve(S, (gc - np.einsum("mnij,nj->mi", CH, gx)).ravel()).reshape(m, 6)
            gx = gx + np.einsum("mnij,mi->nj", C, dc)
            dR = exp(dc[:, :3])
            R[free], T[free] = dR @ R[free], np.einsum("nij,nj->ni", dR, T[free]) + dc[:, 3:]
        dx = -np.einsum("nij,nj->ni", Hi, gx)
        # a point hardly seen from two sides may be thrown far: a step at a time
        X += dx * np.minimum(1, 50 / np.maximum(np.linalg.norm(dx, axis=1), 1e-9))[:, None]
        R[free] = np.array([ortho(a) for a in R[free]]).reshape(-1, 3, 3)
