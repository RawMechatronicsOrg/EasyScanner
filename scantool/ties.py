"""Up to where the way is tied to what was seen long before. What comes after hangs on the tracker alone, and may stand beside the room."""

import numpy as np

from from_walk import off_line

LONG_S, MANY, FITS = 20.0, 30, 3.0  # s before; matches; px that they may be off the way at the median: a place that is known again and does not fit is no tie yet


def tied(places, mend):
    """The number of the last frame that is held by something old, by the pictures and links of `places` (places.Places) and the way `mend`. The first seconds are the board's."""
    keys, links = list(places.keys), dict(places.links)  # as they are now: others add to them meanwhile
    at, last = {k.n: k for k in keys}, max([k.n for k in keys if k.t <= keys[0].t + LONG_S], default=-1)
    for a, b in sorted((k for k, m in links.items() if m is not None and len(m[0]) >= MANY), key=lambda k: -k[1]):
        if b <= last:
            break
        if a in at and b in at and at[b].t - at[a].t > LONG_S:
            a, b, (i, j) = at[a], at[b], links[a, b]
            P = mend.poses([a.n, b.n], np.array([a.pose, b.pose]))
            m = np.c_[np.zeros(len(i), int), np.ones(len(i), int), i, j]
            if np.median(off_line(m, np.array([0, len(a.q)]), np.concatenate([a.q, b.q]), P[:, :3, :3], P[:, :3, 3], places.focal)) < FITS:
                return b.n
    return last


AHEAD = np.array([[0, 0, 0], [0, 0, 1.2], [0.6, 0, 1.2], [0, 0.6, 1.2]])  # what stands for a camera: where it is and what it looks at, m


def laid(got, before, held):
    """What places.Places.solve gives, laid upon the way `before` (settle.Mend) as a whole: by the pictures up to the frame `held` (`tied`), and of these by the half that
    agree best. The solve leaves open where all of it stands, and a room that is moved as a whole is put together anew for nothing. By all pictures it must
    not be: the end of the walk, that nothing old holds, may be more than half of them, and would draw the room after it."""
    n, told, new = got
    k = n <= held
    k = k if k.sum() >= 3 else np.ones(len(n), bool)
    X, Y = (np.einsum("nji,nkj->nki", P[:, :3, :3], AHEAD[None] - P[:, None, :3, 3]) for P in (new[k], before.poses(n[k], told[k])))
    near, M = np.ones(len(X), bool), np.eye(4)
    for _ in range(12):
        x, y = X[near].reshape(-1, 3), Y[near].reshape(-1, 3)
        u, _, v = np.linalg.svd((y - y.mean(0)).T @ (x - x.mean(0)))
        R = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
        t = y.mean(0) - R @ x.mean(0)
        off = np.linalg.norm(X @ R.T + t - Y, axis=2).mean(1)
        now = off <= np.median(off)
        if (now == near).all():
            break
        near = now
    M[:3, :3], M[:3, 3] = R.T, -R.T @ t  # the poses turn the other way than the points
    return n, told, new @ M
