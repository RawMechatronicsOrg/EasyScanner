"""Up to where the way is tied to what was seen long before: what comes after hangs on the tracker alone, and may stand beside the room. And which of a new way is to be
believed at all."""

import numpy as np
from scipy.spatial.transform import Rotation

from from_walk import off_line
from places import MOVE, SLIPS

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


# times the tracker's own doubt that a way may be off its motion. Ways that were right had 2.4 at most where the tracker hardly drifts and 5.7 where it slipped by 7 cm and 3 deg;
# and so many places known again, no two of one picture, that must say so where it is more
FAR_OFF, PLACES = 6.0, 2


def believed(places, got):
    """Of what places.Places.solve gives (the frames' numbers, the tracker's poses, the mended) which pictures are to be believed. Where a way is further from the tracker's
    motion than its doubt allows, from one picture to the next or to the sixth after it, it falls apart into two; and a part that nobody knows again from the part the walk
    began with, or from what is tied to that, stays with the tracker. With a board each of the tracker's maps is a part of its own, for what went wrong in the one
    before is none of its business; it is known where it lies as the board has it."""
    n, told, new = got
    all_, links = {k.n: k for k in list(places.keys)}, dict(places.links)
    keys, part = [all_[i] for i in n.tolist()], np.zeros(len(n), int)
    doubt, leg, off = np.array([k.doubt for k in keys]), np.array([k.leg for k in keys]), []
    for step in (1, 6):
        went, goes = (P[step:] @ np.linalg.inv(P[:-step]) for P in (told, new))
        unsure = np.sqrt(np.maximum(doubt[step:] - doubt[:-step], 0))
        turn = Rotation.from_matrix(goes[:, :3, :3] @ went[:, :3, :3].transpose(0, 2, 1)).magnitude() / np.radians(0.08 + 0.12 * unsure)
        move = np.linalg.norm(goes[:, :3, 3] - went[:, :3, 3], axis=1) / (0.002 + MOVE * unsure)
        off.append(np.where(leg[step:] == leg[:-step], np.maximum(turn, move), 0))  # each map of the tracker's begins at the board, or was laid by what is seen in it
    breaks = off[0] > FAR_OFF
    for i in np.flatnonzero(off[1] > FAR_OFF):  # it bends, a little from each to the next: from where that begins
        if not breaks[max(i - 6, 0):i + 6].any():
            breaks[i] = True
    if not places.alone:
        breaks |= leg[1:] != leg[:-1]
    if not breaks.any():
        return np.ones(len(n), bool)
    part[1:] = np.cumsum(breaks)
    at, known = {k.n: i for i, k in enumerate(keys)}, {}
    for (a, b), m in links.items():
        if m is not None and len(m[0]) >= MANY and a in at and b in at and part[at[a]] != part[at[b]]:
            i, j = at[a], at[b]
            m = np.c_[np.zeros(len(m[0]), int), np.ones(len(m[0]), int), m[0], m[1]]
            if np.median(off_line(m, np.array([0, len(keys[i].q)]), np.concatenate([keys[i].q, keys[j].q]), new[[i, j], :3, :3], new[[i, j], :3, 3], places.focal)) < FITS:
                known.setdefault((part[i], part[j]), []).append((i, j))
    first, surest = 0 if places.alone else places._begun(keys)[0], {}
    begins = [k.t < keys[first].t + LONG_S and (places.alone or k.leg == keys[first].leg) for k in keys]
    there, more = set(), {int(np.bincount(part[begins]).argmax())}
    for tie in places.by_board(keys):  # of each part the one that is surest: later ones allow for much
        p = int(part[tie[6]])
        if p not in surest or tie[5] < surest[p][5]:
            surest[p] = tie
    for p, (i, j, turn, sure, move, near, k) in surest.items():
        goes, far = new[j] @ np.linalg.inv(new[i]), FAR_OFF if k == 0 or leg[k - 1] != leg[k] else SLIPS  # what broke off within a map is heard with more care
        if np.linalg.norm(goes[:3, 3] - move) < far * near and Rotation.from_matrix(goes[:3, :3] @ turn.T).magnitude() < far * sure:
            more.add(p)
    while more:
        there |= more
        more = set()
        for p in set(part.tolist()) - there:
            some = []
            for i, j in (x for (a, b), pairs in known.items() if a == p and b in there or b == p and a in there for x in pairs):
                if all(i != u and j != v for u, v in some):
                    some.append((i, j))
            if len(some) >= PLACES:
                more.add(p)
    return np.isin(part, list(there))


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
