"""Step 3. Metres. The scale of COLMAP's model by the laser's ranges, then all poses and points solved once more with the
ranges among the measurements, so that the scale holds everywhere and not on average, and with the turns by the phone's
gyroscope, which hold the cameras before a blank wall.

    python bundle.py <work folder>

Leaves scene.npz (names, R, t, points X with colours C, the screens) and seen.npz (which frame sees which point where).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import screens
from common import Work, beside_line, read, read_model, tenths
from turns import off, turns

T = torch.float64
SURE = 0.012      # of a range: the plane's own error, and that the point lies beside the line, not on it
PX, RANGES = 1.5, 2.0      # where Cauchy's loss begins to let go
AT_ONCE = 50_000  # pairs of sightings: the card does nothing else until it is through with a piece


def scale(work, images, points):
    """Metres to a unit of the model: ranges of the line against the depth of the points beside it."""
    ratio, frames = [], []
    for n, (r, t, o) in images.items():
        good = np.array([points[int(i)][2] < 1.2 and points[int(i)][3] >= 4 for i in o[:, 2]], bool)
        if not good.any():
            continue
        x = np.array([points[int(i)][0] for i in o[good, 2]]) @ r.T + t
        u, v, z, _ = work.line(n)
        q = beside_line(u, v, z, o[good, :2], off=26) / x[:, 2]
        q = q[np.isfinite(q) & (x[:, 2] > 0)]
        ratio.append(q)
        if len(q) >= 3:
            frames.append(np.median(q))
    q = np.concatenate(ratio)
    s = np.median(q)
    s = np.median(q[np.abs(q / s - 1) < 0.15])
    print(f"scale: {1000 * s:.2f} mm to a unit, by {len(q)} points in {len(frames)} frames; over the walk by tenths {tenths(np.array(frames) / s)}")
    return s


def cross(x):
    o = torch.zeros(len(x), dtype=x.dtype, device=x.device)
    return torch.stack([o, -x[:, 2], x[:, 1], x[:, 2], o, -x[:, 0], -x[:, 1], x[:, 0], o], 1).reshape(-1, 3, 3)


def turn(w):
    a = w.norm(dim=1, keepdim=True).clamp(min=1e-12)
    k = cross(w / a)
    a = a[..., None]
    return torch.eye(3, dtype=w.dtype, device=w.device) + torch.sin(a) * k + (1 - torch.cos(a)) * by_each(k, k)


def add_up(size, index, x):
    return torch.zeros(size, *x.shape[1:], dtype=x.dtype, device=x.device).index_add_(0, index, x)


def by_each(a, b):
    """The products of many small matrices, (n, i, k) and (n, k, j)."""
    if a.device.type == "cpu":
        return a @ b
    return (a[:, :, None] * b.transpose(1, 2)[:, None]).sum(3)  # what `@` calls on a card takes eight times as long for ones so small


def times(a, x):
    return by_each(a, x[..., None])[..., 0]


def equals(S, g):
    """x where S x = g. Of S, which is symmetric, the lower half is read, and S is used up. A card factors it in single precision ten times as fast as in double;
    with that for a guide a few rounds in double (conjugate gradients) lead to the same x. Where they do not, and on a processor, it is done in double."""
    d = S.diagonal().rsqrt()
    r = g * d
    S.mul_(d[:, None]).mul_(d).tril_()
    if S.is_cuda:
        F = S.float()
        F.diagonal().add_(1e-6)  # what is held by next to nothing would be lost in the rounding
        L, bad = torch.linalg.cholesky_ex(F)
        x, p, was, first = torch.zeros_like(r), 0, 1, None
        for _ in range(0 if bad else 40):
            z = torch.cholesky_solve(r.float()[:, None], L)[:, 0].to(T)
            now = r @ z
            first = now if first is None else first
            if now <= 1e-16 * first:
                return x * d
            p = z + now / was * p
            q = S @ p + p @ S - p  # the half and its mirror image have the diagonal twice, and it is 1
            step, was = now / (p @ q), now
            x, r = x + step * p, r - step * q
    return torch.cholesky_solve((g * d)[:, None], torch.linalg.cholesky(S))[:, 0] * d


def unturn(E):
    """The rotation vectors of rotations of less than half a turn."""
    v = torch.stack([E[:, 2, 1] - E[:, 1, 2], E[:, 0, 2] - E[:, 2, 0], E[:, 1, 0] - E[:, 0, 1]], 1) / 2
    s = v.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return v / s * torch.atan2(s[:, 0], (E.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2)[:, None]


def solve(R, t, X, cam, pt, uv, z, focal, dev, tied=None, rounds=80, px=PX, loose=None, say=True, rest=0.0, enough=2e-6):
    """Bundle adjustment, the points taken out of the equations. `uv` on the plane z = 1, `z` the laser's range or NaN,
    `tied` what else tells how one camera stands to another: (one, two, the turns from one to two, how sure, rad), as the gyroscope does,
    and where it is known also (the moves, m, how sure, m): x_two = turn x_one + move.
    `px`: where the loss of a sighting begins to let go; `loose`: so many times its sureness a tie may be off before it is let go
    too (None: it never is).

    `rest`: between its rounds it rests for so many times as long as the last took: others have work for the card that cannot wait.
    `enough`: it ends with the round that takes no more than such a share off what all of it costs.
    No camera sees a point twice.

    Returns R, t, X and each sighting's error in pixels. The first camera stays."""
    o = np.lexsort((cam, pt))
    back = np.argsort(o)
    cam, pt, uv, z = cam[o], pt[o], uv[o], z[o]
    start = np.searchsorted(pt, np.arange(len(X) + 1))
    # every two sightings of one point tie two cameras. What they add to the equations is the same seen from either: here each with itself and those after it,
    # which are of later cameras, so it is the lower half
    after = start[pt + 1] - np.arange(len(pt))
    a = np.repeat(np.arange(len(pt)), after)
    b = np.arange(len(a)) - np.repeat(np.cumsum(after) - after, after) + a
    has = torch.tensor(np.isfinite(z), device=dev)
    cam, pt, a, b = (torch.tensor(x, dtype=torch.long, device=dev) for x in (cam, pt, a, b))
    R, t, X, uv, z = (torch.tensor(np.asarray(x), dtype=T, device=dev) for x in (R, t, X, uv, np.nan_to_num(z, nan=1.0)))
    cams, eye = len(R), torch.eye(6, dtype=T, device=dev)
    every = torch.arange(cams, device=dev)

    if tied is None:
        tied = [], [], np.zeros((0, 3, 3)), []
    if len(tied) == 4:
        tied = *tied, np.zeros((len(tied[0]), 3)), np.full(len(tied[0]), np.inf)
    one, two = (torch.tensor(np.asarray(x), dtype=torch.long, device=dev) for x in tied[:2])
    D, sure, step, near = (torch.tensor(np.asarray(x), dtype=T, device=dev) for x in tied[2:])

    def slip(R, t):
        """What the ties have against the cameras, turn and move, and how these do stand to each other."""
        M = by_each(R[two], R[one].transpose(1, 2))
        m = t[two] - times(M, t[one])
        return torch.cat([unturn(by_each(M, D.transpose(1, 2))) / sure[:, None], (m - step) / near[:, None]], 1), M, m

    def holds(g):
        """What each tie has to say yet, and what all of them cost."""
        s = (g**2).sum(1)
        return (torch.ones_like(s), s) if loose is None else (1 / (1 + s / loose**2), loose**2 * torch.log1p(s / loose**2))

    def errors(R, t, X):
        x = times(R[cam], X[pt]) + t[cam]
        return x, focal * (x[:, :2] / x[:, 2:].clamp(min=0.02) - uv), (x[:, 2] - z) / (SURE * z)

    def cost(R, t, X):
        _, e, d = errors(R, t, X)
        return float(holds(slip(R, t)[0])[1].sum() + (px**2 * torch.log1p((e**2).sum(1) / px**2)).sum() + (RANGES**2 * torch.log1p(d[has] ** 2 / RANGES**2)).sum())

    damp, now, t0 = 1e-4, cost(R, t, X), time.time()
    begun = time.monotonic()
    for turn_no in range(rounds):
        if rest:
            time.sleep(rest * (time.monotonic() - begun))
            begun = time.monotonic()
        x, e, d = errors(R, t, X)
        w = 1 / (1 + (e**2).sum(1) / px**2)
        w = torch.stack([w, w, torch.where(has, 1 / (1 + d**2 / RANGES**2), torch.zeros_like(d))], 1)
        iz = 1 / x[:, 2].clamp(min=0.02)
        J = torch.zeros(len(x), 3, 3, dtype=T, device=dev)
        J[:, 0, 0] = J[:, 1, 1] = focal * iz
        J[:, 0, 2], J[:, 1, 2] = -focal * x[:, 0] * iz**2, -focal * x[:, 1] * iz**2
        J[:, 2, 2] = 1 / (SURE * z)
        Jc, Jp, r = torch.cat([-by_each(J, cross(x)), J], 2), by_each(J, R[cam]), torch.cat([e, d[:, None]], 1)
        WJc, WJp = (Jc * w[..., None]).transpose(1, 2), (Jp * w[..., None]).transpose(1, 2)
        U, V, W = add_up(cams, cam, by_each(WJc, Jc)), add_up(len(X), pt, by_each(WJp, Jp)), by_each(WJc, Jp)
        gc, gp = -add_up(cams, cam, times(WJc, r)), -add_up(len(X), pt, times(WJp, r))
        # what the second camera does adds to the slip, what the first does takes away, seen from the second
        g, M, m = slip(R, t)
        J1, J2 = torch.zeros(2, len(g), 6, 6, dtype=T, device=dev)
        J1[:, :3, :3], J1[:, 3:, 3:] = -M / sure[:, None, None], -M / near[:, None, None]
        J2[:, :3, :3], J2[:, 3:, 3:] = eye[:3, :3] / sure[:, None, None], eye[:3, :3] / near[:, None, None]
        J2[:, 3:, :3] = -cross(m) / near[:, None, None]
        h1, h2 = ((J * holds(g)[0][:, None, None]).transpose(1, 2) for J in (J1, J2))
        U += add_up(cams, one, by_each(h1, J1)) + add_up(cams, two, by_each(h2, J2))
        gc -= add_up(cams, one, times(h1, g)) + add_up(cams, two, times(h2, g))
        tie = by_each(h2, J1)
        while True:
            Vi = torch.linalg.inv(V + torch.diag_embed(damp * torch.diagonal(V, dim1=1, dim2=2) + 1e-6))
            Y = by_each(W, Vi[pt])
            S = torch.zeros(cams * cams, 36, dtype=T, device=dev)
            for k in range(0, len(a), AT_ONCE):
                i, j = a[k:k + AT_ONCE], b[k:k + AT_ONCE]
                S.index_add_(0, cam[j] * cams + cam[i], -by_each(Y[j], W[i].transpose(1, 2)).reshape(-1, 36))
            S = S.reshape(cams, cams, 6, 6)
            S[two, one] += tie
            S[one, two] += tie.transpose(1, 2)
            S[every, every] += U + torch.diag_embed(damp * torch.diagonal(U, dim1=1, dim2=2) + 1e-6)
            S[0, 0] += 1e9 * eye
            g = gc - add_up(cams, cam, times(Y, gp[pt]))
            dc = equals(S.permute(0, 2, 1, 3).reshape(6 * cams, 6 * cams), g.reshape(-1)).reshape(cams, 6)
            dp = times(Vi, gp - add_up(len(X), pt, times(W.transpose(1, 2), dc[cam])))
            by = turn(dc[:, :3])
            R2, t2, X2 = by_each(by, R), times(by, t) + dc[:, 3:], X + dp
            new = cost(R2, t2, X2)
            if new < now or damp > 1e6:
                break
            damp *= 6
        if new >= now:
            break
        done = now - new < enough * now
        R, t, X, now, damp = R2, t2, X2, new, max(damp / 5, 1e-9)
        if done:
            break
    _, e, d = errors(R, t, X)
    e = e.norm(dim=1)
    if say:
        print(f"  {turn_no + 1} rounds, {time.time() - t0:.0f} s: {float(e.median()):.3f} px, the ranges off by {100 * SURE * float(d[has].abs().median()):.2f} % (medians)", flush=True)
    return (x.cpu().numpy() for x in (R, t, X, e[torch.tensor(back, device=dev)]))


def carried(R0, t0, when, there, R, t):
    """Poses for the frames too bare to be solved for: the way they were on (`R0`, `t0`, all frames), moved as the solved ones
    before and after them in time were (`there`, with `R`, `t`). All frames' poses."""
    R1, t1 = R0.copy(), t0.copy()
    R1[there], t1[there] = R, t
    k, bare = np.flatnonzero(there)[np.argsort(when[there])], np.flatnonzero(~there)
    j = np.searchsorted(when[k], when[bare])
    a, b = k[(j - 1).clip(0)], k[j.clip(max=len(k) - 1)]
    w = np.where(a == b, 0, (when[bare] - when[a]) / np.maximum(when[b] - when[a], 1))
    c0 = -np.einsum("nji,nj->ni", R0, t0)
    by = []
    for q in (a, b):
        turned = R1[q].transpose(0, 2, 1) @ R0[q]      # the old room to the new one
        by.append((R0[bare] @ turned.transpose(0, 2, 1), np.einsum("nij,nj->ni", turned, c0[bare] - c0[q]) - np.einsum("nji,nj->ni", R1[q], t1[q])))
    r = Rotation.from_rotvec(w[:, None] * Rotation.from_matrix(by[1][0] @ by[0][0].transpose(0, 2, 1)).as_rotvec()).as_matrix() @ by[0][0]
    c = (1 - w)[:, None] * by[0][1] + w[:, None] * by[1][1]
    R1[bare], t1[bare] = r, -np.einsum("nij,nj->ni", r, c)
    return R1, t1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    work = Work(a.work)
    images, points = read_model(work / "colmap" / "model")
    s = scale(work, images, points)
    names, ids = sorted(images), {k: i for i, k in enumerate(points)}
    R, t = np.array([images[n][0] for n in names]), np.array([images[n][1] for n in names]) * s
    X, C = np.array([v[0] for v in points.values()]) * s, np.array([v[1] for v in points.values()])
    cam, pt, uv, z = [], [], [], []
    for i, n in enumerate(names):
        o = images[n][2]
        j, k = np.unique([ids[int(x)] for x in o[:, 2]], return_index=True)
        u, v, r, _ = work.line(n)
        cam.append(np.full(len(j), i))
        pt.append(j)
        uv.append(work.normal(o[k, :2]))
        z.append(beside_line(u, v, r, o[k, :2]))
    cam, pt, uv, z = (np.concatenate(x) for x in (cam, pt, uv, z))
    print(f"{len(names)} frames, {len(X)} points, {len(cam)} sightings, {np.isfinite(z).sum()} ranges of the laser")
    tied = turns(work, names, R)
    before = off(tied, R) if tied else None
    R, t, X, e = solve(R, t, X, cam, pt, uv, z, work.K[0, 0], a.device, tied)
    glow = screens.place(work, names, R, t)
    if len(glow):
        lit = np.zeros(len(cam), bool)
        for i in range(len(names)):
            m, k = screens.mask(work, glow, R[i], t[i]), np.flatnonzero(cam == i)
            q = work.flat(uv[k]).round().astype(int).clip(0, [work.w - 1, work.h - 1])
            lit[k] = m[q[:, 1], q[:, 0]]
        print(f"{lit.sum()} sightings on the screens left out")
        cam, pt, uv, z = cam[~lit], pt[~lit], uv[~lit], z[~lit]
        R, t, X, e = solve(R, t, X, cam, pt, uv, z, work.K[0, 0], a.device, tied)
        glow = screens.place(work, names, R, t)
    if tied:
        after = off(tied, R)
        print(f"off the gyroscope's turns by more than 1 deg: {(before > 1).sum()} of {len(before)} pairs, now {(after > 1).sum()}; the worst {before.max():.1f} deg, now {after.max():.1f}")
    depth = np.einsum("nj,nj->n", R[cam, 2], X[pt]) + t[cam, 2]
    k = np.isfinite(z)
    q, order = depth[k] / z[k], np.argsort(z[k])
    print("model to laser, over the walk by tenths:", tenths(q))
    print("               from the nearest to the farthest:", tenths(q[order]))
    count = np.bincount(pt, minlength=len(X))
    keep = (count >= 3) & (np.bincount(pt, e, minlength=len(X)) / np.maximum(count, 1) < 2)
    new, k = np.cumsum(keep) - 1, keep[pt]
    if (work / "way.npz").exists():
        # from_walk.py knows where the bare ones were, too
        way = read(work / "way.npz")
        every = [str(n) for n in way["names"]]
        at = {n: i for i, n in enumerate(every)}
        order = np.array([at[n] for n in names])
        there = np.zeros(len(every), bool)
        there[order] = True
        o = np.argsort(order)
        R, t = carried(way["R"], way["t"], way["when"], there, R[o], t[o])
        print(f"{(~there).sum()} bare frames carried along between their neighbours")
        names, cam = every, order[cam]
    np.savez(work / "scene.npz", names=names, R=R, t=t, X=X[keep], C=C[keep], screens=glow)
    np.savez(work / "seen.npz", cam=cam[k], pt=new[pt[k]], uv=uv[k], px=e[k])
    c = -np.einsum("nji,nj->ni", R, t)
    print(f"the walk: {np.linalg.norm(np.diff(c, axis=0), axis=1).sum():.1f} m, within {np.ptp(c, 0).round(2)} m; {keep.sum()} points kept")


if __name__ == "__main__":
    main()
