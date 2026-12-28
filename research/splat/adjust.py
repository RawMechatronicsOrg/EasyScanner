"""Step 3. Metres. The scale of COLMAP's model by the laser's ranges, then all poses and points solved once more with the
ranges among the measurements, so that the scale holds everywhere and not on average.

    python adjust.py <work folder>

Leaves scene.npz (names, R, t, points X with colours C, the screens) and seen.npz (which frame sees which point where).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import screens
from common import Work, beside_line, read_model, tenths

T = torch.float64
SURE = 0.012      # of a range: the plane's own error, and that the point lies beside the line, not on it
PX, RANGES = 1.5, 2.0      # where Cauchy's loss begins to let go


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
    return torch.eye(3, dtype=w.dtype, device=w.device) + torch.sin(a) * k + (1 - torch.cos(a)) * k @ k


def add_up(size, index, x):
    return torch.zeros(size, *x.shape[1:], dtype=x.dtype, device=x.device).index_add_(0, index, x)


def times(a, x):
    return (a @ x[..., None])[..., 0]


def solve(R, t, X, cam, pt, uv, z, focal, dev, rounds=40):
    """Bundle adjustment, the points taken out of the equations. `uv` on the plane z = 1, `z` the laser's range or NaN.

    Returns R, t, X and each sighting's error in pixels. The first camera stays."""
    o = np.lexsort((cam, pt))
    back = np.argsort(o)
    cam, pt, uv, z = cam[o], pt[o], uv[o], z[o]
    start = np.searchsorted(pt, np.arange(len(X) + 1))
    n = np.diff(start)
    # every two sightings of one point tie two cameras
    a = np.repeat(np.arange(len(pt)), np.repeat(n, n))
    b = np.concatenate([np.tile(np.arange(start[i], start[i + 1]), n[i]) for i in range(len(X))])
    has = torch.tensor(np.isfinite(z), device=dev)
    cam, pt, a, b = (torch.tensor(x, dtype=torch.long, device=dev) for x in (cam, pt, a, b))
    R, t, X, uv, z = (torch.tensor(np.asarray(x), dtype=T, device=dev) for x in (R, t, X, uv, np.nan_to_num(z, nan=1.0)))
    cams, eye = len(R), torch.eye(6, dtype=T, device=dev)
    every = torch.arange(cams, device=dev)

    def off(R, t, X):
        x = times(R[cam], X[pt]) + t[cam]
        return x, focal * (x[:, :2] / x[:, 2:].clamp(min=0.02) - uv), (x[:, 2] - z) / (SURE * z)

    def cost(R, t, X):
        _, e, d = off(R, t, X)
        return float((PX**2 * torch.log1p((e**2).sum(1) / PX**2)).sum() + (RANGES**2 * torch.log1p(d[has] ** 2 / RANGES**2)).sum())

    damp, now, t0 = 1e-4, cost(R, t, X), time.time()
    for turn_no in range(rounds):
        x, e, d = off(R, t, X)
        w = 1 / (1 + (e**2).sum(1) / PX**2)
        w = torch.stack([w, w, torch.where(has, 1 / (1 + d**2 / RANGES**2), torch.zeros_like(d))], 1)
        iz = 1 / x[:, 2].clamp(min=0.02)
        J = torch.zeros(len(x), 3, 3, dtype=T, device=dev)
        J[:, 0, 0] = J[:, 1, 1] = focal * iz
        J[:, 0, 2], J[:, 1, 2] = -focal * x[:, 0] * iz**2, -focal * x[:, 1] * iz**2
        J[:, 2, 2] = 1 / (SURE * z)
        Jc, Jp, r = torch.cat([-J @ cross(x), J], 2), J @ R[cam], torch.cat([e, d[:, None]], 1)
        WJc, WJp = (Jc * w[..., None]).transpose(1, 2), (Jp * w[..., None]).transpose(1, 2)
        U, V, W = add_up(cams, cam, WJc @ Jc), add_up(len(X), pt, WJp @ Jp), WJc @ Jp
        gc, gp = -add_up(cams, cam, times(WJc, r)), -add_up(len(X), pt, times(WJp, r))
        while True:
            Vi = torch.linalg.inv(V + torch.diag_embed(damp * torch.diagonal(V, dim1=1, dim2=2) + 1e-6))
            Y = W @ Vi[pt]
            S = torch.zeros(cams * cams, 36, dtype=T, device=dev)
            for k in range(0, len(a), 1_500_000):
                i, j = a[k:k + 1_500_000], b[k:k + 1_500_000]
                S.index_add_(0, cam[i] * cams + cam[j], -(Y[i] @ W[j].transpose(1, 2)).reshape(-1, 36))
            S = S.reshape(cams, cams, 6, 6)
            S[every, every] += U + torch.diag_embed(damp * torch.diagonal(U, dim1=1, dim2=2) + 1e-6)
            S[0, 0] += 1e9 * eye
            g = gc - add_up(cams, cam, times(Y, gp[pt]))
            dc = torch.cholesky_solve(g.reshape(-1, 1), torch.linalg.cholesky(S.permute(0, 2, 1, 3).reshape(6 * cams, 6 * cams))).reshape(cams, 6)
            dp = times(Vi, gp - add_up(len(X), pt, times(W.transpose(1, 2), dc[cam])))
            by = turn(dc[:, :3])
            R2, t2, X2 = by @ R, times(by, t) + dc[:, 3:], X + dp
            new = cost(R2, t2, X2)
            if new < now or damp > 1e6:
                break
            damp *= 6
        if new >= now:
            break
        done = now - new < 2e-6 * now
        R, t, X, now, damp = R2, t2, X2, new, max(damp / 5, 1e-9)
        if done:
            break
    _, e, d = off(R, t, X)
    e = e.norm(dim=1)
    print(f"  {turn_no + 1} rounds, {time.time() - t0:.0f} s: {float(e.median()):.3f} px, the ranges off by {100 * SURE * float(d[has].abs().median()):.2f} % (medians)", flush=True)
    return (x.cpu().numpy() for x in (R, t, X, e[torch.tensor(back, device=dev)]))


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
    R, t, X, e = solve(R, t, X, cam, pt, uv, z, work.K[0, 0], a.device)
    glow = screens.place(work, names, R, t)
    if len(glow):
        lit = np.zeros(len(cam), bool)
        for i in range(len(names)):
            m, k = screens.mask(work, glow, R[i], t[i]), np.flatnonzero(cam == i)
            q = work.flat(uv[k]).round().astype(int).clip(0, [work.w - 1, work.h - 1])
            lit[k] = m[q[:, 1], q[:, 0]]
        print(f"{lit.sum()} sightings on the screens left out")
        cam, pt, uv, z = cam[~lit], pt[~lit], uv[~lit], z[~lit]
        R, t, X, e = solve(R, t, X, cam, pt, uv, z, work.K[0, 0], a.device)
        glow = screens.place(work, names, R, t)
    depth = np.einsum("nj,nj->n", R[cam, 2], X[pt]) + t[cam, 2]
    k = np.isfinite(z)
    q, order = depth[k] / z[k], np.argsort(z[k])
    print("model to laser, over the walk by tenths:", tenths(q))
    print("               from the nearest to the farthest:", tenths(q[order]))
    count = np.bincount(pt, minlength=len(X))
    keep = (count >= 3) & (np.bincount(pt, e, minlength=len(X)) / np.maximum(count, 1) < 2)
    new, k = np.cumsum(keep) - 1, keep[pt]
    np.savez(work / "scene.npz", names=names, R=R, t=t, X=X[keep], C=C[keep], screens=glow)
    np.savez(work / "seen.npz", cam=cam[k], pt=new[pt[k]], uv=uv[k], px=e[k])
    c = -np.einsum("nji,nj->ni", R, t)
    print(f"the walk: {np.linalg.norm(np.diff(c, axis=0), axis=1).sum():.1f} m, within {np.ptp(c, 0).round(2)} m; {keep.sum()} points kept")


if __name__ == "__main__":
    main()
