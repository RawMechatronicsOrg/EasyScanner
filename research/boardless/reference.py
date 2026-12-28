"""The best poses the board can give for a strobed film, to judge a tracker by.

  python reference.py CAPTURE [--until S] [--out FILE.npz]

A print does not lie flat and a lens calibrated in half a minute is rough: both bend the board's own pose
by a millimetre. Here every frame's pose, the lens and the real place of each corner of the board are found
at once (a bundle adjustment), from the frames a flash lit, each one moment for the whole picture.
`--until` uses the film's first seconds only: what a scanner would know of its board and lens by then. A few
seconds tell the lens badly: `--lens` takes it from another film of the same phone, as a scanner would.
"""

import argparse
import itertools
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse

import sequence
from board import BoardPose
from geom import Camera, exp, ortho, project, skew, solve_pose

INLIER = 1.2


def look(seq, start=None, stop=None, keep=None):
    """[(ts_ns, t, corner numbers, px)] of the lit frames that show the board; kept in the file `keep` for the next time."""
    if keep and Path(keep).is_file():
        return [r for r in pickle.loads(Path(keep).read_bytes()) if (start is None or r[1] >= start) and (stop is None or r[1] < stop)]
    local = threading.local()

    def one(f):
        if not hasattr(local, "bp"):
            local.bp = BoardPose(seq.cam, seq.board)
        c = local.bp.corners(f.grey) if f.lit and f.readout == 0 else None
        if c is None:
            return None
        n = np.linalg.norm(local.bp.points[:, None] - c[0][None], axis=2).argmin(0)
        return f.ts_ns, f.t, n, c[1]

    done, frames = [], seq.frames(start, stop)
    with ThreadPoolExecutor(8) as ex:
        while part := list(itertools.islice(frames, 64)):
            done += [r for r in ex.map(one, part) if r]
    if keep and start is None and stop is None:
        Path(keep).write_bytes(pickle.dumps(done))
    return done


def _jac(Y, c):
    """d(px)/d(point of the camera's frame) (n, 2, 3) and d(px)/d(lens) (n, 2, 9); lens: fx fy cx cy k1 k2 p1 p2 k3."""
    fx, fy, _, _, k1, k2, p1, p2, k3 = c
    iz = 1 / Y[:, 2]
    x, y = Y[:, 0] * iz, Y[:, 1] * iz
    r = x * x + y * y
    d, dd = 1 + r * (k1 + r * (k2 + r * k3)), k1 + r * (2 * k2 + 3 * r * k3)
    ux, uy = fx * (d + 2 * x * x * dd + 2 * p1 * y + 6 * p2 * x), fx * (2 * x * y * dd + 2 * p1 * x + 2 * p2 * y)
    vx, vy = fy * (2 * x * y * dd + 2 * p1 * x + 2 * p2 * y), fy * (d + 2 * y * y * dd + 6 * p1 * y + 2 * p2 * x)
    JY = np.stack([np.stack([ux * iz, uy * iz, -(ux * x + uy * y) * iz], 1), np.stack([vx * iz, vy * iz, -(vx * x + vy * y) * iz], 1)], 1)
    o, z = np.ones_like(x), np.zeros_like(x)
    xd, yd = x * d + 2 * p1 * x * y + p2 * (r + 2 * x * x), y * d + p1 * (r + 2 * y * y) + 2 * p2 * x * y
    Jc = np.stack([
        np.stack([xd, z, o, z, fx * x * r, fx * x * r * r, fx * 2 * x * y, fx * (r + 2 * x * x), fx * x * r**3], 1),
        np.stack([z, yd, z, o, fy * y * r, fy * y * r * r, fy * (r + 2 * y * y), fy * 2 * x * y, fy * y * r**3], 1)], 1)
    return JY, Jc


def adjust(seen, board, cam, log=print, most=1200, hold=False):
    """The lens and the corners from `most` frames spread over the film, then every frame's pose by them.
    With `hold` the lens is `cam`'s. A dict of arrays, by frame: ts, t, R, T, rms, nin; and cam (9), X (corners, 3), seen (corners)."""
    part = bundle(seen[:: max(1, len(seen) // most)], board, cam, log, hold)
    X, good = part["X"], part["seen"]
    bp = BoardPose(camera(part, cam.w, cam.h), board, max_rms=1e3)
    out = {k: [] for k in ("ts", "t", "R", "T", "rms", "nin")}
    for ts, t, n, px in seen:
        n, px = n[good[n]], px[good[n]]
        first = bp.solve((bp.points[n], px)) if len(n) >= 10 else None
        if first is None:
            continue
        pose, e, _ = solve_pose(bp.cam, X[n], px, first[0], robust_px=0.5)
        ok = e < INLIER
        if ok.sum() < 8 or ok.mean() < 0.4:
            continue
        for k, v in zip(out, (ts, t, *pose, np.sqrt(np.mean(e[ok] ** 2)), ok.sum())):
            out[k].append(v)
    log(f"{len(out['t'])} of {len(seen)} frames posed, {np.median(out['rms']):.3f} px")
    return {k: np.array(v) for k, v in out.items()} | {k: part[k] for k in ("cam", "X", "seen")}


def bundle(seen, board, cam, log=print, hold=False):
    X0 = np.array(board.cv().getChessboardCorners(), float)
    keep, R, T = [], [], []
    for s in seen:
        if len(s[2]) < 10:
            continue
        P, px = X0[s[2]], s[3].reshape(-1, 1, 2)
        ok, rs, ts, e = cv2.solvePnPGeneric(P, px, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE)
        if ok:
            k = int(np.ravel(e).argmin())
            _, r, t = cv2.solvePnP(P, px, cam.K, cam.dist, rs[k], ts[k], True)
            pose = cv2.Rodrigues(r)[0], t.ravel()
            if np.median(np.linalg.norm(project(cam, pose, P) - s[3], axis=1)) < 4:
                keep.append(s), R.append(pose[0]), T.append(pose[1])
    R, T, N, M = np.array(R), np.array(T), len(keep), len(X0)
    fi = np.concatenate([np.full(len(s[2]), i) for i, s in enumerate(keep)])
    pi, uv = np.concatenate([s[2] for s in keep]), np.concatenate([s[3] for s in keep])
    X, c = X0.copy(), np.array([cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2], *cam.dist[:5]])
    nc = 9 + 3 * M
    lens = lambda c: Camera(np.array([[c[0], 0, c[2]], [0, c[1], c[3]], [0, 0, 1.0]]), c[4:9], cam.w, cam.h)  # noqa: E731

    def error(R, T, c, X):
        Yr = np.einsum("nij,nj->ni", R[fi], X[pi])
        Y = Yr + T[fi]
        return Yr, Y, lens(c).pixels(Y) - uv

    def gather(at, a, n):
        by = sparse.csr_matrix((np.ones(len(at)), (at, np.arange(len(at)))), (n, len(at)))
        return (by @ a.reshape(len(a), -1)).reshape(n, *a.shape[1:])

    # the print is where it was drawn, give or take: this holds the size and the place, which the pictures do not tell
    prior = np.r_[np.full(9, 1e18 if hold else 0.0), np.full(3 * M, 0.1)]
    at = error(R, T, c, X)
    for it in range(24):
        Yr, Y, e = at
        n2 = (e**2).sum(1)
        # wide at first: the start is off by the print's bend; then what is not a corner has no say
        w = 1 / (1 + n2 / (3.0 if it < 6 else 0.35) ** 2) ** 2 * ((it < 9) | (n2 < 2.5**2))
        JY, Jc = _jac(Y, c)
        Jp, JX = np.concatenate([-JY @ skew(Yr), JY], 2), JY @ R[fi]
        wJp, we = w[:, None, None] * Jp, w[:, None] * e
        Hpp, bp_ = gather(fi, Jp.transpose(0, 2, 1) @ wJp, N), gather(fi, np.einsum("nki,nk->ni", Jp, we), N)
        Hpg = np.zeros((N, 6, nc))
        Hpg[:, :, :9] = gather(fi, wJp.transpose(0, 2, 1) @ Jc, N)
        Hpg[:, :, 9:] = gather(fi * M + pi, wJp.transpose(0, 2, 1) @ JX, N * M).reshape(N, M, 6, 3).transpose(0, 2, 1, 3).reshape(N, 6, -1)
        Hgg, bg = np.zeros((nc, nc)), np.zeros(nc)
        Hgg[:9, :9], bg[:9] = np.einsum("nki,n,nkj->ij", Jc, w, Jc), np.einsum("nki,nk->i", Jc, we)
        cX, XX = gather(pi, np.einsum("nki,n,nkj->nij", Jc, w, JX), M), gather(pi, np.einsum("nki,n,nkj->nij", JX, w, JX), M)
        bg[9:] = gather(pi, np.einsum("nki,nk->ni", JX, we), M).ravel()
        for m in range(M):
            s = np.s_[9 + 3 * m : 12 + 3 * m]
            Hgg[:9, s], Hgg[s, :9], Hgg[s, s] = cX[m], cX[m].T, XX[m]
        inv = np.linalg.inv(Hpp + 1e-6 * (np.einsum("nii->ni", Hpp) + 1e-9)[:, :, None] * np.eye(6))
        Sg = Hgg + np.diag(prior) - Hpg.reshape(-1, nc).T @ (inv @ Hpg).reshape(-1, nc)
        bg += prior * np.r_[np.zeros(9), (X - X0).ravel()] - np.einsum("nia,nij,nj->a", Hpg, inv, bp_)
        dg = -np.linalg.solve(Sg, bg)
        dp = -np.einsum("nij,nj->ni", inv, bp_ + Hpg @ dg)
        dR = exp(dp[:, :3])
        R, T, c, X = dR @ R, T + dp[:, 3:], c + dg[:9], X + dg[9:].reshape(-1, 3)
        at = error(R, T, c, X)
        if it > 12 and np.abs(dg[9:]).max() < 1e-4:
            break
    R = np.array([ortho(r) for r in R])
    # laid back on the drawing by a similarity over the corners seen: its size is the drawing's on the whole
    seen_ = np.bincount(pi, minlength=M) > 20
    a, b = X[seen_].mean(0), X0[seen_].mean(0)
    U, D, Vt = np.linalg.svd((X0 - b)[seen_].T @ (X - a)[seen_])
    sign = np.array([1, 1, np.linalg.det(U @ Vt)])
    Q = U @ np.diag(sign) @ Vt
    size = (D * sign).sum() / ((X - a)[seen_] ** 2).sum()
    e = at[2]
    X = size * (X - a) @ Q.T + b
    T = size * (R @ a + T) - R @ Q.T @ b
    R = R @ Q.T
    n = np.linalg.norm(e, axis=1)
    ok = n < INLIER
    log(f"{N} frames, {len(fi)} corners: {np.median(n):.3f} px at the median, {100 * ok.mean():.0f} % within {INLIER}; f {cam.f:.1f} -> {0.5 * (c[0] + c[1]):.1f}; "
        f"the print {(X - X0)[seen_, 2].min():+.1f} to {(X - X0)[seen_, 2].max():+.1f} mm off flat; size x {size:.5f}")
    return dict(cam=c, X=X, seen=seen_)


def camera(ref, w, h):
    c = ref["cam"]
    return Camera(np.array([[c[0], 0, c[2]], [0, c[1], c[3]], [0, 0, 1.0]]), np.array(c[4:9]), w, h)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--from", dest="start", type=float)
    p.add_argument("--until", type=float)
    p.add_argument("--out", type=Path)
    p.add_argument("--corners", type=Path, help="a file to keep the corners found in, so the next run need not look")
    p.add_argument("--lens", help="a file of this program, whose lens is taken as it is")
    a = p.parse_args()
    seq = sequence.load(a.capture)
    cam = camera(np.load(a.lens), seq.cam.w, seq.cam.h) if a.lens else seq.cam
    ref = adjust(look(seq, a.start, a.until, a.corners), seq.board, cam, hold=bool(a.lens))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, **ref)


if __name__ == "__main__":
    main()
