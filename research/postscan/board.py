"""The camera's pose in every frame, from the printed board as it really lies.

A plain fit to the flat print is wrong by what the sheet is bent. Here each corner's real place is an unknown along
with every pose (and the lens, where frames kept back say that is better). World: the engine's board frame, mm, z up.
"""

import cv2
import numpy as np
import torch
from scipy.interpolate import RBFInterpolator

import without
from camera import project

GOOD = 1.2  # px: a corner further off is no crossing (the object's edge, a shadow)
FEWEST = 10  # corners in a frame


def corners(im, size, board):
    """(ids, pixels, sharpness) of the board's crossings in a picture, or None."""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    c = cv2.aruco.CharucoParameters()
    c.minMarkers = 1
    b = cv2.aruco.CharucoBoard(*board[:3], cv2.aruco.getPredefinedDictionary(board[3]))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    uv, ids, _, _ = cv2.aruco.CharucoDetector(b, c, p).detectBoard(g)
    if ids is None or len(ids) < 4:
        return None
    uv, ids = np.asarray(uv, np.float32).reshape(-1, 1, 2), np.asarray(ids).ravel()
    inside = ((uv[:, 0] >= 7) & (uv[:, 0] < np.array(size) - 8)).all(1)
    uv, ids = uv[inside], ids[inside]
    if len(ids) < 4:
        return None
    # from the crossing itself: some versions of OpenCV give these corners half a pixel off
    r = cv2.cornerSubPix(g, uv.copy(), (5, 5), (-1, -1), (3, 40, 1e-3))
    ok = np.linalg.norm(r - uv, axis=2).ravel() < 2
    r, ids = r.reshape(-1, 2)[ok].astype(float), ids[ok]
    steep = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8)
    sharp = [np.percentile(steep[b0:b0 + 19, a:a + 19], 98) / max(float(np.ptp(np.percentile(g[b0:b0 + 19, a:a + 19], [5, 95]))), 8)
             for a, b0 in np.maximum(r.astype(int) - 9, 0)]
    return ids, r, float(np.median(sharp)) if sharp else 0.0


class Poses:
    """frame: numbers in the capture; R, t: world to camera; cam; corners: their real places; rms, seen per frame; without:
    the pose is not the board's but the tracker's (without.py): rms is then of its points, seen is 0."""

    def __init__(self, **k):
        self.without = np.zeros(len(k["frame"]), bool)
        self.__dict__.update(k)
        self.C = -np.einsum("nji,nj->ni", self.R, self.t)

    def well_seen(self, corners):
        """Frames with so many good corners, or nearly half of the board's where the board has few."""
        return self.seen >= min(corners, 0.45 * len(self.corners))

    def solid(self):
        """Frames whose pose is good enough for the laser's points."""
        return (self.rms < 0.6) & self.well_seen(12) | self.without

    def save(self, path):
        np.savez(path, **{k: v for k, v in self.__dict__.items() if k != "C"})

    @classmethod
    def load(cls, path):
        return cls(**dict(np.load(path)))

    def paper(self):
        """Height of the paper at (n, 2) places, from the corners."""
        X = self.corners[self.known]
        f = RBFInterpolator(X[:, :2], X[:, 2], kernel="thin_plate_spline", smoothing=1.0)
        return lambda xy: f(np.asarray(xy, float))


def _start(cap, X0, found):
    """A pose for every frame from the flat print."""
    K = np.array([[cap.cam0[0], 0, cap.cam0[2]], [0, cap.cam0[1], cap.cam0[3]], [0, 0, 1]])
    dist, out = cap.cam0[4:], []
    for f, d in enumerate(found):
        if d is None or len(d[0]) < min(FEWEST, max(5, 0.45 * len(X0))):
            continue
        P, uv = X0[d[0]], d[1]
        ok, rs, ts, e = cv2.solvePnPGeneric(P, uv.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        k = int(np.argmin(np.ravel(e)))
        _, r, t = cv2.solvePnP(P, uv, K, dist, rs[k], ts[k], True)
        R = cv2.Rodrigues(r)[0]
        if np.median(np.linalg.norm(project(P @ R.T + t.ravel(), cap.cam0) - uv, axis=1)) < 4:
            out.append((f, R, t.ravel()))
    return out


def _turns(w):
    a = w.norm(dim=1).clamp_min(1e-14)[:, None, None]
    k = _cross(w)
    return torch.eye(3) + torch.sin(a) / a * k + (1 - torch.cos(a)) / a**2 * k @ k


def _cross(v):
    k = torch.zeros(len(v), 3, 3)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    return k - k.transpose(1, 2)


def _derivatives(Y, cam):
    """Pixels, and how they move with the point (n, 2, 3) and with the camera's nine numbers (n, 2, 9)."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = cam
    iz = 1 / Y[:, 2]
    x, y = Y[:, 0] * iz, Y[:, 1] * iz
    r = x * x + y * y
    d, dd, z = 1 + r * (k1 + r * (k2 + r * k3)), k1 + r * (2 * k2 + 3 * r * k3), torch.zeros_like(x)
    xd, yd = x * d + 2 * p1 * x * y + p2 * (r + 2 * x * x), y * d + p1 * (r + 2 * y * y) + 2 * p2 * x * y
    ux, uy = fx * (d + 2 * x * x * dd + 2 * p1 * y + 6 * p2 * x), fx * (2 * x * y * dd + 2 * p1 * x + 2 * p2 * y)
    vx, vy = fy * (2 * x * y * dd + 2 * p1 * x + 2 * p2 * y), fy * (d + 2 * y * y * dd + 6 * p1 * y + 2 * p2 * x)
    rows = lambda a, b: torch.stack([torch.stack(a, 1), torch.stack(b, 1)], 1)
    return (torch.stack([fx * xd + cx, fy * yd + cy], 1),
            rows([ux * iz, uy * iz, -(ux * x + uy * y) * iz], [vx * iz, vy * iz, -(vx * x + vy * y) * iz]),
            rows([xd, z, z + 1, z, fx * x * r, fx * x * r * r, fx * 2 * x * y, fx * (r + 2 * x * x), fx * x * r**3],
                 [z, yd, z, z + 1, fy * y * r, fy * y * r * r, fy * (r + 2 * y * y), fy * 2 * x * y, fy * y * r**3]))


def adjust(fi, pi, uv, R, t, cam, X0, lens=True, back=None, rounds=18):
    """All poses, the corners' places and (lens=True) the camera at once; observations under `back` are not used.
    Gauss-Newton, the poses taken out of the system, outliers weighed down. -> R, t, cam, X, residuals (px)"""
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(min(4, torch.get_num_threads()))  # more of them only wait for each other on a busy machine
    n, m = len(R), len(X0)
    fi, pi, uv, R, t, cam, X = (torch.tensor(np.asarray(a)) for a in (fi, pi, uv, R, t, cam, X0))
    X0, used = X.clone(), torch.ones(len(fi)) if back is None else torch.tensor(~back).double()
    common, off = 9 + 3 * m, 9 + 3 * pi[:, None] + torch.arange(3)
    hold = torch.zeros(common)
    hold[9:] = 1e-1  # the whole may not drift from the print; what is left of that is taken out below
    if not lens:
        hold[:9] = 1e12
    for it in range(rounds):
        Yr = torch.einsum("nij,nj->ni", R[fi], X[pi])
        q, JY, Jc = _derivatives(Yr + t[fi], cam)
        e = q - uv
        s = 3.0 if it < 5 else 0.35  # px, wide while the start is still rough
        w = used / (1 + (e.norm(dim=1) / s) ** 2) ** 2
        if it >= 8:
            w = torch.where(e.norm(dim=1) > 2.5, 0.0, w)
        Jp = torch.cat([-JY @ _cross(Yr), JY], 2)
        Jg = torch.zeros(len(fi), 2, common)
        Jg[:, :, :9] = Jc
        Jg.scatter_(2, off[:, None].expand(-1, 2, -1), JY @ R[fi])
        W = w[:, None, None]
        Hpp = torch.zeros(n, 6, 6).index_add_(0, fi, Jp.transpose(1, 2) @ (W * Jp))
        Hpg = torch.zeros(n, 6, common).index_add_(0, fi, Jp.transpose(1, 2) @ (W * Jg))
        bp = torch.zeros(n, 6).index_add_(0, fi, torch.einsum("nki,nk->ni", Jp, w[:, None] * e))
        A, w2 = Jg.reshape(-1, common), w.repeat_interleave(2)
        inv = torch.linalg.inv(Hpp + 1e-6 * torch.diag_embed(torch.diagonal(Hpp, dim1=1, dim2=2) + 1e-9))
        H = A.T @ (w2[:, None] * A) - torch.einsum("nia,nij,njb->ab", Hpg, inv, Hpg) + torch.diag(hold)
        g = A.T @ (w2 * e.reshape(-1)) - torch.einsum("nia,nij,nj->a", Hpg, inv, bp)
        g[9:] += hold[9:] * (X - X0).reshape(-1)
        dg = -torch.linalg.solve(H, g)
        dp = -torch.einsum("nij,nj->ni", inv, bp + torch.einsum("nia,a->ni", Hpg, dg))
        cam, X, R, t = cam + dg[:9], X + dg[9:].reshape(-1, 3), _turns(dp[:, :3]) @ R, t + dp[:, 3:]
        if dg.abs().max() < 1e-6:
            break
    e = _derivatives(torch.einsum("nij,nj->ni", R[fi], X[pi]) + t[fi], cam)[0] - uv
    return R.numpy(), t.numpy(), cam.numpy(), X.numpy(), e.numpy()


def _to_print(R, t, X, X0, known):
    """The similarity that lays the corners back on the print (the squares give the scale), poses along with them."""
    a, b = X[known].mean(0), X0[known].mean(0)
    U, D, Vt = np.linalg.svd((X0 - b)[known].T @ (X - a)[known])
    m = np.diag([1, 1, np.linalg.det(U @ Vt)])
    Q = U @ m @ Vt
    s = np.trace(np.diag(D) @ m) / ((X - a)[known] ** 2).sum()
    Rn = R @ Q.T
    return Rn, s * (R @ a + t) - Rn @ b, s * (X - a) @ Q.T + b


def layout(cap):
    """The board as `corners` takes it."""
    b = cap.board
    return (b["squares_x"], b["squares_y"]), float(b["square_mm"]), float(b["marker_mm"]), b["dict"]


def solve(cap, found, report, told=None):
    """`found`: what `corners` gave for each frame of the capture; `told`: the tracker's poses, for the frames without a board."""
    X0 = np.array(cap.charuco().getChessboardCorners(), float)
    start = _start(cap, X0, found)
    if len(start) < 30:
        raise SystemExit(f"the board was found in {len(start)} frames of {len(cap)}: too few for poses")
    frame, R, t = np.array([s[0] for s in start]), np.stack([s[1] for s in start]), np.stack([s[2] for s in start])
    seen = [found[f] for f in frame]
    fi = np.concatenate([np.full(len(s[0]), i) for i, s in enumerate(seen)])
    pi, uv = np.concatenate([s[0] for s in seen]).astype(int), np.concatenate([s[1] for s in seen])
    # is the lens better left as the phone calibrated it? A fifth of the corners is kept back and asked
    few = np.unique(np.linspace(0, len(frame) - 1, 400).astype(int))
    sub = np.isin(fi, few)
    f2, back = np.searchsorted(few, fi[sub]), np.random.default_rng(1).random(sub.sum()) < 0.2
    kept = {}
    for lens in (False, True):
        e = np.linalg.norm(adjust(f2, pi[sub], uv[sub], R[few], t[few], cap.cam0, X0, lens, back)[4][back], axis=1)
        kept[lens] = float(np.sqrt((np.minimum(e, GOOD) ** 2).mean()))
    lens = kept[True] < kept[False]
    R, t, cam, X, e = adjust(fi, pi, uv, R, t, cap.cam0, X0, lens)
    e = np.linalg.norm(e, axis=1)
    good = e < GOOD
    known = np.bincount(pi[good], minlength=len(X0)) >= 20
    known &= np.linalg.norm(X - X0, axis=1) < 6
    R, t, X = _to_print(R, t, X, X0, known)
    known &= np.linalg.norm((X - X0)[:, :2], axis=1) < 1.5  # under the object's edge no crossing is one
    # to the engine's frame: y up the sheet, z up from it
    turn, H = np.diag([1.0, -1, -1]), cap.board_size[1]
    places = X * [1, -1, -1] + [0, H, 0]
    n = np.bincount(fi[good], minlength=len(frame))
    rms = np.sqrt(np.bincount(fi[good], e[good] ** 2, len(frame)) / np.maximum(n, 1))
    p = Poses(frame=frame, R=R @ turn, t=t + R @ np.array([0, H, 0]), cam=cam, corners=places, known=known, rms=rms, seen=n,
              sharp=np.array([s[2] for s in seen]))
    if told:
        f, Rw, tw, px = without.fill(cap, told, p.frame, p.R, p.t, p.solid(), np.array([*cap.board_size, 0]) / 2, report)
        stay = ~np.isin(p.frame, f)
        o = np.argsort(np.r_[p.frame[stay], f], kind="stable")
        put = lambda a, b: np.concatenate([a[stay], b])[o]
        # how sharp a picture without the board is, is not known: it gives points, not colour
        blurred = np.array([found[i][2] if found[i] else 0.0 for i in f])
        p = Poses(frame=put(p.frame, f), R=put(p.R, Rw), t=put(p.t, tw), cam=cam, corners=places, known=known, rms=put(p.rms, px),
                  seen=put(p.seen, np.zeros(len(f), int)), sharp=put(p.sharp, blurred), without=put(p.without, np.ones(len(f), bool)))
    report.update(frames=len(cap), posed=len(p.frame), corner_px_median=float(np.median(e)), corners_good=float(good.mean()),
                  corner_px_rms=float(np.sqrt((e[good] ** 2).mean())), kept_back_px=kept[lens], kept_back_px_other=kept[not lens],
                  lens="refined" if lens else "as calibrated", board_bent_mm=[float(v) for v in (places[known, 2].min(), places[known, 2].max())])
    return p
