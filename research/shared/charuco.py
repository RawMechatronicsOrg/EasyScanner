"""The printed board: its corners in a picture, and every picture's pose with the lens and the corners' real places.

A print does not lie flat, and a pose fitted to the drawing of it is wrong by what the sheet is bent. So each corner's
real place is an unknown along with every pose, and the lens too where it is asked for. A pose (R, T) maps the board's
frame into the camera's, x_cam = R x + T; the board's frame is OpenCV's: x and y along its printed face as it is read, z
into it, mm.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse

from shared.lens import project, slopes
from shared.space import exp, ortho, skew

FEWEST = 10  # corners in a picture


@dataclass(frozen=True)
class Board:
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    dict: int

    @classmethod
    def of(cls, config):
        """From the engine's settings."""
        return cls(**{k: config[k] for k in cls.__dataclass_fields__})

    @property
    def size(self):
        """Width and height of the print, mm."""
        return self.squares_x * self.square_mm, self.squares_y * self.square_mm

    def cv(self):
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), float(self.square_mm), float(self.marker_mm), cv2.aruco.getPredefinedDictionary(self.dict))

    def drawn(self):
        """The corners' places on the drawing (n, 3)."""
        return np.array(self.cv().getChessboardCorners(), float)

    def detector(self):
        """Not for two threads at once."""
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        c = cv2.aruco.CharucoParameters()
        # a corner counts with one of its two markers in view: the object hides many
        c.minMarkers = 1
        return cv2.aruco.CharucoDetector(self.cv(), c, p)


def corners(grey, detector):
    """(numbers, pixels) of the board's crossings in a picture, or None."""
    c, ids, _, _ = detector.detectBoard(grey)
    if ids is None or len(ids) < 4:
        return None
    c, ids = np.asarray(c, np.float32).reshape(-1, 1, 2), np.asarray(ids).ravel()
    # one at the very edge cannot be refined: a pixel nearer to it than this, two frames in 3469 lost their pose by it
    inside = ((c[:, 0] >= 7) & (c[:, 0] < np.array(grey.shape[::-1]) - 8)).all(1)
    c, ids = c[inside], ids[inside]
    if len(ids) < 4:
        return None
    # some versions of OpenCV give these corners half a pixel off (4.11 does, 4.14 and 5.0 do not): refined
    # here once more, from the crossing itself; one that moves far is no crossing (the object's edge)
    r = cv2.cornerSubPix(grey, c.copy(), (5, 5), (-1, -1), (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-3))
    good = np.linalg.norm(r - c, axis=2).ravel() < 2.0
    return ids[good], r.reshape(-1, 2)[good].astype(float)


def begin(X0, seen, lens):
    """A pose from the flat drawing for each picture that shows enough of it; `seen`: (numbers, pixels, ...) or None for each.
    -> which pictures, R, T, and all their corners in a row: the picture's place among these, the corner's number, pixels"""
    K, k = np.array([[lens[0], 0, lens[2]], [0, lens[1], lens[3]], [0, 0, 1]]), np.asarray(lens[4:])
    which, R, T, least = [], [], [], min(FEWEST, max(5, 0.45 * len(X0)))
    for i, s in enumerate(seen):
        if s is None or len(s[0]) < least:
            continue
        P, uv = X0[s[0]], s[1]
        ok, rs, ts, e = cv2.solvePnPGeneric(P, uv.reshape(-1, 1, 2), K, k, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        a = int(np.ravel(e).argmin())
        _, r, t = cv2.solvePnP(P, uv, K, k, rs[a], ts[a], True)
        r, t = cv2.Rodrigues(r)[0], t.ravel()
        if np.median(np.linalg.norm(project(P @ r.T + t, lens) - uv, axis=1)) < 4:
            which.append(i), R.append(r), T.append(t)
    if not which:
        none = np.zeros(0, int)
        return none, np.zeros((0, 3, 3)), np.zeros((0, 3)), none, none, np.zeros((0, 2))
    fi = np.concatenate([np.full(len(seen[i][0]), n) for n, i in enumerate(which)])
    return np.array(which), np.array(R), np.array(T), fi, np.concatenate([seen[i][0] for i in which]).astype(int), np.concatenate([seen[i][1] for i in which])


def bundle(fi, pi, uv, R, T, lens, X0, free=True, back=None):
    """All poses, the corners' places and (`free`) the lens at once, from the corners `pi` seen at `uv` in the pictures `fi`;
    those under `back` have no say. Gauss-Newton, the poses taken out of the system. -> R, T, lens, X, errors (n, 2; px)"""
    N, M, X, lens = len(R), len(X0), np.array(X0, float), np.array(lens, float)
    used = np.ones(len(fi)) if back is None else (~back).astype(float)

    def gather(at, a, n):
        by = sparse.csr_matrix((np.ones(len(at)), (at, np.arange(len(at)))), (n, len(at)))
        return (by @ a.reshape(len(a), -1)).reshape(n, *a.shape[1:])

    # the print is where it was drawn, give or take: this holds the size and the place, which the pictures do not tell
    prior = np.r_[np.full(9, 0.0 if free else 1e18), np.full(3 * M, 0.1)]
    for it in range(24):
        Yr = np.einsum("nij,nj->ni", R[fi], X[pi])
        px, JY, Jc = slopes(Yr + T[fi], lens)
        e = px - uv
        n2 = (e**2).sum(1)
        # wide at first: the start is off by the print's bend; then what is not a corner has no say
        w = used / (1 + n2 / (3.0 if it < 6 else 0.35) ** 2) ** 2 * ((it < 9) | (n2 < 2.5**2))
        Jp, JX = np.concatenate([-JY @ skew(Yr), JY], 2), JY @ R[fi]
        wJp, we = w[:, None, None] * Jp, w[:, None] * e
        Hpp, bp = gather(fi, Jp.transpose(0, 2, 1) @ wJp, N), gather(fi, np.einsum("nki,nk->ni", Jp, we), N)
        Hpg = np.zeros((N, 6, 9 + 3 * M))
        Hpg[:, :, :9] = gather(fi, wJp.transpose(0, 2, 1) @ Jc, N)
        Hpg[:, :, 9:] = gather(fi * M + pi, wJp.transpose(0, 2, 1) @ JX, N * M).reshape(N, M, 6, 3).transpose(0, 2, 1, 3).reshape(N, 6, -1)
        H, b = np.zeros((9 + 3 * M,) * 2), np.zeros(9 + 3 * M)
        H[:9, :9], b[:9] = np.einsum("nki,n,nkj->ij", Jc, w, Jc), np.einsum("nki,nk->i", Jc, we)
        cX, XX = gather(pi, np.einsum("nki,n,nkj->nij", Jc, w, JX), M), gather(pi, np.einsum("nki,n,nkj->nij", JX, w, JX), M)
        b[9:] = gather(pi, np.einsum("nki,nk->ni", JX, we), M).ravel()
        for m in range(M):
            s = np.s_[9 + 3 * m : 12 + 3 * m]
            H[:9, s], H[s, :9], H[s, s] = cX[m], cX[m].T, XX[m]
        inv = np.linalg.inv(Hpp + 1e-6 * (np.einsum("nii->ni", Hpp) + 1e-9)[:, :, None] * np.eye(6))
        H += np.diag(prior) - Hpg.reshape(-1, len(b)).T @ (inv @ Hpg).reshape(-1, len(b))
        b += prior * np.r_[np.zeros(9), (X - X0).ravel()] - np.einsum("nia,nij,nj->a", Hpg, inv, bp)
        dg = -np.linalg.solve(H, b)
        dp = -np.einsum("nij,nj->ni", inv, bp + Hpg @ dg)
        R, T, lens, X = exp(dp[:, :3]) @ R, T + dp[:, 3:], lens + dg[:9], X + dg[9:].reshape(-1, 3)
        if it > 12 and np.abs(dg[9:]).max() < 1e-4:
            break
    R = np.array([ortho(r) for r in R])
    return R, T, lens, X, project(np.einsum("nij,nj->ni", R[fi], X[pi]) + T[fi], lens) - uv


def laid(R, T, X, X0, seen):
    """What `bundle` found, laid back on the drawing by a similarity over the corners `seen`: the size is the drawing's on the
    whole. -> R, T, X, how much larger it was made"""
    a, b = X[seen].mean(0), X0[seen].mean(0)
    U, D, Vt = np.linalg.svd((X0 - b)[seen].T @ (X - a)[seen])
    sign = np.array([1, 1, np.linalg.det(U @ Vt)])
    Q = U @ np.diag(sign) @ Vt
    size = (D * sign).sum() / ((X - a)[seen] ** 2).sum()
    Rn = R @ Q.T
    return Rn, size * (R @ a + T) - Rn @ b, size * (X - a) @ Q.T + b, size
