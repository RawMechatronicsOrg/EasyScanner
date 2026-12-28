"""Poses, the camera and a rolling shutter's rows.

A pose (R, t) maps the board's frame (mm) into the camera's: x_cam = R x + t.
The camera frame is OpenCV's (x right, y down, z forward). The board's frame
is OpenCV's too: x and y along its printed face as it is read, z into it, so
the object stands at z < 0.

A frame's pose is the one of its middle row. A static point is seen by row y
at tau = skew * ((y + 0.5) / H - 0.5) after it, when the camera has turned by
w tau and moved by v tau (both in its own frame):
x_cam(tau) = Exp(-w tau) x_cam - v tau.
"""

from dataclasses import dataclass

import cv2
import numpy as np


def skew(v):
    v = np.asarray(v, float)
    o = np.zeros(v.shape[:-1])
    return np.stack([np.stack([o, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], o, -v[..., 0]], -1), np.stack([-v[..., 1], v[..., 0], o], -1)], -2)


def exp(w):
    """Rotation(s) of the rotation vector(s) `w`."""
    w = np.asarray(w, float)
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    small = a < 1e-9
    s = np.where(small, 1.0, np.sin(a) / np.where(small, 1, a))
    c = np.where(small, 0.5, (1 - np.cos(a)) / np.where(small, 1, a) ** 2)
    return np.eye(3) + s * K + c * (K @ K)


def log(R):
    """The rotation vector of one rotation."""
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


def ortho(R):
    u, _, v = np.linalg.svd(R)
    return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v


@dataclass
class Camera:
    """Intrinsics for one image size, the first two radial and two tangential distortion terms and k3."""

    K: np.ndarray
    dist: np.ndarray
    w: int
    h: int

    @staticmethod
    def of(o, w, h):
        """From the app's `live_intrinsics.json`, scaled to w x h (pixel centres at whole numbers)."""
        s = w / o["width"]
        K = np.array([[o["fx"] * s, 0, (o["cx"] + 0.5) * s - 0.5], [0, o["fy"] * s, (o["cy"] + 0.5) * s - 0.5], [0, 0, 1.0]])
        return Camera(K, np.array(o.get("dist") or [0.0] * 5, float), w, h)

    def __post_init__(self):
        r = np.linspace(0, 3, 3001)
        k1, k2, _, _, k3 = self.dist[:5]
        turned = np.nonzero(1 + r**2 * (3 * k1 + r**2 * (5 * k2 + r**2 * 7 * k3)) <= 0)[0]
        self.fold2 = r[turned[0]] ** 2 if len(turned) else np.inf
        self._table = None

    @property
    def f(self):
        return 0.5 * (self.K[0, 0] + self.K[1, 1])

    def rays(self, px):
        """Pixels as undistorted (x/z, y/z)."""
        px = np.asarray(px, float).reshape(-1, 2)
        inside = (px >= 0).all(1) & (px[:, 0] <= self.w - 1) & (px[:, 1] <= self.h - 1)
        if not inside.all() or self.w * self.h > 4e6:
            return self._rays(px)
        # the picture's own pixels from a table: the lens is smooth, between two pixels it is a straight line
        if self._table is None:
            v, u = np.mgrid[0 : self.h, 0 : self.w]
            self._table = self._rays(np.stack([u.ravel(), v.ravel()], 1).astype(float)).reshape(self.h, self.w, 2)
        i = np.minimum(px.astype(int), [self.w - 2, self.h - 2])
        a = px - i
        T, x, y, ax, ay = self._table, i[:, 0], i[:, 1], a[:, :1], a[:, 1:]
        return (T[y, x] * (1 - ax) + T[y, x + 1] * ax) * (1 - ay) + (T[y + 1, x] * (1 - ax) + T[y + 1, x + 1] * ax) * ay

    def _rays(self, px):
        k1, k2, p1, p2, k3 = self.dist[:5]
        xd, yd = (px[:, 0] - self.K[0, 2]) / self.K[0, 0], (px[:, 1] - self.K[1, 2]) / self.K[1, 1]
        x, y = xd, yd
        for _ in range(25):
            r2 = np.minimum(x * x + y * y, self.fold2)
            d = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x, y = (xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / d, (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / d
        return np.stack([x, y], 1)

    def pixels(self, xc):
        """Points of the camera's frame as pixels; points behind it are far outside."""
        xc = np.asarray(xc, float)
        z = np.where(xc[:, 2] > 1.0, xc[:, 2], np.nan)
        x, y = xc[:, 0] / z, xc[:, 1] / z
        k1, k2, p1, p2, k3 = self.dist[:5]
        r2 = x * x + y * y
        # past the radius where the polynomial turns back, a point far outside would fold into the picture
        r2 = np.where(r2 < self.fold2, r2, np.nan)
        d = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        u = x * d + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        v = y * d + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        out = np.stack([self.K[0, 0] * u + self.K[0, 2], self.K[1, 1] * v + self.K[1, 2]], 1)
        return np.where(np.isfinite(out), out, -1e6)


@dataclass
class Motion:
    """The camera's turn (rad/s) and velocity (mm/s) in its own frame, and the frame's readout (s)."""

    w: np.ndarray
    v: np.ndarray
    readout: float

    def tau(self, y, h):
        return self.readout * ((np.asarray(y, float) + 0.5) / h - 0.5)

    def at_rows(self, xc, y, h):
        """Points of the frame's pose, as rows `y` saw them."""
        t = self.tau(y, h)[:, None]
        return np.einsum("nij,nj->ni", exp(-self.w * t), xc) - self.v * t


STILL = Motion(np.zeros(3), np.zeros(3), 0.0)


def project(cam, pose, X, motion=STILL):
    """Where the points X are seen, each by the row it falls on."""
    R, t = pose
    xc = X @ R.T + t
    px = cam.pixels(xc)
    if motion.readout:
        for _ in range(2):
            px = cam.pixels(motion.at_rows(xc, np.clip(px[:, 1], 0, cam.h), cam.h))
    return px


def solve_pose(cam, X, px, start, motion=STILL, sigma_px=None, prior=None, iters=12, robust_px=1.5):
    """The pose that sees X at px, from `start`: Gauss-Newton on undistorted reprojection with
    Cauchy weights of scale `robust_px`. `prior` is (pose, 6x6 information in rad and mm) or None.
    Returns pose, per-point error (px), 6x6 information (rad, mm; at 1 px of noise or `sigma_px`)."""
    R, t = np.array(start[0], float), np.array(start[1], float)
    f = cam.f
    z = cam.rays(px)
    w0 = np.ones(len(X)) if sigma_px is None else 1 / np.square(sigma_px)
    lam = 1e-9
    for _ in range(iters):
        xc = motion.at_rows(X @ R.T + t, px[:, 1], cam.h) if motion.readout else X @ R.T + t
        iz = 1 / np.maximum(xc[:, 2], 1.0)
        u, v = xc[:, 0] * iz, xc[:, 1] * iz
        r = f * np.stack([u - z[:, 0], v - z[:, 1]], 1)
        e2 = (r**2).sum(1)
        w = w0 / (1 + e2 * w0 / robust_px**2)
        Jp = np.zeros((len(X), 2, 3))
        Jp[:, 0, 0] = Jp[:, 1, 1] = f * iz
        Jp[:, 0, 2], Jp[:, 1, 2] = -f * u * iz, -f * v * iz
        J = np.concatenate([-Jp @ skew(xc), Jp], 2)
        H = np.einsum("nki,n,nkj->ij", J, w, J)
        g = np.einsum("nki,n,nk->i", J, w, r)
        if prior is not None:
            (R0, t0), P = prior
            dR = R @ R0.T
            d = np.concatenate([log(dR), t - dR @ t0])
            H, g = H + P, g + P @ d
        step = -np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * np.eye(6), g)
        dR = exp(step[:3])
        R, t = ortho(dR @ R), dR @ t + step[3:]
        if np.abs(step[:3]).max() < 1e-8 and np.abs(step[3:]).max() < 1e-5:
            break
    err = np.linalg.norm(project(cam, (R, t), X, motion) - px, axis=1)
    return (R, t), err, H


def spread(cam, xc, cov):
    """How far a pose's doubt `cov` (6x6; rad, mm) moves points of the camera's frame in the picture, px, one sigma of the worse way."""
    iz = 1 / np.maximum(xc[:, 2], 1.0)
    Jp = np.zeros((len(xc), 2, 3))
    Jp[:, 0, 0] = Jp[:, 1, 1] = cam.f * iz
    Jp[:, 0, 2], Jp[:, 1, 2] = -cam.f * xc[:, 0] * iz**2, -cam.f * xc[:, 1] * iz**2
    J = np.concatenate([-Jp @ skew(xc), Jp], 2)
    return np.sqrt(np.linalg.eigvalsh(J @ cov @ J.transpose(0, 2, 1))[:, 1])


def centre(pose):
    """Where the camera is, in the board's frame."""
    return -pose[0].T @ pose[1]


def volume_error(est, ref, probes):
    """How far `est` puts points of the working volume from where `ref` has them, mm: what a scanned point would be off."""
    (R, t), (R0, t0) = est, ref
    return np.linalg.norm((probes @ R0.T + t0 - t) @ R - probes, axis=1)
