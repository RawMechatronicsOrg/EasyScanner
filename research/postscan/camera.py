"""The camera: Brown's lens on pixels, poses world to camera. cam = fx fy cx cy k1 k2 p1 p2 k3."""

import numpy as np


def project(Y, cam):
    """Pixels of points (..., 3) in the camera's frame."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = cam
    x, y = Y[..., 0] / Y[..., 2], Y[..., 1] / Y[..., 2]
    r = x * x + y * y
    d = 1 + r * (k1 + r * (k2 + r * k3))
    return np.stack([fx * (x * d + 2 * p1 * x * y + p2 * (r + 2 * x * x)) + cx,
                     fy * (y * d + p1 * (r + 2 * y * y) + 2 * p2 * x * y) + cy], -1)


def rays(uv, cam, rounds=10):
    """Directions (x, y, 1) of pixels (..., 2)."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = cam
    x0, y0 = (uv[..., 0] - cx) / fx, (uv[..., 1] - cy) / fy
    x, y = x0.copy(), y0.copy()
    for _ in range(rounds):
        r = x * x + y * y
        d = 1 + r * (k1 + r * (k2 + r * k3))
        x, y = ((x0 - 2 * p1 * x * y - p2 * (r + 2 * x * x)) / d, (y0 - p1 * (r + 2 * y * y) - 2 * p2 * x * y) / d)
    return np.stack([x, y, np.ones_like(x)], -1)


def pinhole(uv_z, K):
    """Pixels of camera points through a camera without a lens (3x3 K)."""
    return uv_z[..., :2] / uv_z[..., 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]


def centres(R, t):
    return -np.einsum("nji,nj->ni", R, t)


def to_world(R, t, Y):
    """Points (n, 3) given each in its own camera."""
    return np.einsum("nji,nj->ni", R, Y - t)


def rotation(w):
    """Rotation matrices of rotation vectors (n, 3)."""
    a = np.linalg.norm(w, axis=1)[:, None, None] + 1e-15
    k = np.zeros((len(w), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    k = k - k.transpose(0, 2, 1)
    return np.eye(3) + np.sin(a) / a * k + (1 - np.cos(a)) / a**2 * k @ k


def grouped_median(key, value, least=1):
    """(keys, median of the values under each, how many), keys with fewer than `least` left out."""
    o = np.lexsort((value, key))
    k, v = key[o], value[o]
    s = np.r_[0, np.where(np.diff(k))[0] + 1, len(k)] if len(k) else np.zeros(1, int)
    n = np.diff(s)
    m = (v[s[:-1] + (n - 1) // 2] + v[s[:-1] + n // 2]) / 2
    ok = n >= least
    return k[s[:-1]][ok], m[ok], n[ok]


def sigma(x):
    """Spread about zero that outliers do not move."""
    return float(1.4826 * np.median(np.abs(x))) if len(x) else float("nan")
