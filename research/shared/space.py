"""Turns of three-dimensional space."""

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
    """The rotation nearest to a matrix that is almost one."""
    u, _, v = np.linalg.svd(R)
    return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
