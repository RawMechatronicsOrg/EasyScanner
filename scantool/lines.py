"""The laser's line as the ruler of a net's depth. A line crosses a picture in one place, but the hand has carried it over most
of what the picture shows within the last seconds: those points, brought into the new picture, say everywhere how far off the
net's depth is."""

from collections import deque

import numpy as np

LAST_S = 6.0  # how long a line is held to be where the tracker had it: longer, its drift tells
EACH = 24  # every so many columns of a line
FEWEST = 60  # points in the picture


class Lines:
    def __init__(self):
        self.got = deque()

    @staticmethod
    def world(line, K, pose):
        """Points (n, 3), m, of a line (u, v, depth)."""
        X = np.c_[(line[:, :2] - K[:2, 2]) / K[[0, 1], [0, 1]], np.ones(len(line))] * line[:, 2:]
        return (X - pose[:3, 3]) @ pose[:3, :3]

    def put(self, t, line, K, pose):
        self.got.append((t, self.world(line[::EACH], K, pose)))
        while self.got and self.got[0][0] < t - LAST_S:
            self.got.popleft()

    def seen(self, K, pose, shape):
        """(pixels, depths) of the points that fall into a picture; what hides them is not known."""
        if not self.got:
            return np.zeros((0, 2)), np.zeros(0)
        Y = np.concatenate([X for _, X in self.got]) @ pose[:3, :3].T + pose[:3, 3]
        Y = Y[Y[:, 2] > 0.2]
        uv = Y[:, :2] / Y[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]
        ok = (uv > 1).all(1) & (uv < [shape[1] - 2, shape[0] - 2]).all(1)
        return uv[ok], Y[ok, 2]


def _terms(depth, uv, shape):
    x, y = (uv / [shape[1], shape[0]] * 2 - 1).T
    return np.stack([1 / depth, np.ones(len(depth)), x, y, x * y, x * x, y * y], 1)


def put_right(depth, uv, z):
    """The depth (h, w) moved to where the points at `uv` with their depths `z` want it: 1/z is a multiple of the net's 1/depth, a
    shift, a tilt and a slight bend. -> depth, how far the points are from it then (of 1), or None with too few of them"""
    if len(z) < FEWEST:
        return None
    p = depth[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    ok = p > 1e-3
    M, y, w = _terms(p[ok], uv[ok], depth.shape), 1 / z[ok], np.ones(ok.sum())
    if len(y) < FEWEST:
        return None
    hold = 1e-3 * len(y) * np.diag([0, 1, 1, 1, 1, 1, 1])  # what the points do not tell stays the net's
    for _ in range(10):
        A = M * w[:, None]
        k = np.linalg.solve(A.T @ M + hold, A.T @ y)
        e = y - M @ k
        s = 1.4826 * np.median(np.abs(e)) + 1e-3
        w = 1 / (1 + (e / (2 * s)) ** 2) ** 2  # a point behind something, or a thing the hand moved
    if k[0] <= 0:
        return None
    h, w_ = depth.shape
    v, u = np.mgrid[0:h, 0:w_]
    out = _terms(np.maximum(depth, 1e-3).ravel(), np.stack([u.ravel(), v.ravel()], 1), depth.shape) @ k
    return (1 / np.maximum(out, 0.05)).reshape(h, w_).astype(np.float32), float(np.median(np.abs(e) * z[ok]))
