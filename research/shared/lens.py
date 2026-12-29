"""Brown's lens on pixels, as OpenCV has it: nine numbers, fx fy cx cy k1 k2 p1 p2 k3. The camera's frame is OpenCV's
(x right, y down, z forward), pixel centres lie at whole numbers."""

import numpy as np


def bend(x, y, k):
    """Where the ray (x, y, 1) goes behind the lens; `k`: k1 k2 p1 p2 k3."""
    k1, k2, p1, p2, k3 = k
    r = x * x + y * y
    d = 1 + r * (k1 + r * (k2 + r * k3))
    return x * d + 2 * p1 * x * y + p2 * (r + 2 * x * x), y * d + p1 * (r + 2 * y * y) + 2 * p2 * x * y


def unbend(xd, yd, k, rounds, far=np.inf):
    """The ray that `bend` sends there. `far`: the square of the radius past which the lens is taken as at it."""
    k1, k2, p1, p2, k3 = k
    x, y = xd, yd
    for _ in range(rounds):
        r = np.minimum(x * x + y * y, far)
        d = 1 + r * (k1 + r * (k2 + r * k3))
        x, y = (xd - 2 * p1 * x * y - p2 * (r + 2 * x * x)) / d, (yd - p1 * (r + 2 * y * y) - 2 * p2 * x * y) / d
    return x, y


def project(Y, lens):
    """Pixels of points (..., 3) in the camera's frame, all of them before it."""
    x, y = bend(Y[..., 0] / Y[..., 2], Y[..., 1] / Y[..., 2], lens[4:])
    return np.stack([lens[0] * x + lens[2], lens[1] * y + lens[3]], -1)


def rays(uv, lens, rounds=10):
    """Directions (x, y, 1) of pixels (..., 2)."""
    x, y = unbend((uv[..., 0] - lens[2]) / lens[0], (uv[..., 1] - lens[3]) / lens[1], lens[4:], rounds)
    return np.stack([x, y, np.ones_like(x)], -1)


def slopes(Y, lens):
    """Pixels of points (n, 3), and how they move with the point (n, 2, 3) and with the lens's nine numbers (n, 2, 9)."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = lens
    iz = 1 / Y[:, 2]
    x, y = Y[:, 0] * iz, Y[:, 1] * iz
    r = x * x + y * y
    d, dd = 1 + r * (k1 + r * (k2 + r * k3)), k1 + r * (2 * k2 + 3 * r * k3)
    xd, yd = bend(x, y, lens[4:])
    ux, uy = fx * (d + 2 * x * x * dd + 2 * p1 * y + 6 * p2 * x), fx * (2 * x * y * dd + 2 * p1 * x + 2 * p2 * y)
    vx, vy = fy * (2 * x * y * dd + 2 * p1 * x + 2 * p2 * y), fy * (d + 2 * y * y * dd + 6 * p1 * y + 2 * p2 * x)
    o, z = np.ones_like(x), np.zeros_like(x)
    by_point = np.stack([np.stack([ux * iz, uy * iz, -(ux * x + uy * y) * iz], 1), np.stack([vx * iz, vy * iz, -(vx * x + vy * y) * iz], 1)], 1)
    by_lens = np.stack([
        np.stack([xd, z, o, z, fx * x * r, fx * x * r * r, fx * 2 * x * y, fx * (r + 2 * x * x), fx * x * r**3], 1),
        np.stack([z, yd, z, o, fy * y * r, fy * y * r * r, fy * (r + 2 * y * y), fy * 2 * x * y, fy * y * r**3], 1)], 1)
    return np.stack([fx * xd + cx, fy * yd + cy], 1), by_point, by_lens
