"""What the steps share: the work folder, the camera, COLMAP's model as text."""

import json
from pathlib import Path

import cv2
import numpy as np


class Work:
    """The folder a walk is worked on in. `walk.json` is the one the walk left: the lens, the laser's plane, the size."""

    def __init__(self, folder):
        self.dir = Path(folder)
        self.walk = json.loads((self.dir / "walk.json").read_text(encoding="utf8"))
        lens, plane = self.walk["lens"], self.walk["laser_plane"]
        self.K = np.array([[lens["fx"], 0, lens["cx"]], [0, lens["fy"], lens["cy"]], [0, 0, 1.0]])
        self.dist = np.array(lens["dist"], float)
        self.w, self.h = self.walk["size"]
        self.n, self.d = np.array(plane["n"], float), float(plane["d"])
        if self.d < 0:
            self.n, self.d = -self.n, -self.d

    def __truediv__(self, name):
        return self.dir / name

    def normal(self, uv):
        """Pixels of the picture as it was taken, as points of the plane z = 1 before the camera."""
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        return cv2.undistortPoints(uv, self.K, self.dist)[:, 0] if len(uv) else np.zeros((0, 2))

    def flat(self, q):
        """Points of the plane z = 1 as pixels of the undistorted picture."""
        return np.asarray(q) * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]

    def picture(self, name):
        return cv2.imread(str(self / "images" / f"{name}.jpg"))

    def undistorted(self, name):
        return cv2.undistort(self.picture(name), self.K, self.dist)

    def line(self, name):
        """The laser's line in a frame: u, v, range in metres; and the same pixels on the plane z = 1."""
        s = read(self / "line" / f"{name}.npz")
        px = s["px"].reshape(-1, 4)
        return px[:, 0], px[:, 1], px[:, 2] / 1000, s["q"].reshape(-1, 2)


def read(file):
    """All the arrays of an .npz, and the file closed again."""
    with np.load(file) as z:
        return dict(z)


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_model(folder):
    """COLMAP's text model: {frame: (R, t, [u, v, point])}, {point: (xyz, rgb, error, sightings)}."""
    folder = Path(folder)
    images, points = {}, {}
    lines = [x for x in open(folder / "images.txt") if x[0] != "#"]
    for a, b in zip(lines[0::2], lines[1::2]):
        p = a.split()
        o = np.array(b.split(), float).reshape(-1, 3)
        images[Path(p[9]).stem] = rotation([float(x) for x in p[1:5]]), np.array(p[5:8], float), o[o[:, 2] >= 0]
    for x in open(folder / "points3D.txt"):
        if x[0] != "#":
            p = x.split()
            points[int(p[0])] = np.array(p[1:4], float), np.array(p[4:7], float), float(p[7]), (len(p) - 8) // 2
    return images, points


def beside_line(u, v, z, uv, off=30):
    """The laser's range at points of the picture beside its line, where the line runs smooth on both sides; NaN elsewhere."""
    out = np.full(len(uv), np.nan)
    if len(u) < 60 or not len(uv):
        return out
    k = np.searchsorted(u, uv[:, 0]).clip(12, len(u) - 13)
    near = (np.abs(u[k] - uv[:, 0]) < 3) & (np.abs(v[k] - uv[:, 1]) < off) & (np.abs(u[k + 12] - u[k - 12]) < 34)
    ok = near & (np.abs(z[k + 12] + z[k - 12] - 2 * z[k]) < 0.02 * z[k]) & (z[k] < 3.5)
    out[ok] = z[k][ok]
    return out


def tenths(x):
    return " ".join(f"{np.median(p):.3f}" for p in np.array_split(x, 10) if len(p))
