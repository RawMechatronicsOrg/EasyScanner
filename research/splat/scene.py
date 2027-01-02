"""A finished room and the pictures of its walk: what scantool's `build.py --seen` leaves in ROOM (seen.npz, room.bin, room.json), and nothing else.

    s = Scene(ROOM)

World: the room's own, metres, z DOWN (the board's frame). Poses: world to camera, OpenCV axes, of the camera as it lay (landscape, 1440 x 1080). Pixel centres at whole numbers.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / x) for x in ("research", "scantool")]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import Finder  # noqa: E402
from label import Left  # noqa: E402
from skin import KIND  # noqa: E402
from walk import TURNS  # noqa: E402


def unpacked(b):
    """The normals (n, 3) that skin.packed made two bytes of; they look out of the surface, to where the pictures were taken."""
    f = b.astype(np.float32) / 255 * 2 - 1
    z = 1 - np.abs(f).sum(1)
    k = z < 0
    x = np.where(k[:, None], (1 - np.abs(f[:, ::-1])) * np.where(f < 0, -1, 1), f)
    n = np.c_[x, z]
    return n / np.linalg.norm(n, axis=1, keepdims=True)


class Scene:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.room = self.folder.parent if self.folder.name == "back" else self.folder  # ROOM/back: pictures that had no say in the room, laid out alike
        for f in (self.folder / "seen.npz", self.room / "room.bin", self.room / "room.json"):
            if not f.is_file():
                raise SystemExit(f"{f} is missing. The room has to be built with `build.py ... --seen` (the guide does so with --names): that keeps the walk's pictures and their places beside it.")
        z = np.load(self.folder / "seen.npz")
        L = self.lens = json.loads(str(z["lens"]))
        self.w, self.h = L["width"], L["height"]
        self.K, self.dist = np.array([[L["fx"], 0, L["cx"]], [0, L["fy"], L["cy"]], [0, 0, 1.0]]), np.array(L["dist"], float)
        self.n, self.t = z["n"], z["t"]  # the frame's number, and s since the walk's first
        self.pose = np.einsum("nji,njk->nik", np.array([np.block([[TURNS[k], np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) for k in z["turned"]]), z["pose"])  # (n, 4, 4)
        self.eye = -np.einsum("nji,nj->ni", self.pose[:, :3, :3], self.pose[:, :3, 3])
        self._plane = self._find = None
        self._shape, self._turned, self._Kd, self._depth = z["shape"], z["turned"], z["K"], z["depth"]
        self._jpg, self._ends = z["jpg"], z["ends"]
        m1, m2 = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (self.w, self.h), cv2.CV_32FC1)
        self.maps, self.inside = (m1, m2), cv2.remap(np.full((self.h, self.w), 255, np.uint8), m1, m2, cv2.INTER_LINEAR) > 250
        self.full = self._full()
        laser = np.concatenate([z["laser"], z["held"]]) if len(z["held"]) else z["laser"]  # x y z, t, range
        self.laser_all = laser[np.argsort(laser[:, 3], kind="stable")]
        self.laser, self.held = (x[np.argsort(x[:, 3], kind="stable")] for x in (z["laser"], z["held"]))  # that made the room; that had no say in it

    def __len__(self):
        return len(self.n)

    def _full(self):
        """Whether the film goes from 0 to 255. The phones so far write black as 16 and white as 235, whatever the stream says: then most of what is black or burnt out lies there, not beyond.
        A film with neither is taken for one of these phones'."""
        count = np.zeros(256)
        for i in np.unique(np.linspace(0, len(self) - 1, 24).astype(int)):
            count += np.bincount((self._film(i)[::4, ::4].reshape(-1, 3) @ [0.114, 0.587, 0.299] + 0.5).astype(int), minlength=256)
        return bool(count[:12].sum() + count[244:].sum() > count[16:20].sum() + count[232:237].sum())

    def _film(self, i):
        return cv2.imdecode(self._jpg[self._ends[i - 1] if i else 0:self._ends[i]], 1)

    def film(self, i):
        """Picture `i` as it was filmed, with the lens, BGR bytes. Black is 16 and white 235, also of a film that has them at 0 and 255."""
        x = self._film(i)
        return cv2.LUT(x, (16 + np.arange(256) * 219 / 255 + 0.5).astype(np.uint8)) if self.full else x

    def picture(self, i):
        """Without the lens, RGB bytes, (h, w, 3): numbers as filmed, so 16 to 235. `inside` tells what of it was filmed."""
        return cv2.remap(self.film(i), *self.maps, cv2.INTER_LINEAR)[:, :, ::-1]

    def _of(self, L, i):
        a, b = np.searchsorted(L[:, 3], [self.t[i] - 2e-3, self.t[i] + 2e-3])
        return L[a:b, :3]

    def line(self, i, held=False):
        """The laser's line in picture `i`: u, v, depth (n, 3); `held`: only if it had no say in the room, None if it had."""
        L = self.held if held else self.laser_all
        x = self._of(L, i)
        y = x[:, :3] @ self.pose[i, :3, :3].T + self.pose[i, :3, 3]
        uv = y[:, :2] / y[:, 2:] * self.K[[0, 1], [0, 1]] + self.K[:2, 2]
        return np.c_[uv, y[:, 2]][np.argsort(uv[:, 0])] if len(x) else np.zeros((0, 3))

    def plane(self):
        """The laser's plane before the camera, n and d (m), n[2] > 0: what its points of all pictures lie on."""
        if self._plane is None:
            X = []
            for i in range(0, len(self), 3):
                x = self._of(self.laser_all, i)
                X.append(x[::7] @ self.pose[i, :3, :3].T + self.pose[i, :3, 3])
            X = np.concatenate(X)
            if len(X) < 100:
                raise SystemExit("the laser's line is in none of the pictures: without it nobody knows where it stains them")
            w = np.ones(len(X))
            for _ in range(15):
                m = (X * w[:, None]).sum(0) / w.sum()
                n = np.linalg.svd((X - m) * np.sqrt(w)[:, None], full_matrices=False)[2][2]
                e = (X - m) @ n
                w = 1 / (1 + (e / (2 * 1.4826 * np.median(np.abs(e)) + 1e-5)) ** 2) ** 2
            d = float(m @ n)
            self._plane = (n, d) if d > 0 else (-n, -d)
        return self._plane

    def stained(self, i, wide=29, film=None):
        """Where the laser's line colours picture `i` (h, w) bool: found in the film itself by splat's Finder, also where it is too faint or too far to be a range."""
        if self._find is None:
            n, d = self.plane()
            flat = lambda uv: cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.K, self.dist)[:, 0] if len(uv) else np.zeros((0, 2))  # noqa: E731
            self._find = Finder(SimpleNamespace(w=self.w, h=self.h, n=n, d=1000 * d, normal=flat))
        _, q = self._find(self.film(i) if film is None else film)
        m = np.zeros((self.h, self.w), np.uint8)
        uv = q * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
        uv = np.concatenate([uv, self.line(i)[:, :2]])
        uv = uv[np.argsort(uv[:, 0], kind="stable")]
        if len(uv) > 1:
            jump = np.flatnonzero(np.linalg.norm(np.diff(uv, axis=0), axis=1) > 40) + 1
            for p in np.split(uv, jump):
                cv2.polylines(m, [p.round().astype(np.int32)], False, 1, wide)
        # and where the laser's plane meets the picture's own depth: there it is, however faint
        (n, d), (z, K) = self.plane(), self.depth(i)
        h, w = z.shape
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        side = z * ((u - K[0, 2]) / K[0, 0] * n[0] + (v - K[1, 2]) / K[1, 1] * n[1] + n[2]) - d
        meets = np.zeros((h, w), np.uint8)
        meets[:-1] = (side[:-1] * side[1:] <= 0) & (z[:-1] > 0) & (z[1:] > 0) & (np.abs(z[1:] - z[:-1]) < 0.1 * z[:-1])
        A = np.array([[self.K[0, 0] / K[0, 0], 0, self.K[0, 2] - K[0, 2] * self.K[0, 0] / K[0, 0]], [0, self.K[1, 1] / K[1, 1], self.K[1, 2] - K[1, 2] * self.K[1, 1] / K[1, 1]]])
        meets = cv2.warpAffine(cv2.dilate(meets, np.ones((3, 5), np.uint8)), A, (self.w, self.h), flags=cv2.INTER_NEAREST)
        return (m | cv2.dilate(meets, np.ones((13, 5), np.uint8))) > 0

    def depth(self, i):
        """The net's depth of picture `i`, put right by the laser: (h', w') m, lying as the picture, and its K; 0: unknown. A third of the size."""
        s = self._shape
        a = int(np.prod(s[:i], 1).sum()) if i else 0
        d = self._depth[a:a + int(np.prod(s[i]))].reshape(s[i]).astype(np.float32) / 4000
        k, K = int(self._turned[i]), self._Kd[i]
        h, w = d.shape
        # an upright pixel (u, v) of the turned picture back to the lying one
        d, f, c = np.rot90(d, k).copy(), K[[0, 1], [0, 1]], K[:2, 2]
        c = {0: (c[0], c[1]), 1: (c[1], w - 1 - c[0]), 2: (w - 1 - c[0], h - 1 - c[1]), 3: (h - 1 - c[1], c[0])}[k]
        return d, np.array([[f[k % 2], 0, c[0]], [0, f[1 - k % 2], c[1]], [0, 0, 1.0]])

    def cloud(self):
        """room.bin: places (n, 3) m, normals (n, 3) out of the surface, colours (n, 3) bytes."""
        g, b = json.loads((self.room / "room.json").read_text(encoding="utf8"))["grid"], (self.room / "room.bin").read_bytes()
        P, N, C, i, (_, ny, nz) = [], [], [], 8, g["pieces"]
        while i < len(b):
            a, n = np.frombuffer(b, "<i4", 2, i)
            r = np.frombuffer(b, KIND, n, i + 8)
            P.append(np.array(g["low"]) + np.array([a // (ny * nz), a // nz % ny, a % nz]) * g["side"] - g["cube"] + r["p"] / 65535 * g["span"])
            N.append(r["n"])
            C.append(r["c"])
            i += 8 + n * KIND.itemsize
        return np.concatenate(P).astype(np.float32), unpacked(np.concatenate(N)), np.concatenate(C)

    def cubes(self, device="cuda:0"):
        """The grid of the room: label.Left, whose read(x, y, z) and surface() tell how far the surface is and what was looked at."""
        return Left(np.load(self.room / "seen.npz"), device)
