"""The frames the pictures' part works with: sharp, well placed, from everywhere the camera was; without the lens, and
with the laser's line masked. Poses in the object's frame, K for each view."""

import cv2
import numpy as np

from camera import pinhole, project
from laser import excess

MOST = 240


class Views:
    def __init__(self, R, t, K, frame, sharp, size, folder):
        self.R, self.t, self.K, self.frame, self.sharp, self.size = R, t, K, frame, sharp, tuple(int(v) for v in size)
        self.pictures = np.load(folder / "pictures.npy", mmap_mode="r")
        self.masked = np.load(folder / "masked.npy", mmap_mode="r")

    def __len__(self):
        return len(self.R)

    @property
    def C(self):
        return -np.einsum("nji,nj->ni", self.R, self.t)

    @classmethod
    def load(cls, folder):
        return cls(folder=folder, **dict(np.load(folder / "views.npz")))

    def save(self, folder):
        np.savez(folder / "views.npz", R=self.R, t=self.t, K=self.K, frame=self.frame, sharp=self.sharp, size=self.size)


def choose(cap, poses, mesh, most=MOST):
    """Numbers of the poses to take: the best frame first, then the next best that stands apart from all taken."""
    R, t = mesh.poses(poses.R, poses.t)
    C = -np.einsum("nji,nj->ni", R, t)
    v = mesh.V[:: max(1, len(mesh.V) // 250)]
    Y = np.einsum("nij,mj->nmi", R, v) + t[:, None]
    uv = project(Y, poses.cam)
    part = ((uv > 8) & (uv < np.array(cap.size) - 9)).all(2).mean(1) * (Y[..., 2].min(1) > 30)
    mid = np.array([0, 0, mesh.V[:, 2].max() / 2])
    r = np.linalg.norm(C - mid, axis=1)
    s = poses.sharp / np.percentile(poses.sharp[poses.sharp > 0], 75)  # 0: not known
    board = ~poses.without
    middle = np.median(poses.rms[board])
    good = s - 1.2 * np.where(board, poses.rms - middle, 0) + 0.6 * np.minimum(part, 0.9) - 0.2 * r / np.median(r) + 0.004 * np.minimum(poses.seen, 30)
    fit = (part > 0.35) & (s > 0.85) & (~board | (poses.rms < max(0.45, np.percentile(poses.rms[board], 85))) & poses.well_seen(12))
    ms = cap.flash_ms()[poses.frame]
    fit &= np.isfinite(ms) | ~np.isfinite(ms).any()  # where the others' is told, one in doubt gives no colour
    order = np.argsort(-np.where(fit, good, -9))[: fit.sum()]
    if len(order) < 12:
        raise SystemExit(f"only {len(order)} frames are sharp and show the object: too few for a picture of it")
    # a short flash and one three times as long show two different things from one place: both are taken
    lit = np.nan_to_num(np.log(ms)) / np.log(3)
    apart = 14.0
    while True:
        took = []
        for i in order:
            if not took or (np.linalg.norm(C[took] - C[i], axis=1) + 60 * np.linalg.norm(R[took, 2] - R[i, 2], axis=1) + apart * np.abs(lit[took] - lit[i])).min() > apart:
                took.append(i)
            if len(took) > most:
                break
        if len(took) <= most:
            return np.array(sorted(took))
        apart *= 1.15


def _undo(n, im, slot, folder, cam, colour, line, standing):
    """The picture without the lens and what of it the laser touches, written to their places in the folder."""
    h, w = im.shape[:2]
    a, b = np.meshgrid(np.arange(float(w)), np.arange(float(h)))
    m = project(np.stack([(a - cam[2]) / cam[0], (b - cam[3]) / cam[1], np.ones_like(a)], -1), cam).astype(np.float32)
    at, strength, rival, width = (v[slot[n]] for v in line)
    e = cv2.GaussianBlur(excess(im, colour), (3, 3), 0)
    if standing:
        e = e.T
    base = cv2.blur(np.minimum(e, 60), (1, 121))  # a thing of the laser's colour is not the laser
    green = (e - base > 7).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(green, connectivity=8)
    keep = st[:, 4] >= 12
    keep[0] = False
    mask = cv2.dilate(keep[lab].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    for u in np.where((strength > 9) & (rival < 0.75 * strength))[0]:
        reach = 9 + 2 * float(width[u])
        mask[int(max(at[u] - reach, 0)):int(at[u] + reach + 1), max(u - 4, 0):u + 5] = 1
    if standing:
        mask = mask.T.copy()
    f = np.lib.format.open_memmap(f"{folder}/pictures.npy", "r+")
    f[slot[n]] = cv2.remap(im, m[..., 0], m[..., 1], cv2.INTER_LANCZOS4)
    f = np.lib.format.open_memmap(f"{folder}/masked.npy", "r+")
    f[slot[n]] = cv2.remap(mask * 255, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderValue=255) > 40


def prepare(cap, poses, stripes, mesh, folder, report):
    sel = choose(cap, poses, mesh)
    w, h = cap.size
    np.lib.format.open_memmap(folder / "pictures.npy", "w+", np.uint8, (len(sel), h, w, 3))
    np.lib.format.open_memmap(folder / "masked.npy", "w+", bool, (len(sel), h, w))
    line = [a[sel] for a in (stripes.at, stripes.strength, stripes.rival, stripes.width)]
    cap.each(_undo, poses.frame[sel], dict(zip(poses.frame[sel].tolist(), range(len(sel)))), str(folder), poses.cam, cap.colour, line, stripes.standing)
    R, t = mesh.poses(poses.R[sel], poses.t[sel])
    f = poses.cam
    V = Views(R, t, np.tile([[f[0], 0, f[2]], [0, f[1], f[3]], [0, 0, 1]], (len(sel), 1, 1)), poses.frame[sel], poses.sharp[sel], cap.size, folder)
    V.save(folder)
    report.update(views=len(V), distance_mm=round(float(np.median(np.linalg.norm(V.C, axis=1)))))
    return V


def coverage(mesh, R, t, K, size, steep=0.35):
    """For every face: how many of the cameras see its middle, unhidden and not too aslant."""
    import open3d as o3d
    s, n = mesh.scene(), np.zeros(len(mesh.F), int)
    for Rk, tk in zip(R, t):
        d = -Rk.T @ tk - mesh.middle
        r = np.linalg.norm(d, axis=1)
        uv = pinhole(mesh.middle @ Rk.T + tk, K)
        g = np.where(((d * mesh.Fn).sum(1) / r > steep) & (uv > 4).all(1) & (uv < np.array(size) - 5).all(1))[0]
        o = np.c_[mesh.middle[g] + mesh.Fn[g] * 0.05, d[g] / r[g, None]].astype(np.float32)
        n[g[~s.test_occlusions(o3d.core.Tensor(o)).numpy()]] += 1
    return n
