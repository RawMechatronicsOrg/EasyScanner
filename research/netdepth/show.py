"""Pictures of surfaces: lit by their slant, coloured by how far they are from the truth where a gap was. Only for looking; the numbers are
judge.py's.

    gpy show.py WORK SCAN LAYOUT [--net base] [--from X Y Z]        -> WORK/scan/LAYOUT.jpg"""

import argparse

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import common
import hide
from trial import scene

SIDE, FULL = 620, 3.0  # px of a panel; mm that are full red or blue


def look(V, F, mid, way, wide, colour=None):
    """The surface from `way` (towards the eye), without perspective, `wide` mm across. colour(points) -> (n, 3) RGB 0..1 or nan for grey"""
    way = way / np.linalg.norm(way)
    x = np.cross([0, 0, 1.0], way)
    x = np.array([1.0, 0, 0]) if np.linalg.norm(x) < 0.05 else x / np.linalg.norm(x)
    y = np.cross(way, x)
    a, b = np.meshgrid(np.linspace(-0.5, 0.5, SIDE) * wide, -np.linspace(-0.5, 0.5, SIDE) * wide)
    o = mid + a[..., None] * x + b[..., None] * y + 300 * way
    r = scene(V, F).cast_rays(o3d.core.Tensor(np.concatenate([o, np.broadcast_to(-way, o.shape)], -1).astype(np.float32)))
    t, n = r["t_hit"].numpy(), r["primitive_normals"].numpy()
    hit = np.isfinite(t)
    light = np.abs(n @ (way + 0.5 * y - 0.4 * x)) / np.linalg.norm(way + 0.5 * y - 0.4 * x)
    im = np.full((SIDE, SIDE, 3), 1.0)
    base = np.full((hit.sum(), 3), 0.8)
    if colour:
        c = colour(o[hit] - t[hit][:, None] * way)
        base = np.where(np.isfinite(c), c, base)
    im[hit] = base * (0.25 + 0.75 * light[hit][:, None])
    return (im[..., ::-1] * 255).astype(np.uint8)


def by_miss(P, n, near=1.0):
    """Colours by how far a surface is from the points P: white on them, red outside, blue inside; grey away from them."""
    tree = cKDTree(P)

    def colour(X):
        d, i = tree.query(X, 6)
        e = ((X - P[i[:, 0]]) * n[i[:, 0]]).sum(1)
        side = np.sqrt(np.maximum(d[:, 0] ** 2 - e**2, 0))
        k = np.clip(np.abs(e) / FULL, 0, 1)[:, None]
        c = np.where((e > 0)[:, None], [1.0, 0.25, 0.2], [0.2, 0.4, 1.0]) * k + (1 - k)
        return np.where((side < near)[:, None], c, np.nan)
    return colour


def dots(P, n, mid, way, wide):
    """Points as small discs."""
    ring = 0.45 * np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 7)[:-1]])
    u = np.cross(n, [0.3, 0.5, 0.8])
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    V = P[:, None] + ring[:, 0, None] * u[:, None] + ring[:, 1, None] * np.cross(n, u)[:, None]
    i = np.arange(len(P))[:, None] * 6
    return look(V.reshape(-1, 3), np.concatenate([i + [0, k, k + 1] for k in range(1, 5)]), mid, way, wide)


def sheet(panels, columns=3):
    out = []
    for word, im in panels:
        im = im.copy()
        cv2.putText(im, word, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
        out.append(im)
    out += [np.full_like(out[0], 255)] * (-len(out) % columns)
    return np.vstack([np.hstack(out[k:k + columns]) for k in range(0, len(out), columns)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("scan")
    p.add_argument("layout")
    p.add_argument("--net", default="base")
    p.add_argument("--from", dest="way", type=float, nargs=3, default=[0.5, -0.8, 0.9])
    a = p.parse_args()
    scan = common.Scan(a.work, a.scan)
    T, f = hide.Truth(scan), scan.dir / "trial" / f"{a.layout}.npz"
    z, b = np.load(f), np.load(f.with_name(f"{a.layout}.{a.net}.blend.npz"))
    P, n = T.P[z["gap"]], T.n[z["gap"]]
    M = scan.mesh
    mid, way, wide = (M.V.min(0) + M.V.max(0)) / 2 @ M.R + M.o, np.array(a.way) @ M.R, 1.15 * np.linalg.norm(np.ptp(M.V, axis=0))
    c = by_miss(P, n)
    panels = [("laser left", dots(z["rest_P"].astype(float), z["rest_n"].astype(float), mid, way, wide)),
              *((w, look(z["V"] if w == "smooth" else b[f"V_{k}"], z["F"] if w == "smooth" else b[f"F_{k}"], mid, way, wide, c)) for w, k in (("smooth", ""), ("net", "net"), ("blend", "blend"))),
              ("all of the laser", dots(T.P, T.n, mid, way, wide))]
    to = scan.dir / f"{a.layout}.jpg"
    cv2.imwrite(str(to), sheet(panels), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(to)


if __name__ == "__main__":
    main()
