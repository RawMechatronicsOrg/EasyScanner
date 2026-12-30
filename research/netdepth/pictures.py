"""The pictures the net is shown: of every scan some hundred, with the whole object in them and the laser's line off it where there are
enough such; the line that is left painted over; each turned about the camera's own middle so that the object lies in the picture's
middle, upright, and fills it.

    gpy pictures.py WORK [scan ...] [--size 504]

-> WORK/scan/pictures.npy, masked.npy, views.npz (as postscan's `frames`) and cut-504.npz (rgb, K, R, t, stain)"""

import argparse

import cv2
import numpy as np

import common
import views
from camera import project, rays
from laser import pixels

MOST = 120
FILL = 0.94  # of the picture's half that the object's sphere takes


def clear_of_line(scan, M, size, on_object=0.06):
    """The poses, with those blurred in name whose picture does not show the whole object, or shows the line on it."""
    P, st = scan.poses, scan.stripes()
    R, t = M.poses(P.R, P.t)
    v = M.V[:: max(1, len(M.V) // 400)]
    size = np.array(size)
    Y = np.einsum("nij,mj->nmi", R, v) + t[:, None]
    uv = project(Y, P.lens(np.arange(len(R)))[..., None])
    whole = ((uv > 12) & (uv < size - 13)).all(2).mean(1) > 0.97
    along = np.arange(st.at.shape[1])
    share = np.ones(len(R))
    for k in np.where(whole)[0]:
        hull = cv2.convexHull(uv[k].astype(np.float32))
        a = along[(st.strength[k] > 9) & (st.rival[k] < 0.75 * st.strength[k])]
        q = pixels(st, np.full(len(a), k), a)
        n = sum(cv2.pointPolygonTest(hull, (float(x), float(y)), True) > -6 for x, y in q[::4]) * 4
        share[k] = n / np.sqrt(cv2.contourArea(hull))
    for most in (on_object, 0.3, 0.7, 2.0):  # the line painted over as seldom as there are pictures without it
        ok = whole & (share <= most)
        if ok.sum() > 1.6 * MOST:
            break
    P.sharp = np.where(ok, P.sharp, 0)
    return share, most


def line_on(scan, st, k, K, shape):
    """Where the line lies in the picture of pose k without the lens: only along what was found as the line. The mask of postscan's
    `frames` takes in all that is green, which here may be the object."""
    a = np.where((st.strength[k] > 7) & (st.rival[k] < 0.75 * st.strength[k]))[0]
    q = rays(pixels(st, np.full(len(a), k), a), scan.poses.lens(k))[:, :2] * K[[0, 1], [0, 1]] + K[:2, 2]
    m = np.zeros(shape, np.uint8)
    for i in range(len(a) - 1):
        if a[i + 1] - a[i] < 25 and np.abs(q[i + 1] - q[i]).max() < 30:
            cv2.line(m, *(tuple(int(round(v)) for v in q[j]) for j in (i, i + 1)), 1, int(2 * (5 + 1.5 * st.width[k, a[i]])))
    return m > 0


def cut(im, stain, R, t, K, mid, radius, n):
    """The picture as a camera at the same place would have it that looks at `mid`, upright."""
    c = -R.T @ t
    z = mid - c
    far = np.linalg.norm(z)
    z /= far
    up = np.array([0, 0, 1.0]) - z * z[2]
    if np.linalg.norm(up) < 0.12:  # from right above: as the camera was held
        up = -R[1] - z * (-R[1] @ z)
    y = -up / np.linalg.norm(up)
    R2 = np.stack([np.cross(y, z), y, z])
    f = FILL * n / 2 / np.tan(np.arcsin(radius / far))
    K2 = np.array([[f, 0, (n - 1) / 2], [0, f, (n - 1) / 2], [0, 0, 1]])
    H = K @ R @ R2.T @ np.linalg.inv(K2)  # new pixel -> old
    clean = cv2.inpaint(im, stain.astype(np.uint8), 5, cv2.INPAINT_TELEA) if stain.any() else im
    flags = cv2.WARP_INVERSE_MAP
    out = cv2.warpPerspective(clean, H, (n, n), flags=flags | cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    st = cv2.warpPerspective(stain.astype(np.uint8) * 255, H, (n, n), flags=flags | cv2.INTER_LINEAR, borderValue=255) > 60
    return out, st, K2, R2, R2 @ -c


def prepare(scan, sizes, own=False):
    M, d = scan.mesh, scan.dir
    if not own and not (d / "views.npz").exists():
        cap = scan.capture()
        share, most = clear_of_line(scan, M, cap.size)
        views.choose.__defaults__ = (MOST,)
        r = {}
        V = views.prepare(cap, scan.poses, scan.stripes(), M, d, r)
        sel = np.searchsorted(scan.poses.frame, V.frame)
        print(f"{scan.name}: {len(V)} pictures from {r['distance_mm']} mm; the line crosses at most {most:.0%} of the object, half {np.median(share[sel]):.1%}", flush=True)
    V = views.Views.load(scan.post / "work" if own else d)
    lo, hi = M.V.min(0), M.V.max(0)
    mid, radius = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
    st, sel = scan.stripes(), np.searchsorted(scan.poses.frame, V.frame)
    uv = np.einsum("nij,mj->nmi", V.R, M.V[::200]) + V.t[:, None]
    uv = uv[..., :2] / uv[..., 2:] * V.K[:, None, [0, 1], [0, 1]] + V.K[:, None, [0, 1], [2, 2]]
    use = np.where(((uv > 5) & (uv < np.array(V.size) - 6)).all(2).mean(1) > 0.9)[0]
    use = use[np.unique(np.linspace(0, len(use) - 1, min(MOST, len(use))).astype(int))]
    stain = {k: line_on(scan, st, sel[k], V.K[k], V.pictures.shape[1:3]) for k in use}
    for n in sizes:
        got = [cut(np.array(V.pictures[k]), stain[k], V.R[k], V.t[k], V.K[k], mid, radius, n) for k in use]
        rgb, on, K, R, t = (np.stack(a) for a in zip(*got))
        np.savez(d / f"cut-{n}.npz", rgb=rgb[..., ::-1], stain=on, K=K, R=R, t=t)
        i = np.linspace(0, len(rgb) - 1, 12).astype(int)
        sheet = np.vstack([np.hstack([cv2.resize(rgb[j], (360, 360), interpolation=cv2.INTER_AREA) for j in r]) for r in i.reshape(3, 4)])
        cv2.imwrite(str(d / f"cut-{n}.jpg"), sheet)
        print(f"{scan.name}: {len(use)} cut to {n}, {K[:, 0, 0].mean():.0f} px a unit, {np.median(K[:, 0, 0] / np.linalg.norm(t, axis=1)):.2f} px a mm", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("scan", nargs="*")
    p.add_argument("--size", type=int, nargs="+", default=[504])
    p.add_argument("--own", action="store_true", help="the frames postscan took itself, those with the whole object: no film is read")
    a = p.parse_args()
    for name in a.scan or common.scans(a.work):
        prepare(common.Scan(a.work, name), a.size, a.own)
