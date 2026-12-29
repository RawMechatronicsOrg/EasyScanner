"""One closed mesh of the object, standing on z = 0 with its long side along x; what of it nobody measured is marked.

Measured: the laser's surface (and stereo's). Guessed, always the same way: the underside is flat, inside the lowest
outline; a hole is closed by the smoothest sheet (Poisson) that stays out of the space the camera looked through.
"""

import sys
from pathlib import Path

import cv2
import numba as nb
import numpy as np
import open3d as o3d
from scipy.ndimage import binary_opening, distance_transform_edt, gaussian_filter, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import cloud

sys.path.append(str(Path(__file__).resolve().parent.parent / "lines"))  # size.py

NEAR = 1.2  # mm: a place this near to a measured point is measured
FINE = 0.35  # mm, the grid the closed surface is taken from
THIN = 1.5  # mm: a part that sticks out and is thinner than twice this is less than the line can measure


class Mesh:
    """V (mm), F; guessed: per vertex; to: (R, o), board frame to the object's: (P - o) @ R.T; thin: an open skin round a thin
    part (thin.py), with no underside guessed flat"""

    def __init__(self, V, F, guessed, R, o, thin=False):
        self.V, self.F, self.guessed, self.R, self.o, self.thin = V, F, guessed.astype(bool), R, o, bool(thin)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.area = np.linalg.norm(n, axis=1) / 2
        self.Fn = n / np.maximum(2 * self.area, 1e-12)[:, None]
        v = np.stack([np.bincount(F.ravel(), np.repeat(n[:, i], 3), len(V)) for i in range(3)], 1)
        self.N = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        self.middle = V[F].mean(1)
        self.under = (self.Fn[:, 2] < -0.8) & (self.middle[:, 2] < 0.9) & (self.guessed[F].sum(1) >= 1) & (not self.thin)
        self.unseen = self.under | (self.guessed[F].mean(1) > 0.5)

    def save(self, path):
        np.savez(path, V=self.V, F=self.F, guessed=self.guessed, R=self.R, o=self.o, thin=self.thin)

    @classmethod
    def load(cls, path):
        return cls(**dict(np.load(path)))

    def scene(self):
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(o3d.core.Tensor(self.V.astype(np.float32)), o3d.core.Tensor(self.F.astype(np.uint32)))
        return s

    def object_frame(self, P):
        return (P - self.o) @ self.R.T

    def poses(self, R, t):
        """World-to-camera poses for the object's frame."""
        return R @ self.R.T, t + R @ self.o

    def closed(self):
        e = np.sort(np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), 1)
        return bool((np.unique(e, axis=0, return_counts=True)[1] == 2).all())

    def volume(self):
        a, b, c = (self.V[self.F[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


@nb.njit(cache=True)
def _march(free, eye, hit, lo, size, short):
    """Counts for every cube the rays that crossed it on their way from the camera, up to `short` mm before the surface."""
    dim = np.array(free.shape)
    for i in range(len(eye)):
        d = hit[i] - eye[i]
        far = np.sqrt((d * d).sum())
        d = d / far
        s = far - short
        last = -1
        while s > 0:
            c = np.floor((eye[i] + s * d - lo) / size).astype(np.int64)
            if c[0] < 0 or c[1] < 0 or c[2] < 0 or c[0] >= dim[0] or c[1] >= dim[1] or c[2] >= dim[2]:
                break
            h = (c[0] * dim[1] + c[1]) * dim[2] + c[2]
            if h != last:
                free[c[0], c[1], c[2]] += 1
                last = h
            s -= 0.7 * size


def seen_through(eye, hit, near, lo, dim, size=1.0, rays=600000):
    """Cubes the camera looked through: many rays crossed them, and no measured point `near` is within reach."""
    i = np.random.default_rng(0).permutation(len(eye))[:rays]
    free = np.zeros(dim, np.int32)
    _march(free, eye[i].astype(float), hit[i].astype(float), lo, size, 1.5)
    out = binary_opening(free >= 6, np.ones((3, 3, 3)))
    g = np.stack(np.meshgrid(*[lo[k] + size * (np.arange(dim[k]) + 0.5) for k in range(3)], indexing="ij"), -1)
    at = np.argwhere(out)
    out[tuple(at.T)] = cKDTree(near).query(g[tuple(at.T)], workers=-1)[0] > 1.3
    return out


def footprint(P, over, paper, step=0.5):
    """Where the object stands: inside the outline of its lowest points or right under the rest of it, but nowhere the
    paper itself was seen. -> mask, origin of its cells"""
    low = over < max(6.0, 0.15 * over.max())
    while low.sum() < 100:
        low = over < over[low].max() * 1.5 + 1 if low.any() else over < np.percentile(over, 20)
    lo = P[:, :2].min(0) - 4
    dim = np.ceil((np.ptp(P[:, :2], axis=0) + 8) / step).astype(int)
    m = np.zeros(dim[::-1], np.uint8)
    hull = cv2.convexHull(((P[low, :2] - lo) / step).astype(np.float32))
    cv2.fillPoly(m, [np.round(hull).astype(np.int32)], 1)
    c = ((P[:, :2] - lo) / step).astype(int)
    above = np.zeros_like(m)
    above[c[:, 1], c[:, 0]] = 1
    m |= cv2.morphologyEx(above, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    c = ((paper[:, :2] - lo) / step).astype(int)
    c = c[(c >= 0).all(1) & (c < dim).all(1)]
    seen = np.zeros_like(m)
    seen[c[:, 1], c[:, 0]] = 1
    seen = cv2.morphologyEx(cv2.morphologyEx(seen, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m & (1 - seen), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    m = gaussian_filter(m.astype(float), 2.0) > 0.5
    lab, k = label(m)
    if k == 0:
        raise SystemExit("no place found where the object stands")
    return lab == np.bincount(lab.ravel())[1:].argmax() + 1, lo


def build(s, ground, report, extra=None, apart=1.0, faces=None):
    """s: the surface step's arrays. extra: (points, normals) of stereo or of another scan, board frame, used where
    there is no point of the laser within `apart` mm. -> Mesh"""
    P, n, own = s["P"], s["n"], np.zeros(len(s["P"]), bool)
    eye, hit = s["eye"].astype(float), s["raw"].astype(float)
    if extra is not None:
        new = cKDTree(P).query(extra[0])[0] > apart
        P, n, own = np.r_[P, extra[0][new]], np.r_[n, extra[1][new]], np.r_[own, np.ones(new.sum(), bool)]
        report["points_added"] = int(new.sum())
    over = ground.over(P)
    whose = s.get("whose", np.zeros(len(hit), np.int8))  # 0: this scan; of a joined one 1: the object, 2: its own paper
    paper = hit[(whose == 0) & (np.abs(hit[:, 2] - ground.height(hit[:, :2])) < 0.9)]
    foot, lo2 = footprint(P[~own], over[~own], paper)
    inner = distance_transform_edt(foot) * 0.5
    y, x = np.where(inner > 0.8)
    under = np.stack([x + 0.5, y + 0.5], 1) * 0.5 + lo2
    under = np.c_[under, ground.height(under) + 0.1]
    base = under
    if own.any():  # another scan may have measured the underside: then it is not guessed
        under = under[cKDTree(P[own]).query(under)[0] > 3]
    # the object's own frame: z up from the paper under it, x along its long side
    A = np.c_[base[:, :2] - base[:, :2].mean(0), np.ones(len(base))]
    a, b, _ = np.linalg.lstsq(A, base[:, 2], rcond=None)[0]
    z = np.array([-a, -b, 1]) / np.sqrt(a * a + b * b + 1)
    (_, (w, h), turn) = cv2.minAreaRect(P[:, :2].astype(np.float32))
    turn = np.radians(turn if w >= h else turn + 90)
    x = np.array([np.cos(turn), np.sin(turn), 0])
    x *= np.sign(x[np.argmax(np.abs(x))])
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    R, o = np.stack([x, np.cross(z, x), z]), base.mean(0)
    Q, u, U = (P - o) @ R.T, n @ R.T, (under - o) @ R.T
    mid = (Q[:, :2].min(0) + Q[:, :2].max(0)) / 2
    o = o + mid @ R[:2]
    Q, U = Q - [*mid, 0], U - [*mid, 0]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.r_[Q, U]))
    pc.normals = o3d.utility.Vector3dVector(np.r_[u, np.tile([0, 0, -1.0], (len(U), 1))])
    depth = int(np.clip(np.ceil(np.log2(np.ptp(Q, axis=0).max() * 1.15 / 0.5)), 6, 10))
    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, scale=1.15, n_threads=cloud.nb.get_num_threads(), linear_fit=True)
    V, F, low = _solid(np.asarray(m.vertices), np.asarray(m.triangles), Q, U, (eye - o) @ R.T, (hit - o) @ R.T, report, faces, (Q, u) if (whose == 1).any() else None)
    o, Q = o + low * R[2], Q - [0, 0, low]
    measured = cKDTree(Q).query(V, workers=-1)[0] < NEAR
    M = Mesh(V, F, ~measured, R, o)
    side = ~M.under
    # the size goes by the outermost measured points (the mesh swells a little between them), a ring left out not among them
    body = Q[M.scene().compute_distance(o3d.core.Tensor(Q.astype(np.float32))).numpy() < 1.5]
    report.update(size_mm=[*(round(float(v), 1) for v in np.ptp(body, axis=0)[:2]), round(float(body[:, 2].max()), 1)],
                  flat_sides_mm=_flat(body), volume_cm3=round(M.volume() / 1000, 1), closed=M.closed(), faces=len(F),
                  area_cm2=round(float(M.area.sum()) / 100, 1), guessed_share=float(M.area[side & M.unseen].sum() / M.area[side].sum()))
    d = M.scene().compute_distance(o3d.core.Tensor(((hit - o) @ R.T)[(ground.over(hit) > 2.5) & (whose < 2)].astype(np.float32))).numpy()
    report.update(points_to_mesh_mm=[float(np.median(d)), float(np.percentile(d, 95))])
    return M


def new_to(P, n, Q, m, reach):
    """Which of the points (P, n) show a surface that (Q, m) has nothing of within `reach` mm. One that faces another way is
    another surface: past an edge, or the other side of a wall."""
    d, i = cKDTree(Q).query(P, 6, workers=-1)
    return ~((d < reach) & ((m[i] * n[:, None]).sum(2) > 0.5)).any(1)


def _flat(Q):
    """Length, width and height between flat opposite sides, for what has them (the repository's own ruler for boxes);
    None for what has not."""
    from size import MIN_SIDE, measure
    if np.histogram(Q[:, 2], np.arange(Q[:, 2].min(), Q[:, 2].max() + 1, 0.5))[0].max() < MIN_SIDE:
        return None
    m = measure(Q)
    ok = all(np.isfinite(v[0]) and v[2] < 0.3 and v[1] > 0.04 * len(Q) for v in m.values())
    return [round(float(m[k][0]), 2) for k in ("length", "width", "height")] if ok else None


def _split_touching(V, F):
    """The surface may touch itself in a point or along an edge; there each sheet gets vertices of its own, or nothing
    that unrolls it will take it. Two triangles back to back, which thinning leaves now and then, enclose nothing: out."""
    _, same = np.unique(np.sort(F, 1), axis=0, return_inverse=True)
    way = np.where((F[:, 0] < F[:, 1]).astype(int) + (F[:, 1] < F[:, 2]) + (F[:, 2] < F[:, 0]) == 2, 1, -1)
    left = np.bincount(same.ravel(), way)[same.ravel()]
    keep = left == way  # one that is alone; of three, the one without a partner
    keep[keep] = np.isin(np.where(keep)[0], np.unique(np.where(keep, same.ravel(), -1), return_index=True)[1])
    F = F[keep]
    n = len(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    face = np.tile(np.arange(n), 3)
    corner = np.concatenate([np.stack([np.full(n, a), np.full(n, b)], 1) for a, b in ((0, 1), (1, 2), (2, 0))])
    turned = e[:, 0] > e[:, 1]
    e, corner = np.where(turned[:, None], e[:, ::-1], e), np.where(turned[:, None], corner[:, ::-1], corner)
    key = e[:, 0].astype(np.int64) * len(V) + e[:, 1]
    order = np.lexsort((turned, key))
    _, first, many = np.unique(key[order], return_index=True, return_counts=True)
    links = []
    for k in np.unique(many[many % 2 == 0]):
        rows = order[first[many == k][:, None] + np.arange(k)]  # the first half runs the edge one way, the rest the other
        if k > 2:  # two sheets on one edge: each face goes with the one it makes the sharper wedge of matter with
            rows = np.concatenate([_wedges(V, F, e, face, r) for r in rows])
        else:
            rows = rows.reshape(-1, 2)
        a, b = rows[:, 0], rows[:, 1]
        links += [np.stack([face[a] * 3 + corner[a, i], face[b] * 3 + corner[b, i]], 1) for i in (0, 1)]
    links = np.concatenate(links)
    _, lab = connected_components(csr_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(3 * n, 3 * n)), directed=False)
    _, at, new = np.unique(lab, return_index=True, return_inverse=True)
    return V[F.ravel()[at]], new.reshape(-1, 3)


def _wedges(V, F, e, face, rows):
    """Pairs of the half edges `rows` of one edge, each with the next about it inside the body."""
    u, v = V[e[rows[0], 0]], V[e[rows[0], 1]]
    axis = (v - u) / max(np.linalg.norm(v - u), 1e-12)
    third = V[F[face[rows]]].sum(1) - u - v - u
    third = third - (third @ axis)[:, None] * axis
    x = third[0] / max(np.linalg.norm(third[0]), 1e-12)
    a = np.arctan2(third @ np.cross(axis, x), third @ x) % (2 * np.pi)
    half = len(rows) // 2
    left, out = list(range(half, len(rows))), []
    for i in range(half):  # the matter lies on the side the face's edge runs it by: the turn there is the wedge
        j = min(left, key=lambda j: (a[i] - a[j]) % (2 * np.pi))
        left.remove(j)
        out.append((rows[i], rows[j]))
    return np.array(out)


def _fine(coarse, shape, step, first=0.0):
    """A coarse grid of distances on the fine one: `step` fine cells from one coarse place to the next, the first of
    them `first` fine cells in."""
    at = [np.clip((np.arange(n, dtype=np.float32) - first) / step, 0, m - 1) for n, m in zip(shape, coarse.shape)]
    out = coarse.astype(np.float32)
    for k, c in enumerate(at):  # one axis after another: linear in each
        i = np.minimum(c.astype(int), coarse.shape[k] - 2)
        w = (c - i).reshape([-1 if j == k else 1 for j in range(3)])
        out = np.take(out, i, k) * (1 - w) + np.take(out, i + 1, k) * w
    return out


def _thin(solid, h, report, lo, seen=None):
    """Cubes of parts that stick out and are thinner than the line can measure: a wire, a ring. Left out and said so.
    `seen`: the measured points of two scans joined, with their normals; what they show from both sides, a car's wing, stays."""
    opened = distance_transform_edt(~(distance_transform_edt(solid) * h >= THIN)) * h <= THIN
    lab, k = label(solid & (distance_transform_edt(~opened) * h > 1.2))
    out = np.bincount(lab.ravel(), minlength=k + 1) * h**3 > 8
    out[0] = False
    if seen is not None and out.any():
        P, n = seen
        tree = cKDTree(P)
        for c in np.where(out)[0]:
            d, i = tree.query(np.argwhere(lab == c) * h + lo, 12, distance_upper_bound=NEAR + h, workers=-1)
            near = np.isfinite(d)
            u = n[np.unique(i[near])]
            if near[:, 0].mean() > 0.7 and len(u) > 10:
                way = u @ np.linalg.eigh(u.T @ u)[1][:, 2]  # the way they look the most, and how many look back
                out[c] = min((way > 0.4).mean(), (way < -0.4).mean()) < 0.15
    report["thin_parts_left_out"] = int(out.sum())
    if not out.any():
        return np.zeros_like(solid)
    away = out[lab]
    return away | (solid & ~opened & (distance_transform_edt(~away) * h < 2 * THIN))


def _solid(V, F, Q, U, eye, hit, report, faces, seen=None):
    """The inside of the Poisson surface, less what was looked through, less slivers that stick out; its boundary,
    set down on z = 0, and by how much that was."""
    from skimage.measure import marching_cubes
    lo, hi = np.r_[Q, U].min(0) - 4, np.r_[Q, U].max(0) + 4
    h = max(FINE, (np.prod(hi - lo) / 3e7) ** (1 / 3))
    dim = np.ceil((hi - lo) / h).astype(int) // 4 * 4 + 4
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    g = np.stack(np.meshgrid(*[lo[i] + h * np.arange(dim[i]) for i in range(3)], indexing="ij"), -1).astype(np.float32)
    coarse = s.compute_signed_distance(o3d.core.Tensor(g[::4, ::4, ::4].copy()), nsamples=5).numpy()
    S = np.repeat(np.repeat(np.repeat(coarse, 4, 0), 4, 1), 4, 2)
    near = np.abs(S) < 4 * h * np.sqrt(3) + 0.5  # a cube's corner may be this far from a surface that crosses it
    S[near] = s.compute_signed_distance(o3d.core.Tensor(g[near]), nsamples=3).numpy()
    S = np.maximum(S, -g[..., 2])  # nothing under the paper
    # a guess does not reach out of what was measured
    hull = o3d.t.geometry.RaycastingScene()
    hull.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.r_[Q, U])).compute_convex_hull()[0]))
    out = _fine(hull.compute_signed_distance(o3d.core.Tensor(g[::4, ::4, ::4].copy())).numpy(), S.shape, 4)
    near &= out > -4 * h * np.sqrt(3) - 1
    out[near] = hull.compute_signed_distance(o3d.core.Tensor(g[near])).numpy()
    S = np.maximum(S, out - 0.7)
    free = seen_through(eye, hit, np.r_[Q, U], lo, np.ceil(dim * h).astype(int) + 1)
    into = _fine(distance_transform_edt(free) - 1.0, S.shape, 1 / h, 0.5 / h)  # mm past the first cube, which may hold the surface
    report["looked_through_cm3"] = round(float(((S < 0) & (into > 0)).sum() * h**3 / 1000), 2)
    S = np.where(into > 0, np.maximum(S, into), S)
    away = _thin(S[::2, ::2, ::2] < 0, 2 * h, report, lo, seen)
    S[np.repeat(np.repeat(np.repeat(away, 2, 0), 2, 1), 2, 2)] = 0.2
    lab, _ = label(S < 0)
    S[(S < 0) & (lab != np.bincount(lab.ravel())[1:].argmax() + 1)] = 0.2
    lab, _ = label(S >= 0)
    S[(S >= 0) & (lab != lab[0, 0, 0])] = -0.2  # no bubbles inside
    v, f, _, _ = marching_cubes(gaussian_filter(S, 0.45), 0.0, spacing=(h,) * 3)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v + lo), o3d.utility.Vector3iVector(f))
    m = m.simplify_quadric_decimation(faces or int(np.clip(m.get_surface_area() * 4.5, 20000, 400000)))
    v, f = np.asarray(m.vertices), np.asarray(m.triangles)
    low = float(v[:, 2].min())
    v[:, 2] -= low
    if np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() < 0:
        f = f[:, ::-1]
    return *_split_touching(v, f), low
