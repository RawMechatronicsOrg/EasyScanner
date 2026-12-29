"""Parts of a millimetre or two of plastic, scanned from one side and then from the other: a car's body, a tray, a lid.

The two scans have hardly a surface in common, only rims. What tells their place is that one lies behind the other at an
even depth nearly everywhere. The model is one skin round both, not carved by what the camera looked through: that is
done in cubes of a millimetre, and they eat a wall as thin.
"""

import numpy as np
import open3d as o3d
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import mesh as mesh_
from camera import rotation

DEEPEST = 4.0  # mm: a wall is no thicker
ASIDE = 1.2  # mm: and what lies behind a place lies no further to the side of it
SHARE = 0.2  # of the points of one side must have the other behind them, or this is no thin part: wrong pairs had 0.09 at most, right ones 0.24
LOWEST = 0.004  # of the points lie under what counts as the lowest place: noise
LEAST = 0.8  # mm: the two sides are kept so far apart where the noise would let them meet
REACH = 1.8  # mm: beyond this from any measured point the skin is no part of the thing
HOLE = 1.0  # cm2: but a hole up to this big is closed, and marked as guessed


def behind(P, n, Q, m, tree=None, which=False):
    """How deep under the surface (Q, m) the points P lie that look the other way (`n` against `m`), mm; nan: none there.
    `which`: and under which of its points."""
    d, i = (tree or cKDTree(Q)).query(P, 8, distance_upper_bound=DEEPEST + 1, workers=-1)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    v = Q[i] - P[:, None]
    deep = (v * m[i]).sum(2)
    ok &= ((m[i] * n[:, None]).sum(2) < -0.5) & (np.linalg.norm(v - deep[..., None] * m[i], axis=2) < ASIDE) & (np.abs(deep) < DEEPEST)
    deep = np.where(ok, deep, np.nan)
    near = np.where(ok, d, np.inf).argmin(1)
    at = np.arange(len(P))
    return (deep[at, near], i[at, near]) if which else deep[at, near]


def back_to_back(P, n, Q, m):
    """Share of the places that lie behind each other at an even depth, of the side that has more of it; that depth, its spread, mm."""
    best = 0.0, np.nan, np.nan
    for a in ((P, n, Q, m), (Q, m, P, n)):
        d = behind(*a)
        d = d[np.isfinite(d)]
        if len(d) < 50:
            continue
        mid = float(np.median(d))
        even = np.abs(d - mid) < max(0.6, 0.4 * mid)
        share = float(even.sum() / len(a[0])) if mid > 0.3 else 0.0
        if share > best[0]:
            best = share, mid, float(np.median(np.abs(d - mid)))
    return best


def alike(P, n, Q, m):
    """Of the places both scans saw from the same side: the share of all that lies within half a millimetre of the other, and the
    share that lies more than one off it. Of the side that has more of both."""
    best = 0.0, 0.0
    for p, u, q, v in ((P, n, Q, m), (Q, m, P, n)):
        d, i = cKDTree(q).query(p, 6, distance_upper_bound=DEEPEST + 1, workers=-1)
        ok = np.isfinite(d)
        i = np.where(ok, i, 0)
        w = q[i] - p[:, None]
        e = (w * v[i]).sum(2)
        ok &= ((u[:, None] * v[i]).sum(2) > 0.75) & (np.linalg.norm(w - e[..., None] * v[i], axis=2) < ASIDE)
        e = np.where(ok, np.abs(e), np.inf).min(1)
        got = float((e < 0.5).mean()), float(((e > 1) & np.isfinite(e)).mean())
        best = max(best, got, key=sum)
    return best


def lay(P, n, Q, m, tree, R, t, rounds=60, far=6.0, near=0.6, even=False, on_paper=(False, False)):
    """Point to plane on what looks the same way, the reach narrowing: the rims, and what both saw. `even`: and what lies
    behind a place is to lie there as deep as everywhere, which holds the whole part and not its rims alone. `on_paper`: the
    first scan's thing lay on the plane z = 0 of its frame, so that is where the lowest the second saw of it ends; and the
    other way round. -> R, t"""
    wall = None
    for k in range(rounds):
        X, N = P @ R.T + t, n @ R.T
        d, i = tree.query(X, distance_upper_bound=max(near, far * 0.9**k))
        ok = np.isfinite(d)
        ok[ok] = (N[ok] * m[i[ok]]).sum(1) > 0.75
        if ok.sum() < 60:
            break
        x, u = X[ok], m[i[ok]]
        e = ((Q[i[ok]] - x) * u).sum(1)
        rows = [(x, u, e, 1 / (1 + (e / max(0.15, 1.5 * np.median(np.abs(e)))) ** 2), 0.0)]
        if even:
            deep, q = behind(X, N, Q, m, tree, True)
            ok = np.isfinite(deep) & (deep > -1)
            under = X if np.quantile(X[:, 2], LOWEST) > -2.5 or ok.sum() < 60 else X[ok]  # the whole may go on below the part
            if ok.sum() > 60:
                deep, u = deep[ok], m[q[ok]]
                wall = max(np.median(deep), 0.5) if wall is None else wall
                f = np.abs(deep - wall)
                rows.append((X[ok], u, deep, 1 / (1 + (f / max(0.3, 1.5 * np.median(f))) ** 2), 1.0))
                # what both saw is measured, an even wall is only likely: so few as the former are, they weigh no less
                more = max(1.0, rows[1][3].sum() / rows[0][3].sum())
                rows[0] = (*rows[0][:3], rows[0][3] * more, 0.0)
            much = sum(r[3].sum() for r in rows)
            for on, z, x, u in ((on_paper[0], under[:, 2], under, np.array([0, 0, -1.0])), (on_paper[1], (Q - t) @ R[:, 2], Q, R[:, 2])):
                low = np.quantile(z, LOWEST)
                if on and abs(low) < 2.5:  # under the paper there is nothing; above it the lowest rim may have been missed
                    at = z < low + 0.4
                    rows.append((x[at], np.tile(u, (at.sum(), 1)), z[at], np.full(at.sum(), much / at.sum() / (1 + (max(low, 0) / 0.4) ** 2)), 0.0))
        J = np.concatenate([np.c_[np.cross(x, u), u, np.full(len(x), w)] for x, u, _, _, w in rows])
        e, w = (np.concatenate([r[c] for r in rows]) for c in (2, 3))
        s = np.linalg.solve((J * w[:, None]).T @ J + 1e-3 * np.eye(7), (J * w[:, None]).T @ e)
        wall = None if wall is None else float(np.clip(s[6], 0.5, DEEPEST))
        T = rotation(s[None, :3])[0]
        R, t = T @ R, T @ t + s[3:6]
        if k > 25 and np.abs(s[:6]).max() < 1e-5:
            break
    return R, t


def looked_through(side):
    """-> how deep each of the given places (the side's frame) lies in what its camera looked through, mm"""
    eye, hit = (side.mesh.object_frame(side.s[k].astype(float)) for k in ("eye", "raw"))
    lo = np.minimum(side.P.min(0), 0) - 8
    dim = np.ceil(side.P.max(0) + 30 - lo).astype(int)
    deep = distance_transform_edt(mesh_.seen_through(eye, hit, side.P, lo, dim))

    def at(P):
        i = np.floor(P - lo).astype(int)
        ok = ((i >= 0) & (i < dim)).all(1)
        out = np.zeros(len(P))
        out[ok] = deep[tuple(i[ok].T)]
        return out
    return at


def _some(P, n, step):
    """A point of each cube of `step` mm."""
    i = np.unique(np.floor(P / step).astype(np.int64), axis=0, return_index=True)[1]
    return P[i], n[i]


def place(a, b, report, whole=False, best=False):
    """Where the scan b lies on the scan a if the thing is thin: (R, t), or None where it is not. Every way it may have been put
    down is tried; the best must have the two sides behind each other on much of the part, nothing of one scan where the other
    looked through, and the next way must be far worse. `whole`: b is of the whole thing that a is a part of;
    `best`: the best way is taken however near the next."""
    Q, m = _some(a.P, a.n, 0.8)
    P, n = _some(b.P, b.n, 1.0)
    few = np.random.default_rng(0).permutation(len(P))[:2500]
    p, u = P[few], n[few]
    tree = cKDTree(Q)
    middle = lambda X: (np.quantile(X, 0.005, 0) + np.quantile(X, 0.995, 0)) / 2
    at = middle(P)
    apart = lambda x, y: np.degrees(np.arccos(np.clip((np.trace(x[1] @ y[1].T) - 1) / 2, -1, 1))) > 8 or np.linalg.norm(x[1] @ at + x[2] - y[1] @ at - y[2]) > 4
    tried = []
    for v in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (2, 0, 0)):
        D = rotation(np.array([v]) * np.pi / 2)[0]
        for k in range(12):
            R = rotation(np.array([[0, 0, k * np.pi / 6]]))[0] @ D
            t = middle(Q) - middle(P @ R.T)
            for up in (-3.0, 3.0):
                S, s = lay(p, u, Q, m, tree, R, t + [0, 0, up], 40)
                deep = behind(p @ S.T + s, u @ S.T, Q, m, tree)
                tried.append((np.mean(deep > 0.2), S, s))
    ways = []
    for x in sorted(tried, key=lambda x: -x[0]):
        if all(apart(x, y) for y in ways):
            ways.append(x)
        if len(ways) == 6 or x[0] < 0.4 * ways[0][0]:
            break
    fine = []
    through_a, through_b = looked_through(a), looked_through(b)
    for _, R, t in ways:
        # a flat floor slides along itself with nothing to tell of it but the rims: so from places round about, too
        tried = []
        for by in ((0, 0, 0), (-6, 0, 0), (-3, 0, 0), (3, 0, 0), (6, 0, 0), (0, -4, 0), (0, 4, 0), (0, 0, -1.5), (0, 0, 1.5)):
            S, s = lay(p, u, Q, m, tree, R, t + by, 40, even=True, on_paper=(True, not whole))
            X, N = p @ S.T + s, u @ S.T
            yes, no = alike(X, N, Q, m)
            tried.append(((back_to_back(X, N, Q, m)[0] + yes) * yes / max(yes + no, 1e-9), S, s))
        _, R, t = max(tried, key=lambda x: x[0])
        R, t = lay(P, n, Q, m, tree, R, t, far=2.0, even=True, on_paper=(True, not whole))
        X, N = P @ R.T + t, n @ R.T
        both, (yes, no) = back_to_back(X, N, Q, m), alike(X, N, Q, m)
        fits = yes / max(yes + no, 1e-9)
        # the whole has much that the part has not, so there only the part's own points are asked
        air = max(float((through_b((Q - t) @ R) > 2).mean()), 0.0 if whole else float((through_a(X) > 2).mean()))
        fine.append(((both[0] + yes) * fits * max(1 - 10 * air, 0), R, t, both, fits, air))
    fine.sort(key=lambda x: -x[0])
    told, R, t, (share, wall, spread), fits, air = fine[0]
    other = next((x[0] for x in fine[1:] if apart(x, fine[0])), 0.0)
    report.update(back_to_back=round(share, 2), agrees=round(fits, 2), contradicts=round(air, 3), next_way=round(other / max(told, 1e-9), 2))
    why = (f"only {share:.0%} of it has the other side behind it at an even depth" if share < SHARE else
           f"of what both saw from the same side only {fits:.0%} agrees" if fits < 0.6 else
           f"{air:.0%} of it lies where the other scan's camera looked through" if air > 0.08 else
           "it fits in more than one way; --best takes the best of them, look then whether it is the right one" if other > 0.7 * told and not best else None)
    if why:
        report["not_thin"] = why
        return None
    report.update(wall_mm=round(wall, 2), wall_spread_mm=round(spread, 2),
                  turned_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))))
    return R, t


def of_the_part(P, n, Q, m):
    """Which points of a scan of the whole thing are the part's, whose own scan is (Q, m): those with its other side behind them,
    those that are the very surface it has, and what lies between such, for the part's own scan has holes too."""
    deep = behind(P, n, Q, m)
    d, i = cKDTree(Q).query(P, workers=-1)
    own = np.isfinite(deep) & (deep > -1) | (d < 0.8) & ((n * m[i]).sum(1) > 0.75)
    tree = cKDTree(P)
    d, i = tree.query(P, min(24, len(P)), distance_upper_bound=2.5, workers=-1)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    ok &= (n[:, None] * n[i]).sum(2) > 0.6
    for _ in range(4):
        own = (own[i] & ok).sum(1) / np.maximum(ok.sum(1), 1) > 0.5
    # an island with nothing but the part about it, where the part's own scan had a hole
    k, l = np.nonzero(ok)
    l = i[k, l]
    out = ~own[k] & ~own[l]
    lab = connected_components(csr_matrix((np.ones(out.sum()), (k[out], l[out])), shape=(len(P),) * 2), directed=False)[1]
    size = np.bincount(lab[~own], minlength=lab.max() + 1) * np.median(d[:, 1]) ** 2
    edge = ~own[k] & own[l]
    near = np.isfinite(d[:, 1:]).sum(1)  # about a place on a rim there are fewer
    rim = np.bincount(lab[~own], (near < 0.6 * np.median(near))[~own], lab.max() + 1)
    held = np.bincount(lab[k[edge]], minlength=lab.max() + 1) > 0
    return own | ((size < 100 * HOLE) & held & (rim < 1))[lab]


def _crumbs(P, reach=3.0):
    """Points that hang on a rim like crumbs: about them there is far less than half a disc, which is what a clean edge has.
    The top of a wall is as narrow, but it has the wall's sides about it. Taken off in layers."""
    left = np.arange(len(P))
    for k in range(4):
        tree = cKDTree(P[left])
        d, i = tree.query(P[left], 64, distance_upper_bound=reach, workers=-1)
        ok = np.isfinite(d)
        i = np.where(ok, i, 0)
        many = ok.sum(1)
        mean = (P[left][i] * ok[..., None]).sum(1) / np.maximum(many, 1)[:, None]
        lean = np.linalg.norm(mean - P[left], axis=1)  # half a disc leans by 0.42 of its radius, a tip by more
        bad = (many < 0.3 * np.median(many)) | (lean > 0.5 * reach)
        if not bad.any():
            break
        left = left[~bad]
    out = np.ones(len(P), bool)
    out[left] = False
    return out


def skin(a, b, R, t, report, whole=False, wall=1.0):
    """One skin round what both scans saw, in the frame of a's model; `whole`: b saw more than the part. -> Mesh"""
    A, m, B, n = a.P, a.n, b.P @ R.T + t, b.n @ R.T
    (A, m), (B, n) = ((P[~bad], u[~bad]) for P, u, bad in ((A, m, _crumbs(A)), (B, n, _crumbs(B))))
    if whole:
        own = of_the_part(B, n, A, m)
        report["of_the_whole"] = round(float(own.mean()), 2)
        B, n = B[own], n[own]
    # what both saw from the same side is taken from the first alone, or there would be two sheets
    new = mesh_.new_to(B, n, A, m, REACH)
    B, n = B[new], n[new]
    deep, i = behind(B, n, A, m, which=True)
    near = (deep > -1) & (deep < LEAST)  # deeper than nothing: or the far edge of a slot would pass for a back
    B[near] -= m[i[near]] * (LEAST - deep[near])[:, None]
    report.update(points_added=int(new.sum()), kept_apart=round(float(near.mean()), 2) if len(near) else 0.0)
    P, N = np.r_[A, B], np.r_[m, n]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.normals = o3d.utility.Vector3dVector(N)
    depth = int(np.clip(np.ceil(np.log2(np.ptp(P, axis=0).max() * 1.15 / 0.25)), 6, 10))
    g, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, scale=1.15, linear_fit=True)
    V, F = np.asarray(g.vertices), np.asarray(g.triangles)
    tree = cKDTree(P)
    F = F[_skin(V, F, tree.query(V[F].mean(1), workers=-1)[0])]
    g = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    lab, many, _ = (np.asarray(x) for x in g.cluster_connected_triangles())
    g.remove_triangles_by_mask(many[lab] < max(200, 0.02 * len(F)))
    g.remove_unreferenced_vertices()
    g = g.filter_smooth_taubin(3)
    g = g.simplify_quadric_decimation(int(np.clip(g.get_surface_area() * 6, 30000, 400000)))
    g.remove_degenerate_triangles()
    g.remove_unreferenced_vertices()
    V, F = _sound(np.asarray(g.vertices), np.asarray(g.triangles))
    low = float(V[:, 2].min())
    old = a.mesh
    M = mesh_.Mesh(V - [0, 0, low], F, tree.query(V, workers=-1)[0] > mesh_.NEAR, old.R, old.o + low * old.R[2], thin=True)
    d = M.scene().compute_distance(o3d.core.Tensor((P - [0, 0, low]).astype(np.float32))).numpy()
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = e[0][e[1] == 1]
    area = float(M.area.sum())
    report.update(size_mm=[round(float(v), 1) for v in np.ptp(P, axis=0)], flat_sides_mm=None, closed=M.closed(), faces=len(F), area_cm2=round(area / 100, 1),
                  volume_cm3=round(area / 2 * wall / 1000, 1), open_edges_mm=round(float(np.linalg.norm(V[rim[:, 0]] - V[rim[:, 1]], axis=1).sum())),
                  guessed_share=float(M.area[M.unseen].sum() / area), one_side_share=_one_side(M), points_to_mesh_mm=[float(np.median(d)), float(np.percentile(d, 95))])
    return M


def _one_side(M):
    """Share of the skin with nothing behind it: going in from there one never comes out through a back, as where only one of
    the two scans saw the part."""
    ray = np.c_[M.middle - 0.01 * M.Fn, -M.Fn].astype(np.float32)
    r = M.scene().cast_rays(o3d.core.Tensor(ray))
    out = np.isfinite(r["t_hit"].numpy()) & ((r["primitive_normals"].numpy() * -M.Fn).sum(1) > 0)
    return float(M.area[~out].sum() / M.area.sum())


def _sound(V, F):
    """No edge with more than two faces: an open sheet that touches itself has such, and what unrolls it for the colours falls
    over them. Two sheets on an edge are parted; of an odd one the smaller face of those that run the edge the same way goes."""
    odd = True
    while True:
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        area = np.tile(np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1), 3)
        order = np.lexsort((-area, e[:, 1], e[:, 0]))
        again = order[1:][(np.diff(e[order], axis=0) == 0).all(1)]
        if odd:
            _, which, many = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
            again = again[many[which.ravel()[again]] % 2 == 1]
        elif not len(again):
            return V, F
        V, F = mesh_._split_touching(V, np.delete(F, np.unique(again % len(F)), axis=0))
        odd = False


def _skin(V, F, far):
    """Faces of the closed surface that are the thing's: near a measured point, or closing no more than a small hole."""
    keep = far < REACH
    c = np.asarray(o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F[~keep])).cluster_connected_triangles()[0])
    if not len(c):
        return keep
    n = np.linalg.norm(np.cross(V[F[~keep, 1]] - V[F[~keep, 0]], V[F[~keep, 2]] - V[F[~keep, 0]]), axis=1) / 2
    small = (np.bincount(c, n) < 100 * HOLE) & (np.bincount(c, far[~keep] * n) / np.maximum(np.bincount(c, n), 1e-9) < 2 * REACH)
    keep[~keep] = small[c]
    return keep
