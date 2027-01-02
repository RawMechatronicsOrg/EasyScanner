"""Two scans of one object, lying differently, made into one model: what one could not see (the underside) the other did.

  join.py <folder A> <folder B> --out <folder>     both made by postscan.py at the level model or full
  ... --whole     B is a scan of the whole thing A is a part of: the car, and its body alone from the inside

A part of thin plastic is joined another way (thin.py): its two sides have only the rims in common, and lie back to back.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

import cloud
import mesh as mesh_
import passport
import thin
from camera import rotation
from laser import paper_grid
from stages import Job


class Side:
    """One of the two: its measured surface and model, both in its own object frame."""

    def __init__(self, folder):
        self.folder = Path(folder)
        need = [self.folder / "work" / f for f in ("surface.npz", "final.npz", "views.npz", "laid.npz", "lamp.npz", "uv.npz")] + [self.folder / "colour.png"]
        if not all(p.exists() for p in need):
            raise SystemExit(f"{folder}: run postscan.py --level model on that scan first")
        self.s = dict(np.load(need[0]))
        self.mesh = mesh_.Mesh.load(need[1])
        self.P, self.n = self.mesh.object_frame(self.s["P"]), self.s["n"] @ self.mesh.R.T
        self.scene, self.known = self.mesh.scene(), ~self.mesh.unseen
        self.p, self.u = spread_out(self.mesh, self.known)


def spread_out(m, known, n=20000):
    """Points evenly over what was measured of the model: the cloud's own lie thick where the line went often."""
    rng = np.random.default_rng(0)
    w = m.area * known
    f = rng.choice(len(w), n, p=w / w.sum())
    q = np.sqrt(rng.random((n, 1)))
    r = rng.random((n, 1))
    a, b, c = (m.V[m.F[f, k]] for k in range(3))
    return a * (1 - q) + b * q * (1 - r) + c * q * r, m.Fn[f]


def judge(a, b, R, t):
    """How the measured points of b lie on a: (share of those that fall where a measured too, share of these that agree,
    share of all that contradict, distances of those that agree). Where a only guessed, b may lie as it likes: turned
    over it must, and it is not to lose for that against a way of lying that hides what the two know of each other."""
    p, u = b.p @ R.T + t, b.u @ R.T
    r = a.scene.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))
    f = r["primitive_ids"].numpy().astype(int)
    d = np.linalg.norm(p - r["points"].numpy(), axis=1)
    known, same = a.known[f], (a.mesh.Fn[f] * u).sum(1) > 0.6
    yes = known & (d < 1.0) & same
    return known.mean(), yes.sum() / max(known.sum(), 1), (known & (d > 2.0)).mean(), d[yes]


def fit(a, b, R, t, tree, rounds=30, points=3000):
    """Point to plane, what is far or faces away left out, the reach narrowing."""
    p0, u0 = b.p[:points], b.u[:points]
    for k in range(rounds):
        reach = max(12 * 0.8**k, 1.2)
        p, u = p0 @ R.T + t, u0 @ R.T
        d, i = tree.query(p, distance_upper_bound=reach)
        ok = np.isfinite(d)
        ok[ok] = (a.n[i[ok]] * u[ok]).sum(1) > 0.5
        if ok.sum() < 60:
            return R, t
        q, m = a.P[i[ok]], a.n[i[ok]]
        r = ((p[ok] - q) * m).sum(1)
        w = 1 / (1 + (r / max(reach / 3, 0.3)) ** 2) ** 2
        J = np.c_[np.cross(p[ok], m), m]
        x = np.linalg.solve((J * w[:, None]).T @ J + 1e-3 * np.eye(6), -(J * w[:, None]).T @ r)
        T = rotation(x[None, :3])[0]
        R, t = T @ R, T @ t + x[3:]
        if k > 15 and np.abs(x).max() < 1e-5:
            break
    return R, t


def colours(side, P):
    """The model's colour (log) at places near its surface; nan where it is guessed. Both scans were measured against white
    paper, so the two can be compared as they are."""
    import cv2
    im = cv2.imread(str(side.folder / "colour.png"))[..., ::-1]
    uv = np.load(side.folder / "work" / "uv.npz")["uv"]
    r = side.scene.compute_closest_points(o3d.core.Tensor(P.astype(np.float32)))
    f, w = r["primitive_ids"].numpy().astype(int), r["primitive_uvs"].numpy()
    q = (uv[f] * np.c_[1 - w.sum(1), w][..., None]).sum(1)
    h = im.shape[0]
    c = np.log(im[np.clip(((1 - q[:, 1]) * h).astype(int), 0, h - 1), np.clip((q[:, 0] * h).astype(int), 0, h - 1)] + 4.0)
    c[~side.known[f]] = np.nan
    return c


def register(a, b, report):
    """Every way b may have been put down is tried; the winner must agree in shape, contradict nowhere, and stand apart
    from the next one (a box fits itself in several ways: there the colours decide)."""
    tree = cKDTree(a.P)
    mid = lambda s: np.r_[(s.mesh.V[:, :2].min(0) + s.mesh.V[:, :2].max(0)) / 2, s.mesh.V[:, 2].max() / 2]
    ma, mb = mid(a), mid(b)
    downs = [rotation(np.array([v]) * np.pi / 2)[0] for v in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (2, 0, 0))]
    tried = []
    for D in downs:
        for k in range(12):
            R = rotation(np.array([[0, 0, k * np.pi / 6]]))[0] @ D
            R, t = fit(a, b, R, ma - R @ mb, tree)
            common, yes, no, _ = judge(a, b, R, t)
            if common > 0.1:
                tried.append((yes - 2 * no, R, t))
    if not tried:
        raise SystemExit("the two scans have less than a tenth of the surface in common: too little to fit them by")
    tried.sort(key=lambda x: -x[0])
    apart = []
    for s, R, t in tried:
        if all(np.degrees(np.arccos(np.clip((np.trace(R @ Q.T) - 1) / 2, -1, 1))) > 8 or np.linalg.norm(R @ mb + t - Q @ mb - v) > 4 for _, Q, v in apart):
            apart.append((s, R, t))
        if len(apart) == 6:
            break
    close = [x for x in apart if x[0] > apart[0][0] - 0.12]
    looks = []  # how much of what the colours tell is told by both alike: 1 all of it, 0 none
    for s, R, t in close:
        p = b.p @ R.T + t
        r = a.scene.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))
        near = np.linalg.norm(p - r["points"].numpy(), axis=1) < 1
        u, v = colours(a, p[near]), colours(b, b.p[near])
        ok = np.isfinite(u).all(1) & np.isfinite(v).all(1)
        u, v = u[ok], v[ok]
        m = np.concatenate([u, v]).mean(0) if len(u) else 0
        looks.append(1 - float((np.minimum(np.abs(u - v), 1.5) ** 2).sum() / max(((u - m) ** 2 + (v - m) ** 2).sum(), 1e-9)) if len(u) > 300 else 0.0)
    order = np.argsort(-np.array(looks))
    s, R, t = close[int(order[0])]
    R, t = fit(a, b, R, t, tree, 60, len(b.p))
    common, yes, no, d = judge(a, b, R, t)
    # told apart: clearly better than the next, and good in itself, or the right way may not be among those tried
    sure = len(close) == 1 or (looks[order[0]] - looks[order[1]] > 0.1 and looks[order[0]] > 0.7)
    report.update(in_common=float(common), agrees=float(yes), contradicts=float(no), apart_mm=float(np.median(d)) if len(d) else 9.0, turned_deg=round(float(np.degrees(np.arccos(
        np.clip((np.trace(R) - 1) / 2, -1, 1))))), ways_alike=len(close), colours_alike=[round(x, 2) for x in sorted(looks, reverse=True)[:3]], sure=bool(sure))
    if yes < 0.6:
        raise SystemExit(f"the two scans do not fit each other: only {yes:.0%} of what both measured agrees. The object is soft and changed its shape, "
                         "or it is another one")
    if no > 0.08:
        raise SystemExit(f"the two scans contradict each other on {no:.0%} of the second: the object changed its shape, or it is another one")
    if not sure:
        raise SystemExit("the object fits itself in more than one way and its colours do not tell them apart: put a mark on it and scan again")
    return R, t


def place(a, b, report, whole=False, best=False):
    """Where b lies on a, and whether as the other side of a thin part. -> R, t, thin"""
    refused = None
    if not whole:
        try:
            return *register(a, b, report), False
        except SystemExit as e:
            refused = e
            report.clear()
    got = thin.place(a, b, report, whole, best)
    if got is None:
        why = report.pop("not_thin")
        raise SystemExit(f"{refused}. Nor are they the two sides of a thin part: {why}" if refused else f"the part was not found in the scan of the whole: {why}")
    if refused:
        report["not_solid"] = str(refused)
    return *got, True


def ease(a, b, R, t, near=1.5, wide=4.0):
    """The points of b moved along their normals by as much as it is off a round about, where both saw the same side, so that
    where a ends and b goes on there is no step. Away from there they stay. -> them in b's frame, the usual move"""
    P, n = b.P @ R.T + t, b.n @ R.T
    d, i = cKDTree(a.P).query(P, distance_upper_bound=near, workers=-1)
    ok = np.isfinite(d)
    ok[ok] = (n[ok] * a.n[i[ok]]).sum(1) > 0.8
    if ok.sum() < 60:
        return b.P, 0.0
    off = ((a.P[i[ok]] - P[ok]) * a.n[i[ok]]).sum(1)
    d, j = cKDTree(P[ok]).query(P, min(64, int(ok.sum())), distance_upper_bound=2.5 * wide, workers=-1)
    have = np.isfinite(d)
    j = np.where(have, j, 0)
    w = np.where(have, np.exp(-(d**2) / (2 * wide**2)), 0) * np.clip((n[ok][j] * n[:, None]).sum(2), 0, 1) ** 4
    by = (w * off[j]).sum(1) / (w.sum(1) + 4)
    return b.P + by[:, None] * b.n, float(np.median(np.abs(by[ok])))


class Both:
    """The views of the two scans as one, in the frame of the joined model."""

    def __init__(self, parts):
        self.parts = parts
        self.of = [(p, k) for p in parts for k in range(len(p))]
        self.R, self.t, self.K, self.sharp = (np.concatenate([getattr(p, n) for p in parts]) for n in ("R", "t", "K", "sharp"))
        self.size = parts[0].size
        self.pictures, self.masked = _Pick(self.of, "pictures"), _Pick(self.of, "masked")

    def __len__(self):
        return len(self.of)

    @property
    def C(self):
        return -np.einsum("nji,nj->ni", self.R, self.t)


class _Pick:
    def __init__(self, of, name):
        self.of, self.name = of, name

    def __getitem__(self, k):
        p, i = self.of[k]
        return getattr(p, self.name)[i]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", required=True)
    p.add_argument("--whole", action="store_true", help="B is a scan of the whole thing that A is a thin part of")
    p.add_argument("--best", action="store_true", help="take the best way a thin part fits, though another is nearly as good")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    a, b, job = Side(args.a), Side(args.b), Job(args.out, again=True)
    where = {}
    job.step("fit", [], lambda r: where.update(zip(("R", "t", "thin"), place(a, b, r, args.whole, args.best))))
    R, t = where["R"], where["t"]
    b.P, job.report["fit"]["eased_mm"] = ease(a, b, R, t)
    M, s = a.mesh, a.s

    def join(r):
        m = thin.skin(a, b, R, t, r, args.whole, job.report["fit"]["wall_mm"]) if where["thin"] else solid(r)
        m.save(job.work / "final.npz")
        # how the second scan's model lies in the joined one: x @ R.T + t
        np.savez(job.work / "second.npz", R=m.R @ M.R.T @ R, t=m.object_frame(t @ M.R + M.o))
        return m

    def solid(r):
        g = cloud.Ground(s["mask"], s["origin"], _paper(a.folder))
        back = lambda q: q @ M.R + M.o  # to the board of the first scan
        q, u = b.P @ R.T + t, b.n @ R.T
        eye, hit = (b.mesh.object_frame(b.s[k].astype(float)) @ R.T + t for k in ("eye", "raw"))
        paper_b = np.abs(b.s["raw"][:, 2] - _paper(b.folder)(b.s["raw"][:, :2])) < 2.5
        whose = np.r_[np.zeros(len(s["raw"]), np.int8), np.where(paper_b, 2, 1).astype(np.int8)]
        s2 = dict(s, whose=whose, eye=np.concatenate([s["eye"], back(eye)]), raw=np.concatenate([s["raw"], back(hit)]))
        return mesh_.build(s2, g, r, (back(q), u @ M.R))
    J = job.step("mesh", ["work/final.npz", "work/second.npz"], join)

    def colour(r):
        import cv2
        import exposure
        import texture
        from views import Views
        va, vb = (_laid(Views.load(x.folder / "work"), x.folder) for x in (a, b))
        va.R, va.t = J.poses(va.R @ M.R, va.t - va.R @ (M.R @ M.o))
        Rb = vb.R @ R.T
        vb.R, vb.t = J.poses(Rb @ M.R, vb.t - Rb @ t - Rb @ (M.R @ M.o))
        if args.whole:
            vb.masked = _Covered(vb, J.object_frame((b.mesh.V @ R.T + t) @ M.R + M.o), b.mesh.F, J)
        light = []
        for side, v in ((a, va), (b, vb)):
            f = np.load(side.folder / "work" / "lamp.npz")
            lamps = [(texture.Lamp(p), white) for p, white in zip(np.atleast_2d(f["p"]), np.atleast_2d(f["white"]))]  # a phone's each
            v.exposure = exposure.Exposure.load(side.folder / "work" / "exposure.npz", len(v))
            light += [(lamps[n][0].lit(ms), lamps[n][1]) for n, ms in zip(v.phone, v.exposure.ms)]
        both = Both([va, vb])
        both.exposure = va.exposure + vb.exposure
        k = texture.Baker(J, texture.unwrap(J), 2048, both, light, texture.card())
        texture.align_views(k, r)
        rgb, unseen = texture.bake(k, r)
        np.savez(job.work / "uv.npz", uv=k.uv)
        cv2.imwrite(str(job.out / "colour.png"), rgb[..., ::-1])
        cv2.imwrite(str(job.out / "guessed.png"), unseen)
    job.step("colour", ["colour.png", "guessed.png", "work/uv.npz"], colour)
    from stages import blender
    job.step("blender", ["model.blend", "model.glb"], lambda r: blender(job, r))
    kind, why = passport.write(job, J, Path(args.out).name)
    print("", passport.WORDS[kind], *why, job.out / "passport.html", sep="\n")


class _Covered:
    """The mask of a view of the whole thing, and what of the whole stands before the part: through the car's window the camera
    saw the seats, not the body's far side, and the part's own model knows of no seats."""

    def __init__(self, views, V, F, part):
        self.views, self.masked, self.part, self.kept = views, views.masked, part.scene(), {}
        self.whole = o3d.t.geometry.RaycastingScene()
        self.whole.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))

    def __getitem__(self, k):
        if k not in self.kept:
            v, (w, h) = self.views, self.views.size
            x, y = np.meshgrid(np.arange(w), np.arange(h))
            K = v.K[k]
            d = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(x.shape)], -1) @ v.R[k]
            ray = o3d.core.Tensor(np.concatenate([np.broadcast_to(v.C[k], d.shape), d], -1).astype(np.float32))
            z, own = (s.cast_rays(ray)["t_hit"].numpy() for s in (self.whole, self.part))
            self.kept[k] = binary_dilation(np.isfinite(own) & (z < own - 1.5), iterations=3)
        return np.array(self.masked[k]).astype(bool) | self.kept[k]


def _laid(views, folder):
    """The views as they were laid on their own model at the end."""
    f = np.load(folder / "work" / "laid.npz")
    views.R, views.t = f["R"], f["t"]
    return views


def _paper(folder):
    import board
    poses = board.Poses.load(Path(folder) / "work" / "poses.npz")
    size = json.loads((Path(folder) / "report.json").read_text(encoding="utf-8"))["board_mm"]
    return paper_grid(poses.paper(), size)


if __name__ == "__main__":
    main()
