"""Two scans of one object, lying differently, made into one model: what one could not see (the underside) the other did.

  join.py <folder A> <folder B> --out <folder>     both made by postscan.py at the level model or full
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import cloud
import mesh as mesh_
import passport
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
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    a, b, job = Side(args.a), Side(args.b), Job(args.out, again=True)
    where = {}
    job.step("fit", [], lambda r: where.update(zip("Rt", register(a, b, r))))
    R, t = where["R"], where["t"]
    M, s = a.mesh, a.s

    def join(r):
        g = cloud.Ground(s["mask"], s["origin"], _paper(a.folder))
        back = lambda q: q @ M.R + M.o  # to the board of the first scan
        q, u = b.P @ R.T + t, b.n @ R.T
        eye, hit = (b.mesh.object_frame(b.s[k].astype(float)) @ R.T + t for k in ("eye", "raw"))
        paper_b = np.abs(b.s["raw"][:, 2] - _paper(b.folder)(b.s["raw"][:, :2])) < 2.5
        whose = np.r_[np.zeros(len(s["raw"]), np.int8), np.where(paper_b, 2, 1).astype(np.int8)]
        s2 = dict(s, whose=whose, eye=np.concatenate([s["eye"], back(eye)]), raw=np.concatenate([s["raw"], back(hit)]))
        m = mesh_.build(s2, g, r, (back(q), u @ M.R))
        m.save(job.work / "final.npz")
        return m
    J = job.step("mesh", ["work/final.npz"], join)

    def colour(r):
        import cv2
        import texture
        from views import Views
        va, vb = (_laid(Views.load(x.folder / "work"), x.folder) for x in (a, b))
        va.R, va.t = J.poses(va.R @ M.R, va.t - va.R @ (M.R @ M.o))
        Rb = vb.R @ R.T
        vb.R, vb.t = J.poses(Rb @ M.R, vb.t - Rb @ t - Rb @ (M.R @ M.o))
        light = []
        for side, v in ((a, va), (b, vb)):
            f = np.load(side.folder / "work" / "lamp.npz")
            light += [(texture.Lamp(f["p"]), f["white"])] * len(v)
        k = texture.Baker(J, texture.unwrap(J), 2048, Both([va, vb]), light, texture.card())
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
