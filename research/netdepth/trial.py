"""Gaps made, and what each source makes of them.

    gpy trial.py WORK [scan ...] [--only bands-20-0 ...]

For every layout of hide.py: the surface of the laser's points that are left, and over the gaps
  smooth   postscan's mesh as it is: the smoothest sheet
  whole    the net's pictures, each put right by one size and one shift, averaged
  tied     each picture also tied to the laser that is left, its misses carried from the lines into the gap
  close    the same, tied by the grid of the room's session
the last three for each net; stereo comes in with blend.py. -> WORK/scan/trial/LAYOUT.npz: the truth's points in the gaps, how far each surface is from them, and what
blend.py needs. A layout that is there is not done again."""

import argparse
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import common
import depth
import hide
import mesh
import stages
import stereo

mesh.FINE = 0.6  # mm: enough for what is judged here, and five times as quick
NETS = ("base", "metric")
WAYS = ("whole", "tied", "close")
FAR = 8.0  # mm: a net's surface further off than this is none
IN_GAP = 1.2  # mm from the nearest point of the laser's surface left: the mesh's own measure of what is measured


def scene(V, F):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F).astype(np.uint32)))
    return s


def off(s, P, n):
    """How far the surface is from the points, with the sign of the side it is on: + outside."""
    c = s.compute_closest_points(o3d.core.Tensor(P.astype(np.float32)))["points"].numpy() - P
    return np.linalg.norm(c, axis=1) * np.where((c * n).sum(1) < 0, -1, 1)


class Rest:
    """What is left of a scan, and postscan's mesh of it."""

    def __init__(self, scan, raw, eye):
        self.scan = scan
        self.P, self.n, self.count, self.spread = hide.surface(raw, eye, scan.ground)
        self.s = {"P": self.P, "n": self.n, "raw": raw, "eye": eye}
        self.report = {}
        self.mesh = self.build()
        self.tree = cKDTree(self.P)

    def build(self, extra=None):
        return mesh.build(self.s, self.scan.ground, self.report, extra)

    def board(self, M):
        return M.V @ M.R + M.o


class _Points:
    """Stands in for postscan's Stereo: its points are there already."""

    def __init__(self, a):
        self.a = a

    def points(self):
        return self.a


def stereo_of(rest):
    """postscan's own steps after its stereo: what it is let to add, and whether it is let. -> points, normals, report"""
    z, M, r = np.load(rest.scan.dir / "stereo.npz"), rest.mesh, {}
    a = np.c_[M.object_frame(z["P"]), z["n"] @ M.R.T, z["votes"]]
    real, stereo.Stereo = stereo.Stereo, lambda *_: _Points(a)
    try:
        P, n = stereo.run(None, M, (M.object_frame(rest.P), rest.n @ M.R.T, rest.count), None, r)
    finally:
        stereo.Stereo = real
    P, n = P @ M.R + M.o, n @ M.R
    if len(P):
        ok = (rest.tree.query(P)[0] > 2.5) & (rest.scan.ground.over(P) > 2)
        P, n = P[ok], n[ok]
    if len(P):
        lab, many = stages.islands(P, 1.4)
        ok = many[lab] >= 60
        P, n = P[ok], n[ok]
    return P, n, r


def box(scan, more=0.0):
    M = scan.mesh
    c = np.stack(np.meshgrid(*zip(M.V.min(0) - [more, more, 0], M.V.max(0) + more), indexing="ij"), -1).reshape(-1, 3) @ M.R + M.o
    return c.min(0), c.max(0)


def net_surface(scan, pictures, right, more=0.0):
    """right: per picture (depth, spread or None) or None. -> dict of the averaged surface over the object"""
    V = depth.Volume(*box(scan, more))
    for k, r in enumerate(right):
        if r is not None:
            V.add(pictures, k, *r)
    P, n, w, apart, told, F = V.surface()
    ok = (scan.ground.over(P) > 1.0) & scan.ground.inside(P) & (w > 3)
    lab, many = stages.islands(P[ok], 1.6)
    ok[ok] = many[lab] >= 150
    new = np.cumsum(ok) - 1
    F = new[F[ok[F].all(1)]]
    return {"P": P[ok], "n": n[ok], "w": w[ok], "apart": apart[ok], "told": told[ok], "F": F}


def one(scan, T, layout, pictures, ways):
    f = scan.dir / "trial" / ("-".join(map(str, layout)) + ".npz")
    if f.exists():
        return
    t = time.time()
    h = hide.hidden(T, *layout, scan)
    rest = Rest(scan, T.raw[~h], T.eye[~h])
    far = rest.tree.query(T.P)[0]
    gap = np.where(T.sure & (far > IN_GAP))[0]
    P, n = T.P[gap], T.n[gap]
    out = {"gap": gap, "far": far[gap], "rest_P": rest.P, "rest_n": rest.n, "rest_count": rest.count, "V": rest.board(rest.mesh), "F": rest.mesh.F, "R": rest.mesh.R, "o": rest.mesh.o}
    s = scene(out["V"], out["F"])
    out["smooth"] = off(s, P, n)
    known = scene(out["V"], rest.mesh.F[rest.mesh.guessed[rest.mesh.F].mean(1) < 0.5])
    for net, pic in pictures.items():
        told = depth.Told(rest.P, rest.n, known, pic)
        wh = [depth.whole(pic, told, k) for k in range(len(pic))]
        m = depth.Misses(pic, told, wh)
        make = {"whole": lambda k, w: (w[0], None), "tied": lambda k, w: depth.tied(pic, told, k, w, m), "close": lambda k, w: (depth.close(pic, told, k, w), None)}
        out[f"misses_{net}"] = np.array([np.median(np.abs(np.concatenate([w[1] for w in wh if w]))), m.all**0.5, m.reach, m.size**0.5, m.own**0.5])
        for how in ways:
            q = net_surface(scan, pic, [w and make[how](k, w) for k, w in enumerate(wh)])
            e = off(scene(q["P"], q["F"]), P, n)
            out[f"{how}_{net}_none"] = np.abs(e) > FAR
            out[f"{how}_{net}"] = np.where(np.abs(e) > FAR, out["smooth"], e)
            if how == "tied":
                out |= {f"net_{net}_{k}": v for k, v in q.items()}
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f.with_suffix(".tmp.npz"), **{k: v.astype(np.float32) if getattr(v, "dtype", None) == np.float64 else v for k, v in out.items()})
    f.with_suffix(".tmp.npz").replace(f)
    tell = lambda v: f"{np.median(np.abs(v)):.2f}/{np.percentile(np.abs(v), 90):.2f}"  # noqa: E731
    print(f"{scan.name} {'-'.join(map(str, layout))}: {len(gap)} points, " + ", ".join(f"{k} {tell(out[k])}" for k in out if k == "smooth" or k.split("_")[0] in ("whole", "tied", "close") and not k.endswith("none"))
        + f"; {time.time() - t:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("scan", nargs="*")
    p.add_argument("--only", nargs="+")
    p.add_argument("--nets", nargs="+", default=NETS)
    p.add_argument("--ways", nargs="+", default=WAYS, help="`tied` is what blend.py needs")
    p.add_argument("--minutes", type=float, help="begin no layout that would not be done by then; started again it goes on")
    a = p.parse_args()
    turn = common.Turn(a.minutes)
    for name in a.scan or common.scans(a.work):
        scan = common.Scan(a.work, name)
        T, pictures = hide.Truth(scan), {net: depth.Pictures(scan, net) for net in a.nets}
        for layout in hide.LAYOUTS:
            if not a.only or "-".join(map(str, layout)) in a.only:
                if turn.over():
                    return
                one(scan, T, layout, pictures, a.ways)


if __name__ == "__main__":
    main()
