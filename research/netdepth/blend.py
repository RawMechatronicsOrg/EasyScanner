"""One surface of all sources, each trusted by what it is expected to be off by.

    gpy blend.py WORK [scan ...] [--net base]

How far each source is off, by what is known without the truth (how far the nearest line is, how much the laser's surface turns about the
gap, how much the pictures differ, what the kriging expects), is learnt from the gaps of OTHER scans, never of the one it is used on. Each
place of the net's surface is then moved to the mean of net, smooth sheet and stereo, weighed by those errors, and goes into postscan's mesh.
-> WORK/scan/trial/LAYOUT.NET.blend.npz"""

import argparse
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import common
import hide
import mesh
import trial
from cloud import voxel_mean

EACH = 1500  # points of a layout the errors are learnt from
SOURCES = ("smooth", "stereo", "net")


class Around:
    """What is known at a place without the truth."""

    def __init__(self, z, net):
        self.rest = cKDTree(z["rest_P"])
        p, n, _ = voxel_mean(z["rest_P"].astype(float), 3.0, z["rest_n"].astype(float))
        self.few, self.fn = cKDTree(p), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        self.net, self.apart, self.told = cKDTree(z[f"net_{net}_P"]), z[f"net_{net}_apart"], z[f"net_{net}_told"]
        self.stereo = cKDTree(z["stereo_P"]) if len(z["stereo_P"]) else None

    def __call__(self, X):
        far = np.log(self.rest.query(X)[0] + 1)
        turn = np.log(1.03 - np.linalg.norm(self.fn[self.few.query(X, 10)[1]].mean(1), axis=1))
        d, j = self.net.query(X)
        one = np.ones(len(X))
        return {"smooth": np.stack([one, far, turn], 1), "net": np.stack([one, far, turn, np.log(self.apart[j] + 0.1), np.log(self.told[j] + 0.1)], 1),
                "stereo": np.stack([one, far], 1), "net_there": d < trial.FAR,
                "stereo_there": self.stereo.query(X)[0] < 1.5 if self.stereo else np.zeros(len(X), bool)}


def learn(x, e):
    """log of the error as a line in what is known; the size so that half of the errors are within 0.67 of it.
    A source there is nothing to learn of is not trusted."""
    if len(e) < 200:
        return np.r_[np.log(20), np.zeros(x.shape[1] - 1)]
    y = np.log(np.abs(e) + 0.03)
    k = np.linalg.lstsq(np.concatenate([x, 0.05 * len(x) ** 0.5 * np.eye(x.shape[1])[1:]]), np.r_[y, np.zeros(x.shape[1] - 1)], rcond=None)[0]
    k[0] += np.log(np.median(np.abs(e) / np.exp(x @ k)) / 0.6745)
    return k


def lessons(work, name, net):
    """What one scan's gaps teach: (what is known, error) of each source."""
    scan = common.Scan(work, name)
    T, got = hide.Truth(scan), {s: ([], []) for s in SOURCES}
    for f in files(scan):
        z = np.load(f)
        if "stereo" not in z.files:
            continue
        i = np.random.default_rng(0).permutation(len(z["gap"]))[:EACH]
        A = Around(z, net)(T.P[z["gap"][i]])
        for s, e, there in (("smooth", z["smooth"], None), ("net", z[f"tied_{net}"], ~z[f"tied_{net}_none"][i]), ("stereo", z["stereo"], A["stereo_there"])):
            k = np.ones(len(i), bool) if there is None else there
            got[s][0].append(A[s][k])
            got[s][1].append(e[i][k])
    return {s: (np.concatenate(a), np.concatenate(b)) for s, (a, b) in got.items()}


def files(scan):
    return sorted(f for f in (scan.dir / "trial").glob("*.npz") if f.name.count(".") == 1)


def along(s, X, n, most=trial.FAR):
    """How far along the normal the surface lies from each place, nan where it does not within `most`."""
    out = np.full(len(X), np.nan)
    for way in (1, -1):
        r = s.cast_rays(o3d.core.Tensor(np.c_[X, way * n].astype(np.float32)))
        t, m = r["t_hit"].numpy(), r["primitive_normals"].numpy()
        ok = (t < most) & ((m * n).sum(1) > 0.2) & ~(np.abs(out) <= t)
        out[ok] = way * t[ok]
    return out


def mix(z, net, know):
    """The net's surface moved to the weighed mean of all, stereo where only it is. -> points, normals, expected error, the sources' shares"""
    X, n = z[f"net_{net}_P"].astype(float), z[f"net_{net}_n"].astype(float)
    A = Around(z, net)
    a = A(X)
    size = {s: np.exp(a[s] @ know[s]) for s in SOURCES}
    move = {"net": np.zeros(len(X)), "smooth": along(trial.scene(z["V"], z["F"]), X, n), "stereo": np.full(len(X), np.nan)}
    if A.stereo:
        P, m = z["stereo_P"].astype(float), z["stereo_n"].astype(float)
        d, i = A.stereo.query(X, 12, distance_upper_bound=4.0)
        i = np.minimum(i, len(P) - 1)
        q = P[i] - X[:, None]
        t = np.einsum("nki,ni->nk", q, n)
        w = (np.isfinite(d) & (np.sqrt(np.maximum((q**2).sum(2) - t**2, 0)) < 1.0) & (np.einsum("nki,ni->nk", m[i], n) > 0.5)).astype(float)
        move["stereo"] = np.where(w.sum(1) > 1, (w * t).sum(1) / np.maximum(w.sum(1), 1), np.nan)
    w = np.stack([np.where(np.isfinite(move[s]), 1 / size[s] ** 2, 0) for s in SOURCES])
    t = (w * np.stack([np.nan_to_num(move[s]) for s in SOURCES])).sum(0) / w.sum(0)
    P, sure, share = X + t[:, None] * n, 1 / np.sqrt(w.sum(0)), w / w.sum(0)
    if A.stereo:  # where the net has nothing
        alone = cKDTree(X).query(z["stereo_P"])[0] > 1.5
        P, n = np.r_[P, z["stereo_P"][alone]], np.r_[n, z["stereo_n"][alone]]
        sure = np.r_[sure, np.exp(A(z["stereo_P"][alone].astype(float))["stereo"] @ know["stereo"])] if alone.any() else sure
    return P, n, sure, share


def rest_of(scan, T, f, z):
    """trial.Rest of a layout again, from what it left."""
    kind, width, seed = f.stem.split("-")
    h = hide.hidden(T, kind, int(width), int(seed), scan)
    r = trial.Rest.__new__(trial.Rest)
    r.scan, r.report, r.P, r.n, r.count = scan, {}, z["rest_P"].astype(float), z["rest_n"].astype(float), z["rest_count"]
    r.mesh = mesh.Mesh((z["V"].astype(float) - z["o"]) @ z["R"].T, z["F"], np.zeros(len(z["V"])), z["R"].astype(float), z["o"].astype(float))
    r.tree = cKDTree(r.P)
    r.s = {"P": r.P, "n": r.n, "raw": T.raw[~h], "eye": T.eye[~h]}
    return r


def with_stereo(scan, T, f):
    """The same gaps by postscan's stereo, as it comes into its mesh, added to a layout's file."""
    z = dict(np.load(f))
    rest, P, n = rest_of(scan, T, f, z), T.P[z["gap"]], T.n[z["gap"]]
    Q, m, r = trial.stereo_of(rest)
    B = rest.build((Q, m)) if len(Q) else None
    z |= {"stereo_P": Q.astype(np.float32), "stereo_n": m.astype(np.float32), "stereo_used": bool(r.get("stereo_used")),
          "stereo": trial.off(trial.scene(rest.board(B), B.F), P, n).astype(np.float32) if B else z["smooth"]}
    np.savez_compressed(f.with_suffix(".tmp.npz"), **z)
    f.with_suffix(".tmp.npz").replace(f)
    print(f"{scan.name} {f.stem}: stereo {'let in' if z['stereo_used'] else 'kept out by its own check'}, {len(Q)} points of it in the gaps, agrees {r.get('stereo_agrees', 0):.0%}, "
          f"bias {r.get('stereo_minus_laser_mm', np.nan):+.2f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("scan", nargs="*")
    p.add_argument("--net", default="base")
    p.add_argument("--only", nargs="+", help="layouts")
    p.add_argument("--teach", nargs="+", help="the scans to learn from, each time without the one it is used on (default: all)")
    p.add_argument("--minutes", type=float, help="as in trial.py")
    a = p.parse_args()
    turn = common.Turn(a.minutes)
    every = [n for n in common.scans(a.work) if files(common.Scan(a.work, n))]
    for name in every:
        scan = common.Scan(a.work, name)
        T = hide.Truth(scan)
        for f in files(scan):
            if a.only and f.stem not in a.only:
                continue
            if "stereo" not in np.load(f).files:
                if turn.over():
                    return
                with_stereo(scan, T, f)
    taught = {name: lessons(a.work, name, a.net) for name in a.teach or every}
    for name in a.scan or every:
        know = {s: learn(*(np.concatenate([taught[o][s][i] for o in taught if o != name]) for i in (0, 1))) for s in SOURCES}
        print(name, "learnt from the others:", {s: np.round(k, 2).tolist() for s, k in know.items()}, flush=True)
        scan = common.Scan(a.work, name)
        T = hide.Truth(scan)
        for f in files(scan):
            if a.only and f.stem not in a.only:
                continue
            to = f.with_name(f"{f.stem}.{a.net}.blend.npz")
            if to.exists():
                continue
            if turn.over():
                return
            t, z = time.time(), dict(np.load(f))
            rest, P, n = rest_of(scan, T, f, z), T.P[z["gap"]], T.n[z["gap"]]
            X, m, sure, share = mix(z, a.net, know)
            D = rest.build((z[f"net_{a.net}_P"].astype(float), z[f"net_{a.net}_n"].astype(float)))
            E = rest.build((X, m))
            at = Around(z, a.net)(P)
            size = {f"size_{s}": np.exp(at[s] @ know[s]) for s in SOURCES}
            d, j = cKDTree(X).query(P)
            out = {"net": trial.off(trial.scene(rest.board(D), D.F), P, n), "blend": trial.off(trial.scene(rest.board(E), E.F), P, n), **size,
                   "size_blend": np.where(d < 2, sure[j], size["size_smooth"]), "stereo_there": at["stereo_there"], "share": share.mean(1),
                   "V_net": rest.board(D), "F_net": D.F, "V_blend": rest.board(E), "F_blend": E.F}
            np.savez_compressed(to, **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in out.items()})
            tell = lambda v: f"{np.median(np.abs(v)):.2f}/{np.percentile(np.abs(v), 90):.2f}"  # noqa: E731
            print(f"{name} {f.stem}: smooth {tell(z['smooth'])}, stereo {tell(z['stereo'])}, net {tell(out['net'])}, blend {tell(out['blend'])}, shares {share.mean(1).round(2)}; {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
