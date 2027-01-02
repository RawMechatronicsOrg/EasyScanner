"""The tables: how far each source is from the hidden points, mm.

    gpy judge.py WORK [--net base] [--car shell chassis inside]

By width of the gap, by the distance to the nearest line left, by the kind of place, and how well each knows its own error."""

import argparse

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import blend
import common
import depth
import hide
from trial import scene

STEPS = (1.2, 2.5, 5, 10, 20, 60)
KINDS = ("flat", "edge", "hollow", "dark", "glossy")
ERRORS = ("smooth", "stereo", "whole_base", "whole_metric", "tied_base", "tied_metric", "close_base", "close_metric", "net", "blend")


def kinds(scan, T):
    """flat, edge, hollow, dark, glossy: one flag each for every point of the truth."""
    f = scan.dir / "kinds.npz"
    if f.exists():
        return dict(np.load(f))
    d, i = cKDTree(T.P).query(T.P, 40)
    near = (d < 3.0) & (d > 0)
    turn = np.degrees(np.arccos(np.clip(np.einsum("nki,ni->nk", T.n[i], T.n), -1, 1)))
    ours = near & (turn < 120)  # not the other side of a wall
    turn = np.nan_to_num(np.nanpercentile(np.where(ours, turn, np.nan), 85, axis=1))
    up = np.nan_to_num(np.nanmean(np.where(ours, np.einsum("nki,ni->nk", T.P[i] - T.P[:, None], T.n), np.nan), 1))
    # how much of what is over the place is open: rays to all sides of its own half, 60 mm far
    M = scan.mesh
    s = scene(M.V @ M.R + M.o, M.F)
    v = np.random.default_rng(0).normal(size=(64, 3))
    free, every = np.zeros(len(T.P)), np.zeros(len(T.P))
    for q in v / np.linalg.norm(v, axis=1, keepdims=True):
        q = np.where((T.n @ q < 0)[:, None], -q, q)
        c = (q * T.n).sum(1)
        t = s.cast_rays(o3d.core.Tensor(np.c_[T.P + 0.8 * T.n, q].astype(np.float32)))["t_hit"].numpy()
        free, every = free + c * (t > 60), every + c
    free /= every
    # how light it is in the pictures that see it, and how much lighter in the lightest of them
    rgb, pic, light = np.load(scan.dir / "cut-504.npz")["rgb"], depth.Pictures(scan, "metric"), []
    for k in range(0, len(pic), 3):
        g = rgb[k][::2, ::2].mean(2)
        Y = T.P @ pic.R[k].T + pic.t[k]
        uv = np.round(Y[:, :2] / Y[:, 2:] * pic.K[k][[0, 1], [0, 1]] + pic.K[k][:2, 2]).astype(int)
        w = pic.C[k] - T.P
        r = np.linalg.norm(w, axis=1)
        ok = ((w * T.n).sum(1) / r > 0.4) & (uv > 1).all(1) & (uv < g.shape[0] - 2).all(1)
        ok &= s.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(pic.C[k], w.shape), -w / r[:, None]].astype(np.float32)))["t_hit"].numpy() > r - 1.5
        u, v_ = uv.clip(0, g.shape[0] - 1).T
        light.append(np.where(ok, g[v_, u], np.nan))
    seen = np.isfinite(light).any(0)
    light = np.where(seen, light, 0)
    half, bright = np.nanmedian(light, 0), np.nanpercentile(light, 95, axis=0)
    out = {"flat": (turn < 12) & (free > 0.6), "edge": (turn > 35) & (up < 0), "hollow": free < 0.45, "dark": seen & (half < 45),
           "glossy": seen & (bright > 2.2 * np.maximum(half, 12)), "turn": turn, "free": free, "light": half}
    np.savez(f, **out)
    return out


def tell(e):
    e = np.abs(e)
    return f"{np.median(e):.2f} {np.percentile(e, 90):6.2f}" if len(e) > 30 else "-      -"


def table(word, rows, groups):
    """rows: [(name, errors)], groups: [(name, mask)]; median and 90 %, mm"""
    print(f"\n{word}\n{'':14}" + "".join(f"{g:>15}" for g, _ in groups))
    print(f"{'points':14}" + "".join(f"{m.sum():15d}" for _, m in groups))
    for name, e in rows:
        print(f"{name:14}" + "".join(f"{tell(e[m]):>15}" for _, m in groups))


def load(work, net, only=None):
    """{(scan, layout): arrays over its hidden points}"""
    got = {}
    for name in common.scans(work):
        scan = common.Scan(work, name)
        if not blend.files(scan):
            continue
        T = hide.Truth(scan)
        kind = kinds(scan, T)
        print(name, {k: f"{kind[k][T.sure].mean():.0%}" for k in KINDS}, f"two halves of the passes apart: {tell(T.apart[T.sure])} mm; left out as unsure {1 - T.sure.mean():.0%}")
        for f in blend.files(scan):
            if only and f.stem not in only:
                continue
            z, b = np.load(f), f.with_name(f"{f.stem}.{net}.blend.npz")
            d = {k: z[k] for k in ERRORS if k in z.files} | {k: kind[k][z["gap"]] for k in KINDS} | {"far": z["far"]}
            if b.exists():
                b = np.load(b)
                d |= {k: b[k] for k in ("net", "blend", "size_smooth", "size_net", "size_stereo", "size_blend", "stereo_there")}
            got[name, f.stem] = d
    return got


def say(word, got):
    lay = list(got)
    z = {k: np.concatenate([got[q][k] for q in lay]) for k in got[lay[0]] if all(k in got[q] for q in lay)}
    width = np.concatenate([np.full(len(got[q]["far"]), int(q[1].split("-")[1])) for q in lay])
    rows = [(k, z[k]) for k in ERRORS if k in z]
    table(f"{word}, by the gap's width, mm", rows, [(str(w) if w else "passes", width == w) for w in (5, 10, 20, 40, 0)])
    table(f"{word}, by the distance to the nearest line left, mm", rows, [(f"{a:g}-{b:g}", (z["far"] >= a) & (z["far"] < b)) for a, b in zip(STEPS[:-1], STEPS[1:])])
    mid = (z["far"] > 2.5) & (z["far"] < 10)
    table(f"{word}, by the kind of place, 2.5 to 10 mm from a line", rows, [(k, z[k] & mid) for k in KINDS])
    print("bias there, + outwards:", ", ".join(f"{k} {np.median(e[mid]):+.2f}" for k, e in rows))
    base = np.array([np.median(np.abs(got[q]["smooth"])) for q in lay])
    for k, _ in rows[1:]:
        v = np.array([np.median(np.abs(got[q][k])) for q in lay])
        print(f"{k}: nearer than the smooth sheet in {(v < base).sum()} of {len(lay)} layouts, its median {np.median(v / base):.2f} of the smooth one's ({np.percentile(v / base, 10):.2f} to {np.percentile(v / base, 90):.2f})")
    if "blend" not in z:
        return
    print("what each expects of itself: rank correlation with what is found; |error| / expected (0.67 is right) and |error| in the surest and the least sure third; share within 1 and 2 of the expected (68 %, 95 %)")
    for k in ("smooth", "stereo", "net", "blend"):
        ok = z["stereo_there"] if k == "stereo" else np.ones(len(z[k]), bool)
        e, s = np.abs(z[k])[ok], z[f"size_{k}"][ok]
        if len(e) < 100:
            continue
        low, high = np.percentile(s, [33, 67])
        a, b = s < low, s > high
        print(f"  {k:8} {spearmanr(e, s)[0]:.2f}; {np.median((e / s)[a]):.2f} and {np.median((e / s)[b]):.2f}; {np.median(e[a]):.2f} and {np.median(e[b]):.2f} mm; {(e < s).mean():.0%} {(e < 2 * s).mean():.0%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("--net", default="base")
    p.add_argument("--car", nargs="+", default=["shell", "chassis", "inside"])
    p.add_argument("--only", nargs="+", help="layouts; a source that not all of them have is left out of the tables")
    a = p.parse_args()
    got = load(a.work, a.net, a.only)
    for word, names in (("THE CAR", a.car), *((n, [n]) for n in common.scans(a.work))):
        part = {k: v for k, v in got.items() if k[0] in names}
        if part:
            say(word, part)


if __name__ == "__main__":
    main()
