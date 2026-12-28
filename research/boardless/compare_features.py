"""Which features link a new picture to one kept from another side, on a strobed film with the print hidden.

  python compare_features.py CACHE REFERENCE.npz METHOD [METHOD ...] [--pictures 200] [--out DIR]

Pairs of a new picture and a kept one, by how far apart they look at the scene from. The reference poses tell
the right matches (within 2 px of the line they must be on, in front of both). The pose is found from matches to
places computed from the kept picture and its neighbours, with the gyroscope's turn (made 1 degree wrong) and
without. Methods: orb akaze sift corners (corners,straight=0: not straightened), and with ONNX Runtime and the models' files
aliked aliked+glue aliked32+glue (learned.py).
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import relocate
from cache import open_cache
from geom import exp, log, volume_error
from judge import HEIGHT, Hider
from reference import camera
from tracker import RIM, STRIPE_RIM, Tracker

BINS = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60)]
MID = np.array([180.0, 225.0, -20.0])


class Film:
    """The film's pictures one by one, the print hidden as the judge hides it."""

    def __init__(self, cache, reference, how="print"):
        self.seq, self.ref = open_cache(cache), dict(np.load(reference))
        self.cam = camera(self.ref, self.seq.cam.w, self.seq.cam.h)
        self.valid = Tracker(self.cam, None).valid
        rows = np.load(Path(cache) / "frames.npy")
        self.grey, self.stripe, self.thing = (np.load(Path(cache) / f, mmap_mode="r") for f in ("grey.npy", "stripe.npy", "object.npy"))
        at = {int(ts): k for k, ts in enumerate(self.ref["ts"])}
        self.rows = [(int(r["i"]), float(r["t"]), at[int(r["ts"])]) for r in rows if r["lit"] and int(r["ts"]) in at]
        self.hide = None if how == "none" else Hider(self.cam, self.seq.board, how)

    def pose(self, j):
        k = self.rows[j][2]
        return self.ref["R"][k], self.ref["T"][k]

    def picture(self, j):
        i = self.rows[j][0]
        g = np.array(self.grey[i])
        clear = cv2.bitwise_and(self.valid, cv2.bitwise_not(cv2.dilate(np.unpackbits(self.stripe[i], axis=1), np.ones((2 * STRIPE_RIM + 1,) * 2, np.uint8)) * np.uint8(255)))
        if self.hide:
            m = self.hide(self.pose(j), np.unpackbits(self.thing[i], axis=1))
            rng = np.random.default_rng(i)
            noise = 110 + 55 * cv2.resize(rng.standard_normal((g.shape[0] // 3, g.shape[1] // 3)), g.shape[::-1]) + 25 * rng.standard_normal(g.shape)
            g = np.where(m > 0, np.clip(noise, 0, 255).astype(np.uint8), g)
            clear = cv2.bitwise_and(clear, cv2.bitwise_not(cv2.dilate(m, np.ones((2 * RIM + 1,) * 2, np.uint8))))
        return g, clear


def side(t, moved):
    """Which of the film's two scenes: 0 before the board was `moved` (from, to: s), 2 after, 1 while."""
    return (np.asarray(t) > moved[0]).astype(int) + (np.asarray(t) >= moved[1])


def views(film):
    R, T = film.ref["R"], film.ref["T"]
    k = np.array([r[2] for r in film.rows])
    v = MID + np.einsum("nji,nj->ni", R[k], T[k])
    d = np.linalg.norm(v, axis=1)
    return v / d[:, None], d


def plan(film, pictures, moved, seed=0):
    """(kept pictures, new pictures, [(new, kept, angle, times as far)], neighbours of each kept one)."""
    v, d = views(film)
    t = np.array([r[1] for r in film.rows])
    kept = [0]
    for j in range(1, len(t)):
        a, b = film.pose(kept[-1]), film.pose(j)
        if np.degrees(np.linalg.norm(log(b[0] @ a[0].T))) > 7 or np.linalg.norm(a[0].T @ a[1] - b[0].T @ b[1]) > 35:
            kept.append(j)
    on = side(t, moved)
    kept = np.array([j for j in kept if on[j] != 1])
    rng = np.random.default_rng(seed)
    pairs = []
    new = np.linspace(20, len(t) - 20, pictures).astype(int)
    for q in new:
        a = np.degrees(np.arccos(np.clip(v[kept] @ v[q], -1, 1)))
        for lo, hi in BINS:
            c = kept[(a >= lo) & (a < hi) & (np.abs(t[kept] - t[q]) > 3) & (on[kept] == on[q])]
            if len(c):
                k = int(rng.choice(c))
                pairs.append((int(q), k, float(np.degrees(np.arccos(np.clip(v[k] @ v[q], -1, 1)))), float(d[q] / d[k])))
    beside = {}
    for k in {p[1] for p in pairs}:
        a = np.degrees(np.arccos(np.clip(v[kept] @ v[k], -1, 1)))
        c = kept[(a > 3) & (a < 20) & (np.abs(t[kept] - t[k]) < 12) & (on[kept] == on[k])]
        beside[k] = [int(x) for x in c[np.argsort(np.abs(np.degrees(np.arccos(np.clip(v[c] @ v[k], -1, 1))) - 8))[:4]]]
    return new, pairs, beside


# ── methods: features(grey, clear, R) -> (px, descriptors), match(a, b, sizes) -> pairs ──


class Binary:
    def __init__(self, cam, name):
        self.d = cv2.ORB_create(6000, fastThreshold=7) if name == "orb" else cv2.AKAZE_create(threshold=0.0004)

    def features(self, grey, clear, R):
        k = sorted(self.d.detect(relocate.blank(grey, clear), clear), key=lambda q: -q.response)[:1500]
        k, d = self.d.compute(grey, k)
        return (np.array([q.pt for q in k]).reshape(-1, 2), d) if d is not None else (np.zeros((0, 2)), np.zeros((0, 61), np.uint8))

    def match(self, a, b):
        if len(a[0]) < 2 or len(b[0]) < 2:
            return np.zeros((0, 2), int)
        m = cv2.BFMatcher(cv2.NORM_HAMMING)
        ab, ba = m.knnMatch(a[1], b[1], 2), m.match(b[1], a[1])
        back = {x.queryIdx: x.trainIdx for x in ba}
        return np.array([(x.queryIdx, x.trainIdx) for x, y in ab if x.distance < 0.85 * y.distance and back.get(x.trainIdx) == x.queryIdx], int).reshape(-1, 2)


class Sift:
    """OpenCV's SIFT on the picture at `scale`, its brightness evened."""

    def __init__(self, cam, scale=1.0):
        self.scale, self.sift = scale, cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=12)

    def features(self, grey, clear, R):
        im = relocate.even(cv2.resize(relocate.blank(grey, clear), None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA))
        k = sorted(self.sift.detect(im, cv2.resize(clear, im.shape[::-1], interpolation=cv2.INTER_NEAREST)), key=lambda q: -q.response)[:1500]
        if not k:
            return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
        k, d = self.sift.compute(im, k)
        d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6))
        return (np.array([q.pt for q in k]) + 0.5) / self.scale - 0.5, d.astype(np.float32)

    def match(self, a, b):
        return relocate.nearest(a[1], b[1])


class Corners(Sift):
    def __init__(self, cam, straight=1, **o):
        self.f, self.straight = relocate.Corners(cam, **o), straight

    def features(self, grey, clear, R):
        return self.f(grey, clear, R if self.straight else None)


def method(cam, name):
    name, *o = name.split(",")
    o = {k: float(v) if "." in v or "e" in v else int(v) for k, v in (x.split("=") for x in o)}
    if name in ("orb", "akaze"):
        return Binary(cam, name)
    if name in ("sift", "corners"):
        return {"sift": Sift, "corners": Corners}[name](cam, **o)
    import learned

    return learned.Method(cam, name)


_film = _method = None


def _open(cache, reference, how, name):
    global _film, _method
    cv2.setNumThreads(1)
    _film = Film(cache, reference, how)
    _method = method(_film.cam, name)


def _features(a):
    j, R = a
    g, clear = _film.picture(j)
    t0 = time.perf_counter()
    f = _method.features(g, clear, R)
    return j, f, 1000 * (time.perf_counter() - t0)


def _places(k, beside, F):
    """The kept picture's features with a place in the map: (which, X)."""
    pose, n = _film.pose(k), len(F[k][0])
    H, b, seen = np.zeros((n, 3, 3)), np.zeros((n, 3)), np.zeros(n, int)

    def add(i, px, p):
        d = np.c_[_film.cam.rays(px), np.ones(len(px))] @ p[0]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        P = np.eye(3) - d[:, :, None] * d[:, None, :]
        H[i] += P
        b[i] += P @ (-p[0].T @ p[1])

    for o in beside:
        m = _method.match(F[k], F[o])
        if len(m):
            p = _film.pose(o)
            e, s = relocate.off_line(_film.cam, pose, p, F[k][0][m[:, 0]], F[o][0][m[:, 1]])
            m = m[(e < 2) & (s > 100).all(1) & (s < 1500).all(1)]
            add(m[:, 0], F[o][0][m[:, 1]], p)
            seen[m[:, 0]] += 1
    i = np.nonzero(seen)[0]
    if not len(i):
        return i, np.zeros((0, 3))
    add(i, F[k][0][i], pose)
    X = np.linalg.solve(H[i] + 1e-9 * np.eye(3), b[i][..., None])[..., 0]
    e = np.linalg.norm(relocate.project(_film.cam, pose, X) - F[k][0][i], axis=1)
    return i[e < 2], X[e < 2]


def _pair(a):
    (q, k, angle, far), beside, F, R = a
    cam, probes = _film.cam, _film.seq.board.probes(HEIGHT)
    t0 = time.perf_counter()
    m = _method.match(F[q], F[k])
    ms = 1000 * (time.perf_counter() - t0)
    a, b = F[q][0][m[:, 0]], F[k][0][m[:, 1]]
    e, s = relocate.off_line(cam, _film.pose(q), _film.pose(k), a, b) if len(m) else (np.zeros(0), np.zeros((0, 2)))
    right = (e < 2) & (s > 100).all(1) & (s < 1500).all(1)
    i, X = _places(k, beside, F)
    at = np.full(len(F[k][0]), -1)
    at[i] = np.arange(len(i))
    j = at[m[:, 1]] >= 0
    out = dict(q=q, k=k, angle=angle, far=far, matches=len(m), right=int(right.sum()), placed=int(j.sum()), ms=ms)
    for name, turn in (("turn", R), ("free", None)):
        got = relocate.by_matches(cam, X[at[m[j, 1]]], a[j], turn)
        out[name] = float(volume_error(got[0], _film.pose(q), probes).max()) if got else None
        out[name + "_n"] = int(got[1].sum()) if got else 0
    return out


def table(rows, ms):
    print("view apart  pairs  matches  right  share right %   with the gyroscope's turn        without it")
    print("                    (median)                      found % <5mm % <20mm % wrong %   found % <5mm % <20mm % wrong %")
    for lo, hi in [*BINS, (0, 60)]:
        r = [x for x in rows if lo <= x["angle"] < hi]
        line = f"{lo:3d}-{hi:<3d}deg {len(r):6d} {np.median([x['matches'] for x in r]):8.0f} {np.median([x['right'] for x in r]):6.0f} {100 * sum(x['right'] for x in r) / max(1, sum(x['matches'] for x in r)):10.0f}     "
        for n in ("turn", "free"):
            e = np.array([np.inf if x[n] is None else x[n] for x in r])
            f = np.isfinite(e)
            line += f"  {100 * f.mean():8.0f} {100 * (e < 5).mean():6.0f} {100 * (e < 20).mean():6.0f} {100 * (f & (e >= 20)).mean():7.0f} "
        print(line)
    print(f"{ms:.0f} ms a picture, {np.median([x['ms'] for x in rows]):.1f} ms a match with one kept picture", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache")
    p.add_argument("reference")
    p.add_argument("methods", nargs="+")
    p.add_argument("--pictures", type=int, default=200)
    p.add_argument("--hide", default="print")
    p.add_argument("--moved", type=float, nargs=2, default=(1e9, 1e9), help="from when to when the board was turned by hand, s: 129.4 134 in run4")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    film = Film(a.cache, a.reference, a.hide)
    new, pairs, beside = plan(film, a.pictures, a.moved)
    rng = np.random.default_rng(2)
    off = {}
    for q in new:
        w = rng.standard_normal(3)
        off[int(q)] = exp(np.radians(1.0) * w / np.linalg.norm(w)) @ film.pose(q)[0]
    need = sorted({q for q, *_ in pairs} | set(beside) | {x for b in beside.values() for x in b})
    print(f"{len(pairs)} pairs, {len(need)} pictures; hidden: {a.hide}")
    for name in a.methods:
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_open, initargs=(a.cache, a.reference, a.hide, name)) as ex:
            got = list(ex.map(_features, [(j, off.get(j, film.pose(j)[0])) for j in need], chunksize=8))
            F, ms = {j: f for j, f, _ in got}, float(np.median([m for *_, m in got]))
            jobs = [(p, beside[p[1]], {j: F[j] for j in (p[0], p[1], *beside[p[1]])}, off[p[0]]) for p in pairs]
            rows = list(ex.map(_pair, jobs, chunksize=4))
        print(f"\n{name}: {np.median([len(f[0]) for f in F.values()]):.0f} features a picture; {time.time() - t0:.0f} s")
        table(rows, ms)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / f"features-{a.hide.replace('=', '')}-{name.replace('+', '-')}.json").write_text(json.dumps(dict(ms=ms, rows=rows)))


if __name__ == "__main__":
    main()
