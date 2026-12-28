"""The way back once lost, on a strobed film: pictures kept until a moment, the pose asked for some seconds later.

  python test_relocate.py CACHE REFERENCE.npz [--hide print] [--lost 0.5,1,2,4,8] [--learned] [--workers 4]

At each of many moments the pictures of the `--kept` seconds before are given with the reference's poses, as a
tracker keeps them, and then pictures `--lost` seconds later are asked for, the turn told `--off` degrees wrong.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import relocate
from compare_features import Film, side
from geom import exp, log, volume_error
from judge import HEIGHT


def run(a):
    cache, reference, hide, learned, start, kept_s, lost, off_deg = a
    cv2.setNumThreads(1)
    f = Film(cache, reference, hide)
    if learned:
        import learned as L

        r = L.relocator(f.cam)
    else:
        r = relocate.Relocator(f.cam)
    t = np.array([x[1] for x in f.rows])
    last, add_ms, out = None, [], []
    for j in np.nonzero((t >= start - kept_s) & (t < start))[0]:
        p = f.pose(j)
        if last is None or np.degrees(np.linalg.norm(log(p[0] @ last[0].T))) > 7 or np.linalg.norm(p[0].T @ p[1] - last[0].T @ last[1]) > 35:
            g, clear = f.picture(j)
            t0 = time.perf_counter()
            r.add(g, clear, p)
            add_ms.append(1000 * (time.perf_counter() - t0))
            last = p
    probes, rng = f.seq.board.probes(HEIGHT), np.random.default_rng(int(start * 10))
    for s in lost:
        j = int(np.searchsorted(t, start + s))
        if j >= len(t) or t[j] > start + s + 0.2:
            continue
        true = f.pose(j)
        w = rng.standard_normal(3)
        w *= np.radians(off_deg) / np.linalg.norm(w)
        for name, turn in (("turn", exp(w) @ true[0]), ("free", None)):
            g, clear = f.picture(j)
            t0 = time.perf_counter()
            pose = r.find(g, clear, turn, off_deg)
            ms = 1000 * (time.perf_counter() - t0)
            e = float(volume_error(pose, true, probes).max()) if pose else np.nan
            out.append((start, s, name, e, r.said["matches"], r.said["first"], r.said["fit"], ms, len(r.kept), r.said["share"], r.said["rms"], r.said["mm"]))
    return add_ms, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache")
    p.add_argument("reference")
    p.add_argument("--hide", default="print")
    p.add_argument("--moved", type=float, nargs=2, default=(1e9, 1e9), help="from when to when the board was turned by hand, s: 129.4 134 in run4")
    p.add_argument("--kept", type=float, default=20)
    p.add_argument("--lost", default="0.5,1,2,4,8")
    p.add_argument("--off", type=float, default=0.3)
    p.add_argument("--every", type=float, default=6)
    p.add_argument("--learned", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    lost = [float(x) for x in a.lost.split(",")]
    jobs = [(a.cache, a.reference, a.hide, a.learned, float(s), a.kept, lost, a.off) for s in np.arange(16, 245, a.every) if len({*side([s - a.kept, s + max(lost)], a.moved), 1}) == 2]
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(run, jobs))
    rows = [r for g in got for r in g[1]]
    if a.out:
        np.save(a.out, np.array([(r[0], r[1], r[2] == "turn", *r[3:]) for r in rows], float))
    print(f"hidden: {a.hide}; {a.kept:g} s of pictures kept, {np.median([r[8] for r in rows]):.0f} of them; {np.median([m for g in got for m in g[0]]):.0f} ms to keep one")
    print("lost for   tries  found %  <1.2mm %  <5mm %  wrong (>20mm) %  matches  agree   ms")
    for name in ("turn", "free"):
        print("with the gyroscope's turn" if name == "turn" else "without it")
        for s in lost:
            r = [x for x in rows if x[2] == name and x[1] == s]
            e = np.array([x[3] for x in r])
            print(f"{s:6.1f} s {len(r):7d} {100 * np.isfinite(e).mean():8.0f} {100 * (e < 1.2).mean():9.0f} {100 * (e < 5).mean():7.0f} {100 * (e > 20).mean():12.0f} {np.median([x[4] for x in r]):12.0f} {np.median([x[6] for x in r]):6.0f} {np.median([x[7] for x in r]):6.0f}")


if __name__ == "__main__":
    main()
