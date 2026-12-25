"""The sizes of a box in scans of it: what the calipers are held against.

  python size.py scan.ply scan_adjusted.ply [scan_adjusted_laser.ply] [--true 60.02x40.05x25.10]

Passes that agree do not prove a size (a laser plane that is off bends them all alike), so a fit of the
frames is judged here: the box's height over the board, and the distances between its opposite sides,
which no single line ever crosses together. The clouds are the engine's exports, Z up over the board, mm.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

BAND = 0.8  # a point this near (mm) is on a side
MIN_SIDE = 150  # points


def load(path):
    b = Path(path).read_bytes()
    end = b.index(b"end_header\n") + 11
    r = np.frombuffer(b[end:], np.dtype([("p", "<f4", 3), ("c", "u1", 3)]))
    return r["p"].astype(float)


def refit(p, n, d):
    """The plane n.x = d fitted to its own points; what it holds and their rms."""
    for _ in range(8):
        on = np.abs(p @ n - d) < BAND
        if on.sum() < 10:
            break
        q = p[on]
        c = q.mean(0)
        v = np.linalg.svd(q - c, full_matrices=False)[2][2]
        n = v * np.sign(v @ n)
        d = n @ c
    on = np.abs(p @ n - d) < BAND
    return n, d, on, np.sqrt(np.mean((p[on] @ n - d) ** 2)) if on.any() else np.nan


def top(p):
    """The highest level face."""
    h = np.histogram(p[:, 2], np.arange(p[:, 2].min(), p[:, 2].max() + 1, 0.5))
    many = np.where(h[0] >= max(MIN_SIDE, 0.15 * h[0].max()))[0]
    return refit(p, np.array([0, 0, 1.0]), h[1][many[-1]] + 0.25)


def sides(p, rng):
    """The upright planes, the one with the most points first."""
    found, rest = [], p
    while len(rest) >= MIN_SIDE and len(found) < 6:
        i, j = rng.integers(0, len(rest), (2, 4000))
        v = rest[j, :2] - rest[i, :2]
        length = np.hypot(*v.T)
        ok = length > 5
        n = np.c_[-v[ok, 1], v[ok, 0]] / length[ok, None]
        d = (n * rest[i[ok], :2]).sum(1)
        few = rest[rng.integers(0, len(rest), min(len(rest), 4000)), :2]
        best = (np.abs(few @ n.T - d) < BAND).sum(0).argmax()
        n, d, on, rms = refit(rest, np.r_[n[best], 0], d[best])
        if on.sum() < MIN_SIDE:
            break
        if abs(n[2]) < 0.1:
            found.append((n, d, rest[on], rms))
        rest = rest[~on]
    return found


def measure(p, truth=None):
    """Height and the two widths: value, points, rms of the faces; nan where a side was not scanned.
    With one pair of sides alone `truth` says which of the two it is; else it is called the length."""
    out = {}
    n, d, on, rms = top(p)
    level = p[on].mean(0)
    out["height"] = (d / n[2] - (n[0] * level[0] + n[1] * level[1]) / n[2], int(on.sum()), rms)
    walls = sides(p[p[:, 2] < level[2] - 2.0], np.random.default_rng(1))
    pairs = []
    for i, a in enumerate(walls):
        for b in walls[:i]:
            if abs(a[0] @ b[0]) > np.cos(np.radians(3)):
                # across the pair's mean direction, between the middles of the two sides
                m = a[0] + b[0] * np.sign(a[0] @ b[0])
                m /= np.linalg.norm(m)
                gap = abs(m @ (a[2].mean(0) - b[2].mean(0)))
                if gap > 5:
                    pairs.append((gap, len(a[2]) + len(b[2]), np.hypot(a[3], b[3]) / 2**0.5, m))
    pairs.sort(key=lambda x: -x[1])
    widths = pairs[:1] + [q for q in pairs[1:] if abs(q[3] @ pairs[0][3]) < 0.1][:1] if pairs else []
    widths.sort(key=lambda x: -x[0])
    none = (np.nan, 0, np.nan, None)
    if len(widths) == 1 and truth and abs(widths[0][0] - truth["width"]) < abs(widths[0][0] - truth["length"]):
        widths = [none, *widths]
    for name, w in zip(("length", "width"), widths + [none] * 2):
        out[name] = w[:3]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", nargs="+")
    ap.add_argument("--true", dest="truth", help="length x width x height by the calipers, mm")
    a = ap.parse_args()
    truth = dict(zip(("length", "width", "height"), map(float, a.truth.split("x")))) if a.truth else {}
    print(f"{'mm':<28}" + "".join(f"{k:>10}{'off' if truth else '':>8}" for k in ("length", "width", "height")) + f"{'faces rms':>11}")
    for path in a.ply:
        m = measure(load(path), truth)
        cells = "".join(f"{m[k][0]:>10.2f}" + (f"{m[k][0] - truth[k]:>+8.2f}" if k in truth else f"{'':>8}") for k in ("length", "width", "height"))
        print(f"{Path(path).name:<28}{cells}{np.nanmean([v[2] for v in m.values()]):>11.3f}")
        for k, v in m.items():
            if not np.isfinite(v[0]):
                print(f"  no {k}: two opposite sides are needed, {MIN_SIDE} points each: scan the box from all four sides")
    return 0


if __name__ == "__main__":
    sys.exit(main())
