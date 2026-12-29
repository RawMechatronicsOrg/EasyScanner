"""The best poses the board can give for a strobed film, to judge a tracker by.

  python reference.py CAPTURE [--until S] [--out FILE.npz]

A print does not lie flat and a lens calibrated in half a minute is rough: both bend the board's own pose
by a millimetre. Here every frame's pose, the lens and the real place of each corner of the board are found
at once (a bundle adjustment), from the frames a flash lit, each one moment for the whole picture.
`--until` uses the film's first seconds only: what a scanner would know of its board and lens by then. A few
seconds tell the lens badly: `--lens` takes it from another film of the same phone, as a scanner would.
"""

import argparse
import itertools
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import sequence
from board import BoardPose
from geom import Camera, solve_pose  # and research/ on the path
from shared import charuco

INLIER = 1.2


def look(seq, start=None, stop=None, keep=None):
    """[(ts_ns, t, corner numbers, px)] of the lit frames that show the board; kept in the file `keep` for the next time."""
    if keep and Path(keep).is_file():
        return [r for r in pickle.loads(Path(keep).read_bytes()) if (start is None or r[1] >= start) and (stop is None or r[1] < stop)]
    local = threading.local()

    def one(f):
        if not hasattr(local, "detector"):
            local.detector = seq.board.detector()
        c = charuco.corners(f.grey, local.detector) if f.lit and f.readout == 0 else None
        return c and (f.ts_ns, f.t, *c)

    done, frames = [], seq.frames(start, stop)
    with ThreadPoolExecutor(8) as ex:
        while part := list(itertools.islice(frames, 64)):
            done += [r for r in ex.map(one, part) if r]
    if keep and start is None and stop is None:
        Path(keep).write_bytes(pickle.dumps(done))
    return done


def adjust(seen, board, cam, log=print, most=1200, hold=False):
    """The lens and the corners from `most` frames spread over the film, then every frame's pose by them.
    With `hold` the lens is `cam`'s. A dict of arrays, by frame: ts, t, R, T, rms, nin; and cam (9), X (corners, 3), seen (corners)."""
    part = bundle(seen[:: max(1, len(seen) // most)], board, cam, log, hold)
    X, good = part["X"], part["seen"]
    bp = BoardPose(camera(part, cam.w, cam.h), board, max_rms=1e3)
    out = {k: [] for k in ("ts", "t", "R", "T", "rms", "nin")}
    for ts, t, n, px in seen:
        n, px = n[good[n]], px[good[n]]
        first = bp.solve((bp.points[n], px)) if len(n) >= 10 else None
        if first is None:
            continue
        pose, e, _ = solve_pose(bp.cam, X[n], px, first[0], robust_px=0.5)
        ok = e < INLIER
        if ok.sum() < 8 or ok.mean() < 0.4:
            continue
        for k, v in zip(out, (ts, t, *pose, np.sqrt(np.mean(e[ok] ** 2)), ok.sum())):
            out[k].append(v)
    log(f"{len(out['t'])} of {len(seen)} frames posed, {np.median(out['rms']):.3f} px")
    return {k: np.array(v) for k, v in out.items()} | {k: part[k] for k in ("cam", "X", "seen")}


def bundle(seen, board, cam, log=print, hold=False):
    X0, lens = board.drawn(), np.array([cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2], *cam.dist[:5]])
    _, R, T, fi, pi, uv = charuco.begin(X0, [s[2:] for s in seen], lens)
    R, T, lens, X, e = charuco.bundle(fi, pi, uv, R, T, lens, X0, free=not hold)
    known = np.bincount(pi, minlength=len(X0)) > 20
    *_, X, size = charuco.laid(R, T, X, X0, known)
    n = np.linalg.norm(e, axis=1)
    log(f"{len(R)} frames, {len(fi)} corners: {np.median(n):.3f} px at the median, {100 * np.mean(n < INLIER):.0f} % within {INLIER}; f {cam.f:.1f} -> {0.5 * (lens[0] + lens[1]):.1f}; "
        f"the print {(X - X0)[known, 2].min():+.1f} to {(X - X0)[known, 2].max():+.1f} mm off flat; size x {size:.5f}")
    return dict(cam=lens, X=X, seen=known)


def camera(ref, w, h):
    c = ref["cam"]
    return Camera(np.array([[c[0], 0, c[2]], [0, c[1], c[3]], [0, 0, 1.0]]), np.array(c[4:9]), w, h)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--from", dest="start", type=float)
    p.add_argument("--until", type=float)
    p.add_argument("--out", type=Path)
    p.add_argument("--corners", type=Path, help="a file to keep the corners found in, so the next run need not look")
    p.add_argument("--lens", help="a file of this program, whose lens is taken as it is")
    a = p.parse_args()
    seq = sequence.load(a.capture)
    cam = camera(np.load(a.lens), seq.cam.w, seq.cam.h) if a.lens else seq.cam
    ref = adjust(look(seq, a.start, a.until, a.corners), seq.board, cam, hold=bool(a.lens))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, **ref)


if __name__ == "__main__":
    main()
