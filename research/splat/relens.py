"""Between steps 1 and 2, where the walk began at the board: a better lens, and the laser's plane by it.

    python relens.py <work folder> --calibration FOLDER --board-until S

FOLDER is what ../boardless/phone.py leaves of the film the camera was calibrated on: its lens is found from every frame of that
film and from where the print's corners really are. The laser's plane is found again from its line on the board in the walk's own
first S seconds, on the print as bent as it is: with another lens the old plane gives other ranges. Both go into walk.json of the
work folder, and the ranges in line/ are worked out anew.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

from common import Work
from frames import Finder

for x in ("boardless", "lines"):
    sys.path.append(str(Path(__file__).resolve().parent.parent / x))
import sequence  # noqa: E402
from geom import Camera  # noqa: E402
from reference import adjust, look  # noqa: E402
from room import fit_plane  # noqa: E402

EVERY = 0.12      # s between two lines taken
MARGIN = 12.0      # mm of the print's edge left out


def lines_on_board(work, seq, until):
    """The line's points in the camera's frame, mm, where it lies on the print: a list of lines."""
    cam = Camera(work.K, work.dist, work.w, work.h)
    known = adjust(look(seq, None, until), seq.board, cam, hold=True)
    at = {int(ts): (R, T) for ts, R, T, n in zip(known["ts"], known["R"], known["T"], known["nin"]) if n >= 25}
    X = known["X"][known["seen"]]
    bend = RBFInterpolator(X[:, :2], X[:, 2], smoothing=0.5, neighbors=20)
    find, size, out, last = Finder(work), np.array(seq.board.size), [], -1.0
    for k in range(len(seq.films)):
        for f, bgr in seq.film(k):
            if f.t > until:
                return out
            if f.ts_ns not in at or f.t - last < EVERY:
                continue
            last = f.t
            R, T = at[f.ts_ns]
            px = find(bgr)[0]
            if len(px) < 30:
                continue
            ray, n, z = np.c_[work.normal(px[:, :2]), np.ones(len(px))], R[:, 2], np.zeros(len(px))
            for _ in range(4):
                x = ray * ((n @ T + z) / (ray @ n))[:, None]
                on = (x - T) @ R
                ok = ((on[:, :2] > MARGIN) & (on[:, :2] < size - MARGIN)).all(1)
                z = np.zeros(len(px))
                if ok.any():
                    z[ok] = bend(on[ok, :2])
            if ok.sum() >= 40:
                out.append(x[ok][::4])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--board-until", type=float, required=True)
    a = p.parse_args()
    walk = json.loads((a.work / "walk.json").read_text(encoding="utf8"))
    lens = json.loads((a.calibration / "live_intrinsics.json").read_text(encoding="utf8"))
    walk["lens"] = dict(walk["lens"], **lens)
    (a.work / "walk.json").write_text(json.dumps(walk, indent=2), encoding="utf8")
    work = Work(a.work)
    lines = lines_on_board(work, sequence.load(walk["capture"]), a.board_until)
    if len(lines) < 40:
        raise SystemExit(f"the line lies on the board in {len(lines)} frames: too few to find its plane by")
    back = lines[2::5]
    n, d, _, _ = fit_plane([x for i, x in enumerate(lines) if i % 5 != 2], work.K[0, 0])
    for name, (m, e) in (("the old plane", (work.n, work.d)), ("the new one", (n, d))):
        off = np.array([np.median(e / (x / x[:, 2:] @ m) - x[:, 2]) for x in back])
        print(f"{name}: the ranges off by {np.median(np.abs(off)):.2f} mm (median), {np.abs(off).max():.1f} the worst, on {len(back)} lines kept back")
    walk["laser_plane"] = dict(walk["laser_plane"], n=n.tolist(), d=float(d))
    (a.work / "walk.json").write_text(json.dumps(walk, indent=2), encoding="utf8")
    work = Work(a.work)
    for f in sorted((a.work / "line").glob("*.npz")):
        with np.load(f) as z:
            px = z["px"].reshape(-1, 4).copy()
        q = work.normal(px[:, :2])
        px[:, 2] = work.d / np.maximum(q @ work.n[:2] + work.n[2], 1e-6)
        np.savez_compressed(f, px=px, q=q)


if __name__ == "__main__":
    main()
