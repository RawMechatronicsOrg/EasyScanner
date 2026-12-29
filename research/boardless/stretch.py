"""A stretch of a strobed film decoded once, with the laser's line found in every picture, for parts.py.

  python stretch.py CAPTURE FROM UNTIL OUT_DIR        (s of the camera's clock; about 60 MB a second)

OUT_DIR gets grey.npy (frames, h, w), stripe.npy (the laser's mask) and thing.npy (the blue pencil case of the scans of
2026-12-27), a bit a pixel, and rows.npz: each frame's number, times and whether the laser was lit, and the line's pixels,
all frames' one after another, `n` of each.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import sequence
from cache import blue

sys.path.append(str(Path(__file__).resolve().parents[1] / "postscan"))
from laser import Stripes, line  # noqa: E402  (research/postscan)


def _part(a):
    capture, film, start, stop = a
    cv2.setNumThreads(1)
    out = []
    for f, im in sequence.load(capture).film(film):
        if not (start <= f.t < stop and f.lit):
            continue
        px, lit = np.zeros((0, 2), np.float32), f.stripe is not None
        if lit:
            at = Stripes(*(v[None] for v in line(im, "green", False, None)), False)
            u = np.nonzero(at.good()[0])[0]
            px = np.c_[u, at.at[0, u]].astype(np.float32)
        mask = f.stripe if lit else np.zeros_like(f.grey)
        out.append((f.i, f.ts_ns, f.t, lit, f.grey, np.packbits(mask > 0, axis=1), np.packbits(blue(im) > 0, axis=1), px))
    return out


def make(capture, start, stop, out, workers=7):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    films = len(sequence.load(capture).films)
    with ProcessPoolExecutor(workers) as ex:
        got = [r for part in ex.map(_part, [(capture, k, start, stop) for k in range(films)]) for r in part]
    if not got:
        raise SystemExit("no frame lit by a flash in that stretch")
    for k, name in ((4, "grey"), (5, "stripe"), (6, "thing")):
        np.save(out / f"{name}.npy", np.stack([r[k] for r in got]))
    np.savez(out / "rows.npz", **{k: [r[i] for r in got] for i, k in enumerate(("i", "ts", "t", "lit"))}, n=[len(r[7]) for r in got], laser=np.concatenate([r[7] for r in got]))
    (out / "of.json").write_text(json.dumps({"capture": str(capture)}))
    return len(got)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    print(make(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]), "frames")
