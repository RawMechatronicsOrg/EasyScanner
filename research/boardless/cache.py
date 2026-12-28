"""A film's frames decoded once, so that many runs over it need not wait for the decoder.

  python cache.py CAPTURE OUT_DIR

OUT_DIR gets grey.npy (frames, h, w), stripe.npy (the laser's mask, a bit a pixel), object.npy (the blue
pencil case of the scans of 2026-12-27, a bit a pixel) and frames.npy; `open_cache` gives a `Sequence` on them.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import sequence

ROW = np.dtype([("i", "i8"), ("ts", "i8"), ("t", "f8"), ("exposure", "f8"), ("readout", "f8"), ("lit", "?"), ("laser", "?")])


def blue(bgr):
    """The case: the largest blue piece, its hull. None: not in the picture."""
    s = cv2.resize(bgr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (98, 95, 25), (114, 255, 220))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    out = np.zeros(bgr.shape[:2], np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1 and st[1:, 4].max() > 1200:
        k = 1 + int(st[1:, 4].argmax())
        c = cv2.convexHull(np.concatenate(cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]))
        cv2.fillPoly(out, [c * 4 + 2], 255)
    return out


def _part(a):
    capture, out, film, first, n, shape = a
    cv2.setNumThreads(1)
    seq = sequence.load(capture)
    grey = np.lib.format.open_memmap(Path(out) / "grey.npy", "r+")
    st, ob = (np.lib.format.open_memmap(Path(out) / f, "r+") for f in ("stripe.npy", "object.npy"))
    rows = np.zeros(n, ROW)
    for k, (f, im) in enumerate(seq.film(film)):
        j = first + k
        grey[j] = f.grey
        if f.stripe is not None:
            st[j] = np.packbits(f.stripe > 0, axis=1)
        ob[j] = np.packbits(blue(im) > 0, axis=1)
        rows[k] = j, f.ts_ns, f.t, f.exposure, f.readout, f.lit, f.stripe is not None
    return first, rows


def make(capture, out, workers=10):
    seq, out = sequence.load(capture), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n, h, w = seq.n, seq.cam.h, seq.cam.w
    np.lib.format.open_memmap(out / "grey.npy", "w+", np.uint8, (n, h, w))
    for f in ("stripe.npy", "object.npy"):
        np.lib.format.open_memmap(out / f, "w+", np.uint8, (n, h, w // 8))
    jobs, first = [], 0
    for k, m in enumerate(seq.films):
        jobs.append((capture, str(out), k, first, m, (h, w)))
        first += m
    rows = np.zeros(n, ROW)
    with ProcessPoolExecutor(workers) as ex:
        for a, r in ex.map(_part, jobs):
            rows[a : a + len(r)] = r
    np.save(out / "frames.npy", rows)
    (out / "of.json").write_text(json.dumps({"capture": str(capture)}))


def open_cache(d):
    d = Path(d)
    seq = sequence.load(json.loads((d / "of.json").read_text())["capture"])
    rows = np.load(d / "frames.npy")
    grey, st, ob = (np.load(d / f, mmap_mode="r") for f in ("grey.npy", "stripe.npy", "object.npy"))

    def frames(start=None, stop=None):
        for r in rows[(rows["t"] >= (-1e9 if start is None else start)) & (rows["t"] < (1e9 if stop is None else stop))]:
            i = int(r["i"])
            f = sequence.Frame(i, np.array(grey[i]), float(r["t"]), float(r["exposure"]), float(r["readout"]),
                               np.unpackbits(st[i], axis=1) * np.uint8(255) if r["laser"] else None, bool(r["lit"]), int(r["ts"]))
            f.thing = np.unpackbits(ob[i], axis=1) * np.uint8(255)
            yield f

    seq.source = frames
    return seq


if __name__ == "__main__":
    make(*sys.argv[1:3])
