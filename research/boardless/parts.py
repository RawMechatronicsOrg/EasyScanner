"""The tracker's parts of the way on a strobed film: a loss, a part with a map of its own, and how it was laid on the first.

  python parts.py CACHES CALIBRATION REFERENCES [--trials ...] [--set anew=10] [--against anew=0]

CACHES holds a folder for each stretch of film decoded once by stretch.py (run3 from 36 to 118 s, run4a from 18 to 134, run4b
from 136 to 216), REFERENCES a file of reference.py
and the corners it found for each, CALIBRATION a scanner's boardless.json and laser_plane.json. The board's poses are given
for a while, then nothing of it, the print is hidden all the time, and the way is lost:

  dark     noise in place of the pictures for some seconds: the old map is found again after it;
  strange  the pictures turned to their negatives for some seconds: the same scene and motion, but no piece of the old map is
           like it, as if the camera looked where it never was. Then about half of the table, by a chequer that lies on it, is as
           at first and half stays negative, and the thing on it is as at first: both maps are in the picture;
  gap      no picture for long, as when the phone is laid aside: the film goes on at `until`, another time of it, where the table
           is seen from another side;
  real     nothing is made. With the calibration of 2026-12-27 no such stretch of run4 loses the way (starts at 138, 145, 170, 180
           and 190 s), so this one tells whether parts do harm where they are not needed.

The error is what a scanned point would be off, as in judge.py: at once by the poses told on the board's map, and after the
parts laid on it are moved there. Only the Rust tracker has parts (native.py).
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "2")

import cv2
import numpy as np

import native
import sequence
from geom import STILL, Camera, centre, volume, volume_error
from gyro import Gyro
from inertia import Accelerometer
from judge import HEIGHT, LIMIT, Hider, in_world_of
from reference import adjust, look

WRONG = 5.0  # mm: a part laid so far off is laid wrongly
CELL, BAND = 90.0, 4.0  # mm: the chequer of old and strange, and what is hidden along its edges
# film, reference, corners, from, the board for, then without it for, how it is lost, from and until (s after the board is gone)
TRIALS = {
    "run3-48-dark": ("run3", "run3b", "run3_corners", 48, 6, 14, "dark", 4, 7),
    "run4-64-dark": ("run4a", "run4a", "run4_corners", 64, 6, 14, "dark", 4, 7),
    "run3-48": ("run3", "run3b", "run3_corners", 48, 6, 18, "strange", 4, 10),
    "run3-84": ("run3", "run3b", "run3_corners", 84, 6, 18, "strange", 4, 10),
    "run4-18": ("run4a", "run4a", "run4_corners", 18, 6, 18, "strange", 4, 10),
    "run4-64": ("run4a", "run4a", "run4_corners", 64, 6, 18, "strange", 4, 10),
    "run4-100": ("run4a", "run4a", "run4_corners", 100, 6, 18, "strange", 4, 10),
    "run3-48-84": ("run3", "run3b", "run3_corners", 48, 6, 18, "gap", 4, 84),
    "run4-18-64": ("run4a", "run4a", "run4_corners", 18, 6, 18, "gap", 4, 64),
    "run4-18-100": ("run4a", "run4a", "run4_corners", 18, 6, 18, "gap", 4, 100),
    "run4-64-100": ("run4a", "run4a", "run4_corners", 64, 6, 18, "gap", 4, 100),
    "run4-190": ("run4b", "run4b", "run4_corners", 190, 8, 18, "real", 0, 0),
}


class Strange:
    """The picture's negative, all of it or, `mixed`, where the chequer on the table says so and nothing stands."""

    def __init__(self, cam):
        # the middles of two by two pixels: enough for the chequer
        self.size = cam.w, cam.h
        v, u = np.mgrid[0.5 : cam.h : 2, 0.5 : cam.w : 2]
        self.z = cam.rays(np.stack([u.ravel(), v.ravel()], 1)).reshape(*u.shape, 2).astype(np.float32)

    def __call__(self, grey, pose, thing, mixed):
        """The picture, and where its seams are, which are no scene's: 255, or None."""
        if not mixed:
            return 255 - grey, None
        (R, _), c = pose, centre(pose)
        d = [self.z[..., 0] * np.float32(R[0, k]) + self.z[..., 1] * np.float32(R[1, k]) + np.float32(R[2, k]) for k in range(3)]
        far = np.float32(-c[2]) / np.where(np.abs(d[2]) > 1e-3, d[2], np.float32(1e-3))
        at = [(np.float32(c[k]) + d[k] * far) / np.float32(CELL) for k in (0, 1)]
        cell = [np.floor(a) for a in at]
        side = np.minimum(*(np.minimum(a - b, 1 - a + b) for a, b in zip(at, cell))) * np.float32(CELL)
        whole = lambda m: cv2.resize(m.astype(np.uint8) * 255, self.size, interpolation=cv2.INTER_NEAREST)  # noqa: E731
        odd, seam = whole((cell[0] + cell[1]).astype(np.int32) & 1), whole(side < BAND)
        ring = cv2.dilate(thing, np.ones((13, 13), np.uint8)) & cv2.bitwise_not(cv2.erode(thing, np.ones((5, 5), np.uint8)))
        odd[thing > 0] = 0
        seam[thing > 0] = 0
        return grey ^ odd, seam | ring


def scanner(calibration):
    """(what boardless.json tells, the camera, the laser's sheet)"""
    told, sheet = (json.loads((Path(calibration) / f).read_text(encoding="utf8")) for f in ("boardless.json", "laser_plane.json"))
    c = told["camera"]
    cam = Camera(np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]]), np.array(c["dist"]), c["width"], c["height"])
    return told, cam, (np.array(sheet["n"]), sheet["d"])


def laid(pose, by):
    """A pose told in a part's own frame, in the map's: x_map = by[0] x_part + by[1]."""
    R = pose[0] @ by[0].T
    return R, pose[1] - R @ by[1]


def size_of(a, b):
    """How many times as large the way `a` is as `b`, the same way of another map."""
    a, b = a - a.mean(0), b - b.mean(0)
    U, s, Vt = np.linalg.svd(a.T @ b)
    s[2] *= np.sign(np.linalg.det(U @ Vt))
    return float(s.sum() / (b**2).sum())


def trial(a):
    name, (film, reference, corners, start, given, blind, how, since, until), caches, calibration, refs, sets = a
    cv2.setNumThreads(1)
    d = Path(caches) / film
    seq = sequence.load(json.loads((d / "of.json").read_text())["capture"])
    told, cam, sheet = scanner(calibration)
    known = adjust(look(seq, start, start + given, Path(refs) / f"{corners}.pkl"), seq.board, cam, log=lambda *_: None, hold=True)
    ref = in_world_of(dict(np.load(Path(refs) / f"{reference}.npz")), known)
    give = {int(ts): (R, T) for ts, R, T in zip(known["ts"], known["R"], known["T"])}
    true_at = {int(ts): k for k, ts in enumerate(ref["ts"])}
    g, x = told["gyroscope"], told["accelerometer"]
    opt = native.Options()
    for k, v in sets.items():
        setattr(opt, k, type(getattr(opt, k, 0))(float(v)))
    tr = native.Tracker(cam, Gyro(seq.gyro, g["axes"], g["late_s"], g["bias"]), opt, Accelerometer(seq.acc, np.array(x["axes"]), x["lever_mm"], x["late_s"]))
    hide, strange, probes = Hider(cam, seq.board, "print"), Strange(cam) if how == "strange" else None, volume(seq.board, HEIGHT)
    rng = np.random.default_rng(1)
    noise = np.clip(110 + 55 * cv2.resize(rng.standard_normal((220 + cam.h // 3, 220 + cam.w // 3)), (cam.w + 200, cam.h + 200)) + 25 * rng.standard_normal((cam.h + 200, cam.w + 200)), 0, 255).astype(np.uint8)
    rows = np.load(d / "rows.npz")
    grey, stripe, thing = (np.load(d / f"{f}.npy", mmap_mode="r") for f in ("grey", "stripe", "thing"))
    t, ts, n, line = rows["t"], rows["ts"], rows["n"], rows["laser"]
    first = np.r_[0, np.cumsum(n)]
    out, joins = [], []
    jump = until - (start + given + since) if how == "gap" else 0.0
    taken = (t >= start) & (t < start + given + (since if jump else blind)) | (jump > 0) & (t >= until) & (t < until + blind - since)
    for i in np.nonzero(taken)[0]:
        k = true_at.get(int(ts[i]))
        # where the reference has no pose: where the board was before, for what is hidden only
        near = k if k is not None else int(np.clip(np.searchsorted(ref["t"], t[i]) - 1, 0, len(ref["t"]) - 1))
        here = ref["R"][near], ref["T"][near]
        s = t[i] - start - given - (jump if jump and t[i] >= until else 0.0)
        im, on = np.array(grey[i]), np.unpackbits(thing[i], axis=1) * np.uint8(255)
        hidden = hide(here, on)
        if k is None:
            hidden = cv2.dilate(hidden, np.ones((61, 61), np.uint8))
        some = noise[rng.integers(200) :, rng.integers(200) :][: cam.h, : cam.w]
        if strange and s >= since:
            im, seams = strange(im, here, on, s >= until)
            if seams is not None:
                hidden = hidden | seams
        im = some if how == "dark" and since <= s < until else np.where(hidden > 0, some, im)
        f = sequence.Frame(int(rows["i"][i]), im, float(t[i]), 0.0, 0.0, np.unpackbits(stripe[i], axis=1) * np.uint8(255) if rows["lit"][i] else None, True, int(ts[i]))
        if n[i]:
            f.laser = native.on_the_line(cam, sheet, line[first[i] : first[i + 1]])
        o = tr.step(f, (give[f.ts_ns], STILL) if s < 0 and f.ts_ns in give else None, hidden)
        joins += [(s, part, by) for part, by in o.joined]
        if s >= 0:
            out.append((s, o.how, o.part, o.pose, (ref["R"][k], ref["T"][k]) if k is not None else None, o.ms))
    return dict(name=name) | judged(out, joins, probes, since if how != "real" else 0)


def judged(out, joins, probes, since):
    by = {part: b for _, part, b in joins}
    off = lambda p, true: float(volume_error(p, true, probes).max()) if p is not None and true is not None else np.nan  # noqa: E731
    at_once = np.array([off(p, true) if how != "apart" else np.nan for _, how, _, p, true, _ in out])
    placed = [p if how != "apart" else laid(p, by[part]) if p is not None and part in by else None for _, how, part, p, _, _ in out]
    after = np.array([off(p, r[4]) for p, r in zip(placed, out)])
    s, seen = np.array([r[0] for r in out]), np.array([r[4] is not None for r in out])
    ms = np.array([r[5] for r in out])
    parts = []
    for part in sorted({r[2] for r in out if r[1] == "apart"}):
        own = [i for i, r in enumerate(out) if r[1] == "apart" and r[2] == part and r[3] is not None and r[4] is not None]
        a, b = (np.array([centre(out[i][k]) for i in own]).reshape(-1, 3) for k in (3, 4))
        e = after[own]
        parts.append(dict(
            part=int(part), frames=len(own), begun=float(min(s[i] for i, r in enumerate(out) if r[1] == "apart" and r[2] == part)), joined=next((float(q) for q, n, _ in joins if n == part), None),
            size=100 * (size_of(a, b) - 1) if len(own) >= 20 and np.ptp(b, 0).max() > 30 else None, median=float(np.nanmedian(e)) if np.isfinite(e).any() else None))
    q = lambda e: [float(v) for v in np.nanpercentile(e, (50, 95, 100))] if np.isfinite(e).any() else [np.nan] * 3  # noqa: E731
    share = lambda e, m: 100 * float(np.isfinite(e[m & seen]).mean()) if (m & seen).any() else np.nan  # noqa: E731
    return dict(
        track=[[float(a), r[1], int(r[2]), None if np.isnan(b) else round(float(b), 2), None if np.isnan(c) else round(float(c), 2)] for a, r, b, c in zip(s, out, at_once, after)],
        frames=int(seen.sum()), at_once=share(at_once, s >= 0), after=share(after, s >= 0), at_once_lost=share(at_once, s >= since), after_lost=share(after, s >= since), off_at_once=q(at_once), off_after=q(after),
        good=100 * float(np.nanmean(np.where(np.isfinite(after[seen]), after[seen] < LIMIT, False))), begun=len(parts), joined=sum(p["joined"] is not None for p in parts),
        wrong=sum((p["median"] or 0) > WRONG for p in parts), parts=parts, ms=[float(v) for v in np.percentile(ms, (50, 99, 100))])


def tell(got, title):
    print(title)
    print("trial          frames | a pose at once %, since the loss | with the parts laid %, since the loss | at once: median 95 % worst mm | parts laid: median 95 % worst mm, < 1.2 mm % | parts begun joined wrong | ms median 99 % worst")
    for r in got:
        print(f"{r['name']:14}{r['frames']:7d} |{r['at_once']:8.1f}{r['at_once_lost']:8.1f} |{r['after']:8.1f}{r['after_lost']:8.1f} |" + "".join(f"{v:7.2f}" for v in r["off_at_once"]) + " |" + "".join(f"{v:7.2f}" for v in r["off_after"])
              + f"{r['good']:7.1f} |{r['begun']:4d}{r['joined']:4d}{r['wrong']:4d} |" + "".join(f"{v:7.1f}" for v in r["ms"]))
        for p in r["parts"]:
            num = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
            print(f"    part {p['part']}: {p['frames']} frames from {p['begun']:.1f} s, joined at {num(p['joined'], '.1f')} s, size {num(p['size'], '+.2f')} %, then {num(p['median'], '.2f')} mm off")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("caches")
    p.add_argument("calibration")
    p.add_argument("references")
    p.add_argument("--trials", help=f"of {', '.join(TRIALS)}; all when not given")
    p.add_argument("--set", nargs="*", default=["anew=10"], help="the tracker's options")
    p.add_argument("--against", nargs="*", help="other options, run beside, to compare with")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, help="a file for the numbers")
    a = p.parse_args()
    names = a.trials.split(",") if a.trials else list(TRIALS)
    sets = [s for s in (a.against, a.set) if s is not None]
    jobs = [(n, TRIALS[n], a.caches, a.calibration, a.references, dict(x.split("=", 1) for x in s)) for s in sets for n in names]
    t0 = time.time()
    with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
        got = list(ex.map(trial, jobs))
    for i, s in enumerate(sets):
        tell(got[i * len(names) :][: len(names)], f"== {' '.join(s)}")
    print(f"{time.time() - t0:.0f} s")
    if a.out:
        a.out.write_text(json.dumps([dict(sets=s, trials=got[i * len(names) :][: len(names)]) for i, s in enumerate(sets)], indent=1))


if __name__ == "__main__":
    main()
