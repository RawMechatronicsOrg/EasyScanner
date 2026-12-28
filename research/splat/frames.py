"""Step 1. The walk's film taken apart: which frames to use, the laser's line in each, its ranges, masks for COLMAP.

    python frames.py <capture folder of the walk> <work folder>

Leaves images/, masks/ (black on the line), line/ (u, v, range in mm, strength; the pixels on the plane z = 1),
frames.npy (how each frame of the film moves), picked.json.
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common import Work

STEP, STEP_FINE = 85, 22      # px the picture moves from one frame taken to the next


def looked_at(video):
    """Of each frame: when, how sharp, how far the picture moved since the last one."""
    cv2.setNumThreads(1)
    film, rows, old = cv2.VideoCapture(str(video)), [], None
    window = None
    for f in json.loads(video.with_suffix(".json").read_text())["frames"]:
        ok, x = film.read()
        if not ok:
            break
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        s = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        if window is None:
            window = cv2.createHanningWindow(s.shape[::-1], cv2.CV_32F)
        move = cv2.phaseCorrelate(old, s, window)[0] if old is not None else (0, 0)
        old = s
        sharp = cv2.Laplacian(cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.CV_32F).var()
        rows.append((f["ts_ns"], sharp, min(4 * np.hypot(*move), 300)))
    return rows


def choose(film):
    """The sharpest and stillest of each stretch over which the picture moves by STEP, at most 0.6 s long."""
    take, a = [], 0
    while a < len(film):
        b, s = a + 1, 0
        while b < len(film) and s < STEP and film[b, 0] - film[a, 0] < 0.6e9:
            s += film[b, 2]
            b += 1
        g = film[a:b]
        take.append(int(g[(g[:, 1] / max(np.median(g[:, 1]), 1) - g[:, 2] / 60).argmax(), 0]))
        a = b
    return {t: f"f{i:05d}" for i, t in enumerate(take)}


def between(film, picked, spans):
    """More frames, STEP_FINE apart, among those already taken: for where COLMAP lost the way."""
    first = [(n, t) for n, t in picked if "_" not in n]
    out = {}
    for a, b in spans:
        for i in range(max(a, 0), min(b, len(first) - 1)):
            s = k = 0
            for ts, _, move in film[(film[:, 0] > first[i][1]) & (film[:, 0] < first[i + 1][1])]:
                s += move
                if s >= STEP_FINE:
                    k += 1
                    s = 0
                    out[int(ts)] = f"{first[i][0]}_{k:02d}"
    return out


class Finder:
    """The green line in a picture, one point for each column where it is seen."""

    def __init__(self, work):
        self.work = work
        x, y = np.meshgrid(np.arange(float(work.w)), np.arange(float(work.h)))
        q = work.normal(np.c_[x.ravel(), y.ravel()])
        over = (q @ work.n[:2] + work.n[2]).reshape(work.h, work.w)      # d / range of each pixel, were the line there
        self.band = (over > work.d / 9000) & (over < work.d / 280)

    def __call__(self, x):
        h, w = self.band.shape
        b = cv2.GaussianBlur(x, (0, 0), 1.0).astype(np.float32)
        e = np.minimum(b[..., 1], b[..., 0] * 1.25 + 10) - b[..., 2]
        e = np.where(self.band, e - cv2.blur(e, (1, 41)), 0)
        v, u = e.argmax(0), np.arange(w)
        peak = e[v, u]
        r = np.clip(v[None] + np.arange(-5, 6)[:, None], 0, h - 1)
        weight = np.maximum(e[r, u[None]] - peak * 0.3, 0)
        vs = (weight * r).sum(0) / np.maximum(weight.sum(0), 1e-6)
        wide = (e[np.clip(v[None] + np.arange(-14, 15)[:, None], 0, h - 1), u[None]] > peak * 0.5).sum(0)
        ok = (peak > 14) & (wide <= 11)
        # a column whose line is not on a run of others is noise
        off = np.full(w, 99.0)
        for i in np.flatnonzero(ok):
            s = slice(max(0, i - 6), i + 7)
            if ok[s].sum() >= 6:
                off[i] = np.median(np.abs(vs[s] - vs[i])[ok[s]])
        ok &= off < 5
        q = self.work.normal(np.c_[u[ok], vs[ok]])
        z = self.work.d / np.maximum(q @ self.work.n[:2] + self.work.n[2], 1e-6)
        return np.c_[u[ok], vs[ok], z, peak[ok]], q


def write(job):
    folder, video, want = job
    cv2.setNumThreads(1)
    work, film, out = Work(folder), cv2.VideoCapture(str(video)), []
    find = None
    for f in json.loads(video.with_suffix(".json").read_text())["frames"]:
        if not film.grab():
            break
        name = want.get(f["ts_ns"])
        if name is None:
            continue
        find = find or Finder(work)
        x = film.retrieve()[1]
        line, q = find(x)
        mask = np.full((work.h, work.w), 255, np.uint8)
        if len(line):
            full = np.arange(int(line[0, 0]), int(line[-1, 0]) + 1)
            cv2.polylines(mask, [np.c_[full, np.interp(full, line[:, 0], line[:, 1])].astype(np.int32).reshape(-1, 1, 2)], False, 0, 29)
        cv2.imwrite(str(work / "images" / f"{name}.jpg"), x, [cv2.IMWRITE_JPEG_QUALITY, 96])
        cv2.imwrite(str(work / "masks" / f"{name}.jpg.png"), mask)
        np.savez_compressed(work / "line" / f"{name}.npz", px=line, q=q)
        out.append((name, f["ts_ns"], len(line), float(np.median(line[:, 2])) if len(line) else 0.0))
    return out


def write_all(work, want):
    """Writes the frames wanted ({ts_ns: name}) and adds them to picked.json."""
    videos = sorted(Path(work.walk["capture"]).glob("video_*.mp4"))
    with ProcessPoolExecutor(8) as ex:
        new = [r for x in ex.map(write, [(work.dir, v, want) for v in videos]) for r in x]
    file = work / "picked.json"
    old = json.loads(file.read_text()) if file.exists() else []
    file.write_text(json.dumps(sorted([r for r in old if r[1] not in want] + [list(r) for r in new])))
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", type=Path)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    if a.work.exists() and any(a.work.iterdir()) and (a.work.resolve() == a.capture.resolve() or not (a.work / "walk.json").exists()):
        p.error(f"{a.work} is not empty and is no work folder of an earlier run")
    for x in ("images", "masks", "line"):
        shutil.rmtree(a.work / x, ignore_errors=True)
        (a.work / x).mkdir(parents=True)
    (a.work / "picked.json").unlink(missing_ok=True)
    walk = json.loads((a.capture / "walk.json").read_text(encoding="utf8"))
    (a.work / "walk.json").write_text(json.dumps(dict(walk, capture=str(a.capture.resolve())), indent=2), encoding="utf8")
    work = Work(a.work)
    with ProcessPoolExecutor(8) as ex:
        film = np.array([r for x in ex.map(looked_at, sorted(a.capture.glob("video_*.mp4"))) for r in x])
    np.save(work / "frames.npy", film)
    # the first moments are the start being given, the last the hand over the lens
    film = film[(film[:, 0] >= walk["from_ts_ns"] + 1.5e9) & (film[:, 0] <= walk["to_ts_ns"] - 0.3e9)]
    print(f"{len(film)} frames of the walk; the picture moves {np.median(film[:, 2]):.0f} px a frame, 90 % under {np.quantile(film[:, 2], 0.9):.0f}")
    done = write_all(work, choose(film))
    columns, z = np.array([r[2] for r in done]), np.array([r[3] for r in done])
    near, middle, far = np.quantile(z[z > 0], [0.05, 0.5, 0.95]) / 1000
    print(f"{len(done)} taken; the line is in {np.median(columns):.0f} columns (median), in none of {(columns < 30).sum()} frames; "
          f"its range is {near:.2f} to {far:.2f} m, {middle:.2f} in the middle")


if __name__ == "__main__":
    main()
