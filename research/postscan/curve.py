"""The camera's curve, from light to the number in the video, out of a film in which one flash is longer than the next: the same
paper, black and white, near and far, under light whose ratio is known (Debevec and Malik, 1997).

  curve.py <capture> [--to <folder of calibrations>]     writes camera_curve.json, by default into the capture's own calibration

It is kept only if it tells the numbers of frames that had no say better than a screen's curve does.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.sparse import csr_matrix

import board
from capture import Capture
from exposure import NAME, SURE, Curve, ends, luma
from shared import charuco
from shared.lens import project

MOST = 120  # pairs of frames
APART = 150e6  # ns between the two of a pair: more, and the camera has moved on
PLACES = 2500  # of the board, asked for in each
KNOTS = 33
SMOOTH = (3e-4, 3e-3, 3e-2, 0.3, 3.0, 30.0)
STEP = 4  # px of the picture for one of what is kept of it
FAR = 12.0  # levels: a miss by more counts as this much (a shadow, the laser, the object's edge)


def pairs(cap, ms, phone):
    """(n, 2) numbers of a phone's frames next to each other in time, lit for a quarter longer the one than the other."""
    of = np.where(cap.phone == phone)[0]
    ok = (np.diff(cap.ts[of]) < APART) & (np.abs(np.nan_to_num(np.diff(np.log(ms[of])))) > np.log(1.25))
    i = np.where(ok)[0]
    return np.stack([of[i], of[i + 1]], 1)[np.unique(np.linspace(0, len(i) - 1, min(len(i), MOST)).astype(int))] if len(i) else np.zeros((0, 2), int)


def _read(n, im, layout):
    """The board's corners; the picture's mean over 7 px and its spread there, thinned out; how often each luma comes."""
    f = im[..., ::-1].astype(np.float32)
    mean = cv2.blur(f, (7, 7))
    rough = np.sqrt(np.maximum(cv2.blur(f * f, (7, 7)) - mean**2, 0)).max(2)
    return board.corners(im, layout), mean[::STEP, ::STEP].astype(np.float16), rough[::STEP, ::STEP].astype(np.float16), luma(im[::STEP, ::STEP])


def samples(cap, two, ms, lens):
    """Places of the board in both frames of each pair: number in the first and in the second (n, 3; 0..1), log of the first's light
    over the second's, which pair; and the film's black and white."""
    frames = np.unique(two)
    got = dict(zip(frames.tolist(), cap.each(_read, frames, cap.board)))
    which, R, T, *_ = charuco.begin(cap.board.drawn(), [got[f][0] for f in frames.tolist()], lens)
    pose = {int(frames[w]): (r, t) for w, r, t in zip(which, R, T)}
    black, white = ends(sum(g[3] for g in got.values()))
    P = np.c_[np.random.default_rng(0).random((PLACES, 2)) * cap.board_size, np.zeros(PLACES)]
    out = []
    for k, (i, j) in enumerate(two.tolist()):
        if i not in pose or j not in pose:
            continue
        v, flat, far = [], np.ones(len(P), bool), []
        for f in (i, j):
            Y = P @ pose[f][0].T + pose[f][1]
            at = (project(Y, lens) / STEP).astype(np.float32)
            _, mean, rough, _ = got[f]
            flat &= (Y[:, 2] > 30) & (at > 2).all(1) & (at < np.array(rough.shape[::-1]) - 3).all(1)
            v.append(cv2.remap(mean.astype(np.float32), at[:, None], None, cv2.INTER_LINEAR)[:, 0] / 255)
            flat &= cv2.remap(rough.astype(np.float32), at[:, None], None, cv2.INTER_LINEAR)[:, 0] < 4
            far.append(np.linalg.norm(Y, axis=1))
        flat &= (np.minimum(*v).min(1) > black + 0.02) & (np.maximum(*v).max(1) < white - 0.03)
        light = np.log(ms[i] / ms[j]) + 2 * np.log(far[1] / far[0])  # the lamp goes with the camera
        out.append(np.c_[v[0], v[1], light, np.full(len(P), k)][flat])
    s = np.concatenate(out) if out else np.zeros((0, 8))
    return s[:, :3], s[:, 3:6], s[:, 6], s[:, 7].astype(int), (black, white)


def fit(a, b, light, smooth, alike, ends):
    """The curve that gives numbers a and b their ratio of light: a screen's, bent as smoothly as `smooth` asks; `alike`: one for all
    three colours."""
    plain, (black, white) = Curve(), ends
    a, b = ((v - black) / (white - black) for v in (a, b))
    at = np.linspace(0, 1, KNOTS)
    log = np.log(np.maximum(plain.table[:, 0], 1e-6))
    draw = lambda v: np.interp(v, np.arange(256) / 255, log)
    rough = lambda v: np.interp(v, np.arange(256) / 255, plain.slope[:, 0])
    D = np.diff(np.eye(KNOTS), 2, axis=0) * (KNOTS - 1) ** 2 / 100
    out = np.empty((256, 3))
    for c in ([0, 1, 2],) if alike else ([0], [1], [2]):
        x, y, want = a[:, c].T.ravel(), b[:, c].T.ravel(), np.tile(light, len(c))
        want = want - (draw(x) - draw(y))
        rows, put = np.arange(len(x)), []
        for v, sign in ((x, 1), (y, -1)):
            p = v * (KNOTS - 1)
            i = np.minimum(p.astype(int), KNOTS - 2)
            put += [(rows, i, sign * (1 - p + i)), (rows, i + 1, sign * (p - i))]
        r, k, v = (np.concatenate(n) for n in zip(*put))
        J = csr_matrix((v, (r, k)), (len(x), KNOTS))  # four numbers a row
        sure = 1 / (SURE**2 + (rough(x) ** 2 + rough(y) ** 2) * (0.75 / 255 / (white - black)) ** 2)
        s = np.zeros(KNOTS)
        for _ in range(12):
            e = (J @ s - want) * np.sqrt(sure)
            w = sure / (1 + (e / 2) ** 2) ** 2
            H = (J.T @ J.multiply(w[:, None]).tocsr()).toarray() / w.sum() + smooth * 1e-2 * D.T @ D
            H[-1, -1] += 1e3  # the top of the numbers is the top of the light
            s = np.linalg.solve(H + 1e-9 * np.eye(KNOTS), J.T @ (w * want) / w.sum())
        v = np.arange(256) / 255
        out[:, c] = np.maximum.accumulate(np.exp(log + np.interp(v, at, s)))[:, None]
    out[0] = 0
    return Curve(out / out[-1], ends)


def misses(curve, a, b, light):
    """Levels of 255 by which the number in one frame of a pair is told wrong from the other's, both ways (2n, 3)."""
    go = lambda v, r: curve.value(curve.light(torch.tensor(v)) * torch.tensor(np.exp(r))[:, None]).numpy()
    return 255 * np.concatenate([go(a, -light) - b, go(b, light) - a])


def off(curve, a, b, light):
    return float(np.sqrt((np.minimum(np.abs(misses(curve, a, b, light)), FAR) ** 2).mean()))


def find(cap, report, phone=0):
    """-> the curve of a phone's camera, or None where a screen's does as well. Of the pairs a fifth chooses how smooth it is, a fifth judges.
    ValueError: this film cannot tell."""
    ms = cap.flash_ms()
    two = pairs(cap, ms, phone)
    if len(two) < 10:
        raise ValueError(f"only {len(two)} times was a flash followed by one a quarter longer or shorter: no curve can be found from it")
    a, b, light, k, at = samples(cap, two, ms, cap.lens[phone])
    if len(np.unique(k)) < 10 or len(a) < 5000:
        raise ValueError("the board was seen too little in the frames where the flash changes")
    part = np.unique(k, return_inverse=True)[1] % 5
    of = lambda q: (a[q], b[q], light[q])
    first, choose, last = of(part > 1), of(part == 1), of(part == 0)
    tried = {(s, alike): off(fit(*first, s, alike, at), *choose) for alike in (True, False) for s in SMOOTH}
    best = min(tried, key=lambda q: tried[q] * (1 if q[1] else 1.02))  # three curves only where they are worth it
    curve = fit(*of(part > 0), *best, at)
    new, old = off(curve, *last), off(Curve(), *last)
    log = lambda v: np.log(curve.light(torch.tensor(v)).numpy()).mean(1)
    miss = log(a) - log(b) - light
    each = [float(np.median(miss[k == p])) for p in np.unique(k)]
    lo, hi = np.percentile(np.concatenate([a, b]), [0.5, 99.5])
    report.update(ends=list(at), pairs=len(each), places=len(a), flash_ms=sorted({round(float(v), 3) for v in ms[two].ravel()})[:20], numbers_seen=[round(float(v), 2) for v in (lo, hi)],
                  kept_back_levels=new, kept_back_levels_screen=old, kept_back_levels_screen_between_these_ends=off(Curve(ends=at), *last), smooth=best[0], one_for_all_colours=best[1], light_off_by_pair=float(1.4826 * np.median(np.abs(np.array(each) - np.median(each)))))
    return curve if new < old else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", type=Path)
    p.add_argument("--to", type=Path, help="the folder of calibrations it is kept in")
    p.add_argument("--seconds", nargs=2, type=float, metavar=("FROM", "TO"), help="this part of the film instead of the scan's own start and stop")
    a = p.parse_args()
    r, cap = {}, Capture(a.capture, a.seconds, most=10**9)
    if len(cap.lens) > 1:
        raise SystemExit(f"{a.capture} is a pair's, and each camera has a curve of its own: ask for {a.capture / 'a'}, then for {a.capture / 'b'}")
    try:
        curve = find(cap, r)
    except ValueError as e:
        raise SystemExit(f"{a.capture}: {e}")
    print(json.dumps(r, indent=1))
    if curve is None:
        raise SystemExit("a screen's curve tells the frames kept back as well: nothing written")
    if r["light_off_by_pair"] > 0.05:
        print("! the light found differs from pair to pair by more than 5 %: the phone may bend its curve to each picture, or the flash is not as long as told")
    f = (a.to or a.capture / "calibration") / NAME
    f.write_text(json.dumps({"schema": "easyscanner.camera_curve.v1", **r, "light": np.round(curve.table, 6).tolist()}))
    print(f)


if __name__ == "__main__":
    main()
