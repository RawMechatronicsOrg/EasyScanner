"""A tracker on a strobed film with the board hidden from it, against the board's best poses.

  python judge.py CACHE REFERENCE.npz --phone OTHER_CACHE OTHER.npz [--trials 18,60,100] [--given 8] [--blind 40] [--hide none|print|share=0.7] [--tracker tracker|native]

CACHE is a folder of cache.py, REFERENCE a file of reference.py. A trial gives the tracker the board's poses
for `--given` seconds from its start, then nothing but pictures and the inertial sensors for `--blind` seconds,
or until somebody turns the board: what stands about it and what stands on it are then two scenes.
It knows what a scanner would: with `--phone` the lens and how the sensors sit are those of another film of the same
phone, and the board's poses are fitted to the given seconds alone. Without, all of it comes from the whole film's
reference, the blind part's too: kinder than life by a tenth of the frames, for comparing trackers only.
What is hidden is noise to it, new in every frame so that its edge is no feature, and it is told where: `print` the whole printed area but for the thing that
stands on it, `share=0.7` that share of the print's squares, `none` nothing (the print is texture, and its
geometry is not told). The error is what a scanned point would be off: the worst of 27 points over the board.
"""

import argparse
import importlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# many trials run beside each other, each on one core
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

from cache import open_cache
from geom import STILL, project, volume, volume_error
from gyro import Gyro
from inertia import Accelerometer
from reference import adjust, camera, look

HEIGHT = 100.0
LIMIT = 1.2  # mm: the scan gate's


class Hider:
    def __init__(self, cam, board, how):
        self.cam, self.how = cam, how
        n = board.square_mm
        cells = [(x, y) for y in range(board.squares_y) for x in range(board.squares_x)]
        share = 1.0 if how == "print" else float(how.split("=")[1])
        pick = np.random.default_rng(5).permutation(len(cells))[: int(round(share * len(cells)))]
        side = np.linspace(0, 1, 5)
        ring = np.array([(a, 0) for a in side[:-1]] + [(1, a) for a in side[:-1]] + [(1 - a, 1) for a in side[:-1]] + [(0, 1 - a) for a in side[:-1]])
        self.cells = [np.c_[(ring + cells[k]) * n, np.zeros(len(ring))] for k in pick]

    def __call__(self, pose, thing):
        """255 where the picture is hidden."""
        m = np.zeros((self.cam.h, self.cam.w), np.uint8)
        for c in self.cells:
            if ((c @ pose[0].T + pose[1])[:, 2] < 30).any():
                continue
            px = project(self.cam, pose, c, STILL)
            if (px > -1e5).all():
                cv2.fillPoly(m, [np.round(px).astype(np.int32)], 255)
        m = cv2.dilate(m, np.ones((9, 9), np.uint8))
        m[thing > 0] = 0
        return m


def gyroscope(seq, ref, span=None):
    """Its axes and delay from the board's poses (a phone's own, found once), as `Gyro`."""
    g = Gyro(seq.gyro)
    m = np.ones(len(ref["t"]), bool) if span is None else (ref["t"] >= span[0]) & (ref["t"] < span[1])
    rms = g.calibrate(ref["t"][m], ref["R"][m])
    return g, rms


def accelerometer(seq, ref, g):
    """Its axes, place in the phone and delay from the board's poses (a phone's own too), as `Accelerometer`."""
    a = Accelerometer(seq.acc)
    return a, a.calibrate(g, ref["t"], ref["R"], ref["T"])


def board_turned(ref, g, gap=0.25, deg=1.0):
    """The times at which the board turned as the camera, by its gyroscope, did not: a hand moved it."""
    t = ref["t"]
    b = np.clip(np.searchsorted(t, t + gap), 0, len(t) - 1)
    ok = (np.abs(t[b] - t - gap) < 0.05) & (t > g.s[2, 0]) & (t[b] < g.s[-2, 0])
    by_board = ref["R"][b[ok]] @ ref["R"][ok].transpose(0, 2, 1)
    apart = np.einsum("nij,nij->n", g.turn(t[ok], t[b[ok]]), by_board)
    return t[ok][np.arccos(np.clip((apart - 1) / 2, -1, 1)) > np.radians(deg)]


def in_world_of(ref, known):
    """`ref`'s poses told in the world of `known`, an earlier fit of the same film: each lays its corners on the
    drawing by the ones it saw, which is a millimetre apart."""
    _, i, j = np.intersect1d(ref["ts"], known["ts"], return_indices=True)
    Rt, tt, Rg, tg = ref["R"][i], ref["T"][i], known["R"][j], known["T"][j]
    U, _, V = np.linalg.svd(np.einsum("nki,nkj->ij", Rg, Rt))
    A = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    # where the volume's middle goes: the turn's error does not reach it
    m = np.array([180.0, 225, -50])
    b = np.median(np.einsum("nki,nk->ni", Rg, Rt @ m + tt - tg), 0) - A @ m
    R = ref["R"] @ A.T
    return ref | dict(R=R, T=ref["T"] - R @ b)


def trial(a):
    cache, reference, phone, corners, start, given_s, until, how, name, sets, out, gyro, acc = a
    cv2.setNumThreads(1)
    seq, ref = open_cache(cache), dict(np.load(reference))
    known = ref
    if phone:
        known = adjust(look(seq, start, start + given_s, corners), seq.board, camera(np.load(phone), seq.cam.w, seq.cam.h), log=lambda *_: None, hold=True)
        ref = in_world_of(ref, known)
    give = {int(ts): (R, T) for ts, R, T in zip(known["ts"], known["R"], known["T"])}
    cam = camera(known, seq.cam.w, seq.cam.h)
    at = {int(ts): k for k, ts in enumerate(ref["ts"])}
    g = Gyro(seq.gyro, *gyro)
    mod = importlib.import_module(name)
    opt = mod.Options()
    for k, v in sets.items():
        cur = getattr(opt, k)
        setattr(opt, k, v == "true" if isinstance(cur, bool) else type(cur)(float(v)))
    tr = mod.Tracker(cam, g, opt, Accelerometer(seq.acc, *acc) if acc else None)
    hide = None if how == "none" else Hider(cam, seq.board, how)
    probes, rows, last, poses = volume(seq.board, HEIGHT), [], None, []
    rng = np.random.default_rng(1)
    noise = np.clip(110 + 55 * cv2.resize(rng.standard_normal((220 + cam.h // 3, 220 + cam.w // 3)), (cam.w + 200, cam.h + 200)) + 25 * rng.standard_normal((cam.h + 200, cam.w + 200)), 0, 255).astype(np.uint8)
    for f in seq.frames(start, until):
        if not f.lit:
            continue
        k = at.get(f.ts_ns)
        true = (ref["R"][k], ref["T"][k]) if k is not None else None
        blind = f.t >= start + given_s
        if hide:
            if true:
                last = hide(true, f.thing)
            else:
                # no pose to tell where the board is: where it was before and will be after, and about that
                n = int(np.searchsorted(ref["t"], f.t))
                last = np.maximum(*(hide((ref["R"][m], ref["T"][m]), f.thing) for m in (max(n - 1, 0), min(n, len(ref["t"]) - 1))))
                last = cv2.dilate(last, np.ones((61, 61), np.uint8))
            f.grey = np.where(last > 0, noise[rng.integers(200) :, rng.integers(200) :][: cam.h, : cam.w], f.grey)
        board = give.get(f.ts_ns)
        o = tr.step(f, (board, STILL) if board and not blind else None, last)
        if o.pose is None or true is None:
            e, turn = np.nan, np.nan
        else:
            e = float(volume_error(o.pose, true, probes).max())
            turn = float(np.degrees(np.linalg.norm(cv2.Rodrigues(o.pose[0] @ true[0].T)[0])))
        if blind and o.pose is not None:
            poses.append((f.ts_ns, *o.pose))
        rows.append((f.i, f.t - start, blind, true is not None, o.how, o.points, o.rms, e, turn, o.ms, o.expected_px, o.sure_mm, o.found, o.wide))
    if out:
        d = Path(out)
        d.mkdir(parents=True, exist_ok=True)
        head = "frame,t_s,blind,judged,how,points,rms_px,error_mm,turn_deg,ms,expected_px,sure_mm,found,wide"
        stem = f"{Path(cache).name}-{start:g}-{how.replace('=', '')}-{name}"
        (d / f"{stem}.csv").write_text(head + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
        np.savez(d / f"{stem}.npz", **{k: np.array([q[i] for q in poses]) for i, k in enumerate(("ts", "R", "T"))})
    return summary(rows) | dict(film=Path(cache).name, start=start)


def summary(rows):
    # where the reference has no pose there is no error to tell, but whether there was a pose is told by all
    every = [r[4] == "lost" for r in rows if r[2]]
    b = [r for r in rows if r[2] and r[3]]
    e = np.array([r[7] for r in b])
    ok = np.isfinite(e)
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")  # noqa: E731
    lost = ~ok
    return dict(
        frames=len(b), lost=float(lost.mean()) if len(b) else 1.0, blind=len(every), lost_of_all=float(np.mean(every)) if every else 1.0, good=float((e[ok] < LIMIT).sum() / max(len(b), 1)), median=q(e[ok], 50), p95=q(e[ok], 95),
        worst=q(e[ok], 100), end=q(e[-60:][ok[-60:]], 50), spells=int((np.diff(np.r_[0, lost.astype(int)]) == 1).sum()),
        points=q([r[5] for r in b if np.isfinite(r[7])], 50), rms_px=q([r[6] for r in b if np.isfinite(r[7])], 50), ms=q([r[9] for r in b], 50),
        expected_px=q([r[10] for r in b if np.isfinite(r[10])], 50),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache")
    p.add_argument("reference")
    p.add_argument("--trials", default="18,50,80,110,138,170,190")
    p.add_argument("--given", type=float, default=8)
    p.add_argument("--blind", type=float, default=30)
    p.add_argument("--hide", default="none")
    p.add_argument("--tracker", default="tracker")
    p.add_argument("--phone", nargs=2, metavar=("CACHE", "REFERENCE"), help="another film of the same phone and its reference: the lens and the sensors' calibration come from it")
    p.add_argument("--corners", help="the film's corners as reference.py --corners kept them, so that a trial need not look for them")
    p.add_argument("--no-accelerometer", action="store_true")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--out")
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    seq, ref = open_cache(a.cache), dict(np.load(a.reference))
    by, told = (open_cache(a.phone[0]), dict(np.load(a.phone[1]))) if a.phone else (seq, ref)
    g, rms = gyroscope(by, told)
    if rms is None:
        raise SystemExit("the gyroscope: the camera turned too little to calibrate it by")
    print(f"gyroscope {rms:.3f} deg, {1000 * g.offset:+.2f} ms, bias {np.degrees(g.bias).round(2)} deg/s")
    acc = None
    if by.acc is not None and seq.acc is not None and not a.no_accelerometer:
        x, mm = accelerometer(by, told, g)
        if mm is None:
            raise SystemExit("the accelerometer: too few seconds of the board's poses to calibrate it by")
        acc = x.axes, x.lever, x.offset
        print(f"accelerometer {mm:.3f} mm, {1000 * x.offset:+.2f} ms, {x.lever.round(1)} mm from the lens")
    turned = board_turned(ref, Gyro(seq.gyro, g.R, g.offset, g.bias))
    jobs = []
    for s in map(float, a.trials.split(",")):
        until = s + a.given + a.blind
        cut = turned[(turned > s) & (turned < until)]
        if len(cut):
            until = float(cut[0])
            print(f"the board is turned by hand at {until:.1f} s: the trial from {s:g} s ends there")
        jobs.append((a.cache, a.reference, a.phone and a.phone[1], a.corners, s, a.given, until, a.hide, a.tracker, dict(x.split("=", 1) for x in a.set), a.out, (g.R, g.offset, g.bias), acc))
    t0 = time.time()
    with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
        got = list(ex.map(trial, jobs))
    print(f"{a.tracker}, hidden: {a.hide}, {a.given:g} s of the board then {a.blind:g} s without; {time.time() - t0:.0f} s")
    print("film start frames  lost %  <1.2mm %  median   95 %  worst    end  lost times  points  rms px  ms  expected px  lost % of all, judged or not")
    for r in got:
        print(f"{r['film']:>5}{r['start']:5.0f}{r['frames']:7d}{100 * r['lost']:8.1f}{100 * r['good']:10.1f}{r['median']:8.2f}{r['p95']:7.2f}{r['worst']:7.1f}{r['end']:7.2f}{r['spells']:12d}{r['points']:8.0f}{r['rms_px']:8.2f}{r['ms']:4.0f}{r['expected_px']:8.1f}{100 * r['lost_of_all']:8.1f}")
    n = np.array([r["frames"] for r in got], float)
    if not n.sum():
        raise SystemExit("no frame to judge: the board is turned by hand before the blind part begins")
    print(f"  all{int(n.sum()):12d}{100 * np.average([r['lost'] for r in got], weights=n):8.1f}{100 * np.average([r['good'] for r in got], weights=n):10.1f}")
    if a.out:
        (Path(a.out) / f"{Path(a.cache).name}-{a.hide.replace('=', '')}-{a.tracker}.json").write_text(json.dumps(got, indent=1))


if __name__ == "__main__":
    main()
