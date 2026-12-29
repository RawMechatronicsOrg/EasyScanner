"""How far the pose goes without the board.

  python evaluate.py CAPTURE [--blind-from 8] [--out DIR] [--no-gyro] [--no-accelerometer] [--no-shutter] [--set search_px=20 ...]

The board's place in the picture is painted out for the tracker all along; until --blind-from seconds it
is given the board's poses, to map the scene by, and after that nothing. The error is what a scan would
feel: how far a point of the working volume (over the board, 100 mm high) would be put from its place,
the worst of 27 points, against the board's pose of the same frame, or the truth of a synthetic one.
"""

import argparse
import itertools
import json
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import lens
import sequence
from board import BoardPose
from geom import STILL, Motion, centre, volume, volume_error
from gyro import Gyro
from inertia import Accelerometer
from tracker import BOARD, LOST, MAP, Options, Tracker

HEIGHT = 100.0


def look(seq):
    """The board's corners in every frame: [(t, readout, (X, px) or None)]."""
    local = threading.local()

    def one(f):
        # a detector of its own for each thread
        if not hasattr(local, "bp"):
            local.bp = BoardPose(seq.cam, seq.board)
        return f.t, f.readout, local.bp.corners(f.grey)

    with ThreadPoolExecutor(8) as ex:
        # some at a time: a long film does not fit the memory
        frames, done = seq.frames(), []
        while part := list(itertools.islice(frames, 64)):
            done += ex.map(one, part)
    return done


def reference(seq, use_shutter=True, found=None):
    """The board's pose of every frame through the rolling shutter: [(pose, rms, corners, motion) or None], and the calibrated gyroscope's fit."""
    bp = BoardPose(seq.cam, seq.board)
    found = found or look(seq)
    first = [bp.solve(c) for _, _, c in found]
    t = np.array([f[0] for f in found])

    def velocity(poses, i):
        a, b = max(0, i - 2), min(len(poses) - 1, i + 2)
        while a < i and poses[a] is None:
            a += 1
        while b > i and poses[b] is None:
            b -= 1
        if a == b or poses[a] is None or poses[b] is None:
            return np.zeros(3)
        return poses[i][0][0] @ (centre(poses[b][0]) - centre(poses[a][0])) / (t[b] - t[a])

    def through(poses, gyro):
        out = []
        for i, (ti, ro, c) in enumerate(found):
            if poses[i] is None:
                out.append(None)
                continue
            w = gyro.rate(ti) if use_shutter and gyro else None
            m = STILL if w is None else Motion(w, velocity(poses, i), ro)
            s = bp.solve(c, m, near=poses[i][0])
            out.append((*s, m) if s else None)
        return out

    return bp, t, first, through


def run(seq, blind_from=8.0, opt=None, log=lambda *_: None, found=None, see_board=False, use_acc=True):
    opt = opt or Options()
    bp, t, first, through = reference(seq, opt.use_shutter, found)
    gyro, fit, ref = None, None, first
    if len(seq.gyro) > 10:
        gyro = Gyro(seq.gyro)
        # the shutter bends the board's poses with the camera's turn, which moves the delay found by ten
        # milliseconds; poses through the shutter need the gyroscope: each a few times from the other
        for _ in range(4):
            early = [(ti, r[0][0]) for ti, r in zip(t, ref) if r and ti < t[0] + blind_from]
            fit = gyro.calibrate([a for a, _ in early], [b for _, b in early]) if early else None
            ref = through(ref, gyro if fit else None)
            if not fit or not opt.use_shutter:
                break
    acc, fit_acc = None, None
    if fit and use_acc and seq.acc is not None:
        early = [(ti, *r[0]) for ti, r in zip(t, ref) if r and ti < t[0] + blind_from]
        acc = Accelerometer(seq.acc)
        fit_acc = acc.calibrate(gyro, *(np.array(a) for a in zip(*early)))
    log(f"board in {sum(r is not None for r in ref)} of {len(ref)} frames; gyro " + (f"{fit:.3f} deg rms, {1000 * gyro.offset:+.1f} ms" if fit else "not calibrated")
        + (f"; accelerometer {fit_acc:.2f} mm, {1000 * acc.offset:+.0f} ms" if fit_acc else "; no accelerometer"))
    tr = Tracker(seq.cam, gyro if fit else None, opt, acc if fit_acc else None)
    probes = volume(seq.board, HEIGHT)
    rows = []
    for f in seq.frames():
        r = ref[f.i]
        blind = f.t >= t[0] + blind_from
        at = r[0] if r else tr.pose
        blocked = bp.mask(at) if at is not None and not see_board else None
        given = (r[0], r[3]) if r and not blind else None
        if not blind and given is None and tr.pose is None:
            continue
        o = tr.step(f, given, blocked)
        true = seq.truth[f.i] if seq.truth else (r[0] if r else None)
        e = float(volume_error(o.pose, true, probes).max()) if o.pose is not None and true is not None else np.nan
        eb = float(volume_error(r[0], true, probes).max()) if r and seq.truth else np.nan
        rows.append((f.i, f.t - t[0], o.how, o.points, o.rms, e, o.ms, o.expected_px, eb, r[1] if r else np.nan))
    return rows, dict(gyro_rms_deg=fit, gyro_offset_ms=1000 * gyro.offset if fit else None, mapped=int(tr.known().sum()), keyframes=len(tr.keyframes)), tr


def summary(rows, blind_from):
    b = [r for r in rows if r[1] >= blind_from]
    e = np.array([r[5] for r in b])
    lost = np.mean([r[2] == LOST for r in b]) if b else 1.0
    ok = np.isfinite(e)
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")  # noqa: E731
    out = dict(frames=len(b), lost=float(lost), median=q(e[ok], 50), p95=q(e[ok], 95), worst=q(e[ok], 100), judged=float(ok.mean()) if len(b) else 0.0)
    tail = np.array([r[5] for r in b if r[1] >= rows[-1][1] - 2])
    out["last_2s"] = q(tail[np.isfinite(tail)], 50)
    out["ms"] = q([r[6] for r in b], 50)
    out["points"] = q([r[3] for r in b if r[2] == MAP], 50)
    out["rms_px"] = q([r[4] for r in b if r[2] == MAP], 50)
    out["expected_px"] = q([r[7] for r in b if r[2] == MAP], 50)
    # the board gone for a second and back: what the way without it cost, read as it comes back
    t, has = np.array([r[1] for r in b]), np.array([np.isfinite(r[9]) for r in b])
    back = [i for i in range(1, len(b)) if has[i] and not has[i - 1] and not has[(t > t[i] - 1) & (t < t[i])].any()]
    if back:
        i = back[-1]
        gone = t[i] - (t[:i][has[:i]][-1] if has[:i].any() else t[0])
        w = e[(t >= t[i]) & (t < t[i] + 0.5) & has]
        out["back_after_s"], out["back_mm"] = float(gone), q(w[np.isfinite(w)], 50)
    ref = np.array([r[8] for r in rows])
    if np.isfinite(ref).any():
        out["board_median"], out["board_p95"] = q(ref[np.isfinite(ref)], 50), q(ref[np.isfinite(ref)], 95)
    return out


def options(pairs):
    o = Options()
    for p in pairs or []:
        k, _, v = p.partition("=")
        cur = getattr(o, k)
        setattr(o, k, v == "true" if isinstance(cur, bool) else type(cur)(float(v)))
    return o


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", nargs="+")
    p.add_argument("--blind-from", type=float, default=8)
    p.add_argument("--out")
    p.add_argument("--no-gyro", action="store_true")
    p.add_argument("--no-accelerometer", action="store_true")
    p.add_argument("--see-board", action="store_true", help="the board is not painted out: its print is texture like any other")
    p.add_argument("--no-shutter", action="store_true")
    p.add_argument("--lens", choices=["phone", "fit"], default="phone", help="the phone's own calibration, or one from these recordings' board")
    p.add_argument("--set", nargs="*", help="Options of the tracker")
    a = p.parse_args()
    opt = options(a.set)
    opt.use_gyro, opt.use_shutter = not a.no_gyro, not a.no_shutter
    seqs = [sequence.load(c) for c in a.capture]
    corners = [look(s) for s in seqs]
    if a.lens == "fit":
        # one lens for all: they were filmed at one focus and one size
        if len({(s.cam.w, s.cam.h) for s in seqs}) > 1:
            raise SystemExit("--lens fit: the recordings are of different sizes")
        got = lens.fit(seqs[0].cam, [c for f in corners for _, _, c in f if c])
        if got is None:
            raise SystemExit("--lens fit: too few views of the board")
        cam, rms, n = got
        old = seqs[0].cam
        print(f"lens from {n} views: {rms:.2f} px rms; f {old.f:.1f} -> {cam.f:.1f}, centre {old.K[:2, 2].round(1)} -> {cam.K[:2, 2].round(1)}, k {old.dist[:2].round(3)} -> {cam.dist[:2].round(3)}", file=sys.stderr)
        for s in seqs:
            s.cam = cam
    # each take on a process of its own
    with ProcessPoolExecutor(min(6, len(seqs))) as ex:
        jobs = [ex.submit(one, c, s.cam, f, a.blind_from, opt, a.out, a.see_board, not a.no_accelerometer) for c, s, f in zip(a.capture, seqs, corners)]
        for j in jobs:
            print(j.result(), flush=True)


def one(capture, cam, found, blind_from, opt, out, see_board=False, use_acc=True):
    """One recording's line, and its files in `out`."""
    cv2.setNumThreads(2)
    seq = sequence.load(capture)
    seq.cam = cam
    said = []
    t0 = time.time()
    rows, info, _ = run(seq, blind_from, opt, log=said.append, found=found, see_board=see_board, use_acc=use_acc)
    s = summary(rows, blind_from)
    if out:
        d = Path(out) / seq.name
        d.mkdir(parents=True, exist_ok=True)
        head = "frame,t_s,how,points,rms_px,error_mm,ms,expected_px,board_error_mm,board_rms_px"
        (d / "frames.csv").write_text(head + "\n" + "\n".join(",".join(str(x) for x in r) for r in rows) + "\n")
        (d / "summary.json").write_text(json.dumps({**s, **info, "blind_from": blind_from, "options": vars(opt)}, indent=2, default=float))
    take = Path(capture) / "take.json"
    name = f"{json.loads(take.read_text())['take']} ({seq.name})" if take.is_file() else seq.name
    if not np.isfinite(s["median"]):
        return f"{name}: no pose to judge ({'; '.join(said)})"
    return (
        f"{name}: error {s['median']:.2f} mm, 95 % within {s['p95']:.2f}, worst {s['worst']:.2f}; lost {100 * s['lost']:.0f} %"
        + (f"; back after {s['back_after_s']:.0f} s {s['back_mm']:.2f} mm off" if "back_mm" in s else "")
        + (f"; the board itself {s['board_median']:.2f}, 95 % {s['board_p95']:.2f}" if "board_median" in s else "")
        + f"\n    {'; '.join(said)}; {s['points']:.0f} points, fit {s['rms_px']:.2f} px, expected within {s['expected_px']:.1f} px, {s['ms']:.0f} ms a frame, {time.time() - t0:.0f} s in all"
    )


if __name__ == "__main__":
    main()
