"""A walk's way (walk.py) against other poses of the same film.

  python walk_check.py WAY.npz --splat WORK --base TS_NS --board CORNERS.pkl --cache CACHE --calibration FOLDER [--plot FILE.png]

`--splat` is a work folder of ../splat: the camera of every frame it was trained on. They are laid on the way once by all frames
(a turn, a shift and a size: what no two solutions share) and once by the first 20 s alone, so that what grows later is drift.
`--board`: the board seen again on the way, never told to the tracker, says where the camera really was.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from cache import open_cache
from geom import Camera, log
from reference import adjust, look


def centres(R, t):
    return -np.einsum("nji,nj->ni", R, t)


def laid(a, b, size=True):
    """(s, A, b0) that lay the points `a` on `b`: s A a + b0. Those that do not fit weigh little."""
    w = np.ones(len(a))
    for _ in range(30):
        ma, mb = np.average(a, 0, w), np.average(b, 0, w)
        U, S, V = np.linalg.svd(((b - mb) * w[:, None]).T @ (a - ma))
        D = np.diag([1, 1, np.linalg.det(U @ V)])
        A = U @ D @ V
        s = np.trace(np.diag(S) @ D) / (w * ((a - ma) ** 2).sum(1)).sum() if size else 1.0
        b0 = mb - s * A @ ma
        e = np.linalg.norm(s * a @ A.T + b0 - b, axis=1)
        w = 1 / (1 + (e / max(1.5 * np.median(e), 1e-9)) ** 2)
    return s, A, b0


def degrees(A):
    return np.degrees([np.linalg.norm(log(x)) for x in A])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("way")
    p.add_argument("--splat", required=True)
    p.add_argument("--board", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--out")
    a = p.parse_args()
    z = dict(np.load(a.way))
    t, ts, told, by = z["t"], z["ts"], np.isfinite(z["T"][:, 0]), z["how"] == "board"
    end = t[by].max()
    alone = t > end
    C = np.full((len(t), 3), np.nan)
    C[told] = centres(z["R"][told], z["T"][told])
    step = np.linalg.norm(np.diff(C[told & alone], axis=0), axis=1)
    print(f"the board to {end:.1f} s, then {alone.sum()} frames in {t[-1] - end:.0f} s, {100 * np.mean(~told[alone]):.1f} % without a pose; {step[step < 100].sum() / 1000:.1f} m of way, {(step > 60).sum()} leaps over 60 mm; {np.median(z['ms'][alone]):.0f} ms a frame, 99 % {np.percentile(z['ms'][alone], 99):.0f}")

    # the board, seen again: its own pose of the camera
    seq = open_cache(a.cache)
    c = json.loads((Path(a.calibration) / "boardless.json").read_text(encoding="utf8"))["camera"]
    cam = Camera(np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]]), np.array(c["dist"]), seq.cam.w, seq.cam.h)
    seen = [r for r in look(seq, keep=a.board) if r[1] > t[by].min()]
    known = adjust(seen, seq.board, cam, log=lambda *_: None, hold=True)
    at = {int(x): i for i, x in enumerate(ts)}
    rows = []
    for x, tt, R, T, n in zip(known["ts"], known["t"], known["R"], known["T"], known["nin"]):
        i = at.get(int(x))
        if i is not None and tt > end + 1 and told[i] and n >= 12:
            rows.append((tt, np.linalg.norm(C[i] - centres(R[None], T[None])[0]), degrees([z["R"][i] @ R.T])[0], np.linalg.norm(centres(R[None], T[None])[0])))
    rows = np.array(rows).reshape(-1, 4)
    for lo, hi in ((end + 1, 190), (190, 1e9)):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if m.any():
            print(f"the board again at {rows[m, 0].min():.1f} to {rows[m, 0].max():.1f} s, {m.sum()} frames: the way is off by {np.median(rows[m, 1]):.0f} mm, {np.median(rows[m, 2]):.2f} deg at the median")

    s = np.load(Path(a.splat) / "scene.npz")
    when = {q[0]: q[1] for q in json.loads((Path(a.splat) / "picked2.json").read_text())}
    ks = np.array([(at.get(when[str(n)], -1)) for n in s["names"]])
    ok = ks >= 0
    ks, Rs, Cs = ks[ok], s["R"][ok], 1000 * centres(s["R"], s["t"])[ok]
    both = told[ks]
    print(f"the splat has {len(ks)} frames of these; {both.sum()} have a pose here")
    ks, Rs, Cs = ks[both], Rs[both], Cs[both]
    tt = t[ks]
    out = dict(t=tt, ts=ts[ks], C=C[ks], known=rows)
    for name, m, size in (("by all, with a size", np.ones(len(ks), bool), True), ("by all", np.ones(len(ks), bool), False), ("by the first 20 s", tt < tt.min() + 20, False)):
        k, A, b = laid(Cs[m], C[ks][m], size)
        e = np.linalg.norm(k * Cs @ A.T + b - C[ks], axis=1)
        turn = degrees(z["R"][ks] @ (Rs @ A.T).transpose(0, 2, 1))
        q = lambda v: " / ".join(f"{x:.4g}" for x in np.percentile(v, [50, 90, 100]).round(2))  # noqa: E731
        print(f"laid {name} (size {k:.4f}): off by {q(e)} mm, {q(turn)} deg at 50 / 90 / 100 %; within 20 mm {100 * np.mean(e < 20):.0f} %, 50 mm {100 * np.mean(e < 50):.0f} %")
        out |= {name: e, name + " deg": turn, name + " C": k * Cs @ A.T + b}
    e = out["by the first 20 s"]
    print("drift by time, mm:", "  ".join(f"{lo - tt.min():.0f}-{lo - tt.min() + 30:.0f} s: {np.median(e[(tt >= lo) & (tt < lo + 30)]):.0f}" for lo in np.arange(tt.min(), tt.max(), 30) if ((tt >= lo) & (tt < lo + 30)).any()))
    if a.out:
        np.savez(a.out, **out)


if __name__ == "__main__":
    main()
