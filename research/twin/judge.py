"""What a room's twin had to say on a walk, and how right it was, from what the host wrote down.

  python judge.py boardless.jsonl [more of them] [--reference REFERENCE.npz] [--from S] [--until S] [--profile FILE.json]

The lines are the host's log of a run with --twin (../../android/twin/README.md); of the first file all is told, of each other one how it
differs: the same walk without the twin, or with --twin-helps. REFERENCE has ts (ns), R, T (board to camera, mm) and ok, as walk_alone.py
beside boardless has it: a better way of the same film, in the board's frame.

What the laser's own plane has wrong is the same in every frame at the same place of the line. So the walk's middle of it, piece by piece,
is told for itself and taken off before the pose is judged; --profile writes it down.
"""

import argparse
import json
from pathlib import Path

import numpy as np

STEP_S = 20
FEW = 50  # frames that must have a piece of the line for its own part to be told


def read(file, lo, hi):
    rows = [json.loads(x) for x in Path(file).read_text(encoding="utf8").splitlines()]
    return [r for r in rows if "ts_ns" in r and lo <= r["t_s"] < hi]


def centres(R, T):
    return -np.einsum("nji,nj->ni", R, T)


def percents(x, *q):
    return np.percentile(x, q) if len(x) else np.full(len(q), np.nan)


def points(rows):
    """Of the points looked for: what the twin hides against what was not found."""
    p = [r["twin"] for r in rows if r.get("twin")]
    if not p:
        return {}
    s = {k: sum(q[k] for q in p) for k in ("looked", "not_found", "hidden", "hidden_found", "before", "left_out")}
    ms = np.array([q["ms"] for q in p])
    print(f"points: asked in {len(p)} frames, {percents(ms, 50)[0]:.2f} ms at the median, {percents(ms, 95)[0]:.2f} in 95 of 100")
    print(f"  looked for {s['looked'] / len(p):.0f} a frame, not found {100 * s['not_found'] / s['looked']:.1f} %; of all known ones in the picture {s['left_out'] / len(p):.1f} hidden")
    if s["hidden"]:
        there = s["looked"] - s["hidden"]
        gone = s["hidden"] - s["hidden_found"]
        print(f"  hidden by the twin {100 * s['hidden'] / s['looked']:.2f} %: of these {100 * gone / s['hidden']:.1f} % were not found; of all others {100 * (s['not_found'] - gone) / there:.1f} %")
        print(f"  of all that were not found the twin says why in {100 * gone / s['not_found']:.1f} %; before every surface it knows: {100 * s['before'] / s['looked']:.1f} %")
    return s


def line(rows, profile=None):
    """The laser's line against the twin. -> its own part, piece by piece, 1/m"""
    l = [r["twin_line"] for r in rows if r.get("twin_line")]
    if not l:
        return None
    A = np.array([[np.nan if a is None else a for a in q["along"]] for q in l])
    ms = np.array([q["ms"] for q in l])
    print(f"laser's line: in {len(l)} frames, {percents(ms, 50)[0]:.2f} ms at the median, {percents(ms, 95)[0]:.2f} in 95 of 100; a surface on {100 * sum(q['seen'] for q in l) / max(1, sum(q['points'] for q in l)):.1f} % of the rays")
    n = np.isfinite(A).sum(0)
    own = np.array([np.nanmedian(a) if k > FEW else np.nan for a, k in zip(A.T, n)])
    print("  by pieces of the picture, the laser nearer than the twin by, mm at 1 m: " + " ".join("-" if np.isnan(v) else f"{1000 * v:.1f}" for v in own))
    left = [np.median(a[np.isfinite(a)]) for a in A - own if np.isfinite(a).any()]
    print(f"  a frame's own middle once that is off: {1000 * percents(np.abs(left), 50)[0]:.1f} mm at 1 m at the median")
    return own


def walls(rows, ref):
    """What the walls the line runs over say of the pose, against what the reference says of it. -> (what is true, what is said), mm"""
    t, mm, said, true = [], [], [], []
    at = {int(x): i for i, x in enumerate(ref["ts"])} if ref else {}
    for r in rows:
        if not r.get("twin_line") or r.get("r") is None:
            continue
        w = [w for w in r["twin_line"]["walls"][:1] if w["points"] >= 40 and w["spread_mm"] < 15]
        if not w:
            continue
        t.append(r["t_s"]), mm.append(w[0]["mm"])
        i = at.get(r["ts_ns"])
        if i is not None and ref["ok"][i]:
            c = centres(np.array([r["r"], ref["R"][i]], float), np.array([r["t"], ref["T"][i]], float))
            said.append(w[0]["mm"]), true.append(float((c[1] - c[0]) @ w[0]["normal"]))
    t, mm = np.array(t), np.array(mm)
    if not len(t):
        return np.zeros((0, 2))
    print(f"walls: the first one of {len(t)} frames is off by {np.median(mm):.1f} mm at the median, |{np.median(np.abs(mm)):.1f}|, 90 % within {percents(np.abs(mm), 90)[0]:.1f}")
    print("  by time: " + "  ".join(f"{a}: {np.median(mm[m]):.0f}" for a in range(0, int(t.max()) + 1, STEP_S) if (m := (t >= a) & (t < a + STEP_S)).sum() > 10))
    x, y = np.array(true), np.array(said)
    if len(said) > 50:
        print(f"  against the reference, in {len(x)} frames: the pose is off along the wall's normal by |{np.median(np.abs(x)):.1f}| mm; the wall says so with a correlation of {np.corrcoef(x, y)[0, 1]:.2f}")
        print(f"  were the camera moved as the wall says: |{np.median(np.abs(x - y)):.1f}| mm, 90 % {percents(np.abs(x), 90)[0]:.1f} to {percents(np.abs(x - y), 90)[0]:.1f}")
    return np.c_[x, y]


def way(rows, ref):
    told = [r for r in rows if r.get("r") is not None]
    o = dict(frames=len(rows), told=len(told), lost=sum(r["pose"] == "lost" for r in rows), ms=percents([r["ms"] for r in rows], 50, 95),
             looked=float(np.mean([r["looked"] for r in told])), points=float(np.mean([r["points"] for r in told])))
    if "cpu" in rows[0]:
        o["cpu"] = percents([r["cpu"] for r in rows], 50, 95)
    if ref:
        at = {int(x): i for i, x in enumerate(ref["ts"])}
        k = [(j, at[r["ts_ns"]]) for j, r in enumerate(told) if r["pose"] != "board" and r["ts_ns"] in at and ref["ok"][at[r["ts_ns"]]]]
        if k:
            j, i = np.array(k).T
            C = centres(np.array([told[a]["r"] for a in j], float), np.array([told[a]["t"] for a in j], float))
            o["mm"] = percents(np.linalg.norm(C - centres(ref["R"][i], ref["T"][i]), axis=1), 50, 90)
    return o


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--reference")
    p.add_argument("--from", type=float, default=0, dest="lo")
    p.add_argument("--until", type=float, default=1e9)
    p.add_argument("--profile")
    a = p.parse_args()
    ref = dict(np.load(a.reference)) if a.reference else None
    runs = [read(f, a.lo, a.until) for f in a.runs]
    points(runs[0])
    own = line(runs[0])
    if own is not None:
        walls(runs[0], ref)
        if a.profile:
            Path(a.profile).write_text(json.dumps([None if np.isnan(v) else round(float(v), 6) for v in own]))
    f = lambda x: " / ".join(f"{v:.1f}" for v in x)  # noqa: E731
    for file, rows in zip(a.runs, runs):
        o = way(rows, ref)
        same = [(r.get("r"), r.get("t")) for r in rows] == [(r.get("r"), r.get("t")) for r in runs[0]]
        print(f"{Path(file).stem}: {o['told']} poses in {o['frames']} frames, {o['lost']} lost; {o['ms'][0]:.1f} ms, {o['ms'][1]:.1f} in 95 of 100" + (f", of the processor {f(o['cpu'])}" if "cpu" in o else "")
              + f"; looked for {o['looked']:.0f}, agreed {o['points']:.0f}" + (f"; {f(o['mm'])} mm from the reference (50 / 90 %)" if "mm" in o else "") + ("" if rows is runs[0] else "; every pose the same to the last bit" if same else "; other poses"))


if __name__ == "__main__":
    main()
