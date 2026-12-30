"""What a room's twin had to say on a walk, and how right it was, from what the host wrote down.

  python judge.py boardless.jsonl [more of them] [--reference REFERENCE.npz] [--over MM] [--from S] [--until S] [--profile FILE.json]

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
ALIKE = 0.9  # cosine: walls that lie the same way
NEAR = 1300  # mm: farther off a pixel of the laser's line is worth centimetres
THING = 150  # mm: what is so far before a wall is a thing the room does not have, and no slip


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
        w = first_wall(r)
        if not w:
            continue
        t.append(r["t_s"]), mm.append(w["mm"])
        i = at.get(r["ts_ns"])
        if i is not None and ref["ok"][i]:
            c = centres(np.array([r["r"], ref["R"][i]], float), np.array([r["t"], ref["T"][i]], float))
            said.append(w["mm"]), true.append(float((c[1] - c[0]) @ w["normal"]))
    t, mm = np.array(t), np.array(mm)
    if not len(t):
        return np.zeros((0, 2))
    print(f"walls: the first one of {len(t)} frames, where it is nearer than {NEAR / 1000:.1f} m and less than {THING} mm off, is off by {np.median(mm):.1f} mm at the median, |{np.median(np.abs(mm)):.1f}|, 90 % within {percents(np.abs(mm), 90)[0]:.1f}")
    print("  by time: " + "  ".join(f"{a}: {np.median(mm[m]):.0f}" for a in range(0, int(t.max()) + 1, STEP_S) if (m := (t >= a) & (t < a + STEP_S)).sum() > 10))
    x, y = np.array(true), np.array(said)
    if len(said) > 50:
        print(f"  against the reference, in {len(x)} frames: the pose is off along the wall's normal by |{np.median(np.abs(x)):.1f}| mm; the wall says so with a correlation of {np.corrcoef(x, y)[0, 1]:.2f}")
        print(f"  were the camera moved as the wall says: |{np.median(np.abs(x - y)):.1f}| mm, 90 % {percents(np.abs(x), 90)[0]:.1f} to {percents(np.abs(x - y), 90)[0]:.1f}")
    return np.c_[x, y]


def first_wall(r):
    """The wall most of a frame's line is on, where it is one."""
    w = (r.get("twin_line") or {}).get("walls") or [None]
    return w[0] if w[0] and w[0]["points"] >= 25 and w[0]["spread_mm"] < 20 and w[0].get("far_mm", 0) < NEAR and abs(w[0]["mm"]) < THING else None


def alarm(rows, ref, over, least=4):
    """Told of a slip: the middle of what a wall said within a second, over so many mm. -> [from, to, s, mm said, mm truly across it]"""
    at = {int(x): i for i, x in enumerate(ref["ts"])} if ref else {}
    o = []
    for r in rows:
        w, i = first_wall(r), at.get(r["ts_ns"])
        if w is None:
            continue
        true = np.nan
        if r.get("r") is not None and i is not None and ref["ok"][i]:
            c = centres(np.array([r["r"], ref["R"][i]], float), np.array([r["t"], ref["T"][i]], float))
            true = float((c[1] - c[0]) @ w["normal"])
        o.append((r["t_s"], w["mm"], true, *w["normal"]))
    if not o:
        return []
    o = np.array(o)
    said = np.full(len(o), np.nan)
    for i, a in enumerate(o):
        m = (o[:, 0] > a[0] - 1) & (o[:, 0] <= a[0]) & (o[:, 3:] @ a[3:] > ALIKE)
        if m.sum() >= least:
            said[i] = np.median(o[m, 1])
    on, known = np.abs(said) > over, np.isfinite(said) & np.isfinite(o[:, 2])
    out = [[float(k[0, 0]), float(k[-1, 0]), float(np.median(k[:, 1])), float(np.nanmedian(k[:, 2])) if np.isfinite(k[:, 2]).any() else float("nan")]
           for k in np.split(np.c_[o[on, 0], said[on], o[on, 2]], np.flatnonzero(np.diff(o[on, 0]) > 2) + 1) if len(k)]
    print(f"alarm, over {over:.0f} mm by the middle of a second: {len(out)} times")
    if ref:
        off, well = known & (np.abs(o[:, 2]) > over), known & (np.abs(o[:, 2]) < over / 2)
        share = lambda m: f"{100 * on[m].mean():.1f} % of {m.sum()}" if m.any() else "of none"  # noqa: E731
        print(f"  of the readings truly over {over:.0f} mm off told {share(off)}; of those under {over / 2:.0f} told all the same {share(well)}")
    print("  " + "  ".join(f"{a:.1f} to {b:.1f} s: {c:.0f}" + (f" (truly {d:.0f})" if np.isfinite(d) else "") for a, b, c, d in out[:20]))
    return out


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
    p.add_argument("--over", type=float, default=30, help="mm across a wall that are told as a slip")
    a = p.parse_args()
    ref = dict(np.load(a.reference)) if a.reference else None
    runs = [read(f, a.lo, a.until) for f in a.runs]
    points(runs[0])
    own = line(runs[0])
    if own is not None:
        walls(runs[0], ref)
        alarm(runs[0], ref, a.over)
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
