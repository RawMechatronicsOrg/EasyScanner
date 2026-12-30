"""How well the camera's way was told on a walk with no board anywhere: against a reference of the same film.

  python walk_alone.py WAY REFERENCE.npz [--first S] [--json FILE]

WAY is the host's boardless.jsonl or an .npz with ts, how, R, T (nan where none was told) and perhaps part. REFERENCE has ts (ns), t (s), R, T
(world to camera, mm) and ok, whether that pose is to be trusted. The way's world is its own: it begins where the walk does. So it is laid on the
reference by a turn and a shift, and where that is said by a size too. A part of the way that was begun anew after a loss and later joined is moved
to the map as its line {"event": "joined"} says; one that never was is laid on the reference for itself.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from walk_check import centres, degrees, laid

LEVER = 1000.0  # mm: a pose is where the camera is and where what lies so far from it is seen
WENT = 300.0  # mm the camera must have gone for its way to tell a size
SPELL = 0.5  # s
ENOUGH = 30  # frames


def way_of(file):
    """A way by its frames: ts, how (board, map, joined: told in a part of its own and joined later, apart: never joined, lost), part, R, T; and
    `joins`: (the part, when it was joined, ns)."""
    joins = []
    if Path(file).suffix == ".npz":
        z = np.load(file)
        ts, how, R, T = z["ts"].astype(np.int64), z["how"].astype("<U6"), z["R"].astype(float), z["T"].astype(float)
        part = z["part"].astype(int) if "part" in z else np.zeros(len(ts), int)
    else:
        rows = []
        for line in Path(file).read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            if r.get("event") == "joined":
                A, b = np.array(r["r"], float), np.array(r["t"], float)
                joins.append((int(r["part"]), rows[-1][0] if rows else 0))
                for q in rows:
                    if q[1] == "apart" and q[2] == r["part"]:
                        q[3] = q[3] @ A.T
                        q[4], q[1] = q[4] - q[3] @ b, "joined"
            elif "ts_ns" in r and "pose" in r:
                told = r["pose"] != "lost" and r.get("r") is not None
                rows.append([int(r["ts_ns"]), r["pose"] if told else "lost", int(r.get("part") or 0), np.array(r["r"], float) if told else np.full((3, 3), np.nan), np.array(r["t"], float) if told else np.full(3, np.nan)])
        if not rows:
            raise SystemExit(f"{file}: no poses in it")
        ts, how, part, R, T = (np.array(x) for x in zip(*rows))
    how = np.where(np.isfinite(T[:, 0]), how, "lost")
    o = np.argsort(ts, kind="stable")
    return dict(ts=ts[o], how=how[o], part=part[o], R=R[o], T=T[o], joins=joins)


def beside(ts, ref):
    """For each time the reference's frame, or -1: within 2 ms, for one of the two may have its times from the film, in us."""
    ok = np.flatnonzero(ref["ok"])
    at = ref["ts"][ok]
    k = np.searchsorted(at, ts).clip(1, len(at) - 1)
    k -= ts - at[k - 1] < at[k] - ts
    return np.where(np.abs(at[k] - ts) < 2_000_000, ok[k], -1)


def marks(R, T):
    """Four points of each camera: its place, and a point LEVER off along each of its axes. What lays them lays turns and places alike."""
    C = centres(R, T)
    return np.concatenate([C, *(C + LEVER * R[:, k] for k in range(3))])


def went(C):
    """How far apart the places are, along the way they lie most."""
    C = C - C.mean(0)
    x = C @ np.linalg.svd(C, full_matrices=False)[2][0]
    return float(np.subtract(*np.percentile(x, [98, 2])))


class Pair:
    """The frames `i` of a way and those of the reference taken at the same times, the way made `size` times larger."""

    def __init__(self, way, ref, i, size=1.0):
        self.i, k = i, way["at"][i]
        self.t, self.R, self.T, self.R0, self.T0 = way["t"][i], way["R"][i], way["T"][i] * size, ref["R"][k], ref["T"][k]
        self.C, self.C0 = centres(self.R, self.T), centres(self.R0, self.T0)

    def size(self, m=slice(None)):
        """The way's size by the reference's, or None: too short a way."""
        if len(self.t[m]) < ENOUGH or went(self.C0[m]) < WENT:
            return None
        return float(1 / laid(self.C[m], self.C0[m])[0])

    def off(self, m=slice(None)):
        """Laid on the reference by the frames `m`: how far off each is then, mm, and deg."""
        _, A, b = laid(marks(self.R[m], self.T[m]), marks(self.R0[m], self.T0[m]), False)
        return np.linalg.norm(self.C @ A.T + b - self.C0, axis=1), degrees(self.R @ A.T @ self.R0.transpose(0, 2, 1))


def spells(way):
    """The times without a pose, after the first: [when, how long, s, how it ended]."""
    out, told = [], np.flatnonzero(way["how"] != "lost")
    when = {n: way["joins"][k][1] for k, (n, _) in enumerate(way["joins"])}
    for a, b in zip(told, told[1:]):
        s = way["t"][b] - way["t"][a]
        if b - a > 1 and s > SPELL:
            how, n = way["how"][b], int(way["part"][b])
            end = "by the board" if how == "board" else "the same map found again" if how == "map" else f"a new part, {n}, never joined" if how == "apart" else f"a new part, {n}, joined {(when[n] - way['ts'][b]) / 1e9:.1f} s later"
            if how in ("apart", "joined") and way["how"][a] == how and way["part"][a] == n:
                end = f"the same part, {n}, found again"
            out.append([float(way["t"][a]), float(s), end])
    if len(told) and way["t"][-1] - way["t"][told[-1]] > SPELL:
        out.append([float(way["t"][told[-1]]), float(way["t"][-1] - way["t"][told[-1]]), "not till the end"])
    return out


def judge(way, ref, first=15.0):
    """All the numbers. `t` of all of them: s from the way's first frame."""
    ref = {k: np.asarray(ref[k]) for k in ("ts", "R", "T", "ok")}
    way = way | dict(t=(way["ts"] - way["ts"][0]) / 1e9, at=beside(way["ts"], ref))
    how, t = way["how"], way["t"]
    told = how != "lost"
    o = dict(frames=len(t), seconds=float(t[-1]), share={k: float(np.mean(how == k)) for k in ("board", "map", "joined", "apart", "lost")}, first_pose_s=float(t[told][0]) if told.any() else None, spells=spells(way), parts=[])
    one = told & (how != "apart")  # all that is in one world
    o["in_reference"] = float(np.mean(way["at"][told] >= 0)) if told.any() else 0.0
    i = np.flatnonzero(one & (way["at"] >= 0))
    if len(i) >= ENOUGH:
        p = Pair(way, ref, i)
        begun = p.t < p.t[0] + first
        o["size"] = p.size()
        o["sizes"] = [[float(lo), p.size((p.t >= lo) & (p.t < lo + 10))] for lo in np.arange(p.t[0], p.t[-1], 10)]
        o["sizes"] = [x for x in o["sizes"] if x[1]]
        for name, q in (("as told", p), ("with its size", Pair(way, ref, i, 1 / o["size"]) if o["size"] else None)):
            if q is None:
                continue
            mm, deg = q.off()
            r = dict(mm=np.percentile(mm, [50, 90]).tolist(), deg=np.percentile(deg, [50, 90]).tolist())
            if begun.sum() >= ENOUGH:
                near, turned = q.off(begun)
                bins = [(lo, (p.t >= lo) & (p.t < lo + 20)) for lo in np.arange(p.t[0] + first, p.t[-1], 20)]
                r["drift"] = [[float(lo), float(np.median(near[m])), float(np.median(turned[m]))] for lo, m in bins if m.any()]
            o[name] = r
        mm, deg = p.off()
        for n, when in way["joins"]:
            m = (how[i] == "joined") & (way["part"][i] == n)
            if m.any():
                o["parts"].append(dict(part=n, joined_s=float((when - way["ts"][0]) / 1e9), **_part(p, m), mm=float(np.median(mm[m])), deg=float(np.median(deg[m]))))
    for n in np.unique(way["part"][how == "apart"]):
        j = np.flatnonzero((how == "apart") & (way["part"] == n) & (way["at"] >= 0))
        if len(j) >= ENOUGH:
            q = Pair(way, ref, j)
            mm, deg = q.off()
            o["parts"].append(dict(part=int(n), joined_s=None, **_part(q, slice(None)), mm=float(np.median(mm)), deg=float(np.median(deg))))
    return o


def _part(p, m):
    return dict(start_s=float(p.t[m][0]), end_s=float(p.t[m][-1]), frames=len(p.t[m]), size=p.size(m))


def tell(o):
    pc, s = lambda x: f"{100 * x:.1f} %", o["share"]  # noqa: E731
    print(f"{o['frames']} frames in {o['seconds']:.0f} s: a pose in the map {pc(s['board'] + s['map'])}{', of them by a board ' + pc(s['board']) if s['board'] else ''}; in parts joined later {pc(s['joined'])}, never joined {pc(s['apart'])}; lost {pc(s['lost'])}")
    if o["first_pose_s"] is None:
        return
    print(f"the first pose after {o['first_pose_s']:.2f} s; {pc(o['in_reference'])} of the poses have one in the reference; {len(o['spells'])} times without a pose for more than {SPELL} s")
    for at, long, end in o["spells"]:
        print(f"  at {at:.1f} s for {long:.1f} s: {end}")
    if "as told" in o:
        if o["size"]:
            w = np.array([x[1] for x in o["sizes"]] or [np.nan])
            print(f"size, of the reference's: {o['size']:.4f}; by 10 s of the way {np.nanmin(w):.4f} to {np.nanmax(w):.4f}, half of them within {np.nanpercentile(np.abs(w / o['size'] - 1), 50) * 100:.2f} % of it")
            print("  " + "  ".join(f"{at:.0f} s {x:.3f}" for at, x in o["sizes"]))
        for name in ("as told", "with its size"):
            if r := o.get(name):
                print(f"laid by all of it, {name}: off by {r['mm'][0]:.0f} mm, {r['deg'][0]:.2f} deg at the median, {r['mm'][1]:.0f} mm, {r['deg'][1]:.2f} deg at 90 %")
                if "drift" in r:
                    print("  by its first seconds, then in each 20 s: " + "  ".join(f"{at:.0f} s {mm:.0f} mm {deg:.1f}" for at, mm, deg in r["drift"]))
    for q in o["parts"]:
        size = f"size {q['size']:.4f}" if q["size"] else "too short a way for a size"
        where = f"joined at {q['joined_s']:.1f} s; in the map" if q["joined_s"] is not None else "never joined; laid for itself"
        print(f"part {q['part']}, {q['start_s']:.1f} to {q['end_s']:.1f} s, {q['frames']} frames: {size}; {where} off by {q['mm']:.0f} mm, {q['deg']:.2f} deg")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("way")
    p.add_argument("reference")
    p.add_argument("--first", type=float, default=15.0, metavar="S", help="of its poses that lay the way for the drift")
    p.add_argument("--json", metavar="FILE", help="all the numbers, to a file")
    a = p.parse_args()
    o = judge(way_of(a.way), np.load(a.reference), a.first)
    tell(o)
    if a.json:
        Path(a.json).write_text(json.dumps(o, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
