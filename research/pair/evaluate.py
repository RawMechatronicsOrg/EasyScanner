"""Scans of a rendered scene against what it was rendered from (synth.py), as a table; or the calibration made of a rendered film.

  python evaluate.py OUT "two phones=OUT.replay/joint" "one phone=OUT-one.replay,OUT-one" [--json FILE]
  python evaluate.py CALIB --two FOLDER        FOLDER: what calibrate.py made of the film CALIB

A result is NAME=WHERE or NAME=WHERE,CAPTURE. WHERE is a cloud (.ply), or the folder of a replay, of a live run's engine or of a
pair's `joint`: the best cloud in it is taken (the fitted one with the laser's plane, else the fitted one, else the engine's own),
and the poses it tells. CAPTURE is the rendered capture that these were made from, when that is not OUT: phone a alone. The surface is OUT's for all.

A cloud is asked how far its points are from the surface, on the body and on the rest; and how much of the body has a point
within 1 mm, and within 2: of what the laser passed over in sight of a camera, and of all that a camera saw. The engine tells no
points of the board itself.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).resolve().parent.parent))
from shared import ply  # noqa: E402
from shared.film import objects  # noqa: E402
from shared.lens import project, rays  # noqa: E402
from shared.space import exp, log  # noqa: E402

BODY = 1
CLOUDS = "scan_adjusted_laser.ply", "scan_adjusted.ply", "scan.ply"
NEAR = 1, 2  # mm
FAR = 6.0  # mm: a point further from everything is counted as stray, and has no say in where the cloud lies


class Surface:
    """truth.ply: `P`, `N`, `part`, `mm2`, and which eyes saw and which lit."""

    def __init__(self, folder):
        f = Path(folder, "truth.ply")
        with open(f, "rb") as file:
            names, n = [], 0
            while (line := file.readline().split()) != [b"end_header"]:
                if line[:2] == [b"element", b"vertex"]:
                    n = int(line[2])
                elif line and line[0] == b"property":
                    names.append((line[2].decode(), ply.KINDS[line[1].decode()]))
            r = np.fromfile(file, np.dtype(names), n)
        self.P, self.N = (np.stack([r[k] for k in ks], 1).astype(float) for ks in (("x", "y", "z"), ("nx", "ny", "nz")))
        self.part, self.mm2 = r["part"], r["mm2"].astype(float)
        self.seen, self.lit = (np.any([r[k] for k in r.dtype.names if k.startswith(w)], 0) for w in ("seen_", "lit_"))
        self.tree = cKDTree(self.P)

    def off(self, Q, near=6):
        """How far each point is from the surface, with its sign; the nearest sample; the surface's normal there."""
        d, i = self.tree.query(Q, near, workers=-1)
        v = Q[:, None] - self.P[i]
        across = np.einsum("nkj,nkj->nk", v, self.N[i])
        aside = np.sqrt(np.maximum(d**2 - across**2, 0))
        # over the piece that a sample stands for the surface is flat; past its edge it is as far as the sample
        e = np.where(aside < 0.8 * np.sqrt(self.mm2[i]), np.abs(across), d)
        k = e.argmin(1)
        o = np.arange(len(Q)), k
        return np.where(across[o] < 0, -e[o], e[o]), i[o], self.N[i[o]]


def lay(Q, surface, rounds=12):
    """The small move (R, t) that lays a cloud on the surface."""
    R, t, some = np.eye(3), np.zeros(3), Q[:: max(1, len(Q) // 40000)]
    for _ in range(rounds):
        q = some @ R.T + t
        e, _, n = surface.off(q)
        w = (np.abs(e) < 3) / (1 + (e / 0.3) ** 2) ** 2
        J = np.concatenate([np.cross(q, n), n], 1)
        x = -np.linalg.solve((J * w[:, None]).T @ J + 1e-6 * np.eye(6), (J * w[:, None]).T @ np.where(np.abs(e) < 3, e, 0))
        dR = exp(x[:3])
        R, t = dR @ R, dR @ t + x[3:]
    return R, t


def spread(e):
    a = np.abs(e)
    return dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), over_1mm=float((a > 1).mean())) if len(a) else dict(median=np.nan, p95=np.nan, over_1mm=np.nan)


def cloud(Q, surface):
    e, i, _ = surface.off(Q)
    body, far = surface.part[i] == BODY, np.abs(e) > FAR
    R, t = lay(Q[~far], surface)
    laid, _, _ = surface.off(Q @ R.T + t)
    out = dict(points=len(Q), stray=float(far.mean()), body=spread(e[body & ~far]), rest=spread(e[~body & ~far]), body_laid=spread(laid[body & ~far]), moved_mm=float(np.linalg.norm((np.mean(Q, 0) @ R.T + t) - np.mean(Q, 0))),
               moved_deg=float(np.degrees(np.linalg.norm(log(R)))))
    d, _ = cKDTree(Q @ R.T + t).query(surface.P, distance_upper_bound=max(NEAR), workers=-1)
    own = surface.part == BODY
    share = lambda k: [float(surface.mm2[k & (d <= near)].sum() / max(surface.mm2[k].sum(), 1e-9)) for near in NEAR]  # noqa: E731
    return out | dict(of_lit=share(own & surface.lit), of_seen=share(own & surface.seen))


def told(folder):
    """[(ns of a's camera, R, t or None)] of a run: board to camera, the engine's board frame. After a loss the tracker of one phone
    goes on in a part of the way of its own ("apart"): its poses are the board's once it is laid on the map, by where it was laid,
    and none before or if it never was."""
    f = next((x for x in (Path(folder, "joint.jsonl"), Path(folder, "boardless.jsonl"), Path(folder, "engine", "boardless.jsonl")) if x.is_file()), None)
    if f is None:
        return None
    out, parts = [], {}
    for r in objects(f):
        if r.get("event") == "joined":
            A, b = np.array(r["r"], float), np.array(r["t"], float)  # map = A part + b
            for i, R, t in parts.pop(r["part"], []):
                out[i] = out[i][0], R @ A.T, t - R @ A.T @ b
        elif "given up" in r.get("event", ""):
            parts.clear()
        ts = r.get("t_ns", r.get("ts_ns"))
        if ts is None or "event" in r:
            continue
        R, t = (np.array(r[k], float) for k in ("r", "t")) if r.get("r") and r.get("t") else (None, None)
        if R is not None and r.get("pose") == "apart":
            parts.setdefault(r["part"], []).append((len(out), R, t))
            R = t = None
        out.append((int(ts), R, t))
    return out


def poses(rows, capture, joint):
    """The errors of the poses told: of the camera's place and turn, and of a point of the body."""
    T = np.load(Path(capture, "truth.npz"))
    at = {int(t): i for i, t in enumerate(T["t_ns"] if joint else T["ts_a"]) if t > 0}
    ns = np.array(sorted(at))
    place, turn, point, none = [], [], [], 0
    X = np.array([[178.0, 222, -z] for z in (0, 30, 60)]) + [[0, 0, 0], [60, 0, 0], [0, 40, 0]]
    for ts, R, t in rows:
        k = min(range(max(np.searchsorted(ns, ts) - 1, 0), min(np.searchsorted(ns, ts) + 1, len(ns))), key=lambda j: abs(int(ns[j]) - ts), default=None)
        if k is None or abs(int(ns[k]) - ts) > 2e6:
            continue
        i = at[int(ns[k])]
        if R is None:
            none += 1
            continue
        place.append(np.linalg.norm(R.T @ t - T["R"][i].T @ T["t"][i]))
        turn.append(np.degrees(np.linalg.norm(log(R @ T["R"][i].T))))
        point.append(np.linalg.norm((X @ T["R"][i].T + T["t"][i] - t) @ R - X, axis=1).mean())
    q = lambda a: dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), most=float(np.max(a))) if a else None  # noqa: E731
    return dict(frames=len(place) + none, without=none, place_mm=q(place), turn_deg=q(turn), body_mm=q(point))


def result(where, capture, surface):
    where = Path(where)
    if where.is_file():
        return dict(cloud=where.name, **cloud(ply.read(where).astype(float), surface))
    found = [f for name in CLOUDS for f in sorted(where.glob(f"**/sessions/*/{name}"), key=lambda f: f.stat().st_mtime)[-1:]]
    rows, out = told(where), {}
    if found:
        out = dict(cloud=found[0].name, **cloud(ply.read(found[0]).astype(float), surface))
    if rows:
        out["poses"] = poses(rows, capture, Path(where, "joint.jsonl").is_file())
    if not out:
        raise SystemExit(f"{where}: neither a cloud nor poses in it")
    return out


ROWS = (
    ("points", lambda r: f"{r['points']:,}"), ("stray, over 6 mm off", lambda r: f"{100 * r['stray']:.2f} %"),
    ("on the body: median", lambda r: f"{r['body']['median']:.3f} mm"), ("  95 % within", lambda r: f"{r['body']['p95']:.2f} mm"), ("  over 1 mm", lambda r: f"{100 * r['body']['over_1mm']:.1f} %"),
    ("the same laid on the truth: median", lambda r: f"{r['body_laid']['median']:.3f} mm"), ("  95 % within", lambda r: f"{r['body_laid']['p95']:.2f} mm"), ("  over 1 mm", lambda r: f"{100 * r['body_laid']['over_1mm']:.1f} %"),
    ("  moved for that by", lambda r: f"{r['moved_mm']:.2f} mm, {r['moved_deg']:.2f} deg"), ("off the body: median", lambda r: f"{r['rest']['median']:.3f} mm"), ("  95 % within", lambda r: f"{r['rest']['p95']:.2f} mm"),
    ("a point within 1, 2 mm: of what the laser reached", lambda r: "{:.1f}, {:.1f} %".format(*(100 * x for x in r["of_lit"]))), ("  of all that a camera saw", lambda r: "{:.1f}, {:.1f} %".format(*(100 * x for x in r["of_seen"]))),
    ("poses told", lambda r: f"{r['poses']['frames'] - r['poses']['without']:,}"), ("  frames without one", lambda r: f"{r['poses']['without']:,} ({100 * r['poses']['without'] / r['poses']['frames']:.1f} %)"),
    ("  the camera's place: median, 95 %", lambda r: "{median:.2f}, {p95:.2f} mm".format(**r["poses"]["place_mm"])), ("  its turn: median, 95 %", lambda r: "{median:.3f}, {p95:.3f} deg".format(**r["poses"]["turn_deg"])),
    ("  the body by it: median, 95 %, most", lambda r: "{median:.2f}, {p95:.2f}, {most:.2f} mm".format(**r["poses"]["body_mm"])))


def table(results):
    cells = []
    for name, say in ROWS:
        row = [name]
        for r in results.values():
            try:
                said = say(r)
            except (KeyError, TypeError, ZeroDivisionError):
                said = "-"
            row.append("-" if "nan" in said else said)
        cells.append(row)
    cells = [["", *results], ["cloud", *(r.get("cloud", "-") for r in results.values())], *cells]
    wide = [max(len(r[k]) for r in cells) for k in range(len(cells[0]))]
    return "\n".join("  ".join(c.ljust(wide[0]) if k == 0 else c.rjust(wide[k]) for k, c in enumerate(r)) for r in cells)


def placed(two):
    """(b in a: r, t; the two lenses; the laser's plane: n, d) of a folder of calibrate.py."""
    p = json.loads(Path(two, "pair.json").read_text(encoding="utf8"))
    k = [json.loads(Path(two, e, "live_intrinsics.json").read_text(encoding="utf8")) for e in "ab"]
    return np.array(p["b_in_a"]["r"]), np.array(p["b_in_a"]["t_mm"]), [np.r_[x["fx"], x["fy"], x["cx"], x["cy"], x["dist"]] for x in k], np.array(p["laser"]["n"]), p["laser"]["d"]


def calibration(two, truth):
    """How far a calibration is from the true one. b's turn and a lens's middle can stand in for each other: what counts is `shape_mm`,
    how far points 340 to 460 mm away come out from where they are among each other when both phones' rays to them are cut."""
    (r, t, lens, n, d), (R, T, LENS, N, D) = placed(two), placed(truth)
    P = np.stack(np.meshgrid(*[np.linspace(-90, 90, 7)] * 2, np.linspace(340, 460, 5), indexing="ij"), -1).reshape(-1, 3)
    a, b = rays(project(P, LENS[0]), lens[0], 40), rays(project((P - T) @ R, LENS[1]), lens[1], 40) @ r.T
    # each point: where the two rays come nearest to each other
    ab, aa, bb, at, bt = (a * b).sum(1), (a * a).sum(1), (b * b).sum(1), a @ t, b @ t
    s, u = (at * bb - bt * ab) / (aa * bb - ab**2), (at * ab - bt * aa) / (aa * bb - ab**2)
    Q = (a * s[:, None] + t + b * u[:, None]) / 2
    q, p = Q - Q.mean(0), P - P.mean(0)
    U, _, V = np.linalg.svd(p.T @ q)
    off = np.linalg.norm(q @ (U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V).T - p, axis=1)
    x = np.array([0, 0, 350.0])
    x = x + (D - N @ x) * N
    return dict(turn_deg=float(np.degrees(np.linalg.norm(log(r @ R.T)))), shift_mm=float(np.linalg.norm(t - T)), baseline_mm=float(np.linalg.norm(t) - np.linalg.norm(T)), plane_deg=float(np.degrees(np.arccos(min(1.0, abs(n @ N))))),
                plane_mm=float(n @ x - d), shape_mm=float(np.sqrt((off**2).mean())), shape_most_mm=float(off.max()), size=float(np.sqrt((q**2).sum() / (p**2).sum()) - 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("truth")
    p.add_argument("results", nargs="*", metavar="NAME=WHERE[,CAPTURE]")
    p.add_argument("--two", metavar="FOLDER", help="a calibration, against the true one beside the film")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    if a.two:
        c = calibration(a.two, Path(a.truth, "two"))
        print("b in a: {turn_deg:.4f} deg, {shift_mm:.3f} mm off, the distance between the cameras {baseline_mm:+.3f} mm\nthe laser's plane: {plane_deg:.4f} deg, {plane_mm:+.3f} mm at 350 mm\n"
              "points by both phones' rays: {shape_mm:.3f} mm rms, {shape_most_mm:.3f} at most, among each other; the size {size:+.6f}".format(**c))
        return
    if not a.results:
        p.error("which results?")
    surface, got = Surface(a.truth), {}
    for x in a.results:
        name, where = x.split("=", 1)
        where, _, capture = where.partition(",")
        got[name] = result(where, capture or a.truth, surface)
    print(table(got))
    s = surface.part == BODY
    print(f"\nthe body: {surface.mm2[s].sum() / 100:.0f} cm2, a camera saw {100 * surface.mm2[s & surface.seen].sum() / surface.mm2[s].sum():.0f} % of it, the laser reached {100 * surface.mm2[s & surface.lit].sum() / surface.mm2[s].sum():.0f} %")
    if a.json:
        a.json.write_text(json.dumps(got, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
