"""Real holes: what each source makes of a place no line reached, beside a second scan of the same thing that saw it. Only of what the
first scan's pictures show: what they do not, no source here can tell.

    gpy holes.py WORK SCAN [--net base] [--many 2]

scans.json names for SCAN `second`: the other scan's folder of postscan.py, and `joined`: the folder of join.py with SCAN first and that one
second; without it both lay the same way up. The second scan is laid on the first anew by what both measured; round each hole they still differ by the laser's plane, which was
not quite the same in both, and that is told. -> WORK/SCAN/hole-1.jpg ... and the numbers"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import blend
import common
import depth
import hide
import join
import mesh
import show
import stages
import trial
from camera import rotation

HOLE = 2.5  # mm from the nearest point of the first scan


def second(scan, told):
    """The other scan's surface laid on this one, the board's frame of this one; how far each of its places is from this one's, and beside it
    where both measured; a model of the whole."""
    other, A = Path(told["second"]) / "work", scan.surface
    s, B = dict(np.load(other / "surface.npz")), mesh.Mesh.load(other / "final.npz")
    ok = s["count"] > 60
    P, n, tree = B.object_frame(s["P"][ok]), s["n"][ok] @ B.R.T, cKDTree(A["P"])
    if "joined" in told:
        J, w = mesh.Mesh.load(Path(told["joined"]) / "work" / "final.npz"), np.load(Path(told["joined"]) / "work" / "second.npz")
        begin = [(J.R.T @ w["R"], w["t"] @ J.R + J.o)]
    else:  # it lay the same way up: turned about, the best way counts
        J, M = B, scan.mesh
        begin = [(M.R.T @ rotation(np.array([[0, 0, a]]))[0], M.o) for a in np.radians(np.arange(0, 360, 30))]
    few = np.random.default_rng(0).permutation(len(P))[:8000]
    best = None
    for R, t in begin:
        q = P[few] @ R.T + t
        use = few if len(begin) > 1 else few[tree.query(q)[0] < 2]
        R, t = join.fit(SimpleNamespace(P=A["P"], n=A["n"]), SimpleNamespace(p=P[use], u=n[use]), R, t, tree, points=8000)
        d, j = tree.query(P[few] @ R.T + t)
        good = ((d < 1.0) & ((n[few] @ R.T * A["n"][j]).sum(1) > 0.8)).mean()
        if best is None or good > best[0]:
            best = good, R, t
    _, R, t = best
    V = (J.V @ J.R + J.o) if "joined" in told else J.V @ R.T + t
    P, n = P @ R.T + t, n @ R.T
    d, j = tree.query(P)
    both = (d < 1.0) & ((n * A["n"][j]).sum(1) > 0.8)
    e = ((P - A["P"][j]) * n).sum(1)
    print(f"{scan.name}: the second scan laid on it: {both.mean():.0%} of it lies on the first, half within {np.median(np.abs(e[both])):.2f} mm")
    return P, n, d, np.where(both, e, np.nan), trial.scene(V, J.F)


def seen(P, n, pic, whole):
    """How many of the first scan's pictures see each place, `whole`: the joined model, which hides what it hides."""
    many = np.zeros(len(P), int)
    for k in range(len(pic)):
        w = pic.C[k] - P
        r = np.linalg.norm(w, axis=1)
        q = np.c_[P + 0.6 * n, w / r[:, None]].astype(np.float32)
        many += ((w * n).sum(1) / r > 0.25) & ~whole.test_occlusions(o3d.core.Tensor(q)).numpy()
    return many


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("scan")
    p.add_argument("--net", default="base")
    p.add_argument("--many", type=int, default=2)
    a = p.parse_args()
    scan = common.Scan(a.work, a.scan)
    P, n, far, beside, joined = second(scan, json.loads((Path(a.work) / "scans.json").read_text(encoding="utf-8"))[a.scan])
    T = hide.Truth(scan)
    rest = trial.Rest(scan, T.raw, T.eye)  # nothing hidden
    A = rest.mesh
    # on the first scan's side of the table, and not what only the second could have: the underside it stands on
    # and of a whole thing only the part that lay here
    ok = (far > HOLE) & (scan.ground.over(P) > 3) & (rest.tree.query(P)[0] > HOLE) & (np.abs(trial.off(joined, P, n)) < 1)
    P2, n2, pic = P[ok], n[ok], depth.Pictures(scan, a.net)
    by = seen(P2, n2, pic, joined)
    print(f"the second scan saw {ok.mean():.0%} of its surface where the first has no line within {HOLE} mm; of that {(by >= 5).mean():.0%} is in five of the first scan's pictures or more, {(by == 0).mean():.0%} in none")
    P2, n2 = P2[by >= 5], n2[by >= 5]
    lab, size = stages.islands(P2, 1.5)
    z = {"rest_P": rest.P, "rest_n": rest.n, "V": rest.board(A), "F": A.F}
    z["stereo_P"], z["stereo_n"], r = trial.stereo_of(rest)
    told = depth.Told(rest.P, rest.n, trial.scene(z["V"], A.F[A.guessed[A.F].mean(1) < 0.5]), pic)
    wh = [depth.whole(pic, told, k) for k in range(len(pic))]
    m = depth.Misses(pic, told, wh)
    q = trial.net_surface(scan, pic, [w and depth.tied(pic, told, k, w, m) for k, w in enumerate(wh)], more=20)
    z |= {f"net_{a.net}_{k}": v for k, v in q.items()}
    taught = [blend.lessons(a.work, o, a.net) for o in common.scans(a.work) if o != a.scan and blend.files(common.Scan(a.work, o))]
    know = {s_: blend.learn(*(np.concatenate([t[s_][i] for t in taught]) for i in (0, 1))) for s_ in blend.SOURCES}
    X, u, sure, share = blend.mix(z, a.net, know)
    made = {"smooth": A, "stereo": rest.build((z["stereo_P"], z["stereo_n"])) if len(z["stereo_P"]) else A,
            "net": rest.build((q["P"].astype(float), q["n"].astype(float))), "blend": rest.build((X, u))}
    print(f"stereo is let in: {r.get('stereo_used')}; holes the second scan saw: {[int(v) for v in size[:6]]} points")
    for k in range(min(a.many, len(size))):
        H, h = P2[lab == k], n2[lab == k]
        ring = np.isfinite(beside) & (cKDTree(H).query(P)[0] < 8)
        off = np.nanmedian(beside[ring])
        print(f"hole {k + 1}: {len(H)} points, up to {cKDTree(rest.P).query(H)[0].max():.0f} mm from a line; round it the second scan stands {off:+.2f} mm off the first ({ring.sum()} points), taken away below")
        H = H - off * h
        for w, M in made.items():
            e = trial.off(trial.scene(rest.board(M), M.F), H, h)
            print(f"   {w:7} median {np.median(np.abs(e)):.2f}, 90 % {np.percentile(np.abs(e), 90):.2f}, bias {np.median(e):+.2f} mm")
        mid, way = H.mean(0), h.mean(0)
        wide = max(45.0, 2.2 * np.ptp(H, axis=0).max())
        c = show.by_miss(H, h)
        panels = [("the first scan's laser", show.dots(rest.P, rest.n, mid, way, wide)), *((w, show.look(rest.board(M), M.F, mid, way, wide, c)) for w, M in made.items()),
                  ("the second scan's laser", show.dots(P, n, mid, way, wide))]
        to = scan.dir / f"hole-{k + 1}.jpg"
        cv2.imwrite(str(to), show.sheet(panels), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("  ", to)


if __name__ == "__main__":
    main()
