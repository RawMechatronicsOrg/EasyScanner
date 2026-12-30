"""What a scan that still runs has not reached yet, and where to stand for it: from the live points alone, in seconds.

  sofar.py <folder>        a line on standard input is a file of points to look at; a line of JSON answers each

The guide (../lines/strobed.py) starts it with the scan and asks again and again. A file has P (n, 3), the laser's points in the
board's frame, mm, z up; eye (n, 3), where the camera stood for each; seconds (n); board, the print's width and height; and, where
two phones scan, apart, mm between their cameras: the places are then for the middle between them. The answer: `missed_cm2`, `out_of_reach_cm2` and `stand` as gaps.py says them, or `why` there is none. <folder> gets the last
one's report.json and work/mesh.npz, as gaps.py leaves them, and work/open.npy: points on what those places show, in the board's
frame. The live poses are half a millimetre off and the print is taken for flat, so this tells holes from what was scanned, and
measures nothing.
"""

import json
import sys
from pathlib import Path

import numpy as np

import cloud
import mesh
from gaps import FEW, missed, shown, stands
from stages import Job, islands

SIZE, WIDE = 1.4, 1.2  # mm: spacing of the surface, and what is averaged over: a live pose's error is in it
FACES = 12_000


def flat(xy):
    return np.zeros(len(xy))


def surface(z):
    """The arrays mesh.build takes, from the live points; and where the object stands."""
    P, eye, seconds = (z[k].astype(float) for k in ("P", "eye", "seconds"))
    ground = cloud.find_object(P, seconds, flat, z["board"].tolist(), {})
    i = np.where(ground.inside(P))[0]
    v = eye[i] - P[i]
    c, n, count, spread = cloud.surfels(P[i], v / np.linalg.norm(v, axis=1, keepdims=True), SIZE, WIDE)
    over = ground.over(c)
    ok = (count > 20) & (over > 1.5) & ~((over < 2.5) & (n[:, 2] > 0.75))
    c, n, count, spread = c[ok], n[ok], count[ok], spread[ok]
    if len(c) < 200:
        raise SystemExit("too few laser points on the object for a surface")
    lab, many = islands(c, 3.6 * SIZE)
    ok = many[lab] >= max(30, 0.01 * len(c))
    return dict(P=c[ok], n=n[ok], count=count[ok], spread=spread[ok], raw=P[i], eye=eye[i]), ground


def look(z, job):
    """-> the report of what is missing in the points `z`"""
    s, ground = surface(z)
    made, r = {}, {}
    M = mesh.build(s, ground, made, faces=FACES)
    bad = missed(M, np.full(len(M.F), FEW))
    C, N, apart = M.middle[bad], M.Fn[bad], float(z["apart"]) if "apart" in z else 0.0
    put, lost = stands(M, C, N, M.area[bad], 8, apart) if len(bad) else ([], 0.0)  # all of them: one that is left out would pass for out of reach
    see = np.any([shown(M.scene(), C, N, p, apart) for p, _ in put], axis=0) if put else np.zeros(len(bad), bool)
    side = M.area[~M.under].sum()
    r.update(missed_cm2=round(float(M.area[bad].sum() / 100), 1), missed_share=float(M.area[bad].sum() / side), out_of_reach_cm2=round(lost, 1),
             stand=[{"place_mm": [round(float(v)) for v in p], "up_deg": round(float(np.degrees(np.arcsin(p[2] / np.linalg.norm(p))))),
                     "shows_cm2": round(g, 1)} for p, g in put])
    M.save(job.work / "mesh.npz")
    np.save(job.work / "open.npy", (C[see] @ M.R + M.o).astype(np.float32))
    job.report = {"mesh": made, "gaps": r}
    job.save()
    return r


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    job = Job(sys.argv[1])
    for file in map(str.strip, sys.stdin):
        try:
            r = look(np.load(file), job)
        except SystemExit as e:  # not enough was scanned yet
            r = {"why": str(e)}
        except Exception as e:  # an odd cloud: the scan goes on without this answer
            r = {"why": repr(e)}
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
