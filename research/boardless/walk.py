"""The camera's way through a room, from a strobed walk that began at the board: the board's poses while it is in sight, then
the tracker alone, frame after frame, as a live run would.

  python walk.py CACHE CALIBRATION --board-until S [--from S] [--until S] [--far K] [--set name=value ...] --out FILE.npz

CACHE is a folder of cache.py, CALIBRATION a folder of phone.py: the lens and the sensors. The board's poses are fitted to the
seconds it is given in. The tracker's limits in millimetres are those of a table before the phone: `--far` has them so many
times larger, as a room is further off. The file holds every frame: ts, t, how, R, T (nan where none was told), believed_R,
believed_T, sure_mm, points, looked, found, rms, expected_px, wide, ms, size; the world is the board's, mm. `walk_check.py` holds it against other poses.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import native
from cache import open_cache
from geom import STILL, Camera
from gyro import Gyro
from inertia import Accelerometer
from reference import adjust, look
from tracker import Options


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache")
    p.add_argument("calibration")
    p.add_argument("--board-until", type=float, required=True)
    p.add_argument("--from", type=float, dest="start", default=0)
    p.add_argument("--until", type=float)
    p.add_argument("--corners", help="the film's corners as reference.py --corners kept them")
    p.add_argument("--far", type=float, default=4)
    p.add_argument("--bridge", type=int, default=90, help="frames without a pose through which the map is carried on by the sensors")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    seq = open_cache(a.cache)
    phone = json.loads((Path(a.calibration) / "boardless.json").read_text(encoding="utf8"))
    c, g, q = phone["camera"], phone["gyroscope"], phone["accelerometer"]
    cam = Camera(np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]]), np.array(c["dist"]), seq.cam.w, seq.cam.h)
    known = adjust(look(seq, a.start, a.board_until, a.corners), seq.board, cam, hold=True)
    give = {int(ts): (R, T) for ts, R, T in zip(known["ts"], known["R"], known["T"])}
    opt = Options()
    opt.far, opt.bridge = a.far, a.bridge
    # new places come fast: pictures are kept more often, a pose is told by fewer points, and the many the map has elsewhere and
    # behind things count for little
    opt.keep_deg, opt.keep_mm, opt.points, opt.tell, opt.tell_seen, opt.seen, opt.adrift = 1.0, 4.0, 500, 30, 0.1, 0.02, a.bridge
    for k, v in (x.split("=", 1) for x in a.set):
        setattr(opt, k, type(getattr(opt, k))(float(v)) if hasattr(opt, k) else json.loads(v))      # the Rust tracker has some more
    tr = native.Tracker(cam, Gyro(seq.gyro, np.array(g["axes"]), g["late_s"], np.array(g["bias"])), opt, Accelerometer(seq.acc, np.array(q["axes"]), np.array(q["lever_mm"]), q["late_s"]) if q else None)
    none = np.full((3, 3), np.nan), np.full(3, np.nan)
    out = {k: [] for k in ("ts", "t", "how", "R", "T", "believed_R", "believed_T", "sure_mm", "points", "looked", "found", "rms", "expected_px", "wide", "ms", "size")}
    t0 = time.time()
    for f in seq.frames(a.start, a.until):
        if not f.lit:
            continue
        o = tr.step(f, (give[f.ts_ns], STILL) if f.ts_ns in give else None)
        for k, v in zip(out, (f.ts_ns, f.t, o.how, *(o.pose or none), *(tr.pose or none), o.sure_mm, o.points, o.looked, o.found, o.rms, o.expected_px, o.wide, o.ms, tr.size)):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    np.savez(a.out, **out)
    alone = out["t"] > max(t for t, ts in zip(out["t"], out["ts"]) if int(ts) in give)
    how = out["how"][alone]
    print(f"{a.out}: {time.time() - t0:.0f} s; without the board {alone.sum()} frames, {100 * np.mean(how == 'lost'):.1f} % without a pose; {np.median(out['ms'][alone]):.1f} ms a frame, {np.percentile(out['ms'][alone], 99):.0f} at 99 %; map {out['size'][-1]}")


if __name__ == "__main__":
    main()
