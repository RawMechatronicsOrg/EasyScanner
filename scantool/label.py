"""What stands in a finished room: each thing once, with a name, where that fits a plain shape, and the room's planes.

    python label.py ROOM --nets HOME [--live]      # HOME: the models that names.py lists; --live: without SigLIP, six times as fast
    python label.py ROOM                           # no nets: floor, ceiling, walls and planes only

ROOM is what `build.py --seen` left of a walk: beside the room there is seen.npz, the pictures, their depths and the laser's points that this needs. Into it
come things.json and things.bin (research/room/THINGS.md), and room.json says how many things there are. The room itself is not touched, and all this
can be done again, with other nets or later. The card is free then: nobody walks any more.
"""

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from fuse import Room
from names import sharpness
from bodies import shape_of
from planes import Scene, planes, shapes
from settle import Ruler, _alike
from skin import KIND
from things import Picture, Things, bounds, write
from walk import TURNS, Lens

EACH_S = 0.4  # of so many seconds the sharpest picture
UNIT = 4000  # a depth's, in a metre
BOXY = {"box", "container", "toolbox", "speaker", "printer", "computer", "keyboard", "radiator"}  # what is a box, or nearly; and what is round
ROUND = {"bottle"}
SURE = 0.4  # of a name that is not surer than this nothing is made
WHOSE = 0.6  # of a plane's points must be one thing's for it to be a part of that
TOP, SIDE = 0.10, 0.15  # m2, the least plane that is told by itself: one that things can stand on, any other


class Album:
    """Of the pictures of a walk the sharpest of every 0.4 s, as .jpg."""

    def __init__(self):
        self.best, self.pool, self.going = {}, ThreadPoolExecutor(1), []  # beside the walk, which waits for nobody

    def put(self, n, t, filmed):
        """`filmed`: the picture as it came, .jpg or BGR."""
        self.going.append(self.pool.submit(self._put, n, int(t / EACH_S), filmed))

    def _put(self, n, k, filmed):
        s = sharpness(filmed)
        if k not in self.best or s > self.best[k][0]:
            self.best[k] = s, n, filmed if isinstance(filmed, bytes) else cv2.imencode(".jpg", filmed, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()

    def all(self):
        """{frame's number: .jpg}"""
        self.pool.shutdown()
        if bad := [e for f in self.going if (e := f.exception())]:
            print(f"! {len(bad)} pictures could not be kept for label.py: {bad[0]!r}", flush=True)
        return {n: jpg for _, n, jpg in self.best.values()}


def keep(out, room, frames, pictures, mend, lines, held, lens):
    """Leaves seen.npz in `out`. `frames`: settle.Frame of the walk, `pictures`: {number: .jpg} of some of them; `lines`, `held`: the laser's lines that made
    the room and those that had no say in it, (n, t, points before the camera, pose); `lens`: as walk.json tells it."""
    frames = sorted((f for f in frames if f.n in pictures), key=lambda f: f.t)
    ruler, D = Ruler(lines, mend, room.device), {}
    P = [f.upright @ p for f, p in zip(frames, mend.poses([f.n for f in frames], np.array([f.pose for f in frames])))]
    for k in _alike(frames, 12):
        depths, off = ruler.right([frames[i].depth.astype(np.float32) / UNIT for i in k], [frames[i].K for i in k], [P[i] for i in k], [frames[i].t for i in k])
        D |= {i: d for i, d, o in zip(k, (depths * UNIT).clamp(0, 65535).round().cpu().numpy().astype("<u2"), off) if np.isfinite(o)}
    i = sorted(D)

    def laid(some):
        """The lines' points in the room, each one's time and range: (n, 5)."""
        Q = mend.poses([a[0] for a in some], np.array([a[3] for a in some])) if some else []
        X = [np.c_[(a[2] - q[:3, 3]) @ q[:3, :3], np.full(len(a[2]), a[1]), a[2][:, 2]] for a, q in zip(some, Q)]
        return np.concatenate(X).astype(np.float32) if X else np.zeros((0, 5), np.float32)
    pack = lambda a: np.frombuffer(zlib.compress(a.cpu().numpy().tobytes(), 1), np.uint8)  # noqa: E731
    jpg = [pictures[frames[k].n] for k in i]
    np.savez(Path(out) / "seen.new.npz", n=[frames[k].n for k in i], t=[frames[k].t for k in i], K=[frames[k].K for k in i], pose=[P[k] for k in i], shape=[D[k].shape for k in i],
             turned=[int(np.argmin([np.abs(frames[k].upright[:3, :3] - T).sum() for T in TURNS])) for k in i], depth=np.concatenate([D[k].ravel() for k in i]) if i else np.zeros(0, "<u2"),
             jpg=np.frombuffer(b"".join(jpg), np.uint8), ends=np.cumsum([len(j) for j in jpg]), lens=json.dumps(lens), laser=laid(lines), held=laid(held),
             low=room.corner, size=room.size, dim=room.dim, far=pack(room.far.half()), weight=pack(room.weight.half()))
    os.replace(Path(out) / "seen.new.npz", Path(out) / "seen.npz")


def points(folder):
    """The points of room.bin, m in the builder's frame, z down."""
    g, b = json.loads((Path(folder) / "room.json").read_text(encoding="utf8"))["grid"], (Path(folder) / "room.bin").read_bytes()
    P, i, (_, ny, nz) = [], 8, g["pieces"]
    while i < len(b):
        a, n = np.frombuffer(b, "<i4", 2, i)
        r = np.frombuffer(b, KIND, n, i + 8)
        P.append(np.array(g["low"]) + np.array([a // (ny * nz), a // nz % ny, a % nz]) * g["side"] - g["cube"] + r["p"] / 65535 * g["span"])
        i += 8 + n * KIND.itemsize
    return np.concatenate(P).astype(np.float32) if P else np.zeros((0, 3), np.float32)


def grid(z, device):
    """The room's cubes again."""
    r = Room.__new__(Room)
    r.corner, r.size, r.device, r.dim = z["low"].tolist(), float(z["size"]), device, z["dim"].tolist()
    r.low, r.band = torch.tensor(r.corner, dtype=torch.float32, device=device), 2.5 * r.size
    r.far, r.weight = (torch.from_numpy(np.frombuffer(bytearray(zlib.decompress(z[k].tobytes())), np.float16).reshape(r.dim)).to(device).float() for k in ("far", "weight"))
    r.colour, r.who = r.far[..., None].expand(*r.dim, 3), r.weight  # nobody asks for them, but `surface` hands them out
    return r


def named(z, P, eyes, nets, live, device, say):
    """(of each point its thing's number, the things) by the nets."""
    from names import Names

    names, lens = Names(nets, live, device), Lens(told := json.loads(str(z["lens"])), (told["width"], told["height"]))
    things, at, end, t, broken = Things(P, eyes, names.certain), 0, 0, time.monotonic(), 0
    jpg, ends, depth = z["jpg"], z["ends"], z["depth"]
    for i in range(len(ends)):
        shape, begin, at_, end, at = z["shape"][i], end, at, int(ends[i]), at + int(np.prod(z["shape"][i]))
        filmed = cv2.imdecode(jpg[begin:end], 1) if end > begin else None
        if filmed is None:
            broken += 1
            continue
        rgb = np.ascontiguousarray(np.rot90(lens(filmed), -int(z["turned"][i])))
        things.see(Picture(int(z["n"][i]), float(z["t"][i]), depth[at_:at].reshape(shape).astype(np.float32) / UNIT, z["K"][i], z["pose"][i]), *names(rgb))
        if i % 20 == 19:
            say((i + 1) / len(ends), (time.monotonic() - t) / (i + 1) * (len(ends) - i - 1))
    if broken:
        print(f"! {broken} of {len(ends)} pictures could not be read", flush=True)
    return things.finish()


def shaped(things, P, label, scene):
    """Gives each thing its shape, or why it has none, and adds the room's planes that are no thing's own shape. `label`: whose each of the points P is."""
    X, N, ps = scene.surface.P, scene.surface.N, planes(scene)
    of, tree = label[cKDTree(P).query(X)[1]], cKDTree(X)
    by, plain = {t["id"]: t for t in things}, ("wall", "floor", "ceiling")
    for t in things:
        if t["name"] in plain:
            continue  # its planes come below
        k, sure = of == t["id"], (t["certainty"] or 0) >= SURE
        t["shape"], t["refused"] = shape_of(X[k], N[k], scene, "box" if sure and t["name"] in BOXY else "cylinder" if sure and t["name"] in ROUND else None, ps)
    for p in ps:
        level = p.n @ scene.up > 0.98
        if p.area < (TOP if level else SIDE):
            continue
        k = of[tree.query(p.X)[1]]
        k = np.bincount(k[k >= 0], minlength=1)
        t = by.get(int(k.argmax())) if k.max() > WHOSE * len(p.X) else None
        if t and t["shape"] and t["shape"]["kind"] == "plane":
            continue  # it is that already
        if p.name and t and t["name"] != p.name:
            t = None  # a wall is no part of the printer before it, whatever the nets say
        for s in shapes(p, scene, least=0.08):
            things.append({"id": len(things), "name": p.name, "second": None, "certainty": None, "group": "fixed" if p.name else t["group"] if t else None, "moves": None, "parent": t["id"] if t else None, "by": "part of" if t else None,
                           "views": None, "visits": p.visits or None, "seen_s": None, "bounds": bounds(p.X), "shape": s, "refused": None})
    return things


def label(folder, nets=None, live=False, device="cuda:0", say=lambda share, left: None):
    """-> how many things"""
    folder = Path(folder)
    (folder / "room.new").write_bytes((folder / "room.json").read_bytes())  # what cannot be written is better known now than in half an hour
    z = np.load(folder / "seen.npz")
    z = {k: z[k] for k in z.files}  # each once
    P, pose = points(folder), z["pose"].reshape(-1, 4, 4)
    cubes = grid(z, device)
    far = cubes.far[tuple(((torch.from_numpy(P[:: max(1, len(P) // 50_000)]).to(device) - cubes.low) / cubes.size).long().clamp_min(0).clamp_max(torch.tensor(cubes.dim, device=device) - 1).T)]
    if len(P) and (far.abs() < 0.8).float().mean() < 0.9:  # a point lies within a cube of the surface, 0.4 of the band
        raise ValueError("seen.npz is not of this room")
    eyes = -np.einsum("nji,nj->ni", pose[:, :3, :3], pose[:, :3, 3])
    of, things = named(z, P, eyes, nets, live, device, say) if nets else (np.full(len(P), -1), [])
    torch.cuda.empty_cache()
    told = lambda a: (a[:, :3], a[:, 3], a[:, 4])  # noqa: E731
    n = write(folder, of, shaped(things, P, of, Scene(cubes, told(z["laser"]), told(z["held"]), eyes)))
    r = json.loads((folder / "room.json").read_text(encoding="utf8")) | {"things": n}
    (folder / "room.new").write_text(json.dumps(r, indent=1))
    os.replace(folder / "room.new", folder / "room.json")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("room")
    p.add_argument("--nets", metavar="HOME")
    p.add_argument("--live", action="store_true")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not (Path(a.room) / "seen.npz").is_file():
        p.error(f"{a.room}: no seen.npz, the room was built without --seen")
    t = time.monotonic()
    n = label(a.room, a.nets, a.live, a.device, lambda share, left: print(json.dumps({"share": round(share, 3), "left_s": round(left)}), flush=True))
    print(f"{n} things in {time.monotonic() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
