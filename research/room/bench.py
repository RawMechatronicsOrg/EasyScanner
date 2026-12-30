"""One measure for every way of putting a room together: a walk that record.py wrote down, what is held back of it, and how far a
room, or a way through it, is from that.

    python bench.py FOLDER [--hold tenth|spells] [--phase K] [--seed N]      the room as settle.py makes it: the numbers to beat
    python bench.py FOLDER --spread                                         the same by other pictures held back: what chance does

A trial is a few lines (`Mend` says where the cameras are after all, `lines` what the laser may tell):

    tape = load(FOLDER)
    told, held = tape.split("spells", 0)        # the laser's lines to be used, and those that nothing may be told of
    mend = tape.mended()                        # the way as places.py solves it
    room = make(tape, mend, told)               # the room as settle.py makes it, or your own
    print(judge(tape, room, mend, held))

What is measured, and what it cannot see:
- held: the laser's points held back, from the nearest point of the surface. `tenth`: of every tenth picture; the lines beside it are
  used and lie some 3 mm off, so it tells how well what the laser crossed is met. `spells`: of two seconds in every ten; where nothing else
  crossed the place, it tells what the net's depth is worth there. The poses are the trial's own, so a wall that stands twice shows
  only in the 90 %.
- near: those of them that the laser measured from less than 1.3 m. Its own error grows with the square of the range, so further off a good
  part of `held` is the laser's.
- laser: the held points from the laser's own of another time (20 s and more before or after), across the surface they lie on, both from less
  than 1.3 m. No depth of the net is in it: it is the way alone.
- cameras: from the reference's (reference.npz beside the tape: n, P world to camera), where there is one. shape: the same with the way laid upon the
  reference as a whole.
- flat: near, but measured across the surface: its points lie 15 mm apart, so the distance to the nearest is some 5 mm even from one without fault.
- pierced: the share of the near held points whose light would have had to come through a surface 3 to 30 cm before them: a sheet that is not there.
- twice: the share of the surface with another sheet 3 to 13 cm before or behind it that faces the same way. Thin things do so by
  right, and most of what it counts are such: a way 80 mm off changes it by a tenth. Do not lean on it.
- points: how much surface there is. A room can be made better by leaving out what is hard; this tells.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

SCANTOOL = Path(__file__).resolve().parents[2] / "scantool"
sys.path.insert(0, str(SCANTOOL))
from fuse import Room  # noqa: E402
from places import Key, Places  # noqa: E402
from settle import Frame, Mend, Ruler, again  # noqa: E402

BLOCK_S = 10.0  # chance is told by leaving out and doubling pieces of the walk so long
APART_S = 20.0  # the laser's lines so far apart are two visits
STEP = 5  # every so many of the held points
SHARP = 1.3  # m: a pixel of the laser's line is 11 mm of range at 1 m and 45 at 2 m; nearer than this it is a truth to a few mm


def centres(P):
    return -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])


class Tape(SimpleNamespace):
    """`frames`: settle.Frame of the pictures the builder keeps, `every`: of all that went through the net; `lines`: all the laser's
    lines, (n, t, points before the camera, the tracker's pose), those of the pictures held back among them."""

    def split(self, how="tenth", phase=None):
        """(the lines that may be used, those held back). `tenth` without a phase: those the builder held back."""
        if how == "tenth":
            at = {n: i for i, n in enumerate(self.numbers)}
            back = self.held_n if phase is None else {n for n in self.numbers if at[n] % 10 == phase}
        elif how == "spells":
            back = {a[0] for a in self.lines if (a[1] - 2 * (phase or 0)) % 10 < 2}
        else:
            raise ValueError(how)
        return [a for a in self.lines if a[0] not in back], [a for a in self.lines if a[0] in back]

    def places(self):
        """The pictures kept in full with their features and what they have in common, as places.py had them at the walk's end."""
        p = Places(self.K_full)
        p.keys = [Key(**{**{f: None for f in Key.__dataclass_fields__ if f not in k}, **k, "d": torch.from_numpy(k["d"]).to(p.device)}) for k in self.keys]
        p.links = dict(self.links)
        return p

    def mended(self):
        """The way mended by places.py, once and for all: every trial that does not mend it itself begins with the same."""
        f = self.folder / "mended.npz"
        if not f.exists():
            got = self.places().solve(Mend())
            np.savez(f, n=got[0], told=got[1], new=got[2])
        z = np.load(f)
        return Mend(z["n"], z["told"], z["new"], self.begins)


class _Out(pickle.Pickler):
    """Large arrays and pictures go into a file beside, so that whoever reads them maps that file: ten trials at once hold them once."""

    def __init__(self, f, big):
        super().__init__(f, protocol=5)
        self.big = big

    def persistent_id(self, x):
        if isinstance(x, np.ndarray) and x.nbytes > 4096 and x.dtype != object:
            x, told = np.ascontiguousarray(x), (x.dtype.str, x.shape)
        elif isinstance(x, bytes) and len(x) > 4096:
            x, told = np.frombuffer(x, np.uint8), None
        else:
            return None
        self.big.write(bytes(-self.big.tell() % 64))
        at = self.big.tell()
        x.tofile(self.big) if x.nbytes else None
        return at, x.nbytes, told


class _In(pickle.Unpickler):
    def __init__(self, f, big):
        super().__init__(f)
        self.big = big

    def persistent_load(self, x):
        at, size, told = x
        return self.big[at:at + size].view(told[0]).reshape(told[1]) if told else Picture(self.big, at, size)


class Picture:
    """A .jpg that is read when it is wanted: bytes(it)."""

    def __init__(self, big, at, size):
        self.where = big, at, size

    def __bytes__(self):
        big, at, size = self.where
        return big[at:at + size].tobytes()

    def __len__(self):
        return self.where[2]


def lean(file):
    """What a .pkl of the tape holds, its arrays mapped (writing to one changes it for the writer alone)."""
    file = Path(file)
    a, b = file.with_suffix(".lean"), file.with_suffix(".arrays")
    if not a.exists():
        with open(file, "rb") as f:
            x = pickle.load(f)
        with open(a.with_suffix(".new"), "wb") as f, open(b, "wb") as g:
            _Out(f, g).dump(x)
        a.with_suffix(".new").replace(a)
        del x
    with open(a, "rb") as f:
        return _In(f, np.memmap(b, np.uint8, "c")).load()


def load(folder, every=False):
    """`every`: also those pictures that the builder does not keep, some 1 GB of them."""
    folder = Path(folder)
    d = lean(folder / "tape.pkl")
    of = lambda x: Frame(**{k: x[k] for k in Frame.__dataclass_fields__})  # noqa: E731
    frames, rest = [of(x) for x in d["frames"]], []
    if every:
        rest = [of(x) for x in lean(folder / "every.pkl")]
    K = d["K_small"]
    before = lambda s: (np.c_[(s["line"][:, :2] - K[:2, 2]) / K[[0, 1], [0, 1]], np.ones(len(s["line"]))] * s["line"][:, 2:]).astype(np.float32)  # noqa: E731
    held = [(s["n"], s["t"], before(s)[::2], s["pose"]) for s in d["held"] if len(s["line"])]
    lines = sorted([*d["lines"], *held], key=lambda a: a[0])
    r = folder / "reference.npz"
    r = dict(np.load(r)) if r.exists() else None
    low, high, voxel = d["room"]
    return Tape(folder=folder, frames=frames, every=sorted([*frames, *rest], key=lambda f: f.n) if every else None, lines=lines, held_n={a[0] for a in held},
                numbers=[n for n, _ in d["path"]], path=d["path"], keys=d["keys"], links=d["links"], begins=d["begins"], K_small=K, K_full=d["K_full"],
                told=d["told"], jobs=d["jobs"], low=low, high=high, voxel=voxel, reference=r)


def pictures(folder):
    """.jpg, as bytes: `small`, upright as the net was given them, by (number, quarters turned); `filmed`, with the lens, of `frames`."""
    return {k: Pictures(v) for k, v in lean(Path(folder) / "pictures.pkl").items()}


class Pictures(dict):
    def __getitem__(self, k):
        return bytes(super().__getitem__(k))

    def get(self, k, other=None):
        return self[k] if k in self else other

    def items(self):
        return ((k, self[k]) for k in self)

    def values(self):
        return (self[k] for k in self)


def wait_for_card(gb, device="cuda:0"):
    """Several trials share the card: goes on when so much of it is free, and a gigabyte beside."""
    while torch.cuda.mem_get_info(device)[0] < (gb + 1) * 2**30:
        time.sleep(3 + 4 * np.random.random())


def make(tape, mend, lines, frames=None, seed=0, each=lambda frame, depth, line: None):
    """The room as settle.py makes it."""
    wait_for_card(2)
    torch.manual_seed(seed)
    room = Room(tape.low, tape.high, tape.voxel)
    again(room, tape.frames if frames is None else frames, mend, Ruler(lines, mend), each=each)
    return room


# ── what is measured ──

def world(lines, mend, step=1):
    """Where `mend` puts these lines' points: (n, 3), each one's time, and how far it was from the camera, m."""
    P = mend.poses([a[0] for a in lines], np.array([a[3] for a in lines]))
    some = [a[2][::step] for a in lines]
    X = np.concatenate([(x - p[:3, 3]) @ p[:3, :3] for x, p in zip(some, P)])
    return X, np.repeat([a[1] for a in lines], [len(x) for x in some]), np.concatenate([x[:, 2] for x in some])


@torch.inference_mode()
def _look(room, X):
    """The grid between its cubes at X (n, 3): how far, how it grows (n, 3), and whether all eight about it are known."""
    q = (X - room.low) / room.size - 0.5
    i = q.floor().long()
    ok = ((i >= 0) & (i < torch.tensor(room.dim, device=X.device) - 1)).all(1)
    i = torch.where(ok[:, None], i, 0)
    f = q - i
    d, seen = torch.zeros((len(X), 2, 2, 2), device=X.device), ok.clone()
    for a in range(8):
        x, y, z = a >> 2 & 1, a >> 1 & 1, a & 1
        k = i[:, 0] + x, i[:, 1] + y, i[:, 2] + z
        d[:, x, y, z] = room.far[k]
        seen &= room.weight[k] > 2
    u, v, w = f.T
    xx = d[:, 1] - d[:, 0]
    c = d[:, 0] + xx * u[:, None, None]
    yy = c[:, 1] - c[:, 0]
    e = c[:, 0] + yy * v[:, None]
    g = torch.stack([_two(xx, v, w), yy[:, 0] * (1 - w) + yy[:, 1] * w, e[:, 1] - e[:, 0]], 1)
    return e[:, 0] * (1 - w) + e[:, 1] * w, g, seen


def _two(x, v, w):
    return (x[:, 0, 0] * (1 - v) + x[:, 1, 0] * v) * (1 - w) + (x[:, 0, 1] * (1 - v) + x[:, 1, 1] * v) * w


@torch.inference_mode()
def twice(room, many=100_000, seed=0):
    """The share of the surface that has a second sheet 30 to 130 mm before or behind it, facing the same way; and how far off that is, mm."""
    P = torch.from_numpy(room.surface()[0]).to(room.device)
    if not len(P):
        return 0.0, None
    P = P[torch.from_numpy(np.random.default_rng(seed).permutation(len(P))[:many]).to(room.device)]
    N = torch.nn.functional.normalize(_look(room, P)[1], dim=1)
    at = torch.full((len(P),), torch.inf, device=P.device)
    for side in (-1, 1):
        d = torch.arange(0.025, 0.1351, 0.005, device=P.device)
        last = None
        for x in d:
            now = _look(room, P + side * x * N)
            if last is not None:
                a, b = (last, now) if side > 0 else (now, last)  # b is further out
                sheet = last[2] & now[2] & (a[0] < 0) & (b[0] >= 0) & (b[0] - a[0] < 1.5) & ((torch.nn.functional.normalize(now[1], dim=1) * N).sum(1) > 0.85)
                at = torch.where(sheet, torch.minimum(at, x), at)
            last = now
    hit = torch.isfinite(at)
    return float(hit.float().mean()), float(at[hit].median() * 1000) if hit.any() else None


@torch.inference_mode()
def _flat(room, X, S):
    """How far the points X are from the surface whose nearest points are S, along its normal there, m; where S is over 25 mm aside, from S itself."""
    S, V = torch.from_numpy(S).to(room.device), torch.from_numpy((X - S).astype(np.float32)).to(room.device)
    N = torch.nn.functional.normalize(_look(room, S)[1], dim=1)
    n, far = (V * N).sum(1).abs(), V.norm(dim=1)
    return torch.where((far**2 - n**2).clamp(min=0).sqrt() < 0.025, n, far).cpu().numpy()


@torch.inference_mode()
def pierced(room, X, eye):
    """Of these laser points the share whose light, on its way back to the camera at `eye`, would have to go through a surface of the room 30 to 300 mm
    before the point: a sheet that is not there. (X, eye: (n, 3))"""
    x, e = (torch.from_numpy(np.asarray(a, np.float32)).to(room.device) for a in (X, eye))
    way = torch.nn.functional.normalize(e - x, dim=1)
    last, hit = None, torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for d in torch.arange(0.03, 0.3001, 0.006, device=x.device):
        far, _, seen = _look(room, x + d * way)
        if last is not None:
            hit |= last[1] & seen & (last[0] < 0) & (far >= 0) & (far - last[0] < 1.5)  # out of a thing into the open, towards the camera
        last = far, seen
    return float(hit.float().mean())


def across(X, t, Y, s):
    """How far the points X (taken at t) are from the surface that the points Y (taken at s, 20 s and more off) lie on, m. NaN where there is none."""
    out = np.full(len(X), np.nan)
    if not len(X) or not len(Y):
        return out
    for a in np.arange(np.floor(s.min() / APART_S) * APART_S, s.max() + 1, APART_S):
        y = Y[(s >= a) & (s < a + APART_S)]
        i = np.flatnonzero((t < a - APART_S) | (t > a + 2 * APART_S))
        if len(y) < 24 or not len(i):
            continue
        d, k = cKDTree(y).query(X[i], 24, distance_upper_bound=0.13, workers=-1)
        full = np.isfinite(d).all(1)
        i, p = i[full], y[k[full]]
        if not len(i):
            continue
        m = p.mean(1)
        e, v = np.linalg.eigh(np.einsum("nki,nkj->nij", p - m[:, None], p - m[:, None]) / 24)
        n = v[:, :, 0]
        off = np.einsum("ni,ni->n", X[i] - m, n)
        aside = np.linalg.norm(X[i] - m - off[:, None] * n, axis=1)
        flat = (e[:, 0] < 0.05 * e[:, 1]) & (e[:, 1] > 0.004**2) & (aside < 0.03)
        i, off = i[flat], np.abs(off[flat])
        out[i] = np.fmin(out[i], off)  # of several visits the one that agrees best: a thing before a wall is seen by some only
    return out


def judge(tape, room, mend, held, lines=None, name=None):
    """All the numbers of a room and of its way. `lines`: those that were used, for `laser`; without `room` the way alone is judged."""
    began, s, more = time.time(), {}, {}
    X, t, z = world(held, mend, STEP)
    if room is not None:
        S = room.surface()[0]
        d, k = cKDTree(S).query(X, distance_upper_bound=0.3, workers=-1) if len(S) else (np.full(len(X), np.inf), None)
        near, sharp = np.isfinite(d), z < SHARP
        more["held"], more["near"] = (t, np.where(near, d, 0.3)), (t[sharp], np.where(near, d, 0.3)[sharp])
        s |= {"held_median_mm": _mm(np.median(d[near])), "held_p90_mm": _mm(np.quantile(d[near], 0.9)), "held_within_20_mm": _share((d < 0.02).mean()), "held_none_within_50_mm": _share((d > 0.05).mean())}
        s |= {"near_median_mm": _mm(np.median(d[near & sharp])), "near_p90_mm": _mm(np.quantile(d[near & sharp], 0.9)), "near_none_within_50_mm": _share((d[sharp] > 0.05).mean())}
        flat = d.copy()
        flat[near] = _flat(room, X[near], S[k[near]]) if near.any() else 0
        more["flat"] = t[sharp], np.minimum(flat, 0.3)[sharp]
        s |= {"flat_median_mm": _mm(np.median(flat[near & sharp])), "flat_p90_mm": _mm(np.quantile(flat[near & sharp], 0.9))}
        P = mend.poses([a[0] for a in held], np.array([a[3] for a in held]))
        eye = np.repeat(centres(P), [len(a[2][::STEP]) for a in held], 0)
        s["pierced"] = _share(pierced(room, X[sharp], eye[sharp]))
        share, off = twice(room)
        s |= {"twice": _share(share), "twice_at_mm": None if off is None else round(off), "points": len(S)}
    if lines is not None:
        Y, u, far = world(lines, mend, 3)
        k, y = np.flatnonzero(z < SHARP), far < SHARP
        d = across(X[k], t[k], Y[y], u[y])
        ok = np.isfinite(d)
        more["laser"] = t[k][ok], d[ok]
        if ok.any():
            s |= {"laser_median_mm": _mm(np.median(d[ok])), "laser_p90_mm": _mm(np.quantile(d[ok], 0.9)), "laser_beyond_25_mm": _share((d[ok] > 0.025).mean()), "laser_points": int(ok.sum())}
    if tape.reference is not None:
        r = tape.reference
        told = dict(tape.path)
        k = [i for i, n in enumerate(r["n"]) if n in told]
        P = mend.poses(r["n"][k], np.array([told[n] for n in r["n"][k]]))
        d = np.linalg.norm(centres(P) - centres(r["P"][k]), axis=1)
        turn = np.degrees(np.arccos(((np.einsum("nij,nij->n", P[:, :3, :3], r["P"][k][:, :3, :3]) - 1) / 2).clip(-1, 1)))
        s |= {"cameras_median_mm": _mm(np.median(d)), "cameras_p90_mm": _mm(np.quantile(d, 0.9)), "cameras_worst_mm": _mm(d.max()), "cameras_turn_p90_deg": round(float(np.quantile(turn, 0.9)), 2)}
        c, e = centres(P), centres(r["P"][k])  # the same with the way laid upon the reference as a whole: its shape, wherever it stands
        near = d <= np.quantile(d, 0.9)
        u, _, v = np.linalg.svd((c[near] - c[near].mean(0)).T @ (e[near] - e[near].mean(0)))
        turn_all = (u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v).T
        shape = np.linalg.norm((c - c[near].mean(0)) @ turn_all.T + e[near].mean(0) - e, axis=1)
        s |= {"shape_median_mm": _mm(np.median(shape)), "shape_p90_mm": _mm(np.quantile(shape, 0.9)), "shape_worst_mm": _mm(shape.max())}
        when = {f[0]: f[1] for f in tape.lines}
        more["cameras"] = np.array([when.get(n, 0.0) for n in r["n"][k]]), d
    s["judged_in_s"] = round(time.time() - began, 1)
    return Score(s, more, name)


def _mm(x):
    return round(1000 * float(x), 1)


def _share(x):
    return round(float(x), 4)


class Score(dict):
    def __init__(self, numbers, arrays=None, name=None):
        super().__init__(numbers)
        self.arrays, self.name = arrays or {}, name

    def __str__(self):
        return (f"{self.name}: " if self.name else "") + json.dumps(self)

    def write(self, file, **about):
        """A line of a ledger."""
        with open(file, "a", encoding="utf8") as f:
            f.write(json.dumps({"name": self.name, **about, **self}, ensure_ascii=False) + "\n")

    def against(self, other, rounds=300, seed=0):
        """What this has over `other` (below zero: this one is nearer), mm, with the range that chance would give in 95 of 100: pieces of the
        walk of ten seconds are drawn anew, the same for both. Both must be of the same held points."""
        out, rng = {}, np.random.default_rng(seed)
        for k in self.arrays.keys() & other.arrays.keys():
            (t, a), (s, b) = self.arrays[k], other.arrays[k]
            piece, piece_b = (t / BLOCK_S).astype(int), (s / BLOCK_S).astype(int)
            all_of_them = np.unique(piece)
            of, of_b = [np.flatnonzero(piece == p) for p in all_of_them], [np.flatnonzero(piece_b == p) for p in all_of_them]
            for word, q in (("median", 0.5), ("p90", 0.9)):
                d = []
                for _ in range(rounds):
                    j = rng.integers(0, len(of), len(of))
                    d.append(np.quantile(a[np.concatenate([of[x] for x in j])], q) - np.quantile(b[np.concatenate([of_b[x] for x in j])], q))
                out[f"{k}_{word}_mm"] = [_mm(np.quantile(a, q) - np.quantile(b, q)), *(_mm(x) for x in np.quantile(d, [0.025, 0.975]))]
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--hold", default="tenth", choices=("tenth", "spells"))
    p.add_argument("--phase", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spread", action="store_true")
    p.add_argument("--ledger", help="a file to write the numbers to")
    a = p.parse_args()
    tape = load(a.folder)
    runs = [(h, k, k) for h in ("tenth", "spells") for k in range(5)] if a.spread else [(a.hold, a.phase, a.seed)]
    mend, got = tape.mended(), []
    for how, phase, seed in runs:
        began = time.time()
        told, held = tape.split(how, phase)
        room = make(tape, mend, told, seed=seed)
        s = judge(tape, room, mend, held, told, f"settle.py, {how} {phase}")
        s["made_in_s"] = round(time.time() - began - s["judged_in_s"], 1)
        print(s, flush=True)
        got.append((how, s))
        if a.ledger:
            s.write(a.ledger, tape=Path(a.folder).name)
        del room
    if a.spread:
        for how in ("tenth", "spells"):
            some = [s for h, s in got if h == how]
            print(how, {k: f"{np.mean(v):.4g} ± {np.std(v, ddof=1):.2g}" for k in some[0] if not k.endswith("_s") and None not in (v := [s[k] for s in some])}, flush=True)


if __name__ == "__main__":
    main()
