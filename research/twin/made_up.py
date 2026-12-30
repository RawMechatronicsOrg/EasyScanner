"""Whether a room's twin sees what is there: the made-up room of ../pair, whose distances are known by a formula.

  python made_up.py OUT --pair ../pair --ask ".../twin-ask"

It writes that room as OUT/things.json (../../android/twin/README.md has the format), asks the twin along rays of a camera carried
through it, and says how far off the answers are. Wants torch for ../pair/scene.py; the processor will do. The board's sheet is bent
and no shape of the format, so rays that end on it are left out.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def things_of(solids, height):
    """The solids of scene.py, mm in the frame of a scan's .ply, as things in that of a room.ply, m: its zero is the board's upper corner."""
    out = []
    exact = {"error_mm": {"median": 0.0, "p90": 0.0, "points": 0}}
    for i, s in enumerate(solids):
        centre = ((np.array(s.centre) - [0, height, 0]) / 1000).tolist()
        R = np.asarray(s.R)
        if s.round:
            shape = {"kind": "cylinder", "centre": centre, "axis": R[:, 2].tolist(), "radius": s.half[0] / 1000, "height": 2 * s.half[2] / 1000}
        else:
            shape = {"kind": "box", "centre": centre, "size": (2 * np.array(s.half) / 1000).tolist(), "turn": quaternion(R)}
        out.append({"id": i, "name": "cylinder" if s.round else "box", "shape": shape | exact})
    return {"version": 1, "room": None, "points": 0, "things": out}


def quaternion(R):
    """(x, y, z, w) of a turn."""
    w, v = np.linalg.eigh(np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2]],
        [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], R[1, 2] + R[2, 1], R[0, 2] - R[2, 0]],
        [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], R[1, 0] - R[0, 1]],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]))
    return v[:, -1].tolist()


def ask(command, room, eyes, rays):
    """What the twin says to rays (n, 3) from `eyes` (n, 3), the board's frame, mm: far (n), normal (n, 3), number (n); nan where nothing."""
    # the program may be of another system than this one: it runs where the room is, and is given the file's bare name
    p = subprocess.run([*command, room.name], input=np.c_[eyes, rays].astype("<f8").tobytes(), stdout=subprocess.PIPE, cwd=room.parent, check=True)
    a = np.frombuffer(p.stdout, "<f8").reshape(-1, 5)
    return a[:, 0], a[:, 1:4], a[:, 4]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--pair", type=Path, default=Path(__file__).resolve().parent.parent / "pair")
    p.add_argument("--ask", required=True, help="the program, and what goes before it")
    p.add_argument("--places", type=int, default=300)
    a = p.parse_args()
    sys.path[:0] = [str(a.pair.resolve()), str(a.pair.resolve().parent)]
    import torch
    from scene import BOARD, FLIP, Scene, to_engine

    torch.set_num_threads(3)
    s, r = Scene("room", tile=64), np.random.default_rng(1)
    height = BOARD.size[1]
    a.out.mkdir(parents=True, exist_ok=True)
    room = a.out / "things.json"
    room.write_text(json.dumps(things_of(s.solids, height), indent=1))
    eyes = r.uniform([-1300, -1100, -500], [2500, 2100, 1600], (6 * a.places, 3))
    eyes = eyes[s.distance(eyes) > 60][:a.places]
    E, D = np.repeat(eyes, 1000, 0), r.normal(size=(1000 * len(eyes), 3))
    D /= np.linalg.norm(D, axis=1)[:, None]
    far, who = (np.concatenate(x) for x in zip(*((f.numpy(), w.numpy()) for f, w in (s.cast(s.put(E[i:i + 50_000]), s.put(D[i:i + 50_000])) for i in range(0, len(E), 50_000)))))
    paper = who == len(s.solids)
    R0, t0 = to_engine(np.eye(3), np.zeros(3))
    # a point X of the scene is R0' (X - t0) in the board's frame
    got, _, number = ask(a.ask.split(), room, (E - t0) @ R0, D @ FLIP)
    use = ~paper & (who >= 0)
    e = np.abs(got - far)[use]
    print(f"{use.sum()} rays from {len(eyes)} places, {paper.sum()} more end on the board's sheet; none missed: {bool(np.isfinite(got[use]).all())}")
    print(f"off by {np.median(e):.5f} mm at the median, {np.percentile(e, 99.9):.4f} in 999 of 1000, {e.max():.3f} at most; over 1 mm: {(e > 1).sum()}")
    print(f"the same thing: {100 * np.mean(number[use] == who[use]):.3f} %")
    if (e > 1).any():
        k = np.flatnonzero(use)[np.argsort(e)[::-1][:8]]
        for i in k:
            print(f"  from {E[i].round(1)} along {D[i].round(4)}: {got[i]:.2f} of {number[i]:.0f}, truly {far[i]:.2f} of {who[i]}")


if __name__ == "__main__":
    main()
