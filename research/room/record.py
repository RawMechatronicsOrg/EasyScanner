"""A walk given to the net once and written down, so that every way of putting a room together is tried on the same depths.

    python record.py CAPTURE --way WAY.npz --walk WALK.json --farm FARM.json --out FOLDER [--only-part S S]
    python record.py --way-of BOARDLESS.jsonl WAY.npz

It runs the Scan Tool's own builder (../../scantool/build.py) on a recorded walk, as fast as the cards go and not at the camera's
pace, so nothing is late and nothing is left out however busy the machine is. FOLDER then has the room it built (room.json,
room.bin, room.ply, as ever) and the tape: tape.pkl, every.pkl and pictures.pkl, what bench.py reads. It is a film of somebody's home: keep it out of here.
The second form makes a WAY of what a live run's tracker wrote down (`boardless.jsonl` in the engine's folder).
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

SCANTOOL = Path(__file__).resolve().parents[2] / "scantool"
sys.path.insert(0, str(SCANTOOL))
import build  # noqa: E402
from settle import Past  # noqa: E402


def way_of(told, out):
    """`told`: the lines a live tracker left, one a frame; its frames where the map told the pose are those the room has."""
    r = [j for line in open(told, encoding="utf8") if "ts_ns" in (j := json.loads(line))]
    none = [[np.nan] * 3] * 3, [np.nan] * 3
    R = np.array([j.get("r") or none[0] for j in r], float)
    T = np.array([j.get("t") or none[1] for j in r], float)
    how = np.array([j["pose"] for j in r])
    here = np.where((how == "map")[:, None], T, np.nan)
    down = np.array([j.get("down") or none[1] for j in r], float)
    np.savez(out, down=down, ts=np.array([j["ts_ns"] for j in r], np.int64), R=R, T=here, how=how, believed_R=R, believed_T=T, sure_mm=np.array([np.nan if j.get("sure_mm") is None else j["sure_mm"] for j in r], float))


class All(Past):
    """Every picture as the card gave it back, and which of them the builder keeps to put the room together again."""

    def __init__(self):
        super().__init__()
        self.every = []

    def put(self, frame, always=False):
        n = len(self.frames)
        super().put(frame, always)
        frame.depth, frame.sure = frame.depth.copy(), frame.sure.copy()
        self.every.append((frame, len(self.frames) > n, always))


class Tape(build.Build):
    def __init__(self, a):
        super().__init__(a)
        self.past, self.farm.most = All(), 1 << 30
        self.jobs_given, self.small, self.filmed = [], {}, {}

    def send(self, batch):
        while self.farm.left() > 3 * len(self.farm.workers):
            time.sleep(0.02)
        put = self.farm.put

        def noted(job):
            self.farm.put = put
            new = [s.n for _, s, _ in batch]
            at = {json.dumps(p.tolist()): s for s in [*(s for s, _ in self.kept), *(s for _, s, _ in batch)] for k in s.turns for p in (s.turns[k][2],)}
            views = []
            begin = 0
            for size, K, pose in zip(job.head["bytes"], job.head["K"], job.head["poses"]):
                s = at[json.dumps(pose)]
                k = next(k for k, v in s.turns.items() if v[2].tolist() == pose)
                self.small.setdefault((s.n, k), job.body[begin:begin + size])
                begin += size
                views.append((s.n, k, np.array(K), np.array(pose)))
            self.jobs_given.append((new, views))
            put(job)
        self.farm.put = noted
        super().send(batch)

    def take(self, raw, sure, view, ruler, taken, who):
        n = len(self.past.frames)
        shot = taken[1]
        filmed = shot.filmed
        super().take(raw, sure, view, ruler, taken, who)
        if len(self.past.frames) > n:
            self.filmed[shot.n] = filmed

    def watch(self):
        """Known places are looked for; the room is put together anew only at the end."""
        while not self.stopped and not self.over:
            self.places.link(self.places.take(), self.mend)
            time.sleep(0.5)

    def show(self):
        pass

    def settle(self):
        # what live runs do several times on the way: the older pictures are held against each other again once the way is mended
        self.places.link(self.places.take(wait=True), self.mend)
        frame = lambda f: {k: getattr(f, k) for k in f.__dataclass_fields__}  # noqa: E731
        shot = lambda s: {"n": s.n, "t": s.t, "pose": s.pose, "line": s.line, "leg": s.leg, "doubt": s.doubt}  # noqa: E731
        tape = {
            "frames": [dict(frame(f), coloured=coloured) for f, kept, coloured in self.past.every if kept],
            "lines": self.past.lines,  # (n, t, X before the camera, pose)
            "held": [shot(s) for s in self.held],
            "K_small": self.walk.lens.K, "K_full": self.full.K, "told": self.walk.told,
            "keys": [dict(n=k.n, t=k.t, pose=k.pose, doubt=k.doubt, leg=k.leg, q=k.q, d=k.d.cpu().numpy(), z=k.z) for k in self.places.keys],
            "links": self.places.links, "begins": self.begins,
            "path": self.path, "room": (self.a.low, self.a.high, self.a.voxel),
            "jobs": self.jobs_given,
        }
        out = Path(self.a.out)
        with open(out / "tape.pkl", "wb") as f:
            pickle.dump(tape, f, protocol=5)
        with open(out / "every.pkl", "wb") as f:  # those the builder does not keep
            pickle.dump([dict(frame(f), coloured=coloured) for f, kept, coloured in self.past.every if not kept], f, protocol=5)
        with open(out / "pictures.pkl", "wb") as f:  # .jpg: `small` as the net is given them, by (number, quarters); `filmed` as they came
            pickle.dump({"small": self.small, "filmed": self.filmed}, f, protocol=5)
        print("the tape is written", flush=True)
        super().settle()


def main():
    if "--way-of" in sys.argv:
        return way_of(*sys.argv[2:4])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--way", required=True)
    p.add_argument("--walk", required=True)
    p.add_argument("--farm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only-part", type=float, nargs=2, default=(0.0, None), metavar="S")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    given = build.parser().parse_args([a.capture, "--way", a.way, "--walk", a.walk, "--farm", a.farm, "--out", a.out, "--rate", "30", "--pace", "1e6", "--start", str(a.only_part[0])])
    given.until = a.only_part[1]
    build.sized(given)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    b = Tape(given)
    try:
        b.run()
    finally:
        b.stopped = True
        b.farm.end()


if __name__ == "__main__":
    main()
