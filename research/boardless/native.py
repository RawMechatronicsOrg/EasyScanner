"""The tracker of `android/core/track`, in Rust, driven as the Python one is: `judge.py --tracker native` judges it on the same
films. Built first: `cargo build --release -p easyscanner-track` in `android/core`; `BOARDLESS_PIPE` names the program where it
is built elsewhere."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from geom import STILL
from tracker import Options, Out  # noqa: F401  (judge.py asks for Options)

EXE = "boardless-pipe" + (".exe" if os.name == "nt" else "")
HERE = Path(__file__).resolve().parents[2] / "android" / "core" / "target" / "release" / EXE
# what the Python one has and this has not, and the other way
OWN = {"level", "votes", "reach", "reach_most", "use_gyro", "use_shutter"}


def on_the_line(cam, plane, px):
    """The laser's line as the tracker takes it, (n, 5): where each of its points is seen, px, and where that is in the
    camera's frame, mm. `plane`: (n, d) of the laser's sheet there, n.X = d."""
    n, d = plane
    ray = np.c_[cam.rays(np.asarray(px, float)), np.ones(len(px))]
    return np.c_[px, ray * (d / (ray @ n))[:, None]]


class Tracker:
    def __init__(self, cam, gyro, opt=None, acc=None):
        opt = opt or Options()
        self.p = subprocess.Popen([os.environ.get("BOARDLESS_PIPE", HERE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        head = {
            "cam": dict(fx=cam.K[0, 0], fy=cam.K[1, 1], cx=cam.K[0, 2], cy=cam.K[1, 2], dist=[float(x) for x in cam.dist[:5]], width=cam.w, height=cam.h),
            "opt": {k: v for k, v in vars(opt).items() if k not in OWN},
            "gyro": gyro and dict(axes=gyro.R.tolist(), late=gyro.offset, bias=gyro.bias.tolist(), n=len(gyro.s)),
            "acc": acc and dict(axes=acc.axes.tolist(), lever=acc.lever.tolist(), late=acc.offset, n=len(acc.s)),
        }
        self._line(head)
        for s in (gyro, acc):
            if s:
                self.p.stdin.write(np.ascontiguousarray(s.s, "<f8").tobytes())
        self.pose, self.size = None, None

    def _line(self, o):
        self.p.stdin.write(json.dumps(o, default=float).encode() + b"\n")

    def step(self, frame, board=None, blocked=None):
        """`frame.laser`, where it is there: the points of the laser's line (`on_the_line`). What is told has `part`, the number of
        the part of the way it is in, and `joined`, [(part, (R, t))]: the parts laid on the map with this frame, by x_map = R x_part + t."""
        pose, m = board or (None, STILL)
        line = getattr(frame, "laser", None)
        self._line({"t": frame.t, "readout": frame.readout, "blocked": blocked is not None, "stripe": frame.stripe is not None, "laser": 0 if line is None else len(line),
                    "board": pose and dict(r=np.asarray(pose[0]).tolist(), t=np.asarray(pose[1]).tolist(), w=list(m.w), v=list(m.v))})
        for a in (frame.grey, blocked, frame.stripe):
            if a is not None:
                self.p.stdin.write(np.ascontiguousarray(a, np.uint8).tobytes())
        if line is not None:
            self.p.stdin.write(np.ascontiguousarray(line, "<f8").tobytes())
        self.p.stdin.flush()
        o = json.loads(self.p.stdout.readline())
        give = lambda p: p and (np.array(p["r"]), np.array(p["t"]))  # noqa: E731
        num = lambda v: float("nan") if v is None else v  # noqa: E731
        self.pose, self.size = give(o["believed"]), o["size"]
        out = Out(frame.i, frame.t, give(o["pose"]), o["how"], o["points"], num(o["rms"]), o["ms"], num(o["sure_mm"]), num(o["expected_px"]), o["looked"], o["found"], o["wide"])
        out.part, out.joined = o["part"], [(j["part"], give(j["by"])) for j in o["joined"]]
        return out

    def __del__(self):
        if getattr(self, "p", None):
            self.p.stdin.close()
            self.p.wait(5)
