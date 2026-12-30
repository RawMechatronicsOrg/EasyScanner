"""What the programs here share: where a scan lies, its parts loaded without touching them, and a quiet way to run on a computer
somebody works on.

`WORK/scans.json` says which scans: {"name": {"post": folder of postscan.py, "captures": [folders with the film]}}. All results go
to WORK/name."""

import json
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("NETDEPTH_THREADS", 3))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(k, str(THREADS))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "postscan"), str(HERE.parent.parent / "scantool"), str(HERE.parent)]


def quiet():
    """Below normal priority and THREADS processors, for this process and those it starts."""
    import psutil
    p = psutil.Process()
    if os.name == "nt":
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        p.nice(10)
    every = list(range(psutil.cpu_count()))
    p.cpu_affinity(every[-THREADS:])
    cv2.setNumThreads(THREADS)


quiet()
import capture  # noqa: E402
import cloud  # noqa: E402
import laser  # noqa: E402
import mesh  # noqa: E402

capture.WORKERS = THREADS
cloud.nb.set_num_threads(THREADS)


class Scan:
    """A scan that postscan.py has been through; nothing in its folder is written to."""

    def __init__(self, work, name):
        import board
        self.name, self.dir = name, Path(work) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        told = json.loads((Path(work) / "scans.json").read_text(encoding="utf-8"))[name]
        self.post, self.captures = Path(told["post"]), told["captures"]
        w = self.post / "work"
        self.report = json.loads((self.post / "report.json").read_text(encoding="utf-8"))
        self.poses = board.Poses.load(w / "poses.npz")
        self.surface = dict(np.load(w / "surface.npz"))
        self.mesh = mesh.Mesh.load(w / "mesh.npz")
        self.height = laser.paper_grid(self.poses.paper(), self.report["board_mm"])
        self.ground = cloud.Ground(self.surface["mask"], self.surface["origin"], self.height)

    def stripes(self):
        return laser.Stripes.load(self.post / "work" / "stripes.npz")

    def frames(self):
        """The folder of postscan's own frames, or of those pictures.py took where it has none."""
        w = self.post / "work"
        return w if (w / "pictures.npy").exists() else self.dir

    def capture(self):
        """The film with its frames counted as they were when the poses were made: which of them are taken has changed since."""
        cap = capture.Capture(self.captures if len(self.captures) > 1 else self.captures[0], most=10**9)
        on = self.report["poses"]["on"]
        many, last = on[len(self.captures)], on[len(self.captures) + 2]
        for step in (1, 2, 3, 4, 5):
            if len(cap.ts[::step]) == many and cap.ts[::step][-1] == last:
                for of in ("film", "chunk", "index", "ts", "laser", "own", "phone", "flash"):
                    setattr(cap, of, getattr(cap, of)[::step])
                return cap
        raise SystemExit(f"{self.name}: the film is not the one the poses were made from: {on}")


class Turn:
    """So many minutes of a computer that others wait for: `over` when the next piece, as long as the longest so far, would not fit."""

    def __init__(self, minutes=None):
        self.end, self.last, self.longest = minutes and time.time() + 60 * minutes, None, 0

    def over(self):
        now = time.time()
        if self.last:
            self.longest = max(self.longest, now - self.last)
        self.last = now
        if self.end and now + self.longest > self.end:
            print("the turn is over, more is left to do", flush=True)
            return True
        return False


def scans(work):
    return list(json.loads((Path(work) / "scans.json").read_text(encoding="utf-8")))
