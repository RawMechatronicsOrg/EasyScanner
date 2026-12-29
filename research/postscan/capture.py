"""A capture (docs/CAPTURE.md) as these tools read it: the frames the flash lit while the scan ran."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

WORKERS = max(1, (os.cpu_count() or 4) - 4)


class Capture:
    """`seconds`: (from, to) in the film instead of the time between the scan's start and stop. `most`: frames taken, evenly
    out of all; at 30 a second neighbours show nearly the same."""

    def __init__(self, folder, seconds=None, most=4000):
        self.folder = Path(folder)
        if not (self.folder / "engine.jsonl").exists():
            raise SystemExit(f"{folder}: no engine.jsonl, not a capture")
        lit, laser, config, start, stop, first, last = {}, {}, None, None, None, None, None
        for line in open(self.folder / "engine.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["k"] == "frame":
                last = r["ts_ns"]
                first = first or last
                lit[last], laser[last] = "flash_at_ns" in r["meta"], r["meta"].get("laser", False)
            elif r["k"] == "open":
                config = r["config"]
            elif r["k"] == "cmd" and r["name"] == "SCAN_START" and start is None:
                start = last
            elif r["k"] == "cmd" and r["name"] == "SCAN_STOP":
                stop = last
        if seconds:
            start, stop = first + int(seconds[0] * 1e9), first + int(seconds[1] * 1e9)
        self.chunks = sorted(int(p.stem[6:]) for p in self.folder.glob("video_*.mp4"))
        rows = []
        for c in self.chunks:
            for i, f in enumerate(json.loads((self.folder / f"video_{c:04d}.json").read_text())["frames"]):
                ts = f["ts_ns"]
                if lit.get(ts) and (start is None or ts >= start) and (stop is None or ts <= stop):
                    rows.append((c, i, ts, laser[ts]))
        if not rows:
            raise SystemExit(f"{folder}: no frame lit by the flash in the scan. These tools need the strobe: "
                             "in steady light the rows are seen at different moments, which they do not correct")
        rows = np.array(rows, np.int64)[::-(-len(rows) // most)]
        self.chunk, self.index, self.ts, self.laser = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3] > 0
        # what the results stand on: another part of the film, or other frames of it, is another scan
        self.what = [self.folder.name, len(rows), int(rows[0, 2]), int(rows[-1, 2])]
        self.board = config["board"]
        self.colour = config.get("laser", {}).get("color", "green")
        k = self._json("live_intrinsics.json")
        self.cam0 = np.r_[k["fx"], k["fy"], k["cx"], k["cy"], (k["dist"] + [0] * 5)[:5]]
        self.size = int(k["width"]), int(k["height"])
        plane = self._json("laser_plane.json", required=False)
        self.plane0 = np.r_[plane["n"], plane["d"]] if plane else None

    def _json(self, name, required=True):
        p = self.folder / "calibration" / name
        if p.exists():
            return json.loads(p.read_text())
        if required:
            raise SystemExit(f"{p} is missing: the scan was made without a calibrated camera")

    def __len__(self):
        return len(self.ts)

    def charuco(self):
        b = self.board
        return cv2.aruco.CharucoBoard((b["squares_x"], b["squares_y"]), float(b["square_mm"]), float(b["marker_mm"]),
                                      cv2.aruco.getPredefinedDictionary(b["dict"]))

    @property
    def board_size(self):
        """Width and height of the print, mm."""
        return self.board["squares_x"] * self.board["square_mm"], self.board["squares_y"] * self.board["square_mm"]

    def each(self, work, frames=None, *args):
        """work(frame number, BGR picture, *args) for the frames asked for, chunk by chunk on all cores; the results
        in the frames' order."""
        frames = np.arange(len(self)) if frames is None else np.asarray(frames)
        jobs = [(str(self.folder), int(c), frames[self.chunk[frames] == c], self.index[frames[self.chunk[frames] == c]],
                 work, args) for c in np.unique(self.chunk[frames])]
        with ProcessPoolExecutor(min(WORKERS, len(jobs))) as ex:
            got = dict(x for part in ex.map(_chunk, jobs) for x in part)
        missing = [int(f) for f in frames if f not in got]
        if missing:
            raise SystemExit(f"{len(missing)} frames could not be decoded, the first is number {missing[0]}")
        return [got[int(f)] for f in frames]


def _chunk(job):
    folder, chunk, frames, index, work, args = job
    cv2.setNumThreads(1)
    want, last, out = dict(zip(index.tolist(), frames.tolist())), int(index.max()), []
    film = cv2.VideoCapture(f"{folder}/video_{chunk:04d}.mp4")
    for i in range(last + 1):
        if not film.grab():
            break
        if i in want:
            out.append((want[i], work(want[i], film.retrieve()[1], *args)))
    return out
