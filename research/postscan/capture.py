"""A capture (docs/CAPTURE.md) as these tools read it: the frames the flash lit while the scan ran."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import without

WORKERS = max(1, (os.cpu_count() or 4) - 4)


class Capture:
    """`folders`: a capture, or several that go on with each other: the board, and the thing on it, lay still between them.
    `seconds`: (from, to) in the film of the only one, instead of the time between the scan's start and stop. `most`: frames
    taken, evenly out of all; at 30 a second neighbours show nearly the same. `told`: the log of the tracker that went on
    without the board (default: each live run's own, where there is one)."""

    def __init__(self, folders, seconds=None, most=4000, told=None):
        self.folders = [Path(f) for f in ([folders] if isinstance(folders, (str, Path)) else folders)]
        self.folder = self.folders[0]
        if len(self.folders) > 1 and (seconds or told):
            raise SystemExit("--seconds and --poses are of one capture")
        got = [_lit(f, seconds) for f in self.folders]
        dark = [f for f, (r, _) in zip(self.folders, got) if not r]
        if len(dark) == len(got):
            raise SystemExit(f"{dark[0]}: no frame lit by the flash in the scan. These tools need the strobe: "
                             "in steady light the rows are seen at different moments, which they do not correct")
        for f in dark:
            print(f"! {f.name}: no frame lit by the flash, left out", flush=True)
        self.folders, got = [f for f in self.folders if f not in dark], [g for g in got if g[0]]
        self.folder = self.folders[0]
        rows, configs = [(n, *x) for n, (r, _) in enumerate(got) for x in r], [c for _, c in got]
        rows = np.array(sorted(rows, key=lambda x: x[3]), np.int64)[::-(-len(rows) // most)]
        self.film, self.chunk, self.index, self.ts, self.laser = *rows[:, :4].T, rows[:, 4] > 0
        self.told = [p for f in self.folders if (p := without.find(f, told))]
        # what the results stand on: another part of the film, or other frames of it, is another scan
        self.what = [*(f.name for f in self.folders), len(rows), int(rows[0, 3]), int(rows[-1, 3]), *(p.stat().st_size for p in self.told)]
        config = configs[0]
        self.board = config["board"]
        self.colour = config.get("laser", {}).get("color", "green")
        k = self._json(self.folder, "live_intrinsics.json")
        self.cam0 = np.r_[k["fx"], k["fy"], k["cx"], k["cy"], (k["dist"] + [0] * 5)[:5]]
        self.size = int(k["width"]), int(k["height"])
        # a folder has the calibrations as they were when the film began: the plane found within the first film is in the next
        plane = next((p for f in reversed(self.folders) if (p := self._json(f, "laser_plane.json", required=False))), None)
        self.plane0 = np.r_[plane["n"], plane["d"]] if plane else None
        for f in self.folders[1:]:
            o = self._json(f, "live_intrinsics.json")
            if any(o[n] != k[n] for n in ("fx", "fy", "cx", "cy", "dist")):
                raise SystemExit(f"{f}: the camera was calibrated anew since {self.folder.name}, the two do not go on with each other")

    @staticmethod
    def _json(folder, name, required=True):
        p = folder / "calibration" / name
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
        where = np.stack([self.film[frames], self.chunk[frames]], 1)
        jobs = [(str(self.folders[f]), int(c), k, self.index[k], work, args) for f, c in np.unique(where, axis=0)
                for k in [frames[(where == (f, c)).all(1)]]]
        with ProcessPoolExecutor(min(WORKERS, len(jobs))) as ex:
            got = dict(x for part in ex.map(_chunk, jobs) for x in part)
        missing = [int(f) for f in frames if f not in got]
        if missing:
            raise SystemExit(f"{len(missing)} frames could not be decoded, the first is number {missing[0]}")
        return [got[int(f)] for f in frames]


def _lit(folder, seconds):
    """[(chunk, frame in it, time, laser on)] of the frames the flash lit while the scan ran; the engine's settings."""
    if not (folder / "engine.jsonl").exists():
        raise SystemExit(f"{folder}: no engine.jsonl, not a capture")
    lit, laser, config, start, stop, first, last = {}, {}, None, None, None, None, None
    for line in (folder / "engine.jsonl").read_text(encoding="utf-8").splitlines():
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
    rows = []
    for c in sorted(int(p.stem[6:]) for p in folder.glob("video_*.mp4")):
        for i, f in enumerate(json.loads((folder / f"video_{c:04d}.json").read_text())["frames"]):
            ts = f["ts_ns"]
            if lit.get(ts) and (start is None or ts >= start) and (stop is None or ts <= stop):
                rows.append((c, i, ts, laser[ts]))
    return rows, config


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
