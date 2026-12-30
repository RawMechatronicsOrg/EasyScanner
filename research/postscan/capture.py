"""A capture (docs/CAPTURE.md) as these tools read it: the frames the flash lit while the scan ran."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import camera  # noqa: F401  (it puts research/ on the path)
import without
from shared.film import Film, pictures, records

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
        films = [Film(f) for f in self.folders]
        got = [_lit(f, seconds) for f in films]
        dark = [f for f, r in zip(self.folders, got) if not r]
        if len(dark) == len(got):
            raise SystemExit(f"{dark[0]}: no frame lit by the flash in the scan. These tools need the strobe: "
                             "in steady light the rows are seen at different moments, which they do not correct")
        for f in dark:
            print(f"! {f.name}: no frame lit by the flash, left out", flush=True)
        films, got = [f for f, r in zip(films, got) if r], [r for r in got if r]
        self.folders = [f.folder for f in films]
        self.folder = self.folders[0]
        rows = [(n, *x) for n, r in enumerate(got) for x in r]
        step = -(-len(rows) // most)
        step += step > 1 and step % 2 == 0  # odd: with the laser in every second frame an even one would take only those, or none
        rows = np.array(sorted(rows, key=lambda x: x[3]), np.int64)[::step]
        self.film, self.chunk, self.index, self.ts, self.laser = *rows[:, :4].T, rows[:, 4] > 0
        self.told = [p for f in self.folders if (p := without.find(f, told))]
        # what the results stand on: another part of the film, or other frames of it, is another scan
        self.what = [*(f.name for f in self.folders), len(rows), int(rows[0, 3]), int(rows[-1, 3]), *(p.stat().st_size for p in self.told)]
        self.board = films[0].board
        self.colour = films[0].config.get("laser", {}).get("color", "green")
        k = _lens(films[0])
        self.cam0 = np.r_[k["fx"], k["fy"], k["cx"], k["cy"], (k["dist"] + [0] * 5)[:5]]
        self.size = int(k["width"]), int(k["height"])
        # a folder has the calibrations as they were when the film began: the plane found within the first film is in the next
        plane = next((p for f in reversed(films) if (p := f.calibration("laser_plane.json"))), None)
        self.plane0 = np.r_[plane["n"], plane["d"]] if plane else None
        for f in films[1:]:
            o = _lens(f)
            if any(o[n] != k[n] for n in ("fx", "fy", "cx", "cy", "dist")):
                raise SystemExit(f"{f.folder}: the camera was calibrated anew since {self.folder.name}, the two do not go on with each other")

    def __len__(self):
        return len(self.ts)

    @property
    def board_size(self):
        """Width and height of the print, mm."""
        return self.board.size

    def flash_ms(self):
        """How long the flash of each frame was lit; nan where the log does not say."""
        out = np.full(len(self), np.nan)
        for n, folder in enumerate(self.folders):
            metas = Film(folder).metas
            for c in np.unique(self.chunk[self.film == n]):
                i = np.where((self.film == n) & (self.chunk == c))[0]
                rows = records(folder / f"video_{c:04d}.mp4")
                out[i] = [(metas.get(rows[j]["ts_ns"]) or {}).get("flash_ns") or np.nan for j in self.index[i]]
        return out / 1e6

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


def _lens(film):
    k = film.calibration("live_intrinsics.json")
    if k is None:
        raise SystemExit(f"{film.folder}: no live_intrinsics.json in calibration: the scan was made without a calibrated camera")
    return k


def _lit(film, seconds):
    """[(chunk, frame in it, time, laser on)] of the frames the flash lit while the scan ran."""
    if not film.logged:
        raise SystemExit(f"{film.folder}: no engine.jsonl, not a capture")
    start = next((t for name, t in film.commands if name == "SCAN_START" and t), None)
    stop = next((t for name, t in reversed(film.commands) if name == "SCAN_STOP"), None)
    if seconds:
        first = next(iter(film.metas))
        start, stop = first + int(seconds[0] * 1e9), first + int(seconds[1] * 1e9)
    rows = []
    for v in filter(Path.is_file, film.videos):        # a folder may have been copied in part
        for i, f in enumerate(records(v)):
            ts = f["ts_ns"]
            m = film.metas.get(ts, {})
            if "flash_at_ns" in m and (start is None or ts >= start) and (stop is None or ts <= stop):
                rows.append((int(v.stem[6:]), i, ts, m.get("laser", False)))
    return rows


def _chunk(job):
    folder, chunk, frames, index, work, args = job
    cv2.setNumThreads(1)
    want = dict(zip(index.tolist(), frames.tolist()))
    return [(want[i], work(want[i], im, *args)) for i, _, im in pictures(Path(folder) / f"video_{chunk:04d}.mp4", lambda i, _: i in want)]
