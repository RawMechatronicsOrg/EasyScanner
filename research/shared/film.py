"""A capture's files (docs/CAPTURE.md): the film with its frames' records, what the engine was told of them, the sensors."""

import json
from pathlib import Path

import cv2
import numpy as np

from shared.charuco import Board

IMU = np.dtype([("t", "<i8"), ("kind", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
GYRO, ACC = 1, 2


def objects(log):
    """The JSON objects of a file that grows line by line. A last line cut short, its writer died over it, is left out; so is
    a spoiled one before it, with a note."""
    with open(log, encoding="utf8", errors="replace") as lines:
        for n, line in enumerate(lines, 1):
            try:
                r = json.loads(line)
            except ValueError:
                r = None
            if isinstance(r, dict):
                yield r
            elif line.endswith("\n"):
                print(f"! {log}: line {n} is spoiled, left out", flush=True)


def records(video):
    """The records of a film file's frames, in its order."""
    return json.loads(Path(video).with_suffix(".json").read_text(encoding="utf8"))["frames"]


def pictures(video, want=None):
    """(number in the file, record, BGR picture) of the frames of one file of the film: all, or those
    `want(number, record)` says."""
    rows = records(video)
    take = [i for i, r in enumerate(rows) if r.get("ts_ns") and (want is None or want(i, r))]
    film = cv2.VideoCapture(str(video))
    for i in range(take[-1] + 1 if take else 0):
        if not film.grab():
            break
        if i == take[0]:
            take.pop(0)
            ok, im = film.retrieve()
            if not ok:
                break
            yield i, rows[i], im
    film.release()


class Film:
    """`videos`: its files. From the engine's log, where there is one: `config`; `metas`, what it knew of each frame, by its
    time; `commands`: (name, the last frame's time before it)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.videos = [f.with_suffix(".mp4") for f in sorted(self.folder.glob("video_*.json"))]
        self.config, self.metas, self.commands, last = {}, {}, [], None
        log = self.folder / "engine.jsonl"
        self.logged = log.is_file()
        if self.logged:
            for r in objects(log):
                if r["k"] == "frame":
                    last = r["ts_ns"]
                    self.metas[last] = r.get("meta") or {}
                elif r["k"] == "open":
                    self.config = r.get("config") or {}
                elif r["k"] == "cmd":
                    self.commands.append((r["name"], last))

    @property
    def board(self):
        b = self.config.get("board")
        return Board.of(b) if b else None

    def calibration(self, name):
        """A calibration file as it was when the film began, or None."""
        f = self.folder / "calibration" / name
        return json.loads(f.read_text(encoding="utf8")) if f.is_file() else None


def sensor(folder, kind):
    """(ns of the camera's clock, x y z) of every sample of one kind, by time: rad/s, or m/s2 with gravity's push in it."""
    parts = [np.zeros(0, IMU)]
    for f in sorted(Path(folder).glob("imu_*.bin")):
        b = f.read_bytes()
        n = 12 + int.from_bytes(b[8:12], "little")
        parts.append(np.frombuffer(b, IMU, offset=n, count=(len(b) - n) // IMU.itemsize))
    s = np.concatenate(parts)
    s = np.sort(s[s["kind"] == kind], order="t")
    # the sensors stamp the boot clock; a camera that does not lags it by the time spent asleep
    clocks = json.loads((Path(folder) / "capture.json").read_text(encoding="utf8"))["clocks"] if len(s) else {}
    lag = 0 if clocks.get("timestamp_source") == "realtime" else clocks.get("boot_minus_mono_ns") or 0
    return s["t"] - lag, np.stack([s["x"], s["y"], s["z"]], 1).astype(float)
