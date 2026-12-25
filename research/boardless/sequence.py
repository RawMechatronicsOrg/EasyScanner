"""What the tracker is given: frames with their times, the gyroscope, the camera, the board."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from geom import Camera

IMU = np.dtype([("t", "<i8"), ("kind", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
GYRO = 1


@dataclass
class Board:
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    dict: int

    @property
    def size(self):
        return self.squares_x * self.square_mm, self.squares_y * self.square_mm

    def cv(self):
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_mm, self.marker_mm, cv2.aruco.getPredefinedDictionary(self.dict))

    def probes(self, height_mm):
        """Points of the working volume: over the board's middle part, from its face up to `height_mm`."""
        w, h = self.size
        g = np.meshgrid(np.linspace(0.2, 0.8, 3) * w, np.linspace(0.2, 0.8, 3) * h, -np.linspace(0, 1, 3) * height_mm, indexing="ij")
        return np.stack([a.ravel() for a in g], 1)


@dataclass
class Frame:
    i: int
    grey: np.ndarray
    # the middle of the exposure of the middle row, s of the camera's clock
    t: float
    exposure: float
    readout: float


@dataclass
class Sequence:
    """`frames()` gives each Frame in turn; `gyro` is (n, 4): s of the camera's clock, rad/s in the IMU's axes."""

    name: str
    cam: Camera
    board: Board
    gyro: np.ndarray
    n: int
    source: object
    # the true poses of a synthetic sequence, by frame; None for a recording
    truth: list | None = None
    notes: dict = field(default_factory=dict)

    def frames(self):
        return self.source()


def load(path):
    """An `easyscanner.capture.v1` folder (docs/CAPTURE.md), as `easyscanner-host live` writes it."""
    d = Path(path)
    if (d / "synth.json").is_file():
        import synth

        return synth.load(d)
    cap = json.loads((d / "capture.json").read_text(encoding="utf8"))
    records = []
    for f in sorted(d.glob("video_*.json")):
        s = json.loads(f.read_text(encoding="utf8"))
        records.append((d / s["file"], [r for r in s["frames"] if r.get("ts_ns")]))
    if not records:
        raise SystemExit(f"{d}: no film")
    w, h = cap["camera"]["video_size"]
    k = json.loads((d / "calibration" / "live_intrinsics.json").read_text(encoding="utf8"))
    base = records[0][1][0]["ts_ns"]
    imu = []
    for f in sorted(d.glob("imu_*.bin")):
        b = f.read_bytes()
        n = int.from_bytes(b[8:12], "little")
        imu.append(np.frombuffer(b, IMU, offset=12 + n, count=(len(b) - 12 - n) // IMU.itemsize))
    s = np.concatenate(imu) if imu else np.zeros(0, IMU)
    s = np.sort(s[s["kind"] == GYRO], order="t")
    # the sensors stamp the boot clock; a camera that does not lags it by the time spent asleep
    lag = 0 if cap["clocks"].get("timestamp_source") == "realtime" else cap["clocks"].get("boot_minus_mono_ns") or 0
    gyro = np.stack([(s["t"] - lag - base) * 1e-9, s["x"], s["y"], s["z"]], 1).astype(float)
    board = None
    log = d / "engine.jsonl"
    if log.is_file():
        with log.open(encoding="utf8") as fh:
            c = (json.loads(fh.readline()).get("config") or {}).get("board")
            board = Board(c["squares_x"], c["squares_y"], c["square_mm"], c["marker_mm"], c["dict"]) if c else None

    def frames():
        i = 0
        for film, rows in records:
            v = cv2.VideoCapture(str(film))
            for r in rows:
                ok, im = v.read()
                if not ok:
                    break
                e, sk = (r.get("exposure_ns") or 0) * 1e-9, (r.get("skew_ns") or 0) * 1e-9
                yield Frame(i, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (r["ts_ns"] - base) * 1e-9 + e / 2 + sk / 2, e, sk)
                i += 1
            v.release()

    return Sequence(d.name, Camera.of(k, w, h), board or Board(8, 10, 45.0, 33.3, 5), gyro, sum(len(r) for _, r in records), frames)
