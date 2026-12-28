"""What the tracker is given: frames with their times, the gyroscope, the camera, the board."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from geom import Camera

IMU = np.dtype([("t", "<i8"), ("kind", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
GYRO, ACC = 1, 2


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
    # 255 where the laser's stripe is (it moves with the camera, not with the scene), or None
    stripe: np.ndarray | None = None
    # False: a strobed run's frame that no flash lit
    lit: bool = True
    ts_ns: int = 0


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
    # of a recording: `film(k)` gives each (Frame, bgr) of its k-th file, `films` how many frames each has
    film: object = None
    films: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    # (n, 4): s of the camera's clock, mm/s2 in the IMU's axes, gravity's push in it; None where there was none
    acc: np.ndarray | None = None

    def frames(self, start=None, stop=None):
        return self.source(start, stop)


def stripe(bgr, grow=13):
    """255 on the green laser's stripe and `grow` / 2 px about it: greener than red, and than its surroundings."""
    x = bgr[:, :, 1].astype(np.float32) - bgr[:, :, 2]
    m = ((x - cv2.blur(x, (41, 41)) > 14) & (x > 20)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.dilate(m, np.ones((grow, grow), np.uint8))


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
    k = d / "calibration" / "live_intrinsics.json"
    # a calibration's own film has none beside it: the phone's earlier one, from its greeting
    k = json.loads(k.read_text(encoding="utf8")) if k.is_file() else cap["source"]["hello"]["calibration"]["live_intrinsics.json"]
    base = records[0][1][0]["ts_ns"]
    imu = []
    for f in sorted(d.glob("imu_*.bin")):
        b = f.read_bytes()
        n = int.from_bytes(b[8:12], "little")
        imu.append(np.frombuffer(b, IMU, offset=12 + n, count=(len(b) - 12 - n) // IMU.itemsize))
    s = np.concatenate(imu) if imu else np.zeros(0, IMU)
    # the sensors stamp the boot clock; a camera that does not lags it by the time spent asleep
    lag = 0 if cap["clocks"].get("timestamp_source") == "realtime" else cap["clocks"].get("boot_minus_mono_ns") or 0

    def sensor(kind):
        q = np.sort(s[s["kind"] == kind], order="t")
        return np.stack([(q["t"] - lag - base) * 1e-9, q["x"], q["y"], q["z"]], 1).astype(float)

    gyro, acc = sensor(GYRO), sensor(ACC) * [1, 1000, 1000, 1000]
    board = None
    log = d / "engine.jsonl"
    # what the host knew of each frame: the readout measured, not the phone's, and the flash that lit it
    metas = {}
    if log.is_file():
        with log.open(encoding="utf8") as fh:
            c = (json.loads(fh.readline()).get("config") or {}).get("board")
            board = Board(c["squares_x"], c["squares_y"], c["square_mm"], c["marker_mm"], c["dict"]) if c else None
            for line in fh:
                if line.startswith('{"k":"frame"'):
                    x = json.loads(line)
                    metas[x["ts_ns"]] = x.get("meta") or {}
    strobed = any("flash_at_ns" in m for m in metas.values())

    first = np.cumsum([0] + [len(rows) for _, rows in records])

    def film(n):
        path, rows = records[n]
        v = cv2.VideoCapture(str(path))
        for j, r in enumerate(rows):
            ok, im = v.read()
            if not ok:
                break
            m = metas.get(r["ts_ns"], {})
            e, sk = (r.get("exposure_ns") or 0) * 1e-9, m.get("skew_ns", r.get("skew_ns") or 0) * 1e-9
            t = (r["ts_ns"] - base) * 1e-9
            lit = "flash_at_ns" in m
            if lit:
                # the flash falls while every row is open: one moment for the whole picture
                t, e, sk = t + m["flash_at_ns"] * 1e-9, m["flash_ns"] * 1e-9, 0.0
            else:
                t += e / 2 + sk / 2
            yield Frame(int(first[n]) + j, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), t, e, sk, stripe(im) if m.get("laser") else None, lit or not strobed, r["ts_ns"]), im
        v.release()

    def frames(start=None, stop=None):
        """Every frame, or those of `start` <= t < `stop` (s of the camera's clock); `i` is the film's own number either way."""
        for n, (_, rows) in enumerate(records):
            a, b = (rows[0]["ts_ns"] - base) * 1e-9, (rows[-1]["ts_ns"] - base) * 1e-9 + 0.1
            if (stop is None or a < stop) and (start is None or b >= start):
                for f, _ in film(n):
                    if (start is None or f.t >= start) and (stop is None or f.t < stop):
                        yield f

    return Sequence(d.name, Camera.of(k, w, h), board or Board(8, 10, 45.0, 33.3, 5), gyro, int(first[-1]), frames, film=film, films=[len(r) for _, r in records], acc=acc if len(acc) else None)
