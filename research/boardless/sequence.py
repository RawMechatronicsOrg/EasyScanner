"""What the tracker is given: frames with their times, the gyroscope, the camera, the board."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from geom import Camera  # and research/ on the path
from shared.charuco import Board
from shared.film import ACC, GYRO, Film, pictures, records, sensor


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
    told = Film(d)
    if not told.videos:
        raise SystemExit(f"{d}: no film")
    cap = json.loads((d / "capture.json").read_text(encoding="utf8"))
    times = [[r["ts_ns"] for r in records(v) if r.get("ts_ns")] for v in told.videos]
    w, h = cap["camera"]["video_size"]
    # a calibration's own film has none beside it: the phone's earlier one, from its greeting, or what the phone takes its lens for
    hello = cap["source"]["hello"]
    k = told.calibration("live_intrinsics.json") or (hello.get("calibration") or {}).get("live_intrinsics.json") or hello["engine_camera"]["guess"]
    base = times[0][0]

    def of(kind, unit):
        ns, x = sensor(d, kind)
        return np.c_[(ns - base) * 1e-9, x * unit]

    gyro, acc = of(GYRO, 1), of(ACC, 1000)
    # what the host knew of each frame: the readout measured, not the phone's, and the flash that lit it
    metas = told.metas
    strobed = any("flash_at_ns" in m for m in metas.values())
    first = np.cumsum([0] + [len(x) for x in times])

    def film(n):
        for j, (_, r, im) in enumerate(pictures(told.videos[n])):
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

    def frames(start=None, stop=None):
        """Every frame, or those of `start` <= t < `stop` (s of the camera's clock); `i` is the film's own number either way."""
        for n, x in enumerate(times):
            a, b = (x[0] - base) * 1e-9, (x[-1] - base) * 1e-9 + 0.1
            if (stop is None or a < stop) and (start is None or b >= start):
                for f, _ in film(n):
                    if (start is None or f.t >= start) and (stop is None or f.t < stop):
                        yield f

    return Sequence(d.name, Camera.of(k, w, h), told.board or Board(8, 10, 45.0, 33.3, 5), gyro, int(first[-1]), frames, film=film, films=[len(x) for x in times], acc=acc if len(acc) else None)
