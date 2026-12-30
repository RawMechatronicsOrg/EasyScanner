"""A recorded walk and the room that was made of it, as this study asks for them: a frame's picture, the moment it shows, the pose
the tracker had for it live and the one the walk was mended to later, the lens, the gyroscope. World: the room's own, metres, OpenCV's axes."""

import json
import sys
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path += [str(RESEARCH.parent / "scantool"), str(RESEARCH), str(RESEARCH / "boardless")]  # both of the first and the last have a walk.py
from gyro import Gyro, NOMINAL  # noqa: E402
from shared.film import GYRO, objects, pictures, records, sensor  # noqa: E402

KIND = np.dtype([("p", "<u2", 3), ("n", "u1", 2), ("c", "u1", 3), ("who", "u1")])  # a point as scantool/skin.py packs it
PIECE = 16  # cubes along a side of a piece (scantool/fuse.py, BLOCK)


def unpacked(n):
    """The directions (k, 3) that `packed` of scantool/skin.py folded into two bytes."""
    xy = np.asarray(n, np.float32) / 255 * 2 - 1
    z = 1 - np.abs(xy).sum(1)
    t = np.maximum(-z, 0)[:, None]
    v = np.c_[xy - np.where(xy >= 0, t, -t), z]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def pieces(blob, grid):
    """What `/room/cloud` answers, without the version before it, or a room.bin: {number of a piece: its points, as KIND has them}, and
    where a piece's low corner is."""
    at, out = 0, {}
    while at < len(blob):
        i, n = np.frombuffer(blob, "<i4", 2, at)
        out[int(i)] = np.frombuffer(blob, KIND, n, at + 8)
        at += 8 + n * KIND.itemsize
    _, ny, nz = grid["pieces"]
    low = lambda i: np.array(grid["low"]) + np.array([i // (ny * nz), i // nz % ny, i % nz]) * grid["side"] - grid["cube"]  # noqa: E731
    return out, low


def room(folder):
    """The points of a room.bin: places (n, 3) m, normals (n, 3), colours (n, 3) RGB."""
    grid = json.loads((Path(folder) / "room.json").read_text(encoding="utf8"))["grid"]
    b = (Path(folder) / "room.bin").read_bytes()
    # /cloud puts the version before the pieces, 8 bytes; build.py writes room.bin through the same function
    got, low = pieces(b[8:], grid)
    X = np.concatenate([low(i) + q["p"].astype(np.float32) / 65535 * grid["span"] for i, q in got.items()]).astype(np.float32)
    q = np.concatenate(list(got.values()))
    return X, unpacked(q["n"]), q["c"].copy()


class Lens:
    """The phone's lens for a film of its size, or for the same picture `s` times as large."""

    def __init__(self, told, s=1.0):
        self.w, self.h = round(told["width"] * s), round(told["height"] * s)
        self.f = np.array([told["fx"], told["fy"]]) * s
        self.c = (np.array([told["cx"], told["cy"]]) + 0.5) * s - 0.5  # a pixel's middle stays its middle
        self.dist = np.r_[told["dist"], np.zeros(5)][:5]
        # beyond the picture the polynomial turns back upon itself: no ray further out than the furthest corner is drawn
        r = np.linspace(0, 1.6, 1601)
        k1, k2, _, _, k3 = self.dist
        bent = r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)
        back = np.nonzero(np.diff(bent) <= 0)[0]
        self.most = float(r[back[0]]) if len(back) else 1.6

    def matrix(self):
        return np.array([[self.f[0], 0, self.c[0]], [0, self.f[1], self.c[1]], [0, 0, 1.0]])


class Walked:
    """`capture`: its folder; `way`: an .npz of the tracker's poses (research/room/record.py, --way-of); `mended`: the poses of places.py, a mended.npz, or None."""

    def __init__(self, capture, way, mended=None):
        self.folder = Path(capture)
        told = json.loads((self.folder / "walk.json").read_text(encoding="utf8"))
        self.told, self.lens = told, Lens(told["lens"])
        w = np.load(way)
        self.ts, R, T = w["ts"].astype(np.int64), w["believed_R"], w["believed_T"] / 1000
        self.how = w["how"].astype(str)
        self.live = np.tile(np.eye(4), (len(self.ts), 1, 1))
        self.live[:, :3, :3], self.live[:, :3, 3] = R, T
        self.known = np.isfinite(w["T"]).all(1) & np.isfinite(R).all((1, 2))
        self.mended = self.live.copy()
        if mended is not None:
            from settle import Mend  # the card is asked for nothing: it only bends the way

            z = np.load(mended)
            begins = self.begins()
            m = Mend(z["n"], z["told"], z["new"], begins)
            k = np.nonzero(self.known)[0]
            self.mended[k] = m.poses(k, self.live[k])
        self.at = {int(t): i for i, t in enumerate(self.ts)}
        self.records = {int(r["ts_ns"]): r for v in self.videos() for r in records(v)}
        log = self.folder / "engine.jsonl"
        self.lit = {int(r["ts_ns"]): int(r["meta"]["flash_at_ns"]) for r in objects(log) if r.get("k") == "frame" and "flash_at_ns" in (r.get("meta") or {})}

    def begins(self):
        """The frames at which the tracker began a map anew: after the board had told the pose."""
        by_board = self.how == "board"
        return [int(i) for i in np.nonzero(by_board[:-1] & ~by_board[1:])[0] + 1]

    def videos(self):
        return sorted(self.folder.glob("video_*.mp4"))

    def moment(self, i):
        """s of the camera's clock at which frame `i` was taken: its flash, or the middle of its exposure and its readout."""
        t = int(self.ts[i])
        return (t + self.lit.get(t, 31_325_000)) / 1e9

    def gyro(self):
        """The gyroscope in the camera's frame. Its axes, its delay and its bias are fitted to the walk's own poses: a phone has them from its
        calibration (imu_calib.json)."""
        t, w = sensor(self.folder, GYRO)
        g = Gyro(np.c_[t / 1e9, w], NOMINAL)
        k = np.nonzero(self.known)[0][::3]
        g.rms_deg = g.calibrate([self.moment(i) for i in k], self.mended[k][:, :3, :3])
        return g

    def frames(self, want):
        """(number, BGR as filmed) of the frames in `want`, in the film's order."""
        want = set(int(i) for i in want)
        for v in self.videos():
            if any(self.at.get(int(r["ts_ns"])) in want for r in records(v)):
                for _, r, im in pictures(v, lambda _, r: self.at.get(r["ts_ns"]) in want):
                    yield self.at[r["ts_ns"]], im
