"""The room for the phone's own screen (docs/STREAM.md, "CLOUD"): thinned to a dot every 2 cm here, and of these a map of at most 4000 dots, given to the host once a
second. The host hands it to the phone, whose hosted screen turns it in a small view. The walk comes first: where something is amiss here, the phone sees nothing new, and no more."""

import http.client
import threading
import time
import traceback
from urllib.parse import urlsplit

import numpy as np

from skin import KIND

APART = 0.02  # m between the dots
TOLD = np.dtype([("at", "u1", 3), ("seen", "u1"), ("n", "u1", 2), ("c", "<u2")])  # a dot as the phone gets it: 8 bytes, docs/STREAM.md
MOST = 4000  # dots of a CLOUD
STEPS = 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32, 0.40, 0.50, 0.65, 0.80, 1.0, 1.3, 1.6, 2.0  # m between those of the map: the finest that is few enough
GOOD, HERE, SELDOM = 3, 1, 0  # levels of its dots: green, amber, grey
EVERY_S = 1.0
UP = np.array([1, -1, -1], np.float32)  # the pieces of the room have z down


def unpacked(n):
    """The directions (k, 3) that skin.packed folded into two bytes."""
    xy = np.asarray(n, np.float32) / 127.5 - 1
    z = 1 - np.abs(xy).sum(1)
    t = np.maximum(-z, 0)[:, None]
    v = np.c_[xy - np.where(xy >= 0, t, -t), z]
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def folded(n):
    """The same as skin.packed, on the processor."""
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9)
    xy = np.where(n[:, 2:] < 0, (1 - np.abs(n[:, [1, 0]])) * np.where(n[:, :2] < 0, -1, 1), n[:, :2])
    return ((xy * 0.5 + 0.5) * 255).round().clip(0, 255).astype(np.uint8)


def thin(points, span, seen=255):
    """The points of a piece (skin.KIND, z down) as one dot in each cube of 2 cm (TOLD, z up), in the order of the cubes: the middle of what lies there."""
    p = points["p"].astype(np.float32) * (span / 65535)
    i = (p / APART).astype(np.int64)
    _, k, n = np.unique((i[:, 0] << 20) + (i[:, 1] << 10) + i[:, 2], return_inverse=True, return_counts=True)
    mean = lambda a: np.stack([np.bincount(k, a[:, j], len(n)) for j in range(3)], 1) / n[:, None]  # noqa: E731
    out = np.zeros(len(n), TOLD)
    at = (mean(p) * (255 / span)).round().clip(0, 255).astype(np.uint8)
    at[:, 1:] = 255 - at[:, 1:]
    out["at"], out["seen"], out["n"] = at, seen, folded(mean(unpacked(points["n"])) * UP)
    c = mean(points["c"].astype(np.float32)).round().astype(np.uint16)
    out["c"] = (c[:, 0] >> 3 << 11) | (c[:, 1] >> 2 << 5) | c[:, 2] >> 3
    return out


def few(X, step=STEPS[0], most=MOST):
    """The middles of the smallest cubes, none smaller than `step`, that hold the dots X (n, 3) in at most `most`; -> which dot stands for each, and the cubes' side."""
    for side in [s for s in STEPS if s >= step]:
        i = np.floor(X / side).astype(np.int64) + (1 << 19)
        _, k = np.unique((i[:, 0] << 40) + (i[:, 1] << 20) + i[:, 2], return_index=True)
        if len(k) <= most:
            break
    return k[:most], side


def here(place, ahead, up=np.array([0, 0, 1.0])):
    """Where the phone is and where it looks, as dots (n, 3), m: an arrow half a metre long."""
    side = np.cross(ahead, up)
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 0.1 else np.array([1.0, 0, 0])
    s = np.linspace(0, 1, 14)[:, None]
    tip = place + 0.5 * ahead
    return np.concatenate([place + 0.5 * s * ahead, *(tip + s * (0.18 * d * side - 0.18 * ahead) for d in (-1, 1))])


class OnPhone(threading.Thread):
    """Follows a build as a page would, and tells the host `at`."""

    def __init__(self, build, at):
        super().__init__(daemon=True, name="on-phone")
        self.build, self.host = build, urlsplit(at).netloc
        self.pieces, self.version, self.step, self.told, self.line = {}, 0, STEPS[0], None, None  # number of a piece: (its low corner, z up; its dots)

    def run(self):
        while not self.build.stopped:
            t = time.monotonic()
            try:
                self.follow()
                self.map()
            except (OSError, http.client.HTTPException):  # the host is gone, or not there yet
                self.line = None
            except LookupError as e:  # one from before all this
                print("the phone gets no map:", e, flush=True)
                return
            except Exception:  # the room goes on
                traceback.print_exc()
                self.line = None
            time.sleep(max(0.1, EVERY_S - (time.monotonic() - t)))

    def post(self, path, body):
        self.line = self.line or http.client.HTTPConnection(self.host, timeout=5)
        self.line.request("POST", path, body)
        r = self.line.getresponse()
        said = r.read()
        if r.status == 404:
            raise LookupError(f"the host knows no {path}")
        if r.status != 200:
            raise ValueError(f"{path}: {r.status} {said[:200]}")

    def follow(self):
        """Takes what has changed in the room, thinned. -> the numbers of these pieces"""
        g, new = self.build.grid(), []
        _, ny, nz = g["pieces"]
        while self.version < self.build.skin.version:
            self.version, body = self.build.skin.since(self.version)
            i = 0
            while i < len(body):
                number, n = np.frombuffer(body, "<i4", 2, i).tolist()
                new.append(number)
                if n:
                    low = np.array(g["low"]) + np.array([number // (ny * nz), number // nz % ny, number % nz]) * g["side"] - g["cube"]
                    low[1:] = -low[1:] - g["span"]
                    self.pieces[number] = low.astype(np.float32), thin(np.frombuffer(body, KIND, n, i + 8), g["span"])
                else:
                    self.pieces.pop(number, None)
                i += 8 + n * KIND.itemsize
        return new

    def map(self):
        """The whole room in a few dots, green, what was seen little grey, and an amber arrow where the phone is. One looks into it from above: its ceiling is left out."""
        span, pieces = self.build.grid()["span"], list(self.pieces.items())
        if not pieces:
            return
        X = np.concatenate([low + d["at"] * np.float32(span / 255) for _, (low, d) in pieces])
        open_ = np.nonzero(np.concatenate([unpacked(d["n"])[:, 2] for _, (_, d) in pieces]) > -0.6)[0]
        k, self.step = few(X[open_], self.step, MOST - 42)
        k = open_[k]
        seldom = set(self.build.skin.seldom() or ())
        level = np.repeat([SELDOM if i in seldom else GOOD for i, _ in pieces], [len(d) for _, (_, d) in pieces])[k]
        dots = np.c_[1000 * X[k], level]
        now = self.build.now()
        if now and now.get("pose"):
            P = np.array(now["pose"])
            h = here(P[:, 3], P[:, 2])
            dots = np.concatenate([dots, np.c_[1000 * h, np.full(len(h), HERE)]])
        body = dots.astype("<f4").tobytes()
        if body != self.told:
            self.post("/cloud", body)
            self.told = body
