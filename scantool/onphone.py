"""The room for the phone's own screen (docs/STREAM.md, "ROOM", "POSE", "CLOUD"). It is thinned to a dot every 2 cm here and given to the host (docs/REMOTE.md, `--view`), which
hands it on: piece by piece to a phone that lays it over its picture, with where the tracker's way lies in it by now; and once a second as a map of at most 4000 dots, which the
hosted screen turns in a small view. The walk comes first: where something is amiss here, the phone sees nothing new, and no more."""

import http.client
import json
import os
import struct
import threading
import time
import traceback
from urllib.parse import urlsplit

import numpy as np

from wire import KIND

APART = 0.02  # m between the dots
TOLD = np.dtype([("at", "u1", 3), ("seen", "u1"), ("n", "u1", 2), ("c", "<u2")])  # a dot as the phone gets it: 8 bytes, docs/STREAM.md
MOST = 4000  # dots of a CLOUD
STEPS = 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32, 0.40, 0.50, 0.65, 0.80, 1.0, 1.3, 1.6, 2.0  # m between those of the map: the finest that is few enough
GOOD, HERE, SELDOM = 3, 1, 0  # levels of its dots: green, amber, grey
TICK_S, PIECES_S, MAP_S = 0.05, 0.25, 1.0  # how often it is looked where the way lies, what is new in the room, and the map is made anew
AT_ONCE = 100_000  # bytes of pieces given to the host at a time
JUMP_MM, JUMP_DEG = 3.0, 0.1  # the mended way moves the phone by more than that at once: then its picture is to glide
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


def alike(a, b):
    """Whether two thinnings of a piece show the same: the same cubes, and in each the dot hardly moved."""
    return len(a) == len(b) and bool((a["seen"] == b["seen"]).all()) and int(np.abs(a["at"].astype(int) - b["at"]).max(initial=0)) <= 4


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


class TooOld(Exception):
    """The host is one from before all this."""


class OnPhone(threading.Thread):
    """Follows a build as a page would, and tells the host `at`."""

    def __init__(self, build, at):
        super().__init__(daemon=True, name="on-phone")
        self.build, self.host = build, urlsplit(at).netloc
        self.pieces, self.version, self.step, self.told, self.line = {}, 0, STEPS[0], None, None  # number of a piece: (its low corner, z up; its dots)
        self.room = int.from_bytes(os.urandom(4), "little") | 1  # its number: another walk is another room
        self.draws, self.owed = False, set()  # whether the phone lays the room over its picture, and the pieces the host does not have yet
        self.lies, self.mended, self.said = None, 0, -np.inf  # (part of the walk, where it lies) as it was told last, how often it jumped, when it was told

    def run(self):
        due = [0.0, 0.0]
        while not self.build.stopped:
            try:
                self.mend()
                now = time.monotonic()
                if now >= due[0]:
                    due[0] = now + PIECES_S
                    self.follow()
                    self.give()
                if now >= due[1]:
                    due[1] = now + MAP_S
                    self.map()
            except (OSError, http.client.HTTPException):  # the host is gone, or not there yet
                self.line = None
                time.sleep(0.5)
            except TooOld as e:
                print("the phone gets nothing of the room:", e, flush=True)
                return
            except Exception:  # the room goes on
                traceback.print_exc()
                self.line = None
                time.sleep(1)
            time.sleep(TICK_S)

    def post(self, path, body):
        self.line = self.line or http.client.HTTPConnection(self.host, timeout=5)
        self.line.request("POST", path, body)
        r = self.line.getresponse()
        said = r.read()
        if r.status == 404:
            raise TooOld(f"the host knows no {path}")
        if r.status != 200:
            raise ValueError(f"{path}: {r.status} {said[:200]}")
        self.draws = json.loads(said).get("draws", False)

    def mend(self):
        """Tells where the way of the newest frame lies in the room, when that is another place than it was, and once a second so as to hear whether the phone draws."""
        got = self.build.where_way_lies()
        if got is None:
            return
        pose, part, by = got
        new = self.lies is None or part != self.lies[0] or (by is None) != (self.lies[1] is None)
        if not new and by is not None:
            now, was = np.linalg.inv(pose @ by), np.linalg.inv(pose @ self.lies[1])
            mm, deg = 1000 * np.linalg.norm(now[:3, 3] - was[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(now[:3, :3].T @ was[:3, :3]) - 1) / 2, -1, 1)))
            new = mm > 0.5 or deg > 0.02
            self.mended += mm > JUMP_MM or deg > JUMP_DEG
        if not new and time.monotonic() - self.said < 1:
            return
        lens = {k: self.build.walk.told["lens"][k] for k in ("width", "height", "fx", "fy", "cx", "cy", "dist")}
        self.post("/mend", json.dumps({"room": self.room, "mended": int(self.mended), "part": part, "by": None if by is None else by[:3].tolist(), "lens": lens}))
        self.lies, self.said = (part, by), time.monotonic()

    def give(self):
        """The pieces that the host does not have yet, while the phone draws them."""
        span = self.build.where_pieces_lie()["span"]
        while self.draws and self.owed:
            some, size = [], 0
            for i in self.owed:
                low, dots = self.pieces.get(i, (np.zeros(3), b""))
                some.append((i, struct.pack("<ifffI", i, *low, len(dots)) + bytes(dots)))
                size += len(some[-1][1])
                if size > AT_ONCE:
                    break
            self.post("/room", struct.pack("<IffI", self.room, span, APART, len(some)) + b"".join(b for _, b in some))
            self.owed -= {i for i, _ in some}

    def follow(self):
        """Takes what has changed in the room, thinned. -> the numbers of these pieces"""
        g, new = self.build.where_pieces_lie(), []
        _, ny, nz = g["pieces"]
        if self.version == self.build.skin.version:
            return new
        seldom = set(self.build.skin.seldom() or ())
        while self.version < self.build.skin.version:
            self.version, body = self.build.skin.since(self.version)
            i = 0
            while i < len(body):
                number, n = np.frombuffer(body, "<i4", 2, i).tolist()
                new.append(number)
                if n:
                    low = np.array(g["low"]) + np.array([number // (ny * nz), number // nz % ny, number % nz]) * g["side"] - g["cube"]
                    low[1:] = -low[1:] - g["span"]
                    dots = thin(np.frombuffer(body, KIND, n, i + 8), g["span"], 0 if number in seldom else 255)
                    if number not in self.pieces or not alike(self.pieces[number][1], dots):
                        self.pieces[number] = low.astype(np.float32), dots
                        self.owed.add(number)
                elif self.pieces.pop(number, None):
                    self.owed.add(number)
                i += 8 + n * KIND.itemsize
        return new

    def map(self):
        """The whole room in a few dots, green, what was seen little grey, and an amber arrow where the phone is. One looks into it from above: its ceiling is left out."""
        span, pieces = self.build.where_pieces_lie()["span"], list(self.pieces.items())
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
