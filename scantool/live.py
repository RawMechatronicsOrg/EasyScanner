"""What a running `easyscanner-host live` sees (docs/REMOTE.md, `--view`), as `walk.py` gives a recorded walk: each frame with the
pose of the tracker that goes on without the board and with the laser's line. `replay --view` gives the same of a recording."""

import http.client
import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from walk import SIZE, UNTOLD, Lens, Rays, Shot, motion

# of the result's header (android/core/engine/src/frame_out.rs)
DETECTED, CAMERA, EULER, UNSURE, BY_MAP = 2, 4, 7, 72, 73
LASER = (9, 10, 11, 17, 18)  # the layers its line's pixels are in
GONE = 6.0  # s the host has not answered, and the stream is over
FPS = 30


def pose_of(head):
    """World to camera (4, 4), m, from a result's header: the camera's place in the board's frame, mm, and its turn."""
    r, p, y = np.radians(head[EULER:EULER + 3].astype(float))
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    axes = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = axes.T, -axes.T @ head[CAMERA:CAMERA + 3].astype(float) / 1000
    return P


def layers(floats, kinds):
    """The points of the layers asked for, (n, 2) px of the frame."""
    out, i = [], 0
    while i + 3 <= len(floats):
        kind, stride, n = (int(v) for v in floats[i:i + 3])
        if kind in kinds and stride == 2:
            out.append(floats[i + 3:i + 3 + 2 * n].reshape(n, 2))
        i += 3 + stride * n
    return np.concatenate(out).astype(float) if out else np.zeros((0, 2))


def bgr(planes, w, h, full_range):
    x = np.frombuffer(planes, np.uint8, w * h * 3 // 2).reshape(h * 3 // 2, w)
    if full_range:  # OpenCV takes 16 to 235
        v = np.arange(256)
        x = np.concatenate([cv2.LUT(x[:h], (16 + v * 219 / 255).round().astype(np.uint8)), cv2.LUT(x[h:], (128 + (v - 128) * 224 / 255).round().astype(np.uint8))])
    return cv2.cvtColor(x, cv2.COLOR_YUV2BGR_I420)


class Live:
    """`view`: the host's address; `calibrations`: the folder with live_intrinsics.json and laser_plane.json it runs with."""

    length = None  # of a live walk nobody knows it

    def __init__(self, view, calibrations, size=SIZE):
        read = lambda n: json.loads(Path(calibrations, n).read_text(encoding="utf8"))
        lens = read("live_intrinsics.json")
        self.told = {"lens": lens, "laser_plane": read("laser_plane.json"), "size": [int(lens["width"]), int(lens["height"])]}
        self.view, self.lens, self.rays, self.over = view, Lens(lens, size), Rays(self.told), threading.Event()  # `over`: somebody ends it

    def line(self, px):
        """u, v in the small picture and depth, m, of the line's pixels."""
        q = self.rays.normal(px)
        if not len(q):
            return np.zeros((0, 3))
        z = self.rays.d / np.maximum(q @ self.rays.n[:2] + self.rays.n[2], 1e-6) / 1000
        uv = self.lens.at(q)
        ok = (uv > 1).all(1) & (uv < [self.lens.w - 2, self.lens.h - 2]).all(1) & (z > 0.2) & (z < 6)
        return np.c_[uv[ok], z[ok]][np.argsort(px[ok, 0])]

    def shots(self, _start=0.0, _until=None, step=1):
        """Every `step`th frame as it comes, while the host is there: a phone out of Wi-Fi for a while comes back. The room begins
        where the map alone tells the pose."""
        ts, n, first, heard = 0, 0, None, time.monotonic()
        between = int((step - 0.5) / FPS * 1e9) if step > 1 else 0
        while not self.over.is_set() and time.monotonic() - heard < GONE:
            try:
                with urllib.request.urlopen(f"{self.view}/frame?after={ts + between if ts else 0}&full=1", timeout=3) as r:
                    status, b = r.status, r.read()
            except (OSError, http.client.HTTPException) as e:
                if isinstance(e, http.client.HTTPException):  # it is there, though it broke off in the middle
                    heard = time.monotonic()
                time.sleep(0.2)
                continue
            heard = time.monotonic()
            if status != 200:
                time.sleep(0.004)
                continue
            at = b.index(b"\n") + 1
            j = json.loads(b[:at])
            floats = np.frombuffer(b, "<f4", j["floats"], at)
            ts, head, n = j["ts_ns"], floats[:j["header"]], n + 1
            first = first or ts
            if not (head[BY_MAP] == 1 and np.isfinite(head[CAMERA:EULER + 3]).all()):
                yield Shot(n, (ts - first) / 1e9, None, np.eye(4), np.zeros((0, 3)), False, board=bool(head[DETECTED] == 1 and head[BY_MAP] != 1))
                continue
            im = bgr(memoryview(b)[at + 4 * j["floats"]:], j["w"], j["h"], j.get("full_range", False))
            yield Shot(n, (ts - first) / 1e9, self.lens(im), pose_of(head), self.line(layers(floats[j["header"]:], LASER)), True, im, unsure=float(np.nan_to_num(head[UNSURE], nan=UNTOLD)),
                       part=j.get("part", 0), laid=tuple((k["part"], motion(k["r"], k["t"])) for k in j.get("laid", ())), down=np.array(j["down"], float) if j.get("down") else None)
