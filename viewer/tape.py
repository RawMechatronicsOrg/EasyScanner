"""The feed of a scan (docs/LIVE_FEED.md) written down, and played again: so nobody has to scan to work on what reads it.

    python tape.py record TAPE [--room http://127.0.0.1:8770/room] [--host http://127.0.0.1:8192]
    python tape.py play TAPE [--port 8872] [--host-port 8892] [--pace 1] [--start S] [--again]
    python tape.py make TAPE [--seconds 20] [--step 0.01]

`record` asks a scan that goes on, as a window beside it would, until the room is finished or nobody answers any more. `play` answers in its place, on ports of
its own: http://127.0.0.1:8872/room/state, /room/cloud, /room/now, and on the other port /frame. `make` writes the tape of a room that is made up, 4 x 3 x 2.5 m,
with a table in it: what the tests know the size of.

A tape is one record after another: a line of JSON, {"at": seconds, "path": "/state", "bytes": n}, and n bytes, the answer, packed by zlib. Of a real walk it is a film
of somebody's home: keep it outside of the repository.
"""

import argparse
import http.client
import json
import struct
import sys
import threading
import time
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

DOT = np.dtype([("p", "<u2", 3), ("n", "u1", 2), ("c", "u1", 3), ("who", "u1")])  # scantool/skin.py, KIND
GONE = 15.0  # s nobody has answered, and the scan is over
MOST = 256 << 20  # bytes of one answer: a finished room of 20 million points comes in one


def get(url, limit=5):
    with urllib.request.urlopen(url, timeout=limit) as r:
        return r.read() if r.status == 200 else b""


def pieces(body):
    """What an answer of /cloud holds: (its version, [(number, the bytes of its points)])."""
    out, i = [], 8
    while i < len(body):
        number, n = struct.unpack_from("<ii", body, i)
        if n < 0 or i + 8 + 12 * n > len(body):
            raise ValueError(f"piece {number} has {n} points")
        out.append((number, body[i + 8:i + 8 + 12 * n]))
        i += 8 + 12 * n
    return struct.unpack_from("<q", body)[0], out


def records(file):
    """(seconds, path, answer) of a tape, the earliest first."""
    with open(file, "rb") as f:
        while line := f.readline():
            j = json.loads(line)
            z = zlib.decompressobj()
            body = z.decompress(f.read(j["bytes"]), MOST)
            if not z.eof:
                raise ValueError(f"{file}: an answer at {j['at']} s breaks off, or is larger than {MOST >> 20} MB")
            yield j["at"], j["path"], body


class Writer:
    def __init__(self, file):
        self.f, self.lock, self.begun, self.counts = open(file, "wb"), threading.Lock(), time.monotonic(), {}

    def put(self, path, body, at=None):
        packed = zlib.compress(body, 1)
        with self.lock:
            line = {"at": round(time.monotonic() - self.begun if at is None else at, 3), "path": path, "bytes": len(packed)}
            self.f.write(json.dumps(line).encode() + b"\n" + packed)
            n, size = self.counts.get(path, (0, 0))
            self.counts[path] = n + 1, size + len(body)

    def close(self):
        with self.lock:
            self.f.close()


# ── from a scan to a tape ──


def record(a):
    out, over, heard = Writer(a.tape), threading.Event(), {"at": time.monotonic(), "ever": False}

    def every(seconds, what):
        def go():
            while not over.is_set():
                t = time.monotonic()
                try:
                    what()
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                over.wait(max(0.002, seconds - (time.monotonic() - t)))
        threading.Thread(target=go, daemon=True).start()

    version, frame, last = [-1], [0], [0]

    def room():
        body = get(f"{a.room}/state")
        s = json.loads(body)
        if not s.get("grid"):
            return
        heard["at"], heard["ever"] = time.monotonic(), True
        out.put("/state", body)
        while s["version"] > version[0]:
            b = get(f"{a.room}/cloud?have={version[0]}")
            if len(b) < 9:
                break
            version[0] = struct.unpack_from("<q", b)[0]
            out.put("/cloud", b)
        if "size_mm" in s:  # build.py says it last of all
            over.set()

    def now():
        if b := get(f"{a.room}/now?after={last[0]}"):
            last[0] = json.loads(b)["n"]
            out.put("/now", b)

    def picture():
        if b := get(f"{a.host}/frame?after={frame[0]}"):
            frame[0] = json.loads(b[:b.index(b"\n")])["ts_ns"]
            out.put("/frame", b)

    every(0.4, room), every(1 / 30, now)
    if a.pictures:
        every(1 / a.pictures, picture)
    try:
        while not over.wait(1.0):
            if heard["ever"] and time.monotonic() - heard["at"] > GONE:
                break
    except KeyboardInterrupt:
        pass
    over.set()
    time.sleep(0.3)
    out.close()
    print(f"{a.tape}: {time.monotonic() - out.begun:.0f} s, " + ", ".join(f"{k} {n} times, {size / 1e6:.0f} MB" for k, (n, size) in sorted(out.counts.items())))


# ── from a tape to whoever asks ──


class Player:
    """What the feed would say `at` seconds into the tape. The versions of the pieces are its own, so that who comes late gets all of them."""

    def __init__(self, file, pace=1.0, start=0.0, again=False):
        self.file, self.pace, self.start, self.again = file, pace, start, again
        self.lock, self.begun = threading.Lock(), None
        self.wind()

    def wind(self):
        self.left, self.next = records(self.file), None
        self.state, self.now, self.frame, self.pieces, self.version, self.over = b"", b"", b"", {}, 0, False
        self.step()

    def step(self):
        self.next = next(self.left, None)
        self.over = self.next is None

    def at(self):
        if self.begun is None:  # it begins when somebody asks
            self.begun = time.monotonic() - self.start / self.pace
        return (time.monotonic() - self.begun) * self.pace

    def run_to(self, t):
        while self.next and self.next[0] <= t:
            _, path, body = self.next
            if path == "/cloud":
                for number, dots in pieces(body)[1]:
                    self.version += 1
                    self.pieces[number] = self.version, dots
            elif path == "/state":
                self.state = body
            elif path == "/now":
                self.now = body
            else:
                self.frame = body
            self.step()
        if self.over and self.again:
            self.wind()
            self.begun = time.monotonic()

    def answer(self, path, asked):
        with self.lock:
            self.run_to(self.at())
            if path == "/state":
                return json.dumps(json.loads(self.state) | {"version": self.version}).encode() if self.state else b"{}"
            if path == "/now":
                return self.now if self.now and json.loads(self.now)["n"] > asked else b""
            if path == "/frame":
                return self.frame if self.frame and json.loads(self.frame[:self.frame.index(b"\n")])["ts_ns"] > asked else b""
            new = sorted((v, i, b) for i, (v, b) in self.pieces.items() if v > asked)
        out, size, version = [], 0, asked
        for v, i, b in new:
            out += [struct.pack("<ii", i, len(b) // 12), b]
            size, version = size + len(b), v
            if size > 6_000_000:
                break
        return struct.pack("<q", version) + b"".join(out)


def serve(player, port, paths):
    """Answers `paths`, {what is asked for: what of the tape that is}, on `port` of this computer; 0: on a free one."""
    class Page(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if self.headers.get("Host") not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
                return self.send_error(403)
            if path not in paths:
                return self.send_error(404)
            number = query.partition("&")[0].partition("=")[2]
            body = player.answer(paths[path], int(number) if number.lstrip("-").isdigit() else 0)
            self.send_response(204 if paths[path] == "/frame" and not body else 200)  # the host says so, the guide and the builder do not
            self.send_header("Content-Type", "application/json" if paths[path] in ("/state", "/now") else "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except ConnectionError:  # whoever asked is gone
                self.close_connection = True

    class Server(ThreadingHTTPServer):
        daemon_threads, allow_reuse_address = True, False

    s = Server(("127.0.0.1", port), Page)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


ROOM = {f"{p}/{k}": f"/{k}" for p in ("", "/room") for k in ("state", "cloud", "now")}  # as the builder has them, and as the guide hands them on


def play(a):
    p = Player(a.tape, a.pace, a.start, a.again)
    room, host = serve(p, a.port, ROOM), serve(p, a.host_port, {"/frame": "/frame"})
    print(f"http://127.0.0.1:{room.server_port}/room, http://127.0.0.1:{host.server_port}/frame. It begins when it is asked. Ctrl+C ends it.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


# ── a room made up ──

SIZE = np.array([4.0, 3.0, 2.5])  # length, width, height, m
TABLE = np.array([1.2, 0.6, 0.75])  # its top is one sheet, nothing under it
BLOCK, FINE = 16, 3  # scantool/fuse.py, skin.py
LENS = {"width": 1440, "height": 1080, "fx": 1080.0, "fy": 1080.0, "cx": 719.5, "cy": 539.5, "dist": [0.0] * 5}


def packed(n):
    """Directions (k, 3) as skin.py packs them."""
    n = n / np.abs(n).sum(1, keepdims=True)
    xy = np.where(n[:, 2:] < 0, (1 - np.abs(n[:, [1, 0]])) * np.where(n[:, :2] < 0, -1.0, 1.0), n[:, :2])
    return ((xy * 0.5 + 0.5) * 255).round().astype(np.uint8)


def sheets(step):
    """The room's surface as skin.py leaves it, one point for each `step` x `step` of a sheet: (places, normals into the room, colours), z down."""
    P, N, C = [], [], []

    def sheet(low, high, normal, colour):
        low, high, a = np.array(low, float), np.array(high, float), int(np.argmax(np.abs(normal)))
        u, v = (k for k in range(3) if k != a)
        x, y = np.meshgrid(*(np.arange(low[k] + step / 2, high[k], step) for k in (u, v)), indexing="ij")
        p = np.full((x.size, 3), low[a])
        p[:, u], p[:, v] = x.ravel(), y.ravel()
        checks = 0.8 + 0.2 * ((np.floor(p[:, u] / 0.25) + np.floor(p[:, v] / 0.25)) % 2)
        P.append(p), N.append(np.tile(normal, (len(p), 1))), C.append(np.clip(np.array(colour) * checks[:, None], 0, 255))

    (x, y, z), t = SIZE / 2, TABLE
    floor, top = 0.0, -SIZE[2]
    sheet([-x, -y, floor], [x, y, floor], [0, 0, -1.0], [120, 92, 66])
    sheet([-x, -y, top], [x, y, top], [0, 0, 1.0], [205, 205, 200])
    for s, colour in ((-1, [170, 176, 160]), (1, [150, 168, 186])):
        sheet([s * x, -y, top], [s * x, y, floor], [-s * 1.0, 0, 0], colour)
        sheet([-x, s * y, top], [x, s * y, floor], [0, -s * 1.0, 0], [186, 160, 140] if s > 0 else [160, 150, 172])
    sheet([-0.2, -y + 0.2, -t[2]], [-0.2 + t[0], -y + 0.2 + t[1], -t[2]], [0, 0, -1.0], [196, 132, 62])
    return np.concatenate(P), np.concatenate(N), np.concatenate(C)


def area():
    """What `sheets` has of surface, m²."""
    x, y, z = SIZE
    return 2 * (x * y + x * z + y * z) + TABLE[0] * TABLE[1]


def walk(t, seconds):
    """Where the phone is at `t`, camera to world, x right, y down, z ahead, in the room with z up: once round the middle, looking outwards."""
    a = 2 * np.pi * t / seconds
    ahead = np.array([np.cos(a), np.sin(a), 0.12 * np.sin(5 * a)])
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return np.c_[right, np.cross(ahead, right), ahead, [0.6 * np.cos(a), 0.4 * np.sin(a), 1.4]]


def make(a):
    step, seconds = a.step, a.seconds
    side, cube = BLOCK * FINE * step, FINE * step
    low, high = np.array([-3.0, -3, -3]), np.array([3.0, 3, 1])
    n = np.ceil((high - low) / side).astype(int)
    P, N, C = sheets(step)
    b = np.floor((P - low) / side + 1e-9).astype(int)
    number = (b[:, 0] * n[1] + b[:, 1]) * n[2] + b[:, 2]
    span = (BLOCK + 2) * cube
    dots = np.zeros(len(P), DOT)
    dots["p"] = ((P - (low + b * side - cube)) / span * 65535).round().clip(0, 65535)
    dots["n"], dots["c"] = packed(N), C
    dots["who"] = number % 2
    order = np.argsort(number, kind="stable")
    ids, first = np.unique(number[order], return_index=True)
    parts = np.split(dots[order], first[1:])
    middles = np.array([P[order][k].mean(0) for k in np.split(np.arange(len(P)), first[1:])]) * [1, -1, -1]
    # a piece comes when the phone first looks at it, or at the end
    turns = np.linspace(0, seconds, 200)
    poses = np.array([walk(t, seconds) for t in turns])
    d = middles[None] - poses[:, None, :, 3]
    seen = np.einsum("tpi,ti->tp", d, poses[:, :, 2]) / np.linalg.norm(d, axis=2) > 0.8
    comes = np.where(seen.any(0), turns[seen.argmax(0)], seconds)
    out, version, points = Writer(a.tape), 0, 0
    grid = {"low": low.tolist(), "pieces": n.tolist(), "side": side, "cube": cube, "span": span, "step": step}
    done, path, walked = np.zeros(len(ids), bool), [], 0.0
    for i, t in enumerate(np.arange(0, seconds + 1.01, 0.1)):
        now, over = walk(min(t, seconds), seconds), bool(t > seconds)
        walked += np.linalg.norm(now[:, 3] - path[-1]) if path else 0.0
        path.append(now[:, 3])
        rays = np.array([[x, 0.2, 1.0] for x in np.linspace(-0.6, 0.6, 60)]) @ now[:, :3].T
        with np.errstate(divide="ignore"):  # where the laser's line falls: on the first wall
            far = np.min([np.where(rays[:, k] > 0, (h - now[k, 3]) / rays[:, k], (l - now[k, 3]) / rays[:, k]) for k, (l, h) in enumerate(((-2, 2), (-1.5, 1.5), (0, 2.5)))], 0)
        if not over:
            out.put("/now", json.dumps({"n": i + 1, "t": round(t, 3), "age_ms": 30, "sure": True, "pose": now.round(5).tolist(), "unsure_mm": 1.5, "line": (now[:, 3] + far[:, None] * rays).round(3).tolist()}).encode(), t)
        if i % 5:
            continue
        new = np.flatnonzero((comes <= t) & ~done)
        if len(new):
            version, done[new], points = version + len(new), True, points + sum(len(parts[k]) for k in new)
            out.put("/cloud", struct.pack("<q", version) + b"".join(struct.pack("<ii", ids[k], len(parts[k])) + parts[k].tobytes() for k in new), t)
        s = {"feed": 1, "out": "made-up", "frames": 30 * i // 10, "used": 27 * i // 10, "t": round(t, 2), "since": 0.0, "walked_m": round(walked, 2), "length": None, "points": points, "version": version, "over": over, "waiting": 0, "dropped": 0, "behind_ms": 400,
             "drawn_ms": 900, "pictures": i, "grid": grid, "lens": LENS, "camera": now[:, 3].round(3).tolist(), "ahead": now[:, 2].tolist(), "path": np.array(path[:-1]).round(3).tolist(),
             "card": {"name": "a card", "mb": 16000, "free_mb": 9000, "own_mb": 3300}, "workers": [{"name": k, "card": "a card", "state": "ready", "pictures": 14 * i // 10, "a_second": 13.5, "ms": 60} for k in ("This PC", "Second PC")]}
        out.put("/state", json.dumps(s | ({"size_mm": (1000 * SIZE).tolist(), "judged": {"median_mm": 0.0, "p90_mm": 0.0}} if over else {})).encode(), t)
    out.close()


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    of = p.add_subparsers(dest="what", required=True)
    r, y, m = (of.add_parser(k) for k in ("record", "play", "make"))
    for q in (r, y, m):
        q.add_argument("tape")
    r.add_argument("--room", default="http://127.0.0.1:8770/room", help="the guide's address, or the builder's, http://127.0.0.1:8772")
    r.add_argument("--host", default="http://127.0.0.1:8192")
    r.add_argument("--pictures", type=float, default=4, help="of the camera, a second; each half a MB; 0: none")
    y.add_argument("--port", type=int, default=8872)
    y.add_argument("--host-port", type=int, default=8892)
    y.add_argument("--pace", type=float, default=1.0)
    y.add_argument("--start", type=float, default=0.0, metavar="S", help="so far into the tape it begins")
    y.add_argument("--again", action="store_true", help="from its beginning once it is over")
    m.add_argument("--seconds", type=float, default=20)
    m.add_argument("--step", type=float, default=0.01, help="how far apart the points are, m; a real room has 0.005")
    a = p.parse_args(args)
    Path(a.tape).resolve().parent.mkdir(parents=True, exist_ok=True)
    {"record": record, "play": play, "make": make}[a.what](a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
