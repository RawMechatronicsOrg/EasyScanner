"""A room built up while it is walked through: depth of every picture on several cards at once, put together as it comes.

    python online.py CAPTURE --way WAY.npz --walk WALK.json --farm FARM.json [--rate 15] [--out FOLDER]

then http://127.0.0.1:8772. Now it is given a recorded walk, at the pace it was filmed at; what it takes is only what a live one
has at that moment: the picture, the tracker's pose, the laser's line. WAY is what ../boardless/walk.py leaves, WALK the walk.json
with the lens of that way. FARM names the cards: {"workers": [{"name": "...", "command": ["python", "worker.py", "HOME"]}, ...]}.
"""

import argparse
import json
import queue
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from farm import Farm, Job
from fuse import Room
from lines import Lines, put_right
from walk import Walk, quarters

HERE = Path(__file__).resolve().parent
KEEP_M, KEEP_DEG = 0.12, 7.0  # a picture is kept for later ones to be compared with when the camera has moved or turned so far
CONTEXT = 3  # kept pictures given along with the new ones
HELD = 10  # of so many pictures one is not used, but asked: its laser's points are held against the room


def half(K):
    """K of every other pixel, from the second on."""
    K = K.copy()
    K[:2, :2] /= 2
    K[:2, 2] = (K[:2, 2] - 1) / 2
    return K


class Online:
    def __init__(self, a):
        self.a = a
        self.walk = Walk(a.capture, a.way, a.walk)
        self.log = open(Path(a.out) / "workers.log", "w")
        self.farm = Farm([(w["name"], [sys.executable if c == "python" else c.replace("{here}", str(HERE)) for c in w["command"]]) for w in json.loads(Path(a.farm).read_text())["workers"]], self.log)
        self.room = Room(a.low, a.high, a.voxel)
        self.kept, self.lines, self.held = deque(maxlen=60), Lines(), []
        self.stats = {"frames": 0, "used": 0, "poor": 0, "behind_ms": 0, "t": 0.0, "length": float(self.walk.ts[-1] - self.walk.ts[0]) / 1e9}
        self.behind, self.path, self.cloud, self.version, self.over = deque(maxlen=60), [], b"", 0, False
        self.started = None

    # ── from the film to the cards ──

    def feed(self):
        """Pictures at the camera's pace, in jobs of `new` with those kept before them."""
        batch, ready = [], queue.Queue(maxsize=40)

        def film():
            first = None
            for shot in self.walk.shots(self.a.start, self.a.until, max(1, round(30 / self.a.rate))):
                first = first or (time.monotonic(), shot.t)
                wait = first[0] + (shot.t - first[1]) / self.a.pace - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                ready.put((time.monotonic(), shot))
            ready.put(None)

        threading.Thread(target=film, daemon=True).start()
        while (got := ready.get()) is not None:
            came, shot = got
            self.started = self.started or came
            self.stats["frames"] += 1
            self.stats["t"] = shot.t
            if not shot.sure:
                continue
            c = -shot.pose[:3, :3].T @ shot.pose[:3, 3]
            self.path.append((c.tolist(), shot.pose[2, :3].tolist()))
            if self.stats["frames"] % HELD == 0:
                self.held.append(shot)
                continue
            self.lines.put(shot.t, shot.line, self.walk.lens.K, shot.pose)
            batch.append((came, shot, c))
            if len(batch) == self.a.new:
                self.send(batch)
                batch = []
        self.over = True

    def send(self, batch):
        k = quarters(batch[-1][1].pose)
        shot, c = batch[-1][1:]
        ahead = shot.pose[2, :3]
        near = [s for s, at in reversed(self.kept) if np.linalg.norm(at - c) < 0.9 and s.pose[2, :3] @ ahead > np.cos(np.radians(45))][:CONTEXT]
        views = [s.given(self.walk.lens.K, k) for s in [*near[::-1], *(s for _, s, _ in batch)]]
        new = views[-len(batch):]
        # what the laser knows of each new picture by now
        ruler = [self.lines.seen(half(v[1]), v[2], (v[0].shape[0] // 2, v[0].shape[1] // 2)) for v in new]
        self.farm.put(Job([(v[4], v[1], v[2]) for v in views], len(batch), (new, ruler, batch)))
        for _, s, at in batch:
            if not self.kept or np.linalg.norm(self.kept[-1][1] - at) > KEEP_M or self.kept[-1][0].pose[2, :3] @ s.pose[2, :3] < np.cos(np.radians(KEEP_DEG)):
                self.kept.append((s, at))

    # ── from the cards into the room ──

    def fuse(self):
        while True:
            try:
                job, worker, depth, sure = self.farm.answers.get(timeout=0.5)
            except queue.Empty:
                if self.over and not self.farm.left():
                    return
                continue
            depth, (views, ruler, batch) = depth.astype(np.float32) / 4000, job.about
            for d, s, (picture, K, pose, *_), (uv, z), (came, _, _) in zip(depth, sure, views, ruler, batch):
                got = put_right(d, uv, z)
                if got is None or got[1] > 0.08:
                    self.stats["poor"] += 1
                    continue
                on = lambda x: torch.from_numpy(x.copy()).to(self.room.device)
                self.room.add(on(got[0]), on(s).float(), on(picture[1::2, 1::2]), half(K), pose, worker.number, trust=min(1.0, (0.02 / max(got[1], 0.005)) ** 2))
                self.stats["used"] += 1
                self.behind.append(1000 * (time.monotonic() - came))

    def show(self):
        """The cloud for the page, once a second."""
        while not self.stopped:
            time.sleep(1.0)
            P, C, N = self.room.surface(most=400_000)
            r = np.empty(len(P), [("p", "<f4", 3), ("c", "u1", 3), ("n", "u1")])
            r["p"], r["c"], r["n"] = P * [1, -1, -1], C, N
            self.cloud, self.version = r.tobytes(), self.version + 1

    def state(self):
        s = dict(self.stats, workers=[w.told() for w in self.farm.workers], points=len(self.cloud) // 16, version=self.version, over=self.over and not self.farm.left(), waiting=len(self.farm.waiting), dropped=self.farm.dropped,
                 behind_ms=round(float(np.median(self.behind))) if self.behind else None)
        if self.path:
            c, z = self.path[-1]
            s["camera"], s["ahead"] = [c[0], -c[1], -c[2]], [z[0], -z[1], -z[2]]
            s["path"] = [[round(x, 3) for x in (p[0], -p[1], -p[2])] for p, _ in self.path[:: max(1, len(self.path) // 400)]]
        return s

    def judge(self):
        """How far the laser's points of the pictures held back are from the room's surface."""
        from scipy.spatial import cKDTree
        P, _, _ = self.room.surface()
        X = [Lines.world(s.line, self.walk.lens.K, s.pose) for s in self.held if len(s.line)]
        X = np.concatenate(X)[::5]
        d = cKDTree(P).query(X, distance_upper_bound=0.3, workers=-1)[0]
        near = np.isfinite(d)
        return {"laser_points": len(X), "median_mm": round(1000 * float(np.median(d[near])), 1), "p90_mm": round(1000 * float(np.percentile(d[near], 90)), 1), "no_surface_within_0.3_m": round(float(1 - near.mean()), 3)}

    def run(self):
        self.stopped = False
        t = time.monotonic()
        while any(w.state == "starting" for w in self.farm.workers) and time.monotonic() - t < 120:
            time.sleep(0.2)
        print("; ".join(f"{w.name}: {w.card or w.state}" for w in self.farm.workers), f"after {time.monotonic() - t:.0f} s", flush=True)
        if not any(w.state == "ready" for w in self.farm.workers):
            raise SystemExit("no worker is ready, see workers.log")
        shows = threading.Thread(target=self.show, daemon=True)
        shows.start()
        threading.Thread(target=self.feed, daemon=True).start()
        self.fuse()
        took = time.monotonic() - self.started
        time.sleep(1.2)
        s = self.state()
        s.pop("path", None)
        s["took_s"], s["judged"] = round(took, 1), self.judge()
        (Path(self.a.out) / "online.json").write_text(json.dumps(s, indent=1))
        from shared import ply
        P, C, _ = self.room.surface()
        ply.write(Path(self.a.out) / "room.ply", P * [1, -1, -1], C)
        print(json.dumps(s, indent=1), flush=True)


def serve(online, port):
    class Page(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self.send_error(403)
            path = self.path.partition("?")[0]
            if path == "/":
                body, kind = (HERE / "online.html").read_bytes(), "text/html; charset=utf-8"
            elif path == "/state":
                body, kind = json.dumps(online.state()).encode(), "application/json"
            elif path == "/cloud":
                body, kind = online.cloud, "application/octet-stream"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", port), Page)
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{port}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--way", required=True)
    p.add_argument("--walk", required=True)
    p.add_argument("--farm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rate", type=float, default=15, help="pictures a second of the 30 filmed")
    p.add_argument("--new", type=int, default=3, help="new pictures in a job")
    p.add_argument("--pace", type=float, default=1.0, help="2: twice as fast as it was filmed")
    p.add_argument("--start", type=float, default=0.0, metavar="S")
    p.add_argument("--until", type=float, metavar="S")
    p.add_argument("--voxel", type=float, default=0.02, metavar="M")
    p.add_argument("--low", type=float, nargs=3, default=(-4, -4, -2.4), metavar=("X", "Y", "Z"), help="the room's corner in the board's frame, m, z down")
    p.add_argument("--high", type=float, nargs=3, default=(4, 4, 1.2), metavar=("X", "Y", "Z"))
    p.add_argument("--port", type=int, default=8772)
    p.add_argument("--stay", action="store_true", help="the page stays when the walk is over")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    o = Online(a)
    try:
        serve(o, a.port)
        o.run()
        o.farm.end()  # the cards are free again
        while a.stay:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        o.stopped = True
        o.farm.end()


if __name__ == "__main__":
    main()
