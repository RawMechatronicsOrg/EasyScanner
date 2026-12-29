"""A room built up while it is walked through: depth of every picture on several cards at once, put together as it comes.

    python build.py --live http://127.0.0.1:8192 --calibrations FOLDER --farm FARM.json --out FOLDER
    python build.py CAPTURE --way WAY.npz --walk WALK.json --farm FARM.json --out FOLDER

The guide draws it from http://127.0.0.1:8772/state and /cloud meanwhile. The first takes what `easyscanner-host live --boardless ... --room --view 8192` sees and is what
`scantool.py` runs. The second is given a recorded walk, at the pace it was filmed at, with a way found before: WAY is what
research/boardless/walk.py leaves, WALK the walk.json with the lens of that way. FARM names the cards:
{"workers": [{"name": "...", "command": ["python", "worker.py", "HOME"]}, ...]}, see README.md.
What it leaves: room.ply; room.bin, the same as /cloud gives it; room.jpg, a picture of it; and at last room.json.
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from farm import Farm, Job, cards
from fuse import Room
from lines import Lines, put_right
from live import Live
from places import Places
from settle import Frame, Mend, Past, Ruler, again, trust
from skin import BLOCK, FINE, Pictures, Skin
from walk import Lens, Walk, quarters

from shared import ply

KEEP_M, KEEP_DEG = 0.12, 7.0  # a picture is kept for later ones to be compared with when the camera has moved or turned so far
CONTEXT = 3  # kept pictures given along with the new ones
AGAIN_S, MOVED = 15.0, 0.02  # while it is walked through, the room is put together anew no oftener, and only when a camera moves so far, m
SPARE_GB = 1.0  # that must be free on the card beside a second room, to solve the walk and put it together
SOME = 400  # frames put together anew at a time: by then the laser has seen more
HELD = 10  # of so many pictures one is not used, but asked: its laser's points are held against the room


def where(P):
    """The places of the cameras (n, 4, 4), world to camera."""
    return -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])


def worse(now, was):
    """Whether by the laser's held-back points a room is plainly worse than the one before. The median does not see that a wall stands
    there twice, each line lies on its own; the 90 % do."""
    bare = "no_surface_within_0.3_m"
    return now[bare] > was[bare] + 0.05 or now.get("p90_mm", np.inf) > 1.2 * was.get("p90_mm", np.inf)


def before(line, K):
    """A line's points (u, v, depth) before the camera, m."""
    return np.c_[(line[:, :2] - K[:2, 2]) / K[[0, 1], [0, 1]], np.ones(len(line))] * line[:, 2:]


def half(K):
    """K of every other pixel, from the second on."""
    K = K.copy()
    K[:2, :2] /= 2
    K[:2, 2] = (K[:2, 2] - 1) / 2
    return K


class Build:
    def __init__(self, a):
        self.a = a
        self.walk = Live(a.live, a.calibrations) if a.live else Walk(a.capture, a.way, a.walk)
        self.log = open(Path(a.out) / "workers.log", "w")
        self.farm = Farm(cards(a.farm), self.log)
        self.room = Room(a.low, a.high, a.voxel)
        told = self.walk.told["lens"]
        self.full = Lens(told, (told["width"], told["height"]))
        w, h = self.walk.lens.w, self.walk.lens.h
        self.skin = Skin(self.room, Pictures((self.full.w, self.full.h), (h // 2, w // 2), a.pictures, self.room.device))
        self.last = None  # the picture last kept for its colours
        self.kept, self.lines, self.held = deque(maxlen=60), Lines(), []
        self.stats = {"frames": 0, "used": 0, "poor": 0, "behind_ms": 0, "t": 0.0, "walked_m": 0.0, "length": self.walk.length}
        self.stood = None  # where the way was measured up to
        self.behind, self.path, self.over = deque(maxlen=60), [], False
        self.started, self.stopped = None, False
        # the walk mended by places that are known again: what the tracker told stays as it was, `mend` says where that lies in the room
        self.places, self.past, self.mend, self.next, self.leg = Places(self.full.K, self.room.device), Past(), Mend(), None, 0
        self.doubt, self.told_at, self.begins = 0.0, 0.0, []

    # ── from the film to the cards ──

    def feed(self):
        """Pictures at the camera's pace, in jobs of `new` with those kept before them."""
        batch, ready = [], queue.Queue(maxsize=40)

        def film():
            first = None
            try:
                for shot in self.walk.shots(self.a.start, self.a.until, max(1, round(30 / self.a.rate))):
                    first = first or (time.monotonic(), shot.t)
                    wait = first[0] + (shot.t - first[1]) / self.a.pace - time.monotonic()
                    if wait > 0 and not self.a.live:
                        time.sleep(wait)
                    ready.put((time.monotonic(), shot))
            except Exception as e:
                self.broke(e)
            ready.put(None)

        threading.Thread(target=film, daemon=True).start()
        try:
            self.jobs(ready, batch)
        except Exception as e:
            self.broke(e)
        self.over = True

    def broke(self, e):
        """What came till now is still a room."""
        self.stats["broken"] = repr(e)
        traceback.print_exc()

    def jobs(self, ready, batch):
        anew = False
        while (got := ready.get()) is not None:
            came, shot = got
            self.started = self.started or came
            self.stats["frames"] += 1
            self.stats["t"] = shot.t
            if not shot.sure:
                anew |= shot.board and bool(self.path)
                continue
            if anew:
                self.begins.append(shot.n)
                self.leg, anew = self.leg + 1, False
            since = min(max(shot.t - self.told_at, 0.0), 5.0) if self.path else 0.0
            self.doubt += since * (shot.unsure if since < 0.3 else 9.0) ** 2  # in a gap it told nothing
            shot.leg, shot.doubt, self.told_at = self.leg, self.doubt, shot.t
            c = -shot.pose[:3, :3].T @ shot.pose[:3, 3]
            self.stats.setdefault("since", shot.t)
            self.path.append((shot.n, shot.pose))
            far = 0.0 if self.stood is None else float(np.linalg.norm(c - self.stood))
            if self.stood is None or far > 0.05:  # the hand's tremble is no way
                self.stats["walked_m"], self.stood = round(self.stats["walked_m"] + far, 2), c
            if self.stats["frames"] % HELD == 0:
                shot.filmed = shot.picture = None  # only its line is asked for
                self.held.append(shot)
                continue
            self.lines.put(shot.t, shot.line, self.walk.lens.K, shot.pose)
            self.past.line(shot.n, shot.t, before(shot.line[::2], self.walk.lens.K), shot.pose)
            batch.append((came, shot, c))
            if len(batch) == self.a.new:
                self.send(batch)
                batch = []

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
            views, ruler, batch = job.about
            for d, *x in zip(depth, sure, views, ruler, batch):
                self.take(d, *x, worker.number)
            if self.next:
                try:
                    self.turn()
                except Exception as e:  # the room that is seen goes on
                    print("! the room was not put together anew:", repr(e), flush=True)
                    traceback.print_exc()
                    self.places.wanted = True

    def take(self, raw, sure, view, ruler, taken, who):
        """One picture's depth into the room."""
        (picture, K, pose, line, _), (came, shot, at) = view, taken
        upright = pose @ np.linalg.inv(shot.pose)
        f = Frame(shot.n, shot.t, raw, sure, np.ascontiguousarray(picture[1::2, 1::2]), half(K), shot.pose, upright, line[:, :2] / 2, who)
        got = put_right(raw.astype(np.float32) / 4000, *ruler)
        well = got is not None and got[1] <= 0.08
        colours = well and got[1] < 0.03 and (self.last is None or np.linalg.norm(self.last[1] - at) > 0.10 or self.last[0].pose[2, :3] @ shot.pose[2, :3] < np.cos(np.radians(8)))
        self.past.put(f, always=colours)
        if not well:
            self.stats["poor"] += 1
            return
        stain, now = f.stain(), self.mend.pose(shot.n, shot.pose)  # the laser's line is no colour of the room
        self.room.add(got[0], sure, f.rgb, f.K, upright @ now, who, trust=trust(got[1]), stain=stain)
        if colours:
            self.last = shot, at
            full = self.full(cv2.imdecode(np.frombuffer(shot.filmed, np.uint8), 1) if isinstance(shot.filmed, bytes) else shot.filmed)
            self.skin.pictures.put(full, self.full.K, f.lying(got[0], stain), half(self.walk.lens.K), now, shot.n)
            K = self.walk.lens.K
            self.places.put(shot.n, shot.t, full, shot.pose, np.c_[(shot.line[:, :2] - K[:2, 2]) / K[[0, 1], [0, 1]], shot.line[:, 2]], shot.doubt, shot.leg)
        self.stats["used"] += 1
        self.behind.append(1000 * (time.monotonic() - came))

    # ── the walk mended, and the room put together again by it ──

    def watch(self):
        """Looks out for places known again; where the room does not fit them it is put together anew, beside the one that is seen."""
        last = time.monotonic()
        while not self.stopped and not self.over:
            try:
                self.places.link(self.places.take(), self.mend)
                self.stats["known_again"] = self.places.known
                late = self.behind and np.median(list(self.behind)) > 1500
                if self.places.wanted and not self.next and not late and time.monotonic() - last > AGAIN_S and self.spare() > SPARE_GB:
                    self.next = self.anew()
                    last = time.monotonic()
            except Exception as e:  # the walk goes on without
                print("! the walk was not mended:", repr(e), flush=True)
                traceback.print_exc()
                last = time.monotonic() + 30
            time.sleep(0.3)

    def spare(self):
        """GB that would be free on the card with a second room on it."""
        dev, r = self.room.device, self.room
        free = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        return (free - sum(x.nbytes for x in (r.far, r.weight, r.colour, r.who))) / 2**30

    def anew(self):
        """(the walk mended, a room by it, how many of the frames are in it), or None where little would change"""
        t, got = time.monotonic(), self.places.solve(self.mend)
        if got is None:
            return None
        mend = Mend(*got, self.begins)
        moved = float(np.linalg.norm(where(mend.poses(*got[:2])) - where(self.mend.poses(*got[:2])), axis=1).max())
        if moved < MOVED:
            return None
        room, done, used = Room(self.a.low, self.a.high, self.a.voxel, self.room.device), 0, 0
        while len(self.past.frames) - done > 15:  # it goes on meanwhile
            if self.over:
                return None
            some = self.past.frames[done:done + SOME]
            used += again(room, some, mend, Ruler(list(self.past.lines), mend, room.device))
            done += len(some)
        print(f"known again: the walk is mended by up to {1000 * moved:.0f} mm, {used} of {done} pictures put together anew in {time.monotonic() - t:.1f} s", flush=True)
        self.stats.setdefault("mended_mm", []).append(round(1000 * moved))
        return mend, room, done

    def turn(self):
        """The room that was put together anew takes the place of the other."""
        (mend, room, done), self.next = self.next, None
        again(room, self.past.frames[done:], mend, Ruler(self.past.lines[-600:], mend, room.device))
        self.turn_to(mend, room)

    def turn_to(self, mend, room, depths=None):
        """`room`, put together by `mend`, is the room from now on; `depths`: what was found for the pictures kept in full."""
        def move():
            told, n = {f.n: f.pose for f in self.past.frames}, self.skin.pictures.n
            if n:
                self.skin.pictures.move(mend.poses(n, np.array([told[i] for i in n])), depths)
            self.mend, self.room = mend, room
        self.skin.turn_to(room, move)

    def settle(self):
        """The walk is over: all of it once more, by everything it has shown, beside the room as it is. That one stays if this fails,
        or if the laser's points that were held back say that it was the better one."""
        self.next = None
        torch.cuda.empty_cache()

        def tried(what):
            try:
                return what()
            except Exception as e:  # each is worth it without the others: the places found till now, the laser's lines of the whole walk
                print("! at the end of the walk:", repr(e), flush=True)
                traceback.print_exc()
        tried(lambda: self.places.link(self.places.take(wait=True), self.mend))
        got = tried(lambda: self.places.solve(self.mend))
        self.stats["known_again"] = self.places.known
        frames, lines, depths, of = self.past.frames, list(self.past.lines), {}, set(self.skin.pictures.n)
        mend = Mend(*got, self.begins) if got else self.mend

        def each(f, depth, stain):
            if f.n in of:
                depths[f.n] = f.lying(depth, stain)

        def told(done):
            self.stats["finishing"] = round(done / len(frames), 2)
        room = Room(self.a.low, self.a.high, self.a.voxel, self.room.device)
        self.stats["settled"] = again(room, frames, mend, Ruler(lines, mend, room.device), told, each)
        was, now = tried(lambda: self.judge(self.room, self.mend)), tried(lambda: self.judge(room, mend))
        self.stats["judged_before"] = was
        if was and now and worse(now, was):
            self.stats["unsettled"] = f"it came out worse: {now}"
            return
        if got:
            self.stats.setdefault("mended_mm", []).append(round(1000 * float(mend.moves(*got[:2]).max())))
        self.turn_to(mend, room, depths)

    def show(self):
        """What has changed drawn anew for the page."""
        while not self.stopped:
            t = time.monotonic()
            self.skin.update()
            time.sleep(max(0.05, 0.7 - (time.monotonic() - t)))

    def state(self):
        s = dict(self.stats, out=str(Path(self.a.out).resolve()), workers=[w.told() for w in self.farm.workers], points=self.skin.points, pictures=self.skin.pictures.count, version=self.skin.version, over=self.over and not self.farm.left(), waiting=len(self.farm.waiting), dropped=self.farm.dropped,
                 behind_ms=round(float(np.median(list(self.behind)))) if self.behind else None)
        s["grid"] = {"low": list(self.a.low), "pieces": self.room.blocks, "side": BLOCK * self.a.voxel, "cube": self.a.voxel, "span": self.skin.span, "step": self.a.voxel / FINE}
        if self.path:
            way = [*self.path[:: max(1, len(self.path) // 400)], self.path[-1]]
            P = self.mend.poses([n for n, _ in way], np.array([p for _, p in way]))
            c = (where(P) * [1, -1, -1]).round(3).tolist()
            s["camera"], s["ahead"], s["path"] = c[-1], (P[-1, 2, :3] * [1, -1, -1]).tolist(), c[:-1]
        return s

    def cloud(self, have, most=6_000_000):
        """The version somebody has who takes this, <i8, and what they lack who have `have`: Skin.since."""
        version, body = self.skin.since(have, most)
        return np.array([version], "<i8").tobytes() + body

    def judge(self, room, mend):
        """How far the laser's points of the pictures held back are from the surface of `room`, put together by `mend`."""
        P, _, _ = room.surface()
        X = [Lines.world(s.line, self.walk.lens.K, mend.pose(s.n, s.pose)) for s in self.held if len(s.line)]
        if not len(P) or not X:
            return {}
        X = np.concatenate(X)[::5]
        d = cKDTree(P).query(X, distance_upper_bound=0.3, workers=-1)[0]
        near = np.isfinite(d)
        if not near.any():
            return {"laser_points": len(X), "no_surface_within_0.3_m": 1.0}
        return {"laser_points": len(X), "median_mm": round(1000 * float(np.median(d[near])), 1), "p90_mm": round(1000 * float(np.percentile(d[near], 90)), 1), "no_surface_within_0.3_m": round(float(1 - near.mean()), 3)}

    def run(self):
        t = time.monotonic()
        while any(w.state == "starting" for w in self.farm.workers) and time.monotonic() - t < 120:
            time.sleep(0.2)
        print("; ".join(f"{w.name}: {w.card or w.state}" for w in self.farm.workers), f"after {time.monotonic() - t:.0f} s", flush=True)
        if not any(w.state == "ready" for w in self.farm.workers):
            raise SystemExit("no worker is ready, see workers.log")
        shows = threading.Thread(target=self.show, daemon=True)
        shows.start()
        threading.Thread(target=self.feed, daemon=True).start()
        watches = threading.Thread(target=self.watch, daemon=True)
        watches.start()
        try:
            self.fuse()
        except Exception as e:  # the card is full, say
            self.broke(e)
            self.over = True
        if not self.stats["used"]:
            self.stopped = True
            raise SystemExit(f"nothing came into the room: {self.stats}")
        took = time.monotonic() - self.started
        watches.join()
        self.farm.end()  # its card is wanted, and has nothing more to do
        try:
            self.settle()
        except Exception as e:  # what the walk left is a room too
            self.stats["unsettled"] = repr(e)
            traceback.print_exc()
        self.stopped = True
        shows.join()
        # all once more: some pieces were drawn before the picture that shows them best was there
        self.room.changed += 1
        while self.skin.update(all_of_it=True):
            pass
        s, out = self.state(), Path(self.a.out)
        P, C = self.skin.cloud()
        ply.write(out / "room.ply", P * [1, -1, -1], C)
        (out / "room.bin").write_bytes(self.cloud(-1, 1 << 62))
        picture, pose = self.skin.pictures.one()
        picture = np.rot90(picture, -quarters(pose))  # upright, and as wide as the list has them
        h = min(picture.shape[0], picture.shape[1] * 3 // 4)
        top = (picture.shape[0] - h) // 2
        cv2.imwrite(str(out / "room.jpg"), cv2.resize(picture[top:top + h], (480, 360), interpolation=cv2.INTER_AREA))
        s["size_mm"] = (1000 * (np.quantile(P, 0.995, 0) - np.quantile(P, 0.005, 0))).round().tolist() if len(P) else None
        s["took_s"], s["judged"] = round(took, 1), self.judge(self.room, self.mend)
        (out / "room.new").write_text(json.dumps(s, indent=1))
        os.replace(out / "room.new", out / "room.json")  # the last: whoever waits for it finds all of it
        print(json.dumps(s, indent=1), flush=True)


def serve(build, port):
    class Page(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self.send_error(403)
            path, _, query = self.path.partition("?")
            if path == "/state":
                body, kind = json.dumps(build.state()).encode(), "application/json"
            elif path == "/cloud":
                body, kind = build.cloud(int(query.partition("=")[2] or 0)), "application/octet-stream"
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

    class Server(ThreadingHTTPServer):
        daemon_threads, allow_reuse_address = True, False  # Windows would let a second one share the port, and ask the first

    s = Server(("127.0.0.1", port), Page)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{port}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", nargs="?")
    p.add_argument("--way")
    p.add_argument("--walk")
    p.add_argument("--live", metavar="URL", help="what a running host sees")
    p.add_argument("--calibrations", help="with --live: the folder of the calibrations it runs with")
    p.add_argument("--farm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rate", type=float, default=15, help="pictures a second of the 30 filmed")
    p.add_argument("--new", type=int, default=3, help="new pictures in a job")
    p.add_argument("--pace", type=float, default=1.0, help="2: twice as fast as it was filmed")
    p.add_argument("--start", type=float, default=0.0, metavar="S")
    p.add_argument("--until", type=float, metavar="S")
    p.add_argument("--voxel", type=float, default=0.015, metavar="M", help="the side of a cube; the points are a third of it apart")
    p.add_argument("--low", type=float, nargs=3, default=(-4, -4, -2.4), metavar=("X", "Y", "Z"), help="the room's corner in the board's frame, m, z down")
    p.add_argument("--high", type=float, nargs=3, default=(4, 4, 1.2), metavar=("X", "Y", "Z"))
    p.add_argument("--pictures", type=int, default=420, help="full pictures kept on the card for the colours, 5 MB each")
    p.add_argument("--port", type=int, default=8772)
    p.add_argument("--led", action="store_true", help="with --live: the walk is over once the standard input is; so it does not outlive who started it")
    a = p.parse_args()
    if not (a.calibrations if a.live else a.capture and a.way and a.walk):
        p.error("either --live with --calibrations, or CAPTURE with --way and --walk")
    sys.stdout.reconfigure(encoding="utf-8")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    o = Build(a)
    try:
        serve(o, a.port)
        if a.live and a.led:
            threading.Thread(target=lambda: (sys.stdin.buffer.read(), o.walk.over.set()), daemon=True).start()
        o.run()
    except KeyboardInterrupt:
        pass
    finally:
        o.stopped = True
        o.farm.end()


if __name__ == "__main__":
    main()
