"""A room built up while it is walked through: depth of every picture on several cards at once, put together as it comes.

    python build.py --live http://127.0.0.1:8192 --calibrations FOLDER --farm FARM.json --out FOLDER
    python build.py CAPTURE --way WAY --walk WALK.json --farm FARM.json --out FOLDER

The guide draws it from http://127.0.0.1:8772/state and /cloud meanwhile; what else asks there, and for /now, may build on docs/LIVE_FEED.md. The first takes what `easyscanner-host live --boardless ... --room --view 8192` sees and is what
`scantool.py` runs. The second is given a recorded walk, at the pace it was filmed at, with a way found before: WAY is what
research/boardless/walk.py leaves or the host's boardless.jsonl, WALK the walk.json with the lens of that way. FARM names the cards:
{"workers": [{"name": "...", "command": ["python", "worker.py", "HOME"]}, ...]}, see README.md.
With --no-board the room is in the walk's own world: the camera began at its zero, looked along x, and z is down.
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
from dataclasses import dataclass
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
from onphone import OnPhone
from places import Places, upright
from settle import APART_S, Frame, Mend, Past, Ruler, again, trust
from skin import AWAY, BLOCK, FINE, Pictures, Skin
from ties import believed
from walk import SIZE, UNTOLD, Lens, Walk, quarters, standing, without_specks

from shared import ply

MEETS_S, CLOSE = 2.5, 6  # where one leg ends and another begins the two may show the same, and nowhere else: so long after it began, and in so many pictures
# before it ended, places are looked for oftener than elsewhere, and in all of a leg that lies nobody knows how
THREADS = 2  # for each of the few things that go on at once
FEW = 4  # pictures that are held against those of their own leg before it is looked for others again
MOST_LOOKED = 150  # pictures of one leg that places are looked for in so often: their features take half a MB each on the card
GATHER_S, GATHERED = 90.0, 0.2  # at the end no longer than this is what still lies apart held against all else; what of the finish it is
KEEP_M, KEEP_DEG = 0.12, 7.0  # a picture is kept for later ones to be compared with when the camera has moved or turned so far
CONTEXT = 3  # kept pictures given along with the new ones
AGAIN_S, MOVED = 15.0, 0.02  # while it is walked through, the room is put together anew no oftener, and only when a camera moves so far, m
SPARE_GB = 1.0  # that must be free on the card beside a second room, to solve the walk and put it together
SOME = {False: 400, True: 100}  # frames put together anew at a time: by then the laser has seen more; with no board a leg may have found its place, which goes first
HELD = 10  # of so many pictures one is not used, but asked: its laser's points are held against the room
# the room's corners, m: in the board's frame, or, with no board, where the camera began, for a room reaches behind it too: 125 million cubes of 11 bytes, 1.3 GB
LIMITS = {False: ((-4, -4, -2.4), (4, 4, 1.2)), True: ((-4, -5, -2.4), (6, 5, 1.8))}
FULL_TRIES = 10  # half a second apart
CUT_OFF = 0.02  # of what the laser saw: if more lies outside it is said
WALL = (-4.5, -6, -2.6), (4.5, 0.6, 2.6)  # where the board hangs on a wall: along it, into it and down (walk.standing). Before the wall is the room, behind it next to nothing
WIDE = (-20, -20, -5), (20, 20, 4)  # with --steady, where only what has a surface takes memory: a house, a floor above and one below
FEED = 1  # which version of docs/LIVE_FEED.md the page below keeps to
UP = np.array([1, -1, -1])  # the world the walk is in has z down; who asks gets it with z up


def where(P):
    """The places of the cameras (n, 4, 4), world to camera."""
    return -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])


def worse(now, was):
    """Whether by the laser's held-back points a room is plainly worse than the one before. The median does not see that a wall stands
    there twice, each line lies on its own; the 90 % do."""
    bare = "no_surface_within_0.3_m"
    return now[bare] > was[bare] + 0.05 or now.get("p90_mm", np.inf) > 1.2 * was.get("p90_mm", np.inf)


def poorer(now, was, same=True):
    """Whether what `judge` says of a new room is no reason to give up the one before: it is plainly worse, or there is nothing in it to be asked. `same`: at least
    what was asked of the one before was asked of it too."""
    return bool(was) and (not now or same and worse(now, was))


def every(rate):
    """Every so many of the 30 frames a second are `rate` a second. Between all of them and every other one there is nothing, and what the cards cannot do they are not to be asked for."""
    return max(round(30 / rate), 1 if rate > 27 else 2)


def moved(a, b, m, deg):
    """Whether the camera went so far or turned so much from the one frame to the other."""
    return np.linalg.norm(a.pose[:3, :3].T @ a.pose[:3, 3] - b.pose[:3, :3].T @ b.pose[:3, 3]) > m or a.pose[2, :3] @ b.pose[2, :3] < np.cos(np.radians(deg))


def before(line, K):
    """A line's points (u, v, depth) before the camera, m."""
    return np.c_[(line[:, :2] - K[:2, 2]) / K[[0, 1], [0, 1]], np.ones(len(line))] * line[:, 2:]


def half(K):
    """K of every other pixel, from the second on."""
    K = K.copy()
    K[:2, :2] /= 2
    K[:2, 2] = (K[:2, 2] - 1) / 2
    return K


@dataclass
class Coming:
    """Legs of the way that have found their place: what was held back of them goes into the room, a little at a time."""
    mend: Mend
    inside: frozenset  # the legs that are in the room then
    afresh: bool  # nothing of what is in it now
    ruler: Ruler
    left: deque = None  # frames
    failed: int = 0  # how often the card was full


class Build:
    into_room = None  # (4, 4): what takes the board's frame to the room's, once the first pose has told; the same where the board lies
    between, least = None, 1  # who hears of the laser's lines of the frames between those that the net is asked for; every so many frames at most it is

    def __init__(self, a):
        self.a, self.alone = a, a.no_board
        if self.alone:  # places are looked for all along then, beside a tracker that needs its processors
            cv2.setNumThreads(THREADS)
            torch.set_num_threads(THREADS)
        self.walk = Live(a.live, a.calibrations) if a.live else Walk(a.capture, a.way, a.walk, SIZE, a.no_board)
        self.log = open(Path(a.out) / "workers.log", "w")
        self.farm = Farm(cards(a.farm), self.log)
        self.room = self.empty("cuda:0")
        told = self.walk.told["lens"]
        self.full = Lens(told, (told["width"], told["height"]))
        w, h = self.walk.lens.w, self.walk.lens.h
        self.skin = Skin(self.room, Pictures((self.full.w, self.full.h), (h // 2, w // 2), a.pictures, self.room.device))
        self.last = None  # the picture last kept for its colours
        self.kept, self.lines, self.held = deque(maxlen=60), Lines(), []
        self.stats = {"frames": 0, "used": 0, "poor": 0, "behind_ms": 0, "t": 0.0, "walked_m": 0.0, "length": self.walk.length}
        if self.alone:
            self.stats |= {"no_board": True, "held_back": 0}
        self.stood = None  # where the way was measured up to
        self.behind, self.path, self.over = deque(maxlen=60), [], False
        self.started, self.stopped = None, False
        self.seen, self.newest_in, self.drawn = None, None, None  # the newest frame and when it came; when the newest in the room was filmed, and the newest of those that are drawn
        # the walk mended by places that are known again: what the tracker told stays as it was, `mend` says where that lies in the room
        self.places, self.past, self.next, self.leg = Places(self.full.K, self.room.device, self.alone, a.firm), Past(), None, 0
        # what makes the finished room better are more of the laser's lines, not more pictures. So with --steady the frames between those that the net is asked for give theirs too:
        # at once, or, with `end`, when the walk is over. And with --steady the net is asked only for what is kept: of the others nothing would go into the room
        self.between = {"walk": self.past, "end": Past()}.get(steady := getattr(a, "steady", None))
        self.least = int(np.ceil(30 * APART_S)) if steady == "walk" else 1
        self.doubt, self.told_at, self.begins = 0.0, 0.0, []
        # with no board: the tracker's map that each stretch of the way is in, and those that are in the room; of the others nobody knows yet where
        # they lie, and what is seen in them waits
        self.legs, self.inside, self.coming = [] if self.alone else None, frozenset() if self.alone else None, None
        # of each map how long the way was in it, s; how long by the pictures that came back from the cards good; how many these are, and in how many places
        # were looked for
        self.spent, self.lasted, self.good, self.looked = {}, {}, {}, {}
        # the last picture that places were looked for in, those since then, with their depths, and when its leg began; those not yet held against the legs that
        # lie apart, and those not yet against their own
        self.asked, self.newest, self.began, self.unseen, self.unlinked = None, deque(maxlen=CLOSE), 0.0, [], []
        self.album = None
        if a.seen:
            from label import Album
            self.album = Album()
        self.mend, self.world = Mend(begins=self.begins, legs=self.legs), threading.Lock()  # held while legs are laid into it, or it is put in the place of another

    def empty(self, device=None):
        return Room(self.a.low, self.a.high, self.a.voxel, device or self.room.device, torch.float16 if self.alone else torch.float32)

    def within(self, n, inside):
        """Which of the frames `n` are of the legs `inside`; None: there is one world, the board's."""
        return np.ones(len(n), bool) if inside is None else np.isin(self.mend.leg(n), list(inside))

    def lines_of(self, inside, last=None):
        lines = self.past.lines[-last:] if last else list(self.past.lines)
        return lines if inside is None else [a for a, k in zip(lines, self.within([a[0] for a in lines], inside)) if k]

    # ── from the film to the cards ──

    def feed(self):
        """Pictures at the camera's pace, in jobs of `new` with those kept before them."""
        batch, ready = [], queue.Queue(maxsize=40)

        def film():
            first = None
            try:
                step, last = max(self.least, every(self.a.rate)), -np.inf
                for shot in self.walk.shots(self.a.start, self.a.until, step if self.between is None else 1):
                    self.put_upright(shot)
                    shot.beside = self.between is not None and shot.t - last < (step - 0.5) / 30
                    last = last if shot.beside else shot.t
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

    def put_upright(self, shot):
        """Puts the pose of `shot` into the room's frame, in which down is down. The board's is that where the board lies, and nothing changes. Where it hangs on a wall the
        room would lie on its side, the nets would be given pictures that do, and what is further than a room is high would be cut off: so there all is turned, and the room
        reaches as far from a wall as from a table. That is told by the sensors with the first pose, before anything is in the room."""
        if not shot.sure or self.alone:
            return
        if self.into_room is None:
            self.into_room = np.eye(4)
            if shot.down is None:
                print("nobody says which way is down: the board is taken for lying", flush=True)
            if shot.down is not None and (R := standing(shot.down)) is not None:
                self.into_room[:3, :3] = R
                print(f"the board hangs: down is {np.round(shot.down, 2).tolist()} in its frame, and the room is put upright", flush=True)
                self.stats["hangs"], self.stats["from_board"] = True, R.round(6).tolist()
                if wall := getattr(self.a, "wall", None):
                    self.a.low, self.a.high = wall
                    self.begin_anew()
        if self.stats.get("hangs"):
            shot.told, shot.pose = shot.pose, shot.pose @ self.into_room.T

    def begin_anew(self):
        """Another room, of the size that is asked for now, before there is anything in it. The one before gives its memory back first, so the card need not hold two; and where
        that is full for a moment the walk does not end for it."""
        old, pictures = self.room, self.skin.pictures
        with self.skin.drawing:  # of a room that nobody has told anything nothing is drawn, so nobody misses what goes here
            for name in ("far", "weight", "colour", "who"):
                setattr(old, name, torch.empty(0, device=old.device))
        for left in range(FULL_TRIES, -1, -1):
            torch.cuda.empty_cache()
            try:
                self.room = self.empty(old.device)
                break
            except torch.OutOfMemoryError:
                if not left:
                    raise
                time.sleep(0.5)
        self.skin = Skin(self.room, pictures)

    def broke(self, e):
        """What came till now is still a room."""
        self.stats["broken"] = repr(e)
        traceback.print_exc()

    def jobs(self, ready, batch):
        anew = False
        while (got := ready.get()) is not None:
            came, shot = self.seen = got
            self.started = self.started or came
            if shot.beside:
                anew |= not shot.sure and shot.board and bool(self.path) and not self.alone
                if shot.sure and not anew and self.path and (not self.alone or shot.part == self.leg):
                    line = without_specks(shot.line, self.walk.lens) if self.alone else shot.line
                    self.between.line(shot.n, shot.t, before(line[::2], self.walk.lens.K), shot.pose)
                continue
            self.stats["frames"] += 1
            self.stats["t"] = shot.t
            if not shot.sure:
                anew |= shot.board and bool(self.path) and not self.alone
                continue
            if anew:
                self.begins.append(shot.n)
                self.leg, anew = self.leg + 1, False
            if self.alone:
                if not self.legs or shot.part != self.leg:
                    if batch:
                        self.send(batch)
                        batch = []
                    self.other_map(shot)
                shot.lasts = min(max(shot.t - self.told_at, 0.0), 0.3)
                self.spent[self.leg] = self.spent.get(self.leg, 0.0) + shot.lasts
                shot.line = without_specks(shot.line, self.walk.lens)
                self.places.laid.update(shot.laid)
                if shot.down is not None:  # the longer the sensors have looked the better they know
                    self.places.down[self.leg] = shot.down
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

    def other_map(self, shot):
        """With no board: the way goes on in another of the tracker's maps, a new one or one that it was in before. What was seen last tells nothing of what comes."""
        self.legs.append(shot.part)
        if len(self.legs) > 1:
            self.begins.append(shot.n)
        self.leg, self.lines, self.stood = shot.part, Lines(), None
        self.kept.clear()
        # by the sensors it lies as the one before does where that ended, and the first so that down is down
        n, last = self.path[-1] if self.path else (0, np.eye(4))
        by = np.linalg.inv(last) @ self.mend.pose(n, last) if self.path else np.linalg.inv(upright(shot.down))
        c = where(np.stack([shot.pose, last]))
        self.places.begin(self.leg, by, shot.t, *((shot.t - self.told_at, float(np.linalg.norm(c[0] - c[1]))) if self.path else ()))
        self.mend.lies.setdefault(self.leg, by)
        self.inside = self.inside or frozenset([self.leg])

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
                job, worker, depth, sure = self.farm.answers.get(timeout=self.pause())
            except queue.Empty:
                if self.over and not self.farm.left():
                    return
                self.bring()
                continue
            views, ruler, batch = job.about
            for d, *x in zip(depth, sure, views, ruler, batch):
                try:
                    self.take(d, *x, worker.number)
                except torch.OutOfMemoryError:  # one picture less: the card is full for a moment, the walk goes on
                    self.stats["no_room"] = self.stats.get("no_room", 0) + 1
                    torch.cuda.empty_cache()
            if self.next and self.world.acquire(blocking=False):
                try:
                    self.turn()
                except Exception as e:  # the room that is seen goes on
                    print("! the room was not put together anew:", repr(e), flush=True)
                    traceback.print_exc()
                    self.places.wanted = True
                finally:
                    self.world.release()
            self.bring()

    def pause(self):
        """How long the cards' next answer is waited for before it is looked what else there is to do, s."""
        return 0.01 if self.coming else 0.5

    def take(self, raw, sure, view, ruler, taken, who):
        """One picture's depth into the room."""
        (picture, K, pose, line, _), (came, shot, at) = view, taken
        upright = pose @ np.linalg.inv(shot.pose)
        f = Frame(shot.n, shot.t, raw, sure, np.ascontiguousarray(picture[1::2, 1::2]), half(K), shot.pose, upright, line[:, :2] / 2, who)
        got = put_right(raw.astype(np.float32) / 4000, *ruler)
        well = got is not None and got[1] <= 0.08
        if self.alone and self.asked and self.asked.leg != shot.leg:
            self.meets(shot.t)
        colours = well and got[1] < 0.03 and (self.last is None or np.linalg.norm(self.last[1] - at) > 0.10 or self.last[0].pose[2, :3] @ shot.pose[2, :3] < np.cos(np.radians(8)))
        self.past.put(f, always=colours)
        if self.album and self.past.frames and self.past.frames[-1] is f:
            self.album.put(f.n, f.t, shot.filmed)
        if not well:
            self.stats["poor"] += 1
            return
        self.lasted[shot.leg] = self.lasted.get(shot.leg, 0.0) + shot.lasts
        stain, now = f.stain(), self.mend.pose(shot.n, shot.pose)  # the laser's line is no colour of the room
        there = self.inside is None or shot.leg in self.inside
        if there:
            self.into(f, got, upright @ now, stain)
        if colours:
            self.last = shot, at
            full, depth = self.in_full(shot), f.lying(got[0], stain)
            self.skin.pictures.put(full, self.full.K, depth, half(self.walk.lens.K), now if there else AWAY, shot.n)
            self.look(shot, full, depth)
        elif self.alone:
            if self.asked is None or (not there or shot.t - self.began < MEETS_S) and self.looked.get(shot.leg, 0) < MOST_LOOKED and moved(self.asked, shot, 0.05, 4):
                self.look(shot, self.in_full(shot), f.lying(got[0], stain))
            elif moved(self.newest[-1][0] if self.newest else self.asked, shot, 0.03, 2.5):
                self.newest.append((shot, f.lying(got[0], stain)))
        if self.alone:
            self.good[shot.leg] = self.good.get(shot.leg, 0) + 1
            self.count()
        else:
            self.stats["used"] += 1
        self.there(f, came)

    def there(self, f, came):
        """A picture that was filmed at `came` is in the room."""
        self.newest_in = came
        self.behind.append(1000 * (time.monotonic() - came))

    def into(self, f, got, pose, stain):
        """A picture into the room as it comes: `got`, its depth by the lines of the last seconds and how far these are from it."""
        self.room.add(got[0], f.sure, f.rgb, f.K, pose, f.who, trust=trust(got[1]), stain=stain)

    def count(self):
        """With no board: the pictures of the legs that are in the room, and of those that are not."""
        self.stats["used"] = sum(n for leg, n in self.good.items() if leg in self.inside)
        self.stats["held_back"] = sum(self.good.values()) - self.stats["used"]

    def in_full(self, shot):
        return self.full(cv2.imdecode(np.frombuffer(shot.filmed, np.uint8), 1) if isinstance(shot.filmed, bytes) else shot.filmed)

    def look(self, shot, full, depth):
        """Places are to be looked for in this picture."""
        K = self.walk.lens.K
        self.places.put(shot.n, shot.t, full, shot.pose, np.c_[(shot.line[:, :2] - K[:2, 2]) / K[[0, 1], [0, 1]], shot.line[:, 2]], shot.doubt, shot.leg, (depth, half(K)) if self.alone else None)
        self.asked, self.looked[shot.leg] = shot, self.looked.get(shot.leg, 0) + 1
        self.newest.clear()

    def meets(self, t):
        """With no board: a leg is over."""
        for shot, depth in list(self.newest):
            self.look(shot, self.in_full(shot), depth)
        self.asked, self.last, self.began = None, None, t

    # ── the walk mended, and the room put together again by it ──

    def watch(self):
        """Looks out for places known again; where the room does not fit them it is put together anew, beside the one that is seen."""
        last, other = time.monotonic(), threading.Thread(target=self.look_out, daemon=True)
        if self.alone:
            other.start()
        while not self.stopped and not self.over:
            try:
                if not self.alone:
                    self.places.link(self.places.take(), self.mend)
                    self.stats["known_again"] = self.places.known
                late = self.behind and np.median(list(self.behind)) > 1500
                if self.due(last) and not self.next and not self.coming and not late and time.monotonic() - last > AGAIN_S and self.spare() > SPARE_GB:
                    self.next = self.anew()
                    last = time.monotonic()
            except Exception as e:  # the walk goes on without
                print("! the walk was not mended:", repr(e), flush=True)
                traceback.print_exc()
                last = time.monotonic() + 30
            time.sleep(0.3)
        if self.alone:
            other.join()

    def due(self, last):
        """Whether the walk is to be solved again; it was at `last`."""
        return self.places.wanted

    def look_out(self):
        """With no board the places known again say where a leg lies, and who walks waits for that: it does not wait for a room that is put together anew."""
        while not self.stopped and not self.over:
            try:
                self.unseen = [*self.unseen, *self.places.take()][-MOST_LOOKED:]  # where this fails they are held against the others once more
                self.places.seek(self.unseen)
                self.unlinked, self.unseen = [*self.unlinked, *self.unseen], []
                if self.inside and not self.coming:
                    with self.world:
                        self.coming = self.found()
                self.places.link(self.unlinked[:FEW], self.mend)  # that mends, and can wait: a few, then those that have come since
                self.unlinked = self.unlinked[FEW:]
                self.stats["known_again"] = self.places.known
            except Exception as e:  # the room of the legs that lie together goes on
                print("! places were not looked for:", repr(e), flush=True)
                traceback.print_exc()
                time.sleep(5)
            if not self.unlinked:
                time.sleep(0.1)

    def spare(self):
        """GB that would be free on the card with a second room on it."""
        dev, r = self.room.device, self.room
        free = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        return (free - sum(x.nbytes for x in (r.far, r.weight, r.colour, r.who))) / 2**30

    def solved(self, mend, inside):
        """What places.solve gives; with --firm only the part of it that is to be believed (ties.believed), the rest stays with the tracker."""
        got = self.places.solve(mend, inside)
        if got is None or not self.places.firm:
            return got
        k = believed(self.places, got)
        if not k.all():
            r = self.stats.setdefault("refused", {"ways": 0, "pictures": 0})
            r["ways"], r["pictures"] = r["ways"] + 1, r["pictures"] + int((~k).sum())
            print(f"at {self.stats['t']:.0f} s: of a new way {(~k).sum()} of {len(k)} pictures are not believed", flush=True)
        return tuple(x[k] for x in got)

    def anew(self):
        """(the walk mended, a room by it, how many of the frames are in it, the legs), or None where little would change"""
        t, inside = time.monotonic(), self.inside
        got = self.solved(self.mend, inside)
        if got is None:
            return None
        mend = Mend(*got, self.begins, self.legs, self.mend.lies)
        moved = float(np.linalg.norm(where(mend.poses(*got[:2])) - where(self.mend.poses(*got[:2])), axis=1).max())
        if moved < MOVED:
            return None
        room, done, used = self.empty(), 0, 0
        while len(self.past.frames) - done > 15:  # it goes on meanwhile
            if self.over:
                return None
            if self.coming or self.inside is not inside:  # it would lack what has just found its place
                self.places.wanted = True
                return None
            some = self.past.frames[done:done + SOME[self.alone]]
            done += len(some)
            some = [f for f, k in zip(some, self.within([f.n for f in some], inside)) if k]
            used += again(room, some, mend, Ruler(self.lines_of(inside), mend, room.device))
        print(f"known again: the walk is mended by up to {1000 * moved:.0f} mm, {used} of {done} pictures put together anew in {time.monotonic() - t:.1f} s", flush=True)
        self.stats.setdefault("mended_mm", []).append(round(1000 * moved))
        return mend, room, done, inside

    def turn(self):
        """The room that was put together anew takes the place of the other."""
        (mend, room, done, inside), self.next = self.next, None
        if self.coming or self.inside is not inside:
            self.places.wanted = True
            return
        some, lines = self.past.frames[done:], self.lines_of(self.inside, 600)
        some = [f for f, k in zip(some, self.within([f.n for f in some], self.inside)) if k]
        if lines:
            again(room, some, mend, Ruler(lines, mend, room.device))
        self.turn_to(mend, room)

    def turn_to(self, mend, room, depths=None):
        """`room`, put together by `mend`, is the room from now on; `depths`: what was found for the pictures kept in full."""
        def move():
            self.move(mend, depths)
            self.mend, self.room = mend, room
        self.skin.turn_to(room, move)

    def move(self, mend, depths=None):
        """The pictures kept in full to where `mend` has them; those of legs that are not in the room are not to be asked."""
        told, n = {f.n: f.pose for f in self.past.frames}, self.skin.pictures.n
        if n:
            P = mend.poses(n, np.array([told[i] for i in n]))
            self.skin.pictures.move(np.where(self.within(n, self.inside)[:, None, None], P, AWAY), depths)

    # ── with no board: legs of the way that lay apart ──

    def found(self):
        """What more there is for the room since pictures of legs that lay apart have shown where they lie, or None."""
        if self.places.join(self.mend, self.inside, self.air):
            self.places.wanted = True
        inside = self.places.most(self.lasted, self.inside)
        if inside == self.inside:
            return None
        mend = self.lying(self.mend, self.inside, inside)
        self.places.link([k for k in self.places.keys if k.leg in inside - self.inside], mend)
        return Coming(mend, inside, not self.inside & inside, self.ruler(inside, mend))

    def ruler(self, inside, mend):
        return Ruler(self.lines_of(inside), mend, self.room.device)

    def lying(self, mend, now, inside):
        """`mend` for the legs `inside`: those that are in the room `now` stay as they are; whatever comes to them lies as a whole, also what was solved for when
        it was a room of its own."""
        mend = mend.lying({}, now & inside)
        return mend.lying(self.places.moves(mend, inside, self.legs))

    def bring(self):
        """A few of the pictures that were held back go into the room; the cards' answers do not wait for all of them."""
        if not (c := self.coming):
            return
        try:
            if c.left is None:
                new = c.inside if c.afresh else c.inside - self.inside
                left = deque(f for f, k in zip(self.past.frames, self.within([f.n for f in self.past.frames], new)) if k)
                # from here on what is seen in these legs goes in as it comes
                for leg, by in list(self.mend.lies.items()):  # some may have begun since
                    c.mend.lies.setdefault(leg, by)
                self.mend, self.inside = c.mend, c.inside
                self.count()
                if c.afresh:
                    self.skin.turn_to(self.room, self.room.clear)
                c.left = left
                print(f"at {self.stats['t']:.0f} s: {len(new)} stretches of the way have found their place, {len(left)} pictures were held back", flush=True)
            some, depths, of = list(c.left)[:12], {}, set(self.skin.pictures.n)
            again(self.room, some, c.mend, c.ruler, each=lambda f, depth, stain: depths.update({f.n: f.lying(depth, stain)} if f.n in of else {}))
            self.move(c.mend, depths)
            for _ in some:
                c.left.popleft()
            if c.left:
                return
        except torch.OutOfMemoryError as e:  # for a moment: these pictures once more
            torch.cuda.empty_cache()
            c.failed += 1
            if c.failed < 20:
                return
            print("! what was held back did not go into the room:", repr(e), flush=True)
        except Exception as e:  # at the end it is all put together once more
            print("! what was held back did not go into the room:", repr(e), flush=True)
            traceback.print_exc()
        self.coming = None

    def air(self, moves):
        """{leg: of the laser's points of each of the legs `moves` ({leg: what its poses are moved by}) at how many the room is known, and what share of these hangs
        in the air before its walls}. Where the legs lie as they should there is something at each."""
        out = {}
        for leg, by in moves.items():
            P = [(a[2][::4], a[3] @ by) for a in self.lines_of(frozenset([leg]))]
            if P:
                X = np.concatenate([(x - p[:3, 3]) @ p[:3, :3] for x, p in P])
                # a few cm it may be off: there is something at it if there is within these. Behind a wall nothing is known
                far, weight = (np.stack(x) for x in zip(*(self.room.at(X + 0.07 * np.array(d)) for d in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))))
                seen = weight > 2
                there = (seen & (far < 0.99)).any(0)
                hangs = seen[0] & ~there
                if (n := int((there | hangs).sum())):
                    out[leg] = n, float(hangs.sum() / n)
        return out

    def gather(self, mend, inside):
        """The walk is over: whatever lies apart yet is held against all of it once more. The better the way is known, the more can be joined. Who waits for the room
        sees by `finishing` that it goes on."""
        apart, end, step = [k for k in self.places.keys if k.leg not in inside], time.monotonic() + GATHER_S, 8
        for i in range(0, len(apart), step):
            if time.monotonic() > end:
                print(f"{len(apart) - i} of {len(apart)} pictures that lie apart were not held against all others", flush=True)
                break
            self.places.seek(apart[i:i + step], 24)
            self.stats["finishing"] = round(GATHERED * (i + step) / (len(apart) + 2 * step), 3)
        while True:
            self.places.join(mend, inside, self.air)
            self.stats["finishing"] = round(self.stats.get("finishing", 0.0) + 0.001, 3)
            more = self.places.most(self.lasted, inside, 1.2)  # what is left out now is left out for good
            if more == inside:
                return mend, inside
            mend = self.lying(mend, inside, more)
            self.places.link([k for k in self.places.keys if k.leg in more - inside], mend)
            if got := self.solved(mend, more):
                mend = Mend(*got, self.begins, self.legs, mend.lies)
            inside = more

    def tried(self, what):
        try:
            return what()
        except Exception as e:  # each is worth it without the others: the places found till now, the laser's lines of the whole walk
            print("! at the end of the walk:", repr(e), flush=True)
            traceback.print_exc()

    def known(self):
        """The walk is over: (its way as it was till now, with the legs that were only found to lie together at its end; these legs; the way by everything it has shown, as
        places.solve gives it)."""
        self.next, tried = None, self.tried
        torch.cuda.empty_cache()
        while self.coming:  # it was on its way in: it is to be in the room though all else fail
            self.bring()
        mend, inside = self.mend, self.inside
        tried(lambda: self.meets(0.0))
        new = [*self.unlinked, *self.unseen, *self.places.take(wait=True)]
        tried(lambda: self.places.link(new, mend))
        if self.alone:
            self.stats["finishing"] = 0.0
            tried(lambda: self.places.seek(new))
            mend, inside = tried(lambda: self.gather(mend, inside)) or (mend, inside)
        got = tried(lambda: self.solved(mend, inside))
        self.stats["known_again"] = self.places.known
        return mend, inside, got

    def best(self, mend, got):
        return Mend(*got, self.begins, self.legs, mend.lies) if got else mend

    def settle(self):
        self.together(*self.known())

    def together(self, mend, inside, got):
        """All of it once more, by all that is known at the walk's end, beside the room as it is. That one stays if this fails,
        or if the laser's points that were held back say that it was the better one."""
        tried, mend = self.tried, self.best(mend, got)
        frames, lines, depths, of = self.past.frames, self.lines_of(inside), {}, set(self.skin.pictures.n)
        frames = [f for f, k in zip(frames, self.within([f.n for f in frames], inside)) if k]

        def each(f, depth, stain):
            if f.n in of:
                depths[f.n] = f.lying(depth, stain)

        def told(done):
            begun = GATHERED if self.alone else 0
            self.stats["finishing"] = round(begun + (1 - begun) * done / len(frames), 2)
        room = self.empty()
        self.stats["settled"] = again(room, frames, mend, Ruler(lines, mend, room.device), told, each)
        was, now = tried(lambda: self.judge(self.room, self.mend, self.inside)), tried(lambda: self.judge(room, mend, inside))
        self.stats["judged_before"] = was
        if poorer(now, was, inside is None or inside >= self.inside):
            self.stats["unsettled"] = f"it came out worse: {now}"
            return
        if got and self.alone:  # by what it was before: what the tracker told lies elsewhere as a whole
            k = self.within(got[0], self.inside)
            if k.any():
                self.stats.setdefault("mended_mm", []).append(round(1000 * float(np.linalg.norm(where(mend.poses(got[0][k], got[1][k])) - where(self.mend.poses(got[0][k], got[1][k])), axis=1).max())))
        elif got:
            self.stats.setdefault("mended_mm", []).append(round(1000 * float(mend.moves(*got[:2]).max())))
        self.inside = inside
        if self.alone:
            self.count()
        self.turn_to(mend, room, depths)

    def show(self):
        """What has changed drawn anew for the page."""
        while not self.stopped:
            t, newest = time.monotonic(), self.newest_in
            try:
                if not self.skin.update():  # else some of what has changed is not drawn yet
                    self.drawn = newest
            except torch.OutOfMemoryError:  # the card is full for a moment; what was not drawn is at the end
                torch.cuda.empty_cache()
            time.sleep(max(0.05, 0.7 - (time.monotonic() - t)))

    def state(self):
        s = dict(self.stats, out=str(Path(self.a.out).resolve()), workers=[w.told() for w in self.farm.workers], points=self.skin.points, pictures=self.skin.pictures.count, version=self.skin.version, over=self.over and not self.farm.left(), waiting=len(self.farm.waiting), dropped=self.farm.dropped,
                 behind_ms=round(float(np.median(list(self.behind)))) if self.behind else None)
        s |= {"feed": FEED, "lens": {k: self.walk.told["lens"][k] for k in ("width", "height", "fx", "fy", "cx", "cy", "dist")}, "card": self.card()}
        if (seldom := self.skin.seldom()) is not None:
            s["seldom"] = seldom
        if self.drawn is not None and not self.over:
            s["drawn_ms"] = round(1000 * (time.monotonic() - self.drawn))
        s["grid"] = self.where_pieces_lie()
        if self.path:
            way = [*self.path[:: max(1, len(self.path) // 400)], self.path[-1]]
            n = [n for n, _ in way]
            P = self.mend.poses(n, np.array([p for _, p in way]))
            c = (where(P) * UP).round(3)
            s["camera"], s["ahead"], s["path"] = c[-1].tolist(), (P[-1, 2, :3] * UP).tolist(), c[:-1][self.within(n[:-1], self.inside)].tolist()
        if self.alone:
            s["apart"] = bool(self.legs) and self.leg not in self.inside
            s["stretches"] = {"joined": len(self.inside), "apart": len(set(self.legs) - self.inside)}
        return s

    def where_pieces_lie(self):
        """Where the pieces of the cloud lie, m, z down."""
        return {"low": list((room := self.room).corner), "pieces": room.blocks, "side": BLOCK * self.a.voxel, "cube": self.a.voxel, "span": self.skin.span, "step": self.a.voxel / FINE}

    def card(self):
        """The memory of the card that has the room, MB: all of it; what this program uses: the room, the pictures for the colours, the solving; and what it could still take."""
        dev = self.room.device
        try:
            (free, all_), own, held = torch.cuda.mem_get_info(dev), torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
        except RuntimeError:  # a number to be looked at is not worth the room, whose last state is told before it is written
            return None
        return {"name": torch.cuda.get_device_name(dev), "mb": round(all_ / 1e6), "own_mb": round(own / 1e6), "free_mb": round((free + held - own) / 1e6)}

    def has_a_way(self, shot):
        """Whether the tracker is sure of `shot`, and it is in a part of the walk that has begun here."""
        return bool(shot.sure and (not self.alone or self.legs and shot.part == self.leg))

    def now(self, after=0, most=120):
        """The newest frame, if it is later than number `after`: where the phone is in the room and what the laser's line lies on, m, z up; None: there is none."""
        if not self.seen or self.seen[1].n <= after:
            return None
        came, shot = self.seen
        s = {"n": shot.n, "t": round(shot.t, 3), "age_ms": round(1000 * (time.monotonic() - came)), "sure": self.has_a_way(shot)}
        if not s["sure"]:  # lost, or in a part of the walk that has only just begun
            return s
        P, X = self.mend.pose(shot.n, shot.pose), before(shot.line[::max(1, len(shot.line) // most)], self.walk.lens.K)
        s |= {"pose": (UP[:, None] * np.c_[P[:3, :3].T, where(P[None])[0]]).round(5).tolist(), "unsure_mm": round(float(shot.unsure), 2) if np.isfinite(shot.unsure) and shot.unsure != UNTOLD else None, "line": ((X - P[:3, 3]) @ P[:3, :3] * UP).round(3).tolist()}
        if self.alone:
            s["apart"] = shot.part not in self.inside
        return s

    def where_way_lies(self):
        """Of the newest frame that the tracker is sure of: its pose as that told it, the part of the walk it is in (None: there is but one), and what takes a point of the room,
        m, z up, to where the tracker has it, None where nobody knows that yet. Before there is one, None."""
        shot = self.seen and self.seen[1]
        if not shot or not self.has_a_way(shot):
            return None
        told = shot.pose if shot.told is None else shot.told
        if self.alone and shot.part not in self.inside:
            return told, shot.part, None
        return told, shot.part if self.alone else None, np.linalg.inv(told) @ self.mend.pose(shot.n, shot.pose) @ np.diag([*UP, 1.0])

    def cloud(self, have, most=6_000_000):
        """The version somebody has who takes this, <i8, and what they lack who have `have`: Skin.since."""
        version, body = self.skin.since(have, most)
        return np.array([version], "<i8").tobytes() + body

    def held_back(self, mend, inside):
        """The laser's points of the pictures held back, (n, 3), m, in the room."""
        X = [Lines.world(s.line, self.walk.lens.K, mend.pose(s.n, s.pose)) for s, k in zip(self.held, self.within([s.n for s in self.held], inside)) if k and len(s.line)]
        return np.concatenate(X) if X else np.zeros((0, 3))

    def cut_off(self):
        """What share of what the laser saw lies further out than the room reaches, and is not in it."""
        X, low = self.held_back(self.mend, self.inside), np.array(self.room.corner)
        return round(float(((X < low) | (X > low + np.array(self.room.dim) * self.room.size)).any(1).mean()), 3) if len(X) else 0.0

    def judge(self, room, mend, inside):
        """How far the laser's points of the pictures held back are from the surface of `room`, put together by `mend` of the legs `inside`."""
        P, _, _ = room.surface()
        X = self.held_back(mend, inside)
        if not len(P) or not len(X):
            return {}
        X = X[::5]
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
        if not self.stats["used"] and not self.stats.get("held_back"):
            self.stopped = True
            raise SystemExit(f"nothing came into the room: {self.stats}")
        took = time.monotonic() - self.started
        watches.join()
        self.farm.end()  # its card is wanted, and has nothing more to do
        if self.between not in (None, self.past):
            self.past.lines = sorted([*self.past.lines, *self.between.lines], key=lambda a: a[1])
        try:
            self.settle()
        except Exception as e:  # what the walk left is a room too
            self.stats["unsettled"] = repr(e)
            traceback.print_exc()
        self.stopped = True
        shows.join()
        # all once more: some pieces were drawn before the picture that shows them best was there
        self.skin.finish()
        s, out = self.state(), Path(self.a.out)
        if self.album:  # who looks for things tells them in the order of room.ply, and the page has the points in that of room.bin
            self.skin.pieces = dict(sorted(self.skin.pieces.items(), key=lambda p: p[1][0]))
        P, C = self.skin.cloud()
        ply.write(out / "room.ply", P * UP, C)
        (out / "room.bin").write_bytes(self.cloud(-1, 1 << 62))
        picture, pose = self.skin.pictures.one()
        picture = np.rot90(picture, -quarters(pose))  # upright, and as wide as the list has them
        h = min(picture.shape[0], picture.shape[1] * 3 // 4)
        top = (picture.shape[0] - h) // 2
        cv2.imwrite(str(out / "room.jpg"), cv2.resize(picture[top:top + h], (480, 360), interpolation=cv2.INTER_AREA))
        s["size_mm"] = (1000 * (np.quantile(P, 0.995, 0) - np.quantile(P, 0.005, 0))).round().tolist() if len(P) else None
        s["took_s"], s["judged"], s["cut_off"] = round(took, 1), self.judge(self.room, self.mend, self.inside), self.cut_off()
        if s["cut_off"] > CUT_OFF:
            print(f"! {100 * s['cut_off']:.0f} % of what the laser saw lies further out than the room reaches, and is left out: --low and --high say how far that is", flush=True)
        if self.alone and (out_of_it := set(self.legs) - self.inside):
            s["left_out"] = {"stretches": len(out_of_it), "seconds": round(sum(self.spent.get(k, 0) for k in out_of_it), 1)}
        if self.album:
            try:
                self.leave()
            except Exception as e:  # the room is there without
                print("! what stands in the room cannot be looked for later:", repr(e), flush=True)
                traceback.print_exc()
        (out / "room.new").write_text(json.dumps(s, indent=1))
        os.replace(out / "room.new", out / "room.json")  # the last: whoever waits for it finds all of it
        print(json.dumps(s, indent=1), flush=True)


    def leave(self):
        """What label.py needs, to say what stands in the room."""
        from label import keep
        held = [(h.n, h.t, before(h.line, self.walk.lens.K), h.pose) for h in self.held if len(h.line)]
        frames, held = ([a for a, k in zip(some, self.within([n(a) for a in some], self.inside)) if k] for some, n in ((self.past.frames, lambda f: f.n), (held, lambda a: a[0])))
        keep(self.a.out, self.room, frames, self.album.all(), self.mend, self.lines_of(self.inside), held, self.walk.told["lens"])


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
            elif path == "/now":
                now = build.now(int(query.partition("=")[2] or 0))
                body, kind = json.dumps(now).encode() if now else b"", "application/json"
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


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", nargs="?")
    p.add_argument("--way")
    p.add_argument("--walk")
    p.add_argument("--live", metavar="URL", help="what a running host sees")
    p.add_argument("--calibrations", help="with --live: the folder of the calibrations it runs with")
    p.add_argument("--farm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rate", type=float, default=15, help="pictures a second of the 30 filmed that the net is asked for; with --steady 10 at most, and of the others the laser's line is taken")
    p.add_argument("--new", type=int, default=3, help="new pictures in a job")
    p.add_argument("--pace", type=float, default=1.0, help="2: twice as fast as it was filmed")
    p.add_argument("--start", type=float, default=0.0, metavar="S")
    p.add_argument("--until", type=float, metavar="S")
    p.add_argument("--voxel", type=float, default=0.015, metavar="M", help="the side of a cube; the points are a third of it apart")
    p.add_argument("--no-board", action="store_true", help="there was none anywhere: the way is in a world of its own, and in parts, each in another, that have yet to find together")
    p.add_argument("--low", type=float, nargs=3, metavar=("X", "Y", "Z"), help="the room's corner in the board's frame, m, z down; where the board hangs x along the wall, y into it; with --no-board from where the camera began, x ahead")
    p.add_argument("--high", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--pictures", type=int, default=420, help="full pictures kept on the card for the colours, 5 MB each")
    p.add_argument("--seen", action="store_true", help="leaves what label.py needs beside the room, some 0.3 GB for four minutes")
    p.add_argument("--firm", action="store_true", help="where nothing is known again the mended way keeps to the tracker's, and it does not hang on a map that did not last")
    p.add_argument("--steady", nargs="?", const="walk", choices=("walk", "end"), help="steady.py: each pixel and each line of the laser counts by how sure it is. `end`: when the room is put together at the walk's end;"
                   " `walk`: and it is put right a little all the time, instead of being put together anew now and then")
    p.add_argument("--port", type=int, default=8772)
    p.add_argument("--led", action="store_true", help="with --live: the walk is over once the standard input is; so it does not outlive who started it")
    return p


def sized(a):
    """The arguments with how far the room reaches: who says it is heard, and the wide one of --steady is wide enough either way."""
    a.wall = None if a.low or a.high or a.steady == "walk" else WALL
    a.low, a.high = (x or y for x, y in zip((a.low, a.high), WIDE if a.steady == "walk" else LIMITS[a.no_board]))
    return a


def main():
    p = parser()
    a = p.parse_args()
    if not (a.calibrations if a.live else a.capture and a.way and a.walk):
        p.error("either --live with --calibrations, or CAPTURE with --way and --walk")
    sized(a)
    sys.stdout.reconfigure(encoding="utf-8")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.steady:
        from steady import AtTheEnd, Steady
    o = Build(a) if not a.steady else AtTheEnd(a) if a.steady == "end" else Steady(a)
    try:
        serve(o, a.port)
        if a.live:
            OnPhone(o, a.live).start()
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
