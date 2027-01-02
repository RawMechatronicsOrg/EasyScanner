"""The builder with the room as sums (sums.py), in which each pixel of a depth and each line of the laser counts by how sure it is (worth.py). `build.py --steady end`: when the walk is
over the room is put together so, once, in place of the one that was built meanwhile. `--steady`: from the first picture on.

build.py puts the room together anew when the way has moved, beside the old one: 12 to 27 s each time, a second room on the card, and what is learnt since the last time is not
seen. With --steady there is one room. Every picture and every line that lies otherwise than is known by now is taken out and put in again, the worst first
(swap.py), some a second while the walk goes on, and what is left of it at its end.

The live path comes first. A picture goes into the room the moment its depth is there, by the lines of the last seconds as in build.py; what is known better later the
loop does, in a thread of its own, and it rests while the live path is behind.

The room that is seen is never given up for one that is not there yet: before all of it is changed it is copied into the computer's memory, and comes back where nothing better
came of that; and where a step breaks off it is laid again as it was."""

import contextlib
import itertools
import threading
import time
import traceback

import numpy as np
import torch

import build
from settle import Mend, trust
from skin import AWAY
from sums import Put, Sums
from swap import AT_ONCE, Swap
from ties import laid, tied
from worth import loud

A_SECOND = 12  # pictures whose depth is worked out anew: 9 of them are new ones whose later lines are there now, the rest is for what was mended. With 24 the room was no better
EVERY_S = 0.25  # a step: with fewer pictures at a time it costs nearly as much
BEHIND_MS = 600  # more than that from the film to the room, and the loop rests
WAY_S, PAUSES = 15.0, 3.0  # the way is solved again so often while places are known again, and not before so many times as long has passed as it took: it takes the card, and
# longer the longer the walk is
END_S = 30.0  # after the walk the loop has so long; then the room is as it is: all that was seen is in it, and what is left would make it a little better at most
TOGETHER_S = 120.0  # and so long to put it together from nothing
FOUR_MINUTES = 2500  # pictures that a walk of so long leaves: a longer one has as much longer for both
OUTSIDE = 0.1  # of a picture's surface: more of it outside the room is worth a word


def aside(stream):
    """What is worked out here does not stand in the card's queue before what the live path asks: else that waits for the whole solve, 10 s and longer."""
    return torch.cuda.stream(stream) if stream else contextlib.nullcontext()


def patiently(what):
    """`what`, and once more where the card is full for a moment."""
    for _ in range(20):
        try:
            return what()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            time.sleep(1)
    return what()


class AtTheEnd(build.Build):
    """While you walk as ever; when the walk is over the room is put together as sums, beside the one that is seen."""

    WHOLE = True  # only a room with all that was seen takes the place of the one before
    loop = None

    def __init__(self, a):
        self.told = set()  # what was said once already
        a.firm = True
        super().__init__(a)

    def settle(self):
        try:
            self.finish()
        finally:
            self.tidy()

    def finish(self):
        super().settle()

    def tidy(self):
        """The last that is done to the room: nothing can be taken out of it after that."""
        if isinstance(self.room, Sums):
            self.tried(lambda: patiently(self.room.ease))
            self.stats["specks"] = self.tried(self.room.tidy)

    def together(self, mend, inside, got):
        best, was = self.best(mend, got), self.tried(lambda: self.judge(self.room, self.mend, self.inside))
        self.stats["judged_before"] = was
        new = self.tried(lambda: self.of_sums(best, inside))
        if new and self.WHOLE and (new[0].f.lacks.any() or new[0].l.lacks.any()):  # the judge does not see it: the laser's lines come first, and it asks along them
            print("! the card is too full for all of the room as sums", flush=True)
            new = None
            torch.cuda.empty_cache()
        if new:
            loop, depths = new
            now, self.stats["settled"] = self.tried(lambda: self.judge(loop.room, best, inside)), sum(p is not None for p in loop.puts)
            if not build.poorer(now, was, inside is None or inside >= self.inside):
                self.inside, self.loop = inside, loop
                if self.alone:
                    self.count()
                return self.turn_to(best, loop.room, depths)
            self.stats["unsettled"] = f"it came out worse: {now}"
        self.put_back()
        if not new:
            print("! the room was not put together as sums: it is tried as build.py does it", flush=True)  # which wants all of the room on the card: a wide one stays as it was seen
            self.stats["fell_back"] = True
            self.empty = lambda device=None: build.Build.empty(self, device)
            torch.cuda.empty_cache()
            super().together(mend, inside, got)

    def state(self):
        s = super().state()
        if isinstance(self.room, Sums) and self.loop:
            outside, full = (sum(bool(k) for k in x) for x in zip(*[(p.outside > OUTSIDE, p.lacks) for p in list(self.loop.puts) if p] or [(0, 0)]))
            s["room"] = {"mb": round(self.room.bytes() / 1e6), "outside": outside, "full": full}
            for k, n, word in (("outside", outside, "lies outside the room and is left out: --low and --high say how large it is"), ("full", full, "is left out, for the card is full: the room that is there stays")):
                if n and k not in self.told:
                    self.told.add(k)
                    print(f"! at {s['t']:.0f} s: some of what is seen {word}", flush=True)
        return s

    def so_long(self, s):
        return s * max(1.0, len(self.past.frames) / FOUR_MINUTES)

    def place(self):
        """A room to put together what the walk has shown."""
        return Sums(self.a.low, self.a.high, self.a.voxel, self.room.device)

    def put_back(self):
        """The room as it was before `place`."""

    def of_sums(self, mend, inside):
        """(the loop at rest, with a room of all that is in `inside`, along `mend`; what was found for the pictures kept in full)"""
        loop, depths, of, began = Swap(self.place()), {}, set(self.skin.pictures.n), time.monotonic()
        loop.aim(mend)
        frames = [f for f, k in zip(self.past.frames, self.within([f.n for f in self.past.frames], inside)) if k]
        loop.heard(self.lines_of(inside))
        if len(loop.l):
            loop.trusted(loud(self.places.keys, self.places.links, self.places.focal, mend, loop.l.n))
        for f in frames:
            loop.put(f)

        def one():
            if loop.half_done:
                loop.turn()
            return loop.step() or loop._lines()
        while patiently(one):
            depths.update({f.n: f.lying(d, f.stain()) for f, d in ((loop.frames[i], d) for i, d in loop.new) if d is not None and f.n in of})
            self.stats["finishing"] = round(max(self.stats.get("finishing", 0.0), 1 - loop.waiting() / len(frames)), 2)
            if time.monotonic() - began > self.so_long(TOGETHER_S):
                raise TimeoutError("it takes too long")
        return loop, depths


class Steady(AtTheEnd):
    """One room from the first picture on."""

    WHOLE = False  # there is no other: what found no space on the card is left out, and that is said

    def __init__(self, a):
        super().__init__(a)
        self.loop, self.waits, self.taken = Swap(self.room), ([], []), [0, 0]  # what lies in legs that are not in the room; how much of the walk was looked through
        self.loop.mend = self.mend
        self.streams = [torch.cuda.Stream(self.room.device) if self.room.device.type == "cuda" else None for _ in range(2)]  # of the card, beside the live path's: the solve's, the loop's
        self.loop.stream = self.streams[1]
        self.solved_with, self.solve_s, self.turned, self.said = 0, 0.0, None, None  # a way that the loop is to be told; how loud its first lines may be: (their frames, how loud)
        # what the live path has put in, by the frame's number, and how many of the pictures it is done with. grid: held while it puts one in and says so, and while the room
        # is emptied or another way or other legs hold from now on; never while something else is waited for. spoiled: it broke off, and what is in the room nobody knows
        self.arrived, self.done_with, self.grid, self.spoiled = {}, 0, threading.Lock(), False
        self.old = None  # the room as it was, while another is put together in its place
        self.may, self.was, self.steps, self.beside = 0.0, time.monotonic(), [], None  # how many pictures may be asked for, and since when; of each step how long it took, ms, and for how many; the loop's thread

    def empty(self, device=None):
        return Sums(self.a.low, self.a.high, self.a.voxel, device or self.room.device)

    def begin_anew(self):
        raise RuntimeError("the loop holds on to its room: --steady has the wide one, which does for a board on a wall too")

    # ── the live path ──

    def take(self, *x):
        super().take(*x)
        self.done_with = len(self.past.frames)

    def into(self, f, got, pose, stain):
        """A picture that is kept goes in at once, as one that the loop may take out again. The others show nothing that these do not."""
        if not self.past.frames or self.past.frames[-1] is not f:
            return
        put = Put(*Sums.first(got[0], f.sure, got[1]), pose, trust(got[1]))
        try:
            with self.grid:
                if self.within([f.n], self.inside)[0]:  # it may be another room by now
                    put.pose = f.upright @ self.mend.pose(f.n, f.pose)
                    self.room.move([f], [put], [1])
                    self.arrived[f.n] = put
        except Exception as e:  # half of it may be in. The loop lays the room again, and puts this one in with the others that are new to it
            self.spoiled = True
            if isinstance(e, torch.OutOfMemoryError):
                raise
            print("! a picture did not go into the room as it came:", repr(e), flush=True)

    def fuse(self):
        self.beside = threading.Thread(target=self.go_on, daemon=True)
        self.beside.start()
        try:
            super().fuse()
        finally:
            beside, self.beside = self.beside, None
            beside.join()

    def go_on(self):
        """The loop, beside the live path."""
        while self.beside:
            began = time.monotonic()
            try:
                self.work()
            except Exception as e:  # the walk goes on without
                print("! the room was not put right:", repr(e), flush=True)
                traceback.print_exc()
                time.sleep(1)
            took = time.monotonic() - began
            time.sleep(max(took, EVERY_S - took))  # never more than half of the time

    def late(self):
        return self.farm.answers.qsize() > 2 or len(self.behind) > 5 and np.median(list(self.behind)[-15:]) > BEHIND_MS

    # ── the way ──

    def due(self, last):
        return time.monotonic() - last > PAUSES * self.solve_s and (self.places.wanted or self.places.known > self.solved_with and time.monotonic() - last > WAY_S)

    def spare(self):
        """GB that are free on the card: there is no second room."""
        dev = self.room.device
        return (torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)) / 2**30

    def anew(self):
        """(the walk mended, the legs), or None."""
        inside, known, began = self.inside, self.places.known, time.monotonic()
        self.places.rest = 1.0
        try:
            with aside(self.streams[0]):
                got = self.solved(self.mend, inside)
        finally:
            self.places.rest = 0.0
        self.solved_with, self.solve_s = known, time.monotonic() - began
        return got and (self.upon(got, self.mend), inside)

    def watch(self):
        beside = threading.Thread(target=self.vouch, daemon=True)
        beside.start()
        super().watch()
        beside.join()

    def vouch(self):
        """Looks which lines of the laser the pictures beside them vouch for, as often as there is something new, beside all else."""
        last = None
        while not self.stopped and not self.over:
            now = self.mend, self.places.known, len(self.places.keys)
            if now != last:
                try:
                    self.listen()
                except Exception as e:  # the lines stay as loud as they are
                    print("! it was not looked how loud the laser's lines may be:", repr(e), flush=True)
                    traceback.print_exc()
                last = now
            time.sleep(1.0)

    def listen(self):
        n = self.loop.l.n.copy()
        if len(n):
            self.said = n, loud(self.places.keys, self.places.links, self.places.focal, self.mend, n)

    def upon(self, got, mend):
        """The way as places.solve has it, laid where the room stands by `mend`."""
        return Mend(*laid(got, mend, tied(self.places, mend)), self.begins, self.legs, mend.lies)

    def turn(self):
        """The thread that takes the cards' answers has a new way: the loop is told of it with its next step."""
        self.turned, self.next = self.next, None

    def hear_of_the_way(self):
        if self.turned and self.world.acquire(blocking=False):
            try:
                (mend, inside), self.turned = self.turned, None
                if self.coming or self.inside is not inside:
                    self.places.wanted = True
                else:
                    self.aim(mend)
            finally:
                self.world.release()

    def aim(self, mend):
        r = self.loop.f
        self.mend = mend
        self.loop.aim(mend)
        if len(r):
            self.stats.setdefault("mended_mm", []).append(round(1000 * float(r.moved.max())))

    # ── the room ──

    def ruler(self, inside, mend):
        """The loop has its own."""

    def pause(self):
        return 0.5

    def bring(self):
        """What a leg that has found its place held back is the loop's business, while it goes on."""
        for _ in range(0 if self.beside else 20):
            self.tried(self.work)
            if not self.coming:
                return
            time.sleep(1)
        if not self.beside:
            self.coming = None

    def work(self):
        """What there is to do for the loop, a step at a time."""
        try:
            if self.unknown():
                self.lay_again()
            if self.coming:
                self.come()
            self.hear_of_the_way()
            self.hand_over()
            self.hear()
            now = time.monotonic()
            self.may, self.was = min(self.may + A_SECOND * (now - self.was), AT_ONCE), now
            if self.loop.missing() > AT_ONCE:  # a longer room has taken the place of this one: who walks waits for it
                self.may = AT_ONCE
            if not self.late():
                self.may = max(0.0, self.may - self.step(int(self.may)))
        except torch.OutOfMemoryError as e:  # for a moment
            torch.cuda.empty_cache()
            self.stats["no_room"] = self.stats.get("no_room", 0) + 1
            if self.unknown():
                print("! the card was full while the room was changed, it is laid again:", repr(e), flush=True)

    def come(self):
        """Legs that have found their place: what is seen in them is in the room from now on."""
        c = self.coming
        for leg, by in list(self.mend.lies.items()):  # some may have begun since
            c.mend.lies.setdefault(leg, by)
        with self.grid:
            self.mend, self.inside = c.mend, c.inside
        self.count()
        if c.afresh:
            self.begin()
        else:
            self.loop.aim(self.mend)
        self.coming = None
        print(f"at {self.stats['t']:.0f} s: {len(c.inside)} stretches of the way lie together, {len(self.waits[0])} pictures were held back", flush=True)

    def begin(self):
        """The room is empty, and all that belongs into it is to come."""
        def empty():
            with self.grid:
                self.loop.clear()
                self.arrived.clear()
                self.waits, self.taken, self.spoiled = ([], []), [0, 0], False
        self.skin.turn_to(self.room, empty)  # what is drawn already is drawn anew, or not at all
        self.loop.aim(self.mend)

    def unknown(self):
        """Whether something broke off while the room was changed: what is in it nobody knows then."""
        return self.spoiled or self.loop.half_done

    def lay_again(self):
        """The room once more from nothing, as it was (Swap.turn). The live path goes on putting in what comes."""
        late = []

        def empty():
            with self.grid:
                self.room.clear()
                late.extend((f, self.arrived[f.n]) for f in self.past.frames[self.taken[0]:] if f.n in self.arrived)  # the loop was not told of these yet
                self.spoiled = False

        def again():
            self.loop.turn(empty=empty)
            try:
                for f, put in late:
                    self.room.move([f], [put], [1])
            except Exception:
                self.spoiled = True
                raise
        self.skin.turn_to(self.room, again)

    def hand_over(self):
        """What came since: to the loop, or among what waits till its leg has found its place."""
        frames, lines = self.past.frames[self.taken[0]:self.done_with], self.past.lines[self.taken[1]:]
        self.taken = [self.taken[0] + len(frames), self.taken[1] + len(lines)]
        for k, new, of in ((0, frames, lambda f: f.n), (1, lines, lambda a: a[0])):
            some = [*self.waits[k], *new]
            if some:
                there = self.within([of(x) for x in some], self.inside)
                self.waits[k][:] = [x for x, y in zip(some, there) if not y]
                some = [x for x, y in zip(some, there) if y]
                if k:
                    self.loop.heard(some)
                for f in some if not k else ():
                    self.loop.put(f, self.arrived.pop(f.n, None))

    def hear(self):
        said, self.said = self.said, None
        if said is not None and np.array_equal(said[0], self.loop.l.n[:len(said[0])]):  # else the room was begun anew meanwhile
            self.loop.trusted(said[1])

    def step(self, most, now=None):
        """-> how many pictures were asked for"""
        began = time.monotonic()
        there = self.loop.step(self.past.lines[-1][1] if now is None and self.past.lines else now or 0.0, most)
        if self.loop.new:
            self.pictures_follow()
        if there:
            self.steps.append((1000 * (time.monotonic() - began), *self.loop.did))
        return self.loop.did[0] if now is None else there

    def pictures_follow(self):
        """A full picture is asked for its colours where its frame lies in the room, not where the way has it already."""
        n, loop = self.skin.pictures.n, self.loop
        if n:
            of, f, those = {k: i for i, k in enumerate(loop.f.n.tolist())}, loop.f, set(n)
            P = np.array([np.linalg.inv(loop.frames[of[k]].upright) @ f.lies[of[k]] if k in of and loop.puts[of[k]] else AWAY for k in n])
            self.skin.pictures.move(P, {x.n: x.lying(d, x.stain()) for x, d in ((loop.frames[i], d) for i, d in loop.new) if d is not None and x.n in those})

    # ── the end ──

    def rest(self, end=np.inf):
        """The loop till there is nothing left to do, or till `end`; but all that was seen is to be in the room."""
        def one():
            if self.unknown():
                self.lay_again()
            return self.step(AT_ONCE, np.inf) or self.loop._lines()
        first = None
        while True:
            left = self.loop.waiting()
            first = first or max(left, 1)
            self.stats["finishing"] = round(max(self.stats.get("finishing", 0.0), 1 - left / first), 2)
            if time.monotonic() > end and not self.unknown() and not self.loop.missing():
                f = self.loop.f
                self.stats["left"] = {"pictures": left, "of": len(f), "most_astray_mm": round(1000 * float(np.max(f.moved * f.there, initial=0.0)))}
                print(f"the time was up before the loop came to rest, the room is taken as it is: {self.stats['left']}", flush=True)
                return
            if not patiently(one):
                return

    def finish(self):
        """The walk is over: the loop goes on till it rests, by all that is known then. Where other legs of the way belong into the room than did till now, or anything goes wrong,
        it is put together from nothing."""
        if self.steps:
            ms, asked, moved = np.array(self.steps).T
            self.stats["steps"] = {"ms_50_90_most": [round(float(np.quantile(ms, q))) for q in (0.5, 0.9, 1)], "asked": int(asked.sum()), "moved": int(moved.sum()), "steps": len(ms), "waiting": self.loop.waiting()}
        self.turned = None
        self.hand_over()
        (mend, inside, got), as_it_was = self.known(), self.mend
        if inside != self.inside or not self.tried(lambda: self.at_last(mend, got)):
            self.mend = as_it_was
            torch.cuda.empty_cache()
            if self.unknown():  # should nothing come of the other either, this one is to be whole
                self.tried(lambda: patiently(self.lay_again))
            self.together(mend, inside, got)

    def at_last(self, mend, got):
        """-> whether the room is finished, and not plainly worse than it was: that is for the laser's held-back points to say."""
        end, before = time.monotonic() + self.so_long(END_S), self.mend
        if self.unknown():
            patiently(self.lay_again)
        was = self.judge(self.room, before, self.inside)
        self.stats["judged_before"] = was
        self.aim(self.upon(got, mend) if got else mend)
        self.hand_over()
        self.tried(self.listen)
        self.hear()
        self.rest(end)
        self.stats["settled"] = sum(p is not None for p in self.loop.puts)
        now = self.judge(self.room, self.mend, self.inside)
        if build.poorer(now, was):  # by the way before it was better: back to that, it leaves nothing
            self.stats["unsettled"] = f"it came out worse: {now}"
            self.mend = before
            self.loop.aim(before)
            self.rest(time.monotonic() + self.so_long(END_S))
            return not build.poorer(self.judge(self.room, before, self.inside), was)
        if got:
            self.tried(lambda: self.stand(got))  # where it fails the room stands as it stood, and is whole
        return True

    def place(self):
        """The one room there is: two would not go on every card."""
        self.old = self.room.kept()
        return self.room

    def put_back(self):
        if self.old:
            self.skin.turn_to(self.room, lambda: self.room.back(self.old))
            self.old = None

    def stand(self, got):
        """All of the room, as it is, turned to where the last solve has it: that is where the walk began by all that is known, before the board or, with none, with down where
        the sensors of all of the walk have it. While you walk each new way was laid where the room stood."""
        began = time.monotonic()
        M = np.linalg.inv(got[2][0]) @ self.mend.poses(got[0][:1], got[1][:1])[0]  # x where it should be = M @ x where it is
        if (box := self.room.bounds()) is None:
            return
        X = np.array([[x, y, z, 1] for x, y, z in itertools.product(*zip(*box))])
        if np.linalg.norm((X @ M.T - X)[:, :3], axis=1).max() < self.a.voxel:
            return
        by = np.linalg.inv(M)
        mend = Mend(*got, self.begins, self.legs, {leg: x @ by for leg, x in self.mend.lies.items()})

        def turn():
            was = self.room.kept()
            try:
                self.loop.turn(M)
            except Exception:
                self.room.back(was)
                raise
        self.skin.turn_to(self.room, turn)
        self.mend = self.loop.mend = mend
        self.loop.new = []
        self.pictures_follow()
        self.stats["turned"] = {"deg": round(float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1)))), 2), "mm": round(1000 * float(np.linalg.norm(M[:3, 3]))), "s": round(time.monotonic() - began, 1)}
