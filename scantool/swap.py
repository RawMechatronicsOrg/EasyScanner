"""One small step after another instead of a rare, big one: what lies in the room otherwise than is known by now is taken out, exactly as it went in, and put in
again as it should lie. The worst first, some at a time, for as long as the walk goes on.

Where a picture or a line of the laser should lie follows from the way (places.py) and the laser's lines alone, never from the room. So the loop has
nothing to confirm itself by: with these at rest it comes to rest too, and what was mended wrongly and taken back leaves nothing."""

import numpy as np
import torch

from settle import MOST, NEAR_S, Mend, Ruler, _here_and_there, _whole, trust
from sums import METRE, Put, _card, _turn, _up, worth_of
from worth import QUIET, off as off_by

RESTS = 0.004  # m: a picture that shows things nearer than this to where they should be stays as it is
LINE_RESTS = 0.002  # the same for a line of the laser: it is surer, and costs next to nothing
LACKS = 0.011  # m: what did not go in whole, for the card was full, waits as if it lay so far off: what lies further off goes first
WALKING = 2.5  # times as far they may be while the walk goes on: nobody sees it, each new way moves all of them a little, and the card has other work
LOUDER = 0.25  # doublings: a line that is not further than this from as loud as it should be stays
SILENT = 0.05  # a line that is to be less loud is not in the room at all
BARE = 0.030  # m that a depth is off where no line had come when it was put right
GROWN = 0.010  # and where all that the laser has told of the place came since then
CELL, LIT = 0.25, 12  # m: the room in lumps, to know which pictures a new line tells something; so many of the laser's points measure one
SPOTS = 12, 9  # of a picture, that stand for all it shows
AT_ONCE = 12  # pictures whose depth is worked out anew
AS_IT_IS = 24  # and that are only moved: a mend moves hundreds, and where the laser's lines go along their depth stays as it is
FIRST = 0.020  # m that a depth by the lines of the seconds before it alone is taken to be off, once those after it are there
LAY_S = 1.0  # so often all the laser's points are laid anew; between, the new ones are added


class Rows:
    """Arrays with a row for each picture, or each line, that grow together."""

    def __init__(self, **kinds):
        self.n_rows, self._all = 0, {k: np.zeros((256, *shape), kind) for k, (shape, kind) in kinds.items()}

    def add(self, **row):
        if self.n_rows == len(self._all["n"]):
            self._all = {k: np.concatenate([a, np.zeros_like(a)]) for k, a in self._all.items()}
        for k, a in self._all.items():
            a[self.n_rows] = row.get(k, 0)
        self.n_rows += 1

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        return self._all[k][:self.n_rows]

    def __len__(self):
        return self.n_rows


class Rule(Ruler):
    """settle.Ruler that is added to while the walk goes on, and that asks nothing back of the card while it works: there each question waits for the net's work."""

    def __init__(self, device="cuda:0", cube=0.01):
        self.device, self.cube, self.X, self.of, self.t = device, cube, torch.zeros((0, 3), device=device), torch.zeros(0, dtype=torch.long, device=device), np.zeros(0)
        self.count, self.laid = 0, 0  # lines; and points that are laid

    def put(self, lines):
        """Lines (n, t, points before the camera, the tracker's pose). Those of a part of the walk that has only now found its place come late."""
        many = [len(a[2]) for a in lines]
        self.X = torch.cat([self.X, _card(np.concatenate([a[2] for a in lines]), self.device)])
        self.of = torch.cat([self.of, _up(np.repeat(np.arange(len(lines)) + self.count, many).astype(np.int64), self.device)])
        self.t, self.count = np.r_[self.t, np.repeat([a[1] for a in lines], many)], self.count + len(lines)

    @torch.inference_mode()
    def lay(self, poses, anew=True):
        """All of them where these poses (lines, 4, 4) have them; the same place measured many times is one point. Not `anew`: only those that came since."""
        new = self.t[self.laid:]
        anew = anew or not self.laid or (np.diff(np.r_[self.when[-1], new]) < 0).any()
        k = slice(0 if anew else self.laid, None)
        P = _card(poses, self.device)[self.of[k]]
        near = torch.stack(_turn(self.X[k] - P[:, :3, 3], P[:, :3, :3].transpose(1, 2)), 1)
        self.near, self.when, self.laid = near if anew else torch.cat([self.near, near]), self.t if anew else np.r_[self.when, new], len(self.t)
        if not anew:
            return
        if (np.diff(self.t) < 0).any():
            o = np.argsort(self.t, kind="stable")
            self.near, self.when = self.near[_up(o, self.device)], self.t[o]
        i = torch.floor(self.near / self.cube).long()
        i -= i.min(0).values
        s = i.max(0).values + 1
        _, k, m = torch.unique((i[:, 0] * s[1] + i[:, 1]) * s[2] + i[:, 2], return_inverse=True, return_counts=True)
        self.all = torch.zeros((len(m), 3), device=self.device).index_add_(0, k, self.near) / m[:, None]

    @staticmethod
    def _level(X, K, P, shape, m):
        """Of points X those that fall into a picture, evenly `m` of them, as settle._level: (where, how far, which of the `m` there are)."""
        x, y, z = (a + P[i, 3] for i, a in enumerate(_turn(X, P)))
        q = z.clamp(min=1e-3)
        u, v = x / q * K[0, 0] + K[0, 2], y / q * K[1, 1] + K[1, 2]
        ok = (z > 0.2) & (z < 4) & (u > 1) & (v > 1) & (u < shape[1] - 2) & (v < shape[0] - 2)
        many, rank = ok.sum().clamp(min=1), ok.cumsum(0) - 1
        slot = torch.where(many > m, rank * m // many, rank)
        ok &= ~((many > m) & (rank > 0) & ((rank - 1) * m // many == slot))  # what is too many goes beside, with what is not in the picture
        slot = torch.where(ok, slot, m)
        got, there = torch.zeros((m + 1, 3), device=X.device), torch.zeros(m + 1, dtype=torch.bool, device=X.device)
        got[slot], there[slot] = torch.stack([u, v, z], 1), True
        return got[:m, :2], torch.where(there, got[:, 2], 1.0)[:m], there[:m]

    @torch.inference_mode()
    def right(self, frames, poses):
        """The depths of settle.Frames of one shape, seen from `poses`, put right: as Ruler.right. -> on the card: m, how far the points are from each (of 1; infinite:
        too few), and how far off each pixel may be, mm"""
        shape, dev = frames[0].depth.shape, self.device
        d = _up(np.stack([f.depth for f in frames]), dev).float() / METRE
        K, P = _card([f.K for f in frames], dev), _card(poses, dev)
        cut = np.searchsorted(self.when, [[f.t - NEAR_S, f.t + NEAR_S] for f in frames])
        # one picture after the other: the laser's points are more and more the longer the walk is
        near, every = ([torch.stack(x) for x in zip(*(self._level(X, k, p, shape, m) for X, k, p in zip(some, K, P)))]
                       for some, m in (([self.near[a:b:3] for a, b in cut.tolist()], 3000), ([self.all] * len(frames), MOST)))
        (d, off), (two, by) = _whole(d, *near), _whole(d, *every)
        poor = off > 0.08
        use = poor & (by < 0.12)
        d, off = torch.where(use[:, None, None], two, d), torch.where(use, by, torch.where(poor, torch.inf, off))
        for stiff in (0.6, 0.25):
            d, by, enough = _here_and_there(d, *every, stiff)
            off = torch.where(torch.isfinite(off) & enough, by, off)
        return d, off, off_by(d, K, *every, _up(np.stack([f.sure for f in frames]), dev).float())


class Swap:
    """`room`: a sums.Sums. Give it pictures (`put`), lines (`heard`) and ways (`aim`) as they come; `step` does the work, a little each time."""

    def __init__(self, room):
        self.room, self.mend, self.swapped, self.stream = room, Mend(), 0, None  # stream: of the card, for what is worked out before the room is touched
        self.shape = np.ceil(np.array(room.dim) * room.size / CELL).astype(int)
        self.clear()

    def clear(self):
        """Nothing is in the room, and nothing is known of what was."""
        self.room.clear()
        self.rule, self.dirty, self.laid_at, self.did = Rule(self.room.device), False, -np.inf, (0, 0)  # did: how many pictures the last step asked for, and moved as they were
        self.frames, self.puts, self.half_done = [], [], False  # half_done: something broke off while the room was changed, and what is in it nobody knows: `turn` lays it again
        self.points, self.near = [], []  # of each line its points on the processor, and the pieces it was told to
        self.new = []  # of the pictures that the last step put in otherwise: (which, its depth now, m; None: as it was)
        spots, pose = int(np.prod(SPOTS)), ((4, 4), float)
        # n: the frame's number; told: the tracker's pose; want: where it should be seen from; lies: where it is, upright; moved: how far that is, m; spot: what it shows,
        # before the camera; lump: where in the room that is; dull: no line had been there; had: how many of the laser's points; tries: it was asked in vain; there: it is
        # in the room; kept: it was moved as it was; lacks: not all of it went in, the card was full
        self.f = Rows(n=((), int), t=((), float), told=pose, upright=pose, want=pose, lies=pose, moved=((), float), spot=((spots, 3), float), lump=((spots,), int), dull=((spots,), bool), had=((spots,), int),
                      tries=((), int), asked=((), float), there=((), bool), kept=((), bool), lacks=((), bool))
        # worth: how loud a line should be; loud: how loud it is, 0 where it is not in the room
        self.l = Rows(n=((), int), told=pose, want=pose, lies=pose, worth=((), float), loud=((), float), moved=((), float), spot=((3, 3), float), first=((), int), many=((), int), lacks=((), bool))
        self.lit = np.zeros(self.shape.prod() + 1, int)  # the laser's points in each lump; the last is all that lies outside

    # ── what comes ──

    def put(self, frame, put=None):
        """A new picture; it goes in with the next step, or is in the room already as `put` has it."""
        want = frame.upright @ self.mend.pose(frame.n, frame.pose)
        self.f.add(n=frame.n, t=frame.t, told=frame.pose, upright=frame.upright, want=want, lies=want if put is None else put.pose, asked=-np.inf, there=put is not None, lacks=put is not None and put.lacks)
        self.frames.append(frame), self.puts.append(put)
        if put is not None:
            i = len(self.puts) - 1
            self._shows(i, put.depth)
            self._far(self.f, np.array([i]))

    def heard(self, lines, loud=QUIET):
        """New lines of the laser, as settle.Past keeps them. Nothing vouches yet for where they were taken: they are not `loud` (`trusted` changes that)."""
        lines = [a for a in lines if len(a[2])]
        if not lines:
            return
        first = len(self.rule.X)
        self.rule.put(lines)
        for (n, t, X, pose), P in zip(lines, self.mend.poses([a[0] for a in lines], np.array([a[3] for a in lines]))):
            self.l.add(n=n, told=pose, want=P, lies=P, worth=loud, spot=X[[0, len(X) // 2, -1]], first=first, many=len(X))
            self.points.append(X), self.near.append(None)
            first += len(X)
            np.add.at(self.lit, self._lump((X[::4] - P[:3, 3]) @ P[:3, :3]), 4)
        self.lit[-1] = 0

    def trusted(self, loud):
        """How loud each line heard so far should be from now on, or the first of them (worth.loud): it changes as the way is tied to what was seen long before, or found
        to be off it."""
        self.l.worth[:len(loud)] = np.where(np.asarray(loud) < SILENT, 0, loud)

    def aim(self, mend):
        """The way is known better."""
        self.mend, self.dirty = mend, True
        for r in (self.f, self.l):
            if len(r):
                P = mend.poses(r.n, r.told)
                r.want[:] = r.upright @ P if r is self.f else P
                self._far(r, slice(None))

    # ── how it lies ──

    @staticmethod
    def _far(r, k):
        """How far what these show lies from where it should, m."""
        S, z = r.spot[k], r.spot[k][..., 2] > 0
        go = r.want[k] @ np.linalg.inv(r.lies[k])
        d = np.linalg.norm(np.einsum("nij,nkj->nki", go[:, :3, :3], S) + go[:, None, :3, 3] - S, axis=2)
        r.moved[k] = (d * z).sum(1) / z.sum(1).clip(1)

    def _lump(self, X):
        k = np.floor((X - self.room.corner) / CELL).astype(int)
        ok = ((k >= 0) & (k < self.shape)).all(-1)
        return np.where(ok, (k[..., 0] * self.shape[1] + k[..., 1]) * self.shape[2] + k[..., 2], len(self.lit) - 1)

    def _shows(self, i, depth):
        """Notes what picture i shows, by its `depth` as it is known now, and what the laser has told of that."""
        f, K, (h, w) = self.f, self.frames[i].K, depth.shape
        v, u = (((np.arange(n) + 0.5) * m / n).astype(int) for n, m in zip(SPOTS, (h, w)))
        z = depth[np.ix_(v, u)] / METRE
        z = np.where(z < 3.5, z, 0)
        f.spot[i] = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v[:, None] - K[1, 2]) / K[1, 1] * z, z], -1).reshape(-1, 3)
        f.lump[i] = np.where(f.spot[i][:, 2] > 0, self._lump((f.spot[i] - f.lies[i][:3, 3]) @ f.lies[i][:3, :3]), len(self.lit) - 1)
        f.had[i] = self.lit[f.lump[i]]
        f.dull[i] = (f.had[i] < LIT) & (f.spot[i][:, 2] > 0)

    def wrong(self, now=np.inf):
        """How far each picture's things lie from where they should by what is known `now`, s, m: by its pose, and by its depth, as well as that can be told before it is
        worked out."""
        f = self.f
        n = self.lit[f.lump]
        depth = BARE * (f.dull & (n >= LIT)).mean(1) + GROWN * np.where((n >= LIT) & ~f.dull, 1 - f.had / np.maximum(n, 1), 0).mean(1)
        after = now > f.t + NEAR_S  # the lines after it are there
        depth = np.where(after | ~f.there, depth * 0.5 ** f.tries, 0) + np.where((f.asked < f.t + NEAR_S) & after, np.where(np.isneginf(f.asked), FIRST, GROWN), 0) + GROWN / 2 * f.kept
        return np.where(f.there | ~np.isneginf(f.asked), f.moved, 1.0), depth

    def waiting(self, now=np.inf):
        """How many pictures there is something to be done for."""
        (ask, move), rests = self._to_do(now), RESTS * self._coarse(now)
        return int(((ask > rests) | (move > rests)).sum())

    def missing(self):
        """How many pictures are not in the room though they may belong there: nobody has asked for them yet."""
        return int((~self.f.there & np.isneginf(self.f.asked)).sum())

    @staticmethod
    def _coarse(now):
        return 1.0 if np.isinf(now) else WALKING

    def _to_do(self, now):
        """How much each picture is in want of a new depth, and of being moved, m. Nobody waits for the one to have the other."""
        moved, depth = self.wrong(now)
        if self.room.fine.roomy():
            moved = np.where(self.f.lacks, np.maximum(moved, LACKS), moved)  # out and in again as it lies, and all of it this time
        return np.where(self.f.there, depth, moved + depth), np.where(self.f.there, moved, 0)

    # ── the work ──

    def step(self, now=np.inf, most=AT_ONCE):
        """The lines that lie wrong, and the worst pictures, put right: `most` by a new depth, and of those that are only to be moved AS_IT_IS. -> how many
        there were; 0: all is at rest. The card is waited for once."""
        if self.half_done:
            raise RuntimeError("nobody knows what is in the room: `turn` lays it again")
        self.new, self.did, rests = [], (0, 0), RESTS * self._coarse(now)
        self._lines(rests=LINE_RESTS * self._coarse(now))
        if not len(self.f) or not len(self.l):
            return 0
        f, (ask, move) = self.f, self._to_do(now)
        k = np.argsort(-ask, kind="stable")[:2 * most]
        k = k[ask[k] > rests]
        k = np.array([i for i in k if self.frames[i].depth.shape == self.frames[k[0]].depth.shape][:most], int)
        move[k] = 0
        as_it_is = np.argsort(-move, kind="stable")[:AS_IT_IS]
        as_it_is = as_it_is[move[as_it_is] > rests]
        if len(k) and self.stream:  # beside the live path, not before it in the card's queue
            self.stream.wait_stream(torch.cuda.current_stream(self.room.device))  # the new lines are there
            with torch.cuda.stream(self.stream):
                told = self._ask(k, now)
        else:
            told = self._ask(k, now) if len(k) else []
        told += [(i, self.puts[i], Put(self.puts[i].depth, self.puts[i].worth, f.want[i].copy(), self.puts[i].trust), None) for i in as_it_is]
        self.half_done = True
        for shape in {self.frames[i].depth.shape for i, *_ in told}:
            some = [x for x in told if self.frames[x[0]].depth.shape == shape]
            out, into = [(i, was) for i, was, _, _ in some if was], [(i, new) for i, _, new, _ in some if new]
            try:
                self.room.move([self.frames[i] for i, _ in out + into], [p for _, p in out + into], [-1] * len(out) + [1] * len(into))
            except Exception:
                f.asked[k] = -np.inf  # what was found for them is lost
                raise
        for i, was, new, all_ in told:
            self.puts[i], f.lies[i], f.there[i] = new, f.want[i], new is not None
            f.kept[i], f.lacks[i] = all_ is None and new is not None, new is not None and new.lacks
            self.new.append((i, all_))
        self.half_done, self.swapped, self.did = False, self.swapped + len(told), (len(k), len(as_it_is))
        for i, _, new, all_ in told:
            if all_ is not None or new is None:
                self._shows(i, new.depth if new else self.frames[i].depth)
        self._far(f, np.r_[k, as_it_is].astype(int))
        return len(k) + len(as_it_is)

    def _ask(self, k, now):
        """The depths of the pictures k worked out by all that is known now. -> of those that are to lie otherwise: (which, how it lies, how it is to lie, its depth, m)"""
        if self.dirty or now - self.laid_at >= LAY_S or self.rule.laid == 0:
            self.rule.lay(self.l.want)
            self.dirty, self.laid_at = False, now
        elif self.rule.laid < len(self.rule.t):
            self.rule.lay(self.l.want, False)
        f, frames = self.f, [self.frames[i] for i in k]
        d, off, by = self.rule.right(frames, f.want[k])
        got = [x.to("cpu", non_blocking=True) for x in (d, self.room.ready(d, _up(np.stack([x.sure for x in frames]), self.room.device)), worth_of(by), off)]
        if d.is_cuda:
            torch.cuda.current_stream(d.device).synchronize()  # the one time that the card is waited for
        out = []
        for i, all_, d, w, o in zip(k, *(x.numpy() for x in got)):
            was, new = self.puts[i], Put(d.copy(), w.copy(), f.want[i].copy(), trust(float(o))) if np.isfinite(o) else None
            same = was is not None and new is not None and _says_the_same(was, new)
            still, f.asked[i], f.kept[i] = f.moved[i] <= RESTS, now, False
            f.tries[i] = 0 if not (same or was is new) else f.tries[i] + still
            if was is new:  # nothing can be told of it, and it lies nowhere: so it does not lie wrong either
                f.lies[i] = f.want[i]
            if same and still or was is new:
                self._shows(i, d if new else self.frames[i].depth)
            else:
                out.append((i, was, new, all_))
        return out

    @torch.inference_mode()
    def turn(self, M=np.eye(4), empty=None, at_once=2 * AT_ONCE):
        """The whole room put together from nothing as it is, moved by M (4, 4): what lies in it keeps its depth and how loud it is. 10 s for a walk of
        four minutes on an RTX 2060 SUPER, for nothing is worked out anew. `empty`: who clears the room for it. Should it break off, it is half done, and moved: then once more, without M."""
        by, f, r, self.half_done = np.linalg.inv(M), self.f, self.l, True
        (empty or self.room.clear)()
        for a in (f, r):
            a.want[:], a.lies[:] = a.want @ by, a.lies @ by
        for shape in {x.depth.shape for x in self.frames}:
            k = [i for i, p in enumerate(self.puts) if p and p.depth.shape == shape]
            for i in range(0, len(k), at_once):
                some = k[i:i + at_once]
                for j in some:
                    self.puts[j].pose, self.puts[j].near = f.lies[j].copy(), None
                self.room.move([self.frames[j] for j in some], [self.puts[j] for j in some], [1] * len(some))
                f.lacks[some] = [self.puts[j].lacks for j in some]
        for i, x in enumerate(self.frames):  # which lumps of the room it shows
            f.lump[i] = np.where(f.spot[i][:, 2] > 0, self._lump((f.spot[i] - f.lies[i][:3, 3]) @ f.lies[i][:3, :3]), len(self.lit) - 1)
        r.worth[:], r.loud[:], was = np.where(r.loud > 0, r.loud, r.worth), 0, r.worth.copy()
        try:
            while self._lines():
                pass
        except Exception:
            self.half_done = True
            raise
        finally:
            r.worth[:] = was
        self.dirty, self.half_done = True, False

    def _lines(self, most=400, rests=LINE_RESTS):
        """The lines that lie wrong, or are too loud or too low, out and in again. -> how many"""
        r = self.l
        two = (r.loud > 0) & (r.worth > 0)  # it is in the room and should be
        anew = np.abs(np.log2(np.where(two, r.worth, 1) / np.where(two, r.loud, 1))) > LOUDER
        moved = np.where(r.lacks & self.room.fine.roomy(), np.maximum(r.moved, LACKS), r.moved)
        wrong = np.where(two, np.where(anew, 1.0, moved), (r.loud > 0) != (r.worth > 0))
        k = np.argsort(-wrong, kind="stable")[:most]
        k = k[wrong[k] > rests]
        if len(k):
            old, new = k[r.loud[k] > 0], k[r.worth[k] > 0]
            each = np.r_[old, new]
            i = _up(np.concatenate([np.arange(a, a + n) for a, n in zip(r.first[each], r.many[each])]).astype(np.int64), self.room.device)
            of = _up(np.repeat(np.arange(len(each)), r.many[each]).astype(np.int64), self.room.device)
            near, self.half_done = [self.near[j] for j in old] + [None] * len(new), True
            lacks = self.room.lines(self.rule.X[i], of, np.concatenate([r.lies[old], r.want[new]]), [-1] * len(old) + [1] * len(new), np.r_[r.loud[old], r.worth[new]], [self.points[j] for j in each], near)
            r.lacks[new] = lacks[len(old):]
            for j, x in zip(new, near[len(old):]):
                self.near[j] = x
            r.lies[k], r.loud[k], r.moved[k], self.half_done = r.want[k], r.worth[k], 0, False
        return len(k)


def _says_the_same(a, b):
    """Whether a picture says nearly the same as before: its depth within half of RESTS, and how sure it is within a third."""
    x, y = a.depth[::4, ::4].astype(int), b.depth[::4, ::4].astype(int)
    both = (x > 0) & (y > 0)
    if both.sum() < 0.9 * max((x > 0).sum(), (y > 0).sum(), 1):
        return False
    return np.abs(x - y)[both].mean() / METRE < RESTS / 2 and np.abs(a.worth[::4, ::4].astype(int) - b.worth[::4, ::4])[both].mean() < 6
