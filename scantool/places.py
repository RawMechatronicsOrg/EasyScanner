"""Places known again. The tracker follows the camera from picture to picture; where a wall is blank it slips, and all that comes
after stands beside what came before. So of the pictures kept in full it is looked up what they show in common, however long ago
the one was taken, and the cameras and the points they share are solved together: the laser gives the metres, the tracker the
turns from one to the next where little is to be seen.

With no board the tracker that is lost begins a map of its own, and says of where that lies no more than the sensors do: a leg of the way that is
apart. Two such are laid together here once pictures of both show one place, from two sides at least and all to the same end: a room put together
wrong is worse than one that lacks a piece."""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares

import walk  # noqa: F401  (puts research/splat on the path)
from bundle import carried, solve
from from_walk import off_line, placed, tracks, wide

FEATURES = 2000  # of a picture
NEXT, AGAIN = 4, 10  # pictures it is held against: those just before it, and of the older ones those that look at the same place
REACH, AT, ANGLE = 0.9, 1.2, 50.0  # the same place: what lies 1.2 m ahead is within 0.9 m, and it is looked at from within 50 deg
FEWEST = 15  # matches that two pictures must have
BARE = 25  # sightings, with fewer a picture is not solved for but goes with those before and after it
# from coarse to fine: px where the loss lets go, times that where a sighting is left out, steps, and the share of what all costs that one must take off for another to follow:
# what the two coarse rounds would do after that is some tenths of a mm, and the round after begins anew. With 1e-3 single pictures came out 8 mm elsewhere
ROUNDS = (30, 5, 15, 1e-4), (6, 5, 15, 1e-4), (1.5, 5, 20, 2e-6)
EACH = 100  # points a picture may bring in: the solve takes a second for a walk of four minutes, and more tell nothing new
MOVE = 0.012  # m that the tracker may be off for each mm that it is unsure of, over a second: it slips without knowing
BEGUN_S, LASTS_S = 15.0, 10.0  # the way is laid upon what the tracker told of the first seconds of the first of its maps that lasts so long
SLIPPED = 5.0  # px that matches of long ago are off the way: it is to be solved again
# of a leg that lies nobody knows how each picture is held against all of the others:
ONE_OF, CLOSER = 4, 8  # every so many-th of its features says which of them it is most like, and so many of those are looked at closely
VOTES, ALIKE = 12, 60  # features that two pictures must have in common then, to be looked at, and to be measured: with fewer they hardly ever show one place
PNP = 12.0  # px that a thing may be off for the net's depth
# px that what two pictures show may be off its line, and where on that the depth has it, where they agree on how two legs lie, for within a leg the tracker is off by
# some cm as well, a px being a mm a metre away; and where they say something else
OFF = (20, 45), (60, 120)
# two sets of legs are laid together by no fewer PAIRS of pictures that agree, more than half of all that show one place, of two from each set at least, taken so
# far APART_M from each other in one of the two; what they show is WIDE; down in the one is down in the other to TILT deg, and they are turned to each other by
# no more than TURN, which is more than the gyroscope loses
PAIRS, SHARE, APART_M, WIDE, TILT, TURN = 3, 0.5, 0.1, 0.4, 3.0, 15.0
AS_TOLD = 0.15, 3.0  # m, deg: where it is so near what the sensors have, two agree that know nothing of each other, and the pictures may be from one place
WORTH = 60  # matches that they have in all, of none more than 100
# where those that say otherwise are of one mind too, and worth so much of the first, there are two answers and none is taken: a thing that is there twice. The
# second lies ELSEWHERE by so many m or deg: nearer it is the same, and the way slipped
RIVAL, ELSEWHERE = 0.4, (0.3, 10.0)
KNOWN, AIR = 500, 0.25  # of a leg's laser points, where the room is known at so many, no more than this share may hang in the air before its walls: of 18 legs
# that lay right it was 17 % at most. It is no proof: of legs shifted by 0.3 m or turned by 15 deg on purpose most were not caught, they fall where nobody looked
# from where one leg ends to where the next begins the sensors alone know the way: to these deg and m, and so much worse for each second. In ten such gaps, 0.3 to
# 4.8 s long, they were 0.1 to 1.8 deg and 2 to 123 mm off
GAP_DEG, GAP_M = (0.4, 0.1), (0.02, 0.02)
FIRM, SLIPS = 6.0, 3.0  # so many times that they may be off before they are let go of, and that the tracker may within a leg
# with a board each map of the tracker begins there, so the board has how it lies to the first: to these deg and m, and worse as the tracker doubts since. Of a board seen in
# full its first poses were 2 to 6 mm and 0.2 deg off, of one seen for half a second and from the side 30 to 45 mm
BOARD = 0.2, 0.005
# what the board has wrong all the pictures of a map have from it: so they count as no more than so many. Of a play that lost its way the rest came out 15 mm off with 1, 11 with
# 3 and 10 with 7; where a hand had moved the board by 30 to 80 mm meanwhile, in another, 13, 19 and 34 to 58
SAY = 3
FAR_OFF, WORSE = 1.0, 0.05  # m that a leg may lie from where they have it, and so much more for each s squared that the tracker was lost
GUESSED = 1.0, 0.6  # lost longer than so many s and farther away than so many m the tracker begins at a place it guesses (`begin` in tracker.rs): only the turn is the sensors'


@dataclass
class Key:
    n: int  # the frame's number
    t: float
    pose: np.ndarray  # world to camera (4, 4) as the tracker told it
    doubt: float  # how unsure the tracker was till then, added up: mm squared, s
    leg: int  # which of the tracker's maps: from one to the next it says nothing
    q: np.ndarray  # features on the plane z = 1
    d: torch.Tensor  # what they look like
    z: np.ndarray  # the laser's range where it ran beside one, m, or NaN
    far: np.ndarray  # how far off each is by the net's depth, put right by the laser, m, or NaN


@dataclass
class Stretch:
    """The way in one of the tracker's maps without a break."""
    leg: int
    t: float  # when it began
    lost: float  # s without a pose before it
    jump: float  # m from the last pose before it to its first

    @property
    def guessed(self):
        return self.lost > GUESSED[0] and self.jump > GUESSED[1]


def beside(line, q, focal, off=26, hole=30):
    """The laser's range at the features `q` within `off` px of its line (points of the plane z = 1 and depth, m), where the line runs on
    both sides and is smooth; NaN elsewhere."""
    out = np.full(len(q), np.nan)
    if len(line) < 10 or not len(q):
        return out
    u, v, z = line[np.argsort(line[:, 0])].T
    k = np.searchsorted(u, q[:, 0]).clip(1, len(u) - 1)
    w = (q[:, 0] - u[k - 1]) / np.maximum(u[k] - u[k - 1], 1e-9)
    ok = (w >= 0) & (w <= 1) & (u[k] - u[k - 1] < hole / focal)
    ok &= np.abs(q[:, 1] - v[k - 1] - w * (v[k] - v[k - 1])) < off / focal
    ok &= np.abs(np.log(z[(k + 4).clip(max=len(u) - 1)] / z[(k - 5).clip(0)])) < 0.03
    out[ok] = (1 / ((1 - w) / z[k - 1] + w / z[k]))[ok]
    return out


def far_off(depth, K, q):
    """The `depth` (h, w), m, of the picture K at the features `q`; NaN where there is none or it jumps."""
    h, w = depth.shape
    u, v = (q * K[[0, 1], [0, 1]] + K[:2, 2]).round().astype(int).T
    ok = (u > 0) & (v > 0) & (u < w - 1) & (v < h - 1)
    u, v = u.clip(1, w - 2), v.clip(1, h - 2)
    about = np.stack([depth[v + a, u + b] for a, b in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))])
    return np.where(ok & (about.min(0) > 0) & (np.ptp(about, 0) < 0.05 * about[0]), about[0], np.nan).astype(float)


class Places:
    """`K`: of the full pictures, without the lens; `alone`: there is no board, and each leg has a world of its own; `firm`: the tracker is heard all
    through the solve, and the way does not hang on a map of it that did not last."""

    def __init__(self, K, device="cuda:0", alone=False, firm=False):
        self.K, self.focal, self.device, self.alone, self.firm = K, float(K[0, 0]), device, alone, firm
        self.rest = 0.0  # while others have work for the card that cannot wait: bundle.solve
        self.keys, self.links, self.known, self.wanted = [], {}, 0, False
        self.pool, self.lock, self.going = ThreadPoolExecutor(3 if alone else 2), threading.Lock(), []
        self.many = ThreadPoolExecutor(3) if alone else self.pool  # who measures what was found does not wait for features
        # with no board: {leg: (the set of legs that are known to lie how to each other, (4, 4): x_set of x_leg)}; how the camera went from one
        # picture to another of another set, x_b of x_a, as both show it, [(4, 4)]
        self.lies, self.went = {}, {}
        self.stretches = []
        self.tried = {}  # {two sets: how many pairs of pictures there were, and of what mend, when they were last fitted together}
        self.laid, self.heard = {}, set()  # {leg: where on its first map the tracker itself has laid it, (4, 4): x_map of x_leg}; those that were looked into
        self.down = {}  # {leg: which way is down in its world}

    def put(self, n, t, rgb, pose, line, doubt, leg, depth=None):
        """A full picture; `line`: the laser's, on the plane z = 1, with its depth, m; `depth`: (that of the picture, m, 0 where it is not known, its K).
        Its features are looked for beside everything else."""
        with self.lock:
            self.going.append(self.pool.submit(self._key, n, t, rgb, pose, line, doubt, leg, depth))

    def _key(self, n, t, rgb, pose, line, doubt, leg, depth):
        g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        p, d = cv2.SIFT_create(FEATURES, contrastThreshold=0.01, edgeThreshold=12).detectAndCompute(g, None)
        if d is None or len(p) < FEWEST:
            return None
        q = (np.array([k.pt for k in p]) - self.K[:2, 2]) / self.K[[0, 1], [0, 1]]
        d = np.sqrt(d / np.maximum(np.abs(d).sum(1, keepdims=True), 1e-9)).astype(np.float16)
        return Key(n, t, pose, doubt, leg, q, torch.from_numpy(d).to(self.device), beside(line, q, self.focal), far_off(*depth, q) if depth else np.full(len(q), np.nan))

    def take(self, wait=False):
        """Those new pictures whose features are found by now, or all of them."""
        with self.lock:
            now = [f for f in self.going if wait or f.done()]
            self.going = [f for f in self.going if f not in now]
        new = []
        for f in now:
            try:
                new.append(f.result())
            except Exception as e:  # one picture less
                print("! a picture's features were not found:", repr(e), flush=True)
        new = [k for k in new if k is not None]
        with self.lock:
            self.keys = sorted([*self.keys, *new], key=lambda k: k.n)
        return new

    # ── what two pictures have in common ──

    def _alike(self, a, b):
        """The features of `a` and of `b` that look the same, each the other's best and plainly better than the next."""
        s = b.d @ a.d.T
        v, k = s.topk(2, 1)
        far = torch.arccos(v.float().clamp(max=1))
        ok = (far[:, 0] < 0.85 * far[:, 1]) & (s.argmax(0)[k[:, 0]] == torch.arange(len(s), device=s.device))
        j = torch.nonzero(ok)[:, 0]
        return k[j, 0].cpu().numpy(), j.cpu().numpy()

    def _one_place(self, a, b, i, j):
        """Those of them that one move of the camera explains."""
        if len(i) >= FEWEST:
            _, m = cv2.findEssentialMat(a.q[i], b.q[j], np.eye(3), cv2.USAC_MAGSAC, 0.999, 1.5 / self.focal)
            if m is not None and m.sum() >= FEWEST:
                m = m.ravel() > 0
                return i[m], j[m]
        return None

    def link(self, new, mend):
        """Holds each new picture against its neighbours and against the older ones that by the way `mend` look at the same place."""
        with self.lock:
            keys = self.keys
        if len(keys) < 2 or not new:
            return
        P = mend.poses([k.n for k in keys], np.array([k.pose for k in keys]))
        ahead = P[:, 2, :3]
        spot = -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3]) + AT * ahead
        at = {k.n: i for i, k in enumerate(keys)}
        want, of = [], np.array([self.lies[k.leg][0] for k in keys]) if self.alone else np.zeros(len(keys))
        for k in new:
            j = at[k.n]
            far = np.linalg.norm(spot - spot[j], axis=1)
            i = np.flatnonzero((far < REACH) & (ahead @ ahead[j] > np.cos(np.radians(ANGLE))) & (np.abs(np.arange(len(keys)) - j) > NEXT) & (of == of[j]))
            i = [*i[np.argsort(far[i])[:AGAIN]], *range(max(0, j - NEXT), j), *range(j + 1, min(len(keys), j + NEXT + 1))]
            want += [(min(a, j), max(a, j)) for a in i if of[a] == of[j]]
        want = [(a, b) for a, b in dict.fromkeys(want) if (keys[a].n, keys[b].n) not in self.links]
        alike = [self._alike(keys[a], keys[b]) for a, b in want]
        found = self.many.map(lambda x: self._one_place(keys[x[0][0]], keys[x[0][1]], *x[1]), zip(want, alike))
        for (a, b), m in zip(want, found):
            self.links[keys[a].n, keys[b].n] = m
            if m is not None and b - a > NEXT:
                self.known += 1
                e = off_line(np.c_[np.zeros(len(m[0]), int), np.ones(len(m[0]), int), m[0], m[1]], np.array([0, len(keys[a].q)]), np.concatenate([keys[a].q, keys[b].q]), P[[a, b], :3, :3], P[[a, b], :3, 3], self.focal)
                if len(e) >= 2 * FEWEST and float(np.median(e)) > SLIPPED and not self.wanted:
                    print(f"the picture at {keys[b].t:.0f} s shows what that at {keys[a].t:.0f} s did, {np.median(e):.0f} px off the way ({len(e)} matches)", flush=True)
                    self.wanted = True

    # ── legs that lie nobody knows how ──

    @torch.inference_mode()
    def _votes(self, k, rest):
        """How many of a few of the picture's features each of the `rest` has."""
        out, q = [], k.d[::ONE_OF]
        for i in range(0, len(rest), 64):
            some = rest[i:i + 64]
            d = torch.zeros((len(some), max(len(x.d) for x in some), q.shape[1]), dtype=q.dtype, device=q.device)
            for a, x in zip(d, some):
                a[:len(x.d)] = x.d
            far = torch.arccos((q @ d.transpose(1, 2)).topk(2, 2).values.float().clamp(max=1))
            out.append((far[..., 0] < 0.8 * far[..., 1]).sum(1))
        return torch.cat(out).cpu().numpy()

    def _went(self, a, b, i, j):
        """How the camera went from the picture `a` to `b`, (4, 4): x_b of x_a, by the features `i` and `j` that are the same, which are places in the room by
        the depth of `a`, and once more by that of `b`: both, or one, or none where they do not agree."""
        got = []
        for p, q, r, s in ((a, b, i, j), (b, a, j, i)):
            z = p.far[r]
            k = np.isfinite(z)
            if k.sum() < FEWEST:
                continue
            X, x = np.c_[p.q[r], np.ones(len(r))][k] * z[k, None], q.q[s][k]
            ok, w, v, m = cv2.solvePnPRansac(X, x, np.eye(3), None, iterationsCount=300, reprojectionError=PNP / self.focal, confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
            if not ok or m is None or len(m) < max(FEWEST, 0.5 * k.sum()):
                continue
            m = m[:, 0]
            w, v = cv2.solvePnPRefineLM(X[m], x[m], np.eye(3), None, w, v)
            P = np.eye(4)
            P[:3, :3], P[:3, 3] = cv2.Rodrigues(w)[0], v[:, 0]
            got.append(P if p is a else np.linalg.inv(P))
        return got

    def begin(self, leg, by=None, t=0.0, lost=0.0, jump=0.0):
        """A leg of the way begins, or goes on (see Stretch). Of a new one nobody knows where it lies but that by the sensors its poses are to be moved `by` this."""
        self.stretches.append(Stretch(leg, t, lost, jump))
        self.lies.setdefault(leg, (leg, np.eye(4) if by is None else np.linalg.inv(by)))

    def most(self, lasted, now=None, more=1.5):
        """The legs that lie together and `lasted` longest, {leg: s}. Those of `now`, which have been seen all along, stay the ones till others are so many times `more`."""
        sets = {}
        for leg, (of, _) in list(self.lies.items()):
            sets.setdefault(of, set()).add(leg)
        long = {of: sum(lasted.get(k, 0) for k in s) for of, s in sets.items()}
        best = max(long, key=long.get)
        if now:
            of = self.lies[next(iter(now))][0]
            if long[of] and long[best] < more * long[of] + 5:
                best = of
        return frozenset(sets[best])

    def moves(self, mend, inside, legs):
        """{leg: what its poses are moved by} for Mend.lies: the legs `inside` where they lie, each other as the one before it in `legs`, for that is how the
        sensors have it."""
        out, last = {}, np.eye(4)
        for leg in list(legs):
            if leg in inside:
                k = np.flatnonzero(mend.leg(mend.n) == leg)
                last = mend.by[k[-1]] if len(k) else np.linalg.inv(self.lies[leg][1])
                out[leg] = np.linalg.inv(self.lies[leg][1])
            out.setdefault(leg, last)
        return out

    def _astray(self, one, two):
        """How far off the sensors may be from the legs `one` to the legs `two`, m."""
        a, b = ([i for i, s in enumerate(self.stretches) if s.leg in legs] for legs in (one, two))
        i, j = min(((min(x, y), max(x, y)) for x in a for y in b), key=lambda x: x[1] - x[0], default=(0, 0))
        return FAR_OFF + sum(WORSE * s.lost**2 + s.jump * s.guessed for s in self.stretches[i + 1:j + 1])

    def _bridged(self, a, b):
        """How well the sensors know the way from the picture `a` to `b` of another leg: deg, m; or None. Of a guessed place they know only the turn; and in a map that
        is come back to the pose is that map's, of which they say nothing."""
        s, i = b.t - a.t, [i for i, x in enumerate(self.stretches) if a.t < x.t <= b.t]
        if s >= 8 or any(self.stretches[k].leg == x.leg for k in i for x in self.stretches[:k]):
            return None
        return GAP_DEG[0] + GAP_DEG[1] * s, np.inf if any(self.stretches[k].guessed for k in i) else GAP_M[0] + GAP_M[1] * s

    def _poses(self, keys, mend):
        """The pictures' poses in the world of the set their leg is of."""
        P = mend.poses([k.n for k in keys], np.array([k.pose for k in keys]))
        solved = set(mend.leg(mend.n).tolist())
        return [p if k.leg in solved else k.pose @ np.linalg.inv(self.lies[k.leg][1]) for k, p in zip(keys, P)]

    def _together(self, one, two, S, mend, inside):
        """All that lies together with the leg `two` lies together with `one` from now on: x_one's set = S x_two's set. The world of the legs `inside` stays."""
        a, b = self.lies[one][0], self.lies[two][0]
        # pictures of the two that show something else have nothing in common after all, and the solve is not to hear of it
        at, pairs = {k.n: k for k in self.keys}, {}
        for n, m in list(self.links.items()):
            if m is not None:
                x, y = (at[i] for i in n)
                of = self.lies[x.leg][0], self.lies[y.leg][0]
                if of in ((a, b), (b, a)):
                    pairs[n] = (x, y, (), *m) if of == (a, b) else (y, x, (), *m[::-1])
        if pairs:
            for n, no in zip(pairs, self._between(list(pairs.values()), mend).against(S)):
                if no:
                    self.links[n] = None
                    self.went.pop(n, None)
        if b in {self.lies[k][0] for k in inside}:
            a, b, S = b, a, np.linalg.inv(S)
        self.lies |= {leg: (a, S @ M) for leg, (of, M) in list(self.lies.items()) if of == b}

    def join(self, mend, inside, air):
        """Lays together the legs that lay apart as far as their pictures show how. `inside`: the legs that are in the room, whose world stays; `air`: what the
        room says of others that would come into it ({leg: what its poses are moved by}): of each at how many of the laser's points it is known, and what share
        of them hangs in the air. -> whether there were any"""
        any_ = False
        for leg, M in list(self.laid.items()):  # the tracker's own word
            if leg in self.lies and leg not in self.heard:
                self.heard.add(leg)
                any_ |= self._lay(leg, M, mend, inside, air)
        while True:
            at, between = {k.n: k for k in self.keys}, {}
            for n, G in list(self.went.items()):
                a, b = (at[i] for i in n)
                s, t = self.lies[a.leg][0], self.lies[b.leg][0]
                if s != t:
                    between.setdefault((min(s, t), max(s, t)), []).append((a, b, G, *self.links[n]) if s < t else (b, a, [np.linalg.inv(g) for g in G], *self.links[n][::-1]))
            for (s, t), pairs in sorted(between.items(), key=lambda x: -len(x[1])):
                # a fit takes a second, and with ten legs apart there are many twos: none without a chance, and those that were refused not for each picture more
                if len(pairs) < PAIRS or min(len({p[k].n for p in pairs}) for k in (0, 1)) < 2 or sum(min(len(p[3]), 100) for p in pairs) < WORTH:
                    continue
                before, of = self.tried.get((s, t), (0, None)), len(mend.n) if {s, t} & {self.lies[k][0] for k in inside} else 0
                if before[1] == of and len(pairs) < before[0] + max(1, before[0] // 4):
                    continue
                self.tried[s, t] = len(pairs), of
                S = self._lies_by(pairs, mend)
                if S is None:
                    continue
                if self._in_the_air(s, t, S, inside, air):
                    continue
                self._together(s, t, S, mend, inside)
                any_ = True
                break
            else:
                return any_

    def _in_the_air(self, s, t, S, inside, air):
        """Whether what the laser saw in a leg of a set that would come into the room hangs in the air there. One leg is enough: two sets that lay apart from the room
        were laid together with nobody to ask. Of two such it is not known now either."""
        main = {self.lies[k][0] for k in inside}
        if t in main:
            s, t, S = t, s, np.linalg.inv(S)
        if s not in main:
            return False
        said = air({leg: np.linalg.inv(S @ M) for leg, (of, M) in list(self.lies.items()) if of == t})
        print("  of the laser's points there hang in the air: " + (", ".join(f"{100 * share:.0f} % of {n} of leg {leg}" for leg, (n, share) in said.items()) or "none is known"), flush=True)
        return any(n > KNOWN and share > AIR for n, share in said.values())

    def _lay(self, leg, M, mend, inside, air):
        """The tracker says how the leg lies on its first map; that has been mended since, here more and there less: as it is where the leg is counts. It is held
        against the sensors and the room as any other: where all was begun anew the first map is another, and its number is not told. -> whether it is taken"""
        on = min(list(self.lies))
        if self.lies[leg][0] == self.lies[on][0]:
            return False
        now, told, went = self.lies[on][1], {k.n: k.pose for k in self.keys}, 0.0
        k = np.flatnonzero(mend.leg(mend.n) == on)
        here = np.array([k.pose for k in self.keys if k.leg == leg]).reshape(-1, 4, 4)
        at = -np.einsum("nji,nj->ni", here[:, :3, :3], here[:, :3, 3])
        if len(k) and len(at):
            P = np.array([told[i] for i in mend.n[k].tolist()])
            c = -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])
            now = np.linalg.inv(mend.by[k[np.linalg.norm(c - at.mean(0) @ M[:3, :3].T - M[:3, 3], axis=1).argmin()]])
        B = self.lies[leg][1]
        S = now @ M @ np.linalg.inv(B)
        if len(at):
            x = at @ B[:3, :3].T + B[:3, 3]
            went = float(np.linalg.norm(x @ S[:3, :3].T + S[:3, 3] - x, axis=1).mean())
        if np.linalg.norm(_Between.turn(S)) > TURN or went > self._astray({on}, {leg}) or self._in_the_air(self.lies[on][0], self.lies[leg][0], S, inside, air):
            print(f"leg {leg}: the tracker laid it on its first map, but it does not fit there", flush=True)
            return False
        self._together(on, leg, S, mend, inside)
        return True

    def _between(self, pairs, mend):
        return _Between(pairs, *(self._poses([p[k] for p in pairs], mend) for k in (0, 1)), *([self._down(p[k].leg) for p in pairs] for k in (0, 1)), self.focal)

    def _lies_by(self, pairs, mend):
        """How the one of two sets of legs lies to the other, (4, 4): x_s = S x_t, by pictures of the one and of the other that show the same:
        (key, key, how the camera went from the first to the second, features of the first, of the second). None where that is not sure."""
        # some of them say it all: the best, but of no picture many
        count, some = {}, []
        for p in sorted(pairs, key=lambda p: -len(p[3])):
            if max(count.get(p[0].n, 0), count.get(p[1].n, 0)) < 6 and len(some) < 60:
                some.append(p)
                for k in p[:2]:
                    count[k.n] = count.get(k.n, 0) + 1
        w = self._between(some, mend)
        if (best := w.best(np.ones(len(some), bool))) is None:
            return None
        S, ok = best
        one, two = ({leg for leg, (of, _) in list(self.lies.items()) if of == self.lies[k][0]} for k in (some[0][0].leg, some[0][1].leg))
        why = w.doubts(S, ok, self._astray(one, two)) or w.second(S, ok)
        a, b = (sorted({p[k].leg for p in some}) for k in (0, 1))
        print(f"legs {a} and {b}: {ok.sum()} of {len(some)} pairs agree (of {len(pairs)}); {w.told}" + (f": not sure: {why}" if why else ""), flush=True)
        return None if why else S

    def _down(self, leg):
        """Which way is down in the world of the leg's set, by the sensors, or NaN."""
        return self.lies[leg][1][:3, :3] @ self.down[leg] if leg in self.down else np.full(3, np.nan)

    def seek(self, new, most=CLOSER):
        """Holds each new picture against those of all legs that lie nobody knows how to its own."""
        with self.lock:
            keys = self.keys
        want = []
        for k in new:
            rest = [x for x in keys if self.lies[x.leg][0] != self.lies[k.leg][0]]
            if rest:
                votes = self._votes(k, rest)
                want += [(min(k, x, key=lambda y: y.n), max(k, x, key=lambda y: y.n)) for x in (rest[i] for i in np.argsort(-votes, kind="stable")[:most] if votes[i] >= VOTES)]
        want = {(a.n, b.n): (a, b) for a, b in want if (a.n, b.n) not in self.links}
        alike = [self._alike(a, b) for a, b in want.values()]

        def measured(x):
            (a, b), (i, j) = x
            m = self._one_place(a, b, i, j) if len(i) >= ALIKE else None
            return m, m and self._went(a, b, *m)
        for n, (m, G) in zip(want, self.many.map(measured, zip(want.values(), alike))):
            self.links[n] = m
            if G:
                self.went[n] = G

    # ── all of it solved ──

    def _ties(self, keys):
        """How the camera went by the tracker from a picture to the next and to the sixth after it, within one of its maps, and with no board from one of
        them to the next by the sensors: (i, j, the turn, how sure, rad, the move, how sure, m, how many times that it may be off, whether it is the board's)."""
        out = [], [], [], [], [], [], [], []
        for step in (1, 6):
            for a, b in zip(range(len(keys)), range(step, len(keys))):
                s = keys[b].t - keys[a].t
                if self.alone and keys[a].leg != keys[b].leg and (sure := self._bridged(keys[a], keys[b])):
                    went = keys[b].pose @ np.linalg.inv(keys[a].pose)
                    for x, v in zip(out, (a, b, went[:3, :3], np.radians(sure[0]), went[:3, 3], sure[1], FIRM, False)):
                        x.append(v)
                if keys[a].leg == keys[b].leg and s < 8:
                    unsure, went = np.sqrt(keys[b].doubt - keys[a].doubt), keys[b].pose @ np.linalg.inv(keys[a].pose)
                    for x, v in zip(out, (a, b, went[:3, :3], np.radians(0.08 + 0.12 * unsure), went[:3, 3], 0.002 + MOVE * unsure, SLIPS, False)):
                        x.append(v)
        ties = self.by_board(keys)
        for a, b, turn, sure, move, near, k in ties:
            many = max(sum(keys[x[6]].leg == keys[k].leg for x in ties) / SAY, 1) ** 0.5  # as much less sure, and let go of as far off
            for x, v in zip(out, (a, b, turn, many * sure, move, many * near, FIRM / many, True)):
                x.append(v)
        return out

    def by_board(self, keys):
        """How the picture that the way hangs on stands to those of the first seconds of every other map of the tracker, for the board gave them all: (i, j, the turn, how sure,
        rad, the move, how sure, m, which of the two is the other map's). Without that a map that shows nothing of the others is held by whatever short piece lies between
        them, and that is where the way was lost."""
        if self.alone or not keys:
            return []
        first, began, out = self._begun(keys)[0], {}, []
        for i, k in enumerate(keys):
            t, doubt = began.setdefault(k.leg, (k.t, k.doubt))
            if k.leg != keys[first].leg and k.t - t < BEGUN_S:
                a, b = sorted((first, i))
                unsure, went = np.sqrt(k.doubt - doubt), keys[b].pose @ np.linalg.inv(keys[a].pose)
                out.append((a, b, went[:3, :3], np.radians(BOARD[0] + 0.12 * unsure), went[:3, 3], BOARD[1] + MOVE * unsure, i))
        return out

    def solve(self, mend, inside=None):
        """The pictures' poses with all that is known of them: (frames' numbers, the tracker's poses, the mended), or None where nothing is
        to be solved. The first of those that the way is laid on stays: with a board it was taken there, with none one is as good as another. `inside`: only those of these legs,
        which lie together."""
        with self.lock:
            keys = self.keys if inside is None else [k for k in self.keys if k.leg in inside]
        at = {k.n: i for i, k in enumerate(keys)}
        m = [np.c_[np.full(len(i), at[a]), np.full(len(i), at[b]), i, j] for (a, b), v in list(self.links.items()) if v is not None and a in at and b in at for i, j in (v,)]
        if len(keys) < 8 or not m:
            return None
        m, told = np.concatenate(m), np.array([k.pose for k in keys])
        P = mend.poses([k.n for k in keys], told)
        R, t, when = P[:, :3, :3], P[:, :3, 3], np.arange(len(keys))
        R0, t0 = R.copy(), t.copy()
        first = np.cumsum([0, *(len(k.q) for k in keys)])
        q, z, of = np.concatenate([k.q for k in keys]), np.concatenate([k.z for k in keys]), np.repeat(when, np.diff(first))
        a, b, *ties = (np.array(x) for x in self._ties(keys))
        begun = self._begun(keys)
        for px, times, steps, enough in ROUNDS:
            e = off_line(m, first, q, R, t, self.focal)
            fits = m[e < px * times * np.where(m[:, 1] - m[:, 0] > NEXT, 3, 1)]
            if not len(fits):
                return None
            k, p = tracks(fits, first, len(q))
            if not len(k):
                return None
            ray = np.einsum("nji,nj->ni", R[of[k]], np.c_[q[k], np.ones(len(k))])
            ray /= np.linalg.norm(ray, axis=1, keepdims=True)
            X, e = placed(ray, -np.einsum("nji,nj->ni", R, t)[of[k]], p, p.max() + 1, px, self.focal, dev=self.device)
            good = e < px * times
            good &= (np.bincount(p[good], minlength=len(X)) >= 3)[p]
            broad, (ids, j) = np.zeros(len(X)), np.unique(p[good], return_inverse=True)
            broad[ids] = wide(ray[good], j, len(ids))
            good &= broad[p] > 1.0  # deg: seen from one side only a point tells nothing
            good &= self._best(k, p, z, of, len(X), good)[p]
            there = np.bincount(of[k[good]], minlength=len(keys)) >= BARE
            there[begun[0]] = True
            good &= there[of[k]]
            good &= (np.bincount(p[good], minlength=len(X)) >= 2)[p]
            if there.sum() < 4 or not good.any():
                return None
            k, (ids, j) = k[good], np.unique(p[good], return_inverse=True)
            who, no, s = np.flatnonzero(there), np.zeros(len(keys), int), there[a] & there[b] if len(a) else np.zeros(0, bool)
            who = np.r_[begun[0], who[who != begun[0]]]  # the first that `solve` is given stays
            no[who] = np.arange(len(who))
            tied = loose = None
            if s.any():
                # a sighting that is listened to from 30 px off may cost 400 times what one of 1.5 may, and where a wall is blank the wrong ones outshouted the
                # tracker, and what lies between two maps the board: so in every round these are as sure of themselves beside them as in the last
                as_sure = np.where(self.firm | ties[5][s], px / ROUNDS[-1][0], 1.0)
                tied = no[a[s]], no[b[s]], ties[0][s], ties[1][s] / as_sure, ties[2][s], ties[3][s] / as_sure
                loose = torch.tensor(as_sure * ties[4][s], dtype=torch.float64, device=self.device)
            r, v, _, _ = solve(R[who], t[who], X[ids], no[of[k]], j, q[k], z[k], self.focal, self.device, tied, rounds=steps, px=px, loose=loose, say=False, rest=self.rest, enough=enough)
            R, t = carried(R0, t0, when, there, r[no[there]], v[no[there]])
        self.wanted = False
        new = np.tile(np.eye(4), (len(keys), 1, 1))
        new[:, :3, :3], new[:, :3, 3] = R, t
        # what the solve left open: where all of it stands. It stands where the first seconds do, which the board gave; with no board they are no better than
        # the rest, and so few would turn all of it: there it stands as the first leg does
        stood = told[begun] @ np.linalg.inv(self.lies[keys[0].leg][1]) if self.alone else told[begun]
        new = new @ _agreed(np.linalg.inv(new[begun]) @ stood)
        return np.array([k.n for k in keys]), told, new @ np.linalg.inv(self._level(keys, told, new)) if self.alone else new

    def _begun(self, keys):
        """Which pictures the way is laid on: with no board those of the first leg, else those of its first seconds. `firm`: of the first map that
        lasts, where none does yet of the longest: a map may be lost after one picture, and all of the way would hang on that."""
        if self.alone or not self.firm:
            return [i for i, k in enumerate(keys) if k.leg == keys[0].leg and (self.alone or k.t < keys[0].t + BEGUN_S)]
        lasts = {}
        for k in keys:
            began, _ = lasts.get(k.leg, (k.t, 0.0))
            lasts[k.leg] = began, k.t - began
        leg = next((leg for leg, (_, s) in lasts.items() if s > LASTS_S), max(lasts, key=lambda leg: lasts[leg][1]))
        return [i for i, k in enumerate(keys) if k.leg == leg and k.t < lasts[leg][0] + BEGUN_S]

    def _level(self, keys, told, new):
        """The turn about where the first camera stood that makes down down again in the world of `new`: each leg knows it for itself, by the sensors, and all
        of them together know it best."""
        by, down = np.einsum("nji,njk->nik", new[:, :3, :3], told[:, :3, :3]), np.zeros(3)
        for leg in {k.leg for k in keys}:
            if leg in self.down:
                d = np.mean([by[i] @ self.down[leg] for i, k in enumerate(keys) if k.leg == leg], 0)
                down += d / np.linalg.norm(d) * np.ptp([k.t for k in keys if k.leg == leg])
        M, c = upright(down), -new[0, :3, :3].T @ new[0, :3, 3]
        M[:3, 3] = c - M[:3, :3] @ c
        return M

    @staticmethod
    def _best(k, p, z, of, points, good):
        """Of each picture the EACH points that say most: seen in many, over a long time, or measured by the laser."""
        n = np.bincount(p[good], minlength=points)
        lo, hi, lit = np.full(points, 1 << 30), np.zeros(points, int), np.zeros(points, bool)
        np.minimum.at(lo, p[good], of[k[good]])
        np.maximum.at(hi, p[good], of[k[good]])
        lit[p[good][np.isfinite(z[k[good]])]] = True
        worth = n + 20 * lit + 0.1 * (hi - lo)
        s = np.flatnonzero(good)
        s = s[np.lexsort((-worth[p[s]], of[k[s]]))]
        rank = np.arange(len(s)) - np.searchsorted(of[k[s]], of[k[s]])
        keep = np.zeros(points, bool)
        keep[p[s[rank < EACH]]] = True
        return keep


def upright(down):
    """(4, 4): the least turn that makes `down` z."""
    if down is None or not np.any(down):
        return np.eye(4)
    axis = np.cross(down, [0, 0, 1.0])
    s = np.linalg.norm(axis)
    return _motion([*(axis / max(s, 1e-12) * np.arctan2(s, down[2])), 0, 0, 0])


class _Between:
    """Pictures of two sets of legs that show the same things, and what a motion S from the second set's world to the first one's makes of them:
    where a feature of the one is to be seen in the other, along a line whatever its depth, and where on that by the depth."""

    def __init__(self, pairs, A, B, down_a, down_b, focal, each=60):
        self.pairs, self.focal, self.A, self.B = pairs, focal, np.array(A), np.array(B)
        self.worth, rng, one, two, three = np.array([min(len(p[3]), 100) for p in pairs]), np.random.default_rng(0), [], [], []
        for k, (a, b, _, i, j) in enumerate(pairs):
            some = rng.permutation(len(i))[:each]
            x, y = np.c_[a.q[i[some]], np.ones(len(some))], np.c_[b.q[j[some]], np.ones(len(some))]
            u, v = a.far[i[some], None], b.far[j[some], None]
            o = np.full((len(some), 1), k)
            one.append(np.c_[o, x, y])
            two.append(np.c_[o, x * u, y][np.isfinite(u[:, 0])])
            three.append(np.c_[o, y * v, x][np.isfinite(v[:, 0])])
        self.one, self.two, self.three = (np.concatenate(x) for x in (one, two, three))
        self.down_a, self.down_b = np.array(down_a), np.array(down_b)
        self.told = ""

    def _off(self, S, of):
        """In px how far each match is from its line, and where the depth has it (n, 2), with the pair of each."""
        G = self.B @ np.linalg.inv(S) @ np.linalg.inv(self.A)
        H = np.linalg.inv(G)
        one, two, three = ((x if of is None else x[np.isin(x[:, 0], of)]) for x in (self.one, self.two, self.three))
        k, x, y = one[:, 0].astype(int), one[:, 1:4], one[:, 4:]
        R, t = G[k, :3, :3], G[k, :3, 3]
        ex, ey = np.cross(t, np.einsum("nij,nj->ni", R, x)), np.einsum("nji,nj->ni", R, np.cross(y, t))
        line = self.focal * (y * ex).sum(1) / np.sqrt((ex[:, :2] ** 2).sum(1) + (ey[:, :2] ** 2).sum(1) + 1e-12)
        deep = []
        for M, z in ((G, two), (H, three)):
            i = z[:, 0].astype(int)
            Y = np.einsum("nij,nj->ni", M[i, :3, :3], z[:, 1:4]) + M[i, :3, 3]
            deep.append(self.focal * (Y[:, :2] / np.maximum(Y[:, 2:], 0.05) - z[:, 4:6]))
        return k, line, np.concatenate([two[:, 0], three[:, 0]]).astype(int), np.concatenate(deep)

    def _tilt(self, S, of):
        """What is down in the one is down in the other: by how much it is not, deg; nothing where nobody knows what is down."""
        d = self.down_b[of] @ S[:3, :3].T - self.down_a[of]
        d = d[np.isfinite(d).all(1)]
        return np.degrees(d.mean(0)) if len(d) else np.zeros(3)

    @staticmethod
    def turn(S):
        """By how much the gyroscope was wrong, then, from the one to the other, deg."""
        return np.degrees(cv2.Rodrigues(S[:3, :3])[0][:, 0])

    def fit(self, S, of, loose=1.0):
        """The motion near S that fits the pairs `of` best."""
        many = np.bincount(self.one[:, 0].astype(int), minlength=len(self.pairs))

        def off(x):
            M = _motion(x) @ S
            k, line, i, deep = self._off(M, of)
            e = np.concatenate([line / loose, (deep / (PNP * loose)).ravel()])
            return np.r_[np.sign(e) * 2 * np.sqrt(np.log1p(e**2 / 4)) / np.sqrt(many[np.concatenate([k, np.repeat(i, 2)])] / 20), 10 * self._tilt(M, of), 3 * self.turn(M)]
        return _motion(least_squares(off, np.zeros(6), method="lm", diff_step=1e-6, max_nfev=300).x) @ S

    def _middle(self, S):
        """How far each pair is off, px: from its lines, and from where the depth has it, NaN where that is not known."""
        k, line, i, d = self._off(S, None)
        d = np.linalg.norm(d, axis=1)
        return (np.array([np.median(x[k == j]) if (k == j).any() else np.nan for j in range(len(self.pairs))]) for k, x in ((k, np.abs(line)), (i, d)))

    def agree(self, S):
        line, deep = self._middle(S)
        return (line < OFF[0][0]) & (deep < OFF[0][1])

    def against(self, S):
        """Which pairs say something else than S."""
        line, deep = self._middle(S)
        return (line > OFF[1][0]) | (deep > OFF[1][1])

    def best(self, of):
        """The motion that most of the pairs `of` agree on, and those that do; or None."""
        best = None
        for i in np.flatnonzero(of)[:12]:
            for G in self.pairs[i][2]:
                S = self.fit(np.linalg.inv(self.A[i]) @ np.linalg.inv(G) @ self.B[i], [i])
                ok = self.agree(S) & of
                if best is None or self.worth[ok].sum() > best[0]:
                    best = self.worth[ok].sum(), S, ok
        if best is None:
            return None
        _, S, ok = best
        for loose in (6, 4, 3):
            if ok.sum() < 2:
                break
            S = self.fit(S, np.flatnonzero(ok), loose)
            ok = self.agree(S) & of
        return S, ok

    def second(self, S, ok):
        """Whether those that say otherwise than the pairs `ok` have a motion of their own that is hardly worse."""
        rest, least = self.against(S), RIVAL * self.worth[ok].sum()
        if self.worth[rest].sum() < least or not (other := self.best(rest)) or self.worth[other[1]].sum() < least:
            return ""
        T = other[0]
        x = -np.einsum("nji,nj->ni", self.B[:, :3, :3], self.B[:, :3, 3]) + AT * self.B[:, 2, :3]
        away = float(np.linalg.norm(x @ (S - T)[:3, :3].T + (S - T)[:3, 3], axis=1).mean()), float(np.linalg.norm(self.turn(S @ np.linalg.inv(T))))
        return f"two answers, {away[0]:.2f} m and {away[1]:.0f} deg from each other" if away[0] > ELSEWHERE[0] or away[1] > ELSEWHERE[1] else ""

    def doubts(self, S, ok, astray):
        """Why this motion, that the pairs `ok` agree on, is not to be believed, or nothing; `astray`: m that the sensors may be off."""
        if ok.sum() < 2:
            self.told = "no two are of one mind"
            return self.told
        pairs = [p for p, k in zip(self.pairs, ok) if k]
        c = [-np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3]) for P in (self.A[ok], self.B[ok])]
        wide = [float(np.linalg.norm(np.ptp(x, axis=0))) for x in c]
        k = np.isin(self.two[:, 0], np.flatnonzero(ok))
        i = self.two[k, 0].astype(int)
        X = np.einsum("nji,nj->ni", self.A[i, :3, :3], self.two[k, 1:4] - self.A[i, :3, 3])
        size = float(np.linalg.norm(np.subtract(*np.percentile(X, [95, 5], axis=0)))) if len(X) else 0.0
        tilt, turn = float(np.linalg.norm(self._tilt(S, ok))), float(np.linalg.norm(self.turn(S)))
        known = np.isfinite(self.down_a[ok]).all(1) & np.isfinite(self.down_b[ok]).all(1)
        many, went = [len({p[k].n for p in pairs}) for k in (0, 1)], float(np.linalg.norm(c[1] @ S[:3, :3].T + S[:3, 3] - c[1], axis=1).mean())
        self.told = f"{many[0]} and {many[1]} pictures, {wide[0]:.2f} and {wide[1]:.2f} m apart at most, of what is {size:.2f} m wide; {f'tilt {tilt:.1f}' if known.any() else 'down is not known'}, turn {turn:.1f} deg, moved {went:.2f} m"
        no = {"too few": len(pairs) < PAIRS or min(many) < 2 or self.worth[ok].sum() < WORTH, "as many say otherwise": self.worth[ok].sum() <= SHARE * self.worth[ok | self.against(S)].sum(),
              "all from one place": max(wide) < APART_M and not (went < AS_TOLD[0] and turn < AS_TOLD[1]), "all of one thing": size < WIDE, "down is not down": tilt > TILT, "turned too far": turn > TURN, "too far off": went > astray}
        return ", ".join(k for k, v in no.items() if v)


def _motion(x):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = cv2.Rodrigues(np.asarray(x[:3], float))[0], x[3:]
    return M


def _agreed(P):
    """The motion most of `P` (n, 4, 4) agree on: a slip among them has no say."""
    turned = np.arccos(((np.einsum("aij,bij->ab", P[:, :3, :3], P[:, :3, :3]) - 1) / 2).clip(-1, 1))
    k = turned[np.median(turned, 1).argmin()].argsort()[:len(P) // 2 + 1]
    u, _, v = np.linalg.svd(P[k, :3, :3].sum(0))
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v, np.median(P[k, :3, 3], 0)
    return M
