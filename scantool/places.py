"""Places known again. The tracker follows the camera from picture to picture; where a wall is blank it slips, and all that comes
after stands beside what came before. So of the pictures kept in full it is looked up what they show in common, however long ago
the one was taken, and the cameras and the points they share are solved together: the laser gives the metres, the tracker the
turns from one to the next where little is to be seen."""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import torch

import walk  # noqa: F401  (puts research/splat on the path)
from bundle import carried, solve
from from_walk import off_line, placed, tracks, wide

FEATURES = 2000  # of a picture
NEXT, AGAIN = 4, 10  # pictures it is held against: those just before it, and of the older ones those that look at the same place
REACH, AT, ANGLE = 0.9, 1.2, 50.0  # the same place: what lies 1.2 m ahead is within 0.9 m, and it is looked at from within 50 deg
FEWEST = 15  # matches that two pictures must have
BARE = 25  # sightings, with fewer a picture is not solved for but goes with those before and after it
ROUNDS = ((30, 5, 15), (6, 5, 15), (1.5, 5, 20))  # from coarse to fine: px where the loss lets go, times that where a sighting is left out, steps
EACH = 100  # points a picture may bring in: the solve takes 5 s for a walk of four minutes, and more tell nothing new
MOVE = 0.012  # m that the tracker may be off for each mm that it is unsure of, over a second: it slips without knowing
BEGUN_S = 15.0  # the way is laid upon what the tracker told of the first seconds
SLIPPED = 5.0  # px that matches of long ago are off the way: it is to be solved again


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


class Places:
    """`K`: of the full pictures, without the lens."""

    def __init__(self, K, device="cuda:0"):
        self.K, self.focal, self.device = K, float(K[0, 0]), device
        self.keys, self.links, self.known, self.wanted = [], {}, 0, False
        self.pool, self.lock, self.going = ThreadPoolExecutor(2), threading.Lock(), []

    def put(self, n, t, rgb, pose, line, doubt, leg):
        """A full picture; `line`: the laser's, on the plane z = 1, with its depth, m. Its features are looked for beside everything else."""
        with self.lock:
            self.going.append(self.pool.submit(self._key, n, t, rgb, pose, line, doubt, leg))

    def _key(self, n, t, rgb, pose, line, doubt, leg):
        g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        p, d = cv2.SIFT_create(FEATURES, contrastThreshold=0.01, edgeThreshold=12).detectAndCompute(g, None)
        if d is None or len(p) < FEWEST:
            return None
        q = (np.array([k.pt for k in p]) - self.K[:2, 2]) / self.K[[0, 1], [0, 1]]
        d = np.sqrt(d / np.maximum(np.abs(d).sum(1, keepdims=True), 1e-9)).astype(np.float16)
        return Key(n, t, pose, doubt, leg, q, torch.from_numpy(d).to(self.device), beside(line, q, self.focal))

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
        want = []
        for k in new:
            j = at[k.n]
            far = np.linalg.norm(spot - spot[j], axis=1)
            i = np.flatnonzero((far < REACH) & (ahead @ ahead[j] > np.cos(np.radians(ANGLE))) & (np.abs(np.arange(len(keys)) - j) > NEXT))
            i = [*i[np.argsort(far[i])[:AGAIN]], *range(max(0, j - NEXT), j), *range(j + 1, min(len(keys), j + NEXT + 1))]
            want += [(min(a, j), max(a, j)) for a in i]
        want = [(a, b) for a, b in dict.fromkeys(want) if (keys[a].n, keys[b].n) not in self.links]
        alike = [self._alike(keys[a], keys[b]) for a, b in want]
        found = self.pool.map(lambda x: self._one_place(keys[x[0][0]], keys[x[0][1]], *x[1]), zip(want, alike))
        for (a, b), m in zip(want, found):
            self.links[keys[a].n, keys[b].n] = m
            if m is not None and b - a > NEXT:
                self.known += 1
                e = off_line(np.c_[np.zeros(len(m[0]), int), np.ones(len(m[0]), int), m[0], m[1]], np.array([0, len(keys[a].q)]), np.concatenate([keys[a].q, keys[b].q]), P[[a, b], :3, :3], P[[a, b], :3, 3], self.focal)
                if len(e) >= 2 * FEWEST and float(np.median(e)) > SLIPPED and not self.wanted:
                    print(f"the picture at {keys[b].t:.0f} s shows what that at {keys[a].t:.0f} s did, {np.median(e):.0f} px off the way ({len(e)} matches)", flush=True)
                    self.wanted = True

    # ── all of it solved ──

    def _ties(self, keys):
        """How the camera went by the tracker from a picture to the next and to the sixth after it, within one of its maps:
        (i, j, the turn, how sure, rad, the move, how sure, m)."""
        out = [], [], [], [], [], []
        for step in (1, 6):
            for a, b in zip(range(len(keys)), range(step, len(keys))):
                s = keys[b].t - keys[a].t
                if keys[a].leg == keys[b].leg and s < 8:
                    unsure, went = np.sqrt(keys[b].doubt - keys[a].doubt), keys[b].pose @ np.linalg.inv(keys[a].pose)
                    for x, v in zip(out, (a, b, went[:3, :3], np.radians(0.08 + 0.12 * unsure), went[:3, 3], 0.002 + MOVE * unsure)):
                        x.append(v)
        return out

    def solve(self, mend):
        """The pictures' poses with all that is known of them: (frames' numbers, the tracker's poses, the mended), or None where nothing is
        to be solved. The first of them stays: it was taken at the board."""
        with self.lock:
            keys = self.keys
        at = {k.n: i for i, k in enumerate(keys)}
        m = [np.c_[np.full(len(i), at[a]), np.full(len(i), at[b]), i, j] for (a, b), v in self.links.items() if v is not None for i, j in (v,)]
        if len(keys) < 8 or not m:
            return None
        m, told = np.concatenate(m), np.array([k.pose for k in keys])
        P = mend.poses([k.n for k in keys], told)
        R, t, when = P[:, :3, :3], P[:, :3, 3], np.arange(len(keys))
        R0, t0 = R.copy(), t.copy()
        first = np.cumsum([0, *(len(k.q) for k in keys)])
        q, z, of = np.concatenate([k.q for k in keys]), np.concatenate([k.z for k in keys]), np.repeat(when, np.diff(first))
        a, b, *ties = (np.array(x) for x in self._ties(keys))
        for px, times, steps in ROUNDS:
            e = off_line(m, first, q, R, t, self.focal)
            fits = m[e < px * times * np.where(m[:, 1] - m[:, 0] > NEXT, 3, 1)]
            if not len(fits):
                return None
            k, p = tracks(fits, first, len(q))
            if not len(k):
                return None
            ray = np.einsum("nji,nj->ni", R[of[k]], np.c_[q[k], np.ones(len(k))])
            ray /= np.linalg.norm(ray, axis=1, keepdims=True)
            X, e = placed(ray, -np.einsum("nji,nj->ni", R, t)[of[k]], p, p.max() + 1, px, self.focal)
            good = e < px * times
            good &= (np.bincount(p[good], minlength=len(X)) >= 3)[p]
            broad, (ids, j) = np.zeros(len(X)), np.unique(p[good], return_inverse=True)
            broad[ids] = wide(ray[good], j, len(ids))
            good &= broad[p] > 1.0  # deg: seen from one side only a point tells nothing
            good &= self._best(k, p, z, of, len(X), good)[p]
            there = np.bincount(of[k[good]], minlength=len(keys)) >= BARE
            there[0] = True
            good &= there[of[k]]
            good &= (np.bincount(p[good], minlength=len(X)) >= 2)[p]
            if there.sum() < 4 or not good.any():
                return None
            k, (ids, j) = k[good], np.unique(p[good], return_inverse=True)
            no, s = np.cumsum(there) - 1, there[a] & there[b] if len(a) else np.zeros(0, bool)
            tied = (no[a[s]], no[b[s]], *(x[s] for x in ties)) if s.any() else None
            r, v, _, _ = solve(R[there], t[there], X[ids], no[of[k]], j, q[k], z[k], self.focal, self.device, tied, rounds=steps, px=px, loose=3.0, say=False)
            R, t = carried(R0, t0, when, there, r, v)
        self.wanted = False
        new = np.tile(np.eye(4), (len(keys), 1, 1))
        new[:, :3, :3], new[:, :3, 3] = R, t
        # what the solve left open: where all of it stands. It stands where the first seconds do, which the board gave
        begun = [i for i, k in enumerate(keys) if k.leg == keys[0].leg and k.t < keys[0].t + BEGUN_S]
        return np.array([k.n for k in keys]), told, new @ _agreed(np.linalg.inv(new[begun]) @ told[begun])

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


def _agreed(P):
    """The motion most of `P` (n, 4, 4) agree on: a slip among them has no say."""
    turned = np.arccos(((np.einsum("aij,bij->ab", P[:, :3, :3], P[:, :3, :3]) - 1) / 2).clip(-1, 1))
    k = turned[np.median(turned, 1).argmin()].argsort()[:len(P) // 2 + 1]
    u, _, v = np.linalg.svd(P[k, :3, :3].sum(0))
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v, np.median(P[k, :3, 3], 0)
    return M
