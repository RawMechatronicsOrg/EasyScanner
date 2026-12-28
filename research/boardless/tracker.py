"""The base tracker: the camera's pose from the scene's own texture, in the board's millimetres.

While the board gives poses, pieces of the picture outside it are followed and their places in space
found: a map in the board's frame, so its scale is the board's. Without the board the next pose is
expected from the gyroscope (the turn) and the accelerometer (the shift, inertia.py), each mapped point
is looked for only where that puts it, and the pose is fitted to where they are found, each through the
row it was seen by. Where nothing sound is found, a coarse search asks a few pieces which shift of the
camera they agree on. Whenever the camera has moved on a little the picture is kept, and the last kept
pictures and the points they saw are adjusted together (adjust.py). The pictures the board gave the pose
of do not move: they hold the map's place and size, and coming back to what they saw takes off the drift.
"""

import time
from dataclasses import dataclass

import cv2
import numpy as np

from adjust import adjust, look, slopes
from geom import STILL, Motion, centre, exp, log, ortho, project, skew, solve_pose
from inertia import Inertia, fused
from patches import Pieces, align, information, pyramid, slide

BOARD, MAP, LOST = "board", "map", "lost"
# px about what must not be seen where no piece of picture is taken: a piece at the coarsest level reaches so far
RIM = 26
# and about the laser's stripe, which is thin: at the finest level
STRIPE_RIM = 7


def doubt(turn_deg, shift_mm):
    """A pose's covariance, as `solve_pose` counts it."""
    return np.diag(np.repeat([np.radians(turn_deg), shift_mm], 3) ** 2)


# of the board's pose; and what no number of points takes off a picture's pose: their places share an error
BOARD_DOUBT, LEAST_DOUBT = doubt(0.03, 0.15), doubt(0.06, 0.3)
# how far from the place a coarse search gives the camera may be, mm
COARSE_MM = 30.0
# a pose so many sigmas from where the sensors put it is not the camera's: a picture shown twice, say. The true ones of the
# strobed films are within 2.3 of them
ASTRAY = 4.0
# faster than a hand is no speed of the phone, but an error of the accelerometer: of a long loss, or a knock
HAND_MM_S = 400.0


def hands(v):
    return v if np.linalg.norm(v) < HAND_MM_S else np.zeros(3)


@dataclass
class Options:
    points: int = 350
    # pieces less alike than this are not the point (occluded, blurred, glare)
    alike: float = 0.75
    # how far from the expected place a point may be found, px: three sigma of what is not known of it, between these
    near_px: float = 3.0
    search_px: float = 14.0
    # a point is used for poses once its place is known this well, mm: across an edge it lies on, and along it
    known_mm: float = 1.0
    along_mm: float = 10.0
    min_points: int = 12
    # so many of the last kept pictures move when the map is adjusted; those before them stay
    window: int = 12
    # and so many sightings a point keeps from those that stay
    sightings: int = 16
    # a pose that may be further off than this is no pose
    lost_mm: float = 2.0
    # a pose is one only when so many points agree with it, this share of the pieces found and this share of all looked
    # for. Near where it is expected a wrong pose has not half of that
    least: int = 20
    agree: float = 0.25
    seen: float = 0.08
    # with fewer points than this, and less than this share of those looked for, a pose is followed but not told: half of
    # those more than 5 mm off are such, and one in two hundred of the good ones
    tell: int = 80
    tell_seen: float = 0.35
    # and where it may be anywhere: two squares along a chequered print a fifth of the pieces agree as well
    back_agree: float = 0.4
    back_seen: float = 0.3
    back_mm: float = 1.5
    # and no other place about it may have more than this of its share: a print's next square has two thirds
    rival: float = 0.85
    # how far off the turn may be once the way was lost, deg
    back_deg: float = 1.5
    # the map learns only from a pose that this share of the pieces found agree with
    learn: float = 0.4
    # the coarse search: the pyramid's level, how many pieces, how far for a frame's surprise and at most, in that level's pixels
    level: int = 2
    votes: int = 80
    reach: int = 10
    reach_most: int = 48
    # so many frames without a pose, and what the sensors tell of the place is no better than any guess
    adrift: int = 20
    # without an accelerometer: the error over a frame of the gyroscope's turn, and of the last speed's shift
    turn_deg: float = 0.05
    shift_mm: float = 6.0
    # a picture is kept once the camera has turned or moved so far from the last one
    keep_deg: float = 2.0
    keep_mm: float = 12.0
    use_gyro: bool = True
    use_shutter: bool = True


@dataclass
class Out:
    i: int
    t: float
    pose: tuple | None
    how: str
    points: int = 0
    rms: float = float("nan")
    ms: float = 0.0
    # how far off the pose may be by its own reckoning, mm; a lost frame's is why it is lost
    sure_mm: float = float("nan")
    # how far the expected pose put the points from where they were found, px (median)
    expected_px: float = float("nan")
    # how many known points were looked for and found alike, and how far a coarse search went, in its pixels
    looked: int = 0
    found: int = 0
    wide: int = 0


class Points:
    """Points in the board's frame, each with the information its sightings gave (3x3, 1/mm2) and the pictures it is found by.
    `id` is a point's own number for good; `pics` how many kept pictures saw it; `rough` by how much its information is cut,
    for it is found worse than its piece promises: a shadow's edge or a round thing's outline moves as the camera does."""

    REFS = 6
    born = 0

    def __init__(self):
        self.X = np.zeros((0, 3))
        self.H = np.zeros((0, 3, 3))
        self.b = np.zeros((0, 3))
        self.seen = np.zeros(0, int)
        self.missed = np.zeros(0, int)
        self.id = np.zeros(0, int)
        self.pics = np.zeros(0, int)
        self.rough = np.zeros(0)
        self.last_view = np.zeros((0, 3))
        self.kf = np.zeros((0, self.REFS), int)
        self.uv = np.zeros((0, self.REFS, 2))
        self.dir = np.zeros((0, self.REFS, 3))
        self.far = np.zeros((0, self.REFS))

    def __len__(self):
        return len(self.X)

    def add(self, X, H, kf, uv, view, far):
        n = len(X)
        cat = lambda a, v: np.concatenate([a, v])  # noqa: E731
        self.X, self.H = cat(self.X, X), cat(self.H, H)
        self.b = cat(self.b, np.einsum("nij,nj->ni", H, X))
        self.seen, self.missed = cat(self.seen, np.ones(n, int)), cat(self.missed, np.zeros(n, int))
        self.id = cat(self.id, np.arange(self.born, self.born + n))
        self.born += n
        self.pics, self.rough = cat(self.pics, np.ones(n, int)), cat(self.rough, np.full(n, 4.0))
        self.last_view = cat(self.last_view, view)
        k = np.full((n, self.REFS), -1)
        k[:, 0] = kf
        u, d = np.zeros((n, self.REFS, 2)), np.zeros((n, self.REFS, 3))
        u[:, 0], d[:, 0] = uv, view
        self.kf, self.uv, self.dir = cat(self.kf, k), cat(self.uv, u), cat(self.dir, d)
        self.far = cat(self.far, np.repeat(far[:, None], self.REFS, 1))

    def keep(self, m):
        for k, v in vars(self).items():
            if k != "born":
                setattr(self, k, v[m])

    def unlike(self, idx, c):
        """How unlike the view of the points `idx` from `c` is to each of their kept looks: 1 at 28 degrees aside or 1.6 times
        as near. (n, REFS), and the angle's cosine."""
        view = self.X[idx] - c
        far = np.linalg.norm(view, axis=1)
        cos = np.einsum("nki,ni->nk", self.dir[idx], view / far[:, None])
        cos[self.kf[idx] < 0] = -2
        return (1 - cos) / 0.117 + (np.log(far[:, None] / self.far[idx]) / 0.45) ** 2, cos

    def views(self):
        """From how many sides each was seen: between two adjustments, and by the pictures kept."""
        return np.maximum(self.seen, self.pics)

    def sigma(self):
        return np.sqrt(1 / np.maximum(np.linalg.eigvalsh(self.H)[:, 0], 1e-12))


class Tracker:
    def __init__(self, cam, gyro, opt=None, acc=None):
        """`acc`: an `inertia.Accelerometer` that knows its place in the phone, or None."""
        self.cam, self.gyro, self.opt = cam, gyro, opt or Options()
        self.inertia = Inertia(gyro, acc) if acc and gyro and self.opt.use_gyro else None
        # whether the sensors brought it from the last picture to this one, both of them and all the way
        self.carried = False
        # frames since the last pose, a doubtful one too; and how many places a long search has been to
        self.lost = self.asked = 0
        self.p = Points()
        self.keyframes = []
        self.pose = None
        self.t = None
        self.speed = np.zeros(3)
        # the lens's model may turn back before the corners, and a piece needs its margin
        v, u = np.mgrid[0 : cam.h, 0 : cam.w]
        z = cam.rays(np.stack([u.ravel(), v.ravel()], 1))
        ok = np.linalg.norm(cam.pixels(np.c_[z, np.ones(len(z))] * 300.0) - np.stack([u.ravel(), v.ravel()], 1), axis=1) < 0.05
        self.valid = cv2.erode(ok.reshape(cam.h, cam.w).astype(np.uint8) * 255, np.ones((21, 21), np.uint8), borderValue=0)

    # ── motion ──

    def turning(self, *times):
        """Whether the gyroscope tells of this time, or of all between two."""
        return bool(self.opt.use_gyro and self.gyro and self.gyro.covers(*times))

    def rate(self, t):
        """How fast the camera turns, rad/s about its axes: by the gyroscope, or as it last did."""
        w = self.gyro.rate(t) if self.opt.use_gyro and self.gyro else None
        return w if w is not None else np.zeros(3) if self.last_turn is None else -self.last_turn

    def motion(self, pose, frame):
        if not self.opt.use_shutter or not frame.readout:
            return STILL
        return Motion(self.rate(frame.t), pose[0] @ self.speed, frame.readout)

    def expect(self, t):
        """The pose at `t` before its picture is looked at, and its covariance."""
        self.carried = bool(self.inertia) and self.inertia.tells(t)
        if self.carried:
            self.inertia.advance(t)
            self.speed = self.inertia.speed(self.rate(t))
            if self.lost > self.opt.adrift:
                # summed up over so long it may be metres a second, and bends every picture read row after row
                self.speed = hands(self.speed)
            return self.inertia.pose(), self.inertia.doubt()
        R, turn = self.pose[0], self.opt.turn_deg
        if self.turning(self.t, t):
            R = ortho(self.gyro.turn(self.t, t) @ R)
        elif self.last_turn is not None:
            R, turn = ortho(exp(self.last_turn * (t - self.t)) @ R), 0.5
        c = centre(self.pose) + self.speed * (t - self.t)
        return (R, -R @ c), doubt(turn, self.opt.shift_mm) * (1 + self.lost)

    def moved(self, pose, t, cov):
        """The pose found at `t`, known by its picture to `cov`."""
        dt = t - self.t
        if dt > 0 and not self.lost:
            # half of the old: a pose's error turns the next one the other way through the shutter, and would grow from frame to frame
            new = log(pose[0] @ self.pose[0].T) / dt
            self.last_turn = new if self.last_turn is None else 0.5 * self.last_turn + 0.5 * new
        if self.carried:
            if self.lost > self.opt.adrift:
                self.inertia.again(pose, t, cov, self.speed, self.rate(t))
            elif self.inertia.surprise(pose, cov) > ASTRAY:
                # the board's pose, for one by the map is not taken then: the phone was knocked, or the board. Corrected by it the
                # filter would believe in another gravity, and refuse every true pose once the board is gone
                self.inertia.again(pose, t, cov, hands(self.speed), self.rate(t))
            else:
                self.inertia.correct(pose, fused(self.inertia.doubt(), cov))
            self.speed = self.inertia.speed(self.rate(t))
        else:
            if self.lost:
                # how it moved meanwhile is not known
                self.speed = np.zeros(3)
            elif dt > 0:
                v = (centre(pose) - centre(self.pose)) / dt
                # a hand's speed changes little in a frame; the pose's own noise over one frame is as large
                self.speed = 0.5 * self.speed + 0.5 * v
            if self.inertia:
                self.inertia.again(pose, t, cov, self.speed, self.rate(t))
        self.pose, self.t, self.lost = pose, t, 0

    last_turn = None

    # ── finding the map's points in a picture ──

    def unsure(self, pose, cov, idx):
        """What a pose's doubt `cov` and the points' own places leave open of where they are seen: (n, 2, 2), px2."""
        Y = self.p.X[idx] @ pose[0].T + pose[1]
        Jc, Jx = slopes(self.cam.f, pose[0][None], Y, np.zeros(len(idx), int))
        return Jc @ cov @ Jc.transpose(0, 2, 1) + Jx @ np.linalg.inv(self.p.H[idx]) @ Jx.transpose(0, 2, 1)

    def pieces(self, pose, motion, idx, off_px=0, most=10**6):
        """Of the points `idx` those that should be seen from `pose`, `most` of them: (indices, px, their pieces as `align` takes them).
        With `off_px` the pose may be so far off: a point it puts outside, or where nothing may be seen, is as good as any."""
        p = self.p
        xc = p.X[idx] @ pose[0].T + pose[1]
        px = project(self.cam, pose, p.X[idx], motion)
        rim = 8 - off_px
        inside = (xc[:, 2] > 30) & (px > rim).all(1) & (px[:, 0] < self.cam.w - 1 - rim) & (px[:, 1] < self.cam.h - 1 - rim)
        if not off_px:
            inside[inside] = self.clear[np.round(px[inside, 1]).astype(int), np.round(px[inside, 0]).astype(int)] > 0
        idx, px = idx[inside], px[inside]
        if len(idx) > most:
            pick = np.linspace(0, len(idx) - 1, most).astype(int)
            idx, px = idx[pick], px[pick]
        if not len(idx):
            return idx, px, None
        # the kept picture seen from nearest to this side
        unlike, cos = p.unlike(idx, centre(pose))
        r = unlike.argmin(1)
        near = cos[np.arange(len(idx)), r] > np.cos(np.radians(28))
        idx, px, r = idx[near], px[near], r[near]
        of, uv = p.kf[idx, r], p.uv[idx, r]
        used, at = np.unique(of, return_inverse=True)
        R, T = (np.array([self.keyframes[k]["pose"][i] for k in used]).reshape(-1, *shape)[at] for i, shape in ((0, (3, 3)), (1, (3,))))
        return idx, px, Pieces({k: self.keyframes[k]["pyr"] for k in used}, of, uv, self.warp(R, T, pose, p.X[idx], uv))

    def find(self, pyr, pose, motion, idx, cov):
        """The points `idx` that should be seen from `pose`, known to `cov`, looked for near where it puts them:
        (indices, px, expected px, information (n, 2, 2), whether found)."""
        idx, px, pieces = self.pieces(pose, motion, idx)
        if not len(idx):
            return idx, px, px, np.zeros((0, 2, 2)), np.zeros(0, bool)
        got, alike, steep = align(pieces, pyr, px)
        reach = np.clip(3 * np.sqrt(np.linalg.eigvalsh(self.unsure(pose, cov, idx))[:, 1]), self.opt.near_px, self.opt.search_px)
        ok = (alike > self.opt.alike) & (np.linalg.norm(got - px, axis=1) < reach)
        at = np.clip(np.round(got), 0, [self.cam.w - 1, self.cam.h - 1]).astype(int)
        seen = self.clear[at[:, 1], at[:, 0]] > 0
        return idx[seen], got[seen], px[seen], information(steep[seen]), ok[seen]

    def shifts(self, pyr, start, motion, reach, known, best=1):
        """The poses about `start` that the most pieces agree on, coarsely: the turn is the gyroscope's, which is good to a
        fraction of a degree, so only the camera's shift is asked for. Each piece says how alike it is at every place within
        `reach`; a shift of the camera picks one place of each piece, and the sum decides. An edge that looks the same
        all along it, or a zip's teeth, are no trouble: they agree with many shifts, and all together with one."""
        o = self.opt
        idx, px, pieces = self.pieces(start, motion, known, (reach - 1) * 2**o.level, o.votes)
        if len(idx) < o.min_points:
            return []
        maps, off = slide(pieces, pyr, px, o.level, reach, self.clear)
        maps = np.maximum(maps - 0.5, 0)
        xc = self.p.X[idx] @ start[0].T + start[1]
        J = slopes(self.cam.f, np.eye(3)[None], xc, np.zeros(len(xc), int))[1] / 2**o.level
        mm = np.median(xc[:, 2]) * 2**o.level / self.cam.f

        def vote(d, maps):
            """The sum over the pieces for the camera's shifts `d` (m, 3), mm, in its own frame."""
            got = np.zeros(len(d), np.float32)
            for m, j, z, c in zip(maps, J, xc[:, 2], off):
                u = np.round(-(d @ j.T) * (z / (z - d[:, 2]))[:, None] + c).astype(int) + reach
                ok = ((u >= 0) & (u < 2 * reach + 1)).all(1)
                got[ok] += m[u[ok, 1], u[ok, 0]]
            return got

        def grid(n, step, deep):
            a, b = np.arange(-n, n + 1) * step * mm, np.arange(-(n // 3), n // 3 + 1) * deep * step * mm
            return np.stack(np.meshgrid(a, a, b, indexing="ij"), -1).reshape(-1, 3)

        # far: every third pixel first, each map's best of three by three
        k = 3 if reach > 12 else 1
        d = grid(reach // k, k, 3)
        d = d[d[:, 2] < 0.5 * xc[:, 2].min()]
        got = vote(d, [cv2.dilate(m, np.ones((3, 3), np.uint8)) for m in maps] if k > 1 else maps)
        peaks = []
        for _ in range(best if k == 1 else 4 * best):
            i = int(got.argmax())
            if got[i] <= 0:
                break
            s, v = d[i], got[i]
            if k > 1:
                near = s + grid(3, 1, 1)
                again = vote(near, maps)
                s, v = near[again.argmax()], again.max()
            peaks.append((v, s))
            got[np.linalg.norm(d - d[i], axis=1) < 4 * k * mm] = 0
        peaks.sort(key=lambda a: -a[0])
        return [(start[0], start[1] - s) for _, s in peaks[:best]]

    def warp(self, kR, kT, pose, X, uv):
        """How the surface about each of X, taken to face the camera (kR, kT) of its kept picture, moves a pixel of that at
        `uv`: (n, 2, 2)."""
        R = pose[0] @ kR.transpose(0, 2, 1)
        t = pose[1] - np.einsum("nij,nj->ni", R, kT)
        z = np.einsum("nj,nj->n", kR[:, 2], X) + kT[:, 2]
        out = np.zeros((len(X), 2, 2))
        at = []
        for d in ((0, 0), (4, 0), (0, 4)):
            q = np.c_[self.cam.rays(uv + np.array(d, float)), np.ones(len(X))] * z[:, None]
            at.append(self.cam.pixels(np.einsum("nij,nj->ni", R, q) + t))
        out[:, :, 0], out[:, :, 1] = (at[1] - at[0]) / 4, (at[2] - at[0]) / 4
        size = np.linalg.det(out)
        bad = ~((size > 0.3) & (size < 3.3))
        out[bad] = np.eye(2)
        return out

    # ── mapping ──

    def rays(self, pose, motion, idx, px):
        """The rays (x/z, y/z) the points `idx` were seen along, taken from their rows' moments to the frame's."""
        z = self.cam.rays(px)
        if not motion.readout:
            return z
        ray = np.c_[z, np.ones(len(z))] * (self.p.X[idx] @ pose[0].T + pose[1])[:, 2:]
        tau = motion.tau(px[:, 1], self.cam.h)[:, None]
        ray = np.einsum("nij,nj->ni", exp(motion.w * tau), ray + motion.v * tau)
        return ray[:, :2] / ray[:, 2:]

    def sight(self, pose, motion, idx, px, W):
        """New points `idx` seen at `px` from `pose`: their places are the better known, until the map's next adjustment."""
        p = self.p
        c = centre(pose)
        view = p.X[idx] - c
        dist = np.linalg.norm(view, axis=1)
        view /= dist[:, None]
        # the same view again tells nothing new: its error is the pose's, and that is the same too
        new = np.einsum("ni,ni->n", p.last_view[idx], view) < np.cos(np.radians(0.6))
        # a point's place moves with its first sightings; a sighting far from a known place is not of it
        e = np.linalg.norm(project(self.cam, pose, p.X[idx], motion) - px, axis=1)
        sane = e < np.maximum(3.0, 3 * self.cam.f * p.sigma()[idx] / dist)
        j = np.nonzero(new & sane)[0]
        if len(j):
            k, one = idx[j], np.zeros(len(j), int)
            R, T = pose[0][None], pose[1][None]
            r, Y = look(self.cam.f, R, T, p.X, self.rays(pose, motion, k, px[j]), one, k)
            J = slopes(self.cam.f, R, Y, one)[1]
            JW = J.transpose(0, 2, 1) @ (W[j] / p.rough[k][:, None, None])
            H = JW @ J
            p.b[k] += np.einsum("nij,nj->ni", H, p.X[k]) - np.einsum("nij,nj->ni", JW, r)
            p.H[k] += H
            p.X[k] = np.linalg.solve(p.H[k], p.b[k][..., None])[..., 0]
            p.last_view[k] = view[j]
            p.seen[k] += 1

    def thin(self, i, moves, n):
        """Which sightings of the `n` points `i` go into an adjustment: all by pictures that move, and a few of each
        point's others, spread over them, so that the work does not grow with the film."""
        o = np.nonzero(~moves)[0]
        o = o[np.argsort(i[o], kind="stable")]
        have = np.bincount(i[o], minlength=n)
        nth, step = np.arange(len(o)) - np.r_[0, np.cumsum(have)[:-1]][i[o]], np.maximum(have[i[o]] / self.opt.sightings, 1.0)
        few = moves.copy()
        few[o[np.floor((nth + 1) / step) > np.floor(nth / step)]] = True
        return few

    def tie(self, dt):
        """How well the gyroscope knows the turn over `dt` s, 1/rad2: it drifts."""
        return 1 / np.radians(0.04 + 0.04 * dt) ** 2

    def known(self):
        """A point on an edge is well known across it, and serves by that."""
        w = np.linalg.eigvalsh(self.p.H)
        return (self.p.views() >= 5) & (w[:, 1] > 1 / self.opt.known_mm**2) & (w[:, 0] > 1 / self.opt.along_mm**2)

    def adjust(self):
        """The last kept pictures and the points they saw, found again from all the sightings these points have.
        The board's pictures stay: they hold the map's place and size. The last picture's pose is given back."""
        p, pics = self.p, self.keyframes
        free = np.array([k for k in range(len(pics)) if not pics[k]["board"]][-self.opt.window :], int)
        ids = np.unique(np.concatenate([pics[k]["id"] for k in (free if len(free) else [len(pics) - 1])]))
        k = np.concatenate([np.full(len(q["id"]), i) for i, q in enumerate(pics)])
        i, z, W = (np.concatenate([q[f] for q in pics]) for f in ("id", "ray", "W"))
        # only the points still in the map
        at = np.nonzero(np.isin(p.id, ids))[0]
        if not len(at):
            return pics[-1]["pose"]
        mine = np.isin(i, p.id[at])
        k, i, z, W = k[mine], np.searchsorted(p.id[at], i[mine]), z[mine], W[mine]
        few = self.thin(i, np.isin(k, free), len(at))
        k, i, z, W = k[few], i[few], z[few], W[few]
        R, T = np.array([q["pose"][0] for q in pics]), np.array([q["pose"][1] for q in pics])
        rough = p.rough[at]
        times = [q["t"] for q in pics]
        turns = [(a - 1, a, self.gyro.turn(times[a - 1], times[a]), self.tie(times[a] - times[a - 1])) for a in free if a and self.turning(times[a - 1], times[a])]
        # hardly held where they are: a point seen from one side only has no depth of its own
        hold = np.repeat(np.eye(3)[None] / 120.0**2, len(at), 0)
        R, T, X, H, e = adjust(self.cam.f, R, T, free, p.X[at], hold, z, W / rough[i][:, None, None], k, i, turns, iters=3)
        for a in free:
            pics[a]["pose"] = R[a], T[a]
        n = np.bincount(i, minlength=len(at))
        p.X[at], p.H[at], p.b[at], p.pics[at] = X, H, np.einsum("nij,nj->ni", H, X), n
        # how well each point is found, from the middle one of its errors; the first few say little. Squared once more:
        # a rough point's errors are alike from picture to picture, so many of them do not make up for it
        o, first = np.lexsort((e, i)), np.r_[0, np.cumsum(n)[:-1]]
        mid = (e[o][first + (n - 1) // 2] / 1.18) ** 2 * rough
        p.rough[at] = np.maximum(1.0, (n * mid + 4 * 2.0) / (n + 4)) ** 2
        return pics[-1]["pose"]

    def keyframe(self, frame, pyr, pose, motion, idx, px, W, board):
        """Keeps this picture when the camera has moved on: what it saw goes into the map's adjustment, new points
        are taken in its bare places, and a new look of the known ones. The pose, adjusted."""
        c = centre(pose)
        if self.keyframes:
            last = self.keyframes[-1]["pose"]
            if np.degrees(np.linalg.norm(log(pose[0] @ last[0].T))) < self.opt.keep_deg and np.linalg.norm(c - centre(last)) < self.opt.keep_mm:
                return pose
        p, k = self.p, len(self.keyframes)
        # a picture no point is looked for by any more need not be kept whole
        for q in set(range(k)) - set(p.kf.ravel()):
            self.keyframes[q]["pyr"] = None
        self.keyframes.append({"pyr": pyr, "pose": pose, "i": frame.i, "t": frame.t, "board": board, "id": p.id[idx], "ray": self.rays(pose, motion, idx, px), "W": W})
        sure = idx[self.known()[idx]]
        self.keyframes[k]["middle"] = p.X[sure].mean(0) if len(sure) >= self.opt.min_points else None
        pose = self.adjust()
        c = centre(pose)
        if len(idx):
            view = p.X[idx] - c
            far = np.linalg.norm(view, axis=1)
            view /= far[:, None]
            # 9 degrees aside, or a sixth nearer or farther, than any look it has
            fresh = (p.unlike(idx, c)[0].min(1) > 0.105) & (p.views()[idx] >= 5)
            for j in np.nonzero(fresh)[0]:
                a = idx[j]
                s = np.nonzero(p.kf[a] < 0)[0]
                if len(s):
                    p.kf[a, s[0]], p.uv[a, s[0]], p.dir[a, s[0]], p.far[a, s[0]] = k, px[j], view[j], far[j]
        mask = self.clear.copy()
        for u, v in np.round(px).astype(int):
            cv2.circle(mask, (int(u), int(v)), 14, 0, -1)
        want = self.opt.points - len(idx)
        if want < 20:
            return pose
        # spread over the picture: the best few of each of 8 x 6 tiles
        found = []
        th, tw = self.cam.h // 6, self.cam.w // 8
        for y in range(6):
            for x in range(8):
                s = np.s_[y * th : (y + 1) * th, x * tw : (x + 1) * tw]
                if mask[s].any():
                    q = cv2.goodFeaturesToTrack(frame.grey[s], max(2, want // 40), 0.02, 12, mask=mask[s], blockSize=5)
                    if q is not None:
                        found.append(q.reshape(-1, 2) + [x * tw, y * th])
        if not found:
            return pose
        uv = np.concatenate(found).astype(float)
        if len(uv) > want:
            uv = uv[np.random.default_rng(k).permutation(len(uv))[:want]]
        # nothing is known of the depth but that the scene is about the board's face and what stands on it
        ray = np.c_[self.cam.rays(uv), np.ones(len(uv))] @ pose[0]
        down = np.where(ray[:, 2] > 0.15, (-25 - c[2]) / np.maximum(ray[:, 2], 0.15), 450.0)
        depth = np.clip(down, 120, 1200)
        X = c + ray * depth[:, None]
        d = ray / np.linalg.norm(ray, axis=1, keepdims=True)
        w = (self.cam.f / (0.25 * depth)) ** 2
        H = w[:, None, None] * (np.eye(3) - d[:, :, None] * d[:, None, :]) + (1 / 120.0**2) * d[:, :, None] * d[:, None, :]
        p.add(X, H, k, uv, d, np.linalg.norm(X - c, axis=1))
        # the picture a piece is taken from has it at its place, as well as a corner is found
        key, at = self.keyframes[k], np.arange(len(p) - len(uv), len(p))
        key["id"], key["ray"] = np.concatenate([key["id"], p.id[at]]), np.concatenate([key["ray"], self.rays(pose, motion, at, uv)])
        key["W"] = np.concatenate([key["W"], np.repeat(np.eye(2)[None] / 0.25**2, len(uv), 0)])
        return pose

    def tidy(self):
        p = self.p
        bad = ((p.rough > 25.0**2) & (p.pics > 5)) | ((p.missed > 25) & ~self.known()) | (p.X[:, 2] > 400)
        if bad.any():
            p.keep(~bad)

    # ── a frame ──

    def step(self, frame, board=None, blocked=None):
        """`board`: (pose, motion) where the board's pose is given to it; `blocked`: a mask of what it must not see."""
        t0 = time.perf_counter()
        # where pieces of the picture may be taken and looked for
        self.clear = self.valid
        for mask, rim in ((blocked, RIM), (frame.stripe, STRIPE_RIM)):
            if mask is not None and mask.any():
                self.clear = cv2.bitwise_and(self.clear, cv2.bitwise_not(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * rim + 1,) * 2))))
        pyr = pyramid(frame.grey)
        out = Out(frame.i, frame.t, None, LOST)
        if board is not None:
            pose, motion = board
            if self.pose is None:
                self.pose, self.t = pose, frame.t
            else:
                self.expect(frame.t)
            self.moved(pose, frame.t, BOARD_DOUBT)
            idx, px, _, W, ok = self.find(pyr, pose, motion, np.arange(len(self.p)), doubt(0.25, 6.0))
            out.pose, out.how, out.points = pose, BOARD, int(ok.sum())
        elif self.pose is not None:
            known = self.known()
            got = self.track(frame, pyr, np.nonzero(known)[0], out)
            if got is None:
                # the sensors carry it on, or the hand slows down
                self.speed = self.speed * 0.8
                self.lost += 1
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
            pose, motion, cov, found = got
            self.moved(pose, frame.t, cov)
            if out.sure_mm > self.opt.lost_mm or out.points < min(self.opt.tell, self.opt.tell_seen * out.looked):
                # not a pose to give or to map from, but a better guess of where to look next than none
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
            out.pose, out.how = pose, MAP
            if out.points < self.opt.learn * out.found:
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
            # the points not known yet, from the pose found
            more = self.find(pyr, pose, motion, np.nonzero(~known)[0], cov)
            idx, px, _, W, ok = (np.concatenate(a) for a in zip(found, more))
        else:
            return out
        self.p.missed[idx[~ok]] += 1
        self.p.missed[idx[ok]] = 0
        idx, px, W = idx[ok], px[ok], W[ok]
        # between two adjustments only the points still little seen are placed by the poses found
        new = self.p.pics[idx] < 6
        self.sight(pose, motion, idx[new], px[new], W[new])
        out.pose = self.pose = self.keyframe(frame, pyr, pose, motion, idx, px, W, board is not None)
        if self.inertia and self.inertia.t == frame.t:
            self.inertia.put(self.pose)
        self.tidy()
        out.ms = 1000 * (time.perf_counter() - t0)
        return out

    def track(self, frame, pyr, known, out):
        """The pose by the map: from where it is expected; if nothing sound is there, from where a coarse search puts it."""
        o = self.opt
        start, cov = expected = self.expect(frame.t)
        motion = self.motion(start, frame)
        # the sensors know for a while where it is; the last speed does not
        adrift = self.lost > (o.adrift if self.carried else 0)
        got = None if adrift else self.settle(frame, pyr, known, start, cov, out)
        rough = cov.copy()
        rough[3:, :3] = rough[:3, 3:] = 0
        rough[3:, 3:] = COARSE_MM**2 * np.eye(3)
        if self.lost > 6:
            # what led it astray may have turned it too
            rough[:3, :3] += np.radians(o.back_deg) ** 2 * np.eye(3)
        # near first: the farther a search goes, the more places look like the right one
        for reach in (o.reach, min(o.reach * (1 + self.lost), o.reach_most)):
            if got is None and out.wide < reach:
                out.wide = reach
                far = reach > o.reach
                if far and self.lost > 6 and self.lost % 4:
                    start = self.elsewhere(start)
                anywhere = far or adrift or self.lost > 3
                peaks = self.shifts(pyr, start, motion, reach, known, 3 if far else 1)
                if far:
                    # each again from close by: the pieces are then warped as they are seen, and no place counts for its neighbours
                    peaks = [q for p in peaks for q in self.shifts(pyr, p, motion, o.reach, known)]
                for near in peaks:
                    got = self.settle(frame, pyr, known, near, rough, out, anywhere)
                    if got and anywhere:
                        got = self.alone(frame, pyr, known, got, rough, out)
                    if got:
                        break
        if got and self.carried and not adrift and self.inertia.surprise(got[0], got[2]) > ASTRAY:
            got = None
        if got is None:
            self.pose, self.t = expected[0], frame.t
        else:
            self.asked = 0
        return got

    def alone(self, frame, pyr, known, got, rough, out):
        """The best of the places about the one found (`got`, `out`), or None where two are about as good: a print looks nearly
        the same a square or two aside."""
        pose, motion = got[0], got[1]
        best, second, deep = out.points / out.looked, 0.0, np.median((self.p.X[got[3][0]] @ pose[0].T + pose[1])[:, 2])
        # a search reaches so far, mm; three by three of them, side by side
        side = 2 * self.opt.reach_most * 2**self.opt.level * deep / self.cam.f
        for x, y in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            at = pose[0], pose[1] + side * np.array([x, y, 0.0])
            for far in self.shifts(pyr, at, motion, self.opt.reach_most, known, 2):
                for near in self.shifts(pyr, far, motion, self.opt.reach, known):
                    if np.linalg.norm(near[1] - got[0][1]) < 15:
                        continue
                    o = Out(out.i, out.t, None, LOST)
                    other = self.settle(frame, pyr, known, near, rough, o, True)
                    if not other or np.linalg.norm(other[0][1] - got[0][1]) < 15:
                        continue
                    share = o.points / o.looked
                    if share > best:
                        got, best, second = other, share, best
                        out.looked, out.found, out.points, out.rms, out.sure_mm, out.expected_px = o.looked, o.found, o.points, o.rms, o.sure_mm, o.expected_px
                    else:
                        second = max(second, share)
        return got if second < self.opt.rival * best else None

    def elsewhere(self, start):
        """Long lost: another place to search about at each call, with the gyroscope's turn."""
        places = self.places(start[0])
        self.asked += 1
        return (start[0], places[(self.asked - 1) % len(places)]) if places else start

    def places(self, R):
        """Shifts for a camera turned by R, each putting what a kept picture showed in the same spot of the picture again,
        as far away as it was, or a third farther or nearer; first those of the pictures taken the most as it looks now."""
        kept = [k for k in self.keyframes if k["middle"] is not None]
        kept.sort(key=lambda k: -np.trace(R @ k["pose"][0].T))
        places = []
        for far in (1, 1.35, 0.74):
            for k in kept:
                t = far * (k["pose"][0] @ k["middle"] + k["pose"][1]) - R @ k["middle"]
                if all(np.linalg.norm(t - q) > 40 for q in places):
                    places.append(t)
        return places

    def settle(self, frame, pyr, known, start, cov, out, anywhere=False):
        """The pose found from `start`, known to `cov`, on: (pose, motion, its covariance by the picture, what `find`
        found), or None where too little agrees with it. `out.sure_mm` says how far off it may be."""
        o, motion = self.opt, self.motion(start, frame)
        found = self.find(pyr, start, motion, known, cov)
        idx, px, at, W, ok = found
        out.looked, out.found = len(idx), int(ok.sum())
        pose, good, out.sure_mm, by_picture = self.fit(start, cov, motion, idx[ok], px[ok], W[ok])
        agree, seen = (o.back_agree, o.back_seen) if anywhere else (o.agree, o.seen)
        out.points = 0 if pose is None else int(good.sum())
        if out.points < max(o.least, agree * out.found, seen * out.looked) or anywhere and out.sure_mm > o.back_mm:
            return None
        motion = self.motion(pose, frame)
        out.expected_px = float(np.median(np.linalg.norm(px[ok] - at[ok], axis=1)))
        e = np.linalg.norm(project(self.cam, pose, self.p.X[idx[ok]], motion) - px[ok], axis=1)
        out.rms = float(np.sqrt(np.mean(e[good] ** 2)))
        return pose, motion, by_picture, found

    def fit(self, start, cov, motion, idx, px, W):
        """The pose that sees the points `idx` at `px`, expected at `start` to `cov`; which of them agree; how far off it
        may be, mm; its covariance by the picture alone. None: lost."""
        if len(idx) < self.opt.min_points:
            return None, None, float("nan"), None
        p = self.p
        X = p.X[idx]
        # a sighting's error: of its piece, as often worse as the point has proved, and of the point's place as seen from here
        S = np.linalg.inv(W) * p.rough[idx][:, None, None] + self.unsure(start, np.zeros((6, 6)), idx)
        W = np.linalg.inv(S)
        P = np.linalg.inv(cov)
        pose, e, _ = solve_pose(self.cam, X, px, start, motion, W, (start, P), robust_px=2.0)
        good = e < np.maximum(1.2, 3 * np.sqrt(np.linalg.eigvalsh(S)[:, 1]))
        if good.sum() < self.opt.min_points:
            return None, None, float("nan"), None
        pose, e, H = solve_pose(self.cam, X[good], px[good], pose, motion, W[good], (start, P), robust_px=2.5)
        sure, by_picture = self.sure(pose, H - P, cov, X, self.rays(pose, motion, idx, px), W, good)
        return pose, good, sure, by_picture

    def sure(self, pose, H, cov, X, z, W, good):
        """How far off the pose puts what it was fitted to, mm, and its covariance by the picture alone: from the fit's
        information `H`, made honest by how well the points agree, and for the first what was expected with it. Three times
        what that gives: the errors of near points and of near frames are alike, and against the board's poses the error
        is three times as large at the median."""
        zero = np.zeros(len(X), int)
        r, Y = look(self.cam.f, pose[0][None], pose[1][None], X, z, zero, np.arange(len(X)))
        worse = max(1.0, np.median(np.einsum("ni,nij,nj->n", r, W, r)) / 1.386)
        J = np.concatenate([-skew(Y[good]), np.repeat(np.eye(3)[None], int(good.sum()), 0)], 2)
        by_picture = np.linalg.inv(H + 1e-6 * np.eye(6)) * worse
        C = J @ fused(cov, by_picture) @ J.transpose(0, 2, 1)
        return 3 * float(np.percentile(np.sqrt(np.maximum(np.linalg.eigvalsh(C)[:, 2], 0)), 90)), by_picture + LEAST_DOUBT
