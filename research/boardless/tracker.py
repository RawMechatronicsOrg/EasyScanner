"""The base tracker: the camera's pose from the scene's own texture, in the board's millimetres.

While the board gives poses, pieces of the picture outside it are followed and their places in space
found: a map in the board's frame, so its scale is the board's. Without the board the next pose is
expected from the gyroscope (the turn) and the last velocity (the shift), each mapped point is looked
for only where that puts it, and the pose is fitted to where they are found, each through the row it
was seen by. Whenever the camera has moved on a little the picture is kept, and the last kept pictures
and the points they saw are adjusted together (adjust.py). The pictures the board gave the pose of do
not move: they hold the map's place and size, and coming back to what they saw takes off the drift.
"""

import time
from dataclasses import dataclass

import cv2
import numpy as np

from adjust import adjust, look, slopes
from geom import STILL, Motion, centre, exp, log, ortho, project, skew, solve_pose
from patches import align, information, pyramid

BOARD, MAP, LOST = "board", "map", "lost"
# px about what must not be seen where no piece of picture is taken: a piece at the coarsest level reaches so far
RIM = 26
# and about the laser's stripe, which is thin: at the finest level
STRIPE_RIM = 7


@dataclass
class Options:
    points: int = 350
    # pieces less alike than this are not the point (occluded, blurred, glare)
    alike: float = 0.75
    # how far from the expected place a point may be found, px
    search_px: float = 14.0
    # a point is used for poses once its place is known this well, mm
    known_mm: float = 3.0
    min_points: int = 12
    # so many of the last kept pictures move when the map is adjusted; those before them stay
    window: int = 12
    # and so many sightings a point keeps from those that stay
    sightings: int = 16
    # a pose that may be further off than this is no pose
    lost_mm: float = 2.0
    # the gyroscope's error over a frame
    turn_deg: float = 0.05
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

    def sigma(self):
        return np.sqrt(1 / np.maximum(np.linalg.eigvalsh(self.H)[:, 0], 1e-12))


class Tracker:
    def __init__(self, cam, gyro, opt=None):
        self.cam, self.gyro, self.opt = cam, gyro, opt or Options()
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
        """Whether the gyroscope tells of all these times."""
        return bool(self.opt.use_gyro and self.gyro and all(self.gyro.covers(t) for t in times))

    def rate(self, t):
        return self.gyro.rate(t) if self.turning(t) else np.zeros(3)

    def motion(self, pose, frame):
        if not self.opt.use_shutter or not frame.readout:
            return STILL
        return Motion(self.rate(frame.t), pose[0] @ self.speed, frame.readout)

    def expect(self, t):
        R, _ = self.pose
        if self.turning(self.t, t):
            R = ortho(self.gyro.turn(self.t, t) @ R)
        elif self.last_turn is not None:
            R = ortho(exp(self.last_turn * (t - self.t)) @ R)
        c = centre(self.pose) + self.speed * (t - self.t)
        return R, -R @ c

    def moved(self, pose, t):
        if self.pose is not None and t > self.t:
            dt = t - self.t
            v = (centre(pose) - centre(self.pose)) / dt
            # a hand's speed changes little in a frame; the pose's own noise over one frame is as large
            self.speed = 0.5 * self.speed + 0.5 * v
            self.last_turn = log(pose[0] @ self.pose[0].T) / dt
        self.pose, self.t = pose, t

    last_turn = None

    # ── finding the map's points in a picture ──

    def find(self, pyr, pose, motion, idx):
        """Where the points `idx` are found, near where `pose` puts them: (indices, px, expected px, information)."""
        p = self.p
        R, t = pose
        xc = p.X[idx] @ R.T + t
        px = project(self.cam, pose, p.X[idx], motion)
        inside = (xc[:, 2] > 30) & (px[:, 0] > 8) & (px[:, 1] > 8) & (px[:, 0] < self.cam.w - 9) & (px[:, 1] < self.cam.h - 9)
        inside[inside] = self.clear[np.round(px[inside, 1]).astype(int), np.round(px[inside, 0]).astype(int)] > 0
        idx, px = idx[inside], px[inside]
        if not len(idx):
            return idx, px, px, np.zeros((0, 2, 2))
        # the kept picture seen from nearest to this side
        unlike, cos = p.unlike(idx, centre(pose))
        r = unlike.argmin(1)
        near = cos[np.arange(len(idx)), r] > np.cos(np.radians(28))
        idx, px, r = idx[near], px[near], r[near]
        if not len(idx):
            return idx, px, px, np.zeros((0, 2, 2))
        kf, ruv = p.kf[idx, r], p.uv[idx, r]
        refs = []
        for k in np.unique(kf):
            j = np.nonzero(kf == k)[0]
            key = self.keyframes[k]
            refs.append((j, key["pyr"], ruv[j], self.warp(key["pose"], pose, p.X[idx[j]], ruv[j])))
        got, alike, steep = align(refs, pyr, px)
        ok = (alike > self.opt.alike) & (np.linalg.norm(got - px, axis=1) < self.opt.search_px)
        at = np.clip(np.round(got), 0, [self.cam.w - 1, self.cam.h - 1]).astype(int)
        hidden = self.clear[at[:, 1], at[:, 0]] == 0
        ok &= ~hidden
        self.p.missed[idx[~ok & ~hidden]] += 1
        self.p.missed[idx[ok]] = 0
        return idx[ok], got[ok], px[ok], information(steep[ok])

    def warp(self, kpose, pose, X, uv):
        """How the surface about X, taken to face the kept picture's camera, moves a pixel of it: (n, 2, 2)."""
        R = pose[0] @ kpose[0].T
        t = pose[1] - R @ kpose[1]
        z = (X @ kpose[0].T + kpose[1])[:, 2]
        out = np.zeros((len(X), 2, 2))
        at = []
        for d in ((0, 0), (4, 0), (0, 4)):
            q = np.c_[self.cam.rays(uv + np.array(d, float)), np.ones(len(X))] * z[:, None]
            at.append(self.cam.pixels(q @ R.T + t))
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
        return (self.p.seen >= 5) & (self.p.sigma() < self.opt.known_mm)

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
        self.keyframes.append({"pyr": pyr, "pose": pose, "i": frame.i, "t": frame.t, "board": board, "id": p.id[idx], "ray": self.rays(pose, motion, idx, px), "W": W})
        pose = self.adjust()
        c = centre(pose)
        if len(idx):
            view = p.X[idx] - c
            far = np.linalg.norm(view, axis=1)
            view /= far[:, None]
            # 9 degrees aside, or a sixth nearer or farther, than any look it has
            fresh = (p.unlike(idx, c)[0].min(1) > 0.105) & (p.seen[idx] >= 5)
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
            self.moved(pose, frame.t)
            idx, px, _, W = self.find(pyr, pose, motion, np.arange(len(self.p)))
            out.pose, out.how, out.points = pose, BOARD, len(idx)
        elif self.pose is not None:
            start = self.expect(frame.t)
            motion = self.motion(start, frame)
            idx, px, at, W = self.find(pyr, start, motion, np.arange(len(self.p)))
            use = self.known()[idx]
            pose, good, out.sure_mm = self.fit(start, frame.t, motion, idx[use], px[use], W[use])
            if pose is None:
                # a frame without a pose: the hand goes on as it went
                self.pose, self.t = start, frame.t
                self.speed *= 0.8
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
            if out.sure_mm > self.opt.lost_mm:
                # not a pose to give or to map from, but a better guess of where to look next than none
                self.moved(pose, frame.t)
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
            out.expected_px = float(np.median(np.linalg.norm(px[use] - at[use], axis=1)))
            motion = self.motion(pose, frame)
            e = np.linalg.norm(project(self.cam, pose, self.p.X[idx], motion) - px, axis=1)
            out.pose, out.how, out.points, out.rms = pose, MAP, int(good.sum()), float(np.sqrt(np.mean(e[use][good] ** 2)))
            self.moved(pose, frame.t)
        else:
            return out
        # between two adjustments only the points still little seen are placed by the poses found
        new = self.p.pics[idx] < 6
        self.sight(pose, motion, idx[new], px[new], W[new])
        out.pose = self.pose = self.keyframe(frame, pyr, pose, motion, idx, px, W, board is not None)
        self.tidy()
        out.ms = 1000 * (time.perf_counter() - t0)
        return out

    def fit(self, start, t, motion, idx, px, W):
        """The pose at `t` that sees the points `idx` at `px`, which of them agree, and how far off it may be, mm; None: lost."""
        if len(idx) < self.opt.min_points:
            return None, None, float("nan")
        p = self.p
        X = p.X[idx]
        # a sighting's error: of its piece, as often worse as the point has proved, and of the point's place as seen from here
        Y = motion.at_rows(X @ start[0].T + start[1], px[:, 1], self.cam.h) if motion.readout else X @ start[0].T + start[1]
        J = slopes(self.cam.f, start[0][None], Y, np.zeros(len(X), int))[1]
        S = np.linalg.inv(W) * p.rough[idx][:, None, None] + J @ np.linalg.inv(p.H[idx]) @ J.transpose(0, 2, 1)
        W = np.linalg.inv(S)
        # the gyroscope's turn over a frame is better than a fit; the shift is only a guess
        P = np.diag([1 / np.radians(self.opt.turn_deg if self.turning(self.t, t) else 0.5) ** 2] * 3 + [1 / 6.0**2] * 3)
        pose, e, _ = solve_pose(self.cam, X, px, start, motion, W, (start, P), robust_px=2.0)
        good = e < np.maximum(1.2, 3 * np.sqrt(np.linalg.eigvalsh(S)[:, 1]))
        if good.sum() < self.opt.min_points or good.mean() < 0.3:
            return None, None, float("nan")
        pose, e, H = solve_pose(self.cam, X[good], px[good], pose, motion, W[good], (start, P), robust_px=2.5)
        sure = self.sure(pose, H - P, X, self.rays(pose, motion, idx, px), W, good)
        return pose, good, sure

    def sure(self, pose, H, X, z, W, good):
        """How far off the pose puts what it was fitted to, mm: from the fit's information `H`, made honest by how
        well the points agree. Three times what that gives: the errors of near points and of near frames are alike,
        and against the board's poses the error is three times as large at the median."""
        zero = np.zeros(len(X), int)
        r, Y = look(self.cam.f, pose[0][None], pose[1][None], X, z, zero, np.arange(len(X)))
        worse = max(1.0, np.median(np.einsum("ni,nij,nj->n", r, W, r)) / 1.386)
        J = np.concatenate([-skew(Y[good]), np.repeat(np.eye(3)[None], int(good.sum()), 0)], 2)
        C = J @ np.linalg.inv(H + 1e-6 * np.eye(6)) @ J.transpose(0, 2, 1) * worse
        return 3 * float(np.percentile(np.sqrt(np.linalg.eigvalsh(C)[:, 2]), 90))
