"""The base tracker: the camera's pose from the scene's own texture, in the board's millimetres.

While the board gives poses, pieces of the picture outside it are followed and their places in space
found: a map in the board's frame, so its scale is the board's. Without the board the next pose is
expected from the gyroscope (the turn) and the accelerometer (the shift, inertia.py), each mapped point is
looked for only where that puts it, and the pose is fitted to where they are found, each through the row it
was seen by. New points go on being mapped from the poses found; the points the board mapped stay as
they are, so coming back to them takes off the drift.
"""

import time
from dataclasses import dataclass

import cv2
import numpy as np

from geom import STILL, Motion, centre, exp, log, ortho, project, skew, solve_pose, spread
from inertia import Inertia, fused
from patches import align, pyramid

BOARD, MAP, LOST = "board", "map", "lost"
# px about what must not be seen where no piece of picture is taken: a piece at the coarsest level reaches so far
RIM = 26
# and about the laser's stripe, which is thin: at the finest level
STRIPE_RIM = 7


def doubt(turn_deg, shift_mm):
    """A pose's covariance, as `solve_pose` counts it."""
    return np.diag(np.repeat([np.radians(turn_deg), shift_mm], 3) ** 2)


# of the board's pose; of the pose the last speed and the gyroscope tell, without an accelerometer; and what no
# number of points takes off a picture's pose: their places share an error
BOARD_DOUBT, GUESS_DOUBT, LEAST_DOUBT = doubt(0.03, 0.15), doubt(0.25, 6.0), doubt(0.06, 0.3)


@dataclass
class Options:
    points: int = 350
    # pieces less alike than this are not the point (occluded, blurred, glare)
    alike: float = 0.75
    # how far from the expected place a point may be found, px: three sigma of the expectation's doubt, between these
    near_px: float = 3.0
    search_px: float = 14.0
    # a pose is given only while three sigma of its own doubt are within this, mm (the scan gate's limit);
    # without an accelerometer the doubt is a guess and has no say
    limit_mm: float = 1.2
    # one sighting's error, px
    noise_px: float = 0.35
    # a point is used for poses once its place is known this well, mm
    known_mm: float = 1.0
    min_points: int = 12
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
    # how far the expected pose put the points from where they were found, px (median)
    expected_px: float = float("nan")
    # how well the pose says it is known: one sigma of the middle of the points it was found by, the worst way, mm
    doubt_mm: float = float("nan")


class Points:
    """Points in the board's frame, each with the information its sightings gave (3x3, 1/mm2) and the pictures it is found by."""

    REFS = 6

    def __init__(self):
        self.X = np.zeros((0, 3))
        self.H = np.zeros((0, 3, 3))
        self.b = np.zeros((0, 3))
        self.seen = np.zeros(0, int)
        self.missed = np.zeros(0, int)
        self.err2 = np.zeros(0)
        self.anchored = np.zeros(0, bool)
        self.last_view = np.zeros((0, 3))
        self.kf = np.zeros((0, self.REFS), int)
        self.uv = np.zeros((0, self.REFS, 2))
        self.dir = np.zeros((0, self.REFS, 3))

    def __len__(self):
        return len(self.X)

    def add(self, X, H, kf, uv, view):
        n = len(X)
        cat = lambda a, v: np.concatenate([a, v])  # noqa: E731
        self.X, self.H = cat(self.X, X), cat(self.H, H)
        self.b = cat(self.b, np.einsum("nij,nj->ni", H, X))
        self.seen, self.missed = cat(self.seen, np.ones(n, int)), cat(self.missed, np.zeros(n, int))
        self.err2, self.anchored = cat(self.err2, np.zeros(n)), cat(self.anchored, np.zeros(n, bool))
        self.last_view = cat(self.last_view, view)
        k = np.full((n, self.REFS), -1)
        k[:, 0] = kf
        u, d = np.zeros((n, self.REFS, 2)), np.zeros((n, self.REFS, 3))
        u[:, 0], d[:, 0] = uv, view
        self.kf, self.uv, self.dir = cat(self.kf, k), cat(self.uv, u), cat(self.dir, d)

    def keep(self, m):
        for k, v in vars(self).items():
            setattr(self, k, v[m])

    def sigma(self):
        return np.sqrt(1 / np.maximum(np.linalg.eigvalsh(self.H)[:, 0], 1e-12))


class Tracker:
    def __init__(self, cam, gyro, opt=None, acc=None):
        """`acc`: an `inertia.Accelerometer` that knows its place in the phone, or None."""
        self.cam, self.gyro, self.opt = cam, gyro, opt or Options()
        self.inertia = Inertia(gyro, acc) if acc else None
        self.p = Points()
        self.keyframes = []
        self.pose = None
        self.t = None
        self.speed = np.zeros(3)
        self.anchoring = True
        # the lens's model may turn back before the corners, and a piece needs its margin
        v, u = np.mgrid[0 : cam.h, 0 : cam.w]
        z = cam.rays(np.stack([u.ravel(), v.ravel()], 1))
        ok = np.linalg.norm(cam.pixels(np.c_[z, np.ones(len(z))] * 300.0) - np.stack([u.ravel(), v.ravel()], 1), axis=1) < 0.05
        self.valid = cv2.erode(ok.reshape(cam.h, cam.w).astype(np.uint8) * 255, np.ones((21, 21), np.uint8), borderValue=0)

    # ── motion ──

    def rate(self, t):
        return self.gyro.rate(t) if self.opt.use_gyro and self.gyro and self.gyro.covers(t) else np.zeros(3)

    def motion(self, pose, frame):
        if not self.opt.use_shutter or not frame.readout:
            return STILL
        return Motion(self.rate(frame.t), pose[0] @ self.speed, frame.readout)

    def expect(self, t):
        """The pose at `t` before its picture is looked at, and its covariance."""
        if self.inertia:
            self.inertia.advance(t)
            return self.inertia.pose(), self.inertia.doubt()
        R, _ = self.pose
        if self.opt.use_gyro and self.gyro and self.gyro.covers(t) and self.gyro.covers(self.t):
            R = ortho(self.gyro.turn(self.t, t) @ R)
        elif self.last_turn is not None:
            R = ortho(exp(self.last_turn * (t - self.t)) @ R)
        c = centre(self.pose) + self.speed * (t - self.t)
        return (R, -R @ c), GUESS_DOUBT

    def moved(self, pose, t, cov):
        """The pose found at `t`, with its covariance."""
        if self.inertia:
            self.inertia.correct(pose, cov)
            self.speed = self.inertia.v
        elif self.pose is not None and t > self.t:
            dt = t - self.t
            v = (centre(pose) - centre(self.pose)) / dt
            # a hand's speed changes little in a frame; the pose's own noise over one frame is as large
            self.speed = 0.5 * self.speed + 0.5 * v
            self.last_turn = log(pose[0] @ self.pose[0].T) / dt
        self.pose, self.t = pose, t

    last_turn = None

    # ── finding the map's points in a picture ──

    def find(self, pyr, pose, motion, idx, cov):
        """Where the points `idx` are found, near where `pose`, known to `cov`, puts them. (indices, px, expected px)."""
        p = self.p
        R, t = pose
        xc = p.X[idx] @ R.T + t
        px = project(self.cam, pose, p.X[idx], motion)
        inside = (xc[:, 2] > 30) & (px[:, 0] > 8) & (px[:, 1] > 8) & (px[:, 0] < self.cam.w - 9) & (px[:, 1] < self.cam.h - 9)
        inside[inside] = self.clear[np.round(px[inside, 1]).astype(int), np.round(px[inside, 0]).astype(int)] > 0
        idx, px = idx[inside], px[inside]
        if not len(idx):
            return idx, px, px
        # the kept picture seen from nearest to this side
        view = p.X[idx] - centre(pose)
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        cos = np.einsum("nki,ni->nk", p.dir[idx], view)
        cos[p.kf[idx] < 0] = -2
        r = cos.argmax(1)
        near = cos[np.arange(len(idx)), r] > np.cos(np.radians(28))
        idx, px, r = idx[near], px[near], r[near]
        if not len(idx):
            return idx, px, px
        kf, ruv = p.kf[idx, r], p.uv[idx, r]
        refs = []
        for k in np.unique(kf):
            j = np.nonzero(kf == k)[0]
            key = self.keyframes[k]
            refs.append((j, key["pyr"], ruv[j], self.warp(key["pose"], pose, p.X[idx[j]], ruv[j])))
        got, alike = align(refs, pyr, px)
        reach = np.clip(3 * spread(self.cam, p.X[idx] @ R.T + t, cov), self.opt.near_px, self.opt.search_px)
        ok = (alike > self.opt.alike) & (np.linalg.norm(got - px, axis=1) < reach)
        at = np.clip(np.round(got), 0, [self.cam.w - 1, self.cam.h - 1]).astype(int)
        hidden = self.clear[at[:, 1], at[:, 0]] == 0
        ok &= ~hidden
        self.p.missed[idx[~ok & ~hidden]] += 1
        self.p.missed[idx[ok]] = 0
        return idx[ok], got[ok], px[ok]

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
        bad = ~(np.abs(np.linalg.det(out) - 1) < 0.7)
        out[bad] = np.eye(2)
        return out

    # ── mapping ──

    def sight(self, pose, motion, idx, px):
        """The points `idx` seen at `px` from `pose`: their places are the better known."""
        p = self.p
        c = centre(pose)
        view = p.X[idx] - c
        dist = np.linalg.norm(view, axis=1)
        view /= dist[:, None]
        e = np.linalg.norm(project(self.cam, pose, p.X[idx], motion) - px, axis=1)
        # the same view again tells nothing new: its error is the pose's, and that is the same too
        new = np.einsum("ni,ni->n", p.last_view[idx], view) < np.cos(np.radians(0.6))
        # a point's place moves with its first sightings; a sighting far from a known place is not of it
        sane = e < np.maximum(3.0, 3 * self.cam.f * p.sigma()[idx] / dist)
        j = np.nonzero(new & sane)[0]
        if len(j):
            k = idx[j]
            # the ray of the row it was seen by, taken back to the frame's moment
            ray = np.c_[self.cam.rays(px[j]), np.ones(len(j))] * (p.X[k] @ pose[0].T + pose[1])[:, 2:]
            if motion.readout:
                tau = motion.tau(px[j, 1], self.cam.h)[:, None]
                ray = np.einsum("nij,nj->ni", exp(motion.w * tau), ray + motion.v * tau)
            d = ray @ pose[0]
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            w = (self.cam.f / (self.opt.noise_px * dist[j])) ** 2
            H = w[:, None, None] * (np.eye(3) - d[:, :, None] * d[:, None, :])
            p.H[k] += H
            p.b[k] += H @ c
            p.X[k] = np.linalg.solve(p.H[k], p.b[k][..., None])[..., 0]
            p.last_view[k] = view[j]
            n = np.minimum(p.seen[k], 12)
            p.err2[k] = (p.err2[k] * n + e[j] ** 2) / (n + 1)
            p.seen[k] += 1

    def known(self):
        p = self.p
        return (p.seen >= 5) & (p.sigma() < self.opt.known_mm) & (p.err2 < 1.5**2)

    def keyframe(self, frame, pyr, pose, motion, idx, px):
        """Keeps this picture when the camera has moved on: new points in its bare places, and a new look of the known ones."""
        c = centre(pose)
        if self.keyframes:
            last = self.keyframes[-1]
            turned = np.degrees(np.linalg.norm(log(pose[0] @ last["pose"][0].T)))
            if turned < 7 and np.linalg.norm(c - centre(last["pose"])) < 35 and len(idx) > 0.5 * self.opt.points:
                return
        k = len(self.keyframes)
        self.keyframes.append({"pyr": pyr, "pose": pose, "i": frame.i})
        p = self.p
        if len(idx):
            view = p.X[idx] - c
            view /= np.linalg.norm(view, axis=1, keepdims=True)
            cos = np.einsum("nki,ni->nk", p.dir[idx], view)
            cos[p.kf[idx] < 0] = -2
            far = (cos.max(1) < np.cos(np.radians(9))) & (p.seen[idx] >= 5)
            for j in np.nonzero(far)[0]:
                a = idx[j]
                s = np.nonzero(p.kf[a] < 0)[0]
                if len(s):
                    p.kf[a, s[0]], p.uv[a, s[0]], p.dir[a, s[0]] = k, px[j], view[j]
        mask = self.clear.copy()
        for u, v in np.round(px).astype(int):
            cv2.circle(mask, (int(u), int(v)), 14, 0, -1)
        want = self.opt.points - len(idx)
        if want < 20:
            return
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
            return
        uv = np.concatenate(found).astype(float)
        if len(uv) > want:
            uv = uv[np.random.default_rng(k).permutation(len(uv))[:want]]
        # nothing is known of the depth but that the scene is about the board's face and what stands on it
        ray = np.c_[self.cam.rays(uv), np.ones(len(uv))] @ pose[0]
        down = np.where(ray[:, 2] > 0.15, (-25 - c[2]) / np.maximum(ray[:, 2], 0.15), 450.0)
        depth = np.clip(down, 120, 1200)
        X = c + ray * depth[:, None]
        d = ray / np.linalg.norm(ray, axis=1, keepdims=True)
        w = (self.cam.f / (self.opt.noise_px * depth)) ** 2
        H = w[:, None, None] * (np.eye(3) - d[:, :, None] * d[:, None, :]) + (1 / 120.0**2) * d[:, :, None] * d[:, None, :]
        p.add(X, H, k, uv, d)

    def tidy(self):
        p = self.p
        bad = ((p.err2 > 2.5**2) & (p.seen > 6)) | ((p.missed > 25) & ~self.known()) | (p.X[:, 2] > 400)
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
                if self.inertia:
                    self.inertia.start(pose, frame.t)
            self.moved(pose, frame.t, fused(self.expect(frame.t)[1], BOARD_DOUBT))
            idx, px, _ = self.find(pyr, pose, motion, np.arange(len(self.p)), GUESS_DOUBT)
            out.pose, out.how, out.points = pose, BOARD, len(idx)
        elif self.pose is not None:
            if self.anchoring:
                # the board is gone: what it mapped is the map's anchor
                self.anchoring = False
                self.p.anchored = self.known()
            start, cov = self.expect(frame.t)
            motion = self.motion(start, frame)
            idx, px, at = self.find(pyr, start, motion, np.arange(len(self.p)), cov)
            use = self.known()[idx]
            pose, good, cov = self.fit(start, cov, motion, idx[use], px[use])
            if pose is None:
                # a frame without a pose: the sensors carry it on, or the hand goes on as it went
                self.pose, self.t = start, frame.t
                self.speed *= 0.8
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
            out.expected_px = float(np.median(np.linalg.norm(px[use] - at[use], axis=1)))
            motion = self.motion(pose, frame)
            e = np.linalg.norm(project(self.cam, pose, self.p.X[idx], motion) - px, axis=1)
            out.pose, out.how, out.points, out.rms = pose, MAP, int(good.sum()), float(np.sqrt(np.mean(e[use][good] ** 2)))
            J = np.c_[-skew(pose[0] @ self.p.X[idx[use]].mean(0) + pose[1]), np.eye(3)]
            out.doubt_mm = float(np.sqrt(np.linalg.eigvalsh(J @ cov @ J.T)[-1]))
            self.moved(pose, frame.t, cov)
            if self.inertia and 3 * out.doubt_mm > self.opt.limit_mm:
                # followed on, for the map may take the doubt off again, but not to be measured by
                out.pose, out.how = None, LOST
        else:
            return out
        # what the board mapped is not moved by poses found from it
        free = ~self.p.anchored[idx] if not self.anchoring else np.ones(len(idx), bool)
        self.sight(pose, motion, idx[free], px[free])
        self.keyframe(frame, pyr, pose, motion, idx, px)
        self.tidy()
        out.ms = 1000 * (time.perf_counter() - t0)
        return out

    def fit(self, start, cov, motion, idx, px):
        """The pose that fits the points `idx` found at `px` and what was expected, the points that agree, its covariance."""
        if len(idx) < self.opt.min_points:
            return None, None, None
        X = self.p.X[idx]
        s = np.sqrt(self.opt.noise_px**2 + (self.cam.f * self.p.sigma()[idx] / 400) ** 2)
        P = np.linalg.inv(cov)
        pose, e, _ = solve_pose(self.cam, X, px, start, motion, s, (start, P), robust_px=2.0)
        good = e < np.maximum(1.2, 4 * s)
        if good.sum() < self.opt.min_points or good.mean() < 0.3:
            return None, None, None
        pose, e, H = solve_pose(self.cam, X[good], px[good], pose, motion, s[good], (start, P), robust_px=2.5)
        return pose, good, fused(cov, np.linalg.pinv(H - P, hermitian=True) + LEAST_DOUBT)
