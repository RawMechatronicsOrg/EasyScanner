"""The base tracker: the camera's pose from the scene's own texture, in the board's millimetres.

While the board gives poses, pieces of the picture outside it are followed and their places in space
found: a map in the board's frame, so its scale is the board's. Without the board the next pose is
expected from the gyroscope (the turn) and the last velocity (the shift), each mapped point is looked
for only where that puts it, and the pose is fitted to where they are found, each through the row it
was seen by. New points go on being mapped from the poses found; the points the board mapped stay as
they are, so coming back to them takes off the drift.
"""

import time
from dataclasses import dataclass

import cv2
import numpy as np

from geom import STILL, Motion, centre, exp, log, ortho, project, skew, slopes, solve_pose
from patches import align, pyramid, slide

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
    # one sighting's error, px
    noise_px: float = 0.5
    # how many times the picture's own noise a piece slides along its weak direction
    slide: float = 4.0
    # a point is used for poses once its place is known this well across its worst direction, mm
    known_mm: float = 1.0
    worst_mm: float = 10.0
    min_points: int = 12
    # what the gyroscope's turn is trusted to over a frame
    turn_deg: float = 0.03
    # a pose is given only when so many points and this share of the pieces found agree with it, and this share of all that
    # were looked for, and it is known so well, mm. Near where it is expected a wrong pose has not half of that
    least: int = 20
    agree: float = 0.25
    seen: float = 0.08
    sure_mm: float = 0.6
    # and where it may be anywhere: two squares along a chequered print a fifth of the pieces agree as well
    back_agree: float = 0.4
    back_seen: float = 0.3
    back_sure_mm: float = 0.4
    # the map learns only from a pose that this share of the pieces found agree with
    learn: float = 0.4
    # the coarse search: the pyramid's level, how many pieces, how far for a frame's surprise and at most, in that level's pixels
    level: int = 2
    votes: int = 80
    reach: int = 10
    reach_most: int = 48
    always: bool = False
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
    # how many known points were looked for and found alike; how well the pose is known by them, mm
    looked: int = 0
    found: int = 0
    sure_mm: float = float("nan")
    wide: int = 0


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

    def sigma(self, worst=0):
        """How well each place is known, mm: in its worst direction (0), its second (1)."""
        return np.sqrt(1 / np.maximum(np.linalg.eigvalsh(self.H)[:, worst], 1e-12))


class Tracker:
    def __init__(self, cam, gyro, opt=None):
        self.cam, self.gyro, self.opt = cam, gyro, opt or Options()
        self.p = Points()
        self.keyframes = []
        self.pose = None
        self.t = None
        self.speed = np.zeros(3)
        self.anchoring = True
        # frames since the last sound pose
        self.lost = 0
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
        R, _ = self.pose
        if self.opt.use_gyro and self.gyro and self.gyro.covers(t) and self.gyro.covers(self.t):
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
        """The points `idx` that should be seen from `pose`, looked for near where it puts them:
        (indices, px, expected px, spread of px (n, 2, 2), whether found)."""
        idx, px, refs = self.pieces(pose, motion, idx)
        if not len(idx):
            return idx, px, px, np.zeros((0, 2, 2)), np.zeros(0, bool)
        got, alike, spread = align(refs, pyr, px)
        ok = (alike > self.opt.alike) & (np.linalg.norm(got - px, axis=1) < self.opt.search_px)
        at = np.clip(np.round(got), 0, [self.cam.w - 1, self.cam.h - 1]).astype(int)
        seen = self.clear[at[:, 1], at[:, 0]] > 0
        spread = self.opt.slide**2 * spread + self.opt.noise_px**2 * np.eye(2)
        return idx[seen], got[seen], px[seen], spread[seen], ok[seen]

    def pieces(self, pose, motion, idx, off_px=0):
        """Of the points `idx` those that should be seen from `pose`: (indices, px, their pieces as `align` takes them).
        With `off_px` the pose may be so far off: a point it puts outside, or where nothing may be seen, is as good as any."""
        p = self.p
        R, t = pose
        xc = p.X[idx] @ R.T + t
        px = project(self.cam, pose, p.X[idx], motion)
        rim = 8 - off_px
        inside = (xc[:, 2] > 30) & (px > rim).all(1) & (px[:, 0] < self.cam.w - 1 - rim) & (px[:, 1] < self.cam.h - 1 - rim)
        if not off_px:
            inside[inside] = self.clear[np.round(px[inside, 1]).astype(int), np.round(px[inside, 0]).astype(int)] > 0
        idx, px = idx[inside], px[inside]
        if not len(idx):
            return idx, px, []
        # the kept picture seen from nearest to this side
        view = p.X[idx] - centre(pose)
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        cos = np.einsum("nki,ni->nk", p.dir[idx], view)
        cos[p.kf[idx] < 0] = -2
        r = cos.argmax(1)
        near = cos[np.arange(len(idx)), r] > np.cos(np.radians(28))
        idx, px, r = idx[near], px[near], r[near]
        kf, ruv = p.kf[idx, r], p.uv[idx, r]
        refs = []
        for k in np.unique(kf):
            j = np.nonzero(kf == k)[0]
            key = self.keyframes[k]
            refs.append((j, key["pyr"], ruv[j], self.warp(key["pose"], pose, p.X[idx[j]], ruv[j])))
        return idx, px, refs

    def shifts(self, pyr, start, motion, reach, best=1):
        """The poses about `start` that the most pieces agree on, coarsely: the turn is the gyroscope's, which is good to a
        fraction of a degree, so only the camera's shift is asked for. Each piece says how alike it is at every place within
        `reach`; a shift of the camera picks one place of each piece, and the sum decides. An edge that looks the same
        all along it, or a zip's teeth, are no trouble: they agree with many shifts, and all together with one."""
        o = self.opt
        idx = np.nonzero(self.known())[0]
        idx, px, refs = self.pieces(start, motion, idx, (reach - 1) * 2**o.level)
        if len(idx) < o.min_points:
            return []
        if len(idx) > o.votes:
            pick = np.linspace(0, len(idx) - 1, o.votes).astype(int)
            new = np.full(len(idx), -1)
            new[pick] = np.arange(o.votes)
            refs = [(new[j[new[j] >= 0]], k, uv[new[j] >= 0], A[new[j] >= 0]) for j, k, uv, A in refs]
            idx, px = idx[pick], px[pick]
        maps, off = slide([r for r in refs if len(r[0])], pyr, px, o.level, reach, self.clear)
        maps = np.maximum(maps - 0.5, 0)
        xc = self.p.X[idx] @ start[0].T + start[1]
        J = slopes(self.cam, xc) / 2**o.level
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

    def sight(self, pose, motion, idx, px, spread):
        """The points `idx` seen at `px` from `pose`: their places are the better known."""
        p = self.p
        c = centre(pose)
        view = p.X[idx] - c
        dist = np.linalg.norm(view, axis=1)
        view /= dist[:, None]
        r = project(self.cam, pose, p.X[idx], motion) - px
        e2 = np.einsum("na,nab,nb->n", r, np.linalg.inv(spread + self.place_px(pose, idx)), r)
        # the same view again tells nothing new: its error is the pose's, and that is the same too
        new = np.einsum("ni,ni->n", p.last_view[idx], view) < np.cos(np.radians(0.6))
        # a sighting far from a known place is not of it
        j = np.nonzero(new & (e2 < 5.0**2))[0]
        if len(j):
            k = idx[j]
            # the ray of the row it was seen by, taken back to the frame's moment
            ray = np.c_[self.cam.rays(px[j]), np.ones(len(j))] * (p.X[k] @ pose[0].T + pose[1])[:, 2:]
            if motion.readout:
                tau = motion.tau(px[j, 1], self.cam.h)[:, None]
                ray = np.einsum("nij,nj->ni", exp(motion.w * tau), ray + motion.v * tau)
            J = slopes(self.cam, ray) @ pose[0]
            H = J.transpose(0, 2, 1) @ np.linalg.inv(spread[j]) @ J
            p.H[k] += H
            p.b[k] += H @ c
            p.X[k] = np.linalg.solve(p.H[k], p.b[k][..., None])[..., 0]
            p.last_view[k] = view[j]
            n = np.minimum(p.seen[k], 12)
            p.err2[k] = (p.err2[k] * n + e2[j]) / (n + 1)
            p.seen[k] += 1

    def place_px(self, pose, idx):
        """What the points' own places leave open, as seen from `pose`: (n, 2, 2), px2."""
        J = slopes(self.cam, self.p.X[idx] @ pose[0].T + pose[1]) @ pose[0]
        return J @ np.linalg.inv(self.p.H[idx]) @ J.transpose(0, 2, 1)

    def known(self):
        """A point on an edge is well known across it, and serves by that."""
        p = self.p
        w = np.linalg.eigvalsh(p.H)
        return (p.seen >= 5) & (w[:, 1] > 1 / self.opt.known_mm**2) & (w[:, 0] > 1 / self.opt.worst_mm**2) & (p.err2 < 2.5**2)

    def keyframe(self, frame, pyr, pose, motion, idx, px):
        """Keeps this picture when the camera has moved on: new points in its bare places, and a new look of the known ones."""
        c = centre(pose)
        if self.keyframes:
            last = self.keyframes[-1]
            turned = np.degrees(np.linalg.norm(log(pose[0] @ last["pose"][0].T)))
            if turned < 7 and np.linalg.norm(c - centre(last["pose"])) < 35 and len(idx) > 0.5 * self.opt.points:
                return
        k = len(self.keyframes)
        p = self.p
        sure = idx[self.known()[idx]]
        self.keyframes.append({"pyr": pyr, "pose": pose, "i": frame.i, "middle": p.X[sure].mean(0) if len(sure) >= self.opt.min_points else None})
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
        bad = ((p.err2 > 3.5**2) & (p.seen > 6)) | ((p.missed > 25) & ~self.known()) | (p.X[:, 2] > 400)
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
            idx, px, _, spread, ok = self.find(pyr, pose, motion, np.arange(len(self.p)))
            out.pose, out.how, out.points = pose, BOARD, int(ok.sum())
        elif self.pose is not None:
            if self.anchoring:
                # the board is gone: what it mapped is the map's anchor
                self.anchoring = False
                self.p.anchored = self.known() & (self.p.sigma() < self.opt.known_mm)
            got = self.track(frame, pyr, out)
            if got is None:
                # a frame without a pose: the gyroscope goes on, the hand slows down
                self.pose, self.t = self.expect(frame.t), frame.t
                self.speed *= 0.8
                self.lost += 1
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
            pose, motion, found = got
            # the points not known yet, from the pose found
            more = self.find(pyr, pose, motion, np.nonzero(~self.known())[0])
            idx, px, _, spread, ok = (np.concatenate(a) for a in zip(found, more))
            if self.lost:
                # how it moved meanwhile is not known
                self.pose, self.t, self.speed = pose, frame.t, np.zeros(3)
            self.lost = 0
            out.pose, out.how = pose, MAP
            self.moved(pose, frame.t)
            if out.points < self.opt.learn * out.found:
                out.ms = 1000 * (time.perf_counter() - t0)
                return out
        else:
            return out
        self.p.missed[idx[~ok]] += 1
        self.p.missed[idx[ok]] = 0
        idx, px, spread = idx[ok], px[ok], spread[ok]
        # what the board mapped is not moved by poses found from it
        free = ~self.p.anchored[idx] if not self.anchoring else np.ones(len(idx), bool)
        self.sight(pose, motion, idx[free], px[free], spread[free])
        self.keyframe(frame, pyr, pose, motion, idx, px)
        self.tidy()
        out.ms = 1000 * (time.perf_counter() - t0)
        return out

    def track(self, frame, pyr, out):
        """The pose by the map: from where it is expected; if nothing sound is there, from where a coarse search puts it."""
        start = self.expect(frame.t)
        motion = self.motion(start, frame)
        got = None if self.opt.always or self.lost else self.settle(frame, pyr, start, out)
        # near first: the farther a search goes, the more places look like the right one
        far = min(self.opt.reach * (1 + self.lost), self.opt.reach_most)
        for reach in (self.opt.reach, far):
            if got is None and out.wide < reach:
                out.wide = reach
                if self.lost > 6 and self.lost % 4 and reach > self.opt.reach:
                    start = self.elsewhere(start)
                peaks = self.shifts(pyr, start, motion, reach, 1 if reach == self.opt.reach else 3)
                if reach > self.opt.reach:
                    # each again from close by: the pieces are then warped as they are seen, and no place counts for its neighbours
                    peaks = [q for p in peaks for q in self.shifts(pyr, p, motion, self.opt.reach)]
                anywhere = reach > self.opt.reach or self.lost > 3
                for near in peaks:
                    got = self.settle(frame, pyr, near, out, 30.0, anywhere)
                    if got:
                        break
        return got

    def elsewhere(self, start):
        """Long lost: another place to search about at each call, with the gyroscope's turn."""
        places = self.places(start[0])
        return (start[0], places[self.lost % len(places)]) if places else start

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

    def settle(self, frame, pyr, start, out, shift_mm=6.0, anywhere=False):
        """The pose found from `start` on, (pose, motion, what `find` found), or None where it is not sound."""
        motion = self.motion(start, frame)
        found = self.find(pyr, start, motion, np.nonzero(self.known())[0])
        idx, px, at, spread, ok = found
        out.looked, out.found = len(idx), int(ok.sum())
        pose, good, sure, rms = self.fit(start, motion, idx[ok], px[ok], spread[ok], shift_mm)
        out.points, out.rms, out.sure_mm = good, rms, sure
        o = self.opt
        agree, seen, most = (o.back_agree, o.back_seen, o.back_sure_mm) if anywhere else (o.agree, o.seen, o.sure_mm)
        if pose is None or good < max(o.least, agree * out.found, seen * out.looked) or sure > most:
            return None
        out.expected_px = float(np.median(np.linalg.norm(px[ok] - at[ok], axis=1)))
        return pose, self.motion(pose, frame), found

    def fit(self, start, motion, idx, px, spread, shift_mm):
        """(pose, how many agree with it, how well it is known in mm at the points seen, rms px across)."""
        if len(idx) < self.opt.min_points:
            return None, 0, float("nan"), float("nan")
        X = self.p.X[idx]
        info = np.linalg.inv(spread + self.place_px(start, idx))
        # the gyroscope's turn is better than most fits; the shift is only a guess
        P = np.diag([1 / (np.radians(self.opt.turn_deg) ** 2 * (1 + self.lost))] * 3 + [1 / shift_mm**2] * 3)
        pose, _, H = solve_pose(self.cam, X, px, start, motion, prior=(start, P), robust_px=2.0, info=info)
        r = project(self.cam, pose, X, motion) - px
        good = np.einsum("na,nab,nb->n", r, info, r) < 3.0**2
        if good.sum() >= self.opt.min_points:
            pose, _, H = solve_pose(self.cam, X[good], px[good], pose, motion, prior=(start, P), robust_px=2.5, info=info[good])
        J = np.concatenate([-skew(X @ pose[0].T + pose[1]), np.tile(np.eye(3), (len(X), 1, 1))], 2)
        sure = np.sqrt(np.einsum("nki,ij,nkj->n", J, np.linalg.inv(H), J).max())
        # across the edges, where a piece does not slide
        across = np.linalg.eigh(spread[good])[1][:, :, 0]
        return pose, int(good.sum()), float(sure), float(np.sqrt(np.mean(np.einsum("na,na->n", r[good], across) ** 2)))
