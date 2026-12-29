"""Places known again and the room put together by them, on a walk made up here: python -m pytest scantool. Needs torch with CUDA."""

import queue
import sys
import tempfile
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from places import Places, beside  # noqa: E402
from settle import Frame, Mend, Past, Ruler, again, between  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs torch with CUDA")
W, H, F = 720, 540, 535.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])


def looking(at, to):
    """World to camera, z down, the camera level."""
    z = np.subtract(to, at) / np.linalg.norm(np.subtract(to, at))
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    P = np.eye(4)
    P[:3, :3] = np.stack([x, np.cross(z, x), z])
    P[:3, 3] = -P[:3, :3] @ at
    return P


def turned(deg, axis=(0, 0, 1.0), by=(0, 0, 0)):
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = cv2.Rodrigues(np.radians(deg) * np.array(axis, float))[0], by
    return P


class Box:
    """A room 3 x 3 x 2.4 m with a pattern on its walls."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.walls = [cv2.resize(cv2.GaussianBlur(rng.integers(0, 255, (480, 600, 3)).astype(np.uint8), (0, 0), 1.0), (1500, 1200), interpolation=cv2.INTER_CUBIC) for _ in range(6)]

    def seen(self, P, w=W, h=H, k=K):
        """(picture, depth) from the pose P."""
        v, u = np.mgrid[0:h, 0:w]
        d = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones((h, w))], -1) @ P[:3, :3]
        c = -P[:3, :3].T @ P[:3, 3]
        best, im = np.full((h, w), np.inf), np.zeros((h, w, 3), np.uint8)
        for i, (axis, side) in enumerate(((0, -1.5), (0, 1.5), (1, -1.5), (1, 1.5), (2, -1.2), (2, 1.2))):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (side - c[axis]) / d[..., axis]
            X = c + d * t[..., None]
            a, b = [j for j in range(3) if j != axis]
            ok = (t > 0) & (t < best) & (np.abs(X[..., a]) <= 1.5001) & (np.abs(X[..., b]) <= 1.5001)
            q = ((X[ok][:, [a, b]] + 1.5) / 3 * [1499, 1199]).astype(int).clip(0, [1499, 1199])
            best[ok], im[ok] = t[ok], self.walls[i][q[:, 1], q[:, 0]]
        return im, best


def round_trip(n=48):
    """Once round the room and a little on: what is seen at the end was seen at the beginning."""
    a = np.radians(np.linspace(0, 430, n))
    return [looking([0.55 * np.cos(x), 0.55 * np.sin(x), 0.1 * np.sin(2 * x)], [1.5 * np.cos(x), 1.5 * np.sin(x), 0.0]) for x in a]


def slipped(poses, at=20, deg=4.0, by=(0.06, -0.04, 0.02)):
    """What a tracker tells that slipped once: all after that stands beside what came before."""
    S = turned(deg, (0.2, 0.1, 1.0), by)
    return [P if i < at else P @ S for i, P in enumerate(poses)]


def apart(a, b):
    c = lambda P: -P[:3, :3].T @ P[:3, 3]  # noqa: E731
    return max(np.linalg.norm(c(p) - c(q)) for p, q in zip(a, b))


@cuda
def test_a_place_seen_again_mends_the_way():
    """Whether the tracker was unsure where it slipped, or not."""
    box, true, u, v = Box(), round_trip(), np.arange(0, W, 4), np.full(W // 4, H // 2)
    with ThreadPoolExecutor(4) as many:
        seen = list(many.map(box.seen, true))
    for more in (800, 0):
        mended(true, [(im, np.c_[(u - K[0, 2]) / F, (v - K[1, 2]) / F, depth[v, u]].astype(float)) for im, depth in seen], more)


def mended(true, seen, more):
    told, p = slipped(true), Places(K)
    for i, ((im, line), T) in enumerate(zip(seen, told)):
        p.put(10 * i, 0.5 * i, im, T, line, 0.5 * i + (more if i >= 20 else 0), 0)
    new, mend = p.take(wait=True), Mend()
    p.link(new, mend)
    assert len(new) == len(true) and p.known > 10 and p.wanted
    n, was, now = p.solve(mend)
    assert apart(told, true) > 0.05 and apart(now, true) < 0.012, (apart(told, true), apart(now, true))
    mend = Mend(n, was, now)
    assert not p.wanted and np.abs(mend.poses(n, was) - now).max() < 1e-9
    # what comes after is moved as the last
    late = looking([0.4, 0.3, 0.0], [1.5, 0.2, 0.1])
    assert np.abs(mend.pose(n[-1] + 50, late @ np.linalg.inv(true[-1]) @ told[-1]) - late @ np.linalg.inv(true[-1]) @ now[-1]).max() < 1e-9


@cuda
def test_the_laser_of_the_whole_walk_puts_depths_right():
    """The net has the depth wrong by more on one side than on the other; the lines crossed that side much later."""
    box, h, w, k = Box(), 189, 252, np.array([[190.0, 0, 126], [0, 190, 94], [0, 0, 1]])
    past, P = Past(), looking([0, 0, 0], [1.5, 0.3, 0.0])
    _, true = box.seen(P, w, h, k)
    u = np.arange(w)
    wrong = true * (1 + 0.09 * np.clip(u / w * 2 - 1, 0, 1)) * 1.3
    for j in range(60):  # the first seconds the left half, a minute later the right one
        v, half = np.full(w // 2, 10 + 3 * (j % 30) * 2), u[: w // 2] if j < 30 else u[w // 2:]
        z = true[v, half]
        past.line(j, j * 0.1 if j < 30 else 60 + j * 0.1, np.c_[(half - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(z))] * z[:, None], P)
    d, off = Ruler(past.lines, Mend()).right([wrong], [k], [P], [1.0])
    e = np.abs(d[0].cpu().numpy() / true - 1)[4:-4, 4:-4]
    assert off[0] < 0.01 and np.median(e) < 0.006 and np.quantile(e, 0.95) < 0.02, (off, np.median(e), np.quantile(e, 0.95))
    # nothing of the laser in the picture: nobody knows
    assert np.isinf(Ruler(past.lines, Mend()).right([wrong], [k], [looking([0, 0, 0], [-1.5, 0.3, 0.0])], [1.0])[1][0])


@cuda
def test_a_wall_seen_twice_stands_there_once():
    from fuse import Room
    box, h, w, k, U = Box(), 189, 252, np.array([[190.0, 0, 126], [0, 190, 94], [0, 0, 1]]), np.eye(4)
    true = [looking([0, y, 0], [1.5, y, 0]) for y in (-0.2, 0.0, 0.2) for _ in range(3)] * 2
    told = slipped(true, 9, 3.0, (0.07, 0, 0))
    past = Past()
    for i, (P, T) in enumerate(zip(true, told)):
        im, z = box.seen(P, w, h, k)
        past.put(Frame(i, i * 0.2, (z * 4000).round().astype("<u2"), np.full((h, w), 9, np.uint8), im, k, T, U, np.zeros((0, 2)), 0))
        v, u = np.full(w, 20 + 8 * i), np.arange(w)
        past.line(i, i * 0.2, np.c_[(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(w)] * z[v, u][:, None], T)

    def thick(mend):
        room = Room((-2, -2, -1.5), (2, 2, 1.5), 0.015)
        assert again(room, past.frames, mend, Ruler(past.lines, mend)) == len(true)
        X = room.surface()[0]
        x = X[(np.abs(X[:, 1]) < 0.4) & (np.abs(X[:, 2]) < 0.4) & (X[:, 0] > 1.2), 0]
        return np.quantile(x, 0.98) - np.quantile(x, 0.02)
    good = Mend(np.arange(len(true)), np.array(told), np.array(true))
    assert thick(Mend()) > 0.04 and thick(good) < 0.012, (thick(Mend()), thick(good))


def test_between_two_pictures_a_frame_is_moved_as_both():
    a, b = looking([0, 0, 0], [1, 0, 0]), looking([0.2, 0, 0], [1, 0.2, 0])
    A, B = turned(2, by=(0.1, 0, 0)), turned(6, by=(0.3, 0, 0))
    m = Mend([10, 20], [a, b], [a @ A, b @ B])
    assert np.abs(m.pose(0, a) - a @ A).max() < 1e-9 and np.abs(m.pose(99, b) - b @ B).max() < 1e-9
    half = m.pose(15, a)
    r, t = between((a @ A)[None, :3, :3], (a @ A)[None, :3, 3], np.array([0.5]), (a @ B)[None, :3, :3], (a @ B)[None, :3, 3])
    assert np.abs(half[:3, :3] - r[0]).max() < 1e-9 and np.abs(half[:3, 3] - t[0]).max() < 1e-9
    assert np.abs(Mend().pose(5, a) - a).max() == 0


def test_what_a_map_was_off_by_is_not_the_next_ones_business():
    a, A, begins = looking([0, 0, 0], [1, 0, 0]), turned(5, by=(0.1, 0, 0)), []
    m = Mend([10, 20], [a, a], [a @ A, a @ A], begins)
    assert np.abs(m.pose(30, a) - a @ A).max() < 1e-9
    begins.append(25)  # the tracker begins anew at the board, after the walk was mended
    assert np.abs(m.pose(30, a) - a).max() == 0 and np.abs(m.pose(24, a) - a @ A).max() < 1e-9
    B = turned(3, by=(0, 0.1, 0))
    m = Mend([10, 20, 30, 40], [a] * 4, [a @ A, a @ A, a @ B, a @ B], begins)
    P = m.poses([5, 24, 25, 35, 50], [a] * 5)
    assert np.abs(P - [a @ A, a @ A, a @ B, a @ B, a @ B]).max() < 1e-9


def test_a_walk_that_never_comes_back_and_a_picture_that_fails():
    p, rng = Places(K, "cpu"), np.random.default_rng(1)
    for i in range(10):  # no two have anything in common
        im = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 3)
        p.put(i, 0.5 * i, im if i != 4 else None, looking([0.1 * i, 0, 0], [0.1 * i, 1, 0]), np.zeros((0, 3)), 0.0, 0)
    new = p.take(wait=True)
    assert [k.n for k in p.keys] == [0, 1, 2, 3, 5, 6, 7, 8, 9] and not p.going
    p.link(new, Mend())
    assert p.known == 0 and p.solve(Mend()) is None


class Film:
    """A walk round the room, four frames a second, whose tracker slips, unawares, at frame 60. At frame 150 it waits till the room was put together anew."""

    def __init__(self, told):
        import walk
        self.told, self.lens, self.length, self.built = {"lens": told}, walk.Lens(told, (480, 360)), 1.0, None
        a = np.radians(np.linspace(0, 480, 190))
        self.true = [looking([0.5 * np.cos(x), 0.5 * np.sin(x), 0.1 * np.sin(2 * x)], [1.5 * np.cos(x), 1.5 * np.sin(x), 0.25 * np.sin(5 * x)]) for x in a]
        self.poses = slipped(self.true, 60)

    def shots(self, start, until, every):
        import walk
        box, u = Box(), np.arange(480)
        with ThreadPoolExecutor(4) as many:
            for n, (im, z) in enumerate(many.map(lambda P: box.seen(P, 480, 360, self.lens.K), self.true)):
                v = np.full(480, int(180 + 120 * np.sin(n * 0.9)))
                end = time.monotonic() + 40
                while n == 150 and not self.built.stats.get("mended_mm") and time.monotonic() < end:
                    time.sleep(0.05)
                    self.built.behind.clear()  # the film is faster than a camera: it is not the cards that are slow
                yield walk.Shot(n, n * 0.25, im, self.poses[n], np.c_[u, v, z[v, u]].astype(float), True, im[..., ::-1].copy())


class Cards:
    """A net that sees every depth a third too large, and the more so to the right."""

    def __init__(self, *_):
        told = lambda: {"name": "one", "card": "none", "state": "ready", "pictures": 0, "a_second": 0.0}  # noqa: E731
        self.answers, self.waiting, self.dropped, self.left, self.end = queue.Queue(), [], 0, lambda: 0, lambda: None
        self.workers, self.box = [Namespace(name="one", card="none", state="ready", number=0, told=told)], Box()

    def put(self, job):
        import build
        new, _, batch = job.about
        depth = [self.box.seen(v[2] @ np.linalg.inv(s.pose) @ self.film.true[s.n], v[0].shape[1] // 2, v[0].shape[0] // 2, build.half(v[1]))[1] for v, (_, s, _) in zip(new, batch)]
        depth = np.stack(depth) * (1.3 + 0.1 * np.linspace(-1, 1, depth[0].shape[1]))
        self.answers.put((job, self.workers[0], (depth * 4000).round().astype("<u2"), np.full(depth.shape, 9, np.uint8)))


@cuda
def test_a_whole_walk_is_mended_while_it_goes_on_and_once_more_at_its_end():
    import json

    import build
    film, cards = Film({"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}), Cards()
    cards.film = film
    with tempfile.TemporaryDirectory() as out, mock.patch.multiple(build, Walk=lambda *_: film, Farm=lambda *_: cards, cards=lambda *_: [], AGAIN_S=0.5):
        a = Namespace(live=None, capture="", way="", walk="", farm="", out=out, rate=30, new=3, pace=1000.0, start=0, until=None, voxel=0.02, low=(-2, -2, -1.6), high=(2, 2, 1.6), pictures=150)
        b = film.built = build.Build(a)
        rooms, was = [b.room], b.turn_to
        b.turn_to = lambda mend, room, depths=None: (rooms.append(room), was(mend, room, depths))
        b.run()
        b.log.close()
        s = json.loads((Path(out) / "room.json").read_text())
        assert (Path(out) / "room.ply").stat().st_size > 100_000
    assert not s.get("broken") and not s.get("unsettled") and s["known_again"] > 10, s
    assert len(rooms) >= 3 and b.skin.room is b.room is rooms[-1]  # while it went on, and at its end

    def off(room):
        X = np.abs(room.surface()[0])
        return np.quantile(np.abs(X - [1.5, 1.5, 1.2]).min(1), 0.95)
    assert off(rooms[-1]) < 0.02 and off(rooms[0]) > 0.1, [off(r) for r in rooms]  # a cube is 20 mm
    n = np.arange(190)
    c = lambda P: -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])  # noqa: E731
    left = np.linalg.norm(c(b.mend.poses(n, film.poses)) - c(np.array(film.true)), axis=1)
    assert apart(film.poses, film.true) > 0.05 and np.quantile(left, 0.97) < 0.02  # of the few between the two pictures about the slip nobody knows
    # what was walked last is in the room as well
    assert s["settled"] > 0.9 * len(b.past.frames)


def test_a_room_is_given_up_only_for_one_that_is_plainly_better():
    from build import worse
    twice, once = {"median_mm": 6.8, "p90_mm": 18.0, "no_surface_within_0.3_m": 0.01}, {"median_mm": 7.4, "p90_mm": 9.6, "no_surface_within_0.3_m": 0.01}
    assert not worse(once, twice) and worse(twice, once) and not worse(once, once)
    assert worse(once | {"no_surface_within_0.3_m": 0.2}, twice)  # much of it is not there any more
    assert worse({"laser_points": 9, "no_surface_within_0.3_m": 1.0}, once)


def test_the_laser_beside_a_feature():
    u = np.linspace(-0.4, 0.4, 200)
    line = np.c_[u, 0.1 * np.ones(200), 1 + 0.1 * u]
    q = np.array([[0.1, 0.11], [0.1, 0.2], [0.6, 0.1]])  # beside it, off it, where it does not run
    z = beside(line, q, 1000.0)
    assert abs(z[0] - 1.01) < 1e-3 and np.isnan(z[1:]).all()
    line[120:, 2] += 0.4  # it jumps from one thing to the next
    assert np.isnan(beside(line, line[120:121, :2], 1000.0)).all()


def test_a_picture_turned_upright_is_turned_back_as_it_was():
    from walk import turned as upright
    depth = np.arange(12.0).reshape(3, 4)
    for k in range(4):
        P = looking([0, 0, 0], [1, 0.2, 0.1])
        im, _, U, _ = upright(depth, np.eye(3), P, np.zeros((0, 3)), k)
        f = Frame(0, 0.0, im, im, im, np.eye(3), P, U @ np.linalg.inv(P), np.zeros((0, 2)), 0)
        assert (f.lying(im, np.zeros(im.shape)) == depth).all(), k
