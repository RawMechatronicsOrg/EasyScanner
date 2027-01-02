"""Places known again and the room put together by them, on a walk made up here: python -m pytest scantool. Needs torch with CUDA."""

import queue
import sys
import tempfile
import threading
import time
from argparse import Namespace
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import places  # noqa: E402
from places import FEWEST, Key, Places, beside, upright  # noqa: E402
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

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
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
    """Whether the tracker was unsure where it slipped, or not; and the coarse rounds, which end early, leave nothing of it in that they would take out if they went on."""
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
    for p.firm in (False, True):
        with mock.patch.object(places, "ROUNDS", [(*r[:3], 2e-6) for r in places.ROUNDS]):
            to_the_end = p.solve(Mend())[2]
        early = p.solve(Mend())[2]
        assert apart(early, true) < 0.012 and apart(early, to_the_end) < 0.002, (p.firm, apart(early, true), apart(early, to_the_end))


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


def test_a_map_that_is_come_back_to_is_moved_as_it_was():
    a, A, B, C = looking([0, 0, 0], [1, 0, 0]), turned(5, by=(0.1, 0, 0)), turned(3, by=(0, 0.1, 0)), turned(2, by=(0, 0, 0.1))
    begins, legs = [20, 40, 60], [0, 1, 0, 2]  # the second map's pictures lie between those of the first
    m = Mend([10, 30, 50], [a] * 3, [a @ A, a @ B, a @ C], begins, legs, {2: B, 1: C})
    P = m.poses([5, 19, 25, 39, 45, 59, 61], [a] * 7)
    half = [q for q in between(*(np.repeat(x[None], 1, 0) for x in ((a @ A)[:3, :3], (a @ A)[:3, 3])), np.array([9 / 40]), *(np.repeat(x[None], 1, 0) for x in ((a @ C)[:3, :3], (a @ C)[:3, 3])))]
    assert np.abs(P[1, :3, :3] - half[0]).max() < 1e-9 and np.abs(P[1, :3, 3] - half[1]).max() < 1e-9  # between two pictures of its own map
    assert np.abs(P[[0, 2, 3, 5]] - [a @ A, a @ B, a @ B, a @ C]).max() < 1e-9
    assert np.abs(P[6] - a @ B).max() < 1e-9  # none of its pictures was solved for: as a whole
    assert (m.leg([0, 20, 40, 60, 99]) == [0, 1, 0, 2, 2]).all()
    m = Mend((), (), (), begins, legs).lying({1: A})
    assert np.abs(m.poses([5, 25], [a] * 2) - [a, a @ A]).max() < 1e-9
    m = Mend([10, 30, 50], [a] * 3, [a @ A, a @ B, a @ C], begins, legs).lying({0: B}, {1})  # what was solved for in the first holds no longer
    assert np.abs(m.poses([5, 25, 45], [a] * 3) - [a @ B] * 3).max() < 1e-9


# ── what holds the way where little is to be seen ──

def past_a_wall(wrong=0, off=25.0, n=60):
    """Pictures taken sideways along a wall, every half second 0.1 m on, as points, with nothing in between. The middle of the wall is all but blank, and there each
    picture has `wrong` sightings of what is nowhere: taken for one thing in four pictures, and in each some `off` px from where that would be."""
    p, rng, along = Places(K, "cpu", firm=True), np.random.default_rng(0), 0.1 * (np.arange(n) - n / 2)
    true = [looking([0, y, 0.05 * np.sin(i / 3)], [1.5, y, 0]) for i, y in enumerate(along)]
    y = np.concatenate([rng.uniform(-4.2, -1.5, 270), rng.uniform(1.5, 4.2, 270), rng.uniform(-1.5, 1.5, 18)])
    X, seen = np.c_[1.5 - rng.uniform(0, 0.2, len(y)), y, rng.uniform(-0.6, 0.6, len(y))], []
    for P in true:
        Y = X @ P[:3, :3].T + P[:3, 3]
        q = Y[:, :2] / Y[:, 2:]
        seen.append({j: (q[j] + rng.normal(0, 0.3 / F, 2), Y[j, 2] if j % 5 == 0 else np.nan) for j in np.flatnonzero((np.abs(q * F) < [W / 2, H / 2]).all(1))})
    for i in np.flatnonzero(np.abs(along) < 0.6)[:-3]:
        for k in range(wrong // 4):
            at = rng.uniform([-300, -200], [300, 200]) / F
            for s in range(4):
                seen[i + s][-1 - k - 100 * i] = at - [0.07 * s, 0] + rng.normal(0, off / F, 2), np.nan
    for i, (s, P) in enumerate(zip(seen, true)):
        q, z = (np.array(x) for x in zip(*s.values()))
        p.keys.append(Key(10 * i, 0.5 * i, P, 0.5 * i, 0, q, None, z, np.full(len(q), np.nan)))
    at = [{j: k for k, j in enumerate(s)} for s in seen]
    for a in range(n):
        for b in range(a + 1, min(a + 5, n)):
            both = [j for j in at[a] if j in at[b]]
            if len(both) >= FEWEST:
                p.links[10 * a, 10 * b] = np.array([at[a][j] for j in both]), np.array([at[b][j] for j in both])
    return p, true


def test_wrong_sightings_at_a_blank_wall_do_not_outshout_the_tracker():
    for wrong in (0, 24):
        p, true = past_a_wall(wrong)
        assert apart(p.solve(Mend())[2], true) < 0.02
    p.firm = False
    assert apart(p.solve(Mend())[2], true) > 0.02


def test_the_way_does_not_hang_on_a_map_that_did_not_last():
    """The tracker lost its first map after one picture; where it had the camera then was some cm and deg off."""
    p, true = past_a_wall()
    for k in p.keys[1:]:
        k.leg = 1
    p.keys[0].pose = true[0] @ turned(2, by=(0.03, -0.02, 0.01))
    assert apart(p.solve(Mend())[2], true) < 0.01
    assert p._begun(p.keys) == list(range(1, 31))
    assert p._begun(p.keys[:8]) == list(range(1, 8)) and p._begun(p.keys[:1]) == [0]  # none has lasted yet
    p.firm = False
    assert p._begun(p.keys) == [0]


LOST, FOUND = 24, 30  # pictures


def lost_and_found(strays=None, nudged=None):
    """The way is lost, goes on for some pictures in another map of the tracker, and then from the board in a third. `strays`: what the tracker has wrong in the middle of the
    second map, where nothing else says how the one half of the pictures lies to the other. `nudged`: how a hand moved the board before the third."""
    p, true = past_a_wall(n=100)
    p.keys, middle = p.keys[:44], (LOST + FOUND) // 2
    for i, k in enumerate(p.keys):
        k.leg = int(i >= LOST) + int(i >= FOUND)
        if strays is not None and middle <= i < FOUND:
            k.pose = k.pose @ strays
        if nudged is not None and i >= FOUND:
            k.pose = k.pose @ nudged
    p.links = {(x, y): v for (x, y), v in p.links.items() if y < 440 and (strays is None or not x < 10 * middle <= y)}
    return p, true[:44]


@pytest.mark.parametrize("firm", [False, True])
def test_a_map_begun_at_the_board_lies_where_the_board_has_it(firm):
    """And not where a short piece has it that lies between it and what was seen before, and went astray."""
    p, true = lost_and_found(strays=turned(1, by=(0.03, 0.03, 0)))
    p.firm = firm
    assert apart(p.solve(Mend())[2][FOUND:], true[FOUND:]) < 0.03
    with mock.patch.object(Places, "by_board", lambda self, keys: []):
        assert apart(p.solve(Mend())[2][FOUND:], true[FOUND:]) > 0.05


@pytest.mark.parametrize("firm", [False, True])
def test_pictures_that_show_one_place_know_better_than_a_board_that_was_moved(firm):
    p, true = lost_and_found(nudged=turned(8, by=(0.15, 0, 0)))
    p.firm = firm
    assert apart([k.pose for k in p.keys[FOUND:]], true[FOUND:]) > 0.1 and apart(p.solve(Mend())[2][FOUND:], true[FOUND:]) < 0.02


def test_what_the_board_has_is_told_of_the_first_seconds_of_every_later_map():
    p, _ = lost_and_found()
    for k in p.keys[40:]:
        k.t += places.BEGUN_S
    ties = p.by_board(p.keys)
    assert [t[:2] for t in ties] == [(0, i) for i in range(LOST, 40)]
    for i, j, turn, sure, move, near, k in ties:
        assert k == j and np.allclose(turn @ p.keys[i].pose[:3, :3], p.keys[j].pose[:3, :3]) and np.allclose(turn @ p.keys[i].pose[:3, 3] + move, p.keys[j].pose[:3, 3])
    sure, near = [t[3] for t in ties], [t[5] for t in ties]
    for x, least in ((sure, np.radians(places.BOARD[0])), (near, places.BOARD[1])):  # the longer the tracker went on alone the less it is sure of
        assert x[0] == x[FOUND - LOST] == least and (np.diff(x[:FOUND - LOST]) > 0).all() and (np.diff(x[FOUND - LOST:]) > 0).all()
    assert not p.by_board(p.keys[:LOST]) and not p.by_board([])
    p.keys[0].leg = 3  # a map that did not last, before the one the way hangs on
    assert p.by_board(p.keys)[0][:2] == (0, 1) and p.by_board(p.keys)[0][6] == 0
    p.alone = True
    assert not p.by_board(p.keys)


def test_what_the_board_has_wrong_does_not_count_for_every_picture():
    p, _ = lost_and_found()
    board, n = p.by_board(p.keys), {1: FOUND - LOST, 2: len(p.keys) - FOUND}
    ties = list(zip(*p._ties(p.keys)))[-len(board):]
    assert len(board) == sum(n.values())
    for (a, b, _, sure, _, near, k), (a2, b2, _, sure2, _, near2, off, _) in zip(board, ties):
        many = (n[p.keys[k].leg] / places.SAY) ** 0.5
        assert (a, b) == (a2, b2) and np.allclose([sure2, near2, off * near2], [many * sure, many * near, places.FIRM * near])


# ── with no board: legs of the way, each in a world of its own ──

OTHER = turned(2, by=(0.12, -0.08, 0.04)) @ turned(1, (1, 0.5, 0))  # where the second leg has what is, by the sensors: some cm and deg off
FAR = turned(8, by=(0.5, -0.3, 0.1)) @ turned(1.5, (1, 0.5, 0))  # and where they were wrong


def two_legs(box, one, two, other=OTHER, guess=None):
    """Pictures of the way round the room, `one` as the tracker's first map has them and `two` in another, 2 % off in the net's depth."""
    true, p, u, v = round_trip(), Places(K, alone=True), np.arange(0, W, 4), np.full(W // 4, H // 2)
    p.begin(0), p.begin(1, guess, 0.5 * two[0] - 0.1, 0.5)
    p.down = {0: np.array([0, 0, 1.0]), 1: other[:3, 2]}
    legs = [(i, 0, true[i]) for i in one] + [(i, 1, true[i] @ np.linalg.inv(other)) for i in two]
    with ThreadPoolExecutor(4) as many:
        for (i, leg, told), (im, z) in zip(legs, many.map(lambda x: box.seen(true[x[0]]), legs)):
            p.put(10 * i, 0.5 * i, im, told, np.c_[(u - K[0, 2]) / F, (v - K[1, 2]) / F, z[v, u]].astype(float), 0.5 * i, leg, (z.astype(np.float32) * 1.02, K))
    new, mend = p.take(wait=True), Mend((), (), (), [10 * two[0]], [0, 1])
    p.link(new, mend)
    p.seek(new)
    return p, mend, [true[i] for i in (*one, *two)]


def nothing(moves):
    return {}


def hangs(share):
    """What the room says of legs that would come into it: so great a share of what the laser saw in the last of them hangs in the air."""
    return lambda moves: {leg: (5000, share if leg == max(moves) else 0.0) for leg in moves}


@cuda
@pytest.mark.parametrize("other", (OTHER, FAR))
def test_two_legs_that_share_a_place_are_laid_together(other):
    p, mend, true = two_legs(Box(), range(0, 20), range(26, 48), other)
    inside = frozenset([0])
    assert p.most({0: 9.0, 1: 10.0}, inside) == inside and p.most({0: 9.0, 1: 10.0}) == {1} and p.most({0: 9.0, 1: 40.0}, inside) == {1}
    assert p.join(mend, inside, nothing) and p.lies[1][0] == p.lies[0][0] == 0
    both = p.most({0: 9.0, 1: 10.0}, inside)
    assert both == {0, 1}
    mend = mend.lying(p.moves(mend, both, [0, 1]))
    n, told = [k.n for k in p.keys], np.array([k.pose for k in p.keys])
    assert apart(told, true) > 0.1 and apart(mend.poses(n, told), true) < 0.02, apart(mend.poses(n, told), true)
    p.link(p.keys, mend)
    _, was, now = p.solve(mend, both)
    assert apart(now, true) < (0.01 if other is OTHER else 0.02), apart(now, true)


@cuda
def test_legs_that_share_nothing_stay_apart():
    import places
    with mock.patch.object(places, "VOTES", 0):  # all are looked at closely, however little they have in common
        p, mend, _ = two_legs(Box(), range(2, 17), range(26, 33))
    leg = {k.n: k.leg for k in p.keys}
    within, across = ([m for (a, b), m in p.links.items() if (leg[a] != leg[b]) == k] for k in (False, True))
    assert sum(m is not None for m in within) > 10 and len(across) > 20 and not any(across)  # they were found where there are any
    assert not p.join(mend, frozenset([0]), nothing) and p.lies[1][0] == 1


@cuda
def test_a_place_that_only_looks_like_another_is_not_taken_for_it():
    box = Box()
    box.walls[2] = box.walls[3][:, ::-1]  # the one wall as the one across from it, seen from within
    p, mend, _ = two_legs(box, range(2, 17), range(26, 33))
    assert len(p.went) > 5 and not p.join(mend, frozenset([0]), nothing)  # the gyroscope knows better
    # were it not for that, what the laser saw there would hang in the air
    p, mend, _ = two_legs(box, range(2, 17), range(26, 33), guess=turned(180))
    assert not p.join(mend, frozenset([0]), hangs(0.6)) and not p.join(mend, frozenset([0]), nothing)  # nor is it asked again before there is more to say
    p.tried.clear()
    assert p.join(mend, frozenset([0]), hangs(0.05))


def synthetic(pairs, lost=0.0, jump=0.0, step=1.0):
    """Pictures of points on a wall with nothing in between: leg 0 from about (0, 0), leg 1 beside it. `pairs`: for each how far along the wall lies what the second
    shows and what looks just like what the first does, m; `step`: how far the camera goes from one to the next."""
    p, rng, focal = Places(K, "cpu", alone=True), np.random.default_rng(2), K[0, 0]
    p.begin(0), p.begin(1, None, 50.0, lost, jump)
    p.down = {0: np.array([0, 0, 1.0]), 1: np.array([0, 0, 1.0])}

    def key(n, leg, P, X):
        Y = X @ P[:3, :3].T + P[:3, 3]
        q = Y[:, :2] / Y[:, 2:]
        return Key(n, float(n), P, 0.0, leg, q + rng.normal(0, 0.3 / focal, q.shape), None, np.full(len(q), np.nan), Y[:, 2] * (1 + rng.normal(0, 0.01, len(q))))
    for i, along in enumerate(pairs):
        X = np.c_[np.full(40, 1.5), rng.uniform(-0.4, 0.4, 40), rng.uniform(-0.3, 0.3, 40)]
        X[:, 0] -= rng.uniform(0, 0.3, 40)  # things stand before it
        a = key(i, 0, looking([0.0, 0.08 * step * i - 0.2, 0.02 * step * i], [1.5, 0, 0]), X)
        b = key(60 + i, 1, looking([0.1, along + 0.07 * step * i - 0.1, -0.02 * step * i], [1.5, along, 0]), X + [0, along, 0])
        j = np.arange(40)
        p.keys += [a, b]
        p.links[a.n, b.n], p.went[a.n, b.n] = (j, j), p._went(a, b, j, j)
        assert p.went[a.n, b.n]
    p.keys.sort(key=lambda k: k.n)
    return p, Mend((), (), (), [50], [0, 1])


def test_a_thing_that_is_there_twice_lays_nothing():
    p, mend = synthetic([0.0] * 4 + [0.8] * 4)
    assert not p.join(mend, frozenset([0]), nothing) and p.lies[1][0] == 1  # two answers
    p, mend = synthetic([0.8] * 4 + [0.0] * 3)  # the wrong one before the right one
    assert not p.join(mend, frozenset([0]), nothing)
    p, mend = synthetic([0.0] * 6 + [0.8])  # one that is mistaken is outvoted, and the solve does not hear of it
    assert p.join(mend, frozenset([0]), nothing) and np.abs(p.lies[1][1] - np.eye(4)).max() < 0.03
    assert p.links[6, 66] is None and (6, 66) not in p.went and all(p.links[i, 60 + i] is not None for i in range(6))


def test_what_only_looks_alike_along_the_wall_hangs_in_the_air():
    """All pictures agree on the wrong place, as near as the sensors may be off: only the room knows better, by any leg of those that would come."""
    for share, taken in ((0.6, False), (0.05, True)):
        p, mend = synthetic([0.7] * 5)
        p.begin(2, None, 60.0)
        p.lies[2] = 1, np.eye(4)  # it lies together with the second
        assert p.join(mend, frozenset([0]), hangs(share)) == taken
    p, mend = synthetic([1.3] * 5)  # farther than they may be
    assert not p.join(mend, frozenset([0]), nothing)
    p, mend = synthetic([1.3] * 5, 2.0, 1.4)  # but the tracker guessed where it began
    assert p.join(mend, frozenset([0]), nothing)


def test_from_one_place_the_pictures_are_believed_where_the_sensors_say_the_same():
    for along, taken in ((0.0, True), (0.5, False)):
        p, mend = synthetic([along] * 5, step=0.1)
        assert p.join(mend, frozenset([0]), nothing) == taken


def test_nobody_needs_to_know_what_is_down():
    p, mend = synthetic([0.0] * 5)
    p.down = {}
    assert p.join(mend, frozenset([0]), nothing) and np.abs(p.lies[1][1] - np.eye(4)).max() < 0.05
    p, mend = synthetic([0.0] * 5)
    for k in p.keys:  # nor how far off anything is, but then nothing can be laid
        k.far[:] = np.nan
    assert not p.join(mend, frozenset([0]), nothing)


def test_the_sensors_tie_a_leg_to_the_next_as_far_as_they_know():
    p = Places(K, "cpu", alone=True)
    key = lambda t, leg: Namespace(t=t, leg=leg)  # noqa: E731
    for leg, t, lost, jump in ((0, 0.0, 0.0, 0.0), (1, 10.0, 0.5, 0.9), (2, 20.0, 2.0, 0.9), (1, 30.0, 2.0, 0.1), (3, 40.0, 3.0, 0.2)):
        p.begin(leg, None, t, lost, jump)
    deg, m = p._bridged(key(9.0, 0), key(11.0, 1))
    assert 0.4 < deg < 1 and 0.02 < m < 0.1
    assert p._bridged(key(19.5, 1), key(20.5, 2))[1] == np.inf  # it began at a place that the tracker guessed: only the turn holds
    assert p._bridged(key(29.5, 2), key(30.5, 1)) is None  # an earlier map is come back to
    assert np.isfinite(p._bridged(key(39.5, 1), key(40.5, 3))).all() and p._bridged(key(31.0, 1), key(40.5, 3)) is None
    assert p._astray({0}, {1}) < p._astray({1}, {3}) < p._astray({1}, {2}) == 1.0 + 0.05 * 4 + 0.9


def test_the_tracker_s_own_word_lays_a_leg_whatever_its_number():
    p, M, A = Places(K, "cpu", alone=True), turned(9, by=(0.4, 0.2, 0)), turned(3, by=(0, 0.1, 0))
    for leg in (4, 5, 7):  # all was begun anew before the first of them
        p.begin(leg)
    p.laid[7] = M
    at = looking([0, 0, 0], [1, 0, 0])
    mend = Mend([10], [at], [at @ np.linalg.inv(A)], [20, 30], [4, 5, 7])  # the map it was laid on has been mended since
    p.keys = [Namespace(n=10, leg=4, pose=at), Namespace(n=40, leg=7, pose=at)]
    assert p.join(mend, frozenset([4]), nothing) and p.lies[7][0] == p.lies[4][0] != p.lies[5][0]
    assert np.abs(p.lies[7][1] - A @ M).max() < 1e-9 and not p.join(mend, frozenset([4]), nothing)
    q = Places(K, "cpu", alone=True)
    q.begin(4), q.begin(7)
    q.laid[7] = M
    assert q.join(Mend((), (), (), [20], [4, 7]), frozenset([7]), nothing) and q.lies[4][0] == 7 and np.abs(q.lies[4][1] - np.linalg.inv(M)).max() < 1e-9  # the room's world stays
    for wrong, air in ((turned(90), nothing), (turned(2, by=(3.0, 0, 0)), nothing), (M, hangs(0.6))):  # what is no first map any more, for all was begun anew
        q = Places(K, "cpu", alone=True)
        q.begin(4), q.begin(7)
        q.laid[7], q.keys = wrong, [Namespace(n=40, leg=7, pose=at)]
        assert not q.join(Mend((), (), (), [20], [4, 7]), frozenset([4]), air) and q.lies[7][0] == 7


# ── the builder's part in it, with no card and no film ──


def bare_build():
    """A builder that has begun nothing."""
    import build
    b = build.Build.__new__(build.Build)
    b.__dict__.update(alone=True, stats={"frames": 0, "t": 0.0, "walked_m": 0.0}, begins=[], legs=[], inside=frozenset(), coming=None, next=None, spent={}, lasted={}, good={}, looked={}, unseen=[], unlinked=[], asked=None,
                      newest=deque(), began=0.0, path=[], doubt=0.0, told_at=0.0, stood=None, started=None, over=False, stopped=False, held=[], kept=deque(), last=None, leg=0, past=Past(), world=threading.Lock(),
                      room=Namespace(device="cpu"), places=Places(K, "cpu", alone=True), skin=Namespace(pictures=Namespace(n=[])))
    b.mend = Mend(begins=b.begins, legs=b.legs)
    return b


def test_a_room_given_up_for_a_longer_one_comes_back_to_where_it_lies_now():
    import build
    b, at, S, A = bare_build(), looking([0, 0, 0], [1, 0, 0]), turned(8, by=(0.5, -0.3, 0)), turned(3, by=(0.1, 0, 0))
    b.legs += [0, 1]
    b.begins.append(100)
    b.places.begin(0), b.places.begin(1, None, 50.0, 0.5)
    b.mend, b.inside, b.lasted = Mend([10, 20], [at] * 2, [at @ A] * 2, b.begins, b.legs), frozenset([0]), {0: 5.0, 1: 60.0}  # the first was solved for once
    with mock.patch.object(build, "Ruler", lambda *_: None), mock.patch.object(b.places, "join", lambda *_: False):
        c = b.found()
        assert c.afresh and c.inside == {1} and not len(c.mend.n)
        b.mend, b.inside = c.mend, c.inside
        assert b.found() is None
        b.places._together(1, 0, S, b.mend, b.inside)
        c = b.found()
    assert c.inside == {0, 1} and not c.afresh and np.abs(c.mend.pose(15, at) - at @ np.linalg.inv(S)).max() < 1e-9
    # what is in the room already stays as it was mended
    b.mend, b.inside = Mend([10, 20], [at] * 2, [at @ A] * 2, b.begins, b.legs), frozenset([0])
    assert np.abs(b.lying(b.mend, b.inside, frozenset([0, 1])).pose(15, at) - at @ A).max() < 1e-9


def test_the_room_that_was_seen_all_along_is_not_dropped_for_one_that_is_hardly_longer():
    p = Places(K, "cpu", alone=True)
    p.begin(0), p.begin(1)
    now = frozenset([0])
    assert p.most({0: 60.0, 1: 61.0}, now) == now and p.most({0: 60.0, 1: 96.0}, now) == {1} and p.most({1: 1.0}, now) == {1}
    assert p.most({0: 60.0, 1: 80.0}, now) == now and p.most({0: 60.0, 1: 80.0}, now, 1.2) == {1} and p.most({0: 60.0, 1: 61.0}, now, 1.2) == now


def test_what_the_tracker_lays_goes_from_the_film_to_the_places():
    import walk
    b, M, films, sent = bare_build(), turned(4, by=(0.1, 0.2, 0)), queue.Queue(), []
    b.a, b.send = Namespace(new=3), lambda batch: sent.append([s.leg for _, s, _ in batch])
    b.walk = Namespace(lens=walk.Lens({"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}, (480, 360)))
    for n in range(1, 14):
        part = 0 if n < 5 or n > 9 else 1
        P = looking([0.01 * n + 0.5 * part, 0, 0], [1.5, 0, 0])
        films.put((0.0, walk.Shot(n, 0.1 * n if n < 7 else 0.1 * n + 1.5, None, P, np.zeros((0, 3)), n not in (5, 6), b"", part=part, laid=((1, M),) if n > 9 else (), down=np.array([0, 0, 1.0]))))
    films.put(None)
    b.jobs(films, [])
    assert b.legs == [0, 1, 0] and b.begins == [7, 10] and list(b.places.laid) == [1] and np.abs(b.places.laid[1] - M).max() == 0
    assert sent == [[0] * 3, [0], [1] * 3, [0] * 3]  # no job has pictures of two of them; the tenth is only asked
    s = b.places.stretches[1]
    assert s.leg == 1 and abs(s.lost - 1.8) < 1e-9 and 0.4 < s.jump < 0.6 and not s.guessed and set(b.places.down) == {0, 1}
    assert abs(b.spent[0] - 0.8) < 1e-9 and abs(b.spent[1] - 0.5) < 1e-9  # a gap is no time in either


def test_the_cards_are_not_asked_for_more_than_they_can_do():
    import build
    assert [build.every(rate) for rate in (30, 29, 22, 20, 15, 10, 7, 1)] == [1, 1, 2, 2, 2, 3, 4, 30]


@pytest.mark.parametrize("how, alone", (("off", False), ("end", False), ("walk", False), ("walk", True)))
def test_with_steady_every_line_is_taken_and_the_net_is_asked_only_for_what_is_kept(how, alone):
    import walk
    from lines import Lines
    b, sent, asked = bare_build(), [], []
    b.lines = Lines()
    lens = walk.Lens({"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}, (480, 360))
    line = np.c_[np.arange(480.0), np.full(480, 180.0), np.full(480, 1.5)]
    away, back = {30, 31, 32}, 60  # lost for a moment; and the board begins the map anew, seen only between two pictures

    def shots(start, until, step):
        asked.append(step)
        for n in range(0, 90, step):
            yield walk.Shot(n, n / 30, None, looking([0.002 * n, 0, 0], [1.5, 0, 0]), line, n not in away and n != back - 1, b"", board=n == back - 1)
    b.a, b.alone, b.walk = Namespace(new=1, rate=15, start=0, until=None, pace=1e9, live=None), alone, Namespace(lens=lens, shots=shots)
    b.send = lambda batch: sent.append(batch[0][1])
    if how != "off":
        b.between = Past() if how == "end" else b.past
    b.least = 3 if how == "walk" else 1
    b.feed()
    n, told = [s.n for s in sent], [a[0] for a in b.past.lines]
    due = [i for i in range(0, 90, 3 if how == "walk" else 2) if i not in away]
    assert asked == [2 if how == "off" else 1] and "broken" not in b.stats
    assert len(b.held) == (3 if how == "walk" else 4) and set(told) >= set(n) and not set(told) & {s.n for s in b.held} and told == sorted(told)
    assert set(due) == set(n) | {s.n for s in b.held}
    rest = [i for i in range(90) if i % (3 if how == "walk" else 2) and i not in away and i != back - 1]
    if how == "walk":  # they are there at once, each in its turn, and the time that passes is that of all frames
        assert set(told) == set(n) | set(rest) and all(s.leg == (s.n >= back and not alone) for s in sent)
        assert not alone or abs(b.spent[0] - 87 / 30) < 0.01
    else:
        assert told == n and (how == "off" or [a[0] for a in b.between.lines] == rest)


def test_pictures_are_held_against_the_others_once_more_where_that_failed():
    import build
    b, came, linked = bare_build(), [["a", "b"], ["c"]], []

    def link(new, _):
        linked.append(list(new))
        if len(linked) == 1:
            raise RuntimeError("the card is full")
        b.over = True
    b.places, b.found = Namespace(take=lambda: came.pop(0) if came else [], seek=lambda new: None, link=link, known=0), lambda: None
    with mock.patch.object(build.time, "sleep", lambda s: None):
        b.look_out()
    assert linked == [["a", "b"], ["a", "b", "c"]] and b.unseen == b.unlinked == []


def test_a_full_card_does_not_lose_what_was_held_back():
    import build
    full = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    for times, there in ((3, 30), (99, 0)):
        b, at, went, left = bare_build(), looking([0, 0, 0], [1, 0, 0]), [], [times]
        b.legs += [0, 1]
        b.begins.append(100)
        b.inside, b.good = frozenset([0]), {0: 7, 1: 30}
        b.past.frames = [Namespace(n=n, pose=at) for n in (*range(90, 97), *range(100, 130))]

        def again(room, some, mend, ruler, each):
            if left[0]:
                left[0] -= 1
                raise full("for a moment")
            went.extend(f.n for f in some)
        b.coming = build.Coming(Mend(begins=b.begins, legs=b.legs), frozenset([0, 1]), False, None)
        with mock.patch.object(build, "again", again):
            for _ in range(60):
                b.bring()
        assert b.coming is None and went == list(range(100, 130))[:there]
        assert b.inside == {0, 1} and (b.stats["used"], b.stats["held_back"]) == (37, 0)


@cuda
def test_what_the_laser_saw_hangs_in_the_air_where_a_leg_lies_wrong():
    from fuse import Room
    b, box, h, w, k = bare_build(), Box(), 189, 252, np.array([[190.0, 0, 126], [0, 190, 94], [0, 0, 1]])
    b.room = Room((-2, -2, -1.6), (2, 2, 1.6), 0.02)
    for P in round_trip(120):
        im, z = box.seen(P, w, h, k)
        b.room.add(z, np.full((h, w), 9), im, k, P)
    b.legs += [0, 1, 2]
    b.begins += [100, 200]
    v, u = np.full(w, 90), np.arange(w)
    for first in (100, 200):
        for i, x in enumerate(np.radians(np.arange(0, 360, 20))):
            P = looking([0.05 * np.cos(x), 0.05 * np.sin(x), 0.0], [1.5 * np.cos(x), 1.5 * np.sin(x), 0.0])
            z = box.seen(P, w, h, k)[1]
            b.past.line(first + i, 0.1 * (first + i), np.c_[(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(w)] * z[v, u][:, None], P)
    said = b.air({1: np.eye(4), 2: np.linalg.inv(turned(0, by=(-0.5, -0.4, 0)))})
    assert said[1][0] > 500 and said[1][1] < 0.05 and said[2][0] > 300 and said[2][1] > 0.5, said


@cuda
def test_what_is_found_only_at_the_end_is_joined_then():
    p, _, true = two_legs(Box(), range(0, 20), range(26, 48))
    leg = {k.n: k.leg for k in p.keys}
    p.links, p.went = {n: m for n, m in p.links.items() if leg[n[0]] == leg[n[1]]}, {}  # as if there had been no time for it
    b = bare_build()
    b.places, b.air, b.lasted = p, nothing, {0: 9.0, 1: 10.0}
    b.legs += [0, 1]
    b.begins.append(260)
    mend, inside = b.gather(b.mend, frozenset([0]))
    n, told = [k.n for k in p.keys], np.array([k.pose for k in p.keys])
    assert inside == {0, 1} and apart(told, true) > 0.1 and apart(mend.poses(n, told), true) < 0.01 and 0 < b.stats["finishing"] < 0.3


def test_down_is_down():
    d = np.array([0.15, -0.05, 0.98])
    assert np.abs(upright(d)[:3, :3] @ d / np.linalg.norm(d) - [0, 0, 1]).max() < 1e-9 and (upright(None) == np.eye(4)).all()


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


class Hung(Film):
    """The same walk, told in the frame of a board that hangs on a wall: `down` is down there."""

    def __init__(self, told, down):
        from walk import standing
        super().__init__(told)
        self.down, self.turn = np.array(down, float), np.eye(4)
        self.turn[:3, :3] = standing(down)

    def shots(self, start, until, every):
        for shot in super().shots(start, until, every):
            shot.pose, shot.down = shot.pose @ self.turn, self.down
            yield shot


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


def test_a_board_that_hangs_has_a_room_of_its_own_frame():
    from walk import LIES, standing
    for down in ([0, 0, 1], [0.3, -0.2, 0.9], [0, 0.5, 0.87]):
        assert standing(down) is None, "it lies, on a book perhaps"
    for down in ([0, 1, 0], [-1, 0, 0], [0.02, 0.99, -0.06], [0.7, 0.7, 0.1], [0, 0.8, 0.6], [0, 0, -1], [0.1, 0.2, -0.95]):
        R, z = standing(down), np.array(down) / np.linalg.norm(down)
        assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1) and np.allclose(R @ z, [0, 0, 1])
        into = R @ [0, 0, 1]
        assert abs(z[2]) > LIES or into[1] > 0.5 and abs(into[0]) < 1e-9, "the wall lies ahead along y"


def test_poses_are_put_upright_where_the_board_hangs_and_left_alone_where_it_lies():
    import build
    from walk import Shot, standing
    begun = []

    def builder(**more):
        b = object.__new__(build.Build)
        b.__dict__.update(dict(alone=False, stats={}, a=Namespace(low=(-1, -1, -1), high=(1, 1, 1), wall=build.WALL), begin_anew=lambda: begun.append(b.a.low)) | more)
        return b

    def shot(down, sure=True):
        return Shot(0, 0.0, None, looking([0.3, 0.2, -0.1], [1.0, 0.4, 0.2]), np.zeros((0, 3)), sure, down=None if down is None else np.array(down, float))
    for down in (None, [0.1, 0, 0.99]):
        b, s = builder(), shot(down)
        P = s.pose
        b.put_upright(s)
        assert s.pose is P and s.told is None and not b.stats and not begun and np.array_equal(b.into_room, np.eye(4))
    b = builder()
    b.put_upright(shot([0, 1, 0], sure=False))
    assert b.into_room is None, "before there is a pose nobody knows"
    for k, down in enumerate(([0, 1, 0], [0.3, 0.9, 0], [0, 0, 1])):  # what the sensors say later changes nothing
        s = shot(down)
        P = s.pose
        b.put_upright(s)
        assert s.told is P and np.allclose(s.pose[:3, :3] @ standing([0, 1, 0]), P[:3, :3]) and np.allclose(s.pose[:3, 3], P[:3, 3])
        assert begun == [build.WALL[0]] and b.stats == {"hangs": True, "from_board": standing([0, 1, 0]).round(6).tolist()} and b.a.high == build.WALL[1], k
    begun.clear()
    b = builder(a=Namespace(low=(-1, -1, -1), high=(1, 1, 1), wall=None))  # who says how large the room is is heard
    b.put_upright(shot([0, 1, 0]))
    assert b.stats and not begun and b.a.low == (-1, -1, -1)
    b = builder(alone=True)
    b.put_upright(s := shot([0, 1, 0]))
    assert b.into_room is None and s.told is None
    a = [build.parser().parse_args(["--farm", "", "--out", "", *more]) for more in ([], ["--low", "-1", "-1", "-1"], ["--steady"])]
    assert [build.sized(x).wall for x in a] == [build.WALL, None, None] and a[0].low == build.LIMITS[False][0] and a[1].low == [-1, -1, -1] and a[2].high == build.WIDE[1]


def test_what_lies_further_out_than_the_room_reaches_is_told():
    import build
    b = object.__new__(build.Build)
    b.room, b.mend, b.inside = Namespace(corner=[-1.0, -1.0, -1.0], dim=[20, 20, 20], size=0.1), None, None
    X = np.zeros((100, 3))
    b.held_back = lambda mend, inside: X
    assert b.cut_off() == 0
    X[:7, 2], X[7:10, 0] = -1.2, 1.1
    assert b.cut_off() == 0.1
    b.held_back = lambda mend, inside: np.zeros((0, 3))
    assert b.cut_off() == 0


@cuda
def test_a_room_with_its_board_on_a_wall_stands_upright():
    """The box it begins with would cut it in two; the one for a wall does not."""
    import json

    import build
    film, cards = Hung({"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}, [0.05, 0.99, -0.02]), Cards()
    cards.film = film
    with tempfile.TemporaryDirectory() as out, mock.patch.multiple(build, Walk=lambda *_: film, Farm=lambda *_: cards, cards=lambda *_: [], AGAIN_S=0.5):
        a = Namespace(live=None, capture="", way="", walk="", farm="", out=out, rate=30, new=3, pace=1000.0, start=0, until=None, voxel=0.02, low=(-2, -2, -0.6), high=(2, 2, 0.3), wall=((-2, -2, -1.6), (2, 2, 1.6)), pictures=150, no_board=False, firm=True, seen=False)
        b = film.built = build.Build(a)
        first, empty, full = b.room, b.empty, [torch.OutOfMemoryError("for a moment")] * 2

        def once_it_is_not_full(device=None):  # the card is full just then
            if full:
                raise full.pop()
            return empty(device)
        b.empty, broke = once_it_is_not_full, []
        with mock.patch.object(threading, "excepthook", lambda x: broke.append(x.exc_value)):
            b.run()
        b.log.close()
        s = json.loads((Path(out) / "room.json").read_text())
    assert not broke, "who draws goes on drawing"
    assert not full and not first.far.numel() and b.room is not first, "the first has given its memory back"
    assert np.allclose(np.array(s["from_board"]) @ film.down / np.linalg.norm(film.down), [0, 0, 1], atol=1e-5)
    X = b.room.surface()[0]
    assert np.quantile(np.abs(np.abs(X) - [1.5, 1.5, 1.2]).min(1), 0.95) < 0.02 and (np.ptp(X, 0) > [2.9, 2.9, 1.5]).all(), "its walls are where they are, and all there"
    assert s["hangs"] and s["grid"]["low"] == [-2, -2, -1.6] and s["cut_off"] < 0.01 and not s.get("broken") and not s.get("unsettled")
    told, _, by = b.where_way_lies()
    assert np.allclose(told, film.poses[b.seen[1].n] @ film.turn) and np.allclose(np.linalg.inv(told @ by)[:3], b.now(-1)["pose"], atol=1e-4)


@cuda
@pytest.mark.parametrize("firm", (False, True))
def test_a_whole_walk_is_mended_while_it_goes_on_and_once_more_at_its_end(firm):
    import json

    import build
    film, cards = Film({"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}), Cards()
    cards.film = film
    with tempfile.TemporaryDirectory() as out, mock.patch.multiple(build, Walk=lambda *_: film, Farm=lambda *_: cards, cards=lambda *_: [], AGAIN_S=0.5):
        a = Namespace(live=None, capture="", way="", walk="", farm="", out=out, rate=30, new=3, pace=1000.0, start=0, until=None, voxel=0.02, low=(-2, -2, -1.6), high=(2, 2, 1.6), pictures=150, no_board=False, firm=firm, seen=True)
        b = film.built = build.Build(a)
        rooms, was = [b.room], b.turn_to
        b.turn_to = lambda mend, room, depths=None: (rooms.append(room), was(mend, room, depths))
        b.run()
        b.log.close()
        s = json.loads((Path(out) / "room.json").read_text())
        assert (Path(out) / "room.ply").stat().st_size > 100_000
        # and what label.py needs later: a picture for every 0.4 s, and the points in one order in both files
        import label
        from shared import ply
        n = len(np.load(Path(out) / "seen.npz")["n"])
        assert 100 < n <= 190 * 0.25 / label.EACH_S + 1  # 190 frames, a quarter of a second apart; one in ten is held back
        assert np.abs(ply.read(Path(out) / "room.ply") * [1, -1, -1] - label.points(out)).max() < 1e-3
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


class Parts(Film):
    """The same walk with no board: lost at frame 80, the tracker goes on in a map of its own at 85; at 190 it is lost once more, and what it sees then is another room."""
    LEGS = (range(80), range(85, 190), range(195, 215))

    def shots(self, start, until, every):
        import walk
        boxes, u, n = (Box(), Box(7)), np.arange(480), [i for leg in self.LEGS for i in leg]
        self.true = self.true + [looking([0.3 * np.cos(x), 0.3 * np.sin(x), 0.1], [1.5 * np.cos(x), 1.5 * np.sin(x), 0.0]) for x in np.linspace(3, 5, 25)]
        with ThreadPoolExecutor(4) as many:
            for i, (im, z) in zip(n, many.map(lambda i: boxes[i > 190].seen(self.true[i], 480, 360, self.lens.K), n)):
                leg = next(k for k, r in enumerate(self.LEGS) if i in r)
                if i == 85:  # a board that is calibrated on in between begins nothing
                    yield walk.Shot(84, 21.0, None, np.eye(4), np.zeros((0, 3)), False, board=True)
                if i == 135:  # the second leg has not yet come to where the first was
                    self.wait(lambda: self.built.stats["held_back"] > 30)
                    self.before = self.built.room.surface()[0], self.built.state()
                if i == 185:
                    self.wait(lambda: 1 in self.built.inside and not self.built.coming)
                    self.after = self.built.state()
                v, M = np.full(480, int(180 + 120 * np.sin(i * 0.9))), OTHER if leg else np.eye(4)
                yield walk.Shot(i, i * 0.25, im, self.true[i] @ np.linalg.inv(M), np.c_[u, v, z[v, u]].astype(float), True, im[..., ::-1].copy(), part=leg, down=M[:3, 2])

    def wait(self, done):
        end = time.monotonic() + 60
        while not done() and time.monotonic() < end:
            time.sleep(0.05)
            self.built.behind.clear()


class OtherCards(Cards):
    def put(self, job):
        first, self.box = self.box, self.boxes[job.about[2][0][1].n > 190]
        super().put(job)
        self.box = first


@cuda
def test_what_lies_apart_waits_till_it_is_known_where():
    import json

    import build
    film, cards = Parts({"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}), OtherCards()
    cards.film, cards.boxes = film, (Box(), Box(7))
    with tempfile.TemporaryDirectory() as out, mock.patch.multiple(build, Walk=lambda *_: film, Farm=lambda *_: cards, cards=lambda *_: [], AGAIN_S=0.5):
        a = Namespace(live=None, capture="", way="", walk="", farm="", out=out, rate=30, new=3, pace=1000.0, start=0, until=None, voxel=0.02, low=(-2, -2, -1.6), high=(2, 2, 1.6), pictures=150, no_board=True, firm=False, seen=False)
        b = film.built = build.Build(a)
        b.run()
        b.log.close()
        s = json.loads((Path(out) / "room.json").read_text())

    def off(X):
        return np.quantile(np.abs(np.abs(X) - [1.5, 1.5, 1.2]).min(1), 0.95)
    X, then = film.before
    assert off(X) < 0.02 and then["apart"] and then["stretches"] == {"joined": 1, "apart": 1} and then["no_board"]  # nothing of what is held back is in the room
    assert not film.after["apart"] and film.after["stretches"] == {"joined": 2, "apart": 0} and not s.get("broken") and not s.get("unsettled"), (film.after["stretches"], s)
    assert then["held_back"] > 30 and film.after["held_back"] == 0 and film.after["used"] > then["used"] + 30 and s["held_back"] > 5  # what waited is counted where it is
    assert off(b.room.surface()[0]) < 0.02 and len(b.room.surface()[0]) > 1.3 * len(X)
    assert s["left_out"]["stretches"] == 1 and 2 < s["left_out"]["seconds"] < 6 and s["stretches"] == {"joined": 2, "apart": 1} and s["apart"], s


def test_a_room_with_no_board_fits_a_card_of_8_GB():
    """4 GB of it are the net's and 2 the pictures'."""
    from build import LIMITS
    low, high = (np.array(x) for x in LIMITS[True])
    assert np.prod((high - low) / 0.015) * 11 < 1.4e9 and (low[:2] <= -4).all() and (high[:2] >= 5).all()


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
