"""The room that things can be taken out of again, on a walk made up here: python -m pytest scantool. Without a card it takes longer."""

import sys
import threading
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from settle import Frame, Mend  # noqa: E402
import sums  # noqa: E402
from sums import BAND, COUNT, CUBES, LOW, METRE, ONE, SIDE, Put, Sums, worth_of  # noqa: E402
from swap import RESTS, Swap  # noqa: E402
from test_places import Box, looking, slipped, turned  # noqa: E402
from worth import LOUD, QUIET, laser, loud  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
W, H, F = 144, 108, 107.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
CORNERS, SIZE = ((-1.8, -1.8, -1.5), (1.8, 1.8, 1.5)), 0.03


def all_of(room):
    """What all its cubes say: how sure and how far, how often they were looked at."""
    return room.sums(*torch.meshgrid(*(torch.arange(n, device=room.device) for n in room.dim), indexing="ij"))


def both(room):
    return all_of(room)[0]


def nothing(room):
    """There is nothing left in it, and nothing is held for what was."""
    return not both(room).any() and (room.fine.row < 0).all() and not room.fine.uses.any() and len(room.fine.free) == room.fine.step * len(room.fine.parts) and not any(a[:-1].any() for pool in (room.fine, room.light) for part in pool.parts for k, a in part.items() if k != "card")


def way(n=60):
    a = np.radians(np.linspace(0, 200, n))
    return [looking([0.5 * np.cos(x), 0.5 * np.sin(x), 0.1 * np.sin(3 * x)], [1.5 * np.cos(x), 1.5 * np.sin(x), 0.2 * np.sin(5 * x)]) for x in a]


@pytest.fixture(scope="module")
def walk():
    """(pictures with a net's depth that is off in size, as settle.Frame; lines of the laser; the poses). The laser's line goes up and down over the walls."""
    box, rng, frames, lines = Box(), np.random.default_rng(0), [], []
    for n, P in enumerate(way()):
        rgb, d = box.seen(P, W, H, K)
        frames.append(Frame(n, n / 5, (1.08 * d * METRE).round().astype(np.uint16), rng.integers(90, 110, d.shape).astype(np.uint8), rgb, K, P, np.eye(4), np.zeros((0, 2)), 0))
        v = int(H / 2 + 0.45 * H * np.sin(n * 0.9))
        u = np.arange(0, W)
        lines.append((n, n / 5, np.c_[(u - K[0, 2]) / F, np.full(W, (v - K[1, 2]) / F), np.ones(W)].astype(np.float32) * d[v][:, None].astype(np.float32), P))
    return frames, lines, way()


def puts(frames, rng, off=0.0):
    out = []
    for f in frames:
        d = (f.depth / 1.08 * (1 + off * rng.uniform(-0.03, 0.03))).round().astype(np.uint16)
        d[rng.random(d.shape) < 0.1] = 0
        out.append(Put(d, rng.integers(1, 256, d.shape).astype(np.uint8), f.pose @ turned(off * rng.uniform(-3, 3), by=off * rng.uniform(-0.05, 0.05, 3)), rng.uniform(0.05, 1)))
    return out


def told(room, lines, poses, signs):
    Y = torch.from_numpy(np.concatenate([a[2] for a in lines])).to(DEV)
    room.lines(Y, torch.arange(len(lines)).repeat_interleave(torch.tensor([len(a[2]) for a in lines])).to(DEV), poses, signs, [LOUD / (1 + a[0] % 3) for a in lines])


def test_one_picture_says_what_it_should(walk):
    f, room = walk[0][7], Sums(*CORNERS, SIZE, DEV)
    p = puts([f], np.random.default_rng(1))[0]
    room.move([f], [p], [1])
    at = np.stack(np.meshgrid(*(np.arange(n) for n in room.dim), indexing="ij"), -1).reshape(-1, 3)
    Y = (np.array(room.corner) + (at + 0.5) * SIZE) @ p.pose[:3, :3].T + p.pose[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = (np.nan_to_num(Y[:, i] / Y[:, 2] * F + K[i, 2], nan=-1, posinf=-1, neginf=-1) for i in (0, 1))
    clear = (np.abs(u % 1 - 0.5) > 0.01) & (np.abs(v % 1 - 0.5) > 0.01)  # not on the border between two pixels
    u, v = np.round(u), np.round(v)
    ok = (Y[:, 2] > 0.13) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
    z = np.where(ok, p.depth[v.clip(0, H - 1).astype(int), u.clip(0, W - 1).astype(int)] / METRE, 0)
    d = np.where(z > 0, (z - Y[:, 2]) / room.band, -9)
    far, sure, looked = (x.cpu().numpy().ravel() for x in (room.far[:], both(room) & (1 << LOW) - 1, all_of(room)[1]))
    some = clear & (np.abs(d + 1) > 0.02) & (np.abs(Y[:, 2] - 0.125) > 0.01)
    # where its surface is it tells each cube by itself; where it only looks through, a few at a time, and nothing but that there is none
    near = np.isin(room.piece(*(at // SIDE).T), p.near)
    rest = some & ~near
    assert not (rest & (np.abs(d) < 1)).any() and (far[~near] == 1).all() and ((sure > 0) == (looked > 0)).all()
    assert ((sure > 0) == (d > 1))[rest].mean() > 0.99 and (sure > 0)[rest & (d > 1)].mean() > 0.85  # a tenth of the pixels says nothing, and eight cubes ask one
    some &= near
    assert ((sure > 0) == (d > -1))[some].all()
    some &= d > -1
    assert some.sum() > 2000 and np.abs(far - np.minimum(d, 1))[some].max() < 1.01 / BAND
    says = (COUNT * 2 ** ((p.worth[v.clip(0, H - 1).astype(int), u.clip(0, W - 1).astype(int)].astype(float) - 160) / 16)).round().clip(1, 1 << 14)
    assert np.abs(sure - says)[some].max() <= 1


def test_a_worth_is_kept_within_a_fortieth():
    off = torch.linspace(3, 200, 500)
    kept = Sums((0, 0, 0), (0.5, 0.5, 0.5), device=DEV).says.cpu()[worth_of(off).long()] / COUNT
    assert ((kept / (ONE / off) ** 2 - 1).abs()[off < 25] < 0.04).all() and (kept > 0).all()


def test_what_goes_in_comes_out(walk):
    frames, lines, poses = walk
    rng = np.random.default_rng(2)
    for i, f in enumerate(frames):
        f.who = i % 3
    room, lie, at = Sums(*CORNERS, SIZE, DEV), puts(frames, rng), [P.copy() for P in poses]
    room.move(frames, lie, [1] * len(frames))
    told(room, lines, at, [1] * len(lines))
    for _ in range(12):  # again and again elsewhere, in bunches of any size
        k = rng.permutation(len(frames))[:rng.integers(1, 20)]
        some = [frames[i] for i in k]
        new, there = puts(some, rng, 1.0), [poses[i] @ turned(rng.uniform(-3, 3), by=rng.uniform(-0.05, 0.05, 3)) for i in k]
        room.move(some * 2, [lie[i] for i in k] + new, [-1] * len(k) + [1] * len(k))
        told(room, [lines[i] for i in k] * 2, [at[i] for i in k] + there, [-1] * len(k) + [1] * len(k))
        for i, p, P in zip(k, new, there):
            lie[i], at[i] = p, P
    fresh = Sums(*CORNERS, SIZE, DEV)
    for i in rng.permutation(len(frames)):
        told(fresh, [lines[i]], [at[i]], [1])
        fresh.move([frames[i]], [lie[i]], [1])
    looked = all_of(room)[1]
    assert (looked > 0).sum() > 10000 and room.unlike(fresh) == 0 and (looked == all_of(fresh)[1]).all() and set(room.who[tuple(torch.nonzero(looked > 0).T)].unique().tolist()) == {0, 1, 2, 255}
    room.move(frames, lie, [-1] * len(frames))
    told(room, lines, at, [-1] * len(lines))
    assert nothing(room) and (room.far[:] == 1).all()


def sheet(frames, i, z):
    """A picture that sees a board at z, m, where the others see the wall behind."""
    d = np.zeros(frames[i].depth.shape, np.uint16)
    d[30:80, 40:100] = round(z * METRE)
    return Put(d, np.full(d.shape, 160, np.uint8), frames[i].pose, 1.0)


def test_what_a_line_is_told_to_does_not_hang_on_the_others(walk):
    _, lines, poses = walk
    room, rng = Sums(*CORNERS, SIZE, DEV), np.random.default_rng(11)
    points = [lines[i % 60][2][:rng.integers(1, W)] for i in range(300)]
    at = [poses[i % 60] @ turned(rng.choice([0.0, 0.0, 1.0]), by=rng.choice([0, SIZE / 2, SIZE, 0.01], 3)) for i in range(300)]  # many of them right on the borders of pieces
    whole, regions = room._along(points, at)
    cuts = [0, *np.sort(rng.permutation(299)[:90] + 1), 300]
    parts = [room._along(points[a:b], at[a:b]) for a, b in zip(cuts, cuts[1:])]
    assert all((a == b).all() for a, b in zip(whole, (k for near, _ in parts for k in near), strict=True))
    assert set(regions) == {r for _, some in parts for r in some}


def test_a_piece_that_is_begun_late_knows_what_light_came_through_before(walk):
    frames, lines, poses = walk
    wall, rooms = puts(frames[:12], np.random.default_rng(4)), []
    for late in (False, True):
        room = Sums(*CORNERS, SIZE, DEV)
        for when in (late, not late):
            if when:
                room.move(frames[:12], wall, [1] * 12)
                told(room, lines[:12], poses[:12], [1] * 12)
            else:
                room.move([frames[5]], [sheet(frames, 5, 0.7)], [1])
        rooms.append(room)
    alone = Sums(*CORNERS, SIZE, DEV)
    alone.move([frames[5]], [sheet(frames, 5, 0.7)], [1])
    k = tuple(torch.nonzero(alone.far[:] < 0).T)
    assert len(k[0]) > 100 and rooms[0].unlike(rooms[1]) == 0 and rooms[0].unlike(alone) > 0
    assert (rooms[1].far[k] > 0.5).float().mean() > 0.9  # one of a dozen that says so: it is not believed


def test_there_are_cubes_only_where_there_is_a_surface(walk):
    frames, lines, poses = walk
    room, lie = Sums((-20, -20, -5), (20, 20, 4), SIZE, DEV), puts(frames, np.random.default_rng(5))
    room.move(frames, lie, [1] * len(frames))
    told(room, lines, poses, [1] * len(lines))
    small = Sums(*CORNERS, SIZE, DEV)
    small.move(frames, puts(frames, np.random.default_rng(5)), [1] * len(frames))
    P, there = room.surface(least=0.5)[0], len(room.there())
    assert there < 0.35 * np.prod(small.n_pieces) and there < 1e-3 * len(room.fine.row) and abs(len(P) - len(small.surface(least=0.5)[0])) < 0.05 * len(P)
    low, high = room.bounds()
    assert (np.abs(low + [1.5, 1.5, 1.2]) < 0.5).all() and (np.abs(high - [1.5, 1.5, 1.2]) < 0.5).all() and room.piece(*np.array(room.n_pieces) - 1) < 2**31
    # what a page and label.py ask of it
    from label import Left, cubes
    from skin import Pictures, Skin
    skin = Skin(room, Pictures((720, 540), (54, 72), 4, room.device))
    while skin.update(least=0.5):
        pass
    X, n = skin.cloud()[0], len(skin.pieces)
    with mock.patch.object(skin, "_draw", wraps=skin._draw) as draws:  # and at the end all of it, but not the air of a whole house
        skin.finish()
    assert 0.5 * n < sum(len(x.args[0]) for x in draws.call_args_list) < 0.004 * room.changed.numel()
    every = Skin(room, Pictures((720, 540), (54, 72), 4, room.device))
    low, high = ((np.array(x) - room.corner) / (16 * SIZE) for x in CORNERS)
    room.changed[tuple(slice(int(a), int(b) + 1) for a, b in zip(low, high))] += 1  # the walk's own room, air and all
    while every.update(all_of_it=True):
        pass
    a, b = ({i: len(x) for i, (_, x) in s.pieces.items() if x} for s in (skin, every))
    assert a == b and len(a) > 50
    assert len(X) > 5000 and np.median(np.abs(np.abs(X) - [1.5, 1.5, 1.2]).min(1)) < 0.01
    ids, far, weight = cubes(room)
    pack = lambda a: np.frombuffer(__import__("zlib").compress(a.numpy().tobytes(), 1), np.uint8)  # noqa: E731
    left = Left({"low": np.array(room.corner), "size": np.array(room.size), "dim": np.array(room.dim), "pieces": ids, "far": pack(far), "weight": pack(weight)}, DEV)
    assert np.isin(room.there(), ids).mean() > 0.95 and len(ids) < 5 * there
    Q = left.surface(least=0.5)[0]
    assert abs(len(Q) - len(P)) < 1e-3 * len(P) and (np.abs(np.sort(Q[:, 0])[:: len(Q) // 50] - np.sort(P[:, 0])[:: len(P) // 50][:len(Q)]).max() < 0.02)
    air = np.random.default_rng(6).uniform(-1.0, 1.0, (500, 3))
    assert np.allclose(left.at(air)[1], room.at(air)[1], rtol=1e-3) and (left.at(air)[1] > 0).sum() > 50 and (left.at(air)[0] == 1).all()  # that there is nothing is known too


def test_what_lies_outside_is_told_and_does_no_harm(walk):
    frames, lines, poses = walk
    room, lie = Sums((-1.8, -1.8, -1.5), (0.9, 1.8, 1.5), SIZE, DEV), puts(frames, np.random.default_rng(7))
    room.move(frames, lie, [1] * len(frames))
    told(room, lines, poses, [1] * len(lines))
    out = np.array([p.outside for p in lie])
    assert out.min() < 0.1 and out.max() > 0.9 and room.surface(least=0.5)[0][:, 0].max() < 1.09  # whole pieces
    room.move(frames, lie, [-1] * len(frames))
    told(room, lines, poses, [-1] * len(lines))
    assert nothing(room)


def test_given_cubes_and_those_about_them_are_read_and_written(walk):
    frames, lines, poses = walk
    with mock.patch.multiple(sums, PIECES=256):  # more than one part
        room = Sums(*CORNERS, SIZE, DEV)
    room.move(frames, puts(frames, np.random.default_rng(10)), [1] * len(frames))
    told(room, lines, poses, [1] * len(lines))
    whole, looked = all_of(room)
    q = torch.nonzero((whole & (1 << LOW) - 1 > 0) & (room.far[:].abs() < 0.9))[::7]
    about = torch.cartesian_prod(*[torch.arange(-1, 2, device=q.device)] * 3)
    near, _ = room.sums(*(q[:, None] + about).unbind(-1))
    assert len(room.fine.parts) > 1 and len(q) > 1000 and near.shape == (len(q), 27) and (near[:, 13] == whole[tuple(q.T)]).all()
    edge = torch.tensor([[0, 0, 0], [room.dim[0] - 1] * 3], device=q.device)
    assert not room.sums(*(edge[:, None] + about * 2).unbind(-1))[0][:, [0, 26]].diagonal().any()  # there is nothing outside
    k = near & (1 << LOW) - 1
    new = (k.sum(1) * 7) * (1 << LOW) + k.sum(1)  # as sure as all of them together, 0.07 bands before the surface
    assert room.write(q, both=new).all()
    after, still = all_of(room)
    assert (after[tuple(q.T)] == new).all() and (still == looked).all() and torch.allclose(room.far[tuple(q.T)], torch.tensor(0.07, device=q.device), atol=1e-6)
    after[tuple(q.T)] = whole[tuple(q.T)]
    assert (after == whole).all()  # and no other
    free = torch.nonzero((whole != 0) & (room.far[:] == 1))
    has = room.write(free, looked=0)
    assert has.any() and not has.all() and not all_of(room)[1][tuple(free[has].T)].any() and not room.write(edge + 999).any()


def filled(loop):
    """The room made afresh of what the loop says is in it."""
    room, r = Sums(*CORNERS, SIZE, DEV), loop.l
    for f, p in zip(loop.frames, loop.puts):
        if p:
            room.move([f], [Put(p.depth, p.worth, p.pose, p.trust)], [1])
    for i in np.flatnonzero(r.loud > 0):
        X = loop.rule.X[r.first[i]:r.first[i] + r.many[i]]
        room.lines(X, torch.zeros(len(X), dtype=torch.long, device=X.device), r.lies[i][None], [1], r.loud[i][None])
    return room


def test_a_card_that_is_full_keeps_the_room_and_what_was_left_out_comes_in_later(walk):
    frames, lines, _ = walk
    with mock.patch.multiple(sums, PIECES=128):
        loop = Swap(Sums(*CORNERS, SIZE, DEV))
    pool, most = loop.room.fine, [2]
    grow = pool._grow

    def full(spare):
        if len(pool.parts) >= most[0]:
            pool.full = sums.time.monotonic()
            return False
        return grow(spare)
    with mock.patch.object(pool, "_grow", full):
        for i in range(0, len(frames), 5):
            loop.heard(lines[i:i + 5])
            [loop.put(f) for f in frames[i:i + 5]]
            loop.step(frames[min(i + 4, len(frames) - 1)].t)
        rest(loop)
        assert len(pool.parts) == 2 and not len(pool.free) and loop.f.lacks.any() and not loop.f.lacks.all() and loop.f.there.all()
        P = loop.room.surface(least=0.5)[0]
        assert len(P) > 1000 and np.median(np.abs(np.abs(P) - [1.5, 1.5, 1.2]).min(1)) < 0.006  # what is there is right
        most[0], pool.full = 9, -np.inf
        rest(loop)
        assert not loop.f.lacks.any() and not loop.l.lacks.any() and len(loop.room.surface(least=0.5)[0]) > 1.2 * len(P)
        while loop._lines():
            pass
    assert filled(loop).unlike(loop.room) == 0


def test_a_card_with_no_space_for_the_light_keeps_the_room_too(walk):
    frames, lines, _ = walk
    with mock.patch.multiple(sums, REGIONS=1):
        loop = Swap(Sums(*CORNERS, SIZE, DEV))
    pool, most = loop.room.light, [20]
    grow = pool._grow

    def full(spare):
        if len(pool.parts) >= most[0]:
            pool.full = sums.time.monotonic()
            return False
        return grow(spare)
    with mock.patch.object(pool, "_grow", full):
        for i in range(0, len(frames), 5):
            loop.heard(lines[i:i + 5])
            [loop.put(f) for f in frames[i:i + 5]]
            loop.step(frames[min(i + 4, len(frames) - 1)].t)
        rest(loop)
        assert not loop.half_done and loop.f.there.all() and loop.f.lacks.any() and loop.l.lacks.any() and (loop.l.loud > 0).all()
        P = loop.room.surface(least=0.5)[0]
        assert len(P) > 1000 and np.median(np.abs(np.abs(P) - [1.5, 1.5, 1.2]).min(1)) < 0.006
        most[0], pool.full = 99, -np.inf
        rest(loop)
        while loop._lines():
            pass
        assert not loop.f.lacks.any() and not loop.l.lacks.any()
    assert filled(loop).unlike(loop.room) == 0  # what could not be told was not taken back either


def test_what_was_kept_comes_back_though_the_room_has_grown_since(walk):
    frames, lines, poses = walk
    with mock.patch.multiple(sums, PIECES=256):
        room, lie = Sums(*CORNERS, SIZE, DEV), puts(frames, np.random.default_rng(8))
    room.move(frames[:10], lie[:10], [1] * 10)
    was, there, parts = room.kept(), both(room), len(room.fine.parts)
    room.move(frames[10:], lie[10:], [1] * 50)
    assert len(room.fine.parts) > parts and (both(room) != there).any()
    room.back(was)
    assert (both(room) == there).all()
    room.move(frames[10:], lie[10:], [1] * 50)
    room.move(frames, lie, [-1] * 60)
    assert nothing(room)


@pytest.mark.skipif(DEV == "cpu", reason="the processor does not add for two at once")
def test_two_may_move_things_at_once(walk):
    frames, lines, poses = walk
    with mock.patch.multiple(sums, PIECES=256):
        room, lie = Sums(*CORNERS, SIZE, DEV), puts(frames, np.random.default_rng(9))
    went = []

    def goes(k):
        try:
            for _ in range(3):
                for i in k:
                    room.move([frames[i]], [lie[i]], [1]), told(room, [lines[i]], [poses[i]], [1])
                    room.move([frames[i]], [lie[i]], [-1]), told(room, [lines[i]], [poses[i]], [-1])
            for i in k:
                room.move([frames[i]], [lie[i]], [1])
        except Exception as e:
            went.append(e)
    threads = [threading.Thread(target=goes, args=(range(a, 12, 2),)) for a in (0, 1)]
    [t.start() for t in threads], [t.join() for t in threads]
    fresh = Sums(*CORNERS, SIZE, DEV)
    fresh.move(frames[:12], lie[:12], [1] * 12)
    assert not went and room.unlike(fresh) == 0


def test_the_laser_s_light_empties_what_it_came_through(walk):
    _, lines, poses = walk
    room, share = Sums(*CORNERS, SIZE, DEV), {0.2: [], 0.5: []}
    room.before = 4.0  # 0.3 m are told
    for i in range(0, 24, 2):
        told(room, lines[i:i + 1], poses[i:i + 1], [1])
        for m in share:
            Y, P = lines[i][2], poses[i]
            X = (Y * ((Y[:, 2:] - m) / Y[:, 2:]) - P[:3, 3]) @ P[:3, :3]
            k = torch.floor((torch.tensor(X, device=DEV) - room.low) / SIZE).long()
            assert (room.at(X)[0] == 1).all()
            share[m].append(float((both(room)[tuple(k.T)] != 0).float().mean()))
        told(room, lines[i:i + 1], poses[i:i + 1], [-1])
    assert not any(share[0.5]) and 0.3 < np.mean(share[0.2]) < 0.9, share  # a cell hears a line that goes through its middle: every other one
    assert nothing(room)


def test_the_laser_says_where_and_not_that(walk):
    _, lines, poses = walk
    room = Sums(*CORNERS, SIZE, DEV)
    told(room, lines[:1], poses[:1], [1])
    X = (lines[0][2] - poses[0][:3, 3]) @ poses[0][:3, :3]
    k = tuple(torch.from_numpy(np.floor((X - CORNERS[0]) / SIZE).astype(int)).T.to(DEV))
    assert not all_of(room)[1].any() and not len(room.surface()[0])
    assert (room.far[k].abs() < 0.6).all()  # a cube is 0.4 of a band
    z = lines[0][2][:, 2].mean()
    assert both(room)[k].bitwise_and((1 << LOW) - 1).float().mean() / COUNT < 40 * LOUD * (ONE / laser(z)) ** 2


def off_the_walls(room):
    P = np.abs(room.surface(least=0.5)[0])
    assert len(P) > 1000
    return np.abs(P - [1.5, 1.5, 1.2]).min(1)


def rest(loop, now=np.inf, most=200):
    for n in range(most):
        if not loop.step(now):
            return n
    raise AssertionError("the loop does not come to rest")


def test_the_loop_rests_and_a_wrong_mend_leaves_nothing(walk):
    frames, lines, poses = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    for i in range(0, len(frames), 5):  # as they come
        loop.heard(lines[i:i + 5])
        [loop.put(f) for f in frames[i:i + 5]]
        loop.step(frames[min(i + 4, len(frames) - 1)].t)
    rest(loop)
    n = np.arange(len(frames))
    right = Mend(n, poses, poses)
    loop.aim(right)
    assert rest(loop) == 0 and np.median(off_the_walls(loop.room)) < 0.006
    was, swapped = off_the_walls(loop.room), loop.swapped
    before = loop.room.surface(least=0.5)[0]
    loop.aim(Mend(n, poses, slipped(poses, at=30, deg=2.0, by=(0.06, -0.04, 0.0))))
    assert rest(loop) > 0 and loop.swapped > swapped + 20
    assert np.quantile(off_the_walls(loop.room), 0.9) > np.quantile(was, 0.9) + 0.01
    loop.aim(right)
    rest(loop)
    after = loop.room.surface(least=0.5)[0]
    assert abs(len(after) - len(before)) < 0.005 * len(before) and np.quantile(off_the_walls(loop.room), 0.9) < np.quantile(was, 0.9) + 0.0005
    # and what lies in it is what the loop says that lies in it
    fresh = Sums(*CORNERS, SIZE, DEV)
    k = [i for i, p in enumerate(loop.puts) if p]
    fresh.move([frames[i] for i in k], [loop.puts[i] for i in k], [1] * len(k))
    loop.room, loop.l.loud[:], loop.l.want[:] = fresh, 0, loop.l.lies
    lines_in, room = loop.l.lies.copy(), fresh
    loop._lines()
    assert (loop.l.lies == lines_in).all() and len(room.surface(least=0.5)[0]) == len(after)


def test_a_line_can_be_made_low_and_loud_again(walk):
    frames, lines, _ = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    loop.heard(lines)
    [loop.put(f) for f in frames]
    rest(loop)
    was = both(loop.room)
    loop.trusted(np.where(loop.l.n > 50, 0.0, np.where(loop.l.n > 30, LOUD, QUIET)))  # what is contradicted is out of it, what is vouched for is loud
    assert loop._lines() == (loop.l.n > 30).sum() and (both(loop.room) != was).any() and loop._lines() == 0 and (loop.l.loud == 0).sum() == (loop.l.n > 50).sum()
    loop.trusted(np.full(len(lines), QUIET))
    assert loop._lines() > 0 and (both(loop.room) == was).all()


def test_lines_of_a_part_that_was_joined_late_are_found_by_their_time(walk):
    frames, lines, _ = walk
    rooms = []
    for order in (lines, lines[30:] + lines[:30]):
        loop = Swap(Sums(*CORNERS, SIZE, DEV))
        loop.heard(order[:30]), loop.heard(order[30:])
        [loop.put(f) for f in frames]
        rest(loop)
        rooms.append(loop.room)
    a, b = (room.surface(least=0.5)[0] for room in rooms)
    assert (np.diff(loop.rule.when) >= 0).all() and abs(len(a) - len(b)) < 0.01 * len(a) and np.quantile(off_the_walls(rooms[1]), 0.9) < np.quantile(off_the_walls(rooms[0]), 0.9) + 0.0005


def test_it_is_asked_and_emptied_as_the_other_grid(walk):
    frames, lines, poses = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    loop.heard(lines)
    [loop.put(f) for f in frames]
    rest(loop)
    X = np.concatenate([(a[2] - P[:3, 3]) @ P[:3, :3] for a, P in zip(lines, poses)])[::7]
    far, weight = loop.room.at(X)
    inside, outside = loop.room.at(X * 0.6), loop.room.at(X + 50)
    assert (np.abs(far) < 0.8).mean() > 0.95 and (weight > 0).mean() > 0.95 and (inside[0] > 0.99).mean() > 0.95 and not outside[1].any()
    loop.clear()
    assert nothing(loop.room) and not len(loop.f) and loop.step() == 0


def test_a_line_is_loud_only_where_pictures_of_another_visit_vouch_for_it():
    rng = np.random.default_rng(5)
    X, F_ = rng.uniform(-1, 1, (200, 3)) + [0, 0, 3.0], 535.0
    at = [turned(0.0, by=(0.05 * i, 0.02 * i, 0)) for i in range(4)]
    seen = lambda P: ((Y := X @ P[:3, :3].T + P[:3, 3])[:, :2] / Y[:, 2:])  # noqa: E731
    keys = [Namespace(n=10 * i, t=t, leg=leg, pose=P, q=seen(P)) for i, (t, leg, P) in enumerate(zip((0.0, 1.0, 30.0, 31.0, 60.0), (0, 0, 0, 0, 1), [*at, at[0]]))]
    every, links = (np.arange(200), np.arange(200)), {}
    for a, b in ((0, 2), (0, 3), (1, 2), (1, 3), (3, 4)):
        links[10 * a, 10 * b] = every
    n = [-1, 5, 25, 35, 41]  # before the first, between two that others vouch for, twice, between two maps, after the last
    assert np.allclose(loud(keys, links, F_, Mend(begins=[35]), n), [QUIET, LOUD, LOUD, QUIET, QUIET])
    slip = turned(3.0, (0, 1, 0), (0.07, 0, 0))
    lost = Mend([k.n for k in keys], [k.pose for k in keys], [k.pose if k.t < 10 else k.pose @ slip for k in keys], [35])
    assert (loud(keys, links, F_, lost, n)[1:3] < LOUD / 4).all(), loud(keys, links, F_, lost, n)  # they contradict each other


def test_the_whole_room_is_turned_as_it_is(walk):
    frames, lines, _ = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    loop.heard(lines)
    [loop.put(f) for f in frames]
    rest(loop)
    P, M = loop.room.surface(least=0.5)[0], turned(2.0, by=(0.01, -0.02, 0.01))
    loop.turn(M)
    Q = loop.room.surface(least=0.5)[0]
    back = (Q - M[:3, 3]) @ M[:3, :3]
    off = [np.quantile(np.abs(np.abs(X) - [1.5, 1.5, 1.2]).min(1), 0.9) for X in (P, back, Q)]
    assert off[1] < off[0] + 0.003 < off[2] and abs(len(Q) - len(P)) < 0.15 * len(P), (off, len(P), len(Q))  # a wall that is not along the cubes passes between more of them
    assert (loop.l.loud > 0).all() and np.abs(loop.f.lies[5] @ M - frames[5].pose).max() < 1e-9
    loop.turn(np.linalg.inv(M))
    assert abs(len(loop.room.surface(least=0.5)[0]) - len(P)) < 0.001 * len(P)


def test_a_full_card_spoils_nothing_unless_the_room_was_being_changed(walk):
    frames, lines, _ = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    loop.heard(lines)
    [loop.put(f) for f in frames]
    loop.step(), loop.step()
    was, full = both(loop.room), mock.Mock(side_effect=torch.OutOfMemoryError("for a moment"))
    with mock.patch.object(loop.rule, "right", full), pytest.raises(torch.OutOfMemoryError):
        loop.step()
    assert not loop.half_done and (both(loop.room) == was).all()  # it can go on
    move = loop.room.move

    def half(some, puts, signs):
        move(some[1:], puts[1:], signs[1:])
        raise RuntimeError("in the middle of it")
    with mock.patch.object(loop.room, "move", half), pytest.raises(RuntimeError):
        loop.step()
    assert loop.half_done and not (both(loop.room) == was).all()
    with pytest.raises(RuntimeError):  # nobody knows what is in the room: nothing more is taken out of it
        loop.step()
    with mock.patch.object(loop.room, "lines", full), pytest.raises(torch.OutOfMemoryError):  # and the card is full still
        loop.turn()
    assert loop.half_done
    worth = loop.l.worth.copy()
    loop.turn()
    assert not loop.half_done and (both(loop.room) == was).all() and (loop.l.worth == worth).all()  # as if nothing had been
    rest(loop)
    assert np.median(off_the_walls(loop.room)) < 0.006


def test_specks_go_and_nothing_else():
    room = Sums((0, 0, 0), (1.0, 1.0, 1.0), 0.02, DEV)
    far, x = torch.ones(room.dim), (torch.arange(room.dim[0]) + 0.5) * 0.02
    far[:, :, :8] = ((x[:8] - 0.093) / room.band).clamp(-1, 1)  # a floor
    for i in (20, 21), (45, 46):  # a speck in the air, and one in the corner
        far[i[0]:i[1] + 1, i[0]:i[1] + 1, 30:32] = -0.4
    room.fine.take([np.arange(len(room.fine.row))])  # as if all of it had something in it
    far = far.unfold(0, SIDE, SIDE).unfold(1, SIDE, SIDE).unfold(2, SIDE, SIDE).reshape(-1, CUBES)
    room.fine.parts[0]["both"][room.fine.row] = ((far * BAND).round().long() * (1 << LOW) * COUNT + COUNT).to(DEV)
    room.fine.parts[0]["looked"][room.fine.row] = 5 * COUNT
    floor = room.dim[0] * room.dim[1]
    P = room.surface()[0]
    assert (P[:, 2] < 0.2).sum() == floor and len(P) > floor + 20
    n = room.tidy()
    Q = room.surface()[0]
    assert n == len(P) - floor and len(Q) == floor and Q[:, 2].max() < 0.2


def told_as(far, sure):
    """A room whose cubes say this: `far` of the places of all cubes (nx, ny, nz, 3), m; `sure` as well, a count."""
    room = Sums((0, 0, 0), (0.96, 0.96, 0.96), 0.02, DEV)
    room.fine.take([np.arange(len(room.fine.row))])
    X = torch.stack(torch.meshgrid(*[(torch.arange(n) + 0.5) * 0.02 for n in room.dim], indexing="ij"), -1)
    f, c = (far(X) / room.band).clamp(-1, 1), sure(X).long()
    cut = lambda a: a.unfold(0, SIDE, SIDE).unfold(1, SIDE, SIDE).unfold(2, SIDE, SIDE).reshape(-1, CUBES)  # noqa: E731
    room.fine.parts[0]["both"][room.fine.row] = cut((f * BAND * c).round().long() * (1 << LOW) + c).to(DEV)
    room.fine.parts[0]["looked"][room.fine.row] = 5 * COUNT
    return room


@pytest.mark.parametrize("way", [(0, 0, 1), (0.3, -0.5, 0.8), (1, 1, 1)])
def test_a_ridge_of_the_loud_laser_has_no_steps_any_more_and_the_plane_stays(way):
    n = torch.tensor(way, dtype=torch.float32) / np.linalg.norm(way)
    ridge = lambda X: ((X[..., 0] - 0.5).abs() < 0.011).float()  # noqa: E731  (a line of cubes, five times as loud, that has the surface 3 mm nearer)
    room = told_as(lambda X: (X - 0.48) @ n - 0.003 * ridge(X), lambda X: COUNT * (1 + 4 * ridge(X)))

    def across():
        """How far the surface is off the plane, mm, cube by cube across the ridge."""
        P = room.surface()[0]
        P = P[(np.abs(P - 0.48) < 0.36).all(1)]
        x = np.floor(P[:, 0] / 0.02).astype(int)
        return len(P), np.array([1000 * np.median((P[x == i] - 0.48) @ n.numpy()) for i in range(x.min(), x.max() + 1)])
    (many, was), _, (still, now) = across(), room.ease(), across()
    assert np.abs(np.diff(was)).max() > 1.8 and np.abs(np.diff(now)).max() < 0.6 * np.abs(np.diff(was)).max()
    assert np.abs(now[[0, 1, 2, -3, -2, -1]]).max() < 0.05 and np.abs(now).max() <= np.abs(was).max() and abs(still / many - 1) < 0.04


@pytest.mark.parametrize("steep", [1.0, 1.5, 2.5])
def test_a_wall_seen_at_a_slant_is_not_made_rough(steep):
    """Its distances are told along the light, and grow faster than those to the wall."""
    n = torch.tensor([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    room = told_as(lambda X: steep * ((X - 0.48) @ n), lambda X: torch.full(X.shape[:3], float(COUNT)))
    room.ease()
    P = room.surface()[0]
    off = 1000 * np.abs((P[(np.abs(P - 0.48) < 0.36).all(1)] - 0.48) @ n.numpy())
    assert len(off) > 1000 and np.quantile(off, 0.99) < 0.3


def test_what_is_written_is_written_whole_or_not_at_all():
    with mock.patch.multiple(sums, PIECES=100):
        room = Sums((0, 0, 0), (0.96, 0.96, 0.96), 0.02, DEV)
        room.fine.take([np.arange(len(room.fine.row))])

    class Full(list):
        def __iter__(self):
            yield self[0]
            raise torch.OutOfMemoryError("for a moment")
    q = torch.stack(torch.meshgrid(*[torch.arange(n, device=DEV) for n in room.dim], indexing="ij"), -1).view(-1, 3)
    some, whole = torch.ones(len(q), dtype=torch.long, device=DEV), room.fine.parts
    assert len(whole) > 2
    room.fine.parts = Full(whole)
    with pytest.raises(torch.OutOfMemoryError):
        room.write(q, both=some)
    room.fine.parts = whole
    assert not both(room).any()  # who tries again does not begin on what was half done
    room.write(q, both=some)
    assert (both(room) == 1).all()


def test_what_is_gone_goes_from_the_finished_page_too():
    from skin import Pictures, Skin
    room = told_as(lambda X: X[..., 2] - 0.48, lambda X: torch.full(X.shape[:3], float(COUNT)))
    skin = Skin(room, Pictures((64, 48), (4, 4), 1, DEV))
    skin.finish()
    assert skin.points > 1000
    room.clear()  # and nobody says where something was
    skin.finish()
    assert skin.points == 0


def test_easing_leaves_a_corner_and_a_board_as_they_are():
    def far(X):  # the inside of a room's corner, and a board 4 cm thick across it
        corner = torch.minimum(X[..., 2], X[..., 1]) - 0.2
        board = torch.maximum((X[..., 0] - 0.5).abs() - 0.02, 0.4 - X[..., 2])
        return torch.minimum(corner, board)
    room = told_as(far, lambda X: torch.full(X.shape[:3], float(COUNT)))
    P = room.surface()[0]
    room.ease()
    Q = room.surface()[0]
    off = 1000 * far(torch.from_numpy(Q)).abs().numpy()
    was = 1000 * far(torch.from_numpy(P)).abs().numpy()
    assert abs(len(Q) / len(P) - 1) < 0.03 and np.quantile(off, 0.9) < np.quantile(was, 0.9) + 0.5 and off.max() < was.max() + 5


def test_what_is_told_is_drawn(walk):
    frames, lines, poses = walk
    room, early = Sums(*CORNERS, SIZE, DEV), []
    said = sums._both

    def told(*x):
        early.append(float(room.changed.sum()))
        return said(*x)
    f, o = frames[0], Sums.first(frames[0].depth / METRE, frames[0].sure, 0.01)
    with mock.patch.object(sums, "_both", told):
        room.move([f], [Put(*o, f.pose, 1.0)], [1])
    assert early and not any(early) and room.changed.sum() > 0  # not before it is in the room: what is drawn is not drawn again
    room.changed.zero_()
    n, _, X, P = lines[0]
    room.lines(torch.tensor(np.asarray(X), dtype=torch.float32, device=DEV), torch.zeros(len(X), dtype=torch.long, device=DEV), P[None], [1], np.ones(1))
    assert room.changed.sum() > 0.5 * len(X)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")
def test_a_long_walk_s_points_do_not_fill_the_card():
    from swap import Rule
    r, rng = Rule(DEV), np.random.default_rng(0)
    P = np.eye(4)
    X = np.c_[rng.uniform(-1.5, 1.5, (600_000, 2)), rng.uniform(1, 3, 600_000)].astype(np.float32)
    r.put([(i, i / 10, X[i::200], P) for i in range(200)])
    r.lay(np.tile(P, (200, 1, 1)))
    f = [Frame(i, float(i), np.full((189, 252), 8000, np.uint16), np.full((189, 252), 9, np.uint8), np.zeros((189, 252, 3), np.uint8), np.array([[205.0, 0, 126], [0, 205, 94], [0, 0, 1]]), P, P, np.zeros((0, 2)), 0) for i in range(12)]
    torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
    was = torch.cuda.memory_allocated()
    r._level(r.all, torch.tensor(f[0].K, dtype=torch.float32, device=DEV), torch.eye(4, device=DEV), (189, 252), 6000)
    assert len(r.all) > 400_000 and torch.cuda.max_memory_allocated() - was < 150e6


def test_a_picture_that_nothing_can_be_told_of_is_not_asked_for_ever(walk):
    frames, lines, poses = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    loop.heard(lines)
    right = loop.rule.right

    def some_are_bad(some, P):  # every fourth: the laser's points do not fit its depth at all
        d, off, by = right(some, P)
        return d, torch.where(torch.tensor([f.n % 4 == 0 for f in some], device=off.device), torch.inf, off), by
    with mock.patch.object(loop.rule, "right", some_are_bad):
        [loop.put(f) for f in frames]
        rest(loop)
        assert [i for i, p in enumerate(loop.puts) if p is None] == list(range(0, len(frames), 4)) and loop.waiting() == 0
        loop.aim(Mend(np.arange(len(poses)), poses, [P @ turned(1.0, by=(0.03, 0, 0)) for P in poses]))
        rest(loop)
        assert loop.waiting() == 0 and loop.f.moved.max() <= RESTS


def test_a_way_that_trembles_moves_nothing(walk):
    frames, lines, poses = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    loop.heard(lines)
    [loop.put(f) for f in frames]
    rest(loop)
    swapped, rng = loop.swapped, np.random.default_rng(3)
    for _ in range(5):
        loop.aim(Mend(np.arange(len(poses)), poses, [turned(0.0, by=rng.uniform(-0.2, 0.2, 3) * RESTS) @ P for P in poses]))
        rest(loop)
    assert loop.swapped == swapped


def test_the_skin_can_be_drawn_of_it(walk):
    from skin import Pictures, Skin
    frames, lines, _ = walk
    loop = Swap(Sums(*CORNERS, SIZE, DEV))
    loop.heard(lines)
    [loop.put(f) for f in frames]
    rest(loop)
    skin = Skin(loop.room, Pictures((720, 540), (54, 72), 4, loop.room.device))
    while skin.update(least=0.5):
        pass
    P, C = skin.cloud()
    assert len(P) > 5000 and np.median(np.abs(np.abs(P) - [1.5, 1.5, 1.2]).min(1)) < 0.006 and C.std() > 2
