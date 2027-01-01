"""The builder with --steady, on the walks made up in test_places.py: no card but one, no film. python -m pytest scantool"""

import gc
import json
import sys
import tempfile
import threading
import time
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_places import Box, Cards, Film, OtherCards, Parts, apart  # noqa: E402
from test_swap import both  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs torch with CUDA")
LENS = {"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}


def walked(film, cards, of=None, **more):
    """(the builder, its room.json) after a walk."""
    import build
    import steady
    gc.collect()  # the builder of the test before, with its room on the card, hangs in a circle with its film
    cards.film = film
    with tempfile.TemporaryDirectory() as out, mock.patch.multiple(build, Walk=lambda *_: film, Farm=lambda *_: cards, cards=lambda *_: [], AGAIN_S=0.5), mock.patch.multiple(steady, WAY_S=0.5, A_SECOND=400, EVERY_S=0.02, BEHIND_MS=1e9):
        a = Namespace(live=None, capture="", way="", walk="", farm="", out=out, rate=30, new=3, pace=1000.0, start=0, until=None, voxel=0.02, low=(-2, -2, -1.6), high=(2, 2, 1.6), pictures=150, no_board=False, firm=True, seen=False, steady="walk")
        a.__dict__.update(more)
        b = film.built = (of or steady.Steady)(a)
        b.run()
        b.log.close()
        assert (Path(out) / "room.ply").stat().st_size > 100_000
        s = json.loads((Path(out) / "room.json").read_text())
        if a.seen:
            import label
            with np.load(Path(out) / "seen.npz") as z:  # an open file keeps Windows from removing the folder
                s["seen"] = label.Left(z, b.room.device), len(z["n"]), len(z["laser"])
        return b, s


def off(X):
    return np.quantile(np.abs(np.abs(X) - [1.5, 1.5, 1.2]).min(1), 0.95)


@cuda
def test_the_room_is_mended_while_the_walk_goes_on():
    film = Film(LENS)
    b, s = walked(film, Cards())
    assert not s.get("broken") and not s.get("unsettled") and s["known_again"] > 10, s
    assert b.skin.room is b.room is b.loop.room and off(b.room.surface()[0]) < 0.02  # one room from the beginning to the end; a cube is 20 mm
    n = np.arange(190)
    c = lambda P: -np.einsum("nji,nj->ni", P[:, :3, :3], P[:, :3, 3])  # noqa: E731
    left = np.linalg.norm(c(b.mend.poses(n, film.poses)) - c(np.array(film.true)), axis=1)
    assert apart(film.poses, film.true) > 0.05 and np.quantile(left, 0.97) < 0.02
    assert s["settled"] > 0.9 * len(b.past.frames) and not b.loop.step(np.inf) and b.loop.swapped > len(b.past.frames)
    P, C = b.skin.cloud()
    assert off(P) < 0.02 and C.std() > 5 and s["steps"]["asked"] > 100 and s["steps"]["moved"] > 10 and b.behind
    assert s["room"]["outside"] == s["room"]["full"] == 0 and 100 < s["room"]["mb"] < 200


@cuda
def test_who_walks_out_of_the_room_is_told_so(capsys):
    b, s = walked(Film(LENS), Cards(), low=(-2, -2, -1.6), high=(0.5, 2, 1.6))
    assert 10 < s["room"]["outside"] < s["settled"] and b.room.surface()[0][:, 0].max() < 0.7 and not s.get("broken"), s
    assert capsys is None or capsys.readouterr().out.count("lies outside the room") == 1


def bare():
    """A builder in the middle of a walk without a board, of which two legs were seen: only the first is in the room."""
    from collections import deque

    import steady
    from settle import Frame, Mend, Past
    from sums import Sums
    from swap import Swap
    from test_places import looking
    b, dev = steady.Steady.__new__(steady.Steady), "cuda:0" if torch.cuda.is_available() else "cpu"
    K, box, at = np.array([[107.0, 0, 72], [0, 107, 54], [0, 0, 1]]), Box(), [looking([0, 0, 0], [np.cos(x), np.sin(x), 0]) for x in np.linspace(0, 1, 12)]
    b.room, turned_to = Sums((-1.8, -1.8, -1.5), (1.8, 1.8, 1.5), 0.03, dev), []

    def turn_to(room, before=lambda: None):
        assert not b.grid.locked()  # it waits for what is being drawn: the live path is not to wait with it
        before()
        turned_to.append(room)
    b.skin, b.a = Namespace(turn_to=turn_to, pictures=Namespace(n=[], move=lambda *_: None)), Namespace(low=(-1.8, -1.8, -1.5), high=(1.8, 1.8, 1.5), voxel=0.03)
    b.places = Namespace(keys=[], links={}, focal=214.0, wanted=False, known=0, firm=True)
    b.__dict__.update(alone=True, stats={"t": 0.0}, good={0: 6, 1: 6}, begins=[6], legs=[0, 1], inside=frozenset([0]), coming=None, next=None, past=Past(), loop=Swap(b.room), waits=([], []), taken=[0, 0], said=None, steps=[], arrived={}, done_with=12, was=0.0,
                      grid=threading.Lock(), spoiled=False, turned=None, beside=None, behind=deque(), may=0.0, held=[], turned_to=turned_to)
    b.mend = b.loop.mend = Mend(begins=b.begins, legs=b.legs)
    b.tidy = lambda: None  # after that the room is not what the loop says is in it
    for n, P in enumerate(at):
        d = box.seen(P, 144, 108, K)[1]
        b.past.frames.append(Frame(n, n / 5, (d * 4000).round().astype(np.uint16), np.full(d.shape, 9, np.uint8), np.full((*d.shape, 3), 99, np.uint8), K, P, np.eye(4), np.zeros((0, 2)), 0))
        u = np.arange(144)
        b.past.lines.append((n, n / 5, np.c_[(u - 72) / 107, np.full(144, (10 + 7 * n - 54) / 107), np.ones(144)].astype(np.float32) * d[10 + 7 * n][:, None].astype(np.float32), P))
    return b


def in_the_room(b):
    """How many cubes of the room are not as what the loop and the live path say is in it."""
    from sums import Sums
    gc.collect()  # rooms of before hang in a circle with themselves
    fresh, r = Sums(b.a.low, b.a.high, b.a.voxel, b.room.device), b.loop.l
    for f, p in [*((f, p) for f, p in zip(b.loop.frames, b.loop.puts) if p), *((f, b.arrived[f.n]) for f in b.past.frames if f.n in b.arrived)]:
        fresh.move([f], [p], [1])
    for i in np.flatnonzero(r.loud > 0):
        X = b.loop.rule.X[r.first[i]:r.first[i] + r.many[i]]
        fresh.lines(X, torch.zeros(len(X), dtype=torch.long, device=X.device), r.lies[i][None], [1], r.loud[i][None])
    assert fresh.fine.full == -np.inf, "the card has no space for a second room: nothing can be said"
    return fresh.unlike(b.room)


def begun(**more):
    b = bare()
    b.__dict__.update(more)
    b.listen, b.late = lambda: None, lambda: False
    b.hand_over()
    b.rest()
    return b


def breaks(b, kind, whole=1):
    """The room that breaks off after so many of the pictures it is given."""
    move = b.room.move

    def half(frames, puts, signs):
        move(frames[:whole], puts[:whole], signs[:whole])
        raise kind("in the middle of it")
    return mock.patch.object(b.room, "move", half)


GOOD = {"no_surface_within_0.3_m": 0.0, "p90_mm": 5.0}


@pytest.mark.parametrize("told, takes", [(GOOD, True), ({}, False)])
def test_a_longer_room_found_at_the_end_takes_the_place_of_the_other_only_when_it_is_there(told, takes):
    import steady
    b = begun()
    assert b.loop.f.n.tolist() == list(range(6)) and [f.n for f in b.waits[0]] == list(range(6, 12)) and len(b.loop.l) == 6
    room, was = b.room, both(b.room)
    b.known, b.judge = lambda: (b.mend, frozenset([1]), None), lambda *_: GOOD if (both(b.room) == was).all() else told
    with mock.patch.object(steady, "END_S", -1.0):  # however little time there is
        b.settle()
    assert b.room is room and (both(room) == was).all() == (not takes) and b.inside == frozenset([1 if takes else 0]) and in_the_room(b) == 0  # and no second one on the card
    if takes:
        assert b.turned_to == [b.room] and sorted(b.loop.f.n.tolist()) == list(range(6, 12)) and all(b.loop.puts)
    else:
        assert "worse" in b.stats["unsettled"]


def solved(b, by):
    """What places.solve would give, had it all of the way elsewhere as a whole."""
    f = b.past.frames[:6]
    told = np.array([x.pose for x in f])
    return np.arange(6), told, told @ by


def test_a_card_that_is_full_for_a_moment_at_the_end_is_waited_for():
    import steady
    b, full = begun(judge=lambda *_: GOOD), [1]
    b.known, move = lambda: (b.mend, frozenset([1]), None), b.room.move

    def once(frames, puts, signs):
        if full:
            move(frames[:full.pop()], puts[:1], signs[:1])
            raise torch.OutOfMemoryError("for a moment")
        move(frames, puts, signs)
    with mock.patch.object(b.room, "move", once), mock.patch.object(steady.time, "sleep"):
        b.settle()
    assert not full and not b.stats.get("fell_back") and b.inside == frozenset([1]) and all(b.loop.puts) and in_the_room(b) == 0


def test_a_room_that_cannot_be_put_together_anew_comes_back():
    import build
    b = begun(judge=lambda *_: GOOD)
    was, no = both(b.room), mock.Mock(side_effect=TimeoutError)
    b.known = lambda: (b.mend, frozenset([1]), None)
    with mock.patch.object(build, "again", no), breaks(b, torch.OutOfMemoryError), pytest.raises(TimeoutError):
        b.settle()
    assert (both(b.room) == was).all() and b.inside == frozenset([0]) and b.stats["fell_back"] and in_the_room(b) == 0


@pytest.mark.parametrize("breaks_off", [False, True])
def test_a_room_that_is_turned_at_the_end_is_not_lost(breaks_off):
    from test_places import turned
    b = begun(judge=lambda *_: GOOD)
    b.inside = frozenset([0])
    got, was = solved(b, turned(3.0, by=(0.2, 0, 0))), both(b.room)
    b.places = Namespace(keys=[Namespace(n=i, t=float(i), leg=0, doubt=0.1 * i, q=None) for i in range(6)], links={}, focal=214.0, known=3, firm=True, alone=True, by_board=lambda keys: [], take=lambda wait: [], link=lambda *_: None, seek=lambda *_: None, solve=lambda *_: got)
    b.unlinked, b.unseen, b.meets, b.gather = [], [], lambda *_: None, lambda *x: x
    turn, before = b.loop.turn, b.mend

    def full(M):
        with breaks(b, torch.OutOfMemoryError):
            turn(M)
    with mock.patch.object(b.loop, "turn", full if breaks_off else turn):
        b.settle()
    assert b.stats["mended_mm"][-1] < 1  # the solve leaves open where all of it stands: nothing is moved for that
    if breaks_off:
        assert (both(b.room) == was).all() and "turned" not in b.stats and np.allclose(b.mend.pose(0, got[1][0]), before.pose(0, got[1][0]), atol=1e-6)
    else:
        assert abs(b.stats["turned"]["deg"] - 3) < 0.1 and in_the_room(b) == 0 and np.allclose(b.mend.pose(0, got[1][0]), got[2][0], atol=1e-6)


@pytest.mark.parametrize("kind", [torch.OutOfMemoryError, RuntimeError])
def test_a_step_that_breaks_off_does_not_spoil_or_empty_the_room(kind):
    from settle import Mend
    from test_places import turned
    b = begun()
    b.past.frames = b.past.frames[:6]
    f = b.past.frames[5]
    b.arrived[f.n] = b.loop.puts[5]  # as if the loop had not been told of this one yet
    b.taken[0], b.done_with = 5, 5
    for k in ("frames", "puts"):
        getattr(b.loop, k).pop()
    b.loop.f.n_rows -= 1
    assert in_the_room(b) == 0
    told = np.array([x.pose for x in b.past.frames])
    b.aim(Mend(np.arange(6), told, told @ turned(2.0, by=(0.05, 0, 0)), b.begins, b.legs))
    with breaks(b, kind):
        try:
            b.work()
        except RuntimeError:
            pass
    assert in_the_room(b) > 0
    b.done_with, b.may, b.was = 5, 0.0, time.monotonic()  # no time to work a depth out anew
    b.work()
    assert in_the_room(b) == 0 and sum(p is not None for p in b.loop.puts) == 5 and len(b.arrived) == 1
    b.done_with = 6
    b.work()
    b.rest()
    assert in_the_room(b) == 0 and b.loop.waiting() == 0


@pytest.mark.parametrize("kind", [torch.OutOfMemoryError, RuntimeError])
def test_a_picture_that_does_not_go_in_as_it_comes_goes_in_later(kind):
    b = begun()
    f, b.past.frames = b.past.frames[5], b.past.frames[:6]
    b.begin()
    b.done_with = 5
    b.hand_over()
    b.rest()
    x = (f.depth / 4000, 0.01), f.pose, np.zeros(f.depth.shape, bool)
    with breaks(b, kind, 1):
        try:
            b.into(f, *x)
        except torch.OutOfMemoryError:  # build.fuse takes that one
            pass
    assert b.spoiled and not b.arrived
    b.done_with = 6
    b.work()
    b.rest()
    assert b.loop.f.n.tolist() == list(range(6)) and all(b.loop.puts) and in_the_room(b) == 0


def test_a_room_that_began_anew_is_soon_full_again_and_not_taken_half_empty():
    import steady
    b = begun()
    b.begin()
    b.may, b.was = 0.0, time.monotonic()
    with mock.patch.multiple(steady, AT_ONCE=3):
        b.work()
        assert sum(p is not None for p in b.loop.puts) == 3  # more than its share while so much is missing
    b.rest(end=-1.0)
    assert sum(p is not None for p in b.loop.puts) == 6 and in_the_room(b) == 0


def test_a_picture_goes_into_the_room_that_is_there_when_it_goes_in():
    from settle import Mend
    from test_places import turned
    b = begun()
    f = b.past.frames[-1]
    x = (f.depth / 4000, 0.01), f.pose, np.zeros(f.depth.shape, bool)
    was = both(b.room)
    b.into(f, *x)  # its leg is in the room no longer
    assert not b.arrived and (both(b.room) == was).all()
    b.inside, told = frozenset([0, 1]), np.array([x.pose for x in b.past.frames])
    b.mend = Mend(np.arange(12), told, told @ turned(2.0, by=(0.05, 0, 0)), b.begins, b.legs)
    b.into(f, *x)
    assert np.allclose(b.arrived[f.n].pose, b.mend.pose(f.n, f.pose))  # by the way that holds now


def test_legs_that_come_in_are_not_forgotten_where_it_breaks_off():
    from build import Coming
    b = begun()
    b.coming = Coming(b.mend, frozenset([0, 1]), False, None)
    with mock.patch.object(b.loop, "aim", side_effect=torch.OutOfMemoryError("for a moment")):
        b.work()
    assert b.coming
    b.bring()
    b.rest()
    assert not b.coming and b.inside == frozenset([0, 1]) and sorted(b.loop.f.n.tolist()) == list(range(12))


def test_places_may_be_found_while_it_is_asked_what_is_tied():
    from ties import tied
    places, over, wrong = Namespace(keys=[Namespace(n=i, t=float(i)) for i in range(5)], links={(i, i + 1): None for i in range(60_000)}, focal=100.0), threading.Event(), 0

    def finds():
        i = 10**6
        while not over.is_set():
            places.links[i, i], i = None, i + 1
            time.sleep(0)
    t = threading.Thread(target=finds, daemon=True)
    t.start()
    try:
        for _ in range(20):
            tied(places, None)
    finally:
        over.set()
        t.join()


def test_a_way_that_strays_further_than_the_tracker_may_is_not_believed():
    from places import Places
    from test_places import K, turned
    from ties import believed
    X, told = np.random.default_rng(3).uniform(-1.2, 1.2, (300, 3)) + [0, 0, 3.0], np.array([turned(0.0, by=(0.02 * i, 0.01 * i, 0)) for i in range(30)])
    seen = lambda P: ((Y := X @ P[:3, :3].T + P[:3, 3])[:, :2] / Y[:, 2:])  # noqa: E731
    every, slip = (np.arange(300), np.arange(300)), turned(4.0, (0, 1, 0), (0.12, 0, 0))

    def asked(new, true, again, leg=lambda i: 0, alone=False):
        p = Places(K, "cpu", alone, firm=True)
        p.keys = [Namespace(n=10 * i, t=2.0 * i, leg=leg(i), doubt=0.5 * i, q=seen(P), pose=told[i]) for i, P in enumerate(true)]
        p.links = {(10 * a, 10 * b): every for a, b in [*((i, i + 1) for i in range(29) if i != 19), *again]}
        return believed(p, (10 * np.arange(30), told, np.array(new)))
    strays = [P if i < 20 else P @ slip for i, P in enumerate(told)]
    assert asked(told, told, []).all()
    assert asked(strays, told, [(2, 22), (3, 23)]).tolist() == [True] * 20 + [False] * 10  # what is known again says otherwise
    assert asked(strays, strays, []).tolist() == [True] * 20 + [False] * 10  # nobody says anything
    assert asked(strays, strays, [(2, 22), (2, 23)]).tolist() == [True] * 20 + [False] * 10  # one picture alone may be of another place that looks like it
    assert asked(strays, strays, [(2, 22), (3, 23)]).all()  # the tracker did slip there
    back = [P if i < 12 or i >= 20 else P @ slip for i, P in enumerate(told)]
    assert asked(back, told, [(2, 22), (3, 23)]).tolist() == [True] * 12 + [False] * 8 + [True] * 10  # a part between
    bends = [P @ turned(0.4 * k, (0, 1, 0), (0.03 * k, 0, 0)) for i, P in enumerate(told) for k in [min(max(i - 19, 0), 6)]]
    k = asked(bends, told, [])
    assert k[:14].all() and not k[20:].any()
    assert asked(strays, strays, [], leg=lambda i: i >= 20, alone=True).all()  # a map that was laid by what is seen in it: what it is off the one before is no slip
    # with a board a map lies where that has it, or where it is known again, whatever became of the one before
    anew = lambda i: int(i >= 12) + int(i >= 20)  # noqa: E731
    assert asked(told, told, [], leg=anew).all()
    assert asked(strays, strays, [], leg=anew).tolist() == [True] * 20 + [False] * 10
    assert asked(strays, strays, [(2, 22), (3, 23)], leg=anew).all()
    wrong = [P if i < 15 or i >= 20 else P @ slip for i, P in enumerate(told)]
    assert asked(wrong, told, [], leg=anew).tolist() == [True] * 15 + [False] * 5 + [True] * 10
    wrong = [P if i < 23 else P @ slip for i, P in enumerate(told)]  # soon after the map began, where the board still has a say
    assert asked(wrong, told, [], leg=anew).tolist() == [True] * 23 + [False] * 7
    wrong = [P if i >= 4 else P @ slip for i, P in enumerate(told)]  # the first map did not last, and the way hangs on the next
    assert asked(wrong, told, [], leg=lambda i: int(i >= 4)).tolist() == [False] * 4 + [True] * 26


@pytest.mark.parametrize("firm", [False, True])
def test_only_with_firm_a_way_is_held_back(firm):
    import build
    from test_places import turned
    b = build.Build.__new__(build.Build)
    told = np.array([turned(0.0, by=(0.02 * i, 0, 0)) for i in range(30)])
    strays = np.array([P if i < 20 else P @ turned(4.0, (0, 1, 0), (0.12, 0, 0)) for i, P in enumerate(told)])
    got = np.arange(30), told, strays
    b.stats = {"t": 60.0}
    b.places = Namespace(keys=[Namespace(n=i, t=2.0 * i, leg=0, doubt=0.5 * i, q=None) for i in range(30)], links={}, focal=535.0, firm=firm, alone=True, by_board=lambda keys: [], solve=lambda *_: got)
    n, _, new = b.solved(None, None)
    assert len(n) == len(new) == (20 if firm else 30) and b.stats.get("refused") == ({"ways": 1, "pictures": 10} if firm else None)
    b.places.solve = lambda *_: None
    assert b.solved(None, None) is None


def test_a_room_with_nothing_to_be_asked_is_no_better():
    from build import poorer
    assert poorer({}, GOOD) and poorer(None, GOOD) and poorer({}, GOOD, same=False) and not poorer(GOOD, GOOD) and not poorer({}, {}) and not poorer(GOOD, None)
    assert poorer({**GOOD, "p90_mm": 7.0}, GOOD) and not poorer({**GOOD, "p90_mm": 7.0}, GOOD, same=False)


def test_what_is_drawn_already_is_drawn_anew_when_the_room_begins_anew():
    b = bare()
    b.hand_over()
    b.rest()
    was = both(b.room)
    b.begin()
    assert b.turned_to == [b.room] and not both(b.room).any()
    b.hand_over()
    b.rest()
    assert ((both(b.room) != was).float().mean() < 1e-3) and len(b.loop.f) == 6


@cuda
def test_at_the_end_only_the_room_is_put_together_as_sums():
    import steady
    from sums import Sums
    film = Film(LENS)
    b, s = walked(film, Cards(), steady="end", of=steady.AtTheEnd)
    assert isinstance(b.room, Sums) and b.skin.room is b.room and s["specks"] is not None and s["known_again"] > 10 and not s.get("unsettled") and not s.get("fell_back") and off(b.room.surface()[0]) < 0.02, s
    assert s["room"]["full"] == 0 and s["room"]["mb"] > 0


@cuda
def test_at_the_end_a_room_with_holes_does_not_take_the_place_of_a_whole_one():
    import steady
    from fuse import Room
    of_sums = steady.AtTheEnd.of_sums

    def full(self, *x):
        loop, depths = of_sums(self, *x)
        loop.f.lacks[3] = True  # the card had no space for all of one picture
        return loop, depths
    with mock.patch.object(steady.AtTheEnd, "of_sums", full):
        b, s = walked(Film(LENS), Cards(), steady="end", of=steady.AtTheEnd)
    assert s["fell_back"] and isinstance(b.room, Room) and off(b.room.surface()[0]) < 0.02, s


@cuda
def test_what_stands_in_the_room_can_be_looked_for_later():
    b, s = walked(Film(LENS), Cards(), seen=True)
    room, pictures, points = s["seen"]
    assert (room.far[:] - b.room.far[:]).abs().max() < 1e-3 and (room.weight[:] - b.room.weight[:]).abs().max() <= 1e-3 * b.room.weight[:].max()
    assert pictures > 5 and points > 1000 and off(room.surface()[0]) < 0.02


@cuda
def test_a_loop_that_does_not_finish_is_given_up_for_what_build_py_does():
    import steady
    from fuse import Room
    no = mock.Mock(side_effect=TimeoutError)
    for of, how in ((steady.Steady, {"rest": no, "of_sums": no}), (steady.AtTheEnd, {"of_sums": no})):
        with mock.patch.multiple(of, **how):
            b, s = walked(Film(LENS), Cards(), of=of)
        assert s["fell_back"] and isinstance(b.room, Room) and b.skin.room is b.room and off(b.room.surface()[0]) < 0.02 and s["settled"] > 0.9 * len(b.past.frames), s


@cuda
def test_a_room_that_is_not_quite_finished_in_time_is_taken_as_it_is():
    import steady
    from sums import Sums
    with mock.patch.multiple(steady, END_S=-1.0):
        b, s = walked(Film(LENS), Cards())
    assert s["left"]["of"] == len(b.past.frames) and not s.get("fell_back") and isinstance(b.room, Sums) and s["settled"] > 0.9 * len(b.past.frames), s


@cuda
def test_the_room_that_was_seen_stays_where_nothing_else_can_be_made():
    import build
    import steady
    from sums import Sums
    full = mock.Mock(side_effect=torch.OutOfMemoryError("for good"))
    with mock.patch.multiple(steady.Steady, rest=full, of_sums=full), mock.patch.object(build, "again", full):
        b, s = walked(Film(LENS), Cards())
    assert s["fell_back"] and "for good" in s["unsettled"] and isinstance(b.room, Sums) and b.skin.room is b.room and s["judged"]["median_mm"] < 20, s


@cuda
def test_what_lies_apart_waits():
    film, cards = Parts(LENS), OtherCards()
    cards.boxes = Box(), Box(7)
    b, s = walked(film, cards, no_board=True)
    X, then = film.before
    assert off(X) < 0.02 and then["apart"] and then["stretches"] == {"joined": 1, "apart": 1}  # nothing of what is held back is in the room
    assert not film.after["apart"] and film.after["stretches"] == {"joined": 2, "apart": 0} and not s.get("broken") and not s.get("unsettled"), (film.after["stretches"], s)
    assert off(b.room.surface()[0]) < 0.02 and len(b.room.surface()[0]) > 1.3 * len(X)
    assert s["left_out"]["stretches"] == 1 and s["stretches"] == {"joined": 2, "apart": 1}, s
