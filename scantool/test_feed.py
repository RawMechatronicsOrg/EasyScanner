"""What the builder tells of a walk while it goes on (docs/LIVE_FEED.md), asked by two programs at once: python -m pytest scantool"""

import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "viewer")]
from read_feed import DOT, Feed  # noqa: E402
from onphone import OnPhone  # noqa: E402
from test_onphone import Host, rooms  # noqa: E402
from test_places import Cards, Film  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs torch with CUDA")
LENS = {"fx": 330.0, "fy": 330.0, "cx": 239.5, "cy": 179.5, "dist": [0.0] * 5, "width": 480, "height": 360}
WALLS = np.array([1.5, 1.5, 1.2])  # test_places.Box: how far its walls are from its middle


def off(X):
    return np.abs(np.abs(X) - WALLS).min(1)


@cuda
def test_two_programs_that_ask_at_once_both_get_all_of_it():
    import build
    film, cards = Film(LENS), Cards()
    cards.film = film
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    at, over, nows, states, wrong = f"http://127.0.0.1:{port}", threading.Event(), [], [], []

    def follow(feed, pause):
        while not over.is_set():
            try:
                states.append(feed.update())
            except (OSError, http.client.HTTPException) as e:
                wrong.append(e)
            time.sleep(pause)

    def frames():
        n = -1
        while not over.is_set():
            if b := feeds[0].ask(f"/now?after={n}"):
                nows.append(json.loads(b))
                n = nows[-1]["n"]
            time.sleep(0.005)

    with tempfile.TemporaryDirectory() as out, mock.patch.multiple(build, Walk=lambda *_: film, Farm=lambda *_: cards, cards=lambda *_: [], AGAIN_S=0.5):
        a = Namespace(live=None, capture="", way="", walk="", farm="", out=out, rate=30, new=3, pace=1000.0, start=0, until=None, voxel=0.02, low=(-2, -2, -1.6), high=(2, 2, 1.6), pictures=150, no_board=False, firm=False, seen=False)
        b = film.built = build.Build(a)
        assert b.now() is None and json.dumps(b.state())  # nothing has come yet, and it can be asked all the same
        build.serve(b, port)
        feeds = [Feed(at), Feed(at)]
        # and beside them the phone's own screen, by way of the host
        host = Host()
        host.draws[0] = True
        phone = OnPhone(b, host.at)
        phone.start()
        asks = [threading.Thread(target=follow, args=(feeds[0], 0.02)), threading.Thread(target=follow, args=(feeds[1], 0.15)), threading.Thread(target=frames)]
        for t in asks:
            t.start()
        b.run()
        b.log.close()
        over.set()
        for t in asks:
            t.join()
        assert not wrong
        for f in feeds:
            f.update()
            # each has every point that room.bin has, however often a piece was sent again meanwhile
            mine = {k: len(p) for k, (p, _) in f.pieces.items() if len(p)}
            assert mine == {k: len(v) // DOT.itemsize for k, (_, v) in b.skin.pieces.items() if v}
            P = np.concatenate([p for p, _ in f.pieces.values()])
            assert len(P) == b.skin.points and np.quantile(off(P), 0.95) < 0.02
        phone.join(10)
        assert not phone.is_alive()
        phone.follow()
        phone.give()
        got = {k: v for k, v in rooms(host.got)[0].items() if len(v[1])}
        assert set(got) == {k for k, (_, v) in b.skin.pieces.items() if v}
        span = b.where_pieces_lie()["span"]
        X = np.concatenate([np.array(low) + d["at"] * span / 255 for low, d in got.values()])
        assert np.quantile(off(X * [1, -1, -1]), 0.95) < 0.02 and len(X) < 0.3 * b.skin.points, "the same walls, in fewer dots"
        said = {path for path, _ in host.got}
        assert said == {"/room", "/mend", "/cloud"}
        ended = json.loads((Path(out) / "room.json").read_text())
        with pytest.raises(urllib.error.HTTPError):
            feeds[0].ask("/nowhere")
    s = next(s for s in states if s.get("camera") and s["points"] and "drawn_ms" in s)
    assert s["feed"] == build.FEED == ended["feed"] and s["lens"] == LENS and 0 <= s["drawn_ms"] < 60_000
    assert ended["seldom"] == b.skin.seldom() and 0 < len(ended["seldom"]) < 0.3 * len(b.skin.pieces) and set(ended["seldom"]) <= set(b.skin.pieces)
    c = s["card"]
    assert c["own_mb"] > 50 and 0 < c["free_mb"] < c["mb"] and c["own_mb"] + c["free_mb"] <= c["mb"]
    # where the phone was in the room, in the frame of the points, and what the laser's line lay on: the walls. Before the tracker slips it is as true as can be
    early = [j for j in nows if j["sure"] and j["n"] < 55]
    assert len(early) > 5 and len({j["n"] for j in nows}) == len(nows)
    for j in early:
        pose, true = np.array(j["pose"]), np.linalg.inv(film.true[j["n"]])
        assert np.abs(pose[:, 3] - true[:3, 3] * [1, -1, -1]).max() < 0.02 and pose[:, 2] @ (true[:3, 2] * [1, -1, -1]) > 0.999
        assert np.quantile(off(np.array(j["line"])), 0.9) < 0.03 and 60 < len(j["line"]) <= 240
    assert np.linalg.det([r[:3] for r in early[0]["pose"]]) == pytest.approx(1, abs=1e-3)


def test_a_frame_without_a_pose_says_so_and_no_more():
    import build
    b = object.__new__(build.Build)
    b.alone, b.seen = False, (time.monotonic(), Namespace(n=7, t=1.0, sure=False))
    assert b.now(6) | {"age_ms": 0} == {"n": 7, "t": 1.0, "age_ms": 0, "sure": False} and b.now(7) is None
    # on a walk with no board: of a part that has only just begun nobody knows yet where it lies, nor of the first of all
    b.alone, b.leg, b.legs, b.seen = True, 0, [0], (time.monotonic(), Namespace(n=8, t=1.1, sure=True, part=1))
    assert b.now(7)["sure"] is False
    b.legs, b.seen = [], (time.monotonic(), Namespace(n=9, t=1.2, sure=True, part=0))
    assert b.now(8)["sure"] is False


def test_how_unsure_a_pose_is_is_null_where_the_tracker_does_not_say_it():
    import build
    from settle import Mend
    from walk import UNTOLD, Shot
    b = object.__new__(build.Build)
    b.alone, b.mend, b.walk = False, Mend(), Namespace(lens=Namespace(K=np.array([[330.0, 0, 250], [0, 330, 190], [0, 0, 1]])))
    for n, (unsure, told) in enumerate(((1.234, 1.23), (UNTOLD, None), (float("nan"), None)), 1):
        b.seen = time.monotonic(), Shot(n, 0.0, None, np.eye(4), np.zeros((0, 3)), True, unsure=unsure)
        assert b.now(0)["unsure_mm"] == told and json.dumps(b.now(0), allow_nan=False)


def test_a_card_that_does_not_tell_its_memory_costs_no_room():
    import build
    b = object.__new__(build.Build)
    b.room = Namespace(device="cuda:0")
    with mock.patch.object(build.torch.cuda, "mem_get_info", side_effect=RuntimeError("the driver was reset")):
        assert b.card() is None


@cuda
def test_what_was_seen_little_is_told():
    from fuse import Room
    from skin import Pictures, Skin
    room = Room((-1, 0, -1), (1, 2.5, 1), 0.02)
    skin = Skin(room, Pictures((64, 48), (4, 4), 2, room.device))
    K, sure = np.array([[190.0, 0, 94], [0, 190, 126], [0, 0, 1]]), np.full((252, 189), 9)

    def look(times, x):
        pose = np.eye(4)
        pose[:3, :3] = np.diag([-1, 1, -1]) @ [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        pose[:3, 3] = -pose[:3, :3] @ [x, 0.5, 0]
        for _ in range(times):
            room.add(np.full((252, 189), 1.0), sure, np.full((252, 189, 3), 200, np.uint8), K, pose)
    look(3, 0.45)  # three from a metre away on the one side, twenty on the other
    look(20, -0.45)
    skin.finish()
    low, side = np.array(room.corner), 16 * room.size
    x = lambda i: low[0] + (i // (skin.dim[1] * skin.dim[2]) + 0.5) * side  # noqa: E731
    little, all_ = skin.seldom(), [i for i, (_, b) in skin.pieces.items() if b]
    assert little and all(x(i) > 0 for i in little) and {i for i in all_ if x(i) > 0.35} <= set(little) < set(all_)
    room.little = None
    assert skin.seldom() is None

def test_the_builder_says_where_the_way_lies_as_it_tells_the_newest_frame():
    import build
    from settle import Mend
    turn = lambda a, t: np.block([[np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), np.array(t, float)[:, None]], [np.zeros((1, 3)), 1]])  # noqa: E731
    pose, solved = turn(0.7, [0.3, -0.2, 1.5]), turn(0.72, [0.33, -0.21, 1.48])
    b = object.__new__(build.Build)
    b.alone, b.seen, b.walk = False, None, Namespace(lens=Namespace(K=np.eye(3)))
    assert b.where_way_lies() is None
    shot = Namespace(n=9, t=1.0, sure=True, part=0, pose=pose, told=None, line=np.zeros((0, 3)), unsure=2.0)
    b.seen, b.mend = (0.0, shot), Mend([7], [pose], [solved], [])
    P, part, by = b.where_way_lies()
    now = np.array(b.now()["pose"])
    assert part is None and np.allclose(np.linalg.inv(P @ by)[:3], now, atol=2e-5) and np.allclose(now[:, 3], np.linalg.inv(solved)[:3, 3] * [1, -1, -1], atol=1e-4)
    # where the board hangs the room is turned, and the tracker is told where it lies in the frame that the tracker has
    told, W = shot.pose, turn(0.4, [0, 0, 0])[:, [2, 0, 1, 3]]
    shot.told, shot.pose, b.mend = told, told @ W.T, Mend([7], [told @ W.T], [solved @ W.T], [])
    P, part, by = b.where_way_lies()
    assert P is told and np.allclose(np.linalg.inv(P @ by)[:3], b.now()["pose"], atol=2e-5) and np.allclose(by @ np.diag([1, -1, -1, 1]) @ W, np.linalg.inv(pose) @ solved)
    shot.told, shot.pose, b.mend = None, pose, Mend([7], [pose], [solved], [])
    # with no board: a part that has just begun is nobody's yet; one that lies apart lies nowhere; one that is in the room lies as a whole where that has it
    b.alone, b.leg, b.legs, b.inside, shot.part = True, 0, [], frozenset(), 0
    assert b.where_way_lies() is None and not b.now()["sure"]  # not even the first has begun
    b.legs, b.inside, shot.part = [0], frozenset([0]), 1
    assert b.where_way_lies() is None and not b.now()["sure"]
    b.leg, b.legs = 1, [0, 1]
    assert b.where_way_lies()[1:] == (1, None)
    b.inside, b.mend = frozenset([0, 1]), Mend((), (), (), [5], [0, 1], {1: turn(0.1, [1, 2, 3])})
    P, part, by = b.where_way_lies()
    assert part == 1 and np.allclose(by, turn(0.1, [1, 2, 3]) @ np.diag([1, -1, -1, 1])) and np.allclose(np.linalg.inv(P @ by)[:3], b.now()["pose"], atol=2e-5)
    shot.sure = False
    assert b.where_way_lies() is None


def test_the_phones_dots_have_the_directions_of_the_rooms():
    import onphone
    from skin import packed
    v = np.random.default_rng(0).normal(size=(500, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    assert np.abs(onphone.folded(v).astype(int) - packed(torch.tensor(v)).numpy()).max() <= 1 and np.abs(onphone.unpacked(packed(torch.tensor(v)).numpy()) - v).max() < 0.02


def test_how_old_the_newest_picture_is_that_is_drawn_counts_till_all_is_drawn():
    """After the room was put together anew more pieces have changed than are drawn at once: until the last of them is drawn, what is seen is older."""
    import build
    b, left, told = object.__new__(build.Build), [512, 256, 0, 0], []
    b.stopped, b.newest_in, b.drawn = False, 1.0, 0.0

    def update():
        b.newest_in += 1  # meanwhile another picture went in
        told.append(b.drawn)
        b.stopped = len(left) == 1
        return left.pop(0)
    b.skin = Namespace(update=update)
    with mock.patch.object(build.time, "sleep"):
        b.show()
    assert told == [0.0, 0.0, 0.0, 3.0] and b.drawn == 4.0


def test_the_reader_keeps_the_room_while_nobody_answers_for_it():
    feed, says = Feed("nowhere"), [{"out": "a", "version": 3}, {"out": "a"}, {"out": "a", "broken": "it has ended"}, {"out": "a", "version": 3}, {"out": "a", "version": 1}, {"out": "b"}]
    feed.ask = lambda what: json.dumps(says.pop(0)).encode()
    feed.update()
    feed.version, feed.pieces = 3, {1: "points"}
    for _ in range(3):
        feed.update()
        assert feed.version == 3 and feed.pieces == {1: "points"}
    feed.update()  # begun anew
    assert feed.version == 0 and not feed.pieces
    feed.pieces = {1: "points"}
    feed.update()  # another room, of which there is no more than its name yet
    assert feed.out == "b" and not feed.pieces
