"""The tape of a feed, and the reader in docs/LIVE_FEED.md: python -m pytest viewer"""

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tape  # noqa: E402
from read_feed import Feed  # noqa: E402


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    file = tmp_path_factory.mktemp("tape") / "made.tape"
    tape.main(["make", str(file), "--seconds", "6", "--step", "0.02"])
    return file


@pytest.fixture
def playing(made):
    p = tape.Player(made, pace=4.0)
    s = tape.serve(p, 0, tape.ROOM)
    yield f"http://127.0.0.1:{s.server_port}/room"
    s.shutdown()
    s.server_close()


def finished(feed, limit=20):
    end = time.monotonic() + limit
    while "size_mm" not in (s := feed.update()):
        assert time.monotonic() < end
        time.sleep(0.05)
    return s


def places(feed):
    return np.concatenate([p for p, _ in feed.pieces.values()])


def test_the_reader_gets_the_room_that_was_made(playing):
    feed = Feed(playing)
    first = feed.update()
    assert first["feed"] == 1 and not first["over"]
    s = finished(feed)
    P = places(feed)
    assert len(P) == s["points"] and np.abs(P.max(0) - P.min(0) - tape.SIZE).max() < 0.001 and P[:, 2].min() == pytest.approx(0, abs=0.001)  # z up, the floor at 0
    assert len(P) * 0.02**2 == pytest.approx(tape.area(), rel=0.01)  # a point for each column of the surface
    C = np.concatenate([c for _, c in feed.pieces.values()])
    assert C[P[:, 2] < 0.001].mean(0) == pytest.approx([108, 83, 59], abs=2)  # the floor's


def test_who_comes_late_and_who_asks_seldom_get_all_of_it(playing):
    early, late, got = Feed(playing), Feed(playing), []
    t = threading.Thread(target=lambda: got.append(finished(early)))
    t.start()
    time.sleep(1.0)
    late.update()
    t.join()
    late.update()
    assert np.array_equal(np.sort(places(early), 0), np.sort(places(late), 0)) and late.pieces.keys() == early.pieces.keys()


def test_the_newest_frame_comes_once(playing):
    ask = lambda n: urllib.request.urlopen(f"{playing}/now?after={n}").read()  # noqa: E731
    end = time.monotonic() + 5
    while not (b := ask(0)) and time.monotonic() < end:
        time.sleep(0.02)
    j = json.loads(b)
    pose = np.array(j["pose"])
    assert pose.shape == (3, 4) and np.allclose(pose[:, :3].T @ pose[:, :3], np.eye(3), atol=1e-4) and np.linalg.det(pose[:, :3]) == pytest.approx(1, abs=1e-3)
    assert not ask(j["n"] + 1000)
    X = np.array(j["line"])
    assert np.min([np.abs(np.abs(X[:, 0]) - 2), np.abs(np.abs(X[:, 1]) - 1.5), np.abs(X[:, 2]), np.abs(X[:, 2] - 2.5)], 0).max() < 0.002  # it lies on the walls


def test_what_is_recorded_is_what_was_told(playing, tmp_path):
    file = tmp_path / "again.tape"
    tape.main(["record", str(file), "--room", playing, "--host", "http://127.0.0.1:9", "--pictures", "0"])
    p = tape.Player(file, pace=1000.0)
    s = tape.serve(p, 0, tape.ROOM)
    try:
        one, two = Feed(playing), Feed(f"http://127.0.0.1:{s.server_port}")  # the builder's address does as well as the guide's
        a, b = finished(one), finished(two)
    finally:
        s.shutdown()
        s.server_close()
    assert a["points"] == b["points"] and np.array_equal(np.sort(places(one), 0), np.sort(places(two), 0))


def test_nobody_but_this_pc_is_answered(playing):
    r = urllib.request.Request(playing + "/state", headers={"Host": "example.com"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(r)
    assert e.value.code == 403


def test_the_reader_in_the_contract_is_the_one_that_is_tested():
    text = (HERE.parent / "docs" / "LIVE_FEED.md").read_text(encoding="utf8")
    assert (HERE / "read_feed.py").read_text(encoding="utf8").strip() in text
