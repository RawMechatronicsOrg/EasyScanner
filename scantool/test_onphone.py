"""What the phone's own screen gets of a room: python -m pytest scantool"""

import json
import struct
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import onphone  # noqa: E402
from skin import KIND, packed  # noqa: E402

GRID = {"low": [-2.0, -2.0, -1.0], "pieces": [16, 16, 10], "side": 0.24, "cube": 0.015, "span": 0.27, "step": 0.005}


def piece(X, N, number):
    """Points X (n, 3), m, z down, as the room has them in its piece `number`."""
    _, ny, nz = GRID["pieces"]
    low = np.array(GRID["low"]) + np.array([number // (ny * nz), number // nz % ny, number % nz]) * GRID["side"] - GRID["cube"]
    r = np.zeros(len(X), KIND)
    r["p"], r["n"], r["c"] = ((X - low) / GRID["span"] * 65535).round().clip(0, 65535), packed(torch.tensor(N, dtype=torch.float32)).numpy(), (200, 100, 50)
    return r


def wall(number):
    """5 mm apart, across the piece at x = its middle, seen from the side of the lower x."""
    _, ny, nz = GRID["pieces"]
    at = np.array(GRID["low"]) + np.array([number // (ny * nz), number // nz % ny, number % nz]) * GRID["side"]
    y, z = np.meshgrid(np.arange(48) * 0.005 + 0.0025, np.arange(48) * 0.005 + 0.0025)
    X = np.c_[np.full(y.size, 0.12), y.ravel(), z.ravel()] + at
    return X, piece(X, np.tile([-1.0, 0, 0.2], (len(X), 1)) / np.hypot(1, 0.2), number)


class Host:
    """Takes what is given to it."""

    def __init__(self, knows=("/cloud", "/room", "/mend")):
        self.got, self.draws = got, draws = [], [False]

        class Take(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                got.append((self.path, body))
                self.send_response(200 if self.path in knows else 404)
                said = json.dumps({"draws": draws[0]}).encode()
                self.send_header("Content-Length", str(len(said)))
                self.end_headers()
                self.wfile.write(said)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Take)
        self.at = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


class Skin:
    def __init__(self):
        self.version, self.told, self.little = 0, [], None

    def put(self, number, points):
        self.version += 1
        self.told.append((self.version, number, points.tobytes()))

    def since(self, version, most=6_000_000):
        new = [t for t in self.told if t[0] > version][:2]  # a few at a time, as it does
        return new[-1][0] if new else version, b"".join(np.array([i, len(b) // 12], "<i4").tobytes() + b for _, i, b in new)

    def seldom(self):
        return self.little


LENS = {"width": 1440, "height": 1080, "fx": 1100.0, "fy": 1100.0, "cx": 719.5, "cy": 539.5, "dist": [0.1, 0, 0, 0, 0]}


def built(skin, now=None, lying=None):
    return SimpleNamespace(skin=skin, grid=lambda: GRID, now=lambda: now, lying=lambda: lying, stopped=False, walk=SimpleNamespace(told={"lens": LENS}))


def test_a_piece_is_thinned_and_lies_where_it_did():
    X, r = wall(1234)
    d = onphone.thin(r, GRID["span"])
    p = onphone.OnPhone(built(s := Skin()), "http://127.0.0.1:1")
    s.put(1234, r)
    assert p.follow() == [1234]
    low, same = p.pieces[1234]
    assert (same == d).all() and 130 < len(d) < 200 and d.itemsize == 8
    Y = low + d["at"] * GRID["span"] / 255
    # z up now, as docs/LIVE_FEED.md has the room
    assert np.abs(Y[:, 0] - X[0, 0]).max() < 0.0015
    a, b = X * [1, -1, -1], Y
    assert np.abs(b.min(0) - a.min(0)).max() < 0.011 and np.abs(b.max(0) - a.max(0)).max() < 0.011
    n = onphone.unpacked(d["n"])
    assert np.allclose(n, np.array([-1, 0, -0.2]) / np.hypot(1, 0.2), atol=0.02)
    assert (d["c"] == (200 >> 3 << 11 | 100 >> 2 << 5 | 50 >> 3)).all() and (d["seen"] == 255).all()
    # directions of all kinds come through the folding
    v = np.random.default_rng(0).normal(size=(500, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    assert np.abs(onphone.unpacked(onphone.folded(v)) - v).max() < 0.02 and np.abs(onphone.folded(v).astype(int) - packed(torch.tensor(v)).numpy()).max() <= 1
    # a piece that is empty after all is gone
    s.put(1234, r[:0])
    assert p.follow() == [1234] and not p.pieces


def test_the_map_has_few_enough_dots_and_says_where_the_phone_is():
    host, skin = Host(), Skin()
    for i in range(60, 160):
        skin.put(i * 10, wall(i * 10)[1])
    skin.little = [600, 610]
    now = {"n": 5, "sure": True, "pose": [[0.0, 0.0, 1.0, 1.0], [-1.0, 0.0, 0.0, 2.0], [0.0, -1.0, 0.0, 1.5]]}  # looks along x
    p = onphone.OnPhone(built(skin, now), host.at)
    p.follow()
    p.map()
    path, body = host.got.pop()
    d = np.frombuffer(body, "<f4").reshape(-1, 4)
    assert path == "/cloud" and 1000 < len(d) <= onphone.MOST and np.isfinite(d).all()
    X = np.concatenate([low + q["at"] * GRID["span"] / 255 for low, q in p.pieces.values()]) * 1000
    room, phone = d[d[:, 3] != onphone.HERE], d[d[:, 3] == onphone.HERE]
    assert np.abs(room[:, :3].min(0) - X.min(0)).max() < 1000 * p.step and np.abs(room[:, :3].max(0) - X.max(0)).max() < 1000 * p.step
    assert (room[:, 3] == onphone.SELDOM).any() and (room[:, 3] == onphone.GOOD).mean() > 0.9
    assert np.allclose(phone[0, :3], [1000, 2000, 1500]) and np.allclose(phone[:, 0].max(), 1500)
    # a ceiling is not in it: it would hide the room
    X = wall(1000)[0]
    skin.put(1005, piece(wall(1005)[0], np.tile([0.0, 0, 1], (len(X), 1)), 1005))
    p.follow()
    p.map()
    assert not host.got and 1005 in p.pieces
    # nothing new, nothing sent; a larger room is told more coarsely, never in more dots
    p.map()
    assert not host.got
    for i in range(160, 256):
        skin.put(i * 10 + 5, wall(i * 10 + 5)[1])
    was = p.step
    p.follow()
    p.map()
    assert len(host.got) == 1 and len(host.got[0][1]) <= 16 * onphone.MOST and p.step >= was
    # and where the phone is not known the room is told all the same
    p.build.now = lambda: {"n": 6, "sure": False}
    p.map()
    assert (np.frombuffer(host.got[-1][1], "<f4").reshape(-1, 4)[:, 3] != onphone.HERE).all()


@pytest.mark.parametrize("knows", [True, False])
def test_the_host_may_be_older_or_gone(knows, capsys):
    host, skin = Host() if knows else Host(()), Skin()
    skin.put(1234, wall(1234)[1])
    b = built(skin)
    p = onphone.OnPhone(b, host.at)
    p.start()
    p.join(0.5)
    if knows:
        assert p.is_alive() and [path for path, _ in host.got] == ["/cloud"]
        host.server.shutdown()
        host.server.server_close()
        b.stopped = True
        p.join(3)
        assert not p.is_alive() and "Traceback" not in capsys.readouterr().err
    else:
        assert not p.is_alive() and "nothing of the room" in capsys.readouterr().out


def rooms(got):
    """The pieces of all /room bodies as the host reads them: {number: (low, dots)}, and the head of the last."""
    out, head = {}, None
    for path, b in got:
        if path != "/room":
            continue
        *head, k = struct.unpack_from("<IffI", b)
        i = 16
        for _ in range(k):
            number, *low, n = struct.unpack_from("<ifffI", b, i)
            out[number] = low, np.frombuffer(b, onphone.TOLD, n, i + 20)
            i += 20 + 8 * n
        assert i == len(b)
    return out, head


def test_a_phone_that_draws_gets_every_piece_and_then_what_changes():
    host, skin = Host(), Skin()
    for i in range(30):
        skin.put(1000 + i, wall(1000 + i)[1])
    eye = np.eye(4)
    p = onphone.OnPhone(b := built(skin, None, (eye, None, np.diag([1.0, -1, -1, 1]))), host.at)
    p.mend()
    p.follow()
    p.give()
    assert [path for path, _ in host.got] == ["/mend"] and len(p.owed) == 30, "nobody draws: nothing of the room goes"
    host.draws[0] = True
    p.said = -np.inf
    p.mend()
    p.give()
    got, head = rooms(host.got)
    assert head == [p.room, pytest.approx(0.27), pytest.approx(0.02)] and set(got) == set(range(1000, 1030)) and not p.owed
    assert all(np.allclose(got[i][0], p.pieces[i][0]) and (got[i][1] == p.pieces[i][1]).all() for i in got)
    # the same again, or nearly: nothing. Gone, moved, or seen well at last: told
    host.got.clear()
    X, r = wall(1003)
    skin.put(1003, r)
    skin.put(1004, piece(wall(1004)[0] + [0.002, 0, 0], np.tile([-1.0, 0, 0], (len(X), 1)), 1004))
    skin.put(1005, piece(wall(1005)[0] + [0.03, 0, 0], np.tile([-1.0, 0, 0], (len(X), 1)), 1005))
    skin.put(1006, r[:0])
    skin.put(5, r[:0])
    p.follow()
    p.give()
    got, _ = rooms(host.got)
    assert set(got) == {1005, 1006} and len(got[1006][1]) == 0 and len(got[1005][1]) > 100
    skin.little = [1007]
    skin.put(1007, wall(1007)[1])
    p.follow()
    p.give()
    assert (rooms(host.got)[0][1007][1]["seen"] == 0).all()
    assert b.stopped is False


def test_where_the_way_lies_is_told_when_it_changes_and_whether_it_jumped():
    host, by = Host(), np.diag([1.0, -1, -1, 1])
    far = np.eye(4)
    far[:3, 3] = [0, 0, 2.0]  # the camera is 2 m from the world's middle: a turn of that moves it
    b = built(Skin(), None, None)
    p = onphone.OnPhone(b, host.at)
    said = lambda: [json.loads(x) for path, x in host.got if path == "/mend"]  # noqa: E731
    p.mend()
    assert not said(), "no frame has a pose yet"

    def lies(part, by):
        b.lying = lambda: (far, part, by)
        p.mend()
        return len(said()), said()[-1]
    n, s = lies(None, by)
    assert n == 1 and s == {"room": p.room, "mended": 0, "part": None, "by": by[:3].tolist(), "lens": LENS}
    assert lies(None, by.copy())[0] == 1, "the same: not again"
    small, large = by.copy(), by.copy()
    small[0, 3], large[:3, :3] = 0.001, by[:3, :3] @ [[np.cos(0.01), -np.sin(0.01), 0], [np.sin(0.01), np.cos(0.01), 0], [0, 0, 1]]
    n, s = lies(None, small)
    assert n == 2 and s["mended"] == 0
    n, s = lies(None, large)
    assert n == 3 and s["mended"] == 1
    # another part of the walk, first nobody knows where it lies
    n, s = lies(1, None)
    assert n == 4 and s["by"] is None and s["part"] == 1
    n, s = lies(1, by)
    assert n == 5 and s["mended"] == 1
    p.said = -np.inf
    assert lies(1, by)[0] == 6, "once a second all the same"


def test_the_builder_says_where_the_way_lies_as_it_tells_the_newest_frame():
    import build
    from settle import Mend
    turn = lambda a, t: np.block([[np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), np.array(t, float)[:, None]], [np.zeros((1, 3)), 1]])  # noqa: E731
    pose, solved = turn(0.7, [0.3, -0.2, 1.5]), turn(0.72, [0.33, -0.21, 1.48])
    b = object.__new__(build.Build)
    b.alone, b.seen, b.walk = False, None, SimpleNamespace(lens=SimpleNamespace(K=np.eye(3)))
    assert b.lying() is None
    shot = SimpleNamespace(n=9, t=1.0, sure=True, part=0, pose=pose, line=np.zeros((0, 3)), unsure=2.0)
    b.seen, b.mend = (0.0, shot), Mend([7], [pose], [solved], [])
    P, part, by = b.lying()
    now = np.array(b.now()["pose"])
    assert part is None and np.allclose(np.linalg.inv(P @ by)[:3], now, atol=2e-5) and np.allclose(now[:, 3], np.linalg.inv(solved)[:3, 3] * [1, -1, -1], atol=1e-4)
    # with no board: a part that has just begun is nobody's yet; one that lies apart lies nowhere; one that is in the room lies as a whole where that has it
    b.alone, b.leg, b.inside, shot.part = True, 0, frozenset([0]), 1
    assert b.lying() is None
    b.leg = 1
    assert b.lying()[1:] == (1, None)
    b.inside, b.mend = frozenset([0, 1]), Mend((), (), (), [5], [0, 1], {1: turn(0.1, [1, 2, 3])})
    P, part, by = b.lying()
    assert part == 1 and np.allclose(by, turn(0.1, [1, 2, 3]) @ np.diag([1, -1, -1, 1])) and np.allclose(np.linalg.inv(P @ by)[:3], b.now()["pose"], atol=2e-5)
    shot.sure = False
    assert b.lying() is None
