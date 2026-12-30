"""The scan tool's part of the guide with no phone and no card: python -m pytest scantool"""

import json
import socket
import sys
import threading
import time
import urllib.request
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "research" / "lines")]
import scantool  # noqa: E402
import strobed as st  # noqa: E402

CONFIG = {"board": {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}}
FAKE = """
import json, sys
for i, (name, rate) in enumerate((("one", 12.0), ("two", 0.0))):
    print(json.dumps({"number": i, "name": name, "card": "a card" if rate else "", "rate": rate, "says": "does not work: no such folder"}), flush=True)
"""


@pytest.fixture
def guide(tmp_path, monkeypatch):
    for name in ("Eyes", "Bench", "Voice"):  # they would ask for a phone, and speak
        monkeypatch.setattr(getattr(st, name), "start", lambda self: None)
    monkeypatch.setattr(st.Guide, "agree", lambda self: None)  # somebody who says to go on
    (tmp_path / "engine.json").write_text(json.dumps(CONFIG))
    (tmp_path / "cal").mkdir()
    (tmp_path / "out").mkdir()
    a = Namespace(phone="http://127.0.0.1:9", strobe="http://127.0.0.1:9", config=str(tmp_path / "engine.json"), out=str(tmp_path / "out"), calibrations=str(tmp_path / "cal"), iso=None, boardless=True, board_s=None, voice=False, start=None, show=None,
                  led_us=1500, laser_us=2500, auto_flash=False, two_flashes=None, bitrate=None, gpy=sys.executable, farm=str(tmp_path / "farm.json"), mode=None)
    return st.Guide(a)


def left(tmp_path, name="room-1", points=3):
    """What build.py leaves of a walk."""
    at = tmp_path / "out" / name
    at.mkdir(parents=True)
    body = np.array([7], "<i8").tobytes() + np.array([0, points], "<i4").tobytes() + bytes(12 * points)
    (at / "room.bin").write_bytes(body)
    (at / "room.ply").write_bytes(b"")
    (at / "room.json").write_text(json.dumps({"points": points, "version": 7, "used": 5, "t": 80.0, "since": 5.0, "walked_m": 2.5, "size_mm": [3000, 4000, 2500], "judged": {"median_mm": 12.0, "p90_mm": 40.0}, "workers": [], "grid": {}}))
    return at, body


def run(guide, until, wishes):
    """`Stage.go` in this thread; each wish once its condition holds, and out once `until` does."""
    stage, left_ = st.Stage(guide), list(wishes)

    class Enough(BaseException):  # the guide takes every Exception for a step that failed, and goes on
        pass

    class Late(BaseException):
        pass

    end = time.monotonic() + 20

    def check(self, real=st.Guide.check):
        g = stage.guide
        if left_ and left_[0][0](g):
            left_.pop(0)[1](g)
        elif not left_ and until(g):
            raise Enough
        if time.monotonic() > end:
            raise Late(g.ui)
        real(self)

    st.Guide.check, real = check, st.Guide.check
    try:
        with pytest.raises(Enough):
            stage.go()
    finally:
        st.Guide.check = real
    return stage


def home(g):
    return g.ui["screen"] == "home"


def test_the_mode_changes_the_guide_and_back(guide):
    stage = run(guide, lambda g: home(g) and g is guide and g.mode == "world", [
        (lambda g: home(g) and g.mode == "board", lambda g: g.pick("tool")),
        (lambda g: home(g) and isinstance(g, scantool.ScanTool) and g.ui["mode"] == "tool", lambda g: g.pick("world"))])
    assert stage.tool.eyes is guide.eyes and stage.tool.shelf is guide.shelf and stage.tool.voice is guide.voice
    assert stage.tool.a.calibrations == str(Path(guide.a.calibrations) / "room") and guide.a.led_us == 1500
    assert guide.kept()["mode"] == "world"


def test_without_cards_it_is_set_up_first(guide, tmp_path, monkeypatch):
    (tmp_path / "fake.py").write_text(FAKE)
    seen = {}
    monkeypatch.setattr(scantool.ScanTool, "program", lambda self, *command: st.Guide.program(self, sys.executable, "-u", tmp_path / "fake.py"))

    def list_cards(g):
        seen["first"] = g.start_screen()
        (tmp_path / "farm.json").write_text(json.dumps({"workers": [{"name": "one", "command": ["x"]}, {"name": "two", "command": ["y"]}]}))
        seen["listed"] = g.start_screen()
        g.wish = "setup"

    guide.pick("tool")
    stage = run(guide, home, [
        (lambda g: home(g) and g.ui["mode"] == "tool", list_cards),
        (lambda g: g.ui["screen"] == "setup" and not g.ui.get("checking"), lambda g: setattr(g, "wish", "check")),
        (lambda g: g.ui["screen"] == "setup" and not g.ui.get("checking") and g.ui["cards"][0][0], lambda g: (seen.update(rows=g.ui["cards"]), setattr(g, "wish", "home")))])
    assert seen["first"]["kit"][-1][0] is False and seen["first"]["begin"][0] == "setup" and seen["first"]["ready"]
    assert seen["listed"]["kit"][-1][0] is None and seen["listed"]["begin"][0] == "setup"
    assert seen["rows"] == [[True, "one", "a card, 12 pictures a second"], [False, "two", "does not work: no such folder"]]
    g = stage.tool
    u = g.start_screen()
    assert u["kit"][-1][:3] == [True, "Graphics cards", "1 ready, 12 pictures a second together."] and u["begin"][0] == "calibrate" and not u["ready"]
    assert g.rate() == 8
    (tmp_path / "farm.json").write_text("{")
    assert g.start_screen()["kit"][-1][0] is False


def test_a_room_of_the_list_is_shown_from_what_it_left(guide, tmp_path):
    _, body = left(tmp_path)
    got = {}

    def look(g):
        got["state"], got["cloud"], got["none"] = (g.answer(p, {"have": h})[0] for p, h in (("/room/state", 0), ("/room/cloud", 0), ("/room/cloud", 7)))
        got["ui"] = g.ui
        g.wish = "home"

    def listed(g):
        g.shelf.look()
        return home(g) and g.shelf.rows

    stage = run(guide, lambda g: home(g) and g is stage_tool(g), [
        (listed, lambda g: g.open("room-1")),
        (lambda g: g.ui["view"] == "room" and g.ui.get("done"), look)])
    row = stage.guide.shelf.rows[0]
    assert (row["mode"], row["name"], row["points"], row["size"]) == ("tool", "Room", 3, [3000, 4000, 2500])
    assert json.loads(got["state"])["version"] == 7 and got["cloud"] == body and got["none"] == np.array([7], "<i8").tobytes()
    assert got["ui"]["title"] == "The room is ready" and ["walk", "1:15"] in got["ui"]["nums"] and [b[0] for b in got["ui"]["buttons"]] == ["folder", "scan", "home"]


def test_a_scan_of_the_table_is_opened_from_the_scan_tool_s_list(guide, tmp_path):
    from shared import ply
    c, s = tmp_path / "out" / "one", tmp_path / "out" / "one.engine/sessions/scan1"
    c.mkdir(parents=True)
    s.mkdir(parents=True)
    (c / "capture.json").write_text(json.dumps({"started_utc": "2026-12-27T22:12:07Z"}))
    ply.write(s / "scan.ply", np.random.default_rng(0).uniform(0, [100, 50, 20], (500, 3)))
    guide.mode, seen = "tool", []

    def listed(g):
        g.shelf.look()
        return home(g) and g.shelf.rows and g is stage_tool(g)

    run(guide, lambda g: bool(seen), [
        (listed, lambda g: g.open("one")),
        (lambda g: g.ui["view"] in ("cloud", "trouble"), lambda g: seen.append((g.ui["view"], g.ui["title"], g.captures, stage_tool(g))))])
    assert seen == [("cloud", "Scan", [c], None)]


def stage_tool(g):
    return g if isinstance(g, scantool.ScanTool) else None


def test_another_room_s_page_is_not_taken_for_this_one_s(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    b = scantool.Built(tmp_path / "a", Namespace(poll=lambda: None))
    monkeypatch.setattr(scantool, "ask", lambda path: json.dumps({"out": str(tmp_path / "before"), "workers": [1]}).encode())
    assert b.state() == {}
    monkeypatch.setattr(scantool, "ask", lambda path: json.dumps({"out": str((tmp_path / "a").resolve()), "workers": [1]}).encode())
    assert b.state()["workers"] == [1]


def test_the_page_gets_the_room_through_the_guide(guide, tmp_path):
    _, body = left(tmp_path)
    guide.shelf.look()
    stage = st.Stage(guide)
    stage.over("tool", "room-1")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    s = st.serve(stage, port)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/room/cloud?have=0") as r:
            assert r.read() == body
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/room/state") as r:
            assert json.loads(r.read())["points"] == 3
    finally:
        s.shutdown()
        s.server_close()


# ── the walk, with a build.py and a host that are none ──

BUILDER = """
import json, os, pathlib, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
a = sys.argv
out, port, how = pathlib.Path(a[a.index("--out") + 1]), int(a[a.index("--port") + 1]), (pathlib.Path(__file__).parent / "how").read_text()
state = {"out": str(out.resolve()), "workers": [{"name": "one", "card": "a card", "state": "starting" if how == "slow" else "ready"}], "behind_ms": 400, "walked_m": 1.5, "points": 9, "used": 4}
class Say(BaseHTTPRequestHandler):
    def do_GET(self):
        b = json.dumps(state).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *_): pass
def left(**more):
    (out / "room.bin").write_bytes(bytes(8))
    (out / "room.json").write_text(json.dumps(state | {"t": 20.0, "since": 10.0, "version": 0, "judged": {}, "grid": {}} | more))
s = HTTPServer(("127.0.0.1", port), Say)
threading.Thread(target=s.serve_forever, daemon=True).start()
(pathlib.Path(__file__).parent / "pid").write_text(str(os.getpid()))
if how == "broken":
    time.sleep(1.0); left(broken="the card is full"); os._exit(0)
sys.stdin.buffer.read()
for i in range(1, 9):
    state["finishing"] = i / 8; time.sleep(0.15)
left(known_again=5, **({"unsettled": "no memory"} if how == "crooked" else {}))
"""


class Head:
    """A host that is none: a frame thirty times a second, posed by the map."""

    def __init__(self):
        self.p, self.ended = Namespace(args=["d="], poll=lambda: None), False

    def ask(self, line, limit=0):
        return "done"

    def status(self):
        return {"capture_dir": st.wsl(self.folder), "boardless": {}}

    def end(self):
        self.ended = True


@pytest.fixture
def walk(guide, tmp_path, monkeypatch):
    (tmp_path / "farm.json").write_text(json.dumps({"workers": [{"name": "one", "command": ["x"]}]}))
    (tmp_path / "build.py").write_text(BUILDER)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        monkeypatch.setattr(scantool, "PORT", free.getsockname()[1])
    monkeypatch.setattr(scantool, "HERE", tmp_path)
    s = scantool.settings(guide.a)
    for n, j in (("live_intrinsics.json", {"fx": 1000, "fy": 1000, "cx": 720, "cy": 540, "dist": [0] * 5, "width": 1440, "height": 1080}), ("laser_plane.json", {"n": [0, 1, 0], "d": 80}), ("boardless.json", {})):
        Path(s.calibrations, n).write_text(json.dumps(j))
    g = scantool.ScanTool(s, of=guide)
    g.mode, g.flow = "tool", "scan"
    monkeypatch.setattr(g, "told", lambda file: True)

    def start(name, *flashes, more=()):
        g.beside(name)
        g.run = Head()
        g.run.folder = tmp_path
        return 5.0, True

    def frames(limit=None):
        h = np.zeros(78, np.float32)
        h[scantool.BY_MAP], h[st.H["corners"]] = 1, 30
        for i in range(10**6):
            g.check()
            g.eyes.ts, g.eyes.picture = 1 + i * 33_333_333, np.full((54, 72, 3), 90, np.uint8)
            time.sleep(0.01)
            yield h

    monkeypatch.setattr(g, "start", start)
    monkeypatch.setattr(g, "frames", frames)
    g.tmp = tmp_path
    yield g
    scantool.end(g.build)


def shown(g, what, then, limit=15):
    """`then` once the screen says `what`."""
    def wait():
        t = time.monotonic()
        while time.monotonic() - t < limit:
            if what in g.ui["title"]:
                return then()
            time.sleep(0.02)
    threading.Thread(target=wait, daemon=True).start()


def alive(g):
    return g.build.poll() is None


def test_a_walk_leaves_a_room_and_nothing_running(walk):
    (walk.tmp / "how").write_text("well")
    shown(walk, "Steady", lambda: (time.sleep(1.5), setattr(walk, "wish", "next")))
    walk.walk()
    assert walk.ui["view"] == "room" and walk.ui["small"] == "the room is 0.4 s behind you" and ["points", "9"] in walk.ui["nums"]
    far = []
    shown(walk, "Straightening", lambda: far.append(walk.ui["progress"]))
    shown(walk, "The room is ready", lambda: setattr(walk, "wish", "home"))
    with pytest.raises(st.Stop, match="home"):
        walk.room()
    assert far and 0 < far[0] <= 1 and walk.ui["progress"] is None and "straightened by" in walk.ui["text"]
    assert ["walk", "0:10"] in walk.ui["nums"] and walk.build.wait(5) == 0 and walk.run is None


def test_a_room_that_could_not_be_straightened_says_so(walk):
    (walk.tmp / "how").write_text("crooked")
    shown(walk, "Steady", lambda: (time.sleep(0.5), setattr(walk, "wish", "next")))
    walk.walk()
    shown(walk, "The room is ready", lambda: setattr(walk, "wish", "home"))
    with pytest.raises(st.Stop, match="home"):
        walk.room()
    assert "can stand there double" in walk.ui["text"]


def test_stopped_while_the_cards_wake_nothing_stays(walk):
    (walk.tmp / "how").write_text("slow")
    shown(walk, "Waking", lambda: (time.sleep(1.0), setattr(walk, "wish", "home")))
    with pytest.raises(st.Stop, match="home"):
        walk.walk()
    walk.build.wait(5)
    # a room of the list is looked at, and another walk begins: the port is free
    left(walk.tmp)
    walk.shelf.look()
    walk.open("room-1")
    walk.wish = None
    (walk.tmp / "how").write_text("well")
    shown(walk, "Steady", lambda: setattr(walk, "wish", "home"))
    with pytest.raises(st.Stop, match="home"):
        walk.walk()
    walk.close()
    assert walk.build.wait(5) == 0


def test_a_room_that_breaks_off_ends_the_walk(walk):
    (walk.tmp / "how").write_text("broken")
    walk.walk()
    shown(walk, "The room is ready", lambda: setattr(walk, "wish", "home"))
    with pytest.raises(st.Stop, match="home"):
        walk.room()
    assert "broke off" in walk.ui["text"]


def test_a_click_on_its_way_is_not_kept_for_later(guide):
    stage = st.Stage(guide)
    guide.wish = "scan"
    stage.over("tool", None)
    stage.over("board", None)
    assert guide.wish is None and stage.guide is guide


def test_a_number_in_the_list_of_cards(guide, tmp_path):
    (tmp_path / "farm.json").write_text(json.dumps({"workers": [{"name": "one", "command": ["python", "{here}/worker.py", "home", "--most-gb", 5]}]}))
    assert scantool.cards(tmp_path / "farm.json")[0][1][-1] == "5"
    (tmp_path / "farm.json").write_text(json.dumps({"workers": [{"name": "one", "command": 5}]}))
    assert scantool.ScanTool(scantool.settings(guide.a), of=guide).start_screen()["begin"][0] == "setup"


def test_a_walk_that_was_filmed_warns_of_no_flicker_and_one_with_the_leds_does(guide, monkeypatch):
    asked = []
    monkeypatch.setattr(st.Guide, "agree", lambda self: asked.append(self.ui["title"]))
    scantool.ScanTool.warn(guide, "walk")
    scantool.Trial.warn(guide, "walk")
    assert asked == ["The LEDs are about to flicker"]
