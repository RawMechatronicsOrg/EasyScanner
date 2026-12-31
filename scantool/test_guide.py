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
                  led_us=1500, laser_us=2500, auto_flash=False, two_flashes=None, bitrate=None, gpy=sys.executable, farm=str(tmp_path / "farm.json"), mode=None, names=None, names_live=False, seen=False, steady=False, firm=False)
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


LABEL = """
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
print(json.dumps({"share": 0.5, "left_s": 100}), flush=True)
if len(sys.argv) > 2:
    sys.exit("the card is full")
(out / "room.json").write_text(json.dumps(json.loads((out / "room.json").read_text()) | {"things": 5}))
print("5 things in 1 s")
"""


@pytest.mark.parametrize("full", (False, True))
def test_what_stands_in_a_room_is_named_when_it_is_asked_for(guide, tmp_path, monkeypatch, full):
    folder, _ = left(tmp_path)
    (folder / "seen.npz").write_bytes(b"")
    (tmp_path / "label.py").write_text(LABEL)
    guide.a.names, asked, seen = "models", [], []

    def program(self, *command):
        asked.append([str(c) for c in command])
        return st.Guide.program(self, sys.executable, "-u", tmp_path / "label.py", folder, *(["full"] if full else []))
    monkeypatch.setattr(scantool.ScanTool, "program", program)
    ready = lambda g: g.ui.get("title") == "The room is ready" and g.ui.get("done")  # noqa: E731

    def listed(g):
        g.shelf.look()
        return home(g) and g.shelf.rows
    run(guide, lambda g: home(g) and seen, [
        (listed, lambda g: g.open("room-1")),
        (ready, lambda g: (seen.append(g.ui), setattr(g, "wish", "things"))),
        (lambda g: g.ui.get("progress") == 0.5, lambda g: seen.append(g.ui)),
        (lambda g: ready(g) and g.ui.get("progress") is None, lambda g: (seen.append(g.ui), setattr(g, "wish", "home")))])
    first, meanwhile, last = seen
    assert first["buttons"][0][:2] == ["things", "Name the things"] and "About 2 min left." in meanwhile["text"]
    assert asked[0][-3:] == [str(folder), "--nets", "models"]
    assert ("the card is full" in last["error"] and last["buttons"][0][0] == "things") if full else (not last["error"] and last["buttons"][0][0] == "folder")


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
    folder, body = left(tmp_path)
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
        asked = lambda what: urllib.request.urlopen(f"http://127.0.0.1:{port}/room/{what}").read()  # noqa: E731
        assert asked("things") == asked("things.bin") == b""  # nobody has looked for them
        (folder / "things.json").write_text('{"things": []}')
        (folder / "things.bin").write_bytes(b"\1\0" * 3)
        assert json.loads(asked("things")) == {"things": []} and asked("things.bin") == b"\1\0" * 3
    finally:
        s.shutdown()
        s.server_close()


def test_what_the_guide_says_of_a_room_whose_builder_does_not_answer(guide, tmp_path, monkeypatch):
    """docs/LIVE_FEED.md: its name alone, and nothing for the others; and that it has ended, once it has."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Builder(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            came.append(self.client_address)
            super().setup()

        def do_GET(self):
            b = {"/state": json.dumps({"out": str(folder.resolve()), "version": 5}), "/cloud?have=2": "the cloud", "/now?after=7": '{"n": 8}', "/now?after=8": ""}[self.path].encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *_):
            pass

    folder, ended, came = tmp_path / "out" / "room-2", [], []
    folder.mkdir()
    g = scantool.ScanTool(scantool.settings(guide.a), of=guide)
    asked = lambda what, **k: g.answer(f"/room/{what}", k)[0]  # noqa: E731
    assert g.answer("/room/state", {}) is None  # no room yet: a 404
    g.built = scantool.Built(folder, Namespace(poll=lambda: ended[0] if ended else None))
    s = ThreadingHTTPServer(("127.0.0.1", 0), Builder)
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(scantool, "PORT", s.server_port)
    try:
        assert json.loads(asked("state")) == {"out": str(folder.resolve()), "version": 5}
        assert asked("cloud", have=2) == b"the cloud" and json.loads(asked("now", after=7)) == {"n": 8} and asked("now", after=8) == b""
        # the newest frame is asked for thirty times a second by each program: all of it goes over one connection, and one that was closed is opened anew
        n = len(came)
        for _ in range(20):
            assert asked("now", after=8) == b""
        assert len(came) == n
        g.line.c.sock.shutdown(socket.SHUT_RDWR)
        assert json.loads(asked("now", after=7)) == {"n": 8} and len(came) == n + 1
    finally:
        g.line.c.close()
        s.shutdown()
        s.server_close()
    # the name the builder told, though the folder was given shorter: another name would be another room, and what is seen of this one would go
    monkeypatch.chdir(tmp_path)
    g.built.folder = Path("out", "room-2")
    assert json.loads(asked("state")) == {"out": str(folder.resolve())} and asked("cloud", have=2) == asked("now", after=7) == b""
    ended.append(1)
    g.line = None  # nobody waits for one that has ended
    said = json.loads(asked("state"))
    assert said.keys() == {"out", "broken"} and said["broken"] and asked("now", after=7) == b""
    # a finished room has no newest frame, and is not broken for having nobody at it
    left(tmp_path, "room-3")
    g.built = scantool.Built(tmp_path / "out" / "room-3")
    assert "broken" not in json.loads(asked("state")) and asked("now") == b""


# ── the walk, with a build.py and a host that are none ──

BUILDER = """
import json, os, pathlib, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
a = sys.argv
(pathlib.Path(__file__).parent / "argv").write_text(json.dumps(a))
out, port, how = pathlib.Path(a[a.index("--out") + 1]), int(a[a.index("--port") + 1]), (pathlib.Path(__file__).parent / "how").read_text()
state = {"out": str(out.resolve()), "workers": [{"name": "one", "card": "a card", "state": "starting" if how == "slow" else "ready"}], "behind_ms": 400, "walked_m": 1.5, "points": 9, "used": 4, **({"no_board": True} if "--no-board" in a else {})}
class Say(BaseHTTPRequestHandler):
    def do_GET(self):
        more = pathlib.Path(__file__).parent / "more"
        b = json.dumps(state | (json.loads(more.read_text()) if more.is_file() else {})).encode()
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
left(known_again=5, **({"unsettled": "no memory"} if how == "crooked" else {}), **({"left_out": {"stretches": 2, "seconds": 14.2}} if how == "torn" else {}))
"""


class Head:
    """A host that is none: a frame thirty times a second, posed by the map."""

    says = {}

    def __init__(self):
        self.p, self.ended = Namespace(args=["d="], poll=lambda: None), False

    def ask(self, line, limit=0):
        return "done"

    def status(self):
        return {"capture_dir": st.wsl(self.folder), "boardless": self.says}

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
        g.streams.append((g.beside(name), g.iso))
        g.run = Head()
        g.run.folder = tmp_path
        return 5.0, True

    def frames(limit=None):
        for i in range(10**6):
            h = np.zeros(78, np.float32)
            h[scantool.BY_MAP], h[st.H["corners"]] = g.by_map, 30
            g.check()
            g.eyes.ts, g.eyes.picture = 1 + i * 33_333_333, np.full((54, 72, 3), g.shade(), np.uint8)
            time.sleep(0.01)
            yield h

    monkeypatch.setattr(g, "start", start)
    monkeypatch.setattr(g, "frames", frames)
    g.tmp, g.by_map, g.shade, g.streams = tmp_path, 1, lambda: 90, []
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


CALIBRATE = """
import sys
print("  12 s  400 pictures of the film looked at")
if "video_0001.mp4" in str(sorted(__import__("pathlib").Path(sys.argv[1]).iterdir())) and sys.argv[2:4] == ["--calibrations", sys.argv[5]] and not sys.argv[1].endswith("short"):
    print("Written to there")
else:
    print("\\nNot good enough, and nothing was changed. What is missing:\\n- The board is hardly in the film.")
    sys.exit(1)
"""


@pytest.mark.parametrize("short", [False, True])
def test_the_next_rooms_can_be_calibrated_by_a_walk(walk, short):
    (walk.tmp / "how").write_text("well")
    (walk.tmp / "calibrate.py").write_text(CALIBRATE)
    shown(walk, "Steady", lambda: (time.sleep(0.5), setattr(walk, "wish", "next")))
    walk.walk()
    walk.capture = walk.tmp / ("film-short" if short else "film")
    walk.capture.mkdir()
    (walk.capture / "video_0001.mp4").write_bytes(b"")
    seen = []

    def after():
        seen.append(walk.ui)
        walk.wish = "lens"
        while not (walk.ui["error"] or "are calibrated" in walk.ui["text"]):
            time.sleep(0.02)
        walk.wish = "home"
    shown(walk, "The room is ready", after)
    with pytest.raises(st.Stop, match="home"):
        walk.room()
    offered = lambda ui: "lens" in [b[0] for b in ui["buttons"]]  # noqa: E731
    assert offered(seen[0]) and walk.ui["title"] == "The room is ready"
    assert (walk.ui["error"] == "Not calibrated. The board is hardly in the film." and offered(walk.ui)) if short else (not walk.ui["error"] and not offered(walk.ui))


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


# ── without a board ──

GROWING = {"points": 40, "points_needed": 80, "depths": 15, "depths_needed": 30, "aside_mm": 0.0, "aside_needed_mm": 50.0, "fits": 0, "fits_needed": 3}


def word(**more):
    """What a host says of a walk with no board whose first map is young."""
    return {"no_board": True, "pose": None, "why": None, "line": 300, "growing": GROWING | more}


@pytest.fixture
def bare(walk, monkeypatch):
    """The walk without a board; the brighter the more ISO, as much as is wanted at 400."""
    walk.choose("without")
    walk.iso, walk.AIMING, walk.shade = 400, 0, lambda: min(255, 120 * (walk.iso / 400) ** (1 / 2.2))
    monkeypatch.setattr(Head, "says", word())
    (walk.tmp / "how").write_text("well")
    return walk


def test_the_way_is_asked_for_and_kept(guide, tmp_path):
    g = scantool.ScanTool(scantool.settings(guide.a), of=guide)
    u = g.start_screen()
    assert u["way"] == "with" and [w[0] for w in u["ways"]] == ["with", "without"] and scantool.TRUE_TO in u["ways"][1][2] and guide.start_screen()["ways"] == []
    assert "at home" not in u["kit"][2][2]
    g.choose("without")
    g.choose("another")
    again = scantool.ScanTool(scantool.settings(guide.a), of=guide)
    assert again.way == "without" and "at home" in again.start_screen()["kit"][2][2] and "way" not in guide.kept()
    for a, b in (("live_intrinsics.json", {"rms_px": 0.3}), ("laser_plane.json", {"rms_mm": 0.8}), ("boardless.json", {})):
        Path(g.a.calibrations, a).write_text(json.dumps(b))
    (tmp_path / "farm.json").write_text(json.dumps({"workers": [{"name": "one", "command": ["x"]}]}))
    g.kept(cards={"stamp": (tmp_path / "farm.json").stat().st_mtime, "ready": 1, "rate": 12.0})
    assert again.start_screen()["begin"] == ["scan", "Scan without a board"]
    again.choose("with")
    assert again.start_screen()["begin"] == ["scan", "Scan"] and g.kept()["way"] == "with"
    again.run = Head()  # a stream runs that knows of a board
    again.choose("without")
    assert again.way == "with"
    guide.a.no_board = True
    assert scantool.ScanTool(scantool.settings(guide.a), of=guide).way == "without"


def test_the_page_picks_the_way(guide):
    stage = st.Stage(guide)
    stage.over("tool", None)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    s = st.serve(stage, port)
    try:
        for screen, way, then in (("home", "without", "without"), ("home", "nonsense", "without"), ("home", "with", "with"), ("work", "without", "with")):
            stage.guide.ui = stage.guide.ui | {"screen": screen}
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/way/{way}", data=b"")).read()
            assert stage.guide.way == then
    finally:
        s.shutdown()
        s.server_close()


def test_the_builder_understands_what_it_is_told(bare):
    """The one of these tests takes anything it is given; the real one does not."""
    pytest.importorskip("torch")
    import build
    shown(bare, "Steady", lambda: setattr(bare, "wish", "next"))
    bare.walk()
    for way in ("without", "with"):
        told = json.loads((bare.tmp / "argv").read_text())[1:]
        a = build.parser().parse_args(told if way == "without" else [x for x in told if x != "--no-board"])
        assert a.no_board == (way == "without") and a.live and a.led and Path(a.out) == bare.folder and a.rate > 0


def test_what_the_host_and_the_builder_are_told(bare):
    shown(bare, "Steady", lambda: setattr(bare, "wish", "next"))
    bare.walk()
    assert bare.streams[0][0][2:] == ["--room", "--no-board"] and "--no-board" in json.loads((bare.tmp / "argv").read_text())
    # the calibration is done on the board whatever the walk goes without, and that stream does not do for the walk
    bare.close()
    bare.now = "laser"
    assert not bare.alone and bare.beside("room")[2:] == ["--room"] and bare.word("hold") == "Hold the phone over the board"
    bare.run = Head()
    assert bare.walks()
    bare.now = "walk"
    assert not bare.walks() and "board" not in " ".join([bare.word(w) if isinstance(bare.word(w), str) else " ".join(bare.word(w)) for w in st.Guide.WORDS])
    bare.run = None
    bare.choose("with")
    assert bare.beside("room")[2:] == ["--room"]


def test_with_a_board_nothing_is_said_of_the_other_way(walk):
    (walk.tmp / "how").write_text("well")
    shown(walk, "Steady", lambda: (time.sleep(0.5), setattr(walk, "by_map", 0)))
    shown(walk, "Lost", lambda: setattr(walk, "wish", "next"))
    walk.walk()
    assert (walk.ui["title"], walk.ui["small"], walk.ui["no_board"]) == ("Lost, go back a little", "to what is on the screen, or to the board", False)
    assert walk.HAND == 1.6 and len(walk.streams) == 1 and "--no-board" not in json.loads((walk.tmp / "argv").read_text()) and "iso_no_board" not in walk.kept()
    shown(walk, "The room is ready", lambda: setattr(walk, "wish", "home"))
    with pytest.raises(st.Stop, match="home"):
        walk.room()
    assert "without a board" not in walk.ui["text"] and not walk.ui["no_board"]


def test_what_the_first_map_lacks_is_said():
    def told(*words):
        young = scantool.Young()
        return [young(b, t)[:2] for t, b in words][-1]

    still, wide = [(t, word()) for t in range(4)], word(aside_mm=60.0)
    assert told(*still) == ("turn", "Slowly sideways")
    assert told((0, word() | {"line": 0})) == ("board", "The laser’s line is not seen")
    assert told((0, {"no_board": True, "line": 200, "growing": None})) == ("turn", "Slowly sideways")
    assert told((0, word(aside_needed_mm=None, points=0, depths=0))) == ("turn", "Slowly sideways")
    assert told(*still, (6, word())) == ("turn", "Sideways, not only turning")
    assert told(*still, (6, word(aside_mm=20.0)))[1] == "Slowly sideways"  # it goes on
    assert told(*still, (13, word(points=5))) == ("board", "Too plain")
    assert told((0, wide), (1, wide))[1] == "Slowly sideways" and told((0, wide), (3, wide)) == ("board", "Too plain")
    assert told((0, word(aside_mm=60.0, points=80)), (3, word(aside_mm=60.0, points=80)))[1] == "The laser’s line on the pattern"
    falls = [(0, word(aside_mm=30.0)), (1, word()), (2, word(aside_mm=30.0)), (3, word())]  # begun again twice: nothing to follow
    assert told(*falls) == ("board", "Too plain")
    assert [round(scantool.Young()(b, 0)[3], 2) for b in (word(), wide, word(aside_mm=99.0, points=99, depths=99), word(aside_mm=99.0, points=99, depths=99, fits=3))] == [0.25, 0.5, 0.75, 1.0]


def test_the_walk_begins_once_the_map_tells_poses(bare, monkeypatch):
    bare.by_map, seen = 0, []

    def on():
        seen.append(bare.ui)
        monkeypatch.setattr(Head, "says", word() | {"line": 0})

    def then():
        seen.append(bare.ui)
        bare.by_map = 1

    shown(bare, "Slowly sideways", lambda: (time.sleep(0.5), on()))
    shown(bare, "line is not seen", then)
    shown(bare, "Steady", lambda: setattr(bare, "wish", "next"))
    bare.walk()
    a, b = seen
    assert (a["view"], a["text"].startswith(scantool.SPOT), a["alert"], round(a["progress"], 2)) == ("range", True, "", 0.25) and ["sideways, mm", "0 of 50"] in a["nums"] and ["pictures its size fits in", "0 of 3"] in a["nums"]
    assert (b["alert"], b["progress"]) == ("The laser’s line is not seen", None) and "board" not in (a["title"] + a["text"] + b["text"])
    assert bare.ui["view"] == "room" and bare.ui["no_board"]


def test_a_map_that_never_grows_is_said_to(bare, monkeypatch):
    bare.by_map = 0
    monkeypatch.setattr(Head, "says", word() | {"why": "no motion sensors"})
    every = bare.frames
    monkeypatch.setattr(bare, "frames", lambda limit=None: (h for h, _ in zip(every(), range(60 if limit == 150 else 10**6))))
    with pytest.raises(st.Trouble, match="did not begin") as e:
        bare.walk()
    assert len(e.value.checks) >= 3 and e.value.details == "no motion sensors" and bare.ui["error"] == "no motion sensors"


def test_the_brightness_is_found_by_what_is_seen(bare):
    bare.iso = None
    bare.kept(iso=100, led_us=2000)  # the board's
    bare.iso = bare.bright()
    bare.run, bare.without = Head(), True
    bare.expose()
    assert [round(iso) for _, iso in bare.streams] == [400] and bare.kept()["iso_no_board"] == 400 and bare.kept()["iso"] == 100  # four times as much at once, and right
    bare.streams.clear()
    bare.expose()
    assert bare.streams == [] and bare.bright() == 400
    bare.iso = 480  # not off by a third
    bare.expose()
    assert bare.streams == [] and bare.kept()["iso_no_board"] == 480
    bare.shade = lambda: 255 if bare.iso > 900 else 120 * (bare.iso / 400) ** (1 / 2.2)  # all of it white tells no more than that
    bare.iso = 3200
    bare.expose()
    assert [iso for _, iso in bare.streams] == [1066, 355]
    # each way has its own
    bare.run = None
    bare.choose("with")
    assert bare.iso is None and bare.bright() == 100
    bare.choose("without")
    assert bare.iso == 355


def test_a_brightness_that_cannot_be_had_is_said(bare):
    for shade, iso, title, tries in ((lambda: 8, 3200, "Too dark, go nearer", 2), (lambda: 255, 100, "Too bright", 4)):
        bare.shade, bare.run, bare.without, bare.PATIENCE, seen = shade, Head(), True, 1.0, []
        bare.show = lambda *a, seen=seen, **k: (scantool.ScanTool.show(bare, *a, **k), "Too" in bare.ui["title"] and seen.append(bare.ui))
        with pytest.raises(st.Trouble, match="brightness"):
            bare.expose()
        assert len(bare.streams) == tries and bare.iso == iso and seen[0]["title"] == title and seen[0]["alert"] and seen[0]["view"] == "range"
        bare.streams.clear()
    del bare.show
    # as bright as the camera can, and nearly enough: it goes on; nearer it would have been in time too
    bare.shade, bare.PATIENCE = lambda: 75, 20
    bare.expose()
    assert bare.iso == 3200
    bare.shade = lambda: 8
    shown(bare, "Too dark", lambda: setattr(bare, "shade", lambda: 110))
    bare.expose()


def test_a_flash_out_of_step_is_no_brightness(bare, monkeypatch):
    bare.run, bare.without, bare.iso, told, begin = Head(), True, 100, [], bare.start
    monkeypatch.setattr(bare, "still_bright", told.append)
    monkeypatch.setattr(bare, "start", lambda *a, **k: (begin(*a, **k)[0], len(bare.streams) > 2))
    bare.expose()
    assert [iso for _, iso in bare.streams] == [400] * 3 and len(told) == 2 and bare.kept()["iso_no_board"] == 400
    monkeypatch.setattr(bare, "start", lambda *a, **k: (begin(*a, **k)[0], False))
    bare.iso = 100
    with pytest.raises(st.Trouble, match="dark enough"):
        bare.expose()


def test_no_brightness_is_looked_for_on_the_board_or_in_a_film(walk, tmp_path):
    walk.iso, walk.shade = 400, lambda: 5
    walk.expose()
    assert walk.streams == []
    walk.a.no_board = True
    walk.kept(way="with")
    t = scantool.Trial(walk.a)
    t.told = lambda file: True
    assert t.way == "without" and t.start_screen()["ways"] == [] and t.expose() is None
    assert t.beside("room")[2:] == ["--room", "--no-board"]
    walk.a.no_board = False
    walk.kept(way="without")
    assert scantool.Trial(walk.a).way == "with"  # a film was walked as it was, whatever the guide goes by now


def say(g, **more):
    (g.tmp / "more").write_text(json.dumps(more))


def test_lost_apart_and_joined(bare):
    seen = {}

    def keep(name, then):
        def f():
            time.sleep(0.2)
            seen[name] = bare.ui
            then()
        return f

    say(bare)
    shown(bare, "Steady", keep("steady", lambda: setattr(bare, "by_map", 0)))
    shown(bare, "Lost", keep("lost", lambda: (say(bare, apart=True, stretches={"joined": 1, "apart": 1}), setattr(bare, "by_map", 1))))
    shown(bare, "Found again", keep("apart", lambda: say(bare, walked_m=16.0, stretches={"joined": 2, "apart": 0})))
    shown(bare, "Go back", keep("back", lambda: setattr(bare, "wish", "next")))
    bare.walk()
    assert [(seen[k]["tone"], seen[k]["title"], seen[k]["small"]) for k in ("steady", "lost", "apart", "back")] == [
        ("ok", "Steady", seen["steady"]["small"]), ("lost", "Lost. Hold still a moment", "then slowly sideways"), ("turn", "Found again, but not where", "go past something you have already filmed"), ("turn", "Go back to where you began", "it takes out what has drifted")]
    assert ["stretches apart", "1"] in seen["apart"]["nums"] and not any(n[0] == "stretches apart" for n in seen["back"]["nums"])
    assert not any("board" in seen[k]["title"] + seen[k]["small"] + seen[k]["text"] for k in seen)


def test_when_to_go_back(bare):
    bare.a.seconds = 240
    said = lambda s, **b: bare.advised(b, s)[:3]  # noqa: E731
    back = ("turn", *scantool.BACK)
    assert said(10, walked_m=3.0) == ("ok", "Steady", "") and said(60, walked_m=15.2) == back and said(69, walked_m=16.0) == back
    assert said(71, walked_m=17.0)[1] == "Steady" and said(100, walked_m=30.0)[1] == "Steady" and said(101, walked_m=30.3) == back
    assert said(215, walked_m=31.0) == ("turn", scantool.BACK[0], scantool.BACK[1] + "; the walk ends in 25 s")
    assert said(215, walked_m=31.0, apart=True)[1:] == ("Found again, but not where", "go past something you have already filmed; the walk ends in 25 s")


def test_outdoors_a_dark_picture_with_something_near_in_it_goes_on(bare):
    g = np.zeros((135, 180), np.float32)
    g[40:80, 60:100] = 110  # a fifteenth of it
    assert np.median(g) == 0 and bare.level(g) > 22 and bare.level(np.zeros_like(g)) < 5
    assert bare.HAND > 1.6 and bare.amiss(np.zeros(78), 1.0)[1] == "Nothing is seen"
    bare.run = None
    bare.choose("with")
    assert bare.level(g) == 0


def test_the_result_says_that_it_is_for_reference_and_what_is_left_out(bare):
    (bare.tmp / "how").write_text("torn")
    shown(bare, "Steady", lambda: setattr(bare, "wish", "next"))
    bare.walk()
    shown(bare, "The room is ready", lambda: setattr(bare, "wish", "home"))
    with pytest.raises(st.Stop, match="home"):
        bare.room()
    lines = bare.ui["text"].split("\n")
    assert "straightened by" in lines[0] and lines[1] == "2 stretches of the walk, 14 s, are left out: nothing in them was seen twice."
    assert scantool.TRUE_TO in lines[2] and "without a board" in lines[2] and "not for measuring" in lines[2] and bare.ui["no_board"]


def test_a_room_of_the_list_says_which_way_it_was_made(walk):
    for name, more in (("room-1", {}), ("room-2", {"no_board": True, "left_out": {"stretches": 1, "seconds": 7.0}})):
        at, _ = left(walk.tmp, name)
        (at / "room.json").write_text(json.dumps(json.loads((at / "room.json").read_text()) | more))
    walk.shelf.look()
    assert {r["id"]: r["no_board"] for r in walk.shelf.rows} == {"room-1": False, "room-2": True}
    for name, says in (("room-2", True), ("room-1", False)):  # whatever is picked for the next walk
        walk.open(name)
        walk.wish = None
        shown(walk, "The room is ready", lambda: setattr(walk, "wish", "home"))
        with pytest.raises(st.Stop, match="home"):
            walk.room()
        assert walk.ui["no_board"] is says and ("Made without a board" in walk.ui["text"]) is says and ("1 stretch of the walk, 7 s, is left out: nothing in it was seen twice." in walk.ui["text"]) is says


@pytest.mark.parametrize("room, says", [({}, ""), ({"mb": 200, "outside": 0, "full": 0}, ""), ({"mb": 200, "outside": 3, "full": 0}, "further out"), ({"mb": 200, "outside": 0, "full": 7}, "card was full")])
def test_a_room_says_what_is_missing_in_it(walk, room, says):
    at, _ = left(walk.tmp, "room-1")
    (at / "room.json").write_text(json.dumps(json.loads((at / "room.json").read_text()) | ({"room": room} if room else {})))
    walk.shelf.look()
    walk.open("room-1")
    walk.wish = None
    shown(walk, "The room is ready", lambda: setattr(walk, "wish", "home"))
    with pytest.raises(st.Stop, match="home"):
        walk.room()
    assert [w for w in ("further out", "card was full") if w in walk.ui["text"]] == ([says] if says else [])


@pytest.mark.parametrize("said, passed", [([], []), (["--steady"], ["--steady", "walk"]), (["--steady", "end", "--firm"], ["--steady", "end", "--firm"]),
                                          (["--seen"], ["--seen"]), (["--names", "HOME"], ["--seen"])])
def test_the_guide_hands_the_builder_s_switches_on(walk, monkeypatch, said, passed):
    told = []

    def begun(line, **_):
        told.extend(line)
        raise OSError("enough")
    a = st.parser("").parse_args(["--phone", "x", "--strobe", "x", "--config", "x", "--out", "x", "--calibrations", "x", *said])
    walk.a.steady, walk.a.firm, walk.a.seen, walk.a.names, walk.without, walk.build = a.steady, a.firm, a.seen, a.names, True, None
    monkeypatch.setattr(walk, "rate", lambda: 10)
    monkeypatch.setattr(scantool.subprocess, "Popen", begun)
    with pytest.raises(OSError, match="enough"):
        walk.wake()
    assert [x for x in told if x in ("--steady", "--firm", "--seen", "walk", "end")] == passed
    assert Path(told[1]).name == "build.py" and Path(told[1]).is_file()


def test_a_walk_that_was_filmed_warns_of_no_flicker_and_one_with_the_leds_does(guide, monkeypatch):
    asked = []
    monkeypatch.setattr(st.Guide, "agree", lambda self: asked.append(self.ui["title"]))
    scantool.ScanTool.warn(guide, "walk")
    scantool.Trial.warn(guide, "walk")
    assert asked == ["The LEDs are about to flicker"]


LAMPS = ["--auto-flash", "--two-flashes", "4"]


def regulated(g, monkeypatch):
    """A flash that finds its own length is a quarter as long here as the one asked for. -> each stream's ISO and options"""
    told, begin = [], g.start

    def start(name, *flashes, more=()):
        done = begin(name, *flashes)
        g.run.p.args = ["d=", *(f"'{x}'" for x in more)]
        told.append((g.iso, list(more)))
        return done

    monkeypatch.setattr(g, "start", start)
    g.a.auto_flash, g.a.two_flashes = True, 4.0
    g.shade = lambda: min(255, 120 * (g.iso * (0.25 if len(g.run.p.args) > 1 else 1) / 400) ** (1 / 2.2))
    return told


def test_the_brightness_is_found_by_a_flash_that_stays_and_the_walk_has_the_other(bare, monkeypatch):
    told, bare.iso = regulated(bare, monkeypatch), 100
    shown(bare, "Steady", lambda: setattr(bare, "wish", "next"))
    bare.walk()
    assert told == [(100, []), (400, []), (400, LAMPS)] and bare.kept()["iso_no_board"] == 400
    # begun again after something else went wrong: the stream runs as the walk wants it, and its brightness was found
    bare.now, bare.run = "walk", Head()
    bare.run.p.args = ["d=", *(f"'{x}'" for x in LAMPS)]
    assert bare.walks()
    bare.expose()
    assert len(told) == 3 and bare.iso == 400
    # the laser's step leaves one that will not do
    bare.run = Head()
    assert not bare.walks()


def test_on_the_board_the_walk_begins_with_the_flash_as_it_is_to_be(walk, monkeypatch):
    (walk.tmp / "how").write_text("well")
    told, walk.iso = regulated(walk, monkeypatch), 400  # found on the print, by the flash that stays
    shown(walk, "Steady", lambda: setattr(walk, "wish", "next"))
    walk.walk()
    assert told == [(400, LAMPS)]


def test_how_long_the_last_flashes_were_is_among_the_numbers(bare):
    second = {"strobe": {"flash": {"lit": [{"us": 300, "burnt": 0.004, "dark": 0.2}]}}}
    assert dict(bare.numbers(np.zeros(78, np.float32), {"last_second": second}, {}))["flash, ms (burnt out)"] == "0.30 (0%)"
