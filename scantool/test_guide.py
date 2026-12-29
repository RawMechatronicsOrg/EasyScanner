"""The scan tool's part of the guide with no phone and no card: python -m pytest scantool"""

import json
import socket
import sys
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
    (tmp_path / "engine.json").write_text(json.dumps(CONFIG))
    (tmp_path / "cal").mkdir()
    (tmp_path / "out").mkdir()
    a = Namespace(phone="http://127.0.0.1:9", strobe="http://127.0.0.1:9", config=str(tmp_path / "engine.json"), out=str(tmp_path / "out"), calibrations=str(tmp_path / "cal"), iso=None, boardless=True, board_s=None, voice=False, start=None, show=None,
                  led_us=1500, laser_us=2500, bitrate=None, gpy=sys.executable, farm=str(tmp_path / "farm.json"), mode=None)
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

    class Enough(Exception):
        pass

    end = time.monotonic() + 20

    def check(self, real=st.Guide.check):
        g = stage.guide
        if left_ and left_[0][0](g):
            left_.pop(0)[1](g)
        elif not left_ and until(g):
            raise Enough
        assert time.monotonic() < end, g.ui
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
