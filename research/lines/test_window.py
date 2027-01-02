"""The guide's switch for the window beside the page, with a program that is none: python -m pytest research/lines/test_window.py"""

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strobed as st  # noqa: E402
import window  # noqa: E402

# what the program does with what it is given: it stays till its standard input closes, or falls over
STAYS = "import sys; print(sys.argv[1:], flush=True); sys.stdin.buffer.read()"
FALLS = "import sys; print('no card', flush=True); sys.exit(3)"
SHUT = "import time; time.sleep(0.5)"


@pytest.fixture
def made(tmp_path, monkeypatch):
    """(a window whose program is a line of Python, what was noted)"""
    windows, real = [], subprocess.Popen

    def of(does, asked=None):
        said = []
        monkeypatch.setattr(window.subprocess, "Popen", lambda args, **k: real([sys.executable, "-c", does, *args[1:]], **k))
        w = window.Window(asked, tmp_path / "viewer", 8770, 8192, tmp_path / "window.log", said.append)
        windows.append(w)
        return w, said
    yield of
    for w in windows:
        w.end()


def guide(view="none", run=None, **more):
    return SimpleNamespace(ui={"view": view} | more, run=run)


def until(holds, limit=10):
    end = time.monotonic() + limit
    while not holds():
        assert time.monotonic() < end
        time.sleep(0.02)


def test_it_opens_with_the_walk_and_stays_with_the_finished_room(made, tmp_path):
    w, said = made(STAYS, "stay")
    w.look(guide())
    assert w.told() is False
    w.look(guide("room", run=1))
    assert w.told() and said == ["window  opened"]
    until(lambda: b"--room" in (tmp_path / "window.log").read_bytes())
    log = (tmp_path / "window.log").read_text()
    assert "http://127.0.0.1:8770/room" in log and "http://127.0.0.1:8192" in log and "--led" in log and "--stays" in log
    w.look(guide("room", done=True))
    assert w.open
    w.toggle()  # the hand closes it, and it does not come back by itself
    w.look(guide("room", run=1))
    assert not w.open
    w.toggle()
    assert w.open


def test_with_scan_it_closes_when_that_is_over_but_not_one_that_a_hand_opened(made):
    w, _ = made(STAYS, "scan")
    w.look(guide("scan", run=1))
    assert w.open and "--stays" not in w.options
    w.look(guide("room"))  # the walk is over, and the room is being straightened
    assert w.open
    w.look(guide("room", done=True))
    assert not w.open
    w.toggle()
    w.look(guide("room", done=True))
    assert w.open


def test_nobody_asked_and_nothing_opens(made):
    w, said = made(STAYS)
    w.look(guide("room", run=1))
    assert not w.open and not said and w.told() is False


def test_one_that_falls_over_is_said_and_not_started_again_and_again(made, tmp_path):
    w, said = made(FALLS, "stay")
    w.look(guide("room", run=1))
    until(lambda: w.p.poll() is not None)
    for _ in range(3):
        w.look(guide("room", run=1))
    assert len(said) == 2 and "fell over (3)" in said[1] and not w.open and "no card" in (tmp_path / "window.log").read_text()
    w, said = made(SHUT, "stay")
    w.look(guide("room", run=1))
    until(lambda: w.p.poll() is not None)
    w.look(guide("room", run=1))
    assert said[-1] == "window  closed"


def test_a_window_that_a_hand_has_just_opened_is_not_taken_for_the_one_before(made):
    w, said = made(STAYS)
    w.toggle()
    first = w.p

    class Asked:  # while it is asked for the one that has ended a hand shuts it and opens another
        returncode = 1

        def poll(self):
            if w.p is self:
                w.p = first
                w.toggle(), w.toggle()
            return self.returncode
    w.p = Asked()
    w.look(guide("room", run=1))
    assert w.open and w.p is not first and first.poll() is not None and not any("fell over" in x for x in said)


def test_where_it_is_not_built_there_is_no_button_and_no_harm(tmp_path, monkeypatch):
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.setattr(window, "HOME", tmp_path)
    said = []
    assert window.built() is None and window.built(tmp_path / "nowhere") is None
    w = window.Window("stay", None, 8770, 8192, tmp_path / "log", said.append)
    w.look(guide("room", run=1))
    w.toggle()
    assert w.told() is None and not w.open and len(said) == 1 and "goes on without it" in said[0]
    f = tmp_path / "target" / "release" / window.NAME
    f.parent.mkdir(parents=True)
    f.write_bytes(b"no program")
    w = window.Window("stay", window.built(), 8770, 8192, tmp_path / "log", said.append)
    w.look(guide("room", run=1))
    assert not w.open and "did not open" in said[-1] and w.told() is False


def test_when_the_guide_ends_however_that_is_the_program_is_told(tmp_path):
    """Its standard input closes then: what the program does with that is for viewer/tests/ends.rs."""
    guide = f"""
import os, subprocess, sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import window
real = subprocess.Popen
window.subprocess.Popen = lambda args, **k: real([sys.executable, "-c", {STAYS + '; open(sys.argv[-1], "w").close()'!r}, {str(tmp_path / "ended")!r}], **k)
w = window.Window(None, "x", 1, 2, {str(tmp_path / "log")!r})
w.start()
print(w.open, flush=True)
os._exit(1)
"""
    r = subprocess.run([sys.executable, "-c", guide], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    assert r.stdout.split() == ["window", "opened", "True"], r.stderr
    until(lambda: (tmp_path / "ended").exists())


def test_the_page_has_a_button_for_it(made, tmp_path):
    import json
    import socket
    import threading
    import urllib.request

    w, _ = made(STAYS)
    g = SimpleNamespace(eyes=SimpleNamespace(lock=threading.Lock(), n=0, size=[1, 1], cloud=0, solids=0, live=False), ui={}, voice=SimpleNamespace(muted=True), run=None, dim=False, old=False, mode="tool",
                        board={"squares_x": 8, "squares_y": 10, "square_mm": 45}, await_picture=lambda asked: None, second=lambda asked: {})
    stage = st.Stage.__new__(st.Stage)
    stage.guide = g
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    s = st.serve(stage, port)
    try:
        live = lambda: json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/live?n=0").read())["window"]  # noqa: E731
        press = lambda: urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/do/window", data=b"")).read()  # noqa: E731
        assert live() is None  # a guide of a test, or an older one: no button
        press()
        stage.window = w
        assert live() is False
        press()
        assert live() is True and w.open
        press()
        assert live() is False and not w.open
    finally:
        s.shutdown()
        s.server_close()


def test_the_phone_gets_its_picture_while_a_room_is_walked(tmp_path, monkeypatch):
    real, said, clock = subprocess.Popen, [], [100.0]
    does = [STAYS]
    monkeypatch.setattr(window.subprocess, "Popen", lambda args, **k: real([sys.executable, "-c", does[0], *args[1:]], **k))
    monkeypatch.setattr(window.time, "monotonic", lambda: clock[0])
    log = tmp_path / "phone.log"
    p = window.ForPhone(tmp_path / "viewer", "ffmpeg", 8770, 8192, log, said.append)
    p.look(guide())
    p.look(guide("scan", run=1))
    assert p.p is None  # a thing on the table is no room
    p.look(guide("room", run=1))
    first = p.p
    while b"--phone" not in log.read_bytes():
        time.sleep(0.02)
    assert all(x in log.read_text() for x in ("http://127.0.0.1:8192", "http://127.0.0.1:8770/room", "--led", "'--ffmpeg', 'ffmpeg'"))
    p.look(guide("room", run=1))
    assert p.p is first
    p.look(guide("room"))  # the walk is over: the phone is put down
    assert p.p is None and first.returncode == 0 and said == []
    # one that falls over is begun again, later each time, and at last no more
    does[0] = FALLS
    for falls in range(1, 5):
        clock[0] += 100
        p.look(guide("room", run=1))
        if p.p:
            p.p.wait(10)
        p.look(guide("room", run=1))
        assert p.p is None and p.falls == min(falls, 3)
    assert len(said) == 3 and "fell over (3)" in said[0]
    p.look(guide("room"))
    does[0] = STAYS
    p.look(guide("room", run=1))
    assert p.p is not None  # the next walk
    p.end()


def test_without_an_encoder_the_phone_is_told_of_once(tmp_path, monkeypatch):
    said = []
    p = window.ForPhone(tmp_path / "viewer", None, 8770, 8192, tmp_path / "log", said.append)
    p.look(guide("scan", run=1))
    assert said == []
    p.look(guide("room", run=1)), p.look(guide("room", run=1))
    assert len(said) == 1 and "ffmpeg" in said[0] and p.p is None
    assert window.ForPhone(None, None, 8770, 8192, tmp_path / "log", said.append).missing is False  # not built: nobody expects it
    monkeypatch.setattr(window.shutil, "which", lambda name: None)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    assert window.encoder() is None and window.encoder(str(tmp_path / "nowhere")) is None
    f = tmp_path / "ffmpeg" / "bin" / "ffmpeg.exe"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"")
    assert window.encoder() == str(f) and window.encoder(str(f)) == str(f)
