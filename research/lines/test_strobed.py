"""The guide without a phone: its start screen, its two ways of scanning on frames made up here, the list of scans, a mesh for the page.
python test_strobed.py"""

import json
import socket
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shelf  # noqa: E402
import strobed as st  # noqa: E402
from shared import ply  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CONFIG = {"board": {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}, "gate": {"max_speed_mm_s": 80}}


def result(bearing=270.0, gate=0, speed=20.0):
    """A result's header as the engine gives it: the phone 300 mm from the board's middle, at `bearing` round it as seen from above, looking
    at it. In the engine's board frame y goes down the sheet and z into the table."""
    h = np.full(78, np.nan, np.float32)
    a, up = np.radians(bearing), np.radians(50)
    at = np.array([180 + 300 * np.cos(up) * np.cos(a), 225 + 300 * np.cos(up) * np.sin(a), 300 * np.sin(up)])
    z = np.array([180, 225, 0]) - at
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    m = np.stack([x, np.cross(z, x), z], 1)              # the camera's axes in the board's frame, one a column
    at, m = [at[0], 450 - at[1], -at[2]], np.diag([1, -1, -1]) @ m
    h[st.H["cam"]:st.H["cam"] + 3] = at
    h[st.H["euler"]:st.H["euler"] + 3] = np.degrees([np.arctan2(m[2, 1], m[2, 2]), -np.arcsin(m[2, 0]), np.arctan2(m[1, 0], m[0, 0])])
    for k, v in dict(corners=30, distance=300, rms=0.4, laser=300, in_volume=120, speed=speed, turn=2, gate=gate, accept=90).items():
        h[st.H[k]] = v
    return h


class Head:
    """A host that is none: what it is asked, and what it says of the scan."""

    def __init__(self, folder):
        self.asked, self.boardless = [], {"why": None, "moved": 0, "needs_board": False, "pose": "map", "points": 400, "looked": 500, "views": 25, "views_needed": 25, "learnt_s": 10}
        self.p = Namespace(args=["d=2500"], poll=lambda: None)
        self.folder, self.ended = folder, False

    def ask(self, line, limit=0):
        self.asked.append(line.split()[0])
        return {"PHOTOS_START": "photos on", "SCAN_START": "scanning"}.get(line.split()[0], "done")

    def status(self):
        ms = {"median": 5.0, "p95": 7.0}         # as `second` in android/core/host/src/live.rs has it
        return {"boardless": dict(self.boardless), "numbers": {}, "last_second": {"frames_received": 900, "frames": 30, "bytes": 2_500_000, "latency_ms": ms, "decode_ms": ms, "engine_ms": ms, "result_ms": None}, "engine_dir": str(self.folder / "c.engine"), "capture_dir": str(self.folder / "c")}

    def end(self):
        self.ended = True


class Made(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.at = Path(self.folder.name)
        (self.at / "engine.json").write_text(json.dumps(CONFIG))
        (self.at / "cal").mkdir()
        self.a = Namespace(phone="http://127.0.0.1:9", strobe="http://127.0.0.1:9", config=str(self.at / "engine.json"), out=str(self.at / "now" / "run"), calibrations=str(self.at / "cal"), iso=None, boardless=True, board_s=None, voice=False, start=None, show=None, led_us=1500, laser_us=2500, gpy="none")
        Path(self.a.out).mkdir(parents=True)
        for name in ("Eyes", "Bench", "Voice"):          # they would ask for a phone, and speak
            p = mock.patch.object(getattr(st, name), "start", lambda self: None)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.folder.cleanup)

    def guide(self, kind=st.Guide):
        return kind(self.a)


class Start(Made):
    def calibrate(self):
        (self.at / "cal/live_intrinsics.json").write_text(json.dumps({"rms_px": 0.26}))
        (self.at / "cal/laser_plane.json").write_text(json.dumps({"rms_mm": 0.41}))

    def test_nothing_is_ready_before_it_answered(self):
        g = self.guide()
        self.assertEqual([k[0] for k in g.kit()], [None, None, False])
        self.assertFalse(g.start_screen()["ready"])
        g.bench.phone, g.bench.strobe = {}, {}
        s = g.start_screen()
        self.assertEqual([k[0] for k in s["kit"]], [False, False, False])
        self.assertIn("Hosted mode", s["kit"][0][2])
        self.assertTrue(s["text"])

    def test_the_first_time_it_is_calibrated(self):
        g = self.guide()
        g.bench.phone, g.bench.strobe = {"state": "ready", "device": {"battery_pct": 96}}, {"late_max_us": 3}
        self.assertEqual((g.start_screen()["ready"], g.start_screen()["begin"][0]), (True, "calibrate"))
        self.calibrate()
        self.assertEqual(g.start_screen()["begin"][0], "scan")

    def test_a_camera_that_failed_is_said(self):
        g = self.guide()
        g.bench.phone = {"state": "error", "last_error": "camera in use"}
        self.assertEqual((g.kit()[0][0], "camera in use" in g.kit()[0][2]), (False, True))

    def test_the_mode_is_kept(self):
        g = self.guide()
        self.assertEqual(g.mode, "board")
        g.pick("world")
        g.pick("another")
        self.assertEqual((g.mode, self.guide().mode), ("world", "world"))

    def test_the_voice_is_off_until_asked_for(self):
        self.assertTrue(self.guide().voice.muted)

    def test_a_guide_of_its_own_steps(self):
        class Other(st.Guide):
            STEPS, ORDER = ["A", "B", "C", "D", "E"], ["sharp", "light", "camera", "laser", "walk"]

        g = self.guide(Other)
        g.flow = "calibrate"
        g.show(4, "Walk")
        self.assertEqual((g.ui["path"][g.ui["step"]], g.FLOWS["scan"], g.mode, g.start_screen()["modes"]), ("E", ("walk",), None, []))

    def test_what_went_wrong_is_said_in_words(self):
        g = self.guide()
        with self.assertRaises(st.Trouble) as e:
            g.phone("GET", "/status")
        g.now = "sharp"
        g.trouble(e.exception)
        self.assertEqual((g.ui["view"], g.ui["title"], bool(g.ui["checks"]), g.ui["error"]), ("trouble", "The phone does not answer", True, ""))
        g.trouble(KeyError("x"))
        self.assertEqual((g.ui["title"], g.ui["buttons"][0][0]), ("That did not work", "again"))


class Slips(Made):
    """What nobody thought of does not end the program."""

    class Enough(BaseException):
        pass

    def test_a_step_that_fails_in_any_way_can_be_tried_again(self):
        g, seen = self.guide(), []

        def pause(s):
            seen.append(g.ui)
            raise self.Enough

        def step():
            g.run = Head(self.at)
            seen.append(g.run)
            return {}.frames

        g.a.start, g.sharp, g.pause = "sharp", step, pause
        with self.assertRaises(self.Enough):
            g.go()
        self.assertTrue(seen[0].ended)                  # the lights are off
        self.assertEqual((seen[1]["view"], seen[1]["buttons"][0][0]), ("trouble", "again"))

    def test_a_picture_cut_off_in_the_middle_is_not_the_last(self):
        eyes, left = st.Eyes.__new__(st.Eyes), [st.HTTPException("cut off"), OSError(), self.Enough()]
        eyes.live = True

        def stream(ts):
            raise left.pop(0)

        eyes.stream = stream
        with mock.patch.object(st.time, "sleep"), self.assertRaises(self.Enough):
            eyes.run()


class Scan(Made):
    """A scan of frames that are given one after the other; a frame lasts a thirtieth of a second of a clock that is made up too."""

    def scan(self, mode, frames, between=lambda g, i: None):
        g = self.guide()
        g.pick(mode)
        g.run, g.without, g.shown = Head(self.at), True, []
        clock = [1000.0]

        def given(limit=None):
            for i, h in enumerate(frames):
                clock[0] += 1 / 30
                between(g, i)
                g.check()
                yield h
                g.shown.append(g.ui)

        with mock.patch.object(g, "frames", given), mock.patch.object(g, "place", lambda: None), mock.patch.object(st.time, "monotonic", lambda: clock[0]):
            g.scan()
        return g

    def test_it_ends_once_all_sides_are_done(self):
        g = self.scan("world", [result(45 * side + 20) for side in range(8) for _ in range(100)])
        self.assertLess(len(g.shown), 800)
        self.assertEqual(g.shown[-1]["scan"]["sides"], [1] * 8)
        self.assertEqual(g.run.asked, ["PHOTOS_START", "SCAN_START", "SCAN_STOP", "PHOTOS_STOP"])
        self.assertEqual((g.captures, g.folder), ([self.at / "c"], self.at / "c.engine/sessions/scan1"))

    def test_what_the_stream_does_is_on_the_screen(self):
        nums = dict(self.scan("world", [result()] * 5).shown[-1]["nums"])
        self.assertEqual((nums["engine, ms"], nums["delay, ms"], nums["film, Mbit/s"]), ("5", "-", "20.0"))
        live = st.Live.__new__(st.Live)
        live.p, live.second, live.ask = Namespace(poll=lambda: None), {}, lambda line: Head(self.at).status()
        self.assertEqual(live.status()["last_second"]["frames"], 30)

    def test_the_way_the_board_is_to_be_turned(self):
        # the sides at 270 deg and on to the left of it are done; the next one lies clockwise from above, and comes by a turn the other way
        g = self.scan("board", [result(b) for b in (290, 250) for _ in range(100)] + [result(290)] * 5)
        self.assertEqual((g.shown[-1]["scan"]["to"], g.shown[-1]["text"]), (7, "Turn the board 45° clockwise."))
        stage = g.shown[-1]["scan"]
        self.assertAlmostEqual(stage["bearing"], 290, 3)
        self.assertGreater(stage["at"][2], 100)                  # over the table
        self.assertLess(stage["look"][2], 0)
        self.assertEqual(self.scan("world", [result(290)] * 100).shown[-1]["text"], "Go to the blinking side.")

    def test_a_word_stays_though_single_frames_are_refused(self):
        frames = [result(270, gate=10 if i % 5 == 0 else 0) for i in range(300)]
        self.assertEqual({u["title"] for u in self.scan("world", frames).shown}, {"Steady"})
        self.assertEqual(self.scan("world", [result(270, gate=7, speed=200)] * 100).shown[-1]["tone"], "slow")

    def test_the_board_turned_by_hand(self):
        def hand(g, i):
            g.run.boardless.update(moved=int(i >= 150), needs_board=150 <= i < 330, left_out_s=1.0 if i >= 150 else 0)

        # a turn; then two seconds without the board's pose, then points are taken again though the place is still being learnt
        frames = [result(270)] * 100 + [result(270, gate=8, speed=300)] * 50 + [result(100, gate=2)] * 60 + [result(100)] * 190
        g = self.scan("board", frames, hand)
        self.assertEqual((g.shown[120]["title"], g.shown[200]["title"], g.shown[250]["title"], g.shown[-1]["title"]), ("The board is turning", "Wait, keep the board in view", "Go on, keep the board in view", "Steady"))
        self.assertTrue(all(u["buttons"] == [["next", "Finish scan"]] for u in g.shown))

        g = self.scan("world", frames, hand)
        self.assertEqual((g.shown[250]["title"], [b[0] for b in g.shown[250]["buttons"]]), ("The board moved", ["stay", "turn", "next"]))
        self.assertEqual((g.shown[-1]["title"], len(g.shown[-1]["buttons"])), ("Steady", 1))      # learnt anew without an answer: it goes on

    def test_a_turn_the_tracker_tells_of(self):
        def hand(g, i):
            g.run.boardless["turning"] = 60 <= i < 90

        frames = [result(270)] * 200
        g = self.scan("board", frames, hand)
        self.assertEqual((g.shown[50]["title"], g.shown[85]["title"], g.shown[110]["title"], g.shown[-1]["title"]), ("Steady", "The board is turning", "The board is turning", "Steady"))
        self.assertEqual({u["title"] for u in self.scan("world", frames, hand).shown}, {"Steady"})

    def test_a_stretch_whose_place_is_not_known_is_not_said_to_be_held(self):
        def lost(g, i):         # the way is lost, goes on in a map of its own, and that is laid on the board's
            pose, now = ("map", False) if i < 40 or i >= 120 else ("lost", False) if i < 80 else ("apart", True)
            g.run.boardless.update(pose=pose, unlaid={"now": now, "frames": 45 if now else 0, "left_out": 0})

        for mode, held in (("world", "everything in sight"), ("board", "the board and what lies around")):
            g = self.scan(mode, [result(270)] * 40 + [result(270, gate=1)] * 80 + [result(270)] * 60, lost)
            said = [g.shown[i]["holds"] for i in (35, 75, 115, -1)]
            self.assertEqual([h[0] for h in said], [held, "nothing, the place is lost", "a new stretch, not placed yet", held])
            self.assertEqual(said[2][1:], ["show the board or a scanned place; 45 frames wait", False])

    def test_the_mode_changed_in_a_scan(self):
        def hand(g, i):
            g.run.boardless.update(moved=int(i >= 50), needs_board=i >= 50)
            if i == 150:
                g.reply = "turn"

        g = self.scan("world", [result(270)] * 200, hand)
        self.assertEqual((g.shown[140]["title"], g.shown[-1]["title"], g.mode), ("The board moved", "Go on, keep the board in view", "board"))

    def test_broken_off_it_leaves_no_scan_behind(self):
        def away(g, i):
            if i == 20:
                g.wish = "home"

        with self.assertRaises(st.Stop):
            self.scan("world", [result()] * 50, away)


class Stream(Made):
    def test_the_live_cloud_is_turned_z_up(self):
        g = self.guide()
        g.eyes.take(3, np.array([[10, 20, -30, 2], [0, 450, 0, 0]], "<f4"))
        np.testing.assert_allclose(np.frombuffer(g.eyes.dots, "<f4").reshape(-1, 4), [[10, 430, 30, 2], [0, 0, 0, 0]])
        g.eyes.take(4, np.zeros((0, 4), "<f4"))
        self.assertEqual((g.eyes.dots, g.eyes.cloud), (b"", 4))

    def test_a_stream_is_ended_once_its_host_listens(self):
        for refusals, killed in ((3, False), (99, True)):
            live, clock, alive = st.Live.__new__(st.Live), [0.0], [True]
            asked = []

            def ask(line, left=[refusals]):
                left[0] -= 1
                if left[0] >= 0:
                    raise ConnectionRefusedError
                asked.append(line)
                alive[0] = False

            def sleep(s):
                clock[0] += s

            live.a, live.eyes, live.ask = self.a, mock.Mock(live=True), ask
            live.p = mock.Mock(poll=lambda: None if alive[0] else 0, terminate=lambda: alive.__setitem__(0, False))
            with mock.patch.object(st.time, "monotonic", lambda: clock[0]), mock.patch.object(st.time, "sleep", sleep), mock.patch.object(st, "http") as http:
                live.end()
            self.assertEqual((asked, live.eyes.live), ([] if killed else ["end"], False))
            self.assertEqual([c.args[1].rsplit(":", 1)[1] for c in http.call_args_list], ["9/stop", "9/stream/close"] if killed else [])


    def test_a_phone_that_fell_silent_is_said(self):
        g, clock = self.guide(), [100.0]
        g.run, g.trace = Head(self.at), lambda h: None
        g.show("scan", "Steady", view="scan")
        g.eyes.newer = lambda n: (1, None) if clock[0] < 104 else (2, None)      # one frame, four seconds of nothing, another
        said = {}

        def check():
            clock[0] += 0.25
            said[clock[0]] = bool(g.ui.get("silent"))

        with mock.patch.object(st.time, "monotonic", lambda: clock[0]), mock.patch.object(g, "check", check):
            list(g.frames(6))
        self.assertEqual([said[t] for t in (102.0, 103.5, 105.0)], [False, True, False])

    def test_enough_goes_on_to_the_lens(self):
        for many, on in ((30, True), (10, False)):
            g, solved = self.guide(), []
            n = iter(range(10 ** 6))

            def frames():
                for k in range(many):          # the phone goes round: a view of each place
                    h = result(k * 47 % 360)
                    h[0], h[1] = 1440, 1080
                    yield h
                raise st.Stop("next")

            views = lambda h, corners: (np.zeros((20, 3), np.float32), np.random.default_rng(next(n)).uniform([0, 0], [600, 500], (20, 2)).astype(np.float32))  # noqa: E731
            with mock.patch.object(g, "frames", frames), mock.patch.object(g, "layer", lambda i: np.zeros((30, 2))), mock.patch.object(g, "numbered", views), \
                    mock.patch.object(g, "solve", lambda v, size: solved.append((len(v), size))), mock.patch.object(st, "NEED", 99), mock.patch.object(st.time, "monotonic", lambda t=[0.0]: t.__setitem__(0, t[0] + 1) or t[0]):
                if on:
                    g.camera()
                    self.assertGreaterEqual(solved[0][0], 25)
                    self.assertEqual(solved[0][1], (1440, 1080))
                else:                          # too few views for a lens: the step is left, nothing is worked out
                    self.assertRaises(st.Stop, g.camera)
                    self.assertEqual(solved, [])


class Phone(Made):
    """What a phone is asked for before a stream."""

    def asked(self, status, lens=2.0):
        if lens:
            (self.at / "cal/live_intrinsics.json").write_text(json.dumps({"focus_diopters": lens}))
        g, asked = self.guide(), []

        def phone(method, path, body=None):
            asked.append((method, path, body))
            return {"mode": "locked", "profile": {"focus_diopters": 1.4}} if path == "/lock" else status

        with mock.patch.object(g, "phone", phone):
            g.aim()
        return asked[1:], g.focus

    def test_a_locked_phone_at_the_lens_s_focus_is_left_alone(self):
        self.assertEqual(self.asked({"mode": "locked", "profile": {"focus_diopters": 2.004}}), ([], 2.0))

    def test_one_that_is_not_locked_is(self):
        self.assertEqual(self.asked({"mode": "metering", "profile": None}), ([("POST", "/lock", {"iso": 200}), ("POST", "/profile", {"focus_diopters": 2.0})], 2.0))
        self.assertEqual(self.asked({"mode": "metering", "profile": None}, lens=None)[1], 2.0)      # the file of the call before: a lens is known

    def test_a_focus_left_by_another_guide_is_put_back(self):
        self.assertEqual(self.asked({"mode": "locked", "profile": {"focus_diopters": 0.7}})[0], [("POST", "/profile", {"focus_diopters": 2.0})])

    def test_no_flash_and_a_bright_room_are_told_apart(self):
        for level, said in ((12.0, st.Trouble), (180.0, False)):
            g = self.guide()
            g.eyes.levels = [level] * 25
            live = mock.Mock(text=lambda: "strobe: the flash's moment cannot be measured (it adds 0.4 of 255 levels to the picture: too weak, or the room too bright): going by the clocks alone\nstrobe: flashing in step: a frame every 33.3 ms")
            with mock.patch.object(g, "aim"), mock.patch.object(st, "Live", return_value=live), mock.patch.object(g, "frames", lambda s: iter([result()] * 3)):
                if said:
                    self.assertRaises(said, g.start, "scan", "a=1500")
                else:
                    self.assertEqual(g.start("scan", "a=1500")[1], said)


class Way(Made):
    """From one step to the next."""

    def gone(self, start, *wishes, fail=()):
        """The steps gone through: each ends by itself, those in `fail` by an error; then the wishes one by one."""
        g, went, wishes = self.guide(), [], list(wishes)
        self.a.start = start

        def step(name):
            def run():
                went.append(name)
                if name in fail and went.count(name) == 1:
                    raise RuntimeError("no")
                if name in ("result", "home"):
                    raise st.Stop(wishes.pop(0)) if wishes else KeyboardInterrupt
            return run

        def pause(s):
            raise st.Stop(wishes.pop(0)) if wishes else KeyboardInterrupt

        for name in {"home", *g.FLOWS["scan"], *g.FLOWS["calibrate"]}:
            setattr(g, name, step(name))
        with mock.patch.object(g, "pause", pause), self.assertRaises(KeyboardInterrupt):
            g.go()
        return went

    def test_the_ways(self):
        self.assertEqual(self.gone(None, "scan", "home"), ["home", "dark", "scan", "result", "home"])
        self.assertEqual(self.gone(None, "calibrate"), ["home", "sharp", "light", "camera", "laser", "scan", "result"])
        self.assertEqual(self.gone(None, "scan", "more"), ["home", "dark", "scan", "result", "dark", "scan", "result"])

    def test_a_camera_that_failed_begins_with_its_stream(self):
        self.assertEqual(self.gone("camera", "again", fail=("camera",))[:4], ["light", "camera", "light", "camera"])


class Shelf(Made):
    def capture(self, run, name, n=2000, when="2026-12-27T22:12:07Z"):
        c, s = self.at / run / name, self.at / run / f"{name}.engine/sessions/scan1"
        c.mkdir(parents=True)
        s.mkdir(parents=True)
        (c / "capture.json").write_text(json.dumps({"started_utc": when}))
        ply.write(s / "scan.ply", np.random.default_rng(0).uniform(0, [100, 50, 20], (n, 3)))
        return c

    def test_what_is_listed(self):
        self.capture("a", "one")
        self.capture("b", "two", 500, "2026-12-28T08:00:00Z")
        (self.at / "b/three").mkdir()
        (self.at / "b/three/capture.json").write_text("{}")      # no scan came of it
        s = shelf.Shelf(self.at)
        s.look()
        self.assertEqual([(r["id"], r["points"], r["model"], r["picture"]) for r in s.rows], [("two", 500, False, False), ("one", 2000, False, False)])
        np.testing.assert_allclose(s.rows[1]["size"], [100, 50, 20], atol=2)
        s.note("one", name="Pencil case", mode="board")
        again = shelf.Shelf(self.at)
        again.look()
        self.assertEqual((again.rows[1]["name"], again.rows[1]["mode"], again.capture("one"), again.capture("../one")), ("Pencil case", "board", self.at / "a/one", None))

    def test_an_odd_folder_does_not_hide_the_others(self):
        self.capture("a", "one")
        for i, text in enumerate(("[]", '{"started_utc": null}', "{")):
            self.capture("odd", f"odd{i}")
            (self.at / f"odd/odd{i}/capture.json").write_text(text)
        s = shelf.Shelf(self.at)
        s.look()
        self.assertEqual([r["id"] for r in s.rows], ["one"])

    def test_an_odd_film_does_not_hide_the_others(self):
        self.capture("a", "one")
        (self.capture("b", "two") / "video_0001.json").write_text("[]")
        (self.at / "b/two/video_0001.mp4").write_bytes(b"")
        s = shelf.Shelf(self.at)
        s.look()
        self.assertEqual(sorted(r["id"] for r in s.rows), ["one", "two"])

    def test_a_spoiled_file_of_the_guide_s_own(self):
        (self.at / "cal/guide.json").write_text('{"iso": 1')
        (self.at / "now/.guide").mkdir()
        (self.at / "now/.guide/scans.json").write_text("[1, 2]")
        g = self.guide()
        g.pick("world")
        self.assertEqual((g.kept(), g.shelf.known), ({"mode": "world"}, {}))

    def test_a_mesh_for_the_page(self):
        V, F = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10.0]]), np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        w = self.at / "x.gaps/work"
        w.mkdir(parents=True)
        turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
        np.savez(w / "mesh.npz", V=V, F=F, guessed=np.array([True, False, False, True]), R=turn, o=np.array([100, 200, 0.0]))
        b = shelf.solid(self.at / "x.gaps")
        head, b = b.split(b"\n", 1)
        self.assertEqual(json.loads(head), {"v": 4, "f": 4, "uv": False, "picture": 0})
        np.testing.assert_allclose(np.frombuffer(b, "<f4", 12).reshape(4, 3), V @ turn + [100, 200, 0])
        self.assertEqual(list(b[48:52]), [0, 0, 0, 1])           # guessed, but the first lies underneath
        np.testing.assert_array_equal(np.frombuffer(b, "<u4", 12, 52).reshape(4, 3), F)
        (self.at / "x.gaps/report.json").write_text(json.dumps({"gaps": {"stand": [{"place_mm": [0, 300, 140], "up_deg": 28, "shows_cm2": 5}]}}))
        p = shelf.places(self.at / "x.gaps")[0][0]
        np.testing.assert_allclose(p["at"], [100 - 300, 200, 140])


class Page(Made):
    def test_the_page_is_for_this_pc_alone(self):
        g = self.guide()
        with socket.socket() as q:
            q.bind(("127.0.0.1", 0))
            port = q.getsockname()[1]
        s = st.serve(st.Stage(g), port)
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)

        def ask(path, body=None, **headers):
            r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, headers=headers)
            try:
                with urllib.request.urlopen(r, timeout=5) as f:
                    return f.status, f.read()
            except urllib.error.HTTPError as e:
                return e.code, b""

        self.assertEqual(ask("/")[0], 200)
        self.assertEqual(ask("/font/geist_regular.ttf")[0], 200)
        for path in ("/font/../strings.ttf", "/picture/none.jpg", "/x"):
            self.assertEqual(ask(path)[0], 404)
        self.assertEqual(ask("/live", Host="a.page")[0], 403)
        self.assertEqual(ask("/do/quit", b"", Origin="http://a.page")[0], 403)
        self.assertIsNone(g.wish)
        ask("/do/calibrate", b"")
        ask("/mode/world", b"")
        ask("/do/nonsense", b"")
        self.assertEqual((g.wish, g.mode), ("calibrate", "world"))
        g.wish = None
        g.show("dark", "A", buttons=[["next", "On"]])
        old = g.ui["k"]
        g.show(buttons=[["next", "Finish"]])
        ask(f"/do/next?k={old}", b"")                      # pressed on the screen before
        self.assertIsNone(g.wish)
        ask(f"/do/next?k={g.ui['k']}", b"")
        self.assertEqual(g.wish, "next")
        with self.assertRaises(SystemExit):
            st.serve(st.Stage(g), port)
        st.note("a line")
        j = json.loads(ask("/live?n=0&l=0")[1])
        self.assertTrue(j["log"][-1].endswith("a line"))
        self.assertEqual(json.loads(ask(f"/live?n=0&l={j['l']}")[1])["log"], [])


class Words(unittest.TestCase):
    def test_angles(self):
        self.assertEqual([st.turned(v) for v in (190, -190, 20)], [-170, 170, 20])
        self.assertEqual((st.way_round(63, 5), st.way_round(-147, 5)), ("65° clockwise", "145° counterclockwise"))

    def test_the_log_counts(self):
        g = st.Log(keep=3)
        for i in range(5):
            g.note(i, echo=False)
        n, lines = g.since(3)
        self.assertEqual((n, [x[-1] for x in lines]), (5, ["3", "4"]))
        self.assertEqual((len(g.since(0)[1]), g.since(5)[1], len(g.since(99)[1])), (3, [], 3))

    def test_no_russian_is_left(self):
        for f in ("strobed.py", "strobed.html", "shelf.py"):
            text = (Path(__file__).parent / f).read_text(encoding="utf8")
            self.assertFalse([c for c in text if "\u0400" <= c <= "\u04ff"], f)


if __name__ == "__main__":
    unittest.main()
