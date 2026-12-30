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
import twophones as tp  # noqa: E402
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

    SAYS = {}

    def __init__(self, folder):
        self.asked, self.boardless = [], {"why": None, "moved": 0, "needs_board": False, "pose": "map", "points": 400, "looked": 500, "views": 25, "views_needed": 25, "learnt_s": 10}
        self.p = Namespace(args=["d=2500"], poll=lambda: None)
        self.folder, self.ended = folder, False

    def ask(self, line, limit=0):
        self.asked.append(line.split()[0])
        return {"PHOTOS_START": "photos on", "SCAN_START": "scanning"}.get(line.split()[0], "done")

    def status(self):
        ms = {"median": 5.0, "p95": 7.0}         # as `second` in android/core/host/src/live.rs has it
        return {"boardless": self.boardless | self.SAYS, "numbers": {}, "last_second": {"frames_received": 900, "frames": 30, "bytes": 2_500_000, "latency_ms": ms, "decode_ms": ms, "engine_ms": ms, "result_ms": None, "strobe": {"flash": {"us": [300, 1200], "lit": [{"us": 300, "burnt": 0.004, "dark": 0.2}, {"us": 1200, "burnt": 0.31, "dark": 0.0}]}}}, "engine_dir": str(self.folder / "c.engine"), "capture_dir": str(self.folder / "c")}

    def end(self):
        self.ended = True


AGREE = st.Guide.agree


class Made(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.at = Path(self.folder.name)
        (self.at / "engine.json").write_text(json.dumps(CONFIG))
        (self.at / "cal").mkdir()
        self.a = Namespace(phone="http://127.0.0.1:9", strobe="http://127.0.0.1:9", config=str(self.at / "engine.json"), out=str(self.at / "now" / "run"), calibrations=str(self.at / "cal"), iso=None, boardless=True, board_s=None, voice=False, start=None, show=None, led_us=1500, laser_us=2500, auto_flash=False, two_flashes=None, gpy="none")
        Path(self.a.out).mkdir(parents=True)
        for name in ("Eyes", "Bench", "Voice"):          # they would ask for a phone, and speak
            p = mock.patch.object(getattr(st, name), "start", lambda self: None)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(st.Guide, "agree", lambda self: self.warned.append(dict(self.ui)))       # somebody who says to go on
        st.Guide.warned = self.warned = []
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.folder.cleanup)

    def guide(self, kind=st.Guide):
        return kind(self.a)

    def dark_when_asked(self, g):
        """The stream of the step before is ended first, then somebody is asked."""
        order, g.run = [], mock.Mock(end=lambda: order.append("dark"))
        with mock.patch.object(g, "agree", lambda: order.append(g.run)):
            g.warn("laser")
        self.assertEqual(order, ["dark", None])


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

    def test_only_the_scan_tool_can_go_without_a_board(self):
        g = self.guide()
        g.choose("without")
        self.assertEqual((g.way, g.start_screen()["ways"], g.start_screen()["way"], g.kept()), (None, [], None, {}))
        ask = ["--phone", "", "--strobe", "", "--config", "", "--out", ""]
        a = st.parser("").parse_args([*ask, "--no-board"])
        self.assertEqual((a.no_board, a.boardless, st.parser("").parse_args([*ask, "--no-boardless"]).no_board), (True, True, False))
        self.assertIn("hold the phone over the board", g.word("catch"))

    def test_the_voice_is_off_until_asked_for(self):
        self.assertTrue(self.guide().voice.muted)

    def test_a_guide_of_its_own_steps(self):
        class Other(st.Guide):
            STEPS, ORDER = ["A", "B", "C", "D", "E"], ["sharp", "light", "camera", "laser", "walk"]

        g = self.guide(Other)
        g.flow = "calibrate"
        g.show(4, "Walk")
        self.assertEqual((g.ui["path"][g.ui["step"]], g.FLOWS["scan"], g.mode, g.start_screen()["modes"]), ("E", ("walk",), None, []))

    def test_a_brightness_goes_with_its_flash(self):
        g = self.guide()
        for kept, led, iso in (({}, 300, None), ({"iso": 133}, 300, None), ({"iso": 133}, 1500, 133), ({"iso": 210, "led_us": 300}, 300, 210), ({"iso": 210, "led_us": 300}, 1500, None)):
            (self.at / "cal/guide.json").write_text(json.dumps(kept))
            g.a.led_us = led
            self.assertEqual(g.bright(), iso, (kept, led))
        self.assertEqual(st.parser("").parse_args(["--phone", "", "--strobe", "", "--config", "", "--out", ""]).led_us, 300)

    def test_what_went_wrong_is_said_in_words(self):
        g = self.guide()
        with self.assertRaises(st.Trouble) as e:
            g.phone("GET", "/status")
        g.now = "sharp"
        g.trouble(e.exception)
        self.assertEqual((g.ui["view"], g.ui["title"], bool(g.ui["checks"]), g.ui["error"]), ("trouble", "The phone does not answer", True, ""))
        g.trouble(KeyError("x"))
        self.assertEqual((g.ui["title"], g.ui["buttons"][0][0]), ("That did not work", "again"))


class ByItsCode(Made):
    """The board tells by a code beside it which one it is (../shared/boardcode.py)."""

    OLD, NEW = CONFIG["board"], {"squares_x": 10, "squares_y": 13, "square_mm": 35.14, "marker_mm": 26.0, "dict": 5}
    SAME = OLD | {"square_mm": 43.8, "marker_mm": 32.41}

    def setUp(self):
        super().setUp()
        self.codes, self.asked = [], 0
        p = mock.patch.object(st.boardcode, "read", self.read)
        p.start()
        self.addCleanup(p.stop)

    def read(self, picture):
        self.asked += 1
        return dict(self.codes.pop(0)) if self.codes and self.codes[0] else self.codes.pop(0) if self.codes else None

    def calibrated(self):
        (self.at / "cal/live_intrinsics.json").write_text(json.dumps({"rms_px": 0.26}))
        (self.at / "cal/laser_plane.json").write_text(json.dumps({"rms_mm": 0.41}))

    def see(self, g, b):
        self.codes, g.look_at = [b], 0.0
        return g.another_board(np.zeros((4, 4), np.uint8))

    def test_the_settings_have_the_board_that_is_there(self):
        g = self.guide()
        self.assertEqual((self.see(g, None), self.see(g, self.OLD), g.another_board(None)), (False, False, False))
        self.assertEqual(json.loads(Path(self.a.config).read_text()), CONFIG)
        self.assertTrue(self.see(g, self.NEW))
        told = json.loads(Path(self.a.config).read_text(encoding="utf8"))
        self.assertEqual((told["board"], told["gate"]), (self.NEW, CONFIG["gate"]))             # the rest stays, and the engine gets this file
        self.assertEqual((g.board, g.middle.tolist(), g.detector.getBoard().getChessboardSize()), (self.NEW, [175.7, 35.14 * 6.5], (10, 13)))
        self.assertFalse(self.see(g, self.NEW))
        self.assertEqual(self.guide().board, self.NEW)

    def test_it_does_not_look_at_every_picture(self):
        g, x = self.guide(), np.zeros((4, 4), np.uint8)
        for _ in range(20):
            g.another_board(x)
        self.assertEqual(self.asked, 1)

    def test_a_calibration_is_of_its_board(self):
        g = self.guide()
        self.calibrated()
        self.assertTrue(g.calibrated()[0])                  # one of before, that does not say with which board
        self.assertIn("8 × 10 squares of 45 mm", g.calibrated()[1])
        self.see(g, self.SAME)                              # the same print, but its squares are smaller than was told
        self.assertEqual((g.calibrated()[0], "43.8 mm. Calibrate once" in g.calibrated()[1], g.start_screen()["begin"][0]), (False, True, "calibrate"))
        g.kept(board=g.board)
        self.assertTrue(g.calibrated()[0])
        self.see(g, self.NEW)
        self.assertFalse(g.calibrated()[0])
        self.see(g, self.SAME)
        self.assertTrue(g.calibrated()[0])

    def test_after_the_laser_it_is_known_with_which_board_it_was_calibrated(self):
        def go(fail=None, end="next"):
            g = self.guide()

            def step(name):
                def run():
                    if name == fail:
                        raise st.Stop(end)
                    if name == "scan":
                        raise KeyboardInterrupt
                return run
            for name in g.FLOWS["calibrate"]:
                setattr(g, name, step(name))
            g.a.start, g.home = "sharp", lambda: (_ for _ in ()).throw(KeyboardInterrupt())
            with self.assertRaises(KeyboardInterrupt):
                g.go()
            return g.kept().get("board")
        self.assertEqual((go("laser"), go("camera", "home"), go()), (None, None, self.OLD))

    def begin(self, flow, *codes):
        """A stream is begun, with these codes in its pictures one after the other. -> how many were begun, and with which board each"""
        g, begun = self.guide(), []
        g.flow, g.eyes.picture = flow, np.zeros((4, 4), np.uint8)
        g.aim, g.close = lambda: None, lambda: None

        class Run(Head):
            def text(self):
                return "strobe: flashing in step" if not test.codes else ""
        test = self
        self.codes = list(codes)

        def live(a, *_):
            begun.append(json.loads(Path(a.config).read_text(encoding="utf8"))["board"]["square_mm"])
            return Run(self.at)

        def frames(limit=None):
            for _ in range(9):
                g.look_at = 0.0
                yield None
        g.frames = frames
        with mock.patch.object(st, "Live", live):
            try:
                g.start("scan")
            except st.Trouble as e:
                return begun, e.title
        return begun, None

    def test_a_stream_begins_again_with_the_board_that_is_there(self):
        self.calibrated()
        self.assertEqual(self.begin("calibrate", None, self.OLD, self.NEW, self.NEW), ([45, 35.14], None))

    def test_no_scan_with_the_calibration_of_another_board(self):
        self.calibrated()
        self.assertEqual(self.begin("scan", None, self.NEW), ([45], "This is another board"))
        self.guide().kept(board=self.SAME)
        self.assertEqual(self.begin("scan", self.SAME, None), ([35.14, 43.8], None))

    def test_another_guide_has_read_it(self):
        g = self.guide()
        self.see(self.guide(), self.NEW)
        g.wish, g.shelf.look = "scan", lambda: None  # the list of scans is looked through beside, and writes into the folder that goes when this is over
        with self.assertRaises(st.Stop):
            g.home()
        self.assertEqual(g.board, self.NEW)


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

    def scan(self, mode, frames, between=lambda g, i: None, more=False):
        g = self.guide()
        g.pick(mode)
        g.run, g.without, g.shown, g.more, g.had = Head(self.at), True, [], more, [0] * more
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

    def covered(self, frames, opened, mode="world", more=False, alive=lambda n: True, between=lambda g, i: None):
        """A scan whose coverage check says there is something at the bearing 110: "open", "gone", or nothing, by `opened(n)`, n: frames taken
        from there. `alive(n)`: whether its program is."""
        class Covered:
            red, lines, trouble, helped, forgot = np.ones((3, 3)), [], None, False, []
            seen, ended, open, missed, lost = 0, False, [], None, 0.0
            place = {"at": [180 + 200 * np.cos(np.radians(110)), 225 + 200 * np.sin(np.radians(110)), 140.0], "cm2": 12.0, "up": 30, "high": 140, "far": 270.0}

            def side(self, at):
                return int(np.degrees(np.arctan2(at[1] - 225, at[0] - 180)) % 360 // 45)

            def add(self, px, axes, at, now):
                self.seen += self.side([at[0], 450 - at[1]]) == 2

            def look(self, now):
                is_ = opened(self.seen)
                self.open, self.lost = [self.place] * (is_ == "open"), 12.0 * (is_ == "gone")
                self.missed, self.helped = 12.0 * len(self.open), self.helped or bool(self.open)
                return True

            def alive(self, now):
                return alive(self.seen)

            def forget(self, since, now, all):
                self.forgot.append(all)

            def done(self, now, since):
                return not self.open or not self.alive(now)

            def end(self):
                self.ended = True

        self.cov = Covered()
        with mock.patch.object(st.cover.Cover, "of", lambda *a: self.cov):
            return self.scan(mode, frames, between, more)

    ROUND = [result(45 * side + 20) for side in range(8) for _ in range(100)]

    def test_a_scan_goes_on_until_the_thing_is_covered(self):
        with mock.patch.object(st, "note") as said:
            g = self.covered(self.ROUND + [result(290)] * 300 + [result(110)] * 300, lambda n: "open" if n < 200 else "")
        self.assertEqual(self.cov.seen, 202)          # the third frame after the last hole closed is the last
        at = g.shown[1000]
        self.assertEqual((at["scan"]["to"], sum(x >= 1 for x in at["scan"]["sides"])), (2, 7))
        self.assertIn("12 cm². Go to the blinking side. Hold the phone 14 cm above the table.", at["text"])
        self.assertEqual(dict(at["nums"])["still to scan, cm²"], "12")
        self.assertTrue(self.cov.ended and not len(g.eyes.red))
        self.assertLess(sum("Not all of the object" in str(c) for c in said.call_args_list), 3)

    def test_a_hole_the_laser_does_not_take_does_not_hold_the_scan(self):
        g = self.covered(self.ROUND + [result(110)] * 900, lambda n: "open" if n < 400 else "gone")
        self.assertLess(abs(self.cov.seen - 402), 2)
        self.assertEqual(g.run.asked[-2:], ["SCAN_STOP", "PHOTOS_STOP"])

    def test_a_scan_that_goes_on_with_another_needs_the_holes_alone(self):
        self.assertLess(len(self.covered([result(110)] * 900, lambda n: "open" if n < 60 else "", more=True).shown), 70)

    def test_it_needs_all_sides_where_no_hole_is_known(self):
        for opened, alive in ((lambda n: "", lambda n: True), (lambda n: "open", lambda n: n < 5)):           # nothing is missing; the program broke down
            self.assertEqual(len(self.covered([result(110)] * 300, opened, more=True, alive=alive).shown), 300)
            self.assertLess(len(self.covered(self.ROUND + [result(110)] * 300, opened, more=True, alive=alive).shown), 800)

    def test_it_does_not_end_while_the_person_is_asked_about_the_board(self):
        def moved(g, i):
            g.run.boardless.update(moved=int(i > 850), needs_board=i > 850)

        g = self.covered(self.ROUND + [result(110)] * 900, lambda n: "open" if n < 190 else "", between=moved)
        self.assertEqual((g.shown[-1]["title"], len(g.shown), self.cov.forgot), ("The board moved", 1700, [True]))

    def test_with_a_flash_the_tracker_allows_more(self):
        fast = [result(speed=230, gate=7)] * 40
        self.assertIn("the limit is 80", self.scan("world", fast).shown[-1]["small"])
        with mock.patch.dict(Head.SAYS, limits=[200.0, 40.0]):
            self.assertIn("230 mm/s, the limit is 200", self.scan("world", fast).shown[-1]["small"])

    def test_what_the_stream_does_is_on_the_screen(self):
        shown = self.scan("world", [result()] * 5).shown[-1]
        self.assertEqual(shown["alert"], "")
        nums = dict(shown["nums"])
        self.assertEqual((nums["engine, ms"], nums["delay, ms"], nums["film, Mbit/s"]), ("5", "-", "20.0"))
        self.assertEqual(nums["flash, ms (burnt out)"], "0.30 (0%), 1.20 (31%)")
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

    def test_a_flash_that_is_not_to_stay_as_it_is_is_asked_for(self):
        for auto, two, more in ((False, None, []), (True, None, ["--auto-flash"]), (True, 4.0, ["--auto-flash", "--two-flashes", "4"])):
            g = self.guide()
            g.a.auto_flash, g.a.two_flashes = auto, two
            begun = []
            with mock.patch.object(g, "aim"), mock.patch.object(g, "start", lambda name, *f, more=(): begun.append([*f, *more]) or (9.0, True)):
                g.dark()
            self.assertEqual(begun, [["a=1500", "d=2500", *more]])
            # the laser's step leaves a stream without them: that is not a scan's
            for args, same in (([], not more), (more, True)):
                g.run = Namespace(p=Namespace(args=["wsl.exe", "-c", "exec host 'live' '--flash' 'd=2500' " + " ".join(f"'{x}'" for x in args)]))
                self.assertEqual(g.lit_so(), same)
            g.run = None
            self.assertFalse(g.lit_so())

    def test_before_the_leds_flicker_somebody_has_to_say_that_nobody_is_at_risk(self):
        for rate, two, says in ((30, None, "30 times a second, and 15 times"), (30, 4.0, "15 times a second, all the time"), (15, None, "15 times a second, and 7 times"), (15, 4.0, "7 times a second, all the time")):
            g = self.guide()
            g.RATE, g.a.two_flashes = rate, two
            begun = []
            self.warned.clear()
            with mock.patch.object(g, "aim"), mock.patch.object(st.time, "sleep"), mock.patch.object(g, "still_bright"), mock.patch.object(g, "start", lambda *f, more=(): begun.append(len(self.warned)) or (9.0, len(begun) > 1)):
                g.dark()                    # begun twice, for it was too bright once
            self.assertEqual((begun, len(self.warned)), ([1, 1], 1))
            u = self.warned[0]
            self.assertIn(says, u["text"])
            self.assertIn("photosensitive epilepsy", u["text"])
            self.assertEqual((u["path"][u["step"]], [b[0] for b in u["buttons"]]), ("Lights", ["next", "home"]))

    def test_nothing_flashes_while_the_question_is_asked(self):
        self.dark_when_asked(self.guide())

    def test_the_warning_waits_for_the_word_and_another_word_leaves_the_step(self):
        g = self.guide()
        agree = AGREE.__get__(g)
        g.wish = "next"
        agree()
        g.wish = "home"
        self.assertRaises(st.Stop, agree)

    def test_a_lamp_that_is_switched_on_is_on_the_screen(self):
        for strobe in ({"flash": {"outshone": True}}, {"a": {"flash": {"outshone": False}}, "b": {"flash": {"outshone": True}}}):
            self.assertTrue(st.Guide.outshone({"last_second": {"strobe": strobe}}) and st.Guide.outshone({"strobe": strobe}))
        self.assertFalse(st.Guide.outshone({}) or st.Guide.outshone({"strobe": {"flash": {}, "a": None}}))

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


class Covered(Made):
    LENS, PLANE, BOARD = {"fx": 1000, "fy": 1000, "cx": 720, "cy": 540, "dist": [0.1, -0.2, 0, 0, 0]}, {"n": [0, 0.8, 0.6], "d": 240.0}, {"squares_x": 8, "squares_y": 10, "square_mm": 45}
    # answers each question with the next of what it was told, as ../postscan/sofar.py does
    PROGRAM = """import json, sys, numpy as np, pathlib
at = pathlib.Path(sys.argv[1]); (at / "work").mkdir()
for r in json.loads((pathlib.Path(__file__).parent / "say.json").read_text()):
    z = np.load(sys.stdin.readline().strip())
    if "why" not in r:
        np.savez(at / "work/mesh.npz", R=np.eye(3), o=np.array([180.0, 225, 0]))
        np.save(at / "work/open.npy", np.ones((len(z["P"]), 3), "f4"))
        (at / "report.json").write_text(json.dumps({"gaps": r}))
    print("a word of a library's " + json.dumps(r) + "\\n{ and half of one\\nand a whole one {}", flush=True)
"""

    def cover(self, *say):
        (self.at / "say.json").write_text(json.dumps(say))
        (self.at / "sofar.py").write_text(self.PROGRAM)
        with mock.patch.object(st.cover, "SOFAR", self.at / "sofar.py"):
            c = st.cover.Cover(sys.executable, self.LENS, self.PLANE, (360, 450))
        self.addCleanup(c.end)
        return c

    def answered(self, c, now):
        c.trouble, end = None, st.time.monotonic() + 20
        while not c.look(now) and c.trouble is None and st.time.monotonic() < end:
            st.time.sleep(0.02)

    def told(self, c, now, **places):
        """The answer to a question asked just now: from each of these places so many cm2."""
        at = {"north": [0, 200, 140], "beside": [90, 180, 140], "high": [0, 160, 260], "above": [0, 180, 215], "east": [200, 10, 140]}
        c.asked = now
        for t in c.tries:
            t.asked = t.n
        return self.come(c, now, {k: at[k] for k in places}, places)

    def come(self, c, now, at, cm2):
        (c.folder / "work").mkdir(exist_ok=True)
        np.savez(c.folder / "work/mesh.npz", R=np.eye(3), o=np.array([180.0, 225, 0]))
        np.save(c.folder / "work/open.npy", np.ones((4, 3), "f4"))
        (c.folder / "report.json").write_text(json.dumps({"gaps": {"stand": [{"place_mm": at[k], "up_deg": 35, "shows_cm2": v} for k, v in cm2.items()]}}))
        return c.take({}, now)

    def looked(self, c, bearing, n, now, up=35):
        """So many frames from there."""
        a, u = np.radians(bearing), np.radians(up)
        for _ in range(n):
            c.add(np.array([[700.0 + 5 * k, 500] for k in range(9)]), np.eye(3), [180 + 250 * np.cos(u) * np.cos(a), 225 - 250 * np.cos(u) * np.sin(a), -250 * np.sin(u)], now)

    def test_the_line_lies_where_the_laser_met_the_thing(self):
        c = self.cover()
        p = st.Pose(result(110))
        thing = np.array([[180.0 + x, 225.0, 0.0] for x in (-20, 0, 25)])            # on the engine's board; then on the sheet of light through them
        Y = (thing - p.at) @ p.axes
        c.n, c.d = np.linalg.svd(Y - Y.mean(0))[2][2], 0.0
        c.n = np.cross(Y[2] - Y[0], [0.1, 1.0, 0.3])
        c.d = float(c.n @ Y[0])
        px = st.cv2.projectPoints(Y, np.zeros(3), np.zeros(3), c.K, c.dist)[0][:, 0]
        with mock.patch.object(st.cover, "THIN", 1):
            c.add(px, p.axes, p.at, 5.0)
        t, X, eye = c.lines[0]
        self.assertLess(np.abs(X - [[180.0 + x, 225.0, 0.0] for x in (-20, 0, 25)]).max(), 0.01)
        self.assertAlmostEqual(eye[2], 300 * np.sin(np.radians(50)), places=2)       # z up

    def test_it_is_asked_again_and_again_and_ends_when_nothing_is_open(self):
        hole = {"missed_cm2": 30.0, "out_of_reach_cm2": 18.0, "stand": [{"place_mm": [0, 200, 140], "up_deg": 35, "shows_cm2": 12.0}]}
        c = self.cover({"why": "too few laser points"}, hole, hole | {"missed_cm2": 18.0, "stand": []})
        p = st.Pose(result())
        for t in (100.0, 101.0):
            c.add(np.array([[700.0 + 5 * k, 500] for k in range(30)]), p.axes, p.at, t)
        self.assertFalse(c.look(110.0) or c.asked)          # too early
        self.answered(c, 121.0)
        self.assertEqual((c.trouble, c.missed, c.done(121.0, 120.0)), ("too few laser points", None, True))
        self.answered(c, 130.0)
        self.assertEqual((c.missed, len(c.red), c.done(131.0, 130.0)), (12.0, 20, False))
        np.testing.assert_allclose(c.open[0]["at"], [180, 425, 140])
        self.answered(c, 140.0)
        self.assertEqual((c.missed, c.done(141.0, 130.0)), (0.0, True))
        c.end()
        self.assertFalse(c.folder.exists())
        with mock.patch.object(st.cover, "SOFAR", self.at / "sofar.py"):         # one that goes on with it knows something at once
            more = st.cover.Cover(sys.executable, self.LENS, self.PLANE, (360, 450), c.lines)
        self.addCleanup(more.end)
        more.add(np.zeros((0, 2)), p.axes, p.at, 200.0)
        more.look(200.1)
        self.assertTrue(more.asked)

    def alive(self):
        c = self.cover()
        p = mock.patch.object(c, "alive", lambda now: True)
        p.start()
        self.addCleanup(p.stop)
        return c

    def test_where_scanning_on_does_not_help_a_place_is_given_up(self):
        c = self.alive()
        self.told(c, 10.0, north=20.0, east=9.0)
        self.assertEqual((c.missed, c.side(c.open[0]["at"]), c.side(c.open[1]["at"])), (29.0, 2, 0))
        self.looked(c, 200, 400, 11.0)           # from another side it does not count, nor from far above
        self.looked(c, 90, 400, 11.0, up=70)
        self.told(c, 12.0, north=20.0, east=9.0)
        self.looked(c, 100, 250, 13.0)
        self.told(c, 14.0, north=18.5, east=9.0)       # a little less: it helps
        self.looked(c, 100, 250, 15.0)
        self.told(c, 16.0, north=18.4, east=9.0)
        self.assertEqual((len(c.open), c.lost), (2, 0))
        self.looked(c, 100, 60, 17.0)
        self.told(c, 18.0, north=18.3, east=9.0)       # 310 frames, and nothing came of them
        self.assertEqual((c.missed, c.lost, c.done(18.0, 9.0)), (9.0, 18.3, False))
        self.told(c, 20.0, north=18.3)
        self.assertEqual((c.missed, c.lost, c.done(20.0, 9.0)), (0, 18.3, True))
        self.told(c, 22.0, north=3.0)
        self.assertEqual((c.missed, c.lost), (3.0, 0))

    def test_a_place_that_changes_is_not_given_up(self):
        for way in ([dict(north=3.0), dict(), dict(north=25.0)],                                                        # done, and later another hole there
                    [dict(north=x) for x in (5.0, 30.0, 24.0, 18.0, 12.0, 8.0)],                                       # more of the thing is known, then it gets less
                    [dict(north=20.0, beside=4.0), dict(north=4.0, beside=18.0), dict(north=16.0, beside=4.0), dict(north=4.0, beside=14.0)]):      # to and fro
            c = self.alive()
            for k, places in enumerate(way):
                self.told(c, 10.0 + k, **places)
                self.assertEqual((len(c.open), c.lost), (len(places), 0), way[:k + 1])
                self.looked(c, 80, 350, 10.5 + k)

    def test_of_two_places_near_each_other_each_is_tried(self):
        for other, bearing in (("high", 90), ("above", 90), ("beside", 90)):          # 24 and 15 deg over it, 27 round the board
            c = self.alive()
            self.told(c, 10.0, **{"north": 12.0, other: 9.0})
            self.looked(c, bearing, 310, 11.0)
            self.told(c, 12.0, **{"north": 12.0, other: 9.0})
            self.assertEqual(([p["cm2"] for p in c.open], c.lost), ([9.0], 12.0), other)

    def test_what_was_missing_before_the_board_moved_is_forgotten(self):
        c = self.alive()
        self.looked(c, 100, 5, 9.0)
        self.told(c, 10.0, north=20.0)
        self.looked(c, 100, 5, 12.0)
        c.asked, c.trouble = 13.0, "x"
        c.forget(11.0, 14.0, True)
        self.assertEqual((len(c.lines), c.open, c.missed, len(c.red)), (5, [], None, 0))
        self.assertFalse(c.take({"why": "y"}, 15.0) or c.done(16.0, 9.0) or c.open)       # its answer is of what was before
        self.assertTrue(self.told(c, 17.0, north=20.0) and c.open)

    def test_where_the_board_is_turned_to_a_hole_it_stays_on_the_screen(self):
        c = self.alive()
        self.told(c, 10.0, north=20.0)
        self.looked(c, 100, 280, 12.0)
        c.asked = 13.0
        c.forget(11.0, 14.0, False)
        self.assertEqual((len(c.open), c.missed, len(c.red)), (1, 20.0, 4))
        self.assertTrue(self.come(c, 15.0, {"north": [0, 200, 140]}, {"north": 20.0}))
        self.looked(c, 100, 280, 16.0)
        self.told(c, 17.0, north=20.0)
        self.assertEqual(c.lost, 0)

    def test_a_program_that_is_not_there_or_ended_holds_nothing(self):
        cal = self.at / "cal"
        self.assertIsNone(st.cover.Cover.of("none", cal, self.BOARD))
        (cal / "live_intrinsics.json").write_text(json.dumps(self.LENS))
        (cal / "laser_plane.json").write_text(json.dumps(self.PLANE))
        self.assertIsNone(st.cover.Cover.of(str(self.at / "none.exe"), cal, self.BOARD))
        c = self.cover()
        c.p.wait(20)
        c.look(10.0)
        self.assertTrue(c.done(10.0, 9.0) and c.trouble.startswith("it ended"))
        with mock.patch.object(c, "p", Namespace(poll=lambda: None)):                  # one that hangs
            c.asked = 10.0
            self.assertEqual((c.alive(60.0), c.alive(71.0)), (True, False))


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


def tracker(**more):
    """What a phone's tracker says once the place is learnt (android/core/host/src/boardless.rs)."""
    return {"why": None, "moved": 0, "needs_board": False, "pose": "map", "points": 400, "looked": 500, "views": 25, "views_needed": 25, "learnt_s": 10, "limits": [200.0, 40.0], "ms": 7.0} | more


class Pairs(Made):
    """The guide with two phones: http://127.0.0.1:9 is given first, and is the left one."""

    A, B = "http://127.0.0.1:9", "http://127.0.0.1:19"
    CAN = {"stream": {"clock": True, "imu": {"kinds": [1, 2, 3, 4]}}, "stream_refusal": None}
    B_IN_A = {"r": [[0.96, 0, -0.28], [0, 1, 0], [0.28, 0, 0.96]], "t_mm": [144.0, 0, 42.0]}

    def setUp(self):
        super().setUp()
        vars(self.a).update(second=self.B, readout_ns=29_650_000, readout_ns_b=20_000_000, long_side=1440, bitrate=None, host="host", mode=None)

    def pair(self):
        first = self.guide()
        first.phones = 2
        g = tp.Pair(tp.settings(self.a), of=first)
        g.phones, g.said = 2, []
        g.voice.say = lambda text, **_: g.said.append(text)
        return g

    def answer(self, g, a=None, b=None, can=(None, None)):
        """What the phones say of themselves."""
        for url, more, c, n in ((self.A, a, can[0], 1), (self.B, b, can[1], 2)):
            g.bench.saw[url] = ({}, {}) if more == {} else ({"state": "ready", "ms": 5, "device": {"battery_pct": 90, "model": "M", "phone_number": n}} | (more or {}), c or self.CAN)
        g.bench.phone, g.bench.strobe = g.bench.saw[self.A][0], {"late_max_us": 3}

    def made(self, **more):
        """The files of a calibration of two phones."""
        at = self.at / "cal/two"
        lens = {"fx": 1000.0, "fy": 1000.0, "cx": 720.0, "cy": 540.0, "dist": [0.0] * 5, "width": 1440, "height": 1080, "rms_px": 0.25, "focus_diopters": 2.0}
        for e in "ab":
            (at / e).mkdir(parents=True, exist_ok=True)
            for name, o in (("live_intrinsics.json", lens), ("laser_plane.json", {"n": [1.0, 0, 0], "d": 75.0 if e == "a" else -75.0, "rms_mm": 0.1}), ("boardless.json", {"camera": lens})):
                (at / e / name).write_text(json.dumps(o))
        told = {"schema": "easyscanner.pair.v1", "b_in_a": self.B_IN_A, "baseline_mm": 150.0, "sure": {"turn_deg": 0.01, "shift_mm": 0.05}, "views": 600, "held_out_px": 0.3, "laser": {"apart_mm": 0.05, "apart_deg": 0.02}, "a": {"width": 1440, "height": 1080, "fx": 1000.0, "phone_number": 1}, "b": {"width": 1440, "height": 1080, "fx": 1000.0, "phone_number": 2}}
        (at / "pair.json").write_text(json.dumps(told | more))


class Choice(Pairs):
    """One phone or two, and what is said of them."""

    def test_two_can_be_picked_only_where_a_second_was_given(self):
        self.a.second = None
        g = self.guide()
        self.assertEqual((g.heads()["heads"]["two"], g.heads()["heads"]["n"]), (False, 1))
        self.assertIn("--phone twice", g.heads()["heads"]["why"])
        g.hear("phones", "2")
        self.assertEqual((g.phones, g.leads()), (1, True))

    def test_the_choice_changes_the_guide_and_is_kept(self):
        g = self.guide()
        stage = st.Stage(g)
        self.assertTrue(g.leads())
        g.hear("phones", "2")
        self.assertFalse(g.leads())
        stage.over(g.mode, None)
        two = stage.guide
        self.assertIsInstance(two, tp.Pair)
        self.assertTrue(two.leads() and two.eyes is g.eyes and two.two[1].on and two.shelf is g.shelf)
        self.assertEqual((g.kept()["phones"], self.guide().phones, [e.of for e in two.two]), (2, 2, ["eye=a&", "eye=b&"]))
        two.hear("phones", "1")
        stage.over(two.mode, None)
        self.assertEqual((stage.guide, g.kept()["phones"], g.eyes.of, g.eyes.on, two.two[1].on), (g, 1, "", True, False))      # the second phone's picture is not asked for any more
        self.assertIs(g.eyes.scene, g.eyes)

    def test_the_scan_tool_walks_with_one(self):
        import room

        class Tool(st.Guide):
            LEADS, HEADS = {"tool"}, room.Room.HEADS

        g = self.guide(Tool)
        g.mode, g.phones = "tool", 2
        self.assertTrue(g.leads())
        self.assertEqual((g.heads()["heads"]["two"], g.heads()["heads"]["n"]), (False, 1))

    def test_what_a_phone_lacks_is_said_and_nothing_is_ready(self):
        self.made()
        g = self.pair()
        self.assertEqual([k[0] for k in g.kit()], [None, None, None, True])
        self.answer(g)
        s = g.start_screen()
        self.assertEqual(([k[0] for k in s["kit"]], s["ready"], s["begin"][0]), ([True] * 4, True, "scan"))
        self.assertIn("Number 1", s["kit"][0][2])
        self.assertEqual((s["kit"][0][1], s["kit"][1][1]), ("Left phone, a", "Right phone, b"))
        no = {"stream": None, "stream_refusal": "no manual exposure"}
        for b, can, word in (({}, None, "Not answering"), (None, no, "no manual exposure"), (None, {"stream": {"clock": True, "imu": {"kinds": [2]}}}, "gyroscope"), (None, {"stream": {"clock": True, "imu": None}}, "gyroscope"),
                             (None, {"stream": {"imu": {"kinds": [1, 2]}}}, "too old"), (None, {"record": None}, "too old"), ({"state": "error", "last_error": "in use"}, None, "in use")):
            self.answer(g, b=b, can=(None, can))
            s = g.start_screen()
            self.assertEqual((s["kit"][1][0], s["ready"]), (False, False), word)
            self.assertIn(word, s["kit"][1][2])
            self.assertTrue(s["text"])
        g.bench.saw[self.B] = ({"state": "ready"}, {})          # what it can is not known yet
        self.assertEqual((g.kit()[1][0], g.start_screen()["ready"]), (None, False))

    def test_the_bench_asks_both_and_what_they_can_once(self):
        g, asked = self.pair(), []

        def http(method, url, limit):
            asked.append(url)
            if url.startswith(self.B) and len(asked) > 6:
                raise OSError
            return 200, b"{}" if url.endswith("status") else b'{"stream": null}'

        with mock.patch.object(st, "http", http):
            for _ in range(2):
                self.assertTrue(g.bench.ask("phone", self.A + "/status"))
            self.assertEqual(sorted(x.rsplit("/", 1)[1] for x in asked), ["capabilities"] * 2 + ["status"] * 4)
            g.bench.ask("phone", self.A + "/status")
        self.assertEqual((g.bench.saw[self.B], bool(g.bench.saw[self.A][0])), (({}, {}), True))

    def test_two_phones_with_one_number_are_said(self):
        g = self.pair()
        self.answer(g, b={"device": {"phone_number": 1}})
        self.assertIn("same number", g.kit()[1][2])

    def test_the_phones_are_swapped(self):
        self.made()
        g = self.pair()
        self.answer(g)
        g.kept(iso=100, iso_b=300)
        g.hear("swap", "swap")
        self.assertEqual((g.urls, g.shows(0), g.called(1), [g.kept()[k] for k in ("iso", "iso_b", "left")]), ([self.B, self.A], 2, "right phone (1)", [300, 100, self.B]))
        self.assertEqual([e.phone for e in g.two], [self.B, self.A])
        self.assertIs(g.two[1].scene, g.eyes)
        ok, text = g.calibrated()
        self.assertEqual((ok, "other way round" in text), (False, True))
        self.assertEqual(self.pair().urls, [self.B, self.A])
        g.run = Head(self.at)
        g.hear("swap", "swap")
        self.assertEqual(g.urls, [self.B, self.A])                # not while they stream
        g.run = None
        g.hear("swap", "swap")
        self.assertTrue(g.calibrated()[0])

    def test_a_calibration_and_its_age(self):
        g = self.pair()
        self.assertEqual((g.calibrated()[0], g.start_screen()["begin"][0]), (False, "calibrate"))
        self.made()
        ok, text = g.calibrated()
        self.assertTrue(ok)
        for part in ("today", "0.25 and 0.25 px", "150.0 mm apart", "0.05 mm", "if a phone was taken out of the mount"):
            self.assertIn(part, text)
        for wrong in ({"a": {"width": 1440, "height": 1080, "fx": 1001.5, "phone_number": 1}}, {"a": {"width": 1080, "height": 1440, "fx": 1000.0, "phone_number": 1}}, {"a": {"width": 1440, "height": 1080, "fx": 1000.0, "phone_number": 5}}, {"sure": None}):
            self.made(**wrong)
            g.known = None, None
            self.answer(g)
            self.assertFalse(g.calibrated()[0], wrong)
        self.made()
        (self.at / "cal/two/b/boardless.json").unlink()
        g.known = None, None
        self.assertFalse(g.calibrated()[0])

    def test_one_phone_s_calibration_is_another(self):
        self.made()
        self.assertFalse(self.guide().calibrated()[0])
        (self.at / "cal/live_intrinsics.json").write_text(json.dumps({"rms_px": 0.3}))
        (self.at / "cal/laser_plane.json").write_text(json.dumps({"rms_mm": 0.4}))
        self.assertTrue(self.guide().calibrated()[0] and self.pair().calibrated()[0])

    def test_the_command_line(self):
        p, rest = st.parser(""), ["--strobe", "s", "--config", "c", "--out", str(self.at / "now/run")]
        with mock.patch.object(st, "serve"), mock.patch.object(st.Stage, "go", lambda s: None), mock.patch.object(st.sys, "stdout"):
            for phones, first, second in ((["http://a/"], "http://a", None), (["http://a/", "http://b"], "http://a", "http://b")):
                a = p.parse_args([x for u in phones for x in ("--phone", u)] + rest)
                st.lead(lambda a: mock.Mock(LEADS=set()), a)
                self.assertEqual((a.phone, a.second), (first, second))
            for phones in (["a", "b", "c"], ["http://a", "http://a/"]):
                self.assertRaises(SystemExit, st.lead, None, p.parse_args([x for u in phones for x in ("--phone", u)] + rest))


class CodeOfTwo(Pairs):
    def test_two_phones_are_calibrated_again_for_another_board(self):
        self.made()
        g = self.pair()
        self.answer(g)
        self.assertTrue(g.calibrated()[0], g.calibrated()[1])
        with mock.patch.object(st.boardcode, "read", lambda x: dict(ByItsCode.NEW)):
            self.assertTrue(g.another_board(np.zeros((4, 4), np.uint8)))
        self.assertEqual((g.calibrated()[0], "another board" in g.calibrated()[1]), (False, True))
        g.kept(board=g.board)
        self.assertTrue(g.calibrated()[0], g.calibrated()[1])
        self.assertEqual((g.CALIBRATED in g.FLOWS["calibrate"], g.FLOWS["calibrate"].index(g.CALIBRATED)), (True, 4))


class Twofold(Pairs):
    """What two say, as one word."""

    def test_what_holds_one_phone_holds_the_mount(self):
        h = tp.Held()
        at = lambda t, a, b: h({k: v for k, v in (("a", a), ("b", b)) if v}, t)  # noqa: E731
        learning = tracker(needs_board=True, pose="board", learnt_s=4, views=20)
        self.assertEqual((at(1, learning, tracker())["needs_board"], at(1, learning, tracker())["learnt_s"]), (True, 4))      # the other is waited for
        self.assertFalse(at(2, tracker(), tracker())["needs_board"])
        s = at(3, tracker(needs_board=True, pose="lost", points=0), tracker())
        self.assertEqual((s["needs_board"], s["pose"], s["points"]), (False, "map", 400))
        self.assertEqual(at(4, tracker(pose="lost"), tracker(pose="lost"))["pose"], "lost")
        self.assertTrue(at(5, learning, learning)["needs_board"])
        self.assertIsNone(at(6, tracker(why="no gyroscope"), tracker())["why"])
        self.assertEqual(at(7, tracker(why="x"), tracker(why="x"))["why"], "x")
        self.assertEqual(at(8, None, None), {})
        self.assertEqual(at(9, tracker(limits=[100.0, 30.0]), tracker())["limits"], [200.0, 40.0])

    def test_one_phone_is_not_waited_for_for_ever(self):
        h, slow = tp.Held(), tracker(needs_board=True)
        self.assertEqual([h({"a": tracker(), "b": slow}, t)["needs_board"] for t in (0.1, 10, 16, 17)], [True, True, False, False])

    def test_a_board_moved_is_one_move_though_both_notice(self):
        h = tp.Held()
        self.assertEqual(h({"a": tracker(), "b": tracker(moved=2)}, 1)["moved"], 0)
        s = h({"a": tracker(moved=1, needs_board=True, left_out_s=1.5), "b": tracker(moved=2)}, 10)
        self.assertEqual((s["moved"], s["needs_board"], s["left_out_s"]), (1, True, 1.5))      # though the other has not noticed yet
        self.assertEqual(h({"a": tracker(moved=1), "b": tracker(moved=3)}, 12)["moved"], 1)
        self.assertEqual(h({"a": tracker(moved=1), "b": tracker(moved=4)}, 40)["moved"], 2)      # the first missed this one

    def test_the_mount_is_where_either_phone_says(self):
        rig, turn = tp.Rig({"b_in_a": self.B_IN_A}), np.array(self.B_IN_A["r"])
        a = st.Pose(result(250))
        there = rig.places(0, a)
        for (p, k), (q, m) in zip(there, rig.places(1, Namespace(at=there[1][0], axes=a.axes @ turn))):
            np.testing.assert_allclose(p, q, atol=1e-6)
            np.testing.assert_allclose(k, m, atol=1e-6)
        x = np.array([10.0, 20, 300])                    # a thing before the right camera is where the left one has it by b_in_a
        np.testing.assert_allclose(there[1][0] + a.axes @ turn @ x, a.at + a.axes @ (turn @ x + self.B_IN_A["t_mm"]), atol=1e-6)

    def live(self, g, says):
        """`Both` with a host that is none: it answers with `says(line)`."""
        run = tp.Both.__new__(tp.Both)
        run.a, run.guide, run.eyes, run.second, run.hold, run.p = g.a, g, g.eyes, {}, tp.Held(), Namespace(poll=lambda: None, args=["d=2500"])
        g.run = run
        p = mock.patch.object(st.Live, "ask", lambda self, line, limit=90: says(line))
        p.start()
        self.addCleanup(p.stop)
        return run

    def host(self, gone=(), **joint):
        """`status` as easyscanner-host pair gives it."""
        one = lambda raw: {"boardless": tracker(), "numbers": {"cloud_raw": raw, "cloud_points": raw // 2}, "messages": {}, "last_second": {"frames": 15, "bytes": 1_000_000, "engine_ms": {"median": 12.0}, "result_ms": None}}  # noqa: E731
        return {"pair_id": "p", "capture_dir": "/mnt/c/x/p", "eyes": {"a": one(1000), "b": one(600)}, "joint": {"watch": None, "problem": None, "adjust": {"confirmed": 700}} | joint, "strobe": {"overlap_ms": 4.1}, "gone": [{"eye": e, "why": "why"} for e in gone]}

    def test_the_host_s_status_as_that_of_one(self):
        g = self.pair()
        s = self.live(g, lambda line: self.host()).status()
        self.assertEqual((s["numbers"]["cloud_raw"], s["last_second"]["frames"], s["adjust"]["confirmed"], s["engine_dir"], s["gone"]), (1600, 30, 700, "/mnt/c/x/p/joint", {}))
        g.saw = [(st.time.monotonic(), result(), 0), None]
        nums = dict(g.numbers(result(), s, s["boardless"]))
        self.assertEqual((nums["points"], nums["confirmed twice"], nums["corners"], nums["frames accepted"], nums["points held"], nums["engine, ms"], nums["both open, ms"]), ("1,600", "700", "30 / -", "90% / -", "400 / 400", "12", "4.1"))
        s = self.live(g, lambda line: self.host(gone="b")).status()
        self.assertEqual(dict(g.numbers(result(), s, s["boardless"]))["points held"], "400 / -")

    def test_a_phone_that_drops_out_is_said_once_and_its_coming_back(self):
        g, now = self.pair(), {"gone": ()}
        self.answer(g)
        run = self.live(g, lambda line: self.host(**now))
        g.now, clock = "scan", [100.0]
        with mock.patch.object(st.time, "monotonic", lambda: clock[0]):
            for gone in ((), "b", (), "b", "b", "b", "b", "b", "b", (), "b", "b", "b", "b", "b"):      # the first time it is there again at once
                clock[0] += 0.7
                now["gone"] = gone
                s = run.status()
                self.assertEqual(g.marks()[1]["mark"] == "Gone", bool(gone))
            away = "The right phone (2) dropped out. The scan goes on with the other."
            self.assertEqual((g.said, g.second({})["news"]), ([away, "The right phone (2) is back.", away], away))
        self.assertEqual((s["last_second"]["frames"], s["boardless"]["points"]), (15, 400))
        self.assertIn("by the left phone (1) alone", g.held(result(), s["boardless"], True, None)[1])

    def test_why_there_is_no_flash_is_said_once(self):
        g, clock = self.pair(), [100.0]
        self.answer(g)
        run = self.live(g, lambda line: self.host() | {"strobe": {"problem": "phone b: the phone cannot read the board's clock" if 101 < clock[0] < 110 else None}})
        with mock.patch.object(st.time, "monotonic", lambda: clock[0]):
            for _ in range(20):
                clock[0] += 0.7
                run.status()
        self.assertEqual(g.said, ["The flash waits. The right phone (2): the phone cannot read the board's clock."])

    def test_a_lamp_that_comes_on_is_told_and_no_flash_waits_for_it(self):
        g, clock = self.pair(), [100.0]
        self.answer(g)
        why = "the two phones are not joined, each goes by itself: the room outshines the flash in the pictures of phone b: darken it"
        run = self.live(g, lambda line: self.host() | {"strobe": {"problem": why, "a": {"flash": {"outshone": False}}, "b": {"flash": {"outshone": True}}}})
        with mock.patch.object(st.time, "monotonic", lambda: clock[0]):
            for _ in range(20):
                clock[0] += 0.7
                run.status()
        self.assertEqual(g.said, ["The two phones are not joined, each goes by itself: the room outshines the flash in the pictures of the right phone (2): darken it."])

    def test_nothing_that_joins_them_is_said_once_and_only_in_a_scan(self):
        for joint in (None, {"failed": "a panic"}, {"failed": ""}):
            g, clock = self.pair(), [100.0]
            run = self.live(g, lambda line: self.host() | {"joint": joint if clock[0] > 105 else {"watch": None}})
            with mock.patch.object(st.time, "monotonic", lambda: clock[0]):
                for now, says in (("laser", 0), ("scan", 1)):
                    g.now, clock[0] = now, 100.0
                    for _ in range(20):
                        clock[0] += 0.7
                        run.status()
                    self.assertEqual(len(g.said), says, (joint, now))
            self.assertIn("both films are whole", g.said[0])

    def test_what_is_waited_for_ends_with_the_stream(self):
        g = self.pair()
        g.run = mock.Mock(status=lambda: {}, text=lambda: "")
        g.away = {1: None}
        g.tend(100.0)
        g.split, g.unjoined = "they do not agree", (1.0, True)
        g.close()
        self.assertEqual((g.gone_at, g.away, g.split, g.unjoined), (None, {}, None, None))
        g.run, g.away = mock.Mock(status=lambda: {}, text=lambda: ""), {1: None}
        g.tend(200.0)                                  # another stream, and the phone gone again: it is waited for anew
        self.assertEqual(g.gone_at, 200.0)

    def test_the_board_s_seconds_are_passed_on(self):
        self.made()
        g = self.pair()
        self.assertEqual(g.beside("scan"), ["--boardless"])
        g.a.board_s = 20.0
        self.assertEqual((g.beside("scan"), g.beside("plane")), (["--boardless", "--board-s", "20.0"], []))

    def test_the_room_has_to_be_darker_for_two(self):
        g = self.pair()
        g.run = mock.Mock(text=lambda: "The room outshines the flash")
        with mock.patch.object(g, "pause"):
            g.still_bright(1.2)
        self.assertEqual((g.ui["title"], "twice as dark" in g.ui["text"], "twice as dark" in g.ui["text"].split("With two phones")[0]), ("Still too bright", True, False))
        g.show(title="Hold still", text="Hold the phone over the board.")
        self.assertEqual(g.ui["text"], "Hold the phones over the board.")

    def test_a_command_is_for_both(self):
        g = self.pair()
        run = self.live(g, lambda line: {"a": "scanning...", "b": "no lens", "joint": "x"} if line == "SCAN_START" else {"a": "done", "b": "done"} if line == "X" else {"a": "photos on: 1"})
        self.assertFalse(run.ask("SCAN_START").startswith("scanning"))         # the one that did not is not hidden behind the other
        self.assertEqual((run.ask("X"), run.ask("PHOTOS_START {}")), ("done", "photos on: 1"))

    def test_the_host_is_started_with_both(self):
        g = self.pair()
        g.hear("swap", "swap")
        self.made()
        with mock.patch.object(st.Live, "begin") as begun, mock.patch.object(st.Live, "text", lambda self: ""), mock.patch.object(g, "aim"), mock.patch.object(g, "frames", lambda s: iter([])), mock.patch.object(g, "close"):
            for name in ("scan", "plane"):
                g.isos = [120, None]
                self.assertRaises(st.Trouble, g.start, name, "a=300", "d=2500")
        scan, plane = (c.args[0] for c in begun.call_args_list)
        of = lambda args, k: args[args.index(k) + 1]  # noqa: E731
        self.assertEqual((scan[:3], of(scan, "--iso"), of(scan, "--iso-b"), of(scan, "--readout-ns"), of(scan, "--readout-ns-b")), (["pair", self.B, self.A], "120", "200", "20000000", "29650000"))
        self.assertTrue("--boardless" in scan and "--boardless" not in plane and "--fps" not in scan)
        self.assertEqual((Path(of(scan, "--calibrations")).name, Path(of(plane, "--calibrations")).name), ("cal", "two-new"))
        self.assertEqual([x for x in scan if "=" in x], ["a=300", "d=2500"])

    def test_what_the_strobe_says_of_either(self):
        weak = "strobe: phone b: the flash's moment cannot be measured (it adds 0.4 of 255 levels to the picture: too weak, or the room too bright): going by the clocks alone"
        well, step = "strobe: phone a: the flash's moment measured 2 times: +2.77 ms\n", "strobe: flashing in step: both phones"
        for log, level, title, lit in ((well + weak, 12.0, "The right phone (2) can’t see the flash", None), (well + weak, 180.0, None, False), ("strobe: every row of both phones is open together for 1.2 ms at most", 12.0, "One flash cannot reach both phones", None),
                                       (well + step, 100.0, None, True), (well + "strobe: phone b: the flash's moment measured. The room outshines the flash\n" + step, 100.0, None, False)):
            g = self.pair()
            self.answer(g)
            for e in g.two:
                e.levels = [level] * 25
            with mock.patch.object(g, "aim"), mock.patch.object(tp, "Both", return_value=mock.Mock(text=lambda log=log: log)), mock.patch.object(g, "frames", lambda s: iter([result()] * 3)):
                if title:
                    with self.assertRaises(st.Trouble) as e:
                        g.start("scan", "a=300")
                    self.assertEqual(e.exception.title, title)
                else:
                    self.assertEqual(g.start("scan", "a=300")[1], lit)

    def test_each_phone_is_locked_at_the_focus_of_its_own_lens(self):
        self.made()
        f = self.at / "cal/two/b/live_intrinsics.json"
        f.write_text(json.dumps(json.loads(f.read_text()) | {"focus_diopters": 1.5}))
        g, asked = self.pair(), []

        def http(method, url, body=None, limit=20):
            asked.append((url, body))
            return 200, json.dumps({"mode": "locked", "profile": {"focus_diopters": 2.0}}).encode()

        with mock.patch.object(st, "http", http):
            g.aim()
        self.assertEqual(([x for x in asked if x[1]], g.focuses), ([(self.B + "/profile", {"focus_diopters": 1.5})], [2.0, 1.5]))

    def test_the_phones_moved_on_the_mount(self):
        self.made()
        g = self.pair()
        self.answer(g)
        run = self.live(g, lambda line: self.host(watch="phone b turned by 0.4 deg against phone a"))
        g.now = "scan"
        run.status(), run.status()
        self.assertEqual((g.said, g.watch), (["The phones moved on the mount."], "the right phone (2) turned by 0.4 deg against the left phone (1)"))
        self.assertTrue(g.second({})["watch"]["scans"])
        g.run = None
        self.assertEqual((g.calibrated()[0], g.start_screen()["begin"][0]), (False, "calibrate"))
        self.assertEqual(self.pair().watch, g.watch)              # the next time the guide is started too
        g.hear("fine", "fine")
        run.status()
        self.assertEqual((g.watch, g.calibrated()[0], self.pair().watch, len(g.said)), (None, True, None, 1))


class ScanOfTwo(Pairs):
    """A scan whose frames come from the one phone and the other in turn, thirty a second of a clock that is made up."""

    def scan(self, frames, between=lambda g, i: None, mode="world", cov=None):
        """`frames`: (which phone, its result)."""
        self.made()
        g = self.pair()
        self.answer(g)
        g.pick(mode)
        head, clock = Head(self.at), [1000.0]
        head.hold = tp.Held()
        g.run, g.without, g.shown, g.more, g.says, g.gone, g.problem_ = head, True, [], False, {"a": tracker(), "b": tracker()}, (), None

        def status():
            s = {"gone": dict.fromkeys(g.gone, "why"), "joint": {"problem": g.problem_}, "eyes": {e: {"boardless": b} for e, b in g.says.items()}, "boardless": head.hold({e: b for e, b in g.says.items() if e not in g.gone}, clock[0]), "numbers": {}, "capture_dir": str(self.at / "p"), "engine_dir": str(self.at / "p/joint")}
            g.heed(s)
            return s

        head.status = status

        def given(limit=None):
            for i, (which, h) in enumerate(frames):
                clock[0] += 1 / 30
                g.at, g.looked, g.two[which].came = which, clock[0], clock[0]
                for what, there in (("board", h[st.H["corners"]] >= 4), ("line", h[st.H["laser"]] >= 20)):
                    if there:
                        g.good[which][what] = clock[0]
                between(g, i)
                g.check()
                yield h
                g.shown.append(g.ui | {"marks": [m["mark"] for m in g.marks()]})

        with mock.patch.object(g, "frames", given), mock.patch.object(g, "place", lambda: None), mock.patch.object(st.time, "monotonic", lambda: clock[0]), mock.patch.object(st.cover.Cover, "of", lambda *a: cov):
            g.scan()
        return g

    @staticmethod
    def blind():
        h = result(gate=1)
        h[st.H["cam"]:st.H["cam"] + 6], h[st.H["corners"]], h[st.H["laser"]] = np.nan, 0, 0
        return h

    def test_a_phone_that_lost_its_way_is_marked_and_no_alarm(self):
        def lost(g, i):
            g.says["b"] = tracker(pose="lost", needs_board=True) if 60 <= i < 200 else tracker()

        frames = [(k % 2, self.blind() if k % 2 and 60 <= k < 200 else result(270)) for k in range(300)]
        g = self.scan(frames, lost)
        self.assertEqual({(u["title"], u["tone"]) for u in g.shown}, {("Steady", "ok")})
        self.assertEqual((g.shown[150]["marks"], g.shown[40]["marks"], g.shown[-1]["marks"]), (["", "Lost its way"], ["", ""], ["", ""]))
        self.assertTrue(all(len(u["scan"]["heads"]) == 2 for u in g.shown))
        self.assertIn("by the left phone (1) alone", g.shown[150]["holds"][1])
        both = self.scan([(k % 2, self.blind()) for k in range(200)], lambda g, i: g.says.update(a=tracker(pose="lost"), b=tracker(pose="lost")))
        self.assertEqual(both.shown[-1]["title"], "Lost, go back a little")

    def test_the_place_on_the_screen_does_not_jump_when_one_is_lost(self):
        frames = [(k % 2, self.blind() if k % 2 else result(270)) for k in range(100)]
        at = [u["scan"]["at"] for u in self.scan(frames).shown]
        self.assertLess(np.ptp(np.array(at), 0).max(), 1.0)

    def test_too_fast_is_too_fast_for_both(self):
        fast = [(k % 2, result(270, gate=7, speed=230)) for k in range(100)]
        self.assertEqual(self.scan(fast).shown[-1]["title"], "Slow down")
        one = [(k % 2, result(270, gate=7 if k % 2 else 0, speed=150)) for k in range(100)]
        self.assertEqual(self.scan(one).shown[-1]["title"], "Steady")

    def test_no_line_is_marked_where_it_is_missing(self):
        h = result(270)
        h[st.H["laser"]] = 0
        self.assertEqual(self.scan([(k % 2, h if k % 2 else result(270)) for k in range(100)]).shown[-1]["marks"], ["", "No line"])

    def test_it_ends_once_both_together_have_seen_all_sides_and_goes_on_with_one(self):
        def drops(g, i):
            g.gone = "b" if i > 300 else ()

        turn = [result(45 * side + 20) for side in range(8) for _ in range(100)]
        g = self.scan([(k % 2, h) for k, h in enumerate(turn)])
        self.assertLess(len(g.shown), 800)
        self.assertEqual((g.shown[-1]["scan"]["sides"], g.captures, g.folder), ([1] * 8, [self.at / "p"], self.at / "p/joint/sessions/scan1"))
        g = self.scan([(k % 2 if k < 300 else 0, h) for k, h in enumerate(turn)], drops)
        self.assertEqual((g.shown[-1]["scan"]["sides"], sum("dropped out" in x for x in g.said), g.shown[-1]["marks"]), ([1] * 8, 1, ["", "Gone"]))

    def test_while_the_two_contradict_each_other_nothing_counts(self):
        why, got, forgot = "The two phones do not agree where they are, by 9 mm: phone b?", [], []
        cov = mock.Mock(red=np.zeros((0, 3)), trouble=None, open=[], lines=[], missed=None, lost=0, helped=False, add=lambda px, axes, at, now, which: got.append(now), look=lambda now: False, done=lambda *a: True, forget=lambda *a: forgot.append(a))

        def odds(g, i):
            g.problem_ = why if 200 <= i < 400 else None

        # a side needs 90 frames: they contradict each other from the 110th on, the host says so at the 200th
        g = self.scan([(k % 2, result(290 if k < 110 else 20 if k < 400 else 65)) for k in range(520)], odds, cov=cov)
        sides = lambda i: [k for k, x in enumerate(g.shown[i]["scan"]["sides"]) if x > 0]  # noqa: E731
        self.assertEqual((g.shown[190]["title"], g.shown[300]["title"], g.shown[300]["tone"], g.shown[-1]["title"]), ("Steady", "Show both phones the board", "lost", "Steady"))
        self.assertEqual((bool(g.shown[190]["text"]), g.shown[300]["text"]), (True, ""))               # no way to go meanwhile
        self.assertEqual((sides(190), sides(390), sides(-1)), ([0, 6], [6], [1, 6]))
        self.assertFalse([t for t in got if 1000 + 230 / 30 < t < 1000 + 399 / 30])
        self.assertEqual((len(forgot), forgot[0][2]), (1, False))
        self.assertEqual(g.said.count("Show both phones the board"), 1)
        self.assertIn("the right phone (2)?", g.news[0])

    def test_what_is_missing_is_counted_by_the_lines_of_both(self):
        got = []
        cov = mock.Mock(red=np.zeros((0, 3)), trouble=None, open=[], lines=[], missed=None, lost=0, helped=False, add=lambda px, axes, at, now, which: got.append(which), look=lambda now: False, done=lambda *a: True)
        self.scan([(k % 2, result(270)) for k in range(40)], cov=cov)
        self.assertEqual((got.count(0), got.count(1)), (20, 20))

    def test_the_search_is_told_how_far_apart_the_phones_are(self):
        self.made()
        g = self.pair()
        g.rig = tp.Rig({"b_in_a": self.B_IN_A})
        (self.at / "cal/live_intrinsics.json").write_text((self.at / "cal/two/a/live_intrinsics.json").read_text())
        (self.at / "cal/laser_plane.json").write_text((self.at / "cal/two/a/laser_plane.json").read_text())
        for guide, apart in ((g, 150.0), (self.guide(), 0.0)):
            with mock.patch.object(st.cover.subprocess, "Popen"):
                c = guide.covering([])
                self.addCleanup(st.cover.shutil.rmtree, c.folder, True)
                c.add(np.array([[970.0, 300 + 20 * k] for k in range(9)]), st.Pose(result(110)).axes, st.Pose(result(110)).at, 1.0)
                c.ask(2.0)
            with np.load(c.folder / "points.npz") as z:
                self.assertAlmostEqual(float(z["apart"]), apart)

    def test_each_line_is_read_by_its_own_camera(self):
        self.made()
        of = lambda b: tp.cover.Cover.of("none", self.at / "cal/two/a", CONFIG["board"], [], b)  # noqa: E731
        with mock.patch.object(st.cover.subprocess, "Popen"):
            c = of(self.at / "cal/two/b")
            self.assertIsNone(of(self.at / "cal/none"))
        self.addCleanup(st.cover.shutil.rmtree, c.folder, True)
        p = st.Pose(result(110))
        px = np.array([[970.0, 300 + 20 * k] for k in range(9)])
        c.add(px, p.axes, p.at, 1.0)                 # the sheet x = 75 in the left one's frame: a quarter to the right of its middle that is 300 mm away
        c.add(np.c_[1440 - px[:, 0], px[:, 1]], p.axes, p.at, 1.0, 1)
        self.assertEqual(len(c.lines), 2)
        for (_, X, _), side in zip(c.lines, (75.0, -75.0)):
            Y = (np.c_[X[:, 0], 450 - X[:, 1], -X[:, 2]] - p.at) @ p.axes
            np.testing.assert_allclose(Y[:, 0], side, atol=0.01)
            np.testing.assert_allclose(Y[:, 2], 300, atol=0.01)


class CalibrationOfTwo(Pairs):
    def test_nothing_of_the_pair_flashes_while_the_question_is_asked(self):
        self.dark_when_asked(self.pair())

    def test_both_maps_are_filled_and_the_prompt_goes_to_what_is_missing(self):
        g = self.pair()
        self.answer(g)
        for e in "ab":
            (g.new / "two" / e).mkdir(parents=True)
        g.run = mock.Mock(status=lambda: {"capture_dir": str(self.at / "film")})
        clock, k_, maps, shown, view = [0.0], [0], {}, [], (np.zeros((20, 3), np.float32), np.zeros((20, 2), np.float32))

        def look(self, h, corners, numbered, now):
            """Every frame is of the next slice; the right phone does not see the board before the two hundredth."""
            i = maps.setdefault(id(self), len(maps))
            if i == 1 and k_[0] < 200:
                return False
            self.cells[k_[0] // 2 % 17] += 1
            self.good += 1
            self.area += 1
            self.views.append(view)
            return True

        def frames():
            for k in range(10 ** 6):
                clock[0] += 1 / 30
                k_[0], g.at = k, k % 2
                yield result()
                shown.append(g.ui)

        with mock.patch.object(g, "frames", frames), mock.patch.object(tp.Map, "look", look), mock.patch.object(g, "drawn", lambda h, kind: np.zeros((40, 2))), mock.patch.object(g, "pause", lambda s: None), mock.patch.object(tp, "FILM", 200), mock.patch.object(tp, "BOTH", 100), \
                mock.patch.object(st.time, "monotonic", lambda: clock[0]), mock.patch.object(tp, "lens", lambda views, size: {"fx": 1000.0, "rms_px": 0.4}):
            g.camera()
        self.assertEqual([m["to"] is None for m in shown[150]["maps"]], [True, False])              # the left one's is full: it is asked for the right one's
        self.assertIn("right phone (2)", shown[150]["small"])
        self.assertIn("more of film", shown[-1]["small"])
        self.assertTrue(598 <= len(shown) <= 602, len(shown))                                       # two hundred frames of the right one too
        self.assertEqual((g.kept()["films"], [(g.new / "two" / e / "live_intrinsics.json").is_file() for e in "ab"]), ([str(st.windows(str(self.at / "film")))], [True, True]))

    def test_a_map_takes_a_view_of_each_slice(self):
        m, got = tp.Map(), (np.zeros((20, 3), np.float32), np.random.default_rng(0).uniform([0, 0], [700, 500], (20, 2)).astype(np.float32))
        h = result()
        h[0], h[1] = 1440, 1080
        self.assertFalse(m.look(h, np.zeros((8, 2)), None, 1.0))
        for k in range(5):
            self.assertTrue(m.look(h, np.zeros((30, 2)), lambda *a: got, 2.0 + k))
        self.assertEqual((sum(m.cells), len(m.views), m.good, m.covered < 12), (st.NEED, st.NEED, 5, True))
        h[st.H["speed"]] = 400
        m.look(h, np.zeros((30, 2)), lambda *a: got, 9.0)
        self.assertEqual((m.good, len(m.views)), (6, st.NEED))

    def test_the_lens_from_its_views(self):
        k, rng = np.array([[1100.0, 0, 710], [0, 1100, 530], [0, 0, 1]]), np.random.default_rng(1)
        grid = np.array([[x * 45, y * 45, 0.0] for y in range(1, 10) for x in range(1, 8)], np.float32)
        views = [(grid, tp.cv2.projectPoints(grid, rng.uniform(-0.6, 0.6, 3), np.array([-180.0, -225, 420]) + rng.uniform(-30, 30, 3), k, np.zeros(5))[0][:, 0].astype(np.float32)) for _ in range(30)]
        o = tp.lens(views, (1440, 1080))
        self.assertAlmostEqual(o["fx"], 1100, delta=2)
        self.assertLess(o["rms_px"], 0.05)

    def films(self, g, *names):
        for f in names:
            (self.at / f).mkdir()
        g.kept(films=[str(self.at / f) for f in names])
        for e in "ab":
            (g.new / "two" / e).mkdir(parents=True)
            (g.new / "two" / e / "live_intrinsics.json").write_text("{}")

    def program(self, g, *lines, fails=False):
        """../pair/calibrate.py in short: it says `lines` and writes its files, or refuses."""
        def run(*command):
            self.command = [str(x) for x in command]
            yield from lines
            if fails:
                raise st.subprocess.CalledProcessError(1, "x")
            self.made()
            to = Path(command[command.index("--out") + 1])
            for f in [*(self.at / "cal/two").glob("*/*.json"), self.at / "cal/two/pair.json"]:
                f.replace(to / f.relative_to(self.at / "cal/two"))
        return mock.patch.object(g, "program", run)

    def test_the_mount_from_both_films(self):
        g, shown = self.pair(), []
        self.answer(g)
        self.films(g, "one", "two")
        g.kept(watch="it moved")
        g.watch, g.flow, g.now = "it moved", "calibrate", "mount"
        with self.program(g, "step 1 of 5: the board in the pictures", "  a detail", "step 4 of 5: the laser's plane"), mock.patch.object(g, "pause", mock.Mock(side_effect=st.Stop("next"))), mock.patch.object(g, "show", lambda *a, real=g.show, **k: (real(*a, **k), shown.append(g.ui))):
            self.assertRaises(st.Stop, g.mount)
        self.assertEqual((self.command[3:5], [u["progress"] for u in shown if u["small"].startswith("step")]), ([str(self.at / "one"), str(self.at / "two")], [0.02, 0.6]))
        nums = dict(g.ui["nums"])
        self.assertEqual((nums["camera errors, px"], nums["cameras apart, mm"], nums["planes apart, mm"], g.ui["buttons"][0][0]), ("0.25 / 0.25", "150.0", "0.05", "next"))
        self.assertTrue(g.calibrated()[0])
        self.assertEqual((g.watch, g.kept()["watch"], g.kept()["films"], g.new.exists()), (None, None, None, False))

    def test_a_refusal_leaves_the_calibration_before_it(self):
        self.made(baseline_mm=151.0)
        g = self.pair()
        self.answer(g)
        self.films(g, "one", "two")
        g.flow, g.now = "calibrate", "mount"
        with self.program(g, "step 4 of 5: the laser's plane", "Phone b hardly saw the laser's line on the board.", fails=True), self.assertRaises(st.Trouble) as e:
            g.mount()
        g.trouble(e.exception)
        self.assertEqual((g.ui["text"], g.ui["error"], "step 4" in g.ui["details"], [b[0] for b in g.ui["buttons"]]), ("The right phone (2) hardly saw the laser's line on the board.", "", True, ["laser", "calibrate", "home"]))
        self.assertIn("151.0 mm", g.calibrated()[1])

    def test_a_step_without_what_comes_before_it(self):
        g = self.pair()
        for step in (g.laser, g.mount):
            with self.assertRaises(tp.Missing) as e:
                step()
            g.flow, g.now = "calibrate", "laser"
            g.trouble(e.exception)
            self.assertEqual(g.ui["buttons"][0][0], "calibrate")

    def test_the_laser_is_seen_by_both(self):
        g, clock, shown = self.pair(), [0.0], []
        self.answer(g)
        self.films(g, "one")
        said = {"a": "3 lines: go nearer", "b": "alike"}

        def start(*_):
            g.run = mock.Mock(status=lambda: {"gone": {}, "eyes": {e: {"messages": {"plane": x}} for e, x in said.items()}, "capture_dir": str(self.at / "two")})
            return 3.0, True

        def frames(limit=None):
            for k in range(3000):
                clock[0] += 1 / 30
                g.at = k % 2
                said.update({"a": "SAVED: rms 0.2 mm"} if k == 300 else {"b": "SAVED: rms 0.3 mm"} if k == 900 else {})
                yield result()
                shown.append(g.ui)

        with mock.patch.object(g, "start", start), mock.patch.object(g, "pause", lambda s: None), mock.patch.object(g, "frames", frames), mock.patch.object(st.time, "monotonic", lambda: clock[0]):
            g.laser()
            self.assertEqual((shown[100]["title"], shown[600]["title"]), ("Nearer and further: different heights are needed", "Turn the phones: the lines are too much alike"))
            self.assertTrue(900 < len(shown) < 930, len(shown))
            self.assertEqual(len(g.kept()["films"]), 2)
            said.update(a="x", b="NOT saved: 3 mm")
            with self.assertRaises(st.Trouble) as e:
                g.laser()
        self.assertIn("right phone (2)", e.exception.text)

    def test_a_phone_that_is_gone_is_waited_for_and_not_for_ever(self):
        g = self.pair()
        self.answer(g)
        g.run = mock.Mock(status=lambda: {}, text=lambda: "")
        for t, away in ((100.0, {}), (101.0, {1: None}), (130.0, {1: None}), (135.0, {}), (136.0, {1: None})):
            g.away = away
            g.tend(t)
        with self.assertRaises(st.Trouble) as e:
            g.tend(180.0)
        self.assertIn("right phone (2)", e.exception.title)


def standing(left=0.0, away=0.0, high=350.0):
    """A result of a phone that stands upright over the board, its screen towards the person at the near edge, and looks at the middle: so many mm
    to the person's left, away from him, and up. Its sensor lies on its side in it: the picture's x goes down the phone, its y to the left."""
    at = np.array([180.0 - left, 225 + away, high])
    z = np.array([180.0, 225, 0]) - at
    z /= np.linalg.norm(z)
    right = np.cross(z, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    m = np.diag([1, -1, -1]) @ np.stack([np.cross(z, right), -right, z], 1)
    h = result()
    h[0], h[1] = 1440, 1080
    h[st.H["cam"]:st.H["cam"] + 3] = [at[0], 450 - at[1], -at[2]]
    h[st.H["euler"]:st.H["euler"] + 3] = np.degrees([np.arctan2(m[2, 1], m[2, 2]), -np.arcsin(m[2, 0]), np.arctan2(m[1, 0], m[0, 0])])
    return h


class Upright(Pairs):
    """What is shown agrees with the hand: the pictures come as the sensor has them, and the phones stand on the mount."""

    MOUNT = {"r": [[1, 0, 0], [0, 0.91, 0.41], [0, -0.41, 0.91]], "t_mm": [0.0, -172.0, 50.0]}      # as in cad/two-phones: b to the right, which is up in the sensor's picture

    def turned(self, *orientations, **calibration):
        if calibration:
            self.made(**calibration)
        g = self.pair()
        self.answer(g, can=[self.CAN | {"sensor_orientation": q} for q in orientations] or (None, None))
        g.known = None, None
        return g

    def test_the_dot_goes_where_the_hand_goes(self):
        turn = self.turned(90, 90).turns()[0]
        for left, away, x, y in ((80, 0, -1, 0), (-80, 0, 1, 0), (0, 80, 0, -1), (0, -80, 0, 1)):
            m = tp.Map()
            m.look(standing(left, away), np.zeros((30, 2)), lambda *a: None, 1.0)
            dot = tp.upright(m.dot, turn)
            self.assertGreater(np.dot(dot, (x, y)), 0.2, (left, away))
            self.assertLess(abs(np.dot(dot, (y, x))), 0.02)
            self.assertAlmostEqual(np.hypot(*dot), np.hypot(*m.dot))
            cell = tp.Map.WHERE[st.Pose(standing(left, away)).cell()]          # and the slice under it is on that side too
            self.assertGreater(np.dot(tp.upright(cell, turn), (x, y)), 0.2)

    def test_how_the_pictures_are_turned(self):
        self.assertEqual(self.turned().turns(), [1, 1])                         # an app that does not say: as nearly every phone has it
        self.assertEqual(self.turned(270, 90).turns(), [3, 1])
        self.assertEqual(self.turned(0, 0).turns(), [0, 0])
        self.assertEqual([m["turn"] for m in self.turned(90, 270).marks()], [1, 3])
        self.assertEqual(self.turned(90, 90, b_in_a=self.MOUNT).turns(), [1, 1])
        flat = {"r": [[0.91, 0, -0.41], [0, 1, 0], [0.41, 0, 0.91]], "t_mm": [172.0, 0.0, 50.0]}          # phones on their sides, beside each other along the picture's x
        self.assertEqual(self.turned(90, 90, b_in_a=flat).turns(), [0, 0])
        self.assertEqual(self.turned(90, 90, b_in_a=flat | {"t_mm": [-172.0, 0.0, 50.0]}).turns(), [2, 2])
        over = {"r": [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], "t_mm": [172.0, 0.0, 0.0]}                        # the one the other way up
        self.assertEqual(self.turned(90, 90, b_in_a=over).turns(), [0, 2])

    def test_the_phones_stand_on_the_stage(self):
        g = self.turned(90, 90, b_in_a=self.MOUNT)
        g.rig, g.run = tp.Rig({"b_in_a": self.MOUNT}), Namespace(hold=tp.Held())
        stage = g.together(standing(0, -200, 300), 0, None, 1.0)[2]
        a, b = stage["heads"]
        for head in (a, b):
            self.assertGreater(head["up"][2], 0.3)                               # the upper end is up, and away from the person
            self.assertGreater(head["up"][1], 0.3)
            self.assertLess(abs(np.dot(head["up"], head["look"])), 1e-6)
        self.assertGreater(b["at"][0] - a["at"][0], 150)                         # the right one is on the person's right
        self.assertLess(abs(b["at"][2] - a["at"][2]), 60)

    def test_the_small_picture_in_the_list_is_upright(self):
        for name, q, shape in (("one", 90, (480, 360)), ("two", 0, (360, 480))):
            c = self.at / "now/run" / name
            (c / "a").mkdir(parents=True)
            (c / "pair.json").write_text("{}")
            (c / "a/capture.json").write_text(json.dumps({"camera": {"sensor_orientation": q}}))
            film = np.zeros((90, 120, 3), np.uint8)
            film[:, :40] = 255                                                   # what is on the left comes to the top
            s = shelf.Shelf(self.at / "now")
            with mock.patch.object(shelf.Shelf, "_moment", staticmethod(lambda *a: ("film", 0))), mock.patch.object(shelf.cv2, "VideoCapture", lambda f: mock.Mock(retrieve=lambda: (True, film))):
                self.assertTrue(s._picture(c, c / "joint/sessions/s"))
            im = st.cv2.imread(str(s.keep / f"{name}.jpg"), 0)
            self.assertEqual(im.shape, shape)
            self.assertGreater(im[:60].mean() if q else im[:, :60].mean(), 200)


class PageOfTwo(Pairs):
    def test_both_pictures_are_given_each_once(self):
        g = self.pair()
        self.answer(g)
        g.now, g.ui = "scan", dict(st.BLANK)
        g.two[1].give(np.full((6, 8, 3), 90, np.uint8), result(), np.zeros(3, "<f4").tobytes(), (1440, 1080), 5)
        j = g.second({"m": 0})
        self.assertEqual((j["b"]["n"], j["b"]["size"], bool(j["b"]["jpg"]), [m["number"] for m in j["two"]]), (1, (1440, 1080), True, [1, 2]))
        self.assertNotIn("jpg", g.second({"m": 1})["b"])
        self.assertEqual(self.guide().second({}), {})

    def test_the_frames_of_both_come_and_say_whose(self):
        g, whose = self.pair(), []
        g.run, g.trace, picture = Head(self.at), lambda *a: None, np.zeros((4, 4, 3), np.uint8)
        g.now, g.ui = "scan", dict(st.BLANK)
        it = g.frames(5)
        with mock.patch.object(g, "check", lambda: g.two[len(whose) % 2].give(picture, result(speed=float(len(whose))))):
            for _ in range(4):
                h = next(it)
                self.assertIs(h, g.two[g.at].h)
                whose.append(g.at)
        self.assertEqual(whose, [0, 1, 0, 1])
        self.assertTrue(g.good[1]["line"] and g.looked)

    def test_the_cloud_of_two_is_the_one_with_the_laser_fitted(self):
        two, one = self.at / "p/joint/sessions/s", self.at / "c.engine/sessions/s"
        fit = lambda mm: {"fit": {"visits_apart_before_mm": 1.0, "visits_apart_after_mm": mm}}  # noqa: E731
        for at, file, mm in ((two, "scan_adjusted_laser", 0.2), (one, "scan_adjusted", 0.3)):
            at.mkdir(parents=True)
            (at / "adjust.json").write_text(json.dumps({"adjusted": fit(0.3), "adjusted_laser": fit(0.2)}))
            for name, n in (("scan", 100), ("scan_adjusted", 200), ("scan_adjusted_laser", 300)):
                ply.write(at / f"{name}.ply", np.random.default_rng(0).uniform(0, [100, 50, 20], (n, 3)))
            self.assertEqual((shelf.cloud_of(at).stem, shelf.fit_of(at)["visits_apart_after_mm"]), (file, mm))
            g = self.pair()
            g.folder, g.captures, g.opened = at, [self.at / "c"], True
            with mock.patch.object(g, "check", mock.Mock(side_effect=st.Stop("home"))):
                self.assertRaises(st.Stop, g.result)
            nums = dict(g.ui["nums"])
            self.assertEqual((g.file.stem, nums["points"], nums["after the fit, mm"]), (file, "300" if at == two else "200", f"{mm:.2f}"))
        (two / "scan_adjusted_laser.ply").unlink()            # the part does not face enough ways for it
        self.assertEqual((shelf.cloud_of(two).stem, shelf.fit_of(two)["visits_apart_after_mm"]), ("scan_adjusted", 0.3))
        (one / "adjust.json").unlink()
        self.assertEqual(shelf.fit_of(one), {})

    def test_where_nothing_joined_them_what_one_has_is_shown(self):
        p = self.at / "now/run/20261230-130000-abc"
        (p / "b.engine/sessions/scan1").mkdir(parents=True)
        (p / "joint/sessions/scan1").mkdir(parents=True)
        (p / "pair.json").write_text(json.dumps({"started_utc": "2026-12-30T13:00:00Z"}))
        s = shelf.Shelf(self.at / "now")
        self.assertIsNone(s.session(p))
        ply.write(p / "b.engine/sessions/scan1/scan.ply", np.random.default_rng(0).uniform(0, [100, 50, 20], (400, 3)))
        s.look()
        self.assertEqual((s.session(p), [(r["points"], r["phones"]) for r in s.rows]), (p / "b.engine/sessions/scan1", [(400, 2)]))
        g = self.pair()
        with mock.patch.object(st.Guide, "scan", lambda self: self.__dict__.update(folder=p / "joint/sessions/scan1", captures=[p])):
            g.scan()
        self.assertEqual((g.folder, g.captures), (p / "b.engine/sessions/scan1", [p]))       # the gaps and the model are of the whole pair all the same

    def test_a_scan_of_two_is_one_row(self):
        p = self.at / "now/run/20261230-120000-abc"
        for e in "ab":
            (p / e).mkdir(parents=True)
            (p / e / "capture.json").write_text(json.dumps({"started_utc": "2026-12-30T12:00:00Z"}))
        (p / "pair.json").write_text(json.dumps({"schema": "easyscanner.pair_capture.v1", "started_utc": "2026-12-30T12:00:00Z"}))
        (p / "joint/sessions/scan1").mkdir(parents=True)
        self.made()                                    # its pair.json is no scan
        g = self.pair()
        g.shelf = shelf.Shelf(self.at / "now")
        g.shelf.look()
        self.assertEqual(g.shelf.rows, [])             # nothing came of it yet
        ply.write(p / "joint/sessions/scan1/scan_adjusted.ply", np.random.default_rng(0).uniform(0, [100, 50, 20], (500, 3)))
        g.shelf.look()
        g.shelf.note(p.name, mode="board")
        u = g.of_two(g.start_screen())
        self.assertEqual([(r["id"], r["points"], u["mode_names"][r["mode"]]) for r in u["scans"]], [(p.name, 500, "Board-driven, two phones")])
        one = self.guide()
        one.shelf = g.shelf
        one.open(p.name)                               # either guide opens it
        self.assertEqual((one.captures, one.folder, one.wish, one.shelf.known[p.name]["mode"]), ([p], p / "joint/sessions/scan1", "open", "board"))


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
        for f in ("strobed.py", "strobed.html", "shelf.py", "twophones.py"):
            text = (Path(__file__).parent / f).read_text(encoding="utf8")
            self.assertFalse([c for c in text if "\u0400" <= c <= "\u04ff"], f)


if __name__ == "__main__":
    unittest.main()
