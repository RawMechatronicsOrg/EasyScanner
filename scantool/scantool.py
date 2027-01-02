"""Scan Tool: point the phone at a room and it is built on the PC's screen while you walk. The third way to scan, and the one for
those who like to tinker: it wants the flash board, a PC with graphics cards and a model set up by hand (README.md).

  python scantool.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --farm FARM.json --out DIR
  python scantool.py check --farm FARM.json
  python scantool.py try CAPTURE --calibrations DIR --farm FARM.json --out DIR

The first is the guide, research/lines/strobed.py, with this mode picked: http://127.0.0.1:8770. `check` tells of each card
whether it comes up and how fast it is. `try` needs no phone: a walk filmed before goes through the host as if it came now.
`--no-board`, of the first and of `try`: there is no board anywhere, the laser gives the size. The start screen asks for it too.
"""

import argparse
import copy
import http.client
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from farm import Farm, Job, cards

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "research" / "lines"))
import room  # noqa: E402
import shelf  # noqa: E402
import strobed  # noqa: E402
from strobed import Stop, Trouble, note, number  # noqa: E402

BY_MAP = 73  # of a result's header: the pose is the map's (android/core/engine/src/frame_out.rs)
PORT = 8772  # where build.py answers
WAKING = 125  # s a card has to come up; build.py goes on without those that take longer

# ── a walk with no board anywhere ──

TRUE_TO = "on the walks tried the size was within 3 %"  # what the screens say of such a room, all of them from here
BESIDE = {"sharp", "light", "camera", "laser"}  # the steps on the board, whatever the walk after them goes without
LINE = 20  # points of the laser's line in a picture: with fewer it is not seen
SPOT = "Point at something with a pattern on it, a metre or a metre and a half away, the laser’s line on it, and move the phone slowly sideways, a hand’s width."
BACK = "Go back to where you began", "it takes out what has drifted"
FAR = 15.0  # m walked, and it is said to go back
WORDS = {"hold": "Hold the phone still", "ready": "A metre from something that is not blank. If a lamp is on, leave it on for now: the camera is made ready.", "catch": "Catching the flash: hold the phone still, a metre from something that is not blank.",
         "lamps": "The lamp and anything else that shines there. Outdoors it has to be night. This screen dims by itself.",
         "part": "Do the LEDs light all that the camera sees? Hold the phone straight at something flat, a metre away; it is tried again.", "part_say": "The flash does not reach all of the picture. Hold the phone straight at something flat, a metre away.",
         "bright": "It is brighter there than the flash. Turn off the lamp and any screen in view, or go where it is darker; it is tried again.", "bright_say": "It is still too bright. Turn off the lamp, or go where it is darker.",
         "unlit": ["Is the 12 V supply to the controller on?", "Do the LEDs point where the camera looks?", "Is there something a metre away? In the open the flash lights nothing.", "Is a lamp on, or is it not night yet? They may outshine the flash."],
         "not_dark": ["Is a lamp, a screen or a window in view?", "Outdoors: is it night?", "Do the LEDs point where the camera looks?"],
         "walk": "Walk slowly, sideways, along what you scan. See every place from more than one side, and come back to where you began. Put a hand over the camera to finish."}


class Young:
    """What to tell the person while the first map of a walk with no board is too young to tell poses, by the host's word of it some times a second."""

    def __init__(self):
        self.aside, self.went, self.falls, self.full = 0.0, None, [], None

    def __call__(self, b, now):
        """(tone, title, more of it, how far it is, 0 to 1)"""
        g = b.get("growing") or {}
        need = g.get("aside_needed_mm") or 50.0  # nobody knows it before the laser has told how far off things are
        part = lambda name, of: min(1.0, (g.get(name) or 0) / of)  # noqa: E731
        aside, points, depths = part("aside_mm", need), part("points", g.get("points_needed") or 80), part("depths", g.get("depths_needed") or 30)
        done, at = (aside + points + depths + part("fits", g.get("fits_needed") or 3)) / 4, g.get("aside_mm") or 0.0
        if self.went is None or at > self.aside + 2:
            self.aside, self.went = at, now
        elif self.aside > 10 and at < 0.5 * self.aside:  # it could not be followed, and is begun again
            self.falls, self.aside, self.went = [*self.falls, now][-2:], at, now
        self.full = None if aside < 1 else now if self.full is None else self.full
        if (b.get("line") or 0) < LINE:
            return "board", "The laser’s line is not seen", "Nearer, or something less dark.", None
        wide = self.full is not None and now - self.full > 2  # it has gone aside enough, and that alone did not do
        if len(self.falls) > 1 and now - self.falls[0] < 20 or wide and points < 1:
            return "board", "Too plain", "Point at something with more on it.", done
        if wide and depths < 1:
            return "turn", "The laser’s line on the pattern", "It tells how far off that is.", done
        if aside < 1 and now - self.went > 5:
            return ("board", "Too plain", "Point at something with more on it.", done) if points < 0.15 and now - self.went > 12 else ("turn", "Sideways, not only turning", "A hand’s width, past something with a pattern on it.", done)
        return "turn", "Slowly sideways", SPOT, done


def settings(a):
    """What the guide of the table was started with, for a room: its focus is another, so its calibrations are its own, and it takes
    more light."""
    b = copy.copy(a)
    b.calibrations = str(Path(a.calibrations) / "room")
    Path(b.calibrations).mkdir(parents=True, exist_ok=True)
    b.led_us, b.bitrate, b.focus, b.seconds, b.show, b.rate = room.FILMED["led_us"], a.bitrate or room.FILMED["bitrate"], room.FOCUS, 240, None, None
    return b


def ask(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=3) as r:
        return r.read()


class Line:
    """A connection to build.py that stays: what several programs ask thirty times a second would take a port of this PC each time, and hold it for minutes."""

    def __init__(self):
        self.lock, self.c = threading.Lock(), None

    def ask(self, path):
        with self.lock:
            if self.c and self.c.port != PORT:
                self.c = None
            for kept in (True, False) if self.c else (False,):  # one that was closed meanwhile is opened anew, once
                self.c = self.c if kept else http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
                try:
                    self.c.request("GET", path)
                    r = self.c.getresponse()
                    b = r.read()
                    return b if r.status == 200 else b""
                except (OSError, http.client.HTTPException) as e:
                    self.c.close()
                    self.c = None
                    if not kept or isinstance(e, TimeoutError):
                        raise


def end(p):
    """With what it started."""
    if p and p.poll() is None:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if sys.platform == "win32" else p.terminate()


class Built:
    """A room: while build.py is at it, from that; else from what it left in `folder`."""

    def __init__(self, folder, build=None):
        self.folder, self.build, self.kept = Path(folder), build, None

    @property
    def dead(self):
        """Nobody is at it any more, and it was not finished."""
        return not (self.build and self.build.poll() is None) and not self.done

    @property
    def done(self):
        return (self.folder / "room.json").is_file()

    def log(self, n=600):
        f = self.folder / "build.log"
        return f.read_text(encoding="utf8", errors="replace")[-n:] if f.is_file() else ""

    def state(self):
        """What there is of it, {} while nobody says."""
        if self.done:
            self.kept = self.kept or json.loads((self.folder / "room.json").read_text(encoding="utf8"))
            return self.kept
        try:
            s = json.loads(ask("/state"))
        except (OSError, ValueError, http.client.HTTPException):
            return {}
        return s if s.get("out") == str(self.folder.resolve()) else {}  # the page of another may be there still

    def cloud(self, have):
        if not self.done:
            return ask(f"/cloud?have={have}")
        return (self.folder / "room.bin").read_bytes() if have < self.state()["version"] else np.array([have], "<i8").tobytes()


class ScanTool(room.Room):
    LEADS, WISHES = {"tool"}, {"setup", "check", "things", "lens"}
    ORDER = STEPS = None
    FLOWS = {"scan": ("dark", "walk", "room"), "calibrate": ("sharp", "light", "camera", "laser", "walk", "room")}
    TITLES = strobed.Guide.TITLES | {"walk": "Walk", "room": "Room"}
    WAYS = {"with": ("With a board", "The board gives zero, the way up and the size: a room to a centimetre or two."), "without": ("Without a board", f"Nothing is laid out. The laser gives the size. For reference, not for measuring: {TRUE_TO}.")}
    WORDS = room.Room.WORDS
    AIMING, PATIENCE = 2.5, 60  # s to point the phone before the brightness is looked at, and till it is given up
    built, listed, lost, asked, said, file = None, None, 0, 0.0, {}, None
    ran, back, till = False, FAR, 0.0  # whether the stream was begun for no board; m walked and it is said to go back, and till when that is said, s of the walk
    build = None  # build.py of the last walk, whatever room is looked at since
    capture = None  # the film of the last walk

    def __init__(self, a, of=None):
        super().__init__(a, of)
        self.way = "without" if getattr(a, "no_board", False) or self.WAYS and self.kept().get("way") == "without" else "with"
        self.other = a.iso  # the ISO of the way that is not picked
        self.line = Line()

    @property
    def alone(self):
        """Whether the step goes without a board."""
        return self.way == "without" and self.now not in BESIDE

    @property
    def HAND(self):  # noqa: N802  outdoors a look at the sky is dark too
        return 3.0 if self.alone else room.Room.HAND

    def choose(self, way):
        was = self.way
        super().choose(way)
        if self.way != was:
            self.iso, self.other = self.other, self.iso

    def word(self, of):
        return WORDS[of] if self.alone else super().word(of)

    def show(self, step=None, title=None, text=None, say=None, **more):
        super().show(step, title, text, say, **({"no_board": self.alone} if step is not None else {}) | more)

    # ── the start, and setting it up ──

    def cards(self):
        """The start screen's row of them: whether they are there, a name, what to say, what a button does."""
        try:
            n, stamp = len(cards(self.a.farm)), Path(self.a.farm).stat().st_mtime
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            n = 0
        if not n:
            return [False, "Graphics cards", "Not set up. The scan tool takes your own, with a model you install.", ["setup", "Set up"]]
        k = self.kept().get("cards") or {}
        if k.get("stamp") != stamp:
            return [None, "Graphics cards", f"{n} listed, not checked yet.", ["setup", "Check"]]
        return [k["ready"] > 0, "Graphics cards", f"{k['ready']} ready, {k['rate']:.0f} pictures a second together." if k["ready"] else "None of them works.", ["setup", "Change"]]

    def kit(self):
        return [*super().kit(), self.cards()]

    def by_board(self, name):
        return not self.alone

    def calibrated(self):
        ok, text = super().calibrated()
        if not ok and self.way == "without" and not self.of_another_board():
            return ok, "Not done yet. That needs the board once, at home. After it leave the focus and the laser on the phone as they are: the size comes from them."
        if ok and not Path(self.a.calibrations, "boardless.json").is_file():
            return False, "It does not tell how the phone’s sensors sit, and without that nobody can be followed through a room."
        return ok, text

    def start_screen(self):
        if self.built and self.built is not self.listed and self.built.done:  # one that was broken off is finished after its walk
            self.listed = self.built
            threading.Thread(target=self.shelf.look, daemon=True).start()
        u = super().start_screen()
        if self.way == "without" and u["begin"][0] == "scan":
            u["begin"] = ["scan", "Scan without a board"]
        return u if u["kit"][-1][0] else u | {"begin": ["setup", "Set up the graphics cards"], "ready": True, "text": ""}

    def finish(self):
        """The walk is over for build.py: it finishes what it has, and ends."""
        if self.build and self.build.stdin and not self.build.stdin.closed:
            self.build.stdin.close()

    def close(self):
        super().close()
        self.finish()

    def home(self):
        while True:
            try:
                super().home()
            except Stop as s:
                if str(s) != "setup":
                    raise
                self.setup()

    def setup(self):
        """What is to be set up by hand, and whether it works."""
        rows = [[None, "", "Not checked yet. The check starts every card in farm.json and has it work on a few pictures."]]
        while True:
            self.ui = strobed.BLANK | {"screen": "setup", "farm": str(self.a.farm), "cards": rows, "ready": bool(self.cards()[0])}
            try:
                while True:
                    self.check()
                    time.sleep(0.1)
            except Stop as s:
                if str(s) != "check":
                    return
            try:
                rows = self.checked()
            except Stop:
                return

    def checked(self):
        """Has every card work. -> the rows the screen shows"""
        rows, sum_ = [], 0.0

        def keep():
            self.kept(cards={"stamp": stamp, "ready": sum(bool(r[0]) for r in rows), "rate": sum_})

        def shown(**more):
            self.ui = self.ui | {"cards": [list(r) for r in rows], "checking": True} | more

        try:
            rows = [[None, n, "starting"] for n, _ in cards(self.a.farm)]
            stamp = Path(self.a.farm).stat().st_mtime
            shown()
            for x in self.program(self.a.gpy, "-u", HERE / "scantool.py", "check", "--farm", self.a.farm, "--json"):
                try:
                    j = json.loads(x)
                except ValueError:
                    note(x)
                    continue
                note(f"card    {j['name']}: {j['card'] or ''} {j['says']}")
                rows[j["number"]] = [j["rate"] > 0, j["name"], f"{j['card']}, {j['rate']:.0f} pictures a second" if j["rate"] else j["says"]]
                sum_ += j["rate"]
                shown()
                if all(r[0] is not None for r in rows):  # what follows is their going to sleep
                    keep()
        except IndexError:
            return [[False, "farm.json", "It was changed during the check. Check again."]]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            return [[False, "farm.json" if not isinstance(e, OSError) else str(getattr(e, "filename", None) or self.a.gpy), str(e)]]
        except subprocess.CalledProcessError:
            rows = [r if r[0] is not None else [False, r[1], "no answer"] for r in rows]
            keep()
        return rows

    def rate(self):
        """Pictures a second for the cards: two thirds of what they can do, for some of the time they wait for the network."""
        return self.a.rate or max(1, min(30, round((self.kept().get("cards") or {}).get("rate", 22) * 2 / 3)))

    # ── the walk ──

    def beside(self, name):
        told = Path(self.a.calibrations, "boardless.json")
        self.without, self.ran = name in ("room", "scan") and self.told(told), self.alone
        return ["--boardless", strobed.wsl(told), "--room", *(["--no-board"] if self.alone else [])] if self.without else []

    def walks(self):
        return super().walks() and self.ran == self.alone  # the laser's plane is found on the board, in a stream that knows of one

    def bright(self):
        k = self.kept()
        return self.alone and k.get("led_us_no_board") == self.a.led_us and k.get("iso_no_board") or super().bright()

    def lit(self):
        """The laser's line in the newest picture, px of the film, and what it lies on, mm, the camera's frame."""
        k, dist, _ = self.lens_file()
        j = json.loads(Path(self.a.calibrations, "laser_plane.json").read_text(encoding="utf8"))
        line = np.concatenate([self.layer(i) for i in (9, 10, 11, 17, 18)])
        return line, room.ranges(line, (np.array(j["n"]), j["d"]), k, dist)

    def looked(self, n=15):
        """What the newest pictures show, each at the median: room.bright's two, and how far off the laser's line lies, mm (nan: no line)."""
        got = []
        for h in self.frames(5):
            if h is None or self.eyes.picture is None:
                continue
            (line, p), x = self.lit(), self.eyes.picture
            self.show(range=room.from_above(p, 3000))
            got.append((*room.bright(x, line * x.shape[1] / self.eyes.size[0]), float(np.median(p[:, 2])) if len(p) > LINE else np.nan))
            if len(got) == n:
                break
        else:
            return None
        level, full, far = np.array(got).T
        return float(np.median(level)), float(np.median(full)), float(np.nanmedian(far)) if np.isfinite(far).any() else np.nan

    def lamps_first(self):
        return [] if self.alone else super().lamps_first()  # the brightness is looked for yet, and a flash that changes meanwhile hides it

    def expose(self):
        """With no board there was no white of a print to find the brightness by: what the person points at tells it. The stream begins anew
        with another ISO where this one is plainly off, and once it is found with the flash as the walk is to have it."""
        if not (self.alone and self.without) or self.lamps() and self.lit_so():  # one with that flash began after it had been found
            return
        title, text = "Point at what you will scan", "From about a metre, the laser’s line on it. The camera’s brightness is found by what it sees."
        self.show("walk", title, text, view="range", say="Point the phone at what you will scan, from about a metre, and hold it there.")
        self.pause(self.AIMING)
        tries, end = 0, time.monotonic() + self.PATIENCE
        while True:
            got = self.looked()
            if got:
                want = room.exposed(self.iso, *got)
                iso, off = int(np.clip(want, *room.ISOS)), max(want / self.iso, self.iso / want)
                left, dark = max(iso / self.iso, self.iso / iso), want > self.iso  # what the camera can still do about it
                note(f"ISO {self.iso}: {got[0]:.0f} of 255 with the line {number(got[2] / 1000, 2)} m away, {100 * got[1]:.0f}% white; {want:.0f} would do")
                self.show(nums=[["brightness, of 255", f"{got[0]:.0f}"], ["to the line, m", number(got[2] / 1000, 2)], ["ISO", str(self.iso)]])
                if off < 1.35 or off < 3.5 and got[1] <= room.DROWNED and (tries == 4 or left < 1.1):  # as near as the camera comes to it
                    self.kept(iso_no_board=self.iso, led_us_no_board=self.a.led_us)
                    if self.lamps():
                        self.show(title="Hold it there", alert="", small="once more, with the flash the walk has")
                        self.lit_again(self.lamps())
                    return
                if tries < 4 and left >= 1.1:
                    tries, self.iso = tries + 1, iso
                    self.show(title="Hold it there", alert="", small=f"once more, {'brighter' if dark else 'darker'}")
                    self.voice.say("Hold it there.")
                    self.lit_again()
                    self.show(title=title, text=text, small="")
                    continue
                self.show(title="Too dark, go nearer" if dark else "Too bright", alert="Too dark" if dark else "Too bright", text="Or point at something less dark." if dark else "Another light than the flash. Turn it off, or go where it is darker.")
                self.voice.say(f"{self.ui['title']}. {self.ui['text']}", every=12)
            if time.monotonic() > end:
                raise Trouble("The brightness could not be found", "" if got else "No picture came.", ["Is what you point at about a metre away, and not black?", "Is another light on it than the flash?", "Do the LEDs point where the camera looks?"])

    def lit_again(self, more=()):
        """The stream anew, with the flashes in step: without them what is seen says nothing of the brightness."""
        for _ in range(4):
            ratio, lit = self.start("room", f"a={self.a.led_us}", f"d={self.a.laser_us}", more=more)
            if lit:
                return
            self.still_bright(ratio)
        raise Trouble("It does not get dark enough", "The flash has to outshine everything else.", self.word("not_dark"))

    def level(self, g):
        # outdoors most of the picture may be black for good: the brightest of it tells, brought to what the middle of a room's picture has
        return float(np.quantile(g, 0.95)) / 2 if self.alone else super().level(g)

    def aloud(self, title, small):
        return f"{title}, {small}." if self.alone and small else title

    def wake(self):
        if not self.without:
            raise Trouble("The place cannot be followed", "What the phone's sensors say of its turning is not known for this lens.", ["Calibrate again: the camera's step finds it out."])
        end(self.build)
        self.folder = Path(self.a.out) / time.strftime("room-%Y%m%d-%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.build = build = subprocess.Popen([self.a.gpy, str(HERE / "build.py"), "--led", "--live", f"http://127.0.0.1:{strobed.VIEW}", "--calibrations", str(self.a.calibrations), "--farm", str(self.a.farm),
                                  "--out", str(self.folder), "--port", str(PORT), "--rate", str(self.rate()), *(["--no-board"] if self.alone else []), *(["--seen"] if self.a.names or self.a.seen else []), *(["--steady", self.a.steady] if self.a.steady else []), *(["--firm"] if self.a.firm else [])],
                                 stdin=subprocess.PIPE, stdout=open(self.folder / "build.log", "w", encoding="utf8"), stderr=subprocess.STDOUT)
        self.built = Built(self.folder, build)
        hold = "keep the phone still" if self.alone else "keep the phone over the board"
        self.show("walk", "Waking your graphics cards", view="room", tone="turn", small=hold, say=f"Waking the graphics cards. {hold.capitalize()}.")
        try:
            there = self.waking(build)
        except BaseException:  # nothing is built yet: it has nothing to finish, and its cards are wanted
            end(build)
            raise
        for w in there:
            note(f"card    {w['name']}: {w['card'] or w['state']}")

    def waking(self, build):
        t = time.monotonic()
        while True:
            self.check()
            if build.poll() is not None:
                raise Trouble("The room cannot be built", "The program that builds it has ended.", ["Does --gpy name the Python with torch?", "Do the cards work? Check them on the start screen."], self.built.log())
            there = self.built.state().get("workers") or []
            if there and (time.monotonic() - t > WAKING or not any(w["state"] == "starting" for w in there)):
                break
            time.sleep(0.3)
        if not any(w["state"] == "ready" for w in there):
            raise Trouble("No graphics card answered", "", ["Check them on the start screen: it says of each why it does not work."], self.built.log())
        return there

    def ready(self):
        if self.alone:
            return self.begin()
        self.show("walk", "Keep the board in view", "Move the phone over it, from all sides. It gives the room its true size. From now on nothing in the room may be moved, the board neither."
                  + (" Switch the voice on, above: it tells you when you are lost." if self.voice.muted else ""),
                  view="room", tone="turn", small="learning the place", say="Move the phone over the board, from all sides. I learn what stands around.")
        since, t, b = None, 0.0, {}
        for h in self.frames(150):
            if h is None:
                continue
            now = time.monotonic()
            if now - t > 0.5:
                t, b = now, self.run.status().get("boardless") or {}
            seen, by_map = h[strobed.H["corners"]] >= 12, h[BY_MAP] == 1
            since = (since or now) if by_map else None
            self.show(tone="turn" if seen or by_map else "board", title="Keep the board in view" if seen or by_map else "Show the board",
                      small="learning the place" if not b else f"learning the place, {b['views']} of {b['views_needed']} views" if b.get("views", 0) < b.get("views_needed", 0) else f"learning the place, {b.get('learnt_s') or 0:.0f} of 10 s")
            if since and now - since > 0.7:
                note("** the place is learnt, the board may leave the picture")
                self.show(title="Steady", small="", tone="ok", text="Slowly along the walls, half a metre to two and a half away. A hand over the camera finishes it.", buttons=[["next", "Finish the walk"]])
                return
        raise Trouble("The place was not learnt", "", ["Was the whole board in the picture for some twenty seconds?", "Did the phone move over it, seen from different sides?"], str(b.get("why") or ""))

    def begin(self):
        """The first map where there is no board: it begins with what the laser lights, and tells poses once the camera has gone aside."""
        lacks = begins = "turn", "Slowly sideways", SPOT, 0
        self.show("walk", *lacks[1:3], view="range", progress=0, say=SPOT)
        young, since, t, b = Young(), None, 0.0, {}
        self.back, self.till = FAR, 0.0
        for h in self.frames(150):
            if h is None:
                continue
            now = time.monotonic()
            if now - t > 0.3:
                t, b = now, self.run.status().get("boardless") or b
                lacks = young(b, now) if b.get("no_board") else lacks
            since = (since or now) if h[BY_MAP] == 1 else None
            if since and now - since > 0.7:
                note("** the first map tells poses, the walk begins")
                self.show("walk", "Steady", view="room", buttons=[["next", "Finish the walk"]],
                          text="Slowly along what you scan, half a metre to two and a half away. Come back to where you began. A hand over the camera finishes it.")
                return
            tone, title, text, done = lacks if not since else (*begins[:3], 1)
            g = b.get("growing") or {}
            if title != self.ui["title"]:
                self.voice.say(f"{title}. {text}", every=6)
            if text == SPOT and self.voice.muted:
                text += " Switch the voice on, above: it tells you when you are lost."
            self.show(title=title, text=text, alert=title if tone == "board" else "", progress=done, error=str(b.get("why") or ""), range=room.from_above(self.lit()[1], 3000),
                      nums=[["sideways, mm", f"{g['aside_mm']:.0f}" + (f" of {g['aside_needed_mm']:.0f}" if g.get("aside_needed_mm") else "")], ["points known", f"{g['points']} of {g['points_needed']}"], ["depths by the laser", f"{g['depths']} of {g['depths_needed']}"], ["pictures its size fits in", f"{g['fits']} of {g['fits_needed']}"]] if g else [])
        raise Trouble("The walk did not begin", "The tracker found nothing to hold on to.", ["Is the laser’s line on something about a metre away?", "Is there something to see on it: print, wood, stone, leaves? A blank wall will not do.", "Did the phone go sideways, a hand’s width, and not only turn?", "Is it dark but for the flash?"], str(b.get("why") or ""))

    def amiss(self, h, unseen):
        self.lost = 0 if h[BY_MAP] == 1 else self.lost + 1
        if self.alone:
            return ("board", "Nothing is seen", "a hand over the camera ends the walk, else go nearer") if unseen > 0.8 else ("lost", "Lost. Hold still a moment", "then slowly sideways") if self.lost > 20 else None
        return ("lost", "Lost, go back a little", "to what is on the screen, or to the board") if self.lost > 20 else None

    def walking(self, tone, title, small, s, p, nums):
        now = time.monotonic()
        if now - self.asked > 1:
            self.asked, self.said = now, self.built.state()
            if self.built.dead:
                raise Trouble("The room is not built any more", f"The walk was filmed all the same, scantool.py try can build it from {strobed.windows(self.run.status().get('capture_dir') or '')}.", [], self.built.log())
            if self.said.get("broken"):
                self.voice.say("The room broke off.", once=True)
                raise Stop("next")
        b, apart = self.said, (self.said.get("stretches") or {}).get("apart")
        if self.alone:
            tone, title, small = self.advised(b, s) if tone == "ok" else (tone, title, small)
            nums = [*nums, *([["stretches apart", number(apart)]] if apart else [])]
        if s > self.a.seconds - 30 and tone == "ok":
            small = f"the walk ends in {self.a.seconds - s:.0f} s"
        behind = f"the room is {b['behind_ms'] / 1000:.1f} s behind you" if b.get("behind_ms") else ""
        self.show(tone=tone, title=title, small=small or (behind if tone == "ok" else ""), nums=[*nums, ["walked, m", number(b.get("walked_m"), 1)], ["points", number(b.get("points"))], ["pictures in the room", number(b.get("used"))]])

    def advised(self, b, s):
        """With no board, where nothing is amiss: what would do the room good. (tone, title, more of it)"""
        left, far = self.a.seconds - s, b.get("walked_m") or 0.0
        if far >= self.back:
            self.back, self.till = far + FAR, s + 10
        title, small = ("Found again, but not where", "go past something you have already filmed") if b.get("apart") else BACK if left < 30 or s < self.till else ("Steady", "")
        if not small:
            return "ok", title, small
        self.voice.say(self.aloud(title, small), every=25)
        return "turn", title, small + (f"; the walk ends in {left:.0f} s" if left < 30 else "")

    # ── what became of it ──

    def room(self):
        self.close()
        self.old, self.opened = self.opened, False
        if not self.old:
            self.show("room", "Putting the rest together", "The lights and the laser are off, you can put the phone down.", view="room", say="The walk is over. Putting the rest together.")
            t, far = time.monotonic(), None
            while not self.built.done:
                self.check()
                if (now := self.built.state().get("finishing")) not in (None, far):
                    t, far = time.monotonic(), now
                    self.show(title="Straightening the room", text="All of it once more, by every place you came back to and everything the laser saw.", progress=now)
                if self.built.dead or time.monotonic() - t > 180:
                    raise Trouble("The room was not finished", "The walk is filmed: scantool.py try can build it anew.", [], self.built.log())
                time.sleep(0.3)
        r, self.out, self.file = self.built.state(), None, self.built.folder / "room.ply"
        off, t, out, bare = r["judged"], r["t"] - r.get("since", 0), r.get("left_out") or {}, bool(r.get("no_board"))
        more = f"\n{n} stretch{'es' if n > 1 else ''} of the walk, {out.get('seconds') or 0:.0f} s, {'are' if n > 1 else 'is'} left out: nothing in {'them' if n > 1 else 'it'} was seen twice." if (n := out.get("stretches") or 0) else ""
        more += f"\nMade without a board, for reference and not for measuring: {TRUE_TO}." if bare else ""
        size = r.get("room") or {}
        more += "\nPart of what you saw lies further out than the room reaches, and is left out." if size.get("outside") or (r.get("cut_off") or 0) > 0.02 else ""
        more += "\nThe graphics card was full: some of what you saw is missing." if size.get("full") else ""
        self.show("room", "The room is ready", ("It broke off before the walk was over: what there was till then is kept." if r.get("broken") else "It is as it was built during the walk: it could not be straightened. A wall seen twice, minutes apart, can stand there double." if r.get("unsettled") else "Built during the walk, then straightened by the places you came back to." if r.get("known_again") else "Built during the walk, then straightened by all the laser saw. No place was seen twice, so what the walk drifted is still in it.") + more, view="room", done=True, progress=None, no_board=bare,
                  nums=[["walk", f"{int(t) // 60}:{int(t) % 60:02d}"], ["walked, m", number(r.get("walked_m"), 1)], ["points", number(r["points"])], ["off the laser, mm", number(off.get("median_mm"), 0)], ["90% within, mm", number(off.get("p90_mm"), 0)], ["pictures used", number(r["used"])]],
                  buttons=self.next_steps(), say="The room is ready.")
        note(f"result: {self.file}")
        while True:
            try:
                while True:
                    self.check()
                    time.sleep(0.1)
            except Stop as s:
                if str(s) not in ("things", "lens"):
                    raise
                self.things() if str(s) == "things" else self.lens()

    def next_steps(self):
        """The buttons under a finished room."""
        named = self.a.names and (self.built.folder / "seen.npz").is_file() and "things" not in self.built.state()
        film = self.capture and not (self.old or self.alone) and any(Path(self.capture).glob("video_*.mp4"))
        return [*([["things", "Name the things", "What stands in the room. Takes minutes on this PC’s card."]] if named else []), ["folder", "Show in folder"], ["scan", "Walk another room"],
                *([["lens", "Calibrate by this walk", "The lens and the laser for the next rooms, from all that this film shows, not from the board alone. Takes five to ten minutes on this PC’s processor."]] if film else []), ["home", "Back to the start"]]

    def lens(self):
        """The lens and the laser's plane anew from the film of this walk (calibrate.py): the next rooms have them. The one on the screen stays as it is."""
        was = {k: self.ui[k] for k in ("title", "text")}
        self.show(title="Calibrating by this walk", text="Where everything stands, and with it the lens; then where the laser’s plane must lie. If the film does not tell enough, it says what is missing, and nothing is changed.", buttons=[["home", "Stop, back to the start"]])
        said, good = [], True
        try:
            for x in self.program(self.a.gpy, "-u", HERE / "calibrate.py", self.capture, "--calibrations", self.a.calibrations, "--out", self.a.calibrations):
                note(x)
                said.append(x)
                self.show(small=x if len(x) < 90 else self.ui["small"])
        except (OSError, subprocess.CalledProcessError) as e:
            good, said = False, said or [str(e)]
        lacks = [x[2:] for x in said if x.startswith("- ")]
        self.capture = None if good else self.capture
        self.show(**was, small="", error="" if good else "Not calibrated. " + " ".join(lacks or said[-1:]), buttons=self.next_steps())
        if good:
            self.show(text=f"{was['text']}\nThe lens and the laser are calibrated by this walk, for the next ones.")
            self.voice.say("Calibrated.")

    def things(self):
        """What stands in the room (label.py): the page can colour it by that then."""
        was = {k: self.ui[k] for k in ("title", "text")}
        self.show(title="Naming the things", text="Every picture is looked through, then the room is sorted into what stands in it.", progress=0.0, buttons=[["home", "Stop, back to the start"]])
        last = ""
        try:
            for x in self.program(self.a.gpy, "-u", HERE / "label.py", self.built.folder, "--nets", self.a.names, *(["--live"] if self.a.names_live else [])):
                try:
                    j = json.loads(x)
                    left = f" About {max(1, round(j['left_s'] / 60))} min left." if j["share"] < 1 else ""
                    self.show(text=f"Every picture is looked through, then the room is sorted into what stands in it.{left}", progress=j["share"])
                except (ValueError, KeyError, TypeError):
                    last = x
                    note(x)
        except (OSError, subprocess.CalledProcessError) as e:
            last = last or str(e)
        self.built.kept = None  # room.json says now how many there are
        n = self.built.state().get("things")
        self.show(**was, progress=None, error="" if n else f"The things could not be named: {last}", buttons=self.next_steps())
        note(f"things: {n}")

    def open(self, name):
        c = self.shelf.capture(name)
        if c and shelf.is_room(c):
            self.built, self.opened, self.of, self.wish = Built(c), True, "tool", "open"
        elif c and (of := (self.shelf.known.get(name) or {}).get("mode")) != "tool":
            self.elsewhere, self.mode = name, of if of in strobed.Guide.LEADS else "board"

    def answer(self, path, asked):
        if not self.built:
            return None
        try:
            if path == "/room/state":
                return json.dumps({"out": str(self.built.folder.resolve())} | (self.built.state() or ({"broken": "the program that builds it has ended"} if self.built.dead else {}))).encode(), "application/json"
            if path == "/room/cloud":
                return self.built.cloud(asked.get("have", 0)), "application/octet-stream"
            if path == "/room/now":
                return b"" if self.built.done or self.built.dead else self.line.ask(f"/now?after={asked.get('after', 0)}"), "application/json"
            if path in ("/room/things", "/room/things.bin"):
                f = self.built.folder / ("things.json" if path == "/room/things" else "things.bin")
                return f.read_bytes() if f.is_file() else b"", "application/json" if path == "/room/things" else "application/octet-stream"
        except (OSError, http.client.HTTPException):  # it comes up, or ends just now
            return b"", "application/octet-stream"


# ── the cards by themselves ──


def check(args):
    p = argparse.ArgumentParser(prog="scantool.py check", description="Does each card come up, and how fast is it?")
    p.add_argument("--farm", required=True)
    p.add_argument("--json", action="store_true", help="a line of JSON for each, as soon as it is known")
    a = p.parse_args(args)
    # six pictures of a wall from places 5 cm apart, three of them new: what a walk gives a card
    rng = np.random.default_rng(0)
    wall = cv2.resize(rng.integers(0, 255, (40, 60, 3), np.uint8), (900, 600), interpolation=cv2.INTER_CUBIC)
    views = []
    for i in range(6):
        pose = np.eye(4)
        pose[0, 3] = -0.05 * i
        views.append((cv2.imencode(".jpg", wall[50:554, 100 + 20 * i:478 + 20 * i])[1].tobytes(), np.array([[400.0, 0, 189], [0, 400, 252], [0, 0, 1]]), pose))
    listed, sum_ = cards(a.farm), 0.0
    with tempfile.TemporaryDirectory() as d:
        logs = [open(Path(d) / f"{i}.log", "w+", encoding="utf8", errors="replace") for i in range(len(listed))]
        farms = [Farm([c], log, quiet=True) for c, log in zip(listed, logs)]
        for i, (farm, log) in enumerate(zip(farms, logs)):
            w, t = farm.workers[0], time.monotonic()
            while w.state == "starting" and time.monotonic() - t < 120:
                time.sleep(0.1)
            ms = []
            for _ in range(8 if w.state == "ready" else 0):
                farm.put(Job(views, 3))
                try:
                    farm.answers.get(timeout=30)
                except queue.Empty:
                    break
                ms.append(w.ms[-1])
            rate = 3000 / float(np.median(ms)) if len(ms) == 8 else 0.0
            sum_ += rate
            log.flush()
            log.seek(0)
            why = " | ".join((log.read().strip().splitlines() or farm.notes or [w.state])[-3:])[-300:]
            says = f"{np.median(ms):.0f} ms for three pictures, {rate:.0f} a second" if rate else f"does not work: {why}"
            print(json.dumps({"number": i, "name": w.name, "card": w.card, "rate": rate, "says": says}) if a.json else f"{w.name}: {w.card + ', ' if w.card else ''}{says}", flush=True)
        for farm in farms:
            farm.end()
        for log in logs:
            log.close()
    if a.json:
        return
    if not sum_:
        raise SystemExit("no card works")
    print(f"together {sum_:.0f} pictures a second; the guide asks for no more than two thirds of it, {max(1, min(30, round(sum_ * 2 / 3)))}")


# ── a walk filmed before ──


class Replay:
    """`strobed.Live`, the host given a film instead of a phone."""

    def __init__(self, a, eyes, out, options):
        self.log, self.eyes, self.out, self.over = Path(out) / "host.log", eyes, Path(out), False
        line = " ".join(["export LD_LIBRARY_PATH=/opt/opencv-4.14.0/lib; exec", a.host, "replay", f"'{strobed.wsl(a.capture)}'", "--out", f"'{strobed.wsl(self.out / 'replay')}'", "--pace", "--view", str(strobed.VIEW), *(f"'{x}'" for x in options)])
        self.p = subprocess.Popen(["wsl.exe", "-d", "Ubuntu-24.04", "-e", "bash", "-c", line], stdin=subprocess.DEVNULL, stdout=self.log.open("w"), stderr=subprocess.STDOUT)
        self.p.args = ["d="]  # the laser is in the film
        eyes.live = True

    def text(self):
        return self.log.read_text(encoding="utf8", errors="replace")

    def ask(self, line, limit=0):
        return ""

    def status(self):
        if self.p.poll():
            raise Trouble("The film cannot be played", "", [], self.text()[-600:])
        if self.p.poll() == 0 and not self.over:  # the film is at its end, and so is the walk
            self.over = True
            raise Stop("next")
        return {"capture_dir": strobed.wsl(self.out)}

    def end(self):
        end(self.p)
        self.eyes.live = False


class Trial(ScanTool):
    """The walk alone, of a film."""
    MODES, WAYS = {}, {}
    FLOWS = {"scan": ("walk", "room"), "calibrate": ("walk", "room")}

    def warn(self, step, scan=False):
        """Nothing flashes: it is a film."""

    def start(self, name, *flashes, more=()):
        self.close()
        at = Path(self.a.out) / time.strftime("film-%Y%m%d-%H%M%S")
        at.mkdir(parents=True)
        self.run = Replay(self.a, self.eyes, at, self.beside(name))
        return None, True

    def expose(self):
        """It was filmed as it is."""


def trial(args):
    p = strobed.parser("A walk filmed before, through the host as if it came now: http://127.0.0.1:8770.")
    for x in p._actions:
        x.required = x.dest == "out"
    p.add_argument("capture")
    p.add_argument("--rate", type=float, help="pictures a second for the cards (default: by the last check of the cards)")
    a = p.parse_args(args)
    if not a.calibrations:
        p.error("--calibrations: the folder with live_intrinsics.json, laser_plane.json and boardless.json of that walk")
    from shared.film import Film
    config = Film(a.capture).config
    if not config:
        p.error(f"{a.capture}: no capture with an engine's log")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    a.config = str(Path(a.out) / "engine.json")
    Path(a.config).write_text(json.dumps(config))
    a.phone, a.strobe, a.focus, a.seconds, a.start, a.led_us = "http://127.0.0.1:9", "http://127.0.0.1:9", room.FOCUS, 3600, "walk", room.FILMED["led_us"]
    strobed.lead(Trial, a)


if __name__ == "__main__":
    import scantool  # the guide imports it by this name

    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] in (["try"], ["check"]):
        (scantool.trial if sys.argv[1] == "try" else scantool.check)(sys.argv[2:])
    else:
        sys.argv += ["--mode", "tool"]
        strobed.main()
