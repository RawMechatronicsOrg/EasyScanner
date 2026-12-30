"""Scan Tool: point the phone at a room and it is built on the PC's screen while you walk. The third way to scan, and the one for
those who like to tinker: it wants the flash board, a PC with graphics cards and a model set up by hand (README.md).

  python scantool.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --farm FARM.json --out DIR
  python scantool.py check --farm FARM.json
  python scantool.py try CAPTURE --calibrations DIR --farm FARM.json --out DIR

The first is the guide, research/lines/strobed.py, with this mode picked: http://127.0.0.1:8770. `check` tells of each card
whether it comes up and how fast it is. `try` needs no phone: a walk filmed before goes through the host as if it came now.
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
    LEADS, WISHES = {"tool"}, {"setup", "check"}
    ORDER = STEPS = None
    FLOWS = {"scan": ("dark", "walk", "room"), "calibrate": ("sharp", "light", "camera", "laser", "walk", "room")}
    TITLES = strobed.Guide.TITLES | {"walk": "Walk", "room": "Room"}
    built, listed, lost, asked, said, file = None, None, 0, 0.0, {}, None
    build = None  # build.py of the last walk, whatever room is looked at since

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

    def calibrated(self):
        ok, text = super().calibrated()
        if ok and not Path(self.a.calibrations, "boardless.json").is_file():
            return False, "It does not tell how the phone’s sensors sit, and without that nobody can be followed through a room."
        return ok, text

    def start_screen(self):
        if self.built and self.built is not self.listed and self.built.done:  # one that was broken off is finished after its walk
            self.listed = self.built
            threading.Thread(target=self.shelf.look, daemon=True).start()
        u = super().start_screen()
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
        self.without = name in ("room", "scan") and self.told(told)
        return ["--boardless", strobed.wsl(told), "--room"] if self.without else []

    def wake(self):
        if not self.without:
            raise Trouble("The place cannot be followed", "What the phone's sensors say of its turning is not known for this lens.", ["Calibrate again: the camera's step finds it out."])
        end(self.build)
        self.folder = Path(self.a.out) / time.strftime("room-%Y%m%d-%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.build = build = subprocess.Popen([self.a.gpy, str(HERE / "build.py"), "--led", "--live", f"http://127.0.0.1:{strobed.VIEW}", "--calibrations", str(self.a.calibrations), "--farm", str(self.a.farm),
                                  "--out", str(self.folder), "--port", str(PORT), "--rate", str(self.rate())],
                                 stdin=subprocess.PIPE, stdout=open(self.folder / "build.log", "w", encoding="utf8"), stderr=subprocess.STDOUT)
        self.built = Built(self.folder, build)
        self.show("walk", "Waking your graphics cards", view="room", tone="turn", small="keep the phone over the board", say="Waking the graphics cards. Keep the phone over the board.")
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

    def amiss(self, h):
        self.lost = 0 if h[BY_MAP] == 1 else self.lost + 1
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
        b = self.said
        if s > self.a.seconds - 30 and tone == "ok":
            small = f"the walk ends in {self.a.seconds - s:.0f} s"
        behind = f"the room is {b['behind_ms'] / 1000:.1f} s behind you" if b.get("behind_ms") else ""
        self.show(tone=tone, title=title, small=small or (behind if tone == "ok" else ""), nums=[*nums, ["walked, m", number(b.get("walked_m"), 1)], ["points", number(b.get("points"))], ["pictures in the room", number(b.get("used"))]])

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
        off, t = r["judged"], r["t"] - r.get("since", 0)
        self.show("room", "The room is ready", "It broke off before the walk was over: what there was till then is kept." if r.get("broken") else "It is as it was built during the walk: it could not be straightened. A wall seen twice, minutes apart, can stand there double." if r.get("unsettled") else "Built during the walk, then straightened by the places you came back to." if r.get("known_again") else "Built during the walk, then straightened by all the laser saw. No place was seen twice, so what the walk drifted is still in it.", view="room", done=True, progress=None,
                  nums=[["walk", f"{int(t) // 60}:{int(t) % 60:02d}"], ["walked, m", number(r.get("walked_m"), 1)], ["points", number(r["points"])], ["off the laser, mm", number(off.get("median_mm"), 0)], ["90% within, mm", number(off.get("p90_mm"), 0)], ["pictures used", number(r["used"])]],
                  buttons=[["folder", "Show in folder"], ["scan", "Walk another room"], ["home", "Back to the start"]], say="The room is ready.")
        note(f"result: {self.file}")
        while True:
            self.check()
            time.sleep(0.1)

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
                return json.dumps({"out": str(self.built.folder)} | self.built.state()).encode(), "application/json"
            if path == "/room/cloud":
                return self.built.cloud(asked.get("have", 0)), "application/octet-stream"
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
    MODES = {}
    FLOWS = {"scan": ("walk", "room"), "calibrate": ("walk", "room")}

    def warn(self, step, scan=False):
        """Nothing flashes: it is a film."""

    def start(self, name, *flashes, more=()):
        self.close()
        at = Path(self.a.out) / time.strftime("film-%Y%m%d-%H%M%S")
        at.mkdir(parents=True)
        self.run = Replay(self.a, self.eyes, at, self.beside(name))
        return None, True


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
