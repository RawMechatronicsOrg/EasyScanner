"""A scan with the strobe, start to end, led by a screen on this PC and, where it is switched on, by a voice. The phone is a head: it streams.

  python strobed.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --out DIR

Then http://127.0.0.1:8770. No adb: the phone in hosted mode on the Wi-Fi. The start screen says what is there and what is not,
lists the scans made before and asks how the scan is to go: "board-driven", the board is turned with the thing on it, or
"world-anchored", nothing moves but the phone; or it hands over to the scan tool (../../scantool), a walk through a room. Then: the room dark until the flash outshines it; the scan, which after its first
seconds needs the board no more (../boardless); what was missed and where to stand to get it (../postscan), more scans of the same
thing on top, and the model. The first time, or when asked to, the camera and the laser are calibrated before it on the board.
The calibrations are kept in --calibrations, the phone's are left alone.
`--config`: the engine's settings (docs/CAPTURE.md), the laser's colour among them.
"""

import argparse
import base64
import json
import os
import queue
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from collections import deque
from datetime import datetime
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

import cv2
import numpy as np

sys.path += [str(Path(__file__).resolve().parents[1] / "boardless"), str(Path(__file__).resolve().parents[1])]
import cover  # noqa: E402
import phone as sensors  # noqa: E402
import shelf  # noqa: E402
import window  # noqa: E402
from shared import boardcode, ply  # noqa: E402

CONTROL, VIEW = 8191, 8192
# of the result's header (android/core/engine/src/frame_out.rs)
H = dict(corners=3, cam=4, euler=7, distance=10, rms=11, laser=18, plane_lines=30, plane_spread=32, plane_rms=33, points=36,
         in_volume=38, fx=40, speed=49, turn=50, gate=55, accept=59, raw=60, depth=75, checks=76)
# what a person is told of a frame the gate refused (scan_algo::gate::Reject); of the others nothing: a moment later they pass
SLOW, SEE = {7, 8, 10, 14}, {1, 2, 3, 4, 12}
GATE = {1: "no board", 2: "few corners", 3: "pose unsure", 4: "seen too straight", 5: "gyroscope disagrees", 6: "settling", 7: "too fast", 8: "turned too fast", 9: "unpredictable",
        10: "a jump", 11: "recovering", 12: "pose unsure", 13: "tilt disagrees", 14: "blurred"}
RINGS = [(0, 11), (11, 26), (26, 52)]   # degrees of tilt
NEED = 3                                # frames of each view
LONGEST = 240                           # s, a scan
SIDE = 90                               # frames of each side of the thing
BY_HAND = 2.0                           # times the speed a scan allows: board-driven, that is no scanning too fast but the board being turned
POSTSCAN = Path(__file__).resolve().parents[1] / "postscan"
FONTS = Path(__file__).resolve().parents[2] / "android/app/src/main/res/font"
MODEL = {"poses": "Camera position in every frame", "surface": "Surface from the laser", "mesh": "Closed shape", "gaps": "Gaps", "frames": "Frames for the colour", "colour": "Colour",
         "blender": "Blender scene"}     # its steps, in order
VERDICT = {"good": "Model ready", "more": "Model ready, with gaps", "bad": "The model is not usable"}
MODES = {"board": ("Board-driven", "The board turns, with the object on it. You stay where you are."),
         "world": ("World-anchored", "Only you move. The board, the object and the table stay still."),
         "tool": ("Scan tool", "You walk through a whole room and it is built as you go. Runs on your own graphics cards.", "Advanced")}
SCANTOOL = Path(__file__).resolve().parents[2] / "scantool"


class Stop(Exception):
    """The person wants something else: a step by its name."""


class Over(Exception):
    """A mode was picked that another guide leads, or a scan opened that was made in it: that guide goes on, from the start screen."""

    def __init__(self, mode, scan=None):
        super().__init__(mode)
        self.mode, self.scan = mode, scan


class Trouble(RuntimeError):
    """What went wrong, for a person: a title, what it means, what to look at, in order; and what the program said."""

    def __init__(self, title, text="", checks=(), details=""):
        super().__init__(f"{title}. {details or text}")
        self.title, self.text, self.checks, self.details = title, text, list(checks), details


class Log:
    """What is noted, on the console and for the screen: the newest lines, counted."""

    def __init__(self, keep=300):
        self.lines, self.n, self.lock = deque(maxlen=keep), 0, threading.Lock()

    def note(self, text, echo=True):
        """`echo`: on the console too."""
        clock = time.strftime("%H:%M:%S")
        with self.lock:
            for x in str(text).splitlines():
                self.n += 1
                self.lines.append(f"{clock}  {x}")
        if echo:
            print(text, flush=True)

    def since(self, n):
        """(how many there were so far, those after number `n` that are still kept)"""
        with self.lock:
            new = self.n - n if 0 <= n <= self.n else self.n
            return self.n, list(self.lines)[-new:] if new else []


LOG = Log()
note = LOG.note
KEPT = threading.Lock()      # guide.json is written by the guide and by the page's requests


class Voice(threading.Thread):
    """Says the newest thing asked for; what waits longer than that is dropped, but for the newest of what is said only once."""

    def __init__(self, on=False):
        super().__init__(daemon=True)
        self.q, self.last, self.muted = queue.Queue(), {}, not on
        self.start()

    def run(self):
        while True:
            waits = [self.q.get()]
            while not self.q.empty():
                waits.append(self.q.get())
            text, once = waits[-1]
            if not once:
                text = " ".join([t for t, once in waits if once][-1:] + [text])
            tongue = "ru-RU" if re.search(r"[\u0400-\u04ff]", text) else "en-US"      # room.py still speaks Russian
            script = ("[Console]::InputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                      f"try {{ $s.SelectVoiceByHints('NotSet', 'NotSet', 0, [Globalization.CultureInfo]'{tongue}') }} catch {{}}; $s.Rate = 1; $s.Speak([Console]::In.ReadToEnd())")
            subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], input=text.encode("utf8"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def say(self, text, every=0, once=False):
        """`every`: not again within so many seconds; `once`: it is not said again, and a newer thing does not take its place."""
        now = time.monotonic()
        if every and now - self.last.get(text, -1e9) < every:
            return
        self.last[text] = now
        note(f">> {text}")
        if not self.muted:
            self.q.put((text, once))


class Calm:
    """One word for what the frames of the last seconds were told, for they are told something else thirty times a second."""

    def __init__(self, seconds=2.5, share=0.65):
        self.seconds, self.share, self.seen, self.word = seconds, share, deque(), "ok"

    def __call__(self, word, t):
        """`word`: of the frame at `t`, None when it says nothing."""
        if word:
            self.seen.append((t, word))
        while self.seen and self.seen[0][0] < t - self.seconds:
            self.seen.popleft()
        words = [w for _, w in self.seen]
        most = max(set(words), key=words.count, default=self.word)
        if words and t - self.seen[0][0] > 0.4 * self.seconds and words.count(most) > self.share * len(words):
            self.word = most
        return self.word


def http(method, url, body=None, limit=20):
    r = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=limit) as f:
        return f.status, f.read()


def wsl(p):
    p = str(Path(p).resolve()).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}"


def windows(p):
    """A path as WSL tells it, on this side."""
    return Path(re.sub(r"^/mnt/(.)/", lambda m: m[1].upper() + ":/", p))


def z_up(P, tall):
    """Places in the engine's board frame (y down the sheet, z into the table: its results, its live cloud) in that of its .ply files and
    of ../postscan, z up; `tall`: the board's height, mm. Directions: with `tall` 0."""
    return np.asarray(P, float) * [1, -1, -1] + [0, tall, 0]


def turned(deg):
    """An angle as the shorter way round, -180 to 180."""
    return (deg + 180) % 360 - 180


def way_round(deg, step):
    """How the board is turned to bring a side before the phone that lies `deg` further round it, counterclockwise from above."""
    return f"{round(abs(deg) / step) * step}° {'clockwise' if deg > 0 else 'counterclockwise'}"


def number(v, digits=0):
    return "-" if v is None or not np.isfinite(v) else f"{v:,.{digits}f}"


class Pose:
    """The camera over the board, from a result's header."""

    def __init__(self, h):
        r, p, y = np.radians(h[H["euler"]:H["euler"] + 3])
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        # the camera's axes in the board's frame, one a column
        self.axes = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])
        self.at = np.array(h[H["cam"]:H["cam"] + 3], float)
        n = self.axes.T @ [0, 0, 1.0]
        n = n if n[2] < 0 else -n          # the board's normal, towards the camera, in the camera's frame
        self.tilt = float(np.degrees(np.arccos(np.clip(-n[2], -1, 1))))
        # where the phone is as the picture shows it: x to the right, y down
        self.side = np.array([-n[0], -n[1]])
        self.distance = float(h[H["distance"]])

    def cell(self):
        for ring, (lo, hi) in enumerate(RINGS):
            if lo <= self.tilt < hi:
                return 0 if ring == 0 else 1 + 8 * (ring - 1) + int(((np.degrees(np.arctan2(self.side[1], self.side[0])) + 22.5) % 360) // 45)
        return None


def layer(draw, kind):
    """The points of one kind in what the engine drew over a picture (android/core/engine/src/frame_out.rs)."""
    f, out, i = np.frombuffer(draw, "<f4"), [], 0
    while i + 3 <= len(f):
        k, dim, n = int(f[i]), int(f[i + 1]), int(f[i + 2])
        if k == kind:
            out.append(f[i + 3:i + 3 + n * dim].reshape(n, dim))
        i += 3 + n * dim
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


class Eyes(threading.Thread):
    """The newest picture with what the engine found in it: from the running stream, else the phone's preview."""

    def __init__(self, phone, beside=None):
        """`beside`: the other phone's, where two scan together: one lock for both, and one cloud, which is the other's."""
        super().__init__(daemon=True)
        self.phone, self.live, self.lock, self.scene = phone, False, beside.lock if beside else threading.Condition(), beside or self
        self.on, self.of, self.came = True, "", 0.0           # whether a preview is wanted; which of the stream's pictures (twophones.py); when the last came
        self.n, self.jpg, self.size, self.h, self.draw, self.picture, self.levels = 0, b"", (640, 480), None, b"", None, []
        self.cloud, self.dots, self.kept, self.ts, self.tall = 0, b"", False, 0, 0
        self.red = np.zeros((0, 3))           # what the running scan has not reached yet
        self.solids, self.solid = 0, b""      # a mesh for the page, and how many there were
        self.start()

    def give(self, bgr, h=None, draw=b"", size=None, ts=0):
        ok, j = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
        with self.lock:
            self.n, self.jpg, self.picture, self.h, self.draw, self.ts = self.n + 1, j.tobytes(), bgr, h, draw, ts
            self.size, self.came = size or bgr.shape[1::-1], time.monotonic()
            self.levels = (self.levels + [float(np.median(bgr[::6, ::6]))])[-25:]
            self.lock.notify_all()

    def dark(self):
        """No picture: the phone gives none."""
        with self.lock:
            if self.jpg:
                self.n, self.jpg, self.h, self.draw = self.n + 1, b"", None, b""
                self.lock.notify_all()

    def take(self, number, dots):
        """The running scan's cloud, as the engine gives it, and what is missing in it."""
        red = self.red               # the guide may put another in its place meanwhile
        red = np.c_[red, np.full(len(red), -1)]
        self.dots, self.cloud = np.r_[np.c_[z_up(dots[:, :3], self.tall), dots[:, 3]], red].astype("<f4").tobytes(), number

    def line(self, h):
        """The laser's points the engine took of the frame with the result `h`, px; none where a newer one is there already."""
        with self.lock:
            draw = self.draw if self.h is h else b""
        return layer(draw, 10)

    def show_cloud(self, dots):
        self.kept, self.dots, self.cloud = True, dots, self.cloud + 1

    def show_solid(self, mesh):
        self.solid, self.solids = mesh, self.solids + 1

    def newer(self, n, limit=1.0):
        with self.lock:
            self.lock.wait_for(lambda: self.n != n, limit)
            return self.n, self.h

    def run(self):
        ts = 0
        while True:
            try:
                if self.live:
                    ts = self.stream(ts)
                else:
                    ts = 0
                    self.preview()
            except (OSError, ValueError, struct.error, HTTPException):      # the last: it broke off in the middle
                if not self.live:
                    self.dark()
                time.sleep(0.4)

    def stream(self, ts):
        s, b = http("GET", f"http://127.0.0.1:{VIEW}/frame?{self.of}after={ts}", limit=3)
        if s != 200:
            time.sleep(0.015)
            return ts
        line, b = b.split(b"\n", 1)
        j = json.loads(line)
        f = np.frombuffer(b, "<f4", j["floats"])
        yuv = np.frombuffer(b, np.uint8, offset=4 * j["floats"]).reshape(j["h"] * 3 // 2, j["w"])
        self.give(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420), f[:j["header"]], f[j["header"]:].tobytes(), (int(f[0]), int(f[1])), j["ts_ns"])
        if not self.scene.kept and self.n % 6 == 0:
            s, c = http("GET", f"http://127.0.0.1:{VIEW}/cloud?have={self.scene.cloud}", limit=3)
            if s == 200:
                line, c = c.split(b"\n", 1)
                self.scene.take(json.loads(line)["cloud"], np.frombuffer(c, "<f4").reshape(-1, 4))
        return j["ts_ns"]

    def preview(self):
        if not self.on:
            self.dark()
            time.sleep(0.3)
            return
        with urllib.request.urlopen(self.phone + "/preview", timeout=5) as f:
            b = b""
            while not self.live and self.on:
                got = f.read1(65536)
                if not got:
                    raise OSError("the preview ended")
                b += got
                e = b.rfind(b"\xff\xd9")
                s = b.rfind(b"\xff\xd8", 0, e) if e > 0 else -1
                if s >= 0:
                    x, b = cv2.imdecode(np.frombuffer(b[s:e + 2], np.uint8), 1), b[e + 2:]
                    if x is not None:
                        self.give(x)


class Live:
    """easyscanner-host live in WSL, commanded over its control port."""

    def __init__(self, a, eyes, name, *options):
        self.a, self.log, self.eyes, self.second = a, Path(a.out) / f"{name}.log", eyes, None
        args = ["live", a.phone, "--out", wsl(a.out), "--config", wsl(a.config), "--control", str(CONTROL), "--view", str(VIEW), "--no-stdin", "--script", "none",
                "--calibrations", wsl(a.calibrations), "--quiet", "--max-long-side", str(a.long_side), *(["--bitrate", str(a.bitrate)] if a.bitrate else []), "--strobe", a.strobe, "--readout-ns", str(a.readout_ns), *options]
        self.begin(args)

    def begin(self, args):
        """The host, with these words."""
        line = "export LD_LIBRARY_PATH=/opt/opencv-4.14.0/lib; exec " + self.a.host + " " + " ".join("'" + x + "'" for x in args)
        self.eyes.live = True
        self.p = subprocess.Popen(["wsl.exe", "-d", "Ubuntu-24.04", "-e", "bash", "-c", line], stdin=subprocess.DEVNULL, stdout=self.log.open("w"), stderr=subprocess.STDOUT)

    def text(self):
        return self.log.read_text(encoding="utf8", errors="replace")

    def ask(self, line, limit=90):
        with socket.create_connection(("127.0.0.1", CONTROL), timeout=5) as s:
            s.settimeout(limit)
            s.sendall((line + "\n").encode())
            with s.makefile("r", encoding="utf8") as f:
                r = json.loads(f.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r["ok"]

    def status(self):
        if self.p.poll() is not None:
            raise RuntimeError("the stream ended by itself: " + self.text()[-600:])
        try:
            s = self.ask("status")
        except (OSError, ValueError):
            return {}
        x = s.get("last_second") or {}
        if x and x != self.second:
            self.second, mid = x, lambda k: number((x.get(k) or {}).get("median"))
            note(f"stream  {x.get('frames', 0)} frames/s  {x.get('bytes', 0) * 8e-6:.1f} Mbit/s  ms: arrival {mid('latency_ms')}  decode {mid('decode_ms')}  engine {mid('engine_ms')}  result {mid('result_ms')}", echo=False)
        return s

    def end(self, wait=12):
        """`wait`: s for the host to listen, which it does once the phone's stream is open."""
        t = time.monotonic()
        while self.p.poll() is None:
            try:
                self.ask("end")
                self.p.wait(40)
            except (OSError, ValueError):      # not listening yet, or the port of the stream before
                if time.monotonic() - t < wait:
                    time.sleep(0.3)
                    continue
                self.kill()
            except (RuntimeError, subprocess.TimeoutExpired):
                self.kill()
        self.eyes.live = False

    def kill(self):
        """It does not end by itself: the lights and the phone's stream are then put out from here."""
        note("! the host did not end by itself")
        self.p.terminate()
        self.p.wait(10)
        for url in (self.a.strobe + "/stop", self.a.phone + "/stream/close"):
            try:
                http("POST", url, {}, limit=5)
            except OSError as e:
                note(f"! {url}: {e}")


class Bench(threading.Thread):
    """Whether the phone and the flash controller answer: asked every two seconds while the start screen is shown."""

    def __init__(self, a):
        super().__init__(daemon=True)
        self.a, self.on, self.phone, self.strobe = a, False, None, None      # of each: {} no answer, None not asked yet
        self.start()

    def ask(self, name, url):
        t = time.monotonic()
        try:
            j = json.loads(http("GET", url, limit=3)[1])
        except (OSError, ValueError, HTTPException):
            note(f"! {name}: no answer, asking again", echo=False)
            return {}
        return j | {"ms": round(1000 * (time.monotonic() - t))}

    def run(self):
        while True:
            if self.on:
                self.phone = p = self.ask("phone", self.a.phone + "/status")
                if p:
                    d = p.get("device") or {}
                    note(f"phone   status {p['ms']} ms  {p.get('state')}  battery {d.get('battery_pct', '-')} %  {d.get('battery_temp_c', '-')} °C  thermal {d.get('thermal', '-')}  {p.get('storage_free_bytes', 0) / 1e9:.1f} GB free", echo=False)
                self.strobe = s = self.ask("flash controller", self.a.strobe + "/strobe")
                if s:
                    note(f"flash   status {s['ms']} ms  latest edge so far {s.get('late_max_us', '-')} µs", echo=False)
            time.sleep(2)


BLANK = {"screen": "step", "step": 0, "path": [], "title": "", "small": "", "tone": "ok", "text": "", "alert": "", "progress": None, "view": "none", "chips": [], "nums": [], "checks": [], "details": "", "buttons": [], "error": "", "k": 0}


class Guide:
    # what is gone through, by the steps' names: a scan as it is made each time, and with all that comes before it once
    FLOWS = {"scan": ("dark", "scan", "result"), "calibrate": ("sharp", "light", "camera", "laser", "scan", "result")}
    CALIBRATED = "laser"             # the step after which there is a calibration, of the board that was in view
    TITLES = {"sharp": "Focus", "light": "Lights", "camera": "Camera", "laser": "Laser", "dark": "Lights", "scan": "Scan", "result": "Model"}
    MODES = MODES
    LEADS = {"board", "world"}      # the modes that are this guide's own
    WISHES = set()                  # what else than its steps a button may ask for
    HEADS = {1}                     # with how many phones it scans
    RATE = 30                       # pictures a second, and flashes
    # how bright the print's white is to be, of 255, and the ISO tried first. A white thing stands nearer to the LEDs than the print and
    # is brighter, and the laser's line comes on top of it: brighter than this it drowns
    WHITE, ISO = 150, 200
    LED_US = 1500                   # the flash of an ISO that was kept before its flash was kept with it
    WAYS = {}                       # the ways to go a mode of this guide, by their names: a title and what to say of it. The start screen asks which
    way = None
    # what is said while the flash is caught, of where the phone is to be and what may be in its way. A way without a board has other words
    WORDS = {"hold": "Hold the phone over the board", "ready": "The lights still on: the camera is made ready.", "catch": "Catching the flash: hold the phone over the board and keep it still.",
             "lamps": "The lamp and anything else that shines on the board. This screen dims by itself.",
             "part": "Do the LEDs light the whole board? Hold the phone straight over its middle; it is tried again.", "part_say": "The flash does not reach all of the picture. Hold the phone straight over the board.",
             "bright": "The room is brighter than the flash. Turn off the lamp and any screen beside the board; it is tried again.", "bright_say": "It is still too bright. Turn off the lamp.",
             "unlit": ["Is the 12 V supply to the controller on?", "Do the LEDs point at the board, not past it?", "Are the room lights on? They may outshine the flash."],
             "not_dark": ["Is a screen or a window lighting the board?", "Do the LEDs point at the board?"]}

    def __init__(self, a, of=None):
        """`of`: the guide it takes over from, with the phone's picture, the voice and the list of scans."""
        if getattr(self, "ORDER", None):      # a guide with steps of its own, one way through them all: it is not asked how
            after = self.ORDER.index("laser") + 1
            self.FLOWS, self.TITLES, self.MODES = {"scan": tuple(self.ORDER[after:]), "calibrate": tuple(self.ORDER)}, dict(zip(self.ORDER, self.STEPS)), {}
        self.a = a
        self.voice, self.eyes, self.bench, self.shelf = (of.voice, of.eyes, of.bench, of.shelf) if of else (Voice(a.voice), Eyes(a.phone), Bench(a), shelf.Shelf(Path(a.out).resolve().parent))
        self.look_at = 0.0               # when a code is looked for again
        self.settle_on(json.loads(Path(a.config).read_text(encoding="utf8")))
        self.ui, self.flow, self.now, self.screens = dict(BLANK), "scan", "home", 0
        self.wish, self.reply, self.run, self.iso, self.focus, self.scans, self.without = None, None, None, a.iso, None, 0, False
        self.had = []                   # what the last scan's laser reached, for one that goes on with it (cover.py)
        self.captures, self.more, self.opened, self.out = [], False, False, None      # the scans the model is made of; whether the next goes on with them; whether it is one from the list; what ../postscan made of them
        self.mode = next((m for m in (getattr(a, "mode", None), self.kept().get("mode"), *self.MODES) if m in self.MODES), None)
        self.old, self.of = False, None          # whether an old scan is looked at, and the mode it was made in
        self.dim = False                         # the room is dark: the screen is to be too
        self.stood = 270.0                       # where the phone was last round the board, deg: at first at its near edge
        self.traced = 0.0
        self.elsewhere = None                    # a scan that was opened and is another guide's to show
        self.phones = 2 if getattr(a, "second", None) and self.kept().get("phones") == 2 else 1      # with how many the person wants to scan

    # ── the board ──

    def settle_on(self, config):
        """The engine's settings, and what follows from the board in them."""
        self.config, self.board = config, config["board"]
        b = self.board
        self.middle = np.array([b["squares_x"], b["squares_y"]]) * b["square_mm"] / 2
        self.eyes.tall = 2 * self.middle[1]
        self.detector = cv2.aruco.CharucoDetector(cv2.aruco.CharucoBoard((b["squares_x"], b["squares_y"]), b["square_mm"], b["marker_mm"], cv2.aruco.getPredefinedDictionary(b["dict"])))

    def board_name(self):
        b = self.board
        return f"{b['squares_x']} × {b['squares_y']} squares of {b['square_mm']:g} mm"

    def another_board(self, picture, every=0.4):
        """Whether the code beside the board in the picture (../shared/boardcode.py) tells of another board than the settings, or of other sizes. Then the settings
        have that one from now on: the file the engine is given, for every guide."""
        if picture is None or time.monotonic() < self.look_at:
            return False
        self.look_at = time.monotonic() + every
        b = boardcode.read(picture)
        if b is None or b == {k: self.board.get(k) for k in b}:
            return False
        note(f"board   {self.board_name()}, by the settings")
        # `board_by_code`: of calibrations that do not say with which board they were made it is known now that they are of another
        self.settle_on(self.config | {"board": b, "board_by_code": True})
        note(f"board   {self.board_name()}, by its code")
        f = Path(self.a.config)
        f.with_suffix(".new").write_text(json.dumps(self.config, indent=2), encoding="utf8")
        os.replace(f.with_suffix(".new"), f)
        return True

    def of_another_board(self):
        """Why the calibration is not of this board; "" if it is. The camera and the laser are measured in squares of the board they were calibrated on."""
        made = self.kept().get("board")
        if made == self.board or made is None and not self.config.get("board_by_code"):
            return ""
        return f"It was made with another board, or with other sizes. This one has {self.board_name()}. Calibrate once with it."

    # ── what the screen shows ──

    def show(self, step=None, title=None, text=None, say=None, **more):
        """`step`: begins it, by its name or its number among all of them."""
        u = dict(self.ui)
        if step is not None:
            way = self.FLOWS[self.flow]
            step = self.FLOWS["calibrate"][step] if isinstance(step, int) else step
            u = BLANK | {"path": [self.TITLES[s] for s in way], "step": way.index(step) if step in way else 0}
        for k, v in (("title", title), ("text", text)):
            if v is not None:
                u[k] = v
        u.update(more)
        if step is not None or u["buttons"] != self.ui["buttons"]:
            self.screens += 1        # another screen for the hand: a click still on its way was for the one before
        u["k"] = self.screens
        self.ui = u
        if say:
            self.voice.say(say)

    def trouble(self, e):
        """What went wrong, on the screen."""
        note(f"! {e!r}")
        if not isinstance(e, Trouble):
            e = Trouble("That did not work", f"The step “{self.TITLES.get(self.now, self.now)}” broke off.", details=str(e))
        self.show(self.now if self.now in self.FLOWS[self.flow] else None, e.title, e.text, view="trouble", checks=e.checks, details=e.details[-600:], error="" if e.checks else e.details[-400:], alert="", progress=None,
                  buttons=[["again", "Try again"], ["home", "Back to the start"]], say=e.title + ".")

    def check(self):
        if self.wish:
            w, self.wish = self.wish, None
            raise Stop(w)

    def pick(self, mode):
        if mode in self.MODES and mode != self.mode:
            self.mode = mode
            self.kept(mode=mode)
            note(f"mode    {self.MODES[mode][0]}")

    def choose(self, way):
        """One of `WAYS`; not while a stream runs that was begun for another."""
        if way in self.WAYS and way != self.way and not self.run:
            self.way = way
            self.kept(way=way)
            note(f"way     {self.WAYS[way][0]}")

    def word(self, of):
        return self.WORDS[of]

    def phone(self, method, path, body=None):
        """The phone's answer to a request."""
        at, name = self.whom()
        try:
            return json.loads(http(method, at + path, body)[1])
        except urllib.error.HTTPError as e:
            raise Trouble(f"The {name} refused", f"{method} {path}: {e.read()[:300].decode('utf8', 'replace')}") from e
        except OSError as e:
            raise Trouble(f"The {name} does not answer", "", ["Is EasyScanner open on it, in Hosted mode?", "Are the phone and this PC on the same Wi-Fi?", f"Is its address still {at}?"], str(e)) from e

    def whom(self):
        """The address of the phone that is asked, and what it is called."""
        return self.a.phone, "phone"

    def leads(self):
        """Whether what is picked on the start screen is for this guide."""
        return not self.MODES or self.mode in self.LEADS and self.phones in self.HEADS

    def heads(self):
        """The start screen's choice between one phone and two."""
        second, tool = getattr(self.a, "second", None), "tool" in self.LEADS
        why = "The scan tool walks with one phone." if tool else "" if second else "For two on one mount, start the guide with --phone twice, the left one first."
        return {"heads": {"n": 1 if tool else self.phones, "two": bool(second) and not tool, "why": why}} if self.MODES else {}

    @staticmethod
    def of_two(u):
        """The start screen with what was scanned by two phones named so."""
        for r in u["scans"]:
            if r.get("phones") == 2:
                name = u["mode_names"].get(r["mode"])
                r["mode"] = f"two {r['mode']}"
                u["mode_names"] = u["mode_names"] | {r["mode"]: f"{name}, two phones" if name else "Two phones"}
        return u

    def hear(self, what, which):
        """Something the page says beside its wishes."""
        if what == "phones" and which in ("1", "2") and self.heads().get("heads", {}).get("two") and int(which) != self.phones:
            self.phones = int(which)
            note(f"phones  {which}")

    def await_picture(self, asked):
        """Waits a moment for a picture the page, which has number `asked["n"]`, does not have."""
        self.eyes.newer(asked.get("n", 0), 0.6)

    def second(self, asked):
        """What the page gets of a second phone, with every answer."""
        return {}

    def frames(self, limit=None):
        """The results as they come, each once; gives way to the person's wishes."""
        n, end, last = self.eyes.n, None if limit is None else time.monotonic() + limit, time.monotonic()
        while end is None or time.monotonic() < end:
            self.check()
            m, h = self.eyes.newer(n)
            came, n = m != n, m
            last = time.monotonic() if came else last
            silent = time.monotonic() - last > 2.5
            if self.run and silent != bool(self.ui.get("silent")) and self.ui["view"] in ("scan", "map", "laser", "range", "room"):
                self.show(silent=silent)
            if came:
                if h is not None:
                    self.trace(h)
                yield h
            elif self.run and self.run.p.poll() is not None:
                self.run.status()

    def trace(self, h, every=0.2, whose=""):
        """A line of the log for a frame, some times a second."""
        t = time.monotonic()
        if t - self.traced >= every:
            self.traced = t
            g = int(h[H["gate"]]) if np.isfinite(h[H["gate"]]) else 1
            note(f"frame {whose:<2}{number(h[H['corners']]):>2} corners {number(h[H['rms']], 2):>5} px  {number(h[H['distance']]):>4} mm  {number(h[H['speed']]):>4} mm/s {number(h[H['turn']], 1):>5} deg/s  line {number(h[H['laser']]):>4} px, "
                 f"{number(h[H['in_volume']]):>4} in volume  {GATE.get(g, 'accepted' if g == 0 else g)}", echo=False)

    def close(self):
        if self.run:
            self.run.end()
            self.run = None

    def enter(self):
        """It leads from now on."""

    def leave(self):
        """Another guide does."""

    def pause(self, s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            self.check()
            time.sleep(0.1)

    # ── the start screen ──

    def calibrated(self):
        """(whether the camera and the laser are calibrated, what to say of it)"""
        lens, plane = (Path(self.a.calibrations, n) for n in ("live_intrinsics.json", "laser_plane.json"))
        try:
            l, p, t = json.loads(lens.read_text(encoding="utf8")), json.loads(plane.read_text(encoding="utf8")), datetime.fromtimestamp(plane.stat().st_mtime)
            other = self.of_another_board()
            return not other, other or f"{t.day} {t:%B}. Camera error {l['rms_px']:.2f} px, laser {p['rms_mm']:.2f} mm. Board: {self.board_name()}."
        except (OSError, ValueError, KeyError):
            return False, "Not done yet. The camera and the laser are set on the board first."

    def kit(self):
        """What a scan needs, each: whether it is there (None: not known yet), its name, what to say of it."""
        p, s = self.bench.phone, self.bench.strobe
        d = (p or {}).get("device") or {}
        words = [f"battery {d['battery_pct']}%" if "battery_pct" in d else "", f"{d['battery_temp_c']} °C" if "battery_temp_c" in d else ""]
        there = bool(p) and p.get("state") != "error"
        return [[None if p is None else there, "Phone", "Asking" if p is None else ", ".join(["Connected", *filter(None, words)]) if there else f"Its camera does not work: {p.get('last_error')}" if p
                 else "Not answering. Open EasyScanner on it and turn on Hosted mode. The phone and this PC must be on the same Wi-Fi. Asking every two seconds."],
                [None if s is None else bool(s), "Flash and laser controller", "Asking" if s is None else "Connected" if s else f"Not answering at {self.a.strobe}. Is it powered, and on the same Wi-Fi?"],
                [self.calibrated()[0], "Calibration", self.calibrated()[1]]]

    def start_screen(self):
        kit = self.kit()
        ok = [bool(k[0]) for k in kit]
        with self.shelf.lock:
            scans = [{k: v for k, v in r.items() if k != "folder"} for r in self.shelf.rows]
        return BLANK | {"screen": "home", "kit": kit, "mode": self.mode, "modes": [[m, *v] for m, v in self.MODES.items()], "way": self.way, "ways": [[w, *v] for w, v in self.WAYS.items()], "scans": scans, "opens": bool(self.MODES) or "result" in self.FLOWS["scan"], "mode_names": {m: v[0] for m, v in MODES.items()},
                        "begin": ["scan", "Scan"] if ok[2] else ["calibrate", "Calibrate and scan"], "ready": all(ok[:2]), "text": "" if all(ok[:2]) else "You can scan once the phone and the controller answer."}

    def home(self):
        self.close()
        self.dim, self.more, self.old = False, False, False      # `captures` stay: a scan opened from the other guide's list is in them already
        self.focus = None            # the next scan takes the lens's own
        self.settle_on(json.loads(Path(self.a.config).read_text(encoding="utf8")))      # another guide may have read a board's code meanwhile
        self.eyes.show_cloud(b"")
        threading.Thread(target=self.shelf.look, daemon=True).start()
        self.bench.on = True
        try:
            while True:
                self.ui = self.of_two(self.start_screen()) | self.heads()
                if not self.leads():
                    raise Over(self.mode, self.elsewhere)
                self.check()
                time.sleep(0.2)
        finally:
            self.bench.on = False

    # ── the calibration ──

    def sharp(self):
        self.close()
        self.dim = False
        self.phone("POST", "/unlock", {})
        self.show("sharp", "Hold the phone over the board", "The board flat on the table, the phone 35 cm above it. Leave the lights on for now.", say="Put the board down flat and hold the phone over it, about thirty five centimetres. Leave the lights on for now.")
        good = 0
        for _ in self.frames():
            x = self.eyes.picture
            if x is None:
                continue
            if self.another_board(x):
                good = 0
                self.show(small=f"By its code: {self.board_name()}.", say="I read the code of the board.")
            c = self.detector.detectBoard(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))[0]
            n = 0 if c is None else len(c)
            good = good + 1 if n >= 20 else 0
            self.show(nums=[["corners in view", f"{n}"], ["needed", "20"], ["pictures in a row", f"{good} of 10"]], progress=min(1, good / 10), alert="" if n >= 20 else "The board is hard to see" if n else "No board in view")
            if good >= 10:
                break
        self.show(title="Hold still for two seconds", text="", say="Hold still.")
        time.sleep(2.5)
        p = self.phone("POST", "/lock", {"iso": 200})["profile"]
        self.focus = p["focus_diopters"]
        note(f"focus {100 / max(self.focus, 0.01):.0f} cm")

    def aim(self):
        """The phone's camera locked, and its focus where the lens was calibrated: a stream needs the one, the lens the other. Best while
        there is light to lock it by."""
        if self.focus is None:
            try:
                self.focus = json.loads(Path(self.a.calibrations, "live_intrinsics.json").read_text(encoding="utf8")).get("focus_diopters")
            except (OSError, ValueError):
                pass
        s = self.phone("GET", "/status")
        if s.get("mode") != "locked":
            note("the camera is locked")
            s = self.phone("POST", "/lock", {"iso": 200})
        p = s.get("profile") or {}
        if self.focus is None:
            self.focus = p.get("focus_diopters")
        elif not p.get("focus_fixed") and abs((p.get("focus_diopters") or 0) - self.focus) > 0.01:
            note(f"focus from {p.get('focus_diopters')} to {self.focus:.2f} dpt, where the lens was calibrated")
            self.phone("POST", "/profile", {"focus_diopters": self.focus})

    def unlit(self):
        return Trouble("The camera can’t see the flash", "The controller answers, but no flash shows up in the pictures. Check in this order:",
                       self.word("unlit"), self.run.text()[-500:] if self.run else "")

    def warn(self, step, scan=False):
        """A screen of its own before the LEDs begin, each time: they flicker, and it goes on only once somebody says that nobody is at
        risk. `scan`: with the options of a scan."""
        self.close()                    # what the step before left on would flash behind the question
        n = self.RATE
        how = f"A short and a long flash take turns: that is a flicker of {n // 2} times a second, all the time." if scan and self.a.two_flashes else f"They flash {n} times a second, and {n // 2} times while the flash is timed, for some seconds at each start."
        self.show(step, "The LEDs are about to flicker", f"{how} Such light can trigger a seizure in people with photosensitive epilepsy, also in somebody who has never had one.", view="warning",
                  checks=["Nobody who may have it is in the room, or can come in or look in.", "Do not look into the LEDs, nor into the laser."], buttons=[["next", "Nobody is at risk, go on"], ["home", "Back to the start"]],
                  say="The lights are about to flicker. Is anybody here who may have epilepsy? Then stop now.")
        self.agree()

    def agree(self):
        """Until the person says to go on; anything else they say leaves the step."""
        try:
            while True:
                self.check()
                time.sleep(0.1)
        except Stop as s:
            if str(s) != "next":
                raise

    def lamps(self):
        """How the flash goes in a scan where it is not to stay as it is: the host's options."""
        return [*(["--auto-flash"] if self.a.auto_flash else []), *(["--two-flashes", f"{self.a.two_flashes:g}"] if self.a.two_flashes else [])]

    def lit_so(self):
        """Whether a stream runs with the laser and with the flash as a scan has it: the laser's step has it without the options."""
        said = " ".join(map(str, self.run.p.args)) if self.run else ""
        return "d=" in said and " ".join(f"'{x}'" for x in self.lamps()) in said

    def start(self, name, *flashes, more=()):
        """A stream with the flashes in step; how many times the flash outshines the room, and whether the engine may go by it."""
        self.close()
        self.aim()
        self.iso = self.iso or self.bright() or self.ISO
        self.run = Live(self.a, self.eyes, name, "--iso", str(self.iso), "--adjust", "live", *self.beside(name), *(x for f in flashes for x in ("--flash", f)), *more)
        self.show(text=self.word("catch"), alert="", progress=0.02)
        t, ratio = time.monotonic(), None
        for h in self.frames(75):
            log = self.run.text()
            self.show(progress=min(0.97, (time.monotonic() - t) / 14))
            if self.by_board(name) and self.another_board(self.eyes.picture):
                self.changed_board()
                return self.start(name, *flashes)
            v = self.eyes.levels[-12:]
            if h is not None and len(v) == 12 and max(v) - min(v) > 4 and "in step" not in log:
                lin = lambda x: (x / 255) ** 2.2  # noqa: E731
                ratio = (lin(max(v)) - lin(min(v))) / max(lin(min(v)), 1e-5)
            if "cannot be measured" in log:
                adds = re.search(r"it adds (-?[\d.]+) of 255", log)      # hardly anything, and the picture is dark: there is no flash. Else the room is too bright
                if adds and float(adds[1]) < 3 and v and max(v) < 60:
                    raise self.unlit()
                return ratio, False
            if "flashing in step" in log:        # the host says so of a flash it could not measure as well, hence after that
                note("\n".join(x for x in log.splitlines() if x.startswith("strobe:")))
                self.show(progress=None)
                return ratio, "outshines" not in log
        raise self.unlit()

    def by_board(self, name):
        """Whether the stream `name` goes by the board at all."""
        return True

    def changed_board(self):
        """In the middle of something another board turned up. A calibration goes on with it; a scan needs one that was made with it."""
        if self.flow == "scan" and (other := self.of_another_board()):
            self.close()
            raise Trouble("This is another board", other, ["The start screen has “Calibrate and scan” now."])

    def bright(self):
        """The ISO found before, with a flash as long as this one."""
        k = self.kept()
        return k.get("iso") if k.get("led_us", self.LED_US) == self.a.led_us else None

    def beside(self, name):
        """What the host is asked for beside the engine in the stream `name`."""
        told = Path(self.a.calibrations, "boardless.json")
        self.without = self.a.boardless and name.startswith("scan") and self.told(told)
        return ["--boardless", wsl(told), *(["--board-s", str(self.a.board_s)] if self.a.board_s else [])] if self.without else []

    def told(self, file):
        """Whether the file on the phone's sensors is there, and of the lens the engine has."""
        lens = file.with_name("live_intrinsics.json")
        if not file.exists() or not lens.exists():
            return False
        a, b = json.loads(file.read_text(encoding="utf8"))["camera"], json.loads(lens.read_text(encoding="utf8"))
        # as near as the host asks (scan_algo::geom::Intrinsics::same_model)
        same = all(abs(a[k] - b[k]) <= 0.002 * b[of] for k, of in (("fx", "fx"), ("fy", "fy"), ("cx", "width"), ("cy", "height"))) and np.allclose(a["dist"], b["dist"], rtol=0, atol=1e-3)
        if not same:
            note("! boardless.json is of another lens than live_intrinsics.json: the scan needs the board in sight")
        return same

    def kept(self, **more):
        """What this guide found and wants to know the next time, beside the calibrations."""
        f = Path(self.a.calibrations, "guide.json")
        with KEPT:
            try:
                k = dict(json.loads(f.read_text(encoding="utf8")))
            except (OSError, ValueError, TypeError):
                k = {}
            if more:
                f.with_suffix(".new").write_text(json.dumps(k | more, indent=2))
                os.replace(f.with_suffix(".new"), f)
        return k | more

    def lights_out(self, step, say):
        self.show(step, "Turn off the lights", self.word("lamps"), say=say)

    def still_bright(self, ratio):
        log = self.run.text() if self.run else ""
        if "outshines" not in log and ("half of the rows" in log or "no row is seen" in log):       # it is seen well, but not all over the picture
            self.show(title="The flash does not reach all of the picture", text=self.word("part"), ratio=ratio, alert="")
            self.voice.say(self.word("part_say"))
            self.pause(5)
            return
        self.show(title="Still too bright", text=self.word("bright"), ratio=ratio, alert="")
        self.voice.say(self.word("bright_say"))
        self.pause(5)

    def light(self):
        """The camera's brightness found, by the flash of the LEDs alone."""
        self.iso = self.iso or self.ISO
        self.warn("light")
        self.lights_out("light", "Now turn off the lights. The flashes will do.")
        time.sleep(3)
        for i in range(12):
            self.check()
            ratio, lit = self.start(f"light{i}", f"a={self.a.led_us}")
            time.sleep(1)
            white = float(np.quantile(cv2.cvtColor(self.eyes.picture, cv2.COLOR_BGR2GRAY), 0.9))
            note(f"ISO {self.iso}: white {white:.0f}, the flash {'?' if ratio is None else f'{ratio:.1f}'} times the room, lit {lit}")
            self.show(ratio=ratio, nums=[["white, of 255", f"{white:.0f}"], ["ISO", str(self.iso)], ["LEDs, µs", str(self.a.led_us)]])
            self.dim = lit
            if not lit:
                self.still_bright(ratio)
                continue
            if 0.76 * self.WHITE <= white <= 1.22 * self.WHITE:
                self.kept(iso=self.iso, led_us=self.a.led_us)
                return
            self.iso = int(np.clip(self.iso * (self.WHITE / max(white, 20)) ** 2.2 if white < 246 else self.iso / 3, 100, 3200))
        raise Trouble("The brightness could not be found", "After twelve tries the board is still too dark or too bright.", ["Do the LEDs light the board evenly?", "Is the phone about 35 cm above the board?"])

    def dark(self):
        """The room dark, the flashes and the laser in step: what a scan begins with."""
        self.close()
        self.warn("dark", scan=True)
        self.show("dark", self.word("hold"), self.word("ready"))
        self.aim()
        self.lights_out("dark", "Turn off the lights.")
        for _ in range(12):
            ratio, lit = self.start("scan", f"a={self.a.led_us}", f"d={self.a.laser_us}", more=self.lamps())
            self.dim = lit
            if lit:
                self.show(title="Dark enough", text="", ratio=ratio)
                return
            self.still_bright(ratio)
        raise Trouble("It does not get dark enough", "The flash has to outshine the room.", self.word("not_dark"))

    def numbered(self, h, corners):
        """The board's corners the engine found, with their places on the board: it draws them without their numbers."""
        b, p = self.board, Pose(h)
        nx, ny, q = b["squares_x"] - 1, b["squares_y"] - 1, b["square_mm"]
        grid = np.array([[(i % nx + 1) * q, (i // nx + 1) * q, 0.0] for i in range(nx * ny)])
        best = None
        for shift in ((0, 0, 0), (b["squares_x"] * q / 2, b["squares_y"] * q / 2, 0)):      # the frame's origin: a corner of the board, or its middle
            c = (grid - shift - p.at) @ p.axes
            if (c[:, 2] <= 0).all():
                continue
            u = np.c_[c[:, 0] / c[:, 2] * h[H["fx"]] + h[H["fx"] + 2], c[:, 1] / c[:, 2] * h[H["fx"] + 1] + h[H["fx"] + 3]]
            d = np.linalg.norm(corners[:, None] - u[None], axis=2)
            i, e = d.argmin(1), d.min(1)
            if best is None or np.median(e) < np.median(best[1]):
                best = i, e, d
        if best is None or np.median(best[1]) > 6:
            return None
        ok = best[1] < 12
        i = best[0][ok]
        return None if len(set(i)) != len(i) or len(i) < 15 else (grid[i].astype(np.float32), corners[ok].astype(np.float32))

    def layer(self, kind):
        return layer(self.eyes.draw, kind)

    def camera(self):
        self.show("camera", "Move the dot to the blinking slice", "Keep the phone pointed at the middle of the board.", view="map",
                  say="Now the camera. There is a map on the screen. Move the phone round the board, always pointed at its middle, until every slice is filled.")
        cells, last, views, area = [0] * 17, [0.0] * 17, [], np.zeros((4, 6), int)
        where = [(0.0, 0.0), *((r * np.cos(np.radians(45 * s)), r * np.sin(np.radians(45 * s))) for r in (18.5 / 52, 39 / 52) for s in range(8))]
        w, h_, now = 1440, 1080, 0.0
        try:
            for h in self.frames():
                if h is None:
                    continue
                w, h_ = int(h[0]), int(h[1])
                corners = self.layer(1)
                seen = len(corners) >= 15 and np.isfinite(h[H["euler"]])
                m = {"cells": cells, "need": NEED, "dot": None, "to": None}
                alert = ""
                if not seen:
                    alert = "No board in view" if len(corners) < 4 else "Show more of the board"
                else:
                    p = Pose(h)
                    m["dot"] = [float(v) for v in p.side / max(np.linalg.norm(p.side), 1e-6) * p.tilt / RINGS[-1][1]]
                    c, now = p.cell(), time.monotonic()
                    left = [i for i in range(17) if cells[i] < NEED and (i < 9 or min(cells[:9]) >= NEED)]
                    m["to"] = min(left, key=lambda i: np.hypot(where[i][0] - m["dot"][0], where[i][1] - m["dot"][1]), default=None)
                    if h[H["speed"]] > 250:
                        alert = "A little slower"
                    elif c is not None and cells[c] < NEED and now - last[c] > 0.3:
                        got = self.numbered(h, corners)
                        if got:
                            views.append(got)
                            cells[c] += 1
                            last[c] = now
                            gx, gy = (got[1][:, 0] * 6 / w).astype(int).clip(0, 5), (got[1][:, 1] * 4 / h_).astype(int).clip(0, 3)
                            area[gy, gx] += 1
                inner, outer = sum(c >= NEED for c in cells[:9]), sum(c >= NEED for c in cells[9:])
                covered = int((area > 0).sum())
                tip = ""
                if inner == 9 and outer >= 6:
                    if covered < 21:
                        tip = "Now bring the board into the dark corners of the picture"
                        if now - last[0] > 0.3 and seen and h[H["speed"]] <= 250:       # any view that fills an empty part of the picture
                            got = self.numbered(h, corners)
                            if got:
                                gx, gy = (got[1][:, 0] * 6 / w).astype(int).clip(0, 5), (got[1][:, 1] * 4 / h_).astype(int).clip(0, 3)
                                if (area[gy, gx] == 0).any():
                                    views.append(got)
                                    area[gy, gx] += 1
                                    last[0] = now
                    else:
                        break
                m["area"] = (area > 0).astype(int).tolist()
                done = (min(inner, 9) + min(outer, 6)) / 15 * 0.85 + min(covered, 21) / 21 * 0.15
                self.show(map=m, alert=alert, progress=done, nums=[["slices", f"{inner + outer} of 17"], ["views", str(len(views))], ["picture covered", f"{covered} of 24"], ["distance, mm", number(h[H["distance"]])], ["speed, mm/s", number(h[H["speed"]])], ["corners", str(len(corners))]],
                          buttons=[["next", "Enough, calculate from these"]] if len(views) >= 25 else [], **({"title": tip} if tip else {}))
                if tip:
                    self.voice.say(tip, every=15)
        except Stop as stop:
            if str(stop) != "next" or len(views) < 25:
                raise
        self.solve(views, (w, h_))

    def solve(self, views, size):
        self.show(title="Working out the lens", text="", progress=0.95, alert="", buttons=[], say="Good. Working out the lens.")
        flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
        guess = np.array([[size[0] * 0.76, 0, size[0] / 2], [0, size[0] * 0.76, size[1] / 2], [0, 0, 1]], float)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 60, 1e-7)

        def fit(v):
            return cv2.calibrateCamera([o for o, _ in v], [c for _, c in v], size, guess.copy(), np.zeros(5), flags=flags, criteria=crit)

        def off(v, k, d):
            e = []
            for o, c in v:
                ok, r, t = cv2.solvePnP(o, c, k, d)
                e.append(float(np.sqrt((np.linalg.norm(cv2.projectPoints(o, r, t, k, d)[0][:, 0] - c, axis=1) ** 2).mean())))
            return np.array(e)

        for _ in range(3):                       # views that do not fit the rest are left out
            rms, k, d, *_ = fit(views)
            e = off(views, k, d)
            keep = e < max(2.5 * np.median(e), 0.5)
            if keep.all() or keep.sum() < 20:
                break
            views = [v for v, y in zip(views, keep) if y]
        test = views[::4]
        _, k1, d1, *_ = fit([v for i, v in enumerate(views) if i % 4])
        held = float(np.sqrt((off(test, k1, d1) ** 2).mean()))
        note(f"camera: {len(views)} views, rms {rms:.3f} px, {held:.3f} px on views kept back; fx {k[0, 0]:.1f} fy {k[1, 1]:.1f} cx {k[0, 2]:.1f} cy {k[1, 2]:.1f} dist {np.round(d.ravel(), 4)}")
        if held > 1.2:
            raise RuntimeError(f"the lens did not come out: {held:.2f} px off on the views kept back")
        lens, told = {
            "fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2], "dist": [float(x) for x in d.ravel()[:5]], "calibrated": True,
            "width": size[0], "height": size[1], "camera_id": "0", "focus_diopters": self.focus, "rms_px": float(rms)}, None
        if self.a.boardless:
            # these views take the print for flat, and it is not: from every frame of the film the lens comes out several times
            # better, and how the sensors sit with it
            film = self.run.status().get("capture_dir")
            self.close()
            self.show(text="The lens and the sensors, from the whole film. About a minute and a half; you can put the phone down.", say="Now more exactly, from the whole film. It takes a minute and a half. You can put the phone down.")
            try:
                if not film:
                    raise ValueError("the host did not say where the film is")
                lens, told = sensors.calibrate(str(windows(film)), log=note)
                held = lens["rms_px"]
            except (SystemExit, OSError, KeyError, ValueError, np.linalg.LinAlgError) as e:
                note(f"! the film does not tell how the sensors sit: {e}")
                self.voice.say("The sensors could not be found from this film. The scan will need the board in view.")
        for name, o in (("live_intrinsics.json", lens), ("boardless.json", told)):
            f = Path(self.a.calibrations, name)
            f.write_text(json.dumps(o, indent=2, default=float)) if o else f.unlink(missing_ok=True)
        Path(self.a.calibrations, "laser_plane.json").unlink(missing_ok=True)      # it was fitted with the camera before this one
        self.show(title="The camera is ready", text="", nums=[["camera error, px", f"{held:.2f}"], ["views", str(len(views))], ["focal length, px", f"{lens['fx']:.1f}"]], progress=1)
        self.voice.say(f"The camera is ready. Its error is {held:.1f} pixels.")
        time.sleep(2)

    def laser(self):
        self.warn("laser")
        self.show("laser", "Clear the board", "Nothing on it: the laser’s line is to lie on the board itself. Do not look into the beam.", say="Now the laser. Take everything off the board and point the line at it. The laser is about to come on.")
        time.sleep(2)
        _, lit = self.start("scan", f"a={self.a.led_us}", f"d={self.a.laser_us}")
        self.dim = lit
        self.run.ask("PLANE_START")
        self.show(title="Draw the line over the board", text="Nearer, further, tilted, turned.", view="laser", alert="" if lit else "It is bright in the room again", say="Draw the line slowly over the whole board. Nearer, further, tilted and turned.")
        t, line = 0.0, ""
        for h in self.frames(400):
            if h is None:
                continue
            if time.monotonic() - t > 0.5:
                t, s = time.monotonic(), self.run.status()
                new = (s.get("messages") or {}).get("plane") or ""
                if new != line:
                    note(f"plane   {new}")
                line = new
            if line.startswith("SAVED"):
                rms = float(re.search(r"rms ([\d.]+)", line)[1])
                self.show(title="The laser is ready", text="", progress=1, nums=[["plane error, mm", f"{rms:.2f}"]], alert="", say=f"The laser is ready. Its error is {rms:.1f} millimetres.")
                time.sleep(2)
                return
            if "NOT saved" in line:
                raise Trouble("The laser’s plane was not kept", "Its lines do not lie in one plane well enough.", ["Does the laser sit firmly on the phone?", "Was the board bare?"], line)
            d = h[H["distance"]]
            hint = "Draw the line over the board"
            for key, text in (("nearer", "Nearer and further: different heights are needed"), ("alike", "Turn the phone: the lines are too much alike"), ("vary", "Change the tilt and the place of the line"),
                              ("one plane", "The lines are not in one plane. Is the laser loose?"), ("not precise", "Show more of the board, nearer and tilted"), ("checking", "The plane is found, checking it. A little more")):
                if key in line:
                    hint = text
            self.voice.say(hint, every=14)
            num = lambda i: float(h[i]) if np.isfinite(h[i]) else 0.0  # noqa: E731
            self.show(title=hint, text="", alert="No line on the board" if h[H["laser"]] < 20 else "", nums=[["lines", f"{num(H['plane_lines']):.0f}"], ["last error, mm", f"{num(H['plane_rms']):.2f}"], ["distance, mm", number(d)], ["line, px", number(h[H["laser"]])], ["corners", number(h[H["corners"]])], ["speed, mm/s", number(h[H["speed"]])]],
                      laser={"depth": num(H["depth"]), "depth_need": 40, "spread": num(H["plane_spread"]), "spread_need": 0.2, "lines": num(H["plane_lines"]), "lines_need": 10, "distance": float(d) if np.isfinite(d) else None})
        raise Trouble("The laser’s plane did not come out", "Six minutes were not enough.", ["Does the laser sit firmly on the phone?", "Is the line sharp and bright on the board?"], line)

    # ── the scan ──

    def place(self):
        """The thing put down; the scan then begins by itself."""
        if self.more:
            title, text = "Leave everything as it is", "This scan goes on with the one before: the object must lie on the board as it did."
        elif self.mode == "board":
            title, text = "Put the object on the board", "They will turn together, so the object must not slide: a bit of tape or putty under it is enough. Leave what lies around where it is."
        else:
            title, text = "Put the object in the middle", "From now on nothing may move: not the object, not the board, not what lies around them. For the first ten seconds keep the board in view."
        self.show("scan", title, text, view="place", buttons=[["next", "Start now"]], say=f"{title}. The scan starts in twelve seconds.")
        try:
            for left in range(12, 0, -1):
                self.show(small=f"the scan starts in {left} s")
                self.pause(1)
        except Stop as s:
            if str(s) != "next":
                raise

    def covering(self, begun):
        """What asks, during a scan, what is still missing; None where that cannot be asked."""
        return cover.Cover.of(self.a.gpy, self.a.calibrations, self.board, begun)

    def covers(self, cov, h, pose, now):
        """The laser's line of a frame that was taken, for `cov`."""
        cov.add(self.eyes.line(h), pose.axes, pose.at, now)

    def together(self, h, g, stage, now):
        """What the person is told by, of a frame's result, its verdict and where the phone is: with one phone these."""
        return h, g, stage

    def takes(self):
        """Whether what the engine accepts becomes part of the scan."""
        return True

    def void(self):
        """Since when nothing became part of the scan though it was counted, told once; None where all did."""

    def verdict(self, tone, title, small):
        """The last word on how the scan goes, for the screen."""
        return tone, title, small

    def held(self, h, b, free, stuck):
        """What gives the camera's place, for the screen: [what, more of it, whether it is lost]."""
        k = self.board
        seen = f"{number(h[H['corners']])} of the board’s {(k['squares_x'] - 1) * (k['squares_y'] - 1)} corners in view"
        if not self.without or stuck:
            return ["the board alone", seen, False]
        if b.get("pose") == "lost" and free:
            return ["nothing, the place is lost", "look at what was already scanned", True]
        apart = b.get("unlaid") or {}
        if apart.get("now"):        # the tracker goes on in a map of its own; what it scans is taken once that is laid on the board's
            wait = f"; {apart['frames']} frames wait" if apart.get("frames") else ""
            return ["a new stretch, not placed yet", f"show the board or a scanned place{wait}", False]
        if not free:
            return ["the board, for now", f"what lies around is being learnt, {seen}", False]
        return ["the board and what lies around" if self.mode == "board" else "everything in sight", f"{b.get('points') or 0} points held" + (f", {seen}" if self.mode == "board" else ", the board may leave the picture"), False]

    @staticmethod
    def outshone(s):
        """Whether the host says that the room is brighter than the flash: of either phone, where there are two."""
        x = (s.get("last_second") or {}).get("strobe") or s.get("strobe") or {}
        return any(((e or {}).get("flash") or {}).get("outshone") for e in (x, x.get("a"), x.get("b")))

    @staticmethod
    def flashed(strobe):
        """How long the last flashes were, and how much of the picture each burnt out."""
        return ", ".join(f"{f['us'] / 1000:.2f} ({100 * f['burnt']:.0f}%)" for f in ((strobe or {}).get("flash") or {}).get("lit") or []) or "-"

    def numbers(self, h, s, b):
        """What is measured, for the screen: [name, value]."""
        n, x, fit = s.get("numbers") or {}, s.get("last_second") or {}, ((s.get("adjust") or {}).get("fit") or {})
        raw, sure = n.get("cloud_raw") or 0, (s.get("adjust") or {}).get("confirmed") or n.get("cloud_points") or 0
        mid = lambda k: number((x.get(k) or {}).get("median"))  # noqa: E731
        return [["points", number(raw)], ["confirmed twice", number(sure)], ["frames accepted", f"{number(h[H['accept']])}%"], ["speed, mm/s", number(h[H["speed"]])], ["turn, deg/s", number(h[H["turn"]], 1)], ["distance, mm", number(h[H["distance"]])],
                ["corners", number(h[H["corners"]])], ["corner error, px", number(h[H["rms"]], 2)], ["line, px", number(h[H["laser"]])], ["points held", f"{b.get('points') or 0}" + (f" / {b['looked']}" if b.get("looked") else "") if b else "-"], ["tracker, ms", number(b.get("ms"), 1)],
                ["engine, ms", mid("engine_ms")], ["delay, ms", mid("result_ms")], ["film, Mbit/s", number(x.get("bytes", 0) * 8e-6, 1)], ["flash, ms (burnt out)", self.flashed(x.get("strobe"))], ["passes apart, mm", number(fit.get("visits_apart_after_mm"), 2)]]

    def scan(self):
        if not self.lit_so():
            self.dark()
        self.eyes.kept, self.eyes.dots = False, b""
        more = self.more             # until this one is there: broken off and begun again it still goes on with the others
        self.place()
        self.scans += 1
        name = f"scan{self.scans}"
        session = {"dir": name, "session_id": name, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "photos": False, "fresh": True}
        for line, well in (("PHOTOS_START " + json.dumps(session), "photos on"), ("SCAN_START", "scanning")):
            if not (r := self.run.ask(line)).startswith(well):
                raise RuntimeError(f"the scan did not begin: {r}")
        b = self.run.status().get("boardless") or {}
        stuck, moved = b.get("why"), b.get("moved", 0)          # what it cannot go on without the board for; how often a hand moved that
        self.show(title="Steady", text="", view="scan", buttons=[["next", "Finish scan"]],
                  say="Scanning. " + ("Hold the line across the object and turn the board. " if self.mode == "board" else "Move the line slowly across the whole object and go round it. ") + ("Keep the board in view for the first seconds." if self.without and not stuck else "The board has to stay in view."))
        gate = self.config.get("gate") or {}
        own = gate.get("max_speed_mm_s", 50), gate.get("max_turn_deg_s", 10)      # else the engine's own (scan_algo::gate::GateCfg)
        begun = self.had if more else []                                          # what the scans this one goes on with have seen of the thing
        cov = self.covering(begun) if self.without and not stuck else None
        since, trouble = None, None      # when all sides had been seen; what was said of the search for what is missing
        went, calm, fast, t0, s, t, free, asking, told = [], Calm(), deque(maxlen=12), time.monotonic(), {}, 0.0, False, False, ""
        turned_at, waits, passed = -1e9, False, 0        # board-driven, after a turn: for the board's first poses in its new place; frames taken in a row
        whole, over, self.reply = 0, True, None
        try:
            for h in self.frames(LONGEST):
                if h is None:
                    continue
                now, g = time.monotonic(), int(h[H["gate"]]) if np.isfinite(h[H["gate"]]) else 1
                limit, limit_turn = not stuck and (s.get("boardless") or {}).get("limits") or own      # with a flash the tracker allows more than the settings
                pose = Pose(h) if np.isfinite(h[H["euler"]]) else None
                stage = {"at": None, "look": None, "bearing": None}
                if pose:
                    at = z_up(pose.at, 2 * self.middle[1])
                    x, y = at[:2] - self.middle
                    round_ = float(np.degrees(np.arctan2(y, x)) % 360)         # where the phone is round the board, counterclockwise from above
                    self.stood = round_
                    stage = {"at": at.tolist(), "look": z_up(pose.axes[:, 2], 0).tolist(), "bearing": round_}
                    if g == 0 and h[H["in_volume"]] > 15 and pose.tilt > 12 and self.takes():
                        went.append((now, int(round_ // 45)))
                    if g == 0 and cov and self.takes():
                        self.covers(cov, h, pose, now)
                h, g, stage = self.together(h, g, stage, now)
                if pose := stage["at"] is not None:
                    round_ = self.stood = stage["bearing"]
                if cov and cov.look(now):
                    self.eyes.red = cov.red
                    note(f"so far  {cov.missed:.0f} cm2 can still be scanned, from {len(cov.open)} places" + (f"; {cov.lost:.0f} the laser does not take" if cov.lost else ""))
                if cov and cov.trouble != trouble:
                    trouble = cov.trouble
                    if trouble:
                        note(f"! what is missing cannot be told: {trouble}")
                b = s.get("boardless") or {}
                fast.append(h[H["speed"]] > max(BY_HAND * own[0], 1.25 * limit))
                if self.mode == "board" and (b.get("turning") or sum(fast) > 0.6 * fast.maxlen):      # the tracker's word where it has one
                    turned_at = now
                    calm.seen.clear()
                turning = now - turned_at < 1.5      # a hand pauses, and takes hold again
                if self.without and b and b.get("why") != stuck:
                    # nothing can be followed, or no more: the engine alone goes on. Or it can again
                    if b.get("why") and not stuck:
                        free = False
                        note(f"! the scan needs the board in sight: {b['why']}")
                        self.voice.say("From here on the board is needed. Keep it in view.", once=True)
                    stuck = b.get("why")
                if self.without and b.get("moved", moved) != moved:
                    # all is to be learnt anew, the print's shape first. What was scanned since the board was last seen in its place is
                    # left out, and its sides are to be gone round again; the status was asked for up to 0.7 s after that
                    moved, free, lost = b["moved"], False, b.get("left_out_s") or 0
                    went = [w for w in went if w[0] < t - 0.8 - lost]
                    if cov:
                        cov.forget(t - 0.8 - lost, now, self.mode == "world")
                        self.eyes.red = cov.red
                    asking = self.mode == "world"
                    note(f"** the board was moved by hand, {lost:.1f} s of the scan left out")
                    waits, passed = not asking, 0
                    self.voice.say("The board moved. In this mode everything has to stay still. Keep the board in view until I say so." if asking else "Wait. Keep the board in view.", once=True)
                if self.without and b and not stuck and free == b.get("needs_board", True):
                    free, asking = not free, False
                    note("** the place is learnt, the board may leave the picture" if free else "** the board is needed again")
                    self.voice.say("The board is no longer needed." if free else "The board is needed again. Keep it in view until I say so.", once=True)
                if self.reply:
                    if self.reply == "turn":
                        self.pick("board")
                    self.reply, asking = None, False
                passed = passed + 1 if g == 0 else 0
                if waits and passed >= 10 and not turning:
                    waits = False            # the engine takes points by the board again; what lies around is learnt meanwhile
                    self.voice.say("Go on, with the board in view.", once=True)
                word = "ok" if g == 0 else "slow" if g in SLOW else ("lost" if free and self.mode != "board" else "board") if g in SEE else None      # a turned board is found by itself, not by what was seen before
                word = calm(None if turning else word, now)
                if asking:
                    tone, title, small = "lost", "The board moved", "what was scanned before is kept"
                elif turning:
                    tone, title, small = "turn", "The board is turning", "the scan goes on when it stops"
                elif self.without and not stuck and b and not free:
                    tone, title = "turn", "Wait, keep the board in view" if waits else "Go on, keep the board in view" if moved and self.mode == "board" else "Keep the board in view"
                    small = f"learning the place, {b.get('views', 0)} of {b.get('views_needed', 0)} views" if b.get("views", 0) < b.get("views_needed", 0) else f"learning the place, {b.get('learnt_s') or 0:.0f} of 10 s"
                else:
                    tone, title, small = {"ok": ("ok", "Steady", f"the scan ends in {max(0, LONGEST - now + t0):.0f} s" if now - t0 > LONGEST - 30 else ""), "slow": ("slow", "Slow down", f"{h[H['speed']]:.0f} mm/s, the limit is {limit}" if h[H["speed"]] > limit else f"{h[H['turn']]:.0f} deg/s, the limit is {limit_turn}" if h[H["turn"]] > limit_turn else ""), "board": ("board", "Show more of the board", ""),
                                          "lost": ("lost", "Lost, go back a little", "to where you have already scanned")}[word]
                if not (asking or turning):
                    tone, title, small = self.verdict(tone, title, small)
                if title != told:
                    told = title
                    if tone in ("slow", "board", "lost") and not asking:
                        self.voice.say(title, every=9)
                if now - t > (0.3 if self.mode == "board" else 0.7):
                    t, s = now, self.run.status()
                if (void := self.void()) is not None:          # what was counted since then is not in the scan
                    went = [w for w in went if w[0] < void]
                    if cov:
                        cov.forget(void, now, False)
                # one that goes on with another needs only what that has missed, once it is known
                rest = begun and cov and cov.helped and cov.alive(now)
                sides = [1 if rest else min(sum(k == i for _, k in went) / SIDE, 1) for i in range(8)]
                seen = min(sides) >= 1
                since = (since or now) if seen else None
                # a side from where something is still to be had is not done, however long it was looked at
                holes = {cov.side(p["at"]): p for p in reversed(cov.open)} if cov else {}
                sides = [min(x, 0.9) if i in holes else x for i, x in enumerate(sides)]
                left, way = [i for i in range(8) if sides[i] < 1], ""
                to = None
                if left and pose:
                    to = min(left, key=lambda i: abs(turned(45 * i + 22.5 - round_)))
                    d = turned(45 * to + 22.5 - round_)
                    way = "Go to the blinking side." if self.mode != "board" else "Now the side before you." if abs(d) < 25 else f"Turn the board {way_round(d, 15)}."
                    if seen:
                        way = f"The laser has not reached the red yet, {cov.missed:.0f} cm². {way} Hold the phone {holes[to]['high'] / 10:.0f} cm above the table."
                        self.voice.say("Not all of the object is scanned. Go on where the screen shows it.", every=30)
                elif seen:
                    way = "Looking for what was missed. Go on."
                self.show(tone=tone, title=title, small=small, text=way if tone in ("ok", "slow", "board") else "", scan=stage | {"sides": sides, "to": to}, holds=None if asking else self.held(h, b, free, stuck), progress=sum(sides) / 8,
                          alert="Is a lamp on? It is brighter than the flash" if self.outshone(s) else "",
                          nums=[] if asking else [*([["still to scan, cm²", number(cov.missed)]] if cov and cov.missed is not None else []), *self.numbers(h, s, b)],
                          buttons=[["stay", "Go on from here", "Keep the board in view until its new place is learnt."], ["turn", "Switch to board-driven", "Then the board may be turned at will."], ["next", "Finish scan"]] if asking else [["next", "Finish scan"]])
                whole = whole + 1 if seen and not asking and (not cov or cov.done(now, since)) else 0
                if whole == 1:
                    t = 0.0                 # the status anew: a side may just have been left out
                if whole == 3:
                    self.voice.say("The laser does not take the rest. Finishing." if cov and cov.lost else "All sides are done. Finishing.")
                    break
        except Stop as stop:
            over = str(stop) == "next"
            if not over:
                raise
        finally:
            self.eyes.red = np.zeros((0, 3))
            if cov:
                cov.end()
            if self.run and self.run.p.poll() is None:
                self.show(title="Finishing", small="fitting the passes to each other", tone="ok", silent=False, text="", alert="", buttons=[])
                note(f"{self.run.ask('SCAN_STOP')} | {self.run.ask('PHOTOS_STOP')} | {time.monotonic() - t0:.0f} s")
            if not over:
                if d := self.run and self.run.p.poll() is None and self.run.status().get("capture_dir"):
                    self.shelf.note(windows(d).name, mode=self.mode)
                self.close()             # the next try is a film of its own: ../postscan takes all from a film's first start to its last stop
        s = self.run.status()
        self.folder = windows(s["engine_dir"]) / "sessions" / name
        self.captures, self.more = [*(self.captures if more else []), windows(s["capture_dir"])], False
        self.had = cov.lines if cov else begun
        self.shelf.note(self.captures[-1].name, mode=self.mode)

    # ── what became of it ──

    def cloud(self, file):
        """A cloud on the screen, in place of the running scan's. -> its numbers"""
        p = ply.read(file)
        q = p[np.random.default_rng(0).permutation(len(p))[:90000]]
        self.eyes.show_cloud(np.c_[q, np.full(len(q), 3)].astype("<f4").tobytes())
        return [["points", number(len(p))], ["size, mm", " × ".join(f"{x:.1f}" for x in shelf.size(p)) if len(p) else "-"]]

    def result(self):
        self.close()                 # nothing flashes while the scan is looked at
        opened, self.opened, self.old = self.opened, False, self.opened
        file = shelf.cloud_of(self.folder)
        if not file:
            raise Trouble("The scan is empty", f"There is no cloud in {self.folder}.", ["Did the laser’s line lie on the object?", "Was the board in view?"])
        nums = self.cloud(file)
        f = shelf.fit_of(self.folder)
        if f.get("visits_apart_after_mm") is not None:
            nums += [["passes apart, mm", f"{f['visits_apart_before_mm']:.2f}"], ["after the fit, mm", f"{f['visits_apart_after_mm']:.2f}"]]
        note(f"result: {file} {nums}")
        self.file, self.out = file, None
        self.saved = lambda **more: self.show("result", "Scan saved" if not opened else "Scan", str(file), view="cloud", nums=nums, buttons=[["model", "Build the model"], *([] if opened else [["more", "Scan more"]]), ["folder", "Show in folder"], ["home", "Back to the start"]], **more)
        self.saved(say=None if opened else "The scan is saved. Leave the object there: looking for what was missed.")
        do = (self.modelled if (Path(f"{self.captures[-1]}.post") / "model.glb").is_file() else None) if opened else self.missed
        while True:
            try:
                if do:
                    do, now = None, do
                    now()
                self.check()
                time.sleep(0.1)
            except Stop as s:
                if str(s) == "next":         # the model broken off
                    self.saved()
                elif str(s) == "model":
                    do = self.model
                else:
                    raise

    def program(self, *command):
        """A program on this PC, begun; -> each line it says, as it says it. It is ended, with all it started, when the person wants
        something else; CalledProcessError where it ended badly."""
        return self.lines(subprocess.Popen(list(map(str, command)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8", errors="replace"))

    def lines(self, p):
        lines = queue.Queue()
        threading.Thread(target=lambda: [lines.put(x.rstrip()) for x in p.stdout], daemon=True).start()
        try:
            while p.poll() is None or not lines.empty():
                self.check()
                try:
                    yield lines.get(timeout=0.2)
                except queue.Empty:
                    continue
        finally:
            if p.poll() is None:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, p.args)

    def after(self, tool, told, *options):
        """A program of ../postscan on the scans, `told` each line it says. -> whether it came to its end"""
        said = []
        try:
            lines = self.program(self.a.gpy, "-u", POSTSCAN / tool, *self.captures, *options)
        except OSError as e:             # another PC: the scan is there all the same
            self.saved(error=f"The gaps and the model cannot be worked out on this PC. --gpy {self.a.gpy}: {e.strerror}")
            return False
        try:
            for x in lines:
                said.append(x)
                note(x)
                told(x)
        except subprocess.CalledProcessError:
            self.saved(error=" ".join([x for x in said if x][-1:]) or tool)
            self.voice.say("That did not work. The reason is on the screen.")
            return False
        return True

    def missed(self):
        """What the scans have not seen, on the screen, and where to stand to get it."""
        out = Path(f"{self.captures[-1]}.gaps")
        self.show(title="Looking for gaps", text="A minute or two. Leave the object where it is.", progress=0.05, error="", buttons=[["home", "Back to the start"]])
        steps = iter((0.4, 0.8, 0.9, 0.97))

        def told(line):
            if re.match(r"(poses|surface|mesh|gaps): [\d.]+ s", line):
                self.show(progress=next(steps, 0.97))

        if self.after("gaps.py", told, "--out", str(out)):
            self.gaps(out)

    def gaps(self, out):
        stands, r = shelf.places(out)
        g, m, board = r["gaps"], r["mesh"], self.mode == "board"
        self.eyes.show_solid(shelf.solid(out))
        at, rows = self.stood, []
        for i, p in enumerate(stands):
            round_ = float(np.degrees(np.arctan2(p["at"][1] - self.middle[1], p["at"][0] - self.middle[0])))
            shows, there = f"Shows {p['cm2']:.0f} cm²", f"{p['high'] / 10:.0f} cm above the table, {p['far'] / 10:.0f} cm from the object"
            rows.append({"at": p["at"], "title": ("Then " if i else "") + way_round(turned(round_ - at), 5) if board else shows, "text": f"{shows}. Phone {there}" if board else there})
            at = round_
        k = len(rows)
        count = {1: "One", 2: "Two", 3: "Three", 4: "Four"}.get(k, str(k))
        title = "Nothing is missing" if not k else (f"Turn the board {'once' if k == 1 else 'twice' if k == 2 else f'{count.lower()} times'} more" if board else f"{count} more {'place' if k == 1 else 'places'} to scan from")
        text = (f"The laser never reached the red, {g['missed_cm2']:.0f} cm². " + ("The object must stay as it is on the board. Click a turn to see what it shows." if board else "Don’t move anything. Click a place to look from it.")) if k else "The object can be taken away."
        self.show(title=title, text=text, progress=None, view="gaps", places=rows, board=board, stood=self.stood, foot=f"Another {g['out_of_reach_cm2']:.0f} cm² can’t be reached this way: turn the object over and scan it separately." if g["out_of_reach_cm2"] >= 1 else "",
                  nums=[["size, mm", " × ".join(f"{x:.0f}" for x in m["size_mm"])], ["missing, cm²", f"{g['missed_cm2']:.0f}"], ["points", number(r["surface"]["points"])]],
                  buttons=[*([["more", "Scan more"], ["model", "Enough, build the model"]] if k else [["model", "Build the model"], ["more", "Scan more"]]), ["home", "Back to the start"]], say=title + ".")

    def model(self):
        self.dim = False
        out, times, done = Path(f"{self.captures[-1]}.post"), self.kept().get("times") or {}, {}
        t0, anew = time.monotonic(), []

        def shown():
            left = [n for n in MODEL if n not in done]
            known = all(n in times for n in MODEL)
            whole = sum(times.values()) if known else 0
            spent = sum(times[n] for n in done if n in times) if known else 0
            running = min(time.monotonic() - t0 - sum(done.values()), times[left[0]]) if known and left else 0
            self.show(title=f"Building the model, {max(1, round((whole - spent - running) / 60))} min left" if known and left else "Building the model", progress=(spent + max(running, 0)) / whole if known and whole else len(done) / len(MODEL),
                      jobs=[[MODEL[n], "done" if n in done else "now" if left and n == left[0] else "", f"{done.get(n, times.get(n)):.0f} s" if n in done or n in times else ""] for n in MODEL])

        self.show("result", "Building the model", "You can take the object away and turn the lights on.", view="build", buttons=[["next", "Stop building"]], say="Building the model. You can take the object away.")
        shown()

        def told(line):
            nonlocal t0
            m = re.match(r"(\w+): ([\d.]+) s", line)
            if m and m[1] in MODEL:
                done[m[1]] = float(m[2])
                anew.append("there already" not in line)
                if not anew[-1]:
                    t0 -= done[m[1]]         # it took that long, but another time
                if m[1] in ("mesh", "colour"):
                    self.eyes.show_solid(shelf.solid(out))
            shown()

        if self.after("postscan.py", told, "--out", str(out)):
            if len(done) == len(MODEL) and all(anew):
                self.kept(times=done)
            self.modelled(say=True)

    def modelled(self, say=False):
        out = self.out = Path(f"{self.captures[-1]}.post")
        r = json.loads((out / "report.json").read_text(encoding="utf8"))
        v, m, g, s = r["verdict"], r["mesh"], r["gaps"], r["surface"]
        self.eyes.show_solid(shelf.solid(out))
        self.dim = False
        text = f"The laser didn’t reach {100 * g['missed_share']:.0f}% of the surface. The shape there is a guess from what surrounds it. See it under Gaps." if v["verdict"] == "more" else " ".join(v["why"])
        old = self.old
        self.show("result", VERDICT[v["verdict"]], text, view="model", buttons=[*([["more", "Scan more", "Only if the object hasn’t been moved since."]] if v["verdict"] == "more" and not old else []), ["blender", "Open in Blender"], ["folder", "Show in folder"], ["report", "Scan report"], ["home", "Back to the start"]],
                  nums=[["size, mm", " × ".join(f"{x:.1f}" for x in m["size_mm"])], ["volume, cm³", f"{m['volume_cm3']:.0f}"], ["points", number(s["points"])], ["passes apart, mm", number(s.get("passes_spread_mm"), 2)], ["points to model, mm", number((m.get("points_to_mesh_mm") or [None])[0], 2)], ["triangles", number(m.get("faces"))],
                        ["missing, cm²", f"{g['missed_cm2']:.0f}"], ["guessed", f"{100 * m['guessed_share']:.0f}%"], ["frames", number(r["poses"].get("frames"))]], say=VERDICT[v["verdict"]] + "." if say else None)

    def act(self, what):
        """Something opened on this PC, beside the guide."""
        f = {"folder": self.out / "report.json" if self.out else getattr(self, "file", None), "blender": self.out and self.out / "model.blend", "report": self.out and self.out / "passport.html"}[what]
        if not f or not Path(f).exists():
            note(f"! {what}: nothing there yet")
        elif what == "folder":
            subprocess.Popen(["explorer.exe", "/select,", str(f)])
        elif what == "report":
            webbrowser.open(Path(f).as_uri())
        else:
            os.startfile(f)

    def open(self, name):
        """A scan of the list, to be looked at."""
        c = self.shelf.capture(name)
        if c and shelf.is_room(c):
            self.elsewhere, self.mode = name, "tool"
        elif c and (at := self.shelf.session(c)):
            self.captures, self.folder, self.opened, self.of = [c], at, True, (self.shelf.known.get(name) or {}).get("mode")
            self.wish = "open"

    def answer(self, path, asked):
        """What the page asks for beyond what every guide has: (bytes, their kind), or None."""

    # ── all of it ──

    def go(self):
        if not self.leads():
            raise Over(self.mode)
        at, start, self.a.start = "home", self.a.start, None
        if start:
            self.flow, at = "calibrate", start
        show, self.a.show = self.a.show, None
        if show:
            self.now, at = "result", None
            self.show("result", "Scan", str(Path(show).resolve()), view="cloud", nums=self.cloud(show), buttons=[["home", "Back to the start"]])
        while True:
            try:
                if at == "home":
                    self.now = at
                    self.home()
                elif at:
                    way = self.FLOWS[self.flow]
                    begun, at = way.index("light" if at == "camera" else at), None          # the camera's stream, of the LEDs alone, begins there
                    for step in way[begun:]:
                        self.now = step
                        note(f"── {step}")
                        try:
                            getattr(self, step)()
                        except Stop as s:
                            if str(s) != "next":
                                raise
                        else:
                            if step == self.CALIBRATED:
                                self.kept(board=self.board)
                self.pause(0.2)
            except Stop as s:
                w = str(s)
                self.more = w == "more" or self.more and w in ("again", "next")       # anything else begins another thing
                if w == "again":
                    at = self.now
                elif w in ("scan", "more", "calibrate"):
                    self.flow = "calibrate" if w == "calibrate" else "scan"
                    at = self.FLOWS[self.flow][0]
                elif w == "open":
                    self.flow, at = "scan", self.FLOWS["scan"][-1]
                elif w in self.FLOWS["calibrate"]:
                    self.flow, at = "calibrate", w
                elif w == "next":
                    at = None
                else:
                    at = "home"
            except Over:
                raise
            except Exception as e:      # whatever it was, the lights go off and the person can go on
                if not isinstance(e, Trouble):
                    note(traceback.format_exc(), echo=False)
                self.close()
                self.trouble(e)
                at = None


class Stage:
    """Who leads now, for the page: the guide of the two modes at the table, or the scan tool's."""

    window = None          # the one beside the page (window.py)

    def __init__(self, guide):
        self.guide = self.first = guide
        self.tool, self.pair = guide if "tool" in guide.LEADS else None, None

    def go(self):
        while True:
            try:
                self.guide.go()
            except Over as o:
                self.over(o.mode, o.scan)

    def over(self, mode, scan):
        g, phones = self.first, self.guide.phones
        g.phones = phones
        if mode != "tool" and phones == 2:
            if not self.pair:
                import twophones
                self.pair = twophones.Pair(twophones.settings(g.a), of=g)
                g.a.start = g.a.show = None
            g = self.pair
        if mode == "tool":
            if not self.tool:
                sys.path.append(str(SCANTOOL))
                import scantool
                self.tool, g.a.start = scantool.ScanTool(scantool.settings(g.a), of=g), None
            g = self.tool
        g.mode, g.ui, g.elsewhere, g.wish = mode, self.guide.ui, None, None      # a click on its way was for the guide before
        g.phones = phones
        self.first.kept(mode=mode, **({"phones": phones} if getattr(self.first.a, "second", None) else {}))          # beside the first one's calibrations: it is asked for it the next time
        self.guide.leave()
        g.enter()
        self.guide = g
        if scan:
            g.open(scan)


def serve(stage, port):
    page = Path(__file__).with_name("strobed.html")
    wishes = {"next", "again", "home", "quit", "scan", "calibrate", "more", "model"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def answer(self, body, kind="application/json", keep=False):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if keep else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def ours(self):
            # a page of the web that a browser on this PC has open does not get the camera, nor the buttons
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}") or self.headers.get("Origin", f"http://{self.headers.get('Host')}") != f"http://{self.headers.get('Host')}":
                self.send_error(403)
                return False
            return True

        def do_GET(self):
            if not self.ours():
                return
            path, _, query = self.path.partition("?")
            asked = {k: int(v[0]) for k, v in parse_qs(query).items() if v[0].isdigit()}
            guide = stage.guide
            e = guide.eyes
            if path == "/":
                self.answer(page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/live":
                n = asked.get("n", 0)
                guide.await_picture(asked)
                last, lines = LOG.since(asked.get("l", 0))
                with e.lock:
                    j = {"n": e.n, "size": e.size, "cloud": e.cloud, "solid": e.solids, "ui": guide.ui, "muted": guide.voice.muted, "live": e.live, "lit": guide.run is not None, "dim": guide.dim, "mode": guide.of if guide.old else guide.mode, "l": last, "log": lines,
                         "board": [guide.board["squares_x"], guide.board["squares_y"], guide.board["square_mm"]], "window": stage.window and stage.window.told()}
                    if e.n != n:
                        j.update(jpg=base64.b64encode(e.jpg).decode(), draw=base64.b64encode(e.draw).decode())
                    j.update(guide.second(asked))
                self.answer(json.dumps(j, default=float).encode())
            elif path == "/cloud":
                self.answer(e.dots, "application/octet-stream")
            elif path == "/solid":
                self.answer(e.solid, "application/octet-stream")
            elif (m := re.fullmatch(r"/font/([a-z_]+)\.ttf", path)) and (FONTS / f"{m[1]}.ttf").is_file():
                self.answer((FONTS / f"{m[1]}.ttf").read_bytes(), "font/ttf", keep=True)
            elif (m := re.fullmatch(r"/picture/([\w-]+)\.jpg", path)) and (b := guide.shelf.picture(m[1])):
                self.answer(b, "image/jpeg", keep=True)
            elif more := guide.answer(path, asked):
                self.answer(*more)
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.ours():
                return
            size = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(size, 4096)).decode("utf8", "replace")
            path, _, query = self.path.partition("?")
            asked = parse_qs(query)
            what, _, which = path.strip("/").partition("/")
            which, guide = unquote(which), stage.guide
            if what == "mode":
                guide.pick(which)
            elif what == "way":
                if guide.ui.get("screen") == "home":  # what comes after it is begun for the one or the other
                    guide.choose(which)
            elif what == "open":
                guide.open(which)
            elif what == "name" and guide.shelf.capture(which) and body.strip():
                guide.shelf.note(which, name=" ".join(body.split())[:60])
            elif what == "do" and which == "mute":
                guide.voice.muted = not guide.voice.muted
            elif what == "do" and which == "window":
                if stage.window:
                    stage.window.toggle()
            elif what == "do" and which in ("stay", "turn"):
                guide.reply = which
            elif what == "do" and which in ("folder", "blender", "report"):
                guide.act(which)
            elif what == "phones" or what == "do" and which in ("swap", "fine"):
                guide.hear(what if what == "phones" else which, which)
            elif what == "do" and (which in wishes or which in guide.WISHES or which in guide.FLOWS["calibrate"]) and ("k" not in asked or asked["k"][0] == str(guide.ui["k"])):
                guide.wish = which
            self.answer(b"{}")

        def log_message(self, *_):
            pass

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except ConnectionError:      # the page was closed or loaded anew
                self.close_connection = True

    class Server(ThreadingHTTPServer):
        daemon_threads, allow_reuse_address = True, False      # Windows would let two guides listen on one port

    try:
        s = Server(("127.0.0.1", port), Handler)
    except OSError as e:
        raise SystemExit(f"Port {port} is taken. Does another guide run already? ({e})") from e
    threading.Thread(target=s.serve_forever, daemon=True).start()
    note(f"http://127.0.0.1:{port}")
    return s


def parser(about):
    p = argparse.ArgumentParser(description=about, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phone", required=True, action="append", help="given twice: two phones on one mount, the left one first (docs/TWO_PHONES.md)")
    p.add_argument("--strobe", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--calibrations", help="where they are kept (default: calibrations beside --out)")
    p.add_argument("--host", default="$HOME/target/boardless/release/easyscanner-host", help="easyscanner-host in WSL")
    p.add_argument("--gpy", default="D:/tools/gpu-kit/gpy.cmd", help="Python with what ../postscan and the scan tool need")
    p.add_argument("--farm", help="the scan tool's cards, ../../scantool/README.md (default: farm.json beside --out)")
    p.add_argument("--steady", nargs="?", const="walk", choices=("walk", "end"), help="the scan tool: the room is put right a little all the time, or with `end` only when the walk is over, ../../scantool/README.md")
    p.add_argument("--firm", action="store_true", help="the scan tool: where nothing is known again the way keeps to the tracker's (part of --steady)")
    p.add_argument("--names", metavar="HOME", help="the scan tool: the models that name what stands in a room, ../../scantool/README.md")
    p.add_argument("--names-live", action="store_true", help="with --names: without the slowest of them")
    p.add_argument("--seen", action="store_true", help="the scan tool: keeps beside each room what a splat of it (../splat/on_cloud.py) and label.py need, some 0.3 GB; --names does so too")
    p.add_argument("--from", dest="start", help="a step to begin with")
    p.add_argument("--mode", choices=MODES, help="the one picked on the start screen (default: the last)")
    p.add_argument("--no-board", action="store_true", help="the scan tool: no board anywhere, the laser gives the size (default: the way picked last)")
    p.add_argument("--voice", action="store_true", help="it speaks from the start; else once it is switched on in the page")
    p.add_argument("--open", action="store_true", help="opens the page in the browser once it is there")
    p.add_argument("--window", nargs="?", const="stay", choices=("stay", "scan"), help="a walk or a scan is shown in a window beside the page too, ../../viewer/README.md, which stays with what was made; `scan`: it closes when that is over (default: by the button in the page)")
    p.add_argument("--viewer", help="the program that draws the window (default: where cargo left it in ../../viewer)")
    p.add_argument("--ffmpeg", help="the FFmpeg with NVIDIA's encoder (h264_nvenc) that sends the room's model to the phone's own screen (default: the one on the PATH)")
    p.add_argument("--iso", type=int, help="the first tried")
    p.add_argument("--show", help="a cloud to begin with, .ply")
    p.add_argument("--led-us", type=int, default=300, help="how long the LEDs light the table: with more the laser's line drowns on a white thing; a room has 2000")
    p.add_argument("--auto-flash", action="store_true", help="in a scan --led-us is only what it begins with: how long the LEDs flash is found from the pictures and the distance")
    p.add_argument("--two-flashes", type=float, metavar="N", help="a short and a long flash in turn, the long one N times as long (try 4): for a thing both white and black. It flickers 15 times a second, a danger for people with photosensitive epilepsy")
    p.add_argument("--laser-us", type=int, default=2500)
    p.add_argument("--readout-ns", type=int, default=29_650_000, help="a Galaxy A23's")
    p.add_argument("--readout-ns-b", type=int, help="the second phone's (default: as the first's)")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--long-side", type=int, default=1440, help="the picture's, px")
    p.add_argument("--bitrate", type=int, help="of the film, bit/s (default: the phone's for the size)")
    p.add_argument("--no-boardless", dest="boardless", action="store_false", help="the scan needs the board in sight all the time")
    p.add_argument("--board-s", type=float, help="to try it: the board gives poses for so many seconds of the scan and then no more, though it is seen")
    return p


def lead(kind, a):
    """A guide of `kind` and its page, until it is ended."""
    phones = [a.phone] if isinstance(a.phone, str) else a.phone
    if len(phones) > 2 or len({p.rstrip("/") for p in phones}) < len(phones):
        raise SystemExit("--phone: one phone, or two of them")
    a.phone, a.second = (*(p.rstrip("/") for p in phones), None)[:2]
    a.strobe = a.strobe.rstrip("/")
    sys.stdout.reconfigure(encoding="utf-8")          # into a file too
    a.calibrations = a.calibrations or str(Path(a.out).resolve().parent / "calibrations")
    a.farm = a.farm or str(Path(a.out).resolve().parent / "farm.json")
    for d in (a.out, a.calibrations):
        Path(d).mkdir(parents=True, exist_ok=True)
    stage = Stage(kind(a))
    stage.window = window.Window(a.window, window.built(a.viewer), a.port, VIEW, Path(a.out) / "window.log", note)
    serve(stage, a.port)
    stage.window.watch(stage)
    window.ForPhone(window.built(a.viewer), window.encoder(a.ffmpeg), a.port, VIEW, Path(a.out) / "phone.log", note).watch(stage)
    if a.open:
        webbrowser.open(f"http://127.0.0.1:{a.port}")
    try:
        stage.go()
    except KeyboardInterrupt:
        pass
    finally:
        stage.guide.close()


def main(kind=Guide, about=__doc__, more=lambda p: None):
    p = parser(about)
    more(p)
    lead(kind, p.parse_args())


if __name__ == "__main__":
    import strobed      # the scan tool imports it by this name, and there is to be one log and one of each class
    strobed.main()
