"""Two phones on one mount, led by the guide of strobed.py (docs/TWO_PHONES.md): of what there is two, and how one word is made of both.

  python strobed.py --phone http://LEFT:8080 --phone http://RIGHT:8080 --strobe http://BOARD --config engine.json --out DIR

The start screen then has "Two phones" to pick. Phone a is the left one, seen from behind the scanner; the start screen says which that is
and swaps them. The scan, the gaps and the model are the guide's own: what it is told of a frame, of the tracker and of the host is put
together here from what both say. The mount is steady as long as one phone holds it: the other is marked on its picture and that is all.
What only two have is the calibration: both cameras, the laser and how the phones sit in the mount, from two films made in one go and
worked out by ../pair/calibrate.py. It is kept in `two` beside one phone's calibrations, which are left alone.
"""

import base64
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import cover
import shelf
import strobed as st
from strobed import H, Pose, Trouble, note, number

EYES, SIDES = ("a", "b"), ("left", "right")
CALIBRATE = Path(__file__).resolve().parents[1] / "pair" / "calibrate.py"
FILES = "live_intrinsics.json", "laser_plane.json", "boardless.json"      # of each phone, beside pair.json
FRESH = 0.25          # s: what a phone's last frame said still counts, for its next is due after 0.07
MARKED = 0.8          # s without the board or the line before a picture is marked: single frames miss them
AT_ODDS_S = 4.0       # s the two may have contradicted each other before the host says so (45 flashes, host/src/joint.rs) and the status is asked for
UNTAKEN = 99          # a verdict on a frame that is none of the engine's: accepted there, and not part of the scan
HICCUP = 2.0          # s without a phone before it is said: the host connects again within one, mostly
GONE_S = 40           # s a calibration waits for a phone that dropped out
# what the films must hold for calibrate.py, with some to spare: frames that show a phone the board well (a minute at 15 a second), flashes that
# show it to both; then with less it can still be tried. And the frames with the line on the board
FILM, BOTH, FILM_LEAST, BOTH_LEAST, LINES = 900, 450, 650, 200, 400


def settings(a):
    """What the guide of one phone was started with, for two: calibrations of their own."""
    b = copy.copy(a)
    b.calibrations = str(Path(a.calibrations) / "two")
    Path(b.calibrations).mkdir(parents=True, exist_ok=True)
    return b


def lack(status, can):
    """What a phone lacks for a scan with another, by its /status and /capabilities; "" for nothing."""
    imu = ((can or {}).get("stream") or {}).get("imu") or {}
    if status.get("state") == "error":
        return f"Its camera does not work: {status.get('last_error')}"
    if not can:
        return ""
    if "stream" not in can or can["stream"] and not can["stream"].get("clock"):
        return "The EasyScanner on it is too old for the flash. Install the newest."
    if not can["stream"]:
        return f"It cannot stream: {can.get('stream_refusal') or 'it does not say why'}."
    return "" if {1, 2} <= set(imu.get("kinds") or ()) else "It has no gyroscope or no accelerometer, and without both its way cannot be followed."


class Bench(st.Bench):
    """Whether both phones answer, and what they can."""

    def __init__(self, a):
        self.saw = {}                    # by its address: its status ({}: no answer), and what it can
        super().__init__(a)

    def ask(self, name, url):
        if name != "phone":
            return super().ask(name, url)
        for at in (self.a.phone, self.a.second):
            s, can = super().ask(f"phone at {at}", at + "/status"), self.saw.get(at, ({}, {}))[1]
            self.saw[at] = s, (can or super().ask(f"phone at {at}", at + "/capabilities")) if s else {}
        s = self.saw[self.a.second][0]
        if s:
            note(f"phone 2 status {s['ms']} ms  {s.get('state')}  battery {(s.get('device') or {}).get('battery_pct', '-')} %", echo=False)
        return self.saw[self.a.phone][0]


def upright(v, quarters):
    """A direction in a picture as it is on the screen, where the picture is turned by so many quarters clockwise: x to the right, y down."""
    x, y = v[0], v[1]
    for _ in range(quarters % 4):
        x, y = -y, x
    return x, y


class Rig:
    """The mount: where the right camera is in the left one's frame (pair.json)."""

    def __init__(self, told=None):
        at = (told or {}).get("b_in_a") or {"r": np.eye(3), "t_mm": np.zeros(3)}
        self.R, self.t = np.array(at["r"], float), np.array(at["t_mm"], float)

    def axes(self, which, pose):
        """Both cameras' axes, their columns, by the pose of one of them."""
        A = pose.axes @ self.R.T if which else pose.axes
        return A, A @ self.R

    def places(self, which, pose):
        """Where both cameras are and where they look, by the pose of one of them: [(place, direction), ...]."""
        A, B = self.axes(which, pose)
        at = pose.at - A @ self.t if which else pose.at
        return [(at, A[:, 2]), (at + A @ self.t, B[:, 2])]


class Held:
    """What two trackers say as the word of one: what holds one phone holds the mount."""

    PART_S = 15.0         # s one waits for the other to have learnt the place too: it may never
    ONCE_S = 6.0          # s in which both notice that the board was moved

    def __init__(self):
        self.free, self.first, self.counted, self.moves, self.moved = False, None, {}, 0, -1e9

    def __call__(self, says, now):
        """`says`: the trackers' status by phone, of those that are there."""
        well = {e: b for e, b in says.items() if b and not b.get("why")}
        for e, b in well.items():
            if b.get("moved", 0) > self.counted.setdefault(e, b.get("moved", 0)):
                self.counted[e] = b["moved"]
                if now - self.moved > self.ONCE_S:
                    self.moves, self.free, self.first = self.moves + 1, False, None
                self.moved = now
        if not well:
            return next((dict(b, moved=self.moves) for b in says.values() if b), {})
        free = [b for b in well.values() if not b.get("needs_board", True)]
        self.first = (self.first or now) if free else None
        self.free = bool(free) and (self.free or len(free) == len(well) or now - self.first > self.PART_S)
        best = min(well.values(), key=lambda b: ({"lost": 3, "apart": 2, None: 1}.get(b.get("pose"), 0), b.get("needs_board", True)))
        part = [b for b in well.values() if b.get("needs_board", True)] or [best]          # who has to learn yet
        limits = [b["limits"] for b in well.values() if b.get("limits")]
        most = lambda k: max((b.get(k) or 0 for b in well.values()), default=0)  # noqa: E731
        return dict(best, why=None, needs_board=not self.free, moved=self.moves, left_out_s=most("left_out_s"), turning=any(b.get("turning") for b in well.values()),
                    points=sum(b.get("points") or 0 for b in well.values()), looked=sum(b.get("looked") or 0 for b in well.values()), ms=most("ms"),
                    limits=[max(x) for x in zip(*limits)] or None, views=min(b.get("views", 0) for b in part), learnt_s=min(b.get("learnt_s") or 0 for b in part))


class Both(st.Live):
    """easyscanner-host pair: one program for both streams."""

    WELL = {"PHOTOS_START": "photos on", "SCAN_START": "scanning"}

    def __init__(self, guide, name, calibrations, *options):
        a = self.a = guide.a
        self.guide, self.eyes, self.log, self.second, self.hold = guide, guide.eyes, Path(a.out) / f"{name}.log", {}, Held()
        late = {a.phone: a.readout_ns, a.second: a.readout_ns_b or a.readout_ns}
        self.begin(["pair", *guide.urls, "--out", st.wsl(a.out), "--config", st.wsl(a.config), "--control", str(st.CONTROL), "--view", str(st.VIEW), "--no-stdin", "--script", "none", "--calibrations", st.wsl(calibrations), "--quiet",
                    "--max-long-side", str(a.long_side), *(["--bitrate", str(a.bitrate)] if a.bitrate else []), "--strobe", a.strobe,
                    "--readout-ns", str(late[guide.urls[0]]), "--readout-ns-b", str(late[guide.urls[1]]), *options])
        guide.two[1].live = True

    def ask(self, line, limit=90):
        r = super().ask(line, limit)
        if line in ("status", "end"):
            return r
        well = self.WELL.get(line.split()[0], "")
        said = sorted((r[e] for e in EYES if e in r), key=lambda x: x.startswith(well))        # one that did not do it comes first
        return " | ".join([*dict.fromkeys(said), *([r["joint"]] if r.get("joint") else [])])

    def status(self):
        """Of both as the guide takes it of one, and `eyes`, `joint`, `strobe` as they are; `gone`: why, by phone."""
        s = super().status()
        if not s:
            return s
        eyes, joint = s.get("eyes") or {}, s.get("joint") or {}
        gone = {g["eye"]: g.get("why") or "" for g in s.get("gone") or []}
        for e, x in ((e, (eyes.get(e) or {}).get("last_second") or {}) for e in EYES):
            if x and x != self.second.get(e):
                self.second[e] = x
                mid = lambda k: number((x.get(k) or {}).get("median"))  # noqa: E731, B023
                note(f"stream {e}  {x.get('frames', 0)} frames/s  {x.get('bytes', 0) * 8e-6:.1f} Mbit/s  ms: arrival {mid('latency_ms')}  decode {mid('decode_ms')}  engine {mid('engine_ms')}  result {mid('result_ms')}", echo=False)
        there = {e: x for e, x in eyes.items() if e not in gone}
        last = [x.get("last_second") or {} for x in there.values()]
        of = lambda k: [v for v in ((x.get(k) or {}).get("median") for x in last) if v is not None]  # noqa: E731
        s = s | {"gone": gone, "engine_dir": f"{s.get('capture_dir')}/joint", "adjust": joint.get("adjust"), "boardless": self.hold({e: x.get("boardless") for e, x in there.items()}, time.monotonic()),
                 "numbers": {k: sum((x.get("numbers") or {}).get(k) or 0 for x in eyes.values()) for k in ("cloud_raw", "cloud_points")},
                 "last_second": {"frames": sum(x.get("frames", 0) for x in last), "bytes": sum(x.get("bytes", 0) for x in last)} | {k: {"median": max(of(k), default=None)} for k in ("engine_ms", "result_ms")}}
        self.guide.heed(s)
        return s

    def end(self, wait=20):
        super().end(wait)
        self.guide.two[1].live = False

    def kill(self):
        super().kill()
        try:
            st.http("POST", self.a.second + "/stream/close", {}, limit=5)
        except OSError as e:
            note(f"! {self.a.second}: {e}")


class Map:
    """From where one phone has seen the board, as the guide of one keeps it in its step `camera`."""

    WHERE = [(0.0, 0.0), *((r * np.cos(np.radians(45 * s)), r * np.sin(np.radians(45 * s))) for r in (18.5 / 52, 39 / 52) for s in range(8))]

    def __init__(self):
        self.cells, self.last, self.views, self.area = [0] * 17, [0.0] * 17, [], np.zeros((4, 6), int)
        self.dot, self.good, self.size, self.corners = None, 0, (1440, 1080), 0

    def look(self, h, corners, numbered, now):
        """A frame's result and the board's corners in it. -> whether the board is seen well"""
        self.size, self.corners, self.dot = (int(h[0]), int(h[1])), len(corners), None
        if len(corners) < 15 or not np.isfinite(h[H["euler"]]):
            return False
        p = Pose(h)
        self.good += 1
        self.dot = [float(v) for v in p.side / max(np.linalg.norm(p.side), 1e-6) * p.tilt / st.RINGS[-1][1]]
        c = p.cell()
        if h[H["speed"]] > 250:
            return True
        new = c is not None and self.cells[c] < st.NEED and now - self.last[c] > 0.3
        if new or self.round and not self.whole and now - max(self.last) > 0.3:
            got = numbered(h, corners)
            if got:
                at = (got[1][:, 1] * 4 / self.size[1]).astype(int).clip(0, 3), (got[1][:, 0] * 6 / self.size[0]).astype(int).clip(0, 5)
                if new or (self.area[at] == 0).any():       # any view that fills an empty part of the picture
                    self.views.append(got)
                    self.area[at] += 1
                    self.last[0 if c is None else c] = now
                    if new:
                        self.cells[c] += 1
        return True

    @property
    def done(self):
        """The slices seen, of the nine in the middle and of the eight outside."""
        return sum(c >= st.NEED for c in self.cells[:9]), sum(c >= st.NEED for c in self.cells[9:])

    @property
    def round(self):
        return self.done[0] == 9 and self.done[1] >= 6

    @property
    def covered(self):
        return int((self.area > 0).sum())

    @property
    def whole(self):
        return self.covered >= 21

    def share(self):
        return (self.done[0] + min(self.done[1], 6)) / 15 * 0.65 + min(self.covered, 21) / 21 * 0.1 + min(self.good, FILM) / FILM * 0.25

    def next(self):
        """The slice to go to."""
        left = [i for i in range(17) if self.cells[i] < st.NEED and (i < 9 or min(self.cells[:9]) >= st.NEED)]
        at = self.dot or (0.0, 0.0)
        return min(left, key=lambda i: np.hypot(self.WHERE[i][0] - at[0], self.WHERE[i][1] - at[1]), default=None)

    def shown(self, name, to):
        return {"cells": self.cells, "need": st.NEED, "dot": self.dot, "to": to, "area": (self.area > 0).astype(int).tolist(), "name": name}


def lens(views, size):
    """A camera from its views of the board, good enough for the engine to find the laser's plane by: calibrate.py has it from the whole film."""
    guess = np.array([[size[0] * 0.76, 0, size[0] / 2], [0, size[0] * 0.76, size[1] / 2], [0, 0, 1]], float)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    for _ in range(3):                       # views that do not fit the rest are left out
        rms, k, d, *_, each = cv2.calibrateCameraExtended([o for o, _ in views], [c for _, c in views], size, guess.copy(), np.zeros(5), flags=flags, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 60, 1e-7))
        keep = each.ravel() < max(2.5 * np.median(each), 0.5)
        if keep.all() or keep.sum() < 20:
            break
        views = [v for v, y in zip(views, keep) if y]
    return {"fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2], "dist": [float(x) for x in d.ravel()[:5]], "calibrated": True, "width": size[0], "height": size[1], "camera_id": "0", "rms_px": float(rms)}


class Missing(Trouble):
    """Something of an earlier step is not there: trying the step again is of no use, only the start is."""


class Pair(st.Guide):
    """The guide with two phones. `at`: which of them the frame, the request or the word at hand is of."""

    HEADS = {2}
    RATE = 15
    FLOWS = {"scan": ("dark", "scan", "result"), "calibrate": ("sharp", "light", "camera", "laser", "mount", "scan", "result")}
    CALIBRATED = "mount"
    TITLES = st.Guide.TITLES | {"camera": "Cameras", "mount": "Mount"}

    def __init__(self, a, of):
        super().__init__(a, of)
        self.first, self.bench, self.at = of, Bench(a), 0
        self.urls, self.two = [a.phone, a.second], [of.eyes, st.Eyes(a.second, beside=of.eyes)]
        self.two[1].tall = self.eyes.tall
        k = self.kept()
        if k.get("left") == a.second:
            self.urls.reverse()
            self.two.reverse()
        self.isos, self.focuses = [a.iso or None] * 2, [None, None]
        self.good, self.looked = [{"board": 0.0, "line": 0.0} for _ in EYES], 0.0      # when each phone last had what, and when that was looked for
        self.saw, self.traces, self.needs = [None, None], [0.0, 0.0], ()
        self.away, self.lost, self.watch, self.waved, self.news = {}, set(), k.get("watch"), False, ("", 0.0)      # `away`: since when, and whether it was said
        self.begun, self.gone_at, self.known, self.rig, self.problem = 0.0, None, (None, None), Rig(), None
        self.voided = None
        self.split, self.unjoined = None, None      # why the two give no points now, by the host; since when nothing joins them, and whether that was said
        self.arrange()

    # ── which phone is which ──

    def arrange(self):
        """The left phone's picture is the page's first, and the cloud is beside it."""
        self.eyes = self.two[0]
        for e, eye in zip(self.two, EYES):
            e.of, e.scene = f"eye={eye}&", self.eyes

    def enter(self):
        self.arrange()
        for e in self.two:
            e.on = True

    def leave(self):
        """The first phone's picture is the other guide's again; the second's is not wanted."""
        for e in self.two:
            e.on, e.of, e.scene = e is self.first.eyes, "", e

    def swap(self):
        if self.run or self.now != "home":
            return
        self.urls.reverse()
        self.two.reverse()
        self.isos.reverse()
        k = self.kept()
        self.kept(left=self.urls[0], iso=k.get("iso_b"), iso_b=k.get("iso"))
        self.arrange()
        note(f"phones  swapped, the left one is {self.urls[0]}")

    def hear(self, what, which):
        if what == "swap":
            self.swap()
        elif what == "fine":
            if self.watch:
                note("** the mount is said to be all right")
            self.watch, self.waved = None, True
            self.kept(watch=None)
        else:
            super().hear(what, which)

    def seen(self, i):
        """(its status, what it can) as it answered last."""
        return self.bench.saw.get(self.urls[i], (None, None))

    def shows(self, i):
        """The number on its screen, or None."""
        return ((self.seen(i)[0] or {}).get("device") or {}).get("phone_number")

    def stands(self, i):
        """By how many quarters clockwise a phone's picture is upright when the phone is: it comes as the sensor has it."""
        q = (self.seen(i)[1] or {}).get("sensor_orientation")
        return 1 if q is None else round(q / 90) % 4

    def turns(self):
        """The same as they are on the mount, for the screen alone: what a hand does to the left is to be to the left there. They stand; where the calibration
        has them above one another then, they lie on their sides, and the right one is brought to the right."""
        q, made = [self.stands(0), self.stands(1)], self.made()
        if made:
            rig = Rig(made[0])
            x, y = upright(rig.t, q[0])
            if abs(y) > abs(x):
                q[0] = max(range(4), key=lambda k: upright(rig.t, k)[0])
                q[1] = max(range(4), key=lambda k: sum(np.dot(upright(rig.R @ v, q[0]), upright(v, k)) for v in np.eye(3)[:2]))
        return q

    def called(self, i):
        n = self.shows(i)
        return f"{SIDES[i]} phone" + (f" ({n})" if n else "")

    def named(self, text):
        """What a program says of phone a and b, in the words of the screen."""
        return re.sub(r"\b([Pp])hone ([ab])\b", lambda m: ("The " if m[1] == "P" else "the ") + self.called(EYES.index(m[2])), text)

    def whom(self):
        return self.urls[self.at], self.called(self.at)

    # ── what the page gets ──

    def show(self, step=None, title=None, text=None, say=None, **more):
        if step is not None:
            self.needs, self.begun = (), time.monotonic()
        if title == "Still too bright":
            text = f"{text} With two phones the shutters stay open twice as long as with one, so the room has to be twice as dark."
        # the guide's own words are of one phone
        title, text = (re.sub(r"\b([Tt]he) phone\b(?!s| \()", r"\1 phones", x) if x else x for x in (title, text))
        super().show(step, title, text, say, **more)

    def marks(self):
        """For each picture: the phone's number, its side, and what it lacks just now."""
        now, out, turns = time.monotonic(), [], self.turns()
        for i in range(2):
            good, word = self.good[i], ""
            if self.ui.get("screen") == "home":
                s = self.seen(i)[0]
                word = "Asking" if s is None else "" if s else "Not answering"
            elif i in self.away:
                word = "Gone"
            elif (self.run or self.needs) and now - max(self.two[i].came, self.begun) > 2.5:
                word = "No picture"
            elif i in self.lost:
                word = "Lost its way"
            elif now - self.looked < MARKED:
                word = next((f"No {x}" for x in self.needs if now - max(good[x], self.begun) > MARKED), "")
            out.append({"turn": turns[i], "side": SIDES[i], "number": self.shows(i), "mark": word, "gone": word in ("Gone", "Not answering", "No picture")})
        return out

    def second(self, asked):
        e = self.two[1]
        b = {"n": e.n, "size": e.size}
        if e.n != asked.get("m", 0):
            b |= {"jpg": base64.b64encode(e.jpg).decode(), "draw": base64.b64encode(e.draw).decode()}
        return {"b": b, "two": self.marks(), "watch": self.watch and {"text": self.watch, "scans": self.now == "scan"}, "news": self.news[0] if time.monotonic() < self.news[1] else ""}

    def await_picture(self, asked):
        a, b = self.two
        with a.lock:
            a.lock.wait_for(lambda: a.n != asked.get("n", 0) or b.n != asked.get("m", 0), 0.6)

    def tell(self, text, more=""):
        """Said once: on the screen for a while, in the log, aloud."""
        note(f"! {text} {more}".rstrip())
        self.news = text, time.monotonic() + 10
        self.voice.say(text, once=True)

    def heed(self, s):
        """What the host says of the phones and of the mount."""
        now = time.monotonic()
        for i, e in enumerate(EYES):
            if e in s["gone"]:
                since, said = self.away.setdefault(i, (now, False))
                if not said and now - since >= HICCUP:
                    self.away[i] = since, True
                    self.tell(f"The {self.called(i)} dropped out. " + ("Both are gone now." if len(self.away) == 2 else "The scan goes on with the other." if self.now == "scan" else "Waiting for it."), s["gone"][e])
            elif i in self.away and self.away.pop(i)[1]:
                self.tell(f"The {self.called(i)} is back.")
        text = (s.get("strobe") or {}).get("problem")          # the lights are off then: nothing is seen, and this is why
        if not text or not self.problem or self.problem[0] != text:
            self.problem = text and (text, now, False)
        elif not self.problem[2] and now - self.problem[1] >= HICCUP:
            self.problem = text, self.problem[1], True
            self.tell(("" if self.outshone(s) else "The flash waits. ") + self.named(text[0].upper() + text[1:]) + ".")
        says = [((s.get("eyes") or {}).get(e) or {}).get("boardless") or {} for e in EYES]
        self.lost = {i for i, b in enumerate(says) if b.get("pose") == "lost" and not b.get("why")}
        joint = s.get("joint") or {}
        text = joint.get("problem") and self.named(joint["problem"])
        if text and not self.split:           # the voice has the title of the screen, which stays as long as this does (verdict)
            note(f"! {text}")
            self.news, self.voided = (text, now + 10), now - AT_ODDS_S
        self.split = text or None
        if self.now == "scan" and (not joint or joint.get("failed") is not None):
            since, said = self.unjoined or (now, False)
            if not said and now - since >= HICCUP:
                said = True
                self.tell("What the two phones see is not joined, each goes by itself. Go on: both films are whole, and the model is built from them after the scan.", str(joint.get("failed") or ""))
            self.unjoined = since, said
        else:
            self.unjoined = None
        text = joint.get("watch")
        if text and not self.waved:
            text = self.named(text)
            if not self.watch:           # from now on it stands on every screen, till it is calibrated again or said to be all right
                self.kept(watch=text)
                note(f"! the phones moved on the mount: {text}")
                self.voice.say("The phones moved on the mount.", once=True)
            self.watch = text

    # ── the frames of both ──

    def frames(self, limit=None):
        """The results of both as they come, `at` says whose; gives way to the person's wishes."""
        start = time.monotonic()
        n, end, last = [e.n for e in self.two], None if limit is None else start + limit, start
        while end is None or time.monotonic() < end:
            self.check()
            with self.eyes.lock:
                self.eyes.lock.wait_for(lambda: any(e.n != k for e, k in zip(self.two, n)), 1.0)
                came = [(i, e.n, e.h) for i, (e, k) in enumerate(zip(self.two, n)) if e.n != k]
            now = self.looked = time.monotonic()
            last = now if came else last
            silent = now - last > 2.5
            if self.run and silent != bool(self.ui.get("silent")) and self.ui["view"] in ("scan", "map", "laser"):
                self.show(silent=silent)
            for i, k, h in came:
                self.at, n[i] = i, k
                if h is not None:
                    for what, enough in (("board", h[H["corners"]] >= 4), ("line", h[H["laser"]] >= 20)):
                        if enough:
                            self.good[i][what] = now
                    self.traced = self.traces[i]
                    self.trace(h, 0.4, EYES[i])
                    self.traces[i] = self.traced
                yield h
            if not came and self.run and self.run.p.poll() is not None:
                self.run.status()

    def drawn(self, h, kind):
        """The points of a kind the engine drew over the picture of the frame at hand; None where a newer one is there already."""
        e = self.two[self.at]
        with e.lock:
            return st.layer(e.draw, kind) if e.h is h else None

    def tend(self, now):
        """The host's status in a calibration; a phone that is gone is waited for, not for ever."""
        s = self.run.status()
        self.gone_at = (self.gone_at or now) if self.away else None
        if self.gone_at and now - self.gone_at > GONE_S:
            i = min(self.away)
            raise Trouble(f"The {self.called(i)} dropped out", "It did not come back, and a calibration needs both.", ["Is EasyScanner still open on it, in Hosted mode?", "Is it charged, and not too hot?", "Is it on the same Wi-Fi as this PC?"], self.run.text()[-500:])
        return s

    # ── the start screen ──

    def made(self):
        """The calibration of the pair, what is in it; None where a file of it is missing."""
        at = Path(self.a.calibrations)
        try:
            t = (at / "pair.json").stat().st_mtime
            if self.known[0] != t:           # the start screen asks some times a second
                p = json.loads((at / "pair.json").read_text(encoding="utf8"))
                each = [[json.loads((at / e / f).read_text(encoding="utf8")) for f in FILES] for e in EYES]
                self.known = t, (p, [x[0] for x in each], datetime.fromtimestamp(t))
            return self.known[1]
        except (OSError, ValueError):
            return None

    def calibrated(self):
        made, k = self.made(), self.kept()
        if not made:
            return False, "Not done yet for two phones. Both cameras, the laser and how the phones sit in the mount are found on the board first, in one go."
        p, lenses, t = made
        if other := self.of_another_board():
            return False, other
        try:
            days, whose = (datetime.now().date() - t.date()).days, [p[e].get("phone_number") for e in EYES]
            said = f"{t.day} {t:%B}, {'today' if days < 1 else 'yesterday' if days == 1 else f'{days} days ago'}. Camera errors {lenses[0]['rms_px']:.2f} and {lenses[1]['rms_px']:.2f} px, the cameras {p['baseline_mm']:.1f} mm apart, known to {p['sure']['shift_mm']:.2f} mm."
            # as near as the host asks (host/src/pair.rs): what it does not use is no calibration
            if any(abs(p[e]["fx"] / x["fx"] - 1) > 1e-3 or (p[e]["width"], p[e]["height"]) != (x["width"], x["height"]) for e, x in zip(EYES, lenses)):
                return False, "The files of the two phones’ calibration do not belong together. Calibrate again."
        except (KeyError, TypeError):
            return False, "The two phones’ calibration cannot be read. Calibrate again."
        if self.watch:
            return False, f"The phones moved on the mount since it was made: {self.watch}"
        now = [self.shows(i) for i in range(2)]
        if all(now) and all(whose) and now[0] != now[1] and now != whose or k.get("made") == self.urls[::-1]:
            return False, ("It was made with the phones the other way round. Swap left and right, or calibrate again." if now == whose[::-1] or k.get("made") == self.urls[::-1] else f"It is of the phones {whose[0]} and {whose[1]}, not of these. Calibrate again.")
        return True, said + " Calibrate again if a phone was taken out of the mount."

    def kit(self):
        rows, same = [], self.shows(0) and self.shows(0) == self.shows(1)
        for i in range(2):
            s, can = self.seen(i)
            d, wrong = (s or {}).get("device") or {}, lack(s, can) if s else ""
            words = [f"Number {d['phone_number']}" if d.get("phone_number") else "No number on its screen", d.get("model"), f"battery {d['battery_pct']}%" if "battery_pct" in d else "", f"{d['battery_temp_c']} °C" if "battery_temp_c" in d else ""]
            text = "Asking" if s is None else f"Not answering at {self.urls[i]}. Open EasyScanner on it and turn on Hosted mode. The phone and this PC must be on the same Wi-Fi." if not s else ", ".join(filter(None, words)) + "." + (f" {wrong}" if wrong else "")
            if i and same and not wrong:
                text += " The other shows the same number: give one of them another, to tell them apart."
            rows.append([None if s is None or s and not can and not wrong else bool(s) and not wrong, f"{SIDES[i].capitalize()} phone, {EYES[i]}", text, *([["swap", "Swap left and right"]] if i else [])])
        ok, said = self.calibrated()
        return [*rows, super().kit()[1], [ok, "Calibration", said, *([["calibrate", "Calibrate again"]] if self.made() else [])]]

    def start_screen(self):
        u = super().start_screen()
        ok = [bool(k[0]) for k in u["kit"]]
        return u | {"begin": ["scan", "Scan"] if ok[3] else ["calibrate", "Calibrate and scan"], "ready": all(ok[:3]), "text": "" if all(ok[:3]) else "You can scan once both phones and the controller are there and lack nothing."}

    def home(self):
        self.focuses = [None, None]
        super().home()

    # ── the streams ──

    @property
    def new(self):
        """Where a calibration is gathered: the one before it stays till this one is good."""
        return Path(self.a.calibrations).with_name("two-new")

    def close(self):
        super().close()
        self.away, self.lost, self.gone_at, self.split, self.unjoined = {}, set(), None, None, None

    def aim(self):
        for self.at in range(2):
            self.focus = self.focuses[self.at]
            if self.focus is None:
                try:
                    self.focus = json.loads(Path(self.a.calibrations, EYES[self.at], "live_intrinsics.json").read_text(encoding="utf8")).get("focus_diopters")
                except (OSError, ValueError):
                    pass
            super().aim()
            self.focuses[self.at] = self.focus

    def beside(self, name):
        told = [self.told(Path(self.a.calibrations, e, "boardless.json")) for e in EYES] if self.a.boardless and name.startswith("scan") else [False]
        self.without = all(told)
        return ["--boardless", *(["--board-s", str(self.a.board_s)] if self.a.board_s else [])] if self.without else []

    def start(self, name, *flashes, more=()):
        """As with one phone. A flash is measured for the one and then for the other: it takes twice as long."""
        self.close()
        self.aim()
        k = self.kept() if self.kept().get("led_us") == self.a.led_us else {}
        self.isos = [iso or k.get(x) or self.ISO for iso, x in zip(self.isos, ("iso", "iso_b"))]
        self.begun, self.waved = time.monotonic(), False
        self.run = Both(self, name, Path(self.a.calibrations).parent if name.startswith("scan") else self.new, "--iso", str(self.isos[0]), "--iso-b", str(self.isos[1]), "--adjust", "live", *self.beside(name), *(x for f in flashes for x in ("--flash", f)), *more)
        self.show(text="Catching the flash for the one phone, then for the other. Hold them over the board and keep still for half a minute.", alert="", progress=0.02)
        ratio, lin = [None, None], lambda x: (x / 255) ** 2.2
        for h in self.frames(120):
            log, i = self.run.text(), self.at
            self.show(progress=min(0.97, (time.monotonic() - self.begun) / 32))
            if self.another_board(self.two[i].picture):
                self.changed_board()
                return self.start(name, *flashes)
            v = self.two[i].levels[-12:]
            if h is not None and len(v) == 12 and max(v) - min(v) > 4 and "in step" not in log:
                ratio[i] = (lin(max(v)) - lin(min(v))) / max(lin(min(v)), 1e-5)
            least = min((r for r in ratio if r is not None), default=None)
            if m := re.search(r"strobe: (every row of both phones is open together .*)", log):
                raise Trouble("One flash cannot reach both phones", "Their shutters are not open together for long enough at the frame rate that follows from their readouts.", ["Are --readout-ns and --readout-ns-b those of these two phones?"], m[1])
            if m := re.search(r"phone ([ab]): .*cannot be measured", log):
                adds, at = re.search(rf"phone {m[1]}: .*it adds (-?[\d.]+) of 255", log), EYES.index(m[1])
                v = self.two[at].levels[-12:]
                if adds and float(adds[1]) < 3 and v and max(v) < 60:
                    e = self.unlit()
                    e.title = f"The {self.called(at)} can’t see the flash"
                    raise e
                return least, False
            if "flashing in step" in log:
                note("\n".join(x for x in log.splitlines() if x.startswith("strobe:")))
                self.show(progress=None)
                return least, "outshines" not in log
        raise self.unlit()

    # ── the calibration of both, in one go ──

    def sharp(self):
        self.close()
        self.dim = False
        shutil.rmtree(self.new, ignore_errors=True)
        for e in EYES:
            (self.new / "two" / e).mkdir(parents=True, exist_ok=True)
        for self.at in range(2):
            self.phone("POST", "/unlock", {})
        self.show("sharp", "Hold the phones over the board", "The board flat on the table, the phones 35 cm above it, the whole board in both pictures. Leave the lights on for now.", say="Put the board down flat and hold the phones over it, about thirty five centimetres, so that both see all of it. Leave the lights on for now.")
        self.needs = ("board",)
        n, row = [0, 0], [0, 0]
        for _ in self.frames():
            i, x = self.at, self.two[self.at].picture
            if x is None:
                continue
            if self.another_board(x):
                row = [0, 0]
                self.show(small=f"By its code: {self.board_name()}.", say="I read the code of the board.")
            c = self.detector.detectBoard(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))[0]
            n[i] = 0 if c is None else len(c)
            row[i] = row[i] + 1 if n[i] >= 20 else 0
            if n[i] >= 20:
                self.good[i]["board"] = time.monotonic()
            self.show(nums=[["corners in view", f"{n[0]} / {n[1]}"], ["needed", "20"], ["pictures in a row", f"{min(row[0], 10)} / {min(row[1], 10)} of 10"]], progress=min(1, min(row) / 10))
            if min(row) >= 10:
                break
        self.show(title="Hold still for two seconds", text="", say="Hold still.")
        self.pause(2.5)
        for self.at in range(2):
            self.focuses[self.at] = self.phone("POST", "/lock", {"iso": 200})["profile"]["focus_diopters"]
            note(f"focus of the {self.called(self.at)}: {100 / max(self.focuses[self.at], 0.01):.0f} cm")

    def light(self):
        """Each camera's brightness found, by the flash of the LEDs alone."""
        self.warn("light")
        self.lights_out("light", "Now turn off the lights. The flashes will do.")
        self.pause(3)
        for i in range(12):
            ratio, lit = self.start(f"light{i}", f"a={self.a.led_us}")
            self.pause(1)
            white = [float(np.quantile(cv2.cvtColor(e.picture, cv2.COLOR_BGR2GRAY), 0.9)) for e in self.two]
            note(f"ISO {self.isos}: white {white[0]:.0f} and {white[1]:.0f}, the flash {'?' if ratio is None else f'{ratio:.1f}'} times the room, lit {lit}")
            self.show(ratio=ratio, nums=[["white, of 255", f"{white[0]:.0f} / {white[1]:.0f}"], ["ISO", f"{self.isos[0]} / {self.isos[1]}"], ["LEDs, µs", str(self.a.led_us)]])
            self.dim = lit
            if not lit:
                self.still_bright(ratio)
                continue
            if all(0.76 * self.WHITE <= w <= 1.22 * self.WHITE for w in white):
                self.kept(iso=self.isos[0], iso_b=self.isos[1], led_us=self.a.led_us)
                return
            self.isos = [iso if 0.76 * self.WHITE <= w <= 1.22 * self.WHITE else int(np.clip(iso * (self.WHITE / max(w, 20)) ** 2.2 if w < 246 else iso / 3, 100, 3200)) for iso, w in zip(self.isos, white)]
        raise Trouble("The brightness could not be found", "After twelve tries the board is still too dark or too bright for one of the phones.", ["Do the LEDs light the board evenly, seen from both phones?", "Are the phones about 35 cm above the board?"])

    def camera(self):
        self.show("camera", "Move the dot to the blinking slice", "Keep both phones pointed at the middle of the board, and the board lying where it is.", view="map",
                  say="Now the cameras. There are two maps on the screen, one for each phone. Move the phones round the board, always pointed at its middle, until every slice of both is filled.")
        self.needs = ("board",)
        maps, both, saw, target, t = [Map(), Map()], 0, [-1e9, -1e9], None, 0.0
        try:
            for h in self.frames():
                now = time.monotonic()
                if now - t > 1:
                    t, _ = now, self.tend(now)
                corners = None if h is None else self.drawn(h, 1)
                if corners is None:
                    continue
                i = self.at
                if maps[i].look(h, corners, self.numbered, now):
                    saw[i] = now
                    both += i == 1 and now - saw[0] < 0.1
                # one prompt at a time: to what the phone lacks that is further behind, until that is filled
                part = [m for m in range(2) if not maps[m].round]
                if target is None or target[0] not in part or maps[target[0]].cells[target[1]] >= st.NEED:
                    m = min(part, key=lambda m: maps[m].share(), default=None)
                    target = None if m is None else (m, maps[m].next())
                short = max(0, FILM - min(m.good for m in maps), BOTH - both) / 15
                dim = [m for m in range(2) if not maps[m].whole]
                if self.away:
                    title, small = f"Waiting for the {self.called(min(self.away))}", "it dropped out"
                elif target:
                    title, small = "Move the dot to the blinking slice", f"on the map of the {self.called(target[0])}"
                elif dim:
                    title, small = f"Bring the board into the corners of the {SIDES[dim[0]]} picture", "where it was not seen yet"
                elif short:
                    title, small = "Go on round the board", f"{short:.0f} s more of film"
                else:
                    break
                alert = "No board in view" if now - max(saw) > MARKED else "A little slower" if h[H["speed"]] > 250 else ""
                enough = min(len(m.views) for m in maps) >= 25 and min(m.good for m in maps) >= FILM_LEAST and both >= BOTH_LEAST
                pair = lambda f: " / ".join(str(f(m)) for m in maps)  # noqa: E731
                self.show(title=title, small=small, alert=alert, maps=[m.shown(self.called(j).capitalize(), target[1] if target and target[0] == j and not self.away else None) for j, m in enumerate(maps)], progress=min(m.share() for m in maps),
                          nums=[["slices, of 17", pair(lambda m: sum(m.done))], ["picture covered, of 24", pair(lambda m: m.covered)], ["board seen well, s", pair(lambda m: m.good // 15)], ["corners", pair(lambda m: m.corners)], ["seen by both, pictures", str(both)], ["speed, mm/s", number(h[H["speed"]])]],
                          buttons=[["next", "Enough, calculate from these"]] if enough else [])
                if not target:
                    self.voice.say(title, every=15)
        except st.Stop as stop:
            if str(stop) != "next" or min(len(m.views) for m in maps) < 25:
                raise
        film = self.run.status().get("capture_dir")
        self.show(title="Working out the lenses", small="", text="", progress=0.95, alert="", buttons=[], say="Good. Working out the lenses.")
        if not film:
            raise RuntimeError("the host did not say where the film is")
        self.kept(films=[str(st.windows(film))])
        errors = []
        for i, m in enumerate(maps):
            o = lens(m.views, m.size) | {"focus_diopters": self.focuses[i]}
            errors.append(o["rms_px"])
            note(f"camera of the {self.called(i)}: {len(m.views)} views, {o['rms_px']:.3f} px; fx {o['fx']:.1f}")
            if o["rms_px"] > 1.2:
                raise Trouble(f"The {self.called(i)}’s lens did not come out", f"It is {o['rms_px']:.1f} px off on its own views.", ["Is its picture sharp?", "Did the board lie flat and still?"])
            (self.new / "two" / EYES[i] / "live_intrinsics.json").write_text(json.dumps(o, indent=2, default=float))
        self.show(title="The cameras will do for the laser", text="How they see exactly is worked out after it, from the whole film.", nums=[["first error, px", " / ".join(f"{e:.2f}" for e in errors)], ["views", " / ".join(str(len(m.views)) for m in maps)]], progress=1)
        self.pause(2)

    def laser(self):
        films = [f for f in (self.kept().get("films") or [])[:1] if Path(f).is_dir()]
        if not films or not all((self.new / "two" / e / "live_intrinsics.json").is_file() for e in EYES):
            raise Missing("The cameras come before the laser", "The film of the board for the two cameras is not there.", ["Calibrate from the start: it is one go."])
        self.warn("laser")
        self.show("laser", "Clear the board", "Nothing on it: the laser’s line is to lie on the board itself. Do not look into the beam.", say="Now the laser. Take everything off the board and point the line at it. The laser is about to come on.")
        self.pause(2)
        _, lit = self.start("plane", f"a={self.a.led_us}", f"d={self.a.laser_us}")
        self.dim = lit
        self.run.ask("PLANE_START")
        self.show(title="Draw the line over the board", text="Nearer, further, tilted, turned. Both phones are to see it.", view="laser", alert="" if lit else "It is bright in the room again", say="Draw the line slowly over the whole board, so that both phones see it. Nearer, further, tilted and turned.")
        self.needs = ("board", "line")
        t, line, last, lines = 0.0, ["", ""], [None, None], [0, 0]
        for h in self.frames(400):
            if h is None:
                continue
            i, now = self.at, time.monotonic()
            last[i] = h
            lines[i] += h[H["laser"]] >= 20 and h[H["corners"]] >= 12
            if now - t > 0.5:
                t, s = now, self.tend(now)
                for j, e in enumerate(EYES):
                    new = (((s.get("eyes") or {}).get(e) or {}).get("messages") or {}).get("plane") or ""
                    if new != line[j]:
                        note(f"plane {e} {new}")
                    line[j] = new
                    if "NOT saved" in new:
                        raise Trouble("The laser’s plane was not kept", f"Its lines, as the {self.called(j)} sees them, do not lie in one plane well enough.", ["Does the laser sit firmly on the mount?", "Was the board bare?"], new)
            saved = [x.startswith("SAVED") for x in line]
            if all(saved) and min(lines) >= LINES:
                self.kept(films=[*films, str(st.windows(self.run.status()["capture_dir"]))])
                self.show(title="The laser was seen by both", text="", progress=1, alert="", say="That is enough of the laser.")
                self.pause(1)
                return
            of = " ".join(x for x, y in zip(line, saved) if not y)
            hint = next((text for key, text in (("nearer", "Nearer and further: different heights are needed"), ("alike", "Turn the phones: the lines are too much alike"), ("vary", "Change the tilt and the place of the line"), ("one plane", "The lines are not in one plane. Is the laser loose?"),
                                                ("not precise", "Show more of the board, nearer and tilted"), ("checking", "The plane is found, checking it. A little more")) if key in of), "Draw the line over the board")
            if self.away:
                hint = f"Waiting for the {self.called(min(self.away))}"
            self.voice.say(hint, every=14)
            num = lambda k, f=min: f((float(x[k]) if x is not None and np.isfinite(x[k]) else 0.0) for x in last)  # noqa: E731
            two = lambda k, d=0: " / ".join(number(x[k] if x is not None else None, d) for x in last)  # noqa: E731
            self.show(title=hint, text="", nums=[["lines", two(H["plane_lines"])], ["last error, mm", two(H["plane_rms"], 2)], [f"line and board, s of {LINES // 15}", " / ".join(str(min(k, LINES) // 15) for k in lines)], ["line, px", two(H["laser"])], ["corners", two(H["corners"])], ["speed, mm/s", number(h[H["speed"]])]],
                      laser={"depth": num(H["depth"]), "depth_need": 40, "spread": num(H["plane_spread"]), "spread_need": 0.2, "lines": num(H["plane_lines"]), "lines_need": 10})
        raise Trouble("The laser’s plane did not come out", "Six minutes were not enough.", ["Does the laser sit firmly on the mount?", "Is the line sharp and bright on the board, in both pictures?"], " | ".join(line))

    def mount(self):
        """Where the phones are to each other, and all the rest exactly, from both films."""
        self.close()
        self.dim = False
        films = [Path(f) for f in self.kept().get("films") or []]
        if len(films) < 2 or not all(f.is_dir() for f in films):
            raise Missing("The films are not there", "The calibration is worked out from the film of the board and that of the laser’s line.", ["Calibrate from the start: it is one go."])
        self.show("mount", "Working out how the phones sit", "From the two films, a few minutes. You can put the phones down, in their mount, and turn the lights on.", progress=0.02, buttons=[["home", "Back to the start"]], say="Now it is worked out how the phones sit, from the films. It takes a few minutes. You can put them down and turn the lights on.")
        said, to = [], self.new / "two"
        try:
            for x in self.program(sys.executable, "-u", CALIBRATE, *films, "--out", to):
                said.append(x)
                note(x)
                if m := re.match(r"step (\d+) of (\d+): (.*)", x):
                    self.show(small=f"step {m[1]} of {m[2]}: {m[3]}", progress=max(0.02, (int(m[1]) - 1) / int(m[2])))
        except subprocess.CalledProcessError as e:
            raise Trouble("The calibration did not come out", self.named(next((x for x in reversed(said) if x.strip()), "It does not say why.")), details="\n".join(said[-12:])) from e
        for f in (*(f"{e}/{n}" for e in EYES for n in FILES), "pair.json"):          # what says that they belong together comes last
            (Path(self.a.calibrations) / f).parent.mkdir(parents=True, exist_ok=True)
            os.replace(to / f, Path(self.a.calibrations) / f)
        shutil.rmtree(self.new, ignore_errors=True)
        self.watch = None
        self.kept(watch=None, made=self.urls, films=None)
        p, lenses, _ = self.made()
        self.show(title="The two phones are calibrated", small="", text="It holds as long as both stay in the mount as they are. Calibrate again if a phone was taken out of it.", progress=None,
                  nums=[["camera errors, px", f"{lenses[0]['rms_px']:.2f} / {lenses[1]['rms_px']:.2f}"], ["cameras apart, mm", f"{p['baseline_mm']:.1f}"], ["known to, mm", f"{p['sure']['shift_mm']:.2f}"], ["known to, deg", f"{p['sure']['turn_deg']:.3f}"],
                        ["planes apart, mm", f"{p['laser']['apart_mm']:.2f}"], ["planes apart, deg", f"{p['laser']['apart_deg']:.3f}"], ["flashes seen by both", number(p["views"])], ["on views kept back, px", f"{p['held_out_px']:.2f}"]],
                  buttons=[["next", "Go on to the scan"], ["home", "Back to the start"]], say="The two phones are calibrated.")
        while True:
            self.pause(1)

    def trouble(self, e):
        super().trouble(e)
        if isinstance(e, Missing):
            self.show(buttons=[["calibrate", "Calibrate from the start"], ["home", "Back to the start"]])
        elif self.now == "mount" and isinstance(e, Trouble):          # the same films give the same answer
            again = [["laser", "Film the laser again"], ["calibrate", "Film all of it again"]]
            self.show(error="", buttons=[*(again if "laser" in e.text else again[::-1]), ["home", "Back to the start"]])

    # ── the scan: one word of two ──

    def scan(self):
        self.rig = Rig((self.made() or [None])[0])
        super().scan()
        if not shelf.cloud_of(self.folder):          # nothing joined them: what one of them has is shown, and the model is built from both films
            self.folder = self.shelf.session(self.captures[-1]) or self.folder

    def covering(self, begun):
        c = cover.Cover.of(self.a.gpy, Path(self.a.calibrations, "a"), self.board, begun, Path(self.a.calibrations, "b"))
        if c:
            c.apart = float(np.linalg.norm(self.rig.t))
        return c

    def covers(self, cov, h, pose, now):
        cov.add(self.two[self.at].line(h), pose.axes, pose.at, now, self.at)

    def together(self, h, g, stage, now):
        """The better of what the two phones' last frames say: the mount is steady when one of them is. And where the mount is, by one of them."""
        self.saw[self.at] = now, h, g
        g_ = lambda g: UNTAKEN if self.split else g  # noqa: E731
        rank = lambda g: 0 if g == 0 else 1 if g in st.SLOW else 3 if g in st.SEE else 2  # noqa: E731
        fresh = [(i, *x) for i, x in enumerate(self.saw) if x and now - x[0] < FRESH]
        best = min(fresh, key=lambda x: (rank(x[3]), x[0] != self.at))
        by = min((x for x in fresh if np.isfinite(x[2][H["euler"]])), key=lambda x: (x[3] != 0, x[0]), default=None)
        self.needs = ("line",) if self.run.hold.free else ("board", "line")
        if by is None:
            return best[2], g_(best[3]), {"at": None, "look": None, "bearing": None}
        pose = Pose(by[2])
        heads = [(st.z_up(at, 2 * self.middle[1]), st.z_up(look, 0)) for at, look in self.rig.places(by[0], pose)]
        tops = [st.z_up(A[:, :2] @ upright((0, -1), -self.stands(i)), 0) for i, A in enumerate(self.rig.axes(by[0], pose))]          # where each phone's upper end points
        at, look = (heads[0][0] + heads[1][0]) / 2, heads[0][1] + heads[1][1]
        x, y = at[:2] - self.middle
        return best[2], g_(best[3]), {"at": at.tolist(), "look": (look / np.linalg.norm(look)).tolist(), "bearing": float(np.degrees(np.arctan2(y, x)) % 360),
                                  "heads": [{"at": a.tolist(), "look": k.tolist(), "up": tops[i].tolist(), "off": i in self.away} for i, (a, k) in enumerate(heads)]}

    def takes(self):
        return not self.split

    def void(self):
        void, self.voided = self.voided, None
        return void

    def verdict(self, tone, title, small):
        return ("lost", "Show both phones the board", "they do not agree where they are, and nothing is scanned") if self.split else (tone, title, small)

    def held(self, h, b, free, stuck):
        what, more, lost = super().held(h, b, free, stuck)
        off = self.lost | set(self.away)
        return [what, f"{more}; by the {self.called(1 - min(off))} alone" if len(off) == 1 else more, lost]

    def numbers(self, h, s, b):
        now, rows = time.monotonic(), super().numbers(h, s, b)
        last = [x[1] if x and now - x[0] < 1 else None for x in self.saw]
        eyes = [{} if e in s.get("gone", ()) else ((s.get("eyes") or {}).get(e) or {}).get("boardless") or {} for e in EYES]
        two = lambda k, d=0: " / ".join(number(x[H[k]] if x is not None else None, d) for x in last)  # noqa: E731
        each = {"frames accepted": re.sub(r"(\d+)", r"\1%", two("accept")), "distance, mm": two("distance"), "corners": two("corners"), "corner error, px": two("rms", 2), "line, px": two("laser"), "points held": " / ".join(str(e.get("points", "-")) for e in eyes), "tracker, ms": " / ".join(number(e.get("ms"), 1) for e in eyes)}
        lit = s.get("strobe") or {}
        each["flash, ms (burnt out)"] = " / ".join(self.flashed(lit.get(e)) for e in EYES)
        return [[k, each.get(k, v)] for k, v in rows] + ([["both open, ms", number(lit["overlap_ms"], 1)]] if lit.get("overlap_ms") is not None else [])
