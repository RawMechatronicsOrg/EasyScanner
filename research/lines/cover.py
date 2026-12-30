"""What a running scan has not reached yet: the live points gathered as they come, and ../postscan/sofar.py asked of them again and again."""

import json
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import shelf

SOFAR = Path(__file__).resolve().parents[1] / "postscan" / "sofar.py"
FIRST_S, AGAIN_S = 20.0, 4.0  # of scan before it is asked, and between an answer and the next question
WAIT_S = 60.0                 # an answer takes ten seconds, forty on a busy PC; without one for so long there is none
STUCK = 300                   # so many frames taken from about an open place, and as much is missing: the laser does not take there
THIN, MOST = 3, 500_000       # every so-manieth point of a line, and points in a question


class Try:
    """An open place: seen from where it is, cm2 it showed, the frames taken from about it since, and how many when it was asked last."""

    def __init__(self, at, cm2, n):
        self.at, self.cm2, self.n, self.asked = at, cm2, n, 0

    def off(self, at):
        """How far another place is round the board and up, deg."""
        return abs((at[0] - self.at[0] + 180) % 360 - 180), abs(at[1] - self.at[1])

    def near(self, at, deg):
        return self.off(at)[0] < deg and self.off(at)[1] < 20


def sight(lens, plane):
    """What a camera's picture of the laser's line is read by: its matrix, its distortion, the plane of light in its frame."""
    k = lens
    return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]), np.array((list(k["dist"]) + [0.0] * 5)[:5]), np.array(plane["n"], float), float(plane["d"])


class Cover:
    """`add` every frame, `look` now and then. `open`: the places to stand, the best first, as shelf.places has them; `missed`: cm2 they
    show; `lost`: cm2 where the laser does not take; `red`: points on what is missing; all by the last answer, places and points in the
    board's frame, z up. `helped`: whether there was ever a place to send the person to. `trouble`: why there is no answer."""

    def __init__(self, gpy, lens, plane, board, lines=()):
        """`lines`: what the scans before this one, of the same thing untouched, have left in theirs."""
        self.folder, self.board = Path(tempfile.mkdtemp(prefix="sofar")), np.asarray(board, float)
        self.K, self.dist, self.n, self.d = sight(lens, plane)
        self.others = []         # the same of a second phone
        self.apart = 0.0         # mm between their cameras: the places to stand are for the middle of the two
        self.lines, self.asked, self.answered, self.begun, self.trouble = list(lines), None, -1e9, None, None
        self.first, self.anew, self.helped = 0.0 if self.lines else FIRST_S, -1e9, False
        self.said, self.last = queue.Queue(), ""
        self.nothing()
        try:                     # the picture's decoder must not wait for it
            self.p = subprocess.Popen([str(gpy), "-u", str(SOFAR), str(self.folder)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8",
                                      errors="replace", creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        except OSError:
            shutil.rmtree(self.folder, ignore_errors=True)
            raise
        threading.Thread(target=self.hear, daemon=True).start()

    def nothing(self):
        """Nothing is known of what is missing."""
        self.open, self.missed, self.lost, self.red, self.tries = [], None, 0.0, np.zeros((0, 3)), []

    def hear(self):
        for x in self.p.stdout:
            try:                 # a library's word may stand before it in the line
                r = json.loads(x[x.index("{"):])
            except ValueError:
                r = None
            if isinstance(r, dict) and ("why" in r or "missed_cm2" in r):
                self.said.put(r)
            else:
                self.last = x.strip() or self.last

    @classmethod
    def of(cls, gpy, calibrations, board, lines=(), *others):
        """None where a calibration or the program is missing: the scan then ends by its sides alone. `others`: the calibrations of the phones beside the first."""
        try:
            (lens, plane), *more = ([json.loads(Path(c, f).read_text(encoding="utf8")) for f in ("live_intrinsics.json", "laser_plane.json")] for c in (calibrations, *others))
            more = [sight(*m) for m in more]
            c = cls(gpy, lens, plane, (board["squares_x"] * board["square_mm"], board["squares_y"] * board["square_mm"]), lines)
            c.others = more
            return c
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def side(self, at):
        """Which eighth of the way round the board's middle a place is in, as the guide counts them."""
        return int(np.degrees(np.arctan2(at[1] - self.board[1] / 2, at[0] - self.board[0] / 2)) % 360 // 45)

    def seen_from(self, at):
        """(deg round the board's middle, deg over the table) of a place"""
        x, y = at[0] - self.board[0] / 2, at[1] - self.board[1] / 2
        return np.degrees([np.arctan2(y, x), np.arctan2(at[2], np.hypot(x, y))])

    def add(self, px, axes, at, now, which=0):
        """The laser's points `px` that the engine took, of a frame seen from `at` (the engine's board frame, the camera's axes its columns). `which` phone's."""
        K, dist, n, d = self.others[which - 1] if which else (self.K, self.dist, self.n, self.d)
        self.begun = self.begun or now
        px = np.asarray(px, np.float64)[::THIN]
        if len(px) < 2:
            return
        ray = np.c_[cv2.undistortPoints(px[:, None], K, dist)[:, 0], np.ones(len(px))]
        away = ray @ n
        X = ray * (d / np.where(np.abs(away) < 1e-6, np.nan, away))[:, None] @ np.asarray(axes, float).T + at
        X = np.stack([X[:, 0], self.board[1] - X[:, 1], -X[:, 2]], 1)
        X = X[np.isfinite(X).all(1)].astype(np.float32)
        eye = np.array([at[0], self.board[1] - at[1], -at[2]], np.float32)
        self.lines.append((now, X, eye))
        # it counts for the nearest place alone: what another shows is what this one does not
        at = self.seen_from(eye)
        t = min(self.tries, key=lambda t: np.hypot(t.off(at)[0] * np.cos(np.radians(at[1])), t.off(at)[1]), default=None)
        if t and t.near(at, 45):
            t.n += 1

    def forget(self, since, now, all):
        """What was scanned from `since` on does not count: the board was moved. `all`: nor does what is known of the holes, and an answer
        that is on its way; not so where the board is turned with the thing on it, time and again, to get at them."""
        self.lines = [x for x in self.lines if x[0] < since]
        for t in self.tries:
            t.n = t.asked = 0
        if all:
            self.anew, self.trouble = now, None
            self.nothing()

    def alive(self, now):
        return self.p.poll() is None and (self.asked is None or now - self.asked < WAIT_S)

    def look(self, now):
        """Takes an answer that has come, asks again. -> whether there was one"""
        came = False
        while not self.said.empty():
            came = self.take(self.said.get(), now) or came
        if not self.alive(now):
            self.trouble = f"it ended: {self.last}" if self.p.poll() is not None else "it does not answer"
        elif self.asked is None and now - self.answered > AGAIN_S and self.begun and now - self.begun > self.first and self.lines:
            self.ask(now)
        return came

    def ask(self, now):
        lines, file = self.lines[::1 + sum(len(x[1]) for x in self.lines) // MOST], self.folder / "points.npz"
        n = [len(x[1]) for x in lines]
        try:
            np.savez(file, P=np.concatenate([x[1] for x in lines]), eye=np.repeat(np.stack([x[2] for x in lines]), n, 0), seconds=np.repeat([x[0] - lines[0][0] for x in lines], n), board=self.board, apart=self.apart)
            self.p.stdin.write(f"{file}\n")
            self.p.stdin.flush()
            self.asked = now
            for t in self.tries:
                t.asked = t.n
        except OSError as e:     # the next time, maybe
            self.trouble, self.answered = str(e), now

    def take(self, r, now):
        asked, self.asked, self.answered = self.asked, None, now
        if asked is None or asked < self.anew:
            return False
        self.trouble = r.get("why")
        if self.trouble:
            return False
        before, self.tries, self.open, self.lost = self.tries, [], [], 0.0
        for p in shelf.places(self.folder)[0]:
            at = self.seen_from(p["at"])
            t = next((t for t in before if t.near(at, 35)), None)
            if t:
                before.remove(t)
            if not t or abs(p["cm2"] - t.cm2) > min(1.0, 0.15 * t.cm2):      # a new one, or it gets less, or more of the thing is known now: counted anew
                t = Try(at, p["cm2"], t.n - t.asked if t else 0)
            t.at = at
            self.tries.append(t)
            if t.asked >= STUCK:
                self.lost += p["cm2"]
            else:
                self.open.append(p)
        self.missed, self.red, self.helped = sum(p["cm2"] for p in self.open), np.load(self.folder / "work" / "open.npy"), self.helped or bool(self.open)
        return True

    def done(self, now, since):
        """Whether to scan on for what is missing is of no use; `since`: when all sides had been seen."""
        if not self.alive(now):
            return True
        if self.missed is None:
            return self.trouble is not None or now - max(since, self.anew) > WAIT_S
        return not self.open

    def end(self):
        if self.p.poll() is None:
            subprocess.run(["taskkill", "/PID", str(self.p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(20):      # a program just ended may hold its files for a moment
            shutil.rmtree(self.folder, ignore_errors=True)
            if not self.folder.exists():
                return
            time.sleep(0.1)
