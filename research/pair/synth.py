"""What two phones on one mount film, with the truth beside it: a pair capture (docs/TWO_PHONES.md) of a scan that never was.

  python synth.py OUT [--what scan|calib|room] [--seconds 60] [--one] [--two FOLDER]

  scan    a body on the board, a hand's way all round it
  calib   the bare board: a minute of it alone, then the laser's line drawn over it; what calibrate.py takes
  room    a walk through a room that begins at the board
  --one   the same way filmed by phone a alone at 30 frames a second beside it, OUT-one, an ordinary capture (docs/CAPTURE.md)
  --two   the calibration the captures carry: a folder of calibrate.py; without it the true one

Every frame is lit by one flash, so all its rows are of one moment; the room's light, a tenth of it in the 33 ms of one phone at 30
frames a second and so a fifth in the pair's 66, is smeared over the whole exposure and the rolling shutter. The truth: truth.npz (the rig's pose at each flash, the engine's board frame), truth.ply (the
surface, and what of it the cameras and the laser could reach), two/ (the calibration as it is). Rendering wants torch, and a
card to be quick.
"""

import argparse
import json
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from calibrate import two_files, write
from phone_check import two as shutters  # strobe/two.py
from scene import BOARD, Eye, Light, Scene, corners, to_engine, torch, yuv
from shared.film import IMU
from shared.space import exp, log

W, H = 1440, 1080
EYES = "a", "b"
# two lenses of one kind of phone, as their calibrations came out
LENS = {"a": [1078.71, 1078.59, 746.26, 544.71, 0.2276, -1.0287, -0.00048, 0.00031, 1.3843], "b": [1089.42, 1089.17, 731.84, 536.12, 0.2107, -0.9554, 0.00062, -0.00041, 1.2618]}
PERIOD = 0.99965  # an A23 films a little faster than it says
TOLD_READOUT = 20087867  # ns, what the phone says of its shutter; it is not so
ROOM = 0.1 / 0.033  # the room's light against the flash's, for each second that the shutter is open
LEAD = 50_000_000  # ns of the sensors that a phone has sent when a frame is worked off
RATE = 209.3  # samples a second
IDS = {"scan": "scan1", "room": "scan1"}
SURE = 0.01, 0.05  # deg, mm: what a good calibration says of itself. The true one knows better, but nought is no answer for who reads it
UTC = "2026-12-30T12:00:00Z"
GUESS = dict(fx=3125, fy=3125, cx=2040, cy=1530, dist=[0, 0, 0, 0, 0], width=4080, height=3060)
# the settings of the scan on the PC (research/lines)
ENGINE = {
    "board": {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}, "laser": {"enabled": True, "color": "green", "thresh": 12, "min_sat": 40, "without_board": True},
    "volume": {"height_mm": 0, "margin_mm": 20}, "detector": {"aruco3": False, "roi_tracking": True}, "markers": {"enabled": False},
    "draw": {"grid": True, "axes": True, "corners": True, "volume": True, "cloud": True}, "imu": {"enabled": True, "smooth": False, "record": True, "requested_hz": 200},
    "gate": {"enabled": True, "min_corners": 12, "max_reproj_px": 2.5, "min_margin": 3, "max_speed_mm_s": 80, "max_turn_deg_s": 15, "max_jump_mm": 5, "recover_frames": 5, "min_incidence_deg": 15,
             "min_mass": 100, "min_range_mm": 120, "max_range_mm": 600}, "calib_views": 64, "plane_views": 10}


# ── the mount ──


class Rig:
    """The two cameras, the laser between them and the lamps, on a middle frame: z ahead, and x and y as an upright phone's
    camera has them: down the phone, and to its left as seen from behind. `lying`: the phones on their long side, x to the right.
    a is on the left. `baseline`: mm between the lenses, across; `turn_in`: deg each looks towards the other's side; `ahead`: mm
    b's lens is further forward; `laser_off`: mm the laser is from the middle, towards b: its sheet stands through the point
    both look at. The numbers are the mount's (cad/two-phones). Nothing is made to the last tenth: each part sits a little off."""

    def __init__(self, baseline=180.0, turn_in=12.0, ahead=10.0, laser_off=0.0, lying=False, seed=0):
        r = np.random.default_rng(seed + 40)
        e, self.down = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) if lying else (np.array([0, -1.0, 0]), np.array([1.0, 0, 0]))
        self.lying, self.Q, self.c = lying, {}, {}
        for eye, side in zip(EYES, (-1, 1)):
            # turned about the phone's upright until its view leans to the middle
            Q = exp(np.radians(turn_in) * side * np.cross([0, 0, 1.0], e))
            self.Q[eye] = exp(np.radians(r.normal(0, 0.5, 3))) @ Q
            self.c[eye] = side * (baseline * e + [0, 0, ahead]) / 2 + r.normal(0, 0.7, 3)
        cross = np.array([0, 0, baseline / 2 / np.tan(np.radians(turn_in))])
        self.laser = np.array([0, 0, -12.0]) + laser_off * e
        n = np.cross(self.down, cross - self.laser)
        n = exp(np.radians(r.normal(0, 0.4, 3))) @ (n * np.sign(n @ e) / np.linalg.norm(n))
        self.sheet = n, float(n @ self.laser + r.normal(0, 0.8))
        self.laser = self.laser + (self.sheet[1] - n @ self.laser) * n
        self.lamps = np.array([-58 * self.down, 58 * self.down]) + [0, 0, -5]
        self.slip = None

    def slips(self, deg):
        """Phone b's clamp gives way by so much, about its own middle 60 mm below the lens."""
        self.slip = exp(np.radians(deg) * np.array([0.5, 0.7, 0.51]))

    def cam(self, eye, slipped=False):
        """(Q, c): x_cam = Q (x_rig - c)."""
        Q, c = self.Q[eye], self.c[eye]
        if slipped and eye == "b" and self.slip is not None:
            at = c + 60 * self.down
            Q, c = Q @ self.slip.T, at + self.slip @ (c - at)
        return Q, c

    def b_in_a(self, slipped=False):
        (Qa, ca), (Qb, cb) = self.cam("a"), self.cam("b", slipped)
        return Qa @ Qb.T, Qa @ (cb - ca)

    def plane(self, eye, slipped=False):
        """The laser's sheet in the eye's camera, n x = d, d above zero."""
        (Q, c), (n, d) = self.cam(eye, slipped), self.sheet
        n, d = Q @ n, d - n @ c
        return (n, d) if d > 0 else (-n, -d)

    def light(self, eye, laser, slipped=False, **k):
        Q, c = self.cam(eye, slipped)
        return Light((self.lamps - c) @ Q.T, Q @ (self.laser - c), self.plane(eye, slipped) if laser else None, **k)


# ── the hand ──


class Hand:
    """The mount's way, for any times at once: (n, 3, 3) world to the middle frame, (n, 3) its place."""

    def __init__(self, seed, speed=1.0):
        self.r, self.speed = np.random.default_rng(seed + 100), speed
        u = self.r.uniform
        self.wander = [(u(0.1, 0.45), u(0, 6.28, 6), self.r.normal(0, 1, 6)) for _ in range(6)]
        self.tremor = [(u(4, 9), u(0, 6.28, 6), self.r.normal(0, 1, 6)) for _ in range(6)]

    def shake(self, t):
        k = np.zeros((len(t), 6))
        for f, p, g in self.wander:
            k += np.array([3, 3, 3, 0.012, 0.012, 0.012]) * g * np.sin(2 * np.pi * f * self.speed * t[:, None] + p)
        for f, p, g in self.tremor:
            k += np.array([0.05, 0.05, 0.05, 0.0003, 0.0003, 0.0003]) * g * np.sin(2 * np.pi * f * t[:, None] + p)
        return k

    def look(self, eye, at, down, roll, t, lying):
        """The frame that stands at `eye`, looks `at` and has the phones' lower ends towards `down`, turned by `roll` about its view."""
        k = self.shake(t)
        eye = eye + k[:, :3]
        z = at - eye
        z /= np.linalg.norm(z, axis=1)[:, None]
        d = down - (down * z).sum(1)[:, None] * z
        d /= np.linalg.norm(d, axis=1)[:, None]
        c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
        d = c * d + s * np.cross(z, d)
        R = np.stack([np.cross(d, z), d, z] if lying else [d, np.cross(z, d), z], 1)
        return exp(k[:, 3:]) @ R, eye


class Round(Hand):
    """All round the middle of the board, the view swept over it so that the line passes everywhere. `calib`: the way of a
    calibration, and from when on it draws the line over the board."""

    def __init__(self, seconds, seed=0, speed=1.0, lying=False, calib=None):
        super().__init__(seed, speed)
        self.T, self.lying, self.calib = seconds, lying, calib
        w, h = BOARD.size
        self.mid = np.array([w / 2, h / 2, 0 if calib else 22.0])
        # now and then the hand goes somewhere quickly
        n = max(1, int(seconds / 14))
        self.dash = [(seconds * (k + self.r.uniform(0.3, 0.8)) / n, self.r.normal(0, 1, 3)) for k in range(n)]

    def pose(self, t):
        t = np.asarray(t, float)
        u, s, c = t * self.speed, np.sin, np.cos
        if self.calib:
            draw = 1 / (1 + np.exp(-(t - self.calib) * 2))
            az, tilt = 0.55 + 0.13 * u, np.radians(29 + 20 * s(0.31 * u + 0.6))
            range_ = 385 + 85 * s(0.23 * u + 1) * (1 - draw) + 95 * s(0.55 * u) * draw
            side, out = 85 * s(0.62 * u) * (1 - draw) + 120 * s(0.9 * u) * draw, 105 * s(0.47 * u + 2) * (1 - draw) + 60 * s(0.4 * u) * draw
            roll = 0.9 * s(0.17 * u) + 0.06 * u
        else:
            # a full round in 80 s, and the line swept to and fro at an even pace: the engine takes no points above 15 deg/s
            az = -0.4 + 2 * np.pi * u / 80
            tilt, range_ = np.radians(36 + 15 * s(0.23 * u - 0.7)), 365 + 42 * s(0.19 * u)
            side, out = 66 * np.arcsin(0.96 * s(0.52 * u)) / np.arcsin(0.96), 26 * s(0.29 * u + 1)
            # in the second half the mount is turned, so that the line crosses what it ran along before
            roll = 0.3 * s(0.17 * u) + 1.15 / (1 + np.exp(-(t - 0.55 * self.T) * 0.8))
        e = np.stack([c(az), s(az), 0 * az], 1)
        a = np.stack([-s(az), c(az), 0 * az], 1)
        at = self.mid + side[:, None] * a + out[:, None] * e
        eye = self.mid + 0.55 * (at - self.mid) + range_[:, None] * (np.sin(tilt)[:, None] * e + np.cos(tilt)[:, None] * [0, 0, 1])
        for when, way in self.dash:
            eye = eye + 38 * way * np.exp(-(((t - when) / 0.45) ** 2))[:, None]
        return self.look(eye, at, e, roll, t, self.lying)


class Walk(Hand):
    """From the board through the room and back to it."""

    def __init__(self, seconds, seed=0, speed=1.0, lying=False):
        super().__init__(seed, speed)
        self.lying = lying
        first = 12.0
        (_, eye), at = Round(seconds, seed, speed, lying).pose(np.linspace(0, first, 5)), np.tile([180.0, 225, 30], (5, 1))
        # places it goes by, and what it looks at there
        way = np.array([[250, 500, 700, 300, 1500, 300], [100, 900, 700, -600, 2000, 200], [0, 1000, 650, -1400, 1300, -100], [500, 1100, 650, 400, 2300, 100], [1200, 1000, 700, 2000, 2200, 200],
                        [1700, 900, 750, 2200, 2100, 500], [1700, 500, 700, 2600, 700, 500], [1600, 0, 650, 2500, -400, 150], [1300, -200, 650, 1200, -1200, -300], [500, -350, 700, -100, -1300, 600],
                        [-200, -300, 700, -950, -1000, -350], [-300, 100, 700, -1400, 0, 300], [-150, 200, 500, 180, 225, 0], [60, 120, 330, 180, 225, 30]], float)
        t = np.r_[np.linspace(0, first, 5), np.linspace(first, seconds, len(way) + 1)[1:]]
        self.eye, self.at = CubicSpline(t, np.r_[eye, way[:, :3]]), CubicSpline(t, np.r_[at, way[:, 3:]])

    def pose(self, t):
        t = np.asarray(t, float)
        eye, at = self.eye(t), self.at(t)
        out = eye - at
        # held upright before a wall, over the board with its lower end to the person
        down = np.c_[out[:, :2] / np.linalg.norm(out[:, :2] + 1e-6, axis=1)[:, None] * 0.35, -np.ones(len(t))]
        return self.look(eye, at + np.stack([0 * t, 0 * t, 60 * np.sin(0.8 * t)], 1), down, 1.2 * np.sin(0.13 * t), t, self.lying)


# ── the phones ──


class Phone:
    """A phone's clock, its shutter, and how its sensors sit in it."""

    def __init__(self, eye, fps, readout, ppm, phase, seed=0):
        r = np.random.default_rng(seed + 60 + EYES.index(eye))
        self.eye, self.number, self.fps, self.lens = eye, EYES.index(eye) + 1, fps, LENS[eye]
        self.ppm, self.zero = ppm, int(3e14 + 2e14 * r.random())
        self.T = PERIOD / fps  # s, by its own clock
        self.readout, self.exposure, self.phase = readout * 1e-3, self.T - shutters.GAP * 1e-3, phase * self.T
        self.axes = exp(np.radians(r.normal(0, 0.6, 3))) @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])
        self.felt = exp(np.radians(r.normal(0, 0.4, 3))) @ self.axes * (1 + r.normal(0, 0.002))
        self.lever = np.array([-4.6, 21.2, -6.4]) + r.normal(0, 3, 3)
        self.late, self.felt_late = r.uniform(-0.004, 0.004), r.uniform(-0.005, 0.003)
        self.bias, self.felt_bias = r.normal(0, 0.0015, 3), r.normal(0, 0.05, 3)
        self.rng = r

    def ns(self, t):
        """The true time in its clock."""
        return np.round(self.zero + np.asarray(t, float) * 1e9 * (1 + self.ppm * 1e-6)).astype(np.int64)

    def begins(self, seconds):
        """When its frames begin, true time."""
        return (self.phase + self.T * np.arange(int(seconds / self.T))) / (1 + self.ppm * 1e-6)

    def sensors(self, hand, Q, c, seconds, gone):
        """The gyroscope and the accelerometer as the records of an IMU file."""
        t, d = np.arange(-0.8, seconds + 0.4, 1 / RATE), 1e-3
        (R0, C0), (R1, C1), (R2, C2) = (hand.pose(t + x) for x in (-d, 0, d))
        turn = -np.array([log(b @ a.T) for a, b in zip(R0, R2)]) @ Q.T / (2 * d)
        at = c + self.lever @ Q  # the sensor's place on the mount
        P0, P1, P2 = (C + np.einsum("nji,j->ni", R, at) for R, C in ((R0, C0), (R1, C1), (R2, C2)))
        push = np.einsum("ij,njk,nk->ni", Q, R1, (P2 - 2 * P1 + P0) / d**2 + [0, 0, 9810.0]) / 1000
        out = []
        for kind, x, late in ((1, turn @ self.axes + self.bias + self.rng.normal(0, 0.0013, turn.shape), self.late),
                              (2, np.linalg.solve(self.felt, push.T).T + self.felt_bias + self.rng.normal(0, 0.03, push.shape), self.felt_late)):
            r = np.zeros(len(t), IMU)
            r["t"], r["kind"] = self.ns(t + late), kind
            r["x"], r["y"], r["z"] = x.T
            out.append(r)
        s = np.sort(np.concatenate(out), order=["t", "kind"])
        if gone:
            s = s[(s["t"] < self.ns(gone[0])) | (s["t"] > self.ns(gone[1]))]
        return s


def flashes(phones, seconds, gone=None):
    """One flash for each frame of the first phone, where every row of all of them is open:
    [(true time, {eye: its frame's number})], and each phone's frames' beginnings."""
    begins = {p.eye: p.begins(seconds) for p in phones}
    a, *rest = phones
    out = []
    for i, s in enumerate(begins[a.eye]):
        lo, hi, frames = s + a.readout, s + a.exposure, {a.eye: i}
        for p in rest:
            own = begins[p.eye]
            o = np.minimum(hi, own + p.exposure) - np.maximum(lo, own + p.readout)
            j = int(o.argmax())
            if o[j] < (shutters.LED + 2 * shutters.OFF) * 1e-3:
                if 0 < j < len(own) - 1:
                    raise SystemExit(f"at {s:.0f} s one flash cannot reach every row of both: {max(0, 1000 * o[j]):.1f} ms are left where both are open. Fewer frames a second, or another --phase")
                continue
            lo, hi, frames[p.eye] = max(lo, own[j] + p.readout), min(hi, own[j] + p.exposure), j
        t = (lo + hi) / 2
        if gone and gone[0] in frames and gone[1] <= t <= gone[2]:
            del frames[gone[0]]
        if frames:
            out.append((t, frames))
    return out, begins


# ── files ──


def ffmpeg():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except ImportError:
        pass
    if found := shutil.which("ffmpeg"):
        return found
    try:
        from gpukit.video import ffmpeg_exe

        return ffmpeg_exe()
    except ImportError:
        raise SystemExit("no ffmpeg: pip install imageio-ffmpeg, or put it on the PATH") from None


class Films:
    """A phone's film as a host cuts it: files of 5 s, each beginning with a key frame, no picture waiting for a later one."""

    card = None

    def __init__(self, folder, fps, bitrate, size):
        self.folder, self.fps, self.size, self.chunk, self.rows, self.run = folder, fps, size, 0, [], None
        b = ["-b:v", str(bitrate), "-maxrate", str(int(1.3 * bitrate)), "-bufsize", str(bitrate // 2), "-g", str(fps), "-bf", "0"]
        if Films.card is None:
            Films.card = subprocess.run([ffmpeg(), "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=256x256:r=30", "-frames:v", "5", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True).returncode == 0
        self.how = ["-c:v", "h264_nvenc", "-preset", "p3", "-tune", "ll", "-rc", "vbr", *b] if Films.card else ["-c:v", "libx264", "-preset", "veryfast", *b]

    def _begin(self):
        self.chunk += 1
        self.rows = []
        colour = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        self.log = open(self.folder / ".ffmpeg.log", "w+b")
        self.run = subprocess.Popen([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % self.size, "-r", str(self.fps), *colour, "-i", "-", *self.how,
                                     "-pix_fmt", "yuv420p", *colour, str(self.folder / f"video_{self.chunk:04d}.mp4")], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
        self.queue = queue.Queue(8)
        self.thread = threading.Thread(target=self._feed, args=(self.run, self.queue), daemon=True)
        self.thread.start()

    @staticmethod
    def _feed(run, q):
        dead = False
        while (b := q.get()) is not None:
            try:
                dead or run.stdin.write(b)
            except OSError:
                dead = True

    def end(self):
        if not self.run:
            return
        self.queue.put(None)
        self.thread.join()
        try:
            self.run.stdin.close()
        except OSError:
            pass
        bad = self.run.wait()
        self.log.seek(0)
        told = self.log.read().decode(errors="replace")
        self.log.close()
        (self.folder / ".ffmpeg.log").unlink()
        if bad:
            raise RuntimeError(f"ffmpeg: {told[-1500:]}")
        name = f"video_{self.chunk:04d}"
        (self.folder / f"{name}.json").write_text(json.dumps({"chunk": self.chunk, "file": f"{name}.mp4", "codec": "video/avc", "size": list(self.size), "frames": self.rows}), encoding="utf8")
        self.run = None

    def put(self, picture, row):
        # where frames are missing a new file begins: within one they are found by their times
        if self.run and (len(self.rows) >= 5 * self.fps or row["ts_ns"] - self.rows[-1]["ts_ns"] > 1.5e9 / self.fps):
            self.end()
        if not self.run:
            self._begin()
        self.queue.put(picture)
        self.rows.append(row)


def series(folder, name, times, part, head):
    """A numbered series of 5 s files: `part(k)`, the bytes of those of `times` (ns) that `k` picks."""
    n = ((times - times[0]) / 5e9).astype(int)
    for c, k in enumerate(np.unique(n), 1):
        (folder / name.format(c)).write_bytes(head(c) + part(n == k))
    return len(np.unique(n))


def capture(folder, phone, fps, bitrate, seconds, imu, calibration):
    """All of a phone's capture but the film and the engine's log."""
    clocks = {"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 0, "reference": {"kind": "stream", "boot": 1}}
    camera = {
        "camera_id": "0", "sensor_orientation": 90, "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us", "video_size": [W, H], "codec": "video/avc", "fps": fps, "bitrate": bitrate, "bitrate_mode": "vbr",
        "chunk_s": 5.0, "key_frame_interval_s": 1, "exposure_ns": round(phone.exposure * 1e9), "iso": 200, "focus_diopters": 1.862, "intrinsics": None, "zoom": 1, "ois": False, "active_array": [4080, 3060],
        "video_color": {"range": "limited", "standard": "bt709"}}
    sensors = [{"kind": 1, "name": "gyroscope", "vendor": "synth.py"}, {"kind": 2, "name": "accelerometer", "vendor": "synth.py"}]
    device = {"platform": "android", "manufacturer": "synth", "model": "rendered", "sdk": 34, "app_version": "0.7.0", "phone_number": phone.number}
    lens = calibration.get("live_intrinsics.json")
    record = {"mode": "stream", "writer": {"app": "easyscanner-host", "version": "0.1.0"}, "chunk_s": 5, "fps": fps, "imu_hz": 200, "film": True, "stills": False, "engine_log": True, "yuv": False,
              "analysis_size": None, "rec_id": None, "stream_id": "synth", "address": f"http://192.168.0.{9 + phone.number}:8080", "session_id": None, "notes": ["rendered by research/pair/synth.py"]}
    hello = {"schema": "easyscanner.stream.v1", "calibration": {"live_intrinsics.json": lens} if lens else {}, "device": device, "engine_camera": {"id": "0", "timestamp_source": "realtime", "focus_diopters": 1.862, "guess": GUESS}}
    cap = {"schema": "easyscanner.capture.v1", "capture_id": folder.name, "started_utc": UTC, "record": record, "device": device, "clocks": clocks, "camera": camera, "imu": {"requested_hz": 200, "sensors": sensors},
           "calibration": {"files": [n for n in calibration if n != "boardless.json"], "complete": True}, "source": {"hello": hello}}
    (folder / "capture.json").write_text(json.dumps(cap, indent=1), encoding="utf8")
    write(folder / "calibration", {n: o for n, o in calibration.items() if n != "boardless.json"})

    def head(chunk):
        o = json.dumps({"schema": "easyscanner.imu.v1", "clock": "boottime", "chunk": chunk, "camera_timestamp_source": "realtime", "boot_minus_mono_ns": 0, "dropped": 0, "requested_hz": 200, "sensors": sensors})
        o += " " * (-(12 + len(o)) % 8)
        return b"ESIMU01\n" + len(o).to_bytes(4, "little") + o.encode()

    chunks = series(folder, "imu_{:04d}.bin", imu["t"], lambda k: imu[k].tobytes(), head)
    # the host asks the phone's clock ten times a second; one way takes longer than the other, and now and then much longer
    t = np.arange(0, seconds, 0.1)
    go, come = 0.0006 + phone.rng.exponential(0.0012, len(t)), 0.0006 + phone.rng.exponential(0.0008, len(t))
    x = [{"k": "x", "t1_ns": int(p), "t2_us": int(5e6 + (s + g) * 1e6), "t3_us": int(5e6 + (s + g) * 1e6) + 20, "t4_ns": int(q), "boot": 1} for s, g, p, q in zip(t, go, phone.ns(t), phone.ns(t + go + 2e-5 + come))]
    clock = series(folder, "clock_{:04d}.jsonl", phone.ns(t), lambda k: "".join(json.dumps(x[i]) + "\n" for i in np.nonzero(k)[0]).encode(), lambda c: b"")
    return dict(imu_chunks=chunks, imu_samples=len(imu), clock_chunks=clock)


def engine_log(what, folder, rows, samples, first, readout):
    """The engine's log as far as it can be told without one: what it was given, frame by frame, and when the scan ran. A replay
    follows it, and says that what the engine answered is not in it."""
    config = ENGINE | {"camera": {"id": "0", "timestamp_source": "realtime", "focus_diopters": 1.862, "guess": GUESS}}
    out = [dict(k="open", engine="easyscanner-core", engine_version="0.1.0", app_version="synth.py", frame_out_header=78, fresh=True, config=config, imu={})]
    cmd = lambda code, name, arg, answer: {"k": "cmd", "code": code, "name": name, "arg": arg, "answer": answer, "from": "host"}  # noqa: E731
    newest = {k: samples["t"][samples["kind"] == k] for k in (1, 2)}
    for i, r in enumerate(rows):
        if what in IDS and i == first:
            arg = json.dumps({"dir": f"/captures/{folder.name}.engine/sessions/{IDS[what]}", "session_id": IDS[what], "started_utc": UTC, "serial": 0.0, "photos": False, "fresh": True})
            out += [cmd(14, "PHOTOS_START", arg, "photos on"), cmd(8, "SCAN_START", None, "scanning…")]
        meta = dict(exposure_ns=r["exposure_ns"], skew_ns=readout, duration_ns=r["duration_ns"]) | {k: r[k] for k in ("flash_at_ns", "flash_ns", "laser") if k in r}
        given = {str(k): int(t[j - 1]) for k, t in newest.items() if (j := np.searchsorted(t, r["ts_ns"] + LEAD, "right"))}
        out.append(dict(k="frame", ts_ns=r["ts_ns"], w=W, h=H, src="film", meta=meta, imu=given, ev=0))
    if what in IDS:
        out += [cmd(9, "SCAN_STOP", None, "paused"), cmd(15, "PHOTOS_STOP", None, "photos stopped")]
    out.append(dict(k="close", frames=len(rows)))
    (folder / "engine.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf8")


def pair_files(out, rig, phones, rows, shots, away, fps, least):
    eyes = [{"eye": p.eye, "capture": p.eye, "engine": p.eye + ".engine", "address": f"http://192.168.0.{9 + p.number}:8080", "phone_number": p.number, "readout_ns": round(p.readout * 1e9)} for p in phones]
    (out / "pair.json").write_text(json.dumps({"schema": "easyscanner.pair_capture.v1", "pair_id": out.name, "started_utc": UTC, "fps": fps, "eyes": eyes, "rig": rig}, indent=1), encoding="utf8")
    a = phones[0]
    lines = [(shots[n][0], dict(k="flash", eye=p.eye, ts_ns=r["ts_ns"], n=1000 + n, t_ns=int(a.ns(shots[n][0])))) for p in phones for r, n in rows[p.eye] if n is not None]
    lines.append((min(x[0] for x in lines) - 1e-3, dict(k="strobe", what="running", lit=True, period_ns=1e9 * a.T, overlap_ms=round(1000 * least, 2))))
    if away:
        lines += [(away[1], dict(k="gone", eye=away[0], why="the phone does not answer", t_ns=int(a.ns(away[1])))), (away[2], dict(k="back", eye=away[0], t_ns=int(a.ns(away[2]))))]
    (out / "pair.jsonl").write_text("".join(json.dumps(x) + "\n" for _, x in sorted(lines, key=lambda x: (x[0], x[1].get("eye", "")))), encoding="utf8")


def truth_ply(path, P, N, columns):
    small = {k: v.dtype.kind == "u" for k, v in columns.items()}
    r = np.empty(len(P), [("p", "<f4", 3), ("n", "<f4", 3)] + [(k, "u1" if s else "<f4") for k, s in small.items()])
    r["p"], r["n"] = P, N
    for k, v in columns.items():
        r[k] = v
    head = [f"element vertex {len(P)}", *(f"property float {n}" for n in ("x", "y", "z", "nx", "ny", "nz")), *(f"property {'uchar' if s else 'float'} {k}" for k, s in small.items())]
    Path(path).write_bytes("\n".join(["ply", "format binary_little_endian 1.0", "comment a rendered scene, z up, mm", *head, "end_header\n"]).encode() + r.tobytes())


# ── what could be reached ──


def reached(scene, rig, cams, shots, P, N):
    """{seen_a, lit_a, …}: whether a camera saw each sample at all, and whether it saw it as the laser's sheet passed over it
    between two flashes. `shots`: [(R, C of the middle frame, the eyes that filmed, the laser on, the mount slipped)]"""
    s, put = scene, scene.put
    P, N, last = put(P), put(N), None
    out = {k + e: torch.zeros(len(P), dtype=torch.bool, device=scene.dv) for k in ("seen_", "lit_") for e in cams}
    n, d = put(rig.sheet[0]), rig.sheet[1]

    def visible(eye, R, C, slipped, k):
        Q, c = rig.cam(eye, slipped)
        Re, Ce = put(Q @ R), put(C + c @ R)
        p, m = P[k], N[k]
        Y = (p - Ce) @ Re.T
        z = Y[:, 2].clamp(min=1)
        x, y, l = Y[:, 0] / z, Y[:, 1] / z, cams[eye].lens
        r = x * x + y * y
        f = 1 + r * (l[4] + r * (l[5] + r * l[8]))
        u, v = l[0] * x * f + l[2], l[1] * y * f + l[3]
        way = Ce - p
        ok = (Y[:, 2] > 50) & (r < 0.95) & (u > 4) & (v > 4) & (u < W - 5) & (v < H - 5) & ((m * way).sum(1) > 0.12 * way.norm(dim=1))
        i = torch.nonzero(ok)[:, 0]
        ok[i] = ~s.shaded(p[i] + 0.05 * m[i], Ce)
        return ok

    every = torch.arange(len(P), device=scene.dv)
    for i, (R, C, eyes, laser, slipped) in enumerate(shots):
        if i % 6 == 0:
            for e in eyes:
                out["seen_" + e] |= visible(e, R, C, slipped, every)
        if not laser:
            last = None
            continue
        off = (P - put(C)) @ put(R).T @ n - d
        k = off.abs() < 0.4
        if last is not None:
            k |= (off * last < 0) & (off.abs() < 40)
        last = off
        k = every[k]
        L = put(C + rig.laser @ R)
        way = L - P[k]
        k = k[(N[k] * way).sum(1) > 0.08 * way.norm(dim=1)]
        k = k[~s.shaded(P[k] + 0.05 * N[k], L)]
        for e in eyes:
            out["lit_" + e][k[visible(e, R, C, slipped, k)]] = True
    return {k: v.cpu().numpy().astype(np.uint8) for k, v in out.items()}


# ── a capture ──


class Filming:
    """The scene, the hand, the mount and the phones, and any frame's picture."""

    def __init__(self, what="scan", seconds=60.0, fps=15, eyes="ab", mount=None, readouts=(29.65, 29.65), phase=0.37, ppm=(14.0, -11.0), speed=1.0, gone=None, slip=None, laser_from=None, seed=0, device=None, tile=4096):
        """`mount`: what `Rig` takes; `gone`: (eye, from, for how long), s; `slip`: (when, s, by how much, deg); `laser_from`: s,
        before it the laser is off."""
        self.what, self.seconds, self.fps, self.seed = what, seconds, fps, seed
        self.laser_from = (seconds * 2 / 3 if what == "calib" else 0.0) if laser_from is None else laser_from
        self.scene = Scene({"scan": "desk", "calib": "board", "room": "room"}[what], seed, device or ("cuda" if torch.cuda.is_available() else "cpu"), tile)
        self.mount = mount or {}
        self.rig = Rig(**self.mount, seed=seed)
        self.phones = [Phone(e, fps, r, p, f, seed) for e, r, p, f in zip(eyes, readouts, ppm, (0.0, phase))]
        self.slip_at = slip[0] if slip else np.inf
        if slip:
            self.rig.slips(slip[1])
        self.hand = Walk(seconds, seed, speed, self.rig.lying) if what == "room" else Round(seconds, seed, speed, self.rig.lying, self.laser_from if what == "calib" else None)
        self.away = (gone[0], gone[1], gone[1] + gone[2]) if gone else None
        self.shots, self.begins = flashes(self.phones, seconds, self.away)
        self.cams = {p.eye: Eye(self.scene, p.lens, W, H, seed + EYES.index(p.eye)) for p in self.phones}
        self.carries = dict(reach=1200.0) if what == "room" else {}
        # a row's pose: posed exactly every 60 rows, on the line between
        self.knots = np.arange(0, H + 60, 60)
        at = np.clip((np.arange(H // 4) * 4 + 1.5) / 60, 0, len(self.knots) - 1.001)
        self.low, self.share = at.astype(int), (at % 1)[:, None]

    def poses(self, eye, t):
        """World to the eye's camera at the times t, and where it is."""
        t = np.atleast_1d(t)
        R, C = self.hand.pose(t)
        Q, c = self.rig.cam(eye, t[0] >= self.slip_at)
        return Q @ R, C + np.einsum("nji,j->ni", R, c)

    def picture(self, p, i, t, many=4):
        """The phone's frame i as (3, h, w) of 0 to 255, lit at t (None: by no flash)."""
        begin, a, w = self.begins[p.eye][i], self.low, self.share
        when = begin + p.readout * self.knots[None] / H + (np.arange(many)[:, None] + 0.5) / many * p.exposure
        R, C = self.poses(p.eye, when.ravel())
        R, C = R.reshape(many, -1, 3, 3), C.reshape(many, -1, 3)
        light = self.rig.light(p.eye, t is not None and t >= self.laser_from, begin >= self.slip_at, room=ROOM * p.exposure, **self.carries)
        im = self.cams[p.eye].ambient(R[:, a] * (1 - w[..., None]) + R[:, a + 1] * w[..., None], C[:, a] * (1 - w) + C[:, a + 1] * w, light)
        if t is not None:
            (R,), (C,) = self.poses(p.eye, t)
            im = im + self.cams[p.eye].flash(R, -R @ C, light)
        return self.cams[p.eye].develop(im)


def make(out, bitrate=None, two=None, dark=0.5, size=1, say=print, **filming):
    """`two`: the folder of the calibration the captures carry; `dark`: s until the flash is in step; `size`: how much further
    apart the samples of the surface are; the rest is what `Filming` takes. The folder."""
    start, out = time.monotonic(), Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    f = Filming(**filming)
    phones, shots, rig, fps, away, calib = f.phones, f.shots, f.rig, f.fps, f.away, f.what == "calib"
    pair, a = len(phones) == 2, phones[0]
    folders = {p.eye: out / p.eye if pair else out for p in phones}
    bitrate = bitrate or int(20e6 * fps / 30)
    films, rows, lit = {}, {p.eye: [] for p in phones}, {p.eye: {} for p in phones}
    for e, d in folders.items():
        d.mkdir(parents=True, exist_ok=True)
        films[e] = Films(d, fps, bitrate, (W, H))
    for n, (t, frames) in enumerate(shots):
        if t >= dark:
            for e, i in frames.items():
                lit[e][i] = n, t
    order = sorted((s, q, i) for q, p in enumerate(phones) for i, s in enumerate(f.begins[p.eye]) if not (away and p.eye == away[0] and away[1] <= s + p.exposure / 2 <= away[2]))
    for m, (s, q, i) in enumerate(order):
        p = phones[q]
        n, t = lit[p.eye].get(i, (None, None))
        r = dict(ts_ns=int(p.ns(s)), frame_number=i, exposure_ns=round(p.exposure * 1e9), iso=200, skew_ns=TOLD_READOUT, duration_ns=round(1e9 / fps), focus_diopters=1.862, physical_id=None, focal_length_mm=4.0,
                 lens_state="stationary", intrinsic=[3125.0, 3125.0, 2040.0, 1530.0, 0.0])
        if t is not None:
            r |= dict(flash_at_ns=int(p.ns(t)) - r["ts_ns"], flash_ns=round(shutters.LED * 1e6), laser=bool(t >= f.laser_from))
        films[p.eye].put(yuv(f.picture(p, i, t)), r)
        rows[p.eye].append((r, n))
        if m % 200 == 0:
            say(f"{s:5.1f} of {f.seconds:.0f} s, {m} pictures, {time.monotonic() - start:.0f} s", flush=True)
    for x in films.values():
        x.end()

    # the calibration as it is, and the one the captures carry
    phone = lambda p: dict(lens=p.lens, size=(W, H), phone_number=p.number, camera_id="0", focus=1.862, gyro=(p.axes, p.late, p.bias), acc=(p.felt, p.lever, p.felt_late), corners=corners(), rms_px=0.1)  # noqa: E731
    true = two_files({p.eye: phone(p) for p in phones}, BOARD, rig.b_in_a(), rig.plane("a"), made_utc=UTC, film="synth.py", sure=SURE, rms_mm=0.0, points=0, apart=(0.0, 0.0), views=len(shots), held_out_px=0.0)
    given = true if two is None else {x.relative_to(two).as_posix(): json.loads(x.read_text(encoding="utf8")) for x in Path(two).rglob("*.json")}
    for p in phones:
        folder, told = folders[p.eye], [r for r, _ in rows[p.eye]]
        samples = p.sensors(f.hand, *rig.cam(p.eye), f.seconds, away[1:] if away and away[0] == p.eye else None)
        engine_log(f.what, folder, told, samples, next(i for i, (_, n) in enumerate(rows[p.eye]) if n is not None) + fps // 2, round(p.readout * 1e9))
        # the film a calibration is made from has none yet
        counts = capture(folder, p, fps, bitrate, f.seconds, samples, {} if calib else {k[2:]: v for k, v in given.items() if k.startswith(p.eye + "/")})
        run = {"outcome": "done", "reason": "", "ended_utc": UTC, "video_chunks": films[p.eye].chunk, "film": [{"t_start_ns": told[0]["ts_ns"], "t_end_ns": told[-1]["ts_ns"]}], "physical_ids": [], "imu_dropped": 0, "stills": 0,
               "boot_minus_mono_ns_end": 0, "engine_frames": len(told), **counts}
        (folder / "run.json").write_text(json.dumps(run, indent=1), encoding="utf8")

    t = np.array([s[0] for s in shots])
    stamps = {p.eye: np.full(len(t), -1, np.int64) for p in phones}
    for e, rs in rows.items():
        for r, n in rs:
            if n is not None:
                stamps[e][n] = r["ts_ns"]
    if pair:
        both = [min(f.begins[p.eye][i] + p.exposure for p, i in zip(phones, x.values())) - max(f.begins[p.eye][i] + p.readout for p, i in zip(phones, x.values())) for _, x in shots if len(x) == 2]
        pair_files(out, None if calib else given["pair.json"], phones, rows, shots, away, fps, min(both))
    R, C = f.hand.pose(t)
    slipped = t >= f.slip_at
    rel = [rig.b_in_a(), rig.b_in_a(True)]
    P, N, part, mm2 = f.scene.surface((1.5 * size, 0.7 * size, (25.0 if f.what == "room" else 5.0) * size), None if f.what == "room" else 480)
    flags = reached(f.scene, rig, f.cams, [(R[n], C[n], [e for e in stamps if stamps[e][n] > 0], t[n] >= f.laser_from, slipped[n]) for n in range(len(t))], P, N)
    truth_ply(out / "truth.ply", P, N, dict(part=part, mm2=mm2) | flags)
    truth = dict(n=1000 + np.arange(len(t)), t_ns=a.ns(t), true_s=t, what=f.what, seed=f.seed, fps=fps, b_in_a_r=np.array([rel[int(k)][0] for k in slipped]), b_in_a_t=np.array([rel[int(k)][1] for k in slipped]),
                 corners=corners(), laser_from=f.laser_from)
    for p in phones:
        (Q, c), (Qs, cs), own = rig.cam(p.eye), rig.cam(p.eye, True), "" if p.eye == "a" else "_b"
        Re, Ce = np.where(slipped[:, None, None], Qs, Q) @ R, C + np.einsum("nji,nj->ni", R, np.where(slipped[:, None], cs, c))
        poses = [to_engine(x, -x @ y) for x, y in zip(Re, Ce)]
        truth |= {"R" + own: np.array([x for x, _ in poses]), "t" + own: np.array([x for _, x in poses]), "ts_" + p.eye: stamps[p.eye], "lens_" + p.eye: p.lens, "sheet_" + p.eye: np.r_[rig.plane(p.eye)]}
    np.savez(out / "truth.npz", **truth)
    write(out / "two", true)
    (out / "engine.json").write_text(json.dumps(ENGINE, indent=1), encoding="utf8")
    say(f"{out}: {len(shots)} flashes, {len(order)} pictures, {time.monotonic() - start:.0f} s", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--what", choices=("scan", "calib", "room"), default="scan")
    p.add_argument("--seconds", type=float, help="default 60, 90 for calib")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--one", action="store_true", help="phone a alone at 30 frames a second as well, in OUT-one")
    p.add_argument("--one-only", action="store_true", help="that alone, in OUT")
    p.add_argument("--one-fps", type=int, default=30)
    p.add_argument("--baseline", type=float, default=180, help="mm between the lenses, across")
    p.add_argument("--turn-in", type=float, default=12, help="deg each phone is turned towards the other's side")
    p.add_argument("--ahead", type=float, default=10, help="mm b's lens is further forward than a's")
    p.add_argument("--laser-off", type=float, default=0, help="mm the laser is from the middle, towards b")
    p.add_argument("--lying", action="store_true", help="the phones on their long side: the other camera along x")
    p.add_argument("--readouts", type=float, nargs=2, default=(29.65, 29.65), metavar="MS")
    p.add_argument("--phase", type=float, default=0.37, help="how much later b's frames begin, of a frame's period")
    p.add_argument("--ppm", type=float, nargs=2, default=(14, -11), help="how fast the two phones' clocks run")
    p.add_argument("--speed", type=float, default=1)
    p.add_argument("--gone", nargs=3, metavar=("EYE", "FROM", "SECONDS"), help="a phone that drops out")
    p.add_argument("--slip", type=float, nargs=2, metavar=("AT", "DEG"), help="the mount gives way: phone b turns by so much")
    p.add_argument("--two", type=Path, help="calibrate.py's folder: the calibration the captures carry")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--still", type=int, nargs="+", metavar="N", help="these flashes' pictures only, as OUT.png")
    x = p.parse_args()
    k = dict(what=x.what, seconds=x.seconds or (90 if x.what == "calib" else 60), mount=dict(baseline=x.baseline, turn_in=x.turn_in, ahead=x.ahead, laser_off=x.laser_off, lying=x.lying), ppm=x.ppm, speed=x.speed, seed=x.seed)
    two = dict(fps=x.fps, readouts=x.readouts, phase=x.phase, slip=x.slip, gone=x.gone and (x.gone[0], float(x.gone[1]), float(x.gone[2])))
    if x.still:
        f = Filming(**k, **two)
        rows = [np.hstack([f.picture(p, f.shots[n][1][p.eye], f.shots[n][0]).permute(1, 2, 0).cpu().numpy() for p in f.phones]) for n in x.still]
        cv2.imwrite(str(x.out.with_suffix(".png")), np.vstack(rows)[..., ::-1].astype(np.uint8))
        return
    if not x.one_only:
        make(x.out, two=x.two, **k, **two)
    if x.one or x.one_only:
        make(x.out if x.one_only else x.out.with_name(x.out.name + "-one"), fps=x.one_fps, eyes="a", readouts=x.readouts[:1], two=x.two, **k)


if __name__ == "__main__":
    main()
