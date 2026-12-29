"""A scan with the strobe, start to end, led by a screen on this PC and by its voice. The phone is a head: it streams.

  python strobed.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --out DIR

Then http://127.0.0.1:8770. No adb: the phone in hosted mode on the Wi-Fi. In order: the board is found and the focus
locked on it; the flash is tried until it outshines the room; the camera is calibrated here from views the screen asks
for, and with it how the phone's sensors sit; the laser plane on the bare board; the scan. After its first seconds the scan
needs the board no more (../boardless). Then ../postscan tells what was missed and where to stand to get it, takes more
scans of the same thing on top, and builds the model. The calibrations are kept in --calibrations, the phone's are left alone.
`--config`: the engine's settings (docs/CAPTURE.md), the laser's colour among them.
"""

import argparse
import base64
import json
import queue
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "boardless"))
import phone as sensors  # noqa: E402

CONTROL, VIEW = 8191, 8192
VOICE = "Microsoft Irina Desktop"
# of the result's header (android/core/engine/src/frame_out.rs)
H = dict(corners=3, cam=4, euler=7, distance=10, rms=11, laser=18, plane_lines=30, plane_spread=32, plane_rms=33, points=36,
         in_volume=38, fx=40, speed=49, turn=50, gate=55, accept=59, depth=75, checks=76)
GATE = {1: "Доски не видно", 2: "Мало доски в кадре", 3: "Поза доски неточная", 4: "Наклоните телефон: доска видна слишком прямо", 5: "Гироскоп не согласен с доской",
        6: "Секунду, привыкаю", 7: "Слишком быстро", 8: "Слишком резкий поворот", 9: "Секунду, привыкаю", 10: "Рывок, ведите ровнее", 11: "Секунду, привыкаю",
        12: "Поза неточная", 13: "Наклон не сходится с гироскопом", 14: "Смаз: ведите медленнее"}
STEPS = ["Резкость", "Свет", "Камера", "Лазер", "Скан", "Результат"]
RINGS = [(0, 11), (11, 26), (26, 52)]   # degrees of tilt
NEED = 3                                # frames of each view
POSTSCAN = Path(__file__).resolve().parents[1] / "postscan"
MODEL = {"poses": "Место камеры в каждом кадре", "surface": "Поверхность по лазеру", "mesh": "Замкнутая модель", "gaps": "Пропуски", "frames": "Кадры для цвета", "colour": "Цвет",
         "blender": "Сцена Blender"}      # its steps, in order, as they are said when done


class Stop(Exception):
    """The person wants something else: a step by its name."""


class Voice(threading.Thread):
    """Says the newest thing asked for; what waits longer than that is dropped, but for the newest of what is said only once."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q, self.last, self.muted = queue.Queue(), {}, False
        self.start()

    def run(self):
        while True:
            waits = [self.q.get()]
            while not self.q.empty():
                waits.append(self.q.get())
            text, once = waits[-1]
            if not once:
                text = " ".join([t for t, once in waits if once][-1:] + [text])
            script = ("[Console]::InputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                      f"try {{ $s.SelectVoice('{VOICE}') }} catch {{}}; $s.Rate = 1; $s.Speak([Console]::In.ReadToEnd())")
            subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], input=text.encode("utf8"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def say(self, text, every=0, once=False):
        """`every`: not again within so many seconds; `once`: it is not said again, and a newer thing does not take its place."""
        now = time.monotonic()
        if every and now - self.last.get(text, -1e9) < every:
            return
        self.last[text] = now
        print(f">> {text}", flush=True)
        if not self.muted:
            self.q.put((text, once))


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


class Eyes(threading.Thread):
    """The newest picture with what the engine found in it: from the running stream, else the phone's preview."""

    def __init__(self, phone):
        super().__init__(daemon=True)
        self.phone, self.live, self.still, self.lock = phone, False, False, threading.Condition()     # still: a picture of ours is shown, see `hold`
        self.n, self.jpg, self.size, self.h, self.draw, self.picture, self.levels = 0, b"", (640, 480), None, b"", None, []
        self.cloud, self.dots, self.kept, self.ts = 0, b"", False, 0
        self.start()

    def hold(self, bgr):
        """A picture of ours in place of the camera's, until the guide goes on."""
        self.give(bgr, ours=True)

    def give(self, bgr, h=None, draw=b"", size=None, ts=0, ours=False):
        ok, j = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
        with self.lock:
            if self.still and not ours:      # the camera's last one, on its way when ours came
                return
            self.still = ours
            self.n, self.jpg, self.picture, self.h, self.draw, self.ts = self.n + 1, j.tobytes(), bgr, h, draw, ts
            self.size = size or bgr.shape[1::-1]
            self.levels = (self.levels + [float(np.median(bgr[::6, ::6]))])[-25:]
            self.lock.notify_all()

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
                elif self.still:
                    time.sleep(0.1)
                else:
                    ts = 0
                    self.preview()
            except (OSError, ValueError, struct.error):
                time.sleep(0.4)

    def stream(self, ts):
        s, b = http("GET", f"http://127.0.0.1:{VIEW}/frame?after={ts}", limit=3)
        if s != 200:
            time.sleep(0.015)
            return ts
        line, b = b.split(b"\n", 1)
        j = json.loads(line)
        f = np.frombuffer(b, "<f4", j["floats"])
        yuv = np.frombuffer(b, np.uint8, offset=4 * j["floats"]).reshape(j["h"] * 3 // 2, j["w"])
        self.give(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420), f[:j["header"]], f[j["header"]:].tobytes(), (int(f[0]), int(f[1])), j["ts_ns"])
        if not self.kept and self.n % 6 == 0:
            s, c = http("GET", f"http://127.0.0.1:{VIEW}/cloud?have={self.cloud}", limit=3)
            if s == 200:
                line, c = c.split(b"\n", 1)
                self.cloud, self.dots = json.loads(line)["cloud"], c
        return j["ts_ns"]

    def preview(self):
        with urllib.request.urlopen(self.phone + "/preview", timeout=5) as f:
            b = b""
            while not self.live and not self.still:
                b += f.read1(65536)
                e = b.rfind(b"\xff\xd9")
                s = b.rfind(b"\xff\xd8", 0, e) if e > 0 else -1
                if s >= 0:
                    x, b = cv2.imdecode(np.frombuffer(b[s:e + 2], np.uint8), 1), b[e + 2:]
                    if x is not None:
                        self.give(x)


class Live:
    """easyscanner-host live in WSL, commanded over its control port."""

    def __init__(self, a, eyes, name, *options):
        self.log, self.eyes = Path(a.out) / f"{name}.log", eyes
        args = ["live", a.phone, "--out", wsl(a.out), "--config", wsl(a.config), "--control", str(CONTROL), "--view", str(VIEW), "--no-stdin", "--script", "none",
                "--calibrations", wsl(a.calibrations), "--quiet", "--max-long-side", str(a.long_side), *(["--bitrate", str(a.bitrate)] if a.bitrate else []), "--strobe", a.strobe, "--readout-ns", str(a.readout_ns), *options]
        line = "export LD_LIBRARY_PATH=/opt/opencv-4.14.0/lib; exec " + a.host + " " + " ".join("'" + x + "'" for x in args)
        eyes.live = True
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
            raise RuntimeError("стрим закончился сам: " + self.text()[-600:])
        try:
            return self.ask("status")
        except (OSError, ValueError):
            return {}

    def end(self):
        if self.p.poll() is None:
            try:
                self.ask("end")
                self.p.wait(40)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
                self.p.terminate()
        self.eyes.live = False


class Guide:
    STEPS, ORDER = STEPS, ["sharp", "light", "camera", "laser", "scan", "result"]

    def __init__(self, a):
        self.a, self.voice, self.eyes = a, Voice(), Eyes(a.phone)
        self.board = json.loads(Path(a.config).read_text(encoding="utf8"))["board"]
        b = self.board
        self.detector = cv2.aruco.CharucoDetector(cv2.aruco.CharucoBoard((b["squares_x"], b["squares_y"]), b["square_mm"], b["marker_mm"], cv2.aruco.getPredefinedDictionary(b["dict"])))
        self.ui = {"step": 0, "title": "", "text": "", "alert": "", "progress": None, "view": "none", "chips": [], "buttons": [], "error": ""}
        self.wish, self.run, self.iso, self.focus, self.scans, self.without = None, None, a.iso, None, 0, False
        self.captures, self.more = [], False     # the scans the model is made of; whether the next goes on with them

    # ── what the screen shows ──

    def show(self, step=None, title=None, text=None, say=None, **more):
        u = dict(self.ui)
        if step is not None:
            u.update(step=step, alert="", progress=None, view="none", chips=[], buttons=[], error="")
        for k, v in (("title", title), ("text", text)):
            if v is not None:
                u[k] = v
        u.update(more)
        self.ui = u
        if say:
            self.voice.say(say)

    def check(self):
        if self.wish:
            w, self.wish = self.wish, None
            raise Stop(w)

    def frames(self, limit=None):
        """The results as they come, each once; gives way to the person's wishes."""
        n, end = self.eyes.n, None if limit is None else time.monotonic() + limit
        while end is None or time.monotonic() < end:
            self.check()
            m, h = self.eyes.newer(n)
            if m != n:
                n = m
                yield h
            elif self.run and self.run.p.poll() is not None:
                self.run.status()

    def close(self):
        self.eyes.still = False
        if self.run:
            self.run.end()
            self.run = None

    # ── the steps ──

    def sharp(self):
        self.close()
        http("POST", self.a.phone + "/unlock", {})
        self.show(0, "Наведём резкость", "Доска ровно на столе. Телефон в 35 см над ней. Свет пока оставьте.", say="Положите доску ровно и держите телефон над ней, сантиметров тридцать пять. Свет пока оставьте.")
        good = 0
        for _ in self.frames():
            x = self.eyes.picture
            c = self.detector.detectBoard(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))[0]
            n = 0 if c is None else len(c)
            good = good + 1 if n >= 20 else 0
            self.show(chips=[["углов доски", str(n), n >= 20]], progress=min(1, good / 10), alert="" if n >= 20 else "Доску вижу плохо" if n else "Доски не видно")
            if good >= 10:
                break
        self.show(text="Замрите на пару секунд.", say="Замрите.")
        time.sleep(2.5)
        p = json.loads(http("POST", self.a.phone + "/lock", {"iso": 200})[1])["profile"]
        self.focus = p["focus_diopters"]
        print(f"focus {100 / max(self.focus, 0.01):.0f} cm")

    def start(self, name, *flashes):
        """A stream with the flashes in step; how many times the flash outshines the room, and whether the engine may go by it."""
        self.close()
        if self.focus is None:
            s = json.loads(http("GET", self.a.phone + "/status")[1])
            self.focus = (s.get("profile") or {}).get("focus_diopters")
        told = Path(self.a.calibrations, "boardless.json")
        self.without = self.a.boardless and name.startswith("scan") and self.told(told)
        self.iso = self.iso or self.kept().get("iso") or 400
        extra = ["--boardless", wsl(told), *(["--board-s", str(self.a.board_s)] if self.a.board_s else [])] if self.without else []
        self.run = Live(self.a, self.eyes, name, "--iso", str(self.iso), "--adjust", "live", *extra, *(x for f in flashes for x in ("--flash", f)))
        self.show(text="Телефон над доской, не двигайте: ловлю момент вспышки.", alert="", progress=0.02)
        t, seen, ratio = time.monotonic(), 0, None
        for h in self.frames(75):
            log = self.run.text()
            part = min(0.97, (time.monotonic() - t) / 14)
            self.show(progress=part)
            v = self.eyes.levels[-12:]
            if h is not None and len(v) == 12 and max(v) - min(v) > 4 and "in step" not in log:
                lin = lambda x: (x / 255) ** 2.2  # noqa: E731
                ratio = (lin(max(v)) - lin(min(v))) / max(lin(min(v)), 1e-5)
            seen += 1
            if "flashing in step" in log:
                print("\n".join(x for x in log.splitlines() if x.startswith("strobe:")), flush=True)
                self.show(progress=None)
                return ratio, "outshines" not in log
            if "cannot be measured" in log:
                return ratio, False
        raise RuntimeError("вспышка не поймана: " + self.run.text()[-500:])

    def told(self, file):
        """Whether the file on the phone's sensors is there, and of the lens the engine has."""
        lens = file.with_name("live_intrinsics.json")
        if not file.exists() or not lens.exists():
            return False
        a, b = json.loads(file.read_text(encoding="utf8"))["camera"], json.loads(lens.read_text(encoding="utf8"))
        # as near as the host asks (scan_algo::geom::Intrinsics::same_model)
        same = all(abs(a[k] - b[k]) <= 0.002 * b[of] for k, of in (("fx", "fx"), ("fy", "fy"), ("cx", "width"), ("cy", "height"))) and np.allclose(a["dist"], b["dist"], rtol=0, atol=1e-3)
        if not same:
            print("! boardless.json is of another lens than live_intrinsics.json: the scan needs the board in sight", flush=True)
        return same

    def kept(self, **more):
        """What this guide found and wants to know the next time, beside the calibrations."""
        f = Path(self.a.calibrations, "guide.json")
        k = json.loads(f.read_text(encoding="utf8")) if f.exists() else {}
        if more:
            f.write_text(json.dumps(k | more, indent=2))
        return k | more

    def light(self):
        self.iso = self.iso or 400
        self.show(1, "Выключите свет", "Светить будут сами вспышки. Монитор отверните или приглушите.", say="Теперь выключите свет. Светить будут сами вспышки.")
        time.sleep(3)
        for i in range(12):
            self.check()
            ratio, lit = self.start(f"light{i}", f"a={self.a.led_us}")
            time.sleep(1)
            white = float(np.quantile(cv2.cvtColor(self.eyes.picture, cv2.COLOR_BGR2GRAY), 0.9))
            r = "?" if ratio is None else f"{ratio:.1f}"
            print(f"ISO {self.iso}: white {white:.0f}, the flash {r} times the room, lit {lit}", flush=True)
            chips = [["вспышка сильнее комнаты", f"{r}×", lit and (ratio or 0) >= 3], ["белое поле", f"{white:.0f} из 255", 140 <= white <= 225], ["ISO", str(self.iso), True]]
            self.show(chips=chips)
            if not lit:
                self.show(alert="Слишком светло", text="Комната ярче вспышки. Погасите лампу и экран рядом с доской, проверю ещё раз.")
                self.voice.say("Ещё слишком светло. Погасите лампу.")
                self.pause(5)
                continue
            if 140 <= white <= 225:
                self.kept(iso=self.iso)
                return
            self.iso = int(np.clip(self.iso * ((185 / 255) / max(white / 255, 0.08)) ** 2.2 if white < 246 else self.iso / 3, 100, 3200))
        raise RuntimeError("не удалось подобрать яркость")

    def pause(self, s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            self.check()
            time.sleep(0.1)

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
        f, out, i = np.frombuffer(self.eyes.draw, "<f4"), [], 0
        while i + 3 <= len(f):
            k, dim, n = int(f[i]), int(f[i + 1]), int(f[i + 2])
            if k == kind:
                out.append(f[i + 3:i + 3 + n * dim].reshape(n, dim))
            i += 3 + n * dim
        return np.concatenate(out) if out else np.zeros((0, 2), np.float32)

    def camera(self):
        self.show(2, "Калибруем камеру", "Заполните все дольки: ведите точку телефоном, глядя им в центр доски.", view="map",
                  say="Калибруем камеру. На экране карта. Двигайте телефон вокруг доски и всё время смотрите им в её центр, пока не заполнятся все дольки.")
        cells, last, views, area, near, far = [0] * 17, [0.0] * 17, [], np.zeros((4, 6), int), 0, 0
        w, h_ = 1440, 1080
        for h in self.frames():
            if h is None:
                continue
            w, h_ = int(h[0]), int(h[1])
            corners = self.layer(1)
            seen = len(corners) >= 15 and np.isfinite(h[H["euler"]])
            m = {"cells": cells, "need": NEED, "dot": None}
            alert = ""
            if not seen:
                alert = "Доски не видно" if len(corners) < 4 else "Покажите больше доски"
            else:
                p = Pose(h)
                m["dot"] = [float(v) for v in p.side / max(np.linalg.norm(p.side), 1e-6) * p.tilt / RINGS[-1][1]]
                m["distance"] = p.distance
                c, now = p.cell(), time.monotonic()
                if h[H["speed"]] > 250:
                    alert = "Чуть медленнее"
                elif c is not None and cells[c] < NEED and now - last[c] > 0.3:
                    got = self.numbered(h, corners)
                    if got:
                        views.append(got)
                        cells[c] += 1
                        last[c] = now
                        gx, gy = (got[1][:, 0] * 6 / w).astype(int).clip(0, 5), (got[1][:, 1] * 4 / h_).astype(int).clip(0, 3)
                        area[gy, gx] += 1
                        near, far = near + (p.distance < 330), far + (p.distance > 400)
            inner, outer = sum(c >= NEED for c in cells[:9]), sum(c >= NEED for c in cells[9:])
            covered = int((area > 0).sum())
            tips = []
            if inner == 9 and outer >= 6:
                if covered < 21:
                    tips.append("Теперь заведите доску в тёмные углы кадра")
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
            self.show(map=m, alert=alert, progress=done, chips=[["ракурсов", str(len(views)), len(views) >= 30], ["кадр закрыт", f"{covered} из 24", covered >= 21]],
                      buttons=[["next", "Хватит, считать"]] if len(views) >= 25 else [], **({"text": tips[0]} if tips else {}))
            if tips:
                self.voice.say(tips[0], every=15)
        self.solve(views, (w, h_))

    def solve(self, views, size):
        self.show(text="Считаю объектив.", progress=0.95, alert="", buttons=[], say="Хорошо. Считаю.")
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
        print(f"camera: {len(views)} views, rms {rms:.3f} px, {held:.3f} px on views kept back; fx {k[0, 0]:.1f} fy {k[1, 1]:.1f} cx {k[0, 2]:.1f} cy {k[1, 2]:.1f} dist {np.round(d.ravel(), 4)}", flush=True)
        if held > 1.2:
            raise RuntimeError(f"объектив не сошёлся: {held:.2f} px на проверочных кадрах")
        lens, told = {
            "fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2], "dist": [float(x) for x in d.ravel()[:5]], "calibrated": True,
            "width": size[0], "height": size[1], "camera_id": "0", "focus_diopters": self.focus, "rms_px": float(rms)}, None
        if self.a.boardless:
            # these views take the print for flat, and it is not: from every frame of the film the lens comes out several times
            # better, and how the sensors sit with it
            film = self.run.status().get("capture_dir")
            self.close()
            self.show(text="Считаю объектив и датчики по всей плёнке. Около полутора минут.", say="Теперь точнее, по всей плёнке. Это полторы минуты, телефон можно положить.")
            try:
                if not film:
                    raise ValueError("the host did not say where the film is")
                lens, told = sensors.calibrate(str(windows(film)), log=lambda s: print("   ", s, flush=True))
                held = lens["rms_px"]
            except (SystemExit, OSError, KeyError, ValueError, np.linalg.LinAlgError) as e:
                print("! the film does not tell how the sensors sit:", e, flush=True)
                self.voice.say("Датчики по этой плёнке не нашлись. Скан будет нужен с доской в кадре.")
        for name, o in (("live_intrinsics.json", lens), ("boardless.json", told)):
            f = Path(self.a.calibrations, name)
            f.write_text(json.dumps(o, indent=2, default=float)) if o else f.unlink(missing_ok=True)
        Path(self.a.calibrations, "laser_plane.json").unlink(missing_ok=True)      # it was fitted with the camera before this one
        self.lens = [["ошибка камеры", f"{held:.2f} px", held < 0.6]]
        self.show(chips=self.lens, progress=1)
        self.voice.say("Камера готова. Ошибка " + f"{held:.1f}".replace(".", ",") + " пикселя.")
        time.sleep(2)

    def laser(self):
        self.show(3, "Калибруем лазер", "На доске ничего нет. Линия лазера должна лежать на доске. Не смотрите в луч.", say="Калибруем лазер. Уберите всё с доски и направьте на неё линию. Сейчас включится лазер.")
        time.sleep(2)
        _, lit = self.start("scan", f"a={self.a.led_us}", f"d={self.a.laser_us}")
        if not lit:
            self.show(alert="В комнате снова светло")
        self.run.ask("PLANE_START")
        self.show(text="Водите линией по доске: ближе, дальше, с наклоном, с поворотом.", view="laser", say="Медленно водите линией по всей доске. Ближе, дальше, с наклоном и с поворотом.")
        t, line = 0.0, ""
        near = far = None
        for h in self.frames(400):
            if h is None:
                continue
            if time.monotonic() - t > 0.5:
                t, s = time.monotonic(), self.run.status()
                new = (s.get("messages") or {}).get("plane") or ""
                if new != line:
                    print("   ", new, flush=True)
                line = new
            if line.startswith("SAVED"):
                rms = float(re.search(r"rms ([\d.]+)", line)[1])
                self.show(progress=1, chips=[["ошибка плоскости", f"{rms:.2f} мм", rms < 0.4]], alert="", say="Лазер готов. Ошибка " + f"{rms:.1f}".replace(".", ",") + " миллиметра.")
                time.sleep(2)
                return
            if "NOT saved" in line:
                raise RuntimeError(line)
            d = h[H["distance"]]
            if np.isfinite(d):
                near, far = min(near or d, d), max(far or d, d)
            hint, alert = "Водите линией по доске", ""
            for key, text in (("nearer", "Ближе и дальше: нужна разная высота"), ("alike", "Поверните телефон: линии слишком похожи"), ("vary", "Меняйте наклон и место линии"),
                              ("one plane", "Линии не ложатся в плоскость. Лазер не шатается?"), ("not precise", "Покажите больше доски, ближе и с наклоном"), ("checking", "Плоскость найдена, проверяю. Ещё немного")):
                if key in line:
                    hint = text
            if h[H["laser"]] < 20:
                alert = "Линии на доске не видно"
            self.voice.say(hint, every=14)
            num = lambda i: float(h[i]) if np.isfinite(h[i]) else 0.0  # noqa: E731
            self.show(text=hint, alert=alert, chips=[["линий", f"{num(H['plane_lines']):.0f}", num(H["plane_lines"]) >= 10], ["последняя ошибка", f"{num(H['plane_rms']):.2f} мм", 0 < num(H["plane_rms"]) < 0.8]],
                      laser={"depth": num(H["depth"]), "depth_need": 40, "spread": num(H["plane_spread"]), "spread_need": 0.2, "lines": num(H["plane_lines"]), "lines_need": 10,
                             "distance": float(d) if np.isfinite(d) else None})
        raise RuntimeError("плоскость лазера не сошлась за 6 минут: " + line)

    def scan(self):
        if not self.run or "d=" not in " ".join(map(str, self.run.p.args)):
            self.show(4, "Готовлю лазер", "Телефон над доской, не двигайте.")
            self.start("scan", f"a={self.a.led_us}", f"d={self.a.laser_us}")
        self.eyes.kept, self.eyes.dots = False, b""
        more = self.more             # until this one is there: broken off and begun again it still goes on with the others
        if more:
            self.show(4, "Доснимаем", "Предмет и доску не трогайте. Начну через 12 секунд, или нажмите кнопку.", buttons=[["next", "Начать скан"]], say="Доснимаем. Предмет и доску не трогайте. Начну через двенадцать секунд.")
        else:
            self.show(4, "Поставьте предмет", "На середину доски. Начну через 12 секунд, или нажмите кнопку.", buttons=[["next", "Начать скан"]], say="Поставьте предмет на середину доски. Начну через двенадцать секунд.")
        try:
            self.pause(12)
        except Stop as s:
            if str(s) != "next":
                raise
        self.scans += 1
        name = f"scan{self.scans}"
        session = {"dir": name, "session_id": name, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "photos": False, "fresh": True}
        for line, well in (("PHOTOS_START " + json.dumps(session), "photos on"), ("SCAN_START", "scanning")):
            if not (r := self.run.ask(line)).startswith(well):
                raise RuntimeError(f"скан не начался: {r}")
        b = self.run.status().get("boardless") or {}
        stuck, moved = b.get("why"), b.get("moved", 0)          # what it cannot go on without the board for; how often a hand moved that
        self.show(title="Сканируем", text="Медленно ведите линию через весь предмет. Обойдите его со всех сторон.", view="scan", buttons=[["next", "Закончить скан"]],
                  say="Скан идёт. Медленно ведите линию через весь предмет и обойдите его со всех сторон. " + ("Первые секунды держите доску в кадре." if self.without and not stuck else "Доска должна быть видна."))
        went, bad, reason, t0, s, t, free = [], 0, 0, time.monotonic(), {}, 0.0, False
        first, whole, over = None, 0, True
        try:
            for h in self.frames(240):
                if h is None:
                    continue
                g = int(h[H["gate"]]) if np.isfinite(h[H["gate"]]) else 1
                dot = None
                if np.isfinite(h[H["euler"]]):
                    p = Pose(h)
                    a = np.arctan2(p.axes[1, 2], p.axes[0, 2]) + np.pi              # the side the camera looks from, on the board
                    first = a if first is None else first
                    dot = float((a - first) % (2 * np.pi))
                    if g == 0 and h[H["in_volume"]] > 15 and p.tilt > 12:
                        went.append((time.monotonic(), int((np.degrees(dot) + 22.5) % 360 // 45)))
                bad = 0 if g == 0 else bad + 1
                reason = g or reason
                alert = GATE.get(reason, "") if bad > 12 else ""
                b = s.get("boardless") or {}
                if self.without and b and b.get("why") != stuck:
                    # nothing can be followed, or no more: the engine alone goes on. Or it can again
                    if b.get("why") and not stuck:
                        free = False
                        print("! the scan needs the board in sight:", b["why"], flush=True)
                        self.voice.say("Дальше без доски не получится. Держите её в кадре.", once=True)
                    stuck = b.get("why")
                if self.without and b.get("moved", moved) != moved:
                    # all is to be learnt anew, the print's shape first. What was scanned since the board was last seen in its place is
                    # left out, and its sides are to be gone round again; the status was asked for up to 0.7 s after that
                    moved, free, lost = b["moved"], False, b.get("left_out_s") or 0
                    went = [w for w in went if w[0] < t - 0.8 - lost]
                    self.voice.say("Доску сдвинули. " + ("Снятое с тех пор не в счёт, обойдите ещё раз. " if lost > 2 else "") + "Поводите телефоном над ней, пока не скажу.", once=True)
                if self.without and b and not stuck and free == b.get("needs_board", True):
                    free = not free
                    self.voice.say("Осмотрелся. Доска больше не нужна." if free else "Доска снова нужна. Поводите телефоном над ней, пока не скажу.", once=True)
                if free and reason == 1 and alert:
                    alert = "Потерял место. Вернитесь туда, где уже снимали"
                if bad > 75 and alert and "Секунду" not in alert:
                    self.voice.say(alert, every=9)
                if time.monotonic() - t > 0.7:
                    t, s = time.monotonic(), self.run.status()
                n, fit = s.get("numbers") or {}, ((s.get("adjust") or {}).get("fit") or {})
                raw, sure = n.get("cloud_raw") or 0, (s.get("adjust") or {}).get("confirmed") or n.get("cloud_points") or 0
                chips = [["собрано точек", f"{raw / 1000:.0f} тыс.", raw > 0], ["подтверждено с двух сторон", f"{sure / 1000:.1f} тыс.", sure > 0.3 * raw], ["кадров принято", f"{n.get('gate_accept_pct') or 0:.0f} %", (n.get("gate_accept_pct") or 0) > 50],
                         ["скорость", f"{h[H['speed']]:.0f} мм/с" if np.isfinite(h[H["speed"]]) else "-", not h[H["speed"]] > 50]]
                if self.without and not stuck:
                    how = {"board": "по доске", "map": "без доски", "lost": "потеряна"}.get(b.get("pose"), "по доске" if g == 0 else "-")
                    chips.append(["поза", how, b.get("pose") in ("board", "map")])
                    need = f"форма листа: {b.get('views', 0)} из {b.get('views_needed', 0)}" if b.get("views", 0) < b.get("views_needed", 0) else f"ещё {10 - (b.get('learnt_s') or 0):.0f} с"
                    chips.append(["доска в кадре", "не нужна" if free else need, free])
                    if b.get("off_mm") is not None and self.a.board_s:
                        chips.append(["от позы по доске", f"{b['off_mm']:.1f} мм", b["off_mm"] < 1.2])
                if fit.get("visits_apart_after_mm"):
                    chips.append(["проходы расходятся", f"{fit['visits_apart_after_mm']:.2f} мм", fit["visits_apart_after_mm"] < 0.3])
                sides = [min(sum(k == i for _, k in went) / 90, 1) for i in range(8)]
                full = sum(sides) / 8
                self.show(alert=alert, chips=chips, progress=full, scan={"sides": sides, "dot": dot})
                whole = whole + 1 if full >= 1 else 0
                if whole == 1:
                    t = 0.0                 # the status anew: a side may just have been left out
                if whole == 3:
                    self.voice.say("Обошли со всех сторон. Заканчиваю.")
                    break
        except Stop as stop:
            over = str(stop) == "next"
            if not over:
                raise
        finally:
            if self.run and self.run.p.poll() is None:
                self.show(title="Считаю", text="Подгоняю проходы друг к другу.", alert="", buttons=[])
                print("   ", self.run.ask("SCAN_STOP"), "|", self.run.ask("PHOTOS_STOP"), f"| {time.monotonic() - t0:.0f} s", flush=True)
            if not over:
                self.close()             # the next try is a film of its own: ../postscan takes all from a film's first start to its last stop
        s = self.run.status()
        self.folder = windows(s["engine_dir"]) / "sessions" / name
        self.captures, self.more = [*(self.captures if more else []), windows(s["capture_dir"])], False

    def cloud(self, file):
        """A cloud on the screen, in place of the running scan's."""
        p = ply(file)
        self.eyes.kept = True
        q = p[np.random.default_rng(0).permutation(len(p))[:90000]]
        self.eyes.dots = np.c_[q, np.full(len(q), 3)].astype("<f4").tobytes()
        self.eyes.cloud += 1
        size = np.quantile(p, 0.995, 0) - np.quantile(p, 0.005, 0)
        return [["точек", f"{len(p) / 1000:.0f} тыс.", True], ["размер", " × ".join(f"{x:.1f}" for x in size) + " мм", True]]

    def result(self):
        self.close()                 # nothing flashes while the scan is looked at
        files = {n: self.folder / f"{n}.ply" for n in ("scan", "scan_adjusted", "scan_adjusted_laser")}
        have = [n for n, f in files.items() if f.exists()]
        if not have:
            raise RuntimeError(f"скан пустой: в {self.folder} нет облака")
        pick = "scan_adjusted" if "scan_adjusted" in have else have[-1]
        chips = self.cloud(files[pick])
        j = json.loads((self.folder / "adjust.json").read_text(encoding="utf8")) if (self.folder / "adjust.json").exists() else {}
        f = (j.get("adjusted") or {}).get("fit") or {}
        if f.get("visits_apart_after_mm") is not None:
            chips.append(["проходы расходились", f"{f['visits_apart_before_mm']:.2f} мм", True])
            chips.append(["после подгонки", f"{f['visits_apart_after_mm']:.2f} мм", f["visits_apart_after_mm"] < 0.3])
            before, after = (j["adjusted"].get(f"held_out_{w}_mm") for w in ("before", "after"))
            if before and after:     # the pieces the fit did not see: they say whether it helped
                chips.append(["проверочные куски", f"{before:.2f} → {after:.2f} мм", after < before])
        print(f"result: {files[pick]} {chips}", flush=True)
        self.show(5, "Готово", str(files[pick]), view="cloud", chips=chips, buttons=self.AFTER, say="Готово. Скан на экране. Предмет не убирайте: смотрю, чего не хватает.")
        do = self.missed
        while True:
            try:
                if do:
                    do, now = None, do
                    now()
                self.check()
                time.sleep(0.1)
            except Stop as s:
                if str(s) == "next":         # the model broken off
                    self.show(title="Готово", text="Модель не достроена. Начну с того же места, когда попросите.", progress=None, buttons=self.AFTER)
                    continue
                if str(s) != "model":
                    raise
                do = self.model

    AFTER = [["model", "Построить модель"], ["more", "Доснять"], ["scan", "Другой предмет"], ["laser", "Лазер заново"], ["camera", "Камера заново"]]

    def after(self, tool, told, *options):
        """A program of ../postscan on the scans, `told` each line it says. -> whether it came to its end"""
        try:
            p = subprocess.Popen([self.a.gpy, "-u", str(POSTSCAN / tool), *map(str, self.captures), *options], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8", errors="replace")
        except OSError as e:             # another PC: the scan is there all the same
            self.show(text="Скан готов, но пропуски и модель здесь не посчитать.", progress=None, error=f"--gpy {self.a.gpy}: {e.strerror}", buttons=self.AFTER)
            return False
        lines, said = queue.Queue(), []
        threading.Thread(target=lambda: [lines.put(x.rstrip()) for x in p.stdout], daemon=True).start()
        try:
            while p.poll() is None or not lines.empty():
                self.check()
                try:
                    said.append(lines.get(timeout=0.2))
                except queue.Empty:
                    continue
                print("   ", said[-1], flush=True)
                told(said[-1])
        finally:
            if p.poll() is None:         # with what it started
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if p.returncode:
            self.show(text="", progress=None, error=" ".join([x for x in said if x][-1:]) or tool, buttons=self.AFTER)
            self.voice.say("Не получилось. Причина на экране.")
        return not p.returncode

    def missed(self):
        """What the scans have not seen, on the screen, and where to stand to get it."""
        out, words = Path(f"{self.captures[-1]}.gaps"), []
        self.show(text="Смотрю, чего не хватает. Минута или две, предмет не убирайте.", progress=0.05, error="")
        steps = iter((0.4, 0.8, 0.9, 0.97))

        def told(line):
            if re.match(r"(poses|surface|mesh|gaps): [\d.]+ s", line):
                self.show(progress=next(steps, 0.97))
            elif self.ui["progress"] and self.ui["progress"] >= 0.97 and line and not line.endswith("gaps.png"):
                words.append(line)

        if self.after("gaps.py", told, "--out", str(out)) and (im := cv2.imread(str(out / "gaps.png"))) is not None:
            self.eyes.hold(im)
            self.show(title="Чего не хватает", text="\n".join(words), progress=None, say=re.sub(r"^\d\. ", "", words[0]) if words else None)

    def model(self):
        out, done = Path(f"{self.captures[-1]}.post"), [0]
        self.show(title="Строю модель", text="Около двенадцати минут. Предмет уже можно убрать.", progress=0.02, error="", buttons=[["next", "Прервать"]], say="Строю модель. Это минут двенадцать, предмет можно убрать.")

        def told(line):
            name = line.partition(":")[0]
            if name in MODEL and " s " in line + " ":
                done[0] += 1
                self.show(text=MODEL[name] + ": готово.", progress=done[0] / len(MODEL))

        if self.after("postscan.py", told, "--out", str(out)):
            v = json.loads((out / "report.json").read_text(encoding="utf8"))["verdict"]
            word = {"good": "годен", "more": "доснять", "bad": "брак"}[v["verdict"]]
            self.show(title=f"Модель: {word}", text="\n".join([*v["why"], str(out / "model.blend")]), progress=None, buttons=self.AFTER, say=f"Модель готова. Скан: {word}.")
            webbrowser.open((out / "passport.html").as_uri())

    # ── all of it ──

    def go(self):
        order = self.ORDER
        cal = Path(self.a.calibrations)
        at = self.a.start or "sharp"
        self.show(order.index(at), "Всё готово", "Нажмите кнопку, когда доска и телефон на месте.", buttons=[["next", "Начать"]] + ([["scan", "Сразу скан"]] if (cal / "laser_plane.json").exists() else []))
        if self.a.show:
            self.show(5, "Скан", str(Path(self.a.show).resolve()), view="cloud", chips=self.cloud(self.a.show), buttons=[["scan", "Новый скан"], ["laser", "Лазер заново"], ["sharp", "Всё сначала"]])
            at = None
        while True:
            try:
                if at:
                    begun, at = at, None
                    if self.ui["title"] == "Всё готово":
                        try:
                            while True:
                                self.check()
                                time.sleep(0.1)
                        except Stop as s:
                            begun = begun if str(s) == "next" else str(s)
                    for step in order[order.index(begun):]:
                        print(f"── {step}", flush=True)
                        self.now = step
                        try:
                            getattr(self, step)()
                        except Stop as s:
                            if str(s) != "next":
                                raise
                self.pause(0.2)
            except Stop as s:
                self.more = str(s) == "more" or self.more and str(s) in ("again", "next")       # anything else begins another thing
                at = {"again": self.now if self.now in order else "sharp", "next": None, "more": "scan", "model": "result"}.get(str(s), str(s))
                if at == "quit":
                    self.close()
                    self.show(title="Остановлено", text="Свет и лазер выключены.", alert="", view="none", buttons=[["sharp", "Начать сначала"], ["laser", "С лазера"], ["scan", "Со скана"]])
                    at = None
                elif at == "camera":
                    at = "light"         # its stream has the LEDs alone
            except (RuntimeError, OSError, ValueError, KeyError, cv2.error) as e:
                print("!", repr(e), flush=True)
                self.close()
                self.show(error=str(e)[:400], alert="Не получилось", buttons=[["again", "Повторить этот шаг"], ["sharp", "Начать сначала"]], progress=None)
                self.voice.say("Не получилось. Посмотрите на экран.")
                at = None


def ply(path):
    with open(path, "rb") as f:
        n, props, text = 0, [], False
        while (line := f.readline().decode("ascii", "replace").split()) != ["end_header"]:
            if line[:2] == ["element", "vertex"]:
                n = int(line[2])
            elif line and line[0] == "property":
                props.append(line)
            elif line and line[0] == "format":
                text = line[1] == "ascii"
        if text:
            return np.loadtxt(f, max_rows=n, usecols=(0, 1, 2), dtype=np.float32).reshape(-1, 3)
        kinds = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "ushort": "<u2"}
        a = np.fromfile(f, np.dtype([(p[2], kinds[p[1]]) for p in props]), n)
    return np.c_[a["x"], a["y"], a["z"]].astype(np.float32)


def serve(guide, port):
    page = Path(__file__).with_name("strobed.html")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def answer(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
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
            n = int(query.partition("=")[2] or 0) if query.partition("=")[2].isdigit() else 0
            e = guide.eyes
            if path == "/":
                self.answer(page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/live":
                e.newer(n, 0.6)
                with e.lock:
                    j = {"n": e.n, "size": e.size, "cloud": e.cloud, "ui": guide.ui, "steps": guide.STEPS, "muted": guide.voice.muted, "live": e.live}
                    if e.n != n:
                        j.update(jpg=base64.b64encode(e.jpg).decode(), draw=base64.b64encode(e.draw).decode())
                self.answer(json.dumps(j, default=float).encode())
            elif path == "/cloud":
                self.answer(e.dots, "application/octet-stream")
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.ours():
                return
            what = self.path.partition("/do/")[2]
            if what == "mute":
                guide.voice.muted = not guide.voice.muted
            elif what in ("next", "again", "quit", "model", "more", *guide.ORDER):
                guide.wish = what
            self.answer(b"{}")

        def log_message(self, *_):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{port}", flush=True)


def main(kind=Guide, about=__doc__, more=lambda p: None):
    p = argparse.ArgumentParser(description=about, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phone", required=True)
    p.add_argument("--strobe", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--calibrations", help="where they are kept (default: calibrations beside --out)")
    p.add_argument("--host", default="$HOME/target/boardless/release/easyscanner-host", help="easyscanner-host in WSL")
    p.add_argument("--gpy", default="D:/tools/gpu-kit/gpy.cmd", help="Python with what ../postscan needs")
    p.add_argument("--from", dest="start", help="a step to begin with")
    p.add_argument("--iso", type=int, help="the first tried")
    p.add_argument("--show", help="a cloud to begin with, .ply")
    p.add_argument("--led-us", type=int, default=1500)
    p.add_argument("--laser-us", type=int, default=2500)
    p.add_argument("--readout-ns", type=int, default=29_650_000, help="a Galaxy A23's")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--long-side", type=int, default=1440, help="the picture's, px")
    p.add_argument("--bitrate", type=int, help="of the film, bit/s (default: the phone's for the size)")
    p.add_argument("--no-boardless", dest="boardless", action="store_false", help="the scan needs the board in sight all the time")
    p.add_argument("--board-s", type=float, help="to try it: the board gives poses for so many seconds of the scan and then no more, though it is seen")
    more(p)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")          # into a file too
    a.calibrations = a.calibrations or str(Path(a.out).resolve().parent / "calibrations")
    for d in (a.out, a.calibrations):
        Path(d).mkdir(parents=True, exist_ok=True)
    g = kind(a)
    serve(g, a.port)
    try:
        g.go()
    except KeyboardInterrupt:
        pass
    finally:
        g.close()


if __name__ == "__main__":
    main()
