"""A room filmed with the strobe and the laser as a range finder, for gaussian splats that know their size.

  python room.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --out DIR

Then http://127.0.0.1:8770, as strobed.py. The focus is set for a room; the camera and the laser's plane are calibrated on
the board from 0.7 to 1.6 m; then the board is out of it: a walk through the dark room, every frame lit by a flash of 2 ms,
the line in each. What the walk leaves is its capture and `walk.json`: which stretch of the film, the lens, the plane.
The poses come from the pictures afterwards, the scale from the line.
"""

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

import strobed
from strobed import H, Pose

FOCUS = 0.7                 # diopters, 1.43 m: 1.3 px of blur or less from 0.8 m on
SPREAD = (4.0, 1200.0)      # the plane is good when it is sure to so many mm at so many mm


def rays(px, k, d):
    return cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), k, d, None, None, None)[:, 0] if len(px) else np.zeros((0, 2))


def on_board(px, k, d, r, t, size, margin=12.0):
    """Where the rays of the line's pixels meet the board, mm in the camera's frame; those beside it are left out."""
    q = np.c_[rays(px, k, d), np.ones(len(px))]
    n = r[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = q * ((n @ t) / (q @ n))[:, None]
    at = (p - t) @ r
    ok = (p[:, 2] > 0) & (at[:, 0] > margin) & (at[:, 1] > margin) & (at[:, 0] < size[0] - margin) & (at[:, 1] < size[1] - margin)
    return p[ok]


def fit_plane(lines, f):
    """The laser's plane n.X = d through lines of points: (n, d, error in px, cov) by least angular error, outliers weighing little.
    cov is of (a, b, c) in  a x + b y + c = 1/Z,  x and y the ray: what a range from the plane is read from."""
    p = np.concatenate(lines)
    # a point of a line and its neighbours err together: a line counts for a few points, not for hundreds
    each = np.concatenate([np.full(len(q), min(1.0, 6 / len(q))) for q in lines])
    x = np.c_[p[:, 0] / p[:, 2], p[:, 1] / p[:, 2], np.ones(len(p))]
    y, w = 1 / p[:, 2], each.copy()
    for _ in range(12):
        a = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (y * w))
        # an error of 1/Z in pixels across the line: d(1/Z) = |slope| dpx / f
        px = (x @ a - y) * f / np.hypot(a[0], a[1])
        s = max(1.4826 * np.median(np.abs(px)), 0.05)
        w = each / (1 + (px / (2.5 * s)) ** 2) ** 2
    cov = np.linalg.inv(x.T @ (x * w[:, None])) * (np.hypot(a[0], a[1]) * s / f) ** 2
    d = 1 / np.linalg.norm(a)
    return a * d, d, px, cov


def ranges(px, plane, k, d):
    """The points of the line in the camera's frame, mm."""
    n, dist = plane
    q = np.c_[rays(px, k, d), np.ones(len(px))]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = q * (dist / (q @ n))[:, None]
    return p[(p[:, 2] > 150) & (p[:, 2] < 8000)]


class Room(strobed.Guide):
    STEPS = ["Фокус", "Свет", "Камера", "Лазер", "Проход", "Готово"]
    ORDER = ["sharp", "light", "camera", "laser", "walk", "done"]

    def sharp(self):
        super().sharp()
        # the colours are those of the lock; the focus is the room's
        p = json.loads(strobed.http("POST", self.a.phone + "/profile", {"focus_diopters": self.a.focus})[1])["profile"]
        self.focus = p["focus_diopters"]
        print(f"focus set to {1 / self.focus:.2f} m", flush=True)

    def light(self):
        self.iso = self.iso or 1600
        super().light()

    def lens_file(self):
        j = json.loads(Path(self.a.calibrations, "live_intrinsics.json").read_text(encoding="utf8"))
        return np.array([[j["fx"], 0, j["cx"]], [0, j["fy"], j["cy"]], [0, 0, 1.0]]), np.array(j["dist"]), (j["width"], j["height"])

    def laser(self):
        self.show(3, "Калибруем дальномер", "Линия лазера на доске. Работаем издалека: от 70 см до 1,6 м. Не смотрите в луч.",
                  say="Калибруем дальномер. Направьте линию на доску. Сейчас включится лазер.")
        time.sleep(2)
        _, lit = self.start("room", f"a={self.a.led_us}", f"d={self.a.laser_us}")
        if not lit:
            self.show(alert="В комнате снова светло")
        k, dist, _ = self.lens_file()
        b = self.board
        size = np.array([b["squares_x"], b["squares_y"]]) * b["square_mm"]
        self.run.ask("PLANE_START")          # the engine then looks for the line on the board; the plane is worked out here
        self.show(text="Линия на доске: подойдите до 70 см, отойдите до 1,6 м, наклоняйте.", view="laser",
                  say="Держите линию на доске. Медленно отойдите до полутора метров и подойдите обратно, наклоняя телефон.")
        lines, poses, fit, said = [], [], None, 0.0
        for h in self.frames(420):
            if h is None:
                continue
            corners = self.layer(1)
            line = np.concatenate([self.layer(kind) for kind in (9, 10, 11)])
            alert = ""
            if len(corners) < 15 or not np.isfinite(h[H["euler"]]):
                alert = "Доски не видно" if len(corners) < 4 else "Покажите больше доски"
            elif len(line) < 15:
                alert = "Линии на доске не видно"
            else:
                got = self.numbered(h, corners)
                p = Pose(h)
                new = got and h[H["speed"]] < 400 and all(abs(p.distance - q.distance) > 25 or np.linalg.norm(p.side - q.side) > 0.05 for q in poses[-60:])
                if new:
                    ok, r, t = cv2.solvePnP(got[0], got[1], k, dist)
                    r, t = cv2.Rodrigues(r)[0], t[:, 0]
                    e = np.linalg.norm(cv2.projectPoints(got[0], r, t, k, dist)[0][:, 0] - got[1], axis=1)
                    x = on_board(line, k, dist, r, t, size)
                    if ok and np.sqrt((e**2).mean()) < 2.5 and len(x) >= 12:
                        lines.append(x)
                        poses.append(p)
            z = np.array([np.median(x[:, 2]) for x in lines]) if lines else np.zeros(1)
            sure = None
            if len(lines) >= 8 and (fit is None or len(lines) != fit[0]):
                fit = len(lines), fit_plane(lines, k[0, 0])
            if fit:
                n, d, px, cov = fit[1]
                at = SPREAD[1]
                # how sure a range at that distance is, across the picture's middle half
                q = np.array([[x, y, 1.0] for x in (-0.3, 0, 0.3) for y in (-0.2, 0, 0.2)])
                sure = float(at**2 * np.sqrt(np.einsum("ij,jk,ik->i", q, cov, q)).max())
            deep = float(z.max() - z.min())
            hint = ("Отойдите до полутора метров" if z.max() < 1300 else "Подойдите ближе, до 70 см" if z.min() > 850 else "Наклоняйте телефон и двигайте линию по доске")
            if time.monotonic() - said > 12:
                said = time.monotonic()
                self.voice.say(hint)
            self.show(text=hint, alert=alert, laser={"lines": len(lines), "lines_need": 40, "depth": deep, "depth_need": 600, "spread": 0 if sure is None else SPREAD[0] / max(sure, 0.1), "spread_need": 1.0,
                                                    "distance": float(h[H["distance"]]) if np.isfinite(h[H["distance"]]) else None},
                      chips=[["линий", str(len(lines)), len(lines) >= 40], ["от и до", f"{z.min() / 1000:.1f} – {z.max() / 1000:.1f} м", deep >= 600],
                             ["на 1,2 м ошибка", "?" if sure is None else f"±{sure:.1f} мм", sure is not None and sure < SPREAD[0]]],
                      buttons=[["next", "Хватит"]] if fit and len(lines) >= 25 else [])
            if len(lines) >= 40 and deep >= 600 and sure is not None and sure < SPREAD[0]:
                break
        self.keep_plane(lines, k, dist)

    def keep_plane(self, lines, k, dist):
        f = k[0, 0]
        n, d, px, _ = fit_plane(lines, f)
        nh, dh = fit_plane([x for i, x in enumerate(lines) if i % 4], f)[:2]
        off, z = [], []
        for x in lines[::4]:                    # lines the plane was not fitted to: what the range finder would say of them
            q = np.c_[x[:, :2] / x[:, 2:], np.ones(len(x))]
            r = dh / (q @ nh)
            off.append(np.median(r - x[:, 2]))
            z.append(np.median(x[:, 2]))
        off, z = np.array(off), np.array(z)
        share = float(np.median(np.abs(off) / z**2) * SPREAD[1] ** 2)
        print(f"plane: {len(lines)} lines, {np.median(np.abs(px)):.2f} px off in the middle; n {np.round(n, 4)}, {d:.1f} mm from the camera; "
              f"lines kept back: ranges off by {np.median(np.abs(off)):.1f} mm (worst {np.abs(off).max():.1f}) at {z.min():.0f} to {z.max():.0f} mm, {share:.1f} mm at 1200", flush=True)
        if share > 25:
            raise RuntimeError(f"плоскость лазера не сошлась: ошибка {share:.0f} мм на 1,2 м. Лазер не шатается?")
        Path(self.a.calibrations, "laser_plane.json").write_text(json.dumps({"n": list(map(float, n)), "d": float(d), "rms_mm": float(np.sqrt(np.mean((np.concatenate(lines) @ n - d) ** 2))),
                                                                            "n_points": int(sum(map(len, lines))), "frame": "opencv_camera_mm", "camera_id": "0"}, indent=2))
        self.show(progress=1, alert="", chips=[["ошибка на 1,2 м", f"{share:.1f} мм", share < 6]], say="Дальномер готов. Ошибка " + f"{share:.0f}" + " миллиметров на расстоянии метр двадцать.")
        time.sleep(3)

    def walk(self):
        k, dist, _ = self.lens_file()
        j = json.loads(Path(self.a.calibrations, "laser_plane.json").read_text(encoding="utf8"))
        plane = np.array(j["n"]), j["d"]
        if not self.run or "d=" not in " ".join(map(str, self.run.p.args)):
            self.show(4, "Готовлю вспышки", "Не двигайте телефон, перед ним должно быть что-то в метре-полутора.", say="Не двигайте телефон. Готовлю вспышки.")
            self.start("room", f"a={self.a.led_us}", f"d={self.a.laser_us}")
        self.wake()
        self.run.ask("PLANE_STOP")          # from here on the tracker may begin its map
        self.ready()
        self.show(4, "Идите по комнате", "Начну через 8 секунд. Закончить: закройте камеру ладонью на две секунды.", view="range", buttons=[["next", "Начать сейчас"]], range={"far": 4000, "points": []},
                  say="Сейчас начнём. Идите медленно, боком, как будто красите стены. Каждое место снимите с разных сторон. Чтобы закончить, закройте камеру ладонью.")
        try:
            self.pause(8)
        except strobed.Stop as s:
            if str(s) != "next":
                raise
        self.voice.say("Запись.")
        t0, dark, old, slow, told, ends = time.monotonic(), None, None, 0.0, 0, 0
        first = last = None
        self.show(text="Медленно, боком к стенам. Закончить: ладонь на камеру.", buttons=[["next", "Закончить"]])
        try:
            for h in self.frames(self.a.seconds):
                if h is None:
                    continue
                ts = self.eyes.ts
                first, last = first or ts, ts
                g = cv2.resize(cv2.cvtColor(self.eyes.picture, cv2.COLOR_BGR2GRAY), (180, 135), interpolation=cv2.INTER_AREA).astype(np.float32)
                level = float(np.median(g))
                move = 0.0
                if old is not None and ts > old[0]:
                    (dx, dy), sure = cv2.phaseCorrelate(old[1], g, cv2.createHanningWindow((180, 135), cv2.CV_32F))
                    move = float(np.hypot(dx, dy) / 180 * 100 / max((ts - old[0]) / 1e9, 0.02)) if sure > 0.05 else 0.0      # % of the picture's width a second
                old = ts, g
                slow = 0.7 * slow + 0.3 * move
                p = ranges(self.layer(9), plane, k, dist)
                alert = self.amiss(h) or ("Медленнее" if slow > 45 else "Темно: подойдите ближе" if 5 < level < 22 else "")
                now = time.monotonic()
                dark = (dark or now) if level < 5 and now - t0 > 4 else None
                if dark and now - dark > 1.6:
                    break
                if alert and now - told > 7:
                    told = now
                    self.voice.say(alert)
                q = p[:: max(1, len(p) // 160)]
                s = now - t0
                self.show(alert=alert, progress=s / self.a.seconds, range={"far": 4000, "points": [[float(np.hypot(v[0], v[1]) * np.sign(v[0])), float(v[2])] for v in q]},
                          chips=[["запись", f"{int(s) // 60}:{int(s) % 60:02d}", True], ["до стены", f"{np.median(p[:, 2]) / 1000:.2f} м" if len(p) > 20 else "-", len(p) > 20], ["скорость", f"{slow:.0f} % кадра/с", slow <= 45]])
                if int(s) // 30 > ends:
                    ends = int(s) // 30
                    self.voice.say(f"{ends * 30} секунд.")
        except strobed.Stop as stop:
            if str(stop) != "next":
                raise
        d = self.run.status().get("capture_dir") or ""
        self.close()
        self.capture = Path(re.sub(r"^/mnt/(.)/", lambda m: m[1].upper() + ":/", d))
        _, _, size = self.lens_file()
        (self.capture / "walk.json").write_text(json.dumps({"from_ts_ns": first, "to_ts_ns": last, "seconds": (last - first) / 1e9 if first else 0, "iso": self.iso, "led_us": self.a.led_us,
                                                           "lens": json.loads(Path(self.a.calibrations, "live_intrinsics.json").read_text(encoding="utf8")), "laser_plane": j, "size": size}, indent=2))
        print(f"walk: {self.capture} {(last - first) / 1e9:.0f} s", flush=True)

    def wake(self):
        """What takes its time before the walk, the stream running."""

    def ready(self):
        """The last before the walk begins."""

    def amiss(self, h):
        """What is wrong with the frame of the result `h`, for the person who walks."""
        return ""

    def done(self):
        self.show(5, "Запись готова", "Вспышки и лазер погашены. Дальше считаю позы камеры и сплат, это уже без вас.", view="none", chips=[["папка", self.capture.name, True]],
                  buttons=[["walk", "Ещё проход"], ["laser", "Лазер заново"], ["sharp", "Всё сначала"]], say="Запись готова. Дальше я сам.")
        print("result: " + str(self.capture), flush=True)
        while True:
            self.check()
            time.sleep(0.1)


def more(p):
    p.set_defaults(led_us=2000, bitrate=30_000_000)
    p.add_argument("--focus", type=float, default=FOCUS, help="diopters")
    p.add_argument("--seconds", type=int, default=240, help="the longest walk")


if __name__ == "__main__":
    strobed.main(Room, __doc__, more)
