"""A walk through a room, filmed with the strobe and the laser as a range finder.

  python room.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --out DIR

Then http://127.0.0.1:8770, as strobed.py. The focus is set for a room; the camera and the laser's plane are calibrated on
the board from 0.7 to 1.6 m; then the board is out of it: a walk through the dark room, every frame lit by a flash of 2 ms,
the line in each. What the walk leaves is its capture and `walk.json`: which stretch of the film, the lens, the plane.
By itself this is for gaussian splats (../splat), whose poses come from the pictures afterwards and whose scale from the line.
The scan tool (../../scantool) stands on it, and builds the room during the walk.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np

import strobed
from strobed import H, Pose, Trouble, note, number

FOCUS = 0.7                 # diopters, 1.43 m: 1.3 px of blur or less from 0.8 m on
SPREAD = (4.0, 1200.0)      # the plane is good when it is sure to so many mm at so many mm
ENOUGH = 25                 # lines on the board, for one who will not go on
ISOS = 100, 3200             # the camera's least and most
# Of 255, how bright things a metre away are by `bright`, where there is no white of a print to go by: the middle of two walks of four minutes
# that went well (ISO 177, 2 ms of flash; 126 and 117 in their pictures from 0.6 to 1.6 m, brought to one)
NEAR = 120
UNLIT = 12                  # of 255: so dark is what the flash does not reach
DROWNED = 0.2               # of what is near: with more of it white nobody knows by how much it is too bright
FILMED = dict(led_us=2000, bitrate=30_000_000)      # a room is far, and dark: how it is lit and filmed unless told otherwise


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


def from_above(p, far=4000):
    """The points of the line in the camera's frame, mm, for the page's view `range`."""
    return {"far": far, "points": [[float(np.hypot(v[0], v[1]) * np.sign(v[0])), float(v[2])] for v in p[:: max(1, len(p) // 160)]]}


def bright(picture, line):
    """How bright the things near by are in a picture, of 255, and how much of them is white and nothing else. `line`: the laser's points, px of
    `picture`; its stripe is left out, and all that stays dark: outdoors that is most of it, and would have what is near drown in light."""
    g = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    w, stripe, about = g.shape[1], np.zeros_like(g), np.zeros_like(g)
    for i, (u, v) in enumerate(np.asarray(line).astype(int).tolist()):
        cv2.circle(stripe, (u, v), max(1, w // 120), 255, -1)
        if i % 6 == 0:
            cv2.circle(about, (u, v), w // 10, 255, -1)
    x = g[stripe == 0]
    seen = x[x > UNLIT]
    if len(seen) < 0.03 * len(x):
        seen = np.sort(x)[-max(1, int(0.03 * len(x))):]
    beside = g[(stripe == 0) & (about > 0)]         # what the laser lies on is near for sure
    level = max(float(np.quantile(q, 0.9)) for q in (seen, beside) if len(q) > 50 or q is seen)
    return level, float((seen >= 250).mean())


def exposed(iso, level, white, far):
    """The ISO that `bright` asks for, though the camera may not have it. `far`: how far off the laser's line lies, mm, nan where it is not
    seen: things twice as far get a quarter of the flash. At most four times as much or as little at once."""
    if white > DROWNED:
        return iso / 3
    z = np.clip(far / 1000, 0.6, 1.5) if np.isfinite(far) else 1.0
    return float(iso * np.clip((NEAR / max(level, 1)) ** 2.2 / z**2, 0.25, 4))


class Room(strobed.Guide):
    HEADS = {1, 2}              # a walk is with one phone, whatever is picked for the table
    STEPS = ["Focus", "Lights", "Camera", "Laser", "Walk", "Film"]
    ORDER = ["sharp", "light", "camera", "laser", "walk", "done"]
    LED_US, ISO, WHITE = FILMED["led_us"], 1600, 185
    WORDS = strobed.Guide.WORDS | {"walk": "Walk slowly, sideways, along the walls. See every place from more than one side. Put a hand over the camera to finish."}
    HAND = 1.6                  # s of darkness that are a hand over the camera

    def sharp(self):
        super().sharp()
        # the colours are those of the lock; the focus is the room's
        self.focus = self.phone("POST", "/profile", {"focus_diopters": self.a.focus})["profile"]["focus_diopters"]
        note(f"focus set to {1 / self.focus:.2f} m")

    def lens_file(self):
        j = json.loads(Path(self.a.calibrations, "live_intrinsics.json").read_text(encoding="utf8"))
        return np.array([[j["fx"], 0, j["cx"]], [0, j["fy"], j["cy"]], [0, 0, 1.0]]), np.array(j["dist"]), (j["width"], j["height"])

    def laser(self):
        file = Path(self.a.calibrations, "laser_plane.json")
        old = file.read_bytes() if file.is_file() else None
        try:
            self.plane()
        except BaseException:           # the engine keeps a plane of its own as soon as it has one: near the board, and not good enough for a room
            self.close()
            file.write_bytes(old) if old is not None else file.unlink(missing_ok=True)
            raise

    def plane(self):
        self.warn("laser")
        self.show("laser", "Clear the board", "Nothing on it: the laser’s line is to lie on the board itself, seen from 70 cm to 1.6 m. Do not look into the beam.",
                  say="Now the laser. Take everything off the board and point the line at it. The laser is about to come on.")
        time.sleep(2)
        _, lit = self.start("room", f"a={self.a.led_us}", f"d={self.a.laser_us}")
        self.dim = lit
        k, dist, _ = self.lens_file()
        b = self.board
        size = np.array([b["squares_x"], b["squares_y"]]) * b["square_mm"]
        self.run.ask("PLANE_START")          # the engine then looks for the line on the board; the plane is worked out here
        self.show(title="Keep the line on the board", text="Come as near as 70 cm, go back as far as 1.6 m, and tilt the phone.", view="laser", alert="" if lit else "It is bright in the room again",
                  say="Keep the line on the board. Go back slowly to a metre and a half, and come near again, tilting the phone.")
        lines, poses, fit, said = [], [], None, time.monotonic()
        try:
            for h in self.frames(420):
                if h is None:
                    continue
                corners = self.layer(1)
                line = np.concatenate([self.layer(kind) for kind in (9, 10, 11, 17, 18)])       # whatever the engine thinks of a point
                alert = ""
                if len(corners) < 15 or not np.isfinite(h[H["euler"]]):
                    alert = "No board in view" if len(corners) < 4 else "Show more of the board"
                elif len(line) < 15:
                    alert = "No line on the board"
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
                hint = "Go back to a metre and a half" if z.max() < 1300 else "Come nearer, to 70 cm" if z.min() > 850 else "Tilt the phone and move the line over the board"
                if time.monotonic() - said > 12:
                    said = time.monotonic()
                    self.voice.say(hint)
                self.show(title=hint, text="", alert=alert, laser={"lines": len(lines), "lines_need": 40, "depth": deep, "depth_need": 600, "spread": 0 if sure is None else SPREAD[0] / max(sure, 0.1), "spread_need": 1.0,
                                                                  "distance": float(h[H["distance"]]) if np.isfinite(h[H["distance"]]) else None},
                          nums=[["lines", str(len(lines))], ["from, m", f"{z.min() / 1000:.2f}"], ["to, m", f"{z.max() / 1000:.2f}"], ["unsure at 1.2 m, mm", "-" if sure is None else f"±{sure:.1f}"], ["distance, mm", number(h[H["distance"]])], ["line, px", str(len(line))]],
                          buttons=[["next", "Enough, calculate from these"]] if fit and len(lines) >= ENOUGH else [])
                if len(lines) >= 40 and deep >= 600 and sure is not None and sure < SPREAD[0]:
                    break
            if len(lines) < ENOUGH:
                raise Trouble("The laser’s plane did not come out", "Seven minutes were not enough.", ["Does the laser sit firmly on the phone?", "Is the line sharp and bright on the board from a metre and a half?"])
        except strobed.Stop as stop:
            if str(stop) != "next" or len(lines) < ENOUGH:
                raise
        self.run.ask("PLANE_STOP")           # or its own would take the place of this one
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
        note(f"plane: {len(lines)} lines, {np.median(np.abs(px)):.2f} px off in the middle; n {np.round(n, 4)}, {d:.1f} mm from the camera; "
             f"lines kept back: ranges off by {np.median(np.abs(off)):.1f} mm (worst {np.abs(off).max():.1f}) at {z.min():.0f} to {z.max():.0f} mm, {share:.1f} mm at 1200")
        if share > 25:
            raise Trouble("The laser’s plane was not kept", f"Its ranges are {share:.0f} mm off at 1.2 m.", ["Does the laser sit firmly on the phone?", "Was the board flat, and bare?"])
        Path(self.a.calibrations, "laser_plane.json").write_text(json.dumps({"n": list(map(float, n)), "d": float(d), "rms_mm": float(np.sqrt(np.mean((np.concatenate(lines) @ n - d) ** 2))),
                                                                            "n_points": int(sum(map(len, lines))), "frame": "opencv_camera_mm", "camera_id": "0"}, indent=2))
        self.show(title="The laser is ready", text="", progress=1, alert="", buttons=[], nums=[["off at 1.2 m, mm", f"{share:.1f}"], ["lines", str(len(lines))]], say=f"The laser is ready. It is {share:.0f} millimetres off at one metre twenty.")
        time.sleep(3)

    def walk(self):
        k, dist, _ = self.lens_file()
        j = json.loads(Path(self.a.calibrations, "laser_plane.json").read_text(encoding="utf8"))
        plane = np.array(j["n"]), j["d"]
        if not self.walks():
            self.warn("walk", scan=True)
            self.show("walk", "Hold the phone still", "Something is to be in front of it, a metre or a metre and a half away.", say="Hold the phone still. The flashes are made ready.")
            self.start("room", f"a={self.a.led_us}", f"d={self.a.laser_us}", more=self.lamps_first())
        self.dim = True
        self.expose()
        self.wake()
        self.run.ask("PLANE_STOP")          # with a board the tracker may begin its map from here on
        self.ready()
        self.voice.say(self.word("walk"))
        t0, dark, old, slow, ends = time.monotonic(), None, None, 0.0, 0
        first = last = None
        try:
            for h in self.frames(self.a.seconds):
                if h is None:
                    continue
                ts = self.eyes.ts
                first, last = first or ts, ts
                g = cv2.resize(cv2.cvtColor(self.eyes.picture, cv2.COLOR_BGR2GRAY), (180, 135), interpolation=cv2.INTER_AREA).astype(np.float32)
                level = self.level(g)
                move = 0.0
                if old is not None and ts > old[0]:
                    (dx, dy), sure = cv2.phaseCorrelate(old[1], g, cv2.createHanningWindow((180, 135), cv2.CV_32F))
                    move = float(np.hypot(dx, dy) / 180 * 100 / max((ts - old[0]) / 1e9, 0.02)) if sure > 0.05 else 0.0      # % of the picture's width a second
                old = ts, g
                slow = 0.7 * slow + 0.3 * move
                p = ranges(self.layer(9), plane, k, dist)
                s = time.monotonic() - t0
                dark = (dark or time.monotonic()) if level < 5 and s > 4 else None
                unseen = time.monotonic() - dark if dark else 0.0
                if unseen > self.HAND:
                    break
                tone, title, small = self.amiss(h, unseen) or (("slow", "Slow down", "") if slow > 45 else ("board", "Too dark, go nearer", "") if 5 < level < 22 else ("ok", "Steady", ""))
                if tone != "ok":
                    self.voice.say(self.aloud(title, small), every=7)
                self.walking(tone, title, small, s, p, [["time", f"{int(s) // 60}:{int(s) % 60:02d}"], ["to the wall, m", f"{np.median(p[:, 2]) / 1000:.2f}" if len(p) > 20 else "-"], ["speed, %/s", f"{slow:.0f}"]])
                if int(s) // 30 > ends:
                    ends = int(s) // 30
                    self.voice.say(f"{ends * 30} seconds.")
        except strobed.Stop as stop:
            if str(stop) != "next":
                raise
        d = self.run.status().get("capture_dir") or ""
        self.close()
        self.dim = False
        self.capture = strobed.windows(d)
        _, _, size = self.lens_file()
        (self.capture / "walk.json").write_text(json.dumps({"from_ts_ns": first, "to_ts_ns": last, "seconds": (last - first) / 1e9 if first else 0, "iso": self.iso, "led_us": self.a.led_us,
                                                           "lens": json.loads(Path(self.a.calibrations, "live_intrinsics.json").read_text(encoding="utf8")), "laser_plane": j, "size": size}, indent=2))
        note(f"walk: {self.capture} {(last - first) / 1e9 if first else 0:.0f} s")

    def walks(self):
        """Whether the stream that runs will do for the walk."""
        return self.lit_so()

    def lamps_first(self):
        """The options of the flash that the walk's first stream has."""
        return self.lamps()

    def expose(self):
        """The brightness looked at once more, by what the walk begins with."""

    def level(self, g):
        """How bright a picture of the walk is, of 255: under 22 it is too dark to go by, under 5 a hand is over the camera."""
        return float(np.median(g))

    def aloud(self, title, small):
        """What the voice says of what is amiss."""
        return title

    def wake(self):
        """What takes its time before the walk, the stream running."""

    def ready(self):
        """The last before the walk begins."""
        self.show("walk", "Walk through the room", "It begins in 8 seconds. To finish, put a hand over the camera for two seconds.", view="range", buttons=[["next", "Begin now"]], range={"far": 4000, "points": []}, say="It is about to begin.")
        try:
            self.pause(8)
        except strobed.Stop as s:
            if str(s) != "next":
                raise
        self.show(text="Slowly, sideways along the walls. To finish: a hand over the camera.", buttons=[["next", "Finish the walk"]])

    def amiss(self, h, unseen):
        """What is wrong with the frame of the result `h`, for the person who walks: (tone, title, more of it), or None. `unseen`: s since
        there was anything but darkness."""

    def walking(self, tone, title, small, s, p, nums):
        """The screen of a moment of the walk, `s` seconds after its beginning; `p`: what the line lies on, the camera's frame, mm."""
        self.show(title="Walk through the room" if tone == "ok" else title, alert="" if tone == "ok" else title, progress=s / self.a.seconds, nums=nums, range=from_above(p))

    def done(self):
        self.show("done", "The film is ready", "The lights and the laser are off. The poses and the splat are worked out from it by the programs in research/splat.", view="none", nums=[["film", self.capture.name]],
                  buttons=[["walk", "Walk again"], ["laser", "The laser again"], ["home", "Back to the start"]], say="The film is ready.")
        note("result: " + str(self.capture))
        while True:
            self.check()
            time.sleep(0.1)


def more(p):
    p.set_defaults(**FILMED)
    p.add_argument("--focus", type=float, default=FOCUS, help="diopters")
    p.add_argument("--seconds", type=int, default=240, help="the longest walk")


if __name__ == "__main__":
    strobed.main(Room, __doc__, more)
