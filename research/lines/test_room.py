"""The range finder's plane on lines whose place is known: python test_room.py"""

import json
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import strobed
from room import ENOUGH, ISOS, NEAR, Room, bright, exposed, fit_plane, on_board, ranges

K, DIST = np.array([[1454.0, 0, 994], [0, 1454, 732], [0, 0, 1]]), np.array([0.12, -0.27, 0, 0, 0])
N, D = np.array([0.368, -0.9136, -0.1729]) / np.linalg.norm([0.368, -0.9136, -0.1729]), -83.0
BOARD = np.array([360.0, 450.0])


def board_line(rng, noise_px, pose_mm, pose_deg, near=700, far=1600):
    """The line's pixels on a board somewhere before the camera, and the board's pose as it would be measured."""
    while True:
        z = rng.uniform(near, far)
        r = cv2.Rodrigues(rng.uniform(-0.6, 0.6, 3) + [0, 0, rng.uniform(-3, 3)])[0]
        t = np.array([rng.uniform(-0.25, 0.25) * z, rng.uniform(-0.2, 0.2) * z, z]) - r @ [*BOARD / 2, 0]
        # where the laser's plane cuts the board: a line in it
        a, b = N @ r[:, 0], N @ r[:, 1]
        c = D - N @ t
        s = np.linspace(0, 450, 300)
        q = np.c_[(c - b * s) / a, s] if abs(a) > abs(b) else np.c_[s * 0.8, (c - a * s * 0.8) / b]
        q = q[((q > 0) & (q < BOARD)).all(1)]
        if len(q) < 60:
            continue
        x = np.c_[q, np.zeros(len(q))] @ r.T + t
        u = cv2.projectPoints(x, np.zeros(3), np.zeros(3), K, DIST)[0][:, 0]
        if (u < 0).any() or (u > [1920, 1440]).any():
            continue
        dr = cv2.Rodrigues(np.radians(rng.normal(0, pose_deg, 3)))[0]
        return u + rng.normal(0, noise_px, u.shape), r @ dr, t + rng.normal(0, 1, 3) * [pose_mm / 4, pose_mm / 4, pose_mm]


def test_plane():
    rng = np.random.default_rng(3)
    for noise, mm, deg, worst in ((0.0, 0.0, 0.0, 0.01), (0.3, 1.5, 0.15, 4.0)):
        lines = []
        for _ in range(45):
            u, r, t = board_line(rng, noise, mm, deg)
            lines.append(on_board(u, K, DIST, r, t, BOARD))
        if noise:
            lines[7] = lines[7] + [0, 0, 60]          # a board that slipped
        n, d, px, cov = fit_plane(lines, K[0, 0])
        # what the range finder says of a wall 1.2 m and 2 m away, right across the picture
        off = []
        for z in (1200.0, 2000.0):
            q = np.array([[x, 0, z] for x in np.linspace(-0.3, 0.3, 9) * z])
            y = (D - q[:, 0] * N[0] - q[:, 2] * N[2]) / N[1]
            u = cv2.projectPoints(np.c_[q[:, 0], y, q[:, 2]], np.zeros(3), np.zeros(3), K, DIST)[0][:, 0]
            got = ranges(u, (n, d), K, DIST)
            assert len(got) == 9
            off.append(np.abs(got[:, 2] - z).max())
        q = np.array([0, 0, 1.0])
        sure = 1200**2 * np.sqrt(q @ cov @ q)
        print(f"noise {noise} px, board {mm} mm {deg} deg: off by {off[0]:.2f} mm at 1.2 m, {off[1]:.2f} at 2 m; it expects {sure:.2f} at 1.2 m; baseline {d:.2f}")
        assert off[0] < worst and off[1] < worst * 3.5
        assert abs(abs(d) - 83) < 0.01 + worst / 4


def test_enough_keeps_the_plane():
    """Who will not go on after 25 lines gets the plane of these, and it is the laser's."""
    rng, now = np.random.default_rng(8), {}
    grid = np.array([[x * 45.0, y * 45.0, 0] for y in range(1, 10) for x in range(1, 8)], np.float32)

    def frames(limit):
        for _ in range(ENOUGH + 8):
            line, r, t = board_line(rng, 0.2, 0.0, 0.0)
            now.update(line=line.astype(np.float32), corners=cv2.projectPoints(grid, r, t, K, DIST)[0][:, 0].astype(np.float32))
            h = np.zeros(78, np.float32)
            a, e = r.T, strobed.H["euler"]
            h[strobed.H["distance"]], h[e:e + 3] = t[2], np.degrees([np.arctan2(a[2, 1], a[2, 2]), -np.arcsin(a[2, 0]), np.arctan2(a[1, 0], a[0, 0])])
            yield h
        raise strobed.Stop("next")

    with tempfile.TemporaryDirectory() as d:
        at = Path(d)
        (at / "engine.json").write_text(json.dumps({"board": {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}}))
        (at / "live_intrinsics.json").write_text(json.dumps({"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "dist": DIST.tolist(), "width": 1920, "height": 1440}))
        a = Namespace(phone="", strobe="", config=str(at / "engine.json"), out=str(at / "out"), calibrations=d, iso=None, voice=False, led_us=1, laser_us=1, auto_flash=False, two_flashes=None, boardless=True)
        with mock.patch.object(strobed.Eyes, "start"), mock.patch.object(strobed.Bench, "start"), mock.patch.object(strobed.Voice, "start"), mock.patch.object(strobed.Guide, "agree"), mock.patch("time.sleep"):
            g = Room(a)
            g.frames = frames

            def start(*_):
                g.run = mock.Mock()
                return 5.0, True

            g.start = start
            g.layer = lambda kind: now["corners"] if kind == 1 else now["line"] if kind == 9 else np.zeros((0, 2), np.float32)
            g.numbered = lambda h, corners: (grid, corners)
            g.laser()
        j = json.loads((at / "laser_plane.json").read_text())
    n, dist = np.array(j["n"]), j["d"]
    if n @ N * dist * D < 0 or dist * D < 0:
        n, dist = -n, -dist
    assert np.degrees(np.arccos(np.clip(n @ N, -1, 1))) < 0.3 and abs(dist - D) < 3, (n, dist)


def test_broken_off_the_engines_plane_is_not_kept():
    """The engine writes a plane of its own beside the calibrations as soon as it has one."""
    with tempfile.TemporaryDirectory() as d:
        file = Path(d, "laser_plane.json")

        class Broken(Room):
            def __init__(self):
                self.a, self.run = Namespace(calibrations=d), None

            def plane(self):
                file.write_text("the engine's")
                raise strobed.Stop("home")

        for before in (None, "yesterday's"):
            file.write_text(before) if before else file.unlink(missing_ok=True)
            try:
                Broken().laser()
                raise AssertionError("it went on")
            except strobed.Stop:
                pass
            assert (file.read_text() if file.is_file() else None) == before


def lit(light, near=1.0, far_away=0.0, lamp=False, z=1.0, line=True):
    """A picture as a flash leaves it, `light` times as much as makes a pale thing a metre away as bright as it should be: a pattern of pale and
    dark in the part `near` of its width, z m away, `far_away` as much light on the rest; the laser's line across all of it; and its points."""
    x = np.full((540, 720), far_away, np.float32)
    w = int(720 * near)
    a = (720 - w) // 2
    tiles = np.indices((540, w)).sum(0) // 40 % 2
    x[:, a:a + w] = np.where(tiles, 1.0, 0.15) / z**2
    y = 255 * np.clip(x * light * (NEAR / 255) ** 2.2, 0, 1) ** (1 / 2.2)
    if lamp:
        y[20:60, 20:60] = 255
    p = np.repeat(y[..., None], 3, 2).astype(np.uint8)
    at = np.c_[np.arange(a, a + w), np.full(w, 270)] if line else np.zeros((0, 2))
    p[268:273, at[:, 0].astype(int)] = 255
    return p, at.astype(np.float32)


def test_how_bright_what_is_near_is():
    for picture in (dict(), dict(near=0.25), dict(near=0.25, lamp=True), dict(near=0.5, far_away=0.02), dict(line=False)):
        level, white = bright(*lit(1.0, **picture))
        assert abs(level - NEAR) < 3 and white < 0.03, (picture, level, white)
    assert bright(*lit(1.0, near=0.1, line=False))[0] > 0.9 * NEAR          # a lamp post in the night, the line beside it
    assert bright(*lit(9.0))[1] > 0.4 and bright(*lit(0.0))[0] < 5


def test_the_iso_that_is_found():
    """From any ISO in a few steps to the one that is right, and no further than the camera goes."""
    for right in (100, 177, 900, 3200):
        for iso in (100, 177, 3200):
            for picture in (dict(), dict(near=0.25, lamp=True), dict(z=1.4), dict(z=0.7)):
                at, steps = iso, 0
                while steps < 5:
                    level, white = bright(*lit(at / right, **picture))
                    want = exposed(at, level, white, 1000 * picture.get("z", 1.0))
                    if max(want / at, at / want) < 1.35:
                        break
                    at, steps = float(np.clip(want, *ISOS)), steps + 1
                assert steps <= 4 and 1 / 1.45 < at / right < 1.45, (right, iso, picture, at, steps)
    assert exposed(400, NEAR, 0.0, np.nan) == 400 and exposed(400, 250, 0.5, 1000) == 400 / 3 and exposed(400, 5, 0.0, 1000) == 1600


def test_a_walk_led_by_itself_is_as_it_was():
    """What the scan tool does otherwise without a board is left to it."""
    g = Room.__new__(Room)
    g.run, dark = None, np.zeros((135, 180), np.float32)
    dark[:50] = 200
    assert g.level(dark) == 0 and g.HAND == 1.6 and not g.walks() and g.expose() is None and g.amiss(None, 0) is None and g.aloud("Slow down", "x") == "Slow down"


if __name__ == "__main__":
    test_plane()
    test_how_bright_what_is_near_is()
    test_the_iso_that_is_found()
    test_a_walk_led_by_itself_is_as_it_was()
    test_enough_keeps_the_plane()
    test_broken_off_the_engines_plane_is_not_kept()
