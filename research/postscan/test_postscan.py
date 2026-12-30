"""The parts on exactly known data: python research/postscan/test_postscan.py (some 40 s; needs no capture, no graphics card)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import open3d as o3d
import torch

import board
import camera
import cloud
import curve
import exposure
import gaps
import join
import laser
import mesh
import pair
import passport
import sofar
import stages
import synth_flash
import texture
import thin
import views
import without
from capture import Capture
from shared.charuco import Board

CAM = np.array([1081.0, 1079, 744, 545, 0.2, -0.9, 3e-4, -2e-4, 1.1])


def around(n, far=300, seed=0):
    """n cameras on a dome that look at the middle of the board, world to camera."""
    rng = np.random.default_rng(seed)
    R, t = [], []
    for a, u in zip(np.linspace(0, 4 * np.pi, n), rng.uniform(0.6, 1.4, n)):
        c = np.array([180, 225, 0]) + far * np.array([np.cos(a) * np.cos(u), np.sin(a) * np.cos(u), np.sin(u)])
        z = np.array([180, 225, 0]) + rng.normal(0, 25, 3) * [1, 1, 0] - c
        z /= np.linalg.norm(z)
        x = np.cross(z, [0.1, 0, 1])
        x /= np.linalg.norm(x)
        R.append(np.stack([x, np.cross(z, x), z]))
        t.append(-R[-1] @ c)
    return np.stack(R), np.stack(t)


def angle(A, B):
    return np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1)))


class Camera(unittest.TestCase):
    def test_grouped_median(self):
        k, m, n = camera.grouped_median(np.array([3, 1, 3, 3, 1, 7]), np.array([5.0, 1, 9, 7, 2, 4]), least=2)
        self.assertEqual((k.tolist(), m.tolist(), n.tolist()), ([1, 3], [1.5, 7.0], [2, 3]))


class Films(unittest.TestCase):
    def film(self, d, first, fx=1000.0, plane=None, tracked=False, flash=()):
        """A capture of 12 frames, the scan from the third to the tenth, every other lit by the laser. `flash`: how long each flash was, in turn, ns."""
        d.mkdir()
        (d / "calibration").mkdir()
        (d / "calibration" / "live_intrinsics.json").write_text(json.dumps({"fx": fx, "fy": fx, "cx": 720, "cy": 540, "dist": [0.0], "width": 1440, "height": 1080}))
        if plane:
            (d / "calibration" / "laser_plane.json").write_text(json.dumps({"n": plane, "d": 80}))
        ts = [first + i * 33 for i in range(12)]
        log = [{"k": "open", "config": {"board": {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}}}]
        for i, t in enumerate(ts):
            log.append({"k": "frame", "ts_ns": t, "meta": {"flash_at_ns": t, "laser": i % 2 == 0, **({"flash_ns": flash[i % len(flash)]} if flash else {})}})
            log += [{"k": "cmd", "name": {2: "SCAN_START", 10: "SCAN_STOP"}[i]}] if i in (2, 10) else []
        (d / "engine.jsonl").write_text("\n".join(map(json.dumps, log)))
        (d / "video_0001.mp4").touch()
        (d / "video_0001.json").write_text(json.dumps({"frames": [{"ts_ns": t} for t in ts]}))
        if tracked:
            Path(f"{d}.engine").mkdir()
            (Path(f"{d}.engine") / "boardless.jsonl").write_text("{}")
        return d

    def test_two_scans_that_go_on_with_each_other_are_one(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            a, b, c = self.film(t / "a", 1000), self.film(t / "b", 9000, plane=[0, 1, 0], tracked=True), self.film(t / "c", 20000, fx=1010.0)
            one, both = Capture(a), Capture([a, b])
            self.assertEqual((len(one), one.told, one.plane0), (9, [], None))
            self.assertEqual((len(both), np.bincount(both.film).tolist(), len(both.told)), (18, [9, 9], 1))
            self.assertTrue((np.diff(both.ts) > 0).all() and both.plane0 is not None)
            self.assertNotEqual(one.what, both.what)
            with self.assertRaises(SystemExit):
                Capture([a, c])
            log = (b / "engine.jsonl").read_text().replace("flash_at_ns", "flash_unknown")
            (b / "engine.jsonl").write_text(log)
            self.assertEqual(len(Capture([a, b])), 9)           # the flash was not caught in it: left out
            with self.assertRaises(SystemExit):
                Capture(b)


    def test_each_frame_knows_how_long_its_flash_was(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            a, b = self.film(t / "a", 1000, flash=(150_000, 600_000)), self.film(t / "b", 9000)
            self.assertEqual(Capture(a).flash_ms().tolist(), [0.15, 0.6] * 4 + [0.15])
            both = Capture([a, b]).flash_ms()                       # the second is from before it was written down
            self.assertEqual((both[:9].tolist(), np.isnan(both[9:]).all()), ([0.15, 0.6] * 4 + [0.15], True))

    def two(self, d, rig=True, **k):
        """A pair of such films: b's clock is another, its fifth frame is of a flash nobody knows, a's sixth is lost."""
        d.mkdir()
        turn = camera.rotation(np.radians([[-24.0, 0, 0]]))[0]
        told = {"schema": "easyscanner.pair.v1", "b_in_a": {"r": turn.tolist(), "t_mm": [0, -176, 37]}, "sure": {"turn_deg": 0.01, "shift_mm": 0.05},
                "laser": {"n": [0, -0.978, 0.208], "d": 90}, "a": {"width": 1440, "height": 1080, "fx": 1000.0}, "b": {"width": 1440, "height": 1080, "fx": 1100.0}}
        (d / "pair.json").write_text(json.dumps({"schema": "easyscanner.pair_capture.v1", "eyes": [{"eye": e, "capture": e, "engine": f"{e}.engine"} for e in "ab"], "rig": told if rig else None}))
        self.film(d / "a", 1000, fx=1000.0, tracked=True), self.film(d / "b", 777000, fx=1100.0, **k)
        lines = [{"k": "flash", "eye": e, "ts_ns": first + i * 33, "n": i - 3, "t_ns": 1000 + i * 33} for i in range(12) for e, first, lost in (("a", 1000, 5), ("b", 777000, 4)) if i != lost]
        (d / "pair.jsonl").write_text("\n".join(map(json.dumps, [{"k": "strobe", "overlap_ms": 20}, *lines])))
        return d

    def test_of_a_pair_each_frame_has_its_flash_and_each_phone_its_curve(self):
        with tempfile.TemporaryDirectory() as t:
            t = self.two(Path(t) / "p", flash=(150_000, 600_000))       # written down for b alone
            c = Capture(t)
            ms, i = c.flash_ms(), (c.own - 777000) // 33
            self.assertTrue(np.isnan(ms[c.phone == 0]).all())
            self.assertEqual(ms[c.phone == 1].tolist(), np.where(i % 2, 0.6, 0.15)[c.phone == 1].tolist())
            (t / "b" / "calibration" / exposure.NAME).write_text("{}")
            self.assertEqual([exposure.found(c, k) for k in (0, 1)], [None, t / "b" / "calibration" / exposure.NAME])
            ends = [exposure.film_ends(SimpleNamespace(phone=c.phone, each=lambda work, frames: [np.eye(256)[60 + 9 * int(c.phone[k])] for k in frames]), k) for k in (0, 1, 2)]
            self.assertEqual(ends, [(0.0, 1.0)] * 3)                    # also of a phone that gave no frame

    def test_a_pair_is_one_scan_of_two_phones(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            c = Capture(self.two(t / "p"))
            self.assertEqual((len(c), np.bincount(c.phone).tolist(), c.lens[:, 0].tolist()), (18, [9, 9], [1000.0, 1100.0]))
            both = [c.phone[c.flash == f].tolist() for f in dict.fromkeys(c.flash.tolist())]
            self.assertEqual(sorted(both), [[0], [0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [1], [1]])
            self.assertTrue((c.own - c.ts == np.where(c.phone == 1, 776000, 0)).all())              # also of the one nobody knows
            self.assertEqual((len(c.told), c.told_by), (1, [0]))
            X = np.array([10.0, 0, 200])
            X[1] = (90 - c.planes[0][[0, 2]] @ X[[0, 2]]) / c.planes[0][1]                          # on the sheet of light, in a's frame
            self.assertLess(abs(c.planes[1][:3] @ ((X - c.rig.t) @ c.rig.r) - c.planes[1][3]), 1e-9)
            few = Capture(t / "p", most=9)                                                          # what one flash lit stays together
            self.assertEqual([few.own[few.flash == f].tolist() for f in dict.fromkeys(few.flash.tolist())], [c.own[c.flash == f].tolist() for f in dict.fromkeys(c.flash.tolist())][::3])
            alone = Capture([t / "p", self.film(t / "later", 90000, fx=1100.0)])                    # b went on alone
            self.assertEqual((np.bincount(alone.phone).tolist(), len(alone.lens)), ([9, 18], 2))
            with self.assertRaises(SystemExit):
                Capture([t / "p", self.film(t / "third", 95000, fx=1200.0)])                        # a phone that is neither
            self.assertIsNone(Capture(self.two(t / "none", rig=False)).rig)


class Two(unittest.TestCase):
    """Two phones on one mount over a bent board: the corners each finds, a rig told a little wrong."""

    @classmethod
    def setUpClass(cls):
        cls.layout = pair.charuco.Board(8, 10, 45.0, 33.3, 5)
        cls.X0 = cls.layout.drawn()
        cls.X = cls.X0 + np.c_[np.zeros((len(cls.X0), 2)), 1.5 * np.sin(cls.X0[:, 0] / 70) * np.cos(cls.X0[:, 1] / 90)]
        cls.lens = np.stack([CAM, CAM + [40, 41, -30, 6, -0.02, 0.05, 0, 0, 0]])
        cls.rig = pair.Rig(camera.rotation(np.radians([[-24.0, 1, -0.5]]))[0], [1.0, -176, 37])
        cls.near = pair.Rig(camera.rotation(np.radians([[0.01, -0.01, 0.005]]))[0] @ cls.rig.r, cls.rig.t + [0.04, -0.05, 0.03], np.radians(0.01), 0.05)
        n = 120
        R, t = around(n, 330)
        # a quarter turn about the view, for the other phone stands along the picture's y; and from the middle of the two to a
        q = camera.rotation(np.radians([[-12.0, 0, 0]]))[0] @ camera.rotation(np.array([[0, 0, np.pi / 2]]))[0]
        cls.R, cls.t = q @ R @ np.diag([1.0, -1, -1]), (t + R @ [0, 450.0, 0]) @ q.T + [0, -88.0, 0]  # from the print's frame, z into it
        cls.flash, cls.phone = np.repeat(np.arange(n), 2), np.tile([0, 1], n)
        cls.Rk, cls.tk = cls.rig.camera(cls.phone, np.repeat(cls.R, 2, 0), np.repeat(cls.t, 2, 0))

    def seen(self, many=lambda flash, phone: 26, noise=0.12):
        rng, out = np.random.default_rng(1), []
        for f, k, R, t in zip(self.flash, self.phone, self.Rk, self.tk):
            uv = camera.project(self.X @ R.T + t, self.lens[k])
            i = np.where(((uv > 8) & (uv < [1431, 1071])).all(1))[0]
            i = np.sort(rng.permutation(i)[:many(f, k)])
            out.append((i, uv[i] + rng.normal(0, noise, (len(i), 2)), 0.1) if len(i) >= 4 else None)
        return out

    def solve(self, found, rig="near", flash=None):
        cap, r = mock.MagicMock(board=self.layout, board_size=self.layout.size, lens=self.lens, phone=self.phone, flash=self.flash if flash is None else flash,
                                rig=self.near if rig == "near" else rig), {}
        cap.__len__.return_value = len(self.phone)
        return board.solve(cap, found, r), r

    def off(self, p):
        """How far each pose puts the middle of the board from where it is in that camera, mm."""
        mid = np.array([180.0, 225, 0])  # the same place in the print's frame and in the engine's
        return np.linalg.norm(p.R @ mid + p.t - self.Rk[p.frame] @ mid - self.tk[p.frame], axis=1)

    def test_what_one_of_them_sees_places_both(self):
        found = self.seen(lambda f, k: 0 if f % 3 == k else 26)  # the board is in one's picture only, two flashes of three
        p, r = self.solve(found)
        self.assertEqual((len(p.frame), p.solid().all()), (240, True))
        self.assertLess(np.percentile(self.off(p), 95), 0.35)
        self.assertLess(np.degrees(np.linalg.norm(pair.log(p.placed().r @ self.rig.r.T))), 0.01)
        self.assertLess(np.linalg.norm(p.placed().t - self.rig.t), 0.1)
        self.assertEqual((p.own == 0).sum(), 80)

    def test_the_mount_is_found_without_a_calibration_and_not_without_a_flash_both_saw(self):
        p, _ = self.solve(self.seen(), None)
        self.assertLess(np.degrees(np.linalg.norm(pair.log(p.placed().r @ self.rig.r.T))), 0.01)
        with self.assertRaises(SystemExit):
            self.solve(self.seen(lambda f, k: 26 * (f % 2 == k)), None)

    def test_too_little_in_either_is_enough_in_both(self):
        found = self.seen(lambda f, k: 7 if f % 2 else 26)
        p, _ = self.solve(found)
        self.assertEqual(p.solid().sum(), 240)
        self.assertLess(np.percentile(self.off(p), 95), 0.5)

    def test_a_flash_given_a_wrong_number_is_two(self):
        flash = self.flash.copy()
        late = np.arange(21, 240, 40)  # b's frames, each taken for the one before it and that for it
        flash[late], flash[late - 2] = self.flash[late - 2], self.flash[late]
        p, r = self.solve(self.seen(), flash=flash)
        self.assertEqual(r["flashes_that_were_two"], 2 * len(late))
        self.assertLess(np.percentile(self.off(p), 99), 0.5)


class Light(unittest.TestCase):
    """The flash's length, the camera's curve, and what a pixel is worth."""

    def test_the_curve_and_back(self):
        x = torch.linspace(0, 1, 256)[:, None].expand(-1, 3)
        bent = exposure.Curve(synth_flash.TRUE, (16 / 255, 235 / 255))
        for c in (exposure.Curve(), bent):
            self.assertLess(float((c.value(c.light(x)) - x.clamp(c.black, c.white)).abs().max()), 2e-3)
        self.assertEqual((float(bent.light(x)[16].max()), float(bent.light(x)[235].min())), (0, 1))
        self.assertTrue(torch.equal(exposure.Curve().light(x), exposure.linear(x)))
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / exposure.NAME
            f.write_text(json.dumps({"light": bent.table.tolist(), "ends": [bent.black, bent.white]}))
            c = exposure.Curve.load(f)
            self.assertTrue(np.allclose(c.table, bent.table) and (c.black, c.white) == (bent.black, bent.white))

    def test_one_channel_burnt_spoils_the_pixel(self):
        e = exposure.Exposure([0.15, 0.6])
        x = torch.full((1, 3, 20, 20), 0.5)
        x[0, 0, 10, 10] = 1.0
        s = e.sound(0, x)[0, 0]
        self.assertEqual((float(s[10, 10]), float(s[10, 12]), float(s[10, 14])), (0, 0, 1))
        w = e.worth(0, torch.tensor([0.02, 0.2, 0.7]).view(3, 1, 1, 1).expand(3, 3, 9, 9))[:, 0, 4, 4]
        self.assertTrue(w[0] < 0.1 * w[1] < 0.1 * w[2])

    def test_a_film_that_ends_at_235_burns_there(self):
        """The phone's: 16 to 235, though the file calls it the full range, and the codec rings a little beyond."""
        rng = np.random.default_rng(0)
        light = np.clip(rng.exponential(0.4, (200, 200, 1)), 0, 1).repeat(3, 2)
        for black, white in ((16, 235), (0, 255)):
            im = np.clip(black + (white - black) * light**0.45 + rng.normal(0, 1, light.shape), 0, 255).astype(np.uint8)
            at = exposure.ends(exposure.luma(im))
            self.assertEqual(at, (black / 255, white / 255))
            e = exposure.Exposure([0.3, 0.3], exposure.Curve(ends=at), True)
            burnt = e.sound(0, torch.tensor(np.full((1, 3, 9, 9), white / 255.0)))
            self.assertEqual((float(burnt.max()), e.report([im, im], at)["burnt_views"]), (0, 1))

    def test_one_length_is_as_it_was(self):
        e = exposure.Exposure([0.3, 0.3, np.nan])
        self.assertEqual((e.several, e.weigh, e.ms.tolist()), (False, False, [0.3] * 3))
        two = e + exposure.Exposure([1.5, 1.5])                     # another scan, another sensitivity
        self.assertEqual((two.several, two.weigh), (False, False))
        bent = exposure.Exposure([0.15, 0.6], exposure.Curve(synth_flash.TRUE)) + e  # each scan keeps the curve found in it
        self.assertEqual((bent.weigh, [c.of for c in bent.curves]), (True, ["camera"] * 2 + ["screen"] * 3))
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "exposure.npz"
            self.assertEqual(exposure.Exposure.load(f, 4).ms.tolist(), [1.0] * 4)  # a model from before there was any
            e.save(f)
            self.assertEqual((exposure.Exposure.load(f, 3).ms.tolist(), exposure.Exposure.load(f, 3).weigh), ([0.3] * 3, False))

    def test_a_short_and_a_long_flash_from_one_place_are_two_views(self):
        R, t = (np.repeat(a, 3, 0) for a in around(20, far=400))    # short, long, not known
        n, ms = len(R), np.resize([0.15, 0.6, np.nan], len(R))
        b = o3d.geometry.TriangleMesh.create_box(60, 40, 30)
        m = mesh.Mesh(np.asarray(b.vertices) - [30, 20, 0], np.asarray(b.triangles).astype(np.int64), np.zeros(8), np.eye(3), np.array([180.0, 225, 0]))
        poses = board.Poses(R=R, t=t, cam=CAM, corners=np.zeros((63, 3)), sharp=np.ones(n), rms=np.full(n, 0.3), seen=np.full(n, 40), frame=np.arange(n))
        cap = SimpleNamespace(sizes=[(1440, 1080)], flash_ms=lambda: ms)
        got = np.bincount(views.choose(cap, poses, m) % 3, minlength=3)
        self.assertEqual((got[0], got[2]), (got[1], 0))
        self.assertGreater(got[0], 12)
        cap.flash_ms = lambda: np.full(n, 0.3)                      # all alike: one of the three does
        self.assertEqual(len(views.choose(cap, poses, m)), got[0])

    def curve_of(self, *draw, ms=(0.15, 0.6), n=40, black=0, white=255, phone=0):
        """What curve.find makes of a film of the board alone, drawn by `draw`, of a pair by each phone's, the flash in turn as long as `ms`."""
        b = Board.of(synth_flash.synth.BOARD)
        sheet = np.pad(b.cv().generateImage((720, 900)), 60, constant_values=255).astype(np.float32) / 255
        rng, lens = np.random.default_rng(0), np.array([1081.0, 1079, 744, 545, 0, 0, 0, 0, 0])
        K, far = np.array([[1081.0, 0, 744], [0, 1079, 545], [0, 0, 1]]), 420 + 180 * np.sin(np.arange(n) * 0.35)

        def picture(k):
            k, by = divmod(k, len(draw))
            R = camera.rotation(np.array([[0.25 * np.sin(k / 5), 0.2 * np.cos(k / 7), 0.03 * k]]))[0]
            t = np.array([0, 0, far[k]]) - R @ [180.0, 225, 0]
            to = K @ np.c_[R[:, :2], t] @ np.array([[0.5, 0, -30], [0, 0.5, -30], [0, 0, 1]])
            im = cv2.warpPerspective(sheet, to, (1440, 1080), flags=cv2.INTER_AREA, borderValue=1.0)
            y, x = np.mgrid[:1080, :1440]
            z = 1 / np.linalg.solve(np.c_[R[:, :2], t], np.stack([(x - 744) / 1081, (y - 545) / 1079, np.ones(x.shape)]).reshape(3, -1))[2].reshape(1080, 1440)
            d = z * np.sqrt(((x - 744) / 1081) ** 2 + ((y - 545) / 1079) ** 2 + 1)
            light = (0.04 + 0.78 * im) * 2.4 * ms[k % len(ms)] * (300 / d) ** 2
            v = black + draw[by](np.clip(light, 0, 1)) * (white - black) + rng.normal(0, 1.5, light.shape)
            return np.repeat(np.clip(v + 0.5, 0, 255).astype(np.uint8)[..., None], 3, 2)
        of = np.tile(np.arange(len(draw)), n)
        cap = SimpleNamespace(folder="made up", board=b, board_size=b.size, lens=np.stack([lens] * len(draw)), phone=of, ts=np.repeat(np.arange(n) * 33_000_000, len(draw)) + of, flash_ms=lambda: np.repeat(np.resize(ms, n), len(draw)),
                              each=lambda work, frames, *a: [work(int(k), picture(int(k)), *a) for k in frames])
        r = {}
        return curve.find(cap, r, phone), r

    def test_the_cameras_curve_is_found_from_two_lengths(self):
        c, r = self.curve_of(synth_flash.phone, black=16, white=235)
        self.assertEqual((c.black, c.white), (16 / 255, 235 / 255))
        self.assertLess(r["kept_back_levels"], 0.6 * r["kept_back_levels_screen"])
        x = np.arange(25, 245)
        off = np.log(c.table[x, 1] / synth_flash.TRUE[x, 1])
        plain = np.log(exposure.Curve().table[x, 1] / synth_flash.TRUE[x, 1])
        self.assertLess(np.abs(off - np.median(off)).mean(), 0.4 * np.abs(plain - np.median(plain)).mean())

    def test_each_of_two_phones_has_a_curve_of_its_own(self):
        """b draws as a screen asks for: a's curve comes out as if a were alone, and b's is no better than a screen's."""
        screen = lambda x: np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
        (a, r), (b, _) = (self.curve_of(synth_flash.phone, screen, n=24, phone=k) for k in (0, 1))
        x = np.arange(25, 245)
        far = lambda c, true: (lambda e: np.abs(e - np.median(e)).mean())(np.log(c.table[x, 1] / true[x, 1]))
        self.assertLess(r["kept_back_levels"], 0.6 * r["kept_back_levels_screen"])
        self.assertLess(far(a, synth_flash.TRUE), 0.4 * far(exposure.Curve(), synth_flash.TRUE))
        self.assertLess(far(b or exposure.Curve(), exposure.Curve().table), 0.03)

    def test_what_is_kept_of_two_phones_is_each_ones(self):
        bent = exposure.Curve(synth_flash.TRUE, (16 / 255, 235 / 255))
        e = exposure.Exposure([0.15, 0.15, 0.6, 0.6], [bent, None] * 2)
        with tempfile.TemporaryDirectory() as t:
            e.save(Path(t) / "exposure.npz")
            e = exposure.Exposure.load(Path(t) / "exposure.npz", 4)
        self.assertEqual(([(c.of, c.white) for c in e.curves], e.weigh), ([("camera", 235 / 255), ("screen", 1.0)] * 2, True))
        self.assertTrue(np.allclose(e.curves[2].table, bent.table))
        r = e.report([np.zeros((8, 8, 3), np.uint8)] * 4, [(16 / 255, 235 / 255), (0.0, 1.0)] * 2)
        self.assertEqual((r["curve"], r["black_white"], r["burnt_views"]), (["camera", "screen"], [[16, 235], [0, 255]], 0))

    def test_a_film_of_one_length_has_no_curve_in_it(self):
        with self.assertRaises(ValueError):
            self.curve_of(synth_flash.phone, ms=(0.3,))

    def test_white_and_black_come_each_from_the_flash_that_shows_them(self):
        """A sheet, half white and half black, looked at by six views under a short and a long flash in turn; the third is under a short one."""
        n = 24
        g = np.stack(np.meshgrid(np.linspace(-30, 30, n), np.linspace(-20, 20, n), indexing="ij"), -1).reshape(-1, 2)
        i = np.arange(n * n).reshape(n, n)
        F = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
        m = mesh.Mesh(np.c_[g, np.zeros(n * n)], F, np.zeros(n * n), np.eye(3), np.zeros(3))
        uv = (m.V[m.F][..., :2] + [30, 20]) / [60, 40] * 0.9 + 0.05
        w, h = 320, 240
        K = np.array([[400.0, 0, 160], [0, 400, 120], [0, 0, 1]])
        R = np.repeat(np.diag([1.0, -1, -1])[None], 6, 0)
        t = np.c_[np.linspace(-5, 5, 6), np.zeros(6), np.linspace(280, 320, 6)]
        lamp, true = texture.Lamp([20, 10, 0, 0.1, 0.02, np.log(4.0), 0, 0]), np.array([0.04, 0.85])
        ms = np.array([0.15, 0.6] * 3)
        rng, pictures = np.random.default_rng(0), []
        for k in range(6):
            x, y = np.meshgrid(np.arange(w), np.arange(h))
            X = np.stack([(x - 160) / 400, (y - 120) / 400, np.ones(x.shape)], -1) * t[k, 2]
            c = true[((X[..., 0] - t[k, 0]) > 0).astype(int)]
            light = c * np.exp(lamp.lit(ms[k]).log_white(X, np.array([0, 0, -1.0]))) / texture.PAPER
            v = np.clip(np.interp(light, exposure.Curve().table[:, 0], np.arange(256)) + rng.normal(0, 1.5, light.shape), 0, 255)
            pictures.append(np.repeat(v.astype(np.uint8)[..., None], 3, 2))
        self.assertGreater(np.mean(pictures[1] == 255), 0.2)
        made = {}
        for how in ("told", "not told"):
            V = SimpleNamespace(R=R, t=t, K=np.repeat(K[None], 6, 0), C=-np.einsum("nji,nj->ni", R, t), size=(w, h), sharp=np.ones(6), pictures=pictures, masked=np.zeros((6, h, w), bool),
                                exposure=exposure.Exposure(ms if how == "told" else np.full(6, np.nan)))
            light = [(lamp.lit(x if how == "told" else 0.3), np.ones(3)) for x in ms]
            b = texture.Baker(m, uv, 256, V, light, torch.device("cpu"))
            T, side = b.average(range(6))[0].numpy()[:, 0], b.P[:, 0].numpy()
            made[how] = [np.median(T[side < -4]), np.median(T[side > 4])]
            if how == "told":
                r = {}
                texture.weigh(b, r)                                 # the third view had no say and is told by the rest
                self.assertTrue(r["by_exposure"] and r["kept_back_levels"] < 0.9 * r["kept_back_levels_all_alike"], r)
        self.assertLess(np.abs(made["told"] / true - 1).max(), 0.06)
        self.assertGreater(np.abs(made["not told"] / true - 1).max(), 0.25)


class Without(unittest.TestCase):
    """The tracker's poses on a map that lies off the board and drifts, in the frames the board gives none of."""

    def told(self, noise=0.05, slip=0.0, sway=0.0, moved=None, repeats=(), unsure=(), n=900, rig=None):
        """`repeats`: frames in which the tracker only repeats the board's pose; `unsure`: those it has no pose for; `sway`: mm its map goes to and fro by."""
        mid = np.array([180.0, 225, 0])
        rng = np.random.default_rng(3)
        R, t = around(n) if rig is None else rig.camera(np.ones(n), *around(n))  # of the other phone on the mount
        ts = 5_000_000_000 + np.arange(n, dtype=np.int64) * 33_333_333
        s = np.arange(n) / 30
        A = camera.rotation(np.c_[0.002 + 1e-4 * s, 0 * s, -0.003 + 0 * s])       # the map to the board
        b = np.c_[0.4 + 0.03 * s + sway * np.sin(2 * np.pi * s / 7), -0.3 + 0 * s, 0.2 + 0 * s] + mid - A @ mid + slip * rng.normal(size=(n, 3)).cumsum(0)
        # X_board = A X_map + b
        Rm, tm = R @ A, t + np.einsum("nij,nj->ni", R, b) + rng.normal(0, noise, (n, 3))
        repeats = np.isin(np.arange(n), repeats)
        Rm[repeats], tm[repeats] = R[repeats], t[repeats]
        turn = np.diag([1.0, -1, -1])
        Rt = Rm @ turn                                                              # as the tracker writes them
        tt = tm - Rt @ [0.0, 450, 0]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "boardless.jsonl"
            lines = [json.dumps({"ts_ns": int(v), "t_s": (int(v) - int(ts[0])) / 1e9, "pose": "board" if b else "map", "sure_mm": None if b else 0.1, "px": 0.5, "r": r.tolist(), "t": x.tolist()}) for i, (v, r, x, b) in enumerate(zip(ts, Rt, tt, repeats)) if i not in unsure]
            if moved:
                lines.insert(moved[1], json.dumps({"t_s": moved[1] / 30, "event": "the board was turned by hand", "since_ns": int(ts[moved[0]])}))
            f.write_text("\n".join(lines))
            return ts, R, t, without.Told([f], 450.0)

    def fill(self, gone, **k):
        ts, R, t, told = self.told(**k)
        seen = np.where(~gone)[0]
        r = {}
        got = without.fill(SimpleNamespace(ts=ts), told, seen, R[seen], t[seen], np.ones(len(seen), bool), np.array([180.0, 225, 0]), r)
        return got, R, t, r

    def test_frames_without_the_board_stand_where_the_camera_was(self):
        gone = np.zeros(900, bool)
        gone[200:290] = gone[500:620] = gone[850:] = True       # the last with no board after it
        (f, Rn, tn, _), R, t, r = self.fill(gone)
        self.assertEqual(f.tolist(), np.where(gone)[0].tolist())
        off = np.linalg.norm(camera.centres(Rn, tn) - camera.centres(R[f], t[f]), axis=1)
        self.assertLess(np.percentile(off, 95), 0.35)
        self.assertLess(r["without_board_kept_back_mm"][0], 0.3)

    def test_a_long_gap_is_judged_as_long_though_the_tracker_was_unsure_in_between(self):
        gone = np.zeros(1800, bool)
        gone[600:1200] = True
        for unsure in ((), range(610, 1200, 40)):
            (f, *_), _, _, r = self.fill(gone, n=1800, sway=12.0, unsure=unsure)
            self.assertAlmostEqual(r["without_board_longest_s"], 20, delta=0.5)
            self.assertEqual((len(f), r["without_board_kept_back_mm"][0] > 1), (0, True))       # its map goes to and fro by 12 mm

    def test_a_part_of_the_way_begun_anew_counts_once_it_is_laid(self):
        n = 90
        ts, R, t, whole = self.told(n=n)
        A, b = camera.rotation(np.array([[0.05, -0.02, 0.3]]))[0], np.array([40.0, -25, 7])   # X_map = A X_part + b
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "boardless.jsonl"

            def said(*events):
                lines = []
                for i, v in enumerate(ts):
                    lines += [json.dumps({"t_s": i / 30, **e}) for at, e in events if at == i]
                    r, x, px = whole.at[int(v)]
                    r, x, part = np.array(r), np.array(x), 1 if 30 <= i < 50 else 2
                    o = {"pose": "map", "r": r.tolist(), "t": x.tolist()} if i < 30 or i >= 70 else {"pose": "apart", "part": part, "r": (r @ A).tolist(), "t": (x + r @ b).tolist()}
                    lines.append(json.dumps({"ts_ns": int(v), "t_s": i / 30, "sure_mm": 0.1 if i != 40 else 3.0, "px": px, **o}))
                f.write_text("\n".join(lines))
                return without.Told([f], 450.0)

            joined = {"event": "joined", "part": 1, "r": A.tolist(), "t": b.tolist()}
            told = said((60, joined))
            want = [i for i in range(n) if (i < 50 or i >= 70) and i != 40]                     # the second part never was
            self.assertEqual(sorted(told.at), [int(ts[i]) for i in want])
            has, Rw, tw, _ = told.poses(ts)
            _, R0, t0, _ = whole.poses(ts[has])
            self.assertLess(np.abs(Rw - R0).max() + np.abs(tw - t0).max(), 1e-8)
            # the map was begun anew before: the tracker counts its parts from one again, and this is another
            told = said((55, {"event": "the parts not joined are given up", "parts": [1]}), (60, joined))
            self.assertEqual(sorted(told.at), [int(ts[i]) for i in want if not 30 <= i < 50])

    def test_the_board_is_seen_for_the_first_seconds_only(self):
        gone = np.arange(1800) > 600                            # 20 s with it, 40 without
        (f, Rn, tn, _), R, t, r = self.fill(gone, n=1800, repeats=range(300))
        self.assertEqual(len(f), gone.sum(), r)
        off = np.linalg.norm(camera.centres(Rn, tn) - camera.centres(R[f], t[f]), axis=1)
        self.assertLess(np.median(off), 1.0)                    # it drifts by 0.03 mm a second and nothing tells
        self.assertLess(r["without_board_kept_back_s"], r["without_board_longest_s"])

    def test_poses_that_only_repeat_the_boards_do_not_speak_for_the_tracker(self):
        gone = (np.arange(1350) > 600) & (np.arange(1350) % 240 < 150)
        got, *_, r = self.fill(gone, n=1350, repeats=range(600), sway=2.0)
        self.assertEqual(len(got[0]), 0, r)
        self.assertGreater(r["without_board_kept_back_mm"][1], without.WORST)
        gone = np.arange(900) > 600
        got, *_, r = self.fill(gone, repeats=range(600))        # it was never on its own while the board was seen
        self.assertEqual(len(got[0]), 0)
        self.assertIn("too few", r["without_board_why"])

    def test_a_glimpse_of_the_board_after_it_was_moved_does_not_count(self):
        """Seen for three frames, moved, seen again: from the move to the event the map is of where it was."""
        gone = np.zeros(900, bool)
        gone[300:390] = gone[393:420] = True
        ts, R, t, told = self.told(moved=(392, 435))
        seen = np.where(~gone)[0]
        Rb, tb = R[seen].copy(), t[seen].copy()
        late = seen > 392
        tb[late] += np.einsum("nij,j->ni", Rb[late], [30.0, 0, 0])
        r = {}
        f, Rn, tn, _ = without.fill(SimpleNamespace(ts=ts), told, seen, Rb, tb, np.ones(len(seen), bool), np.array([180.0, 225, 0]), r)
        first = f < 393
        off = np.linalg.norm(camera.centres(Rn, tn) - camera.centres(R[f], t[f]), axis=1)
        self.assertTrue(first.sum() == 90 and np.max(off[first]) < 0.5, (first.sum(), r))

    def test_a_tracker_that_wanders_is_not_taken(self):
        gone = np.zeros(900, bool)
        gone[300:420] = True
        got, *_, r = self.fill(gone, slip=0.3)
        self.assertEqual((len(got[0]), r["without_board"]), (0, 0))
        self.assertGreater(r["without_board_kept_back_mm"][0], without.GOOD)

    def test_what_was_filmed_since_the_board_may_have_moved_is_left_out(self):
        gone = np.zeros(900, bool)
        gone[300:420] = True
        (f, *_), _, _, r = self.fill(gone, moved=(340, 420))
        self.assertTrue(len(f) and f.max() <= 340, f)
        self.assertGreater(r["board_in_doubt"], 70)


    def test_of_two_trackers_a_flash_gets_one_pose_and_one_that_wanders_has_no_say(self):
        rig = pair.Rig(camera.rotation(np.radians([[-24.0, 0, 0]]))[0], [0, -176.0, 37])
        gone = np.zeros(900, bool)
        gone[200:290] = gone[500:620] = True
        ts, R, t, a = self.told()
        phone, flash = np.tile([0, 1], 900), np.repeat(np.arange(900), 2)
        R, t = rig.camera(phone, np.repeat(R, 2, 0), np.repeat(t, 2, 0))
        seen = np.where(~gone[flash])[0]
        p = board.Poses(frame=seen, R=R[seen], t=t[seen], phone=phone[seen], cam=np.stack([CAM, CAM]), rig=np.c_[rig.r, rig.t], corners=np.zeros((63, 3)), rms=np.full(len(seen), 0.2),
                        seen=np.full(len(seen), 30))
        cap = SimpleNamespace(own=np.repeat(ts, 2), phone=phone, flash=flash)
        off = {}
        for name, k in (("both", {}), ("wanders", {"slip": 0.3}), ("none", None)):
            b, r = None if k is None else self.told(rig=rig, **k)[3], {}
            f, Rn, tn, _ = without.fill_all(cap, [a, b], p, np.array([180.0, 225, 0]), r)
            self.assertEqual((f.tolist(), r["without_board"]), (np.where(gone[flash])[0].tolist(), 420), r)
            self.assertEqual(r["without_board_by_phone"].get("b"), {"both": 210, "wanders": 0, "none": None}[name])
            off[name] = np.median(np.linalg.norm(camera.centres(Rn, tn) - camera.centres(R[f], t[f]), axis=1))
        self.assertLess(off["both"], 0.2)
        self.assertLess(off["wanders"], 0.35)
        wanders = [self.told(slip=0.3)[3], self.told(rig=rig, slip=0.3)[3]]
        self.assertEqual([len(v) for v in without.fill_all(cap, wanders, p, np.array([180.0, 225, 0]), {})], [0, 0, 0, 0])
        other = np.where((phone == 1) & gone[flash])[0][:20]  # twenty flashes with a number that is another's: what their two frames say does not go together
        cap.flash = flash.copy()
        cap.flash[other] = flash[other + 40]
        cap.flash[other + 40] = flash[other]
        f, *_ = without.fill_all(cap, [a, self.told(rig=rig)[3]], p, np.array([180.0, 225, 0]), {})
        self.assertFalse(np.isin(f, other).any())


class Thing(unittest.TestCase):
    def test_what_reaches_in_from_beside_the_board_is_not_the_object(self):
        def slab(x, y, z, step=1.0):
            g = np.stack(np.meshgrid(np.arange(*x, step), np.arange(*y, step)), -1).reshape(-1, 2)
            return np.c_[g, np.full(len(g), float(z))]
        paper, seats, keyboard = slab((0, 360), (0, 450), 0), slab((150, 210), (200, 245), 25), slab((-20, -4), (0, 340), 15)
        P = np.concatenate([paper, seats, keyboard])
        P, seconds = np.tile(P, (4, 1)), np.repeat(np.arange(4), len(P))
        g = cloud.find_object(P, seconds, lambda xy: np.zeros(len(xy)), (360, 450), {})
        self.assertTrue(g.inside(seats).all())
        self.assertFalse(g.inside(keyboard).any())


class Laser(unittest.TestCase):
    def test_depth_on_the_sheet_lying_and_standing(self):
        for n, standing in ((np.array([0.37, -0.91, -0.17]), False), (np.array([-0.93, 0.2, -0.3]), True)):
            n = n / np.linalg.norm(n)
            P = np.random.default_rng(0).uniform([-60, -60, 200], [60, 60, 400], (200, 3))
            P -= ((P @ n) + 83)[:, None] * n / (n @ n)
            P = P[P[:, 2] > 50]
            z = laser.Sheet.of_plane(np.r_[n, -83], standing).depth(P / P[:, 2:])
            self.assertLess(np.abs(z - P[:, 2]).max(), 1e-6)

    def test_one_sheet_from_two_places(self):
        """The line on a flat board as two phones see it, the plane told 0.6 mm off: found again, by both."""
        rng, n, H = np.random.default_rng(0), 60, 1080
        rig = pair.Rig(camera.rotation(np.radians([[-24.0, 0, 0]]))[0], [0, -176.0, 37])
        R, t = around(n)
        q = camera.rotation(np.radians([[-12.0, 0, 0]]))[0]
        phone, cams = np.tile([0, 1], n), np.stack([CAM, CAM + [30, 30, -20, 5, 0, 0, 0, 0, 0]])
        R, t = rig.camera(phone, np.repeat(q @ R, 2, 0), np.repeat(t @ q.T + [0, -88.0, 0], 2, 0))
        plane = np.r_[0.01, -0.978, 0.2087, 90.0]
        at = np.full((2 * n, 1440), np.nan, np.float32)
        for k in range(2 * n):
            own = rig.plane(phone[k], plane)
            up = R[k][:, 2]
            a, way = np.linalg.solve([own[:3], up, [1.0, 0, 0]], [own[3], up @ t[k], 0]), np.cross(own[:3], up)  # the line on the paper
            X = a + np.linspace(-400, 400, 9000)[:, None] * way
            X = X[X[:, 2] > 60]
            uv = camera.project(X, cams[phone[k]])
            uv = uv[((uv > 0) & (uv < [1439, H - 1])).all(1)]
            if len(uv) > 50:
                o = np.argsort(uv[:, 0])
                u = np.arange(np.ceil(uv[o[0], 0]), uv[o[-1], 0]).astype(int)
                at[k, u] = np.interp(u, uv[o, 0], uv[o, 1]) + rng.normal(0, 0.1, len(u))
        ok = np.isfinite(at)
        s = laser.Stripes(np.nan_to_num(at), ok * 50.0, ok * 0.0, ok * 2.0, False)
        poses = board.Poses(frame=np.arange(2 * n), R=R, t=t, phone=phone, cam=cams, rig=np.c_[rig.r, rig.t], corners=np.zeros((63, 3)), known=np.ones(63, bool), rms=np.full(2 * n, 0.2),
                            seen=np.full(2 * n, 30), sharp=np.ones(2 * n))
        r = {}
        got = laser.fit_sheet(SimpleNamespace(board_size=(360, 450), plane0=plane + [0, 0, 0, 0.6]), poses, s, lambda xy: np.zeros(len(xy)), r)
        self.assertEqual(r["sheet"], "fitted on the board")
        true = laser.Sheet.of_plane(plane, False, rig)
        self.assertLess(np.abs((got.each - true.each) * [[1000], [1000], [1]]).max(), 0.15)
        P = laser.Line(poses, s, got).points()
        for k in (0, 1):
            z = P[poses.phone[np.where(s.good())[0]] == k, 2]
            self.assertGreater(len(z), 5000)
            self.assertLess(abs(np.nanmedian(z)), 0.03)

    def test_the_line_is_found_on_a_thing_of_its_own_colour(self):
        im = np.full((400, 300, 3), 60, np.uint8)
        im[200:] = (60, 120, 60)
        for u in range(300):
            v = 0.3 * u + 150.4
            y = np.arange(400)
            im[:, u, 1] = np.clip(im[:, u, 1] + 90 * np.exp(-((y - v) ** 2) / 4), 0, 255)
        at, strength, _, _ = laser.line(im, "green", False, None)
        off = np.abs(at - (0.3 * np.arange(300) + 150.4))
        self.assertLess(np.percentile(off, 80), 0.1)
        self.assertLess(np.percentile(off, 95), 1.3)  # a few places where the line crosses the thing's edge are further off
        self.assertGreater(np.median(strength), 40)


def sampled(name="box", hide=None, noise=0.2, n=160000):
    """A body standing on a flat board as the laser would leave it: only what cameras on a dome really see. -> its own
    vertices and faces, the surface step's arrays, the ground. `hide(P, N)`: what the scan missed."""
    from synth import body
    V, F, _ = body(name)
    V = V - [0, 0, V[:, 2].min()] + [180, 225, 0]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_triangle_normals()
    o3d.utility.random.seed(0)
    pc = m.sample_points_uniformly(n, use_triangle_normal=True)
    rng = np.random.default_rng(0)
    paper = np.c_[rng.uniform([60, 100], [300, 350], (n // 3, 2)), np.zeros(n // 3)]
    P = np.concatenate([np.asarray(pc.points), paper])
    N = np.concatenate([np.asarray(pc.normals), np.tile([0, 0, 1.0], (len(paper), 1))])
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    eye = np.full_like(P, np.nan)
    for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
        u = rng.uniform(0.5, 1.4)
        c = np.array([180, 225, 0]) + 300 * np.array([np.cos(a) * np.cos(u), np.sin(a) * np.cos(u), np.sin(u)])
        d = c - P
        r = np.linalg.norm(d, axis=1, keepdims=True)
        sees = ((d * N).sum(1) / r[:, 0] > 0.2) & ~s.test_occlusions(o3d.core.Tensor(np.c_[P + N * 0.05, d / r].astype(np.float32))).numpy()
        eye[sees & (np.isnan(eye[:, 0]) | (rng.random(len(P)) < 0.3))] = c
    ok = np.isfinite(eye[:, 0])
    if hide is not None:
        ok &= ~hide(P, N) | (P[:, 2] == 0)
    P, N, eye = P[ok], N[ok], eye[ok]
    raw = P + rng.normal(0, noise, len(P))[:, None] * N
    view = eye - raw
    c, u, count, spread = cloud.surfels(raw, view / np.linalg.norm(view, axis=1, keepdims=True), 0.8, 0.6)
    body_ = (c[:, 2] > 1) & (count > 20)
    s = dict(P=c[body_], n=u[body_], count=count[body_], spread=spread[body_], raw=raw, eye=eye)
    return V, F, s, cloud.Ground(np.ones((200, 240), bool), (-20.0, -20.0), lambda xy: np.zeros(len(xy)))


class Surface(unittest.TestCase):
    def test_a_noisy_plane_with_a_step_keeps_its_step(self):
        rng = np.random.default_rng(0)
        P = np.c_[rng.uniform(0, 40, (120000, 2)), np.zeros(120000)]
        P[:, 2] = np.where(P[:, 0] > 20, 1.5, 0) + rng.normal(0, 0.3, len(P))
        c, n, count, _ = cloud.surfels(P, np.tile([0, 0, 1.0], (len(P), 1)), 0.6, 0.5)
        c, n = cloud.smooth(c, n, count)
        for x0, x1, z in ((3, 18, 0), (22, 37, 1.5)):
            q = c[(c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > 2) & (c[:, 1] < 38)]
            self.assertLess(abs(np.median(q[:, 2]) - z), 0.03)
            self.assertLess(np.std(q[:, 2]), 0.08)

    def test_a_box_has_its_size_and_is_closed(self):
        _, _, s, g = sampled()
        r = {}
        m = mesh.build(s, g, r)
        self.assertTrue(m.closed())
        self.assertLess(np.abs(np.array(r["size_mm"]) - [90.02, 60.05, 40.1]).max(), 0.6)
        self.assertLess(r["guessed_share"], 0.05)
        self.assertGreater(m.area[m.under].sum(), 4000)

    def test_a_surface_that_touches_itself_unrolls(self):
        def cube(at):
            m = o3d.geometry.TriangleMesh.create_box().translate(at)
            return np.asarray(m.vertices), np.asarray(m.triangles)
        for at in ((1, 1, 0), (1, 1, 1)):  # two cubes on one edge, on one corner
            (a, f), (b, g) = cube((0, 0, 0)), cube(at)
            V, i = np.unique(np.concatenate([a, b]), axis=0, return_inverse=True)
            F = i.ravel()[np.concatenate([f, g + len(a)])]
            F = np.concatenate([F, [[0, 1, 2], [0, 2, 1]]])
            v, h = mesh._split_touching(V, F)
            self.assertEqual((len(v), len(h)), (16, 24))
            m = mesh.Mesh(v, h, np.zeros(len(v)), np.eye(3), np.zeros(3))
            self.assertTrue(m.closed())
            self.assertAlmostEqual(m.volume(), 2.0)

    def test_a_small_ball(self):
        P = np.random.default_rng(0).normal(size=(1200, 3))
        P = P / np.linalg.norm(P, axis=1, keepdims=True) * 12.5 + [0, 0, 12.5]
        self.assertIsNone(mesh._flat(P[P[:, 2] > 1]))

    def test_a_joined_underside_keeps_its_footprint(self):
        """The points of the second scan on the underside lie at the height of the first one's paper."""
        _, _, s, g = sampled()
        x, y = np.random.default_rng(0).uniform([136, 196], [224, 254], (30000, 2)).T
        under = np.c_[x, y, np.zeros(30000)]
        s2 = dict(s, raw=np.concatenate([s["raw"], under]), eye=np.concatenate([s["eye"], under - [0, 0, 300]]),
                  whose=np.r_[np.zeros(len(s["raw"]), np.int8), np.ones(30000, np.int8)])
        r = {}
        m = mesh.build(s2, g, r, (under[::5], np.tile([0, 0, -1.0], (6000, 1))))
        self.assertTrue(m.closed())
        self.assertLess(abs(m.volume() / 216769 - 1), 0.03)
        self.assertLess(m.area[m.under].sum(), 500)

    def test_a_hollow_corner_is_not_filled(self):
        V, F, s, g = sampled("bracket")
        m = mesh.build(s, g, {})
        a = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        self.assertLess(abs(m.volume() / (np.einsum("ij,ij->i", a[0], np.cross(a[1], a[2])).sum() / 6) - 1), 0.03)

    def test_what_nobody_measured_is_marked(self):
        _, _, s, g = sampled(hide=lambda P, N: N[:, 0] > 0.5)
        r = {}
        m = mesh.build(s, g, r)
        end = (m.Fn[:, 0] > 0.7) & ~m.under
        self.assertGreater(m.area[end & m.unseen].sum() / m.area[end].sum(), 0.8)


class SoFar(unittest.TestCase):
    """The live points of a box whose one end the scan has not seen, half a millimetre off as live poses are."""

    def points(self, hide):
        _, _, s, _ = sampled(hide=hide, noise=0.4)
        n = len(s["raw"])
        return {"P": s["raw"].astype(np.float32), "eye": s["eye"].astype(np.float32), "seconds": np.random.default_rng(0).uniform(0, 60, n), "board": np.array([360.0, 450])}

    def test_it_sends_to_the_side_that_was_not_seen_and_nowhere_once_it_was(self):
        with tempfile.TemporaryDirectory() as d:
            job = stages.Job(d)
            r = sofar.look(self.points(lambda P, N: N[:, 0] > 0.5), job)
            z = dict(np.load(job.work / "mesh.npz"))
            at = np.array(r["stand"][0]["place_mm"]) @ z["R"] + z["o"]
            self.assertGreater(at[0] - 180, 150)
            self.assertTrue(22 < r["missed_cm2"] < 45, r)            # the end is 24 cm2; the edges about it are rounded into it
            red = np.load(job.work / "open.npy")
            self.assertGreater(np.median(red[:, 0]), 180 + 25)
            self.assertEqual(sofar.look(self.points(None), job)["stand"], [])

    def test_two_phones_look_past_what_hides_a_place_from_one_and_need_the_laser_between_them(self):
        """A place low on a wall, and a post that stands before it."""
        def look(x, y=60.0):
            m = o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh.create_box(16, 8, 200).translate((x - 8, y, 0)))
            s = o3d.t.geometry.RaycastingScene()
            s.add_triangles(m)
            return [bool(gaps.shown(s, np.array([[0, 0, 10.0]]), np.array([[0, 1.0, 0]]), np.array([0, 300.0, 100]), a)[0]) for a in (0, 180.0)]
        self.assertEqual(look(200), [True, True])
        self.assertEqual(look(18), [True, True])           # one of the two is behind the post
        self.assertEqual(look(0), [False, False])          # both see it and the laser does not reach it

    def test_too_little_is_said(self):
        z = self.points(None)
        paper = z["P"][:, 2] < 1
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            sofar.look({k: v[paper] if len(v) == len(paper) else v for k, v in z.items()}, stages.Job(d))


class Join(unittest.TestCase):
    def side(self, name):
        _, _, s, g = sampled(name)
        m = mesh.build(s, g, {})
        P, n = m.object_frame(s["P"]), s["n"] @ m.R.T
        p, u = join.spread_out(m, ~m.unseen)
        return SimpleNamespace(mesh=m, P=P, n=n, p=p, u=u, scene=m.scene(), known=~m.unseen, folder=None)

    def turned(self, a, R, t):
        """The side as if its body lay turned: the same measured surface in another frame."""
        m = mesh.Mesh(a.mesh.V @ R.T + t, a.mesh.F, a.mesh.guessed, np.eye(3), np.zeros(3))
        return SimpleNamespace(mesh=m, P=a.P @ R.T + t, n=a.n @ R.T, p=a.p @ R.T + t, u=a.u @ R.T, scene=m.scene(), known=a.known, folder=None)

    def test_a_turned_bracket_finds_its_place(self):
        a = self.side("bracket")
        R = camera.rotation(np.radians([[180.0, 0, 0]]))[0] @ camera.rotation(np.radians([[0, 0, 37.0]]))[0]
        b = self.turned(a, R, np.array([5, -3, 45.0]))
        r = {}
        join.colours = lambda side, P: np.full((len(P), 3), np.nan)
        Q, t = join.register(a, b, r)
        self.assertLess(angle(Q @ R, np.eye(3)), 0.3)
        self.assertLess(np.linalg.norm(Q @ np.array([5, -3, 45.0]) + t), 0.3)

    def test_the_second_scan_is_eased_onto_the_first(self):
        x, y = np.meshgrid(np.arange(0, 60, 0.8), np.arange(0, 30, 0.8))
        side = lambda ok, z: SimpleNamespace(P=np.c_[x[ok], y[ok], np.full(ok.sum(), z)], n=np.tile([0, 0, 1.0], (ok.sum(), 1)))
        a, b = side(x < 35, 0.0), side(x > 15, 0.4)
        P, much = join.ease(a, b, np.eye(3), np.zeros(3))
        self.assertAlmostEqual(much, 0.4, delta=0.08)
        self.assertLess(np.abs(P[b.P[:, 0] < 36, 2]).max(), 0.12)  # over the first, and where it ends
        self.assertGreater(P[b.P[:, 0] > 50, 2].min(), 0.35)  # far from it nothing is known, and nothing moved

    def test_a_thin_lip_both_scans_measured_stays(self):
        solid = np.zeros((60, 40, 40), bool)
        solid[5:30, 5:35, 5:35] = True
        solid[30:50, 5:35, 19:21] = True  # 1.4 mm thick, 14 long
        lo = np.array([10.0, 20, 30])
        lip = np.argwhere(solid[30:50]) * 0.7 + lo + [21, 0, 0]
        self.assertTrue(mesh._thin(solid, 0.7, {}, lo)[40, 20, 20])
        both = np.where(np.arange(len(lip)) % 2, 1, -1)[:, None] * [0, 0, 1.0]
        self.assertTrue(mesh._thin(solid, 0.7, {}, lo, (lip + 50, both))[40, 20, 20])
        self.assertTrue(mesh._thin(solid, 0.7, {}, lo, (lip, np.abs(both)))[40, 20, 20])  # seen from one side: it may be a wire
        self.assertFalse(mesh._thin(solid, 0.7, {}, lo, (lip, both)).any())

    def test_a_plain_box_is_refused(self):
        a = self.side("box")
        b = self.turned(a, camera.rotation(np.radians([[0, 0, 180.0]]))[0], np.zeros(3))
        join.colours = lambda side, P: np.zeros((len(P), 3))
        with self.assertRaises(SystemExit):
            join.register(a, b, {})


class Thin(unittest.TestCase):
    """A tray with walls of 1.5 mm and a floor of 2.2, scanned standing and turned over."""

    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = cls.side("tray"), cls.side("tray over")
        U, _, W = np.linalg.svd((cls.b.V - cls.b.V.mean(0)).T @ (cls.a.V - cls.a.V.mean(0)))
        cls.R = (U @ np.diag([1, 1, np.linalg.det(U @ W)]) @ W).T  # the truth: how the second lies on the first
        cls.t = cls.a.V.mean(0) - cls.R @ cls.b.V.mean(0)

    @staticmethod
    def side(name):
        V, F, s, g = sampled(name, n=300000)
        m = mesh.build(s, g, {})
        p, u = join.spread_out(m, ~m.unseen)
        return SimpleNamespace(s=s, mesh=m, P=m.object_frame(s["P"]), n=s["n"] @ m.R.T, V=m.object_frame(V), F=F, p=p, u=u, scene=m.scene(), known=~m.unseen, folder=None)

    def test_both_sides_of_a_wall_stay_where_they_are(self):
        rng = np.random.default_rng(0)
        n = 60000
        side = np.repeat([1, -1], n // 2)
        x, z = rng.uniform(0, 40, (2, n))
        P = np.c_[x, np.where(side > 0, 0, -1.0) + rng.normal(0, 0.2, n), z]
        view = np.c_[rng.normal(0, 0.4, n), side, rng.normal(0, 0.4, n)]
        c, u, _, _ = cloud.surfels(P, view / np.linalg.norm(view, axis=1, keepdims=True), 0.8, 0.6)
        ok = ((c[:, [0, 2]] > 3) & (c[:, [0, 2]] < 37)).all(1)
        for way, at in ((1, 0.0), (-1, -1.0)):
            y = c[ok & (u[:, 1] * way > 0.8), 1]
            self.assertGreater(len(y), 1000)
            self.assertLess(np.percentile(np.abs(y - at), 95), 0.1)

    def test_a_thin_tray_from_both_sides(self):
        join.colours = lambda side, P: np.full((len(P), 3), np.nan)
        r = {}
        R, t, is_thin = join.place(self.a, self.b, r)
        self.assertTrue(is_thin)
        self.assertLess(np.linalg.norm(self.b.V @ R.T + t - self.a.V, axis=1).max(), 0.35)
        self.assertTrue(1.35 < r["wall_mm"] < 2.35)
        m = thin.skin(self.a, self.b, R, t, r, wall=r["wall_mm"])
        self.assertLess(r["one_side_share"], 0.02)
        self.assertLess(r["open_edges_mm"], 60)
        true = mesh.Mesh(self.a.V, self.a.F, np.zeros(len(self.a.V)), np.eye(3), np.zeros(3))
        self.assertLess(abs(m.volume() / true.volume() - 1), 0.05)
        V = self.a.mesh.object_frame(m.V @ m.R + m.o)
        self.assertLess(np.percentile(true.scene().compute_distance(o3d.core.Tensor(V.astype(np.float32))).numpy(), 95), 0.4)

    def test_three_sheets_on_one_edge(self):
        """Nothing of the kind may reach the unrolling, which dies of it without a word."""
        V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0.5], [1, 1, 0], [1, -1, 0]], float)
        F = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 5, 2], [1, 3, 6]])
        with mock.patch.object(mesh, "_split_touching", lambda V, F: (V, F)):  # as if the sheets hung together elsewhere
            v, f = thin._sound(V, F)
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        self.assertEqual(f.tolist(), F[[0, 1, 3, 4]].tolist())
        self.assertLessEqual(np.unique(e, axis=0, return_counts=True)[1].max(), 2)

    def test_where_the_part_has_a_hole_the_whole_closes_it(self):
        x, y = (v.ravel() for v in np.meshgrid(np.arange(0, 40, 0.8), np.arange(0, 40, 0.8)))
        up = np.tile([0, 0, 1.0], (len(x), 1))
        inner = (np.hypot(x - 20, y - 20) > 4) & (x < 30)  # the inside was not seen in one place, and the part ends at 30
        own = thin.of_the_part(np.c_[x, y, 0 * x], up, np.c_[x, y, 0 * x - 1.2][inner], -up[inner])
        self.assertTrue(own[x < 28].all())
        self.assertFalse(own[x > 34].any())

    def test_a_solid_thing_is_not_thin(self):
        a = self.side("bracket")
        self.assertIsNone(thin.place(a, a, {}))
        self.assertIsNone(thin.place(a, a, {}, whole=True))

    def test_a_rim_that_was_not_measured_does_not_pull(self):
        """The tray's upper edge, on which it lay turned over, is missing in the first scan."""
        a = SimpleNamespace(**vars(self.a))
        low = a.P[:, 2] < a.V[:, 2].max() - 1.5
        a.P, a.n = a.P[low], a.n[low]
        R, t = thin.place(a, self.b, {})
        self.assertLess(np.linalg.norm(self.b.V @ R.T + t - a.V, axis=1).max(), 0.7)

    def test_half_a_scan_is_not_good(self):
        b = SimpleNamespace(**vars(self.b))
        half = b.P[:, 0] < 0
        b.P, b.n = b.P[half], b.n[half]
        r = {}
        thin.skin(self.a, b, self.R, self.t, r)
        self.assertGreater(r["one_side_share"], 0.1)
        r.update(turned_deg=180, wall_mm=1.5)
        self.assertEqual(passport.verdict({"fit": {}, "mesh": r})[0], "more")

    def test_a_part_is_found_in_the_scan_of_the_whole(self):
        """On the turned tray stands a block, with a gap under it, and all of it was scanned as one thing."""
        b = SimpleNamespace(**vars(self.b))
        x, y = np.random.default_rng(0).uniform([-25, -20], [25, 20], (9000, 2)).T
        n = np.tile([0, 0, 1.0], (9000, 1))
        b.P, b.n = np.r_[b.P, np.c_[x, y, np.full(9000, b.V[:, 2].max() + 7)]], np.r_[b.n, n]
        r = {}
        R, t, _ = join.place(self.a, b, r, whole=True)
        self.assertLess(np.linalg.norm(self.b.V @ R.T + t - self.a.V, axis=1).max(), 0.35)
        m = thin.skin(self.a, b, R, t, r, whole=True)
        self.assertGreater(m.V[:, 2].min(), -0.01)
        self.assertLess(m.V[:, 2].max(), 23.5)  # nothing of the block
        self.assertLess(r["one_side_share"], 0.05)


class Pictures(unittest.TestCase):
    """Of two phones whose pictures are of two sizes and two colours."""

    def test_a_smaller_picture_lies_in_a_corner_and_the_rest_is_masked(self):
        cams = np.array([[300.0, 300, 160, 120, 0, 0, 0, 0, 0], [240.0, 240, 128, 96, 0, 0, 0, 0, 0]])
        sizes = [(320, 240), (256, 192)]
        R, t = np.stack([np.diag([1.0, -1, -1])] * 24), np.tile([0, 0, 300.0], (24, 1))
        t[:, 0], t[:, 1] = 16 * (np.arange(24) % 12) - 88, 40 * (np.arange(24) // 12) - 20  # each apart from all others
        phone = np.arange(24) % 2
        poses = board.Poses(frame=np.arange(24), R=R, t=t, phone=phone, cam=cams, corners=np.zeros((63, 3)), rms=np.full(24, 0.2), seen=np.full(24, 30), sharp=np.where(phone == 0, 0.2, 0.1))
        made = [np.full((h, w, 3), 90, np.uint8) for w, h in sizes]
        cap = SimpleNamespace(size=sizes[0], sizes=sizes, colour="green", flash=np.arange(24) // 2, flash_ms=lambda: np.full(24, np.nan), each=lambda work, frames, *a: [work(int(f), made[phone[f]], *a) for f in frames])
        none = np.zeros((24, 320), np.float32)
        body = mesh.Mesh(np.array([[-20.0, -10, 5], [20, -10, 5], [20, 10, 5], [-20, 10, 5]]), np.array([[0, 1, 2], [0, 2, 3]]), np.zeros(4), np.eye(3), np.zeros(3))
        with tempfile.TemporaryDirectory() as d:
            v = views.prepare(cap, poses, laser.Stripes(none, none, none, none, False), body, Path(d), {})
            self.assertGreater(min(np.bincount(v.phone)), 5)  # the duller of the two is not left out for that
            for k in range(len(v)):
                w, h = sizes[v.phone[k]]
                self.assertEqual((int(v.K[k, 0, 0]), bool(v.masked[k][5:h - 5, 5:w - 5].any()), bool(v.masked[k][h:].all()), bool(v.masked[k][:, w:].all())), (int(cams[v.phone[k], 0]), False, True, True))
                self.assertEqual(int(v.pictures[k][h // 2, w // 2, 0]), 90)
            v.pictures = v.masked = None  # let go of the files

    def test_what_both_see_is_brought_to_one_colour(self):
        import torch
        import texture
        phone = np.arange(40) % 2
        T = torch.rand(9000, 3, dtype=torch.float64) * 0.5 + 0.1
        white = np.array([[1.0, 1, 1], [0.7, 0.8, 1.1]])  # what each is taken to draw white as; in truth b's red is a tenth brighter

        def average(of, *_):
            k = int(phone[of[0]])
            return T * torch.tensor([[1.0, 1, 1], [1.1, 1, 0.95]][k]) * torch.tensor(white[k] / b.light[of[0]][1]), torch.ones(9000)
        b, r = SimpleNamespace(views=SimpleNamespace(phone=phone), light=[(None, white[k]) for k in phone], average=average), {}
        texture.match(b, r)
        (A, _), (B, _) = (average(np.where(phone == k)[0]) for k in (0, 1))
        self.assertLess(float((torch.log(A) - torch.log(B)).abs().max()), 0.02)
        self.assertAlmostEqual(r["phones_colours_apart"][0], 0.1, delta=0.01)


class Steps(unittest.TestCase):
    def test_a_stopped_rerun_leaves_nothing_old_behind(self):
        with tempfile.TemporaryDirectory() as d:
            ran = []

            def make(name, fail=False):
                def run(r):
                    if fail:
                        raise SystemExit("no memory")
                    ran.append(name)
                    (Path(d) / f"{name}.x").write_text(name)
                return run

            def go(on=None, fail=False):
                j = stages.Job(d)
                j.step("mesh", ["mesh.x"], make("mesh"), on)
                j.step("colour", ["colour.x"], make("colour", fail))
                j.step("blender", ["blender.x"], make("blender"))

            go()
            go()
            self.assertEqual(ran, ["mesh", "colour", "blender"])
            with self.assertRaises(SystemExit):
                go(on="another film", fail=True)
            self.assertFalse((Path(d) / "blender.x").exists() or (Path(d) / "colour.x").exists())
            go(on="another film")
            self.assertEqual(ran[3:], ["mesh", "colour", "blender"])


class Sheets(unittest.TestCase):
    def test_a_big_flat_lid_is_not_taken_for_the_paper(self):
        """Lines on a 180 x 250 mm box 40 mm high in the middle of the board, the camera always as high."""
        rng = np.random.default_rng(0)
        R, t = around(200)
        C = camera.centres(R, t) * [1, 1, 0] + [0, 0, 260]
        t = -np.einsum("nij,nj->ni", R, C)
        p = np.array([-0.186, 0.404, 90.35])
        at = np.full((200, 1440), np.nan, np.float32)
        a = np.arange(1440)
        for k in range(200):
            v = np.arange(1080.0)
            for u in a[::6]:
                ray = camera.rays(np.stack([np.full(1080, float(u)), v], 1), CAM)
                z = p[2] / (ray[:, 1] - p[0] - p[1] * ray[:, 0])
                P = (ray * z[:, None] - t[k]) @ R[k]
                on = (np.abs(P[:, 0] - 180) < 90) & (np.abs(P[:, 1] - 225) < 125)
                e = np.where(z > 0, P[:, 2] - 40 * on, np.nan)
                i = np.where(np.diff(np.sign(e)) != 0)[0]
                i = i[np.abs(e[i]) < 5]
                if len(i):
                    at[k, u] = i[0] + rng.normal(0, 0.2)
        ok = np.isfinite(at)
        s = laser.Stripes(np.nan_to_num(at), ok * 50.0, ok * 0.0, ok * 2.0, False)
        poses = board.Poses(frame=np.arange(200), R=R, t=t, cam=CAM, corners=np.zeros((63, 3)), known=np.ones(63, bool), rms=np.full(200, 0.2), seen=np.full(200, 30), sharp=np.ones(200))
        cap = SimpleNamespace(board_size=(360, 450), plane0=None)
        got = laser.fit_sheet(cap, poses, s, lambda xy: np.zeros(len(xy)), {})
        self.assertLess(abs(got.p[2] - 90.35), 1.0)


class Words(unittest.TestCase):
    good = {"poses": {"frames": 100, "posed": 99, "kept_back_px": 0.4, "lens": "refined"}, "surface": {"passes_spread_mm": 0.25, "line_shifted": True},
            "mesh": {"points_to_mesh_mm": [0.2, 0.7], "guessed_share": 0.05}, "gaps": {"missed_share": 0.02, "never_touched_cm2": 0, "missed_cm2": 1, "out_of_reach_cm2": 0, "stand": []}}

    def but(self, step, **k):
        return {**self.good, step: {**self.good[step], **k}}

    def test_verdicts(self):
        self.assertEqual(passport.verdict(self.good)[0], "good")
        self.assertEqual(passport.verdict(self.but("gaps", missed_share=0.2))[0], "more")
        self.assertEqual(passport.verdict(self.but("gaps", never_touched_cm2=12.0))[0], "more")
        self.assertEqual(passport.verdict(self.but("mesh", guessed_share=0.2))[0], "more")
        self.assertEqual(passport.verdict(self.but("poses", kept_back_px=1.1))[0], "bad")
        self.assertEqual(passport.verdict(self.but("poses", posed=30))[0], "bad")
        self.assertEqual(passport.verdict(self.but("surface", phones_apart_mm=-0.5))[0], "bad")

    def test_of_two_phones_it_says_when_they_moved_on_the_mount(self):
        flat = {"flashes": 100, "flashes_both_saw": 80, "placed_by_the_other": 30, "mount_off_calibration": [0.02, 0.1]}
        self.assertEqual(len(passport.decisions(flat)), 1)
        self.assertIn("calibrate them anew", passport.decisions({**flat, "mount_off_calibration": [0.4, 0.1]})[1])

    def test_advice(self):
        self.assertIn("taken away", gaps.advice(self.good["gaps"])[0])
        s = {"place_mm": [200, 0, 150], "up_deg": 37, "shows_cm2": 20.0}
        a = gaps.advice({"missed_cm2": 30.0, "never_touched_cm2": 0, "out_of_reach_cm2": 10.0, "stand": [s]})
        self.assertIn("arrow 1", a[0])
        self.assertIn("turn it over", a[1])


if __name__ == "__main__":
    unittest.main()
