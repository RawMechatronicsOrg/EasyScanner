"""The shared parts on exactly known data: python research/shared/test_shared.py (some seconds)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from shared import boardcode, charuco, film, lens, ply  # noqa: E402
from shared.space import exp, log, ortho, skew  # noqa: E402

LENS = np.array([1081.0, 1079, 744, 545, 0.2, -0.9, 3e-4, -2e-4, 1.1])
BOARD = charuco.Board(8, 10, 45.0, 33.3, 5)


def around(n, far=330, seed=0):
    """n cameras that look at the board's middle from all sides: x_cam = R x + T, z of the board into it."""
    rng, R, T = np.random.default_rng(seed), [], []
    for a, u in zip(np.linspace(0, 4 * np.pi, n), rng.uniform(0.7, 1.4, n)):
        c = np.array([180, 225, 0]) + far * np.array([np.cos(a) * np.cos(u), np.sin(a) * np.cos(u), -np.sin(u)])
        z = np.array([180, 225, 0]) + rng.normal(0, 25, 3) * [1, 1, 0] - c
        z /= np.linalg.norm(z)
        x = np.cross([0.1, 1, 0], z)
        x /= np.linalg.norm(x)
        R.append(np.stack([x, np.cross(z, x), z]))
        T.append(-R[-1] @ c)
    return np.stack(R), np.stack(T)


def seen(boards, far=300, wide=640, f=477.0, tilt=0.2):
    """A picture of the bottom of each of the boards (as printed, the code it carries), side by side, taken `far` mm away."""
    s, sheets = 3, []
    for b, words in boards:
        w, h = b.size
        sheet = np.full((round((h + 90) * s), round((w + 60) * s)), 235, np.uint8)
        x = b.cv().generateImage((round(w * s), round(h * s)))
        sheet[10 * s:10 * s + len(x), 30 * s:30 * s + x.shape[1]] = np.where(x > 0, 235, 25)
        if words:
            c = cv2.resize(boardcode.drawn(words), None, fx=2 * s, fy=2 * s, interpolation=cv2.INTER_NEAREST)
            y, z = round((h + 20) * s), 60 * s if not sheets else 30 * s
            sheet[y:y + len(c), z:z + c.shape[1]] = np.where(c > 0, 235, 25)
        sheets.append(sheet[-round(330 * s):])
    page = np.hstack([x[:min(map(len, sheets))] for x in sheets])
    at = np.array([page.shape[1] / 2 / s if len(sheets) > 1 else 130, 230, 0])
    R = exp(np.array([tilt, 0.1, 0.3]))
    K = np.array([[f, 0, wide / 2], [0, f, wide * 0.375], [0, 0, 1]])
    M = K @ np.c_[R[:, :2], [0, 0, far] - R @ at] @ np.diag([1 / s, 1 / s, 1])
    x = cv2.GaussianBlur(cv2.warpPerspective(page, M, (wide, wide * 3 // 4), flags=cv2.INTER_AREA, borderValue=90), (0, 0), 0.6)
    return np.clip(x * np.linspace(0.5, 1, wide) + np.random.default_rng(0).normal(0, 4, x.shape), 0, 255).astype(np.uint8)


class BoardCode(unittest.TestCase):
    BIG = {"squares_x": 8, "squares_y": 10, "square_mm": 43.8, "marker_mm": 32.41, "dict": 5}
    SMALL = {"squares_x": 10, "squares_y": 13, "square_mm": 35.14, "marker_mm": 26.0, "dict": 5}

    def test_a_board_is_known_by_the_code_beside_it(self):
        for b in (self.BIG, self.SMALL):
            words = boardcode.text(**b)
            self.assertEqual(boardcode.told(words), b)
            x = seen([(charuco.Board(**b), words)])
            self.assertEqual((boardcode.read(x), boardcode.read(cv2.cvtColor(x, cv2.COLOR_GRAY2BGR))), (b, b))

    def test_nothing_is_taken_for_a_code_that_is_none(self):
        board = charuco.Board(**self.BIG)
        self.assertIsNone(boardcode.read(seen([(board, None)])))
        self.assertIsNone(boardcode.read(np.zeros((480, 640), np.uint8)))
        self.assertIsNone(boardcode.read(seen([(board, "HTTPS://EXAMPLE.ORG/BOARD")])))

    def test_two_codes_that_differ_tell_nothing(self):
        a, b = (charuco.Board(**x) for x in (self.BIG, self.SMALL))
        far = {"far": 520, "wide": 1440, "f": 1073.0, "tilt": 0.0}
        two = seen([(a, boardcode.text(**self.BIG)), (b, boardcode.text(**self.SMALL))], **far)
        self.assertEqual(len([w for w in cv2.QRCodeDetectorAruco().detectAndDecodeMulti(two)[1] if boardcode.told(w)]), 2)  # both are read
        self.assertIsNone(boardcode.read(two))

    def test_sizes_that_no_board_has_are_refused(self):
        for words in ("EASYSCANNER BOARD 8X10 43.8 32.41", "EASYSCANNER BOARD 8X10 43.8 44 5", "EASYSCANNER BOARD 8X10 0 0 5", "EASYSCANNER BOARD 8X10 43.8 5 5", "EASYSCANNER BOARD 2X10 43.8 32.41 5",
                      "EASYSCANNER BOARD 30X30 43.8 32.41 5", "EASYSCANNER BOARD 8X10 43.8 32.41 99", "easyscanner board 8x10 43.8 32.41 5", "EASYSCANNER BOARD 8X10 43.8 32.41 5 AND MORE", ""):
            self.assertIsNone(boardcode.told(words), words)


class Space(unittest.TestCase):
    def test_turns(self):
        w = np.random.default_rng(0).normal(0, 1, (20, 3))
        for a, R in zip(w, exp(w)):
            self.assertLess(np.abs(R - cv2.Rodrigues(a)[0]).max(), 1e-12)
            self.assertLess(np.abs(log(R) - a).max(), 1e-9)
            self.assertLess(np.abs(ortho(R + 1e-9) - R).max(), 1e-8)
            self.assertLess(np.abs(skew(a) @ w[0] - np.cross(a, w[0])).max(), 1e-12)
        self.assertEqual(exp(np.zeros(3)).tolist(), np.eye(3).tolist())


class Lens(unittest.TestCase):
    def test_a_ray_goes_where_its_pixel_is(self):
        uv = np.random.default_rng(0).uniform([5, 5], [1435, 1075], (500, 2))
        self.assertLess(np.abs(lens.project(lens.rays(uv, LENS) * 250, LENS) - uv).max(), 1e-3)

    def test_it_is_opencvs(self):
        Y = np.random.default_rng(0).uniform([-120, -90, 250], [120, 90, 400], (200, 3))
        K = np.array([[LENS[0], 0, LENS[2]], [0, LENS[1], LENS[3]], [0, 0, 1]])
        self.assertLess(np.abs(cv2.projectPoints(Y, np.zeros(3), np.zeros(3), K, LENS[4:])[0][:, 0] - lens.project(Y, LENS)).max(), 1e-6)

    def test_slopes(self):
        Y = np.random.default_rng(0).uniform([-120, -90, 250], [120, 90, 400], (50, 3))
        px, by_point, by_lens = lens.slopes(Y, LENS)
        self.assertLess(np.abs(px - lens.project(Y, LENS)).max(), 1e-9)
        for i in range(3):
            d = np.eye(3)[i] * 1e-3
            self.assertLess(np.abs((lens.project(Y + d, LENS) - lens.project(Y - d, LENS)) / 2e-3 - by_point[:, :, i]).max(), 1e-5)
        for i in range(9):
            d = np.eye(9)[i] * 1e-5
            self.assertLess(np.abs((lens.project(Y, LENS + d) - lens.project(Y, LENS - d)) / 2e-5 - by_lens[:, :, i]).max(), 1e-4)


class Print(unittest.TestCase):
    def seen(self, n=150, noise=0.1):
        rng = np.random.default_rng(1)
        X0 = BOARD.drawn()
        X = X0 + np.c_[np.zeros((len(X0), 2)), 2 * np.sin(X0[:, 0] / 70) * np.cos(X0[:, 1] / 90)]
        R, T = around(n)
        got = []
        for r, t in zip(R, T):
            ids = rng.permutation(len(X0))[:30]
            uv = lens.project(X[ids] @ r.T + t, LENS) + rng.normal(0, noise, (30, 2))
            uv[::20] += rng.normal(0, 8, uv[::20].shape)          # corners that are none
            got.append((ids, uv))
        return X0, X, R, T, got

    def test_a_bent_print_and_a_wrong_lens_are_both_found(self):
        X0, X, R, T, got = self.seen()
        near = LENS + [5, 5, -3, 2, -0.05, 0.2, 0, 0, -0.3]
        got[3], got[7] = None, (got[7][0][:6], got[7][1][:6])     # no board, and too little of it
        which, R1, T1, fi, pi, uv = charuco.begin(X0, got, near)
        self.assertTrue(len(which) > 75 and not {3, 7} & set(which.tolist()))      # by the flat drawing and this lens some are too far off
        Rb, Tb, k, Xb, e = charuco.bundle(fi, pi, uv, R1, T1, near, X0)
        Rb, Tb, Xb, size = charuco.laid(Rb, Tb, Xb, X, np.ones(len(X), bool))      # held against the truth itself
        self.assertLess(np.sqrt(((Xb - X) ** 2).sum(1).mean()), 0.03)
        self.assertLess(np.median(np.linalg.norm(np.einsum("nji,nj->ni", Rb, Tb) - np.einsum("nji,nj->ni", R[which], T[which]), axis=1)), 0.15)
        self.assertLess(abs(k[0] - LENS[0]), 1.0)
        self.assertLess(abs(size - 1), 1e-3)
        self.assertLess(np.median(np.linalg.norm(e, axis=1)), 0.2)

    def test_what_is_held_and_what_is_kept_back_has_no_say(self):
        X0, _, _, _, got = self.seen(40)
        _, R, T, fi, pi, uv = charuco.begin(X0, got, LENS)
        _, _, k, _, e = charuco.bundle(fi, pi, uv, R, T, LENS, X0, free=False)
        self.assertLess(np.abs(k - LENS).max(), 1e-9)
        back = np.random.default_rng(2).random(len(fi)) < 0.2
        off = uv + 500.0 * back[:, None]
        *_, e2 = charuco.bundle(fi, pi, off, R, T, LENS, X0, free=False, back=back)
        self.assertLess(abs(np.median(np.linalg.norm(e2[~back], axis=1)) - np.median(np.linalg.norm(e[~back], axis=1))), 0.05)

    def test_the_corners_are_found_in_a_picture(self):
        im = BOARD.cv().generateImage((720, 900))
        ids, uv = charuco.corners(cv2.copyMakeBorder(im, 40, 40, 60, 60, cv2.BORDER_CONSTANT, value=255), BOARD.detector())
        self.assertEqual(len(ids), 63)
        self.assertLess(np.abs(uv - (BOARD.drawn()[ids, :2] * 2 - 0.5 + [60, 40])).max(), 0.3)
        self.assertIsNone(charuco.corners(np.full((300, 300), 200, np.uint8), BOARD.detector()))

    def test_no_picture_shows_the_board(self):
        which, R, T, fi, pi, uv = charuco.begin(BOARD.drawn(), [None, None], LENS)
        self.assertEqual((len(which), R.shape, len(fi), uv.shape), (0, (0, 3, 3), 0, (0, 2)))


class Files(unittest.TestCase):
    def test_a_capture(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            v = cv2.VideoWriter(str(d / "video_0001.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
            for i in range(6):
                v.write(np.full((48, 64, 3), 40 * i, np.uint8))
            v.release()
            # the third frame was matched to nothing
            (d / "video_0001.json").write_text(json.dumps({"file": "video_0001.mp4", "frames": [{"ts_ns": None if i == 2 else 1000 + i} for i in range(6)]}))
            board = {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}
            log = [{"k": "open", "config": {"board": board}}, {"k": "frame", "ts_ns": 1000, "meta": {"laser": True}}, {"k": "cmd", "name": "SCAN_START"}, {"k": "frame", "ts_ns": 1001}]
            (d / "engine.jsonl").write_text("\n".join(map(json.dumps, log)))
            f = film.Film(d)
            self.assertEqual((f.videos, f.metas, f.commands), ([d / "video_0001.mp4"], {1000: {"laser": True}, 1001: {}}, [("SCAN_START", 1000)]))
            self.assertEqual(f.board, BOARD)
            self.assertIsNone(f.calibration("laser_plane.json"))
            got = [(i, r["ts_ns"], round(im.mean() / 40)) for i, r, im in film.pictures(f.videos[0])]
            self.assertEqual(got, [(0, 1000, 0), (1, 1001, 1), (3, 1003, 3), (4, 1004, 4), (5, 1005, 5)])
            self.assertEqual([i for i, *_ in film.pictures(f.videos[0], lambda i, r: r["ts_ns"] == 1004)], [4])
            self.assertEqual(list(film.pictures(f.videos[0], lambda i, r: False)), [])
            whole = (d / "engine.jsonl").read_text()
            (d / "engine.jsonl").write_text(whole.replace("\n", "\n{spoiled\n\n[1]\n", 1) + '\n{"k": "frame", "ts_')      # and the writer died
            self.assertEqual(film.Film(d).metas, f.metas)
            self.assertEqual(len(film.sensor(d, film.GYRO)[0]), 0)
            rows = np.zeros(3, film.IMU)
            rows["t"], rows["kind"], rows["x"] = [30, 20, 25], [1, 1, 2], [3, 2, 9]
            (d / "imu_0001.bin").write_bytes(b"ESIMU01\n" + (2).to_bytes(4, "little") + b"{}" + rows.tobytes())
            for source, lag in (("realtime", 0), ("unknown", 5)):
                (d / "capture.json").write_text(json.dumps({"clocks": {"timestamp_source": source, "boot_minus_mono_ns": 5}}))
                t, x = film.sensor(d, film.GYRO)
                self.assertEqual((t.tolist(), x[:, 0].tolist()), ([20 - lag, 30 - lag], [2, 3]))

    def test_a_cloud(self):
        P = np.random.default_rng(0).normal(0, 50, (100, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            ply.write(Path(d) / "a.ply", P)
            self.assertTrue((ply.read(Path(d) / "a.ply") == P).all())
            head = "ply\nformat ascii 1.0\ncomment x\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n4 5 6\n"
            (Path(d) / "b.ply").write_text(head, newline="\n")
            self.assertEqual(ply.read(Path(d) / "b.ply").tolist(), [[1, 2, 3], [4, 5, 6]])
            for cut in ("", head[:60]):
                (Path(d) / "c.ply").write_text(cut, newline="\n")
                with self.assertRaises(ValueError):
                    ply.read(Path(d) / "c.ply")


if __name__ == "__main__":
    unittest.main()
