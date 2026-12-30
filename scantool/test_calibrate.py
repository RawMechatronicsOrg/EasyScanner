"""The lens and the laser's plane from a film of a room, on pictures made up here: python -m pytest scantool. Needs no card."""

import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate as C  # noqa: E402
from shared.charuco import Board  # noqa: E402
from shared.lens import project  # noqa: E402
from shared.space import exp  # noqa: E402

SIZE = 1440, 1080
BOARD = Board(8, 10, 45.0, 33.3, 5)
LENS = np.array([1073.0, 1073.5, 743.0, 544.0, 0.17, -0.61, -0.0005, 0.0001, 0.63])
ROUGH = np.array([1085.0, 1085.0, 746.0, 547.0, 0.12, -0.24, 0, 0, 0])  # as the guide's step on the board has left it once
SHEET = np.array([-4.5, 11.04, 1.94])  # the laser's plane, 1/m
LEANS = SHEET + [0.017, 0, 0]  # by 15 mm at 1 m at the line's ends, as one that was calibrated near the board
# what stands around: a corner, two edges, m; the board lies on the first, a table
THINGS = [((-0.6, -0.5, 0), (1.6, 0, 0), (0, 1.3, 0)), ((-1.5, 1.2, -1.5), (3, 0, 0), (0, 0, 1.6)), ((-0.9, -0.9, -1.5), (0, 2.1, 0), (0, 0, 1.6)), ((0.5, 0.7, -0.5), (0.5, 0, 0), (0, 0, 0.5)), ((0.5, 0.7, -0.5), (0.5, 0, 0), (0, 0.5, 0))]


def looking(at, to, roll=0.0):
    """World to camera, z of the world down."""
    z = np.subtract(to, at) / np.linalg.norm(np.subtract(to, at))
    x = np.cross([0.1, 0.05, 1.0], z)
    x /= np.linalg.norm(x)
    R = exp(np.array([0, 0, roll])) @ np.stack([x, np.cross(z, x), z])
    return R, -R @ at


class World:
    def __init__(self, seed=0, many=6000):
        self.rng = np.random.default_rng(seed)
        self.of = self.rng.integers(0, len(THINGS), many)
        c, a, b = (np.array([t[i] for t in THINGS], float) for i in range(3))
        self.c, self.a, self.b, self.n = c, a, b, np.cross(a, b)
        self.X = c[self.of] + self.rng.random((many, 1)) * a[self.of] + self.rng.random((many, 1)) * b[self.of]
        self.d = self.rng.gamma(0.6, 40, (many, 128)).clip(0, 255)

    def free(self, eye, X):
        """Which of the points X on these things nothing hides from `eye`."""
        v = X - eye
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((self.c - eye) * self.n).sum(1) / (v @ self.n.T)
            P = eye + s[..., None] * v[:, None] - self.c
            inside = np.ones(s.shape, bool)
            for e in (self.a, self.b):
                u = (P * e).sum(-1) / (e**2).sum(1)
                inside &= (u > 0) & (u < 1)
        return ~(inside & (s > 0.05) & (s < 0.999)).any(1)

    def seen(self, R, t, x, noise):
        px = project(x, LENS) + self.rng.normal(0, noise, (len(x), 2))
        return px, (x[:, 2] > 0.1) & (np.abs(x[:, :2] / x[:, 2:]) < 0.9).all(1) & (px > 7).all(1) & (px < np.array(SIZE) - 8).all(1)

    def line(self, R, t):
        """The laser's pixels, one for each column."""
        out = []
        for c, a, b in zip(self.c, self.a, self.b):
            u, v = np.meshgrid(np.linspace(0, 1, 400), [0.0, 1.0], indexing="ij")
            Y = (c + u[..., None] * a + v[..., None] * b) @ R.T + t
            f = Y @ SHEET - 1  # on the sheet where this is 0
            with np.errstate(divide="ignore", invalid="ignore"):
                w = f[:, 0] / (f[:, 0] - f[:, 1])
            k = (w > 0) & (w < 1)
            out.append(Y[k, 0] + w[k, None] * (Y[k, 1] - Y[k, 0]))
        x = np.concatenate(out)
        px, ok = self.seen(R, t, x, 0.15)
        ok &= self.free(-R.T @ t, (x - t) @ R)
        px = px[ok][np.argsort(px[ok, 0])]
        at = np.arange(8, SIZE[0] - 8)
        gap = np.diff(px[:, 0], append=1e9)[np.searchsorted(px[:, 0], at).clip(1, len(px) - 1) - 1] if len(px) > 1 else np.full(len(at), 99)
        return np.c_[at, np.interp(at, *px.T)][gap < 12] if len(px) > 1 else np.zeros((0, 2))

    def picture(self, when, R, t, without=None):
        x = self.X @ R.T + t
        px, ok = self.seen(R, t, x, 0.4)
        ok[ok] = self.free(-R.T @ t, self.X[ok])
        k = self.rng.permutation(np.flatnonzero(ok))[:1500]
        corners, there = self.seen(R, t, BOARD.drawn() / 1000 @ R.T + t, 0.1)
        there = np.flatnonzero(there) if there.sum() > 8 else np.zeros(0, int)
        p = C.Picture(when, self.line(R, t).astype(np.float32), there, corners[there], px[k].astype(np.float32), (self.d[k] + self.rng.normal(0, 6, (len(k), 128))).clip(0, 255).astype(np.uint8))
        if without is not None:
            use, on = ~without(p.px), ~without(p.corners)
            p.px, p.d, p.ids, p.corners = p.px[use], p.d[use], p.ids[on], p.corners[on]
        return p


def film(kind="whole", without=None, seed=0):
    """Pictures of a film: over the board, near and from a metre; then along the walls, with a look back at it now and then."""
    w, out, rng = World(seed), [], np.random.default_rng(seed + 1)
    for i in range(90):
        a = 0.35 * i
        if i < 34 or kind == "near" or i % 14 < 3:
            far, aside = (0.3 + 0.07 * (i % 3), 0.3) if kind == "near" else (0.36 + 0.14 * (i % 3) if i % 4 else 1.05, 0.55)
            at, to = np.array([0.18 + aside * far * np.cos(a), 0.22 + aside * far * np.sin(a), -far]), [0.18 + 0.2 * np.sin(2.1 * i), 0.22 + 0.2 * np.cos(1.3 * i), 0]
        else:
            s = (i - 34) / 56
            at, to = np.array([0.2 + 0.4 * np.sin(5 * s), 0.35 - 0.4 * s + 0.1 * np.sin(9 * s), -0.75 + 0.2 * np.sin(7 * s)]), ([-0.3 + 1.0 * s, 1.2, -0.5 + 0.2 * np.sin(8 * s)] if i % 28 < 17 else [-0.9, 0.6 - 0.6 * s, -0.5])
        out.append(w.picture(1.5 * i, *looking(at, to, 0.5 * np.sin(1.7 * i) + (np.pi / 2 if i % 5 == 4 else 0)), without))
    if kind == "blind":
        for p in out:
            p.ids, p.corners = p.ids[:0], p.corners[:0]
    return out


def calibrated(P, lens=ROUGH):
    s = C.Scene(P, C.matches(P, lens), BOARD, lens).solved()
    line = C.Line(s)
    return s, line, *C.judged(s, line, lens, LEANS, lambda x: None)


@pytest.fixture(scope="module")
def whole():
    return calibrated(film())


def test_rays_go_back_through_the_lens_to_the_end():
    px = np.array([[0, 0], [1439, 0], [0, 1079], [720, 540], [60, 900.0]])
    folds = np.array([1070.07, 1070.05, 744.8, 543.8, 0.2458, -1.0985, -0.0005, 0.0001, 1.4994])  # OpenCV's five rounds are 16 px off with this one
    for lens in (LENS, folds):
        assert np.abs(project(C.along(C.rays(px, lens)), lens) - px).max() < 1e-3


def test_the_lens_and_the_plane_come_out_over_the_whole_line_and_in_the_corners(whole):
    s, line, report, lacks = whole
    assert s.there.all() and lacks == []
    assert C.apart(s.lens, LENS, SIZE).max() < 1.0 < 5 < C.apart(ROUGH, LENS, SIZE).max()
    for m in (0.5, 1.0, 2.0):
        px = C.across(LENS, SHEET, SIZE, m)
        now, was = (np.abs(C.ranges(px, lens, a) / C.ranges(px, LENS, SHEET) - 1) for lens, a in ((s.lens, line.a), (ROUGH, LEANS)))
        assert now.max() < 0.003 * max(1, m) and was.max() > 0.008
    assert np.abs(report["bent_px"]).max() < 0.4 < np.abs(report["bent_px_before"]).max()


def test_an_end_of_the_line_that_stays_bent_is_said(whole):
    s, line, report, _ = whole
    assert not any("off straight" in x for x in report["notes"])
    with mock.patch.object(C, "straight", lambda *_: (np.array([[0.2, -1.9], [3.0, 2.0]]), np.array([40, 12]))):
        report, lacks = C.judged(s, line, ROUGH, LEANS, lambda x: None)
    assert lacks == [] and ["right end" in x and "1.9 px" in x and "12 pictures" in x for x in report["notes"] if "off straight" in x] == [True]


def test_what_the_film_lacks_is_said():
    lacks = calibrated(film("near"))[3]
    assert any("further away" in x for x in lacks)
    corner = lambda p: (p[:, 0] < 300) & (p[:, 1] > 780)  # noqa: E731
    lacks = calibrated(film(without=corner))[3]
    assert [x for x in lacks if "corner" in x] == [x for x in lacks if "lower left corner" in x] != []
    P = film("blind")
    with pytest.raises(C.Missing, match="board"):
        C.Scene(P, np.zeros((0, 5), int), BOARD, ROUGH).solved()


def test_a_place_that_only_looks_alike_is_not_believed_against_the_gyroscope():
    s = C.Scene(film()[:3], np.zeros((0, 5), int), BOARD, LENS)
    s.there[:2] = True

    class Still:
        def covers(self, a, b):
            return True

        def turn(self, a, b):
            return np.eye(3)

    s.gyro = Still()
    assert s.turns_so(2, exp(np.radians([0, 2.0, 0]))) and not s.turns_so(2, exp(np.radians([0, 9.0, 0])))


def test_all_of_the_files_or_none(tmp_path):
    (tmp_path / "a.json").write_text("old a"), (tmp_path / "b.json").write_text("old b")
    replace, done = Path.replace, []

    def held(self, to):
        if done:
            raise PermissionError("another program reads it")
        done.append(to)
        return replace(self, to)
    with mock.patch.object(Path, "replace", held), pytest.raises(PermissionError):
        C.keep(tmp_path, {"c.json": 1, "a.json": 2, "b.json": 3})
    assert done == [tmp_path / "c.json"]
    done.clear()
    with mock.patch.object(Path, "replace", held), pytest.raises(PermissionError):
        C.keep(tmp_path, {"a.json": 2, "b.json": 3, "c.json": 1})
    assert {f.name: f.read_text() for f in tmp_path.glob("*.*") if f.is_file()} == {"a.json": "old a", "b.json": "old b"}


def test_the_files_belong_together_and_the_old_ones_are_kept(whole, tmp_path):
    s, line, report, _ = whole
    lens = dict(fx=1085.0, fy=1085.0, cx=746.0, cy=547.0, dist=[0.12, -0.24, 0, 0, 0], width=1440, height=1080)
    corners = [[0.0, 0.0, 0.0]] * 63
    before = {"live_intrinsics.json": lens | dict(calibrated=True, camera_id="0", focus_diopters=0.7, rms_px=0.8), "laser_plane.json": None,
              "boardless.json": dict(schema="easyscanner.boardless.v1", camera=lens, board=dict(squares_x=8, squares_y=10, square_mm=45, corners=corners), gyroscope=dict(axes=np.eye(3).tolist(), late_s=0, bias=[0, 0, 0]))}
    (tmp_path / "laser_plane.json").write_text("old")
    what = C.files(s, line, before, SIZE)
    kept = C.keep(tmp_path, what)
    read = {n: json.loads((tmp_path / n).read_text()) for n in what}
    assert (kept / "laser_plane.json").read_text() == "old" and C.keep(tmp_path, what) != kept
    a, p, b = (read[n] for n in what)
    assert all(a[k] == b["camera"][k] for k in b["camera"]) and a["focus_diopters"] == 0.7 and b["gyroscope"] == before["boardless.json"]["gyroscope"]
    assert np.allclose(C.told_plane(p), line.a) and "k" not in p and p["d"] > 0 and p["rms_mm"] < 2
    assert np.abs(np.array(b["board"]["corners"]) - BOARD.drawn()).max() < 1
