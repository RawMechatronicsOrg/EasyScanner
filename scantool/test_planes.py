"""Planes and plain bodies in a room made up here, whose truth is known: python -m pytest scantool. No card is needed."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bodies import Box, _end, shape_of  # noqa: E402
from fuse import Room  # noqa: E402
from planes import Scene, planes, shapes  # noqa: E402

LOW, HIGH = np.array([-1.0, -0.8, -1.2]), np.array([1.0, 0.8, 0.5])  # the room, z down: its floor at 0.5
TABLE = np.array([[-0.9, -0.7, 0.0], [0.1, 0.3, 0.04]])
TURN = 0.3  # rad, of what stands on it
EYES = np.array([[x, y, -0.6] for x in (-0.6, 0.0, 0.6) for y in (-0.5, 0.0, 0.5)])


def _box(X, low, high):
    e = np.maximum(low - X, X - high)
    return np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0)


def _thing(kind, X):
    """How far X are from what stands on the table at (-0.4, -0.2); it goes on through the table, for where the two meet nobody sees anything."""
    q = X - [-0.4, -0.2, 0]
    q = np.stack([np.cos(TURN) * q[..., 0] + np.sin(TURN) * q[..., 1], np.cos(TURN) * q[..., 1] - np.sin(TURN) * q[..., 0], q[..., 2]], -1)
    if kind == "box":
        return _box(q, np.array([-0.15, -0.1, -0.18]), np.array([0.15, 0.1, 0.04]))
    if kind == "cylinder":
        e = np.stack([np.linalg.norm(q[..., :2], axis=-1) - 0.08, np.abs(q[..., 2] + 0.105) - 0.145], -1)
        return np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0)
    if kind == "ball":
        return np.linalg.norm(q + [0, 0, 0.12], axis=-1) - 0.12
    return np.full(X.shape[:-1], 9.0)


def _far(kind, X):
    room = np.minimum((X - LOW).min(-1), (HIGH - X).min(-1))
    return np.minimum(np.minimum(room, _box(X, *TABLE)), _thing(kind, X))


def made(kind="box", noise=0.0, shift=0.0, unseen=None, seed=0):
    """The grid as many pictures would have left it: how far the surface is, as deep behind it as a picture says. `shift`: all of it too near by so much."""
    room = Room(LOW - 0.12, HIGH + 0.12, 0.015, "cpu")
    X = np.stack(np.meshgrid(*[np.arange(n) for n in room.dim], indexing="ij"), -1) * room.size + np.array(room.corner) + room.size / 2
    d = _far(kind, X) - shift
    if noise:  # smooth, as the net's is
        from scipy.ndimage import gaussian_filter
        e = gaussian_filter(np.random.default_rng(seed).normal(size=d.shape), 4)
        d = d + noise * e / e.std()
    w = np.where(d > -room.band, 30.0, 0.0)
    if unseen is not None:
        w[unseen(X)] = 0
    room.far = torch.tensor(np.clip(d / room.band, -1, 1), dtype=torch.float32)
    room.weight = torch.tensor(w, dtype=torch.float32)
    return room


def lines(kind="box", many=60_000, seed=1, visits=3):
    """The laser's points: where rays from the cameras meet the room, their time and their range."""
    rng = np.random.default_rng(seed)
    c, V = EYES[rng.integers(0, len(EYES), many)], rng.normal(size=(many, 3))
    V /= np.linalg.norm(V, axis=1)[:, None]
    t = np.zeros(many)
    for _ in range(60):
        t += _far(kind, c + t[:, None] * V)
    return c + t[:, None] * V, rng.integers(0, visits, many) * 40 + rng.uniform(0, 8, many), t


def points(scene, kind):
    P, N = scene.surface.P, scene.surface.N
    k = (np.abs(_thing(kind, P)) < 0.02) & (P[:, 2] < 0.01)
    return P[k], N[k]


@pytest.fixture(scope="module")
def room():
    s = Scene(made(), lines(), lines(seed=2), EYES)
    return s, planes(s)


def test_floor_ceiling_and_walls_are_where_they_stand(room):
    s, ps = room
    named = {k: [p for p in ps if p.name == k] for k in ("floor", "ceiling", "wall")}
    assert [len(named[k]) for k in ("floor", "ceiling", "wall")] == [1, 1, 4]
    for p in ps[:7]:
        a = int(np.argmax(np.abs(p.n)))
        assert abs(p.n[a]) > np.cos(np.radians(0.5))
        true = {(0, 1): LOW[0], (0, -1): HIGH[0], (1, 1): LOW[1], (1, -1): HIGH[1], (2, 1): LOW[2], (2, -1): HIGH[2] if p.name else 0.0}[a, int(np.sign(p.n[a]))]
        assert abs(p.d * p.n[a] - true) < 0.004


def test_a_plane_is_told_in_the_frame_of_the_room_s_file(room):
    s, ps = room
    floor = next(p for p in ps if p.name == "floor")
    f = shapes(floor, s)[0]
    assert np.allclose(f["normal"], [0, 0, 1], atol=0.01) and abs(f["centre"][2] + HIGH[2]) < 0.004  # z up there
    assert np.abs((np.array(f["outline"]) - f["centre"]) @ f["normal"]).max() < 0.002
    assert f["seen"] > 0.9 and f["error_mm"]["median"] < 4 and f["error_mm"]["points"] > 100
    assert 0 < f["sure_mm"]["distance"] < 10 and 0 < f["sure_deg"] < 2


def test_a_hole_in_a_wall_is_no_part_of_it():
    window = lambda X: (X[..., 0] < LOW[0] + 0.1) & (np.abs(X[..., 1]) < 0.25) & (np.abs(X[..., 2] + 0.5) < 0.2)  # noqa: E731
    r = made(unseen=lambda X: window(X) & (X[..., 0] < LOW[0] - 0.02))
    X = np.stack(np.meshgrid(*[np.arange(n) for n in r.dim], indexing="ij"), -1) * r.size + np.array(r.corner) + r.size / 2
    r.far[torch.tensor(window(X))], r.weight[torch.tensor(window(X))] = 1.0, 30.0  # seen through
    s = Scene(r, eyes=EYES)
    wall = next(p for p in planes(s) if p.n[0] > 0.99 and p.name == "wall")
    f = shapes(wall, s)[0]
    assert len(f["holes"]) == 1
    hole = np.array(f["holes"][0])
    assert np.abs(np.ptp(hole[:, 1]) - 0.5) < 0.1 and np.abs(np.ptp(hole[:, 2]) - 0.4) < 0.1
    assert f["error_mm"] is None  # there was no laser to ask


def test_the_laser_has_the_last_word_and_can_deny_a_plane():
    s = Scene(made(shift=0.012), lines(), lines(seed=2), EYES)
    floor = next(p for p in planes(s) if p.name == "floor")
    assert abs(floor.d * floor.n[2] - HIGH[2]) < 0.004  # the grid has it 12 mm too high
    X, t, z = lines(seed=2)
    s = Scene(made(), None, (X - [0, 0, 0.05], t, z), EYES)
    floor = next(p for p in planes(s) if p.name == "floor")
    assert shapes(floor, s) == []


def test_what_was_seen_once_is_less_sure():
    sure = [next(p for p in planes(Scene(made(), lines(visits=k), eyes=EYES)) if p.name == "floor").sure(np.array([[0.3, 0, 0.5]]))[0] for k in (1, 6)]
    assert sure[0] > 1.5 * sure[1]


@pytest.mark.parametrize("noise", [0.0, 0.004])
def test_a_box_comes_out_in_its_size_and_says_what_of_it_was_seen(noise):
    s = Scene(made("box", noise), lines("box"), lines("box", seed=2), EYES)
    shape, why = shape_of(*points(s, "box"), s, "box", planes(s))
    assert why is None and shape["kind"] == "box"
    size = np.array(shape["size"])
    up = int(np.argmin(np.abs(size - 0.18)))
    assert np.abs(np.sort(size) - [0.18, 0.2, 0.3]).max() < 0.02 and up in (0, 1, 2)
    off = np.abs(np.sort(size) - [0.18, 0.2, 0.3])
    assert (off < 3 * np.array(shape["sure_mm"]["size"], float)[np.argsort(size)] / 1000).all()
    assert sorted(shape["faces"].values())[0] < 0.1 < 0.8 < sorted(shape["faces"].values())[-2]  # nobody saw what it stands on
    assert np.linalg.norm(np.array(shape["centre"]) - [-0.4, 0.2, 0.09]) < 0.02


def test_an_end_that_something_hides_in_part_is_less_sure():
    R = np.array([[np.cos(TURN), np.sin(TURN), 0], [-np.sin(TURN), np.cos(TURN), 0], [0, 0, 1.0]])
    b = Box(R, R @ [-0.4, -0.2, 0] + [-0.15, -0.1, -0.18], R @ [-0.4, -0.2, 0] + [0.15, 0.1, 0])
    b.faces = [(1, 1)]  # one side of it, which ends at 0.15; of its height of 0.18 the lower part is hidden there
    got = []
    for hidden in (0.0, 0.07, 0.2):
        s = Scene(made("box", unseen=lambda X: ((X @ R.T)[..., 0] > b.high[0] + 0.005) & (X[..., 2] > -hidden)), None, None, EYES)
        got.append(_end(s, b, 0, 1, b.high[0] + 0.01))
    assert [g[1] for g in got] == ["edge", "edge", "open"] and all(abs(g[0] - b.high[0]) < 0.02 for g in got)
    assert got[0][2] < 0.02 and 2 * got[0][2] < got[1][2] < 0.08


def test_a_box_of_which_one_size_is_known_is_none():
    b = Box(np.eye(3), np.zeros(3), np.array([0.2, 0.2, 0.2]))
    b.faces, b.sigma = [(0, 1), (1, 1), (2, 1)], np.array([[0.006, 0.006], [np.inf, 0.006], [np.inf, 0.006]])
    assert not b.deep()
    b.sigma[1, 0] = 0.012
    assert b.deep() and np.isfinite(b.sure()).tolist() == [True, True, False]
    b.sigma[1, 0] = 0.05  # as good as unknown
    assert not b.deep()


def test_a_tube_comes_out_round():
    s = Scene(made("cylinder", 0.003), lines("cylinder"), lines("cylinder", seed=2), EYES)
    shape, why = shape_of(*points(s, "cylinder"), s, "cylinder", planes(s))
    assert why is None and shape["kind"] == "cylinder"
    assert abs(shape["radius"] - 0.08) < 0.006 and abs(shape["height"] - 0.25) < 0.02 and abs(shape["axis"][2]) > 0.99
    assert shape["arc_deg"] > 180 and shape["error_mm"]["median"] < 8


@pytest.mark.parametrize("thing, called", [("ball", "box"), ("box", "cylinder")])
def test_a_wrong_name_is_refused(thing, called):
    s = Scene(made(thing), lines(thing), None, EYES)
    shape, why = shape_of(*points(s, thing), s, called, planes(s))
    assert shape is None and why.startswith(called)


def test_by_its_form_alone_nothing_is_a_body_but_a_sheet_is_a_plane(room):
    s, ps = room
    shape, why = shape_of(*points(s, "box"), s, None, ps)
    assert shape is None and why
    top = (np.abs(s.surface.P[:, 2] + 0.18) < 0.02) & (np.abs(_thing("box", s.surface.P)) < 0.02) & (s.surface.N[:, 2] < -0.9)
    shape, why = shape_of(s.surface.P[top], s.surface.N[top], s, None, ps)
    assert why is None and shape["kind"] == "plane" and abs(shape["centre"][2] - 0.18) < 0.006


def test_too_few_points_are_no_thing(room):
    assert shape_of(np.zeros((5, 3)), np.tile([0, 0, 1.0], (5, 1)), room[0], "box") == (None, "too few points")


def test_an_empty_room_has_no_planes():
    s = Scene(Room([0, 0, 0], [0.3, 0.3, 0.3], 0.015, "cpu"))
    assert planes(s) == [] and len(s.surface.P) == 0
