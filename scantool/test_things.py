"""The things of a room made up here, seen by nets made up here: python -m pytest scantool/test_things.py. No nets, no card."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from names import ADE, ASKED, NAMES, SAID, WEIGHTS, Names, alone, bounds, sharpness, split  # noqa: E402
from things import KINDS, Picture, Things, facing, moves, planes  # noqa: E402

W, H, F = 126, 95, 100.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
# a room 4 x 3 x 2.4 m, z down: the floor at 0.8. (name, low, high)
ROOM = (-2, -1.5, -1.6), (2, 1.5, 0.8)
STAND = [("table", (0.9, -1.2, -0.03), (1.9, 0.6, 0.03)), ("box", (1.3, -0.6, -0.33), (1.6, -0.2, -0.03)), ("bottle", (1.4, 0.2, -0.28), (1.5, 0.3, -0.03)), ("panel", (-1.0, 1.48, -1.0), (0.0, 1.5, -0.3)),
         ("chair", (-1.6, -1.2, 0.0), (-1.1, -0.7, 0.8))]


def looking(at, to):
    """World to camera, z down, the camera level."""
    z = np.subtract(to, at) / np.linalg.norm(np.subtract(to, at))
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    P = np.eye(4)
    P[:3, :3] = np.stack([x, np.cross(z, x), z])
    P[:3, 3] = -P[:3, :3] @ at
    return P


def cast(P, stand=STAND):
    """(depth, whose each pixel is: the number in `stand`, -1 the room) from the pose P."""
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones((H, W))], -1) @ P[:3, :3]
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    c = -P[:3, :3].T @ P[:3, 3]
    best, who = np.maximum((np.array(ROOM[0]) - c) / d, (np.array(ROOM[1]) - c) / d).min(-1), np.full((H, W), -1)
    for i, (_, low, high) in enumerate(stand):
        a, b = (np.array(low) - c) / d, (np.array(high) - c) / d
        near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        k = (near < far) & (near > 0) & (near < best)
        best[k], who[k] = near[k], i
    return best, who


def surface(stand=STAND, step=0.0125):
    """Points all over the room and what stands in it, as a scan leaves them: a few mm off."""
    out = []
    for low, high in [ROOM, *((a, b) for _, a, b in stand)]:
        low, high = np.array(low, float), np.array(high, float)
        for axis in range(3):
            a, b = [k for k in range(3) if k != axis]
            x, y = np.meshgrid(np.arange(low[a], high[a], step), np.arange(low[b], high[b], step))
            for side in (low, high):
                p = np.zeros((x.size, 3))
                p[:, a], p[:, b], p[:, axis] = x.ravel(), y.ravel(), side[axis]
                out.append(p)
    return np.concatenate(out) + np.random.default_rng(0).normal(0, 0.002, (sum(map(len, out)), 3))


def shares(name, sure=0.7):
    p = np.full(len(NAMES), (1 - sure) / (len(NAMES) - 1))
    p[NAMES.index(name)] = sure
    return p


def told(who, stand=STAND, called=lambda i: None):
    """What nets would say of a picture: a piece for each thing in it."""
    ids = [i for i in range(len(stand)) if (who == i).sum() > 45]
    return np.stack([who == i for i in ids]) if ids else np.zeros((0, H, W), bool), np.array([shares(called(i) or stand[i][0]) for i in ids]).reshape(-1, len(NAMES)), np.full(len(ids), 0.8)


def way(n=24):
    """All round the room, looking down, and once more from the other side after a minute, looking level."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = [(i, 0.4 * i, looking((0.3 * np.cos(x), 0.3 * np.sin(x), -0.7), (2 * np.cos(x), 1.6 * np.sin(x), 0.1))) for i, x in enumerate(a)]
    return out + [(100 + i, 90 + 0.4 * i, looking((-0.4 * np.cos(x), -0.4 * np.sin(x), -0.6), (2 * np.cos(x), 1.6 * np.sin(x), -0.4))) for i, x in enumerate(a)]


def every(who, stand=STAND):
    """The name of every pixel: the room is told right, and what stands in it."""
    return np.array([NAMES.index(n) for n, _, _ in stand] + [NAMES.index("wall")])[who]


def walked(called=lambda n, i: None, more=lambda who, m, p, t: (m, p, t)):
    P = surface()
    things = Things(P, np.array([-p[:3, :3].T @ p[:3, 3] for _, _, p in way()]), (5.0, -2.0))
    for n, t, pose in way():
        depth, who = cast(pose)
        things.see(Picture(n, t, depth, K, pose), *more(who, *told(who, called=lambda i: called(n, i))), every(who))
    return P, things


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    P, things = walked()
    folder = tmp_path_factory.mktemp("room")
    things.write(folder)
    return P, json.loads((folder / "things.json").read_text(encoding="utf8")), np.fromfile(folder / "things.bin", "<u2")


def test_each_thing_is_there_once_though_it_was_left_and_met_again(room):
    P, told, of = room
    names = sorted(t["name"] for t in told["things"])
    assert names == sorted([*(s[0] for s in STAND), "wall", "floor", "ceiling"])
    assert all(t["visits"] == 2 and 0.5 < t["certainty"] < 1 for t in told["things"] if t["views"])
    assert len(of) == told["points"] == len(P)
    assert all(t["count"] == (of == t["id"]).sum() for t in told["things"])


def test_a_things_points_and_bounds_are_its_own(room):
    P, told, of = room
    for name, low, high in STAND:
        t = next(t for t in told["things"] if t["name"] == name)
        X = P[of == t["id"]]
        assert ((X > np.array(low) - 0.05) & (X < np.array(high) + 0.05)).all(1).mean() > 0.95
        middle = (np.array(low) + high) / 2 * [1, -1, -1]  # the file has z up
        assert np.abs(np.array(t["bounds"]["centre"]) - middle).max() < 0.12
        assert np.abs(np.sort(t["bounds"]["size"]) - np.sort(np.subtract(high, low))).max() < 0.12


def test_what_it_stands_on_and_hangs_on(room):
    by = {t["name"]: t for t in room[1]["things"]}
    on = lambda n: (next((t["name"] for t in room[1]["things"] if t["id"] == by[n]["parent"]), None), by[n]["by"])  # noqa: E731
    assert on("box") == on("bottle") == ("table", "stands on")
    assert on("chair") == ("floor", "stands on")
    assert on("panel") == ("wall", "hangs on")
    assert [by[n]["group"] for n in ("wall", "table", "box")] == ["fixed", "hardly", "often"]
    assert by["wall"]["moves"]["week"] == 0 and by["table"]["moves"]["week"] < 0.02 and by["box"]["moves"]["week"] > 0.9


def test_a_name_that_is_wrong_now_and_then_is_outvoted():
    _, things = walked(lambda n, i: "speaker" if STAND[i][0] == "box" and n % 3 == 0 else None)
    label, out = things.finish()
    names = [t["name"] for t in out]
    assert names.count("box") == 1 and "speaker" not in names
    assert next(t for t in out if t["name"] == "box")["second"] == "speaker"


def test_a_piece_that_has_the_wall_in_it_does_not_take_the_wall():
    """A net draws about a frame, and all that is seen through it is in its piece."""
    def wide(who, m, p, t):
        i = [k for k, a in enumerate(p) if a.argmax() == NAMES.index("bottle")]
        for k in i:
            v, u = np.nonzero(m[k])
            m[k, max(0, v.min() - 12):v.max() + 1, max(0, u.min() - 8):u.max() + 9] = True
        return m, p, t
    P, things = walked(more=wide)
    label, out = things.finish()
    wall = next(t for t in out if t["name"] == "wall")["id"]
    on = (np.abs(P[:, 0] - 2) < 0.02) & (P[:, 2] < -0.1)
    assert (label[on] == wall).mean() > 0.9


def test_a_wall_that_a_net_calls_something_is_the_wall():
    def wrong(who, m, p, t):
        k = who == -1
        return (np.concatenate([m, k[None]]), np.concatenate([p, shares("printer")[None]]), np.r_[t, 0.9]) if k.sum() > 4000 else (m, p, t)
    _, things = walked(more=wrong)
    assert "printer" not in [t["name"] for t in things.finish()[1]]


def test_what_too_few_pictures_give_to_a_thing_is_asked_by_name(monkeypatch):
    """The bottle has a piece in one picture of five, and the map sees it always: it gets what it was given once."""
    low, high = next((a, b) for n, a, b in STAND if n == "bottle")

    def share():
        count = iter(range(1000))

        def seldom(who, m, p, t):
            k = np.full(len(p), next(count) % 5 == 0) | (p.argmax(1) != NAMES.index("bottle"))
            return m[k], p[k], t[k]
        P, things = walked(more=seldom)
        label, out = things.finish()
        i = [t["id"] for t in out if t["name"] == "bottle"]
        return (label[((P > np.array(low) + 0.01) & (P < np.array(high) + 0.02)).all(1)] == i[0]).mean() if i else 0.0
    by_name = share()
    monkeypatch.setattr(Things, "_by_name", lambda *_: None)
    assert by_name > share() + 0.15


def test_planes_are_the_room_and_not_a_table():
    P = surface()
    N = facing(P, np.array([[0, 0, -0.7]]))
    of, _, walls = planes(P, N)
    assert len(walls) == 4
    assert (of[np.abs(P[:, 2] - 0.8) < 0.01] == 1).mean() > 0.8
    top = (np.abs(P[:, 2] + 0.03) < 0.01) & (P[:, 0] > 1) & (P[:, 0] < 1.8) & (np.abs(P[:, 1]) < 0.5)
    assert (of[top] == -1).mean() > 0.95


def test_nothing_seen_is_no_thing(tmp_path):
    things = Things(surface(), np.array([[0, 0, -0.7]]))
    things.see(Picture(0, 0.0, cast(looking((0, 0, -0.7), (2, 0, 0)))[0], K, looking((0, 0, -0.7), (2, 0, 0))), np.zeros((0, 10, 10), bool), np.zeros((0, len(NAMES))), np.zeros(0), np.full((10, 10), -1))
    things.write(tmp_path)
    told = json.loads((tmp_path / "things.json").read_text(encoding="utf8"))
    assert {t["name"] for t in told["things"]} <= {"wall", "floor", "ceiling"}


def test_it_moves_with_what_it_stands_on():
    things = [{"name": "chair", "by": None, "parent": None}, {"name": "monitor", "by": "stands on", "parent": 0}, {"name": "monitor", "by": None, "parent": None}]
    assert moves(things, 1) > moves(things, 0) > moves(things, 2)


# ── names.py, without its nets ──

def test_every_name_is_asked_for_and_known():
    assert list(ASKED) == list(SAID) == list(KINDS) == NAMES and NAMES[:3] == ["wall", "floor", "ceiling"] and NAMES[-1] == "other"
    assert set(ADE) <= set(NAMES)
    words = [w for a in ASKED.values() for w in split(a)]
    assert len(set(words)) == len(words)


def test_a_blurred_picture_is_less_sharp_and_a_dark_one_is_not():
    im = np.random.default_rng(0).integers(60, 250, (60, 80), np.uint8).repeat(8, 0).repeat(8, 1)
    jpg = lambda a: cv2.imencode(".jpg", a)[1].tobytes()  # noqa: E731
    clear, blurred, dark = (sharpness(jpg(a)) for a in (im, cv2.GaussianBlur(im, (0, 0), 4), im // 2))
    assert blurred < 0.6 * clear and dark > 0.8 * clear


def made_up(live=True):
    n = Names.__new__(Names)
    n.device, n.live, n.kind = "cpu", live, torch.float32
    n.voices, n.sharp, n.trust = WEIGHTS["live" if live else "after"]
    return n


def test_a_piece_is_called_by_the_detector_and_by_what_is_under_it():
    n, c = made_up(), NAMES.index
    every = torch.zeros((len(NAMES), 40, 60))
    every[c("table")] = 0.9
    mask = torch.zeros((2, 40, 60), dtype=torch.bool)
    mask[0, 5:15, 5:20], mask[1, 20:35, 10:50] = True, True
    score = torch.zeros((2, len(NAMES)))
    score[0, c("box")], score[1, c("lamp")] = 0.6, 0.02
    p, trust = n._called(None, mask.float() - 0.5, torch.tensor([0.95, 0.6]), score, every)
    assert p.argmax(1).tolist() == [c("box"), c("table")]  # a doubtful detector gives way to what is under the piece
    assert torch.allclose(p.sum(1), torch.ones(2)) and trust[0] > trust[1]


def test_what_only_the_map_names_is_a_piece_too():
    n, c = made_up(), NAMES.index
    every = torch.zeros((len(NAMES), 60, 80))
    every[c("wall")] = 0.9
    every[:, 20:50, 10:60] = 0
    every[c("table"), 20:50, 10:60] = 0.9
    none = torch.zeros((0, 60, 80), dtype=torch.bool)
    mask, p, _, name = n._left(none, torch.zeros((0, len(NAMES))), torch.zeros(0), every)
    assert name[0, 0] == c("wall") and name[30, 30] == c("table")
    assert len(mask) == 1 and p[0].argmax() == c("table") and mask[0].sum() == 30 * 50
    again = n._left(mask, p, torch.tensor([0.9]), every)[0]
    assert len(again) == 0  # there is one of that name there already


def test_of_two_that_are_the_same_the_better_stays():
    same = torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=torch.bool)
    assert alone(same, torch.tensor([0.4, 0.9, 0.1])).tolist() == [1, 2]
    on = torch.zeros((1, 9, 9), dtype=torch.bool)
    on[0, 2:5, 3:8] = True
    assert bounds(on).tolist() == [[3, 2, 8, 5]]
