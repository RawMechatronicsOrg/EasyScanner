"""A finished room labelled: what build.py leaves of a walk, and what becomes of it, in a room and by nets made up here. No nets, no card."""

import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label  # noqa: E402
import names  # noqa: E402
from fuse import Room  # noqa: E402
from settle import Frame, Mend  # noqa: E402
from skin import BLOCK, FINE, Pictures, Skin  # noqa: E402
from test_things import STAND, F, H, K, W, cast, every, told, way  # noqa: E402

LENS = {"fx": 8 * F, "fy": 8 * F, "cx": 4 * W, "cy": 4 * H, "dist": [0.0] * 5, "width": 8 * W, "height": 8 * H}
OFF = 0.9  # the net has everything a tenth too near, the laser knows better


def test_of_every_moment_the_sharpest_picture_is_kept():
    rng, a = np.random.default_rng(0), label.Album()
    sharp = rng.integers(0, 255, (120, 160, 3), np.uint8)
    dull = cv2.GaussianBlur(sharp, (0, 0), 3)
    a.put(1, 0.05, dull), a.put(2, 0.15, sharp), a.put(3, 0.30, dull), a.put(4, 0.50, cv2.imencode(".jpg", dull)[1].tobytes())
    got = a.all()
    assert sorted(got) == [2, 4] and all(x[:2] == b"\xff\xd8" for x in got.values())


@pytest.fixture(scope="module")
def left(tmp_path_factory):
    """The folder of a room as build.py leaves it."""
    out, room, frames, lines = tmp_path_factory.mktemp("room"), Room((-2.2, -1.7, -1.8), (2.2, 1.7, 1.0), 0.03, "cpu"), [], []
    for n, t, pose in way():
        depth, _ = cast(pose)
        far = np.where((depth > 0.3) & (depth < 3), depth, 0).astype(np.float32)
        room.add(far, np.full((H, W), 5.0), np.full((H, W, 3), 120, np.uint8), K, pose)
        frames.append(Frame(n, t, (OFF * depth * label.UNIT).clip(0, 65535).astype("<u2"), np.full((H, W), 5, np.uint8), np.zeros((H, W, 3), np.uint8), K, pose, np.eye(4), np.zeros((0, 2)), 0))
        v, u = np.mgrid[3:H - 3:4, 3:W - 3:2].reshape(2, -1)
        lines.append((n, t, np.c_[(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones(len(u))] * depth[v, u][:, None], pose))
    s = Skin(room, Pictures((64, 48), (4, 4), 1, "cpu"))
    while s.update(all_of_it=True):
        pass
    s.pieces = dict(sorted(s.pieces.items(), key=lambda p: p[1][0]))
    g = {"low": room.corner, "pieces": room.blocks, "side": BLOCK * room.size, "cube": room.size, "span": s.span, "step": room.size / FINE}
    (out / "room.json").write_text(json.dumps({"grid": g, "points": s.points}))
    version, body = s.since(-1, 1 << 62)
    (out / "room.bin").write_bytes(np.array([version], "<i8").tobytes() + body)
    blank = cv2.imencode(".jpg", np.full((8 * H, 8 * W, 3), 90, np.uint8))[1].tobytes()
    label.keep(out, room, frames, {n: blank for n, _, _ in way()}, Mend(), lines[1::2], lines[::2], LENS)
    return out, s


def test_what_is_left_of_a_walk_is_what_was_there(left):
    out, s = left
    z = np.load(out / "seen.npz")
    assert len(z["n"]) == len(way()) and not (out / "seen.new.npz").exists()
    # the laser has put right what the net had wrong
    d, true = z["depth"][:H * W].reshape(H, W) / label.UNIT, cast(way()[0][2])[0]
    k = (true > 0.4) & (true < 2.5)
    assert np.median(np.abs(d[k] / true[k] - 1)) < 0.02
    # the cubes as they were, and the points in the order of room.ply
    r = label.Left(z, "cpu")
    a, b = r.surface()[0], s.room.surface()[0]
    assert abs(len(a) - len(b)) < 0.02 * len(b)
    assert np.abs(label.points(out) - s.cloud()[0]).max() < 1e-3
    # and as it was left before 2026-12-31, all cubes one after the other
    pack = lambda a: np.frombuffer(zlib.compress(a.half().numpy().tobytes(), 1), np.uint8)  # noqa: E731
    old = label.Left({"low": z["low"], "size": z["size"], "dim": z["dim"], "far": pack(s.room.far), "weight": pack(s.room.weight)}, "cpu")
    assert (old.ids == r.ids).all() and all((a == b).all() for a, b in zip(old.a, r.a)) and (r.far[:] - s.room.far).abs().max() < 1e-3


class Nets:
    """Sees what is there."""
    certain = (5.0, -2.0)

    def __init__(self, home, live, device):
        self.at = iter(way())

    def __call__(self, rgb):
        assert rgb.shape == (8 * H, 8 * W, 3)
        who = cast(next(self.at)[2])[1]
        return *told(who), every(who)


def test_a_room_is_labelled(left, monkeypatch):
    out, s = left
    monkeypatch.setattr(names, "Names", Nets)
    monkeypatch.setattr(label, "Lens", lambda told, size: lambda bgr: bgr)
    n = label.label(out, "home", device="cpu")
    told_, of = json.loads((out / "things.json").read_text(encoding="utf8")), np.fromfile(out / "things.bin", "<u2")
    things = {t["id"]: t for t in told_["things"]}
    assert json.loads((out / "room.json").read_text())["things"] == n == len(things) and told_["points"] == len(of) == s.points
    assert {x[0] for x in STAND} - {"table"} <= {t["name"] for t in things.values()}  # its top is thinner than two of these coarse cubes
    walls = [t["shape"] for t in things.values() if t["name"] == "wall" and t["shape"]]
    assert len(walls) >= 3 and all(w["kind"] == "plane" and w["error_mm"]["median"] < 15 for w in walls)
    assert all(t["shape"] is None or t["refused"] is None for t in things.values())
    box = next(t for t in things.values() if t["name"] == "box")
    assert box["count"] == (of == box["id"]).sum() > 100


def other(out, folder, **new):
    """The same room elsewhere, with something else in seen.npz."""
    for f in ("room.json", "room.bin"):
        (folder / f).write_bytes((out / f).read_bytes())
    np.savez(folder / "seen.npz", **{**np.load(out / "seen.npz"), **new})
    return folder


def test_a_broken_picture_is_passed_over(left, monkeypatch, tmp_path, capsys):
    out, _ = left
    monkeypatch.setattr(names, "Names", Nets)
    monkeypatch.setattr(label, "Lens", lambda told, size: lambda bgr: bgr)
    z = np.load(out / "seen.npz")
    jpg = z["jpg"].copy()
    jpg[z["ends"][-2]:] = 0  # the last one, so that the made-up nets do not lose their place
    assert label.label(other(out, tmp_path, jpg=jpg), "home", device="cpu") > 3
    assert f"1 of {len(z['ends'])} pictures could not be read" in capsys.readouterr().out


def test_another_room_s_pictures_are_refused(left, tmp_path):
    out, _ = left
    folder = other(out, tmp_path, low=np.load(out / "seen.npz")["low"] + [0.4, 0, 0])
    with pytest.raises(ValueError, match="not of this room"):
        label.label(folder, device="cpu")
    assert not (folder / "things.json").exists()


def test_without_nets_there_are_the_planes(left):
    out, _ = left
    n = label.label(out, device="cpu")
    told_ = json.loads((out / "things.json").read_text(encoding="utf8"))["things"]
    assert n == len(told_) > 3 and (np.fromfile(out / "things.bin", "<u2") == 65535).all()
    walls = [t["shape"] for t in told_ if t["name"] == "wall"]
    assert len(walls) >= 3
    for w in walls:  # of a room of 4 x 3 m about the middle, each looking into it
        axis = int(np.argmax(np.abs(w["normal"])))
        assert axis < 2 and abs(abs(w["centre"][axis]) - (2, 1.5)[axis]) < 0.03 and w["centre"][axis] * w["normal"][axis] < 0
