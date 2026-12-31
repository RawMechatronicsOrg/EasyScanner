"""A splat on top of a finished room, from end to end on a made-up one (made_up.py), where the lamp, the shadows and every colour are known: python -m pytest test_on_cloud.py

What reads the room needs no graphics card; the light and the training do, with gsplat: some minutes on an RTX 2060 SUPER."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import made_up  # noqa: E402
from scene import Scene  # noqa: E402

try:
    import torch

    card = torch.cuda.is_available()
except ImportError:
    card = False
needs_card = pytest.mark.skipif(not card, reason="needs CUDA and gsplat")


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    """The folder as build.py --seen leaves it, its poses told 4 mm wrong; and the true poses."""
    out = tmp_path_factory.mktemp("room")
    return out, np.array(made_up.make(out, wrong=0.004))


def test_a_room_is_read_as_it_was_left(room):
    s, true = Scene(room[0]), room[1]
    assert len(s) == len(true) and (s.w, s.h) == (made_up.W, made_up.H) and np.linalg.norm(s.pose[:, :3, 3] - true[:, :3, 3], axis=1).max() < 0.03
    P, N, C = s.cloud()
    wall = (np.abs(P[:, 0] - 2) < 0.02) & (np.abs(P[:, 1]) < 1) & (P[:, 2] < 0)
    assert wall.sum() > 5000 and (N[wall] @ [-1, 0, 0] > 0.95).mean() > 0.95  # the normals look into the room
    n, d = s.plane()
    assert np.degrees(np.arccos(n @ made_up.PLANE[0])) < 0.5 and abs(d - made_up.PLANE[1]) < 0.002
    i = 10
    z, K = s.depth(i)
    truth = made_up.filmed(true[i])[1]
    v, u = np.mgrid[4:z.shape[0] - 4:5, 4:z.shape[1] - 4:5].reshape(2, -1)
    a, b = ((u - K[0, 2]) / K[0, 0] * s.K[0, 0] + s.K[0, 2]).round().astype(int), ((v - K[1, 2]) / K[1, 1] * s.K[1, 1] + s.K[1, 2]).round().astype(int)
    assert np.median(np.abs(z[v, u] - truth[b, a])) < 0.02


def test_the_laser_s_line_is_masked(room):
    s = Scene(room[0])
    clean, film = made_up.filmed(room[1][10], 1 + 0.03 * np.sin(10))[0], s.picture(10).astype(float)
    green = (film - clean)[..., 1] > 25
    assert green.sum() > 300 and (s.stained(10)[green]).mean() > 0.97


def test_a_film_from_0_to_255_is_read_the_same(room, tmp_path):
    """Two films of one walk with something black and something burnt out in them: a phone's that writes 16 to 235, and one that takes the full range at its word."""
    z = dict(np.load(room[0] / "seen.npz"))
    for name, wide in (("narrow", False), ("full", True)):
        jpg = []
        for a, b in zip([0, *z["ends"][:-1]], z["ends"]):
            x = cv2.imdecode(z["jpg"][a:b], 1).astype(float)
            x[:, :40], x[:, -40:] = 16, 235
            x = (x - 16) * 255 / 219 if wide else x
            jpg.append(cv2.imencode(".jpg", x.clip(0, 255).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "seen.npz", **{**z, "jpg": np.frombuffer(b"".join(jpg), np.uint8), "ends": np.cumsum([len(x) for x in jpg])})
        for f in ("room.json", "room.bin"):
            (tmp_path / name / f).write_bytes((room[0] / f).read_bytes())
    narrow, full = Scene(tmp_path / "narrow"), Scene(tmp_path / "full")
    assert full.full and not narrow.full and not Scene(room[0]).full
    assert np.abs(full.picture(5).astype(int) - narrow.picture(5)).mean() < 1.5


def test_a_room_without_its_pictures_says_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="--seen"):
        Scene(tmp_path)


@pytest.fixture(scope="module")
def splat(room):
    """What the command leaves; in a process of its own, as it is called."""
    r = subprocess.run([sys.executable, str(HERE / "on_cloud.py"), str(room[0]), "--steps", "900", "--memory", "0.45"], capture_output=True, text=True, encoding="utf8")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return room[0] / "splat"


@needs_card
def test_the_lamp_is_found(splat):
    from light import Light

    lamp = Light.load(splat / "light.pt", "cuda:0").lamp.cpu().numpy()
    assert np.linalg.norm(lamp - made_up.LAMP) < 0.02, lamp


@needs_card
def test_what_is_left_is_the_room_in_even_light(room, splat):
    import on_cloud

    s, light, poses = on_cloud.load(splat)
    told, off, walls, deep, shadow = json.loads((splat / "splat.json").read_text()), [], [], [], []
    K = Scene(room[0]).K
    for i in range(2, 72, 7):
        _, z, dark, even = made_up.filmed(room[1][i])
        got, d, a = (x.detach().cpu().numpy() for x in on_cloud.draw(s, poses[i], K, made_up.W, made_up.H))
        there = (a > 0.9) & (np.abs(d - z) < 0.05)
        white = there & (even.min(-1) > 0.79)
        got = got / np.median(got[white], 0) * 0.8 ** (1 / 2.2)  # one white for the whole splat: which, the walk cannot tell
        off.append(np.abs(got - even ** (1 / 2.2))[there].mean()), walls.append(got[white].mean(-1)), deep.append(np.abs(d - z)[a > 0.9])
        shadow.append(got[white & dark].mean(-1))
    walls, shadow = np.concatenate(walls), np.concatenate(shadow)
    assert told["pictures"] == 72 and np.mean(off) < 0.015  # were the light to go by the splat's own depth and not by the room's, it would be some 0.018
    assert walls.std() / walls.mean() < 0.05  # as white as the room's
    assert len(shadow) > 300 and abs(np.median(shadow) / np.median(walls) - 1) < 0.05  # and where the portal's shadow went over the wall there is none
    assert np.median(np.concatenate(deep)) < 0.015


@needs_card
def test_the_file_for_viewers(splat):
    raw = (splat / "room-splat.ply").read_bytes()
    head = raw[:raw.index(b"end_header\n") + 11]
    names = [x.split()[-1] for x in head.decode().split("\n") if x.startswith("property")]
    a = np.frombuffer(raw, "<f4", offset=len(head)).reshape(-1, len(names))
    assert {"x", "opacity", "f_dc_0", "scale_2", "rot_3"} <= set(names) and np.isfinite(a).all()
    y = a[:, 1]
    assert abs(np.quantile(y, 0.99)) < 0.05 and -2.5 < np.quantile(y, 0.01) < -2.2  # y down, the floor at 0
    assert (splat / "sheet.jpg").is_file()
