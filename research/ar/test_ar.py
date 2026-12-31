"""What can be told without a phone, a walk or a card: made-up numbers whose answers are known. `python -m pytest test_ar.py`; the drawing is tried on the processor."""

import json
import struct

import cv2
import numpy as np
import promise
import pytest
import walked

LENS = {"fx": 1070.0, "fy": 1072.0, "cx": 740.0, "cy": 545.0, "dist": [0.2, -0.9, -0.001, 0.001, 1.2], "width": 1440, "height": 1080}


def sps(vui=""):
    """An H.264 baseline SPS of 960x720, its bits written by hand; `vui`: the VUI's, or none."""
    u, ue = lambda v, n: f"{v:0{n}b}", promise.ue
    b = u(66, 8) + u(0xC0, 8) + u(31, 8) + ue(0) + ue(4) + ue(2) + ue(1) + "0" + ue(59) + ue(44) + "1" + "1" + "0" + ("1" + vui if vui else "0") + "1"
    b += "0" * (-len(b) % 8)
    return bytes([0x67]) + int(b, 2).to_bytes(len(b) // 8, "big")


def test_the_promise_is_written_where_it_was_missing():
    assert promise.reorder(sps()) is None
    # a VUI as the card writes it: colours told, timing told, no restriction
    told = "0" + "0" + "1" + "101" + "0" + "0" + "0" + "1" + f"{1:032b}" + f"{60:032b}" + "1" + "0" + "0" + "0" + "0"
    for s in (sps(), sps(told)):
        assert promise.reorder(s) is None and promise.reorder(promise.promised(s)) == 0
        assert promise.promised(promise.promised(s)) == promise.promised(s)
        # nothing in it looks like a start code, whatever zeros it has
        assert all(x not in promise.promised(s) for x in (b"\0\0\0", b"\0\0\1", b"\0\0\2"))


def test_only_the_sps_of_a_picture_is_touched():
    rest = [b"\x68\xce\x3c\x80", b"\x65" + bytes(range(1, 200))]
    unit = b"".join(b"\0\0\0\1" + u for u in [sps(), *rest])
    got = promise.units(promise.with_promise(unit))
    assert got[1:] == rest and promise.reorder(got[0]) == 0
    assert promise.with_promise(b"\0\0\0\1" + rest[1]) == b"\0\0\0\1" + rest[1]


def test_a_cut_sps_is_no_endless_loop():
    with pytest.raises(ValueError):
        promise.promised(sps()[:5])


def test_a_room_is_read_as_it_was_packed(tmp_path):
    grid = {"low": [-1.0, -2.0, -0.5], "pieces": [4, 5, 6], "side": 0.24, "cube": 0.015, "span": 0.27}
    rng = np.random.default_rng(0)
    q = np.zeros(50, walked.KIND)
    q["p"], q["c"] = rng.integers(0, 65536, (50, 3)), rng.integers(0, 256, (50, 3))
    n = rng.normal(size=(50, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    # the fold of scantool/skin.py, `packed`
    m = n / np.abs(n).sum(1, keepdims=True)
    xy = np.where(m[:, 2:] < 0, (1 - np.abs(m[:, [1, 0]])) * np.where(m[:, :2] < 0, -1, 1), m[:, :2])
    q["n"] = ((xy * 0.5 + 0.5) * 255).round()
    number = 2 * 30 + 3 * 6 + 1
    (tmp_path / "room.json").write_text(json.dumps({"grid": grid}))
    (tmp_path / "room.bin").write_bytes(struct.pack("<q", 7) + struct.pack("<ii", number, 50) + q.tobytes() + struct.pack("<ii", 3, 0))
    X, N, C = walked.room(tmp_path)
    low = np.array(grid["low"]) + np.array([2, 3, 1]) * 0.24 - 0.015
    assert np.allclose(X, low + q["p"] / 65535 * 0.27, atol=1e-5) and (C == q["c"]).all()
    assert np.degrees(np.arccos((N * n).sum(1).clip(-1, 1))).max() < 1.0


def test_the_glass_is_found_by_the_rhythm(tmp_path):
    import glass

    rng = np.random.default_rng(3)
    beat = 1000 / 60
    drawn = 5000 + np.cumsum(rng.choice([1, 2, 2, 2, 3, 5], 400)) * beat + rng.uniform(0, 4, 400)
    late = 47.0
    shown = np.ceil((drawn + late - 8) / beat) * beat  # at a beat of the screen
    lost = rng.random(400) < 0.05  # some that Android does not tell of
    to_pc = -1000.0
    run = {"rows": [{"k": k, "came": float(t) - 60, "drawn_there": float(t)} for k, t in enumerate(drawn)]}
    told = {"rows": [[0, float(x) - to_pc, 0] for x in shown[~lost]], "pc_minus_page_ms": 0.0, "mono_minus_page_ms": -to_pc, "checked_ms": 0.0, "checked_to_ms": 1.0}
    for name, what in (("run", run), ("glass", told)):
        (tmp_path / name).write_text(json.dumps(what))
    got = glass.join(tmp_path / "run", tmp_path / "glass")
    true = float(np.median(shown - drawn))
    assert abs(got["from_drawn_to_glass_ms"][0] - true) < 3 and abs(got["from_coming_in_to_glass_ms"][0] - true - 60) < 3
    assert got["within_a_beat"] > 0.9 > got["at_other_lags"] + 0.2


torch = pytest.importorskip("torch")


def pose(turn=(0, 0, 0), t=(0, 0, 0)):
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = cv2.Rodrigues(np.array(turn, float))[0], t
    return P


def test_points_fall_where_opencv_says():
    from draw import Cloud
    from late import flat

    X = np.random.default_rng(1).uniform([-0.5, -0.4, 0.8], [0.5, 0.4, 2.0], (200, 3))
    lens, P = walked.Lens(LENS), pose((0.02, -0.03, 0.3), (0.05, 0.02, 0.1))
    want = cv2.projectPoints(X, P[:3, :3], P[:3, 3], lens.matrix(), np.array(LENS["dist"]))[0][:, 0]
    c = Cloud(X.astype(np.float32), np.zeros_like(X, np.float32), np.zeros((200, 3), np.uint8), device="cpu")
    uv, z, i = c.seen(P, lens, both_sides=True)
    assert len(i) > 150 and np.abs(uv.numpy() - want[i.numpy()]).max() < 0.02
    assert np.abs(flat(X @ P[:3, :3].T + P[:3, 3], lens) - want)[i.numpy()].max() < 1e-6


def wall(z, colour, step=0.005):
    x, y = np.meshgrid(np.arange(-0.6, 0.6, step), np.arange(-0.5, 0.5, step))
    X = np.stack([x, y, np.full_like(x, z)], -1).reshape(-1, 3).astype(np.float32)
    return X, np.tile(np.float32([0, 0, -1]), (len(X), 1)), np.tile(np.uint8(colour), (len(X), 1))


@pytest.mark.parametrize("near", [1.0, 0.18])
def test_the_nearest_wall_hides_the_other_and_has_no_holes(near):
    from draw import Cloud

    parts = [wall(near, (200, 0, 0)), wall(near + 0.5, (0, 0, 200))]
    c, lens = Cloud(*(np.concatenate(a) for a in zip(*parts)), device="cpu"), walked.Lens({**LENS, "dist": [0] * 5}, 0.5)
    who, deep = c.draw(pose(), lens)
    middle = np.s_[200:340, 300:420]
    assert (who[middle] >= 0).all() and (c.colours(who)[middle][..., 0] == 200).all() and torch.allclose(deep[middle], torch.tensor(near), atol=1e-4)
    # from behind nothing is seen
    assert (c.draw(pose((0, np.pi, 0), (0, 0, near + 2)), lens)[0] < 0).all()


def test_the_looks_tell_what_is_there_from_what_is_missing():
    from draw import Cloud
    from looks import LOOKS, layer, over

    X, N, C = wall(1.0, (90, 90, 90))
    k = X[:, 0] < 0
    c, lens = Cloud(X[k], N[k], C[k], device="cpu"), walked.Lens({**LENS, "cx": 719.5, "dist": [0] * 5}, 1 / 3)
    who, deep = c.draw(pose(), lens)
    there, missing = np.s_[150:210, 120:180], np.s_[150:210, 300:360]
    picture = torch.full((360, 480, 3), 120, dtype=torch.uint8)
    for look in LOOKS:
        colour, cover = layer(c, who, deep, look, float(lens.f[0]))
        assert 0 <= float(cover.min()) and float(cover.max()) <= 1
        a, b = float(cover[there].mean()), float(cover[missing].mean())
        assert (b > 0.5 and a < 0.02) if look == "veil" else (a > 0.05 and b < 0.02)
        plain = there if look == "veil" else missing
        assert (over(picture, colour, cover)[plain].int() - 120).abs().max() <= 3
        # what has not come in yet is as if it were missing
        hidden = layer(c, who, deep, look, float(lens.f[0]), torch.zeros(len(c)))[1]
        assert float(hidden[there].mean()) == pytest.approx(b, abs=0.02)


def test_the_fit_finds_a_shift():
    from fit import fine, squares

    rng = np.random.default_rng(2)
    a = cv2.GaussianBlur(rng.uniform(0, 255, (500, 600)).astype(np.float32), (0, 0), 3) * 4 % 200 + 20
    b = cv2.warpAffine(a, np.float32([[1, 0, 5.4], [0, 1, -3.2]]), (600, 500), borderMode=cv2.BORDER_REFLECT)
    ok = torch.ones((500, 600), dtype=torch.bool)
    _, off = squares(fine(torch.from_numpy(b), ok), fine(torch.from_numpy(a), ok), ok)
    assert len(off) > 40 and np.abs(np.median(off, 0) - [5.4, -3.2]).max() < 0.2


def told(file):
    """What trial.py wrote: (lines, {number of a piece: (low corner, dots)})"""
    import trial
    b, i, lines, pieces = file.read_bytes(), 0, [], {}
    while i < len(b):
        end = b.index(b"\n", i)
        lines.append(j := json.loads(b[i:end]))
        i = end + 1
        if "room" in j:
            _, side, apart, k = struct.unpack_from("<IffI", b, i)
            assert (round(side, 3), round(apart, 3)) == (trial.SIDE, 0.02)
            at = i + 16
            for _ in range(k):
                n, *low, m = struct.unpack_from("<ifffI", b, at)
                pieces[n] = np.array(low), np.frombuffer(b, trial.onphone.TOLD, m, at + 20)
                at += 20 + 8 * m
            i += j["room"]
            assert at == i
    return lines, pieces


def test_a_made_up_trial_is_a_room_and_a_way_through_it(tmp_path):
    import trial
    from argparse import Namespace
    trial.made(Namespace(file=str(tmp_path / "t"), seconds=10))
    lines, pieces = told(tmp_path / "t")
    X = np.concatenate([low + d["at"] * trial.SIDE / 255 for low, d in pieces.values()])
    assert np.allclose(X.min(0), [-2.5, -2, 0], atol=0.02) and np.allclose(X.max(0), [2.5, 2, 2.4], atol=0.02) and len(X) > 150_000
    N = np.concatenate([trial.onphone.unpacked(d["n"]) for _, d in pieces.values()])
    floor = X[:, 2] < 0.001
    assert (N[floor, 2] > 0.99).all()
    assert [k for j in lines for k in j if k in ("lost", "apart", "silent", "late_ms")] == ["late_ms", "late_ms", "lost", "apart", "silent"]
    for kind in ("room", "q"):  # each in its order; the probe asks each by itself
        t = [j["t"] for j in lines if kind in j]
        assert t == sorted(t) and t[0] == 0
    way = [j for j in lines if "q" in j]
    assert 230 < len(way) < 300 and {j["mended"] for j in way} == {0, 1} and all(abs(np.linalg.norm(j["q"]) - 1) < 1e-5 for j in way)


def test_a_phone_that_is_held_upright_looks_where_it_should():
    import trial
    R = trial.looking(np.array([0, 0, 1.5]), np.array([2.0, 0, 1.5]))
    assert np.allclose(R[:, 2], [1, 0, 0]) and np.allclose(R[:, 0], [0, 0, -1]) and np.isclose(np.linalg.det(R), 1), "the picture's x runs down the phone"


def test_marks_lie_where_the_corners_are_seen(tmp_path):
    import trial
    from argparse import Namespace
    im = np.full((1080, 1440, 3), 90, np.uint8)
    corners = [(300, 250), (1100, 300), (700, 800)]
    for x, y in corners:
        im[y:y + 120, x:x + 120] = 220
    cv2.imwrite(str(tmp_path / "f.png"), im)
    guess = {"fx": 3000.0, "fy": 3000.0, "cx": 2039.5, "cy": 1529.5, "dist": [0] * 5, "width": 4080, "height": 3060}
    (tmp_path / "h.json").write_text(json.dumps({"phone_hello": {"camera": {"video_size": [1440, 1080]}, "engine_camera": {"guess": guess}}}))
    trial.marks(Namespace(file=str(tmp_path / "m"), film=str(tmp_path / "f.png"), lens=str(tmp_path / "h.json")))
    lines, pieces = told(tmp_path / "m")
    assert [j for j in lines if "q" in j] == [{"t": 0.0, "q": [1, 0, 0, 0], "at": [0, 0, 0]}]
    X = np.concatenate([low + d["at"] * trial.SIDE / 255 for low, d in pieces.values()])
    f = 3000 * 1440 / 4080
    px = X[:, :2] / X[:, 2:] * f + [719.5, 539.5]
    assert np.allclose(X[:, 2], 2, atol=1e-3)
    near = [np.hypot(*(px - c).T) < 60 for c in corners]
    for c, k in zip(corners, near):
        assert k.sum() > 60 and np.allclose(px[k].mean(0), c, atol=4)
