"""The parts on exactly known data: python -m pytest scantool"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from farm import EVEN, Farm, Job  # noqa: E402
from fuse import Room  # noqa: E402
from lines import Lines, put_right  # noqa: E402
from walk import TURNS, Rays, quarters, turned  # noqa: E402


@pytest.mark.parametrize("k", range(4))
def test_a_turned_picture_shows_the_same_world(k):
    h, w = 378, 504
    K = np.array([[370.0, 0, 250], [0, 372, 187], [0, 0, 1]])
    rng = np.random.default_rng(k)
    # the camera held so that `k` quarters bring the world's down (0, 0, 1) down in the picture
    level = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = TURNS[k].T @ level, [0.1, -0.2, 0.3]
    X = rng.uniform([-0.5, -3, -0.4], [0.5, -1.5, 0.4], (200, 3))
    Y = X @ pose[:3, :3].T + pose[:3, 3]
    uv = (Y[:, :2] / Y[:, 2:]) * K[[0, 1], [0, 1]] + K[:2, 2]
    ok = (Y[:, 2] > 0.2) & (uv > 1).all(1) & (uv < [w - 2, h - 2]).all(1)
    X, uv, Y = X[ok], uv[ok], Y[ok]
    assert len(X) > 10
    im = np.zeros((h, w, 3), np.uint8)
    at = uv.round().astype(int)
    im[at[:, 1], at[:, 0]] = np.arange(1, len(X) + 1)[:, None] % 250 + 1
    assert quarters(pose) == k
    im2, K2, pose2, line2 = turned(im, K, pose, np.c_[at, Y[:, 2]], k)
    assert im2.shape[:2] == ((h, w) if k % 2 == 0 else (w, h))
    Y2 = X @ pose2[:3, :3].T + pose2[:3, 3]
    uv2 = (Y2[:, :2] / Y2[:, 2:]) * K2[[0, 1], [0, 1]] + K2[:2, 2]
    assert np.abs(uv2 - line2[:, :2]).max() < 0.51 and np.abs(Y2[:, 2] - line2[:, 2]).max() < 1e-9
    at2 = line2[:, :2].round().astype(int)
    assert (im2[at2[:, 1], at2[:, 0]] == im[at[:, 1], at[:, 0]]).all()


# ── the laser as the ruler ──


def test_the_laser_s_plane_is_the_same_whichever_way_its_normal_looks():
    lens = {"fx": 1070.0, "fy": 1072.0, "cx": 744.0, "cy": 543.0, "dist": [0.1, -0.2, 0, 0, 0]}
    n = np.array([0.36, 0.91, 0.17]) / np.linalg.norm([0.36, 0.91, 0.17])
    a, b = (Rays({"lens": lens, "size": (1440, 1080), "laser_plane": {"n": (s * n).tolist(), "d": s * 82.7}}) for s in (1, -1))
    assert np.allclose(a.n, b.n) and a.d == b.d == 82.7


def test_a_depth_that_is_stretched_shifted_and_tilted_is_put_right():
    rng = np.random.default_rng(0)
    h, w = 252, 189
    v, u = np.mgrid[0:h, 0:w]
    true = 1.2 + 0.3 * np.sin(u / 25) + 0.2 * (v > 120)
    told = 1 / ((1 / true - 0.1 - 0.08 * (u / w * 2 - 1) + 0.05 * (v / h * 2 - 1)) / 1.4)
    uv = rng.uniform([1, 1], [w - 2, h - 2], (1500, 2))
    z = true[uv[:, 1].astype(int), uv[:, 0].astype(int)] * (1 + rng.normal(0, 0.003, 1500))
    z[::6] += rng.uniform(0.2, 1, len(z[::6]))  # what stands behind something
    out, off = put_right(told.astype(np.float32), uv, z)
    assert np.median(np.abs(out - true)) < 0.004 and np.abs(out - true).max() < 0.05 and off < 0.01
    assert np.median(np.abs(told - true)) > 0.05
    assert put_right(told.astype(np.float32), uv[:20], z[:20]) is None


def test_a_line_is_where_it_was_seen_from_and_is_forgotten():
    K, pose = np.array([[370.0, 0, 250], [0, 372, 187], [0, 0, 1]]), np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 0.3]
    line = np.c_[np.arange(0, 480.0), np.full(480, 180.0), np.full(480, 1.5)]
    got = Lines()
    got.put(0.0, line, K, pose)
    uv, z = got.seen(K, pose, (378, 504))
    assert len(z) >= 18 and np.abs(uv[:, 1] - 180).max() < 1e-9 and np.abs(z - 1.5).max() < 1e-9
    got.put(100.0, line[:0], K, pose)
    assert len(got.seen(K, pose, (378, 504))[1]) == 0


# ── the room ──


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
@pytest.mark.parametrize("kind", (torch.float32, torch.float16))
def test_a_wall_seen_from_two_places_stands_where_it_is(kind):
    room, rng = Room((-1, 0, -1), (1, 2.5, 1), 0.02, kind=kind), np.random.default_rng(0)
    K = np.array([[190.0, 0, 94], [0, 190, 126], [0, 0, 1]])
    for x in (-0.2, 0.2):
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]  # looks towards -y ...
        pose[:3, :3] = np.diag([-1, 1, -1]) @ pose[:3, :3]  # ... and towards +y
        pose[:3, 3] = -pose[:3, :3] @ [x, 0, 0]
        for _ in range(4):
            depth = 1.5 + rng.normal(0, 0.01, (252, 189))
            assert room.add(depth, rng.random((252, 189)), np.full((252, 189, 3), 200, np.uint8), K, pose, who=3) > 1000
    P, C, who = room.surface()
    assert len(P) > 2000 and np.median(np.abs(P[:, 1] - 1.5)) < 0.004 and np.percentile(np.abs(P[:, 1] - 1.5), 95) < 0.02
    assert np.abs(C.astype(int) - 200).max() < 3 and (who == 3).all()
    far, weight = room.at([[0, 1.5, 0], [0, 1.2, 0], [0, 2.2, 0], [5, 1.5, 0]])  # on it, before it, behind it, outside
    assert abs(far[0]) < 0.5 and far[1] == 1 and (weight[:2] > 0).all() and (weight[2:] == 0).all()
    room.clear()
    assert not len(room.surface()[0]) and not room.changed.any()


def test_what_was_seen_once_keeps_its_full_pictures():
    from skin import AWAY, Pictures
    p, small = Pictures((64, 48), (4, 4), 12, "cpu"), np.zeros((4, 4), np.float32)

    def at(x, n):
        P = np.eye(4)
        P[0, 3] = -x
        p.put(np.full((48, 64, 3), n, np.uint8), np.eye(3), small + n, np.eye(3), P, n)
    for n in range(4):  # once along a wall, long ago
        at(0.5 * n, n)
    p.put(np.zeros((48, 64, 3), np.uint8), np.eye(3), small, np.eye(3), AWAY, 99)  # of a part that nobody knows yet where it lies
    for n in range(10, 40):  # and then before one place, for long
        at(5 + 0.01 * (n % 7), n)
    assert p.count == len(p.n) <= 12 and p.n[:5] == [0, 1, 2, 3, 99] and p.n[5:] == sorted(p.n[5:]) and p.n[-1] == 39
    for i, n in enumerate(p.n):  # each with its own
        assert n == 99 or (p.full[i] == n).all() and (p.depth[i] == n).all() and np.allclose(p.t[i], p.P[i, :3, 3])


# ── the farm ──

FAKE = """
import sys, time, os
sys.path.insert(0, {here!r})
if os.name == "nt":
    import msvcrt; msvcrt.setmode(0, os.O_BINARY); msvcrt.setmode(1, os.O_BINARY)
from wire import receive, send
import numpy as np
out, n = sys.stdout.buffer, 0
send(out, {{"ready": "a card", "single": {single}}})
while (got := receive(sys.stdin.buffer)) is not None:
    head, body = got
    n += 1
    if n == {dies}: os._exit(1)
    if n == {full}: send(out, {{"id": head["id"], "failed": "no room"}}); continue
    time.sleep({s})
    d = np.full((head["new"], 4, 3), len(body), np.uint16)
    send(out, {{"id": head["id"], "shape": d.shape, "ms": 1.0}}, d.tobytes() + (b"" if {single} else bytes(d.size)))
"""


def farm(*kinds, single=(), **k):
    here = str(Path(__file__).resolve().parent)
    return Farm([(f"w{i}", [sys.executable, "-c", FAKE.format(here=here, dies=d, full=f, s=s, single=i in single)]) for i, (d, f, s) in enumerate(kinds)], **k)


def answers(f, n, limit=20):
    got = [f.answers.get(timeout=limit) for _ in range(n)]
    assert f.answers.empty()
    return got


def test_every_job_comes_back_once_though_a_machine_goes_away():
    f = farm((4, 0, 0.02), (0, 0, 0.02), (0, 3, 0.02))
    for i in range(40):
        f.put(Job([(b"x" * (i + 1), np.eye(3), np.eye(4))], 1, i))
    got = answers(f, 40)
    assert sorted(job.about for job, *_ in got) == list(range(40))
    assert all((depth == job.about + 1).all() and depth.shape == (1, 4, 3) for job, _, depth, _ in got)  # each its own answer
    assert f.workers[0].state == "gone" and f.workers[2].state == "no room on the card" and f.left() == 0
    f.end()
    assert all(w.p.poll() is not None for w in f.workers)


def test_a_net_for_single_pictures_is_sent_the_new_ones_only_and_works_beside_the_other():
    f = farm((0, 0, 0.02), (0, 0, 0.02), single={1})
    while any(w.state == "starting" for w in f.workers):
        time.sleep(0.02)
    views = [(b"x" * n, np.eye(3) * n, np.eye(4)) for n in (1000, 100, 10, 1)]
    for i in range(10):
        f.put(Job(views, 2, i))
    got = answers(f, 10)
    assert sorted(job.about for job, *_ in got) == list(range(10)) and all(w.done for w in f.workers)
    for job, w, depth, sure in got:
        assert depth.shape == sure.shape == (2, 4, 3) and (depth == (11 if w.number else 1111)).all() and (sure == (EVEN if w.number else 0)).all()
    head, body = Job(views, 2).told(True)
    assert head["new"] == 2 and head["bytes"] == [10, 1] and [k[0][0] for k in head["K"]] == [10, 1] and len(head["poses"]) == 2 and len(body) == 11
    f.end()


def test_the_oldest_are_let_go_where_the_cards_do_not_keep_up():
    f = farm((0, 0, 0.05), most=5)
    while f.workers[0].state == "starting":
        time.sleep(0.02)
    for i in range(30):
        f.put(Job([(b"x", np.eye(3), np.eye(4))], 1, i))
    got = [job.about for job, *_ in answers(f, 7)]
    assert f.dropped == 23 and got[-5:] == list(range(25, 30))
    f.end()


def test_a_command_that_is_not_there_is_said_and_the_others_work(tmp_path):
    f = farm((0, 0, 0.01))
    g = Farm([("nobody", ["no-such-program-anywhere"]), ("w", f.workers[0].p.args)])
    assert g.workers[0].state == "gone" and "no-such-program-anywhere" in g.notes[0]
    g.put(Job([(b"x", np.eye(3), np.eye(4))], 1, 7))
    assert answers(g, 1)[0][0].about == 7
    g.end()
    f.end()


# a model that says 1 m where its picture is black and 2 m where it is white, by a lens of 300 px, and of several pictures how sure it is
MODEL = """
import torch
from types import SimpleNamespace
class Fake(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.a, self.several, self.head = torch.nn.Parameter(torch.zeros(1)), "cam_enc" in config, SimpleNamespace()
    def forward(self, x, P=None, K=None):
        assert tuple(x.shape[3:]) in (((504, 378),) if self.several else ((392, 294), (672, 504))) and x.shape[1] == (6 if self.several else 1), x.shape
        d = self.a + (x[:, :, 0].float() * 0.229 + 0.485)
        if self.several:
            P = P.clone()
            P[..., :3, 3] *= 0.2  # it saw the world as large as it is: the cameras come as multiples of their median way
        return SimpleNamespace(depth=d, depth_conf=2 * d, extrinsics=P)
create_object = Fake
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_a_worker_gives_the_depth_of_the_new_pictures_whichever_way_its_net_looks_at_them(tmp_path):
    for name, text in (("code/src/depth_anything_3/cfg.py", MODEL), ("deps/omegaconf.py", "class OmegaConf:\n    create = staticmethod(lambda x: x)\n"), ("several/config.json", '{"config": {"cam_enc": 1}}'), ("single/config.json", '{"config": {}}')):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    head = json.dumps({"model.a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    for name in ("several", "single"):
        (tmp_path / name / "model.safetensors").write_bytes(len(head).to_bytes(8, "little") + head + np.float32(1).tobytes())
    picture = np.zeros((504, 378, 3), np.uint8)
    picture[:, 189:] = 255
    jpg, views = cv2.imencode(".jpg", picture)[1].tobytes(), []
    for i in range(6):
        pose = np.eye(4)
        pose[0, 3] = 0.1 * i
        focal = 504 / 392 * (600 if i > 3 else 300)
        views.append((jpg, np.array([[focal, 0, 189], [0, focal, 252], [0, 0, 1]]), pose))
    with open(tmp_path / "log", "w+") as log:
        for name, side in (("several", None), ("single", None), ("single", 672)):
            f = Farm([(name, [sys.executable, str(Path(__file__).with_name("worker.py")), str(tmp_path), "--model", name, *(["--side", str(side)] if side else [])])], log)
            f.put(Job(views, 3))
            depth, sure = f.answers.get(timeout=120)[2:]
            f.end()
            assert depth.shape == sure.shape == (3, 252, 189)
            metres = np.array([1, 1, 1] if name == "several" else [1, 2, 2]) * (side or 392) / 392  # the longer the lens, in the net's pixels, the farther is what looks as large
            assert np.abs(depth[:, :, 5:85] - 4000 * metres[:, None, None]).max() < 60 and np.abs(depth[:, :, 105:180] - 8000 * metres[:, None, None]).max() < 60
            assert (sure == EVEN).all() if name == "single" else np.abs(sure[:, :, 5:85].astype(int) - 32).max() <= 1


def test_all_cards_share_the_work_though_one_is_faster():
    f = farm((0, 0, 0.01), (0, 0, 0.04), (0, 0, 0.04))
    while any(w.state == "starting" for w in f.workers):
        time.sleep(0.02)
    for i in range(30):  # as pictures come: each before the next
        f.put(Job([(b"x", np.eye(3), np.eye(4))], 1, i))
        time.sleep(0.03)
    answers(f, 30)
    assert min(w.done for w in f.workers) >= 7, [w.done for w in f.workers]
    f.end()
