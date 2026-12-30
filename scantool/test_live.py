"""What the host sees, read back: python -m pytest scantool"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live  # noqa: E402
import walk  # noqa: E402

LENS = {"fx": 1070.0, "fy": 1072.0, "cx": 744.0, "cy": 543.0, "dist": [0.1, -0.2, 0, 0, 0], "width": 1440, "height": 1080}
N, D = np.array([0.0, 0.9, 0.3]) / np.hypot(0.9, 0.3), 90.0  # the laser's plane, mm


def result(R, t, line, by_map=1.0):
    """The floats of a frame's result: the header as the engine fills it (geom.rs, euler_xyz_deg), a layer of another kind, the line."""
    A, h = R.T, np.zeros(78, "<f4")
    h[4:7] = -A @ t
    h[7:10] = np.degrees([np.arctan2(A[2, 1], A[2, 2]), np.arctan2(-A[2, 0], np.hypot(A[0, 0], A[1, 0])), np.arctan2(A[1, 0], A[0, 0])])
    h[73] = by_map
    other = np.array([[1, 2], [3, 4], [5, 6.0]], "<f4")
    h[live.DETECTED], h[live.UNSURE] = 1, 1.5
    return np.concatenate([h, [1, 2, 3], other.ravel(), [9, 2, len(line)], line.ravel()]).astype("<f4")


def test_a_frame_comes_as_the_engine_told_it(tmp_path, monkeypatch):
    (tmp_path / "live_intrinsics.json").write_text(json.dumps(LENS))
    (tmp_path / "laser_plane.json").write_text(json.dumps({"n": N.tolist(), "d": D}))
    rng = np.random.default_rng(5)
    K, dist = np.array([[LENS["fx"], 0, LENS["cx"]], [0, LENS["fy"], LENS["cy"]], [0, 0, 1]]), np.array(LENS["dist"])
    # points of the laser's plane before the camera, mm, and their pixels
    X = np.c_[rng.uniform(-400, 400, 80), np.zeros(80), rng.uniform(900, 1600, 80)]
    X[:, 1] = (D - X[:, 2] * N[2]) / N[1]
    line = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, dist)[0][:, 0]
    poses = [(cv2.Rodrigues(rng.normal(0, 1.5, 3))[0], rng.normal(0, 900, 3)) for _ in range(3)]
    grey = np.concatenate([np.full(1440 * 1080, 80, np.uint8), np.full(1440 * 1080 // 2, 128, np.uint8)]).tobytes()
    sent = [(1_000_000_000 + 33_000_000 * i, result(R, t, line, float(i != 1))) for i, (R, t) in enumerate(poses)]

    # with no board: the pose is in a part of its own, and another has been laid on the first map
    more = {}, {"part": 4, "down": [0.6, 0.0, 0.8], "laid": [{"part": 2, "r": poses[0][0].tolist(), "t": [10.0, -20.0, 30.0]}]}

    class Host(BaseHTTPRequestHandler):
        def do_GET(self):
            after = int(self.path.split("after=")[1].split("&")[0])
            assert "full=1" in self.path
            left = [s for s in sent if s[0] > after]
            body = b"" if not left else json.dumps({"ts_ns": left[0][0], "w": 1440, "h": 1080, "full_range": True, "header": 78, "floats": len(left[0][1]), **more[left[0][0] == sent[2][0]]}).encode() + b"\n" + left[0][1].tobytes() + grey
            self.send_response(200 if left else 204)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    s = HTTPServer(("127.0.0.1", 0), Host)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(live, "GONE", 0.3)
    got = []
    for x in live.Live(f"http://127.0.0.1:{s.server_port}", tmp_path).shots():
        got.append(x)
        if len(got) == len(sent):  # the host ends, and that is the end
            s.shutdown()
            s.server_close()
    assert [x.n for x in got] == [1, 2, 3] and [x.sure for x in got] == [True, False, True]
    assert [x.board for x in got] == [False, True, False] and [x.unsure for x in got][::2] == [1.5, 1.5]  # by the board: the tracker's map begins anew
    assert np.allclose([x.t for x in got], [0, 0.033, 0.066])
    assert [x.part for x in got] == [0, 0, 4] and got[0].laid == () and got[0].down is None and np.allclose(got[2].down, [0.6, 0, 0.8])
    (k, M), = got[2].laid
    assert k == 2 and np.allclose(M[:3, :3], poses[0][0]) and np.allclose(M[:3, 3], [0.01, -0.02, 0.03])
    for x, (R, t) in zip(got, poses):
        if not x.sure:  # a pose by the board or none: nothing of it goes into the room
            continue
        assert np.abs(x.pose[:3, :3] - R).max() < 1e-5 and np.abs(x.pose[:3, 3] * 1000 - t).max() < 0.02
        assert x.filmed.shape == (1080, 1440, 3) and np.abs(x.filmed.astype(int) - 80).max() <= 1
        # each point of the line in the small picture lies where it was, and as far
        lens = live.Live("", tmp_path).lens
        uv = lens.at(X[:, :2] / X[:, 2:])
        inside = (uv > 1).all(1) & (uv < [lens.w - 2, lens.h - 2]).all(1)
        o = np.argsort(line[inside, 0])
        assert len(x.line) == inside.sum() > 40
        assert np.abs(x.line[:, :2] - uv[inside][o]).max() < 0.02 and np.abs(x.line[:, 2] * 1000 - X[inside][o, 2]).max() < 0.5


def test_a_way_with_no_board_is_read_as_the_host_wrote_it(tmp_path):
    rng = np.random.default_rng(3)
    R, t = [cv2.Rodrigues(rng.normal(0, 1, 3))[0].tolist() for _ in range(4)], rng.normal(0, 900, (4, 3)).tolist()
    rows = [{"ts_ns": 10**9, "pose": "lost", "part": 0, "r": None, "t": None, "sure_mm": None}, {"ts_ns": 2 * 10**9, "pose": "map", "part": 0, "r": R[0], "t": t[0], "sure_mm": 0.4, "down": [0.1, 0, 0.99]},
            {"ts_ns": 3 * 10**9, "pose": "apart", "part": 2, "r": R[1], "t": t[1], "sure_mm": 2.0}, {"t_s": 3.0, "event": "joined", "part": 2, "r": R[3], "t": t[3]}, {"ts_ns": 4 * 10**9, "pose": "apart", "part": 2, "r": R[2], "t": t[2]}]
    (tmp_path / "boardless.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"ts_ns": 5')  # its writer died
    (tmp_path / "walk.json").write_text(json.dumps({"lens": LENS, "size": [1440, 1080], "laser_plane": {"n": N.tolist(), "d": D}}))
    w = walk.Walk(tmp_path, tmp_path / "boardless.jsonl", tmp_path / "walk.json", alone=True)
    got = [w.taken(i, None, np.zeros((0, 3)), b"") for i in range(4)]
    assert [x.sure for x in got] == [False, True, True, True] and [x.part for x in got[1:]] == [0, 2, 2] and w.length == 3 and not any(x.board for x in got)
    assert np.allclose(got[2].pose[:3, :3], R[1]) and np.allclose(got[2].pose[:3, 3] * 1000, t[1]) and [x.unsure for x in got] == [9.0, 0.4, 2.0, 9.0]
    assert [len(x.laid) for x in got] == [0, 0, 0, 1] and got[3].laid[0][0] == 2 and np.allclose(got[3].laid[0][1][:3, 3] * 1000, t[3])
    assert np.allclose(got[1].down, [0.1, 0, 0.99]) and got[2].down is None
    # with a board a pose in a part that lies nobody knows how to it is none
    assert walk.Walk(tmp_path, tmp_path / "boardless.jsonl", tmp_path / "walk.json").sure.tolist() == [False, True, False, False]
    # and an .npz of the same
    np.savez(tmp_path / "way.npz", ts=[1, 2], how=["map", "map"], part=[0, 5], R=np.array(R[:2]), T=np.array(t[:2]))
    x = walk.Walk(tmp_path, tmp_path / "way.npz", tmp_path / "walk.json").taken(1, None, np.zeros((0, 3)), b"")
    assert x.sure and x.part == 5 and np.allclose(x.pose[:3, 3] * 1000, t[1])


def test_specks_are_not_the_laser_s_line(tmp_path):
    lens = walk.Lens(LENS)
    s = lens.K[0, 0] / LENS["fx"]
    u = np.r_[np.arange(0, 400.0), np.arange(500, 530.0), np.arange(700, 900.0)] * s  # a long piece, a speck, another piece
    line = np.c_[u, np.full(len(u), 100.0), np.full(len(u), 1.5)]
    line[450:, 2] = 0.15  # what is so near is none
    got = walk.without_specks(line, lens)
    assert len(got) == 400 and got[:, 0].max() < 400 * s and not len(walk.without_specks(line[:0], lens))


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A host whose newest frame is `now[0]`, ns; `now[0]` = 0: it has none newer; `ill`: it breaks off in the middle of so many answers."""
    (tmp_path / "live_intrinsics.json").write_text(json.dumps(LENS))
    (tmp_path / "laser_plane.json").write_text(json.dumps({"n": N.tolist(), "d": D}))
    floats = result(np.eye(3), np.zeros(3), np.zeros((0, 2)), 0.0)
    begun, state = time.monotonic(), {"runs": lambda t: True, "ill": 0}

    class Host(BaseHTTPRequestHandler):
        def do_GET(self):
            t = time.monotonic() - begun
            ts = 1 + int(t * 30) * 33_333_333
            if not state["runs"](t) or ts <= int(self.path.split("after=")[1].split("&")[0]):
                self.send_response(204)
                self.send_header("Content-Length", "0")
                return self.end_headers()
            body = json.dumps({"ts_ns": ts, "w": 2, "h": 2, "full_range": True, "header": 78, "floats": len(floats)}).encode() + b"\n" + floats.tobytes() + bytes(6)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body) + (9 if state["ill"] else 0)))
            self.end_headers()
            self.wfile.write(body)
            state["ill"] = max(0, state["ill"] - 1)

        def log_message(self, *_):
            pass

    s = HTTPServer(("127.0.0.1", 0), Host)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(live, "GONE", 0.4)
    state["shots"] = live.Live(f"http://127.0.0.1:{s.server_port}", tmp_path).shots
    yield state
    s.shutdown()
    s.server_close()


def seen(shots, seconds):
    out, end = [], time.monotonic() + seconds
    for x in shots:
        out.append(x.t)
        if time.monotonic() > end:
            break
    return np.array(out)


def test_no_more_frames_are_taken_than_asked_for(host):
    for step in (2, 5):
        t = seen(host["shots"](0, None, step), 1.5)
        assert np.diff(t).min() > (step - 0.5) / 30 and 0.6 * 45 / step < len(t) <= 45 / step + 2, (step, len(t))


def test_a_phone_that_was_out_of_reach_for_a_while_comes_back(host):
    host["runs"] = lambda t: not 0.5 < t < 1.6  # longer than a host may be silent
    host["ill"] = 2
    t = seen(host["shots"](), 2.0)
    gap = np.diff(t)
    assert gap.max() > 1.0 and len(t) - gap.argmax() > 5
