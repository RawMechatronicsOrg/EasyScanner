"""The pair's tools on exactly known data. `python -m pytest research/pair/test_pair.py`, or the file by itself.

The calibration is tried on what a film of 50 s would show, worked out and not rendered: corners and lines with the errors that
rendered films have. A film of half a second is rendered too, to see that what is in it is where it should be. Only these want
torch: `-k "not rendered"` does without.
"""

import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

for threads in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(threads, "2")  # many small steps: more threads only wait for each other

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate  # noqa: E402
import evaluate  # noqa: E402
import phone_check  # noqa: E402
import scene  # noqa: E402
import synth  # noqa: E402
from phone_check import two  # noqa: E402
from shared import charuco, ply  # noqa: E402
from shared.film import Film, pictures  # noqa: E402
from shared.lens import project  # noqa: E402
from shared.space import exp, log  # noqa: E402

DOC = Path(__file__).resolve().parents[2] / "docs" / "TWO_PHONES.md"
# the mount as it is drawn, and one with nothing alike on both sides and the phones on their long side
MOUNTS = {"drawn": {}, "other": dict(baseline=160, turn_in=9, ahead=-6, laser_off=24, lying=True)}
# their films, s and from when on with the laser: all in one, and two as the guide makes them, the laser's the longer one
FILMS = {"drawn": [(50, 36)], "other": [(45, 99), (60, 1e-3)]}


class NoFilm:
    """In place of synth.Films: the frames' records without pictures."""

    def __init__(self, folder, fps, bitrate, size):
        self.folder, self.per, self.rows, self.chunk = folder, 5 * fps, [], 0

    def put(self, picture, row):
        self.rows.append(row)

    def end(self):
        for k in range(0, len(self.rows), self.per):
            self.chunk += 1
            (self.folder / f"video_{self.chunk:04d}.json").write_text(json.dumps({"chunk": self.chunk, "frames": self.rows[k : k + self.per]}))


class NoScene:
    """In place of synth.Scene and synth.Eye: nothing is drawn."""

    def __init__(self, *a):
        pass

    def surface(self, *a):
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.uint8), np.zeros(0)


def seen(folder, truth, rng, noise=0.12):
    """What `calibrate.look` would find in the capture's pictures: {eye: {time: (corners, line)}}"""
    out = {}
    w, h = scene.BOARD.size
    pair = calibrate.Pair(folder)
    for e in "ab":
        own = "" if e == "a" else "_b"
        lens, n = truth["lens_" + e], truth["sheet_" + e]
        out[e] = {}
        for i, ts in enumerate(truth["ts_" + e]):
            if ts < 0:
                continue
            R, t = truth["R" + own][i], truth["t" + own][i]
            Y = truth["corners"] @ R.T + t
            uv = project(Y, lens) + rng.normal(0, noise, (len(Y), 2))
            ok = (Y[:, 2] > 50) & (np.hypot(Y[:, 0], Y[:, 1]) < 0.95 * Y[:, 2]) & (uv > 8).all(1) & (uv < [synth.W - 9, synth.H - 9]).all(1)
            line = None
            if pair.eyes[e].metas[ts].get("laser"):
                line = drawn(R, t, lens, n, w, h, rng, noise)
            out[e][int(ts)] = ((np.nonzero(ok)[0], uv[ok]) if ok.sum() >= 4 else None), line
    return out


def drawn(R, t, lens, sheet, w, h, rng, noise):
    """The laser's line over the bent board as a camera sees it: along and across, or None where it misses the board."""
    n, d = sheet[:3], sheet[3]
    # its way over the flat sheet, then down to the paper within the plane of light
    a, b = n @ R[:, 0], n @ R[:, 1]
    g = np.linspace(-0.2, 1.2, 1500)[:, None]
    at = np.array([w / 2, h / 2]) + (d - n @ t - a * w / 2 - b * h / 2) / (a * a + b * b) * np.array([a, b]) + (g - 0.5) * 700 * np.array([-b, a]) / np.hypot(a, b)
    for _ in range(4):
        X = np.c_[at, -scene.paper(at[:, 0], h - at[:, 1])]
        at = at + ((d - (X @ R.T + t) @ n) / (a * a + b * b))[:, None] * [a, b]
    X = np.c_[at, -scene.paper(at[:, 0], h - at[:, 1])]
    Y = X @ R.T + t
    uv = project(Y, lens)
    ok = (at > 0).all(1) & (at < [w, h]).all(1) & (uv > 5).all(1) & (uv < [synth.W - 6, synth.H - 6]).all(1) & (Y[:, 2] > 60)
    if ok.sum() < 50:
        return None
    k = 1 if abs(n[0]) > abs(n[1]) else 0  # along: x of the picture, or y where the line stands
    o = np.argsort(uv[ok, k])
    along = np.arange(np.ceil(uv[ok, k].min()), uv[ok, k].max(), 4)
    return along, np.interp(along, uv[ok, k][o], uv[ok, 1 - k][o]) + rng.normal(0, 1.5 * noise, len(along))


def undrawn(out, **k):
    """A capture as synth.py makes it, but for the pictures."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(synth, "Films", NoFilm)
        m.setattr(synth, "Scene", NoScene)
        m.setattr(synth, "Eye", NoScene)
        m.setattr(synth, "yuv", lambda x: x)
        m.setattr(synth.Filming, "picture", lambda *a: None)
        m.setattr(synth, "reached", lambda *a: {})
        return synth.make(out, device="cpu", say=lambda *a, **k: None, **k)


def film(name, tmp_path_factory):
    """(captures, the first one's truth, what is seen in them, whether the line stands) of a calibration's films."""
    outs, found, truths, rng = [], {}, [], np.random.default_rng(5)
    for k, (seconds, laser_from) in enumerate(FILMS[name]):
        outs.append(undrawn(tmp_path_factory.mktemp(name) / f"film{k}", what="calib", seconds=seconds, laser_from=laser_from, mount=MOUNTS[name], seed=3))
        truths.append(dict(np.load(outs[k] / "truth.npz")))
        for e, v in seen(outs[k], truths[k], rng).items():
            # while the laser is filmed on its own, the board is hardly ever seen well
            found[k, e] = v if not k else {ts: (c if i % 3 == 0 else None, line) for i, (ts, (c, line)) in enumerate(v.items())}
    stands = bool(MOUNTS[name].get("lying"))
    return outs, truths[0], found, {"a": stands, "b": stands}


@pytest.fixture(scope="module")
def drawn_mount(tmp_path_factory):
    return film("drawn", tmp_path_factory)


@pytest.fixture(scope="module")
def other_mount(tmp_path_factory):
    return film("other", tmp_path_factory)


class Told:
    """`calibrate.look` and `calibrate.alone` as the film would have them; each phone by itself is worked out once."""

    kept = {}

    def __init__(self, m, found, stands, name):
        m.setattr(calibrate, "look", lambda *a: (found, stands))
        real = calibrate.alone

        def once(*a):
            if name not in self.kept:
                self.kept[name] = real(*a)
            return {e: dict(p) for e, p in self.kept[name].items()}  # calibrate writes into it

        m.setattr(calibrate, "alone", once)


@pytest.mark.parametrize("which", ["drawn_mount", "other_mount"])
def test_the_calibration_finds_the_mount(which, request, monkeypatch, tmp_path):
    films, truth, found, stands = request.getfixturevalue(which)
    Told(monkeypatch, found, stands, which)
    said = []
    got = calibrate.calibrate(films, tmp_path / "two", log=said.append)
    print("\n".join(said))
    if len(films) > 1:
        # the laser's film has more pictures, and too few of the board to find a lens by
        assert len(found[1, "a"]) > len(found[0, "a"]) and sum(c is not None for c, _ in found[1, "a"].values()) < 600
        assert any("the lenses from film0:" in s for s in said)
    off = evaluate.calibration(tmp_path / "two", films[0] / "two")
    print(off, "sure to", got["sure"])
    turn, shift = off["turn_deg"], off["shift_mm"]
    assert turn < 0.02 and shift < 0.15 and abs(off["size"]) < 1e-4 and off["shape_mm"] < 0.02
    assert abs(off["plane_mm"]) < 0.05 and off["plane_deg"] < 0.03
    assert np.allclose(got["b_in_a"]["t_mm"], truth["b_in_a_t"][0], atol=0.15)
    # it knows how well it knows
    assert turn < 4 * got["sure"]["turn_deg"] and shift < 4 * got["sure"]["shift_mm"] and got["sure"]["shift_mm"] < 0.15
    assert [s for s in said if s.startswith("step ")] == [f"step {k + 1} of 5: {name}" for k, name in enumerate(calibrate.STEPS)]
    # b's own files say the same as pair.json, and the lens is the one that everything was fitted with
    plane = json.loads((tmp_path / "two" / "b" / "laser_plane.json").read_text())
    plane, r, t, n = np.r_[plane["n"], plane["d"]], np.array(got["b_in_a"]["r"]), np.array(got["b_in_a"]["t_mm"]), np.array(got["laser"]["n"])
    assert np.allclose(plane, np.r_[r.T @ n, got["laser"]["d"] - n @ t], atol=1e-9)
    assert np.allclose(plane * np.sign(plane[3]), truth["sheet_b"], atol=[1e-3] * 3 + [0.1])
    for e in "ab":
        lens, told = (json.loads((tmp_path / "two" / e / x).read_text()) for x in ("live_intrinsics.json", "boardless.json"))
        assert abs(lens["fx"] / truth["lens_" + e][0] - 1) < 5e-4 and told["camera"] == {k: lens[k] for k in told["camera"]}
        assert np.abs(np.array(told["board"]["corners"]) - truth["corners"]).max() < 0.15


def refused(film):
    with pytest.raises(calibrate.NotGood) as e:
        calibrate.calibrate(film, log=lambda s: None)
    print(e.value)
    return str(e.value)


def test_a_film_that_is_no_good_is_refused_with_a_reason(drawn_mount, monkeypatch):
    (film,), truth, found, stands = drawn_mount

    def tried(change):
        with monkeypatch.context() as m:
            Told(m, {(0, e): v for e, v in change({e: found[0, e] for e in "ab"}).items()}, stands, "drawn_mount")
            return refused(film)

    # one phone looked past the board
    assert "Phone b saw the board in only" in tried(lambda f: f | {"b": {ts: (c if i < 100 else None, x) for i, (ts, (c, x)) in enumerate(f["b"].items())}})
    # the laser is off, or only a sees it
    assert "Phone b hardly saw the laser's line" in tried(lambda f: f | {"b": {ts: (c, None) for ts, (c, x) in f["b"].items()}})

    # b's clamp gave way half way through the film
    def slipped(f):
        out, times = {}, sorted(f["b"])
        for ts, (c, x) in f["b"].items():
            if c is not None and ts > times[len(times) // 2]:
                i = int(np.nonzero(truth["ts_b"] == ts)[0][0])
                turn = exp(np.radians([0.3, 0.2, 0]))
                Y = (truth["corners"][c[0]] @ truth["R_b"][i].T + truth["t_b"][i]) @ turn.T
                c = c[0], project(Y, truth["lens_b"])
            out[ts] = c, x
        return f | {"b": out}

    assert "moved against each other" in tried(slipped)

    # b's flashes counted one too many: its pictures are taken for those of 66 ms later
    lines = [json.loads(x) for x in (film / "pair.jsonl").read_text().splitlines()]
    real = calibrate.objects
    monkeypatch.setattr(calibrate, "objects", lambda f: [r | {"n": r["n"] + (r["eye"] == "b")} if r["k"] == "flash" else r for r in lines] if Path(f).name == "pair.jsonl" else real(f))
    assert "not of the same moments" in tried(lambda f: f)


def shape(o):
    """The keys of an object, and of those in it."""
    return {k: shape(v) for k, v in o.items()} if isinstance(o, dict) else [shape(v) for v in o[:1]] if isinstance(o, list) else type(o) in (int, float) and "number" or type(o).__name__


def examples():
    """The JSON of the design's two examples."""
    out = [json.loads(re.sub("…", "x", x)) for x in re.findall(r"```json\n(.*?)```", DOC.read_text(encoding="utf8"), re.S)]
    return {o["schema"]: o for o in out}


def test_the_files_are_as_the_design_says(drawn_mount):
    film = drawn_mount[0][0]
    doc = examples()
    two = json.loads((film / "two" / "pair.json").read_text())
    assert shape(two) == shape(doc["easyscanner.pair.v1"])
    pair, told = json.loads((film / "pair.json").read_text()), doc["easyscanner.pair_capture.v1"]
    assert shape({k: v for k, v in pair.items() if k != "rig"}) == shape({k: v for k, v in told.items() if k != "rig"}) and pair["rig"] is None
    flash = [json.loads(x) for x in (film / "pair.jsonl").read_text().splitlines()]
    flash = [r for r in flash if r["k"] == "flash"]
    assert all(set(r) == {"k", "eye", "ts_ns", "n", "t_ns"} for r in flash)
    for e in "ab":
        n = [r["n"] for r in flash if r["eye"] == e]
        assert n == list(range(n[0], n[0] + len(n))) and len(n) > 700
        assert {p.name for p in (film / "two" / e).iterdir()} == {"live_intrinsics.json", "laser_plane.json", "boardless.json"}


def test_a_calibration_is_judged_by_what_it_does_to_a_point(tmp_path):
    rig = synth.Rig(seed=1)
    r, t = rig.b_in_a()
    phones = {e: dict(lens=synth.LENS[e], size=(1440, 1080), phone_number=1, camera_id="0", focus=2, gyro=(np.eye(3), 0, [0, 0, 0]), acc=None, corners=scene.corners(), rms_px=0.1) for e in "ab"}
    told = dict(made_utc="", film="", sure=(0, 0), rms_mm=0, points=0, apart=(0, 0), views=0, held_out_px=0)
    calibrate.write(tmp_path / "true", calibrate.two_files(phones, scene.BOARD, (r, t), rig.plane("a"), **told))
    same = evaluate.calibration(tmp_path / "true", tmp_path / "true")
    assert max(map(abs, same.values())) < 1e-6
    n, d = rig.plane("a")
    calibrate.write(tmp_path / "off", calibrate.two_files(phones, scene.BOARD, (exp([0, 1e-3, 0]) @ r, t * 1.01), (n, d + 0.3), **told))
    off = evaluate.calibration(tmp_path / "off", tmp_path / "true")
    assert abs(off["turn_deg"] - 0.0573) < 1e-3 and abs(off["baseline_mm"] - 0.01 * np.linalg.norm(t)) < 1e-6 and abs(off["plane_mm"] + 0.3) < 1e-6
    assert 0.008 < off["size"] < 0.012 and off["shape_mm"] > 0.02


def test_the_mount_is_the_one_that_is_drawn():
    """As the design's example has it: 180 mm across, each turned in by 12 deg, and b's lens further forward."""
    rig = synth.Rig(seed=0)
    want = examples()["easyscanner.pair.v1"]["b_in_a"]
    r, t = rig.b_in_a()
    assert np.degrees(np.linalg.norm(log(r @ np.array(want["r"]).T))) < 2 and np.linalg.norm(t - want["t_mm"]) < 16
    (na, da), (nb, db) = rig.plane("a"), rig.plane("b")
    x = np.array([30.0, -20, 400])  # in b's camera
    assert np.isclose(abs(na @ (r @ x + t) - da), abs(nb @ x - db))
    # the sheet passes between the cameras, and each has it on its own side
    assert 70 < da < 100 and 70 < db < 100 and na[1] < 0 < nb[1]


def test_what_is_rendered_is_where_it_should_be(tmp_path):
    out = synth.make(tmp_path / "film", what="calib", seconds=0.55, dark=0.2, laser_from=0.28, device="cpu", tile=256, size=8, say=lambda *a, **k: None)
    truth, detector = np.load(out / "truth.npz"), scene.BOARD.detector()
    pair = calibrate.Pair(out)
    lit = 0
    for e, own in (("a", ""), ("b", "_b")):
        film = Film(out / e)
        frames = [(r, im) for v in film.videos for _, r, im in pictures(v)]
        assert len(frames) == 8
        for r, im in frames:
            if r["ts_ns"] not in pair.lit[e]:
                assert im.mean() < 60 and "flash_at_ns" not in r
                continue
            i = int(np.nonzero(truth["ts_" + e] == r["ts_ns"])[0][0])
            R, t, lens = truth["R" + own][i], truth["t" + own][i], truth["lens_" + e]
            ids, uv = charuco.corners(im[..., 1], detector)
            off = uv - project(truth["corners"][ids] @ R.T + t, lens)
            assert len(ids) > 20 and np.median(np.linalg.norm(off, axis=1)) < 0.4
            if r["laser"]:
                lit += 1
                want = drawn(R, t, lens, truth["sheet_" + e], *scene.BOARD.size, np.random.default_rng(0), 0)
                at, strong, rival, width = calibrate.stripes.line(im, "green", False, None)
                k = want[0].astype(int)
                ok = (strong[k] > 18) & (rival[k] < 0.5 * strong[k])
                assert ok.mean() > 0.8 and abs(np.median(at[k][ok] - want[1][ok])) < 0.15
    assert lit >= 6


def test_a_cloud_of_the_rendered_scene_is_judged_by_what_is_wrong_with_it(tmp_path):
    s = scene.Scene("desk", device="cpu", tile=64)
    P, N, part, mm2 = s.surface((3.0, 1.2, 12.0), 480)
    assert np.abs(s.distance(P)).max() < 1e-3 and (s.distance(P + 0.5 * N) > 0.2).mean() > 0.99
    lit = (P[:, 2] > 5).astype(np.uint8)
    synth.truth_ply(tmp_path / "truth.ply", P, N, dict(part=part, mm2=mm2, seen_a=np.ones(len(P), np.uint8), lit_a=lit))
    surface = evaluate.Surface(tmp_path)
    rng = np.random.default_rng(1)
    body = part == scene.OBJECT
    ply.write(tmp_path / "good.ply", (P + 0.1 * N)[body])
    good = evaluate.result(tmp_path / "good.ply", None, surface)
    assert abs(good["body"]["median"] - 0.1) < 0.01 and good["of_lit"][0] > 0.99 and good["body"]["over_1mm"] < 0.01
    # half of it only, noisy, some of it far off, and all of it moved
    half = P[body & (P[:, 0] > 178)]
    Q = np.r_[half + rng.normal(0, 0.2, half.shape) + [0, 0.8, 0], P[:200] + [0, 0, 300]]
    ply.write(tmp_path / "bad.ply", Q)
    bad = evaluate.result(tmp_path / "bad.ply", None, surface)
    assert bad["stray"] > 0 and 0.2 < bad["of_seen"][0] < bad["of_seen"][1] < 0.8 and bad["body_laid"]["median"] < bad["body"]["median"] and 0.5 < bad["moved_mm"] < 1.1
    assert "over 1 mm" in evaluate.table({"good": good, "bad": bad})


def test_the_poses_are_held_against_the_same_moments(tmp_path):
    ns = 10**12 + 66_000_000 * np.arange(50)
    R, t = np.array([exp([0.1 * k / 50, 0.2, 0]) for k in range(50)]), np.tile([-170.0, -220, 380], (50, 1))
    np.savez(tmp_path / "truth.npz", t_ns=ns, ts_a=ns - 30_000_000, R=R, t=t)
    rows = [dict(n=5 + k, t_ns=int(ns[k]) + 1000, r=R[k].tolist(), t=(t[k] + [0, 0, 1.0]).tolist()) if k % 10 else dict(n=5 + k, t_ns=int(ns[k]), by=None, r=None, t=None) for k in range(50)]
    (tmp_path / "joint.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = evaluate.poses(evaluate.told(tmp_path), tmp_path, True)
    assert got["frames"] == 50 and got["without"] == 5 and abs(got["place_mm"]["median"] - 1) < 1e-6 and got["turn_deg"]["most"] < 1e-4 and abs(got["body_mm"]["p95"] - 1) < 1e-6


def test_a_pose_of_a_part_counts_once_the_part_is_laid(tmp_path):
    ns = 10**12 + 33_000_000 * np.arange(40)
    R, t = np.array([exp([0.1 * k / 40, 0.2, 0]) for k in range(40)]), np.tile([-170.0, -220, 380], (40, 1))
    np.savez(tmp_path / "truth.npz", t_ns=ns, ts_a=ns, R=R, t=t)
    A, b = exp([0.3, -0.2, 0.5]), np.array([40.0, -10, 25])  # map = A part + b
    row = lambda k, pose, R, t, **more: dict(ts_ns=int(ns[k]), t_s=k / 30, pose=pose, r=R.tolist(), t=t.tolist(), **more)  # noqa: E731
    apart = lambda k, n: row(k, "apart", R[k] @ A, t[k] + R[k] @ b, part=n)  # noqa: E731
    lines = [row(k, "map", R[k], t[k]) for k in range(20)] + [apart(k, 1) for k in range(20, 30)] + [dict(t_s=1.0, event="joined", part=1, r=A.tolist(), t=b.tolist())]
    lines += [apart(k, 2) for k in range(30, 40)]  # never laid
    (tmp_path / "boardless.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    got = evaluate.poses(evaluate.told(tmp_path), tmp_path, False)
    assert got["frames"] == 40 and got["without"] == 10 and got["place_mm"]["most"] < 1e-6 and got["turn_deg"]["most"] < 1e-4
    assert "10 (25.0 %)" in evaluate.table({"one": {"poses": got}})


def test_the_room_is_as_bright_for_one_phone_as_for_two(monkeypatch):
    seen = []

    class Meter(NoScene):
        ambient = lambda self, R, C, light: seen.append(light.room) or 0
        flash = lambda self, R, t, light: 0
        develop = lambda self, im: im

    monkeypatch.setattr(synth, "Scene", NoScene)
    monkeypatch.setattr(synth, "Eye", Meter)
    for fps, eyes in ((30, "a"), (15, "ab")):
        f = synth.Filming(seconds=1, fps=fps, eyes=eyes, device="cpu")
        f.picture(f.phones[0], 3, f.shots[3][0])
    assert abs(seen[0] - 0.1) < 0.002 and abs(seen[1] / seen[0] - 2) < 0.02


def test_a_phone_that_drops_out_is_told_with_its_time(tmp_path):
    out = undrawn(tmp_path / "film", seconds=9, gone=("b", 3.0, 2.0))
    truth, rows = np.load(out / "truth.npz"), [json.loads(x) for x in (out / "pair.jsonl").read_text().splitlines()]
    gone, back = (next(r for r in rows if r["k"] == k) for k in ("gone", "back"))
    a, b = ([r["t_ns"] for r in rows if r["k"] == "flash" and r["eye"] == e] for e in "ab")
    assert gone["eye"] == back["eye"] == "b" and 1.99e9 < back["t_ns"] - gone["t_ns"] < 2.01e9
    # on the clock of the flashes: b's stop there and begin there, a's go on
    assert not [t for t in b if gone["t_ns"] < t < back["t_ns"]] and 28 < len([t for t in a if gone["t_ns"] < t < back["t_ns"]]) < 32
    assert min(back["t_ns"] - t for t in b if t < gone["t_ns"]) < 2.2e9 and [r["k"] for r in rows if r["k"] != "flash"] == ["strobe", "gone", "back"]
    assert (truth["ts_b"] < 0).sum() >= 30
    # the true calibration does not say that it is perfect: nought is taken for not told
    assert json.loads((out / "pair.json").read_text())["rig"]["sure"] == {"turn_deg": 0.01, "shift_mm": 0.05}


STATUS = {"app": "easyscanner", "protocol": "easyscanner.hosted", "protocol_version": 1, "app_version": "0.7.0", "state": "ready", "last_error": None, "device": {"manufacturer": "samsung", "model": "SM-A236B", "sdk_int": 34, "thermal": "none"}}
CAN = {"camera_id": "0", "lens": "main", "manual_sensor": True, "exposure_range_ns": [10000, 500000000], "stream": {"version": 1, "port": 8081, "imu": {"kinds": [1, 2, 3, 4], "max_hz": 500}, "clock": True}, "stream_refusal": None}


def asked(status, can, monkeypatch, capsys, *more):
    """What phone_check.py says of a phone that answers so: (exit code, text)"""
    class Phone(BaseHTTPRequestHandler):
        def do_GET(self):
            b = json.dumps({"/status": status, "/capabilities": can}[self.path]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Phone)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(sys, "argv", ["phone_check.py", f"http://127.0.0.1:{server.server_port}", *more])
    with pytest.raises(SystemExit) as e:
        phone_check.main()
    server.shutdown()
    server.server_close()
    return int(e.value.code), capsys.readouterr().out


def test_a_phone_is_told_whether_it_will_do(monkeypatch, capsys):
    code, said = asked(STATUS, CAN, monkeypatch, capsys)
    assert code == 0 and "It will do" in said and f"Readouts of 29.65 and 29.65 ms: {two.fastest(29.65, 29.65, two.LASER)} frames a second" in said and "NO " not in said
    assert re.search("^look .*Optical stabilisation: it tells that only once it streams", said, re.M)
    code, said = asked(STATUS, CAN, monkeypatch, capsys, "--readouts", "29.65", "10")
    assert code == 0 and f"{two.fastest(29.65, 10, two.LASER)} frames a second" in said and said.count("Readouts") == 1
    # the two of the old scanner: no manual exposure, and one without a gyroscope
    code, said = asked(STATUS, CAN | {"manual_sensor": False, "stream": None, "stream_refusal": "no manual exposure"}, monkeypatch, capsys)
    assert code == 1 and "Manual exposure: no" in said and "no manual exposure" in said and "will not do" in said
    # one that promises nothing and is tried by the app: not yet, borne out, and found to hold only what it meters
    for by_hand, line in ((None, "look Manual exposure: not known yet"), (True, "ok   Manual exposure: yes. The phone does not promise it"), (False, "look Manual exposure: no, it only holds")):
        code, said = asked(STATUS, CAN | {"manual_sensor": False, "exposure_by_trial": True, "exposure_by_hand": by_hand}, monkeypatch, capsys)
        assert code == 0 and re.search("^" + re.escape(line), said, re.M)
    code, said = asked(STATUS, CAN | {"stream": CAN["stream"] | {"imu": {"kinds": [2]}}}, monkeypatch, capsys)
    assert code == 1 and "Gyroscope: no" in said and "Accelerometer: yes" in said
    code, said = asked({"app": "something else"}, {}, monkeypatch, capsys)
    assert code == 1 and "not EasyScanner" in said


def test_a_phone_that_only_says_it_obeys_is_found_out_by_its_pictures():
    assert phone_check.obeys(0.2, 0.1, 0.05, 0.05)[0] is True
    assert phone_check.obeys(0.2, 0.13, 0.08, 0.08)[0] is True  # a picture's curve is not a plain power
    assert phone_check.obeys(0.2, 0.2, 0.2, 0.2)[0] is False
    assert phone_check.obeys(0.2, 0.1, 0.1, 0.05)[0] is False
    assert phone_check.obeys(0.2, 0.1, 0.05, 0.2)[0] is False  # the ISO it repeats and leaves where it was
    assert phone_check.obeys(0.001, 0.001, 0.001, 0.001)[0] is None
    assert phone_check.obeys(0.2, 0.1, 0.05, 0.05, burnt=0.3)[0] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
