"""The steps before the training on a made-up room, 4 x 3 x 2.5 m, one wall of it blank: python test_splat.py

No graphics card is needed. The training itself is judged on each walk, by the frames it keeps back."""

import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

import bundle
import from_walk
import screens
import seed
import turns
from common import Work, read, read_model
from frames import Finder
from poses import gaps
from shared import film  # frames puts research/ on the path

ROOM = np.array([[-2.0, 2.0], [-2.5, 0.0], [-1.5, 1.5]])      # x, y down, z
BLANK = 1      # the wall x = 2
WALK = {"size": [1440, 1080], "lens": {"fx": 1085.6, "fy": 1085.1, "cx": 745.3, "cy": 547.3, "dist": [0.1226, -0.2448, 0, 0, 0]},
        "laser_plane": {"n": [-0.37341, 0.91358, 0.16104], "d": 82.743}}


def to_wall(eye, rays):
    """How far along each ray the room's wall is."""
    with np.errstate(divide="ignore"):
        return np.where(rays > 0, (ROOM[:, 1] - eye) / rays, (ROOM[:, 0] - eye) / rays).min(-1)


def cameras(n=40):
    """The phone held upright, its pictures' right side down, turning about twice near the middle of the room."""
    out = []
    for i in range(n):
        yaw, pitch = 4 * np.pi * i / n + 0.07 * np.sin(i), 0.35 * np.sin(1.7 * i)
        z = np.array([np.cos(pitch) * np.cos(yaw), np.sin(pitch), np.cos(pitch) * np.sin(yaw)])
        x = np.array([0, 1.0, 0]) - z * z[1]
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        eye = np.array([-0.6 * np.cos(yaw), -1.25 + 0.35 * np.sin(2.3 * i), -0.4 * np.sin(yaw)])
        out.append((R, -R @ eye))
    return out


def line_seen(work, R, t, q):
    """The laser's line in the picture of a camera: for each column, where the plane meets the wall."""
    eye = -R.T @ t
    wall = to_wall(eye, (np.concatenate([q, np.ones((*q.shape[:2], 1))], 2) @ R))
    with np.errstate(divide="ignore"):
        off = 1 / wall - 1000 * (q @ work.n[:2] + work.n[2]) / work.d
    u = np.arange(work.w)
    v = np.argmax((off[:-1] > 0) & (off[1:] <= 0), 0)
    ok = (off[v, u] > 0) & (off[v + 1, u] <= 0) & (v > 3) & (v < work.h - 5)
    a, b = off[v, u], off[v + 1, u]
    f = v + a / np.where(ok, a - b, 1)
    uv = np.c_[u, f][ok]
    n = work.normal(uv)
    return np.c_[uv, work.d / (n @ work.n[:2] + work.n[2])], n


def make(folder):
    """A work folder as frames.py and poses.py leave it. COLMAP's model has a scale and a direction of its own."""
    rng = np.random.default_rng(1)
    for x in ("images", "line", "colmap/model"):
        (folder / x).mkdir(parents=True)
    (folder / "walk.json").write_text(json.dumps(WALK))
    work, cams = Work(folder), cameras()
    X, colour = [], []
    for axis in range(3):
        for side in range(2):
            wall = 2 * axis + side
            p = rng.uniform(ROOM[:, 0], ROOM[:, 1], (700, 3))
            p[:, axis] = ROOM[axis, side]
            if wall == BLANK:      # only something along its edges
                p = p[(p[:, 1] > -0.25) | (p[:, 1] < -2.3) | (np.abs(p[:, 2]) > 1.35)]
            X.append(p)
            colour.append(np.full((len(p), 3), 40 * wall + 20))
    X, colour = np.concatenate(X), np.concatenate(colour)
    turn, unit = cv2.Rodrigues(np.array([0.7, -0.4, 1.1]))[0], 0.196
    q = work.normal(np.stack(np.meshgrid(np.arange(1440.0), np.arange(1080.0)), -1)).reshape(1080, 1440, 2)
    seen, images = [[] for _ in X], []
    cv2.imwrite(str(folder / "blank.jpg"), np.full((1080, 1440, 3), 120, np.uint8))
    for i, (R, t) in enumerate(cams):
        px, n = line_seen(work, R, t, q)
        np.savez(folder / "line" / f"f{i:05d}.npz", px=np.c_[px[:, :2], px[:, 2], np.full(len(px), 50)], q=n)
        (folder / "images" / f"f{i:05d}.jpg").write_bytes((folder / "blank.jpg").read_bytes())
        x = X @ R.T + t
        uv = cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, work.K, work.dist)[0][:, 0] + rng.normal(0, 0.3, (len(X), 2))
        inside = np.abs(x[:, :2] / x[:, 2:]) < 0.75
        k = np.flatnonzero((x[:, 2] > 0.2) & inside.all(1) & (uv > 5).all(1) & (uv < [1434, 1074]).all(1))
        for j in k:
            seen[j].append(i)
        images.append((uv[k], k))
    with open(folder / "colmap/model/images.txt", "w") as f:
        for i, ((R, t), (uv, k)) in enumerate(zip(cams, images)):
            r = cv2.Rodrigues(R @ turn.T)[0][:, 0] + rng.normal(0, 2e-3, 3)
            a = np.linalg.norm(r)
            v = [np.cos(a / 2), *(np.sin(a / 2) * r / a), *(t / unit + rng.normal(0, 0.01, 3))]
            f.write(f"{i + 1} {' '.join(map(repr, map(float, v)))} 1 f{i:05d}.jpg\n")
            f.write(" ".join(f"{a:.3f} {b:.3f} {j if len(seen[j]) > 1 else -1}" for (a, b), j in zip(uv, k)) + "\n")
    with open(folder / "colmap/model/points3D.txt", "w") as f:
        for j, x in enumerate(X @ turn.T / unit + rng.normal(0, 0.01, X.shape)):
            if len(seen[j]) > 1:
                f.write(f"{j} {x[0]} {x[1]} {x[2]} {colour[j, 0]} {colour[j, 1]} {colour[j, 2]} 0.4 " + " ".join(f"{i + 1} 0" for i in seen[j]) + "\n")
    # a screen on the wall z = 1.5, its corners as they would be read off three frames
    corners = np.array([[-0.5, -1.4, 1.5], [0.3, -1.4, 1.5], [0.3, -0.9, 1.5], [-0.5, -0.9, 1.5]])
    sees = [i for i, (R, t) in enumerate(cams) if ((corners @ R.T + t)[:, 2] > 0.3).all() and (np.abs(work.flat((corners @ R.T + t)[:, :2] / (corners @ R.T + t)[:, 2:]) - [720, 540]) < [700, 520]).all()]
    assert len(sees) >= 2
    (folder / "screens.json").write_text(json.dumps([[{f"f{i:05d}": work.flat((cams[i][0] @ c + cams[i][1])[:2] / (cams[i][0] @ c + cams[i][1])[2]).tolist() for i in sees} for c in corners]]))
    return work


def test_line():
    with tempfile.TemporaryDirectory() as d:
        Path(d, "walk.json").write_text(json.dumps(WALK))
        work = Work(d)
        R, t = cameras()[3]
        q = work.normal(np.stack(np.meshgrid(np.arange(1440.0), np.arange(1080.0)), -1)).reshape(1080, 1440, 2)
        true, _ = line_seen(work, R, t, q)
        x = np.random.default_rng(0).normal(90, 3, (1080, 1440, 3)).clip(0, 255).astype(np.uint8)
        cv2.polylines(x, [np.round(true[:, :2] * 16).astype(np.int32).reshape(-1, 1, 2)], False, (170, 210, 60), 3, cv2.LINE_AA, 4)
        got, _ = Finder(work)(x)
        off = np.abs(got[:, 2] / np.interp(got[:, 0], true[:, 0], true[:, 2]) - 1)
        print(f"line: {len(got)} of {len(true)} columns, the range off by {100 * np.median(off):.2f} % (median)")
        assert len(got) > 0.9 * len(true) and np.median(off) < 0.004


def test_room():
    with tempfile.TemporaryDirectory() as d:
        work = make(Path(d))
        sys.argv = ["bundle.py", d, "--device", "cpu"]
        bundle.main()
        scene = read(work / "scene.npz")
        eye = -np.einsum("nji,nj->ni", scene["R"], scene["t"])
        true = np.array([-R.T @ t for R, t in cameras()])
        far = lambda x: np.linalg.norm(x[:, None] - x[None], axis=2)[np.triu_indices(len(x), 5)]  # noqa: E731
        size = np.median(far(eye) / far(true))
        print(f"metres: {100 * size:.2f} % of the true size; screen {np.linalg.norm(np.diff(scene['screens'][0][[0, 1, 2]], axis=0), axis=1).round(3)} m")
        assert abs(size - 1) < 0.005
        assert np.allclose(np.linalg.norm(np.diff(scene["screens"][0][[0, 1, 2]], axis=0), axis=1), [0.8, 0.5], atol=0.03)
        sys.argv = ["seed.py", d]
        seed.main()
        room = read(work / "room.npz")
        wall = (room["C"][:, 0].astype(int) - 20) // 40
        place = [np.median(room["X"][wall == k], 0) for k in range(6)]
        print(f"upright: the floor at {place[3][1]:.3f} m, {place[3][1] - place[2][1]:.3f} m under the ceiling")
        assert abs(place[3][1]) < 0.01 and abs(place[3][1] - place[2][1] - 2.5) < 0.02
        # the blank wall: where its few points and those of the wall across from it lie, the seeds fill the plane between
        axis = np.argmax(np.abs(place[BLANK] - place[0]) * [1, 0, 1])
        at = np.median(room["X"][wall == BLANK][:, axis])
        on = room["seeds"][np.abs(room["seeds"][:, axis] - at) < 0.02]
        covered = len(np.unique(np.floor(on[:, [1, 2 - axis]] / 0.1), axis=0)) / 750      # of 25 x 30 squares of 10 cm
        print(f"blank wall: {len(on)} points, {100 * covered:.0f} % of it covered")
        assert covered > 0.6
        # and nowhere do they hang in the air
        low, high = np.array([place[0][axis], place[2][1], 0]), np.array([place[1][axis], place[3][1], 0])
        other = 2 - axis
        ends = np.median(room["X"][wall == 4][:, other]), np.median(room["X"][wall == 5][:, other])
        off = np.min([np.abs(room["seeds"][:, axis] - low[0]), np.abs(room["seeds"][:, axis] - high[0]), np.abs(room["seeds"][:, 1] - low[1]), np.abs(room["seeds"][:, 1] - high[1]),
                      np.abs(room["seeds"][:, other] - ends[0]), np.abs(room["seeds"][:, other] - ends[1])], 0)
        print(f"seeds: {len(off)}, {100 * (off < 0.02).mean():.0f} % within 2 cm of a wall")
        assert (off < 0.02).mean() > 0.9


def test_gyroscope():
    """Eight frames that see almost nothing, 8 degrees off, with false points to bear them out: only the gyroscope can tell."""
    rng = np.random.default_rng(2)
    n, wrong, step = 80, range(40, 48), 0.35
    R, t = (np.array(x) for x in zip(*cameras(n)))
    X = rng.uniform(ROOM[:, 0], ROOM[:, 1], (900, 3))
    X[np.arange(900), np.arange(900) % 3] = ROOM[np.arange(900) % 3, rng.integers(0, 2, 900)]
    spin = cv2.Rodrigues(np.radians([0, 8.0, 0]))[0]
    R0 = np.array([cv2.Rodrigues(rng.normal(0, 1e-3, 3))[0] @ (spin if i in wrong else np.eye(3)) @ R[i] for i in range(n)])
    t0 = np.array([R0[i] @ R[i].T @ t[i] for i in range(n)])
    cam, pt, uv, z, start = [], [], [], [], [X + rng.normal(0, 0.003, X.shape)]
    for i in range(n):
        x = X @ R[i].T + t[i]
        k = np.flatnonzero((x[:, 2] > 0.3) & (np.abs(x[:, :2] / x[:, 2:]) < 0.65).all(1))
        k = k[:6] if i in wrong else k
        cam.append(np.full(len(k), i))
        pt.append(k)
        uv.append(x[k, :2] / x[k, 2:])
        z.append(np.where(k % 20 == 0, x[k, 2], np.nan))
    false = (np.c_[rng.uniform(-0.3, 0.3, (30, 2)), np.ones(30)] * 1.5 - t0[44]) @ R0[44]
    for i in wrong:
        x = false @ R0[i].T + t0[i]
        k = np.flatnonzero((x[:, 2] > 0.3) & (np.abs(x[:, :2] / x[:, 2:]) < 0.65).all(1))
        cam.append(np.full(len(k), i))
        pt.append(len(X) + k)
        uv.append(x[k, :2] / x[k, 2:])
        z.append(np.full(len(k), np.nan))
    cam, pt, uv, z = (np.concatenate(x) for x in (cam, pt, uv, z))
    uv += rng.normal(0, 0.3 / 1085, uv.shape)
    # what the phone's gyroscope says of it: its own axes, 30 ms late, with a bias
    axes, bias, late = cv2.Rodrigues(np.array([0.02, -0.01, 0.015]))[0] @ turns.Gyro(np.zeros((2, 4))).R, np.array([0.004, -0.003, 0.006]), 0.03
    at = np.arange(0, n * step, 0.005)
    w = np.array([-cv2.Rodrigues(R[i + 1] @ R[i].T)[0][:, 0] / step for i in range(n - 1)])[(at / step).astype(int).clip(0, n - 2)]
    rows = np.zeros(len(at), film.IMU)
    rows["t"], rows["kind"] = ((at + late) * 1e9).astype(np.int64) + 7_000_000_000, film.GYRO
    rows["x"], rows["y"], rows["z"] = (w @ axes + bias + rng.normal(0, 1e-3, w.shape)).T
    with tempfile.TemporaryDirectory() as d:
        names = [f"f{i:05d}" for i in range(n)]
        Path(d, "imu_0001.bin").write_bytes(b"ESIMU01\n" + (2).to_bytes(4, "little") + b"{}" + rows.tobytes())
        Path(d, "capture.json").write_text(json.dumps({"clocks": {"timestamp_source": "realtime"}}))
        Path(d, "walk.json").write_text(json.dumps(dict(WALK, capture=d)))
        Path(d, "picked.json").write_text(json.dumps([[x, int(i * step * 1e9) + 7_000_000_000, 0, 0] for i, x in enumerate(names)]))
        tied = turns.turns(Work(d), names, R0)
    start.append(false)
    off = {}
    for name, x in (("without", None), ("with", tied)):
        R1, *_ = bundle.solve(R0, t0, np.concatenate(start), cam, pt, uv, z, WALK["lens"]["fx"], "cpu", x)
        off[name] = max(np.degrees(np.linalg.norm(turns.log(R1[i] @ R1[20].T @ (R[i] @ R[20].T).T))) for i in wrong)
    print(f"gyroscope: eight frames 8 deg off, after the refinement {off['without']:.2f} deg without it, {off['with']:.2f} with it")
    assert off["without"] > 3 and off["with"] < 1.5


def database(file, names, points, seen):
    """As much of COLMAP's database as from_walk.py reads: every two pictures that show the same points, a tenth of them mixed up."""
    rng = np.random.default_rng(3)
    c = sqlite3.connect(file)
    c.execute("create table images (image_id integer, name text)")
    c.execute("create table keypoints (image_id integer, rows integer, cols integer, data blob)")
    c.execute("create table two_view_geometries (pair_id integer, rows integer, data blob)")
    for i, (n, x) in enumerate(zip(names, points)):
        c.execute("insert into images values (?, ?)", (i + 1, f"{n}.jpg"))
        c.execute("insert into keypoints values (?, ?, 6, ?)", (i + 1, len(x), np.c_[x, np.zeros((len(x), 4))].astype(np.float32).tobytes()))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            _, a, b = np.intersect1d(seen[i], seen[j], return_indices=True)
            wrong = rng.random(len(b)) < 0.1
            b[wrong] = rng.permutation(b[wrong])
            if len(a) >= 15:
                c.execute("insert into two_view_geometries values (?, ?, ?)", ((i + 1) * 2147483647 + j + 1, len(a), np.c_[a, b].astype(np.uint32).tobytes()))
    c.commit()
    c.close()


def test_from_walk():
    """A way that drifts by 6 cm and 3 degrees, one frame of it before a bare wall: the loops are closed, the bare one goes along."""
    rng, bare = np.random.default_rng(4), 25
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for x in ("images", "line"):
            (d / x).mkdir()
        (d / "walk.json").write_text(json.dumps(WALK))
        work, cams = Work(d), cameras()
        X = rng.uniform(ROOM[:, 0], ROOM[:, 1], (2500, 3))
        X[np.arange(len(X)), np.arange(len(X)) % 3] = ROOM[np.arange(len(X)) % 3, rng.integers(0, 2, len(X))]
        q = work.normal(np.stack(np.meshgrid(np.arange(1440.0), np.arange(1080.0)), -1)).reshape(1080, 1440, 2)
        names, points, seen, R0, t0 = [f"f{i:05d}" for i in range(len(cams))], [], [], [], []
        for i, (R, t) in enumerate(cams):
            px, n = line_seen(work, R, t, q)
            np.savez(d / "line" / f"{names[i]}.npz", px=np.c_[px, np.full(len(px), 50)], q=n)
            cv2.imwrite(str(d / "images" / f"{names[i]}.jpg"), np.full((1080, 1440, 3), 120, np.uint8))
            x = X @ R.T + t
            uv = cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, work.K, work.dist)[0][:, 0] + rng.normal(0, 0.3, (len(X), 2))
            k = np.flatnonzero((x[:, 2] > 0.2) & (np.abs(x[:, :2] / x[:, 2:]) < 0.75).all(1) & (uv > 5).all(1) & (uv < [1434, 1074]).all(1))
            k = k[:16] if i == bare else k
            points.append(uv[k])
            seen.append(k)
            part = i / len(cams)
            off = cv2.Rodrigues(np.radians(3) * part * np.array([0.5, 0.7, -0.5]))[0]
            R0.append(R @ off.T)
            t0.append(-R0[-1] @ (off @ (-R.T @ t) + 0.06 * part * np.array([1.0, 0, 0])))
        database(d / "db.db", names, points, seen)
        (d / "picked.json").write_text(json.dumps([[n, i * 10**8, 0, 0] for i, n in enumerate(names)]))
        # the tracker was not given the picture 7: it lies between two that it was, 33 ms apart
        k = np.array([i for i in range(len(cams)) for _ in range(1 + (i == 7))])
        ts, R0, t0 = k * 10**8, np.array(R0), np.array(t0)
        ts[k == 7] += [-16_000_000, 17_000_000]
        np.savez(d / "track.npz", ts=ts, T=1000 * t0[k], believed_R=R0[k], believed_T=1000 * t0[k])
        sys.argv = ["from_walk.py", str(d), "--db", str(d / "db.db"), "--way", str(d / "track.npz"), "--device", "cpu"]
        from_walk.main()
        images, points = read_model(d / "colmap" / "model")
        way = read(d / "way.npz")
        assert names[bare] not in images and len(images) == len(cams) - 1 and len(points) > 1500
        eye, true = -np.einsum("nji,nj->ni", way["R"], way["t"]), np.array([-R.T @ t for R, t in cams])
        far = lambda x: np.linalg.norm(x[:, None] - x[None], axis=2)  # noqa: E731
        off = 1000 * np.abs(far(eye) - far(true))
        rest = np.delete(np.arange(len(cams)), bare)
        print(f"from a way: the frames' distances off by {np.median(off[np.ix_(rest, rest)]):.1f} mm (median), {off[np.ix_(rest, rest)].max():.1f} the worst; the bare one's by {off[bare].max():.1f} at most")
        assert off[np.ix_(rest, rest)].max() < 6 and off[bare].max() < 15


def test_screen_mask():
    with tempfile.TemporaryDirectory() as d:
        Path(d, "walk.json").write_text(json.dumps(WALK))
        work = Work(d)
        q = np.array([[-0.3, -0.2, 1.0], [0.3, -0.2, 1.0], [0.3, 0.2, 1.0], [-0.3, 0.2, 1.0]])
        m = screens.mask(work, [q], np.eye(3), np.zeros(3))
        assert abs(m.sum() / (0.6 * 0.4 * work.K[0, 0] * work.K[1, 1]) - 1) < 0.01
        assert not screens.mask(work, [q], np.diag([1.0, -1, -1]), np.zeros(3)).any()      # behind the camera


def test_equals():
    """Two chains of cameras, each tied to the next and the second as a whole to little: a card, which factors in single precision, finds what double does."""
    rng, n = np.random.default_rng(5), 6 * 120
    J = np.zeros((n, n))
    for i in range(0, n, 6):
        J[i:i + 6, i:i + 6] = rng.normal(0, 10, (6, 6)) + 100 * np.eye(6)
        if i not in (0, n // 2):
            J[i:i + 6, i - 6:i] = -J[i:i + 6, i:i + 6]
    J[n // 2:n // 2 + 6] *= 0.03
    S, x = J.T @ J, rng.normal(0, 0.01, n)
    half = torch.tensor(np.where(np.tri(n) > 0, S, 7.0))  # what stands in the other half is not read
    for dev in ("cpu", "cuda")[:1 + torch.cuda.is_available()]:
        for bad in (0, 1)[:1 + (dev == "cuda")]:
            with mock.patch.object(torch.linalg, "cholesky_ex", (lambda F: (F, 1)) if bad else torch.linalg.cholesky_ex):  # where single precision fails it is done in double
                y = bundle.equals(half.to(dev, copy=True), torch.tensor(S @ x, device=dev)).cpu().numpy()
            assert np.abs(y - x).max() < 1e-7, (dev, bad, np.abs(y - x).max())


def test_gaps():
    there = np.ones(100, bool)
    there[40:60] = False
    assert gaps(there) == [(34, 60), (50, 65)] and gaps(np.ones(5, bool)) == []


if __name__ == "__main__":
    for t in (test_gaps, test_equals, test_screen_mask, test_line, test_gyroscope, test_from_walk, test_room):
        t()
    print("all passed")
