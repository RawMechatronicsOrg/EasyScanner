"""A capture of a scan that never was: a known body on a bent board, the lamp, the laser, the lens, a film. What the tools
make of it is held against the body's own shape and size.

  synth.py <folder> [--body box|bracket|posts] [--down 0|180] [--frames 420]
  synth.py <folder> --pair [--rounds 3] [--sweeps 16]     two phones on one mount: <folder>/a and /b are a phone's capture each
  synth.py <folder> --judge <folder of postscan.py>
  synth.py - --reach [--body posts --frames 1800 --rounds 1 --sweeps 6]     what one phone and what two can see of a body
"""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import map_coordinates

import camera
from pair import Rig
from shared.space import log as turn_of

CAM = np.array([1081.0, 1081.0, 744.0, 545.0, 0.226, -1.0, 0, 0, 1.297])
SHEET = np.array([-0.186, 0.404, 90.35])  # y = p0 + p1 x + p2 / z
LAMP = np.array([130.0, 87.0, 64.0])
W, H = 1440, 1080
BOARD = {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}


@dataclass
class Eye:
    """A phone's camera, and in its frame, mm: the sheet of light n.x = d, where that starts from, the lamp. white: what this
    camera makes of white, linear."""
    cam: np.ndarray
    n: np.ndarray
    d: float
    source: np.ndarray
    lamp: np.ndarray
    white: tuple = (1.0, 1.0, 1.0)

    def seen_from(self, R, t, cam, white):
        """The same lights beside another camera: x_this = R x_other + t."""
        there = lambda x: R.T @ (x - t)
        return Eye(np.asarray(cam, float), R.T @ self.n, self.d - self.n @ t, there(self.source), there(self.lamp), white)


def alone():
    k = np.array([-SHEET[1], 1, -SHEET[0]])  # y - p1 x - p0 z = p2
    return [Eye(CAM, k / np.linalg.norm(k), SHEET[2] / np.linalg.norm(k), np.array([0, SHEET[2], 0]), LAMP)]


CAM_B = np.array([1124.0, 1123.0, 709.0, 551.0, 0.19, -0.82, 4e-4, -3e-4, 1.02])
APART, INWARD = 180.0, 12.0  # mm between the two, degrees each is turned to the other


def two():
    """The rig and its two eyes. The phones stand upright side by side, and their pictures lie a quarter turn to them: in the
    picture the other phone is along y, the laser's sheet between the two lies along x."""
    Ra, Rb = (camera.rotation(np.radians([[w, 0.3 * w, -0.1 * w]]))[0] for w in (INWARD, -INWARD))
    a, b = np.array([1.0, APART / 2, 0]), np.array([-2.0, -APART / 2, 3])  # x_middle = R x_phone + place
    n = np.array([0.02, 1.0, -0.015])
    middle = Eye(CAM, n / np.linalg.norm(n), 1.5, np.array([0, 1.5, 0]), np.array([75.0, 20, 15]))
    r = Rig(Ra.T @ Rb, Ra.T @ (b - a))
    return r, [middle.seen_from(Ra, a, CAM, (1.0, 1.0, 1.0)), middle.seen_from(Rb, b, CAM_B, (0.86, 0.72, 0.6))], (Ra, a)


def body(name):
    """A closed mesh, mm, about its own middle, and how it is painted: colour(points, normals) -> RGB."""
    from manifold3d import Manifold
    if name == "box":
        m = Manifold.cube((90.02, 60.05, 40.10), True)
    elif name == "posts":  # three posts on a plate: each hides the next, and light and camera reach between them from few places
        m = Manifold.cube((100, 70, 8), True).translate((0, 0, -21))
        for x, y, w in ((-32, 8, 18), (0, -14, 14), (30, 12, 16)):
            m = m + Manifold.cube((w, w, 42), True).translate((x, y, 4))
    elif name.startswith("tray"):  # walls of 1.5 mm, a floor of 2.2, a step and a post, so that it lies in one way only
        m = Manifold.cube((80, 50, 22), True) - Manifold.cube((77, 47, 22), True).translate((0, 0, 2.2))
        m = m - Manifold.cube((30, 20, 30), True).translate((40, 25, 0)) + Manifold.cube((31.5, 1.5, 22), True).translate((24.25, 15.75, 0))
        m = m + Manifold.cube((1.5, 9.25, 22), True).translate((25.75, 20.375, 0)) - Manifold.cube((8, 12, 30), True).translate((-22, -8, 0))
        m = m.rotate((180, 0, 0)) if name == "tray over" else m
    else:  # an L with a step: a hollow corner on the board, and two heights
        m = Manifold.cube((110, 30, 45), True).translate((0, -20, 0)) + Manifold.cube((35, 45, 25), True).translate((-37.5, 15, -10))
    m = m.to_mesh()

    def colour(P, N):
        base = np.where((N[:, 2] > 0.5)[:, None], [0.55, 0.2, 0.12], np.where((N[:, 2] < -0.5)[:, None], [0.5, 0.42, 0.12], [0.2, 0.3, 0.5]))
        spots = np.sin(P[:, 0] * 0.9) * np.sin(P[:, 1] * 1.1 + 1) * np.sin(P[:, 2] * 1.3 + 2)
        rough = np.sin(P[:, 0] * 2.9 + 3 * np.sin(P[:, 1])) * np.sin(P[:, 1] * 3.3 + P[:, 2] * 2.7)
        stripe = (np.abs(P[:, 0] - 18) < 3) | (np.abs(P[:, 1] + 11) < 1.5)
        return np.where(stripe[:, None], 0.75, base) * (1 + 0.25 * spots + 0.15 * rough)[:, None]
    return np.asarray(m.vert_properties)[:, :3].astype(float), np.asarray(m.tri_verts).astype(np.int64), colour


def paper(xy):
    return 1.6 * np.sin(xy[..., 0] / 95 + 0.4) * np.cos(xy[..., 1] / 120) - 0.8 * (xy[..., 0] / 360 - 0.5)


def path(n, mid, rounds=3.0, sweeps=16, upright=False):
    """Camera places: rings about the body, the view wandering over it so that the line sweeps it. `upright`: the picture's y lies
    level, not its x."""
    s = np.linspace(0, 1, n, endpoint=False)
    turn, up = 2 * np.pi * rounds * s, np.radians(np.choose((3 * s).astype(int), [38, 52, 68]))
    C = mid + 290 * np.stack([np.cos(up) * np.cos(turn), np.cos(up) * np.sin(turn), np.sin(up)], 1)
    sweep = 55 * np.sin(2 * np.pi * sweeps * s)
    R, t = [], []
    for c, a, u, w in zip(C, turn, up, sweep):
        z = mid - c
        z = z / np.linalg.norm(z)
        x = np.array([-np.sin(a), np.cos(a), 0])
        y = np.cross(z, x)
        # the line lies across the picture below its middle: the aim moves along y so that it crosses the body
        z = mid + (x * w if upright else y * (w - 45)) - c
        z /= np.linalg.norm(z)
        if upright:
            x = -y
        y = np.cross(z, x)
        r = np.stack([x, y, z])
        R.append(r)
        t.append(-r @ c)
    return np.stack(R), np.stack(t)


class Stage:
    """The body on its bent board, ready to be looked at. `down`: turned over about its long side; `turn`: about the
    upright; `at`: where on the board."""

    def __init__(self, name, down, turn, eyes, at=(170.0, 235.0)):
        self.name, (self.V, self.F, self.colour) = name, body(name)
        self.A = camera.rotation(np.radians([[0, 0, turn]]))[0] @ camera.rotation(np.radians([[down, 0, 0]]))[0]
        P = self.V @ self.A.T
        ground = float(np.median(paper(np.array(at) + P[P[:, 2] < P[:, 2].min() + 0.1][:, :2])))
        self.o = np.array([*at, ground - P[:, 2].min()])
        self.mid, self.scene = np.array([*at, ground + 0.5 * np.ptp(P[:, 2])]), o3d.t.geometry.RaycastingScene()
        put = lambda v, f: self.scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
        put(P + self.o, self.F)
        g = np.stack(np.meshgrid(np.arange(-150, 511, 6.0), np.arange(-150, 601, 6.0), indexing="ij"), -1)
        i = np.arange(g[..., 0].size).reshape(g.shape[:2])
        put(np.concatenate([g, paper(g)[..., None]], -1).reshape(-1, 3), np.concatenate([
            np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)]))
        self.w, self.h = BOARD["squares_x"] * 45, BOARD["squares_y"] * 45
        b = cv2.aruco.CharucoBoard((BOARD["squares_x"], BOARD["squares_y"]), 45.0, 33.3, cv2.aruco.getPredefinedDictionary(BOARD["dict"]))
        sheet = cv2.copyMakeBorder(b.generateImage((self.w * 6, self.h * 6)), 300, 300, 300, 300, cv2.BORDER_CONSTANT, value=255)
        self.sheet = cv2.GaussianBlur(sheet, (0, 0), 1.0).astype(np.float32) / 255
        self.eyes = eyes
        self.ray = [camera.rays(np.stack(np.meshgrid(np.arange(float(W)), np.arange(float(H))), -1), e.cam) for e in eyes]


def _start(*a):
    global stage
    cv2.setNumThreads(1)
    stage = Stage(*a)


def _one(job):
    return _frame(stage, *job)


def make(folder, name, down, frames, turn, rounds=3.0, sweeps=16):
    s = Stage(name, down, turn, alone())
    R, t = path(frames, s.mid, rounds, sweeps)
    with ProcessPoolExecutor(6, initializer=_start, initargs=(name, down, turn, s.eyes)) as ex:
        _film(Path(folder), ex, s.eyes[0], 0, R, t, np.arange(frames), 1_000_000_000_000 + STEP * np.arange(frames), plane_off=0.8)
    _truth(folder, s, R, t)


STEP = 100_000_000  # ns between flashes


def make_pair(folder, name, down, frames, turn, rounds=3.0, sweeps=16):
    """`frames` flashes, each seen by both. A frame in fifty of either is missing, and of as many nobody knows which flash it was."""
    folder, (rig, eyes, (Ra, a)), rng = Path(folder), two(), np.random.default_rng(5)
    s = Stage(name, down, turn, eyes)
    Rm, tm = path(frames, s.mid, rounds, sweeps, upright=True)
    R, t = Ra.T @ Rm, (tm - a) @ Ra  # the rig's pose is a's camera's
    ts, log = [1_000_000_000_000 + STEP * np.arange(frames), 7_000_000_000_000 + np.round(STEP * (1 + 2e-5) * np.arange(frames)).astype(np.int64)], []
    near = [e.cam + d for e, d in zip(eyes, ([4, 4, 1.5, -2, -0.05, 0.3, 0, 0, -0.6], [-3, -3, -2, 1, 0.04, -0.2, 0, 0, 0.4]))]
    with ProcessPoolExecutor(6, initializer=_start, initargs=(name, down, turn, eyes)) as ex:
        for k, e in enumerate(eyes):
            have, known = rng.random(frames) > 0.02, rng.random(frames) > 0.02
            Rk, tk = rig.camera(np.full(frames, k), R, t)
            _film(folder / "ab"[k], ex, e, k, Rk, tk, np.where(have)[0], ts[k], plane_off=0.15, near=near[k])
            log += [dict(k="flash", eye="ab"[k], ts_ns=int(ts[k][f]), n=1000 + int(f), t_ns=int(ts[0][f])) for f in np.where(have & known)[0]]
    (folder / "pair.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(log, key=lambda r: (r["n"], r["eye"]))))
    r = calibrated(rig, eyes, near)
    lens = lambda k, i: {"width": W, "height": H, "fx": float(near[k][0]), "phone_number": i}
    (folder / "pair.json").write_text(json.dumps({"schema": "easyscanner.pair_capture.v1", "pair_id": folder.name, "fps": 15, "eyes": [
        {"eye": e, "capture": e, "engine": f"{e}.engine"} for e in "ab"], "rig": {
            "schema": "easyscanner.pair.v1", "b_in_a": {"r": r.r.tolist(), "t_mm": r.t.tolist()}, "sure": {"turn_deg": 0.01, "shift_mm": 0.05},
            "baseline_mm": float(np.linalg.norm(r.t)), "laser": {"n": eyes[0].n.tolist(), "d": eyes[0].d + 0.15}, "a": lens(0, 1), "b": lens(1, 2)}}, indent=1))
    _truth(folder, s, R, t, rig_r=rig.r, rig_t=rig.t)


def calibrated(rig, eyes, near):
    """The place of b in a as a calibration with lenses that are a little off finds it: the one that fits what they see best."""
    from scipy.optimize import least_squares
    x, y, z = (v.ravel() for v in np.meshgrid(np.linspace(-90, 90, 7), np.linspace(-60, 60, 5), [230.0, 300, 380]))
    A = np.c_[x, y - (APART / 2 - 300 * np.sin(np.radians(INWARD))), z]
    B = (A - rig.t) @ rig.r
    P, Q = (camera.rays(camera.project(X, e.cam), k) for X, e, k in ((A, eyes[0], near[0]), (B, eyes[1], near[1])))

    def off(v):
        r, t = camera.rotation(v[None, :3])[0], v[3:]
        d = Q @ r.T
        c = np.cross(P, d)
        return (c @ t) / np.linalg.norm(c, axis=1) * 1100 / z  # the gap between the two rays, px
    first = np.r_[turn_of(rig.r), rig.t]
    v = least_squares(lambda v: np.r_[off(v), 10 * (np.linalg.norm(v[3:]) - np.linalg.norm(rig.t))], first).x
    return Rig(camera.rotation(v[None, :3])[0], v[3:])


def _film(folder, ex, eye, which, R, t, frames, ts, plane_off, near=None):
    from imageio_ffmpeg import get_ffmpeg_exe
    (folder / "calibration").mkdir(parents=True, exist_ok=True)
    per = 150
    log = [dict(k="open", config={"board": BOARD, "laser": {"color": "green"}})]
    film = None
    for i, (f, im) in enumerate(zip(frames, ex.map(_one, [(which, R[f], t[f], int(f)) for f in frames]))):
        if i % per == 0:
            if film:
                film.communicate()
            chunk = i // per + 1
            film = subprocess.Popen([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(folder / f"video_{chunk:04d}.mp4")],
                                    stdin=subprocess.PIPE)
            (folder / f"video_{chunk:04d}.json").write_text(json.dumps({"chunk": chunk, "frames": [{"ts_ns": int(ts[k])} for k in frames[i:i + per]]}))
        film.stdin.write(im.tobytes())
        log.append(dict(k="frame", ts_ns=int(ts[f]), meta={"flash_at_ns": 1, "laser": True}))
        if i == 0:
            log.append(dict(k="cmd", name="SCAN_START"))
    film.communicate()
    log.append(dict(k="cmd", name="SCAN_STOP"))
    (folder / "engine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    near = eye.cam + [4, 4, 1.5, -2, -0.05, 0.3, 0, 0, -0.6] if near is None else near  # the phone's own calibration is never quite right
    (folder / "calibration" / "live_intrinsics.json").write_text(json.dumps(dict(zip(("fx", "fy", "cx", "cy"), near[:4]), dist=list(near[4:]), width=W, height=H)))
    (folder / "calibration" / "laser_plane.json").write_text(json.dumps({"n": list(eye.n), "d": eye.d + plane_off}))


def _truth(folder, s, R, t, **more):
    np.savez(Path(folder) / "truth.npz", name=s.name, V=s.V, F=s.F, A=s.A, o=s.o, R=R, t=t, size=np.ptp(s.V, axis=0), **more)


def _frame(stage, which, R, t, seed):
    s, A, o, h, eye, rng = stage.scene, stage.A, stage.o, stage.h, stage.eyes[which], np.random.default_rng(seed + 1_000_000 * which)
    d, C = stage.ray[which] @ R, -R.T @ t
    r = s.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C, d.shape), d], -1).astype(np.float32)))
    z, hit = r["t_hit"].numpy(), np.isfinite(r["t_hit"].numpy())
    P, N, own = C + z[hit][:, None] * d[hit], r["primitive_normals"].numpy()[hit].astype(float), r["geometry_ids"].numpy()[hit] == 0
    N *= np.sign(-(N * d[hit]).sum(1))[:, None]
    c = np.empty((len(P), 3))
    c[own] = stage.colour((P[own] - o) @ A, N[own] @ A)
    q = P[~own]
    c[~own] = (0.035 + 0.785 * map_coordinates(stage.sheet, [(h - q[:, 1]) * 6 + 299.5, q[:, 0] * 6 + 299.5], order=1, cval=1.0))[:, None]
    lit = lambda S: (lambda v: (v, np.linalg.norm(v, axis=1)))(R.T @ (S - t) - P)
    v, far = lit(eye.lamp)
    free = ~s.test_occlusions(o3d.core.Tensor(np.c_[P + N * 0.05, v / far[:, None]].astype(np.float32)), tfar=1e3).numpy()
    e = (np.clip((N * v).sum(1) / far, 0, 1) * free + 0.35) / (far / 300) ** 2 * 0.38 + 0.06
    # the sheet starts at a point beside the lens; a line 1.3 px wide
    Y = P @ R.T + t
    v, far = lit(eye.source)
    see = ~s.test_occlusions(o3d.core.Tensor(np.c_[P + N * 0.05, v / far[:, None]].astype(np.float32)), tfar=float(far.max())).numpy()
    k = int(np.abs(eye.n[:2]).argmax())  # the way across it
    off = (Y @ eye.n - eye.d) / (Y[:, 2] * eye.n[k]) * eye.cam[k]
    line = np.exp(-(off**2) / (2 * 1.3**2)) * see * np.clip((N * v).sum(1) / far, 0.05, 1) * 1.6
    rgb = c * e[:, None] + line[:, None] * (0.25 + 0.75 * c) * [0.03, 1.0, 0.7]
    im = np.full((H, W, 3), 0.02)
    im[hit] = rgb * eye.white
    im = cv2.GaussianBlur(im, (0, 0), 0.7)
    im = np.where(im < 0.0031308, 12.92 * im, 1.055 * np.maximum(im, 1e-9) ** (1 / 2.4) - 0.055)
    return np.clip(im[..., ::-1] * 255 + rng.normal(0, 1.5, im.shape), 0, 255).astype(np.uint8)


def reach(name, flashes, rounds, sweeps, every=2):
    """What a scan can measure at all, with no pictures drawn: the share of the body's surface, its underside aside, that the line
    passed over within half a millimetre in sight of a camera. -> of a alone, of both, of a alone at a frame rate `every` times as high"""
    rig, eyes, (Ra, a) = two()
    s = Stage(name, 0, 25, eyes)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(s.V @ s.A.T + s.o), o3d.utility.Vector3iVector(s.F))
    m.compute_triangle_normals()
    o3d.utility.random.seed(0)
    pc = m.sample_points_uniformly(40000, use_triangle_normal=True)
    P, N = np.asarray(pc.points), np.asarray(pc.normals)
    P, N = (v[P[:, 2] > P[:, 2].min() + 1.5] for v in (P, N))
    Rm, tm = path(flashes * every, s.mid, rounds, sweeps, upright=True)
    R, t = Ra.T @ Rm, (tm - a) @ Ra
    seen = np.zeros((flashes * every, 2, len(P)), bool)
    for f in range(len(R)):
        i = np.where(np.abs((P @ R[f].T + t[f]) @ eyes[0].n - eyes[0].d) < 0.5)[0]

        def free(S, steep):
            d = S - P[i]
            r = np.linalg.norm(d, axis=1, keepdims=True)
            hid = s.scene.test_occlusions(o3d.core.Tensor(np.c_[P[i] + N[i] * 0.05, d / r].astype(np.float32)), tfar=float(r.max(initial=1))).numpy()
            return ((d * N[i]).sum(1) / r[:, 0] > steep) & ~hid
        lit = free(R[f].T @ (eyes[0].source - t[f]), 0.05)
        for k in ((0,) if f % every else (0, 1)):
            Rk, tk = (v[0] for v in rig.camera(np.array([k]), R[f:f + 1], t[f:f + 1]))
            uv = camera.project(P[i] @ Rk.T + tk, eyes[k].cam)
            seen[f, k, i] = lit & free(-Rk.T @ tk, 0.2) & ((uv > 0) & (uv < [W, H])).all(1)
    slow = seen[::every]
    return [float(v.mean()) for v in (slow[:, 0].any(0), slow.any((0, 1)), seen[:, 0].any(0))]


def reached(T, P, near=1.2):
    """The share of the body's surface, its underside aside, with a measured point within `near` mm."""
    from scipy.spatial import cKDTree
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(T["V"] @ T["A"].T + T["o"]), o3d.utility.Vector3iVector(T["F"]))
    o3d.utility.random.seed(0)
    q = np.asarray(m.sample_points_uniformly(60000).points)
    q = q[q[:, 2] > q[:, 2].min() + 1.5]
    return float((cKDTree(P).query(q)[0] < near).mean())


def judge(folder, post):
    """The poses, the cloud and the model against what they were made from."""
    import board
    import mesh
    T, post = np.load(Path(folder) / "truth.npz"), Path(post)
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor((T["V"] @ T["A"].T + T["o"]).astype(np.float32)), o3d.core.Tensor(T["F"].astype(np.uint32)))
    off = lambda P: s.compute_signed_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
    say = lambda name, d: print(f"{name}: bias {np.median(d):+.3f} mm, half within {np.median(np.abs(d)):.3f}, 95% within {np.percentile(np.abs(d), 95):.3f}")
    final = post / "work" / "final.npz"
    m = mesh.Mesh.load(final if final.exists() else post / "work" / "mesh.npz")
    if (post / "work" / "poses.npz").exists():  # two scans joined have none of their own
        from capture import Capture
        p, cap = board.Poses.load(post / "work" / "poses.npz"), Capture(folder)
        flash = np.round((cap.ts - cap.ts[0]) / (np.ptp(cap.ts) / (len(T["R"]) - 1))).astype(int)[p.frame] if len(p.rig) else p.frame
        R, t = T["R"][flash], T["t"][flash]
        if len(p.rig):
            R, t = Rig(T["rig_r"], T["rig_t"]).camera(p.phone, R, t)
            r = p.placed()
            print(f"b's place in a: {np.degrees(np.linalg.norm(turn_of(r.r @ T['rig_r'].T))):.3f} deg, {np.linalg.norm(r.t - T['rig_t']):.3f} mm off")
        e = np.linalg.norm(p.C - camera.centres(R, t), axis=1)
        print(f"camera places: half within {np.median(e):.3f} mm, 95% within {np.percentile(e, 95):.3f}, {len(e)} of {len(cap)} frames")
        cloud = np.load(post / "work" / "surface.npz")["P"]
        say("cloud", off(cloud))
        print(f"reached: {reached(T, cloud):.1%} of the body but for its underside")
    d = off(m.V @ m.R + m.o)
    say("model where measured", d[~m.guessed])
    say("model where guessed", d[m.guessed])
    if (post / "colour.png").exists():
        im, uv = cv2.imread(str(post / "colour.png"))[..., ::-1] / 255.0, np.load(post / "work" / "uv.npz")["uv"].mean(1)
        n = im.shape[0]
        got = im[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)]
        got = np.where(got < 0.04045, got / 12.92, ((got + 0.055) / 1.055) ** 2.4)
        Q = (m.middle @ m.R + m.o - T["o"]) @ T["A"]
        r = s.compute_closest_points(o3d.core.Tensor((m.middle @ m.R + m.o).astype(np.float32)))
        want = body(str(T["name"]))[2](Q, r["primitive_normals"].numpy() @ T["A"])
        ok = ~m.unseen & ~m.under
        e = np.log(got[ok].mean(1) / want[ok].mean(1))
        print(f"colour: brighter than the truth {np.exp(np.median(e)):.2f} times, half within {np.median(np.abs(e - np.median(e))):.0%} of that")
    print("true size", T["size"].round(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--body", choices=("box", "bracket", "posts"), default="box")
    p.add_argument("--down", type=float, default=0)
    p.add_argument("--turn", type=float, default=25)
    p.add_argument("--frames", type=int, default=420)
    p.add_argument("--rounds", type=float, default=3)
    p.add_argument("--sweeps", type=float, default=16)
    p.add_argument("--pair", action="store_true")
    p.add_argument("--judge", metavar="POST")
    p.add_argument("--reach", action="store_true", help="only how much of the body one phone, two, and one at twice the frame rate can measure; nothing is written")
    a = p.parse_args()
    if a.judge:
        judge(a.folder, a.judge)
        raise SystemExit
    if a.reach:
        print("one phone {:.1%}, two {:.1%}, one at twice the frame rate {:.1%}".format(*reach(a.body, a.frames, a.rounds, a.sweeps)))
        raise SystemExit
    (make_pair if a.pair else make)(a.folder, a.body, a.down, a.frames, a.turn, a.rounds, a.sweeps)
    print(a.folder)
