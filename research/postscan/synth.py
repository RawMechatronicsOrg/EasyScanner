"""A capture of a scan that never was: a known body on a bent board, the lamp, the laser, the lens, a film. What the tools
make of it is held against the body's own shape and size.

  synth.py <folder> [--body box|bracket] [--down 0|180] [--frames 420]
  synth.py <folder> --judge <folder of postscan.py>
"""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import map_coordinates

import camera

CAM = np.array([1081.0, 1081.0, 744.0, 545.0, 0.226, -1.0, 0, 0, 1.297])
SHEET = np.array([-0.186, 0.404, 90.35])  # y = p0 + p1 x + p2 / z
LAMP = np.array([130.0, 87.0, 64.0])
W, H = 1440, 1080
BOARD = {"squares_x": 8, "squares_y": 10, "square_mm": 45, "marker_mm": 33.3, "dict": 5}


def body(name):
    """A closed mesh, mm, about its own middle, and how it is painted: colour(points, normals) -> RGB."""
    from manifold3d import Manifold
    if name == "box":
        m = Manifold.cube((90.02, 60.05, 40.10), True)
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


def path(n, mid):
    """Camera places: rings about the body, the view wandering over it so that the line sweeps it."""
    s = np.linspace(0, 1, n, endpoint=False)
    turn, up = 2 * np.pi * 3 * s, np.radians(np.choose((3 * s).astype(int), [38, 52, 68]))
    C = mid + 290 * np.stack([np.cos(up) * np.cos(turn), np.cos(up) * np.sin(turn), np.sin(up)], 1)
    sweep = 55 * np.sin(2 * np.pi * 16 * s)
    R, t = [], []
    for c, a, u, w in zip(C, turn, up, sweep):
        z = mid - c
        z = z / np.linalg.norm(z)
        x = np.array([-np.sin(a), np.cos(a), 0])
        y = np.cross(z, x)
        # the line lies across the picture below its middle: the aim moves along y so that it crosses the body
        z = mid + y * (w - 45) - c
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        r = np.stack([x, y, z])
        R.append(r)
        t.append(-r @ c)
    return np.stack(R), np.stack(t)


class Stage:
    """The body on its bent board, ready to be looked at. `down`: turned over about its long side; `turn`: about the
    upright; `at`: where on the board."""

    def __init__(self, name, down, turn, at=(170.0, 235.0)):
        self.V, self.F, self.colour = body(name)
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
        self.ray = camera.rays(np.stack(np.meshgrid(np.arange(float(W)), np.arange(float(H))), -1), CAM)


def _start(*a):
    global stage
    cv2.setNumThreads(1)
    stage = Stage(*a)


def _one(job):
    return _frame(stage, *job)


def make(folder, name, down, frames, turn):
    from imageio_ffmpeg import get_ffmpeg_exe
    folder = Path(folder)
    (folder / "calibration").mkdir(parents=True, exist_ok=True)
    s = Stage(name, down, turn)
    R, t = path(frames, s.mid)
    t0, step, per = 1_000_000_000_000, 100_000_000, 150
    log = [dict(k="open", config={"board": BOARD, "laser": {"color": "green"}})]
    film = None
    with ProcessPoolExecutor(6, initializer=_start, initargs=(name, down, turn)) as ex:
        for f, im in enumerate(ex.map(_one, [(R[f], t[f], f) for f in range(frames)])):
            if f % per == 0:
                if film:
                    film.communicate()
                chunk = f // per + 1
                film = subprocess.Popen([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(folder / f"video_{chunk:04d}.mp4")],
                                        stdin=subprocess.PIPE)
                rows = [{"ts_ns": t0 + step * k} for k in range(f, min(f + per, frames))]
                (folder / f"video_{chunk:04d}.json").write_text(json.dumps({"chunk": chunk, "frames": rows}))
            film.stdin.write(im.tobytes())
            log.append(dict(k="frame", ts_ns=t0 + step * f, meta={"flash_at_ns": 1, "laser": True}))
            if f == 0:
                log.append(dict(k="cmd", name="SCAN_START"))
    film.communicate()
    log.append(dict(k="cmd", name="SCAN_STOP"))
    (folder / "engine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    near = CAM + [4, 4, 1.5, -2, -0.05, 0.3, 0, 0, -0.6]  # the phone's own calibration is never quite right
    (folder / "calibration" / "live_intrinsics.json").write_text(json.dumps(dict(zip(("fx", "fy", "cx", "cy"), near[:4]), dist=list(near[4:]), width=W, height=H)))
    k = np.array([-SHEET[1], 1, -SHEET[0]])  # y - p1 x - p0 z = p2
    n = np.linalg.norm(k)
    (folder / "calibration" / "laser_plane.json").write_text(json.dumps({"n": list(k / n), "d": SHEET[2] / n + 0.8}))
    np.savez(folder / "truth.npz", name=name, V=s.V, F=s.F, A=s.A, o=s.o, R=R, t=t, size=np.ptp(s.V, axis=0))


def _frame(stage, R, t, seed):
    s, A, o, h, rng = stage.scene, stage.A, stage.o, stage.h, np.random.default_rng(seed)
    d, C = stage.ray @ R, -R.T @ t
    r = s.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C, d.shape), d], -1).astype(np.float32)))
    z, hit = r["t_hit"].numpy(), np.isfinite(r["t_hit"].numpy())
    P, N, own = C + z[hit][:, None] * d[hit], r["primitive_normals"].numpy()[hit].astype(float), r["geometry_ids"].numpy()[hit] == 0
    N *= np.sign(-(N * d[hit]).sum(1))[:, None]
    c = np.empty((len(P), 3))
    c[own] = stage.colour((P[own] - o) @ A, N[own] @ A)
    q = P[~own]
    c[~own] = (0.035 + 0.785 * map_coordinates(stage.sheet, [(h - q[:, 1]) * 6 + 299.5, q[:, 0] * 6 + 299.5], order=1, cval=1.0))[:, None]
    lit = lambda S: (lambda v: (v, np.linalg.norm(v, axis=1)))(R.T @ (S - t) - P)
    v, far = lit(LAMP)
    free = ~s.test_occlusions(o3d.core.Tensor(np.c_[P + N * 0.05, v / far[:, None]].astype(np.float32)), tfar=1e3).numpy()
    e = (np.clip((N * v).sum(1) / far, 0, 1) * free + 0.35) / (far / 300) ** 2 * 0.38 + 0.06
    # the sheet starts at a point 90 mm under the lens; a line 1.3 px wide
    Y = P @ R.T + t
    v, far = lit(np.array([0, SHEET[2], 0]))
    see = ~s.test_occlusions(o3d.core.Tensor(np.c_[P + N * 0.05, v / far[:, None]].astype(np.float32)), tfar=float(far.max())).numpy()
    off = (Y[:, 1] / Y[:, 2] - SHEET[0] - SHEET[1] * Y[:, 0] / Y[:, 2] - SHEET[2] / Y[:, 2]) * CAM[1]
    line = np.exp(-(off**2) / (2 * 1.3**2)) * see * np.clip((N * v).sum(1) / far, 0.05, 1) * 1.6
    rgb = c * e[:, None] + line[:, None] * (0.25 + 0.75 * c) * [0.03, 1.0, 0.7]
    im = np.full((H, W, 3), 0.02)
    im[hit] = rgb
    im = cv2.GaussianBlur(im, (0, 0), 0.7)
    im = np.where(im < 0.0031308, 12.92 * im, 1.055 * np.maximum(im, 1e-9) ** (1 / 2.4) - 0.055)
    return np.clip(im[..., ::-1] * 255 + rng.normal(0, 1.5, im.shape), 0, 255).astype(np.uint8)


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
        p = board.Poses.load(post / "work" / "poses.npz")
        e = np.linalg.norm(p.C - camera.centres(T["R"], T["t"])[p.frame], axis=1)
        print(f"camera places: half within {np.median(e):.3f} mm, 95% within {np.percentile(e, 95):.3f}")
        say("cloud", off(np.load(post / "work" / "surface.npz")["P"]))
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
    p.add_argument("--body", choices=("box", "bracket"), default="box")
    p.add_argument("--down", type=float, default=0)
    p.add_argument("--turn", type=float, default=25)
    p.add_argument("--frames", type=int, default=420)
    p.add_argument("--judge", metavar="POST")
    a = p.parse_args()
    if a.judge:
        judge(a.folder, a.judge)
        raise SystemExit
    make(a.folder, a.body, a.down, a.frames, a.turn)
    print(a.folder)
