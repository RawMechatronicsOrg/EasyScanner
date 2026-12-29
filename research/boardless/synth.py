"""Recordings with a known trajectory: a printed board on a textured floor with boxes about it, filmed
by a hand-held phone with a rolling shutter, exposure blur, noise, and a gyroscope with a bias.

  python synth.py OUT [--seconds 24] [--speed 1] [--texture 1] [--seed 0]

`--speed 1` is the pace of a scan (about 50 mm/s, 10 deg/s); `--texture` scales the floor's and the
boxes' contrast: 0.15 is a plain table. OUT gets frames.npy, synth.json, truth.npy, gyro.npy, which
`sequence.load` reads.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from geom import Camera, Motion, exp, log
from sequence import Frame, Sequence
from shared.charuco import Board

W, H, FPS = 960, 720, 30
READOUT, EXPOSURE = 0.0201, 0.008
# an A23's (the app's live_intrinsics.json), its distortion made milder: the phone's own turns back before the corners
INTRINSICS = {"fx": 486.03, "fy": 483.68, "cx": 336.9, "cy": 240.8, "dist": [0.05, -0.08, 0, 0, 0], "width": 640, "height": 480}
# the back camera's axes from the phone's sensor frame: a quarter turn, and a mounting half a degree off
R_CI = exp(np.array([0.006, -0.005, 0.004])) @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])
GYRO_BIAS, GYRO_NOISE, GYRO_LAG = np.array([0.004, -0.003, 0.002]), 0.003, 0.004
MM_PX = 0.5


def noise_texture(rng, h, w, contrast):
    """Grain at every scale, as wood, cloth and print have: 1/f noise with a few sharp marks."""
    out = np.zeros((h, w), np.float32)
    for k, a in ((4, 0.35), (12, 0.6), (40, 0.8), (130, 1.0)):
        g = rng.standard_normal((h // k + 3, w // k + 3)).astype(np.float32)
        out += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(h * w / 9000)):
        x, y, r = rng.integers(0, w), rng.integers(0, h), rng.integers(2, 9)
        cv2.circle(out, (int(x), int(y)), int(r), float(rng.normal(0, 2.5)), -1, cv2.LINE_AA)
    return np.clip(125 + contrast * 28 * out, 5, 250)


class Scene:
    """Textured planes: each an origin, two edge directions (unit) and a size, mm, with its picture at MM_PX."""

    def __init__(self, seed, texture, board):
        rng = np.random.default_rng(seed)
        self.planes = []
        bw, bh = board.size
        m = 700
        floor = noise_texture(rng, int((bh + 2 * m) / MM_PX), int((bw + 2 * m) / MM_PX), texture)
        margin = 12
        paper = np.full((int((bh + 2 * margin) / MM_PX), int((bw + 2 * margin) / MM_PX)), 232, np.float32)
        print_ = board.cv().generateImage((int(bw / MM_PX), int(bh / MM_PX)), marginSize=0).astype(np.float32) * 0.8 + 22
        a = int(margin / MM_PX)
        paper[a : a + print_.shape[0], a : a + print_.shape[1]] = print_
        y = x = int((m - margin) / MM_PX)
        floor[y : y + paper.shape[0], x : x + paper.shape[1]] = paper
        self.add([-m, -m, 0], [1, 0, 0], [0, 1, 0], floor)
        # an object on the board and things beside it: centre x, y, half sizes, height, turn
        for cx, cy, hx, hy, z, deg in (
            (0.5 * bw, 0.5 * bh, 55, 38, 90, 25), (bw + 130, 0.3 * bh, 70, 110, 140, -12),
            (-120, 0.7 * bh, 60, 60, 60, 40), (0.4 * bw, -120, 140, 50, 100, 6), (0.7 * bw, bh + 130, 60, 45, 45, -30),
        ):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            ex, ey = np.array([c, s, 0]), np.array([-s, c, 0])
            o = np.array([cx, cy, -z])
            tex = lambda a, b: noise_texture(rng, int(2 * b / MM_PX), int(2 * a / MM_PX), texture)  # noqa: E731
            self.add(o - hx * ex - hy * ey, ex, ey, tex(hx, hy))
            for e, n, he, hn in ((ex, ey, hx, hy), (ey, ex, hy, hx)):
                for side in (-1, 1):
                    self.add(o - he * e + side * hn * n, e, [0, 0, 1], tex(he, z / 2))

    def add(self, origin, u, v, picture):
        self.planes.append((np.array(origin, float), np.array(u, float), np.array(v, float), picture.astype(np.float32)))

    def to(self, device):
        import torch

        self.gpu = [
            (*(torch.tensor(a, dtype=torch.float32, device=device) for a in (o, u, v, np.cross(u, v))), torch.tensor(tex, device=device)[None, None])
            for o, u, v, tex in self.planes
        ]
        return self

    def windows(self, cam, pose):
        """The part of the picture each plane can be in, with room for the rows' and the exposure's motion; None: it is out."""
        out = []
        for o, u, v, tex in self.planes:
            h, w = tex.shape
            c = o + np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ np.stack([u, v]) * MM_PX
            z = c @ pose[0].T + pose[1]
            if z[:, 2].min() < 40:
                out.append(None if z[:, 2].max() < 1 else (0, cam.h, 0, cam.w))
                continue
            p = z[:, :2] / z[:, 2:] * [cam.K[0, 0], cam.K[1, 1]] + [cam.K[0, 2], cam.K[1, 2]]
            x0, y0 = np.floor(p.min(0) - 60).astype(int)
            x1, y1 = np.ceil(p.max(0) + 60).astype(int)
            box = (max(0, y0), min(cam.h, y1), max(0, x0), min(cam.w, x1))
            out.append(box if box[0] < box[1] and box[2] < box[3] else None)
        return out

    def render(self, origins, dirs, windows):
        """The grey each ray sees; `origins` (h, 1, 3) by row, `dirs` (h, w, 3), on the GPU."""
        import torch

        depth = torch.full(dirs.shape[:2], 1e9, device=dirs.device)
        out = torch.full(dirs.shape[:2], 60.0, device=dirs.device)
        light = torch.tensor([0.4, 0.3, 0.87], device=dirs.device)
        for (o, u, v, n, tex), win in zip(self.gpu, windows):
            if win is None:
                continue
            s = np.s_[win[0] : win[1], win[2] : win[3]]
            d, c = dirs[s], origins[win[0] : win[1]]
            den = (d * n).sum(-1)
            z = ((o - c) * n).sum(-1) / torch.where(den.abs() < 1e-9, 1e-9, den)
            at = c - o + z[..., None] * d
            h, w = tex.shape[2:]
            x, y = (at * u).sum(-1) / (MM_PX * w), (at * v).sum(-1) / (MM_PX * h)
            hit = (z > 1) & (z < depth[s]) & (x > 0) & (y > 0) & (x < 1) & (y < 1)
            g = torch.nn.functional.grid_sample(tex, torch.stack([2 * x - 1, 2 * y - 1], -1)[None], padding_mode="border", align_corners=False)[0, 0]
            # each face its own light
            out[s] = torch.where(hit, g * (0.75 + 0.25 * (n * light).sum().abs()), out[s])
            depth[s] = torch.where(hit, z, depth[s])
        return out


class Path3:
    """A hand's path around the object: a slow arc, a wander and a tremor; `leave`: it goes off the board and comes back."""

    def __init__(self, board, seconds, speed, seed, leave):
        self.rng = np.random.default_rng(seed + 100)
        self.bw, self.bh = board.size
        self.T, self.speed, self.leave = seconds, speed, leave
        r = self.rng
        self.wander = [(r.uniform(0.08, 0.35), r.uniform(0, 6.28, 6), r.normal(0, 1, 6)) for _ in range(5)]
        self.tremor = [(r.uniform(4, 9), r.uniform(0, 6.28, 6), r.normal(0, 1, 6)) for _ in range(6)]

    def pose(self, t):
        a = np.radians(42) * np.sin(0.28 * self.speed * t)
        centre = np.array([0.5 * self.bw, 0.5 * self.bh, -40.0])
        if self.leave:
            # half way through the look slides 420 mm to the side of the board, and back
            u = np.clip((t / self.T - 0.3) / 0.55, 0, 1)
            centre = centre + np.array([420.0, 60, 0]) * np.sin(np.pi * u) ** 2
        dist = 450 + 25 * np.sin(0.21 * self.speed * t + 1)
        tilt = np.radians(32 + 7 * np.sin(0.17 * self.speed * t))
        eye = centre + dist * np.array([np.sin(a) * np.sin(tilt), np.cos(a) * np.sin(tilt), -np.cos(tilt)])
        k = np.zeros(6)
        for f, p, g in self.wander:
            k += np.array([5, 5, 5, 0.012, 0.012, 0.012]) * g * np.sin(2 * np.pi * f * self.speed * t + p)
        for f, p, g in self.tremor:
            k += np.array([0.06, 0.06, 0.06, 0.0003, 0.0003, 0.0003]) * g * np.sin(2 * np.pi * f * t + p)
        eye = eye + k[:3]
        z = centre - eye
        z /= np.linalg.norm(z)
        x = np.cross([0, 1.0, 0], z)
        x /= np.linalg.norm(x)
        R = exp(k[3:]) @ np.stack([x, np.cross(z, x), z])
        return R, -R @ eye

    def motion(self, t, d=1e-3):
        (R0, t0), (R1, t1) = self.pose(t - d), self.pose(t + d)
        c0, c1 = -R0.T @ t0, -R1.T @ t1
        R = self.pose(t)[0]
        return -log(R1 @ R0.T) / (2 * d), R @ (c1 - c0) / (2 * d)


def make(out, seconds=24.0, speed=1.0, texture=1.0, seed=0, leave=False):
    """Renders on the GPU: run with D:\\tools\\gpu-kit\\gpy.cmd, or any Python with CUDA torch."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    args = dict(seconds=seconds, speed=speed, texture=texture, seed=seed, leave=leave, board=[6, 8, 45.0, 33.3, 5])
    board = Board(*args["board"])
    scene, path = Scene(seed, texture, board).to(dev), Path3(board, seconds, speed, seed, leave)
    cam = Camera.of(INTRINSICS, W, H)
    v, u = np.mgrid[0:H, 0:W]
    z = cam.rays(np.stack([u.ravel(), v.ravel()], 1))
    rays = torch.tensor(np.concatenate([z, np.ones((W * H, 1))], 1).reshape(H, W, 3), dtype=torch.float32, device=dev)
    noise = torch.Generator(dev).manual_seed(seed)
    n = int(seconds * FPS)
    frames = np.lib.format.open_memmap(out / "frames.npy", "w+", np.uint8, (n, H, W))
    # a row's pose: posed exactly every 60 rows, on the line between
    knots = np.arange(0, H + 60, 60)
    j = np.clip(np.arange(H) / 60, 0, len(knots) - 1.001)
    a, w = j.astype(int), (j % 1)[:, None]
    subs = 3
    for i in range(n):
        im, windows = 0, scene.windows(cam, path.pose(i / FPS))
        for k in range(subs):
            ts = i / FPS + READOUT * ((knots + 0.5) / H - 0.5) + ((k + 0.5) / subs - 0.5) * EXPOSURE
            ps = [path.pose(t) for t in ts]
            Rt, C = np.stack([p[0].T for p in ps]), np.stack([-p[0].T @ p[1] for p in ps])
            Rrow = torch.tensor(Rt[a] * (1 - w[..., None]) + Rt[a + 1] * w[..., None], dtype=torch.float32, device=dev)
            Crow = torch.tensor(C[a] * (1 - w) + C[a + 1] * w, dtype=torch.float32, device=dev)
            im = im + scene.render(Crow[:, None], torch.einsum("hij,hwj->hwi", Rrow, rays), windows) / subs
        im = im + torch.randn(im.shape, generator=noise, device=dev) * (1.5 + 0.03 * im).sqrt()
        frames[i] = im.clamp(0, 255).byte().cpu().numpy()
    frames.flush()
    np.save(out / "truth.npy", np.array([np.c_[p[0], p[1]] for p in (path.pose(i / FPS) for i in range(n))]))
    rng = np.random.default_rng(seed + 7)
    ts = np.arange(-0.5, seconds + 0.5, 1 / 400)
    g = np.array([path.motion(t)[0] for t in ts]) @ R_CI
    np.save(out / "gyro.npy", np.c_[ts + GYRO_LAG, g + GYRO_BIAS + rng.normal(0, GYRO_NOISE, g.shape)])
    (out / "synth.json").write_text(json.dumps(args))
    return out


def load(d):
    d = Path(d)
    a = json.loads((d / "synth.json").read_text())
    frames, truth = np.load(d / "frames.npy", mmap_mode="r"), np.load(d / "truth.npy")

    def it(start=None, stop=None):
        for i, im in enumerate(frames):
            if (start is None or i / FPS >= start) and (stop is None or i / FPS < stop):
                yield Frame(i, np.array(im), i / FPS, EXPOSURE, READOUT)

    return Sequence(d.name, Camera.of(INTRINSICS, W, H), Board(*a["board"]), np.load(d / "gyro.npy"), len(frames), it, [(t[:, :3], t[:, 3]) for t in truth], a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--seconds", type=float, default=24)
    p.add_argument("--speed", type=float, default=1)
    p.add_argument("--texture", type=float, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--leave", action="store_true", help="slide off the board half way, and come back")
    a = p.parse_args()
    print(make(a.out, a.seconds, a.speed, a.texture, a.seed, a.leave))
