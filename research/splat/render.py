"""Step 6. What comes of it: a film along the walk, level and evenly lit; and the splat as a file for viewers.

    run_gsplat.bat render.py <work folder> [--name splat] [--film] [--ply] [--views]

room.ply holds the light of the film; it is read back and compared with the splat. The film needs ffmpeg on PATH, or the
Python package imageio_ffmpeg.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import gsplat_msvc  # noqa: F401
from common import Work, read
from gsplat import export_splats, rasterization
from screens import sheet

C0 = 0.28209479177387814
FPS = 30


def smooth(x, s):
    k = np.arange(-int(3 * s), int(3 * s) + 1)
    w = np.exp(-0.5 * (k / s) ** 2)
    p = np.pad(x, ((len(k) // 2,) * 2, (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, c], w / w.sum(), "valid") for c in range(x.shape[1])], 1)


def level(eye, forward):
    """The view from a place, y down."""
    z = forward / np.linalg.norm(forward)
    x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    v = np.eye(4)
    v[:3, :3] = np.stack([x, np.cross(z, x), z])
    v[:3, 3] = -v[:3, :3] @ eye
    return v


def draw(p, view, K, w, h):
    o, *_ = rasterization(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), torch.sigmoid(p["opacities"]), torch.cat([p["sh0"], p["shN"]], 1),
                          torch.tensor(view, dtype=torch.float32, device=K.device)[None], K[None], w, h, sh_degree=2, near_plane=0.08)
    return o[0]


def lens(f, w, h, dev):
    return torch.tensor([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=torch.float32, device=dev)


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
    return exe


def film(p, white, eyes, looks, file):
    w, h = 1440, 1080
    K = lens(960, w, h, white.device)
    x = subprocess.Popen([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(file)], stdin=subprocess.PIPE)
    for e, f in zip(eyes, looks):
        x.stdin.write(((draw(p, level(e, f), K, w, h) * white).clamp(0, 1) ** 0.9 * 255).byte().cpu().numpy().tobytes())
    x.stdin.close()
    if x.wait():
        raise SystemExit("ffmpeg failed")
    print(file)


def ply(p, white, room, work, file):
    """The splat with the light in its colours, without what is too faint to see and what strayed out of the room."""
    X = np.concatenate([room["X"], room["seeds"]])
    low, high = (torch.tensor(x, dtype=torch.float32, device=white.device) for x in (np.quantile(X, 0.002, axis=0) - 2, np.quantile(X, 0.998, axis=0) + 2))
    k = (torch.sigmoid(p["opacities"]) > 0.02) & ((p["means"] > low) & (p["means"] < high)).all(1)
    q = {n: v[k] for n, v in p.items() if n != "beam"}
    q["sh0"], q["shN"] = (white * (0.5 + C0 * q["sh0"]) - 0.5) / C0, q["shN"] * white
    export_splats(q["means"], q["scales"], q["quats"], q["opacities"], q["sh0"], q["shN"], format="ply", save_to=str(file))
    back, K = read_ply(file, white.device), torch.tensor(work.K, dtype=torch.float32, device=white.device)
    db = []
    for R, t in list(zip(room["R"], room["t"]))[7::70]:
        v = np.eye(4)
        v[:3, :3], v[:3, 3] = R, t
        db.append(-10 * float(torch.log10(((draw(back, v, K, work.w, work.h) - draw(p, v, K, work.w, work.h) * white) ** 2).mean())))
    print(f"{file}: {int(k.sum())} points of {len(k)}; against the splat {min(db):.0f} dB at the worst of {len(db)} frames")
    if min(db) < 40:
        raise SystemExit("the file does not show what the splat shows")


def read_ply(file, dev):
    data = Path(file).read_bytes()
    head = data[:data.index(b"end_header\n") + 11]
    lines = head.decode().split("\n")
    n = int(next(x for x in lines if x.startswith("element vertex")).split()[-1])
    names = [x.split()[-1] for x in lines if x.startswith("property")]
    a = torch.tensor(np.frombuffer(data, "<f4", n * len(names), len(head)).reshape(n, -1), device=dev)
    of = lambda start: a[:, [i for i, x in enumerate(names) if x.startswith(start)]]  # noqa: E731
    return dict(means=a[:, [names.index(x) for x in "xyz"]], opacities=of("opacity")[:, 0], scales=of("scale_"), quats=of("rot_"), sh0=of("f_dc_")[:, None], shN=of("f_rest_").reshape(n, 3, -1).transpose(1, 2))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--name", default="splat")
    p.add_argument("--film", action="store_true")
    p.add_argument("--ply", action="store_true")
    p.add_argument("--views", action="store_true", help="twelve views on one sheet")
    p.add_argument("--seconds", type=float, default=60)
    a = p.parse_args()
    dev, out = torch.device("cuda:0"), a.work / a.name
    splat, room = torch.load(out / "splat.pt", map_location=dev), read(a.work / "room.npz")
    eyes = smooth(-np.einsum("nji,nj->ni", room["R"], room["t"]), 5)
    looks = smooth(room["R"][:, 2], 5)
    looks /= np.linalg.norm(looks, axis=1, keepdims=True)
    # one white and one brightness for all: the lamps are greenish
    small = lens(250, 360, 270, dev)
    some = torch.cat([draw(splat, level(eyes[i], looks[i]), small, 360, 270).reshape(-1, 3) for i in range(0, len(eyes), 40)])
    white = 0.65 / torch.quantile(some[::7], 0.8, dim=0)
    # along the walk at an even pace: a metre takes as long as a turn of sixty degrees
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(eyes, axis=0), axis=1) + np.degrees(np.arccos((looks[1:] * looks[:-1]).sum(1).clip(-1, 1))) / 60)]
    at = lambda n: [np.stack([np.interp(np.linspace(0, way[-1], n), way, x[:, k]) for k in range(3)], 1) for x in (eyes, looks)]  # noqa: E731
    if a.views:
        K = lens(640, 960, 720, dev)
        tiles = [((draw(splat, level(e, f), K, 960, 720) * white).clamp(0, 1) ** 0.9 * 255).byte().cpu().numpy()[:, :, ::-1] for e, f in list(zip(*at(26)))[1::2][:12]]
        cv2.imwrite(str(out / "views.jpg"), cv2.resize(sheet(tiles), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        print(out / "views.jpg")
    if a.ply:
        ply(splat, white, room, Work(a.work), out / "room.ply")
    if a.film:
        film(splat, white, *(smooth(x, 12) for x in at(int(a.seconds * FPS))), out / "walk.mp4")


if __name__ == "__main__":
    main()
