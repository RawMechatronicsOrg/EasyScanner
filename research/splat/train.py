"""Step 5. The splat, on the graphics card.

    run_gsplat.bat train.py <work folder> [--name splat] [--steps 13000]        23 minutes on an RTX 5060 Ti
    run_gsplat.bat train.py <work folder> --name try --steps 4600 --half 1 --cap 700000        3 minutes, to compare changes by

The flash goes with the phone, so one place is bright from near and dim from far. The splat holds the colours as from a
metre away; a picture is it times the light: the beam over the picture, learned; a gain for each frame, worked out; and the
fall with the distance. The line itself is out of the pictures, its ranges hold the depth.

Leaves in <work folder>/<name>: splat.pt, splat.ply, metrics.json (by the frames kept back), held.jpg (those frames:
filmed, drawn, drawn in even light, depth), worst.jpg (the worst of the others, as it learns).
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

import gsplat_msvc  # noqa: F401
import screens
from common import Work, read
from gsplat import export_splats, rasterization
from gsplat.strategy import MCMCStrategy
from seed import FALL

C0 = 0.28209479177387814      # of the first spherical harmonic
KEPT_BACK = 14      # one frame in so many
NEAR = 0.12      # m: nothing hangs nearer to where the lens has been


class Frame:
    """A frame of the walk. Its picture is on the disk, others may want the card's memory."""

    def __init__(self, pictures, at, name, view, line, q, move, screen):
        self.pictures, self.at, self.name, self.view, self.line, self.q, self.move, self.screen = pictures, at, name, view, line, q, move, screen

    def picture(self):
        """The undistorted picture; where it counts; where a screen is in it (counts little)."""
        p = torch.from_numpy(np.array(self.pictures[self.at])).to(self.view.device)
        return p[..., :3], (p[..., 3] & 1) > 0, (p[..., 3] & 2) > 0

    def world(self, x):
        return (x - self.view[:3, 3]) @ self.view[:3, :3]


def whole_ranges(u, z):
    """The line's columns that lie on a run of eighteen or more: a lone speck is no range."""
    ok = np.zeros(len(u), bool)
    if len(u):
        for g in np.split(np.arange(len(u)), np.flatnonzero((np.diff(u) > 3) | (np.abs(np.diff(z)) > 0.03 * z[1:])) + 1):
            ok[g] = len(g) >= 18
    return ok & (z > 0.3) & (z < 4)


def load(work, room, dev):
    m1, m2 = cv2.initUndistortRectifyMap(work.K, work.dist, None, work.K, (work.w, work.h), cv2.CV_32FC1)
    inside = cv2.remap(np.full((work.h, work.w), 255, np.uint8), m1, m2, cv2.INTER_LINEAR) > 250
    film = np.load(work / "frames.npy")
    move = dict(zip(film[:, 0].astype(np.int64).tolist(), film[:, 2]))
    when = {r[0]: r[1] for r in json.loads((work / "picked.json").read_text())}
    file = work / "pictures.dat"
    pictures = np.memmap(file, np.uint8, "w+", shape=(len(room["names"]), work.h, work.w, 4))
    out = []
    for i, (n, R, t) in enumerate(zip(room["names"], room["R"], room["t"])):
        n, mv = str(n), move[when[str(n)]]
        pictures[i, :, :, :3] = cv2.remap(work.picture(n), m1, m2, cv2.INTER_LINEAR)[:, :, ::-1]
        line = cv2.remap(cv2.imread(str(work / "masks" / f"{n}.jpg.png"), 0), m1, m2, cv2.INTER_LINEAR)
        ok = (cv2.erode(line, np.ones((3, 3))) > 250) & inside
        glow = screens.mask(work, room["screens"], R, t)
        part = glow.mean()
        if part and mv >= 3:      # it glows through the whole exposure: in a moving frame it is smeared past its edges
            ok &= cv2.dilate(glow.astype(np.uint8), np.ones((2 * int(4 + mv) + 1,) * 2)) == 0
            glow = np.zeros_like(glow)
        pictures[i, :, :, 3] = ok + 2 * glow.astype(np.uint8)
        u, _, z, q = work.line(n)
        k = whole_ranges(u, z)
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = R, t
        out.append(Frame(pictures, i, n, *(torch.tensor(x, dtype=torch.float32, device=dev) for x in (view, np.c_[work.flat(q[k]), z[k]], q[k])), mv, part))
    return out


def beginning(work, room, frames, dev):
    """COLMAP's points, the laser's, those between them, a flat grid on each screen: where, colour, size."""
    x, c = [], []
    for f in frames:
        s = torch.arange(0, len(f.line), 3, device=dev)
        if len(s):
            z = f.line[s, 2:3]
            x.append(f.world(torch.cat([f.q[s] * z, z], 1)))
            # the colour from beside the line
            c.append(f.picture()[0][(f.line[s, 1] + 22).long().clamp(0, work.h - 1), f.line[s, 0].long().clamp(0, work.w - 1)].float() / 255)
    u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 110))
    glow = np.concatenate([np.zeros((0, 3))] + [screens.on(q, u, v) for q in room["screens"]])
    x = torch.cat([torch.tensor(np.concatenate([room["X"], room["seeds"], glow]), dtype=torch.float32, device=dev), *x])
    c = torch.cat([torch.tensor(np.concatenate([room["C"], room["seed_colours"], np.full((len(glow), 3), 90.0)]) / 255, dtype=torch.float32, device=dev), *c])
    k = x.norm(dim=1) < 12
    x, c = x[k], c[k]
    d = cKDTree(x.cpu().numpy()).query(x.cpu().numpy(), k=4, workers=8)[0][:, 1:].mean(1)
    return x, c, torch.tensor(d, dtype=torch.float32, device=dev).clamp(1e-3, 0.08)


@torch.no_grad()
def fill(frames, K, w, h, x, c, d, f=8):
    """Points for whatever a frame still sees nothing in, at the depth of what is round the hole; frame after frame."""
    dev, w, h = x.device, w // f, h // f
    K = torch.cat([K[:2] / f, K[2:]])
    v, u = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    before, n = [], len(x)
    for frame in frames:
        round_ = torch.tensor([[1.0, 0, 0, 0]], device=dev).expand(len(x), 4)
        o, there, _ = rasterization(x, round_, d[:, None].repeat(1, 3).clamp(min=0.008), torch.full((len(x),), 0.7, device=dev), c, frame.view[None], K[None], w, h, near_plane=0.05, render_mode="RGB+ED")
        hole, z = there[0, ..., 0] < 0.4, o[0, ..., 3]
        before.append(float(hole.float().mean()))
        if before[-1] < 0.002 or before[-1] > 0.9:
            continue
        # 1/z spread into the hole from its edges, from coarse to fine
        levels = [(torch.where(hole, 0, 1 / z.clamp(min=0.1))[None, None], (~hole).float()[None, None])]
        while min(levels[-1][0].shape[-2:]) > 2:
            levels.append(tuple(F.avg_pool2d(a, 2, ceil_mode=True) for a in levels[-1]))
        up = levels[-1][0] / levels[-1][1].clamp(min=1e-6)
        for a, b in levels[-2::-1]:
            up = torch.where(b > 0, a / b.clamp(min=1e-6), F.interpolate(up, a.shape[-2:], mode="bilinear", align_corners=False))
        z = 1 / up[0, 0].clamp(min=0.2)
        hole[1::2], hole[:, 1::2] = False, False
        im = F.avg_pool2d(frame.picture()[0].permute(2, 0, 1)[None].float(), f)[0].permute(1, 2, 0) / 255
        x, c, d = torch.cat([x, frame.world(ray[hole] * z[hole][:, None])]), torch.cat([c, im[hole]]), torch.cat([d, 1.1 * z[hole] / K[0, 0]])
    print(f"empty in a frame: {100 * np.median(before):.1f} % (median), {100 * max(before):.0f} % (worst); {len(x) - n} points put there", flush=True)
    return x, c, d


class Splat:
    def __init__(self, x, c, d, move=0.5):
        dev, n = x.device, len(x)
        self.par = torch.nn.ParameterDict({
            "means": x, "scales": torch.log(0.8 * d)[:, None].repeat(1, 3), "quats": F.normalize(torch.randn(n, 4, device=dev), dim=-1),
            "opacities": torch.logit(torch.full((n,), 0.4, device=dev)), "sh0": ((c.clamp(0.02, 0.98) - 0.5) / C0)[:, None], "shN": torch.zeros(n, 8, 3, device=dev)})
        self.beam = torch.nn.Parameter(torch.zeros(1, 1, 7, 9, device=dev))
        speed = dict(means=1.6e-4 * move, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=1.25e-4)
        self.opt = {k: torch.optim.Adam([{"params": self.par[k], "lr": v, "name": k}], eps=1e-15) for k, v in speed.items()}
        self.opt_beam = torch.optim.Adam([self.beam], lr=2e-3)

    def draw(self, view, K, w, h, harmonics=2, packed=True):
        """The colours in even light, the depth, how much is there, gsplat's own notes."""
        p = self.par
        o, there, notes = rasterization(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), torch.sigmoid(p["opacities"]), torch.cat([p["sh0"], p["shN"]], 1),
                                        view[None], K[None], w, h, sh_degree=harmonics, packed=packed, near_plane=0.05, render_mode="RGB+ED")
        return o[0, ..., :3], o[0, ..., 3], there[0, ..., 0], notes

    def light(self, z, ray):
        """The flash over the picture. The fall is fixed: left free it follows the errors of the depth."""
        beam = F.interpolate(self.beam, z.shape, mode="bicubic", align_corners=True)[0, 0]
        return torch.exp(beam - FALL * torch.log((z.detach() * ray).clamp(0.2, 8)))[..., None]

    def save(self, folder):
        p = {k: v.detach() for k, v in self.par.items()}
        torch.save({**{k: v.cpu() for k, v in p.items()}, "beam": self.beam.detach().cpu()}, folder / "splat.pt")
        export_splats(p["means"], p["scales"], p["quats"], p["opacities"], p["sh0"], p["shN"], format="ply", save_to=str(folder / "splat.ply"))


def window(dev):
    g = torch.exp(-((torch.arange(11, device=dev, dtype=torch.float32) - 5) ** 2) / 4.5)
    g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, 11, 11).contiguous()


def ssim(x, y, win):
    x, y = x.permute(2, 0, 1)[None], y.permute(2, 0, 1)[None]
    blur = lambda a: F.conv2d(a, win, padding=5, groups=3)  # noqa: E731
    mx, my = blur(x), blur(y)
    sx, sy, sxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    return (((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx**2 + my**2 + 1e-4) * (sx + sy + 9e-4)))[0].mean(0)


def at_line(z, line, f=1):
    """How far the depth is from the laser's ranges, as a part of them."""
    u, v = (line[:, 0] / f).long().clamp(0, z.shape[1] - 1), (line[:, 1] / f).long().clamp(0, z.shape[0] - 1)
    return torch.abs(z[v, u] - line[:, 2]) / line[:, 2]


def shown(im):
    return (im.clamp(0, 1) * 255).byte().cpu().numpy()[:, :, ::-1]


def shown_depth(z):
    return cv2.applyColorMap(((z / 3).clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLORMAP_TURBO)


def learn(s, frames, train, K, w, h, a, out):
    dev = s.beam.device
    strategy = MCMCStrategy(cap_max=a.cap, refine_stop_iter=int(a.steps * 0.65), noise_lr=0)      # its shaking grows with the square of a point's size: in metres it throws the big ones before the lens
    strategy.check_sanity(s.par, s.opt)
    state = strategy.initialize_state()
    v, u = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    ray = torch.sqrt(((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2 + 1)
    lens = torch.stack([frames[i].world(torch.zeros(1, 3, device=dev))[0] for i in train])
    win, last, gains, order, t0 = window(dev), np.full((len(frames), 2), np.nan), np.ones(len(frames)), [], time.time()
    for step in range(a.steps):
        order = order or list(np.random.permutation(train))
        i = int(order.pop())
        frame, f = frames[i], 2 if step < a.steps * a.half else 1
        true, ok, glow = frame.picture()
        if f > 1:
            true = F.avg_pool2d(true.permute(2, 0, 1)[None].float(), f)[0].permute(1, 2, 0)
            ok = -F.max_pool2d(-ok[None, None].float(), f)[0, 0] > 0.5
        true = true.float() / 255
        im, z, there, notes = s.draw(frame.view, torch.cat([K[:2] / f, K[2:]]), w // f, h // f, min(2, step // 3000), packed=False)
        im = im * s.light(z, ray[::f, ::f])
        m = ok * (1 - 0.85 * (true.max(-1).values > 0.985).float()) * (1 - 0.6 * glow[::f, ::f].float())      # what is burnt out says little
        with torch.no_grad():
            # the frame's gain, the best for what is drawn now, one for the three colours; a little nearer to one, or all would drift together
            k = m[..., None] * (true < 0.97)
            gains[i] = float((((true * im * k).sum() + 1e-3) / ((im * im * k).sum() + 1e-3)).clamp(0.4, 2.5) ** 0.95)
        im = im * gains[i]
        l1 = (torch.abs(im - true) * m[..., None]).sum() / (3 * m.sum())
        like = (ssim(torch.where(ok[..., None], im, true), true, win) * m).sum() / m.sum()
        loss = 0.8 * l1 + 0.2 * (1 - like) + 0.1 * (1 - there).mean() + 1e-3 * (s.beam**2).mean()      # the room is closed: a hole is never right
        off = torch.zeros(1, device=dev)
        if len(frame.line) > 20:
            off = at_line(z, frame.line, f)
            loss = loss + 0.08 * (off / (off + 0.05)).mean()
        # the pull to nothing only for what this frame sees: the rest no picture holds, and Adam would take it away at full speed
        seen = (notes["radii"][0].reshape(len(s.par["means"]), -1) > 0).any(1).float()
        loss = loss + 0.01 * (torch.sigmoid(s.par["opacities"]) * seen).mean() + 0.01 * (torch.exp(s.par["scales"]) * seen[:, None]).mean()
        loss.backward()
        last[i] = l1.item(), 100 * off.clamp(max=0.15).mean().item()
        for o in s.opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        if step > 300:
            s.opt_beam.step()
        s.opt_beam.zero_grad(set_to_none=True)
        lr = s.opt["means"].param_groups[0]
        strategy.step_post_backward(s.par, s.opt, state, step, notes, lr=lr["lr"])
        lr["lr"] *= 0.01 ** (1 / a.steps)
        with torch.no_grad():
            s.par["scales"].clamp_(max=math.log(0.08))      # big faint ones gather into a fog before the lens
            if step % 100 == 50:
                s.par["opacities"][torch.cat([torch.cdist(x, lens).min(1).values < NEAR for x in s.par["means"].split(200_000)])] = -6.0
        if step % 100 == 1:
            torch.cuda.empty_cache()      # the set grows every hundred steps, and the old sizes would fill the card
        if step and step % 1500 == 0 or step == a.steps - 1:
            q = np.nanquantile(last, [0.5, 0.9], axis=0)
            print(f"{step:6d} {time.time() - t0:5.0f} s  {len(s.par['means'])} points; colour off by {q[0, 0]:.4f}, 90 % under {q[1, 0]:.4f}; depth by {q[0, 1]:.2f} %, {q[1, 1]:.2f} %", flush=True)
            worst(s, [(frames[j], gains[j]) for j in np.argsort(-np.nan_to_num(last[:, 0]))[:12:2]], K, w, h, ray, out)


@torch.no_grad()
def worst(s, frames, K, w, h, ray, out):
    tiles = []
    for f, g in frames:
        im, z, *_ = s.draw(f.view, K, w, h)
        tiles.append(np.vstack([f.picture()[0].cpu().numpy()[:, :, ::-1], shown(g * im * s.light(z, ray)), shown_depth(z)]))
    cv2.imwrite(str(out / "worst.jpg"), cv2.resize(np.hstack(tiles), None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA))


@torch.no_grad()
def judge(s, held, K, w, h, out):
    """By the frames kept back. Their gain is not known, so it is fitted; all else is judged."""
    v, u = torch.meshgrid(torch.arange(h, device=K.device), torch.arange(w, device=K.device), indexing="ij")
    ray = torch.sqrt(((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2 + 1)
    rows, tiles = [], []
    for n, f in enumerate(held):
        true, ok, glow = f.picture()
        true, ok = true.float() / 255, ok & ~glow
        even, z, *_ = s.draw(f.view, K, w, h)
        im = even * s.light(z, ray)
        im = (im * ((true * im)[ok].sum(0) / (im * im)[ok].sum(0)).clamp(0.3, 3)).clamp(0, 1)
        off = 1000 * float((at_line(z, f.line) * f.line[:, 2]).median()) if len(f.line) > 20 else math.nan
        rows.append((f.name, float(-10 * torch.log10(((im - true) ** 2)[ok].mean())), off))
        if n % max(1, len(held) // 8) == 0 and len(tiles) < 8:
            tiles.append(cv2.resize(np.hstack([shown(true), shown(im), shown(even), shown_depth(z)]), (1920, 480 * h // w), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(out / "held.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    db, mm = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    return dict(kept_back=len(held), psnr_mean=db.mean(), psnr_median=np.median(db), psnr_worst=db.min(), depth_mm_median=np.nanmedian(mm), depth_mm_90=np.nanquantile(mm, 0.9)), rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--name", default="splat")
    p.add_argument("--steps", type=int, default=13000)
    p.add_argument("--half", type=float, default=0.5, help="the part of the steps on pictures of half the size")
    p.add_argument("--cap", type=int, default=1_300_000, help="points at most")
    p.add_argument("--held", type=Path, help="a file with the names of the frames to keep back: to compare solutions that place other frames")
    p.add_argument("--memory", type=float, default=0.4, help="the part of the card's memory to stay within")
    a = p.parse_args()
    work, room, dev = Work(a.work), read(a.work / "room.npz"), torch.device("cuda:0")
    out = a.work / a.name
    out.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.memory)
    torch.manual_seed(0)
    np.random.seed(0)
    K = torch.tensor(work.K, dtype=torch.float32, device=dev)
    frames = load(work, room, dev)
    back = json.loads(a.held.read_text()) if a.held else [f.name for i, f in enumerate(frames) if i % KEPT_BACK == KEPT_BACK // 2 and "_" not in f.name]
    held = [i for i, f in enumerate(frames) if f.name in back]
    # near a screen a moving frame shows things twice, by the flash and by the glow
    twice = [i for i, f in enumerate(frames) if f.move > 12 and f.screen > 0.02]
    train = [i for i in range(len(frames)) if i not in held and i not in twice]
    print(f"{len(train)} frames to learn from, {len(held)} kept back, {len(set(twice) - set(held))} left out by a screen", flush=True)
    s = Splat(*fill([frames[i] for i in train], K, work.w, work.h, *beginning(work, room, [frames[i] for i in train], dev)))
    learn(s, frames, train, K, work.w, work.h, a, out)
    s.save(out)
    result, rows = judge(s, [frames[i] for i in held], K, work.w, work.h, out)
    result = {k: round(float(v), 2) for k, v in dict(result, points=len(s.par["means"]), steps=a.steps).items()}
    (out / "metrics.json").write_text(json.dumps(dict(result, frames=rows), indent=1))
    print(json.dumps(result))
    del frames
    (work / "pictures.dat").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
