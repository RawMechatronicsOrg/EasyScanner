"""Does the room sit on the picture? The room is drawn from each frame's own pose, with the lens's own numbers, and laid over the frame; then small squares
of the one are looked for in the other.

    gpy fit.py CAPTURE --way WAY.npz --tape FOLDER [--every 40] [--live]

`--tape`: what research/room/record.py left: the finished room, mended.npz, and the depths every room of this walk can be put together from.
Measured, in px of the film (1440 wide), for the finished room by the live pose and by the mended one, and with `--live` for the room as it was at that moment: put
together of what had come until half a second before, along the live poses, with nothing mended:
- squares: 64 px of the drawn room, their light without its slow part, are looked for within 28 px in the frame. Told only where the drawn square has
  corners, not only edges, and where one place fits far better than any other.
- edges: from each edge of the drawn room to the nearest of the frame that runs the same way, within 24 px. By chance alone there is one too:
  `chance` is the same with the room laid 60 px aside.
- set: the room drawn from a pose turned by 0.3 degrees, 5.6 px, to see that the measure tells it.
What a screen shows changes and what is burnt out has no edges: the bright parts are left out, and so is the laser's line.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from draw import Cloud
from walked import Walked, room

SQUARE, REACH, STEP = 64, 28, 48
FAR = 24


def light(bgr, dev):
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)).to(dev).float()


def blur(x, s):
    n = int(3 * s) | 1
    k = torch.exp(-0.5 * ((torch.arange(n, device=x.device) - n // 2) / s) ** 2)
    k = k / k.sum()
    x = F.pad(x[None, None], [n // 2] * 4, mode="reflect")
    return F.conv2d(F.conv2d(x, k[None, None, None]), k[None, None, :, None])[0, 0]


def fine(x, there):
    """Light without its slow part, by its own strength about it: a flash and a lamp light a room differently."""
    m = there.float()
    x = torch.log1p(x.clamp_min(0))
    near = blur(m, 1.2).clamp_min(1e-3)
    a = blur(x * m, 1.2) / near
    b = blur(x * m, 9.0) / blur(m, 9.0).clamp_min(1e-3)
    return torch.where(there, a - b, 0.0)


@torch.inference_mode()
def squares(film, drawn, ok):
    """Where squares of `drawn` lie in `film`: middles (n, 2), how far off (n, 2) px."""
    h, w = film.shape
    ys = torch.arange(REACH, h - SQUARE - REACH, STEP, device=film.device)
    xs = torch.arange(REACH, w - SQUARE - REACH, STEP, device=film.device)
    y, x = (a.flatten() for a in torch.meshgrid(ys, xs, indexing="ij"))
    cut = lambda a, size, back: F.unfold(a[None, None], size, stride=STEP)[0].T.reshape(-1, size, size) if back == 0 else None  # noqa: E731
    t = cut(drawn[REACH:h - REACH, REACH:w - REACH], SQUARE, 0)
    m = cut(ok[REACH:h - REACH, REACH:w - REACH].float(), SQUARE, 0)
    f = cut(film, SQUARE + 2 * REACH, 0)
    n = min(len(t), len(f), len(y))
    t, m, f, y, x = t[:n], m[:n], f[:n], y[:n], x[:n]
    gx, gy = t[:, 1:-1, 2:] - t[:, 1:-1, :-2], t[:, 2:, 1:-1] - t[:, :-2, 1:-1]
    a, b, c = (gx * gx).mean((1, 2)), (gx * gy).mean((1, 2)), (gy * gy).mean((1, 2))
    least = (a + c) / 2 - (((a - c) / 2) ** 2 + b**2).sqrt()
    k = torch.nonzero((m.mean((1, 2)) > 0.97) & (least > 4e-5))[:, 0]
    if not len(k):
        return np.zeros((0, 2)), np.zeros((0, 2))
    t, f = t[k], f[k]
    t = t - t.mean((1, 2), keepdim=True)
    top = F.conv2d(f[None], t[:, None], groups=len(k))[0]
    one = torch.ones((len(k), 1, SQUARE, SQUARE), device=t.device)
    s, ss = F.conv2d(f[None], one, groups=len(k))[0], F.conv2d((f * f)[None], one, groups=len(k))[0]
    score = top / ((ss - s * s / SQUARE**2).clamp_min(1e-6) * (t * t).sum((1, 2))[:, None, None]).sqrt()
    side = score.shape[1]
    best, at = score.flatten(1).max(1)
    r, q = at // side, at % side
    v, u = torch.meshgrid(torch.arange(side, device=t.device), torch.arange(side, device=t.device), indexing="ij")
    away = (v[None] - r[:, None, None]) ** 2 + (u[None] - q[:, None, None]) ** 2 > 36
    second = torch.where(away, score, -1.0).flatten(1).max(1).values
    good = (best > 0.55) & (best - second > 0.12) & (r > 0) & (q > 0) & (r < side - 1) & (q < side - 1)
    i = torch.nonzero(good)[:, 0]
    r, q = r[i], q[i]
    p = lambda dy, dx: score[i, r + dy, q + dx]  # noqa: E731
    sub = lambda lo, mid, hi: ((lo - hi) / (2 * (lo - 2 * mid + hi)).clamp_max(-1e-6)).clamp(-0.5, 0.5)  # noqa: E731
    dy, dx = r - REACH + sub(p(-1, 0), p(0, 0), p(1, 0)), q - REACH + sub(p(0, -1), p(0, 0), p(0, 1))
    mid = torch.stack([x[k][i] + SQUARE / 2, y[k][i] + SQUARE / 2], 1)
    return mid.cpu().numpy(), torch.stack([dx, dy], 1).cpu().numpy()


def lines(x, ok):
    """Edges of a fine picture, by which of 8 ways they run."""
    g = ((x.clamp(-0.4, 0.4) + 0.4) * 318).byte().cpu().numpy()
    e = cv2.Canny(g, 40, 90, L2gradient=True) > 0
    a = np.arctan2(cv2.Sobel(g, cv2.CV_32F, 0, 1), cv2.Sobel(g, cv2.CV_32F, 1, 0)) % np.pi
    return e & cv2.erode(ok.byte().cpu().numpy(), np.ones((9, 9), np.uint8)).astype(bool), np.round(a / np.pi * 8).astype(int) % 8


def edges(film, drawn, way_film, way_drawn):
    """How far each edge of the drawn room is from one of the film's that runs the same way; `FAR` where there is none."""
    out = np.full(film.shape, float(FAR), np.float32)
    for k in range(8):
        like = film & np.isin(way_film, [(k - 1) % 8, k, (k + 1) % 8])
        out = np.where(way_drawn == k, np.minimum(cv2.distanceTransform((~like).astype(np.uint8), cv2.DIST_L2, 5), FAR), out)
    return out[drawn]


class Growing:
    """The room of a walk as it was at any moment: of the pictures that had come till then, along the live poses. The laser's lines of till then put the depths right."""

    def __init__(self, folder, lens, told):
        import sys

        sys.path.append(str(Path(__file__).resolve().parents[1] / "room"))
        import bench
        from settle import Frame, Mend
        from skin import Pictures, Skin
        from walk import Lens as Flat

        tape = bench.load(folder)
        raw = bench.lean(Path(folder) / "tape.pkl")
        self.coloured = {f["n"] for f in raw["frames"] if f["coloured"]}
        self.filmed, self.frames, self.lines = bench.pictures(folder)["filmed"], sorted(tape.frames, key=lambda f: f.t), sorted(tape.lines, key=lambda a: a[1])
        self.K_half = raw["K_small"].copy()
        self.K_half[:2] = (self.K_half[:2] + [[0, 0, 0.5], [0, 0, 0.5]]) / 2 - [[0, 0, 0.5], [0, 0, 0.5]]
        self.full = Flat(told, (told["width"], told["height"]))
        self.room, self.mend = bench.Room(tape.low, tape.high, tape.voxel), Mend((), (), (), tape.begins)
        self.skin = Skin(self.room, Pictures((self.full.w, self.full.h), (189, 252), 160, self.room.device))
        self.i, self.Frame = 0, Frame

    def until(self, t):
        from settle import Ruler, again

        new = []
        while self.i < len(self.frames) and self.frames[self.i].t <= t:
            new.append(self.frames[self.i])
            self.i += 1
        told = [a for a in self.lines if a[1] <= t]
        if new and told:
            again(self.room, new, self.mend, Ruler(told, self.mend), each=self.colour)
            while self.skin.update(all_of_it=True):
                pass
        return self.points()

    def colour(self, f, depth, stain):
        if f.n in self.coloured and f.n in self.filmed:
            rgb = self.full(cv2.imdecode(np.frombuffer(self.filmed[f.n], np.uint8), 1))
            self.skin.pictures.put(np.ascontiguousarray(rgb), self.full.K, f.lying(depth, stain), self.K_half, f.pose, f.n)

    def points(self):
        from walked import KIND, unpacked

        _, ny, nz = self.room.blocks
        got = [(i, np.frombuffer(b, KIND)) for i, (_, b) in self.skin.pieces.items() if b]
        low = lambda i: np.array(self.room.corner) + np.array([i // (ny * nz), i // nz % ny, i % nz]) * 16 * self.room.size - self.room.size  # noqa: E731
        q = np.concatenate([b for _, b in got])
        X = np.concatenate([low(i) + b["p"].astype(np.float32) / 65535 * self.skin.span for i, b in got]).astype(np.float32)
        return Cloud(X, unpacked(q["n"]), q["c"].copy())


def told(name, x, e, chance, share):
    f = lambda v: [round(float(a), 2) for a in np.percentile(v, [50, 90, 95])] if len(v) else None  # noqa: E731
    return {"what": name, "squares": int(len(x)), "px": f(np.linalg.norm(x, axis=1)) if len(x) else None, "edges_px": f(e), "edges_within_3_px": round(float((e <= 3).mean()), 3),
            "chance_within_3_px": round(float((chance <= 3).mean()), 3), "chance_px": f(chance), "covered": round(float(np.mean(share)), 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--way", required=True)
    p.add_argument("--tape", required=True)
    p.add_argument("--every", type=int, default=40)
    p.add_argument("--live", action="store_true")
    p.add_argument("--out")
    a = p.parse_args()
    w = Walked(a.capture, a.way, str(Path(a.tape) / "mended.npz"))
    done = Cloud(*room(a.tape))
    grow = Growing(a.tape, w.lens, w.told["lens"]) if a.live else None
    t0 = float(w.ts[0]) / 1e9
    turn = np.eye(4)
    turn[:3, :3] = cv2.Rodrigues(np.radians([0.0, 0.3, 0.0]))[0]
    want = [i for i in range(600, len(w.ts), a.every) if w.known[i] and int(w.ts[i]) in w.lit]
    got = {}
    for i, im in w.frames(want):
        film = light(im, done.device)
        b, g, r = (torch.from_numpy(im[..., k].copy()).to(done.device).float() for k in range(3))
        odd = (film > 200) | ((g - torch.maximum(b * 0.75, r)) > 28)
        odd = F.max_pool2d(odd.float()[None, None], 25, 1, 12)[0, 0] > 0
        one = fine(film, ~odd)
        ways = [("finished room, live pose", done, w.live[i]), ("finished room, mended pose", done, w.mended[i]), ("set: turned by 0.3 deg", done, turn @ w.mended[i])]
        if grow:
            ways.append(("room so far, live pose", grow.until(float(w.ts[i]) / 1e9 - t0 - 0.5), w.live[i]))
        lf = None
        for name, cloud, pose in ways:
            who, _ = cloud.draw(pose, w.lens, grow=1.7)
            there = who >= 0
            # small holes between the points are none
            fill = F.max_pool2d(there.float()[None, None], 3, 1, 1)[0, 0] > 0
            c = cloud.colours(who).float()
            grey = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
            ok = fill & ~odd
            two = fine(torch.where(there, grey, blur(grey * there, 1.5) / blur(there.float(), 1.5).clamp_min(1e-3)), fill)
            mid, off = squares(one, torch.where(ok, two, 0.0), ok)
            lf = lf or lines(one, ~odd)
            ld = lines(two, ok)
            near = edges(lf[0], ld[0], lf[1], ld[1])
            aside = [np.roll(z, (60, 60), (0, 1)) for z in ld]
            k = got.setdefault(name, ([], [], [], []))
            for x, v in zip(k, (off, near, edges(lf[0], aside[0], lf[1], aside[1]), [float(there.float().mean())])):
                x.append(v)
    out = [told(n, *(np.concatenate(v) for v in k)) for n, k in got.items()]
    out = {"frames": len(want), "ways": out}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf8")
        np.savez(str(Path(a.out).with_suffix(".npz")), **{f"{n} {what}": np.concatenate(k[j]) for n, k in got.items() for j, what in ((0, "off"), (1, "edges"))})


if __name__ == "__main__":
    main()
