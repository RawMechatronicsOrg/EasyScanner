"""The three looks on a recorded walk, with the room as it was at each moment: what had come until half a second before, along the live poses. Pictures and a film. They show a room:
keep them out of here.

    gpy show.py CAPTURE --way WAY.npz --tape FOLDER --from 40 --seconds 12 --out FOLDER

The pictures stand upright, as the phone is held.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from draw import Cloud
from fit import Growing
from gpukit import NvencWriter
from looks import LOOKS, layer, over
from walked import Lens, Walked

COMES_IN = 0.8  # s that a new part takes to come in
CELL = 0.04  # m


class Born:
    """When something was first seen at each place, to `CELL`."""

    def __init__(self, dev):
        self.t = torch.full((256, 256, 128), torch.inf, device=dev)

    def fresh(self, X, t):
        i = ((X + torch.tensor([5.0, 5.0, 3.0], device=X.device)) / CELL).long()
        i = i.clamp(torch.zeros(3, dtype=torch.long, device=X.device), torch.tensor(self.t.shape, device=X.device) - 1)
        k = (i[:, 0] * 256 + i[:, 1]) * 128 + i[:, 2]
        self.t.view(-1).scatter_reduce_(0, k, torch.full((len(k),), float(t), device=X.device), "amin")
        return k

    def now(self, k, t):
        return ((t - self.t.view(-1)[k]) / COMES_IN).clamp(0, 1)


def said(im, text):
    cv2.putText(im, text, (16, im.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(im, text, (16, im.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 238), 1, cv2.LINE_AA)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--way", required=True)
    p.add_argument("--tape", required=True)
    p.add_argument("--from", dest="begin", type=float, default=40.0, metavar="S")
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--stills", type=float, nargs="*", default=[0.5], help="s after the beginning")
    p.add_argument("--no-film", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = Walked(a.capture, a.way)
    lens = Lens(w.told["lens"], 2 / 3)
    t = (w.ts - w.ts[0]) / 1e9
    want = [int(i) for i in np.nonzero((t >= a.begin) & (t < a.begin + a.seconds) & w.known)[0]]
    stills = {want[int(np.argmin(abs(t[want] - a.begin - s)))] for s in a.stills}
    if a.no_film:
        want = sorted(stills)
    grow, born, cloud, key, last = Growing(a.tape, w.lens, w.told["lens"]), Born("cuda:0"), None, None, -1.0
    cloud = grow.until(a.begin - 2)
    born.fresh(cloud.X, a.begin - 5)
    film = None if a.no_film else NvencWriter(out / "three-looks.mp4", (3 * 540, 720), 30, cq=19)
    one = {} if a.no_film else {k: NvencWriter(out / f"{k}.mp4", (720, 960), 30, cq=19) for k in LOOKS}
    for i, im in w.frames(want):
        if t[i] - last > 0.2:
            cloud, last = grow.until(t[i] - 0.5), t[i]
            key = born.fresh(cloud.X, t[i])
        fresh = born.now(key, t[i])
        pic = torch.from_numpy(cv2.cvtColor(cv2.resize(im, (lens.w, lens.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).to(cloud.device)
        who, deep = cloud.draw(w.live[i], lens, grow=1.5)
        up = lambda x: cv2.rotate(x.cpu().numpy(), cv2.ROTATE_90_CLOCKWISE)  # noqa: E731
        got = {k: up(over(pic, *layer(cloud, who, deep, k, float(lens.f[0]), fresh))) for k in LOOKS}
        if i in stills:
            row = [said(up(pic).copy(), "as the camera sees it"), *(said(v.copy(), k) for k, v in got.items())]
            cv2.imwrite(str(out / f"looks-{t[i]:.0f}s.jpg"), np.hstack(row)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            for k, v in got.items():
                cv2.imwrite(str(out / f"{k}-{t[i]:.0f}s.jpg"), v[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        if film:
            film.emit(np.ascontiguousarray(np.hstack([said(cv2.resize(v, (540, 720), interpolation=cv2.INTER_AREA), k) for k, v in got.items()])))
            for k, v in got.items():
                one[k].emit(np.ascontiguousarray(v))
    for f in [film, *one.values()]:
        if f:
            f.close()


if __name__ == "__main__":
    main()
