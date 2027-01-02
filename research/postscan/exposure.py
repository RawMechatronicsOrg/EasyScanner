"""How much light each picture was given and what the camera made of it: the length of a frame's flash, the camera's curve from
light to the number in the video, and what a pixel is worth by it. A burnt pixel says nothing; a dark one little, for the same
noise is more of it."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAME = "camera_curve.json"  # among the calibrations; curve.py makes it
TOP = 0.98  # of the way from the film's black to its white: a channel above it may stand at its end, and then nothing is known of the pixel's hue either
NOISE = 1.5 / 255  # of a pixel in the video
SURE = 0.03  # what the pose and the lamp's place leave unsure of a colour, however well it was lit


def linear(x):
    """The phone draws for a screen: undone as a screen would."""
    return torch.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp(min=0) ** 2.4)


def ends(count):
    """The film's black and white, 0..1, by how often each luma 0..255 comes (256). A phone may write 16 to 235 and call it the full
    range; then nothing opens it out, white is never more than 235, and what waits for 255 to call a pixel burnt waits for ever. Told by
    a sharp edge at 16 or at 235 with next to nothing beyond, the codec's ringing; a film without either is taken at its word."""
    count = np.asarray(count, float)
    beyond, within = count[:13].sum() + count[240:].sum(), count[16:25].sum() + count[228:237].sum()
    edge = count[16:20].sum() > 4 * count[12:16].sum() or count[232:236].sum() > 4 * count[237:241].sum()
    least = 1e-3 * count.sum()  # fewer are no evidence
    return (16 / 255, 235 / 255) if edge and within > least and beyond < 0.3 * within else (0.0, 1.0)


def luma(bgr):
    """How often each comes in a picture."""
    y = np.asarray(bgr).reshape(-1, 3) @ np.array([0.114, 0.587, 0.299])
    return np.bincount((y + 0.5).astype(int), minlength=256)


def _luma(n, im):
    return luma(im[::4, ::4])


def film_ends(cap, phone=0):
    """Of a capture, by the film's own frames, of a pair those of one phone: without the lens a picture has corners of nothing, and
    rings."""
    of = np.where(cap.phone == phone)[0]
    return ends(sum(cap.each(_luma, of[np.unique(np.linspace(0, len(of) - 1, 48).astype(int))]))) if len(of) else (0.0, 1.0)


class Curve:
    """Number in the video (0..1) to light (1 at the film's white), for each colour. table: (256, 3), even steps from the film's
    black to its white, or None: the screen's. ends: that black and white."""

    def __init__(self, table=None, ends=(0.0, 1.0)):
        self.of, (self.black, self.white) = "screen" if table is None else "camera", ends
        self.table = np.asarray(linear(torch.arange(256) / 255)[:, None].expand(-1, 3) if table is None else table, float)
        log = np.log(np.maximum(self.table, 1e-6))
        self.slope = np.maximum(np.gradient(log, 1 / 255, axis=0), 0.1)
        self.slope[0] = self.slope[1]

    @classmethod
    def load(cls, path):
        c = json.loads(Path(path).read_text(encoding="utf8"))
        return cls(c["light"], c["ends"])

    def part(self, x):
        """How far from the film's black to its white, 0..1."""
        return ((x - self.black) / (self.white - self.black)).clamp(0, 1)

    def _at(self, table, x):
        """x: (..., 3), 0..1."""
        t = torch.as_tensor(table, dtype=x.dtype, device=x.device)
        p = self.part(x) * 255
        i = p.long().clamp(max=254)
        c = torch.arange(3, device=x.device)
        return t[i, c] + (t[i + 1, c] - t[i, c]) * (p - i)

    def light(self, x):
        return linear(self.part(x)) if self.of == "screen" else self._at(self.table, x)

    def steep(self, x):
        """How much of the light one step of the number is: d log light / d number."""
        return self._at(self.slope, x) / (self.white - self.black)

    def value(self, light):
        """The number for so much light (n, 3); more than the top is the top."""
        t, c = torch.as_tensor(self.table, dtype=light.dtype, device=light.device), torch.arange(3, device=light.device)
        i = torch.stack([torch.searchsorted(t[:, k].contiguous(), light[:, k].contiguous()) for k in range(3)], 1).clamp(1, 255)
        a, b = t[i - 1, c], t[i, c]
        return self.black + (self.white - self.black) * ((i - 1 + (light - a) / (b - a).clamp(min=1e-9)) / 255).clamp(0, 1)


def found(cap, phone=0):
    """The camera's curve as it lies with the calibrations of the capture, of a pair with those of one phone, or None."""
    return next((p for n in np.unique(cap.film[cap.phone == phone]) if (p := cap.folders[n] / "calibration" / NAME).is_file()), None)


class Exposure:
    """Of each view: ms, how long its flash was; curves, what its camera made of light. told: the lengths are known; several: they
    differ. weigh: whether a pixel counts for as much as it was well lit; asked for where they differ, unless `weigh` says no."""

    def __init__(self, ms, curves=None, weigh=None):
        """`curves`: one for all, or a list with each view's; None: a screen's."""
        ms, plain = np.asarray(ms, float), Curve()
        self.told, self.curves = bool(np.isfinite(ms).any()), [c or plain for c in (curves if isinstance(curves, list) else [curves] * len(ms))]
        self.typical = float(np.nanmedian(ms)) if self.told else 1.0
        self.ms = np.where(np.isfinite(ms), ms, self.typical)
        self.several = bool(self.ms.max() > 1.05 * self.ms.min())
        self.weigh = self.several if weigh is None else weigh

    def __add__(self, other):
        """Of the views of two scans, each by its own flash: how sensitive the camera was set may have changed between them, and each
        has its own lamp."""
        both = Exposure(np.concatenate([e.ms / e.typical for e in (self, other)]), weigh=self.weigh or other.weigh)
        both.curves = self.curves + other.curves
        return both

    def save(self, path):
        own = list(dict.fromkeys(self.curves))  # of a pair each camera has its own
        np.savez(path, ms=self.ms if self.told else np.full(len(self.ms), np.nan), weigh=self.weigh, which=[own.index(c) for c in self.curves],
                 curve=[c.table for c in own], camera=[c.of == "camera" for c in own], ends=[(c.black, c.white) for c in own])

    @classmethod
    def load(cls, path, views):
        """`views`: how many, where the file is not there: a model made before there was any."""
        if not Path(path).is_file():
            return cls(np.full(views, np.nan))
        f = np.load(path)
        own = [Curve(t if camera else None, e) for t, camera, e in zip(f["curve"], f["camera"], f["ends"].tolist())]
        return cls(f["ms"], [own[k] for k in f["which"]], bool(f["weigh"]))

    def light(self, k, x):
        """Of the numbers x of view k, (1, 3, h, w) or (n, 3), 0..1."""
        return self.curves[k].light(x.movedim(1, -1)).movedim(-1, 1)

    def sound(self, k, x):
        """Where view k, numbers x (1, 3, h, w), is not burnt out: 1, or 0 (1, 1, h, w). A channel at its end spoils the hue, and
        the video keeps colours for two pixels by two, so what is beside it is not believed either."""
        return ((TOP - F.max_pool2d(self.curves[k].part(x).amax(1, keepdim=True), 5, 1, 2)) / 0.04).clamp(0, 1)

    def worth(self, k, x):
        """How much a pixel's light says of the colour, 0..1. By what is about it: its own noise would choose its weight."""
        rough = self.curves[k].steep(F.avg_pool2d(x, 5, 1, 2).movedim(1, -1)) * NOISE
        return (1 / (1 + (rough / SURE) ** 2)).mean(-1)[:, None]

    def report(self, pictures, ends=(0.0, 1.0)):
        """What is said of it. ends: the film's black and white, or each view's. burnt_views: the share of the pictures with more than 2 % of them burnt out (over 230 where white is 235).
        Of two cameras that differ in it, curve and black_white are lists of both's."""
        ends = 255 * np.broadcast_to(ends, (len(self.ms), 2))
        burnt = [v[int(np.ceil(black + (230 - 16) / 219 * (white - black))):].sum() > 0.02 * v.sum() for v, (black, white) in zip((luma(np.asarray(p)[::4, ::4]) for p in pictures), ends)]
        kinds = list(dict.fromkeys((c.of, round(black), round(white)) for c, (black, white) in zip(self.curves, ends.tolist())))
        of, black_white = [k[0] for k in kinds], [list(k[1:]) for k in kinds]
        return dict(flash_ms=[round(float(v), 3) for v in np.percentile(self.ms, [0, 50, 100])] if self.told else None,
                    curve=of if len(kinds) > 1 else of[0], black_white=black_white if len(kinds) > 1 else black_white[0], by_exposure=self.weigh, burnt_views=float(np.mean(burnt)))
