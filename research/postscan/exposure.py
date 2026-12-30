"""How much light each picture was given and what the camera made of it: the length of a frame's flash, the camera's curve from
light to the number in the video, and what a pixel is worth by it. A burnt pixel says nothing; a dark one little, for the same
noise is more of it."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAME = "camera_curve.json"  # among the calibrations; curve.py makes it
TOP = 0.98  # of the video's white: a channel above it may stand at its end, and then nothing is known of the pixel's hue either
NOISE = 1.5 / 255  # of a pixel in the video
SURE = 0.03  # what the pose and the lamp's place leave unsure of a colour, however well it was lit


def linear(x):
    """The phone draws for a screen: undone as a screen would."""
    return torch.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp(min=0) ** 2.4)


class Curve:
    """Number in the video (0..1) to light (1 at the top), for each colour. table: (256, 3), or None: the screen's."""

    def __init__(self, table=None):
        self.of = "screen" if table is None else "camera"
        self.table = np.asarray(linear(torch.arange(256) / 255)[:, None].expand(-1, 3) if table is None else table, float)
        log = np.log(np.maximum(self.table, 1e-6))
        self.slope = np.maximum(np.gradient(log, 1 / 255, axis=0), 0.1)
        self.slope[0] = self.slope[1]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf8"))["light"])

    @staticmethod
    def _at(table, x):
        """x: (..., 3), 0..1."""
        t = torch.as_tensor(table, dtype=x.dtype, device=x.device)
        p = (x * 255).clamp(0, 255)
        i = p.long().clamp(max=254)
        c = torch.arange(3, device=x.device)
        return t[i, c] + (t[i + 1, c] - t[i, c]) * (p - i)

    def light(self, x):
        return linear(x) if self.of == "screen" else self._at(self.table, x)

    def steep(self, x):
        """How much of the light one step of the number is: d log light / d number."""
        return self._at(self.slope, x)

    def value(self, light):
        """The number for so much light (n, 3); more than the top is the top."""
        out = [torch.searchsorted(torch.as_tensor(self.table[:, c].copy(), dtype=light.dtype, device=light.device), light[:, c].contiguous()) for c in range(3)]
        i = torch.stack(out, 1).clamp(1, 255)
        t, c = torch.as_tensor(self.table, dtype=light.dtype, device=light.device), torch.arange(3, device=light.device)
        a, b = t[i - 1, c], t[i, c]
        return ((i - 1 + (light - a) / (b - a).clamp(min=1e-9)) / 255).clamp(0, 1)


def found(cap):
    """The camera's curve as it lies with the calibrations of the capture, or None."""
    return next((p for f in cap.folders if (p := Path(f) / "calibration" / NAME).is_file()), None)


class Exposure:
    """Of each view: ms, how long its flash was; curves, what its camera made of light. told: the lengths are known; several: they
    differ. weigh: whether a pixel counts for as much as it was well lit; asked for where they differ, unless `weigh` says no."""

    def __init__(self, ms, curve=None, weigh=None):
        ms = np.asarray(ms, float)
        self.told, self.curves = bool(np.isfinite(ms).any()), [curve or Curve()] * len(ms)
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
        np.savez(path, ms=self.ms if self.told else np.full(len(self.ms), np.nan), curve=self.curves[0].table if self.curves[0].of == "camera" else np.zeros((0, 3)), weigh=self.weigh)

    @classmethod
    def load(cls, path, views):
        """`views`: how many, where the file is not there: a model made before there was any."""
        if not Path(path).is_file():
            return cls(np.full(views, np.nan))
        f = np.load(path)
        return cls(f["ms"], Curve(f["curve"]) if len(f["curve"]) else None, bool(f["weigh"]))

    def light(self, k, x):
        """Of the numbers x of view k, (1, 3, h, w) or (n, 3), 0..1."""
        return self.curves[k].light(x.movedim(1, -1)).movedim(-1, 1)

    def sound(self, x):
        """Where a picture, numbers x (1, 3, h, w), is not burnt out: 1, or 0 (1, 1, h, w). A channel at its end spoils the hue, and
        the video keeps colours for two pixels by two, so what is beside it is not believed either."""
        return ((TOP - F.max_pool2d(x.amax(1, keepdim=True), 5, 1, 2)) / 0.04).clamp(0, 1)

    def worth(self, k, x):
        """How much a pixel's light says of the colour, 0..1. By what is about it: its own noise would choose its weight."""
        rough = self.curves[k].steep(F.avg_pool2d(x, 5, 1, 2).movedim(1, -1)) * NOISE
        return (1 / (1 + (rough / SURE) ** 2)).mean(-1)[:, None]

    def report(self, pictures):
        """What is said of it. burnt_views: the share of the pictures with more than 2 % of them burnt out (over 230, white is 235)."""
        burnt = [(np.asarray(p)[::4, ::4] @ np.array([0.114, 0.587, 0.299]) > (230 - 16) / 219 * 255).mean() > 0.02 for p in pictures]
        return dict(flash_ms=[round(float(v), 3) for v in np.percentile(self.ms, [0, 50, 100])] if self.told else None,
                    curve=self.curves[0].of, by_exposure=self.weigh, burnt_views=float(np.mean(burnt)))
