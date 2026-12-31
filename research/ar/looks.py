"""What is laid over the phone's picture: three ways to say "this is scanned". Each gives a colour and how much of it covers the picture, so that the layer can go
to the phone by itself.

- net: a light net on the surface, its lines 10 cm apart in the room, and a breath of tint. What is missing stays plain.
- tint: an even soft wash over what is scanned, a little stronger along its border. What is missing stays plain.
- veil: the other way round. What is scanned is left as it is; what is missing lies under a dim veil.

Nothing moves or blinks by itself: the net lies in the room, and what is newly scanned comes in as softly as `smooth` lets it.
"""

import torch
import torch.nn.functional as F

LOOKS = "net", "tint", "veil"
TEAL, NIGHT = (80, 210, 190), (24, 26, 40)
EVERY = 0.10  # m between the net's lines


def closed(there, k):
    """The holes between points shut, the outline where it was."""
    x = there[None, None].float()
    return -F.max_pool2d(-F.max_pool2d(x, k, 1, k // 2), k, 1, k // 2)[0, 0]


def soft(x, k):
    for _ in range(2):
        x = F.avg_pool2d(x[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
    return x


@torch.inference_mode()
def layer(cloud, who, deep, look, f, fresh=None):
    """`who`, `deep` as Cloud.draw gives them, `f` px: the lens's; `fresh` (points,): how far each has come in, 0 to 1. -> (h, w, 3) 0 to 255 and (h, w) 0 to 1"""
    h, w = who.shape
    wide = max(3, round(h / 34) | 1)
    there = closed(who >= 0, wide)
    inside = soft(there, wide)
    if fresh is not None:
        some = (who >= 0).float()
        # how far what is about each pixel has come in, holes left out
        inside = inside * (soft(torch.where(who >= 0, fresh[who.clamp_min(0)], 0.0), wide) / soft(some, wide).clamp_min(1e-3)).clamp(0, 1)
    inside = inside * inside * (3 - 2 * inside)
    colour = lambda c: torch.tensor(c, device=who.device, dtype=torch.float32).expand(h, w, 3)  # noqa: E731
    if look == "veil":
        return colour(NIGHT), 0.62 * (1 - inside)
    rim = 4 * inside * (1 - inside)
    if look == "tint":
        return colour(TEAL), 0.24 * inside + 0.16 * rim
    k = who.clamp_min(0)
    X, N = cloud.X[k], cloud.N[k].abs()
    # a line's width: 1.2 px, but no less than the points lie apart
    half = (0.6 * deep / f).clamp_min(cloud.size * 0.4)[..., None]
    off = (X / EVERY - (X / EVERY).round()).abs() * EVERY
    line = (1.5 - off / half).clamp(0, 1) * (N < 0.75)  # not the lines of a plane that the surface itself lies in
    line = line.max(-1).values * (who >= 0)
    far = (1 - deep / 4.5).clamp(0.25, 1)  # far off the lines would run into one another
    line = F.avg_pool2d(line[None, None], 3, 1, 1)[0, 0]
    return colour(TEAL), 0.07 * inside + 0.60 * line * far * inside + 0.10 * rim


@torch.inference_mode()
def over(picture, colour, cover):
    """`picture` (h, w, 3) bytes on the card with a layer on it; the layer may be smaller."""
    h, w = picture.shape[:2]
    if cover.shape != (h, w):
        big = lambda x: F.interpolate(x[None], (h, w), mode="bilinear", align_corners=False)[0]  # noqa: E731
        colour, cover = big(colour.permute(2, 0, 1)).permute(1, 2, 0), big(cover[None])[0]
    return (picture * (1 - cover[..., None]) + colour * cover[..., None]).round().clamp(0, 255).byte()
