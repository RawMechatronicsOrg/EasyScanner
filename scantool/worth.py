"""What each thing that is told of the room is worth: a pixel of a depth that was put right, a point of the laser, and a line of the laser by how
sure it is where the camera stood."""

import numpy as np
import torch
from torch.nn.functional import avg_pool2d, interpolate, max_pool2d

import walk  # noqa: F401  (puts research/splat on the path)
from from_walk import off_line

# log mm of a pixel's error by: 1; how far the laser's points about it are still off; its depth; how slanting it is seen; how the depth changes about it;
# how far the nearest point of the laser is; how sure the net is. Fitted to the held-back points of the walk of 2026-12-29, true on that of 2026-12-27
OFF = 7.349, 1.049, 1.256, 0.106, 0.254, 0.269, -0.296
SAME, BARE = 0.05, 0.02  # of the depth: a point further off is of another thing; what is taken where no point is near
RINGS = 2, 5, 12, 30  # px
LASER = 4.3, 5.5  # mm: a point of the laser is off by the first at 1 m, growing with the square, and by the second wherever it is
LOUD, QUIET = 5.0, 1.0  # a line of the laser against a pixel; one that nothing vouches for
APART_S, FAIR_PX, JUMP = 10.0, 5.0, 0.015  # two visits; how far off the way what they show in common may be; m that the mending may differ from a picture to the next


def laser(z):
    """How far a point of the laser may be off at the range z (m), mm."""
    return ((LASER[0] * z**2) ** 2 + LASER[1] ** 2) ** 0.5


@torch.inference_mode()
def off(d, K, uv, z, there, sure):
    """How far each pixel of the depths d (n, h, w), m, may be off, mm. K (n, 3, 3) and `sure` (n, h, w) on the card; the laser's points as settle._level has them."""
    many, h, w = d.shape
    i = uv[..., 1].long() * w + uv[..., 0].long()
    r = torch.log(z / d.flatten(1).gather(1, i).clamp(min=0.05)).abs()
    good = (there & (r < SAME)).float()
    count, total = (torch.zeros((many, h * w), device=d.device).scatter_add_(1, i, x).view(many, 1, h, w) for x in (good, good * r))
    box = lambda x, a: avg_pool2d(x, 2 * a + 1, 1, a)  # noqa: E731
    near, (n4, t4) = box(count, 7), (box(avg_pool2d(x, 4, 4, ceil_mode=True), 6) for x in (count, total))
    about = interpolate(torch.where(n4 > 1e-6, t4 / n4.clamp(min=1e-6), BARE), (h, w))
    left = torch.where(near > 1e-6, box(total, 7) / near.clamp(min=1e-6), about)[:, 0]
    px, m = torch.full_like(d, 60.0), (count > 0).float()
    half = max_pool2d(m, 2, 2, ceil_mode=True)
    for a in RINGS[::-1]:
        hit = max_pool2d(m, 2 * a + 1, 1, a) if a < 6 else interpolate(max_pool2d(half, a + 1, 1, a // 2), scale_factor=2)[..., :h, :w]
        px = torch.where(hit[:, 0] > 0, float(a), px)
    v, u = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    ray = torch.stack([(u - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None], (v - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None], torch.ones_like(d)], -1)
    X, g = ray * d[..., None], torch.zeros_like(ray)
    g[:, 2:-2, 2:-2] = torch.linalg.cross(X[:, 2:-2, 4:] - X[:, 2:-2, :-4], X[:, 4:, 2:-2] - X[:, :-4, 2:-2])
    cos = (g * ray).sum(-1).abs() / (g.norm(dim=-1) * ray.norm(dim=-1)).clamp(min=1e-12)
    L = torch.log(d.clamp(min=0.05))[:, None]
    edge = (max_pool2d(L, 9, 1, 4) + max_pool2d(-L, 9, 1, 4))[:, 0]
    low, mid, high = torch.quantile(sure.flatten(1)[:, ::7], torch.tensor([0.1, 0.5, 0.9], device=d.device), dim=1)[..., None, None]
    rank = ((sure - mid) / (high - low).clamp(min=1)).clamp(-1, 1)
    a = OFF
    return torch.exp(a[0] + a[1] * torch.log(left + 0.004) + a[2] * torch.log(d.clamp(min=0.2)) + a[3] * (1 / cos.clamp(min=0.15) - 1).clamp(max=3)
                     + a[4] * torch.log(edge + 0.01) + a[5] * torch.log(1 + px) + a[6] * rank).clamp(3, 200)


def fair(x, scale):
    return 1 / (1 + (x / scale) ** 2) ** 2


def loud(keys, links, focal, way, n):
    """How loud the laser's lines of the frames `n` may be. A line taken where the camera was lost makes a wall that is not there, and nothing in the room
    tells. So it is loud only where the pictures on either side of it (`keys`, `links`: places.Places) lie, by `way`, as pictures of another visit want it."""
    keys = list(keys)  # as they are now: others add to them meanwhile
    at, told = {k.n: i for i, k in enumerate(keys)}, np.array([k.pose for k in keys])
    if len(keys) < 2:
        return np.full(len(n), QUIET)
    P = way.poses([k.n for k in keys], told)
    seen, pairs = [[] for _ in keys], [(at[a], at[b], m) for (a, b), m in list(links.items()) if m is not None and a in at and b in at]
    pairs = [(a, b, m) for a, b, m in pairs if abs(keys[a].t - keys[b].t) >= APART_S]
    if pairs:  # all of them in one go: it is done each time there is a new picture, beside the live path
        many = np.array([len(m[0]) for _, _, m in pairs])
        first, of = np.cumsum([0, *(len(k.q) for k in keys)]), np.repeat(np.arange(len(pairs)), many)
        m = np.c_[np.repeat([a for a, _, _ in pairs], many), np.repeat([b for _, b, _ in pairs], many), np.concatenate([m[0] for *_, m in pairs]), np.concatenate([m[1] for *_, m in pairs])]
        e = off_line(m, first, np.concatenate([k.q for k in keys]), P[:, :3, :3], P[:, :3, 3], focal)
        e, end = e[np.lexsort((e, of))], np.cumsum(many)  # each pair's matches one after the other, the nearest first
        half = (e[end - many + (many - 1) // 2] + e[end - many + many // 2]) / 2
        for (a, b, _), x in zip(pairs, half):
            seen[a].append(x), seen[b].append(x)
    # the better half of the visits: another may have slipped itself
    worth = np.array([fair(np.median(np.sort(e)[:len(e) // 2 + 1]), FAIR_PX) if e else np.nan for e in seen])
    by, spot = np.linalg.inv(told) @ P, lambda Q: np.linalg.inv(Q)[:, :3, 2] + np.linalg.inv(Q)[:, :3, 3]  # 1 m ahead
    jump = np.maximum(*(np.linalg.norm(spot(told[s] @ by[:-1]) - spot(told[s] @ by[1:]), axis=1) for s in (slice(None, -1), slice(1, None))))
    n, order, leg = np.asarray(n), np.array([k.n for k in keys]), np.array([k.leg for k in keys])
    j = np.searchsorted(order, n).clip(1, len(keys) - 1)
    w = np.minimum(worth[j - 1], worth[j]) * fair(jump[j - 1], JUMP)
    # nothing vouches for what comes after the last picture, and there a slip begins; nor for what lies between two of the tracker's maps
    w[(n > order[-1]) | (n < order[0]) | (leg[j - 1] != leg[j])] = np.nan
    return np.where(np.isfinite(w), LOUD * w, QUIET)
