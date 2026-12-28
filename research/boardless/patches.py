"""Finding small pieces of an earlier picture in a new one, near where they are expected.

Each point keeps a few pictures it was seen in, from different sides. Its piece in one of them is warped as the
expected pose sees it, then slid over the new picture (inverse compositional Lucas-Kanade, coarse to fine,
brightness and contrast free). Always against such a kept picture, never the previous frame's: small errors do
not add up.
"""

from dataclasses import dataclass

import cv2
import numpy as np

HALF = 5
SIDE = 2 * HALF + 1
_g = np.arange(-HALF - 1, HALF + 2, dtype=np.float32)
_DX, _DY = (a.ravel() for a in np.meshgrid(_g, _g))


def pyramid(grey, levels=3):
    out = [grey]
    for _ in range(levels - 1):
        out.append(cv2.pyrDown(out[-1]))
    return out


def _down(uv, level):
    s = 0.5**level
    return (uv + 0.5) * s - 0.5


def _sample(img, x, y):
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)


@dataclass
class Pieces:
    """Pieces of kept pictures: the pyramids by number, each piece's own `of` them and its place `uv` there, and how a view
    to be searched maps that picture's pixels, `A` (n, 2, 2)."""

    pyramids: dict
    of: np.ndarray
    uv: np.ndarray
    A: np.ndarray

    def __len__(self):
        return len(self.uv)


def templates(pieces, level):
    """The pieces as the view to be searched sees them, and their slopes."""
    B = np.linalg.inv(pieces.A)
    c = _down(pieces.uv, level)
    x = c[:, :1] + B[:, 0, :1] * _DX + B[:, 0, 1:] * _DY
    y = c[:, 1:] + B[:, 1, :1] * _DX + B[:, 1, 1:] * _DY
    n = len(pieces)
    t = np.zeros((n, (SIDE + 2) ** 2), np.float32)
    order = np.argsort(pieces.of, kind="stable")
    for i in np.split(order, np.nonzero(np.diff(pieces.of[order]))[0] + 1):
        t[i] = _sample(pieces.pyramids[pieces.of[i[0]]][level], x[i], y[i])
    t = t.reshape(-1, SIDE + 2, SIDE + 2)
    gx = 0.5 * (t[:, 1:-1, 2:] - t[:, 1:-1, :-2])
    gy = 0.5 * (t[:, 2:, 1:-1] - t[:, :-2, 1:-1])
    t = t[:, 1:-1, 1:-1].reshape(n, -1)
    g = np.stack([gx.reshape(n, -1), gy.reshape(n, -1)], 1)
    return t - t.mean(1, keepdims=True), g - g.mean(2, keepdims=True)


def information(steep):
    """What a piece as steep as that tells of its place (n, 2, 2; 1/px2). A corner is found to a quarter of a pixel;
    an edge as well across, but along it by a pixel or worse: it slides. Measured on the strobed film of 2026-12-27
    (0.24 px where the slopes' sum is over 10000, 0.6 at 650, 1.2 at 50)."""
    l, V = np.linalg.eigh(steep)
    return np.einsum("nik,nk,njk->nij", V, 1 / (0.25**2 + 250 / (np.maximum(l, 0) + 100)), V)


_IN = (np.abs(_DX) <= HALF) & (np.abs(_DY) <= HALF)


def align(pieces, pyr, uv0, levels=(2, 1, 0), iters=8):
    """Where each piece is found from `uv0` on, how alike (-1..1), and how steep the piece is (n, 2, 2): the sums of
    its slopes' products."""
    n = len(uv0)
    uv = np.array(uv0, float)
    alike = np.full(n, -1.0)
    dx, dy = _DX[_IN], _DY[_IN]
    for level in levels:
        T, G = templates(pieces, level)
        tn = np.linalg.norm(T, axis=1)
        H = np.einsum("nap,nbp->nab", G, G) + 1e-3 * np.eye(2)
        Hi = np.linalg.inv(H)
        p = _down(uv, level)
        live = tn > SIDE * 1.5
        for _ in range(iters):
            i = np.nonzero(live)[0]
            if not len(i):
                break
            P = _sample(pyr[level], p[i, :1] + dx, p[i, 1:] + dy)
            P -= P.mean(1, keepdims=True)
            e = P * (tn[i] / np.maximum(np.linalg.norm(P, axis=1), 1e-3))[:, None] - T[i]
            d = np.einsum("nab,nbp,np->na", Hi[i], G[i], e)
            # a step longer than the piece is a guess
            k = np.linalg.norm(d, axis=1, keepdims=True)
            p[i] -= d * np.minimum(1, HALF / np.maximum(k, 1e-6))
            live[i[k.ravel() < 0.01]] = False
        uv = (p + 0.5) * 2.0**level - 0.5
        if level == levels[-1]:
            P = _sample(pyr[level], p[:, :1] + dx, p[:, 1:] + dy)
            P -= P.mean(1, keepdims=True)
            alike = (P * T).sum(1) / np.maximum(np.linalg.norm(P, axis=1) * tn, 1e-3)
            alike[tn <= SIDE * 1.5] = -1
    return uv, alike, H


def slide(pieces, pyr, uv0, level, reach, clear):
    """How alike each piece is to the picture at every whole pixel up to `reach` about `uv0`, at `level` of the pyramid:
    (n, 2 reach + 1, 2 reach + 1), and `uv0` there less the middle of its map. Nothing where `clear` is 0 or outside
    the picture; `uv0` itself may be there, by up to `reach`."""
    side = 2 * reach + 1
    out = np.zeros((len(uv0), side, side), np.float32)
    c = _down(uv0, level)
    mid = np.round(c).astype(int)
    pad = 2 * reach + HALF
    img = cv2.copyMakeBorder(pyr[level], pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    h, w = pyr[level].shape
    free = cv2.copyMakeBorder(cv2.resize(clear, (w, h), interpolation=cv2.INTER_NEAREST), *[2 * reach] * 4, cv2.BORDER_CONSTANT, value=0) > 0
    for i, t in enumerate(templates(pieces, level)[0].astype(np.float32).reshape(-1, SIDE, SIDE)):
        u, v = mid[i] + reach
        if np.linalg.norm(t) > SIDE * 1.5:
            out[i] = cv2.matchTemplate(img[v : v + side + 2 * HALF, u : u + side + 2 * HALF].astype(np.float32), t, cv2.TM_CCOEFF_NORMED)
            out[i] *= free[v : v + side, u : u + side]
    return out, c - mid
