"""A made-up room, walked through and filmed under a flash that goes with the phone: what scantool's `build.py --seen` leaves of it, with the truth beside. No card is needed.

4 x 3 x 2.4 m, white walls, a poster with a pattern, a wooden floor, a chest, and a black portal of thin bars before a white wall that throws its shadow on it. The lamp sits beside the lens."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / x) for x in ("research", "scantool")]
import label  # noqa: E402
from fuse import Room  # noqa: E402
from settle import Frame, Mend  # noqa: E402
from skin import BLOCK, FINE, Pictures, Skin  # noqa: E402

W, H, F = 480, 360, 357.0  # the pictures, a third of the phone's
SMALL = 4  # px of a picture to one of its depth
LAMP = np.array([0.12, 0.07, 0.0])  # m, before the camera
ROUND, GAIN = 0.10, 1.1  # what comes from all round, of what a metre away comes straight on; the brightness of white there, linear
PLANE = np.array([-0.373, 0.914, 0.160]) / np.linalg.norm([-0.373, 0.914, 0.160]), 0.083
LOW, HIGH = np.array([-2.0, -1.5, -1.6]), np.array([2.0, 1.5, 0.8])  # z is down
THINGS = [((0.6, -1.5, 0.1), (1.2, -1.05, 0.8), (0.45, 0.25, 0.12)),  # a chest
          *(((x, 1.1, -0.9), (x + 0.03, 1.13, 0.1), (0.03, 0.03, 0.03)) for x in (-0.45, 0.05)), ((-0.45, 1.1, -0.93), (0.08, 1.13, -0.9), (0.03, 0.03, 0.03))]  # and the portal


def colour(X, N, what):
    """The even colour, linear, of places X (n, 3) with their normals; `what`: 0 the room itself, else the thing."""
    c = np.full((len(X), 3), 0.8)
    floor, poster = N[:, 2] < -0.9, (N[:, 1] < -0.9) & (np.abs(X[:, 0] - 1.0) < 0.35) & (np.abs(X[:, 2] + 0.6) < 0.3)
    c[floor] = np.array([0.38, 0.22, 0.1]) * (0.8 + 0.2 * np.sign(np.sin(X[floor, 0] * 40)))[:, None]
    square = (np.floor(X[:, 0] / 0.05) + np.floor(X[:, 2] / 0.05)).astype(int) % 2
    c[poster] = np.where(square[poster, None] > 0, [0.7, 0.5, 0.1], [0.05, 0.1, 0.4])
    for k, (_, _, told) in enumerate(THINGS):
        c[what == k + 1] = told
    return c


def cast(eye, d):
    """Rays from `eye` ((3,) or (n, 3)) along d (n, 3): how far, the normal there, what it is."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (LOW - eye) / d, (HIGH - eye) / d
        far = np.maximum(a, b)
        axis = np.nanargmin(np.where(np.isfinite(far), far, np.inf), 1)
        r = far[np.arange(len(d)), axis]
        N = np.zeros((len(d), 3))
        N[np.arange(len(d)), axis] = -np.sign(d[np.arange(len(d)), axis])
        what = np.zeros(len(d), int)
        for k, (low, high, _) in enumerate(THINGS):
            a, b = (np.array(low) - eye) / d, (np.array(high) - eye) / d
            into, out = np.minimum(a, b), np.maximum(a, b)
            axis, i = into.argmax(1), np.arange(len(d))
            t = into[i, axis]
            hit = (t < out.min(1)) & (t > 1e-6) & (t < r)
            r = np.where(hit, t, r)
            what[hit] = k + 1
            N[hit] = 0
            N[i[hit], axis[hit]] = -np.sign(d[i[hit], axis[hit]])
    return r, N, what


def way(many=72):
    """The phone carried along the walls twice, lying on its side: poses world to camera."""
    out = []
    for i in range(many):
        a = 4 * np.pi * i / many + 0.1 * np.sin(1.3 * i)
        ahead = np.array([np.cos(a), np.sin(a), 0.25 * np.sin(1.7 * i + (i >= many / 2))])
        ahead /= np.linalg.norm(ahead)
        right = np.cross([0, 0, 1.0], ahead)
        right /= np.linalg.norm(right)
        R = np.stack([np.cross(ahead, right), -right, ahead])  # the picture's x is up or down in the room
        eye = np.array([-0.55 * np.cos(a) + 0.25 * np.sin(2.1 * i), -0.35 * np.sin(a) + 0.2 * np.cos(1.1 * i), -0.45 + 0.3 * np.sin(0.9 * i)])
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = (R * np.array([[-1], [-1], [1.0]])), 0
        P[:3, 3] = -P[:3, :3] @ eye
        out.append(P)
    return out


def rays(step=1):
    v, u = np.mgrid[0:H:step, 0:W:step]
    return np.stack([(u - (W - 1) / 2) / F, (v - (H - 1) / 2) / F, np.ones(u.shape)], -1).reshape(-1, 3), u.shape


def number(light):
    """What the phone writes for so much light: a power, black at 16 and white at 235."""
    return 16 + 219 * np.clip(light, 0, 1) ** (1 / 2.2)


def filmed(P, gain=1.0, lamp=LAMP):
    """The picture (h, w, 3) RGB as numbers 0 to 255, its depth, where the lamp does not reach, the even colours, linear."""
    q, shape = rays()
    R, eye = P[:3, :3], -P[:3, :3].T @ P[:3, 3]
    r, N, what = cast(eye, q @ R)
    X = eye + r[:, None] * (q @ R)
    to = R.T @ (lamp - P[:3, 3]) - X
    d = np.linalg.norm(to, axis=1)
    block, _, _ = cast(X + 1e-4 * N, to)
    dark = block < 1 - 1e-3
    c = colour(X, N, what)
    E = np.clip((N * to).sum(1) / d, 0, 1) / d**2 * ~dark + ROUND
    im = number(gain * GAIN * c * E[:, None])
    return im.reshape(*shape, 3), r.reshape(shape), dark.reshape(shape), c.reshape(*shape, 3)


def make(out, many=72, wrong=0.0, seed=0):
    """Leaves ROOM in `out`: room.json, room.bin, seen.npz. `wrong`: how far the poses that are told are off, m. -> the true poses"""
    rng, out = np.random.default_rng(seed), Path(out)
    room, frames, lines, pictures, true = Room(LOW - 0.2, HIGH + 0.2, 0.02, "cpu"), [], [], {}, way(many)
    n, d = PLANE
    q, shape = rays(SMALL)
    K = np.array([[F / SMALL, 0, (W - 1) / 2 / SMALL], [0, F / SMALL, (H - 1) / 2 / SMALL], [0, 0, 1.0]])
    for i, P in enumerate(true):
        im, z, _, _ = filmed(P, 1 + 0.03 * np.sin(i))
        # the laser's line: where its plane meets the picture's depth
        full, _ = rays()
        side = (full @ n).reshape(H, W) * z - d
        meets = np.zeros((H, W), bool)
        meets[:-1] = (side[:-1] * side[1:] <= 0) & (np.abs(z[1:] - z[:-1]) < 0.05)
        glow = cv2.GaussianBlur(meets.astype(np.float32), (0, 0), 0.8)[..., None]
        im = np.clip(im + glow * np.array([-20, 200, 110]) + rng.normal(0, 1.2, im.shape), 0, 255).astype(np.uint8)
        pictures[i] = cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        told = P.copy()
        told[:3, 3] += rng.normal(0, wrong, 3)
        v, u = np.nonzero(meets)
        lines.append((i, 0.4 * i, (full.reshape(H, W, 3)[v, u] * z[v, u, None]).astype(np.float32), told))
        far = z[::SMALL, ::SMALL].astype(np.float32)
        rgb = im[::SMALL, ::SMALL]
        room.add(np.where((far > 0.3) & (far < 3), far, 0), np.full(shape, 5.0), rgb, K, told)
        frames.append(Frame(i, 0.4 * i, (label.UNIT * far).clip(0, 65535).astype("<u2"), np.full(shape, 5, np.uint8), rgb, K, told, np.eye(4), np.zeros((0, 2)), 0))
    s = Skin(room, Pictures((W, H), (4, 4), 1, "cpu"))
    while s.update(all_of_it=True):
        pass
    grid = {"low": room.corner, "pieces": room.blocks, "side": BLOCK * room.size, "cube": room.size, "span": s.span, "step": room.size / FINE}
    out.mkdir(parents=True, exist_ok=True)
    (out / "room.json").write_text(json.dumps({"grid": grid, "points": s.points}))
    version, body = s.since(-1, 1 << 62)
    (out / "room.bin").write_bytes(np.array([version], "<i8").tobytes() + body)
    lens = {"fx": F, "fy": F, "cx": (W - 1) / 2, "cy": (H - 1) / 2, "dist": [0.0] * 5, "width": W, "height": H}
    label.keep(out, room, frames, pictures, Mend(), [a for a in lines if a[0] % 10], lines[::10], lens)
    return true


if __name__ == "__main__":
    P = make(sys.argv[1])
    cv2.imwrite(str(Path(sys.argv[1]) / "some.jpg"), np.vstack([np.hstack([filmed(P[i + k])[0][..., ::-1] for k in range(0, 36, 9)]) for i in (0, 4)]).astype(np.uint8))
