"""Whether the colours come out right, on a box of known colours, white beside black, seen from near and far under flashes of one
length, of a regulated one, of a short and a long one in turn. The pictures have the noise, the curve, the end and the compression of
a phone's; the shape and nearly the poses are given, so that nothing but the colour is judged.

  synth_flash.py <folder> [--views 72] [--size 1024] [--only one regulated] [--small]
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy.ndimage import map_coordinates

import camera
import exposure
import mesh
import synth
from shared.charuco import Board

W, H, K = synth.W, synth.H, np.array([[1081.0, 0, 744], [0, 1081, 545], [0, 0, 1]])
CARDS = {"black": (0.04, 0.04, 0.04), "white": (0.85, 0.85, 0.85), "grey": (0.2, 0.2, 0.2), "red": (0.55, 0.06, 0.04), "blue": (0.03, 0.06, 0.25), "yellow": (0.75, 0.55, 0.06)}
WIDE = 90.02 / len(CARDS)  # mm of each along the box
FLASH, ROOM = 2.0, 0.01  # light on white 300 mm before the lamp: of a millisecond, of the room in the whole exposure; 1 fills the picture
# how long each flash is, ms, by the length the regulator would set for that view
WAYS = {"one, short": lambda k, r: 0.15, "one": lambda k, r: 0.3, "one, long": lambda k, r: 0.6, "regulated": lambda k, r: r,
        "in turn": lambda k, r: (0.15, 0.6)[k % 2], "in turn, regulated": lambda k, r: r * (0.5, 2)[k % 2]}


def cards(P, N):
    i = np.clip(((P[:, 0] + 45.01) / WIDE).astype(int), 0, len(CARDS) - 1)
    rough = np.sin(P[:, 0] * 2.9 + 3 * np.sin(P[:, 1])) * np.sin(P[:, 1] * 3.3 + P[:, 2] * 2.7)
    return np.array(list(CARDS.values()))[i] * (1 + 0.12 * rough)[:, None]


def phone(x):
    """Light 0..1 to the number 0..1 as a phone draws: brighter in the middle than a screen asks for, softer at both ends."""
    x = np.clip(x, 0, 1)
    u = np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055) ** 0.85
    return u - 0.3 * np.sin(2 * np.pi * u) / (2 * np.pi)


_x = np.linspace(0, 1, 200001)
TRUE = np.repeat(np.interp(np.arange(256) / 255, phone(_x), _x)[:, None], 3, 1)  # that curve as exposure.Curve keeps it


def shot(light, rng):
    """A picture of so much light (h, w, 3 RGB): BGR bytes with the sensor's noise and end, the curve, the codec."""
    x = light + rng.normal(0, 1, light.shape) * np.sqrt(1e-4 * np.maximum(light, 0) + 6e-4**2)
    v = phone(x)[..., ::-1] * 255 + rng.normal(0, 1, light.shape)
    return cv2.imdecode(cv2.imencode(".jpg", np.clip(v + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])[1], cv2.IMREAD_COLOR)


def places(n, mid, rng):
    """Rings about the box, near and far by turns."""
    s = np.arange(n) / n
    turn, up, far = 2 * np.pi * 5 * s, np.radians(25 + 45 * s), 310 + 90 * np.sin(2 * np.pi * 7.3 * s)
    C = mid + (far * np.stack([np.cos(up) * np.cos(turn), np.cos(up) * np.sin(turn), np.sin(up)])).T
    z = mid + rng.normal(0, 12, (n, 3)) - C
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    x = np.stack([-np.sin(turn), np.cos(turn), 0 * turn], 1)
    x -= (x * z).sum(1, keepdims=True) * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    R = np.stack([x, np.cross(z, x), z], 1)
    return R, -np.einsum("nij,nj->ni", R, C)


def lights(s, R, t):
    """What comes from every pixel under 1 ms of flash, and by the room, linear RGB."""
    a, b = np.meshgrid(np.arange(W), np.arange(H))
    d, C = np.stack([(a - K[0, 2]) / K[0, 0], (b - K[1, 2]) / K[1, 1], np.ones(a.shape)], -1) @ R, -R.T @ t
    r = s.scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C, d.shape), d], -1).astype(np.float32)))
    z, hit = r["t_hit"].numpy(), np.isfinite(r["t_hit"].numpy())
    P, N, own = C + z[hit][:, None] * d[hit], r["primitive_normals"].numpy()[hit].astype(float), r["geometry_ids"].numpy()[hit] == 0
    N *= np.sign(-(N * d[hit]).sum(1))[:, None]
    c = np.empty((len(P), 3))
    c[own] = cards((P[own] - s.o) @ s.A, None)
    q = P[~own]
    c[~own] = (0.035 + 0.785 * map_coordinates(s.sheet, [(s.h - q[:, 1]) * 6 + 299.5, q[:, 0] * 6 + 299.5], order=1, cval=1.0))[:, None]
    v = R.T @ (synth.LAMP - t) - P
    far = np.linalg.norm(v, axis=1)
    free = ~s.scene.test_occlusions(o3d.core.Tensor(np.c_[P + N * 0.05, v / far[:, None]].astype(np.float32)), tfar=1e3).numpy()
    out = []
    for e in (FLASH * (np.clip((N * v).sum(1) / far, 0, 1) * free + 0.15) / (far / 300) ** 2, np.full(len(P), ROOM)):
        im = np.zeros((H, W, 3))
        im[hit] = c * e[:, None]
        out.append(cv2.GaussianBlur(im, (0, 0), 0.7))
    return out


def regulated(flash, room, before):
    """The length that leaves half a percent of the picture burnt out, not known before the picture before: `before` was its answer to that."""
    top = np.percentile((flash @ [0.299, 0.587, 0.114])[::4, ::4], 99.5)
    want = float(np.clip((0.85 - ROOM) / top, 0.05, 1.5))
    return want, before if before else want


def film(folder, n, seed=0):
    """The pictures of every way to flash, and what there is to know of them."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    s = synth.Stage("box", 0, 25, synth.alone())
    R, t = places(n, s.mid, rng)
    out = {w: np.lib.format.open_memmap(folder / f"{w}.npy", "w+", np.uint8, (n, H, W, 3)) for w in WAYS}
    ms, before = {w: np.zeros(n) for w in WAYS}, None
    for k in range(n):
        flash, room = lights(s, R[k], t[k])
        want, now = regulated(flash, room, before)
        before = want
        for w, how in WAYS.items():
            ms[w][k] = how(k, now)
            out[w][k] = shot(flash * ms[w][k] + room, np.random.default_rng(1000 * seed + k))
    np.savez(folder / "film.npz", R=R, t=t, **{f"ms {w}": v for w, v in ms.items()})
    return s


class Views:
    """As views.Views, of what `film` made; the poses a little off, as real ones are."""

    def __init__(self, folder, way, mesh_, seed=1):
        f, rng = np.load(folder / "film.npz"), np.random.default_rng(seed)
        n = len(f["R"])
        self.R, self.t = mesh_.poses(camera.rotation(rng.normal(0, 2e-4, (n, 3))) @ f["R"], f["t"] + rng.normal(0, 0.06, (n, 3)))
        self.K, self.sharp, self.size, self.frame, self.ms = np.tile(K, (n, 1, 1)), np.ones(n), (W, H), np.arange(n), f[f"ms {way}"]
        self.pictures, self.masked = np.load(folder / f"{way}.npy", mmap_mode="r"), np.zeros((n, H, W), bool)

    def __len__(self):
        return len(self.R)

    C = property(lambda self: -np.einsum("nji,nj->ni", self.R, self.t))


def thing(s):
    """The box as a fine mesh in its own frame: the board's, moved."""
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(s.V @ s.A.T + [0, 0, 20.05]), o3d.utility.Vector3iVector(s.F)).subdivide_midpoint(6)
    return mesh.Mesh(np.asarray(m.vertices), np.asarray(m.triangles).astype(np.int64), np.zeros(len(m.vertices)), np.eye(3), s.o - [0, 0, 20.05])


def judge(rgb, uv, m, s):
    """{card: (median colour error, CIEDE2000; brightness against the truth, median; half of the places within)}, and of all"""
    from skimage.color import deltaE_ciede2000, rgb2lab
    P = (m.middle - [0, 0, 20.05]) @ s.A
    x = (P[:, 0] + 45.01) / WIDE
    ok = (np.abs(x - np.round(x)) * WIDE > 1.5) & (m.Fn[:, 2] > -0.5)
    n, at = len(rgb), uv.mean(1)
    got = rgb[np.clip(((1 - at[:, 1]) * n).astype(int), 0, n - 1), np.clip((at[:, 0] * n).astype(int), 0, n - 1)] / 255.0
    got = exposure.linear(torch.tensor(got)).numpy()
    want = cards(P, None)
    enc = lambda c: np.where(c < 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)
    e = deltaE_ciede2000(rgb2lab(enc(got)), rgb2lab(enc(want)))
    b = got.mean(1) / want.mean(1)
    out = {}
    for i, name in enumerate(CARDS):
        q = ok & (np.clip(x.astype(int), 0, len(CARDS) - 1) == i)
        out[name] = [round(float(v), 3) for v in (np.median(e[q]), np.median(b[q]), np.median(np.abs(b[q] / np.median(b[q]) - 1)))]
    out["all"] = [round(float(v), 3) for v in (np.median(e[ok]), np.percentile(e[ok], 90))]
    return out


def colour(folder, way, how, m, s, uv, dv, size, curve=None):
    """`how`: "before", the flash taken for constant and a burnt pixel for as good as any; "now"."""
    import texture
    V, r = Views(folder, way, m), {}
    V.exposure = exposure.Exposure(V.ms if how != "before" else np.full(len(V), np.nan), curve, weigh=how != "before")
    cap = SimpleNamespace(board=Board.of(synth.BOARD), board_size=Board.of(synth.BOARD).size)
    lamp, white = texture.find_lamp(cap, V, m, synth.paper, r, np.arange(len(V)))
    b = texture.Baker(m, uv, size, V, [(lamp.lit(x), white) for x in V.exposure.ms], dv)
    r.update(V.exposure.report(V.pictures))
    rgb, _ = texture.bake(b, r)
    b.forget()
    return rgb, r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--views", type=int, default=72)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--only", nargs="+", choices=list(WAYS), default=list(WAYS))
    p.add_argument("--curve", type=Path, help="the camera's curve as curve.py found it; the phone's own is tried too")
    a = p.parse_args()
    import texture
    s = synth.Stage("box", 0, 25, synth.alone()) if (a.folder / "film.npz").is_file() else film(a.folder, a.views)
    m, dv = thing(s), texture.card(0.36)
    uv, true = texture.unwrap(m, a.size), exposure.Curve(TRUE)
    told = {}
    for way in a.only:
        for how, curve in (("before", None), ("now", None), ("now, its curve", exposure.Curve.load(a.curve) if a.curve else true)):
            rgb, r = colour(a.folder, way, how, m, s, uv, dv, a.size, curve)
            cv2.imwrite(str(a.folder / f"{way}, {how}.png"), rgb[..., ::-1])
            told[f"{way}, {how}"] = j = {**judge(rgb, uv, m, s), "burnt_views": r["burnt_views"], "lamp_mm": r["lamp_mm"], "paper": round(r["paper_left_over"], 3), "room_ms": r.get("room_ms")}
            print(f"{way}, {how}:", json.dumps(j), flush=True)
    (a.folder / "judged.json").write_text(json.dumps(told, indent=1))


if __name__ == "__main__":
    main()
