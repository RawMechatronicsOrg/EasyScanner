"""Pictures of a mesh without Blender: rays, a lamp by the eye, colours from a texture or for what is guessed."""

import numpy as np
import open3d as o3d


def ring(count=4, up=0.55):
    """Directions to look from, about the object."""
    a = np.radians(np.arange(count) * 360 / count - 60)
    d = np.stack([np.cos(a), np.sin(a), np.full(count, up)], 1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def picture(mesh, toward, width=760, height=520, colour=None, back=250):
    """`toward`: from the object to the eye. colour(face, bary, normal) -> RGB 0..1, or None for plain clay."""
    toward = np.asarray(toward, float) / np.linalg.norm(toward)
    lo, hi = mesh.V.min(0), mesh.V.max(0)
    mid, up = (lo + hi) / 2, np.array([0, 1.0, 0]) if abs(toward[2]) > 0.95 else np.array([0, 0, 1.0])
    x = np.cross(up, toward)
    x /= np.linalg.norm(x)
    y = np.cross(toward, x)
    c = (np.array(np.meshgrid(*zip(lo, hi))).reshape(3, -1).T - mid) @ np.stack([x, y], 1)
    step = 1.08 * max(np.ptp(c[:, 0]) / width, np.ptp(c[:, 1]) / height)
    a, b = np.meshgrid((np.arange(width) - width / 2) * step, (height / 2 - np.arange(height)) * step)
    O = mid + toward * np.linalg.norm(hi - lo) * 2 + a[..., None] * x + b[..., None] * y
    r = mesh.scene().cast_rays(o3d.core.Tensor(np.concatenate([O, np.broadcast_to(-toward, O.shape)], -1).astype(np.float32)))
    f, hit = r["primitive_ids"].numpy().astype(np.int64), np.isfinite(r["t_hit"].numpy())
    im = np.full((height, width, 3), back, np.uint8)
    w = r["primitive_uvs"].numpy()[hit]
    w = np.c_[1 - w.sum(1), w]
    n = (mesh.N[mesh.F[f[hit]]] * w[..., None]).sum(1)
    light = toward * 0.55 - x * 0.45 + y * 0.6
    shade = 0.32 + 0.72 * np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
    rgb = np.full((hit.sum(), 3), 0.8) if colour is None else colour(f[hit], w, n)
    im[hit] = np.clip(rgb * shade[:, None] * 255, 0, 255).astype(np.uint8)
    return im


def guessed(mesh):
    """Clay, red where nobody measured."""
    return lambda f, w, n: np.where(mesh.unseen[f][:, None], [0.95, 0.35, 0.25], [0.78, 0.8, 0.82])


def textured(mesh, uv, image):
    """image: RGB, row 0 at v = 1; uv: (faces, 3, 2)"""
    h, w0 = image.shape[:2]

    def colour(f, w, n):
        q = (uv[f] * w[..., None]).sum(1)
        i, j = np.clip((q[:, 0] * w0).astype(int), 0, w0 - 1), np.clip(((1 - q[:, 1]) * h).astype(int), 0, h - 1)
        return np.clip(image[j, i] / 255.0 * 1.35, 0, 1)
    return colour


def sheet(pictures, columns=2):
    rows = [np.hstack(pictures[i:i + columns]) for i in range(0, len(pictures) - len(pictures) % columns, columns)]
    return np.vstack(rows)
