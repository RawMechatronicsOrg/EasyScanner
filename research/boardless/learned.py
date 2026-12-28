"""ALIKED's corners and LightGlue's matching (https://github.com/Shiaoming/ALIKED, BSD-3; https://github.com/cvg/LightGlue,
Apache-2.0) from COLMAP's ONNX files, for compare_features.py and as an option of relocate.py.

COLMAP keeps the files in ~/.cache/colmap once it has used them. Needs onnxruntime, onnxruntime-gpu to be quick.
"""

from pathlib import Path

import cv2
import numpy as np

import relocate

# ALIKED's descriptors of the same thing in two pictures are at least so alike (test_relocate.py)
ALIKE = 0.7
FILES = Path.home() / ".cache" / "colmap"


def session(name, gpu, threads=4, gb=1):
    import onnxruntime as ort

    ort.set_default_logger_severity(4)

    o = ort.SessionOptions()
    o.intra_op_num_threads, o.log_severity_level = threads, 4
    # its pool of memory would double until the card is full
    use = [("CUDAExecutionProvider", {"device_id": 0, "gpu_mem_limit": gb << 30, "arena_extend_strategy": "kSameAsRequested"})] if gpu else []
    return ort.InferenceSession(str(next(FILES.glob(f"*-{name}.onnx"))), o, providers=[*use, "CPUExecutionProvider"])


def upright(cam, R):
    """The angle that turns a picture so that the map's axes lie as in every other so turned one, rad."""
    A = relocate.table(cam, np.array([[(cam.w - 1) / 2, (cam.h - 1) / 2]]), R)[0]
    U, _, Vt = np.linalg.svd(A)
    r = U @ np.diag([1, np.linalg.det(U @ Vt)]) @ Vt
    return np.arctan2(r[1, 0], r[0, 0])


class Aliked:
    """features(grey, clear, R) -> px, descriptors with the corner's place in the turned picture as two more columns, for Glue."""

    def __init__(self, cam, name="aliked-n16rot", gpu=True, most=1000, scale=2 / 3, turned=True, threads=4):
        self.cam, self.most, self.scale, self.turned = cam, most, scale, turned
        self.net = session(name, gpu, threads, gb=5)
        # a turned picture's corners stay in a square as wide as the diagonal
        w, h = cam.w * scale, cam.h * scale
        self.square = 32 * int(np.ceil(np.hypot(w, h) / 32))
        self.size = (self.square,) * 2 if turned else (32 * int(np.ceil(w / 32)), 32 * int(np.ceil(h / 32)))

    def __call__(self, grey, clear, R=None):
        a = -upright(self.cam, R) if self.turned and R is not None else 0.0
        c, s = np.cos(a) * self.scale, np.sin(a) * self.scale
        M = np.array([[c, -s, 0], [s, c, 0.0]])
        M[:, 2] = (np.array(self.size) - 1) / 2 - M[:, :2] @ [(self.cam.w - 1) / 2, (self.cam.h - 1) / 2]
        plain = int(cv2.mean(grey, clear)[0])
        im = cv2.warpAffine(relocate.blank(grey, clear), M, self.size, flags=cv2.INTER_AREA, borderValue=plain)
        x = np.broadcast_to(im.astype(np.float32)[None, None] / 255, (1, 3, *im.shape)).copy()
        k, d, score = self.net.run(None, {"image": x, "max_keypoints": np.array(self.most), "min_score": np.array(0.1, np.float32)})
        k, d = k[0], d[0]
        # -1..1 across the picture, or its pixels
        turned = (k + 1) / 2 * (np.array(self.size) - 1) if np.abs(k).max() <= 1.001 else k
        px = (turned - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
        at = np.round(px).astype(int)
        ok = (at >= 0).all(1) & (at[:, 0] < self.cam.w) & (at[:, 1] < self.cam.h)
        ok[ok] = clear[at[ok, 1], at[ok, 0]] > 0
        return px[ok].astype(float), np.c_[d[ok], turned[ok]].astype(np.float32)


class Glue:
    """match(a, b) of two pictures' descriptors as Aliked gives them -> pairs (i, j)."""

    def __init__(self, size, gpu=True, threads=4, sure=0.1):
        self.net, self.size, self.sure = session("aliked-lightglue", gpu, threads), np.array([size], np.float32), sure

    def __call__(self, a, b):
        if len(a) < 8 or len(b) < 8:
            return np.zeros((0, 2), int)
        m, p = self.net.run(None, {"kpts0": a[None, :, 128:], "kpts1": b[None, :, 128:], "desc0": a[None, :, :128], "desc1": b[None, :, :128], "image_size0": self.size, "image_size1": self.size})
        m, p = m.reshape(-1), p.reshape(-1)
        i = np.nonzero((m >= 0) & (p > self.sure))[0]
        return np.stack([i, m[i]], 1)


def relocator(cam, gpu=True):
    f = Aliked(cam, gpu=gpu)
    return relocate.Relocator(cam, f, Glue(f.size, gpu), alike=ALIKE)


class Method:
    """NAME[+glue][+plain][+cpu]: `plain` leaves the picture as it was taken."""

    def __init__(self, cam, name):
        name, *how = name.split("+")
        gpu = "cpu" not in how
        self.features = Aliked(cam, {"aliked": "aliked-n16rot", "aliked32": "aliked-n32"}[name], gpu, turned="plain" not in how)
        self.pair = Glue(self.features.size, gpu) if "glue" in how else lambda a, b: relocate.nearest(a[:, :128], b[:, :128])

    def match(self, a, b):
        return self.pair(a[1], b[1])
