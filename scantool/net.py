"""Depth by Depth Anything 3 (ByteDance, Apache 2.0): of a few pictures at once, told where each was taken from (`Net`, DA3-BASE), or of each by itself
(`Single`, DA3METRIC-LARGE).

Needs only torch, OpenCV and what lies in one folder: `code/` the repository of DA3, `deps/` einops, addict and omegaconf, and one
folder for each model. No file of this repository is asked for, so that the folder and this file are all a worker's machine
has to have.
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PATCH = 14  # the picture's sides are multiples of it
SIDE = 392  # px, of the longer side of a picture as Single's net gets it
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def weights(file):
    """A .safetensors file: the length of its header, the header as JSON, and the numbers one after another."""
    b = np.memmap(file, np.uint8, "r")
    n = int.from_bytes(b[:8].tobytes(), "little")
    head = json.loads(b[8:8 + n].tobytes())
    kinds = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    return {k: torch.from_numpy(b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]].view(kinds[v["dtype"]]).reshape(v["shape"]).copy())
            for k, v in head.items() if k != "__metadata__"}


def load(home, model, device="cuda:0", most_gb=None, side=None):
    """The model that lies in the folder `model`: one without a part that hears of cameras takes a picture at a time. `side`: Single's."""
    config = json.loads((Path(home) / model / "config.json").read_text())["config"]
    if "cam_enc" in config:
        return Net(home, model, device, most_gb)
    return Single(home, model, device, most_gb, side or SIDE)


class Net:
    single = False  # it wants those pictures too that were kept before the new ones, and all their poses

    def __init__(self, home, model="DA3-BASE", device="cuda:0", most_gb=None):
        home = Path(home)
        os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")
        sys.path += [str(home / "code" / "src"), str(home / "deps")]
        from depth_anything_3.cfg import create_object
        from omegaconf import OmegaConf

        self.device = torch.device(device)
        if most_gb:  # others live on this card too
            torch.cuda.set_per_process_memory_fraction(min(1.0, most_gb * 2**30 / torch.cuda.get_device_properties(self.device).total_memory), self.device)
        config = json.loads((home / model / "config.json").read_text())["config"]
        net = create_object(OmegaConf.create(config))
        state = {k.removeprefix("model."): v for k, v in weights(home / model / "model.safetensors").items()}
        lost = net.load_state_dict(state, strict=False)
        # the rays' own branch is left out of the small one's file, and is not used here
        if lost.unexpected_keys or [k for k in lost.missing_keys if "_aux" not in k]:
            raise SystemExit(f"{model}: the weights do not fit the code: {lost}")
        self.net = net.to(self.device).eval()
        # Turing has no bfloat16 of its own: torch says it has, and is slow
        self.kind = torch.bfloat16 if torch.cuda.get_device_capability(self.device)[0] >= 8 else torch.float16
        self.mean, self.std = (torch.tensor(v, device=self.device)[:, None, None] for v in (MEAN, STD))

    @torch.inference_mode()
    def __call__(self, pictures, K, world_to_camera):
        """`pictures` (n, h, w, 3) RGB bytes without the lens, K (n, 3, 3) of these pictures, poses (n, 4, 4) in any unit.
        -> depth (n, h, w) in that unit by the poses' own spread, how sure (n, h, w)"""
        x = torch.from_numpy(np.ascontiguousarray(pictures)).to(self.device).permute(0, 3, 1, 2).float() / 255
        P = torch.from_numpy(np.asarray(world_to_camera, np.float64))
        P = P @ torch.linalg.inv(P[:1])  # the first camera is the world
        away = -(P[:, :3, :3].transpose(1, 2) @ P[:, :3, 3:])[:, :, 0]
        unit = float(away.norm(dim=1).median().clamp_min(1e-9))
        P[:, :3, 3] /= unit
        with torch.autocast("cuda", dtype=self.kind):
            out = self.net(((x - self.mean) / self.std)[None], P[None].float().to(self.device), torch.from_numpy(np.asarray(K, np.float32))[None].to(self.device))
        told = out.extrinsics[0].double().cpu()
        there = -(told[:, :3, :3].transpose(1, 2) @ told[:, :3, 3:])[:, :, 0]
        spread = lambda c: float((c - c.mean(0)).norm())
        size = spread(away) / max(spread(there), 1e-9)  # how large the net made the world the poses are of
        return out.depth[0].float() * size, out.depth_conf[0].float()


class Single(Net):
    """A net that looks at each picture by itself and is told nothing but the lens: no slip of the tracker spoils what it says. How sure it is it does not say."""

    single, FOCAL = True, 300  # px, of the lens that its unit is a metre with

    def __init__(self, home, model, device="cuda:0", most_gb=None, side=SIDE):
        """`side`: how large a picture is made for the net, whatever size it comes in. What it finds is as fine as its patches are to the picture."""
        super().__init__(home, model, device, most_gb)
        self.side = side
        self.net.half()  # all of it in 16 bits: the same depth in half the time
        self.net.head.use_sky_head = False  # a room has none: of the pixels of 6540 pictures of one 14 in a million were taken for it

    @torch.inference_mode()
    def __call__(self, pictures, K, _poses=None):
        """As Net: -> depth (n, h, w), m by the net's own measure, some 8 % off, and None"""
        (h, w), focal = np.shape(pictures)[1:3], torch.tensor(np.asarray(K, float)[:, [0, 1], [0, 1]].mean(1) / self.FOCAL, dtype=torch.float32, device=self.device)
        size = PATCH * np.round(np.array([h, w]) * self.side / max(h, w) / PATCH).astype(int)
        how = cv2.INTER_AREA if self.side < max(h, w) else cv2.INTER_CUBIC
        x = torch.from_numpy(np.stack([cv2.resize(p, size[::-1].tolist(), interpolation=how) for p in pictures])).to(self.device).permute(0, 3, 1, 2).float() / 255
        d = self.net(((x - self.mean) / self.std)[:, None].half()).depth[:, 0].float()
        return torch.nn.functional.interpolate(d[:, None], (h, w), mode="bilinear")[:, 0] * focal[:, None, None] * float(size.max()) / max(h, w), None


def warm(net, shape, n):
    """The first call builds what the next ones use; -> seconds of a later one."""
    rng = np.random.default_rng(0)
    x, K = rng.integers(0, 255, (n, *shape, 3), np.uint8), np.tile([[shape[1] * 0.74, 0, shape[1] / 2], [0, shape[1] * 0.74, shape[0] / 2], [0, 0, 1]], (n, 1, 1))
    P = np.tile(np.eye(4), (n, 1, 1))
    P[:, 0, 3] = np.arange(n) * 0.1
    for _ in range(3):
        torch.cuda.synchronize(net.device)
        t = time.perf_counter()
        net(x, K, P)
        torch.cuda.synchronize(net.device)
    return time.perf_counter() - t
