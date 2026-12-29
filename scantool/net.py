"""Depth of a few pictures at once by Depth Anything 3 (ByteDance, Apache 2.0), told where each was taken from.

Needs only torch and what lies in one folder: `code/` the repository of DA3, `deps/` einops, addict and omegaconf, and one
folder for each model. No file of this repository is asked for, so that the folder and this file are all a worker's machine
has to have.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PATCH = 14  # the picture's sides are multiples of it
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def weights(file):
    """A .safetensors file: the length of its header, the header as JSON, and the numbers one after another."""
    b = np.memmap(file, np.uint8, "r")
    n = int.from_bytes(b[:8].tobytes(), "little")
    head = json.loads(b[8:8 + n].tobytes())
    kinds = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    return {k: torch.from_numpy(b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]].view(kinds[v["dtype"]]).reshape(v["shape"]).copy())
            for k, v in head.items() if k != "__metadata__"}


class Net:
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
