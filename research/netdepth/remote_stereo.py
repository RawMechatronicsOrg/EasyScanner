"""postscan's stereo.py on the card's machine, as it is, but never told where the laser's surface lies: only within which box and outline the
object is. So no gap knows from it what was hidden. Its source comes through the pipe with the pictures; nothing is written there."""

import os
import sys
import time
import types

out, into = os.fdopen(os.dup(1), "wb"), sys.stdin.buffer
os.dup2(2, 1)
sys.path.insert(0, "/w")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from wire import receive, send  # noqa: E402

torch.set_num_threads(2)
head, _ = receive(into)
torch.cuda.set_per_process_memory_fraction(head["most_gb"] * 2**30 / torch.cuda.get_device_properties(0).total_memory)
for name, has in (("camera", {"sigma": None}), ("cloud", {"voxel_mean": None}), ("views", {"each_sees": None}), ("open3d", {"core": types.SimpleNamespace(Tensor=lambda a: a)})):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__dict__.update(has)
stereo = types.ModuleType("stereo")
exec(compile(head["source"], "stereo.py", "exec"), stereo.__dict__)
stereo._blind = lambda P: P[..., 0] == P[..., 0]
send(out, {"ready": torch.cuda.get_device_name(0)})


class Outline:
    """The mesh, of which only the outline in each picture is known."""

    def cast_rays(self, rays):
        t = np.where(self.masks[self.k], np.float32(1), np.float32(np.inf))
        return {"t_hit": types.SimpleNamespace(numpy=lambda: t), "primitive_normals": types.SimpleNamespace(numpy=lambda: np.zeros((*t.shape, 3), np.float32))}


class Views:
    def __init__(self, **k):
        self.__dict__.update(k)

    def __len__(self):
        return len(self.R)


class Told(stereo.Stereo):
    def depth(self, k):
        self.scene.k = k
        if self.t0 and k % 20 < 2:
            print(k, f"{time.time() - self.t0:.0f} s", file=sys.stderr, flush=True)
        return super().depth(k)


while (got := receive(into)) is not None:
    head, body = got
    n, h, w = head["shape"]
    size = n * h * w
    pictures = np.frombuffer(body, np.uint8, 3 * size).reshape(n, h, w, 3)
    masked = np.unpackbits(np.frombuffer(body, np.uint8, (size + 7) // 8, 3 * size))[:size].reshape(n, h, w) > 0
    outline = np.unpackbits(np.frombuffer(body, np.uint8, (size + 7) // 8, 3 * size + (size + 7) // 8))[:size].reshape(n, h, w) > 0
    R, t, K = (np.array(head[k]) for k in ("R", "t", "K"))
    V = Views(R=R, t=t, K=K, C=-np.einsum("nji,nj->ni", R, t), size=(w, h), pictures=pictures, masked=masked)
    scene = Outline()
    scene.masks = outline
    torch.manual_seed(0)
    s = Told.__new__(Told)
    s.t0 = time.time()
    s.__init__(V, types.SimpleNamespace(scene=lambda: scene, V=np.array(head["box"])), torch.device("cuda:0"))
    a = s.points()
    send(out, {"n": len(a), "seconds": time.time() - s.t0, "gb": torch.cuda.max_memory_allocated() / 2**30}, a.astype("<f4").tobytes())
