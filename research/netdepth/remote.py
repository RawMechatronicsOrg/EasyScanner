"""What runs on the card's machine: read from the pipe, answered into the pipe, so nothing is written there. Beside it, in /w, lie net.py
and wire.py of the Scan Tool and the nets' folder (scantool/README.md). `cards.py` sends it."""

import os
import sys
import time

out, into = os.fdopen(os.dup(1), "wb"), sys.stdin.buffer
os.dup2(2, 1)
sys.path.insert(0, "/w")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from net import Net  # noqa: E402
from wire import receive, send  # noqa: E402

torch.set_num_threads(2)
MM = 50  # steps of a millimetre the depth goes back in


class Alone(Net):
    """DA3METRIC-LARGE: one picture at a time, no poses; metres by its focal length"""

    @torch.inference_mode()
    def __call__(self, pictures, K, _):
        d = []
        for p, k in zip(pictures, np.asarray(K)):
            x = torch.from_numpy(np.ascontiguousarray(p)).to(self.device).permute(2, 0, 1).float() / 255
            with torch.autocast("cuda", dtype=self.kind):
                got = self.net(((x - self.mean) / self.std)[None, None])
            d.append(got.depth[0, 0].float() * float(k[0, 0] + k[1, 1]) / 2 / 300 * 1000)
        return torch.stack(d), torch.ones(1, *d[0].shape, device=self.device)


head, _ = receive(into)
net = (Alone if "METRIC" in head["model"] else Net)("/w/home", head["model"], most_gb=head["most_gb"])
send(out, {"ready": torch.cuda.get_device_name(net.device)})
pictures = None
while (got := receive(into)) is not None:
    head, body = got
    if "pictures" in head:  # all of a scan at once
        pictures = np.frombuffer(body, np.uint8).reshape(head["pictures"])
        continue
    t = time.perf_counter()
    try:
        depth, sure = net(pictures[head["of"]], head["K"], head["poses"])
    except torch.OutOfMemoryError as e:  # somebody else needs the card: later
        torch.cuda.empty_cache()
        send(out, {"failed": str(e)[:200]})
        continue
    depth = depth[: head["keep"]]
    size = float(depth.median()) / 400  # its own metres may be several times off: sent as if the middle of it were 400 mm away, and told
    d = (depth / size * MM).clamp(0, 65535).round().to(torch.int32).cpu().numpy().astype("<u2")
    c = (sure[: head["keep"]] * 16).clamp(0, 255).to(torch.uint8).cpu().numpy()
    send(out, {"shape": d.shape, "sure": c.shape, "size": size, "ms": 1000 * (time.perf_counter() - t), "gb": torch.cuda.max_memory_allocated() / 2**30}, d.tobytes() + c.tobytes())
