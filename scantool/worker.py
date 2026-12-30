"""One card's worker: pictures and poses come in by its standard input, depth goes out by its standard output, until the
farm hangs up. So it needs no port and no login of its own: ssh brings it up on another machine, and it ends with the line.

    python worker.py HOME [--model DA3-BASE] [--device cuda:0] [--most-gb 3] [--side 392]

HOME is the folder `net.py` describes, --model the folder in it that the model lies in: DA3-BASE, or DA3METRIC-LARGE, which is given the new pictures only and does not say how
sure it is. Beside this file only net.py and wire.py are needed.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from wire import receive, send


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("home")
    p.add_argument("--model", default="DA3-BASE")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--most-gb", type=float)
    p.add_argument("--side", type=int, help="of DA3METRIC-LARGE: how large a picture is made for the net, px of its longer side, whatever size it comes in: 392; 672 takes nearly three times as long")
    a = p.parse_args()
    # what the libraries print must not get among the answers
    out, into = os.fdopen(os.dup(1), "wb"), sys.stdin.buffer
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    if os.name == "nt":
        import msvcrt
        msvcrt.setmode(out.fileno(), os.O_BINARY)
        msvcrt.setmode(0, os.O_BINARY)
    import torch
    from net import load, warm
    net = load(a.home, a.model, a.device, a.most_gb, a.side)
    warm(net, (504, 378), 3 if net.single else 6)
    send(out, {"ready": torch.cuda.get_device_name(net.device).replace("NVIDIA GeForce ", ""), "model": a.model, "single": net.single})
    while (got := receive(into)) is not None:
        head, body = got
        t, at, x = time.perf_counter(), 0, []
        for n in head["bytes"]:
            x.append(cv2.imdecode(np.frombuffer(body, np.uint8, n, at), 1)[..., ::-1])
            at += n
        try:
            depth, sure = net(np.stack(x), head["K"], head["poses"])
        except torch.OutOfMemoryError as e:  # somebody else took the card: the farm gives the job to another
            torch.cuda.empty_cache()
            send(out, {"id": head["id"], "failed": str(e)[:200]})
            continue
        # half as fine is finer than the voxels, and a quarter of the bytes
        d = (depth[-head["new"]:, 1::2, 1::2] * 4000).clamp(0, 65535).round().to(torch.int32).cpu().numpy().astype("<u2")
        c = b"" if sure is None else (sure[-head["new"]:, 1::2, 1::2] * 16).clamp(0, 255).to(torch.uint8).cpu().numpy().tobytes()
        send(out, {"id": head["id"], "shape": d.shape, "ms": 1000 * (time.perf_counter() - t)}, d.tobytes() + c)


if __name__ == "__main__":
    main()
