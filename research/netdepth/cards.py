"""The nets' depth of the cut pictures, asked of a card on another machine.

    python cards.py WORK CARD base|metric|stereo [scan ...] [--size 504] [--many 6] [--as NAME]

CARD is a file: {"command": [...], "free": [...], "models": {"base": "DA3-BASE", "metric": "/w/DA3METRIC-LARGE"}, "need_gb": {...}}: `command`
starts a container with torch and the Scan Tool's folder at /w, and ends in `python`; `free` prints the MB free on the card. It is looked at
first, and nothing is started while less than the net needs, and a bit, is free: others live there.

BASE sees `--many` pictures at once, told where each was taken from, METRIC one alone. -> WORK/scan/NAME-504.npz: depth of every picture,
1/50 mm, half size, each as if its middle were 400 mm away, and `size`, what to multiply it by for the net's own. `stereo`: postscan's stereo of its own frames -> WORK/scan/stereo.npz, points, normals, how many pictures agree,
the board's frame"""

import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import common
from wire import receive, send

SPARE = 0.35  # GB of the card left to those who are there


def neighbours(k, C, mid, n):
    """The picture k and n - 1 more from about it: some 20 degrees away, and apart from each other."""
    a = (C - mid) / np.linalg.norm(C - mid, axis=1, keepdims=True)
    turn = np.degrees(np.arccos(np.clip(a @ a[k], -1, 1)))
    out = [k]
    for i in np.argsort(np.abs(turn - 20) + 100 * (turn < 5)):
        if len(out) < n and all(np.degrees(np.arccos(np.clip(a[i] @ a[j], -1, 1))) > 10 for j in out):
            out.append(int(i))
    return out


class Card:
    def __init__(self, card, net, patient=4 * 3600):
        told = json.loads(Path(card).read_text(encoding="utf-8"))
        need, t = told["need_gb"][net], time.time()
        while (free := int(subprocess.run(told["free"], capture_output=True, text=True, check=True).stdout.split()[0]) / 1024) < need + SPARE:
            if time.time() - t > patient:
                raise SystemExit(f"only {free:.1f} GB free on the card, {need} needed")
            time.sleep(20)
        print(f"{free:.1f} GB free on the card", flush=True)
        code = base64.b64encode((common.HERE / ("remote_stereo.py" if net == "stereo" else "remote.py")).read_bytes()).decode()
        run = [*told["command"][:-1], told["command"][-1] + f""" -c "import base64;exec(base64.b64decode('{code}'))\""""]
        self.p = subprocess.Popen(run, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        source = (common.HERE.parent / "postscan" / "stereo.py").read_text(encoding="utf-8") if net == "stereo" else None
        send(self.p.stdin, {"model": told["models"].get(net), "most_gb": need, "source": source})
        self.answer()

    def answer(self):
        got = receive(self.p.stdout)
        if got is None:
            raise SystemExit("the card's machine hung up: " + self.p.stderr.read().decode(errors="replace")[-2000:])
        return got

    def ask(self, head, body=b"", answer=True):
        send(self.p.stdin, head, body)
        return self.answer() if answer else None

    def close(self):
        self.p.stdin.close()
        self.p.wait(30)


def stereo(card, scan):
    """All of postscan's frames of a scan, cut to the object, sent; its points saved."""
    import open3d as o3d
    import views
    V, M, d = views.Views.load(scan.frames()), scan.mesh, scan.dir
    scene, (w, h) = M.scene(), V.size
    corners = np.stack(np.meshgrid(*zip(M.V.min(0) - 6, M.V.max(0) + 6), indexing="ij"), -1).reshape(-1, 3)
    uv = np.einsum("nij,mj->nmi", V.R, corners) + V.t[:, None]
    uv = uv[..., :2] / uv[..., 2:] * V.K[:, None, [0, 1], [0, 1]] + V.K[:, None, [0, 1], [2, 2]]
    lo, hi = uv.min(1) - 45, uv.max(1) + 45
    cw, ch = (int(min(np.percentile((hi - lo)[:, i], 95), m)) // 8 * 8 for i, m in enumerate((w, h)))
    at = np.stack([np.clip((lo + hi)[:, 0] / 2 - cw / 2, 0, w - cw), np.clip((lo + hi)[:, 1] / 2 - ch / 2, 0, h - ch)], 1).astype(int)
    pic, mask, out, K = [], [], [], V.K.copy()
    y, x = np.mgrid[0:ch, 0:cw]
    for k, (a, b) in enumerate(at):
        pic.append(np.array(V.pictures[k, b:b + ch, a:a + cw]))
        mask.append(np.array(V.masked[k, b:b + ch, a:a + cw]))
        K[k, 0, 2], K[k, 1, 2] = K[k, 0, 2] - a, K[k, 1, 2] - b
        r = np.stack([(x - K[k, 0, 2]) / K[k, 0, 0], (y - K[k, 1, 2]) / K[k, 1, 1], np.ones(x.shape)], -1) @ V.R[k]
        met = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(V.C[k], r.shape), r], -1).astype(np.float32)))
        out.append(np.isfinite(met["t_hit"].numpy()))
    body = np.stack(pic).tobytes() + np.packbits(np.stack(mask)).tobytes() + np.packbits(np.stack(out)).tobytes()
    head, got = card.ask({"shape": [len(V), ch, cw], "R": V.R.tolist(), "t": V.t.tolist(), "K": K.tolist(), "box": [M.V.min(0).tolist(), M.V.max(0).tolist()]}, body)
    a = np.frombuffer(got, "<f4").reshape(-1, 7).astype(float)
    np.savez(d / "stereo.npz", P=a[:, :3] @ M.R + M.o, n=a[:, 3:6] @ M.R, votes=a[:, 6])
    print(f"{scan.name}: {len(V)} frames cut to {cw} x {ch}, {len(a)} points of stereo, {head['seconds']:.0f} s, {head['gb']:.1f} GB", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("card")
    p.add_argument("net", choices=("base", "metric", "stereo"))
    p.add_argument("scan", nargs="*")
    p.add_argument("--size", type=int, default=504)
    p.add_argument("--many", type=int, default=6)
    p.add_argument("--as", dest="name")
    a = p.parse_args()
    card = Card(a.card, a.net)
    for name in a.scan or common.scans(a.work):
        if a.net == "stereo":
            stereo(card, common.Scan(a.work, name))
            continue
        d = Path(a.work) / name
        z = np.load(d / f"cut-{a.size}.npz")
        rgb, K, R, t = z["rgb"], z["K"], z["R"], z["t"]
        E = np.tile(np.eye(4), (len(R), 1, 1))
        E[:, :3, :3], E[:, :3, 3] = R, t
        C, at = -np.einsum("nji,nj->ni", R, t), np.linalg.norm(t, axis=1).mean()
        card.ask({"pictures": rgb.shape}, rgb.tobytes(), answer=False)
        depth, sure, ms, size = [], [], [], []
        for k in range(len(rgb)):
            of = neighbours(k, C, np.zeros(3), a.many) if a.net == "base" else [k]
            for _ in range(20):
                head, body = card.ask({"of": of, "K": K[of].tolist(), "poses": E[of].tolist(), "keep": 1})
                if "failed" not in head:
                    break
                print(name, k, head["failed"][:160], flush=True)
                time.sleep(15)
            else:
                raise SystemExit("no room on the card: " + head["failed"])
            n = int(np.prod(head["shape"]))
            depth.append(np.frombuffer(body, "<u2", n).reshape(head["shape"])[0, ::2, ::2])
            sure.append(np.frombuffer(body, np.uint8, offset=2 * n).reshape(head["sure"])[0, ::2, ::2])
            ms.append(head["ms"])
            size.append(head["size"])
        np.savez(d / f"{a.name or a.net}-{a.size}.npz", depth=np.stack(depth), sure=np.stack(sure), size=np.array(size))
        print(f"{name}: {len(rgb)} pictures, {np.median(ms):.0f} ms each, {head['gb']:.2f} GB; the middle of a picture {400 * np.median(size):.0f} mm away by the net, the object's {at:.0f}", flush=True)
    card.close()


if __name__ == "__main__":
    main()
