"""The way back, tried: a recorded walk's frames come in at the camera's pace, the room is laid over each from its pose, the card encodes it, a page shows it
and says when. What is measured is the way from a picture's going in here to its being on the page.

    gpy serve.py CAPTURE --way WAY.npz --tape FOLDER --from 100 --seconds 20 [--way-back whole|layer] [--look net] [--width 960] [--codec avc] [--out FILE.json]

Then open http://127.0.0.1:8795/ in a browser, on this PC or on a phone after `adb reverse tcp:8795 tcp:8795`: it listens on 127.0.0.1 only. The run begins when a page is
there and ends by itself.
- whole: the camera's picture with the room over it, as one film.
- layer: only how much the layer covers, a grey film; the page lays it over a picture of its own, turned by the gyroscope from the layer's moment to the picture's.
  The page has no camera here: it is given the walk's pictures beforehand and shows them as if they were its camera's.

`--page points.html` measures another way: how many points a phone draws by itself, and how long that takes it.

Each picture carries its number as a row of dark and light squares, and the page reads it back from what it has drawn: so it is known which one is there.
Asks for `av` and `aiohttp` beside what the drawing asks for.
"""

import argparse
import asyncio
import base64
import json
import struct
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from aiohttp import WSMsgType, web
from draw import Cloud
from looks import LOOKS, layer, over
from promise import with_promise
from walked import Lens, Walked, room

FPS, BITS = 30, 12
now = lambda: time.perf_counter() * 1e3  # noqa: E731  ms


class Encoder:
    """One picture in, its bytes out at once: nothing is held back for later pictures."""

    def __init__(self, codec, w, h, bits, promise=True):
        c = self.c = av.CodecContext.create({"avc": "h264_nvenc", "hevc": "hevc_nvenc"}[codec], "w")
        c.width, c.height, c.pix_fmt, c.time_base, c.framerate = w, h, "nv12", Fraction(1, 90000), Fraction(FPS, 1)
        c.bit_rate, c.gop_size, c.max_b_frames = bits, FPS * 60, 0
        c.options = {"preset": "p2", "tune": "ull", "zerolatency": "1", "delay": "0", "rc": "vbr", "gpu": "0", "forced-idr": "1", "maxrate": str(bits), "bufsize": str(bits // 8)}  # cbr fills what a picture does not need
        if codec == "avc":
            c.options |= {"profile": "baseline"}
        self.promise = promise and codec == "avc"

    def __call__(self, nv12, k, key):
        f = av.VideoFrame.from_ndarray(nv12, format="nv12")
        f.pts, f.time_base = k * 90000 // FPS, self.c.time_base
        if key:
            f.pict_type = av.video.frame.PictureType.I
        b = b"".join(bytes(p) for p in self.c.encode(f))
        return with_promise(b) if self.promise else b


@torch.inference_mode()
def nv12(rgb):
    """(h, w, 3) bytes on the card as NV12, BT.709, 16 to 235."""
    x = rgb.float() / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    uv = torch.stack([(b - y) / 1.8556, (r - y) / 1.5748], 0)
    uv = torch.nn.functional.avg_pool2d(uv[None], 2)[0].permute(1, 2, 0).flatten(1)
    return torch.cat([16 + 219 * y, 128 + 224 * uv]).round().clamp(0, 255).byte().cpu().numpy()


@torch.inference_mode()
def grey(cover):
    y = 16 + 219 * cover.clamp(0, 1)
    return torch.cat([y, torch.full((y.shape[0] // 2, y.shape[1]), 128.0, device=y.device)]).round().byte().cpu().numpy()


def mark(plane, k, side):
    """The number `k` in the luma's first rows: light, dark, then its bits, each `side` px."""
    for i, bit in enumerate([1, 0, *((k >> b) & 1 for b in range(BITS))]):
        plane[:side, i * side:(i + 1) * side] = 235 if bit else 16


class Run:
    def __init__(self, a):
        self.a = a
        w = Walked(a.capture, a.way, str(Path(a.tape) / "mended.npz"))
        t = (w.ts - w.ts[0]) / 1e9
        self.i = [int(i) for i in np.nonzero((t >= a.begin) & (t < a.begin + a.seconds) & w.known)[0]]
        s = a.width / 1440
        self.lens, self.small = Lens(w.told["lens"], s), Lens(w.told["lens"], a.layer_width / 1440)
        self.cloud = Cloud(*room(a.tape))
        g = w.gyro()
        t0 = w.moment(self.i[0])
        self.turns = np.array([g.turn(t0, w.moment(i)) for i in self.i])
        self.poses = w.mended[self.i]
        self.pictures = [cv2.cvtColor(cv2.resize(im, (self.lens.w, self.lens.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for _, im in w.frames(self.i)]
        self.rows, self.told, self.stop = {}, [], threading.Event()
        for k in range(12):  # the card's first pictures take long
            self.make(self.pictures[0], self.poses[0], 0)
        self.ready = [self.make(p, q, k) for k, (p, q) in enumerate(zip(self.pictures, self.poses))] if a.drawn_before else None
        self.own = self.film() if a.way_back == "layer" else []
        print(f"{len(self.i)} pictures, {len(self.cloud)} points; http://127.0.0.1:{a.port}/", flush=True)

    def make(self, picture, pose, k):
        a = self.a
        who, deep = self.cloud.draw(pose, self.small, grow=1.5)
        colour, cover = layer(self.cloud, who, deep, a.look, float(self.small.f[0]))
        if a.way_back == "layer":
            x = grey(cover)
        else:
            x = nv12(over(torch.from_numpy(picture).to(self.cloud.device), colour, cover))
            mark(x, k, self.lens.h // 30)
        return x

    def head(self):
        L = self.lens
        return {"w": L.w, "h": L.h, "fps": FPS, "bits": BITS, "back": self.a.way_back, "codec": self.a.codec, "layer": [self.small.w, self.small.h], "f": L.f.tolist(), "c": L.c.tolist(),
                "dist": L.dist.tolist(), "turns": np.round(self.turns, 7).reshape(-1, 9).tolist() if self.a.way_back == "layer" else [],
                "colour": {"veil": (24, 26, 40)}.get(self.a.look, (80, 210, 190)), "uplink": self.a.uplink, "preview_ms": self.a.preview_ms - self.a.up_ms, "read_every": self.a.read_every, "keep": self.a.keep, "still": self.a.no_turn}

    def film(self):
        """The walk's pictures as a page keeps them in place of a camera."""
        e = Encoder("avc", self.lens.w, self.lens.h, 8_000_000)
        dev = self.cloud.device
        return [e(nv12(torch.from_numpy(p).to(dev)), k, k == 0) for k, p in enumerate(self.pictures)]

    def go(self, send):
        """The camera's pace. Is the drawing behind, the newest picture goes next and those before it not at all."""
        a = self.a
        size = (self.small.w, self.small.h) if a.way_back == "layer" else (self.lens.w, self.lens.h)
        e, begin, k = Encoder(a.codec, *size, a.bits, not a.no_promise), now() + 300, -1
        send(json.dumps({"begin": begin}))
        while (k := max(k + 1, int((now() - begin) * FPS / 1000))) < len(self.pictures):
            while (left := begin + k * 1000 / FPS - now()) > 0 and not self.stop.is_set():
                time.sleep(min(left, 5) / 1000 if left > 1 else 0)
            if self.stop.is_set():
                return
            came = begin + k * 1000 / FPS
            x = self.ready[k] if self.ready else self.make(self.pictures[k], self.poses[k], k)
            drawn = now()
            b = e(x, k, not self.rows)
            out = now()
            self.rows[k] = {"came": came, "drawn": drawn, "out": out, "bytes": len(b)}
            send(struct.pack("<IBd", k, len(self.rows) == 1, came) + b)
        time.sleep(1.5)
        send(json.dumps({"end": True}))


async def main(a):
    run = Run(a)
    over_ = asyncio.Event()
    loop = asyncio.get_running_loop()
    own = {f"127.0.0.1:{a.port}", f"localhost:{a.port}"}

    @web.middleware
    async def only_here(request, handler):
        # a page of the web whose name was made to lead here does not get the film
        origin = request.headers.get("Origin")
        if request.host not in own or (origin and origin.split("//")[-1] not in own):
            raise web.HTTPForbidden(text="from this PC, by its number")
        return await handler(request)

    async def page(_):
        return web.Response(text=(Path(__file__).parent / a.page).read_text(encoding="utf8"), content_type="text/html")

    async def socket(request):
        ws = web.WebSocketResponse(max_msg_size=1 << 24, compress=False)
        await ws.prepare(request)
        waiting, ask = asyncio.Queue(), request.query.get("part")
        if ask == "up":  # the film that goes up beside it, made up: nothing but its bytes
            async for _ in ws:
                run.up = getattr(run, "up", 0) + (len(_.data) if _.type == WSMsgType.BINARY else 0)
            return ws
        send = lambda m: loop.call_soon_threadsafe(waiting.put_nowait, m)  # noqa: E731

        async def write():
            while (m := await waiting.get()) is not None:
                await (ws.send_str(m) if isinstance(m, str) else ws.send_bytes(m))
                if not isinstance(m, str) and len(m) > 13:
                    k = struct.unpack_from("<I", m)[0]
                    run.rows.get(k, {})["sent"] = now()

        writer = asyncio.create_task(write())
        await ws.send_str(json.dumps(run.head()))
        async for m in ws:
            if m.type != WSMsgType.TEXT:
                continue
            j = json.loads(m.data)
            if "ping" in j:
                await ws.send_str(json.dumps({"ping": j["ping"], "pc": now()}))
            elif j.get("ready"):
                if a.way_back == "layer" and not j.get("film"):
                    for k, b in enumerate(run.own):
                        send(struct.pack("<IBd", k, 2 + (k == 0), 0) + b)
                    send(json.dumps({"film": len(run.pictures)}))
                else:
                    threading.Thread(target=run.go, args=(send,), daemon=True).start()
            elif "rows" in j:
                run.told += j["rows"]
                if j.get("kept"):
                    Path(f"{a.out or 'page'}-{j['kept_at']}.jpg").write_bytes(base64.b64decode(j.pop("kept").split(",")[1]))
                if j.get("last"):
                    run.page = {k: v for k, v in j.items() if k not in ("rows", "last")}
                    over_.set()
        run.stop.set()
        waiting.put_nowait(None)
        await writer
        over_.set()
        return ws

    app = web.Application(middlewares=[only_here])
    app.add_routes([web.get("/", page), web.get("/ws", socket)])
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", a.port).start()
    try:
        await asyncio.wait_for(over_.wait(), a.wait)
    except asyncio.TimeoutError:
        print("no page came")
    await runner.cleanup()
    tell(run)


def tell(run):
    """What a run gave, in ms from the picture's coming in, without the first second."""
    rows = [{**run.rows[r["k"]], **r} for r in run.told if r["k"] in run.rows and r["k"] >= FPS]
    f = lambda v: [round(float(x), 1) for x in np.percentile(v, [50, 95, 99])] if len(v) else None  # noqa: E731
    out = {"args": {k: v for k, v in vars(run.a).items() if k not in ("capture", "way", "tape", "out")}, "pictures": len(run.pictures), "sent_pictures": len(run.rows), "shown": len(rows), "page": getattr(run, "page", None)}
    if rows:
        for k in ("drawn", "out", "sent", "got", "decoded", "drawn_there", "next"):
            out[k] = f([r[k] - r["came"] for r in rows if r.get(k) is not None])
        out["steps"] = {b: f([r[b] - r[a] for r in rows if r.get(a) is not None and r.get(b) is not None]) for a, b in (("came", "drawn"), ("drawn", "out"), ("out", "got"), ("got", "decoded"), ("decoded", "drawn_there"), ("drawn_there", "next"))}
        out["mbit_s"] = round(sum(r["bytes"] for r in rows) * 8 / 1e6 / ((rows[-1]['k'] - rows[0]['k'] + 1) / FPS), 2)
        out["marks"] = {"read": sum(r.get("mark") is not None for r in rows), "wrong": sum(r.get("mark") not in (None, r["k"] % (1 << BITS)) for r in rows)}
        out["later_than_ms"] = {n: round(float(np.mean([r["next"] - r["came"] > n for r in rows if r.get("next")])), 4) for n in (50, 100, 150, 200)}
        if getattr(run, "up", 0):
            out["up_mbit_s"] = round(run.up * 8 / 1e6 / (len(run.pictures) / FPS), 1)
        if any("age" in r for r in rows):
            out["layer_behind_ms"] = f([r["age"] for r in rows if "age" in r])
    print(json.dumps(out, indent=1))
    if run.a.out:
        Path(run.a.out).write_text(json.dumps({**out, "rows": rows}), encoding="utf8")


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--way", required=True)
    p.add_argument("--tape", required=True)
    p.add_argument("--from", dest="begin", type=float, default=100.0, metavar="S")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--way-back", choices=("whole", "layer"), default="whole")
    p.add_argument("--look", choices=LOOKS, default="net")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--layer-width", type=int, default=960, help="the room is drawn so wide, and made larger where the picture is")
    p.add_argument("--codec", choices=("avc", "hevc"), default="avc")
    p.add_argument("--bits", type=int, default=6_000_000, help="a second")
    p.add_argument("--drawn-before", action="store_true", help="the pictures are drawn before the run: the way alone is measured, whatever else the card is busy with")
    p.add_argument("--no-promise", action="store_true", help="the film as the card gives it: a decoder then waits for pictures that never come (promise.py)")
    p.add_argument("--uplink", type=float, default=0.0, metavar="MBIT", help="so much is sent up beside it, as the phone's film is")
    p.add_argument("--up-ms", type=float, default=145.0, help="layer: how old a picture is when its pose is known here (times.py); in this run it comes in at once, so the page's own go ahead of it by so much")
    p.add_argument("--preview-ms", type=float, default=60.0, help="layer: how old the page's own picture is when it is decoded")
    p.add_argument("--read-every", type=int, default=5, help="of so many pictures the number is read back")
    p.add_argument("--no-turn", action="store_true", help="layer: it is not turned to the picture's moment, to see what that is worth")
    p.add_argument("--keep", type=int, nargs="*", default=[], metavar="N", help="these pictures are sent back as the page drew them, and left beside --out")
    p.add_argument("--port", type=int, default=8795)
    p.add_argument("--page", default="page.html")
    p.add_argument("--wait", type=float, default=180.0)
    p.add_argument("--out")
    return p


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)  # else a sleep of a ms takes up to 16
    asyncio.run(main(parser().parse_args()))
