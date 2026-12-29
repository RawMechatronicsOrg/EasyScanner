"""Scan Tool: point the phone at a room and it is built on the PC's screen while you walk. The third way to scan, and the one for
those who like to tinker: it wants the flash board, a PC with graphics cards and a model set up by hand (README.md).

  python scantool.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --farm FARM.json --out DIR
  python scantool.py check --farm FARM.json
  python scantool.py try CAPTURE --calibrations DIR --farm FARM.json --out DIR

Then http://127.0.0.1:8770, as research/lines/room.py, whose steps it takes: the focus, the flash, the camera and the laser's
plane calibrated on the board. Then it looks round at the board, and the walk begins; the room grows on http://127.0.0.1:8772.
`check` tells of each card whether it comes up and how fast it is. `try` needs no phone: a walk filmed before goes through the
host as if it came now.
"""

import argparse
import atexit
import json
import queue
import subprocess
import sys
import tempfile
import time
import urllib.request
import webbrowser
from pathlib import Path

import cv2
import numpy as np

from farm import Farm, Job, cards

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "research" / "lines"))
import room  # noqa: E402
import strobed  # noqa: E402

BY_MAP = 73  # of a result's header: the pose is the map's (android/core/engine/src/frame_out.rs)
PAGE = 8772


def builder(a, out):
    """build.py on what the host sees, `a` the arguments; what it says goes to build.log."""
    Path(out).mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([a.gpy, str(HERE / "build.py"), "--live", f"http://127.0.0.1:{strobed.VIEW}", "--calibrations", str(a.calibrations), "--farm", str(a.farm),
                             "--out", str(out), "--port", str(PAGE), "--rate", str(a.rate), "--stay"],
                            stdin=subprocess.DEVNULL, stdout=open(Path(out) / "build.log", "w", encoding="utf8"), stderr=subprocess.STDOUT)


def state(out):
    """What the page says of the room in the folder `out`; nothing while another's is still there."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PAGE}/state", timeout=2) as r:
            s = json.loads(r.read())
    except (OSError, ValueError):
        return {}
    return s if s.get("out") == str(Path(out).resolve()) else {}


def awake(build, out, since):
    """The cards, once each has answered or failed, or had its time (build.py goes on without those that had it); None before."""
    if build.poll() is not None:
        raise RuntimeError("build.py ended: " + (Path(out) / "build.log").read_text(encoding="utf8", errors="replace")[-600:])
    cards = state(out).get("workers")
    return cards if cards and (time.monotonic() - since > 125 or not any(w["state"] == "starting" for w in cards)) else None


def end(p):
    """With what it started."""
    if p and p.poll() is None:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if sys.platform == "win32" else p.terminate()


class ScanTool(room.Room):
    STEPS = ["Focus", "Light", "Camera", "Laser", "Room", "Done"]
    build, lost = None, 0

    def beside(self, name):
        told = Path(self.a.calibrations, "boardless.json")
        self.without = name == "room" and self.told(told)
        return ["--boardless", strobed.wsl(told), "--room"] if self.without else []

    def wake(self):
        if not self.without:
            raise RuntimeError("No boardless.json for this lens: calibrate the camera again.")
        end(self.build)
        self.show(4, "Waking the graphics cards", "Keep the phone over the board.", say="Waking the graphics cards. Keep the phone over the board.")
        self.folder = Path(self.a.out) / time.strftime("room-%Y%m%d-%H%M%S")
        self.build = builder(self.a, self.folder)
        atexit.register(end, self.build)
        since = time.monotonic()
        while (cards := awake(self.build, self.folder, since)) is None:
            self.check()
            self.show(chips=[[w["name"], w["card"] or w["state"], bool(w["card"])] for w in state(self.folder).get("workers") or []])
            time.sleep(0.5)
        if not any(w["state"] == "ready" for w in cards):
            raise RuntimeError(f"No graphics card answered: {self.folder / 'workers.log'}")
        webbrowser.open(f"http://127.0.0.1:{PAGE}")

    def ready(self):
        self.show(4, "Look round at the board", "Move the phone over the board, from all sides, until I say so.", say="Move the phone over the board, from all sides. It learns what stands around.")
        since = None
        for h in self.frames(150):
            if h is None:
                continue
            seen, by_map = h[strobed.H["corners"]] >= 12, h[BY_MAP] == 1
            since = (since or time.monotonic()) if by_map else None
            self.show(alert="" if seen or by_map else "The board is not in sight", chips=[["place told by", "the map" if by_map else "the board" if seen else "-", bool(by_map)]])
            if since and time.monotonic() - since > 0.7:
                return
        raise RuntimeError("It could not find its way at the board. Keep the whole board in the picture for some twenty seconds, and move over it.")

    def amiss(self, h):
        self.lost = 0 if h[BY_MAP] == 1 else self.lost + 1
        return "Lost. Go back to where you have been" if self.lost > 20 else ""

    def done(self):
        self.show(5, "Putting the rest together", "The lights and the laser are off, you can put the phone down.", view="none", say="The walk is over. Putting the rest together.")
        told, t = self.folder / "room.json", time.monotonic()
        while not told.exists() and self.build.poll() is None and time.monotonic() - t < 180:
            self.pause(0.5)
        if not told.exists():
            raise RuntimeError(f"The room was not finished: {self.folder / 'build.log'}")
        r = json.loads(told.read_text(encoding="utf8"))
        off = r["judged"].get("median_mm")
        self.show(5, "The room is ready", alert="The walk broke off: see build.log" if r.get("broken") else "", text=f"{self.folder / 'room.ply'}\nhttp://127.0.0.1:{PAGE}", say="The room is ready.",
                  chips=[["points", f"{r['points'] / 1e6:.1f} M", True], ["pictures used", str(r["used"]), True], *([["off the laser", f"{off:.0f} mm", off < 20]] if off is not None else [])],
                  buttons=[["walk", "Walk another room"], ["laser", "The laser again"], ["sharp", "From the beginning"]])
        print(f"result: {self.folder}", flush=True)
        while True:
            self.check()
            time.sleep(0.1)


def ours(p):
    p.add_argument("--farm", required=True, help="the cards that work on it, README.md")
    p.add_argument("--rate", type=float, default=15, help="pictures a second for the cards, of the 30 filmed; `check` tells what they can do")


def more(p):
    room.more(p)
    ours(p)
    p.set_defaults(gpy=sys.executable)


def check(args):
    p = argparse.ArgumentParser(prog="scantool.py check", description="Does each card come up, and how fast is it?")
    p.add_argument("--farm", required=True)
    a = p.parse_args(args)
    # six pictures of a wall from places 5 cm apart, three of them new: what a walk gives a card
    rng = np.random.default_rng(0)
    wall = cv2.resize(rng.integers(0, 255, (40, 60, 3), np.uint8), (900, 600), interpolation=cv2.INTER_CUBIC)
    views = []
    for i in range(6):
        pose = np.eye(4)
        pose[0, 3] = -0.05 * i
        views.append((cv2.imencode(".jpg", wall[50:554, 100 + 20 * i:478 + 20 * i])[1].tobytes(), np.array([[400.0, 0, 189], [0, 400, 252], [0, 0, 1]]), pose))
    with tempfile.TemporaryDirectory() as d:
        logs = [open(Path(d) / f"{i}.log", "w+", encoding="utf8", errors="replace") for i in range(len(cards(a.farm)))]
        farms, sum_ = [Farm([c], log) for c, log in zip(cards(a.farm), logs)], 0.0
        for farm, log in zip(farms, logs):
            w, t = farm.workers[0], time.monotonic()
            while w.state == "starting" and time.monotonic() - t < 120:
                time.sleep(0.1)
            ms = []
            for _ in range(8 if w.state == "ready" else 0):
                farm.put(Job(views, 3))
                try:
                    farm.answers.get(timeout=30)
                except queue.Empty:
                    break
                ms.append(w.ms[-1])
            if len(ms) == 8:
                rate = 3000 / float(np.median(ms))
                sum_ += rate
                print(f"{w.name}: {w.card}, {np.median(ms):.0f} ms for three pictures, {rate:.0f} a second")
            else:
                log.flush()
                log.seek(0)
                print(f"{w.name}: does not work ({w.state})\n   " + "\n   ".join(log.read().strip().splitlines()[-4:] or farm.notes))
        for farm in farms:
            farm.end()
        for log in logs:
            log.close()
    if not sum_:
        raise SystemExit("no card works")
    print(f"together {sum_:.0f} pictures a second; ask for no more than two thirds of it, --rate {max(1, min(30, round(sum_ * 2 / 3)))}")


def trial(args):
    p = argparse.ArgumentParser(prog="scantool.py try", description="A walk filmed before, through the host as if it came now.")
    p.add_argument("capture")
    p.add_argument("--calibrations", required=True, help="the folder with live_intrinsics.json, laser_plane.json and boardless.json of that walk")
    ours(p)
    p.add_argument("--out", required=True)
    p.add_argument("--host", default="$HOME/target/boardless/release/easyscanner-host", help="easyscanner-host in WSL")
    p.add_argument("--gpy", default=sys.executable, help="Python with torch for the card (default: this one)")
    a = p.parse_args(args)
    out = Path(a.out) / time.strftime("room-%Y%m%d-%H%M%S")
    build = builder(a, out)
    host = None
    try:
        since = time.monotonic()
        while (cards := awake(build, out, since)) is None:
            time.sleep(0.5)
        print("cards:", ", ".join(f"{w['name']} ({w['card'] or w['state']})" for w in cards), flush=True)
        line = (f"export LD_LIBRARY_PATH=/opt/opencv-4.14.0/lib; exec {a.host} replay '{strobed.wsl(a.capture)}' --out '{strobed.wsl(out / 'replay')}' "
                f"--boardless '{strobed.wsl(Path(a.calibrations) / 'boardless.json')}' --room --pace --view {strobed.VIEW}")
        host = subprocess.Popen(["wsl.exe", "-d", "Ubuntu-24.04", "-e", "bash", "-c", line], stdin=subprocess.DEVNULL, stdout=open(out / "host.log", "w"), stderr=subprocess.STDOUT)
        webbrowser.open(f"http://127.0.0.1:{PAGE}")
        print(f"http://127.0.0.1:{PAGE}", flush=True)
        while not (out / "room.json").exists():
            awake(build, out, since)
            if host.poll():
                raise RuntimeError("the host ended: " + (out / "host.log").read_text(encoding="utf8", errors="replace")[-600:])
            time.sleep(1)
        print((out / "room.json").read_text(encoding="utf8"), "\nthe page stays until this is ended (Ctrl+C)", flush=True)
        build.wait()
    except RuntimeError as e:
        raise SystemExit(str(e))
    except KeyboardInterrupt:
        pass
    finally:
        end(host)
        end(build)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] in (["try"], ["check"]):
        (trial if sys.argv[1] == "try" else check)(sys.argv[2:])
    else:
        strobed.main(ScanTool, __doc__, more)
