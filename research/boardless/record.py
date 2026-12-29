"""The recordings the pose without a board is judged on: a person moves the phone, this does the rest.

  python record.py [-p PHONE] [--out DIR] [--only orbit,leave] [--exposure-ms 8]

The phone on adb is started, set and streamed by android/tools/phone.py (docs/REMOTE.md); nothing is
touched on it. Each take says what to do, waits for Enter, and then speaks in beeps, as the hands are full:

  short short short LONG   start moving
  two short                (the take that leaves the board) leave it now; two more: come back
  LONG LONG                done

Then the take is looked at (is the board seen, is the picture sharp and textured, did frames get lost) and
kept or done again. At the end every take is run through the tracker.
"""

import argparse
import json
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent / "android" / "tools"
sys.path[:0] = [str(TOOLS), str(HERE)]      # `phone` is the tools' one: there is another here

import phone as remote  # noqa: E402
import sequence  # noqa: E402
from board import BoardPose  # noqa: E402

SETUP = """
Before the first take:
  - the board flat, the object on it, both still until the last take; things with a pattern beside them
    (a magazine, a box, cloth: a bare white table gives the tracker nothing to hold on to);
  - a bright, steady light: the exposure is short, and a dark picture is noise;
  - the laser off, except where a take asks for it.
"""

TAKES = {
    "orbit": (40, None, "Slowly around the object, as in a scan: about 45 degrees to one side and back to the other,\n"
              "    30-40 cm away. The board stays in the picture all the time."),
    "fast": (30, None, "The same path about twice as fast. The board stays in the picture."),
    "leave": (45, (12, 30), "Start over the board. At the two short beeps slide to the things beside it until the board is out of\n"
              "    the picture, and look about there; at the next two come back to where you began."),
    "close": (35, None, "Close, 20-25 cm: along the object and over it, tilting. At least a third of the board in the picture."),
    "laser": (40, None, "The laser ON. As the first take: a slow scan of the object, the line on it."),
}


def beep(*pattern):
    """Short (0) and long (1) tones; without a sound card the terminal's bell."""
    try:
        import winsound

        for long in pattern:
            winsound.Beep(1200 if long else 900, 550 if long else 140)
            time.sleep(0.09)
    except (ImportError, RuntimeError):
        print("\a" * len(pattern), end="", flush=True)


def frames_coming(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as s:
            s.settimeout(3)
            s.sendall(b"status\n")
            a = json.loads(s.makefile("r", encoding="utf8").readline())["ok"]
        return a["capture_dir"] if (a.get("last_second") or {}).get("frames_received", 0) > 5 else None
    except (OSError, ValueError, KeyError):
        return None


def windows_path(p):
    return Path(f"{p[5].upper()}:{p[6:]}") if p.startswith("/mnt/") else Path(p)


def take(p, name, out):
    """Streams one take; its capture's folder."""
    seconds, turns, _ = TAKES[name]
    before = set(out.glob("*/capture.json"))
    for n in range(3):
        beep(0)
        time.sleep(0.6)
    live = subprocess.Popen(
        [sys.executable, str(TOOLS / "phone.py"), "-p", p.serial, "live", "--out", str(out), "--", "--max-long-side", "1440", "--script", "none", "--quiet", "--seconds", str(seconds + 1)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
    )
    said = []
    reader = threading.Thread(target=lambda: said.extend(live.stdout), daemon=True)
    reader.start()
    until = time.monotonic() + 40
    while frames_coming(remote.control_port(p)) is None:
        if live.poll() is not None or time.monotonic() > until:
            live.kill()
            raise remote.Refused("the stream did not start:\n" + "".join(said)[-1500:])
        time.sleep(0.2)
    beep(1)
    t0 = time.monotonic()
    for t in turns or ():
        time.sleep(max(0, t0 + t - time.monotonic()))
        beep(0, 0)
    while live.poll() is None:
        time.sleep(0.2)
    beep(1, 1)
    reader.join(2)
    new = set(out.glob("*/capture.json")) - before
    if not new:
        raise remote.Refused("no capture was written:\n" + "".join(said)[-1500:])
    folder = max(new, key=lambda f: f.stat().st_mtime).parent
    (folder / "take.json").write_text(json.dumps({"take": name, "leave_s": turns}))
    return folder


def look(folder, name):
    """What the take is worth: lines for a person, and whether it can be used."""
    seq = sequence.load(folder)
    local = threading.local()

    def one(f):
        if not hasattr(local, "bp"):
            local.bp = BoardPose(seq.cam, seq.board)
        c = local.bp.corners(f.grey)
        r = local.bp.solve(c)
        m = local.bp.mask(r[0]) if r else np.zeros_like(f.grey)
        rest = cv2.goodFeaturesToTrack(f.grey, 400, 0.01, 12, mask=cv2.bitwise_not(m), blockSize=5)
        return f.t, 0 if c is None else len(c[0]), r, 0 if rest is None else len(rest), float(f.grey.mean())

    with ThreadPoolExecutor(8) as ex:
        seen = list(ex.map(one, (f for f in seq.frames() if f.i % 6 == 0)))
    if len(seen) < 5:
        return ["hardly any frames came"], False
    t = np.array([s[0] for s in seen])
    has = np.array([s[2] is not None for s in seen])
    span = t[-1] - t[0]
    lost = 1 - seq.n / max(1, round(span * 30) + 1)
    points, light = np.median([s[3] for s in seen]), np.median([s[4] for s in seen])
    first = has[t < t[0] + 8].mean()
    away = TAKES[name][1]
    says, bad = [f"{span:.0f} s, {seq.n} frames; the board in {100 * has.mean():.0f} % (first 8 s: {100 * first:.0f} %); {points:.0f} points outside it; brightness {light:.0f}"], []
    if first < 0.8:
        bad.append("the board has to be well in view for the first 8 seconds: the map is made then")
    if away is None and has.mean() < 0.7:
        bad.append("the board was out of the picture too often: it is what the result is judged by")
    if away is not None:
        gone = ~has[(t - t[0] > away[0] + 3) & (t - t[0] < away[1])]
        if len(gone) and gone.mean() < 0.5:
            bad.append("the board stayed in the picture: slide further aside")
        if has[t > t[-1] - 6].mean() < 0.5:
            bad.append("the board was not back in view at the end: the drift cannot be read")
    if points < 60:
        bad.append("little to hold on to around the board: put something with a pattern there")
    if light < 40:
        bad.append("dark: more light")
    if lost > 0.05:
        bad.append(f"{100 * lost:.0f} % of the frames did not come: Wi-Fi")
    if len(seq.gyro) < 100:
        bad.append("no gyroscope in it")
    return says + ["! " + b for b in bad], not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--phone")
    ap.add_argument("--out", default=str(remote.HOME / "boardless"))
    ap.add_argument("--only", help=f"some of {','.join(TAKES)}")
    ap.add_argument("--exposure-ms", type=float, default=8)
    ap.add_argument("--no-evaluate", action="store_true")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(TAKES)
    if unknown := [n for n in names if n not in TAKES]:
        raise remote.Refused(f"no take {', '.join(unknown)}: {', '.join(TAKES)}")
    p = remote.pick(a.phone)[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(SETUP)
    input("Hold the phone as for the first take, the board and the object in view, and press Enter: it focuses on them in 4 s ")
    p.hosted_on()
    for _ in range(4):
        beep(0)
        time.sleep(0.8)
    pr = p.lock({"exposure_ns": round(a.exposure_ms * 1e6)})["profile"]
    beep(1)
    d = pr["focus_diopters"]
    print(f"locked: {pr['exposure_ns'] / 1e6:.0f} ms, ISO {pr['iso']}, focus {f'{100 / d:.0f} cm' if d > 0.5 else 'far away'}")
    if d < 1.5:
        print("! it focused beyond the table: hold it 30-40 cm from the board and start again")
    if pr["iso"] >= 3000:
        print("! the ISO is at its end: the picture will be dark and noisy; more light is worth a new start")
    kept = []
    for name in names:
        seconds, _, what = TAKES[name]
        while True:
            print(f"\n[{name}] {seconds} s\n    {what}")
            if input("    Enter to start, s to skip: ").strip().lower() == "s":
                break
            folder = take(p, name, out)
            says, good = look(folder, name)
            print("\n".join("    " + s for s in says))
            if good or input("    Enter to do it again, k to keep it: ").strip().lower() == "k":
                kept.append(folder)
                break
    if kept and not a.no_evaluate:
        print("\nwithout the board from the 9th second on:")
        subprocess.run([sys.executable, str(HERE / "evaluate.py"), *map(str, kept), "--lens", "fit", "--out", str(out / "results")])
    print(f"\n{len(kept)} takes in {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except remote.Refused as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
