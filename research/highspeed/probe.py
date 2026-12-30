"""Runs the high-speed probe on the phone and fetches what it filmed (README.md).

    python probe.py install                                   the app, built before
    python probe.py run OUT --name auto                       2 s at 120 frames, all automatic
    python probe.py run OUT --name lock --lock-after 120      auto exposure locked after a second
    python probe.py run OUT --name hand --exposure-ms 8 --iso 400
    python probe.py show OUT/auto.jsonl                       a run's numbers again
    python probe.py creep OUT --board 192.168.0.50            the readout by a creeping flash: LIGHTS THE LEDS

OUT gets NAME.mp4 and NAME.jsonl. The camera has to be free: `phone.py down` first, `phone.py up` afterwards.
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / "android" / "tools"), str(ROOT / "strobe")]
import phone as phones  # noqa: E402
import strobe  # noqa: E402

APP = "com.rawmechatronics.highspeedprobe"
FILES = f"/sdcard/Android/data/{APP}/files"
APK = Path(__file__).parent / "app" / "build" / "outputs" / "apk" / "debug" / "highspeedprobe-debug.apk"
AE = {0: "inactive", 1: "searching", 2: "converged", 3: "locked", 4: "flash required", 5: "precapture"}


def lines(log):
    return [json.loads(l) for l in Path(log).read_text(encoding="utf8").splitlines()]


def run(p, out, name, extras, meanwhile=None):
    """The run's log, fetched; the film beside it. `meanwhile` is called once the app is on the screen."""
    p.shell(f"am force-stop {APP}; rm -f {FILES}/{name}.*")
    p.shell("input keyevent KEYCODE_WAKEUP")
    p.shell(f"am start -W -n {APP}/.ProbeActivity --es name {name} {extras}")
    if meanwhile:
        meanwhile()
    until = time.monotonic() + 40
    while f"{name}.jsonl" not in (there := p.shell(f"ls {FILES} 2>/dev/null; true")):
        if time.monotonic() > until:
            raise phones.Refused("the run did not end: adb logcat says why")
        time.sleep(0.3)
    out.mkdir(parents=True, exist_ok=True)
    for f in (f"{name}.jsonl", f"{name}.mp4"):
        if f in there:
            p.adb("pull", f"{FILES}/{f}", str(out / f), timeout=120)
    p.shell(f"rm -f {FILES}/{name}.*")
    return out / f"{name}.jsonl"


def creep(p, out, name, board, flash_us, period_ns):
    """A run whose exposure is locked in the dark, after 1.5 s of film; 4 s after the app's start the LEDs flash for 5 s."""
    if flash_us > 2500 or flash_us * 1000 > 0.1 * period_ns:
        raise phones.Refused("an LED takes 2.5 ms and 10 % of the time at most")
    strobe.ask(board, "GET", "/strobe")  # a board that is not there says so before the camera opens
    width = str(round(flash_us))
    flash = threading.Timer(4, strobe.run, (board, {"a": width, "b": width, "c": width}, period_ns, 5))
    try:
        return run(p, out, name, "--ei seconds 11 --ei lock_after 180 --ei key_frame_s 0", flash.start)
    finally:
        flash.cancel()
        if flash.is_alive():
            flash.join()


def spread(rows, key, scale=1.0, digits=3):
    v = [r[key] * scale for r in rows if r.get(key) is not None]
    if not v:
        return "not reported"
    lo, mid, hi = min(v), statistics.median(v), max(v)
    return f"{mid:.{digits}f}" if hi - lo < 10**-digits else f"{mid:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def show(log):
    """What a run says of itself, in words."""
    rows = lines(log)
    head, end = rows[0], rows[-1]
    results = [r for r in rows if r["k"] == "result"]
    count = {k: sum(r["k"] == k for r in rows) for k in ("encoded", "failed", "lost")}
    print(f"{Path(log).stem}: {len(results)} results, {count['encoded']} frames in the film, {count['failed']} failed, {count['lost']} lost; "
          f"ended: {end.get('problem') or 'as planned'}; thermal {head['thermal']} to {end['thermal']}")
    if len(results) < 2:
        return
    ts = sorted(r["ts_ns"] for r in results)
    steps = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
    print(f"  a frame every {statistics.median(steps):.4f} ms ({min(steps):.3f} to {max(steps):.3f}), {1e3 * (len(ts) - 1) / ((ts[-1] - ts[0]) / 1e6):.2f} a second")
    print(f"  clock {head['timestamp_source']}; a result comes {spread(results, 'lag_ns', 1e-6, 1)} ms of the boot clock after its frame")
    asked = head["asked"]["lock_after"]
    groups = [("", results)] if not asked else [("before the lock: ", [r for r in results if not r.get("asked_lock")]), ("locked: ", [r for r in results if r.get("asked_lock")])]
    for title, g in groups:
        if g:
            states = sorted({AE.get(r.get("ae_state"), "not reported") for r in g})
            print(f"  {title}exposure {spread(g, 'exposure_ns', 1e-6)} ms, ISO {spread(g, 'iso', 1, 0)}, frame {spread(g, 'duration_ns', 1e-6)} ms, "
                  f"skew {spread(g, 'skew_ns', 1e-6)} ms, focus {spread(g, 'focus_diopters')} dpt, AE {', '.join(states)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-p", "--phone", help="its number or serial; left out, the only one")
    sub = p.add_subparsers(dest="do", required=True)
    sub.add_parser("install").add_argument("apk", nargs="?", type=Path, default=APK)
    sub.add_parser("show").add_argument("log", nargs="+", type=Path)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--name", required=True, help="letters, digits, - and _")
    r.add_argument("--seconds", type=int, default=2)
    r.add_argument("--ordinary", action="store_true", help="an ordinary session, to compare with (with --fps 30)")
    r.add_argument("--into", choices=["film", "screen", "both", "texture"], default="both",
                   help="where the pictures go: texture is the film and a texture the screen is drawn from; without a film only the results come")
    r.add_argument("--bare", action="store_true", help="the request as the template makes it, with the rate alone")
    r.add_argument("--size", default="1280x720")
    r.add_argument("--fps", type=int, default=120)
    r.add_argument("--fps-min", type=int, help="the lower end of the rate's range; left out, the rate is fixed")
    r.add_argument("--ae-compensation", type=int, default=0, help="in the camera's steps, on the A23 of 0.1 EV")
    r.add_argument("--lock-after", type=int, default=0, help="auto exposure and white balance locked after so many results")
    r.add_argument("--exposure-ms", type=float, default=0, help="exposure by hand")
    r.add_argument("--iso", type=int, default=400, help="with --exposure-ms")
    r.add_argument("--af", choices=["continuous", "trigger"], default="continuous")
    r.add_argument("--focus", type=float, help="the focus by hand, dioptres")
    r.add_argument("--key-frame-s", type=int, default=1, help="0: every frame is a key frame")
    c = sub.add_parser("creep")
    c.add_argument("out", type=Path)
    c.add_argument("--name", default="creep")
    c.add_argument("--board", required=True, help="the strobe's address")
    c.add_argument("--flash-us", type=float, default=300)
    c.add_argument("--period-ns", type=int, default=8_433_333, help="the frame's and 0.1 ms")
    a = p.parse_args()
    if a.do == "show":
        for f in a.log:
            show(f)
        return
    ph = phones.pick(a.phone)[0]
    if a.do == "install":
        # -g: the camera is allowed at once
        print(ph.adb("install", "-r", "-g", str(a.apk), timeout=300).strip().splitlines()[-1])
        return
    if a.do == "creep":
        show(creep(ph, a.out, a.name, a.board, a.flash_us, a.period_ns))
        return
    w, h = map(int, a.size.split("x"))
    extras = f"--ei seconds {a.seconds} --ei width {w} --ei height {h} --ei fps {a.fps} --ei fps_min {a.fps_min or a.fps}" \
             f" --ei ae_compensation {a.ae_compensation} --ei lock_after {a.lock_after} --ei key_frame_s {a.key_frame_s}"
    extras += f" --es into {a.into}"
    if a.bare:
        extras += " --ez bare true"
    if a.ordinary:
        extras += " --ez ordinary true"
    if a.exposure_ms:
        extras += f" --el exposure_ns {round(a.exposure_ms * 1e6)} --ei iso {a.iso}"
    extras += f" --es af hand --ef focus_diopters {a.focus}" if a.focus is not None else f" --es af {a.af}"
    show(run(ph, a.out, a.name, extras))


if __name__ == "__main__":
    try:
        main()
    except (phones.Refused, OSError) as e:
        sys.exit(str(e))
