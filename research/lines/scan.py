"""One scan that says what fitting its frames to each other is worth: a person moves the phone, this does the rest.

  python scan.py [-p PHONE] [--true 60.02x40.05x25.10] [--seconds 100] [--exposure-ms 8] [--out DIR]

Needs the phone on adb, the printed board, the laser, and a box with sharp edges, 40 to 100 mm, whose
length x width x height the calipers say. In order: the camera's calibration is checked (or made), the laser
plane is calibrated on the bare board, the box is scanned from its four sides. The phone only streams
(android/tools/phone.py live); the engine and the fit run here, and the phone keeps nothing unless --keep.

What comes out, in <capture>.engine/sessions/scan: scan.ply (the engine alone), scan_adjusted.ply (its frames
fitted), scan_adjusted_laser.ply (the laser plane fitted too, where the part allows it), and their sizes.
Better is the one nearer to the calipers, not the one whose passes agree best.
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "android" / "tools"), str(HERE.parent / "boardless")]      # `phone` is the tools' one

import phone as remote  # noqa: E402
from record import beep, frames_coming, windows_path  # noqa: E402

PASSES = 4


def ask(p, line):
    return remote.cmd_engine(p, SimpleNamespace(line=[line]))


def until(p, live, test, key, limit):
    """Waits for `test` of the run's status, showing the engine's line `key` as it changes; the status, or None in time."""
    said, end = None, time.monotonic() + limit
    while time.monotonic() < end:
        if live.poll() is not None:
            raise remote.Refused("the stream ended by itself")
        s = ask(p, "status")
        line = (s.get("messages") or {}).get(key)
        if line and line != said:
            print(f"    {line}", flush=True)
            said = line
        if test(s, line or ""):
            return s
        time.sleep(0.5)
    return None


def scan(p, live, seconds):
    print("\n[calibration] The laser OFF, the board flat and bare. Move the phone about it, 25-45 cm, tilting it every way.")
    if not until(p, live, lambda s, m: m.startswith(("SAVED", "saved calibration holds")), "calib", 600):
        raise remote.Refused("the camera's calibration did not end in 10 minutes")
    beep(1)
    input("\n[laser plane] The laser ON, the board still bare. Enter, then sweep the line over it, near and far, tilting: ")
    ask(p, "PLANE_START")
    if not until(p, live, lambda s, m: m.startswith("SAVED"), "plane", 300):
        raise remote.Refused("the laser plane did not end in 5 minutes")
    beep(1)
    print(f"\n[scan] The box on the middle of the board. {PASSES} slow passes, the line over the whole box in each, one from every side,\n"
          f"    {seconds // PASSES} s each; the board in the picture. Two short beeps: go round to the next side. Two long: done.")
    input("    Enter to start: ")
    beep(0, 0, 0, 1)
    # a session: whatever happens from here on, the end of the stream writes its files
    session = {"dir": "scan", "session_id": "scan", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "photos": False, "fresh": True}
    for line, well in (("PHOTOS_START " + json.dumps(session), "photos on"), ("SCAN_START", "scanning")):
        if not (said := ask(p, line)).startswith(well):
            raise remote.Refused(f"the scan did not start: {said}")
    t0 = time.monotonic()
    for i in range(1, PASSES + 1):
        while time.monotonic() < t0 + i * seconds / PASSES:
            time.sleep(2)
            s = ask(p, "status")
            n, a = s["numbers"], s.get("adjust") or {}
            fit = a.get("fit") or {}
            before, after = fit.get("visits_apart_before_mm"), fit.get("visits_apart_after_mm")
            print(f"\r    pass {i}: gate lets {n.get('gate_accept_pct') or 0:3.0f} %, {n.get('cloud_points') or 0:7.0f} points; "
                  f"{a.get('frames', 0)} frames" + (f", visits {before:.2f} -> {after:.2f} mm apart" if before and after else "") + "   ", end="", flush=True)
        beep(0, 0) if i < PASSES else beep(1, 1)
    print("\n    " + ask(p, "SCAN_STOP"))
    print("    " + ask(p, "PHOTOS_STOP"))
    return windows_path(ask(p, "status")["engine_dir"]) / "sessions" / "scan"


def tell(folder, truth):
    if not (folder / "adjust.json").exists():
        raise remote.Refused(f"the scan has no points two sides agree on: nothing to compare in {folder}")
    a = json.loads((folder / "adjust.json").read_text(encoding="utf8"))
    print(f"\n{'mm':<28}{'visits apart':>20}{'pieces kept back':>22}")
    for key in ("adjusted", "adjusted_laser"):
        r = a.get(key, {})
        if "file" not in r:
            print(f"{key:<28}  {r.get('not_done', 'not made')}" + (f" ({r['facing']:.3f}, {r['needed']} needed)" if "facing" in r else ""))
            continue
        f = r["fit"]
        pair = lambda b, c: f"{b:.3f} -> {c:.3f}" if b is not None and c is not None else "-"  # noqa: E731
        print(f"{r['file']:<28}{pair(f['visits_apart_before_mm'], f['visits_apart_after_mm']):>20}{pair(r['held_out_before_mm'], r['held_out_after_mm']):>22}"
              + (f"   laser plane {f['laser_plane_moved'][0]:.2f} deg, {f['laser_plane_moved'][1]:+.2f} mm" if f["laser_plane_moved"] else ""))
    print(flush=True)
    plys = [str(f) for n in ("scan", "scan_adjusted", "scan_adjusted_laser") if (f := folder / f"{n}.ply").exists()]
    subprocess.run([sys.executable, str(HERE / "size.py"), *plys, *(["--true", truth] if truth else [])])
    print(f"\n{folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--phone")
    ap.add_argument("--true", dest="truth", help="the box by the calipers: length x width x height, mm")
    ap.add_argument("--seconds", type=int, default=100, help="the scan, all passes")
    ap.add_argument("--exposure-ms", type=float, default=8)
    ap.add_argument("--keep", action="store_true", help="the phone keeps the calibrations made here, in place of its own: the next scan only checks them")
    ap.add_argument("--out", default=str(remote.HOME / "lines"))
    a = ap.parse_args()
    if a.truth and len([float(v) for v in a.truth.split("x")]) != 3:
        raise remote.Refused("--true: length x width x height")
    p = remote.pick(a.phone)[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    input("A bright, steady light; the board flat on the table. Hold the phone 30-35 cm over it and press Enter: it focuses in 4 s ")
    p.hosted_on()
    for _ in range(4):
        beep(0)
        time.sleep(0.8)
    pr = p.lock({"exposure_ns": round(a.exposure_ms * 1e6)})["profile"]
    beep(1)
    print(f"locked: {pr['exposure_ns'] / 1e6:.0f} ms, ISO {pr['iso']}, focus {100 / max(pr['focus_diopters'], 0.01):.0f} cm")
    if pr["iso"] >= 3000:
        print("! the ISO is at its end: a dark, noisy picture; more light is worth a new start")
    live = subprocess.Popen(
        [sys.executable, str(HERE.parent.parent / "android" / "tools" / "phone.py"), "-p", p.serial, "live", "--out", str(out), "--",
         "--max-long-side", "1440", "--script", "calib", "--adjust", "live", "--quiet", *(["--calibration"] if a.keep else [])],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
    )
    said = []
    threading.Thread(target=lambda: said.extend(live.stdout), daemon=True).start()
    try:
        end = time.monotonic() + 40
        while frames_coming(remote.control_port(p)) is None:
            if live.poll() is not None or time.monotonic() > end:
                raise remote.Refused("the stream did not start")
            time.sleep(0.3)
        folder = scan(p, live, a.seconds)
    except (remote.Refused, KeyboardInterrupt):
        print("".join(said)[-1500:], file=sys.stderr)
        raise
    finally:
        # the capture is finished whatever happened: it can be replayed with other settings
        if live.poll() is None:
            try:
                ask(p, "end")
                live.wait(30)
            except (remote.Refused, subprocess.TimeoutExpired):
                live.kill()
    tell(folder, a.truth)
    print("the phone still shows its camera to the Wi-Fi: python android/tools/phone.py down")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (remote.Refused, ValueError) as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
