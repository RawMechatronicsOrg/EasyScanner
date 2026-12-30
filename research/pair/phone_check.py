"""Whether a phone will do as the second one, and how fast the pair can film (docs/TWO_PHONES.md, "The second phone").

  python phone_check.py http://PHONE:8080 [--readouts 29.65 20]

The app runs on the phone in hosted mode (docs/HOSTED.md). A line for each thing it has to have; exit code 1 when one is missing.
`--readouts`: ms, phone a's and this one's, measured (strobe/README.md, "The camera's readout"): what a phone says of its own
shutter may be wrong by half. Without them the frame rates are given for several.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "strobe"))
import two  # noqa: E402

A23 = 29.65  # ms
MS = 1_000_000


def ask(url, path):
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=5) as r:
        return json.load(r)


def check(status, can):
    """[(it is there: True, False, or None: worth a look, what to say)]"""
    if status.get("app") != "easyscanner" or status.get("protocol_version") != 1:
        return [(False, "This is not EasyScanner in hosted mode, or a version of it that these tools do not know.")]
    d, stream, out = status.get("device") or {}, can.get("stream"), []
    number = d.get("phone_number")
    old = d.get("sdk_int", 29) < 29
    out.append((not old, f"{d.get('manufacturer') or 'A phone'} {d.get('model') or 'of an unknown model'}{f', number {number}' if number else ''}, {'an Android older than 10: the app needs 10' if old else 'Android 10 or newer'}; the app {status.get('app_version')}."))
    if status.get("state") == "error":
        out.append((False, f"Its camera does not work now: {status.get('last_error')}."))
    if can.get("manual_sensor"):
        out.append((True, "Manual exposure: yes, the exposure can be as long as the frame and stay so."))
    else:
        out.append((False, "Manual exposure: no. It cannot hold its shutter open for the flash, so it will not do."))
    longest = (can.get("exposure_range_ns") or [None, None])[1]
    if longest is not None and longest < 66 * MS:
        out.append((False, f"The longest exposure is {longest / MS:.0f} ms, and at 15 frames a second 66 are needed."))
    if stream:
        kinds = (stream.get("imu") or {}).get("kinds") or []
        for kind, name in ((1, "gyroscope"), (2, "accelerometer")):
            there = kind in kinds
            out.append((there, f"{name.capitalize()}: {'yes' if there else 'no. Without it the way between two pictures is not known, so it will not do'}."))
        out.append((True, "The stream: yes, its encoder takes the picture."))
        if not stream.get("clock"):
            out.append((None, "The stream's clock: the app is an old one that cannot be asked the time by the strobe board. Install the new one."))
    else:
        out.append((False, f"The stream: no. {can.get('stream_refusal') or 'It does not say why'}."))
        out.append((None, "Gyroscope and accelerometer: it says so only where it can stream."))
    # an app says it in the answer to /stream/open and in what it films, nowhere before
    out.append((None, "Optical stabilisation: it tells that only once it streams. Film a second with it and look at \"ois\" under \"camera\" in the capture's capture.json: true means that it cannot be switched off. "
                      "Then it will not do: the lens floats as the phone tilts, and 0.05 deg are 1.2 mm of depth."))
    if can.get("lens") not in (None, "main"):
        out.append((None, f"It uses its {can['lens'].replace('_', ' ')} lens: choose the main one in the app."))
    if d.get("thermal") in ("severe", "critical", "emergency", "shutdown"):
        out.append((None, f"It is hot ({d['thermal']}): it may slow down."))
    return out


def rates(readouts=None):
    """What the pair can film at, a line for each case."""
    def line(a, b):
        led, laser = two.fastest(a, b, two.LED), two.fastest(a, b, two.LASER)
        if laser is None:
            return f"Readouts of {a:g} and {b:g} ms: no frame rate lets one flash reach every row of both."
        now = two.share(30, a, b, two.LASER)[0]
        chance = "always" if now == 1 else "never" if now == 0 else f"at {100 * now:.0f} of 100 starts"
        return f"Readouts of {a:g} and {b:g} ms: {laser} frames a second, whatever the two shutters' phases are ({led} without the laser). At 30 one flash would reach both {chance}."
    return [line(*readouts)] if readouts else [line(A23, b) for b in (A23, 20, 15, 10)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url", metavar="http://PHONE:8080")
    p.add_argument("--readouts", type=float, nargs=2, metavar="MS")
    a = p.parse_args()
    try:
        got = check(ask(a.url, "/status"), ask(a.url, "/capabilities"))
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise SystemExit(f"{a.url} does not answer as EasyScanner does ({e}). Open the app on the phone, turn on hosted mode, and look that both are on one Wi-Fi.") from None
    for ok, said in got:
        print({True: "ok   ", False: "NO   ", None: "look "}[ok] + said)
    bad = any(ok is False for ok, _ in got)
    print("It will not do as the second phone." if bad else "It will do as the second phone. How fast the pair films depends on the two readouts:")
    if not bad:
        for said in rates(a.readouts):
            print("     " + said)
        if not a.readouts:
            print("     Its own readout has to be measured: strobe/README.md, \"The camera's readout\".")
    raise SystemExit(bad)


if __name__ == "__main__":
    main()
