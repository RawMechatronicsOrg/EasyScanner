"""Whether a phone will do as the second one, and how fast the pair can film (docs/TWO_PHONES.md, "The second phone").

  python phone_check.py http://PHONE:8080 [--readouts 29.65 20] [--exposure]

The app runs on the phone in hosted mode (docs/HOSTED.md). A line for each thing it has to have; exit code 1 when one is missing.
`--readouts`: ms, phone a's and this one's, measured (strobe/README.md, "The camera's readout"): what a phone says of its own
shutter may be wrong by half. Without them the frame rates are given for several.
`--exposure`: sets other exposures and another ISO and looks at the pictures, whether the camera does what it says. The phone lies still and sees
something lit that stays as it is; the camera is unlocked afterwards. It needs OpenCV.
"""

import argparse
import json
import statistics
import sys
import time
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


def post(url, path, body=None):
    r = urllib.request.Request(url.rstrip("/") + path, json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=20) as a:
        return json.load(a)


def pictures(url, seconds):
    """The preview's JPEGs of so many seconds: it is a stream that never ends (docs/HOSTED.md, "Preview")."""
    with urllib.request.urlopen(url.rstrip("/") + "/preview", timeout=5) as r:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            line = r.readline()
            if not line:
                return
            if line.lower().startswith(b"content-length:"):
                n = int(line.split(b":")[1])
                while r.readline().strip():
                    pass
                yield r.read(n)


def brightness(url, seconds=1.6):
    """(the preview's mean, 0 to 1 and in proportion to the light as far as a picture's usual curve goes, how much of it is burnt out);
    the middle ones of those that come."""
    import cv2
    import numpy as np
    got = [cv2.imdecode(np.frombuffer(b, np.uint8), 0) for b in pictures(url, seconds)]
    got = [x for x in got if x is not None]
    if len(got) < 4:
        raise OSError("no preview comes")
    got = got[len(got) // 2:]  # the first ones were exposed before
    return statistics.median(float(x.mean()) / 255 for x in got) ** 2.2, statistics.median(float((x >= 250).mean()) for x in got)


def obeys(whole, half, quarter, iso, burnt=0.0):
    """(True, False, or None: it cannot be told, what to say) of the brightness at an exposure, half and a quarter of it, and a quarter of its ISO."""
    if whole < 0.003:
        return None, "Exposure in the pictures: too dark to tell. Let it look at something lit."
    if burnt > 0.1:
        return None, "Exposure in the pictures: too much of the picture is burnt out to tell. Let it look at something without a lamp or a window in it."
    a, b, c = half / whole, quarter / whole, iso / whole
    said = f"half the exposure is {a:.2f} times as bright, a quarter {b:.2f}, a quarter of the ISO {c:.2f}"
    # the curve is only roughly known: what counts is that each step takes light away, and about as much as it should
    if 0.3 < a < 0.75 and 0.1 < b < 0.5 and b < 0.8 * a and 0.1 < c < 0.5:
        return True, f"Exposure in the pictures: it does what it says, {said}."
    return False, f"Exposure in the pictures: it does not do what it says, {said}."


def exposure(url):
    try:
        p = post(url, "/lock")["profile"]
        if p.get("exposure_mode") == "auto_locked":
            return None, f"Exposure in the pictures: it takes none by hand and holds what it metered, {p['exposure_ns'] / MS:.1f} ms at ISO {p['iso']}."
        iso = max(p["iso"], 4 * (ask(url, "/capabilities").get("iso_range") or [1])[0])
        e = p["exposure_ns"] * p["iso"] // iso
        light = []
        for ns, i in ((e, iso), (e // 2, iso), (e // 4, iso), (e, iso // 4)):
            post(url, "/profile", {"exposure_ns": ns, "iso": i})
            light.append(brightness(url))
        return obeys(*(x for x, _ in light), burnt=light[0][1])
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read()).get("error")
        except (ValueError, AttributeError):
            why = None
        return False, f"Exposure in the pictures: it is refused: {why or e}."
    except (OSError, ValueError) as e:
        return None, f"Exposure in the pictures: not seen, the phone broke off ({e})."
    finally:
        for _ in range(4):  # what broke off may still keep the camera busy
            try:
                post(url, "/unlock")
                break
            except OSError:
                time.sleep(2)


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
    elif can.get("exposure_by_hand"):
        out.append((True, "Manual exposure: yes. The phone does not promise it, but the app has tried it and seen it in the pictures."))
    elif can.get("exposure_by_trial"):
        out.append((None, "Manual exposure: " + ("not known yet: lock the camera once in the light (--exposure does)." if can.get("exposure_by_hand") is None else
                                                 "no, it only holds what it has metered. Lock it in the dark, so that its shutter stays open for the flash, and look at the exposure it then tells.")))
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
    p.add_argument("--exposure", action="store_true")
    a = p.parse_args()
    try:
        ask(a.url, "/status")
        seen = [exposure(a.url)] if a.exposure else []  # first: what the lock found out is told with the rest
        got = check(ask(a.url, "/status"), ask(a.url, "/capabilities")) + seen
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
