"""When a phone's pictures are on its glass: Android notes of each picture of a window when it was handed over and when it was shown (`dumpsys SurfaceFlinger --latency`). Beside
a run of serve.py on a phone, with the browser's DevTools reached by `adb forward tcp:9333 localabstract:chrome_devtools_remote`:

    python glass.py SERIAL --seconds 12 --out GLASS.json        while it runs
    python glass.py --join RUN.json GLASS.json                  after it

The browser tells its page's clock on the phone's monotonic one, which is the one Android notes in; the page knows its clock on the PC's. It only reads. Asks for websocket-client.
"""

import argparse
import json
import re
import subprocess
import time
import urllib.request

import numpy as np

NEVER = 1 << 62
BEAT = 1000 / 60 + 1  # ms, of a screen that takes 60 pictures a second, and what the clocks waver by


def shell(serial, *words):
    return subprocess.run(["adb", "-s", serial, "shell", *words], capture_output=True, text=True, timeout=20).stdout.replace("\r", "")


def clock(port):
    """s of the phone's monotonic clock at which our page's own clock is 0, and that page's clock as the PC's (told by the page itself)."""
    import websocket

    tab = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list")) if t["type"] == "page" and re.match(r"http://127\.0\.0\.1:\d+/", t.get("url", "")))
    ws = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=10, suppress_origin=True)
    n = 0

    def ask(method, **params):
        nonlocal n
        n += 1
        ws.send(json.dumps({"id": n, "method": method, "params": params}))
        while (j := json.loads(ws.recv())).get("id") != n:
            pass
        return j["result"]

    ask("Performance.enable", timeDomain="timeTicks")
    got = []
    for _ in range(15):  # the page's clock is asked before and after: the nearer, the better
        a = ask("Runtime.evaluate", expression="performance.now()")["result"]["value"]
        m = {x["name"]: x["value"] for x in ask("Performance.getMetrics")["metrics"]}
        b = ask("Runtime.evaluate", expression="performance.now()")["result"]["value"]
        got.append((b - a, m["Timestamp"] * 1e3 - (a + b) / 2, m["NavigationStart"] * 1e3))
    width, about, zero = min(got)  # the page's clock began with its being opened, and the browser tells when; the asking is the check of it
    pc = ask("Runtime.evaluate", expression="clock.off")["result"]["value"]
    ws.close()
    return {"mono_minus_page_ms": zero, "checked_ms": about - zero, "checked_to_ms": width / 2, "pc_minus_page_ms": pc}


def watch(a):
    time.sleep(a.after)
    told = clock(a.port)
    seen = {}
    end = time.time() + a.seconds
    while time.time() < end:
        # a page's own surface comes and goes under other numbers
        for n in dict.fromkeys(x for x in shell(a.serial, "dumpsys", "SurfaceFlinger", "--list").split("\n") if "ChildSurface" in x or "BLAST" in x and "chrome" in x):
            rows = [r.split() for r in shell(a.serial, f"dumpsys SurfaceFlinger --latency '{n}'").split("\n")[1:]]
            seen.setdefault(n, set()).update(r for r in (tuple(int(v) for v in r) for r in rows if len(r) == 3) if 0 < r[1] < NEVER)
        time.sleep(0.7)
    best = {n: len(v) for n, v in seen.items() if v}
    if not best:
        raise SystemExit("Android tells nothing of the browser's window")
    n = max(best, key=best.get)
    json.dump({**told, "window": n, "windows": best, "rows": sorted([v / 1e6 for v in r] for r in seen[n])}, open(a.out, "w"))
    print(n, len(seen[n]), "pictures;", told)


def join(run, glass):
    """How long after the page drew a picture it was on the glass. A browser does not tell Android which picture is which, only when each was shown; but it draws unevenly, and
    what is on the glass keeps its rhythm. A picture waits for the screen's next beat, no longer: so of all lags that one is taken after which, within one beat, most drawings
    have a picture on the glass (`within_a_beat`). Those for which none came within it waited longer, or were never shown."""
    run, g = json.load(open(run)), json.load(open(glass))
    shown = np.unique(np.array(g["rows"])[:, 1]) + g["pc_minus_page_ms"] - g["mono_minus_page_ms"]
    rows = sorted((r for r in run["rows"] if shown[0] + 200 < r["drawn_there"] < shown[-1] - 200), key=lambda r: r["drawn_there"])
    if len(rows) < 50:
        raise SystemExit("too few of the run's pictures are among those Android told of")
    drawn, came = (np.array([r[k] for r in rows]) for k in ("drawn_there", "came"))
    lags = np.arange(0, 120, 0.5)
    fits = np.array([np.mean(shown[np.searchsorted(shown, drawn + x)] - drawn - x <= BEAT) for x in lags])
    lag = float(np.median(lags[fits > fits.max() - 0.005]))
    at = shown[np.searchsorted(shown, drawn + lag)]
    f = lambda v: [round(float(x), 1) for x in np.percentile(v, [50, 95, 99])]  # noqa: E731
    out = {"pictures": len(rows), "from_drawn_to_glass_ms": f(at - drawn), "from_coming_in_to_glass_ms": f(at - came), "within_a_beat": round(float(fits.max()), 2), "at_other_lags": round(float(np.median(fits)), 2),
           "clock_checked_ms": [round(g["checked_ms"], 1), round(g["checked_to_ms"], 1)]}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("serial", nargs="?")
    p.add_argument("--join", nargs=2)
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--after", type=float, default=0, help="s to wait before")
    p.add_argument("--port", type=int, default=9333)
    p.add_argument("--out", default="glass.json")
    a = p.parse_args()
    join(*a.join) if a.join else watch(a)
