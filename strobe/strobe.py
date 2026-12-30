"""Drives the strobe board from a PC (README.md, "HTTP").

    python strobe.py 192.168.0.50 status
    python strobe.py 192.168.0.50 clock
    python strobe.py 192.168.0.50 run --a 500 --d 500,0,2 --seconds 10
    python strobe.py 192.168.0.50 run --d steady --seconds 60
    python strobe.py 192.168.0.50 run --a 300 --d 2500 --keep 500 --period-ns 66666667 --seconds 10
    python strobe.py 192.168.0.50 run --a "300|1200" --seconds 10
    python strobe.py 192.168.0.50 stop

`run` flashes on the board's own clock, not in step with a camera: for trying
the circuit. An output is WIDTH[,DELAY[,EVERY[,PHASE]]] in us and frames; up to
eight widths with | between them (in quotes, or the shell takes it for its own)
are taken in turn, 0 for a frame without a flash.
"""
import argparse
import json
import math
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

FRAME_NS = 33321484  # the A23's


def ask(board, method, path, **query):
    url = f"http://{board}{path}" + ("?" + urllib.parse.urlencode(query, safe=",|") if query else "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=3) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {path}: {json.load(e).get('error', e)}")


def clock(board, n=50):
    """The board's clock less this PC's (us) by the quickest of n exchanges, and that one's round trip."""
    best = None
    for _ in range(n):
        t1 = time.perf_counter_ns() / 1e3
        c = ask(board, "GET", "/clock")
        t4 = time.perf_counter_ns() / 1e3
        trip = (t4 - t1) - (c["t3_us"] - c["t2_us"])
        if best is None or trip < best[1]:
            best = ((c["t2_us"] - t1 + c["t3_us"] - t4) / 2, trip)
        time.sleep(0.02)
    return best


def run(board, outputs, period_ns, seconds):
    """Keeps a train going: the board goes dark by itself two seconds after it last heard from here."""
    owner = random.randrange(1, 2**32)
    s = ask(board, "POST", "/strobe", owner=owner, period_ns=period_ns, **outputs)
    first, end = s, time.monotonic() + seconds
    # the board wants a recent frame 0: moved on by as many frames as every output's rate and cycle divide
    rounds_of = [(o.split("|"), o.split(",")) for o in map(str, outputs.values())]
    round_ns = period_ns * math.lcm(1, *(len(widths) * (int(parts[2]) if len(parts) > 2 else 1) for widths, parts in rounds_of))
    try:
        while time.monotonic() < end:
            time.sleep(min(0.7, max(0.0, end - time.monotonic())))
            rounds = (s["now_us"] - first["t0_us"]) * 1000 // round_ns
            t0 = first["t0_us"] + rounds * round_ns // 1000
            s = ask(board, "POST", "/strobe", owner=owner, period_ns=period_ns, t0_us=t0, **outputs)
            if s["boot"] != first["boot"]:
                sys.exit("the board restarted: does the supply hold up under the flashes?")
    finally:
        s = ask(board, "POST", "/stop")
    for k, o in s["outputs"].items():
        n = o["pulses"] - first["outputs"][k]["pulses"]
        if n > 0:
            print(f"{k}: {n} pulses")
    print(f"the latest edge since the board started: {s['late_max_us']} us")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("board", help="its address, as it prints it on the serial console")
    sub = p.add_subparsers(dest="do", required=True)
    for name in ("status", "clock", "stop"):
        sub.add_parser(name)
    r = sub.add_parser("run")
    for k in "abcd":
        r.add_argument(f"--{k}", help="the laser" if k == "d" else f"LED {k.upper()}")
    r.add_argument("--keep", type=int, help="so long, us, the laser's signal is on once more halfway between two of its pulses: short enough to give no light, it keeps the laser's driver awake")
    r.add_argument("--seconds", type=float, default=5)
    r.add_argument("--period-ns", type=int, default=FRAME_NS)
    a = p.parse_args()
    if a.do == "status":
        print(json.dumps(ask(a.board, "GET", "/strobe"), indent=1))
    elif a.do == "clock":
        offset, trip = clock(a.board)
        print(f"board less PC: {offset:.0f} us, good to {trip / 2:.0f} us (round trip {trip:.0f} us)")
    elif a.do == "stop":
        ask(a.board, "POST", "/stop")
    else:
        outputs = {k: getattr(a, k) for k in "abcd" if getattr(a, k)}
        if not outputs:
            p.error("run: which output? --a, --b, --c or --d")
        print("The LEDs flicker. That can trigger a seizure in people with photosensitive epilepsy: nobody who may have it may be in the room.")
        run(a.board, outputs | ({"keep": a.keep} if a.keep else {}), a.period_ns, a.seconds)


if __name__ == "__main__":
    main()
