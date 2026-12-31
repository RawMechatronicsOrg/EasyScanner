"""The feed of a scan, read (docs/LIVE_FEED.md): python read_feed.py [http://127.0.0.1:8770/room]"""
import json
import sys
import time
import urllib.request

import numpy as np

DOT = np.dtype([("p", "<u2", 3), ("n", "u1", 2), ("c", "u1", 3), ("who", "u1")])


class Feed:
    def __init__(self, address="http://127.0.0.1:8770/room"):
        self.address, self.version, self.out, self.pieces = address, 0, None, {}  # number of a piece: its points, m, z up, and their colours

    def ask(self, what):
        with urllib.request.urlopen(self.address + what, timeout=5) as r:
            return r.read()

    def update(self):
        """Takes what is new. -> the state"""
        s = json.loads(self.ask("/state"))
        if s.get("feed", 1) > 1:
            raise RuntimeError("this reader knows version 1 of the feed: see docs/LIVE_FEED.md")
        if s.get("out") == self.out and "version" not in s:  # who builds it does not answer: what we have stays
            return s
        if s.get("out") != self.out or s.get("version", 0) < self.version:  # another room, or this one begun anew
            self.version, self.out, self.pieces = 0, s.get("out"), {}
        while s.get("grid") and self.version < s["version"]:
            g, b = s["grid"], self.ask(f"/cloud?have={self.version}")
            if len(b) < 8 or (version := int(np.frombuffer(b, "<i8", 1)[0])) <= self.version:
                break  # nobody answers just now: the next time
            self.version, i = version, 8
            while i < len(b):
                number, n = np.frombuffer(b, "<i4", 2, i).tolist()
                d, (_, ny, nz) = np.frombuffer(b, DOT, n, i + 8), g["pieces"]
                corner = np.array(g["low"]) + np.array([number // (ny * nz), number // nz % ny, number % nz]) * g["side"] - g["cube"]
                self.pieces[number] = (corner + d["p"] / 65535 * g["span"]) * [1, -1, -1], d["c"]
                i += 8 + 12 * n
        return s


if __name__ == "__main__":
    feed = Feed(*sys.argv[1:2])
    while True:
        try:
            s = feed.update()
        except OSError as e:  # no room yet, or nobody there
            print(e, flush=True)
            time.sleep(1)
            continue
        print(f"{sum(len(p) for p, _ in feed.pieces.values()):,} points in {len(feed.pieces)} pieces, the phone at {s.get('camera')}", flush=True)
        time.sleep(1)
