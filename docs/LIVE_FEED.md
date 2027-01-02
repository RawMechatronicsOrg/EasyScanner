# The feed of a scan

While a room is walked through, the Scan Tool tells of it: the cloud as it grows, where the phone is, how the building goes. The guide's page reads this, and
so does the window ([viewer/](../viewer/README.md)). Any other program of this PC may read it too, at the same time, and costs the scan next to nothing. This
page is what it can build on. `feed` in the state is the version of it, now **1**.

Everything is asked by HTTP `GET` at `127.0.0.1`. Nobody else is answered: the port is not open to the network, and a request whose `Host` is not
`127.0.0.1:PORT` or `localhost:PORT` gets a `403`, so that a page of the web cannot read it through a browser.

## Addresses

| Address | Who answers | From when till when |
|---|---|---|
| `http://127.0.0.1:8770/room/…` | the guide (`research/lines/strobed.py`, `scantool/scantool.py`) | while its scan tool is picked, once a room was begun or opened from its list; before that, and while it is at a scan on the table, `404`. After the walk it gives the finished room from its folder. **This is the one to use** |
| `http://127.0.0.1:8772/…` | the builder (`scantool/build.py`) | while a room is built, and no longer; the only one where it was started by hand |

Behind both stand the same three:

| Ask | Answer |
|---|---|
| `/state` | JSON, [below](#the-state). From the guide `{"out": …}` alone while the builder does not answer: it is waking, or was busy for a moment, or has ended |
| `/cloud?have=N` | [what is new](#the-cloud) since version `N`; 0: all. From the guide a `200` with an empty body where the builder does not answer: ask again later |
| `/now?after=N` | JSON, [the newest frame](#the-newest-frame), if it is later than number `N`; else nothing, a `200` with an empty body |

Ask the state two or three times a second, `/cloud` when the state's `version` is higher than what you have, `/now` up to thirty times a second. Keep one
connection open for each. An answer takes 2 to 5 ms. When nobody answers, or the connection breaks off, keep what you have and ask again.

**Frame and units.** Metres. The world is that of the board: x and y in the board's plane, **z up**, zero at its corner. Where the board hangs on a wall (`hangs`) zero is
its corner still, z is up all the same, x goes along the wall and y from it into the room. With no board zero is where the camera
was at first and x where it looked. This holds for all places in `/state` and `/now` and for `room.ply`. Only the grid of the cloud is the other way round,
with **z down**; the third column of the table there says how to turn it. Angles do not occur; directions are unit vectors.

## The state

These are kept from version to version; all may be missing or `null` where they are not known, and then nothing is to be assumed. There are more fields: what is not in this
table may change at any time.

| Field | |
|---|---|
| `feed` | The version of this page. Higher than you know: say so and stop. Missing: a builder from before it (no `/now`, `lens`, `card`, `drawn_ms`, `seldom`) |
| `out` | The folder the room will be in: its name. **When it changes, forget all you have**, it is another room |
| `version` | Of the cloud. When it is lower than yours the same room was begun anew: forget all. **When it is missing**, and `out` is the room you have, nobody answers for the builder just now: keep all and ask again |
| `grid` | Where the pieces of the cloud lie: `low` [x, y, z], `pieces` [nx, ny, nz], `side`, `cube`, `span`, all m; `step`, how far apart the points are, m |
| `points` | How many there are |
| `camera`, `ahead`, `path` | The place of the phone in the newest frame that has a pose, where it looks, and the way it went, at most some 400 places. The way is mended while it is walked: take all of it anew each time |
| `t`, `since` | Seconds of the film, now and when the first pose came. `t - since` is how long the walk goes |
| `walked_m` | Metres walked, a hand's tremble left out |
| `hangs` | True where the board hangs on a wall. It is known with the first pose; until then `grid` is that of a board that lies, and nothing is in it |
| `from_board` | With `hangs`: three rows of three, what turns a place in the board's frame, z into the board, to the room's with z down |
| `frames`, `used`, `poor` | Frames that came; pictures in the room; pictures left out, for the laser told too little of them |
| `behind_ms` | From a frame's coming to its being in the room, the median of the last sixty |
| `drawn_ms` | How long ago the newest picture came that is in the points of `/cloud`. During the walk only |
| `seldom` | The numbers of the pieces of the cloud whose surface was seen little, less than by six pictures from a metre away: they are worth another visit. On two walks a third to nine tenths of the laser's points in such pieces lay over 30 mm from the surface, elsewhere less than a tenth. Not with `--steady` |
| `workers` | The cards that work out the depth: `name`, `card`, `state` (`starting`, `ready`, `no room on the card`, `gone`, `ended`), `pictures`, `a_second`, `ms` |
| `card` | The memory of the card that has the room, MB (a million bytes): `name`, `mb`, all of it; `own_mb`, what the builder uses; `free_mb`, what it could still take; `null` where it does not tell |
| `lens` | Of the phone's camera, px: `width`, `height`, `fx`, `fy`, `cx`, `cy`, and `dist`, OpenCV's five |
| `no_board`, `apart`, `stretches` | On a walk without a board: whether what is walked just now does not yet lie anywhere in the room; how many stretches are `joined`, and `apart` |
| `finishing` | 0 to 1, after the walk: the room is put together once more. Many pieces change then |
| `over` | The walk is over |
| `size_mm`, `judged` | There when the room is finished, and not before: nothing changes any more |
| `broken` | What broke the building off, if something did. What came till then is kept. With `out` alone beside it: the builder has ended without a finished room |

## The cloud

Little-endian, no padding:

```
i64            the version you have when you have taken this
then until the end, for each piece that has changed:
i32 number, i32 n
n times 12 bytes:   u16 x 3   place in the piece, 0 to 65535 over `span`
                    u8 x 2    where the surface looks, a direction folded onto an octahedron
                    u8 x 3    red, green, blue, sRGB
                    u8        which of `workers` last saw it; 255: nobody knows
```

A piece comes with all of its points, and **takes the place of the one with the same number** that you have. `n` = 0 empties it. An answer is at most some 6 MB:
while the version you got is lower than the state's, ask again. A usual room has 1 to 3 million points in some thousand pieces.

Piece `number` lies at `(number // (ny * nz), number // nz % ny, number % nz)`, its corner at `low + that * side - cube`. A point is at

| | |
|---|---|
| in the grid, z down | `p = corner + place / 65535 * span` |
| in the room, z up | `(p.x, -p.y, -p.z)` |

The direction: `x, y = byte / 127.5 - 1`, `z = 1 - |x| - |y|`; where `z < 0`: `x, y = (1 - |y|) * sign(x), (1 - |x|) * sign(y)`; then to length 1, and turned as the
places are. It points to the side the surface was seen from.

`room.bin` in the folder of a finished room is the same as `/cloud?have=-1`, and `room.json` the same as `/state`.

## The newest frame

| Field | |
|---|---|
| `n`, `t` | Its number, counted from the walk's beginning, and its second of the film |
| `age_ms` | How long ago it came to the builder |
| `sure` | Whether the tracker knows where it was taken from. If not, nothing of what follows is there: the walk is lost, or has not begun |
| `pose` | Three rows of four: the camera's x axis (right in the picture as it is filmed), y (down) and z (ahead) as columns, then its place, m. A point of the camera's frame is `pose @ [x, y, z, 1]` in the room. The picture is as the sensor has it: it lies on its side when the phone stands |
| `unsure_mm` | How far off that may be, by the tracker's own word, 1 sigma; `null` where it does not say |
| `line` | What the laser's line lies on, m, at most some 240 places from one end of the line to the other. Where the line jumps from one thing to the next so do they |
| `apart` | On a walk without a board: this stretch does not yet lie anywhere in the room, and the pose is a guess |

The pose is already mended as the room is. That of the host's `/frame` ([REMOTE.md](REMOTE.md#what-it-sees---view)) is the tracker's own, some centimetres off it
after a minute, and where the board hangs (`hangs`) in another frame, the board's; `from_board` of the state turns that into the room's, z down. That is also where the
picture is to be had.

## In Python

[`viewer/read_feed.py`](../viewer/read_feed.py), tested against a tape of the feed:

```python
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
```

## A layer of your own

A program that knows something of the room can have it drawn in [the window](../viewer/README.md), over the cloud: lines and words. It answers a `GET` at an address of its own on `127.0.0.1`, or writes a file, with

```json
{"lines": [{"colour": "#4c9be8", "closed": true, "points": [[0.0, 0.0, 0.0], [0.36, 0.0, 0.0], [0.36, -0.45, 0.0]]}],
 "words": [{"colour": "#4c9be8", "at": [0.18, -0.2, 0.05], "text": "the board"}]}
```

metres, z up, as `/state` has them; and the window is started with `--layer http://127.0.0.1:9000/layer` or `--layer FILE.json`, as often as there are such. It asks twice a second or so and draws
what came last, all of it anew each time; while nobody answers there is nothing. Up to 20,000 places of lines and 64 words of 60 letters are shown.

## Without a scan

[`viewer/tape.py`](../viewer/tape.py) writes the feed of a scan down and plays it again, and makes a tape of a room that never was:

```
python viewer/tape.py make D:/tapes/made.tape
python viewer/tape.py play D:/tapes/made.tape            # http://127.0.0.1:8872/room
python viewer/tape.py record D:/tapes/walk.tape          # beside a scan that goes on
```

It answers as the guide does, `/frame` of the host on another port. A tape of a real walk is a film of somebody's home.

## What changes

- **1** (2026-12-31): the first. `/state` and `/cloud` are as they had been since the Scan Tool began; new are `/now`, and in the state `feed`, `lens`, `card`, `drawn_ms` and `seldom`.

New fields may come at any time without a new number: leave alone what you do not know. The number goes up when something in here goes away or means something else, or
when the bytes of the cloud change. A program should say so and stop where it finds a `feed` that is higher than it knows.
