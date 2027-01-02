"""What goes between the farm and a worker over a pipe: a header in JSON and bytes after it, each with its length before it. And a point of the room as it goes to who draws it."""

import json
import struct

import numpy as np

KIND = np.dtype([("p", "<u2", 3), ("n", "u1", 2), ("c", "u1", 3), ("who", "u1")])  # 12 bytes, docs/LIVE_FEED.md


def send(pipe, head, body=b""):
    h = json.dumps(head).encode()
    pipe.write(struct.pack("<II", len(h), len(body)) + h)
    pipe.write(body)
    pipe.flush()


def _all(pipe, n):
    b = bytearray()
    while len(b) < n:
        part = pipe.read(n - len(b))
        if not part:
            return None
        b += part
    return bytes(b)


def receive(pipe):
    """(header, bytes), or None where the other end is gone."""
    n = _all(pipe, 8)
    if n is None:
        return None
    a, b = struct.unpack("<II", n)
    h, body = _all(pipe, a), _all(pipe, b)
    return None if h is None or body is None else (json.loads(h), body)
