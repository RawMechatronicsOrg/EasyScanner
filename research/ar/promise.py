"""An H.264 stream's promise that no picture comes out of turn (`max_num_reorder_frames` 0 in its SPS). The card's encoder does not write it; a decoder that
misses it holds pictures back until its store is full, six of them at 960x720 in Chrome: 200 ms for nothing."""


class Bits:
    def __init__(self, data=b""):
        self.b = "".join(f"{x:08b}" for x in data)
        self.i = 0

    def u(self, n):
        self.i += n
        if self.i > len(self.b):
            raise ValueError("the SPS ends too soon")
        return int(self.b[self.i - n:self.i], 2) if n else 0

    def ue(self):
        n = 0
        while not self.u(1):
            n += 1
        return (1 << n) - 1 + self.u(n)


def ue(v):
    b = f"{v + 1:b}"
    return "0" * (len(b) - 1) + b


def _hrd(r):
    n = r.ue() + 1
    r.u(8)
    for _ in range(n):
        r.ue(), r.ue(), r.u(1)
    r.u(20)


def _vui(r):
    """Reads to just before the VUI's bitstream_restriction_flag."""
    if r.u(1) and r.u(8) == 255:  # aspect ratio
        r.u(32)
    if r.u(1):  # overscan
        r.u(1)
    if r.u(1):  # how the colours are meant
        r.u(4)
        if r.u(1):
            r.u(24)
    if r.u(1):  # where the colour samples lie
        r.ue(), r.ue()
    if r.u(1):  # timing
        r.u(65)
    nal = r.u(1)
    if nal:
        _hrd(r)
    vcl = r.u(1)
    if vcl:
        _hrd(r)
    if nal or vcl:
        r.u(1)
    r.u(1)  # pic_struct_present_flag


def _to_vui(sps):
    """An SPS (its NAL unit, no start code) read to where it says whether a VUI follows: the reader, and how many pictures it lets a decoder refer to."""
    raw, zeros = bytearray(), 0
    for x in sps[1:]:  # without the bytes put in so that no start code shows
        if zeros >= 2 and x == 3:
            zeros = 0
            continue
        raw.append(x)
        zeros = zeros + 1 if x == 0 else 0
    r = Bits(raw)
    profile = r.u(8)
    r.u(16), r.ue()
    if profile in (100, 110, 122, 244, 44, 83, 86, 118, 128):
        if r.ue() == 3:
            r.u(1)
        r.ue(), r.ue(), r.u(1)
        if r.u(1):
            raise ValueError("an SPS with scaling lists")
    r.ue()
    kind = r.ue()
    if kind == 0:
        r.ue()
    elif kind == 1:
        r.u(1), r.ue(), r.ue()
        for _ in range(r.ue()):
            r.ue()
    held = r.ue()
    r.u(1), r.ue(), r.ue()
    if not r.u(1):
        r.u(1)
    r.u(1)
    if r.u(1):
        for _ in range(4):
            r.ue()
    return r, held


def promised(sps):
    """The SPS with the promise in it."""
    r, held = _to_vui(sps)
    there = r.i
    if r.u(1):
        _vui(r)
        out = r.b[:r.i]
    else:
        out = r.b[:there] + "1" + "0" * 8  # a VUI that says nothing else
    # motion over the picture's edge; bytes a picture, bits a block, how far a movement goes: no limit worth telling; then the promise
    out += "1" + "1" + ue(0) + ue(0) + ue(16) + ue(16) + ue(0) + ue(max(held, 1)) + "1"
    out += "0" * (-len(out) % 8)
    raw, safe, zeros = int(out, 2).to_bytes(len(out) // 8, "big"), bytearray(sps[:1]), 0
    for x in raw:
        if zeros >= 2 and x <= 3:
            safe.append(3)
            zeros = 0
        safe.append(x)
        zeros = zeros + 1 if x == 0 else 0
    return bytes(safe)


def reorder(sps):
    """How many pictures may come out of turn by an SPS, or None where it does not say."""
    r, _ = _to_vui(sps)
    if not r.u(1):
        return None
    _vui(r)
    if not r.u(1):
        return None
    r.u(1), r.ue(), r.ue(), r.ue(), r.ue()
    return r.ue()


def units(b):
    """The NAL units of an access unit, without their start codes."""
    at = []
    i = b.find(b"\0\0\1")
    while i >= 0:
        at.append(i)
        i = b.find(b"\0\0\1", i + 3)
    ends = [*at[1:], len(b)]
    return [b[a + 3:e].rstrip(b"\0") if e != len(b) else b[a + 3:e] for a, e in zip(at, ends)]


def with_promise(b):
    """An access unit as the encoder gave it; its SPS, where it has one, with the promise."""
    if b.find(b"\0\0\1") < 0:
        return b
    return b"".join(b"\0\0\0\1" + (promised(u) if u[0] & 31 == 7 else u) for u in units(b))
