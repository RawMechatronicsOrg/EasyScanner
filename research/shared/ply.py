"""A cloud's file: the engine's own layout written, and any plain .ply read."""

from pathlib import Path

import numpy as np

KINDS = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "ushort": "<u2"}


def read(path):
    """The points' places (n, 3), float32."""
    with open(path, "rb") as f:
        n, props, text = 0, [], False
        while (raw := f.readline()).split() != [b"end_header"]:
            if not raw:
                raise ValueError(f"{path}: no .ply, or cut short in its header")
            line = raw.decode("ascii", "replace").split()
            if line[:2] == ["element", "vertex"]:
                n = int(line[2])
            elif line and line[0] == "property":
                props.append(line)
            elif line and line[0] == "format":
                text = line[1] == "ascii"
        if text:
            return np.loadtxt(f, max_rows=n, usecols=(0, 1, 2), dtype=np.float32).reshape(-1, 3)
        a = np.fromfile(f, np.dtype([(p[2], KINDS[p[1]]) for p in props]), n)
    return np.c_[a["x"], a["y"], a["z"]].astype(np.float32)


def write(path, P, colour=190):
    """Places and colours (n, 3), or one grey, so that what reads the engine's clouds reads these."""
    r = np.empty(len(P), [("p", "<f4", 3), ("c", "u1", 3)])
    r["p"], r["c"] = P, colour
    Path(path).write_bytes((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n" + "".join(f"property float {a}\n" for a in "xyz")
                            + "".join(f"property uchar {a}\n" for a in ("red", "green", "blue")) + "end_header\n").encode() + r.tobytes())
