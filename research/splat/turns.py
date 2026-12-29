"""How the camera turned from frame to frame by the phone's gyroscope. Before a blank wall the pictures hold a camera by
a few points at its edges, and it may be off by ten degrees with nothing in the pictures to tell."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "boardless"))
from geom import log  # noqa: E402
from gyro import Gyro  # noqa: E402
from shared.film import GYRO, sensor  # noqa: E402  (geom puts research/ on the path)

SURE, OF_TURN = 0.05, 0.007      # deg, and of the turn: a gyroscope agrees with a well held camera to 0.07 deg
AHEAD, LONGEST = (1, 8), 4.0      # each frame with these after it, if within so many s


def turns(work, names, R):
    """Pairs of frames and the turn between them: (i, j, R of j from i, how sure in rad), or None without a gyroscope.

    Its axes, delay and bias come from the cameras themselves, most of which are right."""
    if not work.walk.get("capture"):
        return None
    ns, rate = sensor(work.walk["capture"], GYRO)
    taken = {n: t for n, t, *_ in json.loads((work / "picked.json").read_text())} if len(ns) else {}
    if not taken:
        return None
    order = np.array(sorted(range(len(names)), key=lambda i: taken[names[i]]))
    t = np.array([taken[names[i]] for i in order]) - ns[0]
    gyro, t = Gyro(np.c_[(ns - ns[0]) * 1e-9, rate]), t * 1e-9
    rms = gyro.calibrate(t, np.asarray(R)[order])
    if rms is None:
        return None
    pairs = [(a, a + k) for k in AHEAD for a in range(len(t) - k) if t[a + k] - t[a] < LONGEST and gyro.covers(t[a]) and gyro.covers(t[a + k])]
    a, b = np.array(pairs).T
    # its bias again, by the pairs far apart: over a third of a second it drowns in the cameras' own errors
    far = t[b] - t[a] > 1
    for _ in range(4 if far.sum() > 30 else 0):
        gyro = Gyro(gyro.s, gyro.R, gyro.offset, gyro.bias + gyro.R.T @ np.median([log(R[order[j]] @ R[order[i]].T @ gyro.turn(t[i], t[j]).T) / (t[j] - t[i]) for i, j in zip(a[far], b[far])], 0))
    D = np.array([gyro.turn(t[i], t[j]) for i, j in pairs])
    print(f"gyroscope: agrees with the cameras to {rms:.2f} deg, {1000 * gyro.offset:.0f} ms after the frames' times, bias {np.degrees(gyro.bias).round(3)} deg/s")
    return order[a], order[b], D, np.radians(SURE) + OF_TURN * np.array([np.linalg.norm(log(d)) for d in D])


def off(tied, R):
    """Each pair's disagreement with the gyroscope, deg."""
    i, j, D, _ = tied
    return np.degrees([np.linalg.norm(log(R[b] @ R[a].T @ d.T)) for a, b, d in zip(i, j, D)])
