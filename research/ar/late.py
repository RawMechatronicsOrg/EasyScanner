"""How far a layer drawn for one moment is off at a later one, and what moving it by the gyroscope gains. From a recorded walk: its poses, its gyroscope and how far the room is.

    gpy late.py CAPTURE --way WAY.npz --mended MENDED.npz --room FOLDER [--every 15]

For a frame and one `late` ms after it, points of the room that the later one sees are put where each way would have them on the screen, and
where the later one's own pose has them. px of the film, 1440 wide.
- left: the layer stays where it was drawn.
- turned: moved by the gyroscope's turn between the two moments, as one can move a finished picture: how far things are does not matter to it.
- guessed: turned, and each point moved on by the way the camera went before, at the speed of the last 100 ms: asks for the layer's depth.
"""

import argparse
import json

import numpy as np
import torch
from draw import Cloud
from walked import Lens, Walked, room

LATE = (33, 67, 100, 133, 167, 200, 233, 267, 300, 333)  # ms: whole frames of the film


def flat(Y, lens):
    """Points before the camera (n, 3) as px of the film; NaN behind it or where the lens has no picture."""
    z = np.where(Y[:, 2] > 0.05, Y[:, 2], np.nan)
    x, y = Y[:, 0] / z, Y[:, 1] / z
    r = x * x + y * y
    k1, k2, p1, p2, k3 = lens.dist
    g = np.where(r < lens.most**2, 1 + r * (k1 + r * (k2 + r * k3)), np.nan)
    return np.c_[x * g + 2 * p1 * x * y + p2 * (r + 2 * x * x), y * g + p1 * (r + 2 * y * y) + 2 * p2 * x * y] * lens.f + lens.c


def centre(P):
    return -P[:3, :3].T @ P[:3, 3]


def spread(x):
    x = np.concatenate(x) if isinstance(x, list) else x
    x = x[np.isfinite(x)]
    return [round(float(v), 2) for v in np.percentile(x, [50, 90, 95, 99])] if len(x) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--way", required=True)
    p.add_argument("--mended", required=True)
    p.add_argument("--room", required=True)
    p.add_argument("--every", type=int, default=15)
    p.add_argument("--live", action="store_true", help="by the live poses, which are less even, in place of the mended ones")
    p.add_argument("--out")
    a = p.parse_args()
    w = Walked(a.capture, a.way, a.mended)
    g = w.gyro()
    cloud, small = Cloud(*room(a.room)), Lens(w.told["lens"], 0.25)
    t = np.array([w.moment(i) for i in range(len(w.ts))])
    known = w.known & np.r_[False, np.diff(t) < 0.05]
    P = w.live if a.live else w.mended
    # how fast the hand turns and goes, from the gyroscope and from the mended way over 100 ms
    turn = np.array([np.degrees(np.linalg.norm(r)) if (r := g.rate(x)) is not None else np.nan for x in t[::3]])
    ok = known[3:] & known[:-3]
    c = np.array([centre(q) for q in P])
    go = np.where(ok, np.linalg.norm(c[3:] - c[:-3], axis=1) / (t[3:] - t[:-3]), np.nan)
    out = {"gyro_fit_deg": round(g.rms_deg, 3), "gyro_offset_ms": round(g.offset * 1e3, 2), "turning_deg_s": spread(turn), "going_m_s": spread(go), "late": {}}
    rng = np.random.default_rng(0)
    err, fast = {(k, m): [] for k in LATE for m in ("left", "turned", "guessed")}, {k: [] for k in LATE}
    angle, step = {k: [] for k in LATE}, {k: [] for k in LATE}
    for i in range(5, len(t), a.every):
        for late in LATE:
            j = int(np.argmin(abs(t - t[i] - late / 1e3)))
            if not (known[i - 3:i + 1].all() and known[i:j + 1].all() and abs(t[j] - t[i] - late / 1e3) < 0.004 and t[i] - t[i - 3] < 0.11):
                continue
            who, _ = cloud.draw(P[j], small)
            k = who[who >= 0]
            if len(k) < 1000:
                continue
            X = cloud.X[k[torch.from_numpy(rng.integers(0, len(k), 400)).to(k.device)]].cpu().numpy().astype(float)
            now = X @ P[j][:3, :3].T + P[j][:3, 3]
            was = X @ P[i][:3, :3].T + P[i][:3, 3]
            R = g.turn(t[i], t[j])
            v = (centre(P[i]) - centre(P[i - 3])) / (t[i] - t[i - 3])
            went = P[i][:3, :3] @ v * (t[j] - t[i])
            truth = flat(now, w.lens)
            for m, Y in (("left", was), ("turned", was @ R.T), ("guessed", (was - went) @ R.T)):
                err[late, m].append(np.linalg.norm(flat(Y, w.lens) - truth, axis=1))
            angle[late].append(np.degrees(np.arccos(np.clip((np.trace(P[j][:3, :3] @ P[i][:3, :3].T) - 1) / 2, -1, 1))))
            step[late].append(1000 * np.linalg.norm(centre(P[j]) - centre(P[i])))
            fast[late].append(angle[late][-1] / late * 1e3)
    for late in LATE:
        q = np.array(fast[late])
        brisk = np.nonzero(q > np.percentile(q, 75))[0]  # the quarter of the walk in which the phone turns most
        out["late"][late] = {"pairs": len(q), "turned_deg": spread(np.array(angle[late])), "went_mm": spread(np.array(step[late])),
                             **{m: spread(err[late, m]) for m in ("left", "turned", "guessed")},
                             "brisk": {m: spread([err[late, m][k] for k in brisk]) for m in ("left", "turned", "guessed")}}
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
