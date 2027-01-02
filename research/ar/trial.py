"""A room and a way through it for a phone to draw over its picture, without a scan: what `easyscanner-probe hosted ... --trial FILE` gives it.

    python trial.py made FILE [--seconds 60]            a room that never was and a slow way through it; late poses, a loss, a mended way: one after another
    python trial.py tape TAPE FILE [--from S] [--seconds 300]     a recorded walk (viewer/tape.py): its room as it grew, its poses as /now told them
    python trial.py marks FILE --film FRAME.png --lens HELLO.json      the phone lies still: a wall 2 m before it, scanned only about the strongest corners
                                                        of what it sees, so that the layer on its screen says how well the two lie on one another

The phone's camera sees what it sees: with `made` and `tape` the layer has nothing to do with it. What is told of a real walk is a film of
somebody's home: keep such a file outside of the repository.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "scantool"), str(HERE.parents[1] / "viewer")]
import onphone  # noqa: E402

SIDE = 0.24  # m, a piece
MADE = 7  # the room's number


class Writer:
    def __init__(self, file):
        self.f = open(file, "wb")

    def say(self, **what):
        self.f.write(json.dumps(what).encode() + b"\n")

    def room(self, t, pieces, span, number=MADE):
        """`pieces`: [(number, low corner, dots as onphone.TOLD)]"""
        for i in range(0, len(pieces), 200):
            some = pieces[i:i + 200]
            body = struct.pack("<IffI", number, span, onphone.APART, len(some)) + b"".join(struct.pack("<ifffI", n, *low, len(d)) + d.tobytes() for n, low, d in some)
            self.say(t=round(t, 3), room=len(body))
            self.f.write(body)


def quat(R):
    """w, x, y, z of a turn."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()
    return [round(float(v), 6) for v in (q[3], *q[:3])]


def looking(eye, at):
    """Camera to room for a camera at `eye` that looks at `at`, held upright: its sensor lies on its side, the picture's x runs down the phone."""
    z = (at - eye) / np.linalg.norm(at - eye)
    right = np.cross(z, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(z, right)
    return np.stack([down, -right, z], 1)  # the picture's x is what is down, its y what is left


def cut(X, N, seen=255):
    """Points (n, 3) and their directions as pieces of SIDE m."""
    i = np.floor(X / SIDE).astype(int)
    key = ((i[:, 0] + 512) << 20) + ((i[:, 1] + 512) << 10) + i[:, 2] + 512
    out = []
    for k in np.unique(key):
        m = key == k
        low = i[m][0] * SIDE
        d = np.zeros(m.sum(), onphone.TOLD)
        d["at"], d["n"], d["seen"] = ((X[m] - low) / SIDE * 255).round().clip(0, 255), onphone.folded(N[m]), seen
        out.append((int(k), low, d))
    return out


def box(low, high, inwards):
    """The faces of a box, a dot every 2 cm, looking into it or out of it."""
    X, N = [], []
    for a in range(3):
        u, v = [b for b in range(3) if b != a]
        p, q = np.meshgrid(np.arange(low[u] + 0.01, high[u], 0.02), np.arange(low[v] + 0.01, high[v], 0.02))
        for s, at in ((1, low[a]), (-1, high[a])):
            x, n = np.zeros((p.size, 3)), np.zeros((p.size, 3))
            x[:, u], x[:, v], x[:, a], n[:, a] = p.ravel(), q.ravel(), at, s if inwards else -s
            X.append(x), N.append(n)
    return np.concatenate(X), np.concatenate(N)


def made(a):
    w = Writer(a.file)
    walls, table = box((-2.5, -2, 0), (2.5, 2, 2.4), True), box((0.6, -0.5, 0.7), (1.6, 0.5, 0.76), False)
    X, N = np.concatenate([walls[0], table[0]]), np.concatenate([walls[1], table[1]])
    pieces = cut(X, N)
    # what is there at first is a half of it; the rest comes piece by piece, nearest to the beginning first
    far = np.array([np.arctan2(low[1], low[0]) for _, low, _ in pieces])
    order = [pieces[i] for i in np.argsort(np.abs(far), kind="stable")]
    half, end = len(order) // 2, a.seconds * 0.7
    w.room(0, order[:half], SIDE)
    for i in range(half, len(order), 8):
        w.room(end * (i - half) / half, order[i:i + 8], SIDE)
    mended, off = 0, np.zeros(3)
    events = {0.35: "late", 0.42: "on time", 0.5: "lost", 0.55: "found", 0.62: "mended", 0.72: "apart", 0.76: "found", 0.85: "silent", 0.88: "found"}
    told, state = set(), "found"
    for i in range(int(a.seconds * 30)):
        t = i / 30
        for at, what in events.items():
            if t >= at * a.seconds and at not in told:
                told.add(at)
                if what in ("late", "on time"):
                    w.say(t=round(t, 3), late_ms=250 if what == "late" else 0)
                elif what == "mended":
                    mended, off = 1, np.array([0.03, -0.03, 0.02])
                else:
                    state = what
                    if what != "found":
                        w.say(t=round(t, 3), **{what: True})
        if state != "found":
            continue
        eye = np.array([-1.2 + 0.4 * np.sin(0.21 * t), 0.5 * np.cos(0.17 * t), 1.5 + 0.03 * np.sin(1.3 * t)])
        at = np.array([2.0 * np.cos(0.5 * np.sin(0.23 * t)), 2.5 * np.sin(0.8 * np.sin(0.23 * t)), 1.1 + 0.3 * np.sin(0.4 * t)])
        w.say(t=round(t, 4), q=quat(looking(eye, at)), at=(eye + off).round(5).tolist(), mended=mended)


def tape(a):
    from scipy.spatial.transform import Rotation, Slerp
    from tape import pieces, records
    w, grid, have, poses, k, first = Writer(a.file), None, {}, [], 0, None
    for at, path, body in records(a.tape):
        if at > a.begin + a.seconds:
            break
        kind = path.split("?")[0].rsplit("/", 1)[-1]
        if kind == "state":
            s = json.loads(body)
            if not grid and s.get("grid"):
                grid = s["grid"]
                lens = s.get("lens")
                if lens and not a.own_lens:
                    w.say(lens={n: lens[n] for n in ("width", "height", "fx", "fy", "cx", "cy", "dist")})
        elif kind == "cloud" and grid and body:
            new = []
            _, ny, nz = grid["pieces"]
            for i, b in pieces(body)[1]:
                d = onphone.thin(np.frombuffer(b, onphone.KIND), grid["span"]) if b else np.zeros(0, onphone.TOLD)
                if not len(d) and i not in have or i in have and onphone.alike(have[i], d):
                    continue
                have[i] = d
                low = np.array(grid["low"]) + np.array([i // (ny * nz), i // nz % ny, i % nz]) * grid["side"] - grid["cube"]
                low[1:] = -low[1:] - grid["span"]
                new.append((i, low, d))
            w.room(max(0, at - a.begin), new, grid["span"])
        elif kind == "now" and body:
            j = json.loads(body)
            # the tape asks some ten times a second: when the frame was there, by its own second of the film
            first = at - j["t"] if first is None else first
            t = j["t"] + first - a.begin
            if t < 0:
                continue
            if not j["sure"]:
                w.say(t=round(t, 4), lost=True)
                poses = []
                continue
            P = np.array(j["pose"])
            poses = [*poses[-1:], (t, P)]
            # as many as the camera has frames, on an even way from one to the next
            if len(poses) == 2 and 0.034 < poses[1][0] - poses[0][0] < 1:
                (t0, A), (t1, B) = poses
                turn = Slerp([t0, t1], Rotation.from_matrix(np.stack([A[:, :3], B[:, :3]])))
                for x in np.arange(t0 + 1 / 30, t1 - 0.01, 1 / 30):
                    s = (x - t0) / (t1 - t0)
                    w.say(t=round(x, 4), q=quat(turn(x).as_matrix()), at=(A[:, 3] * (1 - s) + B[:, 3] * s).round(5).tolist())
                    k += 1
            w.say(t=round(t, 4), q=quat(P[:, :3]), at=P[:, 3].round(5).tolist())
            k += 1
    print(f"{k} poses, {len(have)} pieces, {sum(len(d) for d in have.values())} dots")


def marks(a):
    import cv2
    hello = json.loads(Path(a.lens).read_text(encoding="utf8"))
    hello = hello.get("phone_hello", hello)
    g, (W, H) = hello["engine_camera"]["guess"], hello["camera"]["video_size"]
    im = cv2.imread(a.film)
    assert im.shape[:2] == (H, W), f"{im.shape} is not the film's {W}x{H}"
    f, c = np.array([g["fx"] * W / g["width"], g["fy"] * H / g["height"]]), np.array([(g["cx"] + 0.5) * W / g["width"] - 0.5, (g["cy"] + 0.5) * H / g["height"] - 0.5])
    grey = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 3)
    P = cv2.goodFeaturesToTrack(grey, 10, 0.1, 160).reshape(-1, 2)
    # a disc of 6 cm about each, on a plane 2 m away; the camera at the room's zero, the room's axes its own
    s = np.arange(-0.06, 0.0601, 0.012)
    x, y = (v.ravel() for v in np.meshgrid(s, s))
    disc = np.c_[x, y][np.hypot(x, y) <= 0.061]
    X = np.concatenate([np.c_[(p - c) / f * 2 + disc, np.full(len(disc), 2.0)] for p in P])
    w = Writer(a.file)
    w.room(0, cut(X, np.tile([0, 0, -1.0], (len(X), 1))), SIDE)
    w.say(t=0.0, q=[1, 0, 0, 0], at=[0, 0, 0])
    print(json.dumps({"marks_px": P.round(1).tolist(), "radius_px": round(float(0.06 / 2 * f[0]), 1)}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="what", required=True)
    q = s.add_parser("made")
    q.add_argument("file")
    q.add_argument("--seconds", type=float, default=60)
    q = s.add_parser("tape")
    q.add_argument("tape")
    q.add_argument("file")
    q.add_argument("--from", dest="begin", type=float, default=0)
    q.add_argument("--seconds", type=float, default=300)
    q.add_argument("--own-lens", action="store_true", help="the phone draws by its own lens, not by that of the walk")
    q = s.add_parser("marks")
    q.add_argument("file")
    q.add_argument("--film", required=True)
    q.add_argument("--lens", required=True, help="the hello.json that a run of the probe leaves")
    a = p.parse_args()
    {"made": made, "tape": tape, "marks": marks}[a.what](a)


if __name__ == "__main__":
    main()
