"""A recorded walk through a room as it came: each frame without the lens, where the tracker had the camera then, and the
laser's line with its ranges. World: the board's, metres, OpenCV's axes (z into the board, so up is -z where it lies; where it hangs see `standing`). With no board it is
the walk's own: it begins where the camera is, which looks along x, and z is down all the same."""

import json
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

RESEARCH = Path(__file__).resolve().parents[1] / "research"
sys.path += [str(RESEARCH), str(RESEARCH / "splat")]
from frames import Finder  # noqa: E402
from shared.film import objects, pictures, records  # noqa: E402

SIZE = 504, 378  # what the net is given
UNTOLD = 9.0  # mm: how unsure a pose counts of which the tracker does not say it
LIES = 0.82  # the cosine of 35 deg: a board that is tilted by no more lies, on a table that is not level or a book


@dataclass
class Shot:
    """`pose`: world to camera (4, 4), m; `line`: u, v in `picture` and the depth, m, of the laser's line, one for each column."""

    n: int
    t: float
    picture: np.ndarray
    pose: np.ndarray
    line: np.ndarray
    sure: bool
    filmed: object = b""  # the full picture as it came, BGR or .jpg
    turns: dict = field(default_factory=dict)
    unsure: float = 1.0  # mm, of the pose, by the tracker's own word
    board: bool = False  # the pose is the board's: the tracker begins a map anew
    leg: int = 0  # which of its maps the pose is from
    doubt: float = 0.0  # what `unsure` has added up to till then: its square over the seconds
    part: int = 0  # with no board: the number of the tracker's map the pose is in, each in a world of its own
    laid: tuple = ()  # with no board: the parts that the tracker itself has laid on its first map till then: (part, (4, 4): x_first of x_part, m)
    down: object = None  # which way is down in that map's world by the sensors till then, (3,); with a board in the board's. None: nobody knows
    told: object = None  # where the board hangs: `pose` as the tracker told it, in the board's frame; `pose` is in the room's (build.Build.put_upright)
    lasts: float = 0.0  # s since the frame before it in the same map
    beside: bool = False  # it lies between those that the net is asked for: only its line is taken

    def given(self, K, k):
        """As a net is given it, turned by `k` quarters: (picture, K, pose, line, the picture as .jpg)."""
        if k not in self.turns:
            v = turned(self.picture, K, self.pose, self.line, k)
            self.turns[k] = *v, cv2.imencode(".jpg", v[0][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
        return self.turns[k]


class Lens:
    """The picture without the lens, cut to `size`, and what of the full one that is."""

    def __init__(self, told, size=SIZE):
        self.w, self.h = size
        self.K0, self.dist = np.array([[told["fx"], 0, told["cx"]], [0, told["fy"], told["cy"]], [0, 0, 1.0]]), np.array(told["dist"], float)
        W, H = told["width"], told["height"]
        s = max(self.w / W, self.h / H)
        while True:  # nearer until nothing of it lies beside the film: a net takes a black rim for a thing
            self.K = self.K0.copy()
            self.K[:2] *= s
            self.K[0, 2] -= (W * s - self.w) / 2
            self.K[1, 2] -= (H * s - self.h) / 2
            x, y = cv2.initUndistortRectifyMap(self.K0, self.dist, None, self.K, size, cv2.CV_32FC1)
            if min(x.min(), y.min()) >= 0 and x.max() <= W - 1 and y.max() <= H - 1:
                break
            s *= 1.005
        self.maps = cv2.convertMaps(x, y, cv2.CV_16SC2)
        self.blur = 0.35 / s if s < 0.9 else 0  # a smaller picture of a sharp one sparkles

    def __call__(self, bgr):
        im = cv2.remap(cv2.GaussianBlur(bgr, (0, 0), self.blur) if self.blur else bgr, *self.maps, cv2.INTER_LINEAR)[..., ::-1]
        # the flash leaves what is far dark
        k = 200 / max(float(np.percentile(im[::8, ::8].max(2), 90)), 40)
        return cv2.LUT(im, np.clip(255 * (np.arange(256) / 255 * k) ** 0.8, 0, 255).astype(np.uint8)) if k > 1 else im.copy()

    def at(self, q):
        """Points of the plane z = 1 as pixels of the cut picture."""
        return q * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]


TURNS = [np.eye(3), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]), np.diag([-1.0, -1, 1]), np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])]


def standing(down):
    """The turn (3, 3) from the board's frame to the room's, whose z is down, where the board hangs on a wall or stands: x goes along the wall and y into it. None where it
    lies: then the board's frame is the room's."""
    z = np.asarray(down, float) / np.linalg.norm(down)
    if z[2] > LIES:
        return None
    y = np.eye(3)[2 if abs(z[2]) < LIES else 1]  # into the wall; of a board on the ceiling along its side
    y = y - z * (y @ z)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z])


def quarters(pose, down=(0, 0, 1)):
    """By how many quarters clockwise a picture is to be turned for the world's `down` to be down in it. The phone's camera lies
    on its side when the phone stands."""
    x, y, _ = pose[:3, :3] @ down
    return 0 if abs(y) >= abs(x) and y >= 0 else 2 if abs(y) >= abs(x) else 1 if x > 0 else 3


def turned(picture, K, pose, line, k):
    """The picture turned by `k` quarters clockwise, and with it K, the pose and the line: nets have seen the world upright."""
    h, w = picture.shape[:2]
    R, K = TURNS[k], K.copy()
    if k:
        f, c = K[[0, 1], [0, 1]], K[:2, 2]
        c = {1: (h - 1 - c[1], c[0]), 2: (w - 1 - c[0], h - 1 - c[1]), 3: (c[1], w - 1 - c[0])}[k]
        K = np.array([[f[k % 2], 0, c[0]], [0, f[1 - k % 2], c[1]], [0, 0, 1.0]])
        u, v = line[:, 0], line[:, 1]
        line = np.c_[{1: np.c_[h - 1 - v, u], 2: np.c_[w - 1 - u, h - 1 - v], 3: np.c_[v, w - 1 - u]}[k], line[:, 2]]
    P = np.eye(4)
    P[:3] = R @ pose[:3]
    return cv2.rotate(picture, [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE][k - 1]) if k else picture, K, P, line


class Rays:
    """Where the pixels of the full picture look, and the laser's plane: what `Finder` asks of splat's work folder."""

    def __init__(self, walk):
        lens, plane = walk["lens"], walk["laser_plane"]
        self.K, self.dist = np.array([[lens["fx"], 0, lens["cx"]], [0, lens["fy"], lens["cy"]], [0, 0, 1.0]]), np.array(lens["dist"], float)
        self.w, self.h = walk["size"]
        self.n, self.d = np.array(plane["n"], float), float(plane["d"])
        if self.d < 0:  # the engine has it so: its normal looks to the camera
            self.n, self.d = -self.n, -self.d

    def normal(self, uv):
        return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.K, self.dist)[:, 0] if len(uv) else np.zeros((0, 2))


def without_specks(line, lens, gap=14.0, least=50.0):
    """A line (u, v, depth) of the small picture without what is too near or too far to be it and without its pieces shorter than `least` px of the full
    picture, from one `gap` to the next: the green specks of a screen or a lamp are taken for the laser's. On the board that does no harm, in a
    room the laser alone says how large things are."""
    line = line[(line[:, 2] > 0.24) & (line[:, 2] < 6)]
    if not len(line):
        return line
    scale = lens.K[0, 0] / lens.K0[0, 0]
    of = np.cumsum(np.r_[0, np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1) >= gap * scale])
    ends = np.searchsorted(of, np.arange(of[-1] + 2))
    long = np.linalg.norm(line[ends[1:] - 1, :2] - line[ends[:-1], :2], axis=1) >= least * scale
    return line[long[of]]


def motion(r, t):
    """(4, 4), m, of a turn and a shift, mm."""
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = r, np.asarray(t, float) / 1000
    return M


def logged(file):
    """A way as the host writes it down, boardless.jsonl, by the names of an .npz; and `laid`: (when, ns, the part, x_first of x_part) of each part
    that the tracker laid on its first map: from the next frame on."""
    rows, laid, said = [], [], []
    for r in objects(file):
        if r.get("event") == "joined":
            said.append((int(r["part"]), motion(r["r"], r["t"])))
        elif "ts_ns" in r and "pose" in r:
            laid += [(int(r["ts_ns"]), *x) for x in said]
            said = []
            there = r["pose"] not in ("lost", "board") and r.get("r") is not None and r.get("t") is not None  # by the board alone it is no way yet
            unsure = r.get("sure_mm")
            rows.append((int(r["ts_ns"]), r["pose"] if there or r["pose"] == "board" else "lost", int(r.get("part") or 0),
                         *((r["r"], r["t"]) if there else (np.full((3, 3), np.nan), [np.nan] * 3)), np.nan if unsure is None else unsure, r.get("down") or [np.nan] * 3))
    ts, how, part, R, T, unsure, down = zip(*sorted(rows, key=lambda r: r[0]))
    return dict(ts=np.array(ts, np.int64), how=np.array(how), part=np.array(part), R=np.array(R, float), T=np.array(T, float), sure_mm=np.array(unsure, float), down=np.array(down, float), laid=laid)


class Walk:
    """`capture`: its film; `way`: the tracker's poses by the frames' times (an .npz as research/boardless/walk.py leaves it, or the host's
    boardless.jsonl); `told`: a walk.json with the lens and the laser's plane the way was found with; `alone`: there was no board."""

    def __init__(self, capture, way, told, size=SIZE, alone=False):
        self.args = capture, way, told, size, alone
        self.told = json.loads(Path(told).read_text(encoding="utf8"))
        self.videos = sorted(Path(capture).glob("video_*.mp4"))
        self.lens, self.find = Lens(self.told["lens"], size), Finder(Rays(self.told))
        w = logged(way) if Path(way).suffix == ".jsonl" else np.load(way, allow_pickle=True)
        self.ts = w["ts"].astype(np.int64)
        self.at = {int(t): i for i, t in enumerate(self.ts)}
        self.length = float(self.ts[-1] - self.ts[0]) / 1e9
        R, T = (w["believed_R"], w["believed_T"]) if "believed_R" in w else (w["R"], w["T"])
        self.R, self.T, self.sure = R, T / 1000, np.isfinite(w["T"][:, 0])
        self.unsure = np.nan_to_num(w["sure_mm"] if "sure_mm" in w else np.ones(len(self.ts)), nan=UNTOLD)
        self.by_board = w["how"].astype(str) == "board" if "how" in w else ~self.sure
        if "how" in w and not alone:  # in a part that lies nobody knows how to the board
            self.sure &= w["how"].astype(str) != "apart"
        self.part, self.laid = w["part"].astype(int) if "part" in w else np.zeros(len(self.ts), int), w["laid"] if isinstance(w, dict) else []
        self.down = w["down"] if "down" in w else np.full((len(self.ts), 3), np.nan)

    def pose(self, i):
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = self.R[i], self.T[i]
        return P

    def shot(self, i, bgr):
        line, q = self.find(bgr)
        uv = self.lens.at(q) if len(line) else np.zeros((0, 2))
        ok = (uv > 1).all(1) & (uv < [self.lens.w - 2, self.lens.h - 2]).all(1) if len(line) else np.zeros(0, bool)
        return self.taken(i, self.lens(bgr), np.c_[uv[ok], line[ok, 2] / 1000] if len(line) else np.zeros((0, 3)), cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())

    def taken(self, i, picture, line, filmed):
        """What the film shows of frame `i`, and what the way tells of it."""
        return Shot(i, (self.ts[i] - self.ts[0]) / 1e9, picture, self.pose(i), line, bool(self.sure[i]), filmed, unsure=float(self.unsure[i]), board=bool(self.by_board[i]),
                    part=int(self.part[i]), laid=tuple((k, M) for t, k, M in self.laid if t <= self.ts[i]), down=self.down[i] if np.isfinite(self.down[i]).all() else None)

    def shots(self, start=0.0, until=None, step=1):
        """Every `step`-th of them from `start` to `until`, s, in order. Some processes read the film ahead: the lens and the line,
        which a live run has from the engine, take longer than a frame."""
        t = (self.ts - self.ts[0]) / 1e9
        want = [i for i in range(0, len(t), step) if t[i] >= start and (until is None or t[i] <= until)]
        jobs = [(v, w) for v in self.videos if (w := {self.at[r["ts_ns"]] for r in records(v) if r["ts_ns"] in self.at}.intersection(want))]
        # begun afresh, as Windows does it anyway: copies of a program at work, Linux's way, stand still for ever
        with ProcessPoolExecutor(5, get_context("spawn"), _begin, (self.args,)) as pool:
            going = deque()
            while jobs or going:
                while jobs and len(going) < 6:
                    going.append(pool.submit(_shots, *jobs.pop(0)))
                yield from going.popleft().result()

    def frames(self, want=None):
        """Every frame the tracker had, or those whose number is in `want`, in the film's order: (number, picture as filmed)."""
        for v in self.videos:
            here = {r["ts_ns"] for r in records(v)}
            if want is None or any(self.ts[i] in here for i in want):
                for _, r, im in pictures(v, lambda _, r: r["ts_ns"] in self.at and (want is None or self.at[r["ts_ns"]] in want)):
                    yield self.at[r["ts_ns"]], im


def _begin(args):
    global _walk
    cv2.setNumThreads(1)
    _walk = Walk(*args)


def _shots(video, want):
    return [_walk.shot(i, im) for i, im in ((_walk.at[r["ts_ns"]], im) for _, r, im in pictures(video, lambda _, r: _walk.at.get(r["ts_ns"]) in want))]
