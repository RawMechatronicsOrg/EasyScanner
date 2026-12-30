"""Two phones on one mount told apart from one film of the board: each lens, how the sensors sit, where phone b is in phone a's
camera, and the laser's one plane as both see it. docs/TWO_PHONES.md has the formats.

  python -u calibrate.py PAIR_CAPTURE [PAIR_CAPTURE ...] --out two

First the board alone from all sides, a minute and more of it, the board lying still; then the laser's line drawn over the bare
board, near and far, tilted and turned: in one film, or in two one after the other with the phones left as they are. `--out`
gets pair.json and for a and b live_intrinsics.json, laser_plane.json and boardless.json. When it does not come out well enough
nothing is written, the last line says to a person why and what to do, and the exit code is 1.
"""

import argparse
import json
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from os import cpu_count
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import RBFInterpolator

for part in ("boardless", "postscan", "."):
    sys.path.append(str(Path(__file__).resolve().parent.parent / part))
import laser as stripes  # noqa: E402
from shared import charuco  # noqa: E402
from shared.film import GYRO, Film, objects, pictures, records, sensor  # noqa: E402
from shared.lens import project, rays, slopes  # noqa: E402
from shared.space import exp, ortho, skew  # noqa: E402
from shared.space import log as vector  # noqa: E402

EYES = "a", "b"
WORKERS = max(1, (cpu_count() or 4) - 4)
SHARED = 2  # how much further off than the film's parts are from each other
GOOD = 1.2  # px: a corner further off is no crossing (the edge of a thing, a shadow)
STEPS = "the board in the pictures", "each phone's lens and sensors", "where the phones are to each other", "the laser's plane", "the check"


class NotGood(SystemExit):
    """It did not come out; the text says to a person why, and what to do."""


# ── the files ──


def two_files(phones, board, b_in_a, plane, made_utc, film, sure, rms_mm, points, apart, views, held_out_px):
    """{name: what is in it} of all a pair's calibration files. `phones`: by eye, `lens` (9), `size`, `phone_number`, `camera_id`,
    `focus`, `rms_px`, `gyro` (axes, late, bias), `acc` (axes, lever, late) or None, `corners` (a row of nan: never seen);
    `plane`: (n, d) in a's camera."""
    r, t = np.array(b_in_a[0], float), np.array(b_in_a[1], float)
    n, d = np.array(plane[0], float), float(plane[1])
    # b's as it comes from a's, with the same side of it in front: the host holds the two against each other
    planes = {"a": (n, d), "b": (r.T @ n, d - float(n @ t))}
    out, whose = {}, {}
    for e, p in phones.items():
        k, (w, h) = [float(x) for x in p["lens"]], p["size"]
        camera = dict(fx=k[0], fy=k[1], cx=k[2], cy=k[3], dist=k[4:], width=w, height=h)
        m, f = planes[e]
        out[f"{e}/live_intrinsics.json"] = camera | dict(calibrated=True, camera_id=p["camera_id"], focus_diopters=p["focus"], rms_px=float(p["rms_px"]))
        out[f"{e}/laser_plane.json"] = dict(n=m.tolist(), d=f, rms_mm=float(rms_mm), n_points=int(points), frame="opencv_camera_mm", camera_id=p["camera_id"], k=camera)
        axes, late, bias = p["gyro"]
        out[f"{e}/boardless.json"] = dict(
            schema="easyscanner.boardless.v1", film=film, camera=camera,
            board=dict(squares_x=board.squares_x, squares_y=board.squares_y, square_mm=board.square_mm, corners=[None if np.isnan(x).any() else [float(v) for v in x] for x in p["corners"]]),
            gyroscope=dict(axes=np.asarray(axes).tolist(), late_s=float(late), bias=[float(x) for x in bias]),
            accelerometer=p["acc"] and dict(axes=np.asarray(p["acc"][0]).tolist(), lever_mm=[float(x) for x in p["acc"][1]], late_s=float(p["acc"][2])))
        whose[e] = dict(width=w, height=h, fx=k[0], phone_number=p["phone_number"])
    if "b" in phones:
        out["pair.json"] = dict(
            schema="easyscanner.pair.v1", made_utc=made_utc, b_in_a=dict(r=r.tolist(), t_mm=t.tolist()), sure=dict(turn_deg=float(sure[0]), shift_mm=float(sure[1])), baseline_mm=float(np.linalg.norm(t)),
            laser=dict(n=n.tolist(), d=d, rms_mm=float(rms_mm), apart_deg=float(apart[0]), apart_mm=float(apart[1])), views=int(views), held_out_px=float(held_out_px), **whose)
    return out


def write(folder, files):
    for name, o in files.items():
        f = Path(folder, name)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(o, indent=1) + "\n", encoding="utf8")


# ── the films ──


class Pair:
    """A pair capture: `eyes`: each phone's Film; `n`: for each, which flash lit the frame of that time; `lit`: when that was, ns
    of its own clock."""

    def __init__(self, folder):
        self.folder = Path(folder)
        try:
            told = json.loads((self.folder / "pair.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            raise NotGood(f"{self.folder} is not a film of two phones: it has no pair.json.") from None
        if told.get("schema") != "easyscanner.pair_capture.v1":
            raise NotGood(f"{self.folder}: pair.json is of the kind {told.get('schema')}, not a film of two phones.")
        where = {e["eye"]: self.folder / e["capture"] for e in told["eyes"]}
        self.eyes = {e: Film(where[e]) for e in EYES}
        self.n, self.lit, self.on_a = {e: {} for e in EYES}, {}, {}
        for r in objects(self.folder / "pair.jsonl"):
            if r.get("k") == "flash" and r["eye"] in self.n:
                self.n[r["eye"]][r["ts_ns"]] = r["n"]
                self.on_a[r["n"]] = r["t_ns"]
        for e, f in self.eyes.items():
            self.lit[e] = {ts: ts + m["flash_at_ns"] for ts, m in f.metas.items() if "flash_at_ns" in m and ts in self.n[e]}


def _look(job):
    """What one file of a film shows: [(time, corners' numbers and places, or None; the line, or None)]"""
    video, want, board, colour, standing = job
    cv2.setNumThreads(1)
    detector, out = board.detector(), []
    for _, r, im in pictures(video, lambda i, r: r["ts_ns"] in want):
        line = None
        if want[r["ts_ns"]] and standing is not None:
            at, strong, rival, width = stripes.line(im, colour, standing, None)
            ok = (strong > 18) & (rival < 0.5 * strong) & (width < 3.4)
            along = np.nonzero(ok)[0][::4]
            line = along.astype(np.int16), at[along]
        out.append((r["ts_ns"], charuco.corners(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), detector), line))
    return out


def _stands(film, laser_on, colour):
    """Whether the laser's line stands in this phone's pictures (True), or lies across them; None: there is none."""
    some, votes = sorted(laser_on)[:: max(1, len(laser_on) // 10)][:10], np.zeros(2)
    for v in film.videos:
        if any(r["ts_ns"] in some for r in records(v)):
            for _, _, im in pictures(v, lambda i, r: r["ts_ns"] in some):
                for way in (0, 1):
                    _, strong, rival, width = stripes.line(im, colour, bool(way), None)
                    votes[way] += ((strong > 18) & (rival < 0.5 * strong) & (width < 3.4)).mean()
    return None if votes.max() < 0.05 * max(len(some), 1) else bool(votes[1] > votes[0])


def look(pairs, log, workers):
    """{(film's number, eye): {time: (corners, line)}}, and by eye whether the line stands."""
    laser_on = {(k, e): {ts for ts in p.lit[e] if p.eyes[e].metas[ts].get("laser")} for k, p in enumerate(pairs) for e in EYES}
    colour = pairs[0].eyes["a"].config.get("laser", {}).get("color", "green")
    stands = {}
    for e in EYES:
        ways = [_stands(p.eyes[e], laser_on[k, e], colour) for k, p in enumerate(pairs) if laser_on[k, e]]
        stands[e] = next((w for w in ways if w is not None), None)
    jobs, whose = [], []
    for k, p in enumerate(pairs):
        for e in EYES:
            for v in filter(Path.is_file, p.eyes[e].videos):
                jobs.append((v, {ts: ts in laser_on[k, e] for ts in p.lit[e]}, p.eyes[e].board, colour, stands[e]))
                whose.append((k, e))
    out = {(k, e): {} for k in range(len(pairs)) for e in EYES}
    with ProcessPoolExecutor(max(1, min(len(jobs), workers))) as ex:
        for i, (key, got) in enumerate(zip(whose, ex.map(_look, jobs))):
            out[key] |= {ts: (c, line) for ts, c, line in got}
            if (i + 1) % 10 == 0:
                log(f"  {i + 1} of {len(jobs)} files looked through")
    return out, stands


# ── each phone by itself ──


def _alone(folder, corners):
    """boardless/phone.py for one phone: (what it says, its files or None, why not)."""
    import phone

    said = []
    try:
        return said, phone.calibrate(folder, corners, log=said.append), None
    except SystemExit as e:
        return said, None, str(e)


def alone(pair, found, log):
    """{eye: lens, sensors, the print's shape as this phone saw it}, both at the same time. `found`: {eye: {time: (corners, line)}}"""
    out = {}
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(2) as ex:
        jobs = {}
        for e in EYES:
            film = pair.eyes[e]
            base = next(r["ts_ns"] for v in film.videos for r in records(v) if r.get("ts_ns"))
            keep = Path(tmp, f"{e}.pkl")
            keep.write_bytes(pickle.dumps([(ts, (pair.lit[e][ts] - base) * 1e-9, *c) for ts, (c, _) in sorted(found[e].items()) if c is not None]))
            jobs[e] = ex.submit(_alone, str(film.folder), str(keep))
        for e, job in jobs.items():
            said, files, why = job.result()
            for line in said:
                log(f"  phone {e}: {line}")
            if why:
                raise NotGood(f"Phone {e}: {why}. Film the board again for a minute and more: from all sides, near and far, the board lying still.")
            lens, told = files
            parts = covered(np.concatenate([c[1] for c, _ in found[e].values() if c is not None]), lens["width"], lens["height"])
            log(f"  phone {e}: {lens['rms_px']:.3f} px, the board in {parts} of 24 parts of the picture")
            if lens["rms_px"] > 0.7:
                raise NotGood(f"Phone {e}'s lens did not come out: {lens['rms_px']:.2f} px off, and 0.7 is the most. Was the picture sharp, and the board lying still? Film it again.")
            if parts < 16:
                raise NotGood(f"Phone {e} had the board in only {parts} of 24 parts of its picture. Film it again and bring the board into the corners of both pictures too.")
            g, a = told["gyroscope"], told["accelerometer"]
            cap = json.loads((pair.eyes[e].folder / "capture.json").read_text(encoding="utf8"))
            out[e] = dict(lens=np.r_[lens["fx"], lens["fy"], lens["cx"], lens["cy"], lens["dist"]], size=(lens["width"], lens["height"]), camera_id=lens["camera_id"], focus=lens["focus_diopters"],
                          phone_number=cap["device"].get("phone_number"), gyro=(g["axes"], g["late_s"], g["bias"]), acc=a and (a["axes"], a["lever_mm"], a["late_s"]),
                          shape=np.array([[np.nan] * 3 if x is None else x for x in told["board"]["corners"]]))
    return out


def covered(px, w, h):
    """How many of 24 parts of the picture held a corner of the board, in a hundredth of the frames that a part gets on the whole."""
    n = np.histogram2d(px[:, 0], px[:, 1], (6, 4), ((0, w), (0, h)))[0]
    return int((n > 0.1 * len(px) / 24).sum())


def ticks(p, phones):
    """How far the flashes' tie of the two phones' clocks is from the gyroscopes', ms, or None: they turned too little to say.
    Both phones turn alike, each in its own axes: b's is put into a's and moved until it fits. `phones[e]`: `gyro`, and `turn`, a's
    camera from its own."""
    dt, w = 1e-3, {}
    both = sorted(set(p.n["a"].values()) & set(p.n["b"].values()))
    at = {n: p.lit["b"][ts] for ts, n in p.n["b"].items() if ts in p.lit["b"]}
    both = [n for n in both if n in at]
    x, y = np.array([at[n] for n in both], np.int64), np.array([p.on_a[n] for n in both], np.int64)
    x0, y0 = x[0], y[0]
    line = np.polyfit((x - x0) * 1e-9, (y - y0) * 1e-9, 1)
    for e in EYES:
        ns, s = sensor(p.eyes[e].folder, GYRO)
        axes, late, bias = phones[e]["gyro"]
        t = (ns - y0) * 1e-9 - late if e == "a" else np.polyval(line, (ns - x0) * 1e-9 - late)
        w[e] = t, (s - bias) @ np.asarray(axes).T @ phones[e]["turn"].T
    lo, hi = max(w["a"][0][0], w["b"][0][0]) + 0.5, min(w["a"][0][-1], w["b"][0][-1]) - 0.5
    grid = np.arange(lo, hi, dt)
    a, b = (np.stack([np.interp(grid, w[e][0], w[e][1][:, i]) for i in range(3)], 1) for e in EYES)
    a, b = a - a.mean(0), b - b.mean(0)
    if np.sqrt((a**2).sum(1).mean()) < 0.03:
        return None
    lags, m = np.arange(-120, 121), 120
    c = np.array([(a[m:-m] * b[m + g : len(b) - m + g]).sum() for g in lags]) / np.sqrt((a[m:-m] ** 2).sum() * (b[m:-m] ** 2).sum())
    i = int(c.argmax())
    if c[i] < 0.6 or not 5 <= i < len(lags) - 5:
        return float("inf")
    q = np.polyfit(lags[i - 5 : i + 6], c[i - 5 : i + 6], 2)
    return float(-q[1] / (2 * q[0]))


# ── both together ──


class Together:
    """What both saw of the board, solved at once: the mount's pose at each flash, both lenses, where b is in a, and where each
    corner of the board really is. `fi`: the flash's place among them, `eye`: 0 or 1, `pi`: the corner, `uv`: where it was seen."""

    def __init__(self, fi, eye, pi, uv, R, T, lens, r, t, X, X0):
        self.fi, self.eye, self.pi, self.uv = fi, eye, pi, uv
        self.R, self.T, self.lens, self.r, self.t, self.X, self.X0 = R, T, np.array(lens, float), r, t, np.array(X, float), X0

    def seen(self):
        """Every corner in the camera that saw it, and before that turned but not moved, in a's."""
        turned = np.einsum("nij,nj->ni", self.R[self.fi], self.X[self.pi])
        Y = turned + self.T[self.fi]
        b = self.eye == 1
        Y[b] = (Y[b] - self.t) @ self.r
        return Y, turned

    def errors(self):
        Y, _ = self.seen()
        return np.where((self.eye == 0)[:, None], project(Y, self.lens[0]), project(Y, self.lens[1])) - self.uv

    def system(self, w, e, JY, Jc, turned):
        """The normal equations with each flash's pose taken out of them, for what all flashes share: (H, g), and what gives the
        poses back from it. `w`: each corner's say, `e`: its error, `JY`: how that moves with the point in the camera that saw it,
        `Jc`: with both lenses and b's place."""
        N, M, fi, pi, b = len(self.R), len(self.X), self.fi, self.pi, self.eye == 1
        G = 24 + 3 * M

        def gather(at, x, n):
            by = sparse.csr_matrix((np.ones(len(at)), (at, np.arange(len(at)))), (n, len(at)))
            return (by @ x.reshape(len(x), -1)).reshape(n, *x.shape[1:])

        J = JY.copy()
        J[b] = JY[b] @ self.r.T  # with the point in a's camera
        Jp, JX = np.concatenate([-J @ skew(turned), J], 2), J @ self.R[fi]
        wJp, wJX, we = (w[:, None, None] * Jp).transpose(0, 2, 1), (w[:, None, None] * JX).transpose(0, 2, 1), (w[:, None] * e)[:, :, None]
        Hpp, bp = gather(fi, wJp @ Jp, N), gather(fi, Jp.transpose(0, 2, 1) @ we, N)[:, :, 0]
        Hpp = Hpp + 1e-6 * (np.einsum("nii->ni", Hpp) + 1e-9)[:, :, None] * np.eye(6)
        if Jc is None:
            return Hpp, bp
        Jc[b, :, 18:21], Jc[b, :, 21:24] = J[b] @ skew(turned[b] + self.T[fi[b]] - self.t), -J[b]
        Hpg = np.zeros((N, 6, G))
        Hpg[:, :, :24] = gather(fi, wJp @ Jc, N)
        Hpg[:, :, 24:] = gather(fi * M + pi, wJp @ JX, N * M).reshape(N, M, 6, 3).transpose(0, 2, 1, 3).reshape(N, 6, -1)
        H, g = np.zeros((G, G)), np.zeros(G)
        wJc = w[:, None, None] * Jc
        H[:24, :24], g[:24] = np.tensordot(wJc, Jc, ((0, 1), (0, 1))), np.einsum("nki,nk->i", wJc, e)
        cX = gather(pi, Jc.transpose(0, 2, 1) @ wJX.transpose(0, 2, 1), M).transpose(1, 0, 2).reshape(24, -1)
        H[:24, 24:], H[24:, :24], g[24:] = cX, cX.T, gather(pi, JX.transpose(0, 2, 1) @ we, M).ravel()
        k = 24 + np.arange(3 * M).reshape(M, 3)
        H[k[:, :, None], k[:, None, :]] = gather(pi, wJX @ JX, M)
        inv = np.linalg.inv(Hpp)
        back = inv @ Hpg
        return H - np.tensordot(Hpg, back, ((0, 1), (0, 1))), g - np.einsum("nia,ni->a", back, bp), lambda dg: -np.einsum("nij,nj->ni", inv, bp + Hpg @ dg)

    def held(self, free):
        """What keeps each number that all share where it is: 1e18 where it is not `free`. The print is where it was drawn, give or
        take: this holds the size and the place, which the pictures do not tell. The lenses and b's place are not pulled anywhere,
        only kept from running off where nothing tells of them."""
        return np.r_[np.full(18, 1e-6 if "lens" in free else 1e18), np.full(6, 1e-6 if "place" in free else 1e18), np.full(3 * len(self.X), 0.1 if "board" in free else 1e18)]

    def step(self, use, free, wide, cut):
        """One step of the solve; how far all but the poses went. `wide`: px within which an error is no outlier's."""
        Y, turned = self.seen()
        px, JY, Jc = np.empty((len(Y), 2)), np.empty((len(Y), 2, 3)), np.zeros((len(Y), 2, 24)) if free else None
        for i in (0, 1):
            k = self.eye == i
            px[k], JY[k], own = slopes(Y[k], self.lens[i])
            if free:
                Jc[k, :, 9 * i : 9 * i + 9] = own
        e = px - self.uv
        n2 = (e**2).sum(1)
        w = use / (1 + n2 / wide**2) ** 2 * (~cut | (n2 < 2.5**2))
        if not free:
            H, g = self.system(w, e, JY, None, turned)
            dp, dg = -np.linalg.solve(H, g[:, :, None])[:, :, 0], np.zeros(24)
        else:
            H, g, poses = self.system(w, e, JY, Jc, turned)
            dg = -np.linalg.solve(H + np.diag(self.held(free)), g + np.r_[np.zeros(24), (0.1 if "board" in free else 0) * (self.X - self.X0).ravel()])
            dp = poses(dg)
            self.lens = self.lens + dg[:18].reshape(2, 9)
            self.r, self.t = ortho(exp(dg[18:21]) @ self.r), self.t + dg[21:24]
            self.X = self.X + dg[24:].reshape(-1, 3)
        self.R, self.T = exp(dp[:, :3]) @ self.R, self.T + dp[:, 3:]
        return max(np.abs(dg[18:21]).max() * 1e3, np.abs(dg[21:]).max(), np.abs(dp[:, 3:]).max() / 30)

    def solve(self, use=None, free="lens place board", rounds=24, near=False):
        """Gauss-Newton with the flashes' poses taken out of the system: charuco.bundle, for two cameras. `use`: which corners have a
        say; `free`: what beside the poses may move; `near`: it is all but there already."""
        use = np.ones(len(self.fi)) if use is None else use.astype(float)
        for it in range(rounds):
            # wide at first: the start is off by the print's bend; then what is not a corner has no say
            far = self.step(use, free, 3.0 if it < 6 and not near else 0.35, near or it >= 9)
            if (near or it > 9) and far < 3e-4:
                break
        self.R = np.array([ortho(x) for x in self.R])
        return self

    def without_each(self, part, free="lens place board"):
        """b's place (turn as a vector, shift) as each `part` (one for each corner) less would have it, as far as it moves from the
        one found with all: of the normal equations at the end of the solve, each part's own is taken off."""
        Y, turned = self.seen()
        own = []
        for k in range(part.max() + 1):
            q, i = self.part(np.unique(self.fi[part == k])), part == k
            jy, jc = np.empty((i.sum(), 2, 3)), np.zeros((i.sum(), 2, 24))
            for e in (0, 1):
                m = q.eye == e
                _, jy[m], jc[m, :, 9 * e : 9 * e + 9] = slopes(Y[i][m], self.lens[e])
            e = q.errors()
            n2 = (e**2).sum(1)
            own.append(q.system(1 / (1 + n2 / 0.35**2) ** 2 * (n2 < 2.5**2), e, jy, jc, turned[i])[:2])
        H, g = sum(h for h, _ in own) + np.diag(self.held(free)), sum(x for _, x in own)
        return np.array([-np.linalg.solve(H - h, g - x)[18:24] for h, x in own])

    def part(self, flashes):
        """The same of some of the flashes only."""
        new = np.full(len(self.R), -1)
        new[flashes] = np.arange(len(flashes))
        k = new[self.fi] >= 0
        return Together(new[self.fi[k]], self.eye[k], self.pi[k], self.uv[k], self.R[flashes], self.T[flashes], self.lens, self.r, self.t, self.X, self.X0)


def middle(turns, shifts):
    """The pose most of many agree on."""
    t = np.median(shifts, 0)
    R = turns[int(np.argmin(np.linalg.norm(shifts - t, axis=1)))]
    for _ in range(20):
        w = np.array([vector(x @ R.T) for x in turns])
        R = exp(np.median(w, 0)) @ R
    return ortho(R), t


class Views:
    """Each phone's own poses of the board, from the drawing, to begin with, and b's place by them. `found`: {flash: {eye:
    (numbers, pixels)}}; `flashes`: those with a pose; `both`: those with two; `turns`, `shifts`: b in a by each of these; `r`,
    `t`: what most of them agree on."""

    def __init__(self, found, phones, X0):
        self.found, keys, self.first = found, sorted(found), {}
        for e in EYES:
            which, R, T, *_ = charuco.begin(X0, [found[k].get(e) for k in keys], phones[e]["lens"])
            self.first[e] = {keys[i]: (r, t) for i, r, t in zip(which, R, T)}
        a, b = self.first["a"], self.first["b"]
        self.flashes, self.both = [k for k in keys if k in a or k in b], [k for k in keys if k in a and k in b]
        if len(self.both) < 150:
            raise NotGood(f"Both phones saw the board together at only {len(self.both)} flashes, and 150 are needed. Film it again and keep the whole board in both pictures.")
        self.turns = np.array([a[k][0] @ b[k][0].T for k in self.both])
        self.shifts = np.array([a[k][1] - r @ b[k][1] for k, r in zip(self.both, self.turns)])
        self.r, self.t = middle(self.turns, self.shifts)


def together(views, phones, X, X0, log):
    """-> the Together of all flashes with a pose, the numbers pair.json has (sure, views, held_out_px), where the board's corners
    are, and what each stretch of the film says of b's place by itself."""
    found, first, both, flashes, turns, shifts, r, t = views.found, views.first, views.both, views.flashes, views.turns, views.shifts, views.r, views.t
    R = np.array([first["a"][k][0] if k in first["a"] else r @ first["b"][k][0] for k in flashes])
    T = np.array([first["a"][k][1] if k in first["a"] else r @ first["b"][k][1] + t for k in flashes])
    rows = [(i, e, *found[k][EYES[e]]) for i, k in enumerate(flashes) for e in (0, 1) if k in first[EYES[e]]]
    fi, eye = (np.concatenate([np.full(len(x[2]), x[j]) for x in rows]) for j in (0, 1))
    whole = Together(fi, eye, np.concatenate([x[2] for x in rows]).astype(int), np.concatenate([x[3] for x in rows]), R, T, [phones[e]["lens"] for e in EYES], r, t, X, X0)

    # stretches of the film, not single flashes: neighbours share their errors
    twice = np.isin(np.arange(len(flashes)), [i for i, k in enumerate(flashes) if k in first["a"] and k in first["b"]])
    stretch = np.arange(len(flashes)) // max(5, len(flashes) // 60)
    back = twice & (stretch % 5 == 2)
    fit = np.nonzero(~back)[0]
    fit = fit[:: -(-len(fit) // 500)]
    s = whole.part(fit).solve()
    known = np.bincount(s.pi[np.linalg.norm(s.errors(), axis=1) < GOOD], minlength=len(X0)) >= 15
    log(f"  {len(fit)} flashes, {len(s.fi)} corners: {np.median(np.linalg.norm(s.errors(), axis=1)):.3f} px at the median; the print {(s.X - X0)[known, 2].min():+.1f} to {(s.X - X0)[known, 2].max():+.1f} mm off flat")

    # an error that all flashes share, a wrong pose of b above all, shows in no flash by itself: only in that both together agree
    # worse than each phone does with itself
    worse, e = {}, np.minimum(np.linalg.norm(s.errors(), axis=1), GOOD)
    for i, eye_ in enumerate(EYES):
        k = s.eye == i
        q = Together(s.fi, s.eye, s.pi, s.uv, s.R, s.T, s.lens, s.r, s.t, s.X, X0).solve(k, free="lens board", rounds=6, near=True)
        worse[eye_] = [float(np.sqrt((x[k] ** 2).mean())) for x in (e, np.minimum(np.linalg.norm(q.errors(), axis=1), GOOD))]
    log("  " + ", ".join(f"phone {x}: {a:.3f} px together, {b:.3f} by itself" for x, (a, b) in worse.items()))

    # how well it is known: what it would be with each eighth of the film left out. What all of the film shares does not show in
    # that: on two rendered films the truth lay two to three such spreads away in the turn, one to two in the shift
    eighth = np.arange(len(fit)) * 8 // len(fit)
    rest = s.without_each(eighth[s.fi])
    var = SHARED**2 * 7 / 8 * ((rest - rest.mean(0)) ** 2).sum(0)
    sure = float(np.degrees(np.sqrt(var[:3].sum()))), float(np.sqrt(var[3:].sum()))

    # and whether it stayed so: what each eighth says alone, begun anew from its own pairs, the lenses and the board held
    eighths, at = [], {k: i for i, k in enumerate(both)}
    for k in range(8):
        own = [i for i in fit[eighth == k] if flashes[i] in at]
        own = own[:: -(-len(own) // 40) or 1]
        if len(own) < 12:
            continue
        mine = [at[flashes[i]] for i in own]
        q = whole.part(np.array(own))
        q.lens, q.X, (q.r, q.t) = s.lens, s.X, middle(turns[mine], shifts[mine])
        q.solve(free="place", rounds=14)
        eighths.append(np.r_[np.degrees(vector(q.r @ s.r.T)), q.t - s.t])
    eighths = np.array(eighths)

    s.R, s.T, s.X, size = charuco.laid(s.R, s.T, s.X, X0, known)
    s.t = size * s.t
    s.X[~known] = np.nan
    whole.lens, whole.r, whole.t, whole.X = s.lens, s.r, s.t, np.where(np.isnan(s.X), X0, s.X)
    whole.solve(known[whole.pi], free="", rounds=12)
    e = np.linalg.norm(whole.errors(), axis=1)
    kept = back[whole.fi] & known[whole.pi]
    held_out = float(np.sqrt((np.minimum(e[kept], GOOD) ** 2).mean()))
    ok = known[whole.pi] & (e < GOOD)
    per = np.bincount(whole.fi[ok], minlength=len(flashes))
    whole.good = per >= 12
    whole.rms = {n: float(np.sqrt((e[ok & (whole.eye == i)] ** 2).mean())) for i, n in enumerate(EYES)}
    log(f"  b is {np.linalg.norm(s.t):.2f} mm from a, turned {np.degrees(np.linalg.norm(vector(s.r))):.2f} deg; sure to {sure[0]:.4f} deg, {sure[1]:.3f} mm; {held_out:.3f} px on {int(back.sum())} flashes kept back; size x {size:.5f}")
    return whole, dict(sure=sure, views=int(twice.sum()), held_out_px=held_out, worse=worse), s.X, eighths


# ── the laser ──


def sheet(P, step, start=None):
    """The plane n x = d through points of which one pixel of the line is worth `step` mm across it: (n, d, errors in mm)."""
    if start is None:
        o = np.median(P, 0)
        n = np.linalg.svd(P[:: max(1, len(P) // 20000)] - o, full_matrices=False)[2][2]
        d = float(n @ o)
    else:
        n, d = start
    for i in range(30):
        e = (P @ n - d) / step
        w = 1 / (1 + (e / max(0.6, 1.5 * np.median(np.abs(e)))) ** 2) ** 2 / step**2
        u = np.linalg.svd(n[None])[2][1:]
        A = np.c_[P @ u.T, -np.ones(len(P))]
        x = np.linalg.solve((A * w[:, None]).T @ A, -(A * w[:, None]).T @ (P @ n - d))
        n, d = n + x[:2] @ u, d + x[2]
        n, d = n / np.linalg.norm(n), d / np.linalg.norm(n)
        if np.abs(x).max() < 1e-9:
            break
    return n, float(d), P @ n - d


def light(lines, whole, X, board, stands, log):
    """The laser's plane in a's camera. `lines`: [(place among whole's flashes, eye, along, across)]."""
    known = ~np.isnan(X).any(1)
    height = RBFInterpolator(X[known, :2], X[known, 2], kernel="thin_plate_spline", smoothing=0.5)
    (w, h), grid = board.size, 5.0
    gx, gy = np.arange(0, w + grid, grid), np.arange(0, h + grid, grid)
    table = height(np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)).reshape(len(gx), len(gy)).astype(np.float32)
    z_at = lambda x, y: cv2.remap(table, (y / grid).astype(np.float32)[:, None], (x / grid).astype(np.float32)[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0].astype(float)  # noqa: E731
    P, step, who, when = [], [], [], []
    for i, e, along, across in lines:
        if not whole.good[i] or len(along) < 20:
            continue
        R, T = whole.R[i], whole.T[i]
        if e:
            R, T = whole.r.T @ R, whole.r.T @ (T - whole.t)
        got = []
        for more in (0.0, 1.0):
            a = across + more
            ray = rays(np.stack([a, along] if stands[EYES[e]] else [along, a], 1).astype(float), whole.lens[e], 15)
            C, v = -R.T @ T, ray @ R
            s = -C[2] / v[:, 2]
            for _ in range(3):
                Q = C + s[:, None] * v
                s = (z_at(Q[:, 0], Q[:, 1]) - C[2]) / v[:, 2]
            got.append((C + s[:, None] * v, s[:, None] * ray))
        on, at = got[0]
        ok = (on[:, 0] > 4) & (on[:, 0] < w - 4) & (on[:, 1] > 4) & (on[:, 1] < h - 4) & (at[:, 2] > 80) & (at[:, 2] < 1200)
        a, b = ((x @ whole.r.T + whole.t if e else x)[ok] for x in (at, got[1][1]))
        P.append(a), step.append(b - a), who.append(np.full(ok.sum(), e)), when.append(np.full(ok.sum(), i))
    if not P:
        return None
    P, step, who, when = (np.concatenate(x) for x in (P, step, who, when))
    some = np.s_[:: -(-len(P) // 60000)]
    P, step, who, when = P[some], step[some], who[some], when[some]
    one = lambda k, start=None: _sheet(P[k], step[k], start)  # noqa: E731
    counts = [int((who == e).sum()) for e in (0, 1)]
    if min(counts) < 1500:
        return dict(counts=counts)
    n, d, off = one(np.ones(len(P), bool))
    ok = np.abs(off) < 3 * 1.4826 * np.median(np.abs(off)) + 0.05
    each = [one(who == e, (n, d))[:2] for e in (0, 1)]
    at = np.median(P[ok], 0)  # in the middle of where the line was drawn: there the turn between two planes does not count as a gap
    gap = float(each[0][0] @ at - each[0][1] - (each[1][0] @ at - each[1][1]))
    turn = float(np.degrees(np.arccos(np.clip(each[0][0] @ each[1][0], -1, 1))))
    # each tenth of the drawing left out in turn
    tenth, rest = np.searchsorted(np.unique(when), when) * 10 // len(np.unique(when)), []
    for k in range(10):
        m, f, _ = one(tenth != k, (n, d))
        rest.append([np.degrees(np.arccos(np.clip(m @ n, -1, 1))), m @ at - f - (n @ at - d)])
    sure = np.sqrt(9 / 10 * (np.array(rest) ** 2).sum(0))
    rms, deep = float(np.sqrt((off[ok] ** 2).mean())), np.percentile(P[ok, 2], [3, 97])
    log(f"  {len(P)} places on {len(np.unique(when))} flashes, {deep[0]:.0f} to {deep[1]:.0f} mm away: {rms:.3f} mm; sure to {sure[0]:.4f} deg, {abs(sure[1]):.3f} mm; the two phones' own planes are {turn:.3f} deg, {gap:+.3f} mm apart")
    if d < 0:
        n, d = -n, -d
    return dict(plane=(n, d), rms_mm=rms, points=int(ok.sum()), apart=(turn, abs(gap)), sure=sure, deep=float(deep[1] - deep[0]), agree=float(ok.mean()), counts=counts)


def _sheet(P, move, start):
    """`move`: where the point goes when the line moves by a pixel: its part across the plane is what a pixel is worth."""
    n, d, off = sheet(P, np.ones(len(P)), start)
    return sheet(P, np.maximum(np.abs(move @ n), 0.02), (n, d))


# ── all of it ──


def calibrate(captures, out=None, log=print, workers=WORKERS):
    """pair.json as a dict, from one pair capture or several of one go; `out`: the folder that gets all the files."""
    began = time.monotonic()
    captures = [captures] if isinstance(captures, (str, Path)) else list(captures)

    def step(k):
        log(f"step {k} of {len(STEPS)}: {STEPS[k - 1]}")

    pairs = [Pair(c) for c in captures]
    board = pairs[0].eyes["a"].board or pairs[0].eyes["b"].board
    for e in EYES:
        if not any(p.lit[e] for p in pairs):
            raise NotGood(f"No picture of phone {e} was lit by a flash it knows. Does phone {e} stream, and do the LEDs reach what it sees?")
    if board is None:
        raise NotGood("The film does not say which board was used: it has no engine.jsonl with the scan's settings.")
    step(1)
    found, stands = look(pairs, log, workers)
    for e in EYES:
        n = sum(len(v) for (k, x), v in found.items() if x == e)
        m = sum(c is not None and len(c[0]) >= 12 for (k, x), v in found.items() if x == e for c, _ in v.values())
        log(f"  phone {e}: the board in {m} of {n} pictures")
        if m < 0.3 * n or m < 150:
            raise NotGood(f"Phone {e} saw the board in only {m} of {n} pictures. Keep the board in both phones' view, with the lights off and the LEDs on it.")

    step(2)
    X0 = board.drawn()
    # a lens comes from one film: the one in which both phones saw the most of the board alone. That of the laser may be longer
    def shown(k, bare):
        return min(sum(c is not None and len(c[0]) >= 12 and not (bare and pairs[k].eyes[e].metas[ts].get("laser")) for ts, (c, _) in found[k, e].items()) for e in EYES)

    best = max(range(len(pairs)), key=lambda k: (shown(k, True), shown(k, False)))
    if len(pairs) > 1:
        log(f"  the lenses from {pairs[best].folder.name}: the board alone in {shown(best, True)} of its pictures")
    phones = alone(pairs[best], {e: found[best, e] for e in EYES}, log)

    step(3)
    seen = {}
    for (k, e), v in found.items():
        for ts, (c, _) in v.items():
            if c is not None:
                seen.setdefault((k, pairs[k].n[e][ts]), {})[e] = c
    shape = np.array([p["shape"] for p in phones.values()])
    X = np.where(np.isnan(shape).all(0), X0, np.nan_to_num(np.nansum(shape, 0) / np.maximum((~np.isnan(shape)).sum(0), 1)))
    views = Views(seen, phones, X0)
    # before anything is solved with them: are the pictures taken for one moment's of one moment?
    phones["a"]["turn"], phones["b"]["turn"] = np.eye(3), views.r
    ms = ticks(pairs[best], phones)
    if ms is None:
        log("  the clocks: the phones turned too little for the gyroscopes to say")
    else:
        log(f"  the clocks: the gyroscopes put the two phones {ms:+.2f} ms from where the flashes do")
        if abs(ms) > 12:
            raise NotGood("The two phones' pictures are not of the same moments: their gyroscopes and the flashes do not agree. Start both streams again and film it anew.")
    whole, told, X, eighths = together(views, phones, X, X0, log)
    flashes = views.flashes
    turn, shift = np.linalg.norm(eighths[:, :3], axis=1), np.linalg.norm(eighths[:, 3:], axis=1)
    log("  each eighth of the film by itself: " + ", ".join(f"{a:.3f} deg {b:.2f} mm" for a, b in zip(turn, shift)))
    if turn.max() > 0.12 or shift.max() > 0.8:
        raise NotGood(f"The phones moved against each other during the film, by {turn.max():.2f} degrees and {shift.max():.1f} mm. Tighten both clamps and the mount's hinges, and film it again.")
    for e, (joint, own) in told["worse"].items():
        if joint > 1.3 * own + 0.05:
            raise NotGood(f"The two phones do not agree on where the board is: phone {e} is {joint:.2f} px off together with the other, {own:.2f} px by itself. Did the board or a phone move during the film? Film it again.")
    if told["held_out_px"] > 0.6 or told["sure"][0] > 0.1 or told["sure"][1] > 0.8:
        raise NotGood(f"Where the phones are to each other is not known well enough: to {told['sure'][0]:.2f} degrees and {told['sure'][1]:.1f} mm, {told['held_out_px']:.2f} px off. Film the board again, longer, from more sides and nearer.")

    step(4)
    place = {k: i for i, k in enumerate(flashes)}
    lines = [(place[k, pairs[k].n[e][ts]], EYES.index(e), *line) for (k, e), v in found.items() for ts, (_, line) in v.items() if line is not None and (k, pairs[k].n[e][ts]) in place]
    got = light(lines, whole, X, board, stands, log) if lines else None
    for i, e in enumerate(EYES):
        if got is None or got["counts"][i] < 1500:
            raise NotGood(f"Phone {e} hardly saw the laser's line on the board. Is the laser on, and does the line cross the middle of both pictures? Draw it over the bare board for half a minute.")
    if got["deep"] < 60:
        raise NotGood(f"The laser's line was drawn at nearly one distance, within {got['deep']:.0f} mm. Draw it over the board from near and from far, tilted and turned.")
    if got["agree"] < 0.6 or got["rms_mm"] > 1.0:
        raise NotGood(f"The laser's lines do not lie in one plane: {got['rms_mm']:.1f} mm off. Does the laser sit firmly on the mount, and was the board bare?")
    if got["apart"][0] > 0.3 or got["apart"][1] > 0.6:
        raise NotGood(f"The two phones see the laser's plane in two places, {got['apart'][0]:.2f} degrees and {got['apart'][1]:.1f} mm apart. Does the laser sit firmly on the mount? Film the line again.")

    step(5)
    for i, e in enumerate(EYES):
        phones[e] |= dict(lens=whole.lens[i], corners=X, rms_px=whole.rms[e])
        log(f"  phone {e}: f {whole.lens[i][0]:.1f}, {whole.rms[e]:.3f} px")
    files = two_files(phones, board, (whole.r, whole.t), got["plane"], made_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), film=pairs[0].folder.name, sure=told["sure"], rms_mm=got["rms_mm"], points=got["points"],
                      apart=got["apart"], views=told["views"], held_out_px=told["held_out_px"])
    if out is not None:
        write(out, files)
    log(f"done in {time.monotonic() - began:.0f} s")
    return files["pair.json"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("captures", nargs="+")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=WORKERS, help="films' files looked through at once")
    a = p.parse_args()
    try:
        calibrate(a.captures, a.out, log=lambda s: print(s, flush=True), workers=a.workers)
    except NotGood as e:
        print(e, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
