"""A capture (docs/CAPTURE.md) as these tools read it: the frames the flash lit while the scan ran."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import camera  # noqa: F401  (it puts research/ on the path)
import pair
import without
from shared.film import Film, pictures, records

WORKERS = max(1, (os.cpu_count() or 4) - 4)


class Capture:
    """`folders`: a capture, one phone's or a pair's (../../docs/TWO_PHONES.md), or several that go on with each other: the board,
    and the thing on it, lay still between them. `seconds`: (from, to) in the film of the only one, instead of the time between the
    scan's start and stop. `most`: frames taken, evenly out of all; at 30 a second neighbours show nearly the same. `told`: the log
    of the tracker that went on without the board (default: each live run's own, where there is one).

    Of each frame: film, chunk, index; ts, ns, of a pair on a's clock; own, ns on its own camera's; laser; phone, 0 or 1 of a pair;
    flash: frames with the same number were lit by the same one. Of each phone: lens (9 numbers), sizes, planes, the laser's in its
    own frame or None. rig: pair.Rig as calibrated, or None."""

    def __init__(self, folders, seconds=None, most=4000, told=None):
        folders = [Path(f) for f in ([folders] if isinstance(folders, (str, Path)) else folders)]
        if len(folders) > 1 and (seconds or told):
            raise SystemExit("--seconds and --poses are of one capture")
        self.folder = folders[0]
        parts = [p for f in folders for p in _parts(f)]
        if told and len(parts) > 1:
            raise SystemExit("--poses is of one phone's capture: of a pair each tracker's own log is taken")
        got = [_lit(p.film, seconds) for p in parts]
        dark = [p for p, r in zip(parts, got) if not r]
        if len(dark) == len(got):
            raise SystemExit(f"{dark[0].folder}: no frame lit by the flash in the scan. These tools need the strobe: "
                             "in steady light the rows are seen at different moments, which they do not correct")
        for p in dark:
            print(f"! {p.name}: no frame lit by the flash, left out", flush=True)
        parts, got = [p for p, r in zip(parts, got) if r], [r for r in got if r]
        self.folders = [p.folder for p in parts]
        self.folder = self.folders[0]
        self._calibrations(parts)
        rows, numbers = [], {}
        for n, (p, r) in enumerate(zip(parts, got)):
            when, flash = p.moments([x[2] for x in r])
            rows += [(n, c, i, t, laser, own, p.phone, numbers.setdefault(k, len(numbers))) for (c, i, own, laser), t, k in zip(r, when, flash)]
        rows = np.array(sorted(rows, key=lambda x: (x[3], x[6])), np.int64)
        step = -(-len(rows) // most)
        step += step > 1 and step % 2 == 0  # odd: with the laser in every second frame an even one would take only those, or none
        _, at, by = np.unique(rows[:, 7], return_index=True, return_inverse=True)
        rows = rows[np.argsort(np.argsort(at))[by.ravel()] % step == 0]  # what one flash lit stays together
        self.film, self.chunk, self.index, self.ts, self.laser, self.own, self.phone, self.flash = *rows[:, :4].T, rows[:, 4] > 0, *rows[:, 5:].T
        logs = [(t, p.phone) for p in parts if (t := without.find(p.folder, told))]
        self.told, self.told_by = [t for t, _ in logs], [k for _, k in logs]
        # what the results stand on: another part of the film, or other frames of it, is another scan
        self.what = [*(p.name for p in parts), len(rows), int(rows[0, 3]), int(rows[-1, 3]), *(p.stat().st_size for p in self.told), *(self.rig.t.round(4).tolist() if self.rig else [])]
        self.board = parts[0].film.board
        self.colour = parts[0].film.config.get("laser", {}).get("color", "green")

    def _calibrations(self, parts):
        """One lens a phone, one place of the two to each other: with others the films do not go on with each other."""
        pairs = [p for p in parts if p.pair]
        lenses, told = {}, [p.pair["rig"] for p in pairs if p.pair.get("rig")]
        for p in [*pairs, *(p for p in parts if not p.pair)]:
            k = _lens(p.film)
            if pairs and not p.pair:  # one of the two went on alone
                p.phone = next((i for i, o in lenses.items() if _same_lens(o, k)), 0)
            if not _same_lens(lenses.setdefault(p.phone, k), k):
                raise SystemExit(f"{p.folder}: the camera was calibrated anew since {self.folder.name}, the two do not go on with each other")
        if any(r["b_in_a"] != told[0]["b_in_a"] for r in told):
            raise SystemExit("the two phones were calibrated to each other anew between these scans: they do not go on with each other")
        for i, k in lenses.items():
            whose = told and told[0].get(pair.EYES[i])
            if whose and (whose["width"] != k["width"] or abs(whose["fx"] / k["fx"] - 1) > 1e-3):
                print(f"! the place of the two phones to each other was found with another lens of phone {pair.EYES[i]}: not used", flush=True)
                told = []
        self.rig = pair.Rig.of(told[0]) if told else None
        # one of the two that gave no frame has a lens all the same, so that the numbers of the phones hold
        lenses = [lenses.get(i) or lenses[1 - i] for i in range(2 if pairs else 1)]
        self.lens = np.array([[k["fx"], k["fy"], k["cx"], k["cy"], *(k["dist"] + [0] * 5)[:5]] for k in lenses])
        self.sizes = [(int(k["width"]), int(k["height"])) for k in lenses]
        self.size = tuple(max(s) for s in zip(*self.sizes))  # what holds the picture of either
        # a folder has the calibrations as they were when the film began: the plane found within the first film is in the next
        self.planes = [next((np.r_[c["n"], c["d"]] for p in reversed(parts) if p.phone == i and (c := p.film.calibration("laser_plane.json"))), None)
                       for i in range(len(lenses))]
        if told and told[0].get("laser"):  # fitted to what both see of it
            light = np.r_[told[0]["laser"]["n"], told[0]["laser"]["d"]]
            self.planes = [self.rig.plane(i, light) for i in (0, 1)]
        self.plane0 = self.planes[0]

    def __len__(self):
        return len(self.ts)

    @property
    def board_size(self):
        """Width and height of the print, mm."""
        return self.board.size

    def flash_ms(self):
        """How long the flash of each frame was lit; nan where the log does not say."""
        out = np.full(len(self), np.nan)
        for n, folder in enumerate(self.folders):
            metas = Film(folder).metas
            for c in np.unique(self.chunk[self.film == n]):
                i = np.where((self.film == n) & (self.chunk == c))[0]
                rows = records(folder / f"video_{c:04d}.mp4")
                out[i] = [(metas.get(rows[j]["ts_ns"]) or {}).get("flash_ns") or np.nan for j in self.index[i]]
        return out / 1e6

    def each(self, work, frames=None, *args):
        """work(frame number, BGR picture, *args) for the frames asked for, chunk by chunk on all cores; the results
        in the frames' order."""
        frames = np.arange(len(self)) if frames is None else np.asarray(frames)
        where = np.stack([self.film[frames], self.chunk[frames]], 1)
        jobs = [(str(self.folders[f]), int(c), k, self.index[k], work, args) for f, c in np.unique(where, axis=0)
                for k in [frames[(where == (f, c)).all(1)]]]
        with ProcessPoolExecutor(min(WORKERS, len(jobs))) as ex:
            got = dict(x for part in ex.map(_chunk, jobs) for x in part)
        missing = [int(f) for f in frames if f not in got]
        if missing:
            raise SystemExit(f"{len(missing)} frames could not be decoded, the first is number {missing[0]}")
        return [got[int(f)] for f in frames]


class _Part:
    """A phone's film: a capture of its own, or one of the two in a pair's."""

    def __init__(self, folder, name, told=None, phone=0, lit=None):
        self.folder, self.name, self.film, self.pair, self.phone, self.lit = folder, name, Film(folder), told, phone, lit

    def moments(self, own):
        """When each frame was lit, on a's clock, and what tells its flash from all others: of a pair the two phones' frames share it."""
        lit = self.lit[self.phone] if self.pair else {}
        known = np.array([v for v in own if v in lit])
        if not len(known):
            return own, [(self.folder, v) for v in own]
        late = np.array([lit[v][1] - v for v in known.tolist()])
        return ([lit[v][1] if v in lit else v + int(late[np.abs(known - v).argmin()]) for v in own],
                [(self.folder.parent, lit[v][0]) if v in lit else (self.folder, v) for v in own])


def _parts(folder):
    told = pair.told(folder)
    if told is None:
        return [_Part(folder, folder.name)]
    lit = pair.flashes(folder)
    out = [_Part(folder / e["capture"], f"{folder.name}/{e['capture']}", told, pair.EYES.index(e["eye"]), lit) for e in told["eyes"] if (folder / e["capture"]).is_dir()]
    if not out:
        raise SystemExit(f"{folder}: a pair's capture without either phone's film")
    return out


def _same_lens(a, b):
    return all(a[n] == b[n] for n in ("fx", "fy", "cx", "cy", "dist"))


def _lens(film):
    k = film.calibration("live_intrinsics.json")
    if k is None:
        raise SystemExit(f"{film.folder}: no live_intrinsics.json in calibration: the scan was made without a calibrated camera")
    return k


def _lit(film, seconds):
    """[(chunk, frame in it, time, laser on)] of the frames the flash lit while the scan ran."""
    if not film.logged:
        raise SystemExit(f"{film.folder}: no engine.jsonl, not a capture")
    start = next((t for name, t in film.commands if name == "SCAN_START" and t), None)
    stop = next((t for name, t in reversed(film.commands) if name == "SCAN_STOP"), None)
    if seconds:
        first = next(iter(film.metas))
        start, stop = first + int(seconds[0] * 1e9), first + int(seconds[1] * 1e9)
    rows = []
    for v in filter(Path.is_file, film.videos):        # a folder may have been copied in part
        for i, f in enumerate(records(v)):
            ts = f["ts_ns"]
            m = film.metas.get(ts, {})
            if "flash_at_ns" in m and (start is None or ts >= start) and (stop is None or ts <= stop):
                rows.append((int(v.stem[6:]), i, ts, m.get("laser", False)))
    return rows


def _chunk(job):
    folder, chunk, frames, index, work, args = job
    cv2.setNumThreads(1)
    want = dict(zip(index.tolist(), frames.tolist()))
    return [(want[i], work(want[i], im, *args)) for i, _, im in pictures(Path(folder) / f"video_{chunk:04d}.mp4", lambda i, _: i in want)]
