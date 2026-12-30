"""The scans on this PC for the guide's start screen, and a mesh of ../postscan as its page takes one."""

import json
import os
import struct
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shared import ply  # noqa: E402
from shared.film import objects, records  # noqa: E402

BEST = ("scan_adjusted", "scan_adjusted_laser", "scan")      # of a scan's clouds the one to show, where it is there


BEST_OF_TWO = "scan_adjusted_laser", "scan_adjusted", "scan"      # where two phones scan, the plane of light fitted too is what makes it right: docs/TWO_PHONES.md, "The plane of light"


def is_joint(session):
    """Whether a scan's folder holds what two phones gave together."""
    return Path(session).parent.parent.name == "joint"


def cloud_of(session):
    """The best cloud of a scan's folder, or None."""
    return next((f for n in (BEST_OF_TWO if is_joint(session) else BEST) if (f := Path(session) / f"{n}.ply").is_file()), None)


def fit_of(session):
    """What the fit says of itself in a scan's folder, of that one its cloud is from; {} where there is none."""
    f = Path(session) / "adjust.json"
    j = json.loads(f.read_text(encoding="utf8")) if f.exists() else {}
    return (j.get("adjusted_laser" if is_joint(session) and (cloud_of(session) or f).stem == "scan_adjusted_laser" else "adjusted") or {}).get("fit") or {}


def size(P):
    """What a cloud measures, mm, a few stray points aside."""
    return (np.quantile(P, 0.995, 0) - np.quantile(P, 0.005, 0)).tolist()


def is_pair(capture):
    """Whether it is what two phones left of a scan (docs/TWO_PHONES.md): a capture of each in it, and what both gave together."""
    return (Path(capture) / "pair.json").is_file()


def is_room(folder):
    """Whether it is what the scan tool (../../scantool) left of a walk."""
    return all((Path(folder) / n).is_file() for n in ("room.json", "room.bin"))


class Shelf:
    """The captures in the folders under `root` that have a scan's cloud and the rooms of the scan tool, the newest first. What is known of them, their names among
    it, and a small picture of each are kept in `root`/.guide."""

    def __init__(self, root):
        self.root, self.keep = Path(root), Path(root) / ".guide"
        self.lock, self.going, self.rows = threading.Lock(), threading.Lock(), []
        try:
            self.known = dict(json.loads((self.keep / "scans.json").read_text(encoding="utf8")))
        except (OSError, ValueError, TypeError):
            self.known = {}

    def capture(self, name):
        """The folder of the capture with this name, only of one that is listed."""
        return next((Path(r["folder"]) for r in self.rows if r["id"] == name), None)

    def session(self, capture):
        """The newest scan with a cloud of a capture. Of two phones what both gave; where they were not joined, what one of them has."""
        for at in [Path(capture) / x for x in ("joint", "a.engine", "b.engine")] if is_pair(capture) else [Path(f"{capture}.engine")]:
            s = next((s for s in sorted((at / "sessions").glob("*"), key=lambda s: s.stat().st_mtime, reverse=True) if cloud_of(s)), None)
            if s:
                return s

    def _numbers(self, capture, session):
        """(size, points) of the scan and the time of the file they are from: the model's report where there is one, else the cloud."""
        report = Path(f"{capture}.post") / "report.json"
        if report.is_file():
            r = json.loads(report.read_text(encoding="utf8"))
            if "mesh" in r and "surface" in r:
                return r["mesh"]["size_mm"], r["surface"]["points"], report
        P = ply.read(cloud_of(session))
        return (size(P) if len(P) else None), len(P), cloud_of(session)

    def look(self):
        """Goes over the folders once more. Some seconds the first time, for what is not known yet."""
        with self.going:
            self._look()

    def _look(self):
        rows = []
        for f in (*self.root.glob("*/*/capture.json"), *self.root.glob("*/*/pair.json")):
            capture = f.parent
            try:
                session = self.session(capture)
                if session is None:
                    continue
                with self.lock:
                    k = self.known.setdefault(capture.name, {})
                report = Path(f"{capture}.post") / "report.json"
                stamp = (report if report.is_file() else cloud_of(session)).stat().st_mtime
                if k.get("stamp") != stamp:
                    s, n, _ = self._numbers(capture, session)
                    with self.lock:
                        k.update(stamp=stamp, size=s, points=n)
                when = datetime.fromisoformat(json.loads(f.read_text(encoding="utf8"))["started_utc"].replace("Z", "+00:00")).astimezone()
                row = {"id": capture.name, "folder": str(capture), "name": k.get("name") or "Scan", "when": when.isoformat(timespec="minutes"), "size": k["size"], "points": k["points"],
                       "mode": k.get("mode"), "model": (Path(f"{capture}.post") / "model.glb").is_file(), "picture": self._picture(capture, session)}
                if is_pair(capture):
                    row["phones"] = 2
            except Exception as e:  # noqa: BLE001  whatever one folder holds, the others are listed
                print(f"! {capture}: left out of the list, {e!r}", flush=True)
                continue
            rows.append(row)
        for f in self.root.glob("*/room-*/room.json"):
            try:
                if is_room(f.parent):
                    rows.append(self._room(f.parent))
            except Exception as e:  # noqa: BLE001
                print(f"! {f.parent}: left out of the list, {e!r}", flush=True)
        with self.lock:
            for r in rows:      # a name may have been given meanwhile
                r.update(name=self.known[r["id"]].get("name") or r["name"], mode=self.known[r["id"]].get("mode"))
            self.rows = sorted(rows, key=lambda r: r["when"], reverse=True)
        self._save()

    def _room(self, folder):
        r = json.loads((folder / "room.json").read_text(encoding="utf8"))
        with self.lock:
            self.known.setdefault(folder.name, {})["mode"] = "tool"
        to = self.keep / f"{folder.name}.jpg"
        if not to.is_file() and (folder / "room.jpg").is_file():
            self.keep.mkdir(parents=True, exist_ok=True)
            to.write_bytes((folder / "room.jpg").read_bytes())
        return {"id": folder.name, "folder": str(folder), "name": "Room", "when": datetime.fromtimestamp((folder / "room.json").stat().st_mtime).astimezone().isoformat(timespec="minutes"), "size": r.get("size_mm"), "points": r["points"],
                "mode": "tool", "no_board": bool(r.get("no_board")), "model": False, "picture": to.is_file()}

    def _picture(self, capture, session):
        """Whether there is a small picture of it; it is taken from the film once."""
        to = self.keep / f"{capture.name}.jpg"
        if to.is_file():
            return True
        pair = is_pair(capture)          # the left one's film then
        film, at = self._moment(capture / "a" if pair else capture, capture / "a.engine/sessions" / session.name if pair else session)
        if film is None:
            return False
        film = cv2.VideoCapture(str(film))
        for _ in range(at + 1):
            film.grab()
        ok, im = film.retrieve()
        film.release()
        self.keep.mkdir(exist_ok=True)
        if not ok or im is None:
            return False
        im = cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA)
        if pair:                         # the phones stand on the mount: as the person saw it, not as the sensor has it
            q = json.loads((capture / "a/capture.json").read_text(encoding="utf8")).get("camera") or {}
            im = np.rot90(im, -round((90 if q.get("sensor_orientation") is None else q["sensor_orientation"]) / 90)).copy()
        return cv2.imwrite(str(to), im)

    @staticmethod
    def _moment(capture, session):
        """(a file of the film, a frame's number in it) from the middle of the scan, one the engine took points from where it says so."""
        films = sorted(capture.glob("video_*.mp4"))
        try:
            took = [r["ts_ns"] for r in objects(session / "frames.jsonl") if r.get("verdict") == "accept"]
            ts = took[len(took) // 2]
            for f in films:
                rows = [r.get("ts_ns") for r in records(f)]
                if ts in rows:
                    return f, rows.index(ts)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):      # no such file, or an odd one: any frame will do
            pass
        return (films[len(films) // 2], 15) if films else (None, 0)

    def picture(self, name):
        """The small picture's bytes of a scan that is listed."""
        f = self.keep / f"{name}.jpg"
        return f.read_bytes() if self.capture(name) and f.is_file() else None

    def note(self, scan, **what):
        """Something to be known of a scan from now on: its `name`, the `mode` it was made in."""
        with self.lock:
            self.known.setdefault(scan, {}).update(what)
            for r in self.rows:
                if r["id"] == scan:
                    r.update(what)
        self._save()

    def _save(self):
        with self.lock:
            self.keep.mkdir(parents=True, exist_ok=True)
            f = self.keep / "scans.json"
            f.with_suffix(".new").write_text(json.dumps(self.known, indent=1, ensure_ascii=False), encoding="utf8")
            os.replace(f.with_suffix(".new"), f)


# ── a mesh for the page ──


def glb(path):
    """(places mm with z up, uv, triangles, the picture's bytes) of a .glb with one mesh, as ../postscan has Blender write it."""
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, body = json.loads(b[20:20 + n]), b[28 + n:]

    def numbers(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        w = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        return np.frombuffer(body, {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]], a["count"] * w, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, w)

    p = j["meshes"][0]["primitives"][0]
    P, uv = numbers(p["attributes"]["POSITION"]) * 1000, numbers(p["attributes"]["TEXCOORD_0"])
    v = j["bufferViews"][j["images"][0]["bufferView"]]
    return np.c_[P[:, 0], -P[:, 2], P[:, 1]], uv, numbers(p["indices"]).reshape(-1, 3), body[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]


def _same(P, V):
    """For every place in P the number of the same place in V, -1 where there is none."""
    def key(X):
        k = np.round(X * 50).astype(np.int64) + 2**20
        return k[:, 0] << 42 | k[:, 1] << 21 | k[:, 2]
    a, b = key(P), key(V)
    o = np.argsort(b)
    i = o[np.searchsorted(b, a, sorter=o).clip(0, len(b) - 1)]
    return np.where(b[i] == a, i, -1)


def packed(V, F, lack, uv=None, picture=b""):
    """A line of JSON with how much there is, then: places (<f4, 3 each), `lack` (a byte each), uv (<f4, 2 each), triangles (<u4), a picture."""
    head = {"v": len(V), "f": len(F), "uv": uv is not None, "picture": len(picture)}
    return b"".join([json.dumps(head).encode(), b"\n", V.astype("<f4").tobytes(), lack.astype("u1").tobytes(), b"" if uv is None else uv.astype("<f4").tobytes(), F.astype("<u4").tobytes(), picture])


def solid(folder):
    """The mesh that ../postscan left in `folder`, in the board's frame, with its colours where it has them; what the laser did not reach
    is marked, the underside aside."""
    folder = Path(folder)
    f = next(f for n in ("final.npz", "mesh.npz") if (f := folder / "work" / n).is_file())
    z = np.load(f)
    V, F, R, o = z["V"], z["F"], z["R"], z["o"]
    lack, uv, picture = z["guessed"].astype(bool) & (V[:, 2] > 0.9), None, b""
    if (folder / "model.glb").is_file():
        P, uv, F, picture = glb(folder / "model.glb")
        i = _same(P, V)
        V, lack = P, lack[i] & (i >= 0)
    return packed(V @ R + o, F, lack, uv, picture)


def places(folder):
    """Where to stand for what is missing, the best first: `at` in the board's frame, `cm2` it shows, `up` deg, `high` over the table
    and `far` from the thing, mm. And the report they are from."""
    folder = Path(folder)
    r = json.loads((folder / "report.json").read_text(encoding="utf8"))
    z = np.load(next(f for n in ("final.npz", "mesh.npz") if (f := folder / "work" / n).is_file()))
    return [{"at": (np.array(s["place_mm"], float) @ z["R"] + z["o"]).tolist(), "cm2": s["shows_cm2"], "up": s["up_deg"], "high": s["place_mm"][2], "far": float(np.linalg.norm(s["place_mm"]))} for s in r["gaps"]["stand"]], r
