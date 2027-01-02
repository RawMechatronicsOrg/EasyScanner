"""The steps of a post-scan in order. Each leaves its files in the output folder and what it decided in report.json, and
is not run again while its files are there."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import board
import cloud
import laser
import mesh
import without
from shared import ply


ORDER = ("fit", "poses", "surface", "mesh", "gaps", "frames", "stereo", "mesh with stereo", "gaps with stereo", "colour", "blender")


class Job:
    """The output folder, its report, and a line of log for every step."""

    def __init__(self, out, again=False):
        self.out, self.work = Path(out), Path(out) / "work"
        self.work.mkdir(parents=True, exist_ok=True)
        p = self.out / "report.json"
        self.report = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if again:
            self.forget(ORDER[0])

    def forget(self, name):
        """The step and all after it: they stood on what is about to change. Their files too, or an old picture would
        pass for one of the new model."""
        for k in ORDER[ORDER.index(name):]:
            for f in self.report.pop(k, {}).get("files", []):
                (self.out / f).unlink(missing_ok=True)
        self.save()

    def step(self, name, files, make, on=None):
        """make(report of this step), unless it is done: its files are there and it stood on the same thing (`on`)."""
        old = self.report.get(name)
        if old and old.get("on") == on and all((self.out / f).exists() for f in files):
            print(f"{name}: {old.get('seconds', 0)} s   there already", flush=True)
            return None
        self.forget(name)
        t, r = time.time(), {}
        made = make(r)
        r.update(seconds=round(time.time() - t, 1), files=files, on=on)
        self.report[name] = r
        self.save()
        print(f"{name}: {r['seconds']} s   " + ", ".join(f"{k} {_short(v)}" for k, v in r.items() if k not in ("seconds", "files", "on")), flush=True)
        return made

    def save(self):
        (self.out / "report.json").write_text(json.dumps(self.report, indent=1, ensure_ascii=False, default=_plain), encoding="utf-8")


def _plain(v):
    return v.tolist() if hasattr(v, "tolist") else str(v)


def _short(v):
    return f"{v:.3g}" if isinstance(v, float) else f"[{', '.join(map(_short, v))}]" if isinstance(v, (list, tuple)) else str(v)


def islands(P, reach):
    """A label for each point: which connected piece it is in, pieces by size."""
    pairs = cKDTree(P).query_pairs(reach, output_type="ndarray")
    n, lab = connected_components(csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P),) * 2), directed=False)
    size = np.bincount(lab)
    rank = np.empty(n, int)
    rank[np.argsort(-size)] = np.arange(n)
    return rank[lab], np.sort(size)[::-1]


def _look(n, im, layout, colour, standing, rows, phone, small):
    """Everything that is read off a frame of the film, in one go; of every `small`-th a third-size grey picture too."""
    grey = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA) if n % small == 0 else None
    return board.corners(im, layout), laser.line(im, colour, standing, rows[phone[n]]), grey


def _stack(arrays):
    """As np.stack; two phones' pictures may be of two sizes: the smaller filled up with nothing."""
    whole = tuple(max(s) for s in zip(*(a.shape for a in arrays)))
    return np.stack([a if a.shape == whole else np.pad(a, [(0, n - m) for n, m in zip(whole, a.shape)]) for a in arrays])


def make_cloud(cap, job, fine=True):
    """Poses, line, sheet, object, surface. `fine`: the full cloud; otherwise the quick one the map of gaps needs."""
    w = job.work
    standing, rows = laser.where(cap)
    job.report["board_mm"] = list(cap.board_size)

    def pictures(r):
        few = max(1, len(cap) // 300)
        few += len(cap.lens) > 1 and few % 2 == 0  # odd: a pair's frames come in turns, and an even one would take one phone's
        got = cap.each(_look, None, cap.board, cap.colour, standing, rows, cap.phone, few)
        logs = [[f for f, k in zip(cap.told, cap.told_by) if k == phone] for phone in range(len(cap.lens))]
        poses = board.solve(cap, [g[0] for g in got], r, [f and without.Told(f, cap.board_size[1]) for f in logs])
        poses.save(w / "poses.npz")
        found = laser.Stripes(*(_stack([got[f][1][i] for f in poses.frame]) for i in range(4)), standing)
        found.strength[~cap.laser[poses.frame]] = 0  # the laser was off: whatever looks like it is not
        found.save(w / "stripes.npz")
        i = [k for k, f in enumerate(poses.frame) if got[f][2] is not None]
        np.savez(w / "small.npz", pose=i, picture=_stack([got[poses.frame[k]][2] for k in i]))

    job.step("poses", ["work/poses.npz", "work/stripes.npz", "work/small.npz"], pictures, cap.what)
    poses, stripes = board.Poses.load(w / "poses.npz"), laser.Stripes.load(w / "stripes.npz")
    seconds = (cap.ts[poses.frame] - cap.ts[0]) / 1e9
    height = laser.paper_grid(poses.paper(), cap.board_size)

    def surface(r):
        sheet = laser.fit_sheet(cap, poses, stripes, height, r)
        line = laser.Line(poses, stripes, sheet)
        ground = cloud.find_object(line.points(), seconds[line.k], height, cap.board_size, r)
        sheet = line.sheet = laser.fit_sheet(cap, poses, stripes, height, r, ground, sheet)
        io = cloud.agree(line, ground, r, rounds=5 if fine else 2)
        size, wide = _scale(line.points(part=io), ground)
        if not fine:
            size, wide = max(size, 0.9), max(wide, 0.7)
        r.update(averaged_over_mm=round(wide, 2))
        got = [_surface(line, io, ground, size, wide)]
        if fine:  # weak light too, but only where the strong has nothing
            weak = laser.Line(poses, stripes, sheet, strong=7)
            weak.shift, weak.slope = line.shift, line.slope
            Q = weak.points()
            i = np.where(ground.inside(Q) & (ground.over(np.nan_to_num(Q)) > -3))[0]
            got.append(_surface(weak, i, ground, size, wide))
            new = cKDTree(got[0][0]).query(got[1][0])[0] > 1.0
            got[1] = [a[new] for a in got[1]]
        c, n, count, spread = (np.concatenate([g[k] for g in got]) for k in range(4))
        lab, many = islands(c, 3.6 * size)
        ok = many[lab] >= max(60, 0.004 * len(c))
        c, n, count, spread = c[ok], n[ok], count[ok], spread[ok]
        if len(c) < 500:
            raise SystemExit("too few laser points on the object for a surface")
        c, n = cloud.smooth(c, n, count)
        raw = line.points(part=io)
        fin = np.isfinite(raw).all(1)
        r.update(raw_points=int(fin.sum()), points=len(c), spread_mm=float(np.median(spread)))
        np.savez(w / "surface.npz", P=c, n=n, count=count, spread=spread, raw=raw[fin].astype(np.float32), eye=poses.C[line.k[io]][fin].astype(np.float32),
                 raw_frame=line.k[io][fin], sheet=sheet.p, standing=sheet.standing, shift=line.shift, slope=line.slope, mask=ground.mask, origin=ground.origin)
        ply.write(job.out / "cloud.ply", c)

    job.step("surface", ["work/surface.npz", "cloud.ply"], surface, fine)
    s = dict(np.load(w / "surface.npz"))
    return poses, stripes, s, cloud.Ground(s["mask"], s["origin"], height)


def make_mesh(job, s, ground, faces=None):
    job.step("mesh", ["work/mesh.npz"], lambda r: mesh.build(s, ground, r, faces=faces).save(job.work / "mesh.npz"), faces)
    return mesh.Mesh.load(job.work / "mesh.npz")


def make_model(cap, job, poses, stripes, s, ground, M, full=False, fill=False, curve=None, weigh=False):
    """The mesh's colour, the .blend and the .glb; `full`: stereo first, and the mesh again with it; `fill`: the same, but only
    where the laser did not reach, which is quick; `curve`: the camera's, a file, of a pair both cameras' (default: each capture's
    own calibration, else found in the film where its flashes differ); `weigh`: colours by how well each pixel was lit, asked for
    also where every flash was as long as the next. -> the final mesh"""
    import curve as curve_
    import exposure
    import gaps
    import texture
    from views import Views, prepare
    w = job.work
    job.step("frames", ["work/views.npz", "work/pictures.npy", "work/masked.npy"], lambda r: prepare(cap, poses, stripes, M, w, r))
    V = Views.load(w)
    if full or fill:
        only = None if full else M.unseen & ~M.under

        def second(r):
            import stereo
            P, n = stereo.run(V, M, (M.object_frame(s["P"]), s["n"] @ M.R.T, s["count"]), texture.card(), r, only)
            np.savez(w / "stereo.npz", P=P @ M.R + M.o, n=n @ M.R)  # the board's frame
        job.step("stereo", ["work/stereo.npz"], second, None if full else "where the laser did not reach")

        def again(r):
            e = np.load(w / "stereo.npz")
            P, n = e["P"], e["n"]
            if len(P):
                # it is three times as rough as the laser: only well away from it, and only whole patches
                ok = (cKDTree(s["P"]).query(P)[0] > 2.5) & (ground.over(P) > 2)
                P, n = P[ok], n[ok]
            if len(P):
                lab, many = islands(P, 1.4)
                ok = many[lab] >= 60
                P, n = P[ok], n[ok]
            (mesh.build(s, ground, r, (P, n)) if len(P) else M).save(w / "mesh with stereo.npz")
            if not len(P):
                r.update(job.report["mesh"], points_added=0)
        job.step("mesh with stereo", ["work/mesh with stereo.npz"], again)
        first, M = M, mesh.Mesh.load(w / "mesh with stereo.npz")
        # the frames stand in the first mesh's frame: brought to the new one
        V.R, V.t = M.poses(V.R @ first.R, V.t - V.R @ (first.R @ first.o))
        gaps.make(job, M, poses, cap, ground.height, "gaps with stereo")

    def colour(r):
        dv = texture.card()
        uv = texture.unwrap(M)
        ms = cap.flash_ms()[V.frame]
        several, ends = exposure.Exposure(ms).several, [exposure.film_ends(cap, k) for k in range(len(curves))]
        bends, told = [c and exposure.Curve.load(c) for c in curves], [{} for _ in curves]  # each camera's
        for k, c in enumerate(told):
            if several and not bends[k]:  # then the film itself tells it
                try:
                    bends[k] = curve_.find(cap, c, k)
                except ValueError as e:
                    c["not_found"] = str(e)
            if not bends[k] and (several or weigh):  # else all is as it was before there was any of this
                bends[k] = exposure.Curve(ends=ends[k])
        if any(told):
            r["camera_curve"] = told if len(told) > 1 else told[0]
        V.exposure = exposure.Exposure(ms, [bends[k] for k in V.phone], weigh or None)
        r.update(V.exposure.report(V.pictures, [ends[k] for k in V.phone]))
        lamps = texture.find_lamps(cap, V, M, ground.height, r)
        light = [(lamps[k][0].lit(x), lamps[k][1]) for k, x in zip(V.phone, V.exposure.ms)]
        b = texture.Baker(M, uv, 2048, V, light, dv)
        texture.match(b, r)
        lamps = [next((light[i] for i in np.where(V.phone == k)[0]), a) for k, a in enumerate(lamps)]
        np.savez(w / "lamp.npz", p=np.stack([a.p for a, _ in lamps]), white=np.stack([b for _, b in lamps]))
        if V.exposure.weigh:
            texture.weigh(b, r)
        V.exposure.save(w / "exposure.npz")
        texture.align_views(b, r)
        rgb, unseen = texture.bake(b, r)
        if 3 * r["finest_real_pairs_per_mm"] > 1.15 * b.per_mm:  # the frames hold more than these texels can
            b = texture.Baker(M, texture.unwrap(M, 4096), 4096, V, light, dv)
            rgb, unseen = texture.bake(b, r)
        np.savez(w / "uv.npz", uv=b.uv)
        M.save(w / "final.npz")
        np.savez(w / "laid.npz", R=V.R, t=V.t)
        cv2.imwrite(str(job.out / "colour.png"), rgb[..., ::-1])
        cv2.imwrite(str(job.out / "guessed.png"), unseen)
    curves = [curve or exposure.found(cap, k) for k in range(len(cap.lens))]
    on = [full or fill, [c and Path(c).read_text(encoding="utf8") for c in curves], weigh]
    job.step("colour", ["colour.png", "guessed.png", "work/uv.npz", "work/lamp.npz", "work/final.npz", "work/laid.npz"], colour, on if any(curves) or weigh else full or fill)
    job.step("blender", ["model.blend", "model.glb"], lambda r: blender(job, r))
    return M


def blender(job, r):
    import shutil
    import subprocess
    exe = shutil.which("blender") or next(iter(sorted(Path("C:/Program Files/Blender Foundation").glob("*/blender.exe"), reverse=True)), None)
    if exe is None:
        raise SystemExit("Blender is not found: put it on PATH. The mesh and its colours are in the folder all the same")
    log = subprocess.run([str(exe), "--background", "--factory-startup", "--python", str(Path(__file__).with_name("scene.py")), "--", str(job.out)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if log.returncode or "scene ready" not in log.stdout:
        raise SystemExit("Blender could not make the scene:\n" + (log.stdout + log.stderr)[-1500:])
    r["blender"] = str(exe)


def _scale(Q, ground):
    """(spacing, what is averaged over) in mm: fine where the scan is dense; wider where it is thin, so that some sixty
    raw points stand behind every place."""
    Q = Q[np.isfinite(Q).all(1)]
    Q = Q[ground.over(Q) > 2]
    if len(Q) < 1000:
        raise SystemExit("too few laser points on the object for a surface")
    area = len(np.unique(np.floor(Q / 2).astype(np.int64), axis=0)) * 4 / 1.8  # noise fills almost two layers of cubes
    wide = float(np.clip(np.sqrt(60 / (np.pi * 6.25 * len(Q) / area)), 0.45, 1.3))
    return min(1.1 * wide, 0.9) if wide > 0.45 else 0.5, wide


def _surface(line, i, ground, size, wide):
    """Surfels of the points i without the paper about them."""
    Q = line.points(part=i)
    ok = np.isfinite(Q).all(1)
    Q, v = Q[ok], line.poses.C[line.k[i]][ok] - Q[ok]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    c, n, count, spread = cloud.surfels(Q, v, size, wide, rounds=4)
    over = ground.over(c)
    ok = (count > 20) & (over > 1.0) & ~((over < 1.7) & (n[:, 2] > 0.75)) & ground.inside(c)
    return [c[ok], n[ok], count[ok], spread[ok]]
