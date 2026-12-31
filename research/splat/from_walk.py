"""In place of step 2 (poses.py): where each frame was taken from, by the tracker of ../boardless instead of COLMAP's mapper, or
by any other poses to start from. COLMAP's matches are still used: they say which points of the pictures are one point of the room.

    python from_walk.py <work folder> --db DATABASE --way WAY.npz
    python from_walk.py <work folder> --db DATABASE --scene scene.npz

The work folder is as frames.py leaves it; DATABASE is COLMAP's, with the matches of these pictures. WAY is what
../boardless/walk.py leaves, scene.npz what bundle.py does. All is solved together from coarse to fine, so that places come back
to close the loops the way left open. Leaves colmap/model as poses.py does, and way.npz for the frames too bare to be in it;
bundle.py goes on from there.
"""

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

import bundle
from common import Work, beside_line, read
from turns import turns

# the loss lets go of a sighting so many px off, and none further off than so many times that is looked at; from coarse to fine
ROUNDS = ((40, 5), (15, 5), (5, 5), (2, 5), (1.5, 4))
LONGEST = 60      # sightings of one point: more tell nothing new
BARE = 30      # a frame with fewer is not solved for: it stays on its way, between the neighbours that are


def matches(db, names):
    """Each picture's keypoints, and COLMAP's verified matches: (picture, picture, keypoint, keypoint)."""
    c = sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro", uri=True)
    at = {n: i for i, n in enumerate(names)}
    of = {i: at.get(Path(n).stem) for i, n in c.execute("select image_id, name from images")}
    points = [None] * len(names)
    for i, rows, cols, data in c.execute("select image_id, rows, cols, data from keypoints"):
        if of[i] is not None:
            points[of[i]] = np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2].astype(float)
    out = []
    for pair, rows, data in c.execute("select pair_id, rows, data from two_view_geometries where rows >= 15"):
        a, b = of[pair // 2147483647], of[pair % 2147483647]
        if a is None or b is None:
            continue
        m = np.frombuffer(data, np.uint32).reshape(rows, 2).astype(np.int64)
        out.append(np.c_[np.full(rows, a), np.full(rows, b), m])
    c.close()
    return points, np.concatenate(out)


def off_line(m, first, q, R, t, focal):
    """How far each match is from what the two poses allow, px (Sampson's distance)."""
    x, y = np.c_[q[first[m[:, 0]] + m[:, 2]], np.ones(len(m))], np.c_[q[first[m[:, 1]] + m[:, 3]], np.ones(len(m))]
    # how two pictures stand to each other is worked out once for all matches of them that follow each other
    new = np.r_[True, (np.diff(m[:, :2], axis=0) != 0).any(1)][:len(m)]
    (a, b), k = m[new, :2].T, np.cumsum(new) - 1
    Rab = np.einsum("nij,nkj->nik", R[b], R[a])
    Rab, tab = Rab[k], (t[b] - np.einsum("nij,nj->ni", Rab, t[a]))[k]
    ex = np.cross(tab, np.einsum("nij,nj->ni", Rab, x))
    ey = np.einsum("nji,nj->ni", Rab, np.cross(y, tab))
    return focal * np.abs((y * ex).sum(1)) / np.sqrt((ex[:, :2] ** 2).sum(1) + (ey[:, :2] ** 2).sum(1) + 1e-12)


def tracks(m, first, total):
    """Which keypoints are one point of the room: (keypoint, point), no picture twice in one."""
    a, b = first[m[:, 0]] + m[:, 2], first[m[:, 1]] + m[:, 3]
    g = sparse.coo_matrix((np.ones(len(a)), (a, b)), (total, total))
    _, label = connected_components(g, directed=False)
    degree = np.bincount(a, minlength=total) + np.bincount(b, minlength=total)
    k = np.flatnonzero(degree)
    pic = np.searchsorted(first, k, side="right") - 1
    # of a picture that is in it twice the keypoint with the most matches
    o = np.lexsort((-degree[k], pic, label[k]))
    k, pic = k[o], pic[o]
    keep = np.r_[True, (np.diff(label[k]) != 0) | (np.diff(pic) != 0)]
    double = np.bincount(label[k][~keep], minlength=total)
    k, pic = k[keep], pic[keep]
    size = np.bincount(label[k], minlength=total)
    # one that is in many pictures twice is several points run together
    k = k[(size[label[k]] >= 3) & (double[label[k]] <= 0.2 * size[label[k]])]
    _, p = np.unique(label[k], return_inverse=True)
    return k, p


def placed(ray, c, p, n, loose, focal, rounds=12, dev="cpu"):
    """Points nearest to the rays that see them, those far off weighing little: where, and each ray's distance in px."""
    ray, c = (torch.as_tensor(x, dtype=bundle.T, device=dev) for x in (ray, c))
    p, eye = torch.as_tensor(p, dtype=torch.long, device=dev), torch.eye(3, dtype=bundle.T, device=dev)
    M = eye - ray[:, :, None] * ray[:, None]
    sides, w = torch.cat([M.reshape(-1, 9), bundle.times(M, c)], 1), torch.ones(len(ray), dtype=bundle.T, device=dev)
    for i in range(rounds):
        A, v = bundle.add_up(n, p, sides * w[:, None]).split([9, 3], 1)
        X = torch.linalg.solve(A.reshape(-1, 3, 3) + 1e-9 * eye, v[..., None])[..., 0]
        d = X[p] - c
        far = (d * ray).sum(1)
        e = focal * (d - far[:, None] * ray).norm(dim=1) / far.clamp(min=0.05)
        w = torch.where(far > 0.05, 1 / (1 + (e / (loose * (3 if i < 4 else 1))) ** 2), 1e-3) / far.clamp(min=0.1) ** 2
    return X.cpu().numpy(), torch.where(far > 0.05, e, 1e9).cpu().numpy()


def wide(ray, p, n):
    """The widest angle between the rays of each point and their mean, deg."""
    mean = np.zeros((n, 3))
    np.add.at(mean, p, ray)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    out = np.zeros(n)
    np.maximum.at(out, p, np.degrees(np.arccos(np.clip((ray * mean[p]).sum(1), -1, 1))))
    return out


def write_model(folder, names, R, t, X, C, pic, p, uv, e):
    folder.mkdir(parents=True, exist_ok=True)
    q = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
    o = np.argsort(pic, kind="stable")
    cut = np.searchsorted(pic[o], np.arange(len(names) + 1))
    with open(folder / "images.txt", "w") as f:
        for i, n in enumerate(names):
            s = o[cut[i]:cut[i + 1]]
            f.write(f"{i + 1} {' '.join(f'{x:.12g}' for x in (*q[i], *t[i]))} 1 {n}.jpg\n")
            f.write(" ".join(f"{a:.3f} {b:.3f} {j + 1}" for (a, b), j in zip(uv[s], p[s])) + "\n")
    n, err = np.bincount(p, minlength=len(X)), np.bincount(p, e, minlength=len(X))
    with open(folder / "points3D.txt", "w") as f:
        for j in range(len(X)):
            f.write(f"{j + 1} {X[j, 0]:.9g} {X[j, 1]:.9g} {X[j, 2]:.9g} {C[j, 0]:.0f} {C[j, 1]:.0f} {C[j, 2]:.0f} {err[j] / max(n[j], 1):.4f}" + " 1 1" * n[j] + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--db", required=True)
    p.add_argument("--way")
    p.add_argument("--scene")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    work, began = Work(a.work), time.time()
    picked = json.loads((work / "picked.json").read_text())
    if a.way:
        z = read(a.way)
        names, ts, when = [r[0] for r in picked], z["ts"].astype(np.int64), np.array([r[1] for r in picked], np.int64)
        # a picture the tracker was not given lies between two that it was
        j = np.searchsorted(ts, when).clip(1, len(ts) - 1)
        i, w = j - 1, ((when - ts[j - 1]) / (ts[j] - ts[j - 1])).clip(0, 1)
        near = np.where(w > 0.5, j, i)
        # where it told no pose, the sensors still had one
        Ri, Rj = z["believed_R"][i], z["believed_R"][j]
        R = Rotation.from_rotvec(w[:, None] * Rotation.from_matrix(Rj @ Ri.transpose(0, 2, 1)).as_rotvec()).as_matrix() @ Ri
        c = [-np.einsum("nji,nj->ni", z["believed_R"][k], z["believed_T"][k]) / 1000 for k in (i, j)]
        t = -np.einsum("nij,nj->ni", R, c[0] + w[:, None] * (c[1] - c[0]))
        print(f"{len(names)} frames, {np.isnan(z['T'][near, 0]).sum()} of them only by the sensors")
    else:
        z = read(a.scene)
        names, R, t = [str(n) for n in z["names"]], z["R"], z["t"]
    when = {r[0]: r[1] for r in picked}
    when, R0, t0 = np.array([when[n] for n in names], np.int64), R, t
    start = -np.einsum("nji,nj->ni", R, t)
    points, m = matches(a.db, names)
    first = np.cumsum([0] + [len(x) for x in points])
    uv = np.concatenate(points)
    q, focal = work.normal(uv), work.K[0, 0]
    pic_of = np.repeat(np.arange(len(names)), np.diff(first))
    ranges = np.concatenate([beside_line(*work.line(n)[:3], x) for n, x in zip(names, points)])
    apart = np.abs(m[:, 0] - m[:, 1])
    for loose, far in ROUNDS:
        e = off_line(m, first, q, R, t, focal)
        # a way drifts: of frames far apart in time more is allowed, and COLMAP's word taken
        ok = e < loose * far * np.where(apart > 60, 3, 1)
        k, pt = tracks(m[ok], first, len(uv))
        pic = pic_of[k]
        ray = np.einsum("nji,nj->ni", R[pic], np.c_[q[k], np.ones(len(k))])
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        c = -np.einsum("nji,nj->ni", R, t)[pic]
        X, e = placed(ray, c, pt, pt.max() + 1, loose, focal)
        good = e < loose * far
        good &= (np.bincount(pt[good], minlength=len(X)) >= 3)[pt]
        broad = np.zeros(len(X))
        if good.any():
            _, j = np.unique(pt[good], return_inverse=True)
            broad[np.unique(pt[good])] = wide(ray[good], j, j.max() + 1)
        good &= broad[pt] > 1.0
        # not more of one point than tell something
        order = np.random.default_rng(0).permutation(len(pt))
        rank = np.empty(len(pt), int)
        o = order[np.argsort(pt[order], kind="stable")]
        rank[o] = np.arange(len(pt)) - np.searchsorted(pt[o], pt[o])
        good &= rank < LONGEST
        good &= (np.bincount(pt[good], minlength=len(X)) >= 3)[pt]
        ids, j = np.unique(pt[good], return_inverse=True)
        k, pic, X = k[good], pic[good], X[ids]
        seen = np.bincount(pic, minlength=len(names))
        print(f"within {loose} px: {ok.sum()} of {len(m)} matches, {len(X)} points, {len(k)} sightings; the fewest in a frame {seen.min()}, {(seen < 30).sum()} frames under 30", flush=True)
        there = seen >= BARE
        s = there[pic]
        s &= (np.bincount(j[s], minlength=len(X)) >= 2)[j]
        ids, j = np.unique(j[s], return_inverse=True)
        k, pic, X = k[s], pic[s], X[ids]
        some = [n for n, x in zip(names, there) if x]
        r, v, X, e = bundle.solve(R[there], t[there], X, np.cumsum(there)[pic] - 1, j, q[k], ranges[k], focal, a.device, turns(work, some, R[there]), rounds=40, px=loose)
        R, t = bundle.carried(R0, t0, when, there, r, v)
        torch.cuda.empty_cache()
    now = -np.einsum("nji,nj->ni", R, t)
    move = np.linalg.norm(now - start - np.median(now - start, 0), axis=1) * 1000
    print(f"moved from where they began: {np.median(move):.0f} mm (median), {np.quantile(move, 0.9):.0f} at 90 %, {move.max():.0f} at most; {time.time() - began:.0f} s")
    print(f"{(~there).sum()} frames too bare to be solved for:", [n for n, x in zip(names, there) if not x])
    np.savez(work / "way.npz", names=names, when=when, R=R, t=t)
    import cv2

    C, n = np.zeros((len(X), 3)), np.zeros(len(X))
    for i, name in enumerate(names):
        s = pic == i
        if s.any():
            im = cv2.GaussianBlur(work.picture(name), (0, 0), 1.0)
            at = uv[k[s]].round().astype(int).clip(0, [work.w - 1, work.h - 1])
            np.add.at(C, j[s], im[at[:, 1], at[:, 0], ::-1])
            np.add.at(n, j[s], 1)
    write_model(work / "colmap" / "model", some, R[there], t[there], X, C / np.maximum(n, 1)[:, None], np.cumsum(there)[pic] - 1, j, uv[k], e)


if __name__ == "__main__":
    main()
