"""Screens in the room. They glow through the whole exposure and change, while the rest is lit by a flash of 2 ms: they are
left out of the poses and nearly out of the training. Better still, switch them off before the walk.

    python screens.py <work folder> --sheet f00274 f00276 ...     frames with a grid, to read the corners off
    python screens.py <work folder> --show                        where the screens come out, once adjust.py has run

The corners go into screens.json in the work folder, in pixels of the undistorted pictures, each in three frames or more:
a list of screens, a screen a list of its four corners in turn, a corner a {frame: [u, v]}.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import Work, read

GROW = 0.012      # m, the frame of the screen


def place(work, names, R, t):
    """The screens' corners in the room (screens x 4 x 3), or none of them where there is no screens.json."""
    if not (work / "screens.json").exists():
        return np.zeros((0, 4, 3))
    out, at = [], {n: i for i, n in enumerate(names)}
    for screen in json.loads((work / "screens.json").read_text()):
        q = []
        for corner in screen:
            rows = []
            for name, uv in corner.items():
                if name not in at:
                    continue
                x, y = (np.array(uv) - [work.K[0, 2], work.K[1, 2]]) / [work.K[0, 0], work.K[1, 1]]
                p = np.c_[R[at[name]], t[at[name]]]
                rows += [x * p[2] - p[0], y * p[2] - p[1]]
            if len(rows) < 4:
                raise SystemExit(f"screens.json: a corner is given in fewer than two frames that have a pose: {list(corner)}")
            v = np.linalg.svd(np.array(rows))[2][-1]
            q.append(v[:3] / v[3])
        q = np.array(q)
        m = q.mean(0)
        out.append(q + (q - m) / np.linalg.norm(q - m, axis=1, keepdims=True) * GROW)
    return np.array(out)


def on(q, u, v):
    """Points of a screen, u along its first side, v along its second, 0 to 1."""
    u, v = np.reshape(u, (-1, 1)), np.reshape(v, (-1, 1))
    return (1 - v) * ((1 - u) * q[0] + u * q[1]) + v * ((1 - u) * q[3] + u * q[2])


def mask(work, screens, R, t):
    """True where a screen is in the undistorted picture of a frame."""
    m = np.zeros((work.h, work.w), np.uint8)
    u, v = np.meshgrid(np.linspace(0, 1, 30), np.linspace(0, 1, 30))
    for q in screens:
        x = on(q, u, v) @ R.T + t
        x = x[x[:, 2] > 0.05]
        if len(x) < 20:
            continue
        uv = work.flat(x[:, :2] / x[:, 2:])
        uv = uv[(np.abs(uv) < 6000).all(1)]
        if len(uv) > 3:
            cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 255)
    return m > 0


def sheet(tiles, across=4):
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % across)
    return np.vstack([np.hstack(tiles[k:k + across]) for k in range(0, len(tiles), across)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--sheet", nargs="+", metavar="FRAME")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    work = Work(a.work)
    if a.sheet:
        tiles = []
        for n in a.sheet:
            x = work.undistorted(n)
            for k in range(0, work.w, 120):
                cv2.line(x, (k, 0), (k, work.h), (0, 0, 255) if k % 360 == 0 else (0, 160, 255), 1)
                cv2.putText(x, str(k), (k + 3, 16), 0, 0.5, (0, 255, 255), 1)
            for k in range(0, work.h, 120):
                cv2.line(x, (0, k), (work.w, k), (0, 0, 255) if k % 360 == 0 else (0, 160, 255), 1)
                cv2.putText(x, str(k), (3, k + 16), 0, 0.5, (0, 255, 255), 1)
            tiles.append(cv2.putText(x, n, (12, work.h - 16), 0, 1.2, (0, 255, 255), 2))
        cv2.imwrite(str(work / "sheet.jpg"), sheet(tiles, 2))
        print(work / "sheet.jpg")
    if a.show:
        s = read(work / "scene.npz")
        seen = [(n, r, t) for n, r, t in zip(s["names"], s["R"], s["t"]) if mask(work, s["screens"], r, t).mean() > 0.03]
        print(f"{len(seen)} frames see a screen")
        tiles = []
        for k in np.linspace(0, len(seen) - 1, min(16, len(seen))).astype(int):
            n, r, t = seen[k]
            x = work.undistorted(n)
            m = mask(work, s["screens"], r, t)
            x[m] = (x[m] * 0.55 + np.array([200, 0, 200]) * 0.45).astype(np.uint8)
            tiles.append(cv2.putText(cv2.resize(x, (480, 480 * work.h // work.w), interpolation=cv2.INTER_AREA), str(n), (8, 24), 0, 0.7, (0, 255, 255), 2))
        if tiles:
            cv2.imwrite(str(work / "screens.jpg"), sheet(tiles))
            print(work / "screens.jpg")


if __name__ == "__main__":
    main()
