"""The range finder's plane on lines whose place is known: python test_room.py"""

import cv2
import numpy as np

from room import fit_plane, on_board, ranges

K, DIST = np.array([[1454.0, 0, 994], [0, 1454, 732], [0, 0, 1]]), np.array([0.12, -0.27, 0, 0, 0])
N, D = np.array([0.368, -0.9136, -0.1729]) / np.linalg.norm([0.368, -0.9136, -0.1729]), -83.0
BOARD = np.array([360.0, 450.0])


def board_line(rng, noise_px, pose_mm, pose_deg, near=700, far=1600):
    """The line's pixels on a board somewhere before the camera, and the board's pose as it would be measured."""
    while True:
        z = rng.uniform(near, far)
        r = cv2.Rodrigues(rng.uniform(-0.6, 0.6, 3) + [0, 0, rng.uniform(-3, 3)])[0]
        t = np.array([rng.uniform(-0.25, 0.25) * z, rng.uniform(-0.2, 0.2) * z, z]) - r @ [*BOARD / 2, 0]
        # where the laser's plane cuts the board: a line in it
        a, b = N @ r[:, 0], N @ r[:, 1]
        c = D - N @ t
        s = np.linspace(0, 450, 300)
        q = np.c_[(c - b * s) / a, s] if abs(a) > abs(b) else np.c_[s * 0.8, (c - a * s * 0.8) / b]
        q = q[((q > 0) & (q < BOARD)).all(1)]
        if len(q) < 60:
            continue
        x = np.c_[q, np.zeros(len(q))] @ r.T + t
        u = cv2.projectPoints(x, np.zeros(3), np.zeros(3), K, DIST)[0][:, 0]
        if (u < 0).any() or (u > [1920, 1440]).any():
            continue
        dr = cv2.Rodrigues(np.radians(rng.normal(0, pose_deg, 3)))[0]
        return u + rng.normal(0, noise_px, u.shape), r @ dr, t + rng.normal(0, 1, 3) * [pose_mm / 4, pose_mm / 4, pose_mm]


def test_plane():
    rng = np.random.default_rng(3)
    for noise, mm, deg, worst in ((0.0, 0.0, 0.0, 0.01), (0.3, 1.5, 0.15, 4.0)):
        lines = []
        for _ in range(45):
            u, r, t = board_line(rng, noise, mm, deg)
            lines.append(on_board(u, K, DIST, r, t, BOARD))
        if noise:
            lines[7] = lines[7] + [0, 0, 60]          # a board that slipped
        n, d, px, cov = fit_plane(lines, K[0, 0])
        # what the range finder says of a wall 1.2 m and 2 m away, right across the picture
        off = []
        for z in (1200.0, 2000.0):
            q = np.array([[x, 0, z] for x in np.linspace(-0.3, 0.3, 9) * z])
            y = (D - q[:, 0] * N[0] - q[:, 2] * N[2]) / N[1]
            u = cv2.projectPoints(np.c_[q[:, 0], y, q[:, 2]], np.zeros(3), np.zeros(3), K, DIST)[0][:, 0]
            got = ranges(u, (n, d), K, DIST)
            assert len(got) == 9
            off.append(np.abs(got[:, 2] - z).max())
        q = np.array([0, 0, 1.0])
        sure = 1200**2 * np.sqrt(q @ cov @ q)
        print(f"noise {noise} px, board {mm} mm {deg} deg: off by {off[0]:.2f} mm at 1.2 m, {off[1]:.2f} at 2 m; it expects {sure:.2f} at 1.2 m; baseline {d:.2f}")
        assert off[0] < worst and off[1] < worst * 3.5
        assert abs(abs(d) - 83) < 0.01 + worst / 4


if __name__ == "__main__":
    test_plane()
