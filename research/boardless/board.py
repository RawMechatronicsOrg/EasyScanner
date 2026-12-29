"""The reference: the pose the printed board gives, and where the board is in the picture."""

import cv2
import numpy as np

from geom import STILL, project, solve_pose  # and research/ on the path
from shared import charuco


class BoardPose:
    """OpenCV's ChArUco corners, IPPE for a start, then a fit through the rolling shutter."""

    def __init__(self, cam, board, min_corners=12, max_rms=1.5):
        self.cam, self.board, self.min_corners, self.max_rms = cam, board, min_corners, max_rms
        self.detector, self.points = board.detector(), board.drawn()
        w, h = board.size
        self.outline = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], float)

    def corners(self, grey):
        got = charuco.corners(grey, self.detector)
        return got and (self.points[got[0]], got[1])

    def solve(self, found, motion=STILL, near=None):
        """(pose, rms px, corners) or None. `near`: a pose close to it, to choose between a plane's two tilts."""
        if found is None or len(found[0]) < self.min_corners:
            return None
        X, px = found
        if near is None:
            ok, rs, ts, es = cv2.solvePnPGeneric(X, self.cam.rays(px).reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                return None
            starts = [(cv2.Rodrigues(r)[0], t.ravel()) for r, t in zip(rs, ts)]
        else:
            starts = [near]
        best = None
        for s in starts:
            pose, err, _ = solve_pose(self.cam, X, px, s, motion)
            rms = float(np.sqrt(np.mean(err**2)))
            if best is None or rms < best[1]:
                best = (pose, rms, len(X))
        return best if best[1] <= self.max_rms else None

    def mask(self, pose, motion=STILL, margin=14):
        """255 where the board is in the picture (its outline and `margin` px about it): what a tracker without it must not see."""
        m = np.zeros((self.cam.h, self.cam.w), np.uint8)
        n = 24
        a = self.outline
        edge = np.concatenate([a[i] + (a[(i + 1) % 4] - a[i]) * np.linspace(0, 1, n, endpoint=False)[:, None] for i in range(4)])
        px = project(self.cam, pose, edge, motion)
        px = px[px[:, 0] > -1e5]
        if len(px) > 2:
            cv2.fillPoly(m, [np.clip(np.round(px), -20000, 20000).astype(np.int32)], 255)
            m = cv2.dilate(m, np.ones((2 * margin + 1,) * 2, np.uint8))
        return m
