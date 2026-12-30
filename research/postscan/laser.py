"""The laser's line in the pictures, the sheet of light it comes from, and the points it gives.

A line is described by its place `across` it for every pixel `along` it: columns when the line lies across the
picture, rows when it stands. The sheet, in the camera: across = p0 + p1 * along + p2 / z, along and across being x and
y over z (swapped for a standing line).
"""

import cv2
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from camera import grouped_median, rays, sigma, to_world

CHANNEL = {"green": 1, "red": 2, "blue": 0}
STRONG = 12  # how far the line stands out of the picture about it, of 255


class Stripes:
    """at (frames, along): the line's centre; strength; rival: the next strongest; width. standing: rows, not columns."""

    def __init__(self, at, strength, rival, width, standing):
        self.at, self.strength, self.rival, self.width, self.standing = at, strength, rival, width, bool(standing)

    def save(self, path):
        np.savez(path, **self.__dict__)

    @classmethod
    def load(cls, path):
        return cls(**dict(np.load(path)))

    def good(self, strong=STRONG):
        return (self.strength > strong) & (self.rival < 0.5 * self.strength) & (self.width < 4.2)


def excess(im, colour):
    """How much the laser's colour stands out of the other two, float."""
    f, c = im.astype(np.float32), CHANNEL[colour]
    a, b = [k for k in range(3) if k != c]
    return f[..., c] - 0.5 * (f[..., a] + f[..., b])


def line(im, colour, standing, where):
    """(place, strength, rival, width) of the line for every pixel along it."""
    s = excess(im, colour)
    if standing:
        s = s.T
    s = cv2.GaussianBlur(s, (1, 5), 0, sigmaY=1.0)
    top = 0
    if where is not None:
        top, end = max(int(where[0].min()) - 70, 0), min(int(where[1].max()) + 70, len(s))
        s, r = s[top:end], np.arange(top, end)[:, None]
        s[(r < where[0]) | (r > where[1])] = -99
    # the line is a ridge: over what lies 10 to 18 px to either side of it. The edge of a thing of its colour is none
    side = cv2.blur(np.maximum(s, -40), (1, 9), borderType=cv2.BORDER_REPLICATE)
    up, down = np.roll(side, 14, 0), np.roll(side, -14, 0)
    up[:14], down[-14:] = side[:1], side[-1:]
    q = s - np.maximum(np.maximum(up, down), -10)
    rows, cols = np.arange(s.shape[0])[:, None], np.arange(s.shape[1])
    p = q.argmax(0)
    a, off = q[p, cols], np.abs(rows - p)
    g = np.maximum(q - 0.25 * a, 0) * (off <= 9)
    m = np.maximum(g.sum(0), 1e-3)
    c = (g * rows).sum(0) / m
    width = np.sqrt((g * (rows - c) ** 2).sum(0) / m)
    return (c + top).astype(np.float32), a.astype(np.float16), np.where(off <= 16, -99, q).max(0).astype(np.float16), width.astype(np.float16)


def _try(_, im, colour, standing):
    return line(im, colour, standing, None)


def where(cap, near=100.0, far=900.0):
    """(does the line stand, for each phone the rows to look for it in): by its own sheet of light at these depths."""
    ways, all_rows = [], []
    for phone, (plane, lens, (w, h)) in enumerate(zip(cap.planes, cap.lens, cap.sizes)):
        if plane is None:  # both ways are tried on a few frames
            some = np.where(cap.phone == phone)[0]
            some = some[np.unique(np.linspace(0, len(some) - 1, 12).astype(int))] if len(some) else some
            n = [sum(Stripes(*r, False).good(18).sum() for r in cap.each(_try, some, cap.colour, way)) if len(some) else 0 for way in (False, True)]
            ways.append(bool(n[1] > n[0])), all_rows.append(None)
            continue
        n, d = plane[:3], plane[3]
        standing = bool(abs(n[0]) > abs(n[1]))
        k = 0 if standing else 1
        uv = np.zeros(((h if standing else w), 2))
        uv[:, 1 - k], uv[:, k] = np.arange(len(uv)), lens[2 + k]
        r = rays(uv, lens)
        at = [lens[2 + k] + lens[k] * (d / z - n[1 - k] * r[:, 1 - k] - n[2]) / n[k] for z in (near, far)]
        ways.append(standing), all_rows.append((np.minimum(*at) - 8, np.maximum(*at) + 8))
    if len(set(ways)) > 1:
        raise SystemExit("the laser's line lies across the pictures of one phone and stands in those of the other: these tools take two phones mounted the same way up")
    return ways[0], all_rows


def pixels(stripes, frames, along, shift=0.0):
    """Picture coordinates of the line at (frames, along), moved across it by `shift` px."""
    a, b = along.astype(float), stripes.at[frames, along].astype(float) + shift
    return np.stack([b, a] if stripes.standing else [a, b], 1)


class Sheet:
    """p: its three numbers, of a pair in a's frame. `rig`: pair.Rig, where there are two: b sees the same sheet from its place."""

    def __init__(self, p, standing, rig=None):
        self.p, self.standing, self.each = np.asarray(p, float), bool(standing), [np.asarray(p, float)]
        if rig is not None:
            a, c = (1, 0) if standing else (0, 1)
            n = np.zeros(4)
            n[[2, a, c, 3]] = -self.p[0], -self.p[1], 1, self.p[2]
            self.each.append(Sheet.of_plane(rig.plane(1, n), standing).p)
        self.each = np.stack(self.each, 1)

    @classmethod
    def of_plane(cls, plane, standing, rig=None):
        """From n.X = d."""
        n, d = plane[:3], plane[3]
        a, c = (1, 0) if standing else (0, 1)
        return cls([-n[2] / n[c], -n[a] / n[c], d / n[c]], standing, rig)

    def depth(self, ray, phone=0):
        """Of rays (n, 3) of a phone's camera, or each of its own's."""
        a, c = (1, 0) if self.standing else (0, 1)
        p = self.each[:, phone]
        return p[2] / (ray[:, c] - p[0] - p[1] * ray[:, a])


def points(ray, k, sheet, poses):
    """World points of rays of the frames k, and their depths."""
    z = sheet.depth(ray, poses.phone[k])
    return to_world(poses.R[k], poses.t[k], ray * z[:, None]), z


def paper_grid(height, board_size, step=4.0, margin=30.0):
    """The paper's height as a fast lookup over the board and a margin about it."""
    x, y = (np.arange(-margin, s + margin + step, step) for s in board_size)
    g = height(np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)).reshape(len(x), len(y))
    f = RegularGridInterpolator((x, y), g, bounds_error=False, fill_value=None)
    return lambda xy: f(np.clip(xy, [x[0], y[0]], [x[-1], y[-1]]))


def _on_paper(ray, k, poses, height):
    """Where the rays meet the paper: depth, and the place."""
    C, d = poses.C[k], np.einsum("nji,nj->ni", poses.R[k], ray)
    s = -C[:, 2] / np.where(np.abs(d[:, 2]) < 1e-6, -1e-6, d[:, 2])
    for _ in range(3):
        p = C + s[:, None] * d
        s = (height(p[:, :2]) - C[:, 2]) / d[:, 2]
    return s, C + s[:, None] * d


def fit_sheet(cap, poses, stripes, height, report, ground=None, start=None):
    """The sheet of light from the board itself: linear in its three numbers, once the paper is known. What lies on the
    board is an outlier, and is left out once `ground` tells where it stands (`start`: the sheet found before that).
    The phone's calibration stays if frames kept back like it better. Of a pair it is one sheet for both, told by both."""
    rig = poses.placed()
    ok = stripes.good(18) & (stripes.width < 3.2) & ((poses.rms < 0.5) & poses.well_seen(14))[:, None]
    k, a = np.where(ok)
    rng = np.random.default_rng(0)
    i = rng.permutation(len(k))[:200000]
    k, a = k[i], a[i]
    if not ((poses.rms < 0.5) & poses.well_seen(14)).any():
        raise SystemExit("no frame shows enough of the board's corners: the object covers too much of it, or it is out of the picture")
    if len(k) < 3000:
        raise SystemExit("hardly any laser line in the film: is its colour in the capture's settings right?")
    ray = rays(pixels(stripes, k, a), poses.lens(k))
    z, P = _on_paper(ray, k, poses, height)
    w, h = cap.board_size
    on = (z > 80) & (z < 1000) & (P[:, 0] > 5) & (P[:, 0] < w - 5) & (P[:, 1] > 5) & (P[:, 1] < h - 5)
    if ground is not None:
        on &= ~ground.inside(P)
    ray, z, k = ray[on], z[on], k[on]
    al, ac = (1, 0) if stripes.standing else (0, 1)
    A, b = np.c_[np.ones(len(z)), ray[:, al], 1 / z], ray[:, ac]
    if rig is not None:  # b's rays end on the paper in places of a's frame, and those lie on the same sheet
        b = b.copy()
        o = poses.phone[k] == 1
        X = (ray[o] * z[o, None]) @ rig.r.T + rig.t
        A[o], b[o] = np.c_[X[:, 2], X[:, al], np.ones(o.sum())] / z[o, None], X[:, ac] / z[o]
    stretch = int(np.clip(len(poses.frame) // 20, 2, 40))
    back = (k // stretch) % 4 == 0  # stretches of frames, not single ones: neighbours share their errors
    focal = poses.cam[poses.phone[k], al]
    few = np.where(~back)[0]
    few = few[rng.permutation(len(few))[:6000]]

    def heights(p, i):
        """Over the paper, mm, of the pixels i on the sheet p."""
        q = to_world(poses.R[k[i]], poses.t[k[i]], ray[i] * Sheet(p, stripes.standing, rig).depth(ray[i], poses.phone[k[i]])[:, None])
        return q[:, 2] - height(q[:, :2])

    def worth(p):
        """Pixels on the paper less those under it: a sheet that takes a big flat lid for the paper buries the paper."""
        e = heights(p, few)
        return (np.abs(e) < 1.5).sum() - 2 * (e < -4).sum()

    best = None
    if start is None:
        tries = [] if cap.plane0 is None else [Sheet.of_plane(cap.plane0, stripes.standing).p]
        for _ in range(400):
            j = rng.choice(few, 3, replace=False)
            try:
                tries.append(np.linalg.solve(A[j], b[j]))
            except np.linalg.LinAlgError:
                continue
        best = max(((worth(p), i, p) for i, p in enumerate(tries)), key=lambda x: x[:2])
    p = best[2] if start is None else start.p
    for _ in range(30):
        e = (A @ p - b) * focal
        q = np.where(back, 0, 1 / (1 + (e / 0.8) ** 2) ** 2)
        p = np.linalg.solve((A * q[:, None]).T @ A, (A * q[:, None]).T @ b)
    new = Sheet(p, stripes.standing, rig)
    share = float((np.abs((A @ p - b) * focal) < 2.5).mean())
    if share < 0.1:
        raise SystemExit(f"no sheet of light fits the board: only {share:.0%} of the line's pixels agree with the best one")

    def judge(sheet):
        """Bias and spread over the paper of the kept back pixels that can be paper at all; much under it: no good."""
        e = heights(sheet.p, np.where(back)[0])
        if (e < -5).mean() > 0.1:
            return 99.0, 99.0
        e = e[np.abs(e) < 5]
        return float(np.median(e)), sigma(e - np.median(e))

    bias, spread = judge(new)
    report.update(sheet="fitted on the board", sheet_board_bias_mm=bias, sheet_board_spread_mm=spread)
    if cap.plane0 is not None:
        old = Sheet.of_plane(cap.plane0, stripes.standing, rig)
        b0, s0 = judge(old)
        report.update(calibrated_sheet_bias_mm=b0, calibrated_sheet_spread_mm=s0)
        if np.hypot(b0, s0) <= np.hypot(bias, spread):
            report["sheet"] = "as calibrated"
            new = old
    return new


class Line:
    """All usable pixels of the line over the scan, and the shift each frame's line needs (px, across it)."""

    def __init__(self, poses, stripes, sheet, strong=STRONG):
        ok = stripes.good(strong) & poses.solid()[:, None]
        self.k, self.a = np.where(ok)
        self.poses, self.stripes, self.sheet, self.n = poses, stripes, sheet, len(poses.frame)
        self.side = (self.a - stripes.at.shape[1] / 2) / (stripes.at.shape[1] / 2)
        self.shift, self.slope = np.zeros(self.n), np.zeros(self.n)

    def points(self, more=0.0, part=slice(None)):
        k, a = self.k[part], self.a[part]
        s = self.shift[k] + self.slope[k] * self.side[part] + more
        P, z = points(rays(pixels(self.stripes, k, a, s), self.poses.lens(k), 8), k, self.sheet, self.poses)
        P[(z < 60) | (z > 1500)] = np.nan
        return P

    def solve(self, k, r, J, side, weight):
        """One step of the frames' shifts from residuals r (mm) that move by J mm per px."""
        w = weight / (1 + (r / 0.35) ** 2) ** 2
        add = lambda v: np.bincount(k, v, self.n)
        h11, h12, h22 = add(w * J * J) + 1, add(w * J * J * side), add(w * J * J * side**2) + 25
        g1, g2 = add(w * J * r) + self.shift, add(w * J * side * r) + 25 * self.slope
        det = h11 * h22 - h12**2
        self.shift, self.slope = self.shift - (h22 * g1 - h12 * g2) / det, self.slope - (h11 * g2 - h12 * g1) / det

    def frame_bias(self, k, r):
        """Spread of the frames' own medians: the error that a frame's points share."""
        g = np.abs(r) < 4
        return sigma(grouped_median(k[g], r[g], 40)[1])
