"""The gyroscope in the camera's frame: its axes, its delay and its bias from the poses the board gave,
as the engine's own calibration finds them (core/algo/src/imu.rs), then the turn between any two times."""

import numpy as np

from geom import exp, log, ortho

# the back camera's axes from Android's sensor frame, its sensor a quarter turn from the phone's upright
NOMINAL = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])


def told(samples):
    """`samples` (n, 4) without those that say the same as the one before, to the last digit: that is a sensor that hangs,
    not one that feels, for its noise alone changes them."""
    return samples[np.r_[True, (np.diff(samples[:, 1:], axis=0) != 0).any(1)][: len(samples)]]


def unbroken(ts, t0, t1, hole=0.05):
    """Whether the samples at `ts` tell of all the time from t0 to t1: a sensor may stop, or lose some, for longer than `hole`."""
    a, b = np.searchsorted(ts, t0, "right") - 1, np.searchsorted(ts, t1)
    return a >= 0 and b < len(ts) and bool((np.diff(ts[a : b + 1]) < hole).all())


class Gyro:
    def __init__(self, samples, R_ci=NOMINAL, offset=0.0, bias=(0, 0, 0)):
        """`samples` (n, 4): s of the camera's clock, rad/s; `offset`: t_gyro = t_camera + offset."""
        self.s = told(samples)
        self.R, self.offset, self.bias = np.array(R_ci, float), offset, np.array(bias, float)
        self.spread_deg = 0.0
        self._sum()

    def _sum(self):
        t = self.s[:, 0]
        w = (self.s[:, 1:] - self.bias) @ self.R.T
        # the camera's own turn: R(t1) = turn(t0, t1) R(t0)
        dt = np.diff(t)
        self.w = w
        q = np.zeros((len(t), 3, 3))
        q[:1] = np.eye(3)
        steps = exp(-0.5 * (w[1:] + w[:-1]) * dt[:, None])
        for i in range(1, len(t)):
            q[i] = steps[i - 1] @ q[i - 1]
        self.q = q

    def _at(self, t):
        t = np.asarray(t) + self.offset
        i = np.clip(np.searchsorted(self.s[:, 0], t, "right") - 1, 0, len(self.s) - 2)
        return exp(-self.w[i] * (t - self.s[i, 0])[..., None]) @ self.q[i]

    def turn(self, t0, t1):
        """R of the camera at t1 (one time or many) from the one at t0."""
        return self._at(t1) @ np.swapaxes(self._at(t0), -1, -2)

    def rate(self, t, half=0.012):
        """rad/s about the camera's axes, over 2 x half s; None where it does not tell of all that."""
        if not self.covers(t - half, t + half):
            return None
        return -log(self.turn(t - half, t + half)) / (2 * half)

    def covers(self, t0, t1=None):
        """Whether it tells of the time t0, or of all from t0 to t1."""
        return unbroken(self.s[:, 0], t0 + self.offset, (t0 if t1 is None else t1) + self.offset)

    def calibrate(self, times, rotations, gap=0.25):
        """Axes, delay and bias from the camera's rotations at `times` (the board's): pairs `gap` s apart.
        The median error (deg) of the pairs, or None when the camera turned too little about two axes to tell."""
        times = np.asarray(times)
        pairs = []
        for i, t in enumerate(times):
            j = int(np.searchsorted(times, t + gap))
            if j < len(times) and times[j] - t < 2 * gap:
                pairs.append((i, j))
        if len(pairs) < 60:
            return None
        pairs = pairs[:: max(1, len(pairs) // 300)]
        cam = np.array([-log(rotations[j] @ rotations[i].T) for i, j in pairs])
        self.spread_deg = float(np.degrees(np.sqrt(np.linalg.eigvalsh(np.cov(cam.T))[1])))
        if self.spread_deg < 0.3:
            return None
        # how a phone's sensors sit is known to a degree or two: it holds the axis the hand hardly turned about
        hold = (0.1 / 1.5) ** 2 * NOMINAL
        ts = self.s[:, 0]
        w = self.s[:, 1:]
        total = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(ts)[:, None], 0)])
        t0, t1 = times[[i for i, _ in pairs]], times[[j for _, j in pairs]]
        span = (t1 - t0)[:, None]

        def fit(off):
            at = lambda t: np.stack([np.interp(t + off, ts, total[:, k]) for k in range(3)], 1)  # noqa: E731
            g = at(t1) - at(t0)
            R, b, w = self.R, np.zeros(3), np.ones((len(g), 1))
            for _ in range(8):
                R = ortho((w * cam).T @ (g - b * span) + hold)
                b = (w * (g - cam @ R) * span).sum(0) / (w * span**2).sum()
                e = np.linalg.norm(cam - (g - b * span) @ R.T, axis=1)
                # a board that somebody moves turns as the camera does not: such pairs have no say
                w = 1 / (1 + (e / (2 * np.median(e) + 1e-9)) ** 2)[:, None] ** 2
            return np.median(e), R, b

        grid = np.arange(-0.06, 0.0601, 0.004)
        best = min(grid, key=lambda o: fit(o)[0])
        fine = np.arange(best - 0.004, best + 0.00401, 0.00025)
        best = min(fine, key=lambda o: fit(o)[0])
        rms, self.R, self.bias = fit(best)
        self.offset = float(best)
        self._sum()
        return float(np.degrees(rms))
