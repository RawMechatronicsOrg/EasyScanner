"""The camera's place carried by the accelerometer between pictures, and through those that give no pose.

A small Kalman filter: the camera's turn, the sensor's place and velocity, the accelerometer's bias and gravity
in the board's frame. The gyroscope and the accelerometer carry it on to the next picture and say how well it is
known there; the pose fitted in that picture corrects all of it. Gravity, the bias and the velocity are learnt
from the board's poses, in a second or two of them. Of the phone it must be told once how the accelerometer's
axes lie in the camera, where the sensor sits and how late it is: `calibrate` finds them from a film with the board.
"""

import numpy as np

from geom import exp, log, ortho, skew
from gyro import told, unbroken

G = 9810.0  # mm/s2
TURN, PLACE, SPEED, BIAS, DOWN = (np.s_[k : k + 3] for k in range(0, 15, 3))


class Accelerometer:
    def __init__(self, samples, axes=None, lever=(0, 0, 0), offset=0.0):
        """`samples` (n, 4): s of the camera's clock, mm/s2; `axes`: the camera's from the sensor's (its scale
        in it); `lever`: the sensor from the camera's centre, mm, in the camera's frame; t_sensor = t_camera + offset."""
        self.s, self.axes, self.lever, self.offset = told(samples), axes, np.array(lever, float), offset

    def between(self, t0, t1):
        """The times from t0 to t1 with the samples between them, and what was felt then, in the camera's axes."""
        ts = self.s[:, 0] - self.offset
        a, b = np.searchsorted(ts, [t0, t1], "right")
        t = np.r_[t0, ts[a:b], t1]
        i = np.clip(np.searchsorted(ts, t, "right") - 1, 0, len(ts) - 2)
        k = ((t - ts[i]) / (ts[i + 1] - ts[i]))[:, None]
        return t, (self.s[i, 1:] * (1 - k) + self.s[i + 1, 1:] * k) @ self.axes.T

    def calibrate(self, gyro, times, R, T, window=0.6):
        """Axes, lever and delay from the camera's poses at `times` (the board's) and a calibrated gyroscope: over a
        window the place is a start, a speed and what was felt, summed twice. The median error (mm), or None when there are too few seconds of poses to tell."""
        nearest = np.clip(np.searchsorted(times, self.s[:, 0]), 1, len(times) - 1)
        nearest -= self.s[:, 0] - times[nearest - 1] < times[nearest] - self.s[:, 0]
        near = np.abs(self.s[:, 0] - times[nearest]) < window
        ts, felt, nearest = self.s[near, 0], self.s[near, 1:] @ gyro.R.T, nearest[near]
        place = -np.einsum("nji,nj->ni", R, T)
        first = np.searchsorted(times, np.arange(times[0], times[-1] - window, window))
        often = 1 / np.median(np.diff(times))  # frames a second
        spans = [np.arange(a, b) for a, b in zip(first, np.searchsorted(times, times[first] + window)) if b - a > 0.6 * often * window]
        if len(spans) < 8:
            return None

        def fit(offset):
            when = ts - offset
            to_board = np.einsum("nji,nkj->nik", R[nearest], gyro.turn(times[nearest], when))
            # the place's change by: what was felt, a small turn of the axes, the bias
            f = np.concatenate([(to_board @ felt[:, :, None]), -to_board @ skew(felt), -to_board], 2)
            rows, told = [], []
            for k in spans:
                a, b = np.searchsorted(when, [times[k[0]] - 0.01, times[k[-1]] + 0.01])
                t = when[a:b]
                if len(t) < 10:
                    continue
                dt = np.diff(t)[:, None, None]
                v = np.concatenate([np.zeros((1, 3, 7)), np.cumsum(0.5 * (f[a + 1 : b] + f[a : b - 1]) * dt, 0)])
                p = np.concatenate([np.zeros((1, 3, 7)), np.cumsum(v[:-1] * dt + (2 * f[a : b - 1] + f[a + 1 : b]) * dt**2 / 6, 0)])
                i = np.clip(np.searchsorted(t, times[k]) - 1, 0, len(t) - 2)
                h = (times[k] - t[i])[:, None, None]
                p = p[i] + v[i] * h + f[a + i] * h**2 / 2
                x = times[k] - times[k].mean()
                line = np.stack([np.ones(len(x)), x], 1)
                off = np.eye(len(x)) - line @ np.linalg.pinv(line)
                A = np.concatenate([p[:, :, 1:], np.eye(3) * (x**2 / 2)[:, None, None], -R[k].transpose(0, 2, 1)], 2)
                rows.append(np.einsum("ab,bcd->acd", off, A).reshape(-1, 12))
                told.append((off @ (place[k] - p[:, :, 0])).ravel())
            A, y = np.concatenate(rows), np.concatenate(told)
            w = np.ones(len(y))
            for _ in range(8):
                x = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))
                e = np.abs(y - A @ x)
                w = 1 / (1 + (e / (3 * np.median(e))) ** 2) ** 2
            return np.median(e), x

        best = 0.0
        for step in (0.004, 0.001):
            best = min(best + step * np.arange(-4, 5), key=lambda o: fit(o)[0])
        error, x = fit(best)
        # how strong gravity is felt tells the sensor's scale
        self.offset, self.axes, self.lever = float(best), G / np.linalg.norm(x[6:9]) * exp(x[:3]) @ gyro.R, x[9:]
        return float(error)

    def covers(self, t0, t1):
        return unbroken(self.s[:, 0], t0 + self.offset, t1 + self.offset)


def twice(f, t):
    """The first and the second integral of the samples `f` at `t`, from the first to the last."""
    dt = np.diff(t).reshape(-1, *[1] * (f.ndim - 1))
    v = np.concatenate([np.zeros_like(f[:1]), np.cumsum(0.5 * (f[1:] + f[:-1]) * dt, 0)])
    return v[-1], (v[:-1] * dt + (2 * f[:-1] + f[1:]) * dt**2 / 6).sum(0)


class Inertia:
    # what the sensors add to the doubt: rad and mm/s after one second, and of the turn the gyroscope's scale
    turn_noise, turn_scale, speed_noise, bias_walk = np.radians(0.05), 0.004, 4.0, 5.0

    def __init__(self, gyro, acc):
        self.gyro, self.acc = gyro, acc
        self.t = None

    def start(self, pose, t):
        """At rest or not, from a first pose: gravity is what is felt, give or take the hand's own push."""
        self.R, self.p, self.v, self.b, self.t = np.array(pose[0]), self._sensor(pose), np.zeros(3), np.zeros(3), t
        felt = self.acc.between(t - 0.1, t + 0.0)[1].mean(0)
        g = -self.R.T @ felt
        self.g = g * G / np.linalg.norm(g)
        self.P = np.diag(np.repeat([np.radians(0.1), 0.5, 300.0, 200.0, 1000.0], 3) ** 2)
        # how strong gravity is, is known; which way it points is what the hand's push hides
        down = self.g / G
        self.P[DOWN, DOWN] -= (1000.0**2 - 50.0**2) * np.outer(down, down)

    def tells(self, t):
        """Whether both sensors tell of all the time from the state's to `t`."""
        return self.t is not None and self.gyro.covers(self.t, t) and self.acc.covers(self.t, t)

    def _sensor(self, pose):
        return pose[0].T @ (self.acc.lever - pose[1])

    def _swing(self, w):
        """How fast the sensor goes about the lens while the phone turns at `w` (rad/s, the camera's axes): mm/s in the board's frame."""
        return self.R.T @ np.cross(w, self.acc.lever)

    def speed(self, w):
        """The lens's while the phone turns at `w`, mm/s in the board's frame; `v` is the sensor's."""
        return self.v - self._swing(w)

    def pose(self):
        return self.R, self.acc.lever - self.R @ self.p

    def advance(self, t):
        """On to the time `t` by the sensors alone."""
        dt = t - self.t
        when, felt = self.acc.between(self.t, t)
        turns = self.gyro.turn(self.t, when)
        to_board = np.einsum("ji,nkj->nik", self.R, turns)
        a = np.einsum("nij,nj->ni", to_board, felt - self.b)
        (v, p), (Sv, Sp) = twice(a, when), twice(to_board, when)
        F = np.eye(15)
        F[TURN, TURN] = turns[-1]
        F[SPEED, TURN], F[PLACE, TURN] = skew(v) @ self.R.T, skew(p) @ self.R.T
        F[SPEED, BIAS], F[PLACE, BIAS] = -Sv, -Sp
        F[SPEED, DOWN], F[PLACE, DOWN] = np.eye(3) * dt, np.eye(3) * dt**2 / 2
        F[PLACE, SPEED] = np.eye(3) * dt
        self.p = self.p + self.v * dt + self.g * dt**2 / 2 + p
        self.v = self.v + self.g * dt + v
        self.R = ortho(turns[-1] @ self.R)
        self.P = F @ self.P @ F.T
        turned = np.linalg.norm(log(turns[-1]))
        i = np.arange(3)
        self.P[i, i] += self.turn_noise**2 * dt + (self.turn_scale * turned) ** 2
        q = self.speed_noise**2
        self.P[3 + i, 3 + i] += q * dt**3 / 3
        self.P[6 + i, 6 + i] += q * dt
        self.P[3 + i, 6 + i] += q * dt**2 / 2
        self.P[6 + i, 3 + i] += q * dt**2 / 2
        self.P[9 + i, 9 + i] += self.bias_walk**2 * dt
        self.t = t

    def put(self, pose):
        """The pose of this time better told, with no more known of it."""
        self.R, self.p = np.array(pose[0]), self._sensor(pose)

    def surprise(self, pose, cov):
        """How far, in sigmas, a pose known by its picture to `cov` is from where the sensors put it."""
        dR = pose[0] @ self.R.T
        x = np.r_[log(dR), pose[1] - dR @ self.pose()[1]]
        return float(np.sqrt(x @ np.linalg.solve(self.doubt() + cov, x)))

    def again(self, pose, t, cov, speed=None, w=None):
        """Found at `t`, known by its picture to `cov`, after the sensors were silent, or lost for so long that where they put
        it means nothing. The bias and gravity stay, and the speed, unless the lens's `speed` and the turning `w` are told:
        roughly known."""
        if self.t is None:
            if self.acc.covers(t - 0.1, t):
                self.start(pose, t)
            return
        self.put(pose)
        self.t = t
        if speed is not None:
            self.v = speed + self._swing(w)
        # the pose's errors as the state's: `_to_pose` the other way round
        M = np.block([[np.eye(3), np.zeros((3, 3))], [self.R.T @ skew(self.acc.lever), -self.R.T]])
        self.P[:9] = self.P[:, :9] = 0
        self.P[:6, :6] = M @ cov @ M.T
        self.P[SPEED, SPEED] = 300.0**2 * np.eye(3)

    def _to_pose(self):
        """The state's errors as the pose's, as `solve_pose` counts them: rad, and mm in the camera's frame."""
        J = np.zeros((6, 15))
        J[:3, TURN], J[3:, TURN], J[3:, PLACE] = np.eye(3), skew(self.acc.lever), -self.R
        return J

    def doubt(self):
        """The pose's covariance (6x6; rad, mm)."""
        J = self._to_pose()
        return J @ self.P @ J.T

    def correct(self, pose, cov):
        """The pose found at this time, with the covariance it has now that both the sensors and the picture have told."""
        J, S = self._to_pose(), self.doubt()
        K = np.linalg.solve(S, J @ self.P).T
        dR = pose[0] @ self.R.T
        x = K @ np.r_[log(dR), pose[1] - dR @ self.pose()[1]]
        self.P = self.P - K @ (S - cov) @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.put(pose)
        self.v, self.b, self.g = self.v + x[SPEED], self.b + x[BIAS], self.g + x[DOWN]


def fused(S, M):
    """The covariance of two that agree: the sensors' and the picture's."""
    return S @ np.linalg.solve(S + M, M)
