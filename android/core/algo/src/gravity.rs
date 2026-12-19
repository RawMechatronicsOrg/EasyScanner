//! Gravity as a witness of the camera's tilt.
//!
//! The board lies still, so "down" is one fixed direction in its frame. Once
//! that direction is learned, every pose says where down should be in the
//! camera, and the accelerometer says where it is. The gyroscope's check
//! ([`crate::imu::RotationCheck`]) compares a frame with the frames before
//! it and so follows a pose that was wrong from the start; gravity does not
//! drift and does not forget. It sees the tilt only: a turn about the
//! vertical leaves it as it was.
//!
//! The accelerometer feels the hand as well. Its reading counts as gravity
//! only when it is as long as gravity and steady over a tenth of a second.

use std::collections::VecDeque;

use crate::geom::{M3, V3, add, cross, dot, mat_t_vec, mat_vec, norm, normalize, rotation_distance, scale, sub};

/// Standard gravity, m/s².
pub const G: f64 = 9.80665;

/// What is kept of the accelerometer (ns).
const SPAN_NS: i64 = 3_000_000_000;
/// The samples averaged around a frame: this much before it …
const BEFORE_NS: f64 = 100e6;
/// … and after, if they are in yet.
const AFTER_NS: f64 = 30e6;
const MIN_SAMPLES: usize = 5;
/// The mean's length may differ from gravity by this (m/s²): a push along the
/// vertical. Sensors are off by up to ~0.3 themselves.
const LENGTH_TOL: f64 = 0.5;
/// Largest rms of the samples about their mean (m/s²): a shaking hand.
const STEADY_RMS: f64 = 0.6;

/// The accelerometer's last seconds.
#[derive(Clone, Debug, Default)]
pub struct AccelBuffer {
    s: VecDeque<(i64, V3)>,
}

impl AccelBuffer {
    /// A sample as Android gives it: m/s², +[`G`] along the axis that points up.
    pub fn push(&mut self, t_ns: i64, a: V3) {
        if self.s.back().is_some_and(|l| t_ns <= l.0) || !a.iter().all(|c| c.is_finite()) {
            return;
        }
        self.s.push_back((t_ns, a));
        while self.s.front().is_some_and(|f| f.0 < t_ns - SPAN_NS) {
            self.s.pop_front();
        }
    }

    /// The direction of down in the sensor's axes at `t` (ns, the sensor's
    /// clock); `None` while the phone is being pushed or nothing was measured.
    pub fn down(&self, t: f64) -> Option<V3> {
        let near: Vec<V3> =
            self.s.iter().filter(|s| (t - BEFORE_NS..=t + AFTER_NS).contains(&(s.0 as f64))).map(|s| s.1).collect();
        if near.len() < MIN_SAMPLES {
            return None;
        }
        let n = near.len() as f64;
        let mean = scale(near.iter().fold([0.0; 3], |m, &a| add(m, a)), 1.0 / n);
        let rms = (near.iter().map(|&a| dot(sub(a, mean), sub(a, mean))).sum::<f64>() / n).sqrt();
        ((norm(mean) - G).abs() <= LENGTH_TOL && rms <= STEADY_RMS).then(|| normalize(scale(mean, -1.0)))?
    }
}

/// Readings a direction is learned from …
const LEARN_READINGS: usize = 10;
/// … that agree within this (deg) …
const LEARN_AGREE_DEG: f64 = 3.0;
/// … while the camera turned by at least this (deg): a wrong pose held still
/// agrees with itself.
const LEARN_TURN_DEG: f64 = 3.0;
/// Further than this from what was learned (deg), a reading contradicts it.
pub const CONTRADICTS_DEG: f64 = 5.0;
/// This many contradicting readings in a row that agree with each other: the
/// board was moved, and is learned again.
const MOVED_READINGS: usize = 30;
/// The learned direction follows good readings this fast …
const FOLLOW: f64 = 0.02;
/// … and no further than this from where it started (deg).
const FOLLOW_MAX_DEG: f64 = 2.0;

pub fn angle_deg(a: V3, b: V3) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b)).to_degrees()
}

/// Where down is in the board's frame, learned from trusted poses.
#[derive(Clone, Debug, Default)]
pub struct BoardDown {
    down: Option<V3>,
    first: V3,
    /// Readings (board frame) towards learning, or towards learning anew.
    run: Vec<V3>,
    /// The camera's rotation at the first of them.
    from: Option<M3>,
}

impl BoardDown {
    pub fn down(&self) -> Option<V3> {
        self.down
    }

    /// Forget it: the board is about to be moved.
    pub fn forget(&mut self) {
        *self = BoardDown::default();
    }

    /// How far the board→camera rotation `r` is from holding the board the
    /// way it lies, by the camera's reading of down (deg).
    pub fn error_deg(&self, r: &M3, down_cam: V3) -> Option<f64> {
        self.down.map(|d| angle_deg(mat_vec(r, d), down_cam))
    }

    /// A reading under a pose that is trusted for other reasons.
    pub fn learn(&mut self, r: &M3, down_cam: V3) {
        let Some(new) = normalize(mat_t_vec(r, down_cam)) else { return };
        if let Some(d) = self.down {
            if angle_deg(d, new) <= CONTRADICTS_DEG {
                self.run.clear();
                if let Some(next) = normalize(add(scale(d, 1.0 - FOLLOW), scale(new, FOLLOW)))
                    && angle_deg(next, self.first) <= FOLLOW_MAX_DEG
                {
                    self.down = Some(next);
                }
                return;
            }
        }
        if self.mean().is_some_and(|m| angle_deg(m, new) > LEARN_AGREE_DEG) {
            self.run.clear();
        }
        if self.run.is_empty() {
            self.from = Some(*r);
        }
        self.run.push(new);
        let enough = if self.down.is_some() { MOVED_READINGS } else { LEARN_READINGS };
        let turned = self.from.is_some_and(|f| rotation_distance(&f, r).to_degrees() >= LEARN_TURN_DEG);
        if self.run.len() >= enough && turned {
            self.down = self.mean();
            self.first = self.down.unwrap_or_default();
            self.run.clear();
        }
    }

    fn mean(&self) -> Option<V3> {
        normalize(self.run.iter().fold([0.0; 3], |m, &v| add(m, v)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{mat_mul, rodrigues};

    /// 200 Hz of a phone at rest with `up` along these axes, plus `push(t)`.
    fn rest(up: V3, push: impl Fn(f64) -> V3) -> AccelBuffer {
        let mut b = AccelBuffer::default();
        for i in 0..100 {
            let t = i as f64 * 0.005;
            b.push(i * 5_000_000, add(scale(up, G), push(t)));
        }
        b
    }

    #[test]
    fn reads_down_at_rest_and_not_in_a_push() {
        let up = normalize([0.1, 0.8, 0.5]).unwrap();
        let d = rest(up, |_| [0.0; 3]).down(300e6).unwrap();
        assert!(angle_deg(d, scale(up, -1.0)) < 1e-6);
        assert!(rest(up, |_| scale(up, 1.0)).down(300e6).is_none(), "pushed upwards");
        assert!(rest(up, |t| [2.0 * (60.0 * t).sin(), 0.0, 0.0]).down(300e6).is_none(), "shaken");
        assert!(rest(up, |_| [0.0; 3]).down(2e9).is_none(), "no samples there");
    }

    #[test]
    fn a_flipped_pose_shows_against_gravity() {
        let board = normalize([0.05, -0.1, 1.0]).unwrap();
        let mut b = BoardDown::default();
        let r = |i: usize| rodrigues([0.4 + 0.01 * i as f64, 0.1, 0.0]);
        for i in 0..6 {
            b.learn(&r(i), mat_vec(&r(i), board));
        }
        assert!(b.down().is_none(), "too little turn, too few readings");
        for i in 6..12 {
            b.learn(&r(i), mat_vec(&r(i), board));
        }
        assert!(angle_deg(b.down().unwrap(), board) < 0.01);
        // the other tilt of a near-frontal board
        let flipped = mat_mul(&rodrigues([-0.4, 0.0, 0.0]), &r(5));
        assert!(b.error_deg(&r(5), mat_vec(&r(5), board)).unwrap() < 0.01);
        assert!(b.error_deg(&flipped, mat_vec(&r(5), board)).unwrap() > 20.0);
        // a few wrong poses do not teach it, a board that was moved does
        for _ in 0..5 {
            b.learn(&flipped, mat_vec(&r(5), board));
        }
        assert!(angle_deg(b.down().unwrap(), board) < 0.5);
        let moved = normalize([0.3, 0.1, 1.0]).unwrap();
        for i in 0..MOVED_READINGS {
            b.learn(&r(i), mat_vec(&r(i), moved));
        }
        assert!(angle_deg(b.down().unwrap(), moved) < 0.5);
    }
}
