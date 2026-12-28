//! The camera's turn between any two times, from the phone's gyroscope.
//!
//! The samples come as the stream brings them. How the sensor sits in the
//! phone, how late it is and its bias are the phone's own, found once
//! (`research/boardless/phone.py`).

use scan_algo::geom::{IDENTITY, M3, V3, add, mat_mul, mat_vec, rodrigues, scale, sub, transpose};

use crate::geom::{log, ortho};

/// Older than this, s, nothing is asked for.
const KEEP_S: f64 = 300.0;
/// A sensor silent for longer than this, s, does not tell of that time.
const HOLE_S: f64 = 0.05;

/// Times in order, with what was measured then. A sample that says the same as the one before, to the last digit, is not
/// taken: that is a sensor that hangs, not one that feels, for its noise alone changes them.
#[derive(Clone, Debug, Default)]
pub(crate) struct Samples<T> {
    pub t: Vec<f64>,
    pub v: Vec<T>,
    last: Option<V3>,
}

impl<T> Samples<T> {
    /// Whether the sample is to be taken.
    pub fn fresh(&mut self, t: f64, raw: V3) -> bool {
        if self.last == Some(raw) || self.t.last().is_some_and(|l| t <= *l) || !(t.is_finite() && raw.iter().all(|v| v.is_finite())) {
            return false;
        }
        self.last = Some(raw);
        true
    }

    pub fn push(&mut self, t: f64, v: T) {
        self.t.push(t);
        self.v.push(v);
        if self.t.len() > 4096 && self.t[self.t.len() / 2] < t - KEEP_S {
            let n = self.t.partition_point(|x| *x < t - KEEP_S);
            self.t.drain(..n);
            self.v.drain(..n);
        }
    }

    /// The sample at or before `t`, the first or the last but one at the ends.
    pub fn before(&self, t: f64) -> usize {
        self.t.partition_point(|x| *x <= t).saturating_sub(1).min(self.t.len().saturating_sub(2))
    }

    /// Whether they tell of all the time from `t0` to `t1`, which is not before it.
    pub fn unbroken(&self, t0: f64, t1: f64) -> bool {
        if t0.is_nan() || t1.is_nan() || t1 < t0 {
            return false;
        }
        let (a, b) = (self.t.partition_point(|x| *x <= t0), self.t.partition_point(|x| *x < t1));
        a > 0 && b < self.t.len() && self.t[a - 1..=b].windows(2).all(|w| w[1] - w[0] < HOLE_S)
    }
}

#[derive(Clone, Debug)]
pub struct Gyro {
    /// The camera's axes from the sensor's.
    pub axes: M3,
    /// `t_sensor = t_camera + late`.
    pub late: f64,
    pub bias: V3,
    /// Each sample's turning, rad/s in the camera's axes, and the turn since the first.
    s: Samples<(V3, M3)>,
}

impl Gyro {
    pub fn new(axes: M3, late: f64, bias: V3) -> Gyro {
        Gyro { axes, late, bias, s: Samples::default() }
    }

    /// `t`: s, on the camera's clock but for `late`; `raw`: rad/s in the sensor's axes.
    pub fn push(&mut self, t: f64, raw: V3) {
        if !self.s.fresh(t, raw) {
            return;
        }
        let w = mat_vec(&self.axes, sub(raw, self.bias));
        let q = match (self.s.t.last(), self.s.v.last()) {
            (Some(before), Some((v, q))) => ortho(&mat_mul(&rodrigues(scale(add(w, *v), -0.5 * (t - before))), q)),
            _ => IDENTITY,
        };
        self.s.push(t, (w, q));
    }

    fn at(&self, t: f64) -> M3 {
        if self.s.v.is_empty() {
            return IDENTITY;
        }
        let t = t + self.late;
        let i = self.s.before(t);
        let (w, q) = &self.s.v[i];
        mat_mul(&rodrigues(scale(*w, self.s.t[i] - t)), q)
    }

    /// The camera's rotation at `t1` from the one at `t0`: `R(t1) = turn R(t0)`.
    pub fn turn(&self, t0: f64, t1: f64) -> M3 {
        mat_mul(&self.at(t1), &transpose(&self.at(t0)))
    }

    /// Whether it tells of all the time from `t0` to `t1`.
    pub fn covers(&self, t0: f64, t1: f64) -> bool {
        self.s.unbroken(t0 + self.late, t1 + self.late)
    }

    /// How fast the camera turns about `t`, rad/s in its axes; `None` where it does not tell of all that.
    pub fn rate(&self, t: f64) -> Option<V3> {
        const HALF: f64 = 0.012;
        self.covers(t - HALF, t + HALF).then(|| scale(log(&self.turn(t - HALF, t + HALF)), -0.5 / HALF))
    }
}
