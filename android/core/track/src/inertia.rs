//! The camera's place carried by the accelerometer between pictures, and
//! through those that give no pose.
//!
//! A small Kalman filter: the camera's turn, the sensor's place and velocity,
//! the accelerometer's bias and gravity in the board's frame. The gyroscope
//! and the accelerometer carry it on to the next picture and say how well it
//! is known there; the pose fitted in that picture corrects all of it.
//! Gravity, the bias and the velocity are learnt from the board's poses, in
//! a second or two of them.

use scan_algo::geom::{M3, Pose, V3, add, cross, dot, mat_mul, mat_t_vec, mat_vec, norm, scale, sub, transpose};

use crate::geom::{apart, log, ortho, skew};
use crate::gyro::{Gyro, Samples};
use crate::mat::{self, M};

/// mm/s2
const G: f64 = 9810.0;
/// Where each is in the state.
const TURN: usize = 0;
const PLACE: usize = 3;
const SPEED: usize = 6;
const BIAS: usize = 9;
const DOWN: usize = 12;

/// What the sensors add to the doubt: rad and mm/s after one second, and of the turn the gyroscope's scale.
const TURN_NOISE: f64 = 0.05 * std::f64::consts::PI / 180.0;
const TURN_SCALE: f64 = 0.004;
const SPEED_NOISE: f64 = 4.0;
const BIAS_WALK: f64 = 5.0;

#[derive(Clone, Debug)]
pub struct Accelerometer {
    /// The camera's axes from the sensor's, its scale in them.
    pub axes: M3,
    /// The sensor from the lens, mm, in the camera's frame.
    pub lever: V3,
    /// `t_sensor = t_camera + late`.
    pub late: f64,
    /// What each sample felt, mm/s2 in the camera's axes.
    s: Samples<V3>,
}

impl Accelerometer {
    pub fn new(axes: M3, lever: V3, late: f64) -> Accelerometer {
        Accelerometer { axes, lever, late, s: Samples::default() }
    }

    /// `raw`: mm/s2 in the sensor's axes.
    pub fn push(&mut self, t: f64, raw: V3) {
        if self.s.fresh(t, raw) {
            self.s.push(t, mat_vec(&self.axes, raw));
        }
    }

    pub fn covers(&self, t0: f64, t1: f64) -> bool {
        self.s.unbroken(t0 + self.late, t1 + self.late)
    }

    /// The times from `t0` to `t1` with the samples between them, and what was felt then.
    fn between(&self, t0: f64, t1: f64) -> Vec<(f64, V3)> {
        let (a, b) = (self.s.t.partition_point(|x| *x - self.late <= t0), self.s.t.partition_point(|x| *x - self.late <= t1));
        let at = |t: f64| {
            let i = self.s.before(t + self.late);
            let k = (t + self.late - self.s.t[i]) / (self.s.t[i + 1] - self.s.t[i]);
            (t, add(scale(self.s.v[i], 1.0 - k), scale(self.s.v[i + 1], k)))
        };
        let mut o = vec![at(t0)];
        o.extend((a..b).map(|i| (self.s.t[i] - self.late, self.s.v[i])).filter(|(t, _)| *t > t0 && *t < t1));
        o.push(at(t1));
        o
    }
}

/// What the filter believes at the time `t`.
#[derive(Clone, Debug)]
struct State {
    t: f64,
    r: M3,
    /// The sensor's place, and its velocity, in the board's frame.
    p: V3,
    v: V3,
    bias: V3,
    g: V3,
    cov: M<15, 15>,
}

#[derive(Clone, Debug)]
pub struct Inertia {
    pub acc: Accelerometer,
    state: Option<State>,
}

impl Inertia {
    pub fn new(acc: Accelerometer) -> Inertia {
        Inertia { acc, state: None }
    }

    /// Believes nothing any more; the next pose begins anew.
    pub fn forget(&mut self) {
        self.state = None;
    }

    /// The time of what it believes.
    pub fn t(&self) -> Option<f64> {
        self.state.as_ref().map(|s| s.t)
    }

    fn sensor(&self, pose: &Pose) -> V3 {
        mat_t_vec(&pose.r, sub(self.acc.lever, pose.t))
    }

    /// At rest or not, from a first pose: gravity is what is felt, give or take the hand's own push.
    fn start(&mut self, pose: &Pose, t: f64) {
        let felt = self.acc.between(t - 0.1, t);
        let mean = scale(felt.iter().fold([0.0; 3], |s, f| add(s, f.1)), 1.0 / felt.len() as f64);
        let g = scale(mat_t_vec(&pose.r, mean), -1.0);
        let down = scale(g, 1.0 / norm(g).max(1e-9));
        let each = [0.1f64.to_radians(), 0.5, 300.0, 200.0, 1000.0];
        let mut cov = mat::diag(std::array::from_fn(|i| each[i / 3] * each[i / 3]));
        // how strong gravity is, is known; which way it points is what the hand's push hides
        for i in 0..3 {
            for j in 0..3 {
                cov[DOWN + i][DOWN + j] -= (1000.0 * 1000.0 - 50.0 * 50.0) * down[i] * down[j];
            }
        }
        self.state = Some(State { t, r: pose.r, p: self.sensor(pose), v: [0.0; 3], bias: [0.0; 3], g: scale(down, G), cov });
    }

    /// The turn of a camera at `t` in a frame whose z points down, by what was felt just before, give or take the hand's own push: what lies
    /// ahead of it is along the frame's x, or what is above it in the picture where it looks straight down or up. `None` where that is not as
    /// strong as gravity is: the phone falls or is shaken, or the sensor tells nothing.
    pub fn level(&self, t: f64) -> Option<M3> {
        const OVER_S: f64 = 0.3;
        if !self.acc.covers(t - OVER_S, t) {
            return None;
        }
        let felt = self.acc.between(t - OVER_S, t);
        let g = scale(felt.iter().fold([0.0; 3], |s, f| sub(s, f.1)), 1.0 / felt.len() as f64);
        if !(0.8 * G..1.2 * G).contains(&norm(g)) {
            return None;
        }
        let unit = |v: V3| scale(v, 1.0 / norm(v).max(1e-9));
        let down = unit(g);
        let flat = |v: V3| sub(v, scale(down, dot(v, down)));
        let ahead = flat([0.0, 0.0, 1.0]);
        let x = unit(if norm(ahead) > 0.3 { ahead } else { flat([0.0, -1.0, 0.0]) });
        let y = cross(down, x);
        Some(std::array::from_fn(|i| [x[i], y[i], down[i]]))
    }

    /// Whether both sensors tell of all the time from the state's to `t`.
    pub fn tells(&self, gyro: &Gyro, t: f64) -> bool {
        self.state.as_ref().is_some_and(|s| gyro.covers(s.t, t) && self.acc.covers(s.t, t))
    }

    /// How fast the lens goes while the phone turns at `w` (rad/s, the camera's axes), mm/s in the board's frame.
    pub fn speed(&self, w: V3) -> V3 {
        self.state.as_ref().map_or([0.0; 3], |s| sub(s.v, mat_t_vec(&s.r, cross(w, self.acc.lever))))
    }

    pub fn pose(&self) -> Option<Pose> {
        self.state.as_ref().map(|s| Pose { r: s.r, t: sub(self.acc.lever, mat_vec(&s.r, s.p)) })
    }

    /// On to the time `t` by the sensors alone.
    pub fn advance(&mut self, gyro: &Gyro, t: f64) {
        let Some(s) = &mut self.state else { return };
        let dt = t - s.t;
        if dt <= 0.0 {
            return;
        }
        let felt = self.acc.between(s.t, t);
        let (mut v, mut p, mut sv, mut sp) = ([0.0; 3], [0.0; 3], [[0.0; 3]; 3], [[0.0; 3]; 3]);
        // the state's rotation turned to each sample's time; the last one's turn is the frame's
        let mut last: Option<(f64, V3, M3)> = None;
        let mut turn = scan_algo::geom::IDENTITY;
        for (at, f) in &felt {
            turn = gyro.turn(s.t, *at);
            let to_board = transpose(&mat_mul(&turn, &s.r));
            let a = mat_vec(&to_board, sub(*f, s.bias));
            if let Some((t0, a0, b0)) = last {
                let h = at - t0;
                p = add(p, add(scale(v, h), scale(add(scale(a0, 2.0), a), h * h / 6.0)));
                sp = mat::add(&sp, &mat::add(&mat::scaled(&sv, h), &mat::scaled(&mat::add(&mat::scaled(&b0, 2.0), &to_board), h * h / 6.0)));
                v = add(v, scale(add(a0, a), 0.5 * h));
                sv = mat::add(&sv, &mat::scaled(&mat::add(&b0, &to_board), 0.5 * h));
            }
            last = Some((*at, a, to_board));
        }
        let mut f = mat::eye::<15>();
        let rt = transpose(&s.r);
        mat::put(&mut f, TURN, TURN, &turn);
        mat::put(&mut f, SPEED, TURN, &mat_mul(&skew(v), &rt));
        mat::put(&mut f, PLACE, TURN, &mat_mul(&skew(p), &rt));
        mat::put(&mut f, SPEED, BIAS, &mat::scaled(&sv, -1.0));
        mat::put(&mut f, PLACE, BIAS, &mat::scaled(&sp, -1.0));
        mat::put(&mut f, SPEED, DOWN, &mat::diag([dt; 3]));
        mat::put(&mut f, PLACE, DOWN, &mat::diag([0.5 * dt * dt; 3]));
        mat::put(&mut f, PLACE, SPEED, &mat::diag([dt; 3]));
        s.p = add(add(s.p, scale(s.v, dt)), add(scale(s.g, 0.5 * dt * dt), p));
        s.v = add(add(s.v, scale(s.g, dt)), v);
        s.r = ortho(&mat_mul(&turn, &s.r));
        s.cov = mat::around(&f, &s.cov);
        let turned = norm(log(&turn));
        let q = SPEED_NOISE * SPEED_NOISE;
        for i in 0..3 {
            s.cov[i][i] += TURN_NOISE * TURN_NOISE * dt + (TURN_SCALE * turned).powi(2);
            s.cov[PLACE + i][PLACE + i] += q * dt * dt * dt / 3.0;
            s.cov[SPEED + i][SPEED + i] += q * dt;
            s.cov[PLACE + i][SPEED + i] += q * dt * dt / 2.0;
            s.cov[SPEED + i][PLACE + i] += q * dt * dt / 2.0;
            s.cov[BIAS + i][BIAS + i] += BIAS_WALK * BIAS_WALK * dt;
        }
        s.t = t;
    }

    /// The pose of this time better told, with no more known of it.
    pub fn put(&mut self, pose: &Pose) {
        let p = self.sensor(pose);
        if let Some(s) = &mut self.state {
            (s.r, s.p) = (pose.r, p);
        }
    }

    /// How far, in sigmas, a pose known by its picture to `cov` is from where the sensors put it.
    pub fn surprise(&self, pose: &Pose, cov: &M<6, 6>) -> f64 {
        let Some(own) = self.pose() else { return 0.0 };
        let x = apart(pose, &own);
        mat::solve_vec(&mat::add(&self.doubt(), cov), &x).map_or(f64::INFINITY, |y| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>().max(0.0).sqrt())
    }

    /// Found at `t`, known by its picture to `cov`, after the sensors were silent, or lost for so long that where they put it
    /// means nothing. The bias and gravity stay, and the speed, unless the lens's speed and the turning are told: roughly known.
    pub fn again(&mut self, pose: &Pose, t: f64, cov: &M<6, 6>, speed: Option<(V3, V3)>) {
        if self.state.is_none() {
            if self.acc.covers(t - 0.1, t) {
                self.start(pose, t);
            }
            return;
        }
        self.put(pose);
        let lever = self.acc.lever;
        let Some(s) = &mut self.state else { return };
        s.t = t;
        if let Some((v, w)) = speed {
            s.v = add(v, mat_t_vec(&s.r, cross(w, lever)));
        }
        // the pose's errors as the state's: `to_pose` the other way round
        let rt = transpose(&s.r);
        let mut m = [[0.0; 6]; 6];
        mat::put(&mut m, 0, 0, &mat::eye::<3>());
        mat::put(&mut m, 3, 0, &mat_mul(&rt, &skew(lever)));
        mat::put(&mut m, 3, 3, &mat::scaled(&rt, -1.0));
        for i in 0..15 {
            for j in 0..9 {
                s.cov[i][j] = 0.0;
                s.cov[j][i] = 0.0;
            }
        }
        mat::put(&mut s.cov, 0, 0, &mat::around(&m, cov));
        mat::put(&mut s.cov, SPEED, SPEED, &mat::diag([300.0 * 300.0; 3]));
    }

    /// The state's errors as the pose's, as `solve_pose` counts them: rad, and mm in the camera's frame.
    fn to_pose(&self, r: &M3) -> M<6, 15> {
        let mut j = [[0.0; 15]; 6];
        mat::put(&mut j, 0, TURN, &mat::eye::<3>());
        mat::put(&mut j, 3, TURN, &skew(self.acc.lever));
        mat::put(&mut j, 3, PLACE, &mat::scaled(r, -1.0));
        j
    }

    /// The pose's covariance (rad, mm).
    pub fn doubt(&self) -> M<6, 6> {
        self.state.as_ref().map_or([[0.0; 6]; 6], |s| mat::around(&self.to_pose(&s.r), &s.cov))
    }

    /// The pose found at this time, with the covariance it has now that both the sensors and the picture have told.
    pub fn correct(&mut self, pose: &Pose, cov: &M<6, 6>) {
        let Some(own) = self.pose() else { return };
        let doubt = self.doubt();
        let Some(s) = &self.state else { return };
        let j = self.to_pose(&s.r);
        let Some(k) = mat::solve(&doubt, &mat::mul(&j, &s.cov)) else { return };
        let k = mat::tr(&k);
        let x = mat::vec_mul(&k, &apart(pose, &own));
        let left = mat::sub(&s.cov, &mat::around(&k, &mat::sub(&doubt, cov)));
        self.put(pose);
        let Some(s) = &mut self.state else { return };
        s.cov = mat::scaled(&mat::add(&left, &mat::tr(&left)), 0.5);
        let of = |i: usize| [x[i], x[i + 1], x[i + 2]];
        (s.v, s.bias, s.g) = (add(s.v, of(SPEED)), add(s.bias, of(BIAS)), add(s.g, of(DOWN)));
    }

    /// All it believes, in another frame: `x_new = by.to_cam(x)`.
    pub fn moved(&mut self, by: &Pose) {
        let Some(s) = &mut self.state else { return };
        s.r = ortho(&mat_mul(&s.r, &transpose(&by.r)));
        (s.p, s.v, s.g) = (by.to_cam(s.p), mat_vec(&by.r, s.v), mat_vec(&by.r, s.g));
        let mut m = mat::eye::<15>();
        for k in [PLACE, SPEED, DOWN] {
            mat::put(&mut m, k, k, &by.r);
        }
        s.cov = mat::around(&m, &s.cov);
    }

    /// Which way it is believed to pull, a unit vector.
    pub fn down(&self) -> Option<V3> {
        self.state.as_ref().map(|s| scale(s.g, 1.0 / norm(s.g).max(1e-9)))
    }

    /// How strong gravity is believed to be, for a check.
    pub fn gravity(&self) -> Option<f64> {
        self.state.as_ref().map(|s| dot(s.g, s.g).sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scan_algo::geom::IDENTITY;

    fn felt(v: V3) -> Accelerometer {
        let mut a = Accelerometer::new(IDENTITY, [0.0; 3], 0.0);
        (0..100).for_each(|i| a.push(i as f64 / 200.0, add(v, [0.0, 0.0, if i % 2 == 0 { 1.0 } else { -1.0 }])));
        a
    }

    /// The camera level, on its side and looking straight down: down is down, and x is where it looks, or what is above it in the picture.
    #[test]
    fn a_camera_at_rest_is_told_which_way_is_down() {
        for (down, ahead) in [([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), ([0.0, 0.0, 1.0], [0.0, -1.0, 0.0])] {
            let r = Inertia::new(felt(scale(down, -G))).level(0.45).unwrap();
            let of = |k: usize| [r[0][k], r[1][k], r[2][k]];
            let same = |a: V3, b: V3| norm(sub(a, b)) < 1e-3;
            assert!(same(of(2), down) && same(of(0), ahead) && same(cross(of(0), of(1)), of(2)), "{r:?}");
        }
    }

    #[test]
    fn a_sensor_that_does_not_feel_the_earth_tells_no_down() {
        for v in [[0.0; 3], [0.0, -0.5 * G, 0.0], [0.0, -1.6 * G, 0.0]] {
            assert!(Inertia::new(felt(v)).level(0.45).is_none());
        }
        assert!(Inertia::new(felt([0.0, -G, 0.0])).level(9.0).is_none(), "nothing was told of then");
    }
}
