//! The camera, a rolling shutter's rows and the pose fitted to points.
//!
//! A pose maps the board's frame (mm) into the camera's: `x_cam = R x + t`,
//! both frames OpenCV's, so what stands on the board is at z < 0. A frame's
//! pose is the one of its middle row. A static point is seen by row y at
//! `tau = readout ((y + 0.5) / h - 0.5)` after it, when the camera has turned
//! by `w tau` and moved by `v tau`, both in its own frame:
//! `x_cam(tau) = Exp(-w tau) x_cam - v tau`.

use scan_algo::geom::{Intrinsics, M3, Pose, V3, add, cross, mat_from_quat, mat_mul, mat_vec, norm, quat_from_mat, rodrigues, scale, sub, transpose};

use crate::mat::{self, M};

pub type V2 = [f64; 2];
pub type M2 = M<2, 2>;

/// The rotation vector of a rotation.
pub fn log(m: &M3) -> V3 {
    let q = quat_from_mat(m);
    let v = [q[1], q[2], q[3]];
    let s = norm(v);
    scale(v, if s < 1e-12 { 2.0 } else { 2.0 * s.atan2(q[0]) / s })
}

/// A rotation that small errors have bent, a rotation again.
pub fn ortho(m: &M3) -> M3 {
    mat_from_quat(quat_from_mat(m))
}

pub fn skew(v: V3) -> M3 {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// The camera at one size of picture.
#[derive(Clone, Debug)]
pub struct Camera {
    pub k: Intrinsics,
    pub w: usize,
    pub h: usize,
    /// Past this radius, squared, the lens's polynomial turns back.
    fold2: f64,
}

impl Camera {
    /// `k` as it is for a picture of `w` x `h`.
    pub fn new(k: &Intrinsics, w: usize, h: usize) -> Camera {
        let k = k.for_frame(w as u32, h as u32);
        let [k1, k2, _, _, k3] = k.dist;
        let fold2 = (0..=3000)
            .map(|i| (i as f64 * 1e-3).powi(2))
            .find(|r2| 1.0 + r2 * (3.0 * k1 + r2 * (5.0 * k2 + r2 * 7.0 * k3)) <= 0.0)
            .unwrap_or(f64::INFINITY);
        Camera { k, w, h, fold2 }
    }

    pub fn f(&self) -> f64 {
        0.5 * (self.k.fx + self.k.fy)
    }

    /// A pixel's undistorted (x/z, y/z).
    pub fn ray(&self, px: V2) -> V2 {
        let [k1, k2, p1, p2, k3] = self.k.dist;
        let (xd, yd) = ((px[0] - self.k.cx) / self.k.fx, (px[1] - self.k.cy) / self.k.fy);
        let (mut x, mut y) = (xd, yd);
        for _ in 0..25 {
            let r2 = (x * x + y * y).min(self.fold2);
            let d = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
            let (nx, ny) = ((xd - 2.0 * p1 * x * y - p2 * (r2 + 2.0 * x * x)) / d, (yd - p1 * (r2 + 2.0 * y * y) - 2.0 * p2 * x * y) / d);
            let step = (nx - x).abs() + (ny - y).abs();
            (x, y) = (nx, ny);
            if step < 1e-10 {
                break;
            }
        }
        [x, y]
    }

    /// Where a point of the camera's frame is seen; one behind it, or past the lens's turning back, is far outside.
    pub fn pixel(&self, x: V3) -> V2 {
        const OUT: V2 = [-1e6, -1e6];
        if x[2].is_nan() || x[2] <= 1.0 {
            return OUT;
        }
        let (u, v) = (x[0] / x[2], x[1] / x[2]);
        let r2 = u * u + v * v;
        if r2.is_nan() || r2 >= self.fold2 {
            return OUT;
        }
        let [k1, k2, p1, p2, k3] = self.k.dist;
        let d = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        let a = u * d + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u);
        let b = v * d + p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v;
        [self.k.fx * a + self.k.cx, self.k.fy * b + self.k.cy]
    }
}

/// The camera's turn (rad/s) and speed (mm/s) in its own frame, and how long the frame was read, s.
#[derive(Clone, Copy, Debug, Default)]
pub struct Motion {
    pub w: V3,
    pub v: V3,
    pub readout: f64,
}

pub const STILL: Motion = Motion { w: [0.0; 3], v: [0.0; 3], readout: 0.0 };

impl Motion {
    pub fn tau(&self, y: f64, h: usize) -> f64 {
        self.readout * ((y + 0.5) / h as f64 - 0.5)
    }

    /// A point of the frame's pose, as row `y` saw it.
    pub fn at_row(&self, x: V3, y: f64, h: usize) -> V3 {
        if self.readout == 0.0 {
            return x;
        }
        let t = self.tau(y, h);
        sub(mat_vec(&rodrigues(scale(self.w, -t)), x), scale(self.v, t))
    }

    /// A point as row `y` saw it, of the frame's pose.
    pub fn of_row(&self, x: V3, y: f64, h: usize) -> V3 {
        if self.readout == 0.0 {
            return x;
        }
        let t = self.tau(y, h);
        mat_vec(&rodrigues(scale(self.w, t)), add(x, scale(self.v, t)))
    }
}

/// Where `x`, a point of the board's frame, is seen, by the row it falls on.
pub fn project(cam: &Camera, pose: &Pose, x: V3, m: &Motion) -> V2 {
    let xc = pose.to_cam(x);
    let mut px = cam.pixel(xc);
    if m.readout != 0.0 {
        for _ in 0..2 {
            px = cam.pixel(m.at_row(xc, px[1].clamp(0.0, cam.h as f64), cam.h));
        }
    }
    px
}

pub fn distance(a: V2, b: V2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// `r' W r`
#[inline]
pub fn square(r: V2, w: &M2) -> f64 {
    r[0] * (w[0][0] * r[0] + w[0][1] * r[1]) + r[1] * (w[1][0] * r[0] + w[1][1] * r[1])
}

/// d(px)/d(turn and shift of the camera) and d(px)/d(the point, in the camera's frame) of a point at `y` in it.
#[inline]
pub fn slopes(f: f64, y: V3) -> (M<2, 6>, M<2, 3>) {
    let iz = 1.0 / y[2].max(1.0);
    let j = [[f * iz, 0.0, -f * y[0] * iz * iz], [0.0, f * iz, -f * y[1] * iz * iz]];
    let turn = j.map(|r| cross(y, r));
    let mut c = [[0.0; 6]; 2];
    for i in 0..2 {
        c[i][..3].copy_from_slice(&turn[i]);
        c[i][3..].copy_from_slice(&j[i]);
    }
    (c, j)
}

/// `h += j' w j`, `g += j' w r`
#[inline]
pub fn pull<const N: usize>(h: &mut M<N, N>, g: &mut [f64; N], j: &M<2, N>, w: &M2, r: V2) {
    for a in 0..N {
        let (p, q) = (j[0][a] * w[0][0] + j[1][a] * w[1][0], j[0][a] * w[0][1] + j[1][a] * w[1][1]);
        g[a] += p * r[0] + q * r[1];
        for b in 0..N {
            h[a][b] += p * j[0][b] + q * j[1][b];
        }
    }
}

pub struct Solved {
    pub pose: Pose,
    /// Each point's error, px.
    pub error: Vec<f64>,
    /// What the points and the prior tell of the pose (rad, mm).
    pub info: M<6, 6>,
}

/// The pose that sees `x[i]` at `px[i]`, from `start`: Gauss-Newton with Cauchy weights of scale `robust`. `w` is what is
/// known of each place (1/px2); `prior` a pose and its information.
#[allow(clippy::too_many_arguments)]
pub fn solve_pose(cam: &Camera, x: &[V3], px: &[V2], start: &Pose, m: &Motion, w: &[M2], prior: Option<(&Pose, &M<6, 6>)>, robust: f64) -> Solved {
    let (mut r, mut t, f) = (start.r, start.t, cam.f());
    let z: Vec<V2> = px.iter().map(|p| cam.ray(*p)).collect();
    // each row's turn, once
    let rows: Vec<Option<(M3, V3)>> = px
        .iter()
        .map(|p| {
            (m.readout != 0.0).then(|| {
                let tau = m.tau(p[1], cam.h);
                (rodrigues(scale(m.w, -tau)), scale(m.v, tau))
            })
        })
        .collect();
    let mut info = [[0.0; 6]; 6];
    for _ in 0..12 {
        let (mut h, mut g) = ([[0.0; 6]; 6], [0.0; 6]);
        for i in 0..x.len() {
            let mut xc = add(mat_vec(&r, x[i]), t);
            if let Some((turn, shift)) = &rows[i] {
                xc = sub(mat_vec(turn, xc), *shift);
            }
            let iz = 1.0 / xc[2].max(1.0);
            let e = [f * (xc[0] * iz - z[i][0]), f * (xc[1] * iz - z[i][1])];
            let k = 1.0 / (1.0 + square(e, &w[i]) / (robust * robust));
            pull(&mut h, &mut g, &slopes(f, xc).0, &mat::scaled(&w[i], k), e);
        }
        if let Some((p, info0)) = prior {
            let d_r = mat_mul(&r, &transpose(&p.r));
            let (a, b) = (log(&d_r), sub(t, mat_vec(&d_r, p.t)));
            let d = mat::vec_mul(info0, &[a[0], a[1], a[2], b[0], b[1], b[2]]);
            h = mat::add(&h, info0);
            g.iter_mut().zip(d).for_each(|(g, d)| *g += d);
        }
        info = h;
        for (i, row) in h.iter_mut().enumerate() {
            row[i] += 1e-9 * row[i] + 1e-12;
        }
        let Some(s) = mat::solve_vec(&h, &g) else { break };
        let turn = rodrigues([-s[0], -s[1], -s[2]]);
        (r, t) = (ortho(&mat_mul(&turn, &r)), sub(mat_vec(&turn, t), [s[3], s[4], s[5]]));
        if s[..3].iter().all(|v| v.abs() < 1e-8) && s[3..].iter().all(|v| v.abs() < 1e-5) {
            break;
        }
    }
    let pose = Pose { r, t };
    let error = x.iter().zip(px).map(|(x, p)| distance(project(cam, &pose, *x, m), *p)).collect();
    Solved { pose, error, info }
}

/// The turn (as a rotation vector) and the shift that take the pose `a` to `b`, as [`solve_pose`] counts a pose's error.
pub fn apart(b: &Pose, a: &Pose) -> [f64; 6] {
    let d_r = mat_mul(&b.r, &transpose(&a.r));
    let (w, s) = (log(&d_r), sub(b.t, mat_vec(&d_r, a.t)));
    [w[0], w[1], w[2], s[0], s[1], s[2]]
}

/// The covariance of two that agree: `s` and `m`.
pub fn fused(s: &M<6, 6>, m: &M<6, 6>) -> M<6, 6> {
    mat::solve(&mat::add(s, m), m).map_or(*s, |x| mat::mul(s, &x))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn camera() -> Camera {
        Camera::new(&Intrinsics { fx: 729.0, fy: 725.5, cx: 480.0, cy: 360.0, dist: [0.162, -0.375, 0.0, 0.0, 0.0], width: 960.0, height: 720.0 }, 960, 720)
    }

    pub fn looking(r: M3, c: V3) -> Pose {
        Pose { r, t: scale(mat_vec(&r, c), -1.0) }
    }

    #[test]
    fn a_pose_comes_back_through_the_rolling_shutter_and_not_without_it() {
        let cam = camera();
        let pose = looking(rodrigues([0.3, -0.2, 0.1]), [150.0, 200.0, -420.0]);
        let m = Motion { w: [0.1, -0.2, 0.15], v: [40.0, -20.0, 10.0], readout: 0.02 };
        let mut rng = crate::rng::Rng(7);
        let (mut x, mut px) = (Vec::new(), Vec::new());
        while x.len() < 150 {
            let p = [rng.within(-100.0, 360.0), rng.within(-100.0, 450.0), rng.within(-120.0, 0.0)];
            let q = project(&cam, &pose, p, &m);
            if q[0] > 5.0 && q[1] > 5.0 && q[0] < 955.0 && q[1] < 715.0 {
                x.push(p);
                px.push(q);
            }
        }
        let turn = rodrigues([0.02, -0.01, 0.03]);
        let start = Pose { r: mat_mul(&turn, &pose.r), t: add(pose.t, [5.0, -4.0, 8.0]) };
        let w = vec![mat::eye(); x.len()];
        let off = |m: &Motion| {
            let s = solve_pose(&cam, &x, &px, &start, m, &w, None, 1.5);
            x.iter().map(|p| norm(sub(s.pose.to_board(pose.to_cam(*p)), *p))).fold(0.0, f64::max)
        };
        assert!(off(&m) < 1e-3 && off(&STILL) > 0.3);
    }

    #[test]
    fn rays_are_the_pixels_inverse_and_a_far_point_does_not_fold_into_the_picture() {
        let cam = camera();
        for (u, v) in (60..900).step_by(40).flat_map(|u| (60..660).step_by(40).map(move |v| (u as f64, v as f64))) {
            let z = cam.ray([u, v]);
            assert!(distance(cam.pixel([z[0] * 250.0, z[1] * 250.0, 250.0]), [u, v]) < 1e-6);
        }
        assert!(cam.pixel([900.0, 700.0, 300.0])[0] < -1e5 && cam.pixel([0.0, 0.0, -5.0])[0] < -1e5);
        let r = rodrigues([0.4, -1.1, 0.3]);
        assert!(norm(sub(log(&r), [0.4, -1.1, 0.3])) < 1e-12 && norm(log(&rodrigues([1e-9, 0.0, 0.0]))) < 2e-9);
    }
}
