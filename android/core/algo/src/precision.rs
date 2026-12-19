//! How good a pose is, in millimetres where the object stands.
//!
//! A reprojection error says how well the points fit, not what the pose is
//! worth: twelve board corners in one corner of the frame fit as closely as
//! forty spread over it and leave the tilt ten times looser. What counts is
//! how far the pose may put a scanned point off, and that follows from the
//! points' layout and their noise ([`board_sigma_mm`] for a board pose,
//! [`crate::marker_map::MapPose::sigma_mm`] for one from ring markers). It is
//! the iOS app's `poseUncertainty`, in the code both apps share.

use crate::geom::{Intrinsics, M3, Pose, V3, add, cross, dot, mat_t_vec, mat_vec};

/// A chessboard corner is never better located than this (px): corners share
/// the blur and the bend of the board, which the fit does not show.
pub const CORNER_PX: f64 = 0.45;

/// The expected error (mm, 1 sigma) of a board pose, the worst of `probes`
/// ([`crate::volume::Volume::probes`]), from the corners it rests on (board
/// frame, mm, and their pixels) and its reprojection rms (px); the corners
/// are taken to be no better located than `floor_px` ([`CORNER_PX`]). `None`
/// when they do not fix a pose.
pub fn board_sigma_mm(
    k: &Intrinsics,
    pose: &Pose,
    corners: &[(V3, [f64; 2])],
    rms: f64,
    floor_px: f64,
    probes: &[V3],
) -> Option<f64> {
    let pts: Vec<Pt> =
        corners.iter().map(|&(x, uv)| Pt { x, cov: [[0.0; 3]; 3], m: k.undistort(uv[0], uv[1]), id: None }).collect();
    if pts.len() < 4 {
        return None;
    }
    let px = floor_px.max(fit_error(&pts, rms) * 0.5f64.sqrt());
    sigma(&pts, 0.5 * (k.fx + k.fy), pose, px, probes)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pt {
    pub x: V3,
    /// Of `x` (mm²); zero for a board corner.
    pub cov: M3,
    /// Where it was seen, undistorted and normalised.
    pub m: [f64; 2],
    /// The ring marker's number; `None` for a board corner.
    pub id: Option<u32>,
}

pub(crate) type M6 = [[f64; 6]; 6];

/// The normal equations of the reprojection error (px) for a small turn `w`
/// and move `d` of the camera-frame points: `X' = exp(w)·R·X + t + d`.
/// `None` when a point is behind the camera.
pub(crate) fn normal(pts: &[Pt], f: f64, p: &Pose) -> Option<(M6, [f64; 6], f64)> {
    let (mut a, mut b, mut cost) = ([[0.0; 6]; 6], [0.0; 6], 0.0);
    for pt in pts {
        let q = mat_vec(&p.r, pt.x);
        let c = add(q, p.t);
        if c[2] <= 1.0 {
            return None;
        }
        for axis in 0..2 {
            let e = c[axis] / c[2];
            let r = f * (pt.m[axis] - e);
            let mut g = [0.0; 3];
            g[axis] = f / c[2];
            g[2] = -f * e / c[2];
            // d(w × q)/dw turned around: g · (w × q) = w · (q × g)
            let t = cross(q, g);
            let j = [t[0], t[1], t[2], g[0], g[1], g[2]];
            for i in 0..6 {
                b[i] += j[i] * r;
                for k in 0..6 {
                    a[i][k] += j[i] * j[k];
                }
            }
            cost += r * r;
        }
    }
    Some((a, b, cost))
}

/// A fit's rms (px) over what is left after the six numbers fitted.
pub(crate) fn fit_error(pts: &[Pt], rms: f64) -> f64 {
    let n = 2.0 * pts.len() as f64;
    rms * (n / (n - 6.0)).sqrt()
}

/// How far the pose may put a point of the volume from where it is (1 sigma
/// of the 3-D error, the worst of `probes`, mm): from the noise of the pixels
/// (`px`, one coordinate's) and of the markers' own places. The
/// error of a point mapped from the camera back to the board frame is as long
/// as `w × R·X + d`. `None` when the points do not fix the pose (they are in
/// one line).
pub(crate) fn sigma(pts: &[Pt], f: f64, p: &Pose, px: f64, probes: &[V3]) -> Option<f64> {
    let (a, _, _) = normal(pts, f, p)?;
    // a point's place is off by its covariance, seen from here
    let px = px * px;
    let mut noise: M6 = [[0.0; 6]; 6];
    for pt in pts {
        let q = mat_vec(&p.r, pt.x);
        let c = add(q, p.t);
        let mut js = [([0.0; 6], [0.0; 3]); 2];
        for (axis, (j, g_board)) in js.iter_mut().enumerate() {
            let mut g = [0.0; 3];
            g[axis] = f / c[2];
            g[2] = -f * c[axis] / (c[2] * c[2]);
            let t = cross(q, g);
            *j = [t[0], t[1], t[2], g[0], g[1], g[2]];
            *g_board = mat_t_vec(&p.r, g);
        }
        for (u, (ju, gu)) in js.iter().enumerate() {
            for (v, (jv, gv)) in js.iter().enumerate() {
                let s = dot(*gu, mat_vec(&pt.cov, *gv)) + if u == v { px } else { 0.0 };
                for i in 0..6 {
                    for k in 0..6 {
                        noise[i][k] += s * ju[i] * jv[k];
                    }
                }
            }
        }
    }
    let mut worst: f64 = 0.0;
    for &x in probes {
        let q = mat_vec(&p.r, x);
        let mut var = 0.0;
        for axis in 0..3 {
            let mut g = [0.0; 3];
            g[axis] = 1.0;
            let t = cross(q, g);
            let j = [t[0], t[1], t[2], g[0], g[1], g[2]];
            let cj = solve(a, j)?;
            for i in 0..6 {
                for k in 0..6 {
                    var += cj[i] * noise[i][k] * cj[k];
                }
            }
        }
        worst = worst.max(var.sqrt());
    }
    worst.is_finite().then_some(worst)
}

/// `A·x = b` for a symmetric positive definite A (Cholesky); `None` when it
/// is singular to working precision.
pub(crate) fn solve<const N: usize>(mut a: [[f64; N]; N], b: [f64; N]) -> Option<[f64; N]> {
    for i in 0..N {
        let full = a[i][i];
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= a[i][k] * a[j][k];
            }
            if i == j {
                // what is left of the diagonal: rounding alone, when nothing is
                if s.is_nan() || s <= 1e-12 * full {
                    return None;
                }
                a[i][i] = s.sqrt();
            } else {
                a[i][j] = s / a[j][j];
            }
        }
    }
    let mut x = b;
    for i in 0..N {
        for k in 0..i {
            x[i] -= a[i][k] * x[k];
        }
        x[i] /= a[i][i];
    }
    for i in (0..N).rev() {
        for k in i + 1..N {
            x[i] -= a[k][i] * x[k];
        }
        x[i] /= a[i][i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{mat_mul, rodrigues, scale, sub};
    use crate::volume::Volume;

    #[test]
    fn a_corner_of_the_board_gives_a_looser_pose_than_all_of_it() {
        let k = Intrinsics { fx: 1000.0, fy: 1000.0, cx: 640.0, cy: 480.0, dist: [0.0; 5], width: 1280.0, height: 960.0 };
        let r = mat_mul(&rodrigues([0.5, 0.0, 0.0]), &rodrigues([0.0, 0.2, 0.0]));
        for (nx, ny, sq, name) in [(4, 6, 45.0, "A4"), (6, 8, 45.0, "A3")] {
            let vol = Volume { board_w: nx as f64 * sq, board_h: ny as f64 * sq, margin: 20.0, height: 80.0 };
            let mid = [0.5 * vol.board_w, 0.5 * vol.board_h, 0.0];
            let pose = Pose { r, t: sub([0.0, 0.0, 400.0], mat_vec(&r, mid)) };
            let see = |cols: i32, rows: i32| -> Vec<(V3, [f64; 2])> {
                (1..=cols).flat_map(|i| (1..=rows).map(move |j| scale([i as f64, j as f64, 0.0], sq)))
                    .map(|x| (x, k.project(pose.to_cam(x)).unwrap())).collect()
            };
            let sigma = |c: &[(V3, [f64; 2])], rms| board_sigma_mm(&k, &pose, c, rms, CORNER_PX, &vol.probes()).unwrap();
            let (all, some) = (see(nx - 1, ny - 1), see(3, 4));
            eprintln!("{name}: all {} corners {:.2} mm (rms 1 px: {:.2}), 12 of them {:.2} mm (rms 1 px: {:.2})",
                all.len(), sigma(&all, 0.2), sigma(&all, 1.0), sigma(&some, 0.2), sigma(&some, 1.0));
            assert!(sigma(&all, 0.2) < 0.6);
            // twelve are most of the A4 board, and a third of the A3 one
            assert!(sigma(&some, 0.2) > if name == "A3" { 1.5 } else { 1.05 } * sigma(&all, 0.2));
            assert!(board_sigma_mm(&k, &pose, &all[..3], 0.2, CORNER_PX, &vol.probes()).is_none());
            // a single row of corners leaves the turn about it open
            assert!(board_sigma_mm(&k, &pose, &see(1, ny - 1), 0.2, CORNER_PX, &vol.probes()).is_none_or(|s| s > 5.0));
        }
    }
}
