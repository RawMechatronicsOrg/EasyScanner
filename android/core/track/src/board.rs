//! Where each corner of the printed board really is.
//!
//! A print does not lie flat: the one of 2026-12-27 is up to 3 mm off, and a
//! pose fitted to a flat drawing of it is a millimetre wrong, another one
//! from every side. A map made by such poses is bent too: with the board
//! taken for flat the tracker kept within 1.2 mm in 61 % of the frames of
//! that film, with its shape found from 8 s of it in 77 %.

use scan_algo::geom::{Pose, V3, add, dot, mat_mul, mat_t_vec, mat_vec, scale, sub, transpose};
use scan_algo::imu::horn;

use crate::adjust::{self, Point, Sighting};
use crate::geom::{Camera, Motion, V2, distance, project, solve_pose};
use crate::mat;

/// A corner further from where its pose puts it than this is not the corner, px.
const INLIER_PX: f64 = 1.2;
/// The same while the print is still taken for flat.
const FLAT_PX: f64 = 2.5;
/// A corner's place is found from at least so many views.
const LEAST: usize = 8;

/// The board seen from one side: the corners by their numbers, and where.
#[derive(Clone, Debug)]
pub struct View {
    pub pose: Pose,
    pub corners: Vec<(usize, V2)>,
}

#[derive(Clone, Debug)]
pub struct Shape {
    /// Each corner's place, mm; as drawn where it was not seen enough.
    pub x: Vec<V3>,
    /// Whether it was.
    pub found: Vec<bool>,
    /// How far the corners are from where the views' poses put them, px (median): by the drawing, and by this.
    pub flat_px: f64,
    pub px: f64,
}

fn errors(cam: &Camera, x: &[V3], views: &[View]) -> Vec<f64> {
    views.iter().flat_map(|v| v.corners.iter().map(|(n, px)| distance(cam.pixel(v.pose.to_cam(x[*n])), *px))).collect()
}

/// The corners' places from `views`, each of one moment, and their poses, which are a start. `drawn`: where they were printed.
/// `None` when the views do not tell.
pub fn shape(cam: &Camera, drawn: &[V3], views: &[View]) -> Option<Shape> {
    let mut poses: Vec<Pose> = views.iter().map(|v| v.pose).collect();
    let free: Vec<usize> = (0..views.len()).collect();
    let mut x = drawn.to_vec();
    let mut flat_px = 0.0;
    let mut seen = vec![0; x.len()];
    // wide at first: the start is off by the print's bend; then what is not a corner has no say
    for (sigma, within, iters) in [(1.5, 6.0, 6), (0.3, FLAT_PX, 8)] {
        let mut of: Vec<Vec<Sighting>> = vec![Vec::new(); x.len()];
        for (k, v) in views.iter().enumerate() {
            for (n, px) in &v.corners {
                if distance(cam.pixel(poses[k].to_cam(x[*n])), *px) < within {
                    of[*n].push(Sighting { k, z: cam.ray(*px), w: mat::diag([1.0 / (sigma * sigma); 2]) });
                }
            }
        }
        seen = of.iter().map(Vec::len).collect();
        let used: Vec<usize> = (0..x.len()).filter(|n| seen[*n] >= LEAST).collect();
        if used.len() < 12 {
            return None;
        }
        let mut points: Vec<Point> = used.iter().map(|&n| Point { x: x[n], seen: std::mem::take(&mut of[n]), h: [[0.0; 3]; 3], error: Vec::new() }).collect();
        // hardly held where it was drawn: that keeps the size and the place, which the pictures do not tell
        adjust::adjust(cam.f(), &mut poses, &free, &mut points, 0.1 / (sigma * sigma), &[], iters);
        used.iter().zip(points).for_each(|(n, p)| x[*n] = p.x);
        if flat_px == 0.0 {
            flat_px = mat::median(&mut errors(cam, drawn, views));
        }
    }
    // laid back on the drawing by a turn, a shift and a size: on the whole it is as large as it was drawn
    let found: Vec<bool> = seen.iter().map(|n| *n >= LEAST).collect();
    let used: Vec<usize> = (0..x.len()).filter(|n| found[*n]).collect();
    let mean = |v: &[V3]| scale(used.iter().fold([0.0; 3], |s, n| add(s, v[*n])), 1.0 / used.len() as f64);
    let (a, b) = (mean(&x), mean(drawn));
    let q = horn(used.iter().map(|n| (sub(x[*n], a), sub(drawn[*n], b), 1.0)))?;
    let (mut top, mut low) = (0.0, 0.0);
    for n in &used {
        let d = mat_vec(&q, sub(x[*n], a));
        top += dot(d, sub(drawn[*n], b));
        low += dot(d, d);
    }
    let size = top / low;
    let views: Vec<View> = views
        .iter()
        .zip(&poses)
        .map(|(v, p)| {
            let r = mat_mul(&p.r, &transpose(&q));
            View { pose: Pose { r, t: sub(scale(add(mat_vec(&p.r, a), p.t), size), mat_vec(&r, b)) }, corners: v.corners.clone() }
        })
        .collect();
    for n in 0..x.len() {
        x[n] = if found[n] { add(scale(mat_vec(&q, sub(x[n], a)), size), b) } else { drawn[n] };
    }
    let px = mat::median(&mut errors(cam, &x, &views));
    if px > 0.8 * flat_px && flat_px < 0.5 {
        // no bend to speak of: what was found is the noise of these views
        return Some(Shape { x: drawn.to_vec(), found, flat_px, px: flat_px });
    }
    // a corner the wrong way up or metres away is no print's
    let sane = used.iter().all(|n| scan_algo::geom::norm(sub(x[*n], drawn[*n])) < 15.0) && (size - 1.0).abs() < 0.02;
    (sane && px < flat_px.max(0.3)).then_some(Shape { x, found, flat_px, px })
}

/// The board's pose in one picture.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub pose: Pose,
    /// The error of the corners that agree with it (rms, px).
    pub px: f64,
    /// How far its turn may be off by that, deg (1 sigma, about the worst axis): a few corners close together leave it loose.
    pub turn_deg: f64,
}

impl Shape {
    /// The board's pose from its corners in one picture; `None` where too few agree with one.
    pub fn pose(&self, cam: &Camera, corners: &[(usize, V2)], start: &Pose, motion: &Motion) -> Option<Seen> {
        let of: Vec<(V3, V2)> = corners.iter().filter(|(n, _)| self.found[*n]).map(|(n, px)| (self.x[*n], *px)).collect();
        if of.len() < 10 {
            return None;
        }
        let (x, px): (Vec<V3>, Vec<V2>) = of.into_iter().unzip();
        let s = solve_pose(cam, &x, &px, start, motion, &vec![mat::eye(); x.len()], None, 0.5);
        let good: Vec<f64> = s.error.iter().copied().filter(|e| *e < INLIER_PX).collect();
        if good.len() < 8 || (good.len() as f64) < 0.4 * x.len() as f64 {
            return None;
        }
        let px = (good.iter().map(|e| e * e).sum::<f64>() / good.len() as f64).sqrt();
        let turn: mat::M<3, 3> = mat::part(&mat::inv(&s.info), 0, 0);
        Some(Seen { pose: s.pose, px, turn_deg: (mat::eigen3(&turn)[2].max(0.0).sqrt() * px.max(0.2)).to_degrees() })
    }
}

/// The corners of a chequered print by their numbers, row after row, as OpenCV counts them: found again from where `pose` puts
/// them, each within a quarter of a square.
pub fn numbered(cam: &Camera, pose: &Pose, motion: &Motion, squares: [usize; 2], square_mm: f64, px: &[V2]) -> Vec<(usize, V2)> {
    let drawn = drawn(squares, square_mm);
    let at: Vec<V2> = drawn.iter().map(|x| project(cam, pose, *x, motion)).collect();
    px.iter()
        .filter_map(|p| {
            let (n, off) = at.iter().map(|a| distance(*a, *p)).enumerate().min_by(|a, b| a.1.total_cmp(&b.1))?;
            // a quarter of a square, as large as it is seen
            let z = pose.to_cam(drawn[n])[2];
            (off < 0.25 * square_mm * cam.f() / z.max(1.0)).then_some((n, *p))
        })
        .collect()
}

/// Where the inner corners of a print of `squares` were drawn.
pub fn drawn(squares: [usize; 2], square_mm: f64) -> Vec<V3> {
    let [nx, ny] = squares.map(|n| n.saturating_sub(1));
    (0..ny).flat_map(|j| (0..nx).map(move |i| [(i + 1) as f64 * square_mm, (j + 1) as f64 * square_mm, 0.0])).collect()
}

/// How far `a` puts a point of the working volume from where `b` has it, mm: what a scanned point would be off. The worst of 27
/// over the middle of a print `w` x `h`, up to 100 mm high.
pub fn off(a: &Pose, b: &Pose, w: f64, h: f64) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..27 {
        let at = |k: usize| 0.2 + 0.3 * (k % 3) as f64;
        let p = [at(i) * w, at(i / 3) * h, -50.0 * (i / 9) as f64];
        let q = mat_t_vec(&a.r, sub(b.to_cam(p), a.t));
        worst = worst.max(scan_algo::geom::norm(sub(q, p)));
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{STILL, tests::looking};
    use crate::rng::Rng;
    use scan_algo::geom::{norm, rodrigues};

    #[test]
    fn a_bent_print_is_found_from_views_of_it_and_gives_the_true_pose() {
        let cam = crate::geom::tests::camera();
        let flat = drawn([8, 10], 45.0);
        assert_eq!((flat.len(), flat[0], flat[7]), (63, [45.0, 45.0, 0.0], [45.0, 90.0, 0.0]));
        let bent: Vec<V3> = flat.iter().map(|p| [p[0], p[1], 2.5 * ((p[0] - 180.0) / 180.0).powi(2) - 1.5 * (p[1] / 450.0)]).collect();
        let mut r = Rng(4);
        let mut side = |k: usize| {
            let a = k as f64 * 0.7;
            let turn = [0.45 * a.sin(), 0.45 * a.cos(), r.within(-0.4, 0.4)];
            let c = mat_vec(&transpose(&rodrigues(turn)), [r.within(-40.0, 40.0), r.within(-40.0, 40.0), -430.0]);
            looking(rodrigues(turn), add(c, [180.0, 225.0, 0.0]))
        };
        let mut noise = Rng(8);
        let seen = |p: &Pose, noise: &mut Rng| -> Vec<(usize, V2)> {
            (0..63).filter_map(|n| {
                let q = cam.pixel(p.to_cam(bent[n]));
                (q[0] > 5.0 && q[1] > 5.0 && q[0] < 955.0 && q[1] < 715.0).then(|| (n, [q[0] + noise.within(-0.2, 0.2), q[1] + noise.within(-0.2, 0.2)]))
            }).collect()
        };
        let truth: Vec<Pose> = (0..50).map(&mut side).collect();
        let w = vec![mat::eye(); 63];
        let views: Vec<View> = truth
            .iter()
            .map(|p| {
                let mut corners = seen(p, &mut noise);
                // the pose a flat board gives; and now and then a corner that is none
                let (x, px): (Vec<V3>, Vec<V2>) = corners.iter().map(|(n, q)| (flat[*n], *q)).unzip();
                let pose = solve_pose(&cam, &x, &px, p, &STILL, &w[..x.len()], None, 2.0).pose;
                corners[3].1[0] += 9.0;
                View { pose, corners }
            })
            .collect();
        let s = shape(&cam, &flat, &views).unwrap();
        let found = s.found.iter().filter(|f| **f).count();
        assert!(found > 50 && s.px < 0.16 && s.flat_px > 0.3, "{found} {} {}", s.px, s.flat_px);
        // as it lies: the same but for a turn and a shift that lay it on its drawing
        let t = side(77);
        let corners = seen(&t, &mut noise);
        let Seen { pose: by_shape, px, turn_deg } = s.pose(&cam, &corners, &views[0].pose, &STILL).unwrap();
        assert!(px < 0.3 && turn_deg < 0.05, "{px} {turn_deg}");
        // ten corners of one part of it say much less of its turn
        let few: Vec<(usize, V2)> = corners.iter().filter(|(n, _)| n % 7 < 4 && n / 7 < 3).copied().collect();
        assert!(s.pose(&cam, &few, &t, &STILL).unwrap().turn_deg > 3.0 * turn_deg);
        // every other view's true pose is as far from the one by the shape as this one's: one rigid move
        let moved = |by: &Pose, truth: &Pose| [[90.0, 90.0, 0.0], [270.0, 90.0, 0.0], [180.0, 360.0, -80.0]].map(|p| by.to_board(truth.to_cam(p)));
        let here = moved(&by_shape, &t);
        for k in [3, 20, 41] {
            let by = s.pose(&cam, &seen(&truth[k], &mut noise), &views[k].pose, &STILL).unwrap().pose;
            assert!(moved(&by, &truth[k]).iter().zip(&here).all(|(a, b)| norm(sub(*a, *b)) < 0.25));
        }
        assert!(off(&by_shape, &by_shape, 360.0, 450.0) < 1e-9);
        assert!(shape(&cam, &flat, &views[..5]).is_none());
        // a print that does lie flat is taken for flat, not for what the noise of its views makes of it
        let level: Vec<View> = truth
            .iter()
            .map(|p| View { pose: *p, corners: (0..63).map(|n| (n, cam.pixel(p.to_cam(flat[n])))).filter(|(_, q)| q[0] > 0.0).map(|(n, q)| (n, q.map(|v| v + noise.within(-0.2, 0.2)))).collect() })
            .collect();
        assert_eq!(shape(&cam, &flat, &level).unwrap().x, flat);
    }

    #[test]
    fn corners_get_their_numbers_back() {
        let cam = crate::geom::tests::camera();
        let p = looking(rodrigues([0.3, 0.1, 0.05]), [180.0, 60.0, -400.0]);
        let d = drawn([8, 10], 45.0);
        let px: Vec<V2> = [0, 8, 30].iter().map(|n| cam.pixel(p.to_cam(d[*n])).map(|v| v + 1.5)).chain([cam.pixel(p.to_cam([112.0, 112.0, 0.0]))]).collect();
        assert_eq!(numbered(&cam, &p, &STILL, [8, 10], 45.0, &px).iter().map(|c| c.0).collect::<Vec<_>>(), [0, 8, 30]);
    }
}
