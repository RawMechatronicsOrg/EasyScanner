//! Where each corner of the printed board really is.
//!
//! A print does not lie flat: the one of 2026-12-27 is up to 3 mm off, and a
//! pose fitted to a flat drawing of it is a millimetre wrong, another one
//! from every side. A map made by such poses is bent too: with the board
//! taken for flat the tracker kept within 1.2 mm in 61 % of the frames of
//! that film, with its shape found from 8 s of it in 77 %.

use scan_algo::geom::{M3, Pose, V3, add, dot, mat_mul, mat_t_vec, mat_vec, norm, rodrigues, scale, sub, transpose};
use scan_algo::imu::horn;

use crate::adjust::{self, Point, Sighting};
use crate::geom::{Camera, Motion, V2, distance, ortho, project, pull, slopes, solve_pose, square};
use crate::mat::{self, M};

/// A corner further from where its pose puts it than this is not the corner, px.
const INLIER_PX: f64 = 1.2;
/// The same while the print is still taken for flat.
const FLAT_PX: f64 = 2.5;
/// A corner's place is found from at least so many views.
const LEAST: usize = 8;
/// A hand is not faster than this, mm/s (1 sigma): what is known of the speed where nothing tells it.
pub const HAND_MM_S: f64 = 400.0;

/// The board seen from one side: the corners by their numbers, and where. `motion`: how the camera turned and how long the
/// picture was read; its speed is found.
#[derive(Clone, Debug)]
pub struct View {
    pub pose: Pose,
    pub corners: Vec<(usize, V2)>,
    pub motion: Motion,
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

/// The pose that sees `x` at `px` and the camera's speed meanwhile, from the picture alone: its rows were read one after
/// another, so a board that moves is seen bent. Of the speed of the way so far, `m.v`, no more is believed than that it is
/// within `sigma` mm/s: that way is made of such poses, and an error in the one would grow through the other. With them what
/// is known of the pose (rad, mm) and the speed (mm/s).
fn moving_pose(cam: &Camera, x: &[V3], px: &[V2], start: &Pose, m: &Motion, sigma: f64) -> (Pose, Motion, M<9, 9>) {
    let (mut pose, mut v, f) = (*start, m.v, cam.f());
    let rows: Vec<(M3, f64, V2)> = px
        .iter()
        .map(|p| {
            let tau = m.tau(p[1], cam.h);
            (rodrigues(scale(m.w, -tau)), tau, cam.ray(*p))
        })
        .collect();
    let mut info = [[0.0; 9]; 9];
    // wide at first, for the start may be some pixels off
    for (robust, iters) in [(3.0, 5), (0.5, 10)] {
        for _ in 0..iters {
            let (mut h, mut g) = ([[0.0; 9]; 9], [0.0; 9]);
            for (x, (turn, tau, z)) in x.iter().zip(&rows) {
                let y = sub(mat_vec(turn, pose.to_cam(*x)), scale(v, *tau));
                let iz = 1.0 / y[2].max(1.0);
                let e = [f * (y[0] * iz - z[0]), f * (y[1] * iz - z[1])];
                let w = mat::diag([1.0 / (1.0 + square(e, &mat::eye()) / (robust * robust)); 2]);
                let (c, j) = slopes(f, y);
                let mut all = [[0.0; 9]; 2];
                for (a, (c, j)) in all.iter_mut().zip(c.iter().zip(&j)) {
                    a[..6].copy_from_slice(c);
                    (0..3).for_each(|k| a[6 + k] = -tau * j[k]);
                }
                pull(&mut h, &mut g, &all, &w, e);
            }
            for k in 0..3 {
                h[6 + k][6 + k] += 1.0 / (sigma * sigma);
                g[6 + k] += (v[k] - m.v[k]) / (sigma * sigma);
            }
            info = h;
            for (k, row) in h.iter_mut().enumerate() {
                row[k] += 1e-9 * row[k] + 1e-12;
            }
            let Some(s) = mat::solve_vec(&h, &g) else { break };
            let turn = rodrigues([-s[0], -s[1], -s[2]]);
            pose = Pose { r: ortho(&mat_mul(&turn, &pose.r)), t: sub(mat_vec(&turn, pose.t), [s[3], s[4], s[5]]) };
            v = sub(v, [s[6], s[7], s[8]]);
            if s[..3].iter().all(|v| v.abs() < 1e-7) && s[3..].iter().all(|v| v.abs() < 1e-4) {
                break;
            }
        }
    }
    (pose, Motion { v, ..*m }, info)
}

/// Where the corners of a view would be seen had all its rows been read at its one moment, `x` being where they are.
fn at_once(cam: &Camera, x: &[V3], v: &View) -> Vec<(usize, V2)> {
    let m = &v.motion;
    if m.readout == 0.0 {
        return v.corners.clone();
    }
    v.corners
        .iter()
        .map(|(n, px)| {
            let (tau, z) = (m.tau(px[1], cam.h), cam.ray(*px));
            let at = scale([z[0], z[1], 1.0], v.pose.to_cam(x[*n])[2]);
            (*n, cam.pixel(mat_vec(&rodrigues(scale(m.w, tau)), add(at, scale(m.v, tau)))))
        })
        .collect()
}

fn errors(cam: &Camera, x: &[V3], views: &[View]) -> Vec<f64> {
    views.iter().flat_map(|v| at_once(cam, x, v).into_iter().map(|(n, px)| distance(cam.pixel(v.pose.to_cam(x[n])), px))).collect()
}

/// The corners' places from `views` and their poses, which are a start. `drawn`: where they were printed. `None` when the views
/// do not tell.
pub fn shape(cam: &Camera, drawn: &[V3], views: &[View]) -> Option<Shape> {
    // a number the print does not have, or no number, is no corner
    let mut views: Vec<View> = views
        .iter()
        .filter(|v| v.pose.r.iter().flatten().chain(&v.pose.t).all(|x| x.is_finite()))
        .map(|v| View { corners: v.corners.iter().filter(|(n, px)| *n < drawn.len() && px.iter().all(|p| p.is_finite())).copied().collect(), ..v.clone() })
        .collect();
    let free: Vec<usize> = (0..views.len()).collect();
    let mut x = drawn.to_vec();
    let mut flat_px = 0.0;
    let mut seen = vec![0; x.len()];
    // the speeds and the shape, each from the other: a print taken for flat bends what is thought of the speed
    let rounds = if views.iter().any(|v| v.motion.readout != 0.0) { 5 } else { 1 };
    // wide at first: the start is off by the print's bend; then what is not a corner has no say
    let steps = [(1.5, 6.0, 6)].into_iter().chain([(0.3, FLAT_PX, 8)].into_iter().cycle().take(rounds));
    for (step, (sigma, within, iters)) in steps.enumerate() {
        if step != 1 {
            for v in views.iter_mut().filter(|v| v.motion.readout != 0.0 && v.corners.len() >= 6) {
                let (p, px): (Vec<V3>, Vec<V2>) = v.corners.iter().map(|(n, px)| (x[*n], *px)).unzip();
                (v.pose, v.motion, _) = moving_pose(cam, &p, &px, &v.pose, &Motion { v: [0.0; 3], ..v.motion }, HAND_MM_S);
            }
        }
        let mut of: Vec<Vec<Sighting>> = vec![Vec::new(); x.len()];
        for (k, v) in views.iter().enumerate() {
            for (n, px) in at_once(cam, &x, v) {
                if distance(cam.pixel(v.pose.to_cam(x[n])), px) < within {
                    of[n].push(Sighting { k, z: cam.ray(px), w: mat::diag([1.0 / (sigma * sigma); 2]) });
                }
            }
        }
        seen = of.iter().map(Vec::len).collect();
        let used: Vec<usize> = (0..x.len()).filter(|n| seen[*n] >= LEAST).collect();
        if used.len() < 12 {
            return None;
        }
        let mut points: Vec<Point> = used.iter().map(|&n| Point { x: x[n], seen: std::mem::take(&mut of[n]), deep: Vec::new(), h: [[0.0; 3]; 3], error: Vec::new() }).collect();
        let mut poses: Vec<Pose> = views.iter().map(|v| v.pose).collect();
        // hardly held where it was drawn: that keeps the size and the place, which the pictures do not tell
        adjust::adjust(cam.f(), &mut poses, &free, &mut points, 0.1 / (sigma * sigma), &[], iters);
        views.iter_mut().zip(poses).for_each(|(v, p)| v.pose = p);
        if step == 0 {
            flat_px = mat::median(&mut errors(cam, drawn, &views));
        }
        used.iter().zip(points).for_each(|(n, p)| x[*n] = p.x);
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
    for v in &mut views {
        let r = mat_mul(&v.pose.r, &transpose(&q));
        v.pose = Pose { r, t: sub(scale(add(mat_vec(&v.pose.r, a), v.pose.t), size), mat_vec(&r, b)) };
        v.motion.v = scale(v.motion.v, size);
    }
    for n in 0..x.len() {
        x[n] = if found[n] { add(scale(mat_vec(&q, sub(x[n], a)), size), b) } else { drawn[n] };
    }
    let px = mat::median(&mut errors(cam, &x, &views));
    if px > 0.8 * flat_px && flat_px < 0.5 {
        // no bend to speak of: what was found is the noise of these views
        return Some(Shape { x: drawn.to_vec(), found, flat_px, px: flat_px });
    }
    // a corner the wrong way up or metres away is no print's
    let sane = used.iter().all(|n| norm(sub(x[*n], drawn[*n])) < 15.0) && (size - 1.0).abs() < 0.02;
    (sane && px < flat_px.max(0.3)).then_some(Shape { x, found, flat_px, px })
}

/// The board's pose in one picture.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub pose: Pose,
    /// The camera's motion meanwhile: its turn as it was given, its speed as this picture tells it.
    pub motion: Motion,
    /// The error of the corners that agree with it (rms, px).
    pub px: f64,
    /// How far its turn may be off by that, deg (1 sigma, about the worst axis): a few corners close together leave it loose.
    pub turn_deg: f64,
}

impl Shape {
    /// The board's pose from its corners in one picture; `None` where too few agree with one, or where they do not hold it, as
    /// those of one row do not. `m`: how the camera turned and how long the picture was read; its speed is known to `sigma` mm/s,
    /// or thought to be: where nothing fits it, it is not known.
    pub fn pose(&self, cam: &Camera, corners: &[(usize, V2)], start: &Pose, m: &Motion, sigma: f64) -> Option<Seen> {
        let again = || (m.readout != 0.0 && sigma < HAND_MM_S).then(|| self.pose_by(cam, corners, start, &Motion { v: [0.0; 3], ..*m }, HAND_MM_S)).flatten();
        self.pose_by(cam, corners, start, m, sigma).or_else(again)
    }

    fn pose_by(&self, cam: &Camera, corners: &[(usize, V2)], start: &Pose, m: &Motion, sigma: f64) -> Option<Seen> {
        let (x, px): (Vec<V3>, Vec<V2>) = corners.iter().filter(|(n, _)| self.found.get(*n) == Some(&true)).map(|(n, px)| (self.x[*n], *px)).unzip();
        if x.len() < 10 {
            return None;
        }
        let (pose, motion, turn): (Pose, Motion, M<3, 3>) = if m.readout == 0.0 {
            let s = solve_pose(cam, &x, &px, start, m, &vec![mat::eye(); x.len()], None, 0.5);
            (s.pose, Motion { v: [0.0; 3], ..*m }, mat::part(&mat::solve(&s.info, &mat::eye())?, 0, 0))
        } else {
            let (pose, motion, info) = moving_pose(cam, &x, &px, start, m, sigma);
            (pose, motion, mat::part(&mat::solve(&info, &mat::eye())?, 0, 0))
        };
        let good: Vec<f64> = x.iter().zip(&px).map(|(x, p)| distance(project(cam, &pose, *x, &motion), *p)).filter(|e| *e < INLIER_PX).collect();
        if good.len() < 8 || (good.len() as f64) < 0.4 * x.len() as f64 {
            return None;
        }
        let px = (good.iter().map(|e| e * e).sum::<f64>() / good.len() as f64).sqrt();
        // of corners in one line the turn about it is not known at all, and rounding may make a negative number of that
        let loose = mat::eigen3(&turn);
        if !loose.iter().all(|l| *l > 0.0 && l.is_finite()) {
            return None;
        }
        Some(Seen { pose, motion, px, turn_deg: (loose[2].sqrt() * px.max(0.2)).to_degrees() })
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
        worst = worst.max(norm(sub(q, p)));
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{STILL, tests::looking};
    use crate::rng::Rng;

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
                View { pose, corners, motion: STILL }
            })
            .collect();
        let s = shape(&cam, &flat, &views).unwrap();
        let found = s.found.iter().filter(|f| **f).count();
        assert!(found > 50 && s.px < 0.16 && s.flat_px > 0.3, "{found} {} {}", s.px, s.flat_px);
        // as it lies: the same but for a turn and a shift that lay it on its drawing
        let t = side(77);
        let corners = seen(&t, &mut noise);
        let Seen { pose: by_shape, px, turn_deg, .. } = s.pose(&cam, &corners, &views[0].pose, &STILL, HAND_MM_S).unwrap();
        assert!(px < 0.3 && turn_deg < 0.05, "{px} {turn_deg}");
        // ten corners of one part of it say much less of its turn
        let few: Vec<(usize, V2)> = corners.iter().filter(|(n, _)| n % 7 < 4 && n / 7 < 3).copied().collect();
        assert!(s.pose(&cam, &few, &t, &STILL, HAND_MM_S).unwrap().turn_deg > 3.0 * turn_deg);
        // every other view's true pose is as far from the one by the shape as this one's: one rigid move
        let moved = |by: &Pose, truth: &Pose| [[90.0, 90.0, 0.0], [270.0, 90.0, 0.0], [180.0, 360.0, -80.0]].map(|p| by.to_board(truth.to_cam(p)));
        let here = moved(&by_shape, &t);
        for k in [3, 20, 41] {
            let by = s.pose(&cam, &seen(&truth[k], &mut noise), &views[k].pose, &STILL, HAND_MM_S).unwrap().pose;
            assert!(moved(&by, &truth[k]).iter().zip(&here).all(|(a, b)| norm(sub(*a, *b)) < 0.25));
        }
        assert!(off(&by_shape, &by_shape, 360.0, 450.0) < 1e-9);
        assert!(shape(&cam, &flat, &views[..5]).is_none());
        // a print that does lie flat is taken for flat, not for what the noise of its views makes of it
        let level: Vec<View> = truth
            .iter()
            .map(|p| View { pose: *p, motion: STILL, corners: (0..63).map(|n| (n, cam.pixel(p.to_cam(flat[n])))).filter(|(_, q)| q[0] > 0.0).map(|(n, q)| (n, q.map(|v| v + noise.within(-0.2, 0.2)))).collect() })
            .collect();
        assert_eq!(shape(&cam, &flat, &level).unwrap().x, flat);
    }

    /// Read from the first row to the last in 30 ms while a hand moves the phone: 60 mm/s, 10 deg/s.
    #[test]
    fn a_bent_print_and_the_speed_are_found_through_a_rolling_shutter() {
        let cam = crate::geom::tests::camera();
        let flat = drawn([8, 10], 45.0);
        let bent: Vec<V3> = flat.iter().map(|p| [p[0], p[1], 2.5 * ((p[0] - 180.0) / 180.0).powi(2) - 1.5 * (p[1] / 450.0)]).collect();
        let (mut r, mut noise) = (Rng(4), Rng(8));
        let mut film = Vec::new();
        for k in 0..45 {
            let a = k as f64 * 0.7;
            let turn = [0.45 * a.sin(), 0.45 * a.cos(), r.within(-0.4, 0.4)];
            let c = mat_vec(&transpose(&rodrigues(turn)), [r.within(-40.0, 40.0), r.within(-40.0, 40.0), -430.0]);
            let m = Motion { w: std::array::from_fn(|_| r.within(-0.18, 0.18)), v: std::array::from_fn(|_| r.within(-60.0, 60.0)), readout: 0.03 };
            let p = looking(rodrigues(turn), add(c, [180.0, 225.0, 0.0]));
            let seen: Vec<(usize, V2)> = (0..63)
                .map(|n| (n, project(&cam, &p, bent[n], &m)))
                .filter(|(_, q)| q[0] > 5.0 && q[1] > 5.0 && q[0] < 955.0 && q[1] < 715.0)
                .map(|(n, q)| (n, q.map(|v| v + noise.within(-0.2, 0.2))))
                .collect();
            film.push((p, m, seen));
        }
        // the start: what a flat board gives that is thought to stand still
        let views: Vec<View> = film[..25]
            .iter()
            .map(|(p, m, c)| {
                let (x, px): (Vec<V3>, Vec<V2>) = c.iter().map(|(n, q)| (flat[*n], *q)).unzip();
                View { pose: solve_pose(&cam, &x, &px, p, &STILL, &vec![mat::eye(); x.len()], None, 2.0).pose, corners: c.clone(), motion: Motion { v: [0.0; 3], ..*m } }
            })
            .collect();
        let s = shape(&cam, &flat, &views).unwrap();
        assert!(s.px < 0.2, "{} {}", s.px, s.flat_px);
        // of the views it was not made from: the speed is this picture's own, the pose the true one but for one rigid move of all
        let moved = |by: &Pose, truth: &Pose| [[90.0, 90.0, 0.0], [270.0, 90.0, 0.0], [180.0, 360.0, -80.0]].map(|p| by.to_board(truth.to_cam(p)));
        let (mut all, mut aside, mut towards) = (Vec::new(), Vec::new(), Vec::new());
        for (p, m, c) in &film[25..] {
            let far = Pose { r: p.r, t: add(p.t, [6.0, -5.0, 9.0]) };
            let got = s.pose(&cam, c, &far, &Motion { v: [0.0; 3], ..*m }, HAND_MM_S).unwrap();
            assert!(got.turn_deg < 0.3, "{}", got.turn_deg);
            let e = sub(got.motion.v, m.v);
            aside.push(e[0].hypot(e[1]));
            towards.push(e[2].abs());
            // the speed known a little beforehand makes the pose firmer; known quite wrongly it is mended, not believed
            let near = Motion { v: add(m.v, [20.0, -20.0, 10.0]), ..*m };
            assert!(s.pose(&cam, c, &far, &near, 60.0).unwrap().turn_deg < got.turn_deg);
            let wild = s.pose(&cam, c, &far, &Motion { v: [900.0; 3], ..*m }, 60.0).unwrap();
            assert!(norm(sub(wild.motion.v, got.motion.v)) < 60.0, "{:?}, {:?} by itself", wild.motion.v, got.motion.v);
            all.push(moved(&got.pose, p));
        }
        let mut off: Vec<f64> = (0..3)
            .flat_map(|k| {
                let mean = scale(all.iter().fold([0.0; 3], |s, m| add(s, m[k])), 1.0 / all.len() as f64);
                all.iter().map(move |m| norm(sub(m[k], mean))).collect::<Vec<_>>()
            })
            .collect();
        let (mid, most) = (mat::median(&mut off), mat::percentile(&mut off, 100.0));
        assert!(mid < 0.35 && most < 1.0, "{mid} {most}");
        // of speeds up to 60 mm/s each way; one towards the board looks much as a tilt does, and is told worse
        let (a, b) = (mat::median(&mut aside), mat::median(&mut towards));
        assert!(a < 20.0 && b < 40.0, "{a} {b}");
    }

    #[test]
    fn what_does_not_hold_a_pose_gives_none() {
        let cam = crate::geom::tests::camera();
        // a print with a row of eleven corners, that row alone in sight
        let flat = drawn([12, 9], 25.0);
        let s = Shape { x: flat.clone(), found: vec![true; flat.len()], flat_px: 0.1, px: 0.1 };
        let (mut r, mut noise) = (Rng(3), Rng(6));
        for k in 0..40 {
            let p = looking(rodrigues(std::array::from_fn(|_| r.within(-0.4, 0.4))), [150.0, 40.0, -330.0]);
            let see = |rows: usize, noise: &mut Rng| -> Vec<(usize, V2)> { (0..11 * rows).map(|n| (n, cam.pixel(p.to_cam(flat[n])).map(|v| v + noise.within(-0.2, 0.2)))).collect() };
            for m in [STILL, Motion { readout: 0.03, ..STILL }] {
                if let Some(g) = s.pose(&cam, &see(1, &mut noise), &p, &m, HAND_MM_S) {
                    assert!(g.turn_deg > 1.0, "{k}: one row said to hold the turn to {}", g.turn_deg);
                }
            }
            assert!(s.pose(&cam, &see(6, &mut noise), &p, &STILL, HAND_MM_S).unwrap().turn_deg < 0.15);
            // a number the print does not have
            let mut c = see(6, &mut noise);
            c.push((500, [1.0, 1.0]));
            assert!(s.pose(&cam, &c, &p, &STILL, HAND_MM_S).is_some());
        }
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
