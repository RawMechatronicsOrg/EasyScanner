//! Fitting a scan's frames to each other, on a PC.
//!
//! The engine places every frame's laser points by that frame's own board
//! pose, and the pose is the weakest link: a few tenths of a pixel at the
//! board's corners move an object standing on it by tenths of a millimetre.
//! The stripe itself is several times better, so where stripes of different
//! frames cross the same surface their disagreement is the poses' error, and
//! it can be taken out. [`fit`] moves all poses at once until
//!
//! - every frame still sees the board's corners where it saw them;
//! - in every small cell of the surface the frames' stripes lie in one plane
//!   (point to plane; the plane's offset is free, so no frame is the reference);
//! - the camera turned between two frames as the gyroscope says;
//! - the hand did not jerk.
//!
//! It is a bundle adjustment with stripes in place of image points: a
//! Gauss–Newton step over six numbers a frame, the cells' offsets eliminated
//! exactly, the rest by conjugate gradients with the chain of neighbouring
//! frames as the preconditioner. A line fixes two or three of a frame's six
//! directions; the corners, the gyroscope and the crossing frames hold the
//! others, which is why one line at a time gains far less than all together.
//!
//! What it cannot see: an error every frame shares. A laser plane that is
//! off bends the whole scan the same way and the passes still agree, so the
//! passes' agreement alone never proves the size. [`Options::laser_plane`]
//! frees the plane too, and only where the surface faces enough different
//! ways ([`MIN_FACING`]): on a flat part the plane could go anywhere.
//!
//! Two cameras on one mount see one moment: that is one pose for both
//! ([`Both`]), and what the second saw is placed through where it sits. Its
//! line in a cell is a look of its own at the surface, and no frame of its
//! own: it shares the pose. Freed, the laser plane is one for both, each
//! meeting it along its own rays. A scan of one camera goes the same way
//! with nothing in the second one's place, and gives what it always gave.
//!
//! Frames: the board's (mm) and the camera's (OpenCV's), as `scan_algo`'s;
//! with two cameras the pose is the first one's.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use scan_algo::geom::{
    M3, Pose, V3, add, cross, dot, mat_mul, mat_t_vec, mat_vec, norm, normalize, quat_from_mat, rodrigues, scale, sub, sym3_eigen, transpose,
};
use scan_algo::imu::q_log;
use scan_algo::rolling::{Motion, pose_after};
use serde::Serialize;

use crate::rig::{carried, seen_from};

/// A corner is this well located (px, one coordinate): its noise, the lens
/// and the paper together.
const CORNER_PX: f64 = 0.8;
/// One frame's stripe in one cell lies this near the surface (mm): the
/// stripe's centre, mostly.
const STRIPE_MM: f64 = 0.2;
/// The gyroscope's turn over one frame at 30 fps (rad); it grows with the
/// root of the time.
const TURN_RAD: f64 = 0.03 * std::f64::consts::PI / 180.0;
const FRAME_S: f64 = 1.0 / 30.0;
/// How hard a hand accelerates the phone (mm/s²): 1 mm between two frames.
const HAND_MM_S2: f64 = 900.0;
/// Residuals beyond this many sigmas count linearly, not squared.
const CORNER_HUBER: f64 = 2.5;
const STRIPE_HUBER: f64 = 2.0;
/// Frames further apart are not neighbours: no motion is assumed between them.
const NEIGHBOUR_NS: i64 = 100_000_000;
/// The cells (mm) the stripes are compared in, step by step: wide while the
/// passes are still apart, then as small as three frames fill.
const CELLS_MM: [f64; 9] = [6.0, 5.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0];
/// Of those, what a fit that starts from an earlier one's poses does.
const WARM_STEPS: usize = 3;
/// A cell needs this many frames and points, …
const CELL_FRAMES: usize = 3;
const CELL_POINTS: u32 = 12;
/// … and its points must spread like a surface: the thinnest direction's
/// variance under these shares of the cell's square and of the next direction's.
const CELL_THICK: f64 = 0.0625;
const CELL_FLAT: f64 = 0.25;
const CELL_WIDE: f64 = 0.031;
/// A fit stops when no frame moves more than this in a step.
const STILL_MM: f64 = 0.004;
/// The laser plane as calibrated, 1 sigma: its two tilts and its offset.
const LASER_TILT_RAD: f64 = 0.3 * std::f64::consts::PI / 180.0;
const LASER_MM: f64 = 0.5;
/// The laser plane is freed only when the surface's normals fill space at
/// least this much (the smallest eigenvalue of their mean outer product:
/// 0 for a flat part, 1/3 for every way alike). In the simulated scans a
/// true plane freed at 0.016 or more moved the surface by 0.04 mm at most
/// and a plane 0.3° and 0.5 mm off was found again; on a flat plate (0.000)
/// a true one took the surface 0.2 mm off, and up to 0.6.
pub const MIN_FACING: f64 = 0.012;
/// The rolling shutter is taken as reported when the corners fit this much
/// better through it (sums of squares over the scan).
const SHUTTER_GAIN: f64 = 0.9;
/// Two looks at a place further apart in time are two visits.
const VISIT_NS: i64 = 1_000_000_000;
/// [`held_out`] cuts the scan into pieces this long and keeps back one in so many.
const PIECE_NS: i64 = 1_500_000_000;
const KEEP_BACK: usize = 4;

/// A board corner as one frame saw it.
#[derive(Clone, Copy, Debug)]
pub struct Corner {
    /// Its place on the board, mm.
    pub x: [f32; 3],
    /// Where it was seen, undistorted and normalised.
    pub m: [f32; 2],
    /// Its row's moment after the frame's ([`Shot::t_ns`]), s.
    pub dt_s: f32,
}

/// A laser point the engine kept.
#[derive(Clone, Copy, Debug)]
pub struct StripePoint {
    /// In its own row's camera, mm: on the laser plane.
    pub x: [f32; 3],
    pub dt_s: f32,
    pub rgb: [u8; 3],
}

/// One frame the scan took: everything a fit needs of it.
#[derive(Clone, Debug)]
pub struct Shot {
    /// The camera's timestamp.
    pub ts_ns: i64,
    /// The moment the pose belongs to (the middle row of its corners).
    pub t_ns: i64,
    /// Board → camera, as the engine solved it.
    pub pose: Pose,
    /// The focal length, px of this frame.
    pub f: f64,
    /// Empty when the pose did not come from the board.
    pub corners: Vec<Corner>,
    /// The engine's expected error of the pose, mm.
    pub sigma_mm: Option<f64>,
    /// The gyroscope's angular velocity at `t_ns` (camera frame, rad/s) …
    pub omega: Option<V3>,
    /// … and the camera's turn since the shot before (this camera's vectors
    /// to that one's).
    pub turn: Option<M3>,
    /// The laser plane `n·x = d` its points were made with.
    pub plane: (V3, f64),
    /// In order along the stripe.
    pub points: Vec<StripePoint>,
}

/// What the second camera of a mount saw of a moment.
#[derive(Clone, Debug)]
pub struct Look {
    pub f: f64,
    pub corners: Vec<Corner>,
    /// In its own frame, as its points.
    pub plane: (V3, f64),
    pub points: Vec<StripePoint>,
}

/// One moment of a scan: one pose, and what a camera saw then, or two on one mount.
pub trait Moment: Clone + Send + Sync + 'static {
    /// The moment, and what the first camera saw.
    fn shot(&self) -> &Shot;
    /// What the second one saw, and where it sits: `x_first = at.to_cam(x)`.
    fn second(&self) -> Option<(&Look, &Pose)>;
    /// The pose it is held to and how well, mm, where that did not come from the corners it has.
    fn held(&self) -> Option<(&Pose, f64)>;
    /// The one before it is gone, or another: how the camera turned since is not known.
    fn forget_turn(&mut self);
}

impl Moment for Shot {
    fn shot(&self) -> &Shot {
        self
    }

    fn second(&self) -> Option<(&Look, &Pose)> {
        None
    }

    fn held(&self) -> Option<(&Pose, f64)> {
        // a pose of the ring markers: held to where the engine had it
        (self.corners.len() < 4).then(|| (&self.pose, self.sigma_mm.unwrap_or(1.0)))
    }

    fn forget_turn(&mut self) {
        self.turn = None;
    }
}

impl Moment for Arc<Shot> {
    fn shot(&self) -> &Shot {
        self
    }

    fn second(&self) -> Option<(&Look, &Pose)> {
        None
    }

    fn held(&self) -> Option<(&Pose, f64)> {
        (**self).held()
    }

    fn forget_turn(&mut self) {
        Arc::make_mut(self).turn = None;
    }
}

/// A moment of two cameras on one mount.
#[derive(Clone, Debug)]
pub struct Both {
    /// Its pose is the first camera's, whoever told it; of what was seen, it holds what that camera saw.
    pub shot: Arc<Shot>,
    pub second: Option<Arc<Look>>,
    /// Where the second one sits.
    pub at: Arc<Pose>,
    /// Each one's own time of its frame.
    pub ts: [Option<i64>; 2],
    /// The pose came from a map, or in part.
    pub by_map: bool,
}

impl Moment for Both {
    fn shot(&self) -> &Shot {
        &self.shot
    }

    fn second(&self) -> Option<(&Look, &Pose)> {
        self.second.as_deref().map(|l| (l, &*self.at))
    }

    fn held(&self) -> Option<(&Pose, f64)> {
        let few = self.shot.corners.len() + self.second.as_ref().map_or(0, |l| l.corners.len()) < 4;
        (self.by_map || few).then(|| (&self.shot.pose, self.shot.sigma_mm.unwrap_or(1.0)))
    }

    fn forget_turn(&mut self) {
        self.shot.forget_turn();
    }
}

/// What one camera saw of a moment, and where it sits when it is the second.
struct Sight<'a> {
    f: f64,
    corners: &'a [Corner],
    points: &'a [StripePoint],
    at: Option<&'a Pose>,
}

fn sights<M: Moment>(m: &M) -> impl Iterator<Item = Sight<'_>> {
    let s = m.shot();
    let second = m.second().map(|(l, at)| Sight { f: l.f, corners: &l.corners, points: &l.points, at: Some(at) });
    std::iter::once(Sight { f: s.f, corners: &s.corners, points: &s.points, at: None }).chain(second)
}

/// The one plane all points of a scan were made with, in the first camera's frame.
pub fn one_plane<M: Moment>(shots: &[M]) -> Option<(V3, f64)> {
    let first = shots.first()?.shot().plane;
    let same = |m: &M| {
        m.shot().plane == first
            && m.second().is_none_or(|(l, at)| {
                // carried over it is rounded
                let (n, d) = carried(at, first);
                norm(sub(n, l.plane.0)) < 1e-5 && (d - l.plane.1).abs() < 1e-2
            })
    };
    shots.iter().all(same).then_some(first)
}

/// The middle one of a moment's points, in the first camera's frame.
fn middle_point<M: Moment>(m: &M) -> Option<V3> {
    sights(m).find_map(|s| s.points.get(s.points.len() / 2).map(|q| in_first(s.at, q.x.map(f64::from))))
}

fn in_first(at: Option<&Pose>, x: V3) -> V3 {
    at.map_or(x, |a| a.to_cam(x))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Options {
    /// Free the laser plane too, where the surface allows it.
    pub laser_plane: bool,
}

/// What a fit did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub frames: usize,
    pub points: usize,
    /// Cells of the surface that several frames share.
    pub cells: usize,
    pub steps: usize,
    pub ms: f64,
    /// The rolling shutter explained the corners and was used.
    pub rolling_shutter: bool,
    /// How far apart visits to the same place lie (rms, mm), before and after.
    pub visits_apart_before_mm: Option<f64>,
    pub visits_apart_after_mm: Option<f64>,
    /// How far the fit moved the frames at the object (mm).
    pub moved_median_mm: f64,
    pub moved_max_mm: f64,
    /// The surface's facing, against [`MIN_FACING`].
    pub facing: f64,
    /// The laser plane freed: its turn (deg) and shift (mm).
    pub laser_plane_moved: Option<(f64, f64)>,
}

/// The poses a fit found, one a shot, and what goes with them.
#[derive(Clone, Debug)]
pub struct Fit {
    pub poses: Vec<Pose>,
    pub motions: Vec<Motion>,
    /// The laser plane all points are on; `None`: each shot's own.
    pub plane: Option<(V3, f64)>,
    pub report: Report,
}

impl Fit {
    /// Shot `i`'s points in the board's frame, in order.
    pub fn place<'a>(&'a self, i: usize, shot: &'a Shot) -> impl Iterator<Item = V3> + 'a {
        let place = Placer::new(self.poses[i], self.motions[i], self.plane, None);
        shot.points.iter().map(move |p| place.point(p))
    }

    /// What the second camera, at `at`, saw of moment `i`.
    pub fn place_second<'a>(&'a self, i: usize, look: &'a Look, at: &'a Pose) -> impl Iterator<Item = V3> + 'a {
        let place = Placer::new(self.poses[i], self.motions[i], self.plane, Some(at));
        look.points.iter().map(move |p| place.point(p))
    }
}

/// Puts a frame's laser points where a pose says.
struct Placer<'a> {
    pose: Pose,
    motion: Motion,
    /// In the frame of the camera that saw them.
    plane: Option<(V3, f64)>,
    at: Option<&'a Pose>,
}

impl<'a> Placer<'a> {
    /// `plane`: in the first camera's frame.
    fn new(pose: Pose, motion: Motion, plane: Option<(V3, f64)>, at: Option<&'a Pose>) -> Placer<'a> {
        Placer { pose, motion, plane: plane.map(|p| at.map_or(p, |a| carried(a, p))), at }
    }

    /// In the first camera's frame.
    fn in_camera(&self, p: &StripePoint) -> V3 {
        let x = p.x.map(f64::from);
        // the same ray, met by the plane in use
        in_first(self.at, self.plane.map_or(x, |(n, d)| scale(x, d / dot(n, x))))
    }

    fn point(&self, p: &StripePoint) -> V3 {
        let x = self.in_camera(p);
        if p.dt_s == 0.0 { self.pose.to_board(x) } else { pose_after(&self.pose, &self.motion, p.dt_s as f64).to_board(x) }
    }
}

/// A turn `w` (rad) about `about` and a move `v` (mm) of what a pose sees,
/// in the board's frame.
pub(crate) fn moved(p: &Pose, w: V3, v: V3, about: V3) -> Pose {
    let turn = rodrigues(w);
    let r = mat_mul(&p.r, &transpose(&turn));
    let c = add(add(mat_vec(&turn, sub(p.camera_position(), about)), about), v);
    Pose { r, t: scale(mat_vec(&r, c), -1.0) }
}

/// The rotation vector of `r`.
fn log(r: &M3) -> V3 {
    q_log(quat_from_mat(r))
}

fn huber(e: f64, k: f64) -> f64 {
    if e.abs() <= k { 1.0 } else { k / e.abs() }
}

// ── the frames alone ────────────────────────────────────────────────────────

fn neighbours(a: &Shot, b: &Shot) -> bool {
    (1..=NEIGHBOUR_NS).contains(&(b.t_ns - a.t_ns))
}

/// Each frame's motion: the gyroscope's turn, else the poses', and the
/// velocity between the neighbours on either side.
fn motions<M: Moment>(shots: &[M], poses: &[Pose]) -> Vec<Motion> {
    let of = |i: usize| shots[i].shot();
    (0..shots.len())
        .into_par_iter()
        .map(|i| {
            let a = if i > 0 && neighbours(of(i - 1), of(i)) { i - 1 } else { i };
            let b = if i + 1 < shots.len() && neighbours(of(i), of(i + 1)) { i + 1 } else { i };
            let track = Motion::between(&poses[a], &poses[b], (of(b).t_ns - of(a).t_ns) as f64 * 1e-9).unwrap_or_default();
            Motion { omega: of(i).omega.unwrap_or(track.omega), velocity: track.velocity }
        })
        .collect()
}

/// A corner's residual (px) and what a [`moved`] of the pose changes of it.
fn corner_rows(c: &Corner, f: f64, row: &Pose, about: V3) -> Option<[([f64; 6], f64); 2]> {
    let x = c.x.map(f64::from);
    let p = row.to_cam(x);
    if p[2] <= 1.0 {
        return None;
    }
    let lever = sub(x, about);
    let mut out = [([0.0; 6], 0.0); 2];
    for (axis, o) in out.iter_mut().enumerate() {
        let e = p[axis] / p[2];
        let mut g = [0.0; 3];
        g[axis] = f / p[2];
        g[2] = -f * e / p[2];
        // the camera's point moves by −R(w × lever + v)
        let g = mat_t_vec(&row.r, g);
        let t = cross(lever, g);
        *o = ([-t[0], -t[1], -t[2], -g[0], -g[1], -g[2]], f * (c.m[axis] as f64 - e));
    }
    Some(out)
}

/// What holds a pose to `to`, known to `sigma` mm: the residuals (in sigmas)
/// and what a [`moved`] of the pose changes of them.
fn held_rows(to: &Pose, sigma: f64, pose: &Pose, about: V3) -> [([f64; 6], f64); 6] {
    let sigma = sigma.max(0.1);
    let turn = log(&mat_mul(&transpose(&to.r), &pose.r));
    let shift = sub(moved(pose, turn, [0.0; 3], about).camera_position(), to.camera_position());
    std::array::from_fn(|a| {
        let mut j = [0.0; 6];
        // the turn as far as it moves something 100 mm away
        j[a] = if a < 3 { 100.0 } else { 1.0 } / sigma;
        (j, if a < 3 { turn[a] * 100.0 / sigma } else { -shift[a - 3] / sigma })
    })
}

/// The pose a frame's corners alone give, from `start`, and its sum of
/// squares (px², the outliers held down). `motion`: seen through the shutter.
/// The corners of two cameras give one pose; where one of the two went by its
/// map, that holds it too.
fn from_corners<M: Moment>(m: &M, start: &Pose, motion: Option<&Motion>) -> (Pose, f64) {
    let count: usize = sights(m).map(|s| s.corners.len()).sum();
    let about = sights(m).flat_map(|s| s.corners).fold([0.0; 3], |s, c| add(s, c.x.map(f64::from)));
    let about = scale(about, 1.0 / count.max(1) as f64);
    let cost_at = |p: &Pose, sys: Option<(&mut [[f64; 6]; 6], &mut [f64; 6])>| -> f64 {
        let mut cost = 0.0;
        let mut sys = sys;
        let mut take = |j: [f64; 6], r: f64, w: f64| {
            // Huber's cost: quadratic near, linear beyond
            cost += r * r * w * (2.0 - w);
            if let Some((a, b)) = sys.as_mut() {
                for i in 0..6 {
                    b[i] += w * j[i] * r;
                    for k in 0..6 {
                        a[i][k] += w * j[i] * j[k];
                    }
                }
            }
        };
        for s in sights(m) {
            for c in s.corners {
                let row = motion.map_or(*p, |m| pose_after(p, m, c.dt_s as f64));
                let row = s.at.map_or(row, |a| seen_from(a, &row));
                let Some(rows) = corner_rows(c, s.f, &row, about) else { return f64::INFINITY };
                rows.into_iter().for_each(|(j, r)| take(j, r, huber(r / CORNER_PX, CORNER_HUBER)));
            }
        }
        if let Some((to, sigma)) = m.held() {
            held_rows(to, sigma, p, about).into_iter().for_each(|(j, r)| take(j.map(|v| v * CORNER_PX), r * CORNER_PX, 1.0));
        }
        cost
    };
    if count < 4 {
        return (*start, 0.0);
    }
    let (mut pose, mut lambda) = (*start, 1e-4);
    for _ in 0..15 {
        let (mut a, mut b) = ([[0.0; 6]; 6], [0.0; 6]);
        let cost = cost_at(&pose, Some((&mut a, &mut b)));
        let mut step = None;
        while lambda < 1e6 {
            let mut band = Band::new(6);
            for i in 0..6 {
                for k in 0..=i {
                    band.a[i][i - k] = a[i][k] * if i == k { 1.0 + lambda } else { 1.0 };
                }
            }
            if let Some(l) = band.cholesky() {
                let mut d = b.to_vec();
                l.solve(&mut d);
                let cand = moved(&pose, [d[0], d[1], d[2]], [d[3], d[4], d[5]], about);
                if cost_at(&cand, None) <= cost {
                    lambda = (lambda * 0.1).max(1e-9);
                    step = Some((cand, d.iter().fold(0.0f64, |m, v| m.max(v.abs()))));
                    break;
                }
            }
            lambda *= 10.0;
        }
        let Some((cand, size)) = step else { break };
        pose = cand;
        if size < 1e-6 {
            break;
        }
    }
    let cost = cost_at(&pose, None);
    (pose, cost)
}

/// Every frame's pose from its corners alone, better than the engine's: the
/// engine takes the planar solver's answer as it is, and joins the shutter
/// to it only on frames where that shows clearly. Whether the shutter is as
/// reported is decided for the whole scan.
fn on_their_own<M: Moment>(shots: &[M]) -> (Vec<Pose>, bool) {
    let alone = |starts: &[Pose], m: Option<&[Motion]>| -> (Vec<Pose>, f64) {
        let v: Vec<(Pose, f64)> =
            shots.par_iter().enumerate().map(|(i, s)| from_corners(s, &starts[i], m.map(|m| &m[i]))).collect();
        (v.iter().map(|p| p.0).collect(), v.iter().map(|p| p.1).sum())
    };
    let engine: Vec<Pose> = shots.iter().map(|s| s.shot().pose).collect();
    let (flat, flat_cost) = alone(&engine, None);
    if shots.iter().flat_map(sights).all(|s| s.points.iter().all(|p| p.dt_s == 0.0)) {
        return (flat, false);
    }
    let (bent, _) = alone(&flat, Some(&motions(shots, &flat)));
    let (bent, bent_cost) = alone(&bent, Some(&motions(shots, &bent)));
    if bent_cost < SHUTTER_GAIN * flat_cost { (bent, true) } else { (flat, false) }
}

// ── the surface ─────────────────────────────────────────────────────────────

/// One frame's points in one cell: of a moment of two cameras, each one's.
#[derive(Clone, Copy)]
struct Bin {
    key: u64,
    shot: u32,
    second: bool,
    n: u32,
    /// From the cell's corner: the sum, and the products' sums (xx xy xz yy yz zz).
    sum: V3,
    sq: [f64; 6],
    /// In the (first) camera's frame, the sum.
    cam: V3,
}

/// A cell several frames share, and their bins.
struct Cell {
    key: u64,
    bins: Range<usize>,
    corner: V3,
    mean: V3,
    normal: V3,
}

struct Surface {
    bins: Vec<Bin>,
    cells: Vec<Cell>,
}

impl Surface {
    /// The scan cut into cubes of `size` mm, their grid moved by `shift`
    /// (of a cell): a face that happens to lie on the cubes' boundary falls
    /// into two halves that cannot see each other, and moving the grid from
    /// step to step keeps that from mattering.
    fn cut<M: Moment>(shots: &[M], poses: &[Pose], motions: &[Motion], plane: Option<(V3, f64)>, size: f64, shift: V3) -> Surface {
        let key_of = |p: V3| {
            let c = [0, 1, 2].map(|a| ((p[a] / size + shift[a]).floor() as i64 + (1 << 20)).clamp(0, (1 << 21) - 1) as u64);
            (c[0] << 42) | (c[1] << 21) | c[2]
        };
        let corner_of = |k: u64| {
            let c = [k >> 42, (k >> 21) & 0x1f_ffff, k & 0x1f_ffff];
            [0, 1, 2].map(|a| (c[a] as f64 - (1u64 << 20) as f64 - shift[a]) * size)
        };
        let of_sight = |i: usize, s: Sight| {
            let place = Placer::new(poses[i], motions[i], plane, s.at);
            let mut bins: Vec<Bin> = Vec::new();
            let mut corner = [0.0; 3];
            for p in s.points {
                let (b, x) = (place.point(p), place.in_camera(p));
                if !b.iter().all(|c| c.is_finite()) {
                    continue;
                }
                let key = key_of(b);
                // consecutive points along a stripe share a cell
                if bins.last().is_none_or(|l| l.key != key) {
                    corner = corner_of(key);
                    bins.push(Bin { key, shot: i as u32, second: s.at.is_some(), n: 0, sum: [0.0; 3], sq: [0.0; 6], cam: [0.0; 3] });
                }
                let q = sub(b, corner);
                let bin = bins.last_mut().expect("just made");
                bin.n += 1;
                bin.sum = add(bin.sum, q);
                bin.cam = add(bin.cam, x);
                for (s, v) in bin.sq.iter_mut().zip([q[0] * q[0], q[0] * q[1], q[0] * q[2], q[1] * q[1], q[1] * q[2], q[2] * q[2]]) {
                    *s += v;
                }
            }
            // a stripe that leaves a cell and comes back
            bins.sort_by_key(|b| b.key);
            bins.dedup_by(|b, a| {
                let same = a.key == b.key;
                if same {
                    a.n += b.n;
                    a.sum = add(a.sum, b.sum);
                    a.cam = add(a.cam, b.cam);
                    a.sq.iter_mut().zip(b.sq).for_each(|(x, y)| *x += y);
                }
                same
            });
            bins
        };
        let per_shot: Vec<Vec<Bin>> = shots.par_iter().enumerate().map(|(i, m)| sights(m).flat_map(|s| of_sight(i, s)).collect()).collect();
        let mut bins: Vec<Bin> = per_shot.into_iter().flatten().collect();
        // stable, so a cell's bins stay in the frames' order
        bins.par_sort_by_key(|b| b.key);
        let mut cells = Vec::new();
        let mut at = 0;
        while at < bins.len() {
            let end = at + bins[at..].iter().take_while(|b| b.key == bins[at].key).count();
            if let Some(c) = Surface::cell(&bins, at..end, corner_of(bins[at].key), size) {
                cells.push(c);
            }
            at = end;
        }
        Surface { bins, cells }
    }

    fn cell(bins: &[Bin], range: Range<usize>, corner: V3, size: f64) -> Option<Cell> {
        let of = &bins[range.clone()];
        let n: u32 = of.iter().map(|b| b.n).sum();
        if moments(of.iter().map(|b| b.shot as usize)) < CELL_FRAMES || n < CELL_POINTS {
            return None;
        }
        let inv = 1.0 / n as f64;
        let mean = scale(of.iter().fold([0.0; 3], |s, b| add(s, b.sum)), inv);
        let mut sq = [0.0; 6];
        of.iter().for_each(|b| sq.iter_mut().zip(b.sq).for_each(|(x, y)| *x += y * inv));
        let (xx, xy, xz) = (sq[0] - mean[0] * mean[0], sq[1] - mean[0] * mean[1], sq[2] - mean[0] * mean[2]);
        let (yy, yz, zz) = (sq[3] - mean[1] * mean[1], sq[4] - mean[1] * mean[2], sq[5] - mean[2] * mean[2]);
        let (var, axes) = sym3_eigen(&[[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]);
        let (thin, next) = (var[2].max(0.0), var[1]);
        let surface = thin < CELL_THICK * size * size && thin < CELL_FLAT * next && next > CELL_WIDE * size * size;
        surface.then(|| Cell { key: of[0].key, bins: range, corner, mean: add(corner, mean), normal: axes[2] })
    }

    /// How widely the surface faces: see [`MIN_FACING`].
    fn facing(&self) -> f64 {
        let mut m = [[0.0; 3]; 3];
        for c in &self.cells {
            for i in 0..3 {
                for k in 0..3 {
                    m[i][k] += c.normal[i] * c.normal[k] / self.cells.len() as f64;
                }
            }
        }
        if self.cells.is_empty() { 0.0 } else { sym3_eigen(&m).0[2] }
    }

    /// How far apart the visits to one place lie, rms over the cells that
    /// had more than one (mm).
    fn visits_apart<M: Moment>(&self, shots: &[M]) -> Option<f64> {
        let (mut ss, mut n) = (0.0, 0usize);
        for c in &self.cells {
            let mut visits: Vec<(f64, f64)> = Vec::new();
            let mut last = i64::MIN;
            for b in &self.bins[c.bins.clone()] {
                let t = shots[b.shot as usize].shot().t_ns;
                if visits.is_empty() || t.saturating_sub(last) > VISIT_NS {
                    visits.push((0.0, 0.0));
                }
                last = t;
                let off = dot(sub(add(c.corner, scale(b.sum, 1.0 / b.n as f64)), c.mean), c.normal);
                let v = visits.last_mut().expect("just made");
                *v = (v.0 + off * b.n as f64, v.1 + b.n as f64);
            }
            visits.retain(|v| v.1 >= 5.0);
            for i in 1..visits.len() {
                for k in 0..i {
                    ss += (visits[i].0 / visits[i].1 - visits[k].0 / visits[k].1).powi(2);
                    n += 1;
                }
            }
        }
        (n > 0).then(|| (ss / n as f64).sqrt())
    }
}

/// How many moments those of a cell are, in order: the looks of two cameras at one share its pose, and count once.
fn moments(shots: impl Iterator<Item = usize>) -> usize {
    let mut last = usize::MAX;
    shots.filter(|&s| std::mem::replace(&mut last, s) != s).count()
}

// ── the equations ───────────────────────────────────────────────────────────

/// Three neighbouring frames of six numbers each.
const WIDTH: usize = 18;

/// A symmetric banded matrix, its lower half: `a[i][k]` is the entry (i, i − k).
struct Band {
    a: Vec<[f64; WIDTH]>,
}

impl Band {
    fn new(n: usize) -> Band {
        Band { a: vec![[0.0; WIDTH]; n] }
    }

    /// Adds the equation `coef·x[first..] = b` (already divided by its sigma).
    fn equation(&mut self, first: usize, coef: &[f64], b: f64, rhs: &mut [f64]) {
        for (p, &cp) in coef.iter().enumerate() {
            if cp == 0.0 {
                continue;
            }
            rhs[first + p] += cp * b;
            for (q, &cq) in coef[..=p].iter().enumerate() {
                self.a[first + p][p - q] += cp * cq;
            }
        }
    }

    fn times(&self, x: &[f64], y: &mut [f64]) {
        for (i, row) in self.a.iter().enumerate() {
            let mut s = row[0] * x[i];
            for k in 1..WIDTH.min(i + 1) {
                s += row[k] * x[i - k];
                y[i - k] += row[k] * x[i];
            }
            y[i] += s;
        }
    }

    /// Its Cholesky factor, in the same shape; `None` when it is not positive definite.
    fn cholesky(mut self) -> Option<Band> {
        for i in 0..self.a.len() {
            for k in (0..WIDTH.min(i + 1)).rev() {
                let j = i - k;
                let mut s = self.a[i][k];
                for m in k + 1..WIDTH.min(i + 1) {
                    if m - k < WIDTH {
                        s -= self.a[i][m] * self.a[j][m - k];
                    }
                }
                if k > 0 {
                    self.a[i][k] = s / self.a[j][0];
                } else {
                    if s.is_nan() || s <= 0.0 {
                        return None;
                    }
                    self.a[i][0] = s.sqrt();
                }
            }
        }
        Some(self)
    }

    /// With `self` a Cholesky factor: `x` becomes the solution for the right side `x`.
    fn solve(&self, x: &mut [f64]) {
        let n = self.a.len();
        for i in 0..n {
            for k in 1..WIDTH.min(i + 1) {
                x[i] -= self.a[i][k] * x[i - k];
            }
            x[i] /= self.a[i][0];
        }
        for i in (0..n).rev() {
            x[i] /= self.a[i][0];
            for k in 1..WIDTH.min(i + 1) {
                x[i - k] -= self.a[i][k] * x[i];
            }
        }
    }
}

/// One frame's stripe in one cell: `s·(j·δ + l·laser − offset) = b`, its
/// coefficients already times `s` (the root of its weight).
struct StripeRow {
    shot: usize,
    j: [f64; 6],
    l: V3,
    s: f64,
    b: f64,
}

struct System {
    /// Everything but the stripes.
    chain: Band,
    rhs: Vec<f64>,
    rows: Vec<StripeRow>,
    cells: Vec<Range<usize>>,
    /// The laser plane's own three equations: a weight, and what it pulls to.
    laser: Option<([f64; 3], V3)>,
}

/// The cells are summed in this many parts, always the same: the sums do not
/// depend on how many threads there are.
const PARTS: usize = 16;

impl System {
    /// The stripes' part of the normal equations times `x` (or, without `x`,
    /// their right side), each cell's offset eliminated.
    fn stripes(&self, x: Option<&[f64]>, y: &mut [f64]) {
        let n = y.len();
        let parts: Vec<Vec<f64>> = self
            .cells
            .par_chunks(self.cells.len().div_ceil(PARTS).max(1))
            .map(|cells| {
                let mut y = vec![0.0; n];
                let mut e: Vec<f64> = Vec::new();
                for c in cells {
                    let rows = &self.rows[c.clone()];
                    e.clear();
                    e.extend(rows.iter().map(|r| match x {
                        None => r.b,
                        Some(x) => {
                            let at = 6 * r.shot;
                            let mut s: f64 = r.j.iter().zip(&x[at..at + 6]).map(|(a, b)| a * b).sum();
                            if self.laser.is_some() {
                                s += dot(r.l, [x[n - 3], x[n - 2], x[n - 1]]);
                            }
                            s
                        }
                    }));
                    let (sum, weight) = rows.iter().zip(&e).fold((0.0, 0.0), |(a, w), (r, e)| (a + r.s * e, w + r.s * r.s));
                    let offset = sum / weight;
                    for (r, e) in rows.iter().zip(&e) {
                        let t = e - r.s * offset;
                        for (y, j) in y[6 * r.shot..6 * r.shot + 6].iter_mut().zip(r.j) {
                            *y += j * t;
                        }
                        if self.laser.is_some() {
                            for (y, l) in y[n - 3..].iter_mut().zip(r.l) {
                                *y += l * t;
                            }
                        }
                    }
                }
                y
            })
            .collect();
        for p in parts {
            y.iter_mut().zip(p).for_each(|(y, p)| *y += p);
        }
    }

    fn times(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        self.chain.times(&x[..self.chain.a.len()], y);
        if let Some((w, _)) = &self.laser {
            let at = x.len() - 3;
            for i in 0..3 {
                y[at + i] += w[i] * x[at + i];
            }
        }
        self.stripes(Some(x), y);
    }

    /// Conjugate gradients; `None` when the equations are not what they should be.
    fn solve(mut self) -> Option<Vec<f64>> {
        let frames = self.chain.a.len();
        let n = frames + if self.laser.is_some() { 3 } else { 0 };
        let mut r = std::mem::take(&mut self.rhs);
        let mut own = [0.0; 3];
        if let Some((w, to)) = &self.laser {
            for i in 0..3 {
                r.push(w[i] * to[i]);
                own[i] = w[i];
            }
        }
        self.stripes(None, &mut r);
        // the preconditioner: the chain, and each frame's own stripes as if the surface were known
        let mut near = Band { a: self.chain.a.clone() };
        for row in &self.rows {
            let at = 6 * row.shot;
            for p in 0..6 {
                for q in 0..=p {
                    near.a[at + p][p - q] += row.j[p] * row.j[q];
                }
            }
            for i in 0..3 {
                own[i] += row.l[i] * row.l[i];
            }
        }
        let near = near.cholesky()?;
        let ease = |r: &[f64]| {
            let mut z = r.to_vec();
            near.solve(&mut z[..frames]);
            z[frames..].iter_mut().zip(own).for_each(|(z, w)| *z /= w);
            z
        };
        let mul = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let (mut x, mut z) = (vec![0.0; n], ease(&r));
        let mut p = z.clone();
        let mut rz = mul(&r, &z);
        let goal = rz * 1e-8;
        let mut ap = vec![0.0; n];
        for _ in 0..300 {
            if rz <= goal || rz == 0.0 {
                break;
            }
            self.times(&p, &mut ap);
            let a = rz / mul(&p, &ap);
            if !a.is_finite() || a < 0.0 {
                return None;
            }
            x.iter_mut().zip(&p).for_each(|(x, p)| *x += a * p);
            r.iter_mut().zip(&ap).for_each(|(r, ap)| *r -= a * ap);
            z = ease(&r);
            let next = mul(&r, &z);
            let b = next / rz;
            rz = next;
            p.iter_mut().zip(&z).for_each(|(p, z)| *p = z + b * *p);
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }
}

/// The equations of everything but the stripes, about the poses as they are.
fn chain<M: Moment>(shots: &[M], poses: &[Pose], motions: &[Motion], rolling: bool, about: V3) -> (Band, Vec<f64>) {
    let mut band = Band::new(6 * shots.len());
    let mut rhs = vec![0.0; 6 * shots.len()];
    // each frame's corners: made in parallel, added in order
    let blocks: Vec<Vec<([f64; 6], f64)>> = shots
        .par_iter()
        .enumerate()
        .map(|(i, m)| {
            let mut out = m.held().map_or_else(Vec::new, |(to, sigma)| held_rows(to, sigma, &poses[i], about).to_vec());
            let count: usize = sights(m).map(|s| s.corners.len()).sum();
            if count < 4 {
                return out;
            }
            out.reserve(2 * count);
            for s in sights(m) {
                for c in s.corners {
                    let row = if rolling { pose_after(&poses[i], &motions[i], c.dt_s as f64) } else { poses[i] };
                    let row = s.at.map_or(row, |a| seen_from(a, &row));
                    for (j, r) in corner_rows(c, s.f, &row, about).into_iter().flatten() {
                        let w = huber(r / CORNER_PX, CORNER_HUBER).sqrt() / CORNER_PX;
                        out.push((j.map(|v| v * w), r * w));
                    }
                }
            }
            out
        })
        .collect();
    for (i, rows) in blocks.iter().enumerate() {
        for (j, b) in rows {
            band.equation(6 * i, j, *b, &mut rhs);
        }
        // never singular, whatever a frame lacks
        for a in 0..6 {
            band.a[6 * i + a][0] += 1e-6;
        }
    }
    let of = |i: usize| shots[i].shot();
    for i in 1..shots.len() {
        if !neighbours(of(i - 1), of(i)) {
            continue;
        }
        let dt = (of(i).t_ns - of(i - 1).t_ns) as f64 * 1e-9;
        if let Some(turn) = &of(i).turn {
            // camera → board of this frame, by the frame before and the gyroscope
            let by_gyro = mat_mul(&transpose(&poses[i - 1].r), turn);
            let e = log(&mat_mul(&by_gyro, &poses[i].r));
            let s = 1.0 / (TURN_RAD * (dt / FRAME_S).sqrt());
            for a in 0..3 {
                let mut j = [0.0; 12];
                (j[a], j[6 + a]) = (-s, s);
                band.equation(6 * (i - 1), &j, e[a] * s, &mut rhs);
            }
        }
        if i >= 2 && neighbours(of(i - 2), of(i - 1)) {
            let before = (of(i - 1).t_ns - of(i - 2).t_ns) as f64 * 1e-9;
            let c = [i - 2, i - 1, i].map(|k| poses[k].camera_position());
            let k = [1.0 / before, -1.0 / before - 1.0 / dt, 1.0 / dt];
            let s = 1.0 / (HAND_MM_S2 * 0.5 * (before + dt));
            for a in 0..3 {
                let mut j = [0.0; WIDTH];
                let mut change = 0.0;
                for m in 0..3 {
                    // the camera's centre moves by w × lever + v
                    let mut axis = [0.0; 3];
                    axis[a] = 1.0;
                    let t = cross(sub(c[m], about), axis);
                    for q in 0..3 {
                        j[6 * m + q] = k[m] * t[q] * s;
                    }
                    j[6 * m + 3 + a] = k[m] * s;
                    change += k[m] * c[m][a];
                }
                band.equation(6 * (i - 2), &j, -change * s, &mut rhs);
            }
        }
    }
    (band, rhs)
}

/// Two directions across `n`.
fn across(n: V3) -> [V3; 2] {
    let far = if n[0].abs() < 0.7 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let a = normalize(cross(n, far)).expect("not along n");
    [a, cross(n, a)]
}

/// The laser plane turned and shifted from `start`.
fn plane_at(start: (V3, f64), tilt: V3) -> (V3, f64) {
    let [a, b] = across(start.0);
    let n = add(start.0, add(scale(a, tilt[0]), scale(b, tilt[1])));
    (normalize(n).expect("a small turn"), start.1 + tilt[2])
}

/// One Gauss–Newton step from `poses`: the move of each frame, and of the
/// laser plane.
fn step<M: Moment>(shots: &[M], poses: &[Pose], motions: &[Motion], rolling: bool, surface: &Surface, about: V3, laser: Option<((V3, f64), V3)>) -> Option<Vec<f64>> {
    let (chain, rhs) = chain(shots, poses, motions, rolling, about);
    let tilts = laser.map(|(start, tilt)| (across(start.0), plane_at(start, tilt)));
    let (mut rows, mut cells) = (Vec::new(), Vec::with_capacity(surface.cells.len()));
    for c in &surface.cells {
        let from = rows.len();
        for b in surface.bins[c.bins.clone()].iter().filter(|b| b.n >= 2) {
            let x = add(c.corner, scale(b.sum, 1.0 / b.n as f64));
            let r = dot(c.normal, sub(c.mean, x));
            let s = huber(r / STRIPE_MM, STRIPE_HUBER).sqrt() / STRIPE_MM;
            let t = cross(sub(x, about), c.normal);
            let j = [t[0], t[1], t[2], c.normal[0], c.normal[1], c.normal[2]].map(|v| v * s);
            let l = tilts.map_or([0.0; 3], |(axes, (n, d))| {
                // along its ray a point follows the plane: −x(x·dn)/d for a turn, x/d for a shift; the ray begins where the camera
                // is that saw it, and the plane's distance is that from there
                let cam = scale(b.cam, 1.0 / b.n as f64);
                let from = shots[b.shot as usize].second().filter(|_| b.second).map(|(_, at)| at.t);
                let (ray, d) = from.map_or((cam, d), |c| (sub(cam, c), d - dot(n, c)));
                let along = dot(c.normal, mat_t_vec(&poses[b.shot as usize].r, ray)) / d * s;
                [-along * dot(cam, axes[0]), -along * dot(cam, axes[1]), along]
            });
            rows.push(StripeRow { shot: b.shot as usize, j, l, s, b: r * s });
        }
        if moments(rows[from..].iter().map(|r: &StripeRow| r.shot)) >= CELL_FRAMES {
            cells.push(from..rows.len());
        } else {
            rows.truncate(from);
        }
    }
    let laser = laser.map(|(_, tilt)| {
        let w = [LASER_TILT_RAD, LASER_TILT_RAD, LASER_MM].map(|s| 1.0 / (s * s));
        (w, scale(tilt, -1.0))
    });
    System { chain, rhs, rows, cells, laser }.solve()
}

/// The middle of the scan as `poses` place it: what the frames turn about.
fn middle<M: Moment>(shots: &[M], poses: &[Pose]) -> V3 {
    let (mut sum, mut n) = ([0.0; 3], 0.0);
    for (s, p) in shots.iter().zip(poses) {
        if let Some(q) = middle_point(s) {
            sum = add(sum, p.to_board(q));
            n += 1.0;
        }
    }
    scale(sum, 1.0 / f64::max(n, 1.0))
}

/// The frames as the engine placed them: what a fit is compared with.
pub fn as_solved<M: Moment>(shots: &[M]) -> Fit {
    let poses: Vec<Pose> = shots.iter().map(|s| s.shot().pose).collect();
    Fit { motions: vec![Motion::default(); shots.len()], poses, plane: None, report: Report::default() }
}

/// The frames of a scan fitted to each other. `warm`: an earlier fit of the
/// first of them, to go on from. The answer depends on the shots alone (and
/// on `warm`), not on the machine's threads.
pub fn fit<M: Moment>(shots: &[M], warm: Option<&Fit>, o: &Options) -> Fit {
    let t0 = Instant::now();
    let (own, rolling) = on_their_own(shots);
    let mut poses = own.clone();
    if let Some(w) = warm {
        let n = w.poses.len().min(poses.len());
        poses[..n].copy_from_slice(&w.poses[..n]);
    }
    let still = vec![Motion::default(); shots.len()];
    let motions_of = |p: &[Pose]| if rolling { motions(shots, p) } else { still.clone() };
    let about = middle(shots, &poses);
    let start = one_plane(shots).filter(|_| o.laser_plane);
    let (mut tilt, mut freed) = ([0.0; 3], false);
    let mut report = Report { frames: shots.len(), points: shots.iter().flat_map(sights).map(|s| s.points.len()).sum(), rolling_shutter: rolling, ..Report::default() };

    let first = if warm.is_some() { CELLS_MM.len() - WARM_STEPS } else { 0 };
    for (i, &size) in CELLS_MM.iter().enumerate().skip(first) {
        let m = motions_of(&poses);
        let plane = start.filter(|_| freed).map(|s| plane_at(s, tilt));
        // the golden ratio's multiples: never the same boundary twice
        let shift = [0.618, 0.755, 0.570].map(|g: f64| (g * (i + 1) as f64).fract());
        let surface = Surface::cut(shots, &poses, &m, plane, size, shift);
        report.facing = surface.facing();
        // the plane last, once the frames agree: before that it would take up what is theirs
        freed |= start.is_some() && i + 5 >= CELLS_MM.len() && report.facing >= MIN_FACING;
        let laser = start.filter(|_| freed).map(|s| (s, tilt));
        let Some(d) = step(shots, &poses, &m, rolling, &surface, about, laser) else {
            log::warn!("adjust: step {i} has no solution: stopped there");
            break;
        };
        report.steps += 1;
        report.cells = surface.cells.len();
        let mut most = 0.0f64;
        for (p, d) in poses.iter_mut().zip(d.chunks(6)) {
            let (w, v) = ([d[0], d[1], d[2]], [d[3], d[4], d[5]]);
            *p = moved(p, w, v, about);
            most = most.max(norm(v)).max(norm(w) * 100.0);
        }
        if freed {
            tilt = add(tilt, [d[d.len() - 3], d[d.len() - 2], d[d.len() - 1]]);
        }
        if most < STILL_MM && size == CELLS_MM[CELLS_MM.len() - 1] && (start.is_none() || freed) {
            break;
        }
    }

    let motions = motions_of(&poses);
    let plane = start.filter(|_| freed).map(|s| plane_at(s, tilt));
    let apart = |p: &[Pose], m: &[Motion], plane| Surface::cut(shots, p, m, plane, 4.0, [0.31, 0.47, 0.23]).visits_apart(shots);
    let engine: Vec<Pose> = shots.iter().map(|s| s.shot().pose).collect();
    report.visits_apart_before_mm = apart(&engine, &motions_of(&engine), None);
    report.visits_apart_after_mm = apart(&poses, &motions, plane);
    let mut moves: Vec<f64> = shots
        .iter()
        .zip(&poses)
        .filter_map(|(s, p)| middle_point(s).map(|x| norm(sub(p.to_board(x), s.shot().pose.to_board(x)))))
        .collect();
    moves.sort_by(f64::total_cmp);
    report.moved_median_mm = moves.get(moves.len() / 2).copied().unwrap_or(0.0);
    report.moved_max_mm = moves.last().copied().unwrap_or(0.0);
    report.laser_plane_moved =
        plane.zip(start).map(|(p, s)| (dot(p.0, s.0).clamp(-1.0, 1.0).acos().to_degrees(), p.1 - s.1));
    report.ms = t0.elapsed().as_secs_f64() * 1e3;
    Fit { poses, motions, plane, report }
}

/// How far pieces of the scan the fit never saw lie from the surface made of
/// the others (rms, mm): with the others placed by their corners alone, and
/// fitted. The pieces themselves are placed by their corners alone both
/// times, so a surface nearer to them is nearer to the truth, not only more
/// at one with itself. `None` when the pieces share too little.
pub fn held_out<M: Moment>(shots: &[M], o: &Options) -> Option<(f64, f64)> {
    let (own, rolling) = on_their_own(shots);
    let begun = shots.first()?.shot().t_ns;
    let piece = |s: &M| ((s.shot().t_ns - begun).max(0) / PIECE_NS) as usize;
    let (back, rest): (Vec<usize>, Vec<usize>) = (0..shots.len()).partition(|&i| piece(&shots[i]) % KEEP_BACK == KEEP_BACK - 1);
    let of = |ids: &[usize]| -> (Vec<M>, Vec<Pose>) { (ids.iter().map(|&i| shots[i].clone()).collect(), ids.iter().map(|&i| own[i]).collect()) };
    let ((back, back_poses), (rest, rest_poses)) = (of(&back), of(&rest));
    let motions_of = |s: &[M], p: &[Pose]| if rolling { motions(s, p) } else { vec![Motion::default(); s.len()] };
    let back_motions = motions_of(&back, &back_poses);
    let (size, shift) = (4.0, [0.31, 0.47, 0.23]);
    let off = |poses: &[Pose], motions: &[Motion], plane: Option<(V3, f64)>| -> Option<f64> {
        let model = Surface::cut(&rest, poses, motions, plane, size, shift);
        let seen = Surface::cut(&back, &back_poses, &back_motions, plane, size, shift);
        let (mut ss, mut n, mut at) = (0.0, 0usize, 0);
        while at < seen.bins.len() {
            let (key, p) = (seen.bins[at].key, piece(&back[seen.bins[at].shot as usize]));
            let end = at + seen.bins[at..].iter().take_while(|b| b.key == key && piece(&back[b.shot as usize]) == p).count();
            let (sum, points) = seen.bins[at..end].iter().fold(([0.0; 3], 0), |(s, n), b| (add(s, b.sum), n + b.n));
            if points >= 5 && let Ok(c) = model.cells.binary_search_by_key(&key, |c| c.key) {
                let c = &model.cells[c];
                ss += dot(sub(add(c.corner, scale(sum, 1.0 / points as f64)), c.mean), c.normal).powi(2);
                n += 1;
            }
            at = end;
        }
        (n >= 30).then(|| (ss / n as f64).sqrt())
    };
    let f = fit(&rest, None, o);
    Some((off(&rest_poses, &motions_of(&rest, &rest_poses), None)?, off(&f.poses, &f.motions, f.plane)?))
}

#[cfg(test)]
#[path = "adjust_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "adjust_both_tests.rs"]
pub(crate) mod both_tests;
