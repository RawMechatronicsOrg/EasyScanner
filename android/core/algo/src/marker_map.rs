//! The camera's pose from ring markers, with one camera: a map of where the
//! markers are, learned while the board is seen, and the pose from that map
//! when the board is not (docs/MARKER_POSE.md).
//!
//! One camera cannot measure a length, so the scale comes from the board:
//! every frame whose board pose the scan gate accepts is a camera at a known
//! place, and a marker seen from several such places is where its rays meet
//! ([`MarkerMap::learn`]). The map is therefore in the board's own frame, in
//! millimetres, and a pose from it ([`MarkerMap::locate`]) is a board pose
//! like any other: the cloud, the working volume and the photos need not know
//! which of the two a frame had.
//!
//! The pose is solved on whatever is in view: mapped markers, and the board
//! corners that are left. It comes with the three numbers the gate judges it
//! by: the reprojection error, the margin over the runner-up solution (points
//! in one plane have the board's own flip ambiguity) and [`MapPose::sigma_mm`],
//! what the pixel noise is worth in the working volume. The last one stands in
//! for the board's corner count, which says nothing about five markers.
//!
//! No OpenCV: every app that links `scan-algo` gets the same pose.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::geom::{
    Intrinsics, M3, Pose, V3, add, cross, dot, mat_mul, mat_t_vec, mat_vec, mean_scatter, norm, normalize, rodrigues,
    rotation_distance, scale, sub, sym3_eigen,
};
use crate::imu::{Hints, choose_branch};
use crate::precision::{Pt, fit_error, normal, sigma, solve};
use crate::ring::RingMarker;

#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct MarkerCfg {
    /// Look for ring markers, map them, and take the pose from them when the
    /// board alone does not give one the scan gate would accept. Off by
    /// default: the search costs time in every frame, and without markers in
    /// the scene there is nothing to find.
    pub enabled: bool,
    /// Views a marker's place must rest on …
    pub min_views: usize,
    /// … the two farthest apart by at least this angle, seen from the marker (deg) …
    pub min_parallax_deg: f64,
    /// … and how well they must agree (rms, px). Also the worst fit of a pose
    /// before a marker that does not belong is looked for.
    pub max_rms_px: f64,
    /// Fewest mapped markers for a pose without board corners, also after one
    /// was left out. Three always fit exactly, and with four a marker moved by
    /// a few mm still passes for noise now and then: the fifth is the check.
    pub min_markers: usize,
}

impl Default for MarkerCfg {
    fn default() -> Self {
        MarkerCfg { enabled: false, min_views: 6, min_parallax_deg: 8.0, max_rms_px: 1.5, min_markers: 5 }
    }
}

/// A marker's centre in one frame (px, distorted, as the detector gives it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight {
    pub id: u32,
    pub uv: [f64; 2],
}

/// What the detector found, without any number seen twice in the frame: two
/// stickers with one number, and no telling which is which.
pub fn sightings(found: &[RingMarker]) -> Vec<Sight> {
    found
        .iter()
        .filter(|m| found.iter().filter(|o| o.id == m.id).count() == 1)
        .map(|m| Sight { id: m.id, uv: [m.x, m.y] })
        .collect()
}

/// The pose the map gives, board→camera.
#[derive(Clone, Debug)]
pub struct MapPose {
    pub pose: Pose,
    /// The fit (px), over the numbers left after the pose's six: few points
    /// bend to their errors, and their plain rms would not show it.
    pub reproj_rms: f64,
    /// The runner-up solution's error over this one's, as the board's IPPE
    /// margin; both errors count as no less than [`NOISE_PX`].
    pub margin: f64,
    /// The farthest a point of the working volume is expected to be off
    /// (1 sigma, mm) for the pixel noise there is and for how well the
    /// markers were mapped.
    pub sigma_mm: f64,
    /// Mapped markers the pose rests on.
    pub markers: usize,
    /// A marker left out because the others disagree with it (it was moved).
    pub dropped: Option<u32>,
}

/// The noise a measured point is never better than (px): fits closer than
/// this are luck, and two solutions both within it are a tie.
pub const NOISE_PX: f64 = 0.3;
/// Views kept per marker; only views from new directions are added.
const MAX_VIEWS: usize = 48;
/// A view is new when the camera moved this far around the marker …
const NEW_VIEW_DEG: f64 = 2.0;
/// … or, while the marker has no place yet, this far at all (mm).
const NEW_VIEW_MM: f64 = 10.0;
/// A sighting further than this from the marker's place is not of that place (px).
const OUTLIER_PX: f64 = 4.0;
/// This many such sightings in a row, and the marker has been moved.
const MOVED_FRAMES: u32 = 5;
/// Directions the camera is tried from when nothing says where it is.
const STARTS: usize = 24;
/// Two solutions closer than this are one (rad).
const SAME_SOLUTION: f64 = 2.0 * PI / 180.0;

#[derive(Clone, Copy, Debug)]
struct View {
    pose: Pose,
    /// Undistorted, normalised.
    m: [f64; 2],
    /// Focal length (px), to state errors in pixels.
    f: f64,
}

#[derive(Clone, Debug, Default)]
struct Mark {
    views: Vec<View>,
    /// Where it is (board frame, mm), once the views agree.
    at: Option<V3>,
    /// The covariance of `at` (mm²).
    cov: M3,
    misses: u32,
}

#[derive(Clone, Debug, Default)]
pub struct MarkerMap {
    marks: BTreeMap<u32, Mark>,
}

impl MarkerMap {
    pub fn clear(&mut self) {
        self.marks.clear();
    }

    /// The markers whose places are known (board frame, mm).
    pub fn mapped(&self) -> impl Iterator<Item = (u32, V3)> + '_ {
        self.marks.iter().filter_map(|(&id, m)| m.at.map(|x| (id, x)))
    }

    /// One frame with a board pose that can be trusted: `pose` must come from
    /// the board alone, or the map would be confirming itself.
    pub fn learn(&mut self, cfg: &MarkerCfg, k: &Intrinsics, pose: &Pose, seen: &[Sight]) {
        let f = focal(k);
        for s in seen {
            let view = View { pose: *pose, m: k.undistort(s.uv[0], s.uv[1]), f };
            let mark = self.marks.entry(s.id).or_default();
            if let Some(x) = mark.at {
                if view_error(&view, x).is_some_and(|e| e <= OUTLIER_PX) {
                    mark.misses = 0;
                } else {
                    mark.misses += 1;
                    if mark.misses >= MOVED_FRAMES {
                        *mark = Mark::default();
                        mark.views.push(view);
                    }
                    continue;
                }
            }
            if mark.add(view) {
                let placed = triangulate(cfg, &mark.views);
                mark.at = placed.map(|p| p.0);
                mark.cov = placed.map_or([[0.0; 3]; 3], |p| p.1);
            }
        }
    }

    /// The pose from the mapped markers in view together with `board`: the
    /// board corners in view (board frame, mm) and their pixels.
    ///
    /// `prev` is the last pose, if recent, and `hints` what gravity and the
    /// gyroscope expect: they pick between solutions that fit alike, and the
    /// margin still says that there were two. `probes` are the places
    /// `sigma_mm` is measured at ([`crate::volume::Volume::probes`]).
    pub fn locate(
        &self,
        cfg: &MarkerCfg,
        k: &Intrinsics,
        seen: &[Sight],
        board: &[(V3, [f64; 2])],
        prev: Option<&Pose>,
        hints: &Hints,
        probes: &[V3],
    ) -> Option<MapPose> {
        let f = focal(k);
        let mut pts: Vec<Pt> = seen
            .iter()
            .filter_map(|s| {
                let mark = self.marks.get(&s.id)?;
                Some(Pt { x: mark.at?, cov: mark.cov, m: k.undistort(s.uv[0], s.uv[1]), id: Some(s.id) })
            })
            .collect();
        let markers = pts.len();
        // a few corners fix the board's plane, but its tilt is what they do
        // not give: the markers still have to
        if markers < cfg.min_markers && (board.len() < 4 || markers < 2) {
            return None;
        }
        pts.extend(board.iter().map(|&(x, uv)| Pt { x, cov: [[0.0; 3]; 3], m: k.undistort(uv[0], uv[1]), id: None }));

        let mut found = solutions(&pts, f, prev);
        let mut dropped = None;
        if fit_error(&pts, found.first()?.1) > cfg.max_rms_px && markers > cfg.min_markers {
            // one marker that was moved bends the whole fit: the one without which the rest
            // agree. When they agree without either of two, there is no telling which it was
            let without = |id: u32| pts.iter().filter(|p| p.id != Some(id)).copied().collect::<Vec<Pt>>();
            let mut fitting = pts.iter().filter_map(|p| p.id).filter_map(|id| {
                let (rest, s) = (without(id), solutions(&without(id), f, prev));
                (fit_error(&rest, s.first()?.1) <= cfg.max_rms_px).then_some((id, rest, s))
            });
            if let (Some((id, rest, s)), None) = (fitting.next(), fitting.next()) {
                pts = rest;
                found = s;
                dropped = Some(id);
            }
        }
        let fits: Vec<(M3, f64)> = found.iter().map(|(p, e)| (p.r, e.max(NOISE_PX))).collect();
        let (i, margin) = choose_branch(&fits, prev.map(|p| &p.r), hints)?;
        let (pose, rms) = found[i];
        let reproj_rms = fit_error(&pts, rms);
        let sigma_mm = sigma(&pts, f, &pose, NOISE_PX.max(reproj_rms * 0.5f64.sqrt()), probes)?;
        Some(MapPose { pose, reproj_rms, margin, sigma_mm, markers: markers - dropped.is_some() as usize, dropped })
    }
}

impl Mark {
    /// Keep the view if it is from somewhere new.
    fn add(&mut self, v: View) -> bool {
        let c = v.pose.camera_position();
        let near = |o: &View| {
            let oc = o.pose.camera_position();
            match self.at {
                Some(x) => angle(sub(c, x), sub(oc, x)) < NEW_VIEW_DEG.to_radians(),
                None => norm(sub(c, oc)) < NEW_VIEW_MM,
            }
        };
        if self.views.iter().any(near) {
            return false;
        }
        if self.views.len() == MAX_VIEWS {
            self.views.remove(0);
        }
        self.views.push(v);
        true
    }
}

fn focal(k: &Intrinsics) -> f64 {
    0.5 * (k.fx + k.fy)
}

fn angle(a: V3, b: V3) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}

/// Reprojection error of `x` in a view (px); `None` behind the camera.
fn view_error(v: &View, x: V3) -> Option<f64> {
    let c = v.pose.to_cam(x);
    (c[2] > 1.0).then(|| v.f * (c[0] / c[2] - v.m[0]).hypot(c[1] / c[2] - v.m[1]))
}

/// Where the views' rays meet and the covariance of that (mm²), if the views
/// are enough, far enough apart and agree.
fn triangulate(cfg: &MarkerCfg, views: &[View]) -> Option<(V3, M3)> {
    if views.len() < cfg.min_views.max(2) {
        return None;
    }
    // the point nearest all the rays
    let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
    for v in views {
        let d = normalize(mat_t_vec(&v.pose.r, [v.m[0], v.m[1], 1.0]))?;
        let c = v.pose.camera_position();
        for i in 0..3 {
            for j in 0..3 {
                let p = (i == j) as u8 as f64 - d[i] * d[j];
                a[i][j] += p;
                b[i] += p * c[j];
            }
        }
    }
    let mut x = solve(a, b)?;
    let mut info = a;
    // then least squares in pixels, a view that is off counting less
    for _ in 0..8 {
        let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
        for v in views {
            let c = v.pose.to_cam(x);
            if c[2] <= 1.0 {
                return None;
            }
            let (u, w) = (c[0] / c[2], c[1] / c[2]);
            let r = [v.f * (v.m[0] - u), v.f * (v.m[1] - w)];
            let weight = 1.0 / r[0].hypot(r[1]).max(1.0);
            for (axis, e) in [(0, u), (1, w)] {
                let j: V3 = std::array::from_fn(|i| v.f * (v.pose.r[axis][i] - e * v.pose.r[2][i]) / c[2]);
                for p in 0..3 {
                    b[p] += weight * j[p] * r[axis];
                    for q in 0..3 {
                        a[p][q] += weight * j[p] * j[q];
                    }
                }
            }
        }
        let step = solve(a, b)?;
        info = a;
        x = add(x, step);
        if norm(step) < 1e-4 {
            break;
        }
    }
    let good: Vec<(f64, V3)> = views
        .iter()
        .filter_map(|v| view_error(v, x).filter(|&e| e <= OUTLIER_PX).map(|e| (e, sub(v.pose.camera_position(), x))))
        .collect();
    let rms = (good.iter().map(|(e, _)| e * e).sum::<f64>() / good.len().max(1) as f64).sqrt();
    let mut parallax: f64 = 0.0;
    for (i, a) in good.iter().enumerate() {
        for b in &good[i + 1..] {
            parallax = parallax.max(angle(a.1, b.1));
        }
    }
    // two stickers with one number cannot agree on one place
    let agree = good.len() >= cfg.min_views && good.len() * 5 >= views.len() * 4;
    if !agree || rms > cfg.max_rms_px || parallax.to_degrees() < cfg.min_parallax_deg {
        return None;
    }
    // the views' disagreement is their board poses' jitter as much as pixel noise
    let var = 0.5 * rms.max(NOISE_PX).powi(2);
    let mut cov = [[0.0; 3]; 3];
    for (i, row) in cov.iter_mut().enumerate() {
        let mut e = [0.0; 3];
        e[i] = var;
        *row = solve(info, e)?;
    }
    Some((x, cov))
}

/// Levenberg–Marquardt on the pose; the fit's rms (px).
fn refine(pts: &[Pt], f: f64, start: Pose, steps: usize) -> Option<(Pose, f64)> {
    let mut p = start;
    let (mut a, mut b, mut cost) = normal(pts, f, &p)?;
    let mut lambda = 1e-3;
    for _ in 0..steps {
        let mut damped = a;
        for (i, row) in damped.iter_mut().enumerate() {
            row[i] *= 1.0 + lambda;
        }
        let step = solve(damped, b)?;
        let next = Pose {
            r: mat_mul(&rodrigues([step[0], step[1], step[2]]), &p.r),
            t: add(p.t, [step[3], step[4], step[5]]),
        };
        match normal(pts, f, &next) {
            Some(n) if n.2 <= cost => {
                let gain = cost - n.2;
                p = next;
                (a, b, cost) = n;
                lambda *= 0.1;
                if gain <= 1e-9 * cost + 1e-12 {
                    break;
                }
            }
            _ => lambda *= 10.0,
        }
    }
    Some((p, (cost / pts.len() as f64).sqrt()))
}

/// The distinct poses the points allow, best first (at most two), the camera
/// on the board's printed side.
fn solutions(pts: &[Pt], f: f64, prev: Option<&Pose>) -> Vec<(Pose, f64)> {
    if pts.len() < 4 {
        return Vec::new();
    }
    let rough = prev.copied().into_iter().chain(starts(pts)).filter_map(|s| refine(pts, f, s, 15));
    let mut best: Vec<(Pose, f64)> = Vec::new();
    for s in rough.filter(|s| s.0.camera_position()[2] < 0.0) {
        match best.iter().position(|b| rotation_distance(&b.0.r, &s.0.r) < SAME_SOLUTION) {
            Some(i) if s.1 < best[i].1 => best[i] = s,
            Some(_) => {}
            None => best.push(s),
        }
    }
    best.sort_by(|a, b| a.1.total_cmp(&b.1));
    best.truncate(4);
    // the barrier between a flat set's two tilts is low: the steps from afar
    // go over it, so the other tilt gets a start of its own
    if let Some(m) = best.first().and_then(|b| mirrored(pts, &b.0)) {
        best.push((m, f64::INFINITY));
    }
    // settled, two starts of one valley may turn out to be one solution
    let mut out: Vec<(Pose, f64)> = Vec::new();
    for s in best.into_iter().filter_map(|s| refine(pts, f, s.0, 40)) {
        if s.0.camera_position()[2] < 0.0 && out.iter().all(|o| rotation_distance(&o.0.r, &s.0.r) >= SAME_SOLUTION) {
            out.push(s);
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out.truncate(2);
    out
}

/// Poses to start from: the camera looking at the points' middle from
/// directions spread over the half-space above the board. For each, the roll
/// and the distance that lay the points over their images as well as a
/// similarity of the image can.
fn starts(pts: &[Pt]) -> impl Iterator<Item = Pose> + '_ {
    let n = pts.len() as f64;
    let c = scale(pts.iter().fold([0.0; 3], |s, p| add(s, p.x)), 1.0 / n);
    let m = pts.iter().fold([0.0; 2], |s, p| [s[0] + p.m[0] / n, s[1] + p.m[1] / n]);
    (0..STARTS).filter_map(move |i| {
        // a golden spiral over the half sphere; the camera side is -Z
        let up = 1.0 - (i as f64 + 0.5) / STARTS as f64;
        let az = i as f64 * PI * (3.0 - 5f64.sqrt());
        let flat = (1.0 - up * up).sqrt();
        let z = [-flat * az.cos(), -flat * az.sin(), up];
        let x = normalize(cross(if up.abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] }, z))?;
        let look: M3 = [x, cross(z, x), z];
        let (mut re, mut im, mut size) = (0.0, 0.0, 0.0);
        for p in pts {
            let q = mat_vec(&look, sub(p.x, c));
            let (u, v) = (p.m[0] - m[0], p.m[1] - m[1]);
            re += q[0] * u + q[1] * v;
            im += q[0] * v - q[1] * u;
            size += q[0] * q[0] + q[1] * q[1];
        }
        let s = re.hypot(im) / size;
        if !s.is_finite() || s < 1e-6 {
            return None;
        }
        let r = mat_mul(&rodrigues([0.0, 0.0, im.atan2(re)]), &look);
        let depth = 1.0 / s;
        Some(Pose { r, t: sub([m[0] * depth, m[1] * depth, depth], mat_vec(&r, c)) })
    })
}

/// The other pose from which points in one plane look nearly the same: their
/// depths about their middle turned around along the line of sight.
fn mirrored(pts: &[Pt], p: &Pose) -> Option<Pose> {
    let (c, scatter) = mean_scatter(&pts.iter().map(|p| p.x).collect::<Vec<V3>>())?;
    let flat = sym3_eigen(&scatter).1[2];
    let mid = p.to_cam(c);
    let r = mat_mul(&reflection(normalize(mid)?), &mat_mul(&p.r, &reflection(flat)));
    Some(Pose { r, t: sub(mid, mat_vec(&r, c)) })
}

/// The mirror image through the plane with unit normal `n`.
fn reflection(n: V3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64 - 2.0 * n[i] * n[j]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: Intrinsics =
        Intrinsics { fx: 1000.0, fy: 1004.0, cx: 641.0, cy: 478.0, dist: [0.06, -0.12, 0.0005, -0.0004, 0.03], width: 1280.0, height: 960.0 };
    /// The A3 board, 270 x 360 mm, and 150 mm above it.
    const SIZE: V3 = [270.0, 360.0, 150.0];

    fn cfg() -> MarkerCfg {
        MarkerCfg { enabled: true, ..Default::default() }
    }

    fn probes() -> Vec<V3> {
        (0..8).map(|i| [SIZE[0] * (i & 1) as f64, SIZE[1] * (i >> 1 & 1) as f64, -SIZE[2] * (i >> 2) as f64]).collect()
    }

    /// Gaussian pixel noise.
    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self, s: f64) -> f64 {
            s * (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (2.0 * PI * self.unit()).cos()
        }
    }

    /// A camera `dist` mm from the board's middle, `az`/`tilt` degrees around and off the vertical.
    fn camera(az: f64, tilt: f64, dist: f64) -> Pose {
        let (az, tilt) = (az.to_radians(), tilt.to_radians());
        let c = [SIZE[0] / 2.0, SIZE[1] / 2.0, -30.0];
        let out = [tilt.sin() * az.cos(), tilt.sin() * az.sin(), -tilt.cos()];
        let z = scale(out, -1.0);
        let x = normalize(cross([0.1, 1.0, 0.0], z)).unwrap();
        let r = [x, cross(z, x), z];
        Pose { r, t: scale(mat_vec(&r, add(c, scale(out, dist))), -1.0) }
    }

    /// Markers on the table and on the object's faces.
    fn solid() -> Vec<(u32, V3)> {
        vec![
            (0, [40.0, 60.0, 0.0]),
            (1, [230.0, 70.0, 0.0]),
            (2, [220.0, 300.0, 0.0]),
            (3, [50.0, 290.0, 0.0]),
            (4, [110.0, 150.0, -60.0]),
            (5, [160.0, 210.0, -95.0]),
        ]
    }

    fn see(pose: &Pose, marks: &[(u32, V3)], noise: f64, rng: &mut Rng) -> Vec<Sight> {
        marks
            .iter()
            .map(|&(id, x)| {
                let p = K.project(pose.to_cam(x)).unwrap();
                Sight { id, uv: [p[0] + rng.normal(noise), p[1] + rng.normal(noise)] }
            })
            .collect()
    }

    fn mapped(marks: &[(u32, V3)], noise: f64, rng: &mut Rng) -> MarkerMap {
        let mut map = MarkerMap::default();
        for i in 0..40 {
            let p = camera(-30.0 + 2.0 * i as f64, 25.0 + 10.0 * (i as f64 * 0.4).sin(), 420.0);
            map.learn(&cfg(), &K, &p, &see(&p, marks, noise, rng));
        }
        map
    }

    /// The farthest a probe is from where it should be.
    fn error_mm(got: &Pose, truth: &Pose) -> f64 {
        crate::gate::displacement(truth, got, &probes())
    }

    #[test]
    fn maps_the_markers_in_the_boards_frame() {
        let map = mapped(&solid(), 0.2, &mut Rng(1));
        let got: BTreeMap<u32, V3> = map.mapped().collect();
        assert_eq!(got.len(), 6);
        for (id, x) in solid() {
            let off = norm(sub(got[&id], x));
            assert!(off < 0.25, "marker {id}: {off:.3} mm");
        }
    }

    #[test]
    fn one_place_is_not_enough_to_map_from() {
        let (mut map, mut rng) = (MarkerMap::default(), Rng(2));
        for i in 0..200 {
            let p = camera(0.02 * i as f64, 30.0, 420.0);
            map.learn(&cfg(), &K, &p, &see(&p, &solid(), 0.2, &mut rng));
        }
        assert_eq!(map.mapped().count(), 0, "4° around the board is no parallax");
    }

    #[test]
    fn the_pose_without_a_board_and_without_a_prior() {
        let mut rng = Rng(3);
        let map = mapped(&solid(), 0.2, &mut rng);
        // all round the object, far from where the map was made
        let (mut worst, mut worst_sigma, mut n): (f64, f64, u32) = (0.0, 0.0, 0);
        for i in 0..72 {
            let truth = camera(5.0 * i as f64, 20.0 + (i % 5) as f64 * 9.0, 330.0 + (i % 7) as f64 * 30.0);
            let got = map.locate(&cfg(), &K, &see(&truth, &solid(), 0.2, &mut rng), &[], None, &Hints::default(), &probes()).unwrap();
            let e = error_mm(&got.pose, &truth);
            assert!(got.margin >= 3.0, "view {i}: margin {}", got.margin);
            assert!(e < 4.0 * got.sigma_mm, "view {i}: {e:.2} mm off, sigma {:.2}", got.sigma_mm);
            worst = worst.max(e);
            worst_sigma = worst_sigma.max(got.sigma_mm);
            n += 1;
        }
        eprintln!("{n} views: worst {worst:.2} mm at the volume's corners, sigma to {worst_sigma:.2} mm");
        assert!(worst < 1.5, "{worst:.2} mm");
    }

    #[test]
    fn markers_in_one_plane_say_when_they_are_ambiguous() {
        let flat: Vec<(u32, V3)> = solid().into_iter().filter(|m| m.1[2] == 0.0).collect();
        let mut rng = Rng(4);
        let map = mapped(&flat, 0.1, &mut rng);
        // four are enough to show it
        let cfg = || MarkerCfg { min_markers: 4, ..cfg() };
        // close and tilted there is no doubt
        let truth = camera(10.0, 40.0, 380.0);
        let got = map.locate(&cfg(), &K, &see(&truth, &flat, 0.1, &mut rng), &[], None, &Hints::default(), &probes()).unwrap();
        assert!(got.margin >= 3.0 && error_mm(&got.pose, &truth) < 1.5);
        // a tight group far away: perspective no longer tells the two tilts apart
        let tight: Vec<(u32, V3)> =
            flat.iter().map(|&(id, x)| (id, [135.0 + 0.3 * (x[0] - 135.0), 180.0 + 0.3 * (x[1] - 180.0), 0.0])).collect();
        let map = mapped(&tight, 0.1, &mut rng);
        let truth = camera(10.0, 15.0, 1500.0);
        let seen = see(&truth, &tight, 0.1, &mut rng);
        let got = map.locate(&cfg(), &K, &seen, &[], None, &Hints::default(), &probes()).unwrap();
        assert!(got.margin < 3.0, "margin {}", got.margin);
        // the gyroscope's rotation picks the right one, and the margin still warns
        let told = map.locate(&cfg(), &K, &seen, &[], None, &Hints { rotation: Some(truth.r), down: None }, &probes()).unwrap();
        assert!(rotation_distance(&told.pose.r, &truth.r).to_degrees() < 5.0);
        assert!(told.margin < 3.0);
    }

    #[test]
    fn a_moved_marker_is_left_out_then_mapped_again() {
        let mut rng = Rng(5);
        let mut map = mapped(&solid(), 0.2, &mut rng);
        let mut moved = solid();
        moved[4].1[0] += 12.0;
        let truth = camera(40.0, 35.0, 400.0);
        let got = map.locate(&cfg(), &K, &see(&truth, &moved, 0.2, &mut rng), &[], None, &Hints::default(), &probes()).unwrap();
        assert_eq!(got.dropped, Some(4));
        assert_eq!(got.markers, 5);
        assert!(error_mm(&got.pose, &truth) < 1.5);
        // the board is back: the map follows the marker
        for i in 0..40 {
            let p = camera(2.0 * i as f64, 30.0, 420.0);
            map.learn(&cfg(), &K, &p, &see(&p, &moved, 0.2, &mut rng));
        }
        let at = map.mapped().find(|m| m.0 == 4).expect("mapped again").1;
        assert!(norm(sub(at, moved[4].1)) < 0.4);
    }

    #[test]
    fn too_few_markers_or_markers_in_a_line_give_no_pose() {
        let mut rng = Rng(6);
        let truth = camera(0.0, 35.0, 400.0);
        let map = mapped(&solid(), 0.2, &mut rng);
        let seen = see(&truth, &solid()[..3], 0.2, &mut rng);
        assert!(map.locate(&cfg(), &K, &seen, &[], None, &Hints::default(), &probes()).is_none());
        let line: Vec<(u32, V3)> = (0..5).map(|i| (i, [30.0 + 50.0 * i as f64, 180.0, 0.0])).collect();
        let map = mapped(&line, 0.0, &mut rng);
        assert_eq!(map.mapped().count(), 5);
        let got = map.locate(&cfg(), &K, &see(&truth, &line, 0.0, &mut rng), &[], None, &Hints::default(), &probes());
        assert!(got.is_none_or(|p| p.sigma_mm > 20.0), "a line leaves the turn about it open");
    }

    #[test]
    fn what_is_left_of_the_board_helps() {
        let mut rng = Rng(7);
        let map = mapped(&solid(), 0.2, &mut rng);
        let truth = camera(60.0, 35.0, 400.0);
        let corners: Vec<(V3, [f64; 2])> = [[45.0, 45.0], [90.0, 45.0], [45.0, 90.0], [90.0, 90.0]]
            .map(|[x, y]| {
                let p = K.project(truth.to_cam([x, y, 0.0])).unwrap();
                ([x, y, 0.0], [p[0] + rng.normal(0.2), p[1] + rng.normal(0.2)])
            })
            .to_vec();
        let two = see(&truth, &solid()[4..], 0.2, &mut rng);
        assert!(map.locate(&cfg(), &K, &two, &[], None, &Hints::default(), &probes()).is_none());
        let got = map.locate(&cfg(), &K, &two, &corners, None, &Hints::default(), &probes()).unwrap();
        assert!(error_mm(&got.pose, &truth) < 4.0 * got.sigma_mm);
    }

    /// 3 s of a slow hand at 30 fps through the scan gate, posed by the map
    /// alone. How many of `n` such scans let a frame through that puts a
    /// probe over 3 mm off, and how many frames got through at all.
    fn scans(n: u64, marks: &[(u32, V3)], arc: f64, jitter_deg: f64, shift: f64) -> (u32, usize) {
        use crate::gate::{FrameGate, FrameInput, GateCfg, displacement};
        use crate::keyframe::{PoseTrack, TrackedPose};
        let vol = crate::volume::Volume { board_w: SIZE[0], board_h: SIZE[1], margin: 20.0, height: SIZE[2] };
        let (gate_cfg, probes) = (GateCfg::default(), vol.probes());
        let (mut bad, mut accepted) = (0, 0);
        for seed in 0..n {
            let mut rng = Rng(1000 + seed);
            let mut map = MarkerMap::default();
            for i in 0..60 {
                let p = camera(arc * i as f64 / 60.0, 35.0, 420.0);
                let seen = see(&p, marks, 0.2, &mut rng);
                // what the board said, turned about its middle by the pose's jitter
                let w = [0.0; 3].map(|_: f64| rng.normal(jitter_deg.to_radians()));
                let mid = [SIZE[0] / 2.0, SIZE[1] / 2.0, 0.0];
                let told = crate::imu::with_rotation(&p, mat_mul(&rodrigues(w), &p.r), mid);
                map.learn(&cfg(), &K, &told, &seen);
            }
            let mut now = marks.to_vec();
            let (which, way) = (seed as usize % marks.len(), rng.unit() * 2.0 * PI);
            now[which].1 = add(now[which].1, [shift * way.cos(), shift * way.sin(), 0.0]);
            let (mut gate, mut track, mut prev, mut off) = (FrameGate::default(), PoseTrack::new(128), None, 0.0f64);
            let from = 360.0 * rng.unit();
            for i in 0..90 {
                let ts = 1_000_000_000 + i * 33_333_333;
                let truth = camera(from + 0.1 * i as f64, 35.0, 400.0);
                let got = map.locate(&cfg(), &K, &see(&truth, &now, 0.2, &mut rng), &[], prev.as_ref(), &Hints::default(), &probes);
                prev = got.as_ref().map(|g| g.pose);
                let tracked = got.map(|g| TrackedPose {
                    ts_ns: ts,
                    pose: g.pose,
                    reproj_rms: g.reproj_rms,
                    corners: 0,
                    sigma_mm: Some(g.sigma_mm),
                    from_markers: true,
                    margin: g.margin,
                    stripe_px: 0,
                    kept: 0,
                    sharpness: 1.0,
                });
                track.push(ts, tracked);
                let input = tracked.and_then(|t| FrameInput::from_track(&gate_cfg, &track, &vol.corners(&t.pose), 35, Default::default()));
                if gate.check(&gate_cfg, input.as_ref()).is_accept() {
                    accepted += 1;
                    off = off.max(displacement(&truth, &tracked.unwrap().pose, &probes));
                }
            }
            bad += (off > 3.0) as u32;
        }
        (bad, accepted)
    }

    #[test]
    fn a_moved_marker_or_a_poor_map_does_not_reach_the_cloud() {
        let five = || solid()[1..].to_vec();
        for (name, marks, arc, jitter, shift, frames) in [
            ("five, untouched", five(), 60.0, 0.05, 0.0, 6000),
            ("five, one moved 3 mm", five(), 60.0, 0.05, 3.0, 0),
            ("five, one moved 6 mm", five(), 60.0, 0.05, 6.0, 0),
            ("six, one moved 3 mm", solid(), 60.0, 0.05, 3.0, 0),
            ("six, one moved 6 mm", solid(), 60.0, 0.05, 6.0, 0),
            ("five, mapped over 25 deg of jitter", five(), 25.0, 0.1, 0.0, 0),
            ("six, mapped over 25 deg of jitter", solid(), 25.0, 0.1, 0.0, 0),
        ] {
            let (bad, accepted) = scans(100, &marks, arc, jitter, shift);
            eprintln!("{name}: {bad} of 100 scans with a frame over 3 mm off, {accepted} of 9000 frames accepted");
            assert!(bad <= 1, "{name}: {bad} of 100");
            assert!(accepted >= frames, "{name}: only {accepted} frames");
        }
    }

    #[test]
    fn a_number_seen_twice_is_not_used() {
        let m = |id, x| RingMarker { id, x, y: 5.0, a: 8.0, b: 7.0, angle: 0.0, rotation: 0.0, corrected: 0, contrast: 150.0 };
        let s = sightings(&[m(1, 10.0), m(2, 20.0), m(1, 30.0)]);
        assert_eq!(s, [Sight { id: 2, uv: [20.0, 5.0] }]);
    }
}
