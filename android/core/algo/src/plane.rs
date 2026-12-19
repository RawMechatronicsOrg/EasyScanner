//! Laser-plane calibration: accumulate laser-on-board stripe lines (camera
//! frame, mm) across board orientations and fit the plane `n·X = d` the
//! rigidly mounted line laser sweeps. Port of the desktop prototype's `laser_plane.py`.

use crate::geom::{V3, cross, dot, mean_scatter, norm, scale, sub, sym3_eigen};

/// Small, fast, seedable PRNG (xorshift64*) for RANSAC sampling.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `0..n` (n > 0).
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 11) as u128 * n as u128) >> 53) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneFit {
    /// Unit normal, oriented toward the camera (`n.z ≤ 0`).
    pub n: V3,
    pub d: f64,
    pub rms_mm: f64,
    pub inliers: usize,
}

/// RANSAC (3-point planes, most inliers within `tol_mm`), then a least-squares
/// refit on the inliers.
pub fn fit_plane_ransac(pts: &[V3], tol_mm: f64, iters: usize, rng: &mut Rng) -> Option<PlaneFit> {
    if pts.len() < 3 {
        return None;
    }
    let mut best_cnt = 0usize;
    let mut best: Option<(V3, V3)> = None;
    for _ in 0..iters {
        let a = pts[rng.below(pts.len())];
        let b = pts[rng.below(pts.len())];
        let c = pts[rng.below(pts.len())];
        let nrm = cross(sub(b, a), sub(c, a));
        let ln = norm(nrm);
        if ln < 1e-9 {
            continue;
        }
        let nrm = scale(nrm, 1.0 / ln);
        let cnt = pts.iter().filter(|&&p| dot(sub(p, a), nrm).abs() < tol_mm).count();
        if cnt > best_cnt {
            best_cnt = cnt;
            best = Some((a, nrm));
        }
    }
    let (a, nrm) = best?;
    if best_cnt < 3 {
        return None;
    }
    let inl: Vec<V3> = pts.iter().copied().filter(|&p| dot(sub(p, a), nrm).abs() < tol_mm).collect();
    let (centroid, s) = mean_scatter(&inl)?;
    let (_, vecs) = sym3_eigen(&s);
    let mut n = vecs[2];
    if n[2] > 0.0 {
        n = scale(n, -1.0);
    }
    let d = dot(n, centroid);
    let ss: f64 = inl.iter().map(|&p| dot(sub(p, centroid), n).powi(2)).sum();
    Some(PlaneFit { n, d, rms_mm: (ss / inl.len() as f64).sqrt(), inliers: best_cnt })
}

/// What a plane must show before the scan may triangulate with it.
///
/// The fit's own rms is not enough: it is the distance to the plane, and what
/// a wrong plane costs is depth along the camera's ray, several times more
/// where the two meet at a shallow angle. Nor does a fit know how it does
/// where it was not fitted. So a plane is accepted on lines that had no part
/// in it, by the error along their rays, and only when the lines reach over
/// enough depth to fix its tilt. The numbers are the iOS app's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneRules {
    /// Worst rms of the fit's inliers (mm).
    pub max_rms_mm: f64,
    /// Smallest share of the points within 3 mm of the plane.
    pub min_inliers: f64,
    /// Nearest to farthest line, along the optical axis (mm).
    pub min_depth_mm: f64,
    /// Smallest 2nd to 1st singular value of the points: parallel lines in a
    /// row leave the turn about them open.
    pub min_spread: f64,
    /// Lines outside the fit that must agree with it …
    pub checks: usize,
    /// … the median error along the ray within this (mm) …
    pub ray_median_mm: f64,
    /// … and four fifths of their points within this.
    pub ray_limit_mm: f64,
}

impl Default for PlaneRules {
    fn default() -> Self {
        PlaneRules {
            max_rms_mm: 0.8,
            min_inliers: 0.75,
            min_depth_mm: 40.0,
            min_spread: 0.2,
            checks: 2,
            ray_median_mm: 1.2,
            ray_limit_mm: 2.5,
        }
    }
}

/// What the calibration still needs, for the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneNeed {
    /// More lines that differ from those held.
    Lines,
    /// Lines from nearer and from farther.
    Depth,
    /// Lines at other angles.
    Angles,
    /// The lines do not lie in one plane well enough.
    Fit,
    /// A plane is there; more lines to check it on.
    Checks,
    /// Accepted.
    Nothing,
}

/// One frame's stripe on the board: its direction, its middle and a few of
/// its points, as many as any other line has, so that a long stripe does not
/// outweigh the short ones seen from elsewhere.
#[derive(Clone, Debug)]
struct Line {
    dir: V3,
    mid: V3,
    pts: Vec<V3>,
}

/// Points kept of a line.
const LINE_POINTS: usize = 24;
/// Lines that contradict a saved plane before it is given up.
const SAVED_MISSES: usize = 2;

#[derive(Clone, Copy, Debug)]
struct Proposal {
    fit: PlaneFit,
    checks: usize,
    /// Sum of the checks' errors along the ray, and the saved plane's on the same lines.
    error: f64,
    saved_error: Option<f64>,
}

#[derive(Clone, Debug)]
struct Saved {
    fit: PlaneFit,
    /// The lines (indices) that agree with it.
    agree: Vec<usize>,
    misses: usize,
}

/// Collects stripe lines until a plane through them has proved itself
/// ([`PlaneRules`]). One board pose dumps hundreds of collinear points yet
/// constrains the plane no better than two, so holding still must not make it
/// "ready": a frame only counts when its line differs (angle or offset) from
/// every line already held.
#[derive(Clone, Debug)]
pub struct PlaneCalibrator {
    pub min_lines: usize,
    pub rules: PlaneRules,
    pub line_min_pts: usize,
    pub dup_angle_deg: f64,
    pub dup_offset_mm: f64,
    lines: Vec<Line>,
    proposed: Option<Proposal>,
    saved: Option<Saved>,
    accepted: Option<PlaneFit>,
    pub last_rms: Option<f64>,
    rng: Rng,
}

impl PlaneCalibrator {
    pub fn new(min_lines: usize) -> Self {
        PlaneCalibrator {
            min_lines,
            rules: PlaneRules::default(),
            line_min_pts: 8,
            dup_angle_deg: 4.0,
            dup_offset_mm: 8.0,
            lines: Vec::new(),
            proposed: None,
            saved: None,
            accepted: None,
            last_rms: None,
            rng: Rng::new(0x9E37_79B9_7F4A_7C15),
        }
    }

    /// Add one frame's laser-on-board points. Returns the number of distinct
    /// lines held. A new line first checks the plane proposed before it, then,
    /// if that fails, joins a new proposal.
    pub fn add(&mut self, cam_pts: &[V3]) -> usize {
        if cam_pts.len() < self.line_min_pts || self.accepted.is_some() {
            return self.lines.len();
        }
        let n = cam_pts.len().min(LINE_POINTS);
        let pts: Vec<V3> = (0..n).map(|i| cam_pts[i * (cam_pts.len() - 1) / (n - 1).max(1)]).collect();
        let Some((mid, s)) = mean_scatter(&pts) else { return self.lines.len() };
        let (vals, vecs) = sym3_eigen(&s);
        if vals[0] < 1e-12 {
            return self.lines.len();
        }
        let dir = vecs[0];
        let cos_dup = self.dup_angle_deg.to_radians().cos();
        let dup = self.lines.iter().any(|l| {
            let dc = sub(mid, l.mid);
            let off = norm(sub(dc, scale(l.dir, dot(dc, l.dir))));
            dot(dir, l.dir).abs().min(1.0) > cos_dup && off < self.dup_offset_mm
        });
        if dup {
            return self.lines.len();
        }
        self.lines.push(Line { dir, mid, pts });
        self.judge(cam_pts);
        self.lines.len()
    }

    fn judge(&mut self, cam_pts: &[V3]) {
        let newest = self.lines.len() - 1;
        let mut saved_error = None;
        if let Some(saved) = &mut self.saved {
            saved_error = ray_error(&self.rules, cam_pts, &saved.fit);
            if saved_error.is_some() {
                saved.agree.push(newest);
            } else {
                saved.misses += 1;
                if saved.misses >= SAVED_MISSES {
                    self.saved = None;
                }
            }
        }
        if let Some(p) = &mut self.proposed
            && let Some(e) = ray_error(&self.rules, cam_pts, &p.fit)
        {
            p.checks += 1;
            p.error += e;
            p.saved_error = p.saved_error.zip(saved_error).map(|(a, b)| a + b);
            if p.checks >= self.rules.checks {
                let p = *p;
                // the saved plane stays only when it does better on the very same rays
                let keep = self.saved.as_ref().filter(|s| {
                    let all: Vec<&Line> = s.agree.iter().map(|&i| &self.lines[i]).collect();
                    self.missing(&all).is_none() && p.saved_error.is_some_and(|e| e < p.error)
                });
                self.accepted = Some(keep.map_or(p.fit, |s| s.fit));
            }
            return;
        }
        self.proposed = None;
        if self.missing(&self.lines.iter().collect::<Vec<_>>()).is_some() {
            return;
        }
        let Some(fit) = self.fit() else { return };
        let r = &self.rules;
        let total = self.lines.iter().map(|l| l.pts.len()).sum::<usize>() as f64;
        // the depth must come from lines the plane explains, not from the ones it misses
        let near: Vec<&Line> = self.lines.iter().filter(|l| along_ray(l.mid, &fit) <= r.ray_limit_mm).collect();
        if fit.rms_mm <= r.max_rms_mm
            && fit.d.abs() > 5.0
            && fit.inliers as f64 >= r.min_inliers * total
            && self.missing(&near).is_none()
        {
            self.proposed = Some(Proposal { fit, checks: 0, error: 0.0, saved_error: Some(0.0) });
        }
    }

    /// What `lines` lack to pin a plane down.
    fn missing(&self, lines: &[&Line]) -> Option<PlaneNeed> {
        if lines.len() < self.min_lines.max(3) {
            return Some(PlaneNeed::Lines);
        }
        if depth_span(lines) < self.rules.min_depth_mm {
            return Some(PlaneNeed::Depth);
        }
        (spread(lines) < self.rules.min_spread).then_some(PlaneNeed::Angles)
    }

    /// The plane of an earlier run, if the mount may not have moved since: it
    /// is kept when the new lines agree with it and it fits the checks better
    /// than the fresh one. Ignored when its numbers make no sense.
    pub fn offer_saved(&mut self, fit: PlaneFit) {
        let sane = fit.n.iter().chain([&fit.d]).all(|v| v.is_finite()) && fit.d.abs() > 5.0 && (norm(fit.n) - 1.0).abs() < 0.01;
        self.saved = sane.then_some(Saved { fit, agree: Vec::new(), misses: 0 });
    }

    /// The plane that passed its checks.
    pub fn accepted(&self) -> Option<PlaneFit> {
        self.accepted
    }

    pub fn reset(&mut self) {
        self.lines.clear();
        self.proposed = None;
        self.saved = None;
        self.accepted = None;
        self.last_rms = None;
    }

    pub fn need(&self) -> PlaneNeed {
        if self.accepted.is_some() {
            return PlaneNeed::Nothing;
        }
        if self.proposed.is_some() {
            return PlaneNeed::Checks;
        }
        self.missing(&self.lines.iter().collect::<Vec<_>>()).unwrap_or(PlaneNeed::Fit)
    }

    pub fn n_lines(&self) -> usize {
        self.lines.len()
    }

    /// Points the fit rests on.
    pub fn count(&self) -> usize {
        self.lines.iter().map(|l| l.pts.len()).sum()
    }

    /// Lines that agreed with the proposed plane so far, of [`PlaneRules::checks`].
    pub fn checks(&self) -> usize {
        self.proposed.map_or(0, |p| p.checks)
    }

    /// Nearest to farthest line (mm).
    pub fn depth_mm(&self) -> f64 {
        depth_span(&self.lines.iter().collect::<Vec<_>>())
    }

    /// Ratio of the 2nd to 1st singular value of the collected points: ~0
    /// when every line is parallel (degenerate), higher = real 2-D coverage.
    pub fn spread(&self) -> f64 {
        spread(&self.lines.iter().collect::<Vec<_>>())
    }

    fn fit(&mut self) -> Option<PlaneFit> {
        let pts: Vec<V3> = self.lines.iter().flat_map(|l| l.pts.iter().copied()).collect();
        let fit = fit_plane_ransac(&pts, 3.0, 250, &mut self.rng)?;
        self.last_rms = Some(fit.rms_mm);
        Some(fit)
    }

    /// The best fit there is, checked or not: the user insists.
    pub fn force(&mut self) -> Option<PlaneFit> {
        if self.lines.len() < 3 {
            return None;
        }
        self.fit()
    }
}

fn depth_span(lines: &[&Line]) -> f64 {
    let z = || lines.iter().map(|l| l.mid[2]);
    (z().fold(f64::NEG_INFINITY, f64::max) - z().fold(f64::INFINITY, f64::min)).max(0.0)
}

fn spread(lines: &[&Line]) -> f64 {
    let pts: Vec<V3> = lines.iter().flat_map(|l| l.pts.iter().copied()).collect();
    let Some((_, s)) = mean_scatter(&pts) else { return 0.0 };
    let (vals, _) = sym3_eigen(&s);
    if vals[0] > 1e-9 { (vals[1].max(0.0) / vals[0]).sqrt() } else { 0.0 }
}

/// How far along its own camera ray `p` is from where the plane puts it (mm):
/// the depth error a scanned point there would have. A millimetre off the
/// plane can be several along the ray.
pub fn along_ray(p: V3, plane: &PlaneFit) -> f64 {
    let towards = dot(plane.n, p);
    if towards.abs() < 1e-6 { f64::INFINITY } else { (plane.d / towards - 1.0).abs() * norm(p) }
}

/// The median error along the ray of a line the plane was not fitted to;
/// `None` when the line does not agree with it.
fn ray_error(rules: &PlaneRules, pts: &[V3], plane: &PlaneFit) -> Option<f64> {
    let mut e: Vec<f64> = pts.iter().map(|&p| along_ray(p, plane)).collect();
    e.sort_by(f64::total_cmp);
    let median = *e.get(e.len() / 2)?;
    let within = e.iter().filter(|&&e| e <= rules.ray_limit_mm).count();
    (median <= rules.ray_median_mm && within * 5 >= e.len() * 4).then_some(median)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{add, normalize};

    fn plane_line(n: V3, d: f64, along: V3, origin_off: f64, rng: &mut Rng) -> Vec<V3> {
        // points on n·X = d, spread along `along` (projected into the plane)
        let along = normalize(sub(along, scale(n, dot(along, n)))).unwrap();
        let base = add(scale(n, d), scale(normalize(cross(n, along)).unwrap(), origin_off));
        (0..60)
            .map(|i| {
                let jitter = (rng.below(1000) as f64 / 1000.0 - 0.5) * 0.4;
                add(add(base, scale(along, i as f64 * 3.0 - 90.0)), scale(n, jitter))
            })
            .collect()
    }

    #[test]
    fn ransac_recovers_plane_with_outliers() {
        let n = normalize([0.86, -0.22, -0.45]).unwrap();
        let d = -165.0;
        let mut rng = Rng::new(7);
        let mut pts = Vec::new();
        for k in 0..6 {
            pts.extend(plane_line(n, d, [1.0, k as f64 * 0.4, 0.3], k as f64 * 15.0, &mut rng));
        }
        for i in 0..40 {
            pts.push([i as f64 * 7.0, 300.0 - i as f64, 500.0]);
        }
        let fit = fit_plane_ransac(&pts, 3.0, 250, &mut rng).unwrap();
        assert!(dot(fit.n, n).abs() > 0.9999, "{:?}", fit.n);
        assert!((fit.d.abs() - d.abs()).abs() < 0.5);
        assert!(fit.rms_mm < 0.3);
        assert!(fit.n[2] <= 0.0);
    }

    /// Lines across the plane at `depths` (mm from the camera), alternating in angle.
    fn across(n: V3, d: f64, depths: &[f64], rng: &mut Rng) -> Vec<Vec<V3>> {
        depths
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                let line = plane_line(n, d, [0.2, 1.0, if i % 2 == 0 { 0.1 } else { -0.5 }], 0.0, rng);
                // slide it within the plane to the depth asked for
                let down = normalize(sub([0.0, 0.0, 1.0], scale(n, n[2]))).unwrap();
                let by = (z - mean_scatter(&line).unwrap().0[2]) / down[2];
                line.into_iter().map(|p| add(p, scale(down, by))).collect()
            })
            .collect()
    }

    fn plane() -> (V3, f64) {
        (normalize([0.8, -0.2, -0.5]).unwrap(), -160.0)
    }

    #[test]
    fn a_plane_is_accepted_on_lines_it_was_not_fitted_to() {
        let ((n, d), mut rng) = (plane(), Rng::new(3));
        let mut cal = PlaneCalibrator::new(5);
        let lines = across(n, d, &[300.0, 330.0, 360.0, 390.0, 420.0, 315.0, 345.0], &mut rng);
        assert_eq!(cal.add(&lines[0]), 1);
        assert_eq!(cal.add(&lines[0]), 1, "duplicate orientation must not count");
        assert_eq!(cal.need(), PlaneNeed::Lines);
        for l in &lines[1..5] {
            cal.add(l);
        }
        assert_eq!((cal.n_lines(), cal.need(), cal.checks()), (5, PlaneNeed::Checks, 0));
        assert!(cal.accepted().is_none(), "a fit does not vouch for itself");
        cal.add(&lines[4]);
        assert_eq!(cal.checks(), 0, "nor does a line it was fitted to");
        cal.add(&lines[5]);
        assert!(cal.accepted().is_none() && cal.checks() == 1);
        cal.add(&lines[6]);
        let fit = cal.accepted().expect("two lines of its own agree");
        assert!(dot(fit.n, n).abs() > 0.9999 && (fit.d.abs() - 160.0).abs() < 0.5, "{fit:?}");
        assert_eq!(cal.need(), PlaneNeed::Nothing);
    }

    #[test]
    fn lines_at_one_depth_or_out_of_the_plane_hold_it_back() {
        let ((n, d), mut rng) = (plane(), Rng::new(4));
        let mut cal = PlaneCalibrator::new(5);
        for l in across(n, d, &[350.0, 352.0, 360.0, 362.0, 370.0, 372.0, 380.0, 382.0], &mut rng) {
            cal.add(&l);
        }
        assert_eq!(cal.need(), PlaneNeed::Depth, "{:.0} mm of depth", cal.depth_mm());
        // the mount slipped halfway: 4 mm, less than the old limit of 6
        cal.reset();
        for (i, l) in across(n, d, &[300.0, 320.0, 340.0, 360.0, 380.0, 400.0, 420.0, 440.0, 310.0, 330.0], &mut rng).iter().enumerate() {
            let slip = if i < 5 { 0.0 } else { 4.0 };
            cal.add(&l.iter().map(|&p| add(p, scale(n, slip))).collect::<Vec<_>>());
        }
        assert!(cal.accepted().is_none(), "accepted over a slip: {:?}", cal.accepted());
        assert!(cal.force().is_some(), "unless the user insists");
    }

    #[test]
    fn the_error_is_measured_along_the_ray() {
        let plane = PlaneFit { n: [1.0, 0.0, 0.0], d: 65.0, rms_mm: 0.0, inliers: 0 };
        assert!(along_ray([66.0, 0.0, 500.0], &plane) > 7.0, "1 mm off the plane, 7.7 mm of depth");
        let line = |x: f64| (0..20).map(|i| [x, i as f64, 500.0]).collect::<Vec<V3>>();
        assert!(ray_error(&PlaneRules::default(), &line(66.0), &plane).is_none());
        assert!(ray_error(&PlaneRules::default(), &line(65.0), &plane).is_some());
    }

    #[test]
    fn a_saved_plane_stays_only_if_it_does_better() {
        let ((n, d), mut rng) = (plane(), Rng::new(5));
        let depths = [300.0, 330.0, 360.0, 390.0, 420.0, 315.0, 345.0];
        let run = |saved: f64, rng: &mut Rng| {
            let mut cal = PlaneCalibrator::new(4);
            cal.offer_saved(PlaneFit { n, d: saved, rms_mm: 0.1, inliers: 0 });
            for l in across(n, d, &depths, rng) {
                cal.add(&l);
            }
            cal.accepted().expect("accepted").d
        };
        assert_ne!(run(d + 0.4, &mut rng), d + 0.4, "agrees, but the fresh one is nearer");
        assert_ne!(run(d + 5.0, &mut rng), d + 5.0, "contradicted");
        // jitter-free lines: the exact plane cannot be beaten by much, a fresh fit can tie it
        let kept = run(d, &mut rng);
        assert!((kept - d).abs() < 0.2);
    }

    #[test]
    fn rng_below_stays_in_range() {
        let mut r = Rng::new(42);
        assert!((0..10_000).all(|_| r.below(7) < 7));
    }
}
