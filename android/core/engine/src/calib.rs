//! Live intrinsics self-calibration from the stream — port of the desktop prototype's
//! `calib_live.py`: collect diverse ChArUco views, then one
//! `cv::calibrateCamera` (USE_INTRINSIC_GUESS | ZERO_TANGENT_DIST | FIX_K3)
//! behind the same RMS and plausibility gates. The solve runs on its own
//! thread so the viewfinder keeps going.
//!
//! The same collector also checks a saved calibration (every launch, before a
//! scan): a few varied views are fitted twice — with the saved intrinsics held
//! fixed, and freely — and the saved ones hold when they fit nearly as well.
//! Optics at an unchanged focus do not drift, so this costs seconds where a
//! full calibration costs a minute; when the saved ones do not hold, the views
//! carry on into a full calibration.

use std::thread::JoinHandle;

use opencv::core::{self, Mat, Point2f, Point3f, Size, TermCriteria, Vector};
use opencv::prelude::*;
use opencv::calib3d;
use scan_algo::config::{BoardSpec, intrinsics_plausible};
use scan_algo::geom::Intrinsics;

use crate::board::make_board;

/// Reprojection-RMS ceiling (px) at 1920 px, scaled up for larger frames.
const MAX_RMS_PX: f64 = 2.5;

/// Views a check of a saved calibration collects: enough varied tilts for a
/// free solve to show a focal length or principal point that moved, few
/// enough to take seconds.
pub const CHECK_VIEWS: usize = 12;
/// The saved intrinsics hold when, held fixed, they fit the check views with
/// an RMS at most this many times a free solve's on the same views…
const CHECK_RATIO: f64 = 1.25;
/// … or at most this much (px at 1920 px) above it: at sub-pixel RMS the
/// ratio alone would fail on noise.
const CHECK_SLACK_PX: f64 = 0.15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibState {
    Idle = 0,
    Collecting = 1,
    Solving = 2,
    Saved = 3,
    Rejected = 4,
    /// collecting views to check the saved calibration
    Checking = 5,
    /// the saved calibration held its check
    Verified = 6,
}

/// What the collected views are for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Purpose {
    Calibrate,
    /// Check these saved intrinsics (already scaled to no frame in particular).
    Check(Intrinsics),
}

pub enum Outcome {
    Solved { k: Intrinsics, rms: f64 },
    Rejected { rms: f64, reason: String },
    /// The saved intrinsics fit the check views nearly as well as a free solve.
    Holds { rms_saved: f64, rms_free: f64 },
    /// They do not: the optics changed (another focus, a bumped lens) or they were poor.
    Drifted { rms_saved: f64, rms_free: f64 },
}

struct View {
    corners: Vec<Point2f>,
    ids: Vec<i32>,
}

pub struct LiveCalibrator {
    pub target: usize,
    pub purpose: Purpose,
    min_corners: usize,
    views: Vec<View>,
    wh: Option<(u32, u32)>,
    solved_at: usize,
    job: Option<JoinHandle<Outcome>>,
    pub last_rms: Option<f64>,
}

impl LiveCalibrator {
    pub fn new(target: usize) -> Self {
        LiveCalibrator {
            target,
            purpose: Purpose::Calibrate,
            min_corners: 8,
            views: Vec::new(),
            wh: None,
            solved_at: 0,
            job: None,
            last_rms: None,
        }
    }

    /// The views the current purpose needs: a check needs far fewer.
    pub fn needed(&self) -> usize {
        match self.purpose {
            Purpose::Calibrate => self.target,
            Purpose::Check(_) => CHECK_VIEWS.min(self.target),
        }
    }

    /// Start over, collecting views to check [saved].
    pub fn start_check(&mut self, saved: Intrinsics) {
        self.reset();
        self.purpose = Purpose::Check(saved);
    }

    /// A check failed: the views collected for it carry on into a full calibration.
    pub fn continue_full(&mut self) {
        self.purpose = Purpose::Calibrate;
        self.solved_at = 0;
    }

    pub fn count(&self) -> usize {
        self.views.len()
    }

    pub fn solving(&self) -> bool {
        self.job.is_some()
    }

    /// The solve's thread has not finished yet (`solving` stays true until
    /// a frame takes its outcome up).
    pub fn running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| !j.is_finished())
    }

    /// Store one detected view. Rejects too few corners and near-duplicates
    /// (same corner count, centroid moved less than ~8 px at 1920 px), so
    /// holding the board still does not flood the set. Views must share one
    /// resolution; a different one starts the set over.
    pub fn capture(&mut self, corners: &Vector<Point2f>, ids: &Vector<i32>, wh: (u32, u32)) -> bool {
        if self.job.is_some() || corners.len() < self.min_corners {
            return false;
        }
        if self.wh != Some(wh) {
            self.views.clear();
            self.solved_at = 0;
            self.wh = Some(wh);
        }
        let c: Vec<Point2f> = corners.to_vec();
        let centroid = mean(&c);
        let tol = 8.0 * (wh.0.max(wh.1) as f32 / 1920.0).max(0.25);
        let dup = self.views.iter().any(|v| {
            let m = mean(&v.corners);
            v.corners.len() == c.len() && ((m.0 - centroid.0).powi(2) + (m.1 - centroid.1).powi(2)).sqrt() < tol
        });
        if dup {
            return false;
        }
        self.views.push(View { corners: c, ids: ids.to_vec() });
        true
    }

    pub fn reset(&mut self) {
        self.views.clear();
        self.solved_at = 0;
        self.last_rms = None;
        self.purpose = Purpose::Calibrate;
    }

    /// Start a background solve (or check) once the set reaches what the
    /// purpose needs, and again every `target/12` new views after a rejected
    /// attempt.
    pub fn maybe_solve(&mut self, spec: BoardSpec, seed: Intrinsics) -> bool {
        let step = (self.target / 12).max(1);
        let needed = self.needed();
        let Some(wh) = self.wh else { return false };
        if self.job.is_some() || self.views.len() < needed || self.views.len() - self.solved_at < step {
            return false;
        }
        self.solved_at = self.views.len();
        let views: Vec<(Vec<Point2f>, Vec<i32>)> = self.views.iter().map(|v| (v.corners.clone(), v.ids.clone())).collect();
        let min_corners = self.min_corners;
        let purpose = self.purpose;
        self.job = Some(std::thread::spawn(move || {
            let res = match purpose {
                Purpose::Calibrate => solve(spec, &views, wh, seed, min_corners, needed),
                Purpose::Check(saved) => check(spec, &views, wh, saved, min_corners, needed),
            };
            res.unwrap_or_else(|e| Outcome::Rejected { rms: f64::INFINITY, reason: format!("calibrateCamera failed: {e}") })
        }));
        true
    }

    /// The finished background solve, if any.
    pub fn poll(&mut self) -> Option<Outcome> {
        if !self.job.as_ref()?.is_finished() {
            return None;
        }
        let out = self.job.take()?.join().unwrap_or(Outcome::Rejected { rms: f64::INFINITY, reason: "solver panicked".into() });
        match &out {
            Outcome::Solved { rms, .. } | Outcome::Rejected { rms, .. } => self.last_rms = rms.is_finite().then_some(*rms),
            Outcome::Holds { rms_saved, .. } | Outcome::Drifted { rms_saved, .. } => {
                self.last_rms = rms_saved.is_finite().then_some(*rms_saved)
            }
        }
        Some(out)
    }
}

fn mean(c: &[Point2f]) -> (f32, f32) {
    let n = c.len().max(1) as f32;
    (c.iter().map(|p| p.x).sum::<f32>() / n, c.iter().map(|p| p.y).sum::<f32>() / n)
}

type PointSets = (Vector<Vector<Point3f>>, Vector<Vector<Point2f>>);

/// The board's object points and their detections, per view with enough corners.
fn point_sets(spec: BoardSpec, views: &[(Vec<Point2f>, Vec<i32>)], min_corners: usize) -> opencv::Result<PointSets> {
    let board = make_board(&spec)?;
    let mut obj_all: Vector<Vector<Point3f>> = Vector::new();
    let mut img_all: Vector<Vector<Point2f>> = Vector::new();
    for (corners, ids) in views {
        let (mut obj, mut img) = (Vector::<Point3f>::new(), Vector::<Point2f>::new());
        board.match_image_points(&Vector::from_slice(corners), &Vector::from_slice(ids), &mut obj, &mut img)?;
        if obj.len() >= min_corners {
            obj_all.push(obj);
            img_all.push(img);
        }
    }
    Ok((obj_all, img_all))
}

/// One `calibrateCamera` from [k] with [flags]: the RMS and the intrinsics it ends with.
fn calibrate(sets: &PointSets, (w, h): (u32, u32), k: &Intrinsics, flags: i32) -> opencv::Result<(f64, Intrinsics)> {
    let mut km = Mat::from_slice_2d(&[[k.fx, 0.0, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]])?;
    let mut d = Mat::from_slice(&k.dist)?.try_clone()?;
    let (mut rvecs, mut tvecs) = (Vector::<Mat>::new(), Vector::<Mat>::new());
    let criteria = TermCriteria::new(core::TermCriteria_COUNT + core::TermCriteria_EPS, 30, f64::EPSILON)?;
    let rms = calib3d::calibrate_camera(&sets.0, &sets.1, Size::new(w as i32, h as i32), &mut km, &mut d, &mut rvecs, &mut tvecs, flags, criteria)?;
    let mut dist = [0.0; 5];
    for (i, v) in dist.iter_mut().enumerate() {
        *v = *d.at::<f64>(i as i32)?;
    }
    let out = Intrinsics {
        fx: *km.at_2d::<f64>(0, 0)?,
        fy: *km.at_2d::<f64>(1, 1)?,
        cx: *km.at_2d::<f64>(0, 2)?,
        cy: *km.at_2d::<f64>(1, 2)?,
        dist,
        width: w as f64,
        height: h as f64,
    };
    Ok((rms, out))
}

// never FIX_ASPECT_RATIO / FIX_PRINCIPAL_POINT (same as the server)
const SOLVE_FLAGS: i32 = calib3d::CALIB_USE_INTRINSIC_GUESS | calib3d::CALIB_ZERO_TANGENT_DIST | calib3d::CALIB_FIX_K3;
/// Every intrinsic held: only the views' poses are fitted.
const FIXED_FLAGS: i32 = calib3d::CALIB_USE_INTRINSIC_GUESS
    | calib3d::CALIB_FIX_FOCAL_LENGTH
    | calib3d::CALIB_FIX_PRINCIPAL_POINT
    | calib3d::CALIB_FIX_K1
    | calib3d::CALIB_FIX_K2
    | calib3d::CALIB_FIX_K3
    | calib3d::CALIB_ZERO_TANGENT_DIST;

/// Do the saved intrinsics still fit? `Holds` when, held fixed, they fit the
/// views within `CHECK_RATIO`× (or `CHECK_SLACK_PX`) of a free solve on the
/// same views, and within the calibration's own RMS ceiling.
fn check(
    spec: BoardSpec,
    views: &[(Vec<Point2f>, Vec<i32>)],
    wh: (u32, u32),
    saved: Intrinsics,
    min_corners: usize,
    min_views: usize,
) -> opencv::Result<Outcome> {
    let sets = point_sets(spec, views, min_corners)?;
    if sets.0.len() < min_views {
        return Ok(Outcome::Rejected { rms: f64::INFINITY, reason: format!("only {} usable views of {min_views}", sets.0.len()) });
    }
    let saved = saved.for_frame(wh.0, wh.1);
    let (rms_saved, _) = calibrate(&sets, wh, &saved, FIXED_FLAGS)?;
    let (rms_free, _) = calibrate(&sets, wh, &Intrinsics { dist: [0.0; 5], ..saved }, SOLVE_FLAGS)?;
    Ok(if holds(rms_saved, rms_free, wh.0) {
        Outcome::Holds { rms_saved, rms_free }
    } else {
        Outcome::Drifted { rms_saved, rms_free }
    })
}

/// The check's verdict, from the two RMS values (px) at frame width [w].
pub fn holds(rms_saved: f64, rms_free: f64, w: u32) -> bool {
    let scale = (w as f64 / 1920.0).max(0.25);
    let gate = MAX_RMS_PX * (w as f64 / 1920.0).max(1.0);
    rms_saved.is_finite()
        && rms_free.is_finite()
        && rms_saved <= gate
        && rms_saved <= (CHECK_RATIO * rms_free).max(rms_free + CHECK_SLACK_PX * scale)
}

fn solve(
    spec: BoardSpec,
    views: &[(Vec<Point2f>, Vec<i32>)],
    (w, h): (u32, u32),
    seed: Intrinsics,
    min_corners: usize,
    min_views: usize,
) -> opencv::Result<Outcome> {
    let sets = point_sets(spec, views, min_corners)?;
    if sets.0.len() < min_views {
        return Ok(Outcome::Rejected {
            rms: f64::INFINITY,
            reason: format!("only {} usable views of {min_views}", sets.0.len()),
        });
    }

    // Seed with the camera's own estimate when it is sane, else the classic
    // centred guess with f ≈ the longer side.
    let seed = seed.for_frame(w, h);
    let seed = if intrinsics_plausible(&seed) {
        seed
    } else {
        let f = w.max(h) as f64;
        Intrinsics { fx: f, fy: f, cx: w as f64 / 2.0, cy: h as f64 / 2.0, dist: [0.0; 5], width: w as f64, height: h as f64 }
    };
    let (rms, out) = calibrate(&sets, (w, h), &Intrinsics { dist: [0.0; 5], ..seed }, SOLVE_FLAGS)?;

    let gate = MAX_RMS_PX * (w as f64 / 1920.0).max(1.0);
    if !rms.is_finite() || rms > gate {
        return Ok(Outcome::Rejected { rms, reason: format!("rms {rms:.2} px > {gate:.2}") });
    }
    if !intrinsics_plausible(&out) {
        return Ok(Outcome::Rejected {
            rms,
            reason: format!(
                "K implausible (fx {:.0} fy {:.0} cx {:.0} cy {:.0} k1 {:.3}) — more varied angles",
                out.fx, out.fy, out.cx, out.cy, out.dist[0]
            ),
        });
    }
    Ok(Outcome::Solved { k: out, rms })
}

#[cfg(test)]
mod tests {
    use super::holds;

    #[test]
    fn a_saved_calibration_holds_within_ratio_or_slack() {
        // sub-pixel: the slack decides (0.30 vs 0.20 is 1.5x but only 0.1 px)
        assert!(holds(0.30, 0.20, 1920));
        // clearly worse than a free solve on the same views: the optics moved
        assert!(!holds(0.90, 0.30, 1920));
        // the ratio decides at larger RMS
        assert!(holds(1.20, 1.00, 1920));
        assert!(!holds(1.40, 1.00, 1920));
        // never past the calibration's own ceiling, however close
        assert!(!holds(2.6, 2.5, 1920));
        assert!(!holds(f64::INFINITY, 0.3, 1920));
    }
}
