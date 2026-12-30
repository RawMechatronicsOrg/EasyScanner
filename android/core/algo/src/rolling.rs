//! A frame's capture metadata — exposure and rolling-shutter skew — and what
//! follows from it: when each image row was seen, where the camera was then,
//! and how far the image smeared while the shutter was open.
//!
//! A phone's camera reads its sensor out row by row: the last row starts its
//! exposure up to ~30 ms after the first, and the camera keeps moving
//! meanwhile. A frame's board pose belongs to the rows the board's corners
//! lie on; a stripe point on another row was seen from somewhere else. With
//! the camera's motion over the readout (the gyroscope's angular velocity,
//! the pose track's velocity) the pose at each row's time follows, and every
//! stripe point is mapped into the board from its own row's pose
//! ([`Shutter`]). The laser is rigid with the camera, so the point's camera
//! coordinates do not change: only the pose that maps them into the board
//! does.
//!
//! The board's own image is bent the same way: its corners on different rows
//! were seen from different places, and a pose solved as if they were not
//! (planar PnP) takes the shear for a tilt. At 30°/s and a 30 ms readout
//! that puts the camera's centre tens of millimetres off and the corners'
//! fit at 2 px. [`refine_pose`] solves the pose again with each corner
//! projected from its own row's pose.
//!
//! Times, by Android's definitions (`CaptureResult`):
//!
//! - `SENSOR_TIMESTAMP` (`ts_ns`) is the start of the exposure of the first
//!   row of the active array;
//! - `SENSOR_ROLLING_SHUTTER_SKEW` (`skew_ns`) is the time from the start of
//!   the first row's exposure to the start of "one past the last row's": row
//!   `r` of the `R` rows starts `skew·r/R` after the first;
//! - `SENSOR_EXPOSURE_TIME` (`exposure_ns`): every row is exposed that long
//!   from its own start, so its light is centred `exposure/2` after it.
//!
//! An image row `y` of `H` (pixel centres at whole numbers, as OpenCV's;
//! sensor-native orientation, the image spanning the sensor's height) bins
//! the sensor rows `y·R/H … (y+1)·R/H`, whose starts average
//! `skew·(y + ½)/H` (less `skew/2R`, ~10 µs). The middle of the exposure of
//! image row `y` is therefore
//!
//! ```text
//! t(y) = ts + exposure/2 + skew·(y + ½)/H
//! ```
//!
//! Two assumptions, which the frame's metadata cannot show:
//!
//! - the image spans the sensor's height: a stream cropped from it
//!   (`SCALER_CROP_REGION`, a digital zoom, electronic stabilisation) would
//!   shift every row's time by the crop and shorten the skew over the image.
//!   The analysis stream is 4:3, as the sensor, with no zoom and no
//!   stabilisation asked for, so it is not cropped;
//! - image row 0 is read out first: a sensor mounted the other way up reads
//!   the image's last row first.
//!
//! Neither is trusted blindly: a pose solved through the shutter, and the
//! row poses that follow from it, are used only where it fits the board's
//! corners clearly better than the planar pose (the engine's guard). Row
//! times that are wrong — a crop, a reversed readout, a skew claimed for a
//! global shutter — fit them no better, and the frame is taken as one pose.

use serde::{Deserialize, Serialize};

use crate::geom::{Intrinsics, Pose, V3, add, mat_mul, mat_vec, norm, quat_from_mat, rodrigues, scale, sub, transpose};
use crate::imu::q_log;

/// The `rolling_shutter` section of the configuration.
#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct RollingCfg {
    /// Solve the board's pose through the rolling shutter ([`refine_pose`])
    /// and map each stripe point into the board from the camera's pose at its
    /// own row's time ([`Shutter`]), for the scan and for the laser plane's
    /// calibration. Needs the frame's skew and the camera's motion, and is
    /// taken only on a frame whose board the shutter explains (the engine's
    /// guard: the corners fit clearly better than a planar pose's); any
    /// other frame is triangulated from its one pose, as before.
    pub correct: bool,
}

impl Default for RollingCfg {
    fn default() -> Self {
        RollingCfg { correct: true }
    }
}

/// What the camera reported of one frame (Android: its `CaptureResult`). A
/// value it did not report is `None`; a frame with none of them is processed
/// as before the metadata existed.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(default)]
pub struct FrameMeta {
    /// `SENSOR_EXPOSURE_TIME`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exposure_ns: Option<i64>,
    /// `SENSOR_ROLLING_SHUTTER_SKEW`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skew_ns: Option<i64>,
    /// `SENSOR_FRAME_DURATION`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ns: Option<i64>,
    /// The frame was lit by a flash of [`FrameMeta::flash_ns`] while every row
    /// was open (`strobe/README.md`): from the timestamp to its middle. All
    /// rows then saw the scene at that one moment, and only as long as the
    /// flash: the readout and the exposure of the frame say nothing more.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_at_ns: Option<i64>,
    /// How long that flash was; 0, and no `flash_at_ns`: one came, but the
    /// room gave the frame more light, which is then the shutter's as any
    /// without a flash.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_ns: Option<i64>,
    /// Whether the laser was on in this frame, when it is switched frame by
    /// frame; `None`: not known, it may be.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub laser: Option<bool>,
}

/// The longest exposure taken for one (a frame is never longer).
const MAX_EXPOSURE_NS: i64 = 1_000_000_000;
/// The longest readout taken for one when the frame's duration is not known.
const MAX_SKEW_NS: i64 = 100_000_000;

impl FrameMeta {
    /// From the numbers as a JNI call passes them: a negative one is a value
    /// the camera did not report.
    pub fn from_ns(exposure_ns: i64, skew_ns: i64, duration_ns: i64) -> FrameMeta {
        let known = |v: i64| (v >= 0).then_some(v);
        FrameMeta { exposure_ns: known(exposure_ns), skew_ns: known(skew_ns), duration_ns: known(duration_ns), ..FrameMeta::default() }
    }

    /// Nothing reported.
    pub fn is_empty(&self) -> bool {
        *self == FrameMeta::default()
    }

    /// The flash that lit the frame, when there was one: from the timestamp to
    /// its middle, and its length (ns).
    fn flash(&self) -> Option<(i64, i64)> {
        self.flash_at_ns.zip(self.flash_ns).filter(|&(at, long)| at >= 0 && long > 0 && long <= MAX_EXPOSURE_NS)
    }

    /// How long the scene was exposed, when reported and plausible (ns): the
    /// flash, else the shutter.
    pub fn exposure(&self) -> Option<i64> {
        if let Some((_, long)) = self.flash() {
            return Some(long);
        }
        self.exposure_ns.filter(|&e| e > 0 && e <= MAX_EXPOSURE_NS)
    }

    /// The readout skew, when reported and plausible (ns): not negative, and
    /// no longer than the frame's duration (or 100 ms when that is not known).
    /// 0 for a frame lit by a flash.
    pub fn skew(&self) -> Option<i64> {
        if self.flash().is_some() {
            return Some(0);
        }
        let max = self.duration_ns.filter(|&d| d > 0).unwrap_or(MAX_SKEW_NS);
        self.skew_ns.filter(|&s| s >= 0 && s <= max)
    }

    /// From the start of the first row's exposure to the start of image row
    /// `y`'s (s), of a frame `height` rows high; 0 without a skew.
    pub fn row_start_s(&self, y: f64, height: usize) -> f64 {
        self.skew().map_or(0.0, |s| s as f64 * 1e-9 * (y + 0.5) / height.max(1) as f64)
    }

    /// The middle of image row `y`'s exposure on the camera clock (ns), when
    /// the exposure is known; `None` otherwise. The time the image of
    /// something on that row belongs to.
    pub fn row_time_ns(&self, ts_ns: i64, y: f64, height: usize) -> Option<i64> {
        if let Some((at, _)) = self.flash() {
            return Some(ts_ns + at);
        }
        let e = self.exposure()?;
        Some(ts_ns + e / 2 + (self.row_start_s(y, height) * 1e9).round() as i64)
    }
}

/// The camera's motion at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motion {
    /// Angular velocity in the camera's own frame (rad/s): the camera's turn
    /// over a short `dt` is `R_c0c1 = exp([ω·dt]×)` (camera-1 vectors to
    /// camera-0, as `imu::cam_turn` gives it).
    pub omega: V3,
    /// Velocity of the camera's centre in the board frame (mm/s).
    pub velocity: V3,
}

impl Motion {
    /// The constant rates that carry pose `a` into pose `b`, `dt_s` later.
    /// `None` for a `dt_s` that is not positive.
    pub fn between(a: &Pose, b: &Pose, dt_s: f64) -> Option<Motion> {
        if dt_s.is_nan() || dt_s <= 0.0 {
            return None;
        }
        let turn = mat_mul(&a.r, &transpose(&b.r));
        Some(Motion {
            omega: scale(q_log(quat_from_mat(&turn)), 1.0 / dt_s),
            velocity: scale(sub(b.camera_position(), a.camera_position()), 1.0 / dt_s),
        })
    }

    /// Turn rate (deg/s) and speed (mm/s).
    pub fn rates(&self) -> (f64, f64) {
        (norm(self.omega).to_degrees(), norm(self.velocity))
    }
}

/// The board→camera pose `dt_s` after `pose`'s moment (before it when
/// negative), the camera moving at the constant rates `m`: its orientation
/// in the board turns in its own frame, `R_bc(dt) = R_bc·exp([ω·dt]×)`, and
/// its centre moves by `v·dt`.
pub fn pose_after(pose: &Pose, m: &Motion, dt_s: f64) -> Pose {
    let r = mat_mul(&transpose(&rodrigues(scale(m.omega, dt_s))), &pose.r);
    let c = add(pose.camera_position(), scale(m.velocity, dt_s));
    Pose { r, t: scale(mat_vec(&r, c), -1.0) }
}

/// A frame's rolling shutter: the pose of each of its rows.
#[derive(Clone, Copy, Debug)]
pub struct Shutter {
    /// The frame's pose: the camera at row `y_ref`'s time.
    pub pose: Pose,
    pub motion: Motion,
    /// The frame's readout skew (s) and height (rows).
    skew_s: f64,
    height: f64,
    /// The row the pose belongs to: the middle of the board's corners, whose
    /// rows the pose was solved on.
    pub y_ref: f64,
}

impl Shutter {
    /// `None` without a skew to correct for.
    pub fn new(pose: Pose, motion: Motion, meta: &FrameMeta, y_ref: f64, height: usize) -> Option<Shutter> {
        let skew = meta.skew().filter(|&s| s > 0)?;
        Some(Shutter { pose, motion, skew_s: skew as f64 * 1e-9, height: height.max(1) as f64, y_ref })
    }

    /// From the pose's moment to row `y`'s (s).
    pub fn dt_s(&self, y: f64) -> f64 {
        self.skew_s * (y - self.y_ref) / self.height
    }

    /// The camera's pose when row `y` was exposed.
    pub fn pose_at_row(&self, y: f64) -> Pose {
        pose_after(&self.pose, &self.motion, self.dt_s(y))
    }
}

/// The pose at row `y_ref`'s moment that best explains `corners` (board
/// points, mm, and their pixels) seen through the rolling shutter of `meta`
/// in a frame `height` rows high while the camera moved at `m`: each corner
/// is projected from the pose of its own row's moment. Levenberg–Marquardt
/// from `start` (the planar PnP's pose) over the camera's turn and its
/// centre. Returns the pose and its per-corner reprojection rms (px), as
/// the board's pose reports it; `None` without a skew (a global shutter has
/// nothing to correct), with fewer than four corners, or when a corner falls
/// behind the camera.
pub fn refine_pose(
    k: &Intrinsics,
    corners: &[(V3, [f64; 2])],
    start: &Pose,
    m: &Motion,
    meta: &FrameMeta,
    height: usize,
    y_ref: f64,
) -> Option<(Pose, f64)> {
    let skew_s = meta.skew().filter(|&s| s > 0)? as f64 * 1e-9;
    if corners.len() < 4 {
        return None;
    }
    let h = height.max(1) as f64;
    let residuals = |pose: &Pose, out: &mut Vec<f64>| -> Option<f64> {
        out.clear();
        for (x, px) in corners {
            let at_row = pose_after(pose, m, skew_s * (px[1] - y_ref) / h);
            let q = k.project(at_row.to_cam(*x))?;
            out.extend([q[0] - px[0], q[1] - px[1]]);
        }
        Some(out.iter().map(|r| r * r).sum())
    };
    // a turn of the camera (board→camera rotation turned in the camera's frame) and a move of its centre
    let step = |pose: &Pose, d: &[f64; 6]| -> Pose {
        let r = mat_mul(&rodrigues([d[0], d[1], d[2]]), &pose.r);
        let c = add(pose.camera_position(), [d[3], d[4], d[5]]);
        Pose { r, t: scale(mat_vec(&r, c), -1.0) }
    };
    let (mut pose, mut res) = (*start, Vec::with_capacity(2 * corners.len()));
    let mut cost = residuals(&pose, &mut res)?;
    let (mut plus, mut minus) = (Vec::new(), Vec::new());
    let mut lambda = 1e-3;
    for _ in 0..20 {
        // the Jacobian by central differences: 1 µrad, 1 µm
        let mut jac = vec![[0.0; 6]; res.len()];
        for j in 0..6 {
            let eps = if j < 3 { 1e-6 } else { 1e-3 };
            let mut d = [0.0; 6];
            d[j] = eps;
            residuals(&step(&pose, &d), &mut plus)?;
            d[j] = -eps;
            residuals(&step(&pose, &d), &mut minus)?;
            for (row, (a, b)) in jac.iter_mut().zip(plus.iter().zip(&minus)) {
                row[j] = (a - b) / (2.0 * eps);
            }
        }
        let (mut a, mut g) = ([[0.0; 6]; 6], [0.0; 6]);
        for (row, r) in jac.iter().zip(&res) {
            for i in 0..6 {
                g[i] -= row[i] * r;
                for j in 0..6 {
                    a[i][j] += row[i] * row[j];
                }
            }
        }
        let mut improved = false;
        while lambda < 1e8 {
            let mut damped = a;
            for (i, row) in damped.iter_mut().enumerate() {
                row[i] += lambda * a[i][i].max(1e-12);
            }
            let Some(d) = solve6(damped, g) else { break };
            let cand = step(&pose, &d);
            match residuals(&cand, &mut plus) {
                Some(c) if c < cost => {
                    let small = d.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-9;
                    (pose, cost, lambda) = (cand, c, (lambda * 0.3).max(1e-9));
                    std::mem::swap(&mut res, &mut plus);
                    improved = !small;
                    break;
                }
                _ => lambda *= 10.0,
            }
        }
        if !improved {
            break;
        }
    }
    Some((pose, (cost / corners.len() as f64).sqrt()))
}

/// `a·x = b` for a 6×6 system, by Gaussian elimination with partial
/// pivoting; `None` when it is singular.
fn solve6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for c in 0..6 {
        let p = (c..6).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if !a[p][c].is_finite() || a[p][c].abs() <= 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..6 {
            let f = a[r][c] / a[c][c];
            for k in c..6 {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; 6];
    for r in (0..6).rev() {
        x[r] = (b[r] - (r + 1..6).map(|k| a[r][k] * x[k]).sum::<f64>()) / a[r][r];
    }
    Some(x)
}

/// The longest path (px) any of `refs` (board frame, mm) that the image
/// shows draws on it while the shutter is open for `exposure_s`, the camera
/// moving at `m` from `pose`: the motion blur where those points are. A
/// point the image does not show (projected outside it at `pose`) is left
/// out: a turn smears the image's edges more than its middle, and further
/// out more still. `None` when the image shows none of them.
pub fn blur_px(k: &Intrinsics, pose: &Pose, m: &Motion, exposure_s: f64, refs: &[V3]) -> Option<f64> {
    let (a, b) = (pose_after(pose, m, -0.5 * exposure_s), pose_after(pose, m, 0.5 * exposure_s));
    let shown = |q: [f64; 2]| (0.0..=k.width).contains(&q[0]) && (0.0..=k.height).contains(&q[1]);
    refs.iter()
        .filter(|&&x| k.project(pose.to_cam(x)).is_some_and(shown))
        .filter_map(|&x| {
            let (p, q) = (k.project(a.to_cam(x))?, k.project(b.to_cam(x))?);
            Some((p[0] - q[0]).hypot(p[1] - q[1]))
        })
        .reduce(f64::max)
}

/// How far the camera moves over a readout of `skew_ns` at the rates `m`,
/// seen from `at` (board frame, mm) at its distance from the camera of
/// `pose`: the camera centre's path plus the turn's sweep there (mm), and
/// that as an angle from `at` (deg). What a pose solved through the shutter
/// may differ from a planar one by, give or take the planar pose's
/// amplification of the shear into a tilt and a shift.
pub fn readout_motion(m: &Motion, skew_ns: i64, pose: &Pose, at: V3) -> (f64, f64) {
    let s = skew_ns as f64 * 1e-9;
    let reach = norm(pose.to_cam(at)).max(1.0);
    let path = norm(m.velocity) * s + norm(m.omega) * s * reach;
    ((path / reach).to_degrees(), path)
}

/// The rates of a pose track over its last step: from the pose at `prev`
/// to the one at `cur` (`(time ns, pose)`, on one clock), when they are
/// at most `max_gap_ns` apart.
pub fn track_motion(prev: (i64, Pose), cur: (i64, Pose), max_gap_ns: i64) -> Option<Motion> {
    let dt = cur.0 - prev.0;
    (dt > 0 && dt <= max_gap_ns).then(|| Motion::between(&prev.1, &cur.1, dt as f64 * 1e-9))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{ray_plane, rotation_distance};

    fn k() -> Intrinsics {
        Intrinsics { fx: 1000.0, fy: 1000.0, cx: 639.5, cy: 479.5, dist: [0.0; 5], width: 1280.0, height: 960.0 }
    }

    /// A camera 450 mm over the board, tilted, looking at its middle.
    fn base() -> Pose {
        let r = mat_mul(&rodrigues([0.0, 0.0, 0.1]), &rodrigues([0.42, -0.2, 0.0]));
        Pose { r, t: sub([0.0, 0.0, 450.0], mat_vec(&r, [144.0, 144.0, 0.0])) }
    }

    fn close3(a: V3, b: V3) -> f64 {
        norm(sub(a, b))
    }

    #[test]
    fn row_times_follow_androids_definitions() {
        let m = FrameMeta { exposure_ns: Some(10_000_000), skew_ns: Some(30_000_000), duration_ns: Some(33_333_333), ..FrameMeta::default() };
        // the first image row's sensor rows start skew/2H in, the last's skew/2H before skew
        assert_eq!(m.row_time_ns(1_000, -0.5, 960), Some(1_000 + 5_000_000));
        assert_eq!(m.row_time_ns(1_000, 959.5, 960), Some(1_000 + 5_000_000 + 30_000_000));
        assert_eq!(m.row_time_ns(0, 479.5, 960), Some(5_000_000 + 15_000_000));
        assert!((m.row_start_s(0.0, 960) - 0.03 * 0.5 / 960.0).abs() < 1e-15);
        // without an exposure there is no mid-exposure time; without a skew every row is the first's
        assert_eq!(FrameMeta { exposure_ns: None, ..m }.row_time_ns(7, 100.0, 960), None);
        assert_eq!(FrameMeta { skew_ns: None, ..m }.row_time_ns(7, 900.0, 960), Some(7 + 5_000_000));
        // implausible values count as unreported
        assert_eq!(FrameMeta { skew_ns: Some(40_000_000), ..m }.skew(), None, "longer than the frame");
        assert_eq!(FrameMeta { skew_ns: Some(-1), duration_ns: None, ..m }.skew(), None);
        assert_eq!(FrameMeta { exposure_ns: Some(0), ..m }.exposure(), None);
        assert_eq!(FrameMeta::from_ns(-1, 16_500_000, -1), FrameMeta { exposure_ns: None, skew_ns: Some(16_500_000), ..FrameMeta::default() });
        assert!(FrameMeta::from_ns(-1, -1, -1).is_empty());
        // lit by a flash: every row at its moment, for as long as it lasted
        let f = FrameMeta { flash_at_ns: Some(24_000_000), flash_ns: Some(2_000_000), ..m };
        assert_eq!((f.row_time_ns(1_000, 0.0, 960), f.row_time_ns(1_000, 959.0, 960)), (Some(24_001_000), Some(24_001_000)));
        assert_eq!((f.exposure(), f.skew()), (Some(2_000_000), Some(0)));
        assert_eq!(FrameMeta { flash_ns: None, ..f }.skew(), Some(30_000_000), "half a flash is none");
        // the log's form: only what was reported
        assert_eq!(serde_json::to_string(&FrameMeta { skew_ns: Some(5), ..FrameMeta::default() }).unwrap(), r#"{"skew_ns":5}"#);
        assert_eq!(serde_json::from_str::<FrameMeta>("{}").unwrap(), FrameMeta::default());
    }

    #[test]
    fn rates_between_two_poses_carry_one_into_the_other() {
        let a = base();
        let m = Motion { omega: [0.3, -0.2, 0.1], velocity: [80.0, -30.0, 20.0] };
        let b = pose_after(&a, &m, 0.033);
        let back = Motion::between(&a, &b, 0.033).unwrap();
        assert!(close3(back.omega, m.omega) < 1e-9 && close3(back.velocity, m.velocity) < 1e-9, "{back:?}");
        assert!(rotation_distance(&pose_after(&b, &m, -0.033).r, &a.r) < 1e-12);
        assert!(close3(pose_after(&a, &Motion::default(), 0.5).t, a.t) < 1e-12);
        // the turn is the camera's own: exp([ω dt]) = R_a·R_bᵀ, as the gyro's cam_turn gives it
        let turn = mat_mul(&a.r, &transpose(&b.r));
        assert!(rotation_distance(&turn, &rodrigues(scale(m.omega, 0.033))) < 1e-12);
        let (deg_s, mm_s) = m.rates();
        assert!((deg_s - norm(m.omega).to_degrees()).abs() < 1e-12 && (mm_s - norm(m.velocity)).abs() < 1e-12);
        let slow = track_motion((0, a), (40_000_000, b), 100_000_000).unwrap();
        assert!(close3(slow.velocity, scale(m.velocity, 0.033 / 0.040)) < 1e-9, "{slow:?}");
        assert_eq!(track_motion((0, a), (200_000_000, b), 100_000_000), None, "too far apart");
        assert_eq!(track_motion((5, a), (5, b), 100_000_000), None);
    }

    /// A board point seen on row y of a frame whose rows are exposed at their
    /// own times, the camera moving: the frame's one pose puts it off by the
    /// motion over the rows between, the row's pose puts it back.
    #[test]
    fn each_row_is_mapped_from_its_own_pose() {
        let k = k();
        let meta = FrameMeta { exposure_ns: Some(8_000_000), skew_ns: Some(30_000_000), duration_ns: Some(33_333_333), ..FrameMeta::default() };
        let m = Motion { omega: [0.1, 0.5, 0.05], velocity: [100.0, 20.0, -10.0] }; // ~30°/s, ~100 mm/s
        // the truth: the camera's pose at any time (s after the moment of row 480)
        let truth = |dt: f64| pose_after(&base(), &m, dt);
        let y_ref = 480.0;
        let row_dt = |y: f64| meta.row_start_s(y, 960) - meta.row_start_s(y_ref, 960);
        let shutter = Shutter::new(truth(0.0), m, &meta, y_ref, 960).unwrap();
        let (mut before, mut after) = (0.0f64, 0.0f64);
        for x in [60.0, 144.0, 230.0] {
            for y in [40.0, 144.0, 250.0] {
                let p = [x, y, 0.0];
                // the row the point is imaged on: where the pose of that row's time puts it
                let mut v = 480.0;
                for _ in 0..20 {
                    v = k.project(truth(row_dt(v)).to_cam(p)).unwrap()[1];
                }
                let u = k.project(truth(row_dt(v)).to_cam(p)).unwrap()[0];
                // the ray of that pixel onto the board plane, in the frame's pose and in the row's
                let on_board = |pose: &Pose| {
                    let n = pose.board_normal();
                    pose.to_board(ray_plane(k.ray(u, v), n, crate::geom::dot(n, pose.t)).unwrap())
                };
                before = before.max(close3(on_board(&shutter.pose), p));
                after = after.max(close3(on_board(&shutter.pose_at_row(v)), p));
            }
        }
        // 30 ms over the frame at ~100 mm/s and 30°/s: millimetres; the row's pose: exact
        assert!(before > 1.0, "the frame's one pose is off by only {before} mm");
        assert!(after < 1e-6, "the row's pose is off by {after} mm");
        assert!(Shutter::new(base(), m, &FrameMeta { skew_ns: None, ..meta }, y_ref, 960).is_none());
        assert!(Shutter::new(base(), m, &FrameMeta { skew_ns: Some(0), ..meta }, y_ref, 960).is_none());
    }

    /// The board's corners seen through a rolling shutter while the camera
    /// turns and slides: the frame's one pose fits them at pixels, the pose
    /// solved row by row recovers the truth.
    #[test]
    fn the_board_pose_is_solved_through_the_shutter() {
        let k = k();
        let meta = FrameMeta { exposure_ns: Some(8_000_000), skew_ns: Some(30_000_000), duration_ns: Some(33_333_333), ..FrameMeta::default() };
        let m = Motion { omega: [0.1, 0.5, 0.05], velocity: [100.0, 20.0, -10.0] };
        let truth = base();
        let y_ref = 400.0;
        let row_dt = |y: f64| meta.row_start_s(y, 960) - meta.row_start_s(y_ref, 960);
        let mut corners = Vec::new();
        for i in 1..8 {
            for j in 1..8 {
                let x = [36.0 * i as f64, 36.0 * j as f64, 0.0];
                let mut v = 480.0;
                for _ in 0..20 {
                    v = k.project(pose_after(&truth, &m, row_dt(v)).to_cam(x)).unwrap()[1];
                }
                corners.push((x, k.project(pose_after(&truth, &m, row_dt(v)).to_cam(x)).unwrap()));
            }
        }
        let rms_of = |p: &Pose| {
            (corners.iter().map(|(x, q)| {
                let r = k.project(p.to_cam(*x)).unwrap();
                (r[0] - q[0]).powi(2) + (r[1] - q[1]).powi(2)
            }).sum::<f64>() / corners.len() as f64).sqrt()
        };
        // a start a planar PnP might give: a degree and some millimetres off
        let start = pose_after(&truth, &Motion { omega: [0.3, -0.4, 0.2], velocity: [-150.0, 80.0, 40.0] }, 0.05);
        let (got, rms) = refine_pose(&k, &corners, &start, &m, &meta, 960, y_ref).unwrap();
        let dc = close3(got.camera_position(), truth.camera_position());
        let da = rotation_distance(&got.r, &truth.r).to_degrees();
        eprintln!("from {:.1} px: camera {dc:.4} mm, {da:.5}° off, rms {rms:.5} px (the truth as one pose: {:.2} px)", rms_of(&start), rms_of(&truth));
        assert!(dc < 0.01 && da < 1e-3 && rms < 1e-3, "{dc} mm, {da}°, {rms} px");
        assert!(rms_of(&truth) > 1.0, "the shutter bends the board's image by pixels");
        assert!(refine_pose(&k, &corners, &start, &m, &FrameMeta { skew_ns: None, ..meta }, 960, y_ref).is_none());
        assert!(refine_pose(&k, &corners, &start, &m, &FrameMeta { skew_ns: Some(0), ..meta }, 960, y_ref).is_none());
        assert!(refine_pose(&k, &corners[..3], &start, &m, &meta, 960, y_ref).is_none());
    }

    #[test]
    fn blur_is_the_image_path_over_the_exposure() {
        let k = k();
        let pose = base();
        let board = [[0.0, 0.0, 0.0], [288.0, 0.0, 0.0], [0.0, 288.0, 0.0], [288.0, 288.0, 0.0], [144.0, 144.0, 0.0]];
        // a pan about the camera's y axis: every point moves by about f·ω·exposure
        let pan = Motion { omega: [0.0, 30f64.to_radians(), 0.0], velocity: [0.0; 3] };
        let b = blur_px(&k, &pose, &pan, 0.010, &board).unwrap();
        let expect = 1000.0 * 30f64.to_radians() * 0.010;
        assert!(b > expect && b < 1.4 * expect, "{b} px for {expect}");
        // a shorter exposure, a slower turn: proportionally less
        assert!((blur_px(&k, &pose, &pan, 0.005, &board).unwrap() - 0.5 * b).abs() < 0.01 * b);
        // a sideways move: f·v/Z
        let slide = Motion { omega: [0.0; 3], velocity: mat_vec(&transpose(&pose.r), [100.0, 0.0, 0.0]) };
        let s = blur_px(&k, &pose, &slide, 0.020, &board).unwrap();
        assert!(s > 1000.0 * 100.0 / 700.0 * 0.020 && s < 1000.0 * 100.0 / 250.0 * 0.020, "{s}");
        assert_eq!(blur_px(&k, &pose, &Motion::default(), 0.020, &board), Some(0.0));
        assert_eq!(blur_px(&k, &pose, &pan, 0.020, &[[144.0, 144.0, -2000.0]]), None, "behind the camera");
        // a point the image does not show is left out: far off axis a turn smears more than anywhere in view
        let off_image = [1400.0, 144.0, 0.0];
        assert!(k.project(pose.to_cam(off_image)).is_some_and(|q| q[0] > k.width), "it projects, beyond the image");
        let mut with_it = board.to_vec();
        with_it.push(off_image);
        assert_eq!(blur_px(&k, &pose, &pan, 0.010, &with_it), Some(b));
        assert_eq!(blur_px(&k, &pose, &pan, 0.010, &[off_image]), None);
    }

    #[test]
    fn the_readout_moves_the_camera_by_its_rates_times_the_skew() {
        let pose = base();
        let at = [144.0, 144.0, 0.0];
        let reach = norm(pose.to_cam(at));
        let m = Motion { omega: [0.0, 30f64.to_radians(), 0.0], velocity: [100.0, 0.0, 0.0] };
        let (deg, mm) = readout_motion(&m, 30_000_000, &pose, at);
        let expect = 100.0 * 0.03 + 30f64.to_radians() * 0.03 * reach;
        assert!((mm - expect).abs() < 1e-9 && (deg - (expect / reach).to_degrees()).abs() < 1e-9, "{deg}° {mm} mm");
        assert_eq!(readout_motion(&Motion::default(), 30_000_000, &pose, at), (0.0, 0.0));
        assert_eq!(readout_motion(&m, 0, &pose, at), (0.0, 0.0));
    }
}
