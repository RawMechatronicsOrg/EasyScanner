//! What may enter the scan cloud: a gate on whole frames (is this frame's
//! board pose trustworthy?) and one on single stripe points (is this
//! triangulation well conditioned?).
//!
//! A laser point is `pose⁻¹(x_cam)`: every error of the frame's board pose
//! lands on all of that frame's points at once, magnified by their distance
//! from the camera. The ChArUco pose fails in a few typical ways — a
//! near-frontal IPPE flip (the planar pose's two branches tie and the wrong
//! one wins for a frame or several), too few corners, a blurred or rolling-
//! shutter-skewed view while the phone moves fast — and each spoils the cloud
//! with a sheet of points off the surface. Point rate is cheap (the scan runs
//! at 30 fps); a wrong point is not (nothing downstream can tell it from the
//! object), so the gates reject on doubt: a frame must pass every check, and
//! after any reject it must pass [`GateCfg::recover_frames`] in a row before
//! its points count again.
//!
//! The thresholds are set against the error budget of a real phone: the laser
//! plane fits to 0.35 mm rms (the first real-phone scan, 2026-10-19), the
//! camera works at 150–500 mm from the object, and a real board pose fits to
//! 0.7–1.0 px on a Galaxy A23 (synthetic renders: 0.04–0.27 px). A gated
//! source of error should cost about as much as the plane does, ~0.5 mm, not
//! more.

use serde::{Deserialize, Serialize};

use crate::geom::{Pose, V3, dot, norm, rotation_distance, sub};
use crate::keyframe::{PoseTrack, Trigger};

#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct GateCfg {
    /// Off: every in-volume point goes into the cloud, as before the gates.
    pub enabled: bool,
    /// Fewest ChArUco corners a pose may rest on: the planar pose's tilt is
    /// weak from a handful of corners, and a photo is posed on no fewer than
    /// 12 ([`KeyframeCfg::min_corners`]).
    /// Clamped to 2/3 of the board's own corners (see [`FrameInput::board_corners`]),
    /// so an object on the small A4 board (15 corners) may still hide 5.
    ///
    /// [`KeyframeCfg::min_corners`]: crate::keyframe::KeyframeCfg::min_corners
    pub min_corners: usize,
    /// The same question for a pose from the marker map, which has no corner
    /// count to ask for: how far it is expected to put a point where objects
    /// stand off (mm, 1 sigma of the 3-D error, the worst of
    /// [`Volume::probes`](crate::volume::Volume::probes)). The iOS app's limit.
    /// It is over the ~0.5 mm budget because it is noise, new in every frame,
    /// which the voxel consensus averages and checks; a flip is not.
    pub max_sigma_mm: f64,
    /// Worst reprojection RMS (px) of the pose. A sharp board fits to
    /// 0.7–1.0 px on the A23 at every analysis size; a corner on a blurred or
    /// partly occluded marker pushes the fit well past that. Stricter than the
    /// photo keyframes' 1.5 px: a photo is refined by the reconstruction's
    /// bundle adjustment, a cloud point is final.
    pub max_reproj_px: f64,
    /// Smallest IPPE margin (runner-up branch's reprojection error over the
    /// chosen one's). The board tracker itself calls a view ambiguous below
    /// 3 and may then keep the *worse-fitting* branch for continuity
    /// (`board.rs`), so the cloud only takes views the tracker considers
    /// unambiguous. A pose without a margin (iterative PnP after IPPE refused
    /// the view) has no evidence against a flip and is rejected too. This
    /// costs near-frontal views (within ~15–20° of looking straight down at
    /// the board): tilt the phone.
    pub min_margin: f64,
    /// Fastest camera motion (mm/s, over [`Trigger::SPEED_WINDOW_NS`]). A
    /// rolling shutter reads the frame out over ~20 ms, so the stripe rows
    /// and the corner rows are up to ~10 ms apart: 50 mm/s × 10 ms = 0.5 mm,
    /// about the laser plane's own rms.
    pub max_speed_mm_s: f64,
    /// Fastest camera turn (deg/s), same reasoning: 10°/s × 10 ms is 0.1°,
    /// which moves a point 300 mm away by 0.5 mm.
    pub max_turn_deg_s: f64,
    /// Largest disagreement between the frame's pose and the constant-velocity
    /// prediction from the frames before it, measured where it matters: the
    /// farthest any point of the working volume would move if the frame had
    /// the predicted pose instead (mm, max over the volume's corners, which
    /// bounds every point inside it). A good frame's pose jitters by
    /// ~0.05–0.1° (× ~2.5 against a two-frame extrapolation, ≈ 1 mm at the
    /// default volume's far corners, ~460 mm out) and a gentle hand
    /// accelerates by < 1 m/s² (0.5 mm per frame at 30 fps); an IPPE flip
    /// moves them by tens of mm. Catches single-frame flips and jitter that
    /// the speed, an average over 200 ms, smooths over.
    pub max_jump_mm: f64,
    /// Largest rotation disagreement between the gyro and the board pose over
    /// the same interval (deg), when an IMU source provides it
    /// ([`FrameInput::rotation_disagreement_deg`]). Gyro and a good board
    /// pose agree to ~0.1–0.2° per frame (gyro bias × dt, timestamp offset ×
    /// turn rate); a flip disagrees by degrees. 1° leaves room for an
    /// imperfect camera↔IMU calibration.
    pub max_rot_disagree_deg: f64,
    /// Largest tilt of the pose against gravity (deg, [`FrameInput::tilt_error_deg`]).
    /// The accelerometer is off by up to ~2° itself (0.3 m/s² of bias, in two
    /// orientations), a hand adds a degree or so; a flip is more. The iOS app
    /// allows 3 to 7° by the pose's quality.
    pub max_tilt_deg: f64,
    /// After any rejected frame this many frames in a row must pass before
    /// points count again (0 = no hysteresis). A pose coming back from a flip
    /// or a board loss often wobbles for a few frames; 5 is ~170 ms at 30 fps.
    pub recover_frames: u32,
    /// Smallest angle between the camera ray and the laser plane (deg). The
    /// triangulated depth's error grows as 1/sin of it: at 15° a plane error
    /// of 0.35 mm becomes ~1.35 mm along the ray and the stripe's ~0.2 px
    /// sub-pixel noise ~0.5 mm (plane offset 165 mm, f ≈ 1000 px).
    pub min_incidence_deg: f64,
    /// Weakest stripe peak: the windowed response mass around the line's peak,
    /// in the detector's 1920-px reference units ([`LaserParams::min_mass`],
    /// whose floor of 50 the detector itself applies). 100, twice that floor,
    /// drops the faint fringe of the stripe — a dark or grazing patch, a
    /// secondary reflection — whose centroid rests on a couple of noisy pixels.
    ///
    /// [`LaserParams::min_mass`]: crate::laser::LaserParams::min_mass
    pub min_mass: f32,
    /// Nearest a point may be to the camera (mm): inside the phones' close
    /// focus (~10–12 cm on the S24 / A23 main camera) the stripe is blurred,
    /// and the board cannot be in view anyway.
    pub min_range_mm: f64,
    /// Farthest (mm): the triangulation's depth error grows with the square
    /// of the range; 600 mm is the far side of a 500 mm working distance. For
    /// the desktop prototype's laser plane (165 mm off the camera) it is also
    /// where the incidence angle falls to ~16°.
    pub max_range_mm: f64,
    /// Most motion blur, in pixels of a frame [`BLUR_REF_WIDTH`] wide (a
    /// frame of another width is judged by its blur × that / its width, so
    /// the limit is the same share of the image at any resolution): the
    /// longest path a point of the board or the working volume that the
    /// image shows draws on it while the shutter is open, from the camera's
    /// motion (the gyroscope's turn, the pose track's speed) and the frame's
    /// exposure ([`FrameInput::blur_px`], [`crate::rolling::blur_px`]).
    /// Blur drags the board's corners and widens the stripe. On frames
    /// rendered through a rolling shutter the scan's error did not grow
    /// with blur up to ~10 px (8°/s with a 30 ms exposure: the block's top
    /// within 0.09 mm, as with 4 ms) and the board's corners gave out from
    /// ~15 px (30°/s, 20 ms); 8 px keeps a margin for a real image's noise.
    /// Judged only where the exposure, a pose and the motion are known. A
    /// blurred frame is refused on its own; only [`BLUR_CLOSES_AFTER`] of
    /// them in a row close the gate for `recover_frames`.
    pub max_blur_px: f64,
}

/// The frame width [`GateCfg::max_blur_px`] is counted in: the phone's
/// analysis stream, 1280 × 960.
pub const BLUR_REF_WIDTH: f64 = 1280.0;

/// Blurred frames in a row that close the gate as any other reject does
/// (~0.1 s at 30 fps): one alone, a jolt of the hand, is refused without
/// holding back the frames after it.
pub const BLUR_CLOSES_AFTER: u32 = 3;

impl Default for GateCfg {
    fn default() -> Self {
        GateCfg {
            enabled: true,
            min_corners: 12,
            max_sigma_mm: 1.2,
            max_reproj_px: 1.2,
            min_margin: 3.0,
            max_speed_mm_s: 50.0,
            max_turn_deg_s: 10.0,
            max_jump_mm: 3.0,
            max_rot_disagree_deg: 1.0,
            max_tilt_deg: 5.0,
            recover_frames: 5,
            min_incidence_deg: 15.0,
            min_mass: 100.0,
            min_range_mm: 120.0,
            max_range_mm: 600.0,
            max_blur_px: 8.0,
        }
    }
}

impl GateCfg {
    /// The corner count a board with `board_corners` corners in all must show.
    pub fn required_corners(&self, board_corners: usize) -> usize {
        self.min_corners.min(board_corners * 2 / 3)
    }
}

/// Why a frame's stripe may not enter the cloud. The discriminant is the
/// value the app gets (`frame_out::h::GATE_REASON`, 0 = accepted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reject {
    /// No board pose.
    NoPose = 1,
    FewCorners = 2,
    PoseRms = 3,
    /// The IPPE branches nearly tie (or there was no alternative to compare).
    Ambiguous = 4,
    /// The gyro disagrees with the board's rotation.
    ImuDisagree = 5,
    /// Motion not measured yet: the board has not been in view long enough.
    Settling = 6,
    Moving = 7,
    Turning = 8,
    /// Too few consistent frames before this one to predict it from.
    Unpredictable = 9,
    /// The pose jumped away from the motion of the frames before it.
    Jump = 10,
    /// Every check passed, but too few frames in a row since the last reject.
    Recovering = 11,
    /// A pose from the marker map that too few or too close markers leave loose.
    Imprecise = 12,
    /// The pose does not hold the board the way gravity says it lies.
    Tilted = 13,
    /// The camera moved too far while the shutter was open.
    Blurred = 14,
}

impl Reject {
    pub fn name(self) -> &'static str {
        match self {
            Reject::NoPose => "no_pose",
            Reject::FewCorners => "few_corners",
            Reject::PoseRms => "pose_rms",
            Reject::Ambiguous => "ambiguous",
            Reject::ImuDisagree => "imu_disagree",
            Reject::Settling => "settling",
            Reject::Moving => "moving",
            Reject::Turning => "turning",
            Reject::Unpredictable => "unpredictable",
            Reject::Jump => "jump",
            Reject::Recovering => "recovering",
            Reject::Imprecise => "imprecise",
            Reject::Tilted => "tilted",
            Reject::Blurred => "blurred",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Accept,
    Reject(Reject),
}

impl Verdict {
    pub fn is_accept(self) -> bool {
        self == Verdict::Accept
    }

    /// `frame_out::h::GATE_REASON`: 0 accepted, else the [`Reject`] value.
    pub fn code(self) -> f64 {
        match self {
            Verdict::Accept => 0.0,
            Verdict::Reject(r) => r as u8 as f64,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Verdict::Accept => "accept",
            Verdict::Reject(r) => r.name(),
        }
    }
}

/// How far the frame's pose sits from the constant-velocity prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jump {
    /// Largest displacement of a working-volume point ([`displacement`]).
    pub mm: f64,
    /// Rotation between the two poses (for the log; the gate uses `mm`).
    pub deg: f64,
}

/// Everything the frame gate decides on, for one frame with a board pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameInput {
    pub corners: usize,
    /// The pose's expected error (mm). Only a marker pose is judged by it: for
    /// the board's own it is logged, until logs of real scans say where a
    /// limit belongs, and `corners` decides.
    pub sigma_mm: Option<f64>,
    pub from_markers: bool,
    /// All the ChArUco corners the board has (`(squares_x − 1)·(squares_y − 1)`).
    pub board_corners: usize,
    pub reproj_rms: f64,
    /// See [`GateCfg::min_margin`]; `None` without an IPPE alternative.
    pub margin: Option<f64>,
    /// Camera speed and turn rate (mm/s, deg/s), `None` until measured.
    pub motion: Option<(f64, f64)>,
    /// Against the prediction; `None` when there was none to make.
    pub jump: Option<Jump>,
    /// Gyro-vs-board rotation disagreement (deg) from an IMU source, `None`
    /// without one.
    pub rotation_disagreement_deg: Option<f64>,
    /// The pose's tilt against gravity (deg), `None` when not known.
    pub tilt_error_deg: Option<f64>,
    /// Motion blur over the exposure (px of a [`BLUR_REF_WIDTH`]-wide frame,
    /// [`GateCfg::max_blur_px`]), `None` when the exposure or the motion is
    /// not known.
    pub blur_px: Option<f64>,
}

/// What the IMU says about a frame's pose ([`crate::imu::Inertial`]); nothing without one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Witness {
    pub rotation_disagreement_deg: Option<f64>,
    pub tilt_error_deg: Option<f64>,
}

/// Posed frames before the current one that feed the prediction: at most
/// this many …
pub const PREDICT_FRAMES: usize = 6;
/// … and at most this old (~6 frames at 30 fps, 3–4 at 15 fps).
pub const PREDICT_WINDOW_NS: i64 = 250_000_000;
/// The prediction's model must explain this many of those frames (its own
/// two included): one confirming frame, so a flipped frame in the history
/// cannot alone make the model.
pub const PREDICT_SUPPORT: usize = 3;

impl FrameInput {
    /// The gate's view of the newest frame of `track`, `None` when it has no
    /// pose. `refs` are the working volume's corners (board frame) the jump is
    /// measured at.
    pub fn from_track(
        cfg: &GateCfg,
        track: &PoseTrack,
        refs: &[V3],
        board_corners: usize,
        imu: Witness,
    ) -> Option<FrameInput> {
        let cur = track.latest()?;
        let history: Vec<(i64, Pose)> =
            track.history(PREDICT_WINDOW_NS).take(PREDICT_FRAMES).map(|t| (t.ts_ns, t.pose)).collect();
        let jump = predict(&history, cur.ts_ns, refs, cfg.max_jump_mm).map(|pred| Jump {
            mm: displacement(&cur.pose, &pred, refs),
            deg: rotation_distance(&pred.r, &cur.pose.r).to_degrees(),
        });
        Some(FrameInput {
            corners: cur.corners,
            sigma_mm: cur.sigma_mm,
            from_markers: cur.from_markers,
            board_corners,
            reproj_rms: cur.reproj_rms,
            margin: (!cur.margin.is_nan()).then_some(cur.margin),
            motion: track.speed(Trigger::SPEED_WINDOW_NS),
            jump,
            rotation_disagreement_deg: imu.rotation_disagreement_deg,
            tilt_error_deg: imu.tilt_error_deg,
            blur_px: None,
        })
    }
}

/// How far a board point moves when the camera-frame measurement `pose_a`
/// put there is mapped back with `pose_b` instead: the largest
/// `|b⁻¹(a(X)) − X|` over `refs` (mm). The displacement is affine in X, so
/// over a convex region its largest value is at a vertex: with the volume's
/// corners as `refs` it bounds every point inside the volume.
pub fn displacement(a: &Pose, b: &Pose, refs: &[V3]) -> f64 {
    refs.iter().map(|&x| norm(sub(b.to_board(a.to_cam(x)), x))).fold(0.0, f64::max)
}

/// The pose at `ts_ns` predicted from `history` (posed frames, newest first)
/// by constant velocity — a straight line for the camera centre, a geodesic
/// for the rotation ([`Pose::lerp`], extrapolated).
///
/// The model is the pair of history frames whose line passes within
/// `tol_mm` ([`displacement`] at `refs`) of the most history frames, the
/// newest pair on a tie (the shortest extrapolation). A single flipped frame
/// in the history then explains only itself and is outvoted. `None` when no
/// pair is confirmed by at least [`PREDICT_SUPPORT`] frames.
pub fn predict(history: &[(i64, Pose)], ts_ns: i64, refs: &[V3], tol_mm: f64) -> Option<Pose> {
    let model = |i: usize, j: usize, t: i64| {
        // j is the newer frame of the pair
        let ((ti, pi), (tj, pj)) = (history[i], history[j]);
        Pose::lerp(&pi, &pj, (t - ti) as f64 / (tj - ti) as f64)
    };
    let mut best: Option<(usize, usize, usize)> = None;
    for j in 0..history.len() {
        for i in j + 1..history.len() {
            if history[j].0 <= history[i].0 {
                continue;
            }
            let support = history.iter().filter(|(t, p)| displacement(p, &model(i, j, *t), refs) <= tol_mm).count();
            if best.is_none_or(|(s, _, _)| support > s) {
                best = Some((support, i, j));
            }
        }
    }
    let (support, i, j) = best?;
    (support >= PREDICT_SUPPORT).then(|| model(i, j, ts_ns))
}

/// Frames over which [`FrameGate::accept_pct`] is counted (~1 s at 30 fps).
pub const RATE_FRAMES: u32 = 30;

/// The frame gate with its hysteresis: one per engine, fed every frame.
#[derive(Default)]
pub struct FrameGate {
    /// Frames in a row that passed every check (fewer than
    /// [`BLUR_CLOSES_AFTER`] blurred ones between them neither count nor
    /// break the run).
    good_run: u32,
    /// Frames in a row refused for blur.
    blurred_run: u32,
    /// Accepting: the run reached `recover_frames` since the last reject.
    open: bool,
    /// One bit per recent frame, newest in bit 0: accepted.
    recent: u32,
    seen: u32,
}

impl FrameGate {
    /// The verdict on one frame (`None`: no board pose). Every frame should
    /// pass through here, posed or not, so the hysteresis sees board losses.
    pub fn check(&mut self, cfg: &GateCfg, input: Option<&FrameInput>) -> Verdict {
        let v = if !cfg.enabled {
            Verdict::Accept
        } else {
            match raw_verdict(cfg, input) {
                Err(Reject::Blurred) => {
                    // a blurred frame is refused, but the pose is not in doubt: one alone neither counts
                    // towards the run nor breaks it, only a run of them closes the gate
                    self.blurred_run = self.blurred_run.saturating_add(1);
                    if self.blurred_run >= BLUR_CLOSES_AFTER {
                        self.good_run = 0;
                        self.open = false;
                    }
                    Verdict::Reject(Reject::Blurred)
                }
                Err(r) => {
                    self.good_run = 0;
                    self.blurred_run = 0;
                    self.open = false;
                    Verdict::Reject(r)
                }
                Ok(()) => {
                    self.blurred_run = 0;
                    self.good_run = self.good_run.saturating_add(1);
                    self.open |= self.good_run >= cfg.recover_frames;
                    if self.open { Verdict::Accept } else { Verdict::Reject(Reject::Recovering) }
                }
            }
        };
        self.recent = (self.recent << 1) | v.is_accept() as u32;
        self.seen = (self.seen + 1).min(RATE_FRAMES);
        v
    }

    /// Frames in a row that passed every check (counts up through `Recovering`).
    pub fn good_run(&self) -> u32 {
        self.good_run
    }

    /// Share of the last [`RATE_FRAMES`] frames accepted, %; NaN before any.
    pub fn accept_pct(&self) -> f64 {
        if self.seen == 0 {
            return f64::NAN;
        }
        let mask = (1u32 << self.seen) - 1;
        100.0 * (self.recent & mask).count_ones() as f64 / self.seen as f64
    }
}

/// The first check a frame fails, in order: pose quality, gyro, a jump
/// against the prediction, motion, that there was a prediction, and last
/// blur. A jump is reported before the motion because one flipped frame also
/// reads as fast motion (it is the speed window's newest end): the HUD then
/// says what happened, not what it looked like. Blur comes last because
/// [`FrameGate`] takes it alone more lightly than any other reject: a frame
/// that is blurred and also too fast, or unpredicted, is refused as that,
/// and closes the gate as it would without its exposure known.
fn raw_verdict(cfg: &GateCfg, input: Option<&FrameInput>) -> Result<(), Reject> {
    let f = input.ok_or(Reject::NoPose)?;
    check_support(cfg, f.corners, f.board_corners, f.from_markers, f.sigma_mm, f.reproj_rms, f.margin)?;
    if f.rotation_disagreement_deg.is_some_and(|d| !at_most(d, cfg.max_rot_disagree_deg)) {
        return Err(Reject::ImuDisagree);
    }
    if f.tilt_error_deg.is_some_and(|d| !at_most(d, cfg.max_tilt_deg)) {
        return Err(Reject::Tilted);
    }
    if f.jump.is_some_and(|j| !at_most(j.mm, cfg.max_jump_mm)) {
        return Err(Reject::Jump);
    }
    let (v, w) = f.motion.ok_or(Reject::Settling)?;
    if !at_most(v, cfg.max_speed_mm_s) {
        return Err(Reject::Moving);
    }
    if !at_most(w, cfg.max_turn_deg_s) {
        return Err(Reject::Turning);
    }
    if f.jump.is_none() {
        return Err(Reject::Unpredictable);
    }
    if f.blur_px.is_some_and(|b| !at_most(b, cfg.max_blur_px)) {
        return Err(Reject::Blurred);
    }
    Ok(())
}

/// Whether a pose rests on enough to scan by: the board's corners, or for one
/// from the marker map its expected error (mm), then its fit (px), and that
/// no second tilt fits nearly as well. The part of the frame gate the iOS app
/// asks on its own.
pub fn check_support(
    cfg: &GateCfg,
    corners: usize,
    board_corners: usize,
    from_markers: bool,
    sigma_mm: Option<f64>,
    reproj_rms: f64,
    margin: Option<f64>,
) -> Result<(), Reject> {
    if from_markers {
        if !sigma_mm.is_some_and(|s| at_most(s, cfg.max_sigma_mm)) {
            return Err(Reject::Imprecise);
        }
    } else if corners < cfg.required_corners(board_corners) {
        return Err(Reject::FewCorners);
    }
    if !at_most(reproj_rms, cfg.max_reproj_px) {
        return Err(Reject::PoseRms);
    }
    if margin.is_none_or(|m| !at_least(m, cfg.min_margin)) && cfg.min_margin > 0.0 {
        return Err(Reject::Ambiguous);
    }
    Ok(())
}

/// `v ≤ max`, false for NaN: a number that could not be measured never passes.
fn at_most<T: PartialOrd>(v: T, max: T) -> bool {
    v <= max
}

/// `v ≥ min`, false for NaN.
fn at_least<T: PartialOrd>(v: T, min: T) -> bool {
    v >= min
}

/// Why a single triangulated stripe point is not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointReject {
    TooNear,
    TooFar,
    /// The camera ray meets the laser plane at too shallow an angle.
    Grazing,
    /// The stripe peak is too weak for a trustworthy centroid.
    Faint,
}

/// Check one point: `x_cam` its camera-frame position (mm) on the laser plane
/// with unit normal `plane_n`, `mass` its stripe peak's mass
/// ([`GateCfg::min_mass`]'s units).
pub fn check_point(cfg: &GateCfg, x_cam: V3, plane_n: V3, mass: f32) -> Result<(), PointReject> {
    if !cfg.enabled {
        return Ok(());
    }
    let range = norm(x_cam);
    if !at_least(range, cfg.min_range_mm) {
        return Err(PointReject::TooNear);
    }
    if !at_most(range, cfg.max_range_mm) {
        return Err(PointReject::TooFar);
    }
    // the ray from the camera centre IS the point's direction
    let sin_incidence = dot(x_cam, plane_n).abs() / range;
    if sin_incidence < cfg.min_incidence_deg.to_radians().sin() {
        return Err(PointReject::Grazing);
    }
    if !at_least(mass, cfg.min_mass) {
        return Err(PointReject::Faint);
    }
    Ok(())
}

/// What became of one stripe point inside the working volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointFate {
    /// Passed both gates: it goes into the cloud while scanning.
    Kept,
    /// Its frame was rejected; the point itself was not looked at.
    FrameGated,
    PointGated(PointReject),
}

/// The fate of an in-volume point of a frame the frame gate judged `frame`
/// ([`check_point`]'s arguments otherwise).
pub fn point_fate(cfg: &GateCfg, frame: Verdict, x_cam: V3, plane_n: V3, mass: f32) -> PointFate {
    if !frame.is_accept() {
        return PointFate::FrameGated;
    }
    match check_point(cfg, x_cam, plane_n, mass) {
        Ok(()) => PointFate::Kept,
        Err(r) => PointFate::PointGated(r),
    }
}

/// Where the in-volume stripe points of one frame went, for the log.
#[derive(Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PointCounts {
    /// Passed both gates (went into the cloud while scanning).
    pub kept: usize,
    /// Held back with their frame.
    pub frame_gated: usize,
    pub too_near: usize,
    pub too_far: usize,
    pub grazing: usize,
    pub faint: usize,
}

impl PointCounts {
    pub fn add(&mut self, fate: PointFate) {
        match fate {
            PointFate::Kept => self.kept += 1,
            PointFate::FrameGated => self.frame_gated += 1,
            PointFate::PointGated(PointReject::TooNear) => self.too_near += 1,
            PointFate::PointGated(PointReject::TooFar) => self.too_far += 1,
            PointFate::PointGated(PointReject::Grazing) => self.grazing += 1,
            PointFate::PointGated(PointReject::Faint) => self.faint += 1,
        }
    }

    /// In-volume points either gate held back.
    pub fn gated(&self) -> usize {
        self.frame_gated + self.too_near + self.too_far + self.grazing + self.faint
    }
}

/// One row of a session's `frames.jsonl`: a posed analysis frame, what the
/// gate saw and decided, and what its stripe gave the cloud.
#[derive(Serialize, Clone, Debug)]
pub struct FrameRow {
    /// Sensor timestamp (the photos' `sensor_timestamp_ns` clock).
    pub ts_ns: i64,
    pub corners: usize,
    /// The pose's expected error where objects stand.
    pub sigma_mm: Option<f64>,
    pub from_markers: bool,
    pub rms_px: f64,
    pub margin: Option<f64>,
    pub speed_mm_s: Option<f64>,
    pub turn_deg_s: Option<f64>,
    pub jump_mm: Option<f64>,
    pub jump_deg: Option<f64>,
    pub imu_disagree_deg: Option<f64>,
    pub tilt_error_deg: Option<f64>,
    /// Motion blur over the exposure (px of a [`BLUR_REF_WIDTH`]-wide frame);
    /// absent where the exposure or the camera's motion was not known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blur_px: Option<f64>,
    /// `accept` or the [`Reject`] name.
    pub verdict: &'static str,
    /// Frames in a row that passed every check, this one included.
    pub good_run: u32,
    /// Stripe pixels found (0 = no stripe in view).
    pub stripe_px: usize,
    /// Of those, triangulated into the working volume …
    pub in_volume: usize,
    /// … and how the gates split them.
    pub points: PointCounts,
    /// The scan was running: `points.kept` went into the cloud.
    pub scanning: bool,
}

impl FrameRow {
    pub fn new(ts_ns: i64, input: &FrameInput, verdict: Verdict, good_run: u32) -> FrameRow {
        FrameRow {
            ts_ns,
            corners: input.corners,
            sigma_mm: input.sigma_mm,
            from_markers: input.from_markers,
            rms_px: input.reproj_rms,
            margin: input.margin,
            speed_mm_s: input.motion.map(|m| m.0),
            turn_deg_s: input.motion.map(|m| m.1),
            jump_mm: input.jump.map(|j| j.mm),
            jump_deg: input.jump.map(|j| j.deg),
            imu_disagree_deg: input.rotation_disagreement_deg,
            tilt_error_deg: input.tilt_error_deg,
            blur_px: input.blur_px,
            verdict: verdict.name(),
            good_run,
            stripe_px: 0,
            in_volume: 0,
            points: PointCounts::default(),
            scanning: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{mat_mul, mat_vec, normalize, rodrigues, scale};
    use crate::keyframe::TrackedPose;

    const FRAME: i64 = 33_333_333;

    /// The default board's working volume: 8x8 × 45 mm, 20 mm margin, as tall as the board.
    fn refs() -> [V3; 8] {
        let mut c = [[0.0; 3]; 8];
        for (i, x) in [-20.0, 380.0].into_iter().enumerate() {
            for (j, y) in [-20.0, 380.0].into_iter().enumerate() {
                for (k, z) in [0.0, -360.0].into_iter().enumerate() {
                    c[i * 4 + j * 2 + k] = [x, y, z];
                }
            }
        }
        c
    }

    /// A camera at board-frame centre `c` (the camera side is -Z), looking at
    /// the board, turned `tilt` rad about X.
    fn pose_at(c: V3, tilt: f64) -> Pose {
        let r = rodrigues([tilt, 0.0, 0.0]);
        Pose { r, t: scale(mat_vec(&r, c), -1.0) }
    }

    fn frame(ts: i64, c: V3, tilt: f64) -> Option<TrackedPose> {
        Some(TrackedPose {
            ts_ns: ts,
            pose: pose_at(c, tilt),
            reproj_rms: 0.4,
            corners: 40,
            sigma_mm: None,
            from_markers: false,
            margin: 20.0,
            stripe_px: 0,
            kept: 0,
            sharpness: 1.0,
        })
    }

    /// 30 fps, moving 1 mm/frame along X (30 mm/s) and tilting 0.1°/frame (3°/s).
    fn smooth(i: i64) -> (V3, f64) {
        ([180.0 + i as f64, 180.0, -350.0], (0.1 * i as f64).to_radians())
    }

    fn input(track: &PoseTrack) -> Option<FrameInput> {
        FrameInput::from_track(&GateCfg::default(), track, &refs(), 49, Witness::default())
    }

    fn good() -> FrameInput {
        FrameInput {
            corners: 40,
            sigma_mm: None,
            from_markers: false,
            board_corners: 49,
            reproj_rms: 0.4,
            margin: Some(20.0),
            motion: Some((20.0, 2.0)),
            jump: Some(Jump { mm: 0.5, deg: 0.05 }),
            rotation_disagreement_deg: None,
            tilt_error_deg: None,
            blur_px: None,
        }
    }

    #[test]
    fn displacement_bounds_the_volume() {
        let a = pose_at([180.0, 180.0, -350.0], 0.3);
        assert!(displacement(&a, &a, &refs()) < 1e-9);
        // the same camera 2 mm to the side: every point moves by those 2 mm
        let b = pose_at([182.0, 180.0, -350.0], 0.3);
        assert!((displacement(&a, &b, &refs()) - 2.0).abs() < 1e-9);
        // turned by 0.2° about the camera's Y axis: the corner farthest from that axis moves most
        let th = 0.2f64.to_radians();
        let ry = rodrigues([0.0, th, 0.0]);
        let c = Pose { r: mat_mul(&ry, &a.r), t: mat_vec(&ry, a.t) };
        let d = displacement(&a, &c, &refs());
        let expect = th * refs().iter().map(|&x| a.to_cam(x)).map(|p| p[0].hypot(p[2])).fold(0.0, f64::max);
        assert!((d - expect).abs() < 1e-3 * expect, "{d} vs {expect}");
    }

    #[test]
    fn smooth_motion_is_predicted() {
        let mut t = PoseTrack::new(32);
        let mut last = None;
        for i in 0..12 {
            let (c, tilt) = smooth(i);
            t.push(i * FRAME, frame(i * FRAME, c, tilt));
            last = input(&t);
            if i < 3 {
                // fewer than three frames before it: nothing to confirm a model with
                assert_eq!(last.unwrap().jump, None, "frame {i}");
            }
        }
        let f = last.unwrap();
        let j = f.jump.unwrap();
        // exact up to the quaternion extrapolation's rounding
        assert!(j.mm < 1e-4 && j.deg < 1e-4, "{j:?}");
        let (v, w) = f.motion.unwrap();
        assert!((v - 30.0).abs() < 0.5 && (w - 3.0).abs() < 0.1, "{v} {w}");
        assert_eq!((f.corners, f.margin), (40, Some(20.0)));
    }

    #[test]
    fn a_flip_is_a_jump_and_does_not_poison_the_next_prediction() {
        let mut t = PoseTrack::new(32);
        for i in 0..8 {
            let (c, tilt) = smooth(i);
            t.push(i * FRAME, frame(i * FRAME, c, tilt));
        }
        // frame 8: the IPPE branch flips (tilt mirrored, camera on the far side of the normal)
        let (c, tilt) = smooth(8);
        t.push(8 * FRAME, frame(8 * FRAME, [c[0], c[1] + 120.0, c[2] + 20.0], tilt - 0.35));
        let j = input(&t).unwrap().jump.unwrap();
        assert!(j.mm > 50.0 && j.deg > 15.0, "{j:?}");
        // frame 9 is right again: predicted from the good frames around the flip, not through it
        let (c, tilt) = smooth(9);
        t.push(9 * FRAME, frame(9 * FRAME, c, tilt));
        let j = input(&t).unwrap().jump.unwrap();
        assert!(j.mm < 1e-4, "{j:?}");
    }

    #[test]
    fn jitter_on_one_frame_is_caught() {
        let mut t = PoseTrack::new(32);
        for i in 0..8 {
            let (c, tilt) = smooth(i);
            t.push(i * FRAME, frame(i * FRAME, c, tilt));
        }
        // a 0.6° wobble — not a flip, but ~4 mm at the volume's far corners
        let (c, tilt) = smooth(8);
        t.push(8 * FRAME, frame(8 * FRAME, c, tilt + 0.6f64.to_radians()));
        let f = input(&t).unwrap();
        assert!(f.jump.unwrap().mm > GateCfg::default().max_jump_mm, "{:?}", f.jump);
        // the 200 ms speed hardly notices it
        assert!(f.motion.unwrap().1 < GateCfg::default().max_turn_deg_s);
        assert_eq!(raw_verdict(&GateCfg::default(), Some(&f)), Err(Reject::Jump));
    }

    #[test]
    fn a_board_loss_restarts_the_prediction() {
        let mut t = PoseTrack::new(32);
        for i in 0..6 {
            let (c, tilt) = smooth(i);
            t.push(i * FRAME, frame(i * FRAME, c, tilt));
        }
        t.push(6 * FRAME, None);
        let (c, tilt) = smooth(7);
        t.push(7 * FRAME, frame(7 * FRAME, c, tilt));
        let f = input(&t).unwrap();
        assert_eq!((f.jump, f.motion), (None, None));
        assert_eq!(raw_verdict(&GateCfg::default(), Some(&f)), Err(Reject::Settling));
    }

    #[test]
    fn checks_in_order() {
        let cfg = GateCfg::default();
        let v = |f: FrameInput| raw_verdict(&cfg, Some(&f));
        assert_eq!(v(good()), Ok(()));
        assert_eq!(raw_verdict(&cfg, None), Err(Reject::NoPose));
        assert_eq!(v(FrameInput { corners: 11, ..good() }), Err(Reject::FewCorners));
        // the A4 board has 15 corners: 10 of them are enough there
        assert_eq!(v(FrameInput { corners: 10, board_corners: 15, ..good() }), Ok(()));
        assert_eq!(v(FrameInput { corners: 9, board_corners: 15, ..good() }), Err(Reject::FewCorners));
        // a marker pose answers for its precision, not for corners it does not have
        assert_eq!(v(FrameInput { corners: 0, sigma_mm: Some(0.6), from_markers: true, ..good() }), Ok(()));
        for sigma_mm in [Some(1.4), Some(f64::NAN), None] {
            assert_eq!(v(FrameInput { sigma_mm, from_markers: true, ..good() }), Err(Reject::Imprecise));
        }
        assert_eq!(v(FrameInput { sigma_mm: Some(1.4), ..good() }), Ok(()), "the board's own is only logged");
        assert_eq!(v(FrameInput { reproj_rms: 1.3, ..good() }), Err(Reject::PoseRms));
        assert_eq!(v(FrameInput { reproj_rms: f64::NAN, ..good() }), Err(Reject::PoseRms));
        assert_eq!(v(FrameInput { margin: Some(2.9), ..good() }), Err(Reject::Ambiguous));
        assert_eq!(v(FrameInput { margin: None, ..good() }), Err(Reject::Ambiguous));
        assert_eq!(v(FrameInput { rotation_disagreement_deg: Some(0.4), ..good() }), Ok(()));
        assert_eq!(v(FrameInput { rotation_disagreement_deg: Some(2.0), ..good() }), Err(Reject::ImuDisagree));
        assert_eq!(v(FrameInput { tilt_error_deg: Some(2.0), ..good() }), Ok(()));
        assert_eq!(v(FrameInput { tilt_error_deg: Some(12.0), ..good() }), Err(Reject::Tilted));
        assert_eq!(v(FrameInput { blur_px: Some(7.5), ..good() }), Ok(()));
        assert_eq!(v(FrameInput { blur_px: Some(8.5), ..good() }), Err(Reject::Blurred));
        assert_eq!(v(FrameInput { blur_px: Some(f64::NAN), ..good() }), Err(Reject::Blurred));
        // blur is told only when nothing else is wrong: a fast, flipped or unpredicted frame is that first
        assert_eq!(v(FrameInput { blur_px: Some(12.0), motion: Some((80.0, 20.0)), ..good() }), Err(Reject::Moving));
        assert_eq!(v(FrameInput { blur_px: Some(12.0), motion: Some((20.0, 12.0)), ..good() }), Err(Reject::Turning));
        assert_eq!(v(FrameInput { blur_px: Some(12.0), jump: Some(Jump { mm: 80.0, deg: 25.0 }), ..good() }), Err(Reject::Jump));
        assert_eq!(v(FrameInput { blur_px: Some(12.0), jump: None, ..good() }), Err(Reject::Unpredictable));
        assert_eq!(v(FrameInput { motion: None, ..good() }), Err(Reject::Settling));
        assert_eq!(v(FrameInput { motion: Some((60.0, 2.0)), ..good() }), Err(Reject::Moving));
        assert_eq!(v(FrameInput { motion: Some((20.0, 12.0)), ..good() }), Err(Reject::Turning));
        assert_eq!(v(FrameInput { jump: None, ..good() }), Err(Reject::Unpredictable));
        assert_eq!(v(FrameInput { jump: Some(Jump { mm: 3.5, deg: 0.4 }), ..good() }), Err(Reject::Jump));
        // the first failing check is the one reported; a jump before the motion it also causes
        assert_eq!(v(FrameInput { corners: 5, reproj_rms: 9.0, motion: None, ..good() }), Err(Reject::FewCorners));
        let flip = FrameInput { jump: Some(Jump { mm: 80.0, deg: 25.0 }), motion: Some((400.0, 120.0)), ..good() };
        assert_eq!(v(flip), Err(Reject::Jump));
        assert_eq!(v(FrameInput { jump: None, motion: None, ..good() }), Err(Reject::Settling));
        // a margin check switched off takes a pose without one
        let no_margin = GateCfg { min_margin: 0.0, ..cfg };
        assert_eq!(raw_verdict(&no_margin, Some(&FrameInput { margin: None, ..good() })), Ok(()));
    }

    #[test]
    fn hysteresis_after_a_reject() {
        let cfg = GateCfg::default();
        let mut g = FrameGate::default();
        // a fresh gate is "after a reject" too: the board was just found
        for i in 1..cfg.recover_frames {
            assert_eq!(g.check(&cfg, Some(&good())), Verdict::Reject(Reject::Recovering), "frame {i}");
            assert_eq!(g.good_run(), i);
        }
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Accept);
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Accept);
        // one bad frame closes it for recover_frames - 1 more good ones
        let bad = FrameInput { jump: Some(Jump { mm: 40.0, deg: 20.0 }), ..good() };
        assert_eq!(g.check(&cfg, Some(&bad)), Verdict::Reject(Reject::Jump));
        assert_eq!(g.good_run(), 0);
        for _ in 1..cfg.recover_frames {
            assert_eq!(g.check(&cfg, Some(&good())), Verdict::Reject(Reject::Recovering));
        }
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Accept);
        // a board loss counts as a reject
        assert_eq!(g.check(&cfg, None), Verdict::Reject(Reject::NoPose));
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Reject(Reject::Recovering));
        // no hysteresis at 0; a disabled gate accepts everything
        let mut g0 = FrameGate::default();
        assert_eq!(g0.check(&GateCfg { recover_frames: 0, ..cfg }, Some(&good())), Verdict::Accept);
        let mut off = FrameGate::default();
        assert_eq!(off.check(&GateCfg { enabled: false, ..cfg }, None), Verdict::Accept);
    }

    /// A blurred frame is refused on its own: one or two in a row neither
    /// close an open gate nor break the run of a closed one; a third does.
    #[test]
    fn a_blurred_frame_alone_does_not_close_the_gate() {
        let cfg = GateCfg::default();
        let blurred = FrameInput { blur_px: Some(12.0), ..good() };
        let mut g = FrameGate::default();
        for _ in 0..cfg.recover_frames {
            g.check(&cfg, Some(&good()));
        }
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Accept);
        for _ in 1..BLUR_CLOSES_AFTER {
            assert_eq!(g.check(&cfg, Some(&blurred)), Verdict::Reject(Reject::Blurred));
        }
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Accept, "two blurred frames closed the gate");
        // every other frame blurred: the gate stays open for the sharp ones
        for _ in 0..10 {
            assert_eq!(g.check(&cfg, Some(&blurred)), Verdict::Reject(Reject::Blurred));
            assert_eq!(g.check(&cfg, Some(&good())), Verdict::Accept);
        }
        // a run of them closes it, and recovery starts over
        for _ in 0..BLUR_CLOSES_AFTER {
            assert_eq!(g.check(&cfg, Some(&blurred)), Verdict::Reject(Reject::Blurred));
        }
        assert_eq!((g.good_run(), g.check(&cfg, Some(&good()))), (0, Verdict::Reject(Reject::Recovering)));
        // recovering, a blurred frame alone does not start the count again
        for _ in 2..cfg.recover_frames {
            g.check(&cfg, Some(&good()));
        }
        assert_eq!(g.check(&cfg, Some(&blurred)), Verdict::Reject(Reject::Blurred));
        assert_eq!(g.good_run(), cfg.recover_frames - 1);
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Accept);
        // a frame both blurred and too fast is refused for its speed, and closes an open gate
        let mut g = FrameGate::default();
        for _ in 0..cfg.recover_frames {
            g.check(&cfg, Some(&good()));
        }
        let fast_blurred = FrameInput { blur_px: Some(12.0), motion: Some((80.0, 2.0)), ..good() };
        assert_eq!(g.check(&cfg, Some(&fast_blurred)), Verdict::Reject(Reject::Moving));
        assert_eq!(g.check(&cfg, Some(&good())), Verdict::Reject(Reject::Recovering));
        // any other reject in between ends the blurred run
        let mut g = FrameGate::default();
        let fast = FrameInput { motion: Some((80.0, 2.0)), ..good() };
        for input in [&blurred, &blurred, &fast, &blurred, &blurred] {
            g.check(&cfg, Some(input));
        }
        assert_eq!(g.blurred_run, 2);
    }

    #[test]
    fn accept_rate_over_the_last_frames() {
        let cfg = GateCfg { recover_frames: 0, ..GateCfg::default() };
        let mut g = FrameGate::default();
        assert!(g.accept_pct().is_nan());
        g.check(&cfg, Some(&good()));
        g.check(&cfg, None);
        assert_eq!(g.accept_pct(), 50.0);
        for _ in 0..RATE_FRAMES {
            g.check(&cfg, Some(&good()));
        }
        assert_eq!(g.accept_pct(), 100.0, "only the last {RATE_FRAMES} frames count");
        for _ in 0..3 {
            g.check(&cfg, None);
        }
        assert_eq!(g.accept_pct(), 90.0);
    }

    #[test]
    fn point_gate() {
        let cfg = GateCfg::default();
        // the desktop prototype's laser plane, n·X = d in the camera frame
        let n = normalize([0.8635, -0.2199, -0.4538]).unwrap();
        let d = -165.636;
        // the plane hit along a camera ray through (x, y) on the normalised image plane
        let on_plane = |x: f64, y: f64| {
            let r = [x, y, 1.0];
            scale(r, d / dot(r, n))
        };
        let axis = on_plane(0.0, 0.0); // 365 mm out, 27° incidence
        assert_eq!(check_point(&cfg, axis, n, 400.0), Ok(()));
        assert_eq!(check_point(&cfg, axis, n, 60.0), Err(PointReject::Faint));
        assert_eq!(check_point(&cfg, axis, n, f32::NAN), Err(PointReject::Faint));
        assert_eq!(check_point(&cfg, scale(axis, 0.3), n, 400.0), Err(PointReject::TooNear));
        assert_eq!(check_point(&cfg, scale(axis, 1.8), n, 400.0), Err(PointReject::TooFar));
        // a ray nearly in the plane's direction: grazing even inside the range limits
        let grazing = scale(normalize([0.45, 0.0, 0.8635]).unwrap(), 400.0);
        assert!(dot(grazing, n).abs() / 400.0 < 15f64.to_radians().sin());
        assert_eq!(check_point(&cfg, grazing, n, 400.0), Err(PointReject::Grazing));
        assert_eq!(check_point(&GateCfg { enabled: false, ..cfg }, grazing, n, 0.0), Ok(()));

        // a rejected frame holds back even its good points; an accepted one only the bad
        let jump = Verdict::Reject(Reject::Jump);
        assert_eq!(point_fate(&cfg, jump, axis, n, 400.0), PointFate::FrameGated);
        assert_eq!(point_fate(&cfg, Verdict::Accept, axis, n, 400.0), PointFate::Kept);
        assert_eq!(point_fate(&cfg, Verdict::Accept, grazing, n, 400.0), PointFate::PointGated(PointReject::Grazing));
        let mut c = PointCounts::default();
        for fate in [
            PointFate::Kept,
            PointFate::Kept,
            PointFate::FrameGated,
            PointFate::PointGated(PointReject::Faint),
            PointFate::PointGated(PointReject::Grazing),
        ] {
            c.add(fate);
        }
        assert_eq!((c.kept, c.gated(), c.frame_gated, c.faint, c.grazing), (2, 3, 1, 1, 1));
    }

    #[test]
    fn config_section_and_log_row() {
        let cfg: crate::config::Config =
            serde_json::from_str(r#"{"gate":{"max_jump_mm":2.5,"recover_frames":3}}"#).unwrap();
        assert_eq!((cfg.gate.max_jump_mm, cfg.gate.recover_frames), (2.5, 3));
        assert_eq!(cfg.gate.min_margin, GateCfg::default().min_margin);
        let row = FrameRow::new(7, &FrameInput { margin: None, ..good() }, Verdict::Reject(Reject::Jump), 0);
        let v: serde_json::Value = serde_json::to_value(&row).unwrap();
        assert_eq!((v["verdict"].as_str(), v["margin"].is_null()), (Some("jump"), true));
        assert!(v.get("blur_px").is_none(), "no exposure, no blur key");
        let row = FrameRow::new(7, &FrameInput { blur_px: Some(1.25), ..good() }, Verdict::Reject(Reject::Blurred), 0);
        let v: serde_json::Value = serde_json::to_value(&row).unwrap();
        assert_eq!((v["verdict"].as_str(), v["blur_px"].as_f64()), (Some("blurred"), Some(1.25)));
        assert_eq!(Verdict::Reject(Reject::Blurred).code(), 14.0);
        assert_eq!(v["points"]["kept"], 0);
        assert_eq!(Verdict::Reject(Reject::Recovering).code(), 11.0);
    }
}
