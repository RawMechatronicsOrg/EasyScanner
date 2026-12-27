//! The per-frame pipeline and the scanner's modes — the desktop prototype's `app.py`
//! main loop without the window: board pose → live intrinsics calibration →
//! laser stripe in the working volume → laser-plane calibration → plane
//! triangulation, through the scan gates, into the board-frame cloud →
//! overlay layers.
//!
//! One `Engine` is driven from a single thread (the app's processing thread):
//! frames, configuration and commands all arrive there, so it needs no locks.
//! Only the intrinsics solve runs elsewhere (see `calib`).

use std::collections::VecDeque;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use opencv::core::{CV_8UC1, Mat};
use scan_algo::cloud::PointCloud;
use scan_algo::config::{self, Config, IntrinsicsFile, SavedPlane};
use scan_algo::focus::laplacian_variance;
use scan_algo::frame_pose::{Frame, FramePose, PoseSource};
use scan_algo::gate::{self, FrameGate, FrameInput, FrameRow, PointCounts, PointFate, Verdict, Witness};
use scan_algo::geom::{FaceOutFrame, Intrinsics, Pose, V3, euler_xyz_deg, norm, rotation_distance, sub};
use scan_algo::imu::{BoardObs, Inertial};
use scan_algo::keyframe::{Due, Hold, Miss, PoseTrack, TrackedPose, Trigger};
use scan_algo::laser::{LaserDetector, LaserParams, Roi, YuvFrame};
use scan_algo::photo_session::{Cylinder, FRAMES_JSONL, PhotoSession, SessionInfo};
use scan_algo::plane::{PlaneCalibrator, PlaneFit, PlaneNeed};
use scan_algo::rolling::{self, FrameMeta, Motion, Shutter};
use scan_algo::stripe::{self, BoardStripe};
use scan_algo::volume::Volume;
use scan_algo::voxel::LEVELS;
use scan_algo::overlay;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::board::{BoardTracker, corner_bbox, distance};
use crate::calib::{CalibState, LiveCalibrator, Outcome, Purpose};
use crate::control_log::{self, ControlLog, ImuNewest};
use crate::frame_out::{FrameOut, ev, h, layer, photo_state};

/// Commands from the app (`NativeCore.Cmd`).
pub mod cmd {
    pub const CALIB_START: i32 = 1;
    pub const CALIB_STOP: i32 = 2;
    pub const CALIB_CAPTURE: i32 = 3;
    pub const CALIB_RESET: i32 = 4;
    pub const PLANE_START: i32 = 5;
    pub const PLANE_STOP: i32 = 6;
    pub const PLANE_FORCE: i32 = 7;
    pub const SCAN_START: i32 = 8;
    pub const SCAN_STOP: i32 = 9;
    pub const CLOUD_CLEAR: i32 = 10;
    pub const EXPORT_PLY: i32 = 11;
    pub const FORGET_INTRINSICS: i32 = 12;
    pub const FORGET_PLANE: i32 = 13;
    /// arg: `{"dir", "session_id", "started_utc", "serial"}` — open a photo session
    pub const PHOTOS_START: i32 = 14;
    /// close it: drop stills in flight, write `laser.ply`
    pub const PHOTOS_STOP: i32 = 15;
    /// take the next keyframe as soon as the camera is steady
    pub const PHOTO_SNAP: i32 = 16;
    /// arg: `{"file", "ts", "w", "h"}` — a still the app wrote for a requested keyframe
    pub const PHOTO_ADD: i32 = 17;
    /// arg: why — the requested still could not be taken or written
    pub const PHOTO_FAILED: i32 = 18;
    /// pause the scan and write the cloud into the open session (the app is leaving the screen)
    pub const CHECKPOINT: i32 = 19;
    /// no more photos in the open session, which keeps the scan (no still stream can be had)
    pub const PHOTOS_OFF: i32 = 20;
    /// check the saved calibration on a few views (a full one when none is saved at this focus)
    pub const CALIB_CHECK: i32 = 21;
    /// arg: `{"path", "app_version"}` — open the control log (`control_log`); not logged itself
    pub const LOG_OPEN: i32 = 22;
    /// write the control log's `close` line and close it; not logged itself
    pub const LOG_CLOSE: i32 = 23;

    /// A command's name, as the control log writes it.
    pub fn name(code: i32) -> Option<&'static str> {
        Some(match code {
            CALIB_START => "CALIB_START",
            CALIB_STOP => "CALIB_STOP",
            CALIB_CAPTURE => "CALIB_CAPTURE",
            CALIB_RESET => "CALIB_RESET",
            PLANE_START => "PLANE_START",
            PLANE_STOP => "PLANE_STOP",
            PLANE_FORCE => "PLANE_FORCE",
            SCAN_START => "SCAN_START",
            SCAN_STOP => "SCAN_STOP",
            CLOUD_CLEAR => "CLOUD_CLEAR",
            EXPORT_PLY => "EXPORT_PLY",
            FORGET_INTRINSICS => "FORGET_INTRINSICS",
            FORGET_PLANE => "FORGET_PLANE",
            PHOTOS_START => "PHOTOS_START",
            PHOTOS_STOP => "PHOTOS_STOP",
            PHOTO_SNAP => "PHOTO_SNAP",
            PHOTO_ADD => "PHOTO_ADD",
            PHOTO_FAILED => "PHOTO_FAILED",
            CHECKPOINT => "CHECKPOINT",
            PHOTOS_OFF => "PHOTOS_OFF",
            CALIB_CHECK => "CALIB_CHECK",
            LOG_OPEN => "LOG_OPEN",
            LOG_CLOSE => "LOG_CLOSE",
            _ => return None,
        })
    }
}

/// The Z-up cloud a session keeps next to `laser.ply`, over the board's corner.
const SESSION_SCAN_PLY: &str = "scan.ply";

/// Voxels drawn from the accumulated cloud each frame, one dot each,
/// coloured by their confirmation level.
const PREVIEW_POINTS: usize = 4000;
/// Analysis frames kept for posing stills (~4 s at 30 fps, ~2 s at 60).
const TRACK_FRAMES: usize = 128;
/// A still whose own frame was skipped is posed between its neighbours only
/// when they are this close (≈ 4 frames at 30 fps).
const MAX_INTERP_GAP_NS: i64 = 140_000_000;
/// A still is given up on when no frame at or after its exposure arrives in
/// this many frames.
const STILL_PATIENCE_FRAMES: u32 = 60;
/// The camera's velocity is taken from the pose track only over a step at
/// most this long (≈ 3 frames at 30 fps): motion is never followed across a
/// board loss or a skipped stretch.
const MOTION_GAP_NS: i64 = 100_000_000;
/// The gyro's angular velocity is averaged over at least this either side
/// of the frame's moment, and over its readout where that is longer.
const OMEGA_HALF_NS: i64 = 5_000_000;
/// A step of the pose track faster than this is a pose gone wrong, not a hand.
const MAX_TRACK_SPEED_MM_S: f64 = 1500.0;
/// The board's pose solved through the rolling shutter replaces the planar
/// PnP's only when its corners fit below this share of the PnP's rms. A
/// shutter and a motion that explain the board's image take out most of the
/// shear the PnP fits as a tilt: on the rendered sweeps the share was 0.38
/// at 8°/s and 0.21 at 30°/s (medians; 0.45 → 0.17 px, 1.4 → 0.3 px). A
/// skew claimed for a global shutter fitted worse than the PnP on every
/// frame (median 2.6 at 8°/s, 8.8 at 30°/s), a readout the other way worse
/// on all but one of 59 (median 1.7), a camera that did not move exactly as
/// well (1.00); at 2°/s, where the shear is the corners' noise, the median
/// was 0.89 and a few frames passed, which made the scan no worse.
const REFINE_MAX_RMS_RATIO: f64 = 0.8;
/// … and only when it moves the camera no more than this many times what
/// the camera moved over the readout (its centre's path plus the turn's
/// sweep at the board's middle, and that as an angle from there), plus the
/// floors below: the planar PnP's tilt-for-shift error is a few times the
/// shear that caused it (2.4× in the median, up to 5.2× on the rendered
/// sweeps and turns).
const REFINE_MAX_MOVE_RATIO: f64 = 8.0;
const REFINE_MIN_TURN_DEG: f64 = 0.1;
const REFINE_MIN_SHIFT_MM: f64 = 1.0;
/// Laser points this close to the board are its surface, not the object
/// (`session.json`'s `volume.floor_mm`).
const FLOOR_MM: f64 = 5.0;
/// A photo counts as laser-free only when no stripe was seen this close to
/// its exposure, either side: a stripe the detector missed in one frame would
/// otherwise go un-inpainted into the texture.
const LASER_NEAR_NS: i64 = 1_000_000_000;
/// Stills failing this many times in a row close the session: the cause
/// repeats (disk, camera) and retrying only burns captures.
const MAX_PHOTO_FAILURES: u32 = 5;
/// Ghost points are looked for in every fifth frame: the places they must be
/// seen through from are centimetres apart anyway.
const CARVE_FRAMES: u64 = 5;
/// Loosest pose that may remove points (mm, `FramePose::sigma_mm`), and how
/// far in front of the surface they must be, at the least.
const CARVE_MAX_SIGMA_MM: f64 = 1.2;
const CARVE_MARGIN_MM: f64 = 2.5;

#[derive(Default)]
struct Messages {
    calib: String,
    plane: String,
    scan: String,
    photos: String,
}

/// A still written by the app, waiting for its exposure's pose.
struct Still {
    file: PathBuf,
    ts_ns: i64,
    wh: (u32, u32),
    frames_waited: u32,
}

/// `cmd::PHOTOS_START`'s argument, a JSON object.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct PhotosStartArg {
    /// The session's folder: made, and written into.
    pub dir: PathBuf,
    pub session_id: String,
    pub started_utc: String,
    #[serde(default)]
    pub serial: f64,
    /// take photo keyframes; without them the session only keeps the scan
    #[serde(default = "yes")]
    pub photos: bool,
    /// a new scan: start from an empty cloud, unless it holds points no
    /// session has saved yet (those go into this one rather than away)
    #[serde(default)]
    pub fresh: bool,
}

fn yes() -> bool {
    true
}

/// `cmd::PHOTO_ADD`'s argument, a JSON object: a still's file, which the
/// engine moves into its session or deletes.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct PhotoAddArg {
    pub file: PathBuf,
    pub ts: i64,
    pub w: u32,
    pub h: u32,
}

pub struct Engine {
    dir: PathBuf,
    cfg: Config,
    tracker: BoardTracker,
    k_base: Intrinsics,
    k_file: Option<IntrinsicsFile>,
    calib: LiveCalibrator,
    calib_active: bool,
    calib_state: CalibState,
    plane: Option<SavedPlane>,
    plane_cal: PlaneCalibrator,
    plane_active: bool,
    scan_on: bool,
    cloud: PointCloud,
    /// The cloud has points the open session (or, with none open, any session) has not written.
    cloud_unsaved: bool,
    /// Preview dots (board frame) by confirmation level, see `voxel`.
    preview: [Vec<[f32; 3]>; LEVELS],
    /// How many times `preview` was made anew (sampled or emptied).
    preview_serial: u64,
    frame_no: u64,
    laser: LaserDetector,
    laser_px: Vec<[f32; 2]>,
    full_roi: Roi,
    last_wh: (u32, u32),
    focus_max: f64,
    msgs: Messages,
    events: u32,
    out: FrameOut,
    segs: Vec<[f32; 4]>,
    pts: Vec<[f32; 2]>,
    pts_in: Vec<[f32; 2]>,
    pts_out: Vec<[f32; 2]>,
    /// In-volume stripe points the frame gate held back with their frame …
    pts_frame_gated: Vec<[f32; 2]>,
    /// … and those the point gate rejected one by one.
    pts_point_gated: Vec<[f32; 2]>,
    gate: FrameGate,
    track: PoseTrack,
    trigger: Trigger,
    photos: Option<PhotoSession>,
    photos_enabled: bool,
    stills: Vec<Still>,
    photo_state: f64,
    photo_serial: f64,
    /// Timestamps of recent frames with a laser stripe in view.
    stripe_seen: VecDeque<i64>,
    /// The gyroscope: calibration, rotation check, branch prediction, recording.
    imu: Inertial,
    /// The board's pose or the ring markers', and the map of those.
    source: PoseSource,
    /// The control log, while one is open.
    log: Option<ControlLog>,
    /// The configuration last applied, as the JSON it came as; null: none (the defaults).
    config_json: Value,
    /// By kind, the newest inertial sample given.
    imu_newest: ImuNewest,
    /// A frame was processed or a command run (the control log's `fresh`).
    ran: bool,
    /// Replay only: a finished calibration solve is taken up at a frame the
    /// driver releases it for ([`Engine::release_solve`]), not at the first
    /// frame after it finished.
    hold_solves: bool,
    solve_released: bool,
    /// The outcome the frame being processed took up, for its log line.
    solve_taken: Option<&'static str>,
    /// The outcome the last frame took up.
    last_solve: Option<&'static str>,
    /// The last posed frame, for the camera's velocity over the next step.
    moved_from: Option<Moved>,
    /// The last capture metadata given, for a frame given none after it
    /// (its capture result came late): the same camera mode, the same
    /// readout, and an exposure that changes slowly. Forgotten when the
    /// frame size or the camera changes.
    last_meta: FrameMeta,
}

/// A posed frame's moment (`rolling`) and its pose as solved, and as solved
/// again through the rolling shutter: the camera's velocity is taken between
/// two poses of one kind, whose errors are alike — both of the board or both
/// of the markers, in one camera model.
#[derive(Clone, Copy)]
struct Moved {
    t_ns: i64,
    solved: Pose,
    from_markers: bool,
    k: Intrinsics,
    refined: Option<Pose>,
}

/// One line into the control log when one is open; a log that cannot be
/// written is closed with a warning, and the engine goes on without it.
fn log_to(log: &mut Option<ControlLog>, line: impl FnOnce(&mut ControlLog) -> std::io::Result<()>) {
    if let Some(l) = log.as_mut()
        && let Err(e) = line(l)
    {
        log::warn!("{}: {e} — the control log is closed", l.path().display());
        *log = None;
    }
}

impl Engine {
    /// An engine keeping its calibrations and exports in `dir`.
    pub fn new(dir: PathBuf) -> Result<Engine, String> {
        let mut e = Engine::build(dir)?;
        e.reload_calibrations();
        Ok(e)
    }

    /// An engine on `dir` configured with `json` before it loads the
    /// calibrations there: as [`Engine::new`] then [`Engine::configure`],
    /// but the files are read once, for the configured camera. The
    /// configuration is the control log's `open` line's, not a line of its own.
    pub fn with_config(dir: PathBuf, json: &str) -> Result<Engine, String> {
        let mut e = Engine::build(dir)?;
        e.apply_config(json)?;
        e.config_json = serde_json::from_str(json).unwrap_or(Value::Null);
        Ok(e)
    }

    fn build(dir: PathBuf) -> Result<Engine, String> {
        let cfg = Config::default();
        let tracker =
            BoardTracker::new(cfg.board, cfg.detector.aruco3, cfg.detector.roi_tracking).map_err(|e| e.to_string())?;
        let e = Engine {
            calib: LiveCalibrator::new(cfg.calib_views),
            plane_cal: PlaneCalibrator::new(cfg.plane_views),
            cloud: PointCloud::new(cfg.max_cloud_points),
            dir,
            tracker,
            k_base: default_guess(),
            k_file: None,
            calib_active: false,
            calib_state: CalibState::Idle,
            plane: None,
            plane_active: false,
            scan_on: false,
            cloud_unsaved: false,
            preview: Default::default(),
            preview_serial: 0,
            frame_no: 0,
            laser: LaserDetector::default(),
            laser_px: Vec::new(),
            full_roi: Roi::default(),
            last_wh: (0, 0),
            focus_max: 1e-6,
            msgs: Messages::default(),
            events: ev::MESSAGES,
            out: FrameOut::default(),
            segs: Vec::new(),
            pts: Vec::new(),
            pts_in: Vec::new(),
            pts_out: Vec::new(),
            pts_frame_gated: Vec::new(),
            pts_point_gated: Vec::new(),
            gate: FrameGate::default(),
            track: PoseTrack::new(TRACK_FRAMES),
            trigger: Trigger::default(),
            photos: None,
            photos_enabled: true,
            stills: Vec::new(),
            photo_state: photo_state::OFF,
            photo_serial: 0.0,
            stripe_seen: VecDeque::new(),
            imu: Inertial::new(),
            source: PoseSource::default(),
            log: None,
            config_json: Value::Null,
            imu_newest: ImuNewest::new(),
            ran: false,
            hold_solves: false,
            solve_released: false,
            solve_taken: None,
            last_solve: None,
            moved_from: None,
            last_meta: FrameMeta::default(),
            cfg,
        };
        Ok(e)
    }

    /// Apply a new configuration (JSON from the app).
    pub fn configure(&mut self, json: &str) -> Result<(), String> {
        let result = self.apply_config(json);
        // as given; text that is not JSON at all goes in as a string
        let given = serde_json::from_str(json).unwrap_or_else(|_| Value::String(json.to_string()));
        log_to(&mut self.log, |l| l.config(&given, result.as_ref().err().map_or("ok", String::as_str)));
        if result.is_ok() {
            self.config_json = given;
        }
        result
    }

    fn apply_config(&mut self, json: &str) -> Result<(), String> {
        let cfg: Config = serde_json::from_str(json).map_err(|e| format!("bad config: {e}"))?;
        if cfg.board != self.cfg.board || cfg.detector != self.cfg.detector {
            self.tracker =
                BoardTracker::new(cfg.board, cfg.detector.aruco3, cfg.detector.roi_tracking).map_err(|e| e.to_string())?;
        }
        if cfg.board != self.cfg.board {
            // a different board invalidates collected views and lines, and
            // the frame an open photo session's poses are in
            self.calib.reset();
            self.plane_cal.reset();
            self.source.forget();
            self.imu.board_moves();
            self.close_photos("board changed");
        }
        if !cfg.markers.enabled {
            self.source.forget();
        }
        if cfg.camera.id != self.cfg.camera.id {
            self.close_photos("camera changed");
            self.last_meta = FrameMeta::default();
        }
        self.calib.target = cfg.calib_views.max(4);
        self.plane_cal.min_lines = cfg.plane_views.max(3);
        self.cloud.max_points = cfg.max_cloud_points;
        if cfg.voxel != self.cfg.voxel {
            self.cloud.configure_voxels(cfg.voxel);
            // the same points, judged anew: what an export writes may differ
            self.cloud_unsaved |= !self.cloud.is_empty();
        }
        self.cfg = cfg;
        let k_before = self.k_base;
        self.reload_calibrations();
        // a model, not bits: a K just solved and the same K read back from its file differ in the last digits
        if !self.k_base.same_model(&k_before) {
            // the session's photos and poses are in the old camera model, and so is the map
            self.source.forget();
            self.close_photos("camera model changed");
        }
        self.events |= ev::MESSAGES;
        Ok(())
    }

    /// The laser plane, when it was fitted with the current camera model.
    fn usable_plane(&self) -> Option<(V3, f64)> {
        self.plane.filter(|p| p.fits(&self.k_base)).map(|p| (p.n, p.d))
    }

    /// A saved camera calibration taken at the lens focus in use now.
    fn k_ok(&self) -> bool {
        self.k_file.as_ref().is_some_and(|f| match (f.focus_diopters, self.cfg.camera.focus_diopters) {
            (Some(a), Some(b)) => (a - b).abs() <= 0.05,
            (a, b) => a.is_none() && b.is_none(),
        })
    }

    /// Calibrations from disk that belong to this camera. K falls back to the
    /// camera's factory estimate, else the desktop prototype's default guess.
    fn reload_calibrations(&mut self) {
        self.plane = config::load_plane(&self.dir, &self.cfg.camera.id);
        self.k_file = config::load_intrinsics(&self.dir, &self.cfg.camera.id);
        self.k_base = match (&self.k_file, self.cfg.camera.guess) {
            (Some(f), _) => f.intrinsics(),
            (None, Some(g)) => g.into(),
            (None, None) => default_guess(),
        };
        let c = &self.cfg;
        self.imu.configure(&self.dir, &c.camera.id, &c.camera.timestamp_source, &c.imu);
    }

    fn volume(&self) -> Volume {
        let b = &self.cfg.board;
        let height = if self.cfg.volume.height_mm > 0.0 { self.cfg.volume.height_mm } else { b.width_mm().max(b.height_mm()) };
        Volume { board_w: b.width_mm(), board_h: b.height_mm(), margin: self.cfg.volume.margin_mm, height }
    }

    fn laser_params(&self) -> LaserParams {
        LaserParams {
            color: self.cfg.laser.laser_color(),
            thresh: self.cfg.laser.thresh,
            min_sat: self.cfg.laser.min_sat,
            ..LaserParams::default()
        }
    }

    /// One analysis frame; `ts_ns` is its sensor timestamp, the clock the
    /// stills of a photo session are matched on. Returns the frame's result
    /// (`frame_out`); its one-shot events stay set until `clear_events`.
    pub fn process(&mut self, f: &YuvFrame, ts_ns: i64) -> Result<&[f32], String> {
        self.process_from(f, ts_ns, "analysis")
    }

    /// [`Engine::process`] for a frame whose source the control log names:
    /// `analysis` (a camera's YUV, as on the phone) or `film` (a decoded
    /// film frame, on a host).
    pub fn process_from(&mut self, f: &YuvFrame, ts_ns: i64, src: &str) -> Result<&[f32], String> {
        self.process_with(f, ts_ns, &FrameMeta::default(), src)
    }

    /// [`Engine::process_from`] with what the camera reported of the frame
    /// (its `CaptureResult`: exposure, rolling-shutter skew, duration). With
    /// the exposure known the frame's moment is the middle of the board's
    /// exposure (the gyroscope is joined there) and its motion blur is
    /// judged (`gate.max_blur_px`); with the skew known the board's pose is
    /// solved through the rolling shutter and each stripe point mapped from
    /// its own row's pose, on frames whose board the shutter explains
    /// (`rolling_shutter.correct`). A frame given an empty `meta` after
    /// frames given some takes the last one's; before any, an empty `meta`
    /// is [`Engine::process_from`] exactly. The control log keeps `meta`
    /// with the frame as given, so a replay gives it again.
    pub fn process_with(&mut self, f: &YuvFrame, ts_ns: i64, meta: &FrameMeta, src: &str) -> Result<&[f32], String> {
        check_frame(f)?;
        self.ran = true;
        self.solve_taken = None;
        let done = self.analyse(f, ts_ns, meta).map(|_| ()).map_err(|e| e.to_string());
        let solve = self.solve_taken.take();
        self.last_solve = solve;
        let wh = (f.width, f.height);
        let given = (!meta.is_empty()).then_some(meta);
        match done {
            Ok(()) => {
                log_to(&mut self.log, |l| l.frame(ts_ns, wh, src, given, &self.imu_newest, &self.out.buf, solve));
                Ok(&self.out.buf)
            }
            Err(e) => {
                // the frame may have changed the engine before it failed (a solve taken up): a replay must see it
                log_to(&mut self.log, |l| l.failed_frame(ts_ns, wh, src, given, &self.imu_newest, solve, &e));
                Err(e)
            }
        }
    }

    fn analyse(&mut self, f: &YuvFrame, ts_ns: i64, given: &FrameMeta) -> opencv::Result<&[f32]> {
        let t0 = Instant::now();
        let (w, hgt) = (f.width as u32, f.height as u32);
        if self.last_wh != (w, hgt) {
            // sharpness is not comparable across resolutions, nor a readout across camera modes
            self.focus_max = 1e-6;
            self.last_wh = (w, hgt);
            self.last_meta = FrameMeta::default();
        }
        // a frame given no metadata after frames that had it takes the last one's, but not what a strobe
        // did in that one: the flash and the laser are a frame's own
        let own = FrameMeta { laser: None, ..*given };
        if !own.is_empty() {
            self.last_meta = FrameMeta { flash_at_ns: None, flash_ns: None, ..own };
        }
        let meta = if own.is_empty() { self.last_meta } else { *given };
        self.frame_no += 1;
        self.poll_calibration();

        let k = self.k_base.for_frame(w, hgt);
        // the luma plane IS the grey image ArUco wants — wrapped, not copied
        let gray = unsafe {
            Mat::new_rows_cols_with_data_unsafe(hgt as i32, w as i32, CV_8UC1, f.y.as_ptr() as *mut _, f.y_stride)
        }?;
        let n_corners = self.tracker.detect(&gray)?;
        let vol = self.volume();
        let board = self.cfg.board;
        let board_corners = ((board.squares_x - 1).max(0) * (board.squares_y - 1).max(0)) as usize;
        let pivot = [0.5 * board.width_mm(), 0.5 * board.height_mm(), 0.0];
        // the frame's moment: the middle of the exposure of the rows its board's corners lie on, when
        // the exposure is known (`rolling`), else the sensor timestamp; the gyro is joined there, or at
        // the sensor timestamp where its calibration has no offset for the middle of the exposure
        // (`Inertial::frame_time`: one kind of time for the session)
        let corners_row = (self.tracker.corners.len() >= 4)
            .then(|| self.tracker.corners.iter().map(|c| c.y as f64).sum::<f64>() / self.tracker.corners.len() as f64);
        let mid_row = 0.5 * (f.height as f64 - 1.0);
        let at_row = |y: f64| meta.row_time_ns(ts_ns, y, f.height).unwrap_or(ts_ns);
        let t_hints = self.imu.frame_time(ts_ns, meta.row_time_ns(ts_ns, corners_row.unwrap_or(mid_row), f.height));
        // gravity and the gyro decide between tied IPPE branches, then judge the pose
        let hints = self.imu.hints(t_hints);
        let board_pose = self.tracker.solve_pose(&k, &hints, &vol)?;
        // no markers while the camera is being calibrated: their map would be
        // in a camera model about to go
        let mut pose_res = if self.calib_active {
            board_pose
        } else {
            let corners = self.tracker.matched();
            let frame = Frame {
                ts_ns,
                luma: f.y,
                width: f.width,
                height: f.height,
                stride: f.y_stride,
                k: &k,
                corners: &corners,
                board_corners,
            };
            self.source.solve(&self.cfg.markers, &self.cfg.gate, &frame, board_pose, &hints, &vol)
        };
        if let Some(p) = pose_res.filter(|p| p.from_markers) {
            self.tracker.set_rotation(p.pose.r);
        }
        // the row the pose belongs to: its corners' middle, or for a pose of the markers alone where it
        // puts the board's middle
        let y_ref = corners_row
            .or_else(|| pose_res.as_ref().and_then(|p| k.project(p.pose.to_cam(pivot))).map(|q| q[1].clamp(0.0, f.height as f64 - 1.0)))
            .unwrap_or(mid_row);
        let t_pose = at_row(y_ref);
        let t_imu = self.imu.frame_time(ts_ns, meta.row_time_ns(ts_ns, y_ref, f.height));
        // the camera's motion at that moment: the gyro's turn, else the pose track's, and the pose track's
        // velocity from the frame before — a pose of the same kind (board or markers) in the same camera model
        let gyro_omega = self.imu.angular_velocity(t_imu, meta.skew().map_or(0, |s| s / 2).max(OMEGA_HALF_NS));
        let motion_from = |from: Option<(i64, Pose)>, pose: &Pose| {
            let track = from
                .and_then(|from| rolling::track_motion(from, (t_pose, *pose), MOTION_GAP_NS))
                .filter(|m| m.rates().1 <= MAX_TRACK_SPEED_MM_S);
            match gyro_omega {
                Some(omega) => Some(Motion { omega, velocity: track.map_or([0.0; 3], |m| m.velocity) }),
                None => track,
            }
        };
        let solved = pose_res.as_ref().map(|p| (p.pose, p.from_markers));
        let before = self.moved_from.filter(|m| solved.is_some_and(|s| s.1 == m.from_markers) && m.k.same_model(&self.k_base));
        let mut motion = solved.and_then(|(p, _)| motion_from(before.map(|m| (m.t_ns, m.solved)), &p));
        // a rolling shutter bends the board's image while the camera moves: its pose again with each corner
        // seen from its own row's pose; then, when the frame before was solved so too, again with the
        // velocity between the two, kept when it fits better. Taken only when it fits the corners clearly
        // better than the planar pose and moves the camera by what the motion over the readout can
        // explain: a skew, a readout direction or a motion that is wrong fits no better
        let mut refined = None;
        if self.cfg.rolling_shutter.correct
            && let Some(skew) = meta.skew().filter(|&s| s > 0)
            && let Some(p) = pose_res.as_mut().filter(|p| !p.from_markers)
        {
            let corners = self.tracker.matched();
            let refine = |m: &Motion, start: &Pose| rolling::refine_pose(&k, &corners, start, m, &meta, f.height, y_ref);
            let takes = |pose: &Pose, rms: f64, used: &Motion| {
                let (turn_deg, shift_mm) = rolling::readout_motion(used, skew, &p.pose, pivot);
                let (moved_deg, moved_mm) = (rotation_distance(&pose.r, &p.pose.r).to_degrees(), norm(sub(pose.camera_position(), p.pose.camera_position())));
                rms < REFINE_MAX_RMS_RATIO * p.reproj_rms
                    && moved_deg <= REFINE_MAX_MOVE_RATIO * turn_deg + REFINE_MIN_TURN_DEG
                    && moved_mm <= REFINE_MAX_MOVE_RATIO * shift_mm + REFINE_MIN_SHIFT_MM
            };
            if let Some(m) = motion
                && let Some((pose, rms)) = refine(&m, &p.pose)
            {
                // the second pass where it fits better and passes; else the first, where it passes
                let second = before
                    .and_then(|b| b.refined.map(|r| (b.t_ns, r)))
                    .and_then(|from| motion_from(Some(from), &pose))
                    .and_then(|m2| refine(&m2, &pose).map(|(pose2, rms2)| (pose2, rms2, m2)))
                    .filter(|&(pose2, rms2, m2)| rms2 <= rms && takes(&pose2, rms2, &m2));
                if let Some((pose, rms, used)) = second.or_else(|| takes(&pose, rms, &m).then_some((pose, rms, m))) {
                    // its expected error anew, from the corners' fit through the shutter
                    *p = FramePose::of_board(&k, pose, rms, p.margin, &corners, &vol);
                    refined = Some(pose);
                    motion = Some(used);
                }
            }
        }
        self.moved_from = solved.map(|(s, from_markers)| Moved { t_ns: t_pose, solved: s, from_markers, k: self.k_base, refined });
        if self.calib_active || self.plane_active {
            // both ask for the board to be moved about, or may be done that way
            self.imu.board_moves();
        }
        // the gyro takes a marker pose for its reference only when the gate would, and never
        // calibrates on one: that asks for board corners, and it has none to show
        let g = &self.cfg.gate;
        let firm = |p: &&FramePose| {
            !p.from_markers || (p.sigma_mm.is_some_and(|s| s <= g.max_sigma_mm) && p.reproj_rms <= g.max_reproj_px)
        };
        let obs = pose_res.as_ref().filter(firm).map(|p| BoardObs {
            r: p.pose.r,
            reproj_rms: p.reproj_rms,
            corners: if p.from_markers { 0 } else { n_corners },
            board_corners,
            margin: p.margin,
        });
        self.imu.observe(t_imu, obs.as_ref());
        let imu_ev = self.imu.take_events();
        if imu_ev.calib_saved {
            self.events |= ev::IMU_CALIB_SAVED;
        }
        if imu_ev.message || imu_ev.calib_saved {
            self.events |= ev::MESSAGES;
        }
        let t_board = t0.elapsed();

        let sharpness = corner_bbox(&self.tracker.corners)
            .and_then(|bb| laplacian_variance(f.y, f.y_stride, (f.width, f.height), bb, 40_000));
        let focus_pct = sharpness.map(|s| {
            self.focus_max = self.focus_max.max(s);
            100.0 * s / self.focus_max
        });

        // ── live intrinsics calibration: every genuinely new view ──
        if self.calib_active && pose_res.is_some() && !self.calib.solving() {
            if self.calib.capture(&self.tracker.corners, &self.tracker.ids, (w, hgt)) {
                let (n, t) = (self.calib.count(), self.calib.needed());
                self.msgs.calib = if let (Purpose::Check(_), true) = (self.calib.purpose, n < t) {
                    format!("checking the saved calibration: {n}/{t} views — tilt the phone around the board")
                } else if n < t {
                    format!("collecting {n}/{t} — move the board")
                } else {
                    format!("{n} views — last solve rejected, vary angles & retrying")
                };
                self.events |= ev::MESSAGES;
            }
            if self.calib.maybe_solve(self.cfg.board, self.k_base) {
                self.calib_state = CalibState::Solving;
                self.msgs.calib = format!("solving over {} views… keep the board steady", self.calib.count());
                self.events |= ev::MESSAGES;
            }
        }

        // ── laser stripe, confined to the projected working volume ──
        let t_laser0 = Instant::now();
        let params = self.laser_params();
        // the rotation steadied by the gyro, when `imu.smooth` is on
        let pose = pose_res.as_ref().map(|p| self.imu.smoothed(t_imu, p.pose, pivot));
        // the pose of each row, on frames whose pose the shutter was found to explain
        let shutter = match (refined, pose, motion) {
            (Some(_), Some(p), Some(m)) => Shutter::new(p, m, &meta, y_ref, f.height),
            _ => None,
        };
        // the blur over the exposure where the image shows the board and the volume, in pixels of a frame
        // `gate::BLUR_REF_WIDTH` wide
        let blur = match (meta.exposure(), pose, motion) {
            (Some(e), Some(p), Some(m)) => {
                let (bw, bh) = (board.width_mm(), board.height_mm());
                let mut refs = vec![[0.0, 0.0, 0.0], [bw, 0.0, 0.0], [0.0, bh, 0.0], [bw, bh, 0.0]];
                refs.extend(vol.probes());
                rolling::blur_px(&k, &p, &m, e as f64 * 1e-9, &refs).map(|b| b * gate::BLUR_REF_WIDTH / f.width as f64)
            }
            _ => None,
        };
        let mut found = false;
        let mut roi_frac = f64::NAN;
        let mut board_stripe: Option<BoardStripe> = None;
        // a frame the laser is known to be off in has no stripe: whatever looks like one is something else
        if self.cfg.laser.enabled && given.laser != Some(false) {
            if self.full_roi.spans.len() != f.height || self.full_roi.spans.first().map(|s| s.1) != Some(w) {
                self.full_roi = Roi::full(f.width, f.height);
            }
            let volume_roi;
            let roi = match pose {
                Some(p) => {
                    volume_roi = vol.roi(&p, &k, f.width, f.height);
                    volume_roi.as_ref()
                }
                None if self.cfg.laser.without_board => Some(&self.full_roi),
                None => None,
            };
            if let Some(roi) = roi {
                roi_frac = roi.area() as f64 / (f.width * f.height) as f64;
                found = self.laser.detect(f, roi, &params, &mut self.laser_px);
            }
            if let (true, Some(p)) = (found, pose) {
                board_stripe = match &shutter {
                    Some(s) => stripe::on_board_at_rows(&self.laser_px, &k, |y| s.pose_at_row(y), &vol),
                    None => stripe::on_board(&self.laser_px, &k, &p, &vol),
                };
            }
        }
        if !found {
            self.laser_px.clear();
        }

        // ── laser-plane calibration: on-board stripes across tilts ──
        if self.plane_active && let Some(s) = &board_stripe {
            if pose_res.is_some_and(|p| p.calibrates()) {
                self.plane_cal.add(&s.cam_pts);
                self.msgs.plane = self.plane_hint();
                if let Some(fit) = self.plane_cal.accepted() {
                    self.accept_plane(fit, false);
                }
            } else {
                self.msgs.plane = "board pose not precise enough for the plane — show more of the board, nearer and tilted".into();
            }
            self.events |= ev::MESSAGES;
        }

        // ── this frame's pose into the track (the stills' poses, the gate's motion) ──
        let tracked = pose_res.as_ref().map(|p| TrackedPose {
            ts_ns,
            pose: p.pose,
            reproj_rms: p.reproj_rms,
            corners: n_corners,
            sigma_mm: p.sigma_mm,
            from_markers: p.from_markers,
            margin: p.margin.unwrap_or(f64::NAN),
            stripe_px: if found { self.laser_px.len() } else { 0 },
            // filled in below, once the gates have had their say
            kept: 0,
            sharpness: sharpness.unwrap_or(f64::NAN),
        });
        self.track.push(ts_ns, tracked);

        // ── the frame gate: may this frame's stripe enter the cloud at all? ──
        // the jump is measured at the volume's corners: it bounds every point inside;
        // the gyro's check of this frame's board rotation is None until it is calibrated
        let witness = Witness { rotation_disagreement_deg: self.imu.disagreement_deg(), tilt_error_deg: self.imu.tilt_error_deg() };
        let gate_in = pose
            .and_then(|p| FrameInput::from_track(&self.cfg.gate, &self.track, &vol.corners(&p), board_corners, witness))
            .map(|g| FrameInput { blur_px: blur, ..g });
        let verdict = self.gate.check(&self.cfg.gate, gate_in.as_ref());
        if verdict.is_accept() && let Some(p) = &pose_res {
            self.source.accepted(&self.cfg.markers, &self.cfg.gate, &k, p);
        }

        // ── classify by 3-D volume membership and the point gate; accumulate the scan ──
        self.pts_in.clear();
        self.pts_out.clear();
        self.pts_frame_gated.clear();
        self.pts_point_gated.clear();
        let mut counts = PointCounts::default();
        let plane = self.usable_plane();
        let classified = !self.plane_active && plane.is_some() && pose.is_some() && found;
        if let (true, Some((n, d)), Some(p)) = (classified, plane, pose) {
            // None: outside the working volume
            let mut inside: Vec<Option<PointFate>> = vec![None; self.laser_px.len()];
            let mut pushed = false;
            // the kept points in the camera's frame, in order along the stripe
            let mut kept_cam: Vec<V3> = Vec::new();
            // the consensus needs to know which frame saw a point, and from where
            let (frame, cam) = (self.frame_no, p.camera_position());
            let (cloud, px, scan_on) = (&mut self.cloud, &self.laser_px, self.scan_on);
            let (gate_cfg, mass) = (&self.cfg.gate, self.laser.masses());
            stripe::to_laser_plane(px, &k, n, d, |i, x| {
                // the laser is rigid with the camera: x is the point in its own row's camera, which
                // a rolling shutter put elsewhere than the frame's
                let row_pose = shutter.as_ref().map(|s| s.pose_at_row(px[i][1] as f64));
                let b = row_pose.as_ref().unwrap_or(&p).to_board(x);
                if vol.contains(&p, b) {
                    // a mass that is missing (it never is) counts as no light at all
                    let fate = gate::point_fate(gate_cfg, verdict, x, n, mass.get(i).copied().unwrap_or(0.0));
                    inside[i] = Some(fate);
                    if scan_on && fate == PointFate::Kept {
                        // the carving looks from the frame's pose
                        kept_cam.push(if row_pose.is_some() { p.to_cam(b) } else { x });
                        let (u, v) = (px[i][0].round() as usize, px[i][1].round() as usize);
                        cloud.push(b, f.rgb_at(u.min(f.width - 1), v.min(f.height - 1)), frame, cam);
                        pushed = true;
                    }
                }
            });
            let sigma = pose_res.and_then(|p| p.sigma_mm).filter(|&s| s <= CARVE_MAX_SIGMA_MM);
            if let Some(s) = sigma.filter(|_| self.cfg.gate.enabled && self.frame_no.is_multiple_of(CARVE_FRAMES)) {
                pushed |= self.cloud.carve(&p, &kept_cam, CARVE_MARGIN_MM.max(2.0 * s)) > 0;
            }
            self.cloud_unsaved |= pushed;
            for (q, fate) in self.laser_px.iter().zip(&inside) {
                match fate {
                    None => self.pts_out.push(*q),
                    Some(PointFate::Kept) => self.pts_in.push(*q),
                    Some(PointFate::FrameGated) => self.pts_frame_gated.push(*q),
                    Some(PointFate::PointGated(_)) => self.pts_point_gated.push(*q),
                }
                if let Some(fate) = fate {
                    counts.add(*fate);
                }
            }
        }
        if let Some(t) = self.track.latest_mut() {
            t.kept = counts.kept;
        }
        self.log_frame(ts_ns, gate_in.as_ref(), verdict, found, &counts);
        if self.cloud.is_empty() {
            self.clear_preview();
        } else if self.preview.iter().all(Vec::is_empty) || self.frame_no.is_multiple_of(10) {
            self.cloud.sample(PREVIEW_POINTS, &mut self.preview);
            self.preview_serial += 1;
        }
        let t_laser = t_laser0.elapsed();

        // ── photo keyframes: the stills' poses are in the track, then the trigger ──
        if found {
            self.stripe_seen.push_back(ts_ns);
        }
        while self.stripe_seen.front().is_some_and(|&t| t < ts_ns - 4 * LASER_NEAR_NS || t > ts_ns) {
            // too old, or from before a camera clock restart
            self.stripe_seen.pop_front();
        }
        self.photos_step();

        // ── result: header + overlay layers ──
        self.out.begin();
        self.fill_header(&k, n_corners, pose_res.as_ref(), focus_pct, board_stripe.as_ref(), found, roi_frac);
        self.emit_layers(&k, pose, &vol, classified, board_stripe.as_ref());
        let o = &mut self.out;
        o.set(h::T_TOTAL_MS, t0.elapsed().as_secs_f64() * 1e3);
        o.set(h::T_BOARD_MS, t_board.as_secs_f64() * 1e3);
        o.set(h::T_LASER_MS, t_laser.as_secs_f64() * 1e3);
        o.set(h::PHOTO_STATE, self.photo_state);
        o.set(h::PHOTO_COUNT, self.photos.as_ref().map_or(0, |s| s.count()) as f64);
        o.set(h::PHOTO_SERIAL, self.photo_serial);
        let imu = self.imu.status();
        o.set(h::IMU_RATE_HZ, imu.rate_hz);
        o.set(h::IMU_STATE, imu.state as i32 as f64);
        o.set(h::IMU_PROGRESS, imu.progress);
        o.set(h::GYRO_DISAGREE_DEG, imu.disagreement_deg.unwrap_or(f64::NAN));
        o.set(h::IMU_RMS_DEG, imu.rms_deg);
        if let Some((v, w)) = self.track.speed(Trigger::SPEED_WINDOW_NS) {
            o.set(h::CAM_SPEED, v);
            o.set(h::CAM_TURN, w);
        }
        o.set(h::RINGS_SEEN, self.source.rings_seen() as f64);
        o.set(h::RINGS_MAPPED, self.source.map().mapped().count() as f64);
        o.set(h::POSE_FROM_MARKERS, pose_res.is_some_and(|p| p.from_markers) as u8 as f64);
        o.set(h::TILT_ERROR_DEG, imu.tilt_error_deg.unwrap_or(f64::NAN));
        o.set(h::POSE_SIGMA_MM, pose_res.as_ref().and_then(|p| p.sigma_mm).unwrap_or(f64::NAN));
        o.set(h::GATE_REASON, verdict.code());
        o.set(h::GATE_JUMP_MM, gate_in.and_then(|g| g.jump).map_or(f64::NAN, |j| j.mm));
        o.set(h::GATE_GOOD_RUN, self.gate.good_run() as f64);
        o.set(h::GATE_GATED, counts.gated() as f64);
        o.set(h::GATE_ACCEPT_PCT, self.gate.accept_pct());
        o.set(h::EVENTS, self.events as f64);
        Ok(&self.out.buf)
    }

    /// One `frames.jsonl` row for a posed frame, when a session is open.
    fn log_frame(&mut self, ts_ns: i64, input: Option<&FrameInput>, verdict: Verdict, found: bool, counts: &PointCounts) {
        let (Some(s), Some(input)) = (self.photos.as_mut(), input) else { return };
        let mut row = FrameRow::new(ts_ns, input, verdict, self.gate.good_run());
        row.stripe_px = if found { self.laser_px.len() } else { 0 };
        row.in_volume = counts.kept + counts.gated();
        row.points = *counts;
        row.scanning = self.scan_on;
        if let Err(e) = s.log_frame(&row) {
            log::warn!("{FRAMES_JSONL}: {e} — no more frame rows in this session");
        }
    }

    /// A camera calibration is being solved on its own thread, and the
    /// thread has not finished: the first frame after it does takes the
    /// outcome up. A replay that wants a solve taken up at a given frame
    /// waits for this to turn false before it processes that frame.
    pub fn calibration_solving(&self) -> bool {
        self.calib.running()
    }

    /// Replay only. `true`: a finished calibration solve waits to be taken
    /// up until [`Engine::release_solve`], so a replay takes it up at the
    /// frame the phone did (the log's `solve`), however fast this machine
    /// solves; meanwhile commands see the solve running, as the phone's did.
    pub fn hold_solves(&mut self, on: bool) {
        self.hold_solves = on;
    }

    /// The next frame takes up the finished solve's outcome (wait for
    /// [`Engine::calibration_solving`] to turn false first). Only the next
    /// frame: a release no outcome was there for is spent.
    pub fn release_solve(&mut self) {
        self.solve_released = true;
    }

    /// The solve's outcome the last frame took up, as its log line names
    /// it: `solved`, `rejected`, `holds`, `drifted`; `None` for none.
    pub fn last_solve(&self) -> Option<&'static str> {
        self.last_solve
    }

    /// What a frame given no metadata now would take.
    #[cfg(test)]
    pub(crate) fn last_meta(&self) -> FrameMeta {
        self.last_meta
    }

    /// The cloud, raw: for the tests' measures.
    #[cfg(test)]
    pub(crate) fn cloud(&self) -> &PointCloud {
        &self.cloud
    }

    /// A laser plane is loaded that fits the camera in use: a scan can use it
    /// without calibrating one.
    pub fn has_usable_plane(&self) -> bool {
        self.usable_plane().is_some()
    }

    /// The cloud's live preview, one dot per voxel in the board frame (mm),
    /// by confirmation level (`scan_algo::voxel`; drawn as the layers
    /// `layer::CLOUD_L0`..`CLOUD_L3`), at most 4000 dots in all, and how
    /// many times it has been made anew: a host sends it on when the count
    /// moves (docs/STREAM.md, `CLOUD`).
    pub fn cloud_preview(&self) -> (u64, &[Vec<[f32; 3]>]) {
        (self.preview_serial, &self.preview)
    }

    fn clear_preview(&mut self) {
        if self.preview.iter().any(|p| !p.is_empty()) {
            self.preview.iter_mut().for_each(Vec::clear);
            self.preview_serial += 1;
        }
    }

    /// The last result reached the app: its one-shot events are delivered.
    pub fn clear_events(&mut self) {
        self.events = 0;
    }

    /// Inertial samples from the app (`nativeImu`), before the frame they precede.
    pub fn imu_samples(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        if let Some(&t) = ts.iter().max() {
            let newest = self.imu_newest.entry(kind).or_insert(t);
            *newest = (*newest).max(t);
        }
        self.imu.push(kind, ts, xyz);
    }

    fn poll_calibration(&mut self) {
        let released = std::mem::take(&mut self.solve_released);
        if self.hold_solves && !released {
            return;
        }
        let outcome = self.calib.poll();
        self.solve_taken = outcome.as_ref().map(|o| match o {
            Outcome::Solved { .. } => "solved",
            Outcome::Rejected { .. } => "rejected",
            Outcome::Holds { .. } => "holds",
            Outcome::Drifted { .. } => "drifted",
        });
        match outcome {
            Some(Outcome::Solved { k, rms }) => {
                let file = IntrinsicsFile {
                    fx: k.fx,
                    fy: k.fy,
                    cx: k.cx,
                    cy: k.cy,
                    dist: k.dist.to_vec(),
                    calibrated: true,
                    width: k.width as u32,
                    height: k.height as u32,
                    camera_id: Some(self.cfg.camera.id.clone()),
                    focus_diopters: self.cfg.camera.focus_diopters,
                    rms_px: Some(rms),
                };
                let saved = config::save_intrinsics(&self.dir, &file);
                self.close_photos("camera re-calibrated");
                self.k_base = k;
                self.k_file = Some(file);
                self.source.forget();
                self.calib_active = false;
                self.calib.reset();
                self.calib_state = CalibState::Saved;
                self.msgs.calib = match saved {
                    Ok(()) => format!("SAVED | fx {:.0} cx {:.0} rms {rms:.2}px", k.fx, k.cx),
                    Err(e) => format!("solved (rms {rms:.2}px) but NOT saved: {e}"),
                };
                self.events |= ev::MESSAGES | ev::INTRINSICS_SAVED;
            }
            Some(Outcome::Rejected { reason, .. }) => {
                // keep collecting and retry — that is why the count climbs past the target
                self.calib_state = CalibState::Rejected;
                self.msgs.calib = format!("solve REJECTED ({reason}) — add more varied angles");
                self.events |= ev::MESSAGES;
            }
            Some(Outcome::Holds { rms_saved, rms_free }) => {
                self.calib_active = false;
                self.calib.reset();
                self.calib_state = CalibState::Verified;
                self.msgs.calib = format!("saved calibration holds | rms {rms_saved:.2} px (free fit {rms_free:.2})");
                self.events |= ev::MESSAGES | ev::INTRINSICS_VERIFIED;
            }
            Some(Outcome::Drifted { rms_saved, rms_free }) => {
                // the check's views are a start on the full calibration
                self.calib.continue_full();
                self.calib_state = CalibState::Collecting;
                self.msgs.calib = format!(
                    "saved calibration no longer fits (rms {rms_saved:.2} vs {rms_free:.2} px) — full calibration: keep moving"
                );
                self.events |= ev::MESSAGES;
            }
            None => {}
        }
    }

    /// What the laser plane's calibration is waiting for.
    fn plane_hint(&self) -> String {
        let c = &self.plane_cal;
        let last = c.last_rms.map(|r| format!(" — last fit {r:.2} mm")).unwrap_or_default();
        match c.need() {
            PlaneNeed::Lines => format!("vary the tilt and the place of the stripe{last}"),
            PlaneNeed::Depth => format!(
                "move the phone nearer and farther: {:.0} of {:.0} mm of depth{last}",
                c.depth_mm(),
                c.rules.min_depth_mm
            ),
            PlaneNeed::Angles => format!("turn the phone: the stripes are all alike{last}"),
            PlaneNeed::Fit => format!("the stripes do not lie in one plane{last}; is the laser mount firm? Start again if it moved"),
            PlaneNeed::Checks => format!("plane found{last}; checking it on new stripes {}/{}", c.checks(), c.rules.checks),
            PlaneNeed::Nothing => "plane checked".to_string(),
        }
    }

    fn accept_plane(&mut self, fit: PlaneFit, forced: bool) {
        if !self.cloud.is_empty() {
            // the points so far are triangulated with the old plane: they end that scan
            self.close_photos("laser plane re-fitted");
        }
        let plane = SavedPlane { n: fit.n, d: fit.d, k: Some(self.k_base) };
        let saved = config::save_plane(&self.dir, &self.cfg.camera.id, &plane, fit.rms_mm, self.plane_cal.count());
        self.plane = Some(plane);
        self.plane_active = false;
        self.plane_cal.reset();
        let tag = if forced { " (forced)" } else { "" };
        self.msgs.plane = match saved {
            Ok(()) => format!("SAVED plane{tag} | rms {:.2} mm", fit.rms_mm),
            Err(e) => format!("plane fitted{tag} but NOT saved: {e}"),
        };
        self.events |= ev::MESSAGES | ev::PLANE_SAVED;
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_header(
        &mut self,
        k: &Intrinsics,
        n_corners: usize,
        pose: Option<&FramePose>,
        focus_pct: Option<f64>,
        stripe: Option<&BoardStripe>,
        found: bool,
        roi_frac: f64,
    ) {
        let (plane_ok, k_ok, n_markers) = (self.usable_plane().is_some(), self.k_ok(), self.tracker.n_markers());
        let o = &mut self.out;
        o.set(h::FRAME_W, self.last_wh.0 as f64);
        o.set(h::FRAME_H, self.last_wh.1 as f64);
        o.set(h::N_CORNERS, n_corners as f64);
        o.set(h::DETECTED, pose.is_some() as u8 as f64);
        if let Some(p) = pose {
            let c = p.pose.camera_position();
            let e = euler_xyz_deg(&scan_algo::geom::transpose(&p.pose.r));
            o.set(h::CAM_X, c[0]);
            o.set(h::CAM_Y, c[1]);
            o.set(h::CAM_Z, c[2]);
            o.set(h::ROLL, e[0]);
            o.set(h::PITCH, e[1]);
            o.set(h::YAW, e[2]);
            o.set(h::DISTANCE, distance(&p.pose));
            o.set(h::REPROJ_RMS, p.reproj_rms);
            o.set(h::POSE_MARGIN, p.margin.unwrap_or(f64::NAN));
        }
        o.set(h::FOCUS_PCT, focus_pct.unwrap_or(f64::NAN));
        o.set(h::LASER_STATE, if !self.cfg.laser.enabled { 0.0 } else if found { 2.0 } else { 1.0 });
        o.set(h::LASER_POINTS, self.laser_px.len() as f64);
        o.set(h::LASER_PEAK, self.laser.stats.peak as f64);
        o.set(h::LASER_ROI_FRAC, roi_frac);
        if let Some(s) = stripe {
            o.set(h::LASER_MEAN_X, s.mean[0]);
            o.set(h::LASER_MEAN_Y, s.mean[1]);
            o.set(h::LASER_ANGLE, s.angle_deg);
            o.set(h::LASER_LENGTH, s.length_mm);
            o.set(h::LASER_PLANE_RMS, s.plane_rms_mm);
        }
        let calib_state = if self.calib.solving() { CalibState::Solving } else { self.calib_state };
        o.set(h::CALIB_STATE, calib_state as i32 as f64);
        o.set(h::CALIB_ACTIVE, self.calib_active as u8 as f64);
        o.set(h::CALIB_COUNT, self.calib.count() as f64);
        o.set(h::CALIB_TARGET, self.calib.needed() as f64);
        o.set(h::CALIB_RMS, self.calib.last_rms.unwrap_or(f64::NAN));
        o.set(h::PLANE_ACTIVE, self.plane_active as u8 as f64);
        o.set(h::PLANE_LINES, self.plane_cal.n_lines() as f64);
        o.set(h::PLANE_TARGET, self.plane_cal.min_lines as f64);
        o.set(h::PLANE_SPREAD, self.plane_cal.spread());
        o.set(h::PLANE_DEPTH_MM, self.plane_cal.depth_mm());
        o.set(h::PLANE_CHECKS, self.plane_cal.checks() as f64);
        o.set(h::PLANE_RMS, self.plane_cal.last_rms.unwrap_or(f64::NAN));
        o.set(h::PLANE_OK, plane_ok as u8 as f64);
        o.set(h::PLANE_STALE, (self.plane.is_some() && !plane_ok) as u8 as f64);
        o.set(h::SCAN_ON, self.scan_on as u8 as f64);
        // what an export would write; the raw count, pending points included, beside it
        let vox = self.cloud.voxels().counts();
        o.set(h::CLOUD_POINTS, vox.confirmed_points as f64);
        o.set(h::CLOUD_RAW, self.cloud.len() as f64);
        o.set(h::CLOUD_MB, self.cloud.nbytes() as f64 / 1e6);
        o.set(h::VOXELS, vox.voxels as f64);
        o.set(h::VOXELS_CONFIRMED, vox.confirmed_voxels as f64);
        o.set(h::VOXELS_CONFLICT, vox.conflict_voxels as f64);
        o.set(h::VOXELS_CARVED, vox.carved_voxels as f64);
        o.set(h::CLOUD_FULL, self.cloud.full() as u8 as f64);
        o.set(h::IN_VOLUME, (self.pts_in.len() + self.pts_frame_gated.len() + self.pts_point_gated.len()) as f64);
        o.set(h::K_CALIBRATED, self.k_file.is_some() as u8 as f64);
        o.set(h::K_OK, k_ok as u8 as f64);
        o.set(h::N_MARKERS, n_markers as f64);
        o.set(h::FX, k.fx);
        o.set(h::FY, k.fy);
        o.set(h::CX, k.cx);
        o.set(h::CY, k.cy);
    }

    fn emit_layers(&mut self, k: &Intrinsics, pose: Option<Pose>, vol: &Volume, classified: bool, stripe: Option<&BoardStripe>) {
        let draw = self.cfg.draw;
        let b = self.cfg.board;
        if draw.corners {
            self.pts.clear();
            self.pts.extend(self.tracker.corners.iter().map(|p| [p.x, p.y]));
            self.out.points(layer::CORNERS, &self.pts);
        }
        if let Some(p) = pose {
            let (nx, ny, sq) = (b.squares_x as usize, b.squares_y as usize, b.square_mm as f64);
            if draw.grid {
                self.segs.clear();
                overlay::board_grid(k, &p, nx, ny, sq, &mut self.segs);
                self.out.segments(layer::GRID, &self.segs);
            }
            self.segs.clear();
            overlay::board_outline(k, &p, nx, ny, sq, &mut self.segs);
            self.out.segments(layer::OUTLINE, &self.segs);
            self.pts.clear();
            self.pts.extend(
                self.source.map().mapped().filter_map(|(_, x)| k.project(p.to_cam(x))).map(|[u, v]| [u as f32, v as f32]),
            );
            self.out.points(layer::RINGS, &self.pts);
            if draw.axes {
                let len = 0.5 * b.width_mm().min(b.height_mm());
                for (kind, seg) in [layer::AXIS_X, layer::AXIS_Y, layer::AXIS_Z].into_iter().zip(overlay::axes(k, &p, len)) {
                    if let Some(s) = seg {
                        self.out.segments(kind, &[s]);
                    }
                }
            }
            if draw.volume {
                self.segs.clear();
                overlay::volume_edges(k, &p, vol, 4, &mut self.segs);
                self.out.segments(layer::VOLUME, &self.segs);
            }
            if draw.cloud {
                // pending first, the most confirmed on top
                for (kind, dots) in layer::CLOUD_BY_LEVEL.into_iter().zip(&self.preview) {
                    self.pts.clear();
                    overlay::project_points(k, &p, dots, &mut self.pts);
                    self.out.points(kind, &self.pts);
                }
            }
        }
        if classified {
            self.out.points(layer::LASER_OUT, &self.pts_out);
            self.out.points(layer::LASER_FRAME_GATED, &self.pts_frame_gated);
            self.out.points(layer::LASER_POINT_GATED, &self.pts_point_gated);
            self.out.points(layer::LASER_IN, &self.pts_in);
        } else {
            self.out.points(layer::LASER_RAW, &self.laser_px);
            if let (Some(s), Some(p)) = (stripe, pose)
                && let Some(seg) = overlay::segment(k, &p, [s.fit_a[0], s.fit_a[1], 0.0], [s.fit_b[0], s.fit_b[1], 0.0])
            {
                self.out.segments(layer::LASER_FIT, &[seg]);
            }
        }
    }

    /// A command from the app; see [`Engine::command_from`].
    pub fn command(&mut self, code: i32, arg: &str) -> String {
        self.command_from(code, arg, "app")
    }

    /// A [`cmd`] code and its argument; answers a line for the user. `from`
    /// says who sent it, for the control log: `app` (the phone's own UI),
    /// `phone` (a phone's command over a stream) or `host`.
    pub fn command_from(&mut self, code: i32, arg: &str, from: &str) -> String {
        // the log's own commands leave the engine as it was: not logged, not counted
        match code {
            cmd::LOG_OPEN => return self.open_log(arg),
            cmd::LOG_CLOSE => return self.close_log(),
            _ => {}
        }
        self.ran = true;
        let answer = self.run_command(code, arg);
        log_to(&mut self.log, |l| l.command(code, arg, &answer, from));
        answer
    }

    fn open_log(&mut self, arg: &str) -> String {
        if let Some(l) = &self.log {
            return format!("a control log is open already: {}", l.path().display());
        }
        let a: control_log::OpenArg = match serde_json::from_str(arg) {
            Ok(a) => a,
            Err(e) => return format!("bad log request: {e}"),
        };
        match ControlLog::open(&a.path, a.app_version.as_deref(), !self.ran, &self.config_json, &self.imu_newest) {
            Ok(l) => {
                self.log = Some(l);
                "ok".to_string()
            }
            Err(e) => format!("{}: {e}", a.path.display()),
        }
    }

    fn close_log(&mut self) -> String {
        match self.log.take().map(|l| (l.path().to_path_buf(), l.close())) {
            None => "no control log open".to_string(),
            Some((_, Ok(_))) => "ok".to_string(),
            Some((path, Err(e))) => format!("{}: {e}", path.display()),
        }
    }

    fn run_command(&mut self, code: i32, arg: &str) -> String {
        self.events |= ev::MESSAGES;
        let solving = self.calib.solving();
        let msg = match code {
            cmd::CALIB_START | cmd::CALIB_CHECK | cmd::CALIB_STOP | cmd::CALIB_RESET if solving => "solving… please wait".to_string(),
            cmd::CALIB_CHECK if self.k_ok() => {
                self.calib_active = true;
                self.calib.start_check(self.k_base);
                self.calib_state = CalibState::Checking;
                self.plane_active = false;
                self.scan_on = false;
                self.msgs.calib = "checking the saved calibration — tilt the phone around the board".into();
                return self.msgs.calib.clone();
            }
            cmd::CALIB_START | cmd::CALIB_CHECK => {
                self.calib_active = true;
                self.calib.reset();
                self.calib_state = CalibState::Collecting;
                self.plane_active = false;
                self.scan_on = false;
                self.msgs.calib = "collecting views — move the board to varied angles".into();
                return self.msgs.calib.clone();
            }
            cmd::CALIB_STOP => {
                self.calib_active = false;
                self.calib_state = CalibState::Idle;
                format!("calibration paused ({} views)", self.calib.count())
            }
            cmd::CALIB_CAPTURE => {
                if solving || self.tracker.corners.len() < 4 {
                    "no board to capture".to_string()
                } else if self.calib.capture(&self.tracker.corners, &self.tracker.ids, self.last_wh) {
                    format!("captured {}/{}", self.calib.count(), self.calib.target)
                } else {
                    "view rejected (too few corners or a near-duplicate)".to_string()
                }
            }
            cmd::CALIB_RESET => {
                self.calib.reset();
                self.calib_active = false;
                self.calib_state = CalibState::Idle;
                "calibration reset".to_string()
            }
            cmd::PLANE_START => {
                self.plane_active = true;
                self.plane_cal.reset();
                self.calib_active = false;
                self.scan_on = false;
                self.msgs.plane = "sweep the laser across the board at varied tilts".into();
                return self.msgs.plane.clone();
            }
            cmd::PLANE_STOP => {
                self.plane_active = false;
                format!("plane calibration paused ({} lines)", self.plane_cal.n_lines())
            }
            cmd::PLANE_FORCE => {
                if !self.plane_active {
                    "start the laser-plane calibration first".to_string()
                } else if let Some(fit) = self.plane_cal.force() {
                    self.accept_plane(fit, true);
                    return self.msgs.plane.clone();
                } else {
                    "can't fit yet — collect a few more varied tilts".to_string()
                }
            }
            cmd::SCAN_START => {
                if self.plane.is_none() {
                    "calibrate the laser plane first".to_string()
                } else if self.usable_plane().is_none() {
                    "the laser plane was fitted with another camera calibration — calibrate it again".to_string()
                } else {
                    self.scan_on = true;
                    // between two passes the object and the board may have been set anew
                    self.imu.board_moves();
                    self.plane_active = false;
                    self.calib_active = false;
                    "scanning…".to_string()
                }
            }
            cmd::SCAN_STOP => {
                self.scan_on = false;
                let saved = self.checkpoint();
                format!("paused — {}{saved}", self.points_note())
            }
            cmd::CHECKPOINT => {
                self.scan_on = false;
                // a still asked for now never comes back: the camera is closing
                self.trigger.clear_pending();
                self.imu.flush_recording();
                let saved = self.checkpoint();
                format!("paused — {}{saved}", self.points_note())
            }
            cmd::CLOUD_CLEAR => {
                self.imu.board_moves();
                self.cloud.clear();
                self.clear_preview();
                self.cloud_unsaved = false;
                self.scan_on = false;
                "cloud cleared".to_string()
            }
            cmd::PHOTOS_OFF => {
                if self.photos.is_none() {
                    "photos are off".to_string()
                } else {
                    self.stop_photos_keep_session(arg)
                }
            }
            cmd::EXPORT_PLY => self.export_ply(arg),
            cmd::PHOTOS_START => self.open_photos(arg),
            cmd::PHOTOS_STOP => self.close_photos("stopped"),
            cmd::PHOTO_SNAP => {
                if self.photos.is_none() {
                    "start photos first".to_string()
                } else {
                    self.trigger.force();
                    "photo: next steady frame".to_string()
                }
            }
            cmd::PHOTO_ADD => self.add_still(arg),
            cmd::PHOTO_FAILED => {
                if self.photos.is_some() {
                    self.photo_failed(&format!("photo failed: {arg}"));
                }
                self.msgs.photos.clone()
            }
            cmd::FORGET_INTRINSICS => {
                self.close_photos("intrinsics reset");
                let _ = fs::remove_file(self.dir.join(config::INTRINSICS_FILE));
                self.source.forget();
                self.reload_calibrations();
                "intrinsics reset to the camera estimate".to_string()
            }
            cmd::FORGET_PLANE => {
                let _ = fs::remove_file(self.dir.join(config::PLANE_FILE));
                self.plane = None;
                self.scan_on = false;
                "laser plane cleared".to_string()
            }
            _ => format!("unknown command {code}"),
        };
        match code {
            cmd::CALIB_START..=cmd::CALIB_RESET | cmd::FORGET_INTRINSICS => self.msgs.calib = msg.clone(),
            cmd::PLANE_START..=cmd::PLANE_FORCE | cmd::FORGET_PLANE => self.msgs.plane = msg.clone(),
            cmd::PHOTOS_START..=cmd::PHOTO_FAILED | cmd::PHOTOS_OFF => self.msgs.photos = msg.clone(),
            _ => self.msgs.scan = msg.clone(),
        }
        msg
    }

    /// "N of M pts confirmed", for the status line.
    fn points_note(&self) -> String {
        format!("{} of {} pts confirmed", self.cloud.confirmed_len(), self.cloud.len())
    }

    fn export_ply(&self, path: &str) -> String {
        if self.cloud.confirmed_len() == 0 {
            return if self.cloud.is_empty() {
                "nothing to export yet".to_string()
            } else {
                format!("nothing confirmed to export yet ({} pts pending)", self.cloud.len())
            };
        }
        match self.write_scan_ply(Path::new(path)) {
            Ok(n) => format!("exported {n} pts -> {path}"),
            Err(e) => format!("export failed: {e}"),
        }
    }

    /// The cloud's confirmed points as a Z-up PLY over the board, through a
    /// temporary file so a reader never finds half of one.
    fn write_scan_ply(&self, path: &Path) -> std::io::Result<usize> {
        let tmp = path.with_extension("ply.tmp");
        let mut w = BufWriter::new(fs::File::create(&tmp)?);
        // Z up over the board: OpenCV's board +Z points away from the camera, so
        // in the board frame objects sit at -Z and viewers show them upside down
        let n = self.cloud.write_ply_in(&mut w, &FaceOutFrame::cornered(self.cfg.board.height_mm()))?;
        w.flush()?;
        drop(w);
        fs::rename(&tmp, path)?;
        Ok(n)
    }

    /// Write the cloud into the open session (`laser.ply` in the board frame,
    /// `scan.ply` Z up) when it has points the session lacks, so leaving the
    /// screen or a killed process loses nothing. Only confirmed points are
    /// written; the pending ones stay in memory, where later passes may
    /// still confirm them. Returns a note for the status line.
    fn checkpoint(&mut self) -> String {
        // the app may be leaving the screen: the frame log goes to disk too
        if let Some(Err(e)) = self.photos.as_mut().map(|s| s.flush_frames()) {
            log::warn!("{FRAMES_JSONL}: {e}");
        }
        if self.photos.is_none() || self.cloud.is_empty() {
            return String::new();
        }
        if self.cloud.confirmed_len() == 0 {
            return ", nothing confirmed to save yet".to_string();
        }
        if !self.cloud_unsaved {
            return ", saved".to_string();
        }
        match self.write_session_clouds() {
            Ok(_) => ", saved".to_string(),
            Err(e) => format!(", NOT saved: {e}"),
        }
    }

    /// Both session clouds; nothing while no point is confirmed (no file
    /// then rather than an empty one).
    fn write_session_clouds(&mut self) -> std::io::Result<usize> {
        let Some(s) = &self.photos else { return Ok(0) };
        if self.cloud.confirmed_len() == 0 {
            return Ok(0);
        }
        let n = s.write_laser(&self.cloud)?.unwrap_or(0);
        self.write_scan_ply(&s.dir().join(SESSION_SCAN_PLY))?;
        self.cloud_unsaved = false;
        Ok(n)
    }

    /// No more photos in the open session; it carries on with the scan alone.
    fn stop_photos_keep_session(&mut self, why: &str) -> String {
        for st in self.stills.drain(..) {
            let _ = fs::remove_file(&st.file);
        }
        self.photos_enabled = false;
        self.trigger.reset();
        self.photo_state = photo_state::NO_PHOTOS;
        self.events |= ev::MESSAGES;
        self.msgs.photos = format!("photos off ({why}) — the scan carries on and is kept");
        self.msgs.photos.clone()
    }

    // ── photo keyframes ──────────────────────────────────────────────────────

    fn open_photos(&mut self, arg: &str) -> String {
        let a: PhotosStartArg = match serde_json::from_str(arg) {
            Ok(a) => a,
            Err(e) => return format!("bad photo session request: {e}"),
        };
        self.close_photos("replaced");
        let vol = self.volume();
        let info = SessionInfo {
            session_id: a.session_id,
            started_utc: a.started_utc,
            camera_id: self.cfg.camera.id.clone(),
            board: self.cfg.board,
            // the cylinder inside the box this app scans in
            volume: Cylinder {
                height_mm: vol.height,
                radius_mm: 0.5 * vol.board_w.min(vol.board_h) + vol.margin,
                floor_mm: FLOOR_MM,
            },
            k: self.k_base,
            calibrated: self.k_file.is_some(),
            k_rms_px: self.k_file.as_ref().and_then(|f| f.rms_px),
            params: serde_json::json!({
                "source": "easyscanner",
                "capture": self.cfg.keyframes,
                // what decided which laser points went into laser.ply
                "gate": self.cfg.gate,
                "max_interpolation_ms": MAX_INTERP_GAP_NS as f64 * 1e-6,
            }),
        };
        match PhotoSession::open(a.dir, info) {
            Ok(s) => {
                let msg = format!(
                    "photos on -> {}{}{}",
                    s.dir().display(),
                    if a.photos { "" } else { " (scan only, no photos)" },
                    if self.k_file.is_none() { " (camera NOT calibrated)" } else { "" }
                );
                if a.fresh && !self.cloud_unsaved {
                    // another object: its markers are elsewhere, if it has any, and the board may be
                    self.imu.board_moves();
                    self.source.forget();
                    self.cloud.clear();
                    self.clear_preview();
                }
                // whatever the cloud holds now is not in this session yet
                self.cloud_unsaved = !self.cloud.is_empty();
                self.imu.start_recording(s.dir());
                self.photos = Some(s);
                self.photos_enabled = a.photos;
                self.photo_serial = a.serial;
                self.trigger.reset();
                self.stills.clear();
                msg
            }
            Err(e) => format!("photo session failed: {e}"),
        }
    }

    /// Close the photo session: stills still in flight are dropped, the laser
    /// cloud goes into `laser.ply`.
    fn close_photos(&mut self, why: &str) -> String {
        if self.photos.is_none() {
            return "photos are off".to_string();
        }
        // the scan belongs to its session: no session, no scanning
        self.scan_on = false;
        for st in self.stills.drain(..) {
            let _ = fs::remove_file(&st.file);
        }
        self.photo_state = photo_state::OFF;
        self.events |= ev::MESSAGES;
        let laser = if self.cloud.is_empty() {
            "no laser cloud: the session has no laser.ply".to_string()
        } else if self.cloud.confirmed_len() == 0 {
            format!("no laser cloud: none of {} pts confirmed, the session has no laser.ply", self.cloud.len())
        } else if !self.cloud_unsaved {
            format!("laser.ply + {SESSION_SCAN_PLY} {} pts", self.cloud.confirmed_len())
        } else {
            match self.write_session_clouds() {
                Ok(n) => format!("laser.ply + {SESSION_SCAN_PLY} {n} pts"),
                Err(e) => format!("the cloud was NOT written: {e}"),
            }
        };
        let mut s = self.photos.take().expect("checked above");
        // pending points are never written, so they do not count
        let empty = s.count() == 0 && self.cloud.confirmed_len() == 0;
        self.imu.stop_recording(!empty);
        if empty {
            // nothing taken: leave no session behind, nor its frame log
            s.discard_frames();
            remove_empty_session(&s.dir().join("photos"));
            self.msgs.photos = format!("photos {why}: nothing taken");
            return self.msgs.photos.clone();
        }
        if let Err(e) = s.flush_frames() {
            log::warn!("{FRAMES_JSONL}: {e}");
        }
        self.msgs.photos = format!("photos {why}: {} in {} | {laser}", s.count(), s.dir().display());
        self.msgs.photos.clone()
    }

    fn add_still(&mut self, arg: &str) -> String {
        let a: PhotoAddArg = match serde_json::from_str(arg) {
            Ok(a) => a,
            Err(e) => return format!("bad photo: {e}"),
        };
        if self.photos.as_ref().is_none_or(|s| !a.file.starts_with(s.dir())) {
            // came back after its session closed
            let _ = fs::remove_file(&a.file);
            if let Some(photos) = a.file.parent() {
                remove_empty_session(photos);
            }
            return "photo dropped: photos are off".to_string();
        }
        self.stills.push(Still { file: a.file, ts_ns: a.ts, wh: (a.w, a.h), frames_waited: 0 });
        self.resolve_stills();
        self.msgs.photos.clone()
    }

    /// A still failed: back off, and give up on the session when it keeps failing.
    fn photo_failed(&mut self, msg: &str) {
        self.trigger.failed(self.track.newest_ts().unwrap_or(0));
        self.msgs.photos = msg.to_string();
        self.events |= ev::MESSAGES;
        if self.trigger.failures() >= MAX_PHOTO_FAILURES {
            // the cause repeats (disk, camera): stop the photos, never the scan
            self.stop_photos_keep_session(&format!("{MAX_PHOTO_FAILURES} failed in a row: {msg}"));
        }
    }

    /// Whether a laser stripe was in view near `ts_ns`. Unknown — the
    /// detector is off — counts as yes: a stripe left in a "clean" photo is
    /// worse than an unneeded inpaint.
    fn laser_near(&self, ts_ns: i64) -> bool {
        !self.cfg.laser.enabled || self.stripe_seen.iter().any(|&t| (t - ts_ns).abs() <= LASER_NEAR_NS)
    }

    /// Pose every waiting still whose exposure the track now covers.
    fn resolve_stills(&mut self) {
        let mut i = 0;
        while i < self.stills.len() && self.photos.is_some() {
            let st = &mut self.stills[i];
            let res = match self.track.at(st.ts_ns, MAX_INTERP_GAP_NS) {
                Err(Miss::NotYet) if st.frames_waited < STILL_PATIENCE_FRAMES => {
                    st.frames_waited += 1;
                    i += 1;
                    continue;
                }
                Err(Miss::NotYet) => Err("its frame never arrived".to_string()),
                Err(Miss::NoPose) => Err("no board pose at its exposure".to_string()),
                Err(Miss::Evicted) => Err("it came back too late to be posed".to_string()),
                Ok(at) => Ok(at),
            };
            let st = self.stills.swap_remove(i);
            let laser_on = self.laser_near(st.ts_ns);
            let session = self.photos.as_mut().expect("checked by the loop");
            match res.and_then(|at| session.add(&st.file, st.ts_ns, st.wh, &at, laser_on).map(|name| (name, at))) {
                Ok((name, at)) => {
                    self.trigger.taken(st.ts_ns, at.pose);
                    let how = if at.interpolated_gap_ns == 0 {
                        String::new()
                    } else {
                        format!(", pose interpolated over {:.0} ms", at.interpolated_gap_ns as f64 * 1e-6)
                    };
                    self.msgs.photos = format!("photo {} {name} {}x{}{how}", session.count(), st.wh.0, st.wh.1);
                    self.events |= ev::MESSAGES;
                }
                Err(e) => {
                    let _ = fs::remove_file(&st.file);
                    self.photo_failed(&format!("photo dropped: {e}"));
                }
            }
        }
    }

    fn photos_step(&mut self) {
        if self.photos.is_none() {
            self.photo_state = photo_state::OFF;
            return;
        }
        if !self.photos_enabled {
            self.photo_state = photo_state::NO_PHOTOS;
            return;
        }
        self.resolve_stills();
        self.photo_state = match self.trigger.check(&self.cfg.keyframes, &self.track) {
            Due::Now => {
                self.events |= ev::PHOTO_DUE;
                photo_state::IN_FLIGHT
            }
            Due::No if self.trigger.pending() => photo_state::IN_FLIGHT,
            Due::No => photo_state::WAITING,
            Due::Hold(Hold::NoBoard) => photo_state::HOLD_NO_BOARD,
            Due::Hold(Hold::PoseRms) => photo_state::HOLD_POSE_RMS,
            Due::Hold(Hold::FewCorners) => photo_state::HOLD_FEW_CORNERS,
            Due::Hold(Hold::Settling) => photo_state::HOLD_SETTLING,
            Due::Hold(Hold::Moving) => photo_state::HOLD_MOVING,
        };
    }

    /// Status lines for the HUD, as JSON.
    pub fn messages(&self) -> String {
        let intr = match &self.k_file {
            Some(f) => format!(
                "calibrated {}x{}{}",
                f.width,
                f.height,
                f.rms_px.map(|r| format!(" rms {r:.2}px")).unwrap_or_default()
            ),
            None if self.cfg.camera.guess.is_some() => "camera estimate (uncalibrated)".to_string(),
            None => "DEFAULT guess (uncalibrated)".to_string(),
        };
        let focus_note = match (&self.k_file, self.cfg.camera.focus_diopters) {
            (Some(f), cur) if f.focus_diopters.is_some() && (f.focus_diopters.unwrap() - cur.unwrap_or(f64::NAN)).abs() > 0.05 => {
                " — focus differs from calibration".to_string()
            }
            (Some(_), None) => " — autofocus on, K may drift".to_string(),
            _ => String::new(),
        };
        serde_json::json!({
            "calib": self.msgs.calib,
            "plane": self.msgs.plane,
            "scan": self.msgs.scan,
            "photos": self.msgs.photos,
            "imu": self.imu.message(),
            "intrinsics": format!("{intr}{focus_note}"),
            "k_focus": self.k_file.as_ref().and_then(|f| f.focus_diopters),
            "plane_file": match (self.plane, self.usable_plane()) {
                (None, _) => "no laser plane",
                (Some(_), None) => "laser plane fitted with another camera calibration",
                (Some(_), Some(_)) => "laser plane loaded",
            },
        })
        .to_string()
    }
}

/// Remove a photo session's `photos/` and the session directory itself when
/// nothing but unposed stills (`.pending_*`) is left in them. Directories with
/// anything else in them stay.
fn remove_empty_session(photos: &Path) {
    if let Ok(entries) = fs::read_dir(photos) {
        for e in entries.flatten() {
            if e.file_name().to_string_lossy().starts_with(".pending_") {
                let _ = fs::remove_file(e.path());
            }
        }
    }
    if fs::remove_dir(photos).is_ok()
        && let Some(dir) = photos.parent()
    {
        let _ = fs::remove_dir(dir);
    }
}

/// A frame whose planes hold its geometry: the luma plane is handed to OpenCV
/// in place, so a short one would be read past its end.
fn check_frame(f: &YuvFrame) -> Result<(), String> {
    let (w, h) = (f.width, f.height);
    let (ys, uvs, ps) = (f.y_stride, f.uv_stride, f.uv_pixel_stride);
    if w < 16 || h < 16 || i32::try_from(w).is_err() || i32::try_from(h).is_err() || ys < w || ps == 0 {
        return Err(format!("bad frame geometry {w}x{h} stride {ys} ps {ps}"));
    }
    let y_need = (h - 1).checked_mul(ys).and_then(|n| n.checked_add(w));
    let uv_need = (h / 2 - 1).checked_mul(uvs).and_then(|n| n.checked_add((w / 2 - 1).checked_mul(ps)?.checked_add(1)?));
    let holds = |plane: &[u8], need: Option<usize>| need.is_some_and(|n| plane.len() >= n);
    if !holds(f.y, y_need) || !holds(f.u, uv_need) || !holds(f.v, uv_need) {
        return Err("image planes smaller than their geometry".into());
    }
    Ok(())
}

/// the desktop prototype's fallback when nothing better is known: f = 1500 at 1920x1080.
fn default_guess() -> Intrinsics {
    Intrinsics { fx: 1500.0, fy: 1500.0, cx: 960.0, cy: 540.0, dist: [0.0; 5], width: 1920.0, height: 1080.0 }
}
