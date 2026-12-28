//! Watches the engine scan and fits its frames to each other ([`crate::adjust`]),
//! on a PC only: the engine is the phone's, and nothing in it changes.
//!
//! What a fit needs of a frame is in the result the engine gives of it: the
//! pose, the board's corners and the laser points it kept. [`Refiner`] is
//! given that, the frame (for the colours) and the IMU samples the engine
//! got, and keeps a [`Shot`] of every frame that went into the engine's
//! cloud. From those it makes a cloud of its own:
//!
//! - [`When::Live`]: while the scan runs, over and over on threads of its
//!   own, each fit going on from the last; the preview follows it;
//! - at the end of a scan (and at an export), from the start and to the end,
//!   whatever was fitted on the way: the same capture gives the same file.
//!
//! It writes beside the engine's own files, never over them, and only where
//! the engine wrote a scan itself, or where frames without the board are in it
//! ([`crate::boardless`]); at a pause on a thread of its own, so the stream
//! goes on:
//!
//! ```text
//! scan_adjusted.ply        the frames fitted, the laser plane as calibrated
//! scan_adjusted_laser.ply  the same with the laser plane fitted too, where
//!                          the part faces enough ways to tell
//! adjust.json              what each fit did, and how far pieces of the scan
//!                          it never saw lie from it
//! ```

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

use easyscanner_engine::{FrameMeta, PhotosStartArg, YuvFrame, cmd, ev, h, layer, photo_state};
use easyscanner_track::board::Shape;
use scan_algo::cloud::PointCloud;
use scan_algo::config::{self, Config};
use scan_algo::geom::{FaceOutFrame, Intrinsics, Pose, V3, add, mat_mul, mat_vec, ray_plane, rodrigues, scale, sub, transpose};
use scan_algo::imu::{BoardObs, Inertial};
use scan_algo::voxel::LEVELS;
use serde_json::{Value, json};

use crate::adjust::{self, Corner, Fit, Options, Shot, StripePoint};

pub const ADJUSTED_PLY: &str = "scan_adjusted.ply";
pub const ADJUSTED_LASER_PLY: &str = "scan_adjusted_laser.ply";
pub const ADJUST_JSON: &str = "adjust.json";

/// When the frames are fitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum When {
    #[default]
    Off,
    /// Once the scan is over.
    End,
    /// While it runs, and once more when it is over.
    Live,
}

impl When {
    pub fn named(s: &str) -> Option<When> {
        match s {
            "off" => Some(When::Off),
            "end" => Some(When::End),
            "live" => Some(When::Live),
            _ => None,
        }
    }
}

/// Frames before the first fit on the way, and new ones before the next.
const FIRST_FIT: usize = 60;
const NEXT_FIT: usize = 15;
/// A frame waits this long for the gyroscope's samples around it.
const GYRO_WAIT_NS: i64 = 500_000_000;
/// Frames further apart than this are not asked how the camera turned between.
const TURN_NS: i64 = 100_000_000;
/// The engine's own cloud of a session: where there is none, none is fitted.
const SCAN_PLY: &str = "scan.ply";
/// Preview dots, as the engine's.
const PREVIEW_POINTS: usize = 4000;
/// The engine carves by the same rules (`engine.rs`): every so many frames,
/// with a pose this good, what lies this far in front of the surface.
const CARVE_FRAMES: usize = 5;
const CARVE_MAX_SIGMA_MM: f64 = 1.2;
const CARVE_MARGIN_MM: f64 = 2.5;
/// The consensus cuts space at whole multiples of its voxel (3 mm) from the
/// board, and a level face right on a cut is split between two voxels that
/// each see half of it: 17 to 20 % of its points stayed unconfirmed at 21 mm
/// over the board, 1 % at 20 and 22. This far off (mm) no whole millimetre is
/// on a cut.
const OFF_THE_CUTS: V3 = [0.0, 0.0, 0.5];
/// A pixel is a corner of the board when the pose puts one this near (of a square).
const CORNER_REACH: f64 = 0.25;

/// The confirmed points' preview, by level, as `Engine::cloud_preview` gives it.
type Levels = [Vec<[f32; 3]>; LEVELS];

struct Fitted {
    fit: Fit,
    levels: Levels,
    confirmed: usize,
}

/// A shot waiting for the gyroscope: its time and the one's before it, on
/// the clock [`Inertial`] takes.
struct Waiting {
    shot: Shot,
    t: i64,
    before: Option<i64>,
}

/// A session's files being written on a thread of their own.
struct Saving {
    dir: PathBuf,
    shots: usize,
    work: JoinHandle<Result<String, String>>,
}

pub struct Refiner {
    /// Fit on the way too.
    live: bool,
    /// The engine's folder: its calibrations.
    dir: PathBuf,
    cfg: Config,
    /// The camera model and the laser plane as the engine has them now.
    k: Option<Intrinsics>,
    plane: Option<(V3, f64)>,
    imu: Inertial,
    meta: FrameMeta,
    size: (usize, usize),
    shots: Vec<Arc<Shot>>,
    waiting: VecDeque<Waiting>,
    last_t: Option<i64>,
    /// Raw points the engine's cloud held after the last frame.
    cloud_raw: usize,
    /// Half the machine: the decoder and the engine have a frame to keep up with.
    pool: Arc<rayon::ThreadPool>,
    job: Option<JoinHandle<Fitted>>,
    fitted: Option<Arc<Fitted>>,
    /// How many shots the last fit had, and how many times the preview changed.
    fitted_shots: usize,
    serial: u64,
    /// The print's real shape, when [`crate::boardless`] has found it.
    print: Option<Arc<Shape>>,
    /// Frames the engine had no pose for may be among the shots ([`crate::boardless`]): it is a scan whether the engine has one
    /// or not.
    own: bool,
    /// The engine's open session.
    session: Option<PathBuf>,
    saving: Option<Saving>,
    /// The session whose files are written last, and how many shots they hold.
    saved: Option<(PathBuf, usize)>,
    pub notes: Vec<String>,
}

impl Refiner {
    /// For an engine whose folder is `dir`, configured with `config`; `None`
    /// when nothing is to be fitted.
    pub fn new(when: When, dir: &Path, config: &Value) -> Result<Option<Refiner>, String> {
        if when == When::Off {
            return Ok(None);
        }
        // the gyroscope's calibration is this one's own copy: two may not write one file
        let own = dir.join("adjust");
        fs::create_dir_all(&own).map_err(|e| format!("{}: {e}", own.display()))?;
        let name = scan_algo::imu::IMU_CALIB_FILE;
        if dir.join(name).exists() {
            fs::copy(dir.join(name), own.join(name)).map_err(|e| format!("{name}: {e}"))?;
        }
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).max(1);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| format!("adjust: {e}"))?;
        let mut r = Refiner {
            live: when == When::Live,
            dir: dir.to_path_buf(),
            cfg: Config::default(),
            k: None,
            plane: None,
            imu: Inertial::new(),
            meta: FrameMeta::default(),
            size: (0, 0),
            shots: Vec::new(),
            waiting: VecDeque::new(),
            last_t: None,
            cloud_raw: 0,
            pool: Arc::new(pool),
            job: None,
            fitted: None,
            fitted_shots: 0,
            serial: 0,
            print: None,
            own: false,
            session: None,
            saving: None,
            saved: None,
            notes: Vec::new(),
        };
        // a phone that leads configures the engine later: until then there is no camera to load for
        if config.as_object().is_some_and(|c| !c.is_empty()) {
            r.configure(config);
        }
        Ok(Some(r))
    }

    /// What the engine's configuration must say for a fit: the board's
    /// corners are read from the layer the overlay is drawn from.
    pub fn needs(config: &mut Value) {
        if let Some(c) = config.as_object_mut()
            && let Some(d) = c.entry("draw").or_insert_with(|| json!({})).as_object_mut()
        {
            d.insert("corners".into(), json!(true));
        }
    }

    /// The configuration the engine was given.
    pub fn configure(&mut self, config: &Value) {
        match serde_json::from_value::<Config>(config.clone()) {
            Ok(c) => {
                self.imu.configure(&self.dir.join("adjust"), &c.camera.id, &c.camera.timestamp_source, &c.imu);
                if c.camera.id != self.cfg.camera.id {
                    self.meta = FrameMeta::default();
                }
                self.cfg = c;
                self.reload();
            }
            Err(e) => self.note(format!("the configuration: {e}")),
        }
    }

    /// Said once, however often it comes up.
    fn note(&mut self, s: String) {
        let s = format!("adjust: {s}");
        if self.notes.len() < 32 && !self.notes.contains(&s) {
            self.notes.push(s);
        }
    }

    /// The calibrations from the engine's folder, as it loads them itself.
    fn reload(&mut self) {
        let id = &self.cfg.camera.id;
        self.k = config::load_intrinsics(&self.dir, id).map(|f| f.intrinsics()).or(self.cfg.camera.guess.map(Into::into));
        self.plane = config::load_plane(&self.dir, id).map(|p| (p.n, p.d));
    }

    pub fn imu(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        self.imu.push(kind, ts, xyz);
    }

    /// The board's corners are where `print` has them: of the frames to come.
    pub fn print(&mut self, print: Option<&Arc<Shape>>) {
        self.print = print.cloned();
    }

    /// A frame the engine processed: `out` is its whole result.
    pub fn frame(&mut self, f: &YuvFrame, ts_ns: i64, given: &FrameMeta, out: &[f32]) {
        let Some(head) = out.get(..h::LEN) else { return };
        if self.size != (f.width, f.height) {
            (self.size, self.meta) = ((f.width, f.height), FrameMeta::default());
        }
        // as the engine: a frame given nothing takes the last one's
        if !given.is_empty() {
            self.meta = *given;
        }
        let num = |i: usize| head[i] as f64;
        let events = head[h::EVENTS] as u32;
        if events & (ev::INTRINSICS_SAVED | ev::PLANE_SAVED) != 0 {
            let before = self.plane;
            self.reload();
            if events & ev::PLANE_SAVED != 0 && self.plane == before {
                // the engine has a new plane in memory that its file does not hold
                self.plane = None;
                self.note("the laser plane just calibrated is not in the engine's folder: the scan is not fitted".into());
            }
        }
        if head[h::PHOTO_STATE] as f64 == photo_state::OFF {
            // the engine closed its session by itself: a calibration made anew, another board
            if let Some(said) = self.close() {
                self.notes.push(said);
            }
        }
        let points = |kind: f32| layer_points(out, kind);
        let detected = head[h::DETECTED] == 1.0;
        let from_board = detected && head[h::POSE_FROM_MARKERS] != 1.0;
        let corners = points(layer::CORNERS);
        let mid = 0.5 * (f.height as f64 - 1.0);
        let y_ref = if from_board && corners.len() >= 4 { corners.iter().map(|c| c[1] as f64).sum::<f64>() / corners.len() as f64 } else { mid };
        let mid_exposure = self.meta.row_time_ns(ts_ns, y_ref, f.height);
        let t = self.imu.frame_time(ts_ns, mid_exposure);
        let pose = detected.then(|| pose_of(head));
        let b = self.cfg.board;
        let obs = pose.filter(|_| from_board).map(|p| BoardObs {
            r: p.r,
            reproj_rms: num(h::REPROJ_RMS),
            corners: corners.len(),
            board_corners: ((b.squares_x - 1).max(0) * (b.squares_y - 1).max(0)) as usize,
            margin: Some(num(h::POSE_MARGIN)).filter(|m| m.is_finite()),
        });
        self.imu.observe(t, obs.as_ref());

        let kept = if head[h::SCAN_ON] == 1.0 && head[h::GATE_REASON] == 0.0 { points(layer::LASER_IN) } else { Vec::new() };
        let raw = num(h::CLOUD_RAW).max(0.0) as usize;
        // the engine's cloud holds less than before this frame's points: it was emptied
        // the count comes as an f32: whole up to 2^24, then in steps of 2, 4, …
        let step = raw >> 23;
        if raw + step < self.cloud_raw || (raw + step < self.cloud_raw + kept.len() && head[h::CLOUD_FULL] != 1.0) {
            self.clear();
        }
        self.cloud_raw = raw;
        let k = if kept.is_empty() { None } else { self.camera(head, f.width, f.height) };
        if !kept.is_empty() && self.plane.is_none() {
            self.note("no laser plane in the engine's folder: the scan is not fitted".into());
        }
        if let (Some(k), Some(pose), Some(plane)) = (k, pose, self.plane) {
            let row = |y: f64| (self.meta.row_start_s(y, f.height) - self.meta.row_start_s(y_ref, f.height)) as f32;
            let shot = Shot {
                ts_ns,
                t_ns: mid_exposure.unwrap_or(ts_ns),
                pose,
                f: 0.5 * (k.fx + k.fy),
                corners: if from_board { matched(&k, &pose, &corners, &self.cfg, self.print.as_deref(), row) } else { Vec::new() },
                sigma_mm: Some(num(h::POSE_SIGMA_MM)).filter(|s| s.is_finite()),
                omega: None,
                turn: None,
                plane,
                points: kept
                    .iter()
                    .filter_map(|p| {
                        let x = ray_plane(k.ray(p[0] as f64, p[1] as f64), plane.0, plane.1)?;
                        let (u, v) = (p[0].round().max(0.0) as usize, p[1].round().max(0.0) as usize);
                        Some(StripePoint { x: x.map(|c| c as f32), dt_s: row(p[1] as f64), rgb: f.rgb_at(u.min(f.width - 1), v.min(f.height - 1)) })
                    })
                    .collect(),
            };
            if from_board && shot.corners.len() < 4 && self.shots.is_empty() && self.waiting.is_empty() {
                self.note("the engine's results hold no board corners (draw.corners is off?): the frames cannot be fitted to the board".into());
            }
            self.own |= self.print.is_some();
            self.waiting.push_back(Waiting { shot, t, before: self.last_t.replace(t) });
        }
        self.settle(Some(t));
        self.follow();
    }

    /// The camera model the engine used for this frame: its numbers are in the
    /// result, the lens's distortion in the file or the configuration.
    fn camera(&mut self, head: &[f32], w: usize, hgt: usize) -> Option<Intrinsics> {
        let [fx, fy, cx, cy] = [h::FX, h::FY, h::CX, h::CY].map(|i| head[i] as f64);
        let Some(k) = self.k else {
            // neither a calibration nor an estimate: the engine's own guess, a lens without distortion
            return Some(Intrinsics { fx, fy, cx, cy, dist: [0.0; 5], width: w as f64, height: hgt as f64 });
        };
        let k = k.for_frame(w as u32, hgt as u32);
        let same = [(k.fx, fx), (k.fy, fy), (k.cx, cx), (k.cy, cy)].iter().all(|(a, b)| (a - b).abs() < 0.05);
        if !same {
            self.note("the engine's camera calibration is not the one in its folder: frames are left out of the fit".into());
        }
        same.then_some(k)
    }

    /// The shots whose turns the gyroscope can tell by now join the others;
    /// without `now`, all do.
    fn settle(&mut self, now: Option<i64>) {
        while let Some(w) = self.waiting.front_mut() {
            let half = self.meta.skew().map_or(0, |s| s / 2).max(5_000_000);
            w.shot.omega = w.shot.omega.or_else(|| self.imu.angular_velocity(w.t, half));
            let near = w.before.filter(|b| (1..=TURN_NS).contains(&(w.t - b)));
            if let (None, Some(b)) = (&w.shot.turn, near) {
                let dt = w.t - b;
                w.shot.turn = self.imu.angular_velocity(b + dt / 2, dt / 2).map(|o| rodrigues(scale(o, dt as f64 * 1e-9)));
            }
            let known = w.shot.omega.is_some() && (near.is_none() || w.shot.turn.is_some());
            if !known && now.is_some_and(|n| (0..GYRO_WAIT_NS).contains(&(n - w.t))) {
                return;
            }
            let w = self.waiting.pop_front().expect("just seen");
            self.shots.push(Arc::new(w.shot));
        }
    }

    fn clear(&mut self) {
        self.shots.clear();
        self.waiting.clear();
        self.own = false;
        self.last_t = None;
        // a fit under way is of the old scan: left to finish, its answer dropped
        self.job = None;
        self.fitted = None;
        self.fitted_shots = 0;
        self.saved = None;
    }

    /// The board was moved some time after the frame at `since`, and nobody knows when: the frames after it are left out. What
    /// that means for the scan, for the user.
    pub fn doubt(&mut self, since: i64) -> Option<String> {
        let before = self.shots.len() + self.waiting.len();
        // by their order: a camera's clock may have begun anew since the first of them
        if let Some(i) = self.waiting.iter().rposition(|w| w.shot.ts_ns <= since) {
            self.waiting.truncate(i + 1);
        } else {
            self.waiting.clear();
            self.shots.truncate(self.shots.iter().rposition(|s| s.ts_ns <= since).map_or(0, |i| i + 1));
        }
        let left = self.shots.len() + self.waiting.len();
        if left == before {
            return None;
        }
        // the next frame's turn would be told from one that is here no more
        self.last_t = None;
        // a fit of theirs goes no further
        (self.job, self.fitted, self.fitted_shots) = (None, None, 0);
        let closed = self.session.is_none() && self.saved.as_ref().is_some_and(|s| s.1 == before);
        let what = format!("adjust: the board was moved: the {} frames since it was last seen in its place", before - left);
        if closed {
            // its files stay as they are, and it is written all the same: the next scan begins without it
            self.saved = self.saved.take().map(|s| (s.0, left));
            return Some(format!("{what} may be wrong, and the files of the scan just closed hold them"));
        }
        // no file written so far holds the frames there are now
        let paused = self.session.is_some() && self.session.as_ref() == self.saving.as_ref().map(|s| &s.dir).or(self.saved.as_ref().map(|s| &s.0));
        self.saved = None;
        if let Some(s) = &mut self.saving {
            s.shots = usize::MAX;
        }
        let few = if left < 2 && paused { ": what was written at a pause still holds them" } else { "" };
        Some(format!("{what} are left out of the scan, {left} are kept{few}"))
    }

    /// On the way: takes a finished fit up, begins the next.
    fn follow(&mut self) {
        if !self.live {
            return;
        }
        if self.job.as_ref().is_some_and(|j| j.is_finished()) {
            match self.job.take().expect("just seen").join() {
                Ok(f) => {
                    self.fitted = Some(Arc::new(f));
                    self.serial += 1;
                }
                Err(_) => {
                    // the preview is the engine's again
                    (self.live, self.fitted) = (false, None);
                    return self.note("a fit on the way failed: none until the scan is over".into());
                }
            }
        }
        let next = if self.fitted.is_some() { self.fitted_shots + NEXT_FIT } else { FIRST_FIT };
        if self.job.is_none() && self.shots.len() >= next {
            self.fitted_shots = self.shots.len();
            let (shots, warm, cfg, pool) = (self.shots.clone(), self.fitted.clone(), self.cfg.clone(), self.pool.clone());
            let work = move || {
                pool.install(|| {
                    let fit = adjust::fit(&shots, warm.as_ref().map(|w| &w.fit), &Options::default());
                    let cloud = Cloud::of(&shots, &fit, &cfg);
                    Fitted { levels: cloud.preview(), confirmed: cloud.points.confirmed_len(), fit }
                })
            };
            self.job = std::thread::Builder::new().name("adjust".into()).spawn(work).ok();
        }
    }

    /// How many points of the fitted cloud are confirmed, where there is a fit on the way.
    pub fn confirmed(&self) -> Option<usize> {
        self.fitted.as_ref().map(|f| f.confirmed)
    }

    /// The fitted scan's preview and how many times it has changed; `None`
    /// before the first fit of a scan.
    pub fn preview(&self) -> Option<(u64, &[Vec<[f32; 3]>])> {
        self.fitted.as_ref().map(|f| (self.serial, &f.levels[..]))
    }

    /// How the last fit on the way went, for a program that watches.
    pub fn status(&self) -> Value {
        match &self.fitted {
            None => json!({"frames": self.shots.len() + self.waiting.len()}),
            Some(f) => json!({"frames": self.shots.len() + self.waiting.len(), "confirmed": f.confirmed, "fit": f.fit.report}),
        }
    }

    /// A command the engine ran, as it was given it: at the end of a scan and
    /// at an export the fitted cloud is written beside the engine's. What was
    /// done, for the user.
    pub fn after(&mut self, code: i32, arg: &str, answer: &str) -> Option<String> {
        match code {
            cmd::PHOTOS_START if answer.starts_with("photos on") => {
                // the engine closed the one before it, if it was open
                let said = self.close();
                let a = serde_json::from_str::<PhotosStartArg>(arg).ok();
                let written = self.saved.as_ref().is_some_and(|s| s.1 == self.shots.len());
                if self.own && written && a.as_ref().is_some_and(|a| a.fresh) {
                    // the engine may keep points it never confirmed, and so never wrote: the scan they are of is written here
                    self.clear();
                    self.cloud_raw = 0;
                }
                self.session = a.map(|a| a.dir);
                said
            }
            cmd::CLOUD_CLEAR => {
                self.clear();
                self.cloud_raw = 0;
                None
            }
            cmd::FORGET_INTRINSICS | cmd::FORGET_PLANE => {
                let said = if code == cmd::FORGET_INTRINSICS { self.close() } else { None };
                self.reload();
                said
            }
            // the scan may go on at once, and the frames do not wait
            cmd::SCAN_STOP | cmd::CHECKPOINT => {
                let dir = self.session.clone()?;
                self.save(dir);
                self.saving.as_ref().map(|s| format!("adjusting {} frames", s.shots))
            }
            cmd::PHOTOS_STOP => self.close(),
            cmd::EXPORT_PLY if answer.starts_with("exported") || self.own => {
                self.settle(None);
                let path = Path::new(arg);
                let names = exported(path);
                let dir = path.parent()?;
                Some(self.pool.install(|| write(&self.shots, &self.cfg, dir, &names)).unwrap_or_else(|e| e))
            }
            _ => None,
        }
    }

    /// The engine's session is over: its files written, all of them, before
    /// anything else happens. What was done.
    pub fn close(&mut self) -> Option<String> {
        let dir = self.session.take()?;
        self.save(dir.clone());
        let said = self.finish();
        if !self.own || self.shots.len() < 2 || self.saved.as_ref().is_some_and(|s| s.0 == dir && s.1 == self.shots.len()) {
            return said;
        }
        // the engine has nothing of its own to keep, and removes the session's folder: that may have come between
        self.save(dir);
        self.finish()
    }

    #[cfg(test)]
    pub(crate) fn times(&self) -> Vec<i64> {
        self.shots.iter().map(|s| s.ts_ns).chain(self.waiting.iter().map(|w| w.shot.ts_ns)).collect()
    }

    /// It holds no frame.
    pub fn is_empty(&self) -> bool {
        self.shots.is_empty() && self.waiting.is_empty()
    }

    /// Begins to write the session's files, unless they hold these shots already.
    fn save(&mut self, dir: PathBuf) {
        self.settle(None);
        let done = |s: &Option<(PathBuf, usize)>, n: usize| s.as_ref().is_some_and(|s| s.0 == dir && s.1 == n);
        if self.saving.as_ref().is_some_and(|s| s.dir == dir && s.shots == self.shots.len()) || done(&self.saved, self.shots.len()) {
            return;
        }
        // two never write one folder
        if let Some(said) = self.finish() {
            self.notes.push(said);
        }
        // nothing confirmed, or nothing scanned into it yet: the engine wrote none, and may remove the folder
        if !(dir.join(SCAN_PLY).is_file() || self.own) || self.shots.len() < 2 {
            return;
        }
        let (shots, cfg, pool, to) = (self.shots.clone(), self.cfg.clone(), self.pool.clone(), dir.clone());
        let n = shots.len();
        let names = [ADJUSTED_PLY, ADJUSTED_LASER_PLY, ADJUST_JSON].map(String::from);
        match std::thread::Builder::new().name("adjust-save".into()).spawn(move || pool.install(|| write(&shots, &cfg, &to, &names))) {
            Ok(work) => self.saving = Some(Saving { dir, shots: n, work }),
            Err(e) => self.note(format!("no thread to write the files: {e}")),
        }
    }

    /// Waits for the files being written; what was done, or what went wrong
    /// (then they are written anew the next time).
    fn finish(&mut self) -> Option<String> {
        let s = self.saving.take()?;
        Some(match s.work.join() {
            Ok(Ok(said)) => {
                self.saved = Some((s.dir, s.shots));
                said
            }
            Ok(Err(e)) => e,
            Err(_) => "the fit failed: the adjusted cloud was NOT written".into(),
        })
    }
}

/// The names of the fitted clouds and of their report beside an export of the engine's. A second export of one name is
/// `scan.ply-2`: its files are its own too.
pub(crate) fn exported(path: &Path) -> [String; 3] {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let stem = name.strip_suffix(".ply").unwrap_or(&name);
    [format!("{stem}_adjusted.ply"), format!("{stem}_adjusted_laser.ply"), format!("{stem}_adjust.json")]
}

/// The scan fitted from the start, with the laser plane as it is and fitted
/// too, into `dir`.
fn write(shots: &[Arc<Shot>], cfg: &Config, dir: &Path, [ply, laser_ply, report]: &[String; 3]) -> Result<String, String> {
    if shots.len() < 2 {
        return Err("nothing to adjust".into());
    }
    let failed = |e: std::io::Error| format!("the adjusted cloud was NOT written: {e}");
    fs::create_dir_all(dir).map_err(failed)?;
    let mut said = json!({"schema": "easyscanner.adjust.v1"});
    let mut line = String::new();
    for (name, key, laser_plane) in [(ply, "adjusted", false), (laser_ply, "adjusted_laser", true)] {
        let o = Options { laser_plane };
        let fit = adjust::fit(shots, None, &o);
        let r = &fit.report;
        // a file of an earlier, shorter scan would pass for this one's
        let stale = || match fs::remove_file(dir.join(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(failed(e)),
            _ => Ok(()),
        };
        if laser_plane && fit.plane.is_none() {
            stale()?;
            let why = if shots.windows(2).any(|w| w[0].plane != w[1].plane) {
                "the laser plane was calibrated anew during the scan"
            } else {
                "the part does not face enough ways to fit the laser plane"
            };
            said[key] = json!({"not_done": why, "facing": r.facing, "needed": adjust::MIN_FACING});
            continue;
        }
        let cloud = Cloud::of(shots, &fit, cfg);
        if cloud.points.confirmed_len() == 0 {
            stale()?;
            said[key] = json!({"not_done": "no point confirmed", "fit": r});
            continue;
        }
        let n = cloud.write(&dir.join(name), cfg).map_err(failed)?;
        let mm = |v: Option<f64>| v.map_or("-".into(), |v| format!("{v:.2}"));
        if line.is_empty() {
            line = format!(
                "adjusted {} frames in {:.1} s: visits {} -> {} mm apart",
                r.frames,
                r.ms * 1e-3,
                mm(r.visits_apart_before_mm),
                mm(r.visits_apart_after_mm)
            );
        } else if let Some((deg, by)) = r.laser_plane_moved {
            line += &format!("; laser plane fitted too: {deg:.2} deg, {by:.2} mm");
        }
        line += &format!(", {n} pts -> {name}");
        let held = adjust::held_out(shots, &o);
        said[key] = json!({
            "file": name, "points": n, "fit": r,
            "held_out_before_mm": held.map(|h| h.0), "held_out_after_mm": held.map(|h| h.1),
        });
    }
    let text = serde_json::to_string_pretty(&said).map_err(|e| e.to_string())?;
    fs::write(dir.join(report), text).map_err(|e| format!("{report}: {e}"))?;
    Ok(if line.is_empty() { "nothing confirmed to adjust".into() } else { line })
}

/// A cloud of fitted frames, under the engine's own rules of consensus. It
/// is kept [`OFF_THE_CUTS`] from where it is.
struct Cloud {
    points: PointCloud,
}

impl Cloud {
    fn of(shots: &[Arc<Shot>], fit: &Fit, cfg: &Config) -> Cloud {
        let mut points = PointCloud::new(cfg.max_cloud_points);
        points.configure_voxels(cfg.voxel);
        points.clear(); // a voxel size other than the default takes effect on an empty grid
        for (i, s) in shots.iter().enumerate() {
            let pose = &fit.poses[i];
            let pose = &Pose { r: pose.r, t: sub(pose.t, mat_vec(&pose.r, OFF_THE_CUTS)) };
            let cam = pose.camera_position();
            let placed: Vec<V3> = fit.place(i, s).map(|p| add(p, OFF_THE_CUTS)).collect();
            for (p, q) in placed.iter().zip(&s.points) {
                points.push(*p, q.rgb, i as u64, cam);
            }
            if let Some(sigma) = s.sigma_mm.filter(|&m| m <= CARVE_MAX_SIGMA_MM && cfg.gate.enabled && i % CARVE_FRAMES == 0) {
                let seen: Vec<V3> = placed.iter().map(|p| pose.to_cam(*p)).collect();
                points.carve(pose, &seen, CARVE_MARGIN_MM.max(2.0 * sigma));
            }
        }
        Cloud { points }
    }

    fn preview(&self) -> Levels {
        let mut l = Levels::default();
        self.points.sample(PREVIEW_POINTS, &mut l);
        l.iter_mut().flatten().for_each(|p| *p = [0, 1, 2].map(|a| p[a] - OFF_THE_CUTS[a] as f32));
        l
    }

    /// The confirmed points, Z up over the board as the engine's `scan.ply`;
    /// a reader never finds half a file.
    fn write(&self, path: &Path, cfg: &Config) -> std::io::Result<usize> {
        let tmp = path.with_extension("ply.tmp");
        let mut w = BufWriter::new(File::create(&tmp)?);
        let frame = FaceOutFrame { origin: add(FaceOutFrame::cornered(cfg.board.height_mm()).origin, OFF_THE_CUTS) };
        let n = self.points.write_ply_in(&mut w, &frame)?;
        w.flush()?;
        drop(w);
        fs::rename(&tmp, path)?;
        Ok(n)
    }
}

/// The points of a result's layer of `kind` (`[kind, stride, count, data…]`).
pub(crate) fn layer_points(out: &[f32], kind: f32) -> Vec<[f32; 2]> {
    let mut at = h::LEN;
    while let Some(&[k, stride, count]) = out.get(at..at + 3).and_then(|s| s.first_chunk::<3>()) {
        let n = stride as usize * count as usize;
        let Some(data) = out.get(at + 3..at + 3 + n) else { break };
        if k == kind && stride == 2.0 {
            return data.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        }
        at += 3 + n;
    }
    Vec::new()
}

/// The board → camera pose a result's header gives: the camera's place and
/// its roll, pitch and yaw in the board's frame.
pub(crate) fn pose_of(head: &[f32]) -> Pose {
    let of = |i: usize| [0, 1, 2].map(|a| head[i + a] as f64);
    let [roll, pitch, yaw] = of(h::ROLL).map(f64::to_radians);
    let to_board = mat_mul(&rodrigues([0.0, 0.0, yaw]), &mat_mul(&rodrigues([0.0, pitch, 0.0]), &rodrigues([roll, 0.0, 0.0])));
    let r = transpose(&to_board);
    Pose { r, t: scale(mat_vec(&r, of(h::CAM_X)), -1.0) }
}

/// The corners' places on the board, as drawn or as `print` has them: the
/// result gives only their pixels, but the pose puts each within a fraction
/// of a square of its own.
fn matched(k: &Intrinsics, pose: &Pose, corners: &[[f32; 2]], cfg: &Config, print: Option<&Shape>, row: impl Fn(f64) -> f32) -> Vec<Corner> {
    let (b, sq) = (cfg.board, cfg.board.square_mm as f64);
    corners
        .iter()
        .filter_map(|c| {
            let [x, y] = k.undistort(c[0] as f64, c[1] as f64);
            let n = pose.board_normal();
            let on = pose.to_board(ray_plane([x, y, 1.0], n, n[0] * pose.t[0] + n[1] * pose.t[1] + n[2] * pose.t[2])?);
            let (i, j) = ((on[0] / sq).round(), (on[1] / sq).round());
            let inner = (1.0..b.squares_x as f64).contains(&i) && (1.0..b.squares_y as f64).contains(&j);
            let near = (on[0] - i * sq).hypot(on[1] - j * sq) <= CORNER_REACH * sq;
            let n = ((j - 1.0) * (b.squares_x as f64 - 1.0) + i - 1.0) as usize;
            (inner && near).then(|| {
                let at = print.and_then(|p| p.x.get(n)).copied().unwrap_or([i * sq, j * sq, 0.0]);
                Corner { x: at.map(|v| v as f32), m: [x as f32, y as f32], dt_s: row(c[1] as f64) }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use scan_algo::geom::{euler_xyz_deg, norm, rotation_distance};

    #[test]
    fn a_results_header_gives_the_pose_and_the_corners_places_back() {
        let r = rodrigues([2.6, 0.3, -0.1]);
        let pose = Pose { r, t: sub([10.0, -5.0, 420.0], mat_vec(&r, [144.0, 144.0, 0.0])) };
        let mut head = vec![f32::NAN; h::LEN];
        let (c, e) = (pose.camera_position(), euler_xyz_deg(&transpose(&pose.r)));
        for a in 0..3 {
            (head[h::CAM_X + a], head[h::ROLL + a]) = (c[a] as f32, e[a] as f32);
        }
        let back = pose_of(&head);
        assert!(rotation_distance(&back.r, &pose.r) < 1e-5 && norm(sub(back.t, pose.t)) < 1e-2);

        let k = Intrinsics { fx: 1000.0, fy: 1000.0, cx: 639.5, cy: 479.5, dist: [0.1, -0.2, 0.0, 0.0, 0.0], width: 1280.0, height: 960.0 };
        let px = |x: f64, y: f64| k.project(pose.to_cam([x, y, 0.0])).unwrap().map(|v| v as f32);
        // two corners, one a pixel off; a point in the middle of a square; the board's own edge
        let seen = [px(36.0, 72.0), px(252.0, 252.0).map(|v| v + 1.0), px(54.0, 54.0), px(0.0, 36.0)];
        let m = matched(&k, &back, &seen, &Config::default(), None, |y| y as f32);
        assert_eq!(m.iter().map(|c| c.x).collect::<Vec<_>>(), [[36.0, 72.0, 0.0], [252.0, 252.0, 0.0]]);
        assert_eq!(m[0].dt_s, seen[0][1]);
    }

    /// A refiner on a folder of its own, beside a scan's shots; what the engine
    /// writes into a session is made by hand.
    fn refiner(name: &str) -> (Refiner, PathBuf) {
        let dir = std::env::temp_dir().join(format!("easyscanner-refine-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let r = Refiner::new(When::End, &dir, &json!({"camera": {"id": "test"}})).unwrap().unwrap();
        (r, dir)
    }

    fn open(r: &mut Refiner, dir: &Path) -> Option<String> {
        fs::create_dir_all(dir).unwrap();
        let arg = json!({"dir": dir, "session_id": "s", "started_utc": "", "photos": false, "fresh": true});
        r.after(cmd::PHOTOS_START, &arg.to_string(), "photos on -> s")
    }

    /// The frames and points the session's fitted files are of.
    fn holds(dir: &Path) -> Option<(u64, usize)> {
        let said: Value = serde_json::from_slice(&fs::read(dir.join(ADJUST_JSON)).ok()?).unwrap();
        let ply = fs::read(dir.join(ADJUSTED_PLY)).unwrap();
        assert!(!dir.join("scan_adjusted.ply.tmp").exists());
        let points = said["adjusted"]["points"].as_u64().unwrap() as usize;
        assert!(String::from_utf8_lossy(&ply[..200]).contains(&format!("element vertex {points}\n")) && points > 0);
        Some((said["adjusted"]["fit"]["frames"].as_u64().unwrap(), points))
    }

    #[test]
    fn each_session_and_each_export_gets_the_scan_it_had() {
        let shots = adjust::tests::simulate(0, adjust::tests::FOUR).shots;
        let (mut r, dir) = refiner("sessions");
        let (a, b) = (dir.join("a"), dir.join("b"));
        assert_eq!(open(&mut r, &a), None);
        // a pause before anything is scanned, or confirmed: the engine wrote nothing, and nothing is written
        r.shots = shots[..200].to_vec();
        assert_eq!(r.after(cmd::SCAN_STOP, "", "paused"), None);
        assert_eq!(fs::read_dir(&a).unwrap().count(), 0);
        // a pause: written while the stream goes on
        fs::write(a.join(SCAN_PLY), b"the engine's").unwrap();
        r.shots = shots[..400].to_vec();
        assert_eq!(r.after(cmd::SCAN_STOP, "", "paused").unwrap(), "adjusting 400 frames");
        // more of it, two exports of one name, the end: the session has it all, and so has each export
        r.shots = shots[..500].to_vec();
        let (first, second) = (dir.join("scan.ply"), dir.join("scan.ply-2"));
        assert!(r.after(cmd::EXPORT_PLY, first.to_str().unwrap(), "exported 1 pts").unwrap().contains("adjusted 500 frames"));
        r.shots = shots.clone();
        assert!(r.after(cmd::EXPORT_PLY, second.to_str().unwrap(), "exported 1 pts").unwrap().contains(&format!("adjusted {} frames", shots.len())));
        assert!(r.after(cmd::PHOTOS_STOP, "", "photos stopped").unwrap().contains(&format!("adjusted {} frames", shots.len())));
        assert_eq!(holds(&a).unwrap().0, shots.len() as u64);
        for (name, n) in [("scan_adjust.json", 500), ("scan.ply-2_adjust.json", shots.len())] {
            let said: Value = serde_json::from_slice(&fs::read(dir.join(name)).unwrap()).unwrap();
            assert_eq!(said["adjusted"]["fit"]["frames"], json!(n), "{name}");
            assert!(dir.join(said["adjusted"]["file"].as_str().unwrap()).is_file());
        }
        assert!(r.notes.iter().any(|n| n.contains("adjusted 400 frames")), "the pause's files, too: {:?}", r.notes);
        // the session over, a stop means nothing
        assert_eq!(r.after(cmd::SCAN_STOP, "", "paused"), None);

        // a session opened over another: the first is written before it is forgotten, the new one gets nothing of it
        open(&mut r, &b);
        fs::write(b.join(SCAN_PLY), b"the engine's").unwrap();
        r.shots = shots[..300].to_vec();
        let c = dir.join("c");
        assert!(open(&mut r, &c).unwrap().contains("adjusted 300 frames"));
        assert_eq!(holds(&b).unwrap().0, 300);
        assert_eq!(r.after(cmd::CHECKPOINT, "", "paused"), None);
        assert_eq!(holds(&c), None);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The board was moved while nobody saw it: the frames since are in no file, those written before as well.
    #[test]
    fn frames_in_doubt_are_left_out_of_every_file() {
        let shots = adjust::tests::simulate(0, adjust::tests::FOUR).shots;
        let (mut r, dir) = refiner("doubt");
        let a = dir.join("a");
        open(&mut r, &a);
        fs::write(a.join(SCAN_PLY), b"the engine's").unwrap();
        r.shots = shots[..400].to_vec();
        assert_eq!((r.doubt(shots[399].ts_ns), r.shots.len()), (None, 400));
        // a pause's files, still being written when the doubt comes; then as many frames again as they have
        r.after(cmd::SCAN_STOP, "", "paused");
        let said = r.doubt(shots[299].ts_ns).unwrap();
        assert_eq!((r.shots.len(), r.last_t), (300, None));
        assert!(said.contains("the 100 frames since") && said.contains("300 are kept"), "{said}");
        r.shots.extend_from_slice(&shots[500..600]);
        assert!(r.close().unwrap().contains("adjusted 400 frames"));
        let points: usize = shots[..300].iter().chain(&shots[500..600]).map(|s| s.points.len()).sum();
        let said: Value = serde_json::from_slice(&fs::read(a.join(ADJUST_JSON)).unwrap()).unwrap();
        assert_eq!(said["adjusted"]["fit"]["points"], json!(points));
        // the board seen elsewhere once the session is closed: its files are said to hold the frames, and the next scan has none
        let said = r.doubt(shots[299].ts_ns).unwrap();
        assert!(said.contains("the scan just closed hold them") && holds(&a).unwrap().0 == 400, "{said}");
        r.own = true;
        open(&mut r, &dir.join("b"));
        assert!(r.is_empty());
        // nothing is left after a pause
        fs::write(dir.join("b").join(SCAN_PLY), b"the engine's").unwrap();
        r.shots = shots[..100].to_vec();
        r.after(cmd::SCAN_STOP, "", "paused");
        assert!(r.doubt(shots[0].ts_ns).unwrap().contains("still holds them"));
        r.finish();
        open(&mut r, &dir.join("c"));
        r.shots = shots[..100].to_vec();
        assert!(r.doubt(shots[0].ts_ns).unwrap().ends_with("1 are kept"));
        // the camera's clock begun anew in between: what came before it stays
        let anew = |s: &Arc<Shot>| Arc::new(Shot { ts_ns: s.ts_ns - shots[100].ts_ns, ..(**s).clone() });
        r.shots = shots[..100].iter().cloned().chain(shots[100..200].iter().map(anew)).collect();
        assert!(r.doubt(shots[149].ts_ns - shots[100].ts_ns).unwrap().contains("the 50 frames") && r.shots.len() == 150);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn files_that_could_not_be_written_are_written_the_next_time() {
        let shots = adjust::tests::simulate(1, adjust::tests::FOUR).shots;
        let (mut r, dir) = refiner("retry");
        let a = dir.join("a");
        open(&mut r, &a);
        fs::write(a.join(SCAN_PLY), b"the engine's").unwrap();
        // a folder in the way of the temporary file
        fs::create_dir(a.join("scan_adjusted.ply.tmp")).unwrap();
        r.shots = shots[..300].to_vec();
        r.after(cmd::SCAN_STOP, "", "paused");
        assert!(r.finish().unwrap().contains("NOT written"));
        fs::remove_dir(a.join("scan_adjusted.ply.tmp")).unwrap();
        assert!(r.close().unwrap().contains("adjusted 300 frames"));
        assert_eq!(holds(&a).unwrap().0, 300);
        // a scan nothing is confirmed of says so and leaves no cloud: one look at each place
        let b = dir.join("b");
        open(&mut r, &b);
        fs::write(b.join(SCAN_PLY), b"the engine's").unwrap();
        r.shots = shots[..10].to_vec();
        assert_eq!(r.close().unwrap(), "nothing confirmed to adjust");
        assert!(!b.join(ADJUSTED_PLY).exists() && b.join(ADJUST_JSON).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The frames' results as the engine gives them, made by hand: what
    /// empties the engine's cloud empties the fit's, and nothing else does.
    #[test]
    fn the_shots_follow_the_engines_cloud() {
        let (mut r, dir) = refiner("cloud");
        let plane = config::SavedPlane { n: [0.0, 0.9284766908852594, -0.3713906763541037], d: -111.4, k: None };
        config::save_plane(&dir, "test", &plane, 0.1, 100).unwrap();
        r.reload();
        let (w, hgt) = (640usize, 480usize);
        let (y, c) = (vec![90u8; w * hgt], vec![128u8; w * hgt / 4]);
        let f = YuvFrame { width: w, height: hgt, y: &y, y_stride: w, u: &c, v: &c, uv_stride: w / 2, uv_pixel_stride: 1 };
        let mut t = 0;
        let mut give = |r: &mut Refiner, raw: f32, kept: usize, full: bool, state: f64| {
            let mut out = vec![0.0f32; h::LEN];
            for (i, v) in [(h::DETECTED, 1.0), (h::SCAN_ON, 1.0), (h::CLOUD_RAW, raw), (h::FX, 500.0), (h::FY, 500.0), (h::CX, 319.5), (h::CY, 239.5)] {
                out[i] = v;
            }
            (out[h::CLOUD_FULL], out[h::PHOTO_STATE], out[h::ROLL], out[h::CAM_Z]) = (full as u8 as f32, state as f32, 180.0, 300.0);
            out.extend([layer::LASER_IN, 2.0, kept as f32]);
            out.extend((0..kept).flat_map(|i| [300.0 + i as f32, 250.0]));
            t += 33_000_000;
            r.frame(&f, t, &FrameMeta::default(), &out);
            r.settle(None);
            r.shots.len()
        };
        let on = photo_state::NO_PHOTOS;
        assert_eq!(give(&mut r, 20.0, 20, false, on), 1);
        assert_eq!(give(&mut r, 50.0, 30, false, on), 2);
        assert_eq!(give(&mut r, 50.0, 0, false, on), 2, "a frame that gave nothing");
        assert_eq!(give(&mut r, 55.0, 30, true, on), 3, "a full cloud took five of thirty");
        assert_eq!(give(&mut r, 30.0, 30, false, on), 1, "emptied, then this frame");
        assert_eq!(give(&mut r, 200.0, 40, false, on), 2, "points of a frame the engine alone saw");
        r.cloud_raw = 20_000_000;
        assert_eq!(give(&mut r, 20_000_030.0, 31, false, on), 3, "an f32 has no odd numbers there");
        // the engine closed the session by itself: it is over here too
        let a = dir.join("a");
        open(&mut r, &a);
        give(&mut r, 20_000_060.0, 30, false, on);
        assert!(r.session.is_some());
        give(&mut r, 20_000_060.0, 0, false, photo_state::OFF);
        assert!(r.session.is_none());
        // a camera model the folder does not hold: said once, and no shot by a wrong one
        r.k = Some(Intrinsics { fx: 510.0, fy: 510.0, cx: 319.5, cy: 239.5, dist: [0.0; 5], width: 640.0, height: 480.0 });
        let n = r.shots.len();
        assert_eq!(give(&mut r, 20_000_090.0, 30, false, on), n);
        assert_eq!(give(&mut r, 20_000_120.0, 30, false, on), n);
        assert_eq!(r.notes.iter().filter(|n| n.contains("camera calibration")).count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_results_layers_are_read_whole_or_not_at_all() {
        let mut out = vec![0.0; h::LEN];
        out.extend([layer::OUTLINE, 4.0, 1.0, 1.0, 2.0, 3.0, 4.0]);
        out.extend([layer::CORNERS, 2.0, 2.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(layer_points(&out, layer::CORNERS), [[5.0, 6.0], [7.0, 8.0]]);
        assert!(layer_points(&out, layer::LASER_IN).is_empty());
        out.pop();
        assert!(layer_points(&out, layer::CORNERS).is_empty(), "cut short");
        assert!(layer_points(&[0.0; 3], layer::CORNERS).is_empty());
    }
}
