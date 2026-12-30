//! Watches the engine scan and fits its frames to each other ([`crate::adjust`]),
//! on a PC only: the engine is the phone's, and nothing in it changes.
//!
//! What a fit needs of a frame is in the result the engine gives of it: the
//! pose, the board's corners and the laser points it kept. [`Refiner`] is
//! given that, the frame (for the colours) and the IMU samples the engine
//! got, and keeps a [`Shot`] of every frame that went into the engine's
//! cloud. The frames of a part of the way whose place on the board is not known
//! yet ([`crate::boardless::Parts`]) are kept apart until it is. From the shots
//! it makes a cloud of its own:
//!
//! - [`When::Live`]: while the scan runs, over and over on threads of its
//!   own, each fit going on from the last; the preview follows it;
//! - at the end of a scan (and at an export), from the start and to the end,
//!   whatever was fitted on the way: the same capture gives the same file.
//!
//! It writes beside the engine's own files, never over them, and only where
//! the engine wrote a scan itself, or where frames without the board are in it
//! ([`crate::boardless`]); at a pause on a thread of its own, so the stream
//! goes on. Two phones on one mount have one scan, kept by the same rules
//! ([`Scan`]) and written into a folder of its own by [`crate::joint`]:
//!
//! ```text
//! scan_adjusted.ply        the frames fitted, the laser plane as calibrated
//! scan_adjusted_laser.ply  the same with the laser plane fitted too, where
//!                          the part faces enough ways to tell
//! adjust.json              what each fit did, and how far pieces of the scan
//!                          it never saw lie from it
//! ```

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

use easyscanner_engine::{FrameMeta, PhotosStartArg, YuvFrame, cmd, ev, h, layer, photo_state};
use easyscanner_track::board::Shape;
use easyscanner_track::tracker::Joined;
use scan_algo::cloud::PointCloud;
use scan_algo::config::{self, Config};
use scan_algo::geom::{FaceOutFrame, Intrinsics, M3, Pose, V3, add, mat_mul, mat_vec, ray_plane, rodrigues, scale, sub, transpose};
use scan_algo::imu::{BoardObs, Inertial};
use scan_algo::volume::Volume;
use scan_algo::voxel::LEVELS;
use serde_json::{Value, json};

use crate::adjust::{self, Corner, Fit, Moment, Options, Shot, StripePoint};
use crate::boardless::{Held, Parts};
use crate::rig::seen_from;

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
/// How far off, mm (1 sigma), a part of the way may lie as it is laid on the map: on the films it was 0.5 to 1.4 at the median.
const LAID_MM: f64 = 1.0;
/// So many frames whose place is not known yet are kept, five minutes of a laser lit in every second one and some 100 MB; past
/// that the oldest go.
const HELD_MOST: usize = 4500;
/// A pixel is a corner of the board when the pose puts one this near (of a square).
const CORNER_REACH: f64 = 0.25;

/// The confirmed points' preview, by level, as `Engine::cloud_preview` gives it.
type Levels = [Vec<[f32; 3]>; LEVELS];

struct Fitted {
    fit: Fit,
    levels: Levels,
    confirmed: usize,
}

impl Fitted {
    /// The shots only laid where they were told to be: there are too few to fit, or none are to be yet. So where the scan is
    /// [shown](Scan::shown) from the first shots on; elsewhere it is a fit whose first step had no solution.
    fn as_told(&self) -> bool {
        self.fit.report.steps == 0
    }
}

/// A shot waiting for the gyroscope: its time and the one's before it, on
/// the clock [`Inertial`] takes.
struct Waiting {
    shot: Shot,
    t: i64,
    before: Option<i64>,
    aside: Option<Aside>,
}

/// Of a shot of a part of the way that is not laid on the board's map: the part, and where its points are in the frame's camera,
/// mm. Which of them are in the working volume is not known yet.
pub(crate) struct Aside {
    part: usize,
    pub at: Vec<V3>,
}

/// What a frame gives a scan.
pub(crate) struct Taken {
    /// Its moment on the clock the gyroscope is asked by.
    pub t: i64,
    /// The engine's cloud holds nothing of the frames before it.
    pub emptied: bool,
    pub shot: Option<(Shot, Option<Aside>)>,
}

/// A session's files being written on a thread of their own.
struct Saving {
    dir: PathBuf,
    shots: usize,
    work: JoinHandle<Result<String, String>>,
}

/// A scan being put together: its shots, the fit on the way, and the files of its sessions.
pub struct Scan<M> {
    /// Fit on the way too.
    live: bool,
    /// Its picture is shown from the first shots on, laid where they were told to be until there is a fit: nobody else has one.
    pub(crate) shown: bool,
    pub(crate) cfg: Config,
    pub(crate) shots: Vec<M>,
    /// Half the machine: the decoder and the engine have a frame to keep up with.
    pool: Arc<rayon::ThreadPool>,
    job: Option<JoinHandle<Fitted>>,
    fitted: Option<Arc<Fitted>>,
    /// How many shots the last fit had, and how many times the preview changed.
    fitted_shots: usize,
    serial: u64,
    /// Frames the engine had no pose for may be among the shots ([`crate::boardless`]), or those of two phones: it is a scan
    /// whether the engine has one or not.
    pub(crate) own: bool,
    /// The engine's open session.
    pub(crate) session: Option<PathBuf>,
    saving: Option<Saving>,
    /// The session whose files are written last, and how many shots they hold.
    saved: Option<(PathBuf, usize)>,
    pub(crate) notes: Vec<String>,
}

/// What an engine's results give a scan, and the scan made of it. With two phones each has one for what its frames give, and the
/// scan is [`crate::joint`]'s.
pub struct Refiner {
    scan: Scan<Arc<Shot>>,
    /// The engine's folder: its calibrations.
    dir: PathBuf,
    /// The camera model and the laser plane as the engine has them now.
    k: Option<Intrinsics>,
    plane: Option<(V3, f64)>,
    imu: Inertial,
    meta: FrameMeta,
    size: (usize, usize),
    waiting: VecDeque<Waiting>,
    /// The time of the last shot, and the part of the way it is of, where that is not laid.
    last_t: Option<i64>,
    last_part: Option<usize>,
    /// The shots of such parts, by their number; and what to do about this frame.
    held: BTreeMap<usize, VecDeque<(Shot, Aside)>>,
    hold: Option<Held>,
    /// Raw points the engine's cloud held after the last frame.
    cloud_raw: usize,
    /// The print's real shape, when [`crate::boardless`] has found it.
    print: Option<Arc<Shape>>,
    pub notes: Vec<String>,
}

impl Deref for Refiner {
    type Target = Scan<Arc<Shot>>;

    fn deref(&self) -> &Self::Target {
        &self.scan
    }
}

impl DerefMut for Refiner {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.scan
    }
}

/// Half the machine for the fits.
pub(crate) fn pool() -> Result<Arc<rayon::ThreadPool>, String> {
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).max(1);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().map(Arc::new).map_err(|e| format!("adjust: {e}"))
}

impl Refiner {
    /// For an engine whose folder is `dir`, configured with `config`; `None`
    /// when nothing is to be fitted.
    pub fn new(when: When, dir: &Path, config: &Value) -> Result<Option<Refiner>, String> {
        if when == When::Off { Ok(None) } else { Refiner::with(pool()?, when, dir, config).map(Some) }
    }

    pub(crate) fn with(pool: Arc<rayon::ThreadPool>, when: When, dir: &Path, config: &Value) -> Result<Refiner, String> {
        // the gyroscope's calibration is this one's own copy: two may not write one file
        let own = dir.join("adjust");
        fs::create_dir_all(&own).map_err(|e| format!("{}: {e}", own.display()))?;
        let name = scan_algo::imu::IMU_CALIB_FILE;
        if dir.join(name).exists() {
            fs::copy(dir.join(name), own.join(name)).map_err(|e| format!("{name}: {e}"))?;
        }
        let mut r = Refiner {
            scan: Scan::new(pool, when),
            dir: dir.to_path_buf(),
            k: None,
            plane: None,
            imu: Inertial::new(),
            meta: FrameMeta::default(),
            size: (0, 0),
            waiting: VecDeque::new(),
            last_t: None,
            last_part: None,
            held: BTreeMap::new(),
            hold: None,
            cloud_raw: 0,
            print: None,
            notes: Vec::new(),
        };
        // a phone that leads configures the engine later: until then there is no camera to load for
        if config.as_object().is_some_and(|c| !c.is_empty()) {
            r.configure(config);
        }
        Ok(r)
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
                if c.camera.id != self.scan.cfg.camera.id {
                    self.meta = FrameMeta::default();
                }
                self.scan.cfg = c;
                self.reload();
            }
            Err(e) => self.note(format!("the configuration: {e}")),
        }
    }

    fn note(&mut self, s: String) {
        note(&mut self.notes, s);
    }

    /// The calibrations from the engine's folder, as it loads them itself.
    fn reload(&mut self) {
        let id = &self.scan.cfg.camera.id;
        self.k = config::load_intrinsics(&self.dir, id).map(|f| f.intrinsics()).or(self.scan.cfg.camera.guess.map(Into::into));
        self.plane = config::load_plane(&self.dir, id).map(|p| (p.n, p.d));
    }

    /// Its points are made with this plane from here on, whatever the engine's folder holds.
    pub(crate) fn set_plane(&mut self, plane: (V3, f64)) {
        self.plane = Some(plane);
    }

    /// The camera model and the laser plane, as the engine has them.
    pub(crate) fn calibrated(&self) -> (Option<Intrinsics>, Option<(V3, f64)>) {
        (self.k, self.plane)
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
        let held = self.hold.take();
        let Some(over) = self.heard(f, given, out) else { return };
        if over && let Some(said) = self.close() {
            // a calibration made anew, another board
            self.notes.push(said);
        }
        let taken = self.read(f, ts_ns, out, held, false);
        if taken.emptied {
            self.clear();
        }
        if let Some((shot, aside)) = taken.shot {
            self.scan.own |= self.print.is_some();
            // between two parts no turn is told: what is of the one may never be a neighbour of the other
            let part = aside.as_ref().map(|a| a.part);
            let same = std::mem::replace(&mut self.last_part, part) == part;
            self.waiting.push_back(Waiting { shot, t: taken.t, before: self.last_t.replace(taken.t).filter(|_| same), aside });
        }
        self.settle(Some(taken.t));
        self.scan.follow();
        self.notes.append(&mut self.scan.notes);
    }

    /// Takes in what a result says of the engine and of the camera: whether the engine closed its session by itself. `None`: it is
    /// no result.
    pub(crate) fn heard(&mut self, f: &YuvFrame, given: &FrameMeta, out: &[f32]) -> Option<bool> {
        let head = out.get(..h::LEN)?;
        if self.size != (f.width, f.height) {
            (self.size, self.meta) = ((f.width, f.height), FrameMeta::default());
        }
        // as the engine: a frame given nothing takes the last one's
        if !given.is_empty() {
            self.meta = *given;
        }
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
        Some(head[h::PHOTO_STATE] as f64 == photo_state::OFF)
    }

    /// The shot of a frame whose result was [heard](Refiner::heard). `held`: it is of a part of the way that is not laid. `bare`: the
    /// board's corners are wanted where no point was kept, too.
    pub(crate) fn read(&mut self, f: &YuvFrame, ts_ns: i64, out: &[f32], held: Option<Held>, bare: bool) -> Taken {
        let head = &out[..h::LEN];
        let num = |i: usize| head[i] as f64;
        let points = |kind: f32| layer_points(out, kind);
        let detected = head[h::DETECTED] == 1.0;
        let from_board = detected && head[h::POSE_FROM_MARKERS] != 1.0;
        let corners = points(layer::CORNERS);
        let mid = 0.5 * (f.height as f64 - 1.0);
        let y_ref = if from_board && corners.len() >= 4 { corners.iter().map(|c| c[1] as f64).sum::<f64>() / corners.len() as f64 } else { mid };
        let mid_exposure = self.meta.row_time_ns(ts_ns, y_ref, f.height);
        let t = self.imu.frame_time(ts_ns, mid_exposure);
        let pose = detected.then(|| pose_of(head));
        let b = self.scan.cfg.board;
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
        let emptied = raw + step < self.cloud_raw || (raw + step < self.cloud_raw + kept.len() && head[h::CLOUD_FULL] != 1.0);
        self.cloud_raw = raw;
        let sigma_mm = Some(num(h::POSE_SIGMA_MM)).filter(|s| s.is_finite());
        let (kept, pose, sigma_mm, mut aside) = match held {
            Some(h) if kept.is_empty() => {
                let (px, at) = h.points.into_iter().unzip();
                (px, Some(h.pose), Some(h.sigma_mm), Some(Aside { part: h.part, at }))
            }
            _ => (kept, pose, sigma_mm, None),
        };
        let k = if kept.is_empty() && !(bare && from_board) { None } else { self.camera(head, f.width, f.height) };
        if !kept.is_empty() && self.plane.is_none() {
            self.note("no laser plane in the engine's folder: the scan is not fitted".into());
        }
        let mut taken = Taken { t, emptied, shot: None };
        if let (Some(k), Some(pose), Some(plane)) = (k, pose, self.plane) {
            let from_board = from_board && aside.is_none();
            if let Some(a) = &mut aside {
                // the points below are those whose ray meets the plane
                let mut px = kept.iter();
                a.at.retain(|_| px.next().is_some_and(|p| ray_plane(k.ray(p[0] as f64, p[1] as f64), plane.0, plane.1).is_some()));
            }
            let row = |y: f64| (self.meta.row_start_s(y, f.height) - self.meta.row_start_s(y_ref, f.height)) as f32;
            let shot = Shot {
                ts_ns,
                t_ns: mid_exposure.unwrap_or(ts_ns),
                pose,
                f: 0.5 * (k.fx + k.fy),
                corners: if from_board { matched(&k, &pose, &corners, &self.scan.cfg, self.print.as_deref(), row) } else { Vec::new() },
                sigma_mm,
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
            if from_board && shot.corners.len() < 4 && (emptied || self.is_empty()) {
                self.note("the engine's results hold no board corners (draw.corners is off?): the frames cannot be fitted to the board".into());
            }
            taken.shot = Some((shot, aside));
        }
        taken
    }

    /// How the camera turned (rad/s) at `t`, and since `before` where that is near enough to ask (its vectors now to its vectors
    /// then): by the gyroscope, once its samples are there.
    pub(crate) fn turns(&self, t: i64, before: Option<i64>) -> (Option<V3>, Option<M3>) {
        let half = self.meta.skew().map_or(0, |s| s / 2).max(5_000_000);
        let turn = before.and_then(|b| {
            let dt = t - b;
            self.imu.angular_velocity(b + dt / 2, dt / 2).map(|o| rodrigues(scale(o, dt as f64 * 1e-9)))
        });
        (self.imu.angular_velocity(t, half), turn)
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
        while let Some(w) = self.waiting.front() {
            let near = w.before.filter(|b| near_enough(w.t - b));
            let (omega, turn) = self.turns(w.t, near);
            let w = self.waiting.front_mut().expect("just seen");
            w.shot.omega = w.shot.omega.or(omega);
            w.shot.turn = w.shot.turn.or(turn);
            let known = w.shot.omega.is_some() && (near.is_none() || w.shot.turn.is_some());
            if !known && now.is_some_and(|n| waits(n - w.t)) {
                return;
            }
            let w = self.waiting.pop_front().expect("just seen");
            match w.aside {
                None => self.scan.shots.push(Arc::new(w.shot)),
                Some(a) => self.held.entry(a.part).or_default().push_back((w.shot, a)),
            }
        }
        while self.held.values().map(VecDeque::len).sum::<usize>() > HELD_MOST {
            let mut oldest = self.held.first_entry().expect("there are some");
            oldest.get_mut().pop_front();
            if oldest.get().is_empty() {
                oldest.remove();
            }
            self.note("the way has gone on for minutes without a place on the board: the first frames of that are left out".into());
        }
    }

    /// What to do about the parts of the way not laid on the map, before the frame they came with is given.
    pub fn parts(&mut self, p: Parts) {
        p.joined.iter().for_each(|j| self.join(j));
        if p.given_up {
            self.give_up();
        }
        self.hold = p.held;
    }

    /// The part is laid: its shots join the others where they belong in time, with those of their points that are in the working
    /// volume.
    fn join(&mut self, j: &Joined) {
        let vol = volume(&self.scan.cfg);
        // a shot that has none is no shot, and the next one's turn was told from it
        let mut skipped = false;
        let mut lay = |shot: &mut Shot, a: &Aside| {
            shot.pose = j.pose(&shot.pose);
            shot.sigma_mm = shot.sigma_mm.map(|s| s.hypot(LAID_MM));
            let (pose, mut at) = (shot.pose, a.at.iter());
            shot.points.retain(|_| at.next().is_some_and(|x| vol.contains(&pose, pose.to_board(*x))));
            let after = std::mem::replace(&mut skipped, shot.points.is_empty());
            if after {
                shot.turn = None;
            }
            (!skipped, after)
        };
        let mut shots = Vec::new();
        for (mut s, a) in self.held.remove(&j.part).unwrap_or_default() {
            if lay(&mut s, &a).0 {
                shots.push(Arc::new(s));
            }
        }
        for mut w in std::mem::take(&mut self.waiting) {
            if let Some(a) = w.aside.take_if(|a| a.part == j.part) {
                let (some, after) = lay(&mut w.shot, &a);
                if !some {
                    continue;
                }
                w.before = w.before.filter(|_| !after);
            }
            self.waiting.push_back(w);
        }
        if self.last_part == Some(j.part) {
            // the next one is its neighbour, unless the last one is gone
            self.last_part = None;
            self.last_t = self.last_t.filter(|_| !skipped);
        }
        self.scan.insert(shots);
    }

    /// The parts not laid on the map never will be.
    fn give_up(&mut self) {
        self.held.clear();
        self.waiting.retain(|w| w.aside.is_none());
        self.hold = None;
    }

    /// How many shots there are, those that wait for the gyroscope among them; and how many of parts not laid on the map.
    fn frames(&self) -> (usize, usize) {
        let aside = self.waiting.iter().filter(|w| w.aside.is_some()).count();
        (self.scan.shots.len() + self.waiting.len() - aside, self.held.values().map(VecDeque::len).sum::<usize>() + aside)
    }

    fn clear(&mut self) {
        self.scan.clear();
        self.scan.own = false;
        self.waiting.clear();
        self.give_up();
        self.last_t = None;
    }

    /// The board was moved some time after the frame at `since`, and nobody knows when: the frames after it are left out. What
    /// that means for the scan, for the user.
    pub fn doubt(&mut self, since: i64) -> Option<String> {
        self.give_up();
        let before = self.scan.shots.len() + self.waiting.len();
        // by their order: a camera's clock may have begun anew since the first of them
        if let Some(i) = self.waiting.iter().rposition(|w| w.shot.ts_ns <= since) {
            self.waiting.truncate(i + 1);
        } else {
            self.waiting.clear();
            let left = self.scan.shots.iter().rposition(|s| s.ts_ns <= since).map_or(0, |i| i + 1);
            self.scan.shots.truncate(left);
        }
        let left = self.scan.shots.len() + self.waiting.len();
        if left == before {
            return None;
        }
        // the next frame's turn would be told from one that is here no more
        self.last_t = None;
        Some(self.scan.doubted(before, left))
    }

    /// How many points of the fitted cloud are confirmed, where there is a fit on the way.
    pub fn confirmed(&self) -> Option<usize> {
        self.scan.confirmed()
    }

    /// The fitted scan's preview and how many times it has changed; `None`
    /// before the first fit of a scan.
    pub fn preview(&self) -> Option<(u64, &[Vec<[f32; 3]>])> {
        self.scan.preview()
    }

    /// How the last fit on the way went, for a program that watches.
    pub fn status(&self) -> Value {
        self.scan.status(self.frames())
    }

    /// A command the engine ran, as it was given it: at the end of a scan and
    /// at an export the fitted cloud is written beside the engine's. What was
    /// done, for the user.
    pub fn after(&mut self, code: i32, arg: &str, answer: &str) -> Option<String> {
        let said = self.ran(code, arg, answer);
        self.notes.append(&mut self.scan.notes);
        said
    }

    fn ran(&mut self, code: i32, arg: &str, answer: &str) -> Option<String> {
        match code {
            cmd::PHOTOS_START if answer.starts_with("photos on") => {
                // the engine closed the one before it, if it was open
                let said = self.close();
                let a = serde_json::from_str::<PhotosStartArg>(arg).ok();
                if self.scan.own && self.scan.written() && a.as_ref().is_some_and(|a| a.fresh) {
                    // the engine may keep points it never confirmed, and so never wrote: the scan they are of is written here
                    self.clear();
                    self.cloud_raw = 0;
                }
                self.scan.session = a.map(|a| a.dir);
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
                self.scan.session.as_ref()?;
                self.settle(None);
                self.scan.pause()
            }
            cmd::PHOTOS_STOP => self.close(),
            cmd::EXPORT_PLY if answer.starts_with("exported") || self.scan.own => {
                self.settle(None);
                self.scan.export(Path::new(arg))
            }
            _ => None,
        }
    }

    /// The engine's session is over: its files written, all of them, before
    /// anything else happens. What was done.
    pub fn close(&mut self) -> Option<String> {
        let dir = self.scan.session.take()?;
        let held = self.frames().1;
        self.give_up();
        self.settle(None);
        let said = self.scan.close(dir, held);
        self.notes.append(&mut self.scan.notes);
        said
    }

    #[cfg(test)]
    pub(crate) fn times(&self) -> Vec<i64> {
        self.poses().iter().map(|s| s.0).collect()
    }

    /// Of the shots in the scan: their times and poses, and where their points are on the board.
    #[cfg(test)]
    pub(crate) fn poses(&self) -> Vec<(i64, Pose, Vec<V3>)> {
        let of = |s: &Shot| (s.ts_ns, s.pose, s.points.iter().map(|p| s.pose.to_board(p.x.map(f64::from))).collect());
        self.scan.shots.iter().map(|s| of(s)).chain(self.waiting.iter().filter(|w| w.aside.is_none()).map(|w| of(&w.shot))).collect()
    }

    /// It holds no frame.
    pub fn is_empty(&self) -> bool {
        self.scan.shots.is_empty() && self.waiting.is_empty()
    }
}

/// Whether a frame so long after another is asked how the camera turned between them.
pub(crate) fn near_enough(ns: i64) -> bool {
    (1..=TURN_NS).contains(&ns)
}

/// Whether a frame so old still waits for the gyroscope's samples.
pub(crate) fn waits(ns: i64) -> bool {
    (0..GYRO_WAIT_NS).contains(&ns)
}

/// Said once, however often it comes up.
fn note(notes: &mut Vec<String>, s: String) {
    let s = format!("adjust: {s}");
    if notes.len() < 32 && !notes.contains(&s) {
        notes.push(s);
    }
}

impl<M: Moment> Scan<M> {
    pub(crate) fn new(pool: Arc<rayon::ThreadPool>, when: When) -> Scan<M> {
        Scan {
            live: when == When::Live,
            shown: false,
            cfg: Config::default(),
            shots: Vec::new(),
            pool,
            job: None,
            fitted: None,
            fitted_shots: 0,
            serial: 0,
            own: false,
            session: None,
            saving: None,
            saved: None,
            notes: Vec::new(),
        }
    }

    pub(crate) fn note(&mut self, s: String) {
        note(&mut self.notes, s);
    }

    pub(crate) fn clear(&mut self) {
        self.shots.clear();
        // a fit under way is of the old scan: left to finish, its answer dropped
        self.job = None;
        self.fitted = None;
        self.fitted_shots = 0;
        self.saved = None;
    }

    /// Shots of a while ago, in order: each goes where it belongs in time.
    pub(crate) fn insert(&mut self, mut shots: Vec<M>) {
        // the way may have been in the part more than once, and elsewhere in between
        while let Some(first) = shots.first() {
            let (first, ts) = (first.shot().ts_ns, |m: &M| m.shot().ts_ns);
            let at = self.shots.iter().rposition(|s| ts(s) < first).map_or(0, |i| i + 1);
            let mut n = shots.len();
            if let Some(next) = self.shots.get_mut(at) {
                n = shots.partition_point(|s| ts(s) < ts(next)).max(1);
                next.forget_turn();
                // a fit's poses are told by their order
                (self.job, self.fitted, self.fitted_shots) = (None, None, 0);
            }
            self.shots.splice(at..at, shots.drain(..n));
            if let Some(later) = shots.first_mut() {
                later.forget_turn();
            }
        }
    }

    /// The board was moved: of the `before` shots only the first `left` are kept. What that means, for the user.
    pub(crate) fn doubted(&mut self, before: usize, left: usize) -> String {
        // a fit of theirs goes no further
        (self.job, self.fitted, self.fitted_shots) = (None, None, 0);
        let closed = self.session.is_none() && self.saved.as_ref().is_some_and(|s| s.1 == before);
        let what = format!("adjust: the board was moved: the {} frames since it was last seen in its place", before - left);
        if closed {
            // its files stay as they are, and it is written all the same: the next scan begins without it
            self.saved = self.saved.take().map(|s| (s.0, left));
            return format!("{what} may be wrong, and the files of the scan just closed hold them");
        }
        // no file written so far holds the frames there are now
        let paused = self.session.is_some() && self.session.as_ref() == self.saving.as_ref().map(|s| &s.dir).or(self.saved.as_ref().map(|s| &s.0));
        self.saved = None;
        if let Some(s) = &mut self.saving {
            s.shots = usize::MAX;
        }
        let few = if left < 2 && paused { ": what was written at a pause still holds them" } else { "" };
        format!("{what} are left out of the scan, {left} are kept{few}")
    }

    /// On the way: takes a finished fit up, begins the next.
    pub(crate) fn follow(&mut self) {
        if !(self.live || self.shown) {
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
                    (self.live, self.shown, self.fitted) = (false, false, None);
                    return self.note("a fit on the way failed: none until the scan is over".into());
                }
            }
        }
        let next = if self.fitted.is_some() || self.shown { self.fitted_shots + NEXT_FIT } else { FIRST_FIT };
        if self.job.is_none() && self.shots.len() >= next {
            self.fitted_shots = self.shots.len();
            let (shots, warm, cfg, pool) = (self.shots.clone(), self.fitted.clone().filter(|f| !(self.shown && f.as_told())), self.cfg.clone(), self.pool.clone());
            let fits = self.live && shots.len() >= FIRST_FIT;
            let work = move || {
                pool.install(|| {
                    let fit = if fits { adjust::fit(&shots, warm.as_ref().map(|w| &w.fit), &Options::default()) } else { adjust::as_solved(&shots) };
                    let cloud = Cloud::of(&shots, &fit, &cfg);
                    Fitted { levels: cloud.preview(), confirmed: cloud.points.confirmed_len(), fit }
                })
            };
            self.job = std::thread::Builder::new().name("adjust".into()).spawn(work).ok();
        }
    }

    pub(crate) fn confirmed(&self) -> Option<usize> {
        self.fitted.as_ref().map(|f| f.confirmed)
    }

    pub(crate) fn preview(&self) -> Option<(u64, &[Vec<[f32; 3]>])> {
        self.fitted.as_ref().map(|f| (self.serial, &f.levels[..]))
    }

    /// `frames`: how many there are, and how many more of parts not laid on the map.
    pub(crate) fn status(&self, (frames, held): (usize, usize)) -> Value {
        match &self.fitted {
            None => json!({"frames": frames, "held": held}),
            Some(f) if self.shown && f.as_told() => json!({"frames": frames, "held": held, "confirmed": f.confirmed}),
            Some(f) => json!({"frames": frames, "held": held, "confirmed": f.confirmed, "fit": f.fit.report}),
        }
    }

    /// Whether the last session's files hold all there is.
    pub(crate) fn written(&self) -> bool {
        self.saved.as_ref().is_some_and(|s| s.1 == self.shots.len())
    }

    /// The scan pauses: the open session's files are written on the side.
    pub(crate) fn pause(&mut self) -> Option<String> {
        let dir = self.session.clone()?;
        self.save(dir);
        self.saving.as_ref().map(|s| format!("adjusting {} frames", s.shots))
    }

    /// The fitted clouds beside an export of the engine's.
    pub(crate) fn export(&self, path: &Path) -> Option<String> {
        let names = exported(path);
        let dir = path.parent()?;
        Some(self.pool.install(|| write(&self.shots, &self.cfg, dir, &names)).unwrap_or_else(|e| e))
    }

    /// The session whose folder is `dir` is over. `held`: so many frames of it were never laid on the map.
    pub(crate) fn close(&mut self, dir: PathBuf, held: usize) -> Option<String> {
        let said = self.write_session(dir);
        if held == 0 {
            return said;
        }
        let left = format!("{held} frames are left out: the part of the way they are of was not laid on the board's map");
        Some(said.map_or_else(|| format!("adjust: {left}"), |s| format!("{s}; {left}")))
    }

    /// The session's files, and waits for them.
    fn write_session(&mut self, dir: PathBuf) -> Option<String> {
        self.save(dir.clone());
        let said = self.finish();
        if !self.own || self.shots.len() < 2 || self.saved.as_ref().is_some_and(|s| s.0 == dir && s.1 == self.shots.len()) {
            return said;
        }
        // the engine has nothing of its own to keep, and removes the session's folder: that may have come between
        self.save(dir);
        self.finish()
    }

    /// Begins to write the session's files, unless they hold these shots already.
    fn save(&mut self, dir: PathBuf) {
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
fn write<M: Moment>(shots: &[M], cfg: &Config, dir: &Path, [ply, laser_ply, report]: &[String; 3]) -> Result<String, String> {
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
            let why = if adjust::one_plane(shots).is_none() {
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
    fn of<M: Moment>(shots: &[M], fit: &Fit, cfg: &Config) -> Cloud {
        let mut points = PointCloud::new(cfg.max_cloud_points);
        points.configure_voxels(cfg.voxel);
        points.clear(); // a voxel size other than the default takes effect on an empty grid
        for (i, m) in shots.iter().enumerate() {
            let s = m.shot();
            let pose = &fit.poses[i];
            let pose = &Pose { r: pose.r, t: sub(pose.t, mat_vec(&pose.r, OFF_THE_CUTS)) };
            let mut take = |pose: &Pose, placed: Vec<V3>, seen: &[StripePoint]| {
                let cam = pose.camera_position();
                for (p, q) in placed.iter().zip(seen) {
                    points.push(*p, q.rgb, i as u64, cam);
                }
                if let Some(sigma) = s.sigma_mm.filter(|&m| m <= CARVE_MAX_SIGMA_MM && cfg.gate.enabled && i % CARVE_FRAMES == 0) {
                    let seen: Vec<V3> = placed.iter().map(|p| pose.to_cam(*p)).collect();
                    points.carve(pose, &seen, CARVE_MARGIN_MM.max(2.0 * sigma));
                }
            };
            take(pose, fit.place(i, s).map(|p| add(p, OFF_THE_CUTS)).collect(), &s.points);
            // the second camera's points are of the same frame, for they share its pose, and seen from another place
            if let Some((l, at)) = m.second() {
                take(&seen_from(at, pose), fit.place_second(i, l, at).map(|p| add(p, OFF_THE_CUTS)).collect(), &l.points);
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

/// The working volume over the board.
pub(crate) fn volume(cfg: &Config) -> Volume {
    let (b, v) = (cfg.board, cfg.volume);
    let height = if v.height_mm > 0.0 { v.height_mm } else { b.width_mm().max(b.height_mm()) };
    Volume { board_w: b.width_mm(), board_h: b.height_mm(), margin: v.margin_mm, height }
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

    /// Two parts of the way wait for their place: the one laid is in the scan as if it had been known all along, the other never.
    #[test]
    fn the_frames_of_a_part_join_where_they_belong_and_of_one_given_up_none_do() {
        let (mut r, dir) = refiner("parts");
        let by = Pose { r: rodrigues([0.01, -0.02, 0.03]), t: [12.0, -7.0, 4.0] };
        let vol = volume(&r.cfg);
        let inside = |s: &Shot| s.points.iter().filter(|p| vol.contains(&s.pose, s.pose.to_board(p.x.map(f64::from)))).count();
        let shots: Vec<_> = adjust::tests::simulate(0, adjust::tests::FOUR).shots.into_iter().filter(|s| inside(s) > 0).collect();
        let keep = |r: &mut Refiner, part: usize, of: &[Arc<Shot>]| {
            for s in of {
                let mut s = (**s).clone();
                let at = s.points.iter().map(|p| p.x.map(f64::from)).collect();
                s.pose = Pose { r: mat_mul(&s.pose.r, &by.r), t: add(s.pose.t, mat_vec(&s.pose.r, by.t)) };
                r.held.entry(part).or_default().push_back((s, Aside { part, at }));
            }
        };
        // the part was left for a while in between
        r.shots = shots[..100].iter().chain(&shots[140..150]).chain(&shots[200..300]).cloned().collect();
        keep(&mut r, 2, &shots[100..140]);
        keep(&mut r, 2, &shots[150..200]);
        keep(&mut r, 3, &shots[300..340]);
        assert_eq!((r.frames(), r.times().len()), ((210, 130), 210));
        (r.serial, r.fitted_shots) = (1, 210);
        r.parts(Parts { joined: vec![Joined { part: 2, by }], ..Parts::default() });
        assert_eq!(r.times(), shots[..300].iter().map(|s| s.ts_ns).collect::<Vec<_>>());
        for (a, b) in r.shots[100..200].iter().zip(&shots[100..200]) {
            assert!(rotation_distance(&a.pose.r, &b.pose.r) < 1e-6 && norm(sub(a.pose.t, b.pose.t)) < 1e-9 && a.points.len() == inside(b));
            assert_eq!(a.turn.is_some(), b.turn.is_some() && ![shots[140].ts_ns, shots[150].ts_ns].contains(&b.ts_ns));
        }
        // what a fit on the way has by the shots' order is no more, nor the turn from one that is no neighbour now
        assert!(r.shots[200].turn.is_none() && shots[200].turn.is_some() && r.fitted_shots == 0);
        assert_eq!(r.status()["held"], json!(40));
        // the end comes before the other is laid
        let a = dir.join("a");
        open(&mut r, &a);
        fs::write(a.join(SCAN_PLY), b"the engine's").unwrap();
        let said = r.close().unwrap();
        assert!(said.contains("adjusted 300 frames") && said.contains("40 frames are left out"), "{said}");
        assert_eq!((holds(&a).unwrap().0, r.frames()), (300, (300, 0)));
        // the board moved, or everything begun anew
        for how in 0..3 {
            keep(&mut r, 4, &shots[300..340]);
            match how {
                0 => drop(r.doubt(shots[299].ts_ns)),
                1 => r.parts(Parts { given_up: true, ..Parts::default() }),
                _ => r.clear(),
            }
            r.parts(Parts { joined: vec![Joined { part: 4, by }], ..Parts::default() });
            assert_eq!(r.frames(), (if how < 2 { 300 } else { 0 }, 0), "{how}");
        }
        // there is an end to it: the oldest go first
        let one = Shot { points: Vec::new(), ..(*shots[0]).clone() };
        for i in 0..HELD_MOST as i64 + 10 {
            r.held.entry(5 + (i > 6) as usize).or_default().push_back((Shot { ts_ns: i, ..one.clone() }, Aside { part: 5, at: Vec::new() }));
        }
        r.settle(None);
        assert!(r.frames().1 == HELD_MOST && !r.held.contains_key(&5) && r.held[&6][0].0.ts_ns == 10 && r.notes.iter().any(|n| n.contains("for minutes")));
        let _ = fs::remove_dir_all(&dir);
    }

    /// A frame the engine has no pose of, given with its pose in a part: a shot is made of it, with its colours, and is no shot of
    /// the scan before the part is laid, by when the gyroscope may not have told of it.
    #[test]
    fn a_frame_of_a_part_is_kept_aside_as_a_whole_shot() {
        let (mut r, dir) = refiner("aside");
        let (n, d) = ([0.0, 0.9284766908852594, -0.3713906763541037], -111.4);
        config::save_plane(&dir, "test", &config::SavedPlane { n, d, k: None }, 0.1, 100).unwrap();
        r.reload();
        let (w, hgt) = (640usize, 480usize);
        let (y, c) = ((0..w * hgt).map(|i| (i % w / 3) as u8).collect::<Vec<_>>(), vec![128u8; w * hgt / 4]);
        let f = YuvFrame { width: w, height: hgt, y: &y, y_stride: w, u: &c, v: &c, uv_stride: w / 2, uv_pixel_stride: 1 };
        let k = Intrinsics { fx: 500.0, fy: 500.0, cx: 319.5, cy: 239.5, dist: [0.0; 5], width: 640.0, height: 480.0 };
        let pose = Pose { r: rodrigues([std::f64::consts::PI, 0.0, 0.0]), t: [-144.0, 144.0, 350.0] };
        let mut out = vec![0.0f32; h::LEN];
        for (i, v) in [(h::SCAN_ON, 1.0), (h::GATE_REASON, 1.0), (h::FX, 500.0), (h::FY, 500.0), (h::CX, 319.5), (h::CY, 239.5), (h::PHOTO_STATE, photo_state::NO_PHOTOS as f32)] {
            out[i] = v;
        }
        let vol = volume(&r.cfg);
        let mut inside = 0;
        for i in 0..6i64 {
            // the first two see nothing of the working volume
            let px: Vec<[f32; 2]> = (0..30).map(|p| [if i < 2 { 2.0 } else { 100.0 + 15.0 * p as f32 }, 250.0]).collect();
            let points: Vec<([f32; 2], V3)> = px.iter().map(|p| (*p, ray_plane(k.ray(p[0] as f64, p[1] as f64), n, d).unwrap())).collect();
            inside = points.iter().filter(|p| vol.contains(&pose, pose.to_board(p.1))).count();
            assert_eq!(inside > 0, i > 1);
            r.parts(Parts { held: Some(Held { part: 1, pose, sigma_mm: 0.7, points }), ..Parts::default() });
            r.frame(&f, i * 33_000_000, &FrameMeta::default(), &out);
        }
        r.frame(&f, 6 * 33_000_000, &FrameMeta::default(), &out);
        assert_eq!((r.frames(), r.is_empty(), r.times()), ((0, 6), false, vec![]));
        r.parts(Parts { joined: vec![Joined { part: 1, by: Pose { r: scan_algo::geom::IDENTITY, t: [0.0; 3] } }], ..Parts::default() });
        r.settle(None);
        assert_eq!((r.frames(), r.times()), ((4, 0), (2..6).map(|i| i * 33_000_000).collect()));
        let s = &r.shots[3];
        assert!(s.corners.is_empty() && s.sigma_mm == Some(0.7f64.hypot(LAID_MM)) && s.points.len() == inside);
        assert!(s.points.iter().all(|p| {
            let u = k.project(p.x.map(f64::from)).unwrap();
            p.rgb == f.rgb_at(u[0].round() as usize, 250)
        }));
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

    /// A phone alone: a fit that took no step is a fit all the same, the next one goes on from it and the status tells of it. Only
    /// where a scan is shown before it is fitted does that mean there was none.
    #[test]
    fn a_fit_without_a_step_is_one_unless_the_scan_is_shown_unfitted() {
        let shots = adjust::tests::simulate(0, adjust::tests::FOUR).shots[..120].to_vec();
        let mut before = adjust::as_solved(&shots);
        // so that going on from it can be told from beginning anew
        before.poses.iter_mut().for_each(|p| p.t[0] += 1.5);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let [warm, cold] = [Some(&before), None].map(|w| one.install(|| adjust::fit(&shots, w, &Options::default())));
        assert_ne!(warm.poses[60].t, cold.poses[60].t);
        for (shown, next) in [(false, &warm), (true, &cold)] {
            let mut s: Scan<Arc<Shot>> = Scan::new(pool().unwrap(), When::Live);
            (s.shown, s.shots) = (shown, shots.clone());
            s.fitted = Some(Arc::new(Fitted { fit: before.clone(), levels: Levels::default(), confirmed: 7 }));
            assert_eq!(s.status((120, 0)).get("fit").is_some(), !shown);
            s.follow();
            let fit = s.job.take().expect("begun").join().ok().expect("done").fit;
            assert_eq!(fit.poses[60].t, next.poses[60].t, "shown: {shown}");
        }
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
