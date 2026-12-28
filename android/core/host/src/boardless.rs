//! The scan goes on where the board is out of sight: the camera's pose from
//! the scene's own texture, beside the engine, on a PC only.
//!
//! The engine is the phone's, and nothing in it changes. [`Follower`] is given
//! every frame with the engine's result. While the board is seen it finds the
//! print's real shape ([`easyscanner_track::board`]), the poses by that shape
//! and a map of what stands about ([`easyscanner_track::tracker`]); from then
//! on it has a pose for frames without the board too. Where it has one, the
//! result is written anew by it: the pose, the gate's word, which laser points
//! lie in the working volume and what is drawn. What reads the result after
//! (the phone's screen, a screen on this PC, [`crate::refine`], whose cloud
//! these points go into) takes a pose without the board for one of the
//! markers, which it is most like.
//!
//! What it must be told of the phone (the lens, how the sensors sit) is in
//! `boardless.json`, which `research/boardless/phone.py` makes from the film
//! the camera is calibrated on. `boardless.jsonl` in the engine's folder has a
//! line for every frame it was asked about.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

use easyscanner_engine::{FrameMeta, KIND_ACCEL, KIND_GYRO, YuvFrame, ev, h, layer};
use easyscanner_track::board::{self, Seen, Shape, View};
use easyscanner_track::geom::{Camera, Motion, STILL, V2, log};
use easyscanner_track::gyro::Gyro;
use easyscanner_track::image::{Grey, Mask};
use easyscanner_track::inertia::{Accelerometer, Inertia};
use easyscanner_track::mat::percentile;
use easyscanner_track::tracker::{Frame, How, Options as TrackOptions, Tracker};
use scan_algo::config::{self, Config};
use scan_algo::gate::{self, PointCounts, PointFate, Reject, Verdict};
use scan_algo::geom::{Intrinsics, M3, Pose, V3, add, euler_xyz_deg, mat_mul, mat_vec, norm, rodrigues, scale, sub, transpose};
use scan_algo::laser::{LaserColor, LaserDetector, LaserParams};
use scan_algo::overlay;
use scan_algo::stripe;
use scan_algo::volume::Volume;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::refine::{layer_points, pose_of};

pub const PHONE_JSON: &str = "boardless.json";
pub const PHONE_SCHEMA: &str = "easyscanner.boardless.v1";
pub const LOG_JSONL: &str = "boardless.jsonl";

/// The print's shape is found from so many views of it, …
const VIEWS: usize = 40;
/// … each turned or moved this far from the one before.
const VIEW_DEG: f64 = 1.5;
const VIEW_MM: f64 = 8.0;
/// Threads of the tracker's own: a frame's work is then done well before the next.
const THREADS: usize = 4;
/// The error of a pose without the board that its own reckoning does not see (mm, 1 sigma): the map's. Its median on the strobed
/// films of 2026-12-27.
const MAP_MM: f64 = 0.6;
/// The speed is taken over this long, s, and not from less than a third of it.
const SPEED_S: f64 = 0.2;
/// A hand turned the board when over this long, s, …
const MOVED_S: f64 = 0.25;
/// … it turned by so much, deg, more than the camera did by its gyroscope and than its poses may be off, in so many frames in a row.
const MOVED_DEG: f64 = 1.0;
const MOVED_FRAMES: usize = 3;

/// `boardless.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct Phone {
    schema: String,
    camera: Lens,
    gyroscope: GyroPlace,
    accelerometer: Option<AccPlace>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct Lens {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    dist: [f64; 5],
    width: f64,
    height: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct GyroPlace {
    axes: M3,
    late_s: f64,
    bias: V3,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct AccPlace {
    axes: M3,
    lever_mm: V3,
    late_s: f64,
}

impl Phone {
    pub fn read(path: &Path) -> Result<Phone, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let p: Phone = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if p.schema != PHONE_SCHEMA {
            return Err(format!("{}: schema {:?}, not {PHONE_SCHEMA}", path.display(), p.schema));
        }
        Ok(p)
    }

    fn lens(&self) -> Intrinsics {
        let c = self.camera;
        Intrinsics { fx: c.fx, fy: c.fy, cx: c.cx, cy: c.cy, dist: c.dist, width: c.width, height: c.height }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    /// `boardless.json`.
    pub phone: PathBuf,
    /// To try it out: the board gives poses for so many seconds of a scan and then no more, though the engine sees it. How far
    /// the poses without it are from those it would give is then told.
    pub board_s: Option<f64>,
    /// Wait for the print's shape where a live run looks for it on the side: a replay is then the same every time.
    pub wait: bool,
}

pub struct Follower {
    phone: Phone,
    board_s: Option<f64>,
    wait: bool,
    dir: PathBuf,
    cfg: Config,
    plane: Option<(V3, f64)>,
    /// Whether the engine's lens is the one the tracker was told of.
    lens_ok: bool,
    /// The camera clock's time that is 0 to the tracker, and how far the sensors' clock is ahead of it.
    base: Option<i64>,
    ahead: i64,
    pool: rayon::ThreadPool,
    size: (usize, usize),
    tracker: Option<Tracker>,
    laser: LaserDetector,
    meta: FrameMeta,
    /// A flash has lit a frame: those without one are dark.
    strobed: bool,
    views: VecDeque<View>,
    new_views: usize,
    finding: Option<JoinHandle<Option<Shape>>>,
    shape: Option<Arc<Shape>>,
    /// The print was moved since: it lies otherwise now, and its shape is to be found again.
    stale: bool,
    scanning: bool,
    /// When the board gave the first pose of the map, s.
    began: Option<f64>,
    /// The board's last rotations with their times and how far they may be off, and for how many frames they have not been the
    /// camera's.
    turns: VecDeque<(f64, M3, f64)>,
    moved: usize,
    /// The poses told of the last moments, and how many of them in a row passed the gate.
    way: VecDeque<(f64, Pose)>,
    good: u32,
    /// The points a reader of the results has been given since the engine's cloud was last emptied, and what that held after the
    /// last frame.
    raw: usize,
    engine_raw: usize,
    log: Option<BufWriter<File>>,
    /// Frames by the board, by the map and without a pose since the map began; how far those by the map were from the board's
    /// pose where that is known; what the tracker took, ms.
    counts: [usize; 3],
    off: Vec<f64>,
    ms: Vec<f64>,
    last: Value,
    pub notes: Vec<String>,
}

impl Follower {
    /// For an engine whose folder is `dir`, configured with `config`.
    pub fn new(o: &Options, dir: &Path, config: &Value) -> Result<Follower, String> {
        let phone = Phone::read(&o.phone)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(THREADS).thread_name(|i| format!("boardless-{i}")).build().map_err(|e| format!("boardless: {e}"))?;
        let path = dir.join(LOG_JSONL);
        let log = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut f = Follower {
            phone,
            board_s: o.board_s,
            wait: o.wait,
            dir: dir.to_path_buf(),
            cfg: Config::default(),
            plane: None,
            lens_ok: false,
            base: None,
            ahead: 0,
            pool,
            size: (0, 0),
            tracker: None,
            laser: LaserDetector::default(),
            meta: FrameMeta::default(),
            strobed: false,
            views: VecDeque::new(),
            new_views: 0,
            finding: None,
            shape: None,
            stale: false,
            scanning: false,
            began: None,
            turns: VecDeque::new(),
            moved: 0,
            way: VecDeque::new(),
            good: 0,
            raw: 0,
            engine_raw: 0,
            log: Some(BufWriter::new(log)),
            counts: [0; 3],
            off: Vec::new(),
            ms: Vec::new(),
            last: Value::Null,
            notes: Vec::new(),
        };
        if config.as_object().is_some_and(|c| !c.is_empty()) {
            f.configure(config);
        }
        Ok(f)
    }

    /// The configuration the engine was given.
    pub fn configure(&mut self, config: &Value) {
        match serde_json::from_value::<Config>(config.clone()) {
            Ok(c) => {
                // the sensors stamp the boot clock; a camera that does not lags it by the time the phone has slept
                self.ahead = if c.camera.timestamp_source == "realtime" { 0 } else { c.imu.boot_minus_mono_ns.unwrap_or(0) };
                self.cfg = c;
                self.reload();
            }
            Err(e) => self.note(format!("the configuration: {e}")),
        }
    }

    /// Said once, however often it comes up.
    fn note(&mut self, s: String) {
        let s = format!("boardless: {s}");
        if self.notes.len() < 32 && !self.notes.contains(&s) {
            self.notes.push(s);
        }
    }

    /// The engine's calibrations, as it loads them itself.
    fn reload(&mut self) {
        let id = &self.cfg.camera.id;
        let k = config::load_intrinsics(&self.dir, id).map(|f| f.intrinsics());
        self.plane = config::load_plane(&self.dir, id).filter(|p| k.is_some_and(|k| p.fits(&k))).map(|p| (p.n, p.d));
        self.lens_ok = k.is_some_and(|k| k.same_model(&self.phone.lens()));
        if k.is_some() && !self.lens_ok {
            self.note(format!("the camera's calibration is another than the one of {PHONE_JSON}: run phone.py on the film of this one"));
        }
    }

    pub fn imu(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        if self.tracker.is_none() {
            let g = self.phone.gyroscope;
            let acc = self.phone.accelerometer.map(|a| Inertia::new(Accelerometer::new(a.axes, a.lever_mm, a.late_s)));
            // a camera of the right size comes with the first frame
            let cam = Camera::new(&self.phone.lens(), self.phone.camera.width as usize, self.phone.camera.height as usize);
            self.tracker = Some(self.pool.install(|| Tracker::new(cam, Some(Gyro::new(g.axes, g.late_s, g.bias)), acc, TrackOptions::default())));
        }
        let Some(first) = ts.first() else { return };
        let base = *self.base.get_or_insert(first - self.ahead);
        let Some(t) = &mut self.tracker else { return };
        for (t_ns, v) in ts.iter().zip(xyz.chunks_exact(3)) {
            let (at, v) = ((t_ns - self.ahead - base) as f64 * 1e-9, [v[0] as f64, v[1] as f64, v[2] as f64]);
            match kind {
                KIND_GYRO => t.gyro.iter_mut().for_each(|g| g.push(at, v)),
                // m/s2 as Android has it
                KIND_ACCEL => t.inertia.iter_mut().for_each(|i| i.acc.push(at, scale(v, 1000.0))),
                _ => {}
            }
        }
    }

    /// The print's real shape, once found: where each corner is, by its number.
    pub fn shape(&self) -> Option<&Arc<Shape>> {
        self.shape.as_ref()
    }

    /// A frame the engine processed; `out`, its whole result, is written anew where this has a better pose. `cloud`: the dots
    /// to draw.
    pub fn frame(&mut self, f: &YuvFrame, ts_ns: i64, given: &FrameMeta, cloud: &[Vec<[f32; 3]>], out: &mut Vec<f32>) {
        let Some(engine) = out.get(h::CLOUD_RAW).map(|v| v.max(0.0) as usize) else { return };
        // it holds less than before: it was emptied. The count comes as an f32: whole up to 2^24, then in steps of 2, 4, …
        if engine + (engine >> 23) < self.engine_raw {
            (self.raw, self.engine_raw) = (0, 0);
        }
        if !self.follow(f, ts_ns, given, cloud, out) {
            // the engine's own points of this frame are what a reader gets
            self.raw += engine.saturating_sub(self.engine_raw);
        }
        self.engine_raw = engine;
        out[h::CLOUD_RAW] = self.raw as f32;
    }

    /// Whether `out` was written anew.
    fn follow(&mut self, f: &YuvFrame, ts_ns: i64, given: &FrameMeta, cloud: &[Vec<[f32; 3]>], out: &mut Vec<f32>) -> bool {
        let Some(head) = out.get(..h::LEN) else { return false };
        if self.size != (f.width, f.height) {
            (self.size, self.meta) = ((f.width, f.height), FrameMeta::default());
        }
        if !given.is_empty() {
            self.meta = *given;
        }
        if head[h::EVENTS] as u32 & (ev::INTRINSICS_SAVED | ev::PLANE_SAVED) != 0 {
            self.reload();
        }
        let head = &out[..h::LEN];
        self.strobed |= given.flash_at_ns.is_some();
        let dark = self.strobed && given.flash_at_ns.is_none();
        let lens = self.phone.camera;
        if dark || !self.lens_ok || (f.width, f.height) != (lens.width as usize, lens.height as usize) || head[h::CALIB_ACTIVE] == 1.0 {
            return false;
        }
        let scanning = head[h::SCAN_ON] == 1.0;
        if scanning && !self.scanning {
            // what was put on the board since is not in the old map; and the board may lie otherwise
            self.restart();
            (self.counts, self.off, self.ms) = ([0; 3], Vec::new(), Vec::new());
            self.stale = true;
        }
        self.scanning = scanning;
        let base = *self.base.get_or_insert(ts_ns);
        let mid = self.meta.row_time_ns(ts_ns, 0.5 * (f.height as f64 - 1.0), f.height).unwrap_or(ts_ns);
        let t = (mid - base) as f64 * 1e-9;
        let readout = self.meta.skew().unwrap_or(0) as f64 * 1e-9;
        let by_board = self.by_board(out, t, readout);
        if self.shape.is_none() || out[h::PLANE_ACTIVE] == 1.0 {
            return false;
        }
        let Some(tracker) = &mut self.tracker else { return false };
        let began = match (self.began, &by_board) {
            (Some(b), _) => b,
            (None, Some(_)) => *self.began.insert(t),
            (None, None) => return false,
        };
        let blind = self.board_s.is_some_and(|s| t - began > s);
        let motion = |tracker: &Tracker, pose: &Pose| if readout == 0.0 { STILL } else { tracker.moving(pose, t, readout) };
        let board = by_board.as_ref().filter(|_| !blind).map(|b| (b.pose, motion(tracker, &b.pose)));
        let stripe = (self.cfg.laser.enabled && given.laser != Some(false)).then(|| stripe_mask(f, self.cfg.laser.laser_color()));
        let grey = Grey { w: f.width, h: f.height, px: f.y.chunks(f.y_stride).take(f.height).flat_map(|r| &r[..f.width]).copied().collect() };
        let o = self.pool.install(|| tracker.step(Frame { t, readout, grey, stripe }, board, None));
        let motion = o.pose.map_or(STILL, |p| motion(tracker, &p));
        self.counts[o.how as usize] += 1;
        self.ms.push(o.ms);
        let b = self.cfg.board;
        let off = match (&o.pose, &by_board, o.how) {
            (Some(p), Some(q), How::Map) => Some(board::off(p, &q.pose, b.width_mm(), b.height_mm())),
            _ => None,
        };
        self.off.extend(off);
        let rms = if o.how == How::Board { by_board.map_or(f64::NAN, |b| b.px) } else { o.rms };
        let mut anew = true;
        let verdict = match &o.pose {
            Some(p) => {
                let v = self.gate(p, t);
                self.place(f, given, p, &motion, o.how, rms, o.sure_mm, v, cloud, out);
                v
            }
            None => {
                (self.good, _) = (0, self.way.clear());
                // the engine may have one: it is not taken for the scan where the board is to give none
                if blind {
                    without(out);
                }
                anew = blind;
                Verdict::Reject(Reject::NoPose)
            }
        };
        let round = |v: f64, k: f64| if v.is_finite() { json!((v * k).round() / k) } else { Value::Null };
        self.last = json!({
            "pose": o.how, "points": o.points, "looked": o.looked, "ms": round(o.ms, 10.0), "sure_mm": round(o.sure_mm, 100.0),
            "off_mm": off.map(|v| round(v, 100.0)),
        });
        let mut line = json!({"ts_ns": ts_ns, "t_s": round(t, 1e6), "gate": verdict.name(), "wide": o.wide, "kept": o.kept, "px": round(rms, 1000.0)});
        if let (Some(l), Some(m)) = (line.as_object_mut(), self.last.as_object()) {
            l.extend(m.clone());
            if let Some(p) = o.pose {
                l.extend([("r".into(), json!(p.r)), ("t".into(), json!(p.t))]);
            }
        }
        self.say(&line);
        anew
    }

    /// A line of the log.
    fn say(&mut self, line: &Value) {
        if self.log.as_mut().is_some_and(|l| writeln!(l, "{line}").is_err()) {
            self.log = None;
            self.note(format!("{LOG_JSONL} cannot be written"));
        }
    }

    /// The map anew, from the board's next pose on.
    fn restart(&mut self) {
        if let Some(t) = &mut self.tracker {
            t.forget();
        }
        (self.began, self.good) = (None, 0);
        self.way.clear();
    }

    /// Whether a hand turns the board seen at `t`: the gyroscope did not feel that turn.
    fn turned_by_hand(&mut self, seen: &Seen, t: f64) -> bool {
        while self.turns.front().is_some_and(|q| t - q.0 > 2.0 * MOVED_S || q.0 >= t) {
            self.turns.pop_front();
        }
        self.turns.push_back((t, seen.pose.r, seen.turn_deg));
        let before = self.turns.iter().rev().find(|q| t - q.0 >= MOVED_S);
        if let (Some((t0, r0, deg)), Some(g)) = (before, self.tracker.as_ref().and_then(|k| k.gyro.as_ref()))
            && g.covers(*t0, t)
        {
            let apart = norm(log(&mat_mul(&mat_mul(&seen.pose.r, &transpose(r0)), &transpose(&g.turn(*t0, t))))).to_degrees();
            self.moved = if apart > MOVED_DEG + 3.0 * deg.hypot(seen.turn_deg) { self.moved + 1 } else { 0 };
        }
        self.moved >= MOVED_FRAMES
    }

    /// The board's pose in this frame by the print's shape; the frame joins the views the shape is found from.
    fn by_board(&mut self, out: &[f32], t: f64, readout: f64) -> Option<Seen> {
        if self.finding.as_ref().is_some_and(|j| self.wait || j.is_finished()) {
            match self.finding.take().and_then(|j| j.join().ok()).flatten() {
                Some(s) => {
                    let up = s.x.iter().zip(&s.found).filter(|(_, f)| **f).map(|(x, _)| -x[2]);
                    let (lo, hi) = up.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
                    self.notes.push(format!("boardless: the print lies {lo:+.1} to {hi:+.1} mm off flat; its corners agree to {:.2} px, {:.2} if it were flat", s.px, s.flat_px));
                    self.say(&json!({"t_s": t, "event": "the print's shape", "px": s.px, "flat_px": s.flat_px, "x": s.x, "found": s.found}));
                    self.shape = Some(Arc::new(s));
                    self.stale = false;
                    // the poses are other ones from here on: by up to a few tenths of a millimetre
                    self.restart();
                }
                None => self.note("the print's shape was not found from its views: more are taken".into()),
            }
            self.new_views = 0;
        }
        if out[h::DETECTED] != 1.0 || out[h::POSE_FROM_MARKERS] == 1.0 {
            return None;
        }
        let tracker = self.tracker.as_ref()?;
        let b = self.cfg.board;
        let squares = [b.squares_x, b.squares_y].map(|n| n.max(0) as usize);
        let cam = tracker.camera();
        let start = pose_of(out);
        let motion = |p: &Pose| if readout == 0.0 { STILL } else { tracker.moving(p, t, readout) };
        let px: Vec<V2> = layer_points(out, layer::CORNERS).iter().map(|p| p.map(f64::from)).collect();
        let corners = board::numbered(cam, &start, &motion(&start), squares, b.square_mm as f64, &px);
        let by = self.shape.as_ref().and_then(|s| s.pose(cam, &corners, &start, &motion(&start)));
        if by.is_some_and(|b| self.turned_by_hand(&b, t)) {
            if self.moved == MOVED_FRAMES {
                self.say(&json!({"t_s": t, "event": "the board was turned by hand"}));
                self.note("the board was turned by hand: what stands about it is mapped anew".into());
            }
            self.restart();
            self.views.clear();
            (self.new_views, self.stale) = (0, true);
            return None;
        }
        // a view of one moment only: a flash's, or of a camera that hardly moves
        let still = readout == 0.0 || (out[h::CAM_SPEED] < 15.0 && out[h::CAM_TURN] < 3.0);
        if still && corners.len() >= 20 {
            let far = self.views.back().is_none_or(|v| {
                norm(log(&mat_mul(&start.r, &transpose(&v.pose.r)))).to_degrees() > VIEW_DEG || norm(sub(start.camera_position(), v.pose.camera_position())) > VIEW_MM
            });
            if far {
                self.views.push_back(View { pose: start, corners });
                self.new_views += 1;
                if self.views.len() > VIEWS {
                    self.views.pop_front();
                }
            }
        }
        if (self.shape.is_none() || self.stale) && self.finding.is_none() && self.new_views >= VIEWS {
            self.find_shape();
        }
        by
    }

    fn find_shape(&mut self) {
        let Some(cam) = self.tracker.as_ref().map(|t| t.camera().clone()) else { return };
        let b = self.cfg.board;
        let drawn = board::drawn([b.squares_x, b.squares_y].map(|n| n.max(0) as usize), b.square_mm as f64);
        let views: Vec<View> = self.views.iter().cloned().collect();
        self.finding = std::thread::Builder::new().name("print-shape".into()).spawn(move || board::shape(&cam, &drawn, &views)).ok();
    }

    /// May the laser points of a frame at `pose` enter the cloud? The engine's rules on motion, over the poses told here.
    fn gate(&mut self, pose: &Pose, t: f64) -> Verdict {
        let g = self.cfg.gate;
        while self.way.front().is_some_and(|w| t - w.0 > SPEED_S || w.0 >= t) {
            self.way.pop_front();
        }
        self.way.push_back((t, *pose));
        if !g.enabled {
            return Verdict::Accept;
        }
        let why = match self.rates() {
            None => Some(Reject::Settling),
            Some((mm, _)) if mm > g.max_speed_mm_s => Some(Reject::Moving),
            Some((_, deg)) if deg > g.max_turn_deg_s => Some(Reject::Turning),
            _ => None,
        };
        self.good = if why.is_some() { 0 } else { self.good + 1 };
        match why {
            Some(r) => Verdict::Reject(r),
            None if self.good <= g.recover_frames => Verdict::Reject(Reject::Recovering),
            None => Verdict::Accept,
        }
    }

    /// How fast the camera goes and turns, mm/s and deg/s.
    fn rates(&self) -> Option<(f64, f64)> {
        let ((t0, a), (t1, b)) = (self.way.front()?, self.way.back()?);
        let dt = t1 - t0;
        (dt > SPEED_S / 3.0).then(|| (norm(sub(b.camera_position(), a.camera_position())) / dt, norm(log(&mat_mul(&b.r, &transpose(&a.r)))).to_degrees() / dt))
    }

    /// Writes `out` anew by the pose found.
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, f: &YuvFrame, given: &FrameMeta, pose: &Pose, motion: &Motion, how: How, rms: f64, sure_mm: f64, verdict: Verdict, cloud: &[Vec<[f32; 3]>], out: &mut Vec<f32>) {
        let b = self.cfg.board;
        let k = self.phone.lens();
        let vol = self.volume();
        let mut o = Rewrite::of(out);
        let by_map = how == How::Map;
        let (c, e) = (pose.camera_position(), euler_xyz_deg(&transpose(&pose.r)));
        for a in 0..3 {
            o.set(h::CAM_X + a, c[a]);
            o.set(h::ROLL + a, e[a]);
        }
        o.set(h::DETECTED, 1.0);
        o.set(h::DISTANCE, norm(pose.to_cam([0.5 * b.width_mm(), 0.5 * b.height_mm(), 0.0])));
        o.set(h::REPROJ_RMS, rms);
        o.set(h::POSE_FROM_MARKERS, by_map as u8 as f64);
        if by_map {
            o.set(h::POSE_SIGMA_MM, MAP_MM.hypot(sure_mm));
            o.set(h::POSE_MARGIN, f64::NAN);
        }
        if let Some((mm, deg)) = self.rates() {
            o.set(h::CAM_SPEED, mm);
            o.set(h::CAM_TURN, deg);
        }
        o.set(h::GATE_REASON, verdict.code());
        o.set(h::GATE_GOOD_RUN, self.good as f64);

        let draw = self.cfg.draw;
        let (nx, ny, sq) = (b.squares_x.max(0) as usize, b.squares_y.max(0) as usize, b.square_mm as f64);
        let mut segs = Vec::new();
        if draw.grid {
            overlay::board_grid(&k, pose, nx, ny, sq, &mut segs);
            o.segments(layer::GRID, &mut segs);
        }
        overlay::board_outline(&k, pose, nx, ny, sq, &mut segs);
        o.segments(layer::OUTLINE, &mut segs);
        if draw.axes {
            for (kind, seg) in [layer::AXIS_X, layer::AXIS_Y, layer::AXIS_Z].into_iter().zip(overlay::axes(&k, pose, 0.5 * b.width_mm().min(b.height_mm()))) {
                segs.extend(seg);
                o.segments(kind, &mut segs);
            }
        }
        if draw.volume {
            overlay::volume_edges(&k, pose, &vol, 4, &mut segs);
            o.segments(layer::VOLUME, &mut segs);
        }
        if draw.cloud {
            let mut pts = Vec::new();
            for (kind, dots) in layer::CLOUD_BY_LEVEL.into_iter().zip(cloud) {
                overlay::project_points(&k, pose, dots, &mut pts);
                o.points(kind, &mut pts);
            }
        }

        // the stripe, where the working volume is by this pose; as the engine does it
        let mut px = Vec::new();
        let lit = self.cfg.laser.enabled && given.laser != Some(false);
        let p = LaserParams { color: self.cfg.laser.laser_color(), thresh: self.cfg.laser.thresh, min_sat: self.cfg.laser.min_sat, ..LaserParams::default() };
        let found = lit && vol.roi(pose, &k, f.width, f.height).is_some_and(|roi| self.laser.detect(f, &roi, &p, &mut px));
        if !found {
            px.clear();
        }
        let mut layers: [Vec<[f32; 2]>; 4] = Default::default();
        let mut counts = PointCounts::default();
        if let Some((n, d)) = self.plane {
            let mass = self.laser.masses();
            let mut inside: Vec<Option<PointFate>> = vec![None; px.len()];
            stripe::to_laser_plane(&px, &k, n, d, |i, x| {
                if vol.contains(pose, pose.to_board(at_frame(motion, x, px[i][1] as f64, f.height))) {
                    let fate = gate::point_fate(&self.cfg.gate, verdict, x, n, mass.get(i).copied().unwrap_or(0.0));
                    inside[i] = Some(fate);
                    counts.add(fate);
                }
            });
            for (q, fate) in px.iter().zip(inside) {
                layers[match fate {
                    None => 0,
                    Some(PointFate::FrameGated) => 1,
                    Some(PointFate::PointGated(_)) => 2,
                    Some(PointFate::Kept) => 3,
                }]
                .push(*q);
            }
            for (kind, l) in [layer::LASER_OUT, layer::LASER_FRAME_GATED, layer::LASER_POINT_GATED, layer::LASER_IN].into_iter().zip(&mut layers) {
                o.points(kind, l);
            }
        } else {
            o.set(h::LASER_POINTS, px.len() as f64);
            o.points(layer::LASER_RAW, &mut px);
        }
        if self.plane.is_some() {
            o.set(h::LASER_POINTS, px.len() as f64);
        }
        o.set(h::LASER_STATE, if found { 2.0 } else if lit { 1.0 } else { 0.0 });
        o.set(h::IN_VOLUME, (counts.kept + counts.gated()) as f64);
        o.set(h::GATE_GATED, counts.gated() as f64);
        if self.scanning && verdict.is_accept() {
            self.raw += counts.kept;
        }
        *out = o.out;
    }

    fn volume(&self) -> Volume {
        let (b, v) = (self.cfg.board, self.cfg.volume);
        let height = if v.height_mm > 0.0 { v.height_mm } else { b.width_mm().max(b.height_mm()) };
        Volume { board_w: b.width_mm(), board_h: b.height_mm(), margin: v.margin_mm, height }
    }

    /// How it goes, for a program that watches.
    pub fn status(&self) -> Value {
        let mut s = self.last.clone();
        if s.is_null() {
            s = json!({"pose": Value::Null});
        }
        s["ready"] = json!(self.shape.is_some());
        s["views"] = json!(if self.shape.is_some() && !self.stale { VIEWS } else { self.new_views.min(VIEWS) });
        s["views_needed"] = json!(VIEWS);
        s["frames"] = json!({"board": self.counts[0], "map": self.counts[1], "lost": self.counts[2]});
        if let Some(t) = &self.tracker {
            let (points, known, _) = t.size();
            s["map_points"] = json!(points);
            s["map_known"] = json!(known);
        }
        s
    }

    /// The end: what to say of it.
    pub fn close(&mut self) -> Option<String> {
        if self.log.take().is_some_and(|mut l| l.flush().is_err()) {
            self.note(format!("{LOG_JSONL} could not be finished"));
        }
        let [board, map, lost] = self.counts;
        if board + map + lost == 0 {
            return None;
        }
        let q = |v: &mut Vec<f64>, p: f64| percentile(v, p);
        let (ms, ms_most) = (q(&mut self.ms, 50.0), q(&mut self.ms, 100.0));
        let mut s = format!("boardless: {board} frames by the board, {map} without it, {lost} without a pose; {ms:.1} ms a frame, {ms_most:.0} the longest");
        if !self.off.is_empty() {
            s += &format!("; without it {:.2} mm from the board's pose at the median, {:.2} in 95 of 100, {:.1} the worst", q(&mut self.off, 50.0), q(&mut self.off, 95.0), q(&mut self.off, 100.0));
        }
        Some(s)
    }
}

/// Takes the engine's pose out of its result, and what was made by it.
fn without(out: &mut Vec<f32>) {
    let mut o = Rewrite::of(out);
    for i in [h::CAM_X, h::CAM_Y, h::CAM_Z, h::ROLL, h::PITCH, h::YAW, h::DISTANCE, h::REPROJ_RMS, h::POSE_MARGIN, h::POSE_SIGMA_MM] {
        o.set(i, f64::NAN);
    }
    o.set(h::DETECTED, 0.0);
    o.set(h::GATE_REASON, Verdict::Reject(Reject::NoPose).code());
    o.set(h::IN_VOLUME, 0.0);
    *out = o.out;
}

/// A point of row `y`'s camera in the frame's.
fn at_frame(m: &Motion, x: V3, y: f64, height: usize) -> V3 {
    if m.readout == 0.0 {
        return x;
    }
    let tau = m.tau(y, height);
    mat_vec(&rodrigues(scale(m.w, tau)), add(x, scale(m.v, tau)))
}

/// A result being written anew: the header, and the layers that a pose does not change.
struct Rewrite {
    out: Vec<f32>,
}

impl Rewrite {
    fn of(from: &[f32]) -> Rewrite {
        let mut out = from[..h::LEN].to_vec();
        let mut at = h::LEN;
        while let Some(&[kind, stride, count]) = from.get(at..at + 3).and_then(|s| s.first_chunk::<3>()) {
            let end = at + 3 + stride as usize * count as usize;
            let Some(all) = from.get(at..end) else { break };
            if kind == layer::CORNERS {
                out.extend(all);
            }
            at = end;
        }
        Rewrite { out }
    }

    fn set(&mut self, i: usize, v: f64) {
        self.out[i] = v as f32;
    }

    /// Takes `pts` in, and empties it.
    fn points(&mut self, kind: f32, pts: &mut Vec<[f32; 2]>) {
        if !pts.is_empty() {
            self.out.extend([kind, 2.0, pts.len() as f32]);
            self.out.extend(pts.drain(..).flatten());
        }
    }

    fn segments(&mut self, kind: f32, segs: &mut Vec<[f32; 4]>) {
        if !segs.is_empty() {
            self.out.extend([kind, 4.0, segs.len() as f32]);
            self.out.extend(segs.drain(..).flatten());
        }
    }
}

/// Where the laser's stripe is: greener than red (or the other way), and than what is about it. It is seen in the chroma, a
/// pixel of which is two by two of the picture.
fn stripe_mask(f: &YuvFrame, color: LaserColor) -> Mask {
    let mut m = Mask::new(f.width, f.height, false);
    let (w, hgt) = (f.width / 2, f.height / 2);
    // green less red, of the camera's full-range BT.601
    let mut x = vec![0f32; w * hgt];
    for (y, row) in x.chunks_exact_mut(w).enumerate() {
        for (i, o) in row.iter_mut().enumerate() {
            let c = y * f.uv_stride + i * f.uv_pixel_stride;
            let (u, v) = (f.u[c] as f32 - 128.0, f.v[c] as f32 - 128.0);
            let green = -0.344 * u - 2.116 * v;
            *o = match color {
                LaserColor::Green => green,
                LaserColor::Red => -green,
                LaserColor::Auto => green.abs(),
            };
        }
    }
    // the mean of 21 x 21 about each, by sums over all before it
    const R: usize = 10;
    let mut sum = vec![0f64; (w + 1) * (hgt + 1)];
    for y in 0..hgt {
        let mut run = 0.0;
        for i in 0..w {
            run += x[y * w + i] as f64;
            sum[(y + 1) * (w + 1) + i + 1] = sum[y * (w + 1) + i + 1] + run;
        }
    }
    const WIDER: usize = 3;
    for y in 0..hgt {
        let (a, b) = (y.saturating_sub(R), (y + R + 1).min(hgt));
        for i in 0..w {
            let v = x[y * w + i];
            if v <= 20.0 {
                continue;
            }
            let (l, r) = (i.saturating_sub(R), (i + R + 1).min(w));
            let mean = (sum[b * (w + 1) + r] - sum[a * (w + 1) + r] - sum[b * (w + 1) + l] + sum[a * (w + 1) + l]) / ((b - a) * (r - l)) as f64;
            if v as f64 - mean > 14.0 {
                for q in y.saturating_sub(WIDER)..(y + WIDER + 1).min(hgt) {
                    m.on[q * m.w + i.saturating_sub(WIDER)..q * m.w + (i + WIDER + 1).min(w)].fill(true);
                }
            }
        }
    }
    m
}
