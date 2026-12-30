//! Replaying a capture through the engine the phone runs
//! (`docs/CAPTURE.md`, "Replaying a log").
//!
//! With the engine's log (`engine.jsonl`) the replay gives a new engine the
//! same inputs in the same order: the configuration, every command (its
//! paths moved into the output folder) and every logged frame, with the IMU
//! samples the phone's engine had by then, and compares what the engine
//! answers with what the log says. Without a log it runs a script over every
//! frame of the capture: the camera calibration (checked when the capture's
//! `calibration/` holds one, else solved), the laser plane (when the engine
//! has none it can use) and a scan.
//!
//! The replay writes into a folder of its own, never into the capture:
//!
//! ```text
//! <out>/engine/          the engine's folder: calibration/'s files at the start, what it saved by the end
//! <out>/engine.jsonl     the replay's own control log
//! <out>/results.jsonl    one line per frame processed: the main values of its result
//! <out>/sessions/<name>/ the scan sessions it opened (laser.ply, scan.ply, frames.jsonl, …)
//! <out>/exports/<name>  clouds the log's EXPORT_PLY wrote, by the name it gave
//! ```
//!
//! A frame goes to the engine with what the log says the phone's engine was
//! given of its capture result (`Engine::process_with`; nothing, in a log
//! from before it was given anything), so the replay runs as the phone did.
//! Without a log a frame goes with nothing, as every capture's frames went
//! before the engine took any, unless `sidecar_meta` asks for its film
//! sidecar record's exposure, rolling-shutter skew and duration.
//!
//! A path in a logged command never reaches the engine as it is: a command
//! whose argument cannot be moved into the output folder (not an object of
//! the engine's argument, no file) is not run, and the replay says so.

use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use easyscanner_engine::{Engine, FrameMeta, KIND_ACCEL, KIND_GYRO, PhotoAddArg, PhotosStartArg, cmd, ev, h};
use easyscanner_stream::clock::{Fit, fits};
use scan_algo::imu_record::Record;
use serde::Serialize;
use serde_json::{Value, json};

use crate::boardless::{self, Boardless};
use crate::capture::{CAPTURE_JSON, Capture, LogCmd, LogFrame, LogLine, RUN_JSON};
use crate::film::Film;
use crate::flash::{self, Luma, Report};
use crate::live::{Tap, Tapped, empties};
use crate::refine::{Refiner, When};
use crate::strobe::Moment;
use crate::view::View;
use crate::yuv::{Clips, Colour, I420, MAX_SIDE};

/// The IMU samples a frame is given without a log: up to this long past
/// its time (about what a phone has been given when it processes a frame).
const IMU_LEAD_NS: i64 = 50_000_000;
/// The longest a replay waits for a calibration's solve.
const SOLVE_WAIT: Duration = Duration::from_secs(300);

/// Where the frames come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The raw frames where they hold a frame, else the film.
    Auto,
    Raw,
    Film,
}

/// A step of the run without a log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Check the camera calibration of `calibration/`, or solve one.
    Calib,
    /// Calibrate the laser plane, unless the engine has one it can use.
    Plane,
    /// A scan into a session, to the end of the capture.
    Scan,
}

impl Step {
    pub fn named(s: &str) -> Option<Step> {
        match s {
            "calib" => Some(Step::Calib),
            "plane" => Some(Step::Plane),
            "scan" => Some(Step::Scan),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Step::Calib => "calib",
            Step::Plane => "plane",
            Step::Scan => "scan",
        }
    }
}

pub struct Options {
    pub capture: PathBuf,
    pub out: PathBuf,
    pub source: Source,
    /// Without a log: the engine's configuration (the app's, as JSON); the
    /// camera's id, clock and focus come from the capture where it says none.
    pub config: Option<Value>,
    /// Without a log: the steps, in order.
    pub script: Vec<Step>,
    /// Replay a log opened on an engine that had already run (`fresh: false`).
    pub force: bool,
    /// Without a log: give each frame its film sidecar record's exposure,
    /// rolling-shutter skew and duration (`--sidecar-meta`). Off, a capture
    /// replays as it did before the engine took them.
    pub sidecar_meta: bool,
    /// Fit the scan's frames to each other beside the engine ([`crate::refine`]).
    pub adjust: When,
    /// Carry the scan on where the board is out of sight ([`crate::boardless`]); its points are in the fit's cloud, so there is
    /// a fit then, [`When::End`] where `adjust` says none.
    pub boardless: Option<boardless::Options>,
    /// With a log: each frame no sooner than it came to the camera, and one let go when the next is there before its turn, as a
    /// live run does: whether this PC keeps up.
    pub pace: bool,
    /// What is seen on this port of 127.0.0.1, as a live run gives it ([`crate::view`]).
    pub view: Option<u16>,
    /// What each frame's flash made of its picture, and what `--auto-flash` would have asked for: `flash.jsonl`, and a line of it.
    pub flash: bool,
}

/// How a replay of a log compares with it.
#[derive(Clone, Debug, Default)]
pub struct LogReport {
    pub fresh: bool,
    /// `fresh: false`: the replay's engine started from the capture's
    /// `calibration/` snapshot, not from what the phone's engine held.
    pub from_snapshot: bool,
    /// The processed frame (counted from 1) from which on every frame's
    /// events and check are as logged; `None`: the last one differs.
    pub as_logged_from: Option<usize>,
    /// Frames processed of the log, for `as_logged_from`.
    pub processed: usize,
    pub frames_logged: usize,
    /// Of the frames processed, those whose events and check values equal the log's.
    pub ev_equal: usize,
    pub check_equal: usize,
    pub answers: usize,
    pub answers_equal: usize,
    /// Commands not run: an argument whose paths could not be moved into
    /// the replay's folder, or a command a log never holds.
    pub not_run: usize,
    pub configs: usize,
    pub configs_equal: usize,
    /// Frames where the phone or the replay took up a calibration solve's
    /// outcome, and of those, where both took up the same.
    pub solves: usize,
    pub solves_equal: usize,
    /// The first few differences, for a person.
    pub differences: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub capture: String,
    /// The capture's clock fits, one per reference clock: for a stream's
    /// capture, the fit its live `run.json` gives.
    pub clock: Vec<Fit>,
    pub notes: Vec<String>,
    pub log: Option<LogReport>,
    /// Without a log: each step and the frame it was done at (a scan: the
    /// frame it started at; `None`: never).
    pub steps: Vec<(Step, Option<usize>)>,
    pub frames: usize,
    pub from_raw: usize,
    pub from_film: usize,
    /// Frames no file held.
    pub skipped: Vec<i64>,
    /// Paced: frames let go, this PC behind.
    pub behind: usize,
    pub imu_given: usize,
    /// Frames whose events say a calibration was saved or verified.
    pub saved: Vec<(i64, u32)>,
    pub cloud_points: u64,
    pub cloud_raw: u64,
    pub out: PathBuf,
}

const DIFFERENCES_KEPT: usize = 12;

impl Summary {
    fn differ(&mut self, what: String) {
        if let Some(r) = &mut self.log
            && r.differences.len() < DIFFERENCES_KEPT
        {
            r.differences.push(what);
        }
    }
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.capture)?;
        for n in &self.notes {
            writeln!(f, "  note: {n}")?;
        }
        if self.behind > 0 {
            writeln!(f, "  paced: {} frames let go, the next one there before their turn", self.behind)?;
        }
        match &self.log {
            Some(r) => {
                writeln!(
                    f,
                    "replay of engine.jsonl ({}, {} frames logged): {} processed ({} raw, {} film), {} in no file",
                    if r.fresh {
                        "fresh"
                    } else if r.from_snapshot {
                        "not fresh: started from calibration/"
                    } else {
                        "NOT fresh, forced"
                    },
                    r.frames_logged,
                    self.frames,
                    self.from_raw,
                    self.from_film,
                    self.skipped.len()
                )?;
                writeln!(
                    f,
                    "  as logged: events {}/{}, check {}/{}, answers {}/{}, configurations {}/{}{}",
                    r.ev_equal,
                    self.frames,
                    r.check_equal,
                    self.frames,
                    r.answers_equal,
                    r.answers,
                    r.configs_equal,
                    r.configs,
                    if r.not_run > 0 { format!("; {} commands not run", r.not_run) } else { String::new() }
                )?;
                if r.solves > 0 {
                    writeln!(f, "  calibration solves taken up as logged: {}/{}", r.solves_equal, r.solves)?;
                }
                if !r.fresh {
                    let from = match r.as_logged_from {
                        Some(1) => "every frame is as logged".to_string(),
                        Some(k) => format!("every frame from frame {k} of {} on is as logged; before it the comparison is approximate", r.processed),
                        None => "the last frame still differs: the whole comparison is approximate".to_string(),
                    };
                    writeln!(
                        f,
                        "  the phone's engine had run before its log opened: this replay started from the calibration/ snapshot \
                         and the IMU samples up to the open line's, not from what the phone's engine held (the tracker, the gate, \
                         a calibration under way); {from}"
                    )?;
                }
                for d in &r.differences {
                    writeln!(f, "  differs: {d}")?;
                }
            }
            None => {
                let steps: Vec<String> = self
                    .steps
                    .iter()
                    .map(|(s, at)| match (s, at) {
                        (_, None) => format!("{} not done", s.name()),
                        (Step::Scan, Some(i)) => format!("scan from frame {i}"),
                        (_, Some(i)) => format!("{} done at frame {i}", s.name()),
                    })
                    .collect();
                writeln!(
                    f,
                    "scripted run ({}): {} frames ({} raw, {} film), {} in no file",
                    steps.join(", "),
                    self.frames,
                    self.from_raw,
                    self.from_film,
                    self.skipped.len()
                )?;
            }
        }
        for (ts, e) in &self.saved {
            let what: Vec<&str> = [
                (ev::INTRINSICS_SAVED, "camera calibration saved"),
                (ev::INTRINSICS_VERIFIED, "camera calibration verified"),
                (ev::PLANE_SAVED, "laser plane saved"),
                (ev::IMU_CALIB_SAVED, "IMU calibration saved"),
            ]
            .into_iter()
            .filter(|(b, _)| e & b != 0)
            .map(|(_, w)| w)
            .collect();
            writeln!(f, "  at {ts}: {}", what.join(", "))?;
        }
        writeln!(f, "IMU samples given: {}; cloud: {} points confirmed of {}", self.imu_given, self.cloud_points, self.cloud_raw)?;
        write!(f, "out: {}", self.out.display())
    }
}

/// One line of `results.jsonl`.
#[derive(Serialize)]
struct ResultLine<'a> {
    ts_ns: i64,
    src: &'a str,
    w: usize,
    h: usize,
    detected: bool,
    corners: Option<u64>,
    /// The camera's centre in the board's frame (OpenCV's), mm.
    cam_mm: Option<[f64; 3]>,
    rpy_deg: Option<[f64; 3]>,
    reproj_px: Option<f64>,
    sigma_mm: Option<f64>,
    gate: Option<u64>,
    laser_px: Option<u64>,
    in_volume: Option<u64>,
    cloud_raw: Option<u64>,
    cloud_points: Option<u64>,
    ev: u32,
    ms: Option<f64>,
}

fn num(v: f32) -> Option<f64> {
    v.is_finite().then(|| (v as f64 * 1000.0).round() / 1000.0)
}

fn count(v: f32) -> Option<u64> {
    (v.is_finite() && v >= 0.0).then_some(v as u64)
}

fn triple(o: &[f32], i: usize) -> Option<[f64; 3]> {
    Some([num(o[i])?, num(o[i + 1])?, num(o[i + 2])?])
}

/// A path's last part, whichever separator it was written with, as a name
/// that stays inside the folder it is joined to.
pub(crate) fn base_name(s: &str) -> &str {
    match s.rsplit(['/', '\\']).find(|p| !p.is_empty()) {
        None | Some(".") | Some("..") => "x",
        Some(p) if p.contains(':') => "x",
        Some(p) => p,
    }
}

/// A command's JSON argument as the engine's own struct: only an object (a
/// struct would also be read from an array).
pub(crate) fn object<T: serde::de::DeserializeOwned>(arg: &str) -> Result<T, String> {
    let v: Value = serde_json::from_str(arg).map_err(|e| format!("not JSON: {e}"))?;
    if !v.is_object() {
        return Err("not a JSON object".into());
    }
    serde_json::from_value(v).map_err(|e| e.to_string())
}

/// `p`, or `p-2`, `p-3`, … when it is taken: the names made here are
/// taken in a row, so the first one free is found by doubling and halving,
/// in a few looks however many there are.
pub(crate) fn unused(p: PathBuf) -> PathBuf {
    unused_by(p, |p| p.exists())
}

/// [`unused`] for a cloud the engine is asked to export: the fitted one beside it may be there without it.
pub(crate) fn unused_export(p: PathBuf) -> PathBuf {
    unused_by(p, |p| p.exists() || p.with_file_name(crate::refine::exported(p)[2].clone()).exists())
}

fn unused_by(p: PathBuf, taken: impl Fn(&Path) -> bool) -> PathBuf {
    if !taken(&p) {
        return p;
    }
    let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let nth = |i: u64| if i < 2 { p.clone() } else { p.with_file_name(format!("{name}-{i}")) };
    // `lo` taken (1 is `p` itself), `hi` free
    let mut hi = 2;
    while taken(&nth(hi)) {
        hi *= 2;
    }
    let mut lo = hi / 2;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if taken(&nth(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    nth(hi)
}

/// One of two replays that run in turns, and what is known of its frames ([`crate::pair`]).
pub(crate) trait InTurn: Tap {
    /// By the script, though the capture has an engine's log.
    fn by_script(&self) -> bool;
    /// The engine, in this folder, is configured with this; before anything else is given to it.
    fn begin(&mut self, engine_dir: &Path, config: &Value) -> Result<(), String>;
    /// Before anything that comes with the frame at `ts_ns`.
    fn wait(&mut self, ts_ns: i64);
    /// Without a log: what lit the frame.
    fn lit(&self, ts_ns: i64, meta: &mut FrameMeta);
    fn flash(&self, ts_ns: i64) -> Option<Moment>;
}

struct Replay<'a> {
    cap: &'a Capture,
    out: PathBuf,
    engine: Engine,
    follow: Option<Boardless>,
    refine: Option<Refiner>,
    pair: Option<Box<dyn InTurn>>,
    source: Source,
    clips: Clips,
    film: Option<Film>,
    sidecar_meta: bool,
    gyro: Vec<Record>,
    accel: Vec<Record>,
    results: BufWriter<File>,
    /// The sessions the log opened: the phone's folder, the replay's.
    sessions: Vec<(String, PathBuf)>,
    exports: Vec<(String, PathBuf)>,
    /// A logged frame took a solve's outcome up: the next frame processed releases it.
    release_due: bool,
    /// Paced: when the first frame was given, and its time.
    pace: Option<Option<(Instant, i64)>>,
    view: Arc<View>,
    flash: Option<(BufWriter<File>, Report)>,
    s: Summary,
}

/// `p` with its longest existing part's links resolved, the rest appended.
pub(crate) fn resolved(p: &Path) -> PathBuf {
    let mut tail = Vec::new();
    let mut at = p.to_path_buf();
    loop {
        if let Ok(c) = fs::canonicalize(&at) {
            return tail.iter().rev().fold(c, |acc: PathBuf, n: &std::ffi::OsString| acc.join(n));
        }
        match (at.file_name().map(|n| n.to_os_string()), at.parent()) {
            (Some(n), Some(parent)) => {
                tail.push(n);
                at = parent.to_path_buf();
            }
            _ => return p.to_path_buf(),
        }
    }
}

pub fn run(o: &Options) -> Result<Summary, String> {
    run_in_turn(o, None)
}

/// [`run`], as one of two.
pub(crate) fn run_in_turn(o: &Options, mut pair: Option<Box<dyn InTurn>>) -> Result<Summary, String> {
    let mut cap = Capture::open(&o.capture)?;
    if pair.as_ref().is_some_and(|p| p.by_script()) {
        cap.engine_log = None;
    }
    let adjust = match o.adjust {
        _ if pair.is_some() => When::Off,
        When::Off if o.boardless.is_some() => if o.pace { When::Live } else { When::End },
        a => a,
    };
    // what the engine starts with, and whether the log can be replayed at all: before anything is written
    let (start, snapshot) = match &cap.engine_log {
        Some(lines) => {
            let LogLine::Open(open) = &lines[0] else { unreachable!("the reader checks the open line") };
            if !open.fresh && cap.calibration.files.is_empty() && !o.force {
                return Err("engine.jsonl was opened on an engine that had already run (fresh: false) and the capture has \
                            no calibration/ snapshot to start a new engine from: its replay is not the phone's run; --force \
                            replays it anyway"
                    .into());
            }
            ((!open.config.is_null()).then(|| open.config.to_string()), !open.fresh && !cap.calibration.files.is_empty())
        }
        None => {
            let mut cfg = script_config(&cap, o.config.clone().unwrap_or_else(|| json!({})));
            if adjust != When::Off || pair.is_some() {
                Refiner::needs(&mut cfg);
            }
            (Some(cfg.to_string()), false)
        }
    };
    let out = std::path::absolute(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let inside = std::path::absolute(&cap.dir).map_err(|e| e.to_string())?;
    // through links too: the capture's real folder against where out really is
    if out.starts_with(&inside) || resolved(&out).starts_with(resolved(&inside)) {
        return Err("the replay writes outside the capture: give --out another folder".into());
    }
    if out.exists() && fs::read_dir(&out).map_err(|e| format!("{}: {e}", out.display()))?.next().is_some() {
        return Err(format!("{} is not empty", out.display()));
    }
    let engine_dir = out.join("engine");
    fs::create_dir_all(&engine_dir).map_err(|e| format!("{}: {e}", engine_dir.display()))?;
    for f in &cap.calibration.files {
        let to = engine_dir.join(f.file_name().expect("a file"));
        fs::copy(f, &to).map_err(|e| format!("{}: {e}", f.display()))?;
    }
    let mut notes = cap.notes.clone();
    // what the writer had to give up, in its own words
    notes.extend(cap.meta.record.notes.iter().map(|n| format!("{CAPTURE_JSON}: {n}")));
    notes.extend(cap.run.iter().flat_map(|r| r.notes.iter()).map(|n| format!("{RUN_JSON}: {n}")));
    let given = start.as_deref().map_or(json!({}), |s| serde_json::from_str(s).unwrap_or(json!({})));
    let refine = Refiner::new(adjust, &engine_dir, &given)?;
    let follow = o.boardless.as_ref().map(|b| Boardless::new(b, &engine_dir, &given)).transpose()?;
    // configured before it reads the calibrations, so it reads them once, for the capture's camera
    let mut engine = match &start {
        Some(cfg) => match Engine::with_config(engine_dir.clone(), cfg) {
            Ok(e) => e,
            Err(e) => {
                notes.push(format!("the starting configuration: {e}"));
                Engine::new(engine_dir)?
            }
        },
        None => Engine::new(engine_dir)?,
    };
    let open = json!({"path": out.join("engine.jsonl"), "app_version": concat!("easyscanner-host ", env!("CARGO_PKG_VERSION"))});
    let answer = engine.command_from(cmd::LOG_OPEN, &open.to_string(), "host");
    if answer != "ok" {
        return Err(format!("the replay's own log: {answer}"));
    }
    if let Some(p) = &mut pair {
        p.begin(&out.join("engine"), &given)?;
    }
    let results = out.join("results.jsonl");
    let results = BufWriter::new(File::create(&results).map_err(|e| format!("{}: {e}", results.display()))?);
    let clips = if o.source == Source::Film { Clips::default() } else { Clips::index(&cap.yuv)? };
    let film = (o.source != Source::Raw && cap.film.iter().any(|c| c.mp4.is_some())).then(|| Film::new(&cap));
    let clock = fits(&cap.clock);
    let view = Arc::<View>::default();
    let _view = o.view.map(|p| crate::view::serve(p, view.clone())).transpose()?;
    let mut r = Replay {
        out: out.clone(),
        engine,
        follow,
        refine,
        pair,
        source: o.source,
        clips,
        film,
        sidecar_meta: o.sidecar_meta,
        gyro: cap.imu.kind(KIND_GYRO as u32),
        accel: cap.imu.kind(KIND_ACCEL as u32),
        results,
        sessions: Vec::new(),
        exports: Vec::new(),
        release_due: false,
        pace: o.pace.then_some(None),
        view,
        flash: o.flash.then(|| File::create(o.out.join("flash.jsonl")).map(|f| (BufWriter::new(f), Report::default()))).transpose().map_err(|e| format!("flash.jsonl: {e}"))?,
        s: Summary { capture: describe(&cap, &clock), clock, notes, out, ..Summary::default() },
        cap: &cap,
    };
    match &cap.engine_log {
        Some(lines) => r.follow(lines, snapshot)?,
        None => r.script(&o.script)?,
    }
    r.engine.command_from(cmd::LOG_CLOSE, "", "host");
    if let Some(b) = r.follow.take() {
        r.s.notes.extend(b.close());
    }
    // a session the engine closed by itself, or a log that ends in one
    if let Some(mut f) = r.refine.take() {
        r.s.notes.extend(f.close());
        r.s.notes.extend(f.notes);
    }
    r.results.flush().map_err(|e| e.to_string())?;
    if let Some((mut f, told)) = r.flash.take() {
        f.flush().map_err(|e| e.to_string())?;
        r.s.notes.push(told.told().unwrap_or_else(|| "no frame is told of a flash".into()));
    }
    r.s.notes.extend(r.clips.notes.iter().cloned());
    if let Some(f) = &r.film {
        r.s.notes.extend(f.notes.iter().cloned());
    }
    Ok(r.s)
}

/// The configuration of a run without a log: the given one, with the
/// camera as the capture has it where the given one says nothing.
fn script_config(cap: &Capture, mut cfg: Value) -> Value {
    let m = &cap.meta;
    let cam = m.camera.clone().unwrap_or_default();
    if !cfg.is_object() {
        cfg = json!({});
    }
    let set = |v: &mut Value, section: &str, key: &str, x: Option<Value>| {
        if let Some(x) = x.filter(|x| !x.is_null()) {
            let s = v.as_object_mut().expect("object").entry(section).or_insert_with(|| json!({}));
            if let Some(s) = s.as_object_mut() {
                s.entry(key).or_insert(x);
            }
        }
    };
    set(&mut cfg, "camera", "id", Some(json!(cam.camera_id.clone().unwrap_or_else(|| "0".into()))));
    let ts_source = m.clocks.timestamp_source.clone().or(cam.timestamp_source.clone());
    set(&mut cfg, "camera", "timestamp_source", ts_source.map(Value::from));
    set(&mut cfg, "camera", "focus_diopters", cam.focus_diopters.map(Value::from));
    let guess = cam.intrinsics.as_ref().map(|k| {
        json!({"fx": k["fx"], "fy": k["fy"], "cx": k["cx"], "cy": k["cy"], "dist": k["dist"], "width": k["width"], "height": k["height"]})
    });
    set(&mut cfg, "camera", "guess", guess);
    set(&mut cfg, "imu", "boot_minus_mono_ns", m.clocks.boot_minus_mono_ns.map(Value::from));
    cfg
}

/// One line on what the capture holds; the clock fit in whole µs, as a
/// stream's `run.json` has it.
fn describe(c: &Capture, fits: &[Fit]) -> String {
    let m = &c.meta;
    let records: usize = c.film.iter().map(|ch| ch.records().len()).sum();
    let clock = fits
        .iter()
        .map(|f| format!("{} exchanges, {} used, min round trip {} µs, rms {} µs", f.exchanges, f.used, f.min_rtt_us.round(), f.rms_us.round()))
        .collect::<Vec<_>>();
    format!(
        "capture {} ({}, written by {} {}): film {} chunks, {records} frames; raw frames: {} files; IMU {} samples; {} stills; calibration/: {}; clock: {}",
        m.capture_id,
        m.record.mode,
        m.record.writer.app,
        m.record.writer.version.as_deref().unwrap_or("?"),
        c.film.iter().filter(|ch| ch.mp4.is_some()).count(),
        c.yuv.len(),
        c.imu.records.len(),
        c.stills.len(),
        c.calibration.files.iter().filter_map(|p| p.file_name()).map(|n| n.to_string_lossy()).collect::<Vec<_>>().join(", "),
        if clock.is_empty() { "none".to_string() } else { clock.join("; ") },
    )
}

impl Replay<'_> {
    /// The frame of `ts_ns`, from the raw frames or the film as the source
    /// allows; `size` is what the engine got where the log says.
    fn frame(&mut self, ts_ns: i64, size: Option<(usize, usize)>) -> Result<Option<(I420, &'static str)>, String> {
        if self.source != Source::Film && self.clips.contains(ts_ns) {
            let f = self.clips.read(ts_ns).expect("held")?;
            if size.is_none_or(|s| s == (f.w, f.h)) {
                return Ok(Some((f, "analysis")));
            }
            self.s.notes.push(format!("raw frame {ts_ns} is {}x{}, the log says {size:?}", f.w, f.h));
        }
        if let Some(film) = &mut self.film {
            return Ok(film.frame(ts_ns, size)?.map(|f| (f, "film")));
        }
        Ok(None)
    }

    /// The samples of `kind` with `lo < t_ns ≤ hi`, to the engine.
    fn give_imu(&mut self, kind: i32, lo: Option<i64>, hi: i64) {
        let recs = if kind == KIND_GYRO { &self.gyro } else { &self.accel };
        let a = lo.map_or(0, |lo| recs.partition_point(|r| r.t_ns <= lo));
        let b = recs.partition_point(|r| r.t_ns <= hi);
        if a >= b {
            return;
        }
        let ts: Vec<i64> = recs[a..b].iter().map(|r| r.t_ns).collect();
        let xyz: Vec<f32> = recs[a..b].iter().flat_map(|r| r.v).collect();
        self.engine.imu_samples(kind, &ts, &xyz);
        if let Some(b) = &mut self.follow {
            b.imu(kind, &ts, &xyz);
        }
        if let Some(r) = &mut self.refine {
            r.imu(kind, &ts, &xyz);
        }
        if let Some(p) = &mut self.pair {
            p.imu(kind, &ts, &xyz);
        }
        self.s.imu_given += ts.len();
    }

    fn wait_for_solve(&self) {
        let t = Instant::now();
        while self.engine.calibration_solving() && t.elapsed() < SOLVE_WAIT {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// One frame through the engine, as the phone's JNI call does it: the
    /// result's events read, then cleared. Returns the result's header.
    fn step(&mut self, ts_ns: i64, f: &I420, src: &'static str, meta: &FrameMeta) -> Result<Vec<f32>, String> {
        let mut out = self.engine.process_with(&f.frame(), ts_ns, meta, src)?.to_vec();
        // what is said of the frame, and compared with a log, is the engine's own
        let o = out[..h::LEN].to_vec();
        if let Some(b) = &mut self.follow {
            let joined = || self.pair.as_ref().and_then(|p| p.preview());
            let dots = self.refine.as_ref().and_then(Refiner::preview).or_else(joined).map_or_else(|| self.engine.cloud_preview().1, |p| p.1);
            if b.is_lost() && let Some((pose, mm)) = self.pair.as_ref().and_then(|p| p.elsewhere()) {
                b.guess(&pose, mm);
            }
            b.frame(&f.frame(), ts_ns, meta, dots, self.refine.as_ref().and_then(Refiner::confirmed), &mut out);
            if let Some(r) = &mut self.refine {
                r.print(b.shape());
                r.parts(b.parts());
            }
        }
        if let Some(r) = &mut self.refine {
            r.frame(&f.frame(), ts_ns, meta, &out);
            if let Some(since) = self.follow.as_mut().and_then(Boardless::doubt) {
                self.s.notes.extend(r.doubt(since));
            }
        }
        if let Some(p) = &mut self.pair {
            let b = self.follow.as_mut();
            let (parts, doubt, shape) = b.map(|b| (b.parts(), b.doubt(), b.shape().cloned())).unwrap_or_default();
            p.frame(Tapped { ts_ns, meta: *meta, flash: p.flash(ts_ns), out: &out, frame: &f.frame(), parts, doubt, shape });
        }
        if let (Some((file, told)), Some(ns)) = (&mut self.flash, meta.flash_ns.filter(|ns| *ns > 0)) {
            let line = told.frame(ts_ns, (ns / 1000) as u32, Luma { w: f.w, h: f.h, y: &f.y, limited: false }, flash::sight(&out, self.follow.as_ref()));
            writeln!(file, "{line}").map_err(|e| e.to_string())?;
        }
        if self.view.asked() {
            self.view.frame(ts_ns, (f.w, f.h), [&f.y[..], &f.u, &f.v].concat(), Colour::CAMERA, &out, self.follow.as_ref().and_then(Boardless::part));
        }
        self.engine.clear_events();
        let e = o[h::EVENTS] as u32;
        if e & (ev::INTRINSICS_SAVED | ev::INTRINSICS_VERIFIED | ev::PLANE_SAVED | ev::IMU_CALIB_SAVED) != 0 {
            self.s.saved.push((ts_ns, e));
        }
        self.s.frames += 1;
        if src == "film" {
            self.s.from_film += 1;
        } else {
            self.s.from_raw += 1;
        }
        self.s.cloud_points = count(o[h::CLOUD_POINTS]).unwrap_or(0);
        self.s.cloud_raw = count(o[h::CLOUD_RAW]).unwrap_or(0);
        let line = ResultLine {
            ts_ns,
            src,
            w: f.w,
            h: f.h,
            detected: o[h::DETECTED] == 1.0,
            corners: count(o[h::N_CORNERS]),
            cam_mm: triple(&o, h::CAM_X),
            rpy_deg: triple(&o, h::ROLL),
            reproj_px: num(o[h::REPROJ_RMS]),
            sigma_mm: num(o[h::POSE_SIGMA_MM]),
            gate: count(o[h::GATE_REASON]),
            laser_px: count(o[h::LASER_POINTS]),
            in_volume: count(o[h::IN_VOLUME]),
            cloud_raw: count(o[h::CLOUD_RAW]),
            cloud_points: count(o[h::CLOUD_POINTS]),
            ev: e,
            ms: num(o[h::T_TOTAL_MS]),
        };
        serde_json::to_writer(&mut self.results, &line).map_err(|e| e.to_string())?;
        self.results.write_all(b"\n").map_err(|e| e.to_string())?;
        Ok(o)
    }

    /// What a command the engine ran means for the fit, noted.
    fn refined(&mut self, code: i32, arg: &str, answer: &str) {
        if let Some(said) = self.refine.as_mut().and_then(|r| r.after(code, arg, answer)) {
            self.s.notes.push(said);
        }
        if let Some(b) = &mut self.follow {
            b.after(code, arg, answer, if self.pair.is_some() { empties(code, arg, answer) } else { self.refine.as_ref().is_none_or(Refiner::is_empty) });
        }
        self.paired(code, arg, answer);
    }

    fn paired(&mut self, code: i32, arg: &str, answer: &str) {
        if let Some(p) = &mut self.pair {
            p.after(code, arg, answer);
        }
    }

    // ── with the engine's log ───────────────────────────────────────────

    /// The log's lines through a new engine (configured with the open
    /// line's configuration already). `snapshot`: the log was opened on an
    /// engine that had run, and the replay starts from `calibration/`.
    fn follow(&mut self, lines: &[LogLine], snapshot: bool) -> Result<(), String> {
        let LogLine::Open(open) = &lines[0] else { unreachable!("the reader checks the open line") };
        let frames_logged = lines.iter().filter(|l| matches!(l, LogLine::Frame(_))).count();
        self.s.log = Some(LogReport { fresh: open.fresh, from_snapshot: snapshot, frames_logged, ..LogReport::default() });
        if open.engine_version != env!("CARGO_PKG_VERSION") || open.frame_out_header != h::LEN {
            self.s.notes.push(format!(
                "the log's engine is {} {} with a result header of {}; this one is {} with {}",
                open.engine,
                open.engine_version,
                open.frame_out_header,
                env!("CARGO_PKG_VERSION"),
                h::LEN
            ));
        }
        // a solve's outcome is taken up where the log says the phone took it up, not where this machine finishes it
        self.engine.hold_solves(true);
        // what the phone's engine had been given before the log opened, as far as the IMU files hold it
        for kind in [KIND_GYRO, KIND_ACCEL] {
            if let Some(&hi) = open.imu.get(&kind) {
                self.give_imu(kind, None, hi);
            }
        }
        let mut prev = open.imu.clone();
        for (i, line) in lines.iter().enumerate().skip(1) {
            match line {
                LogLine::Config(c) => {
                    let given = match &c.config {
                        Value::String(s) => s.clone(),
                        v => v.to_string(),
                    };
                    let ok = self.engine.configure(&given).is_ok();
                    if ok {
                        let given = serde_json::from_str(&given).unwrap_or(Value::Null);
                        if let Some(b) = &mut self.follow {
                            b.configure(&given);
                        }
                        if let Some(r) = &mut self.refine {
                            r.configure(&given);
                        }
                    }
                    let r = self.s.log.as_mut().expect("set above");
                    r.configs += 1;
                    if ok == (c.result == "ok") {
                        r.configs_equal += 1;
                    } else {
                        self.s.differ(format!("configuration: logged {:?}, replayed {}", c.result, if ok { "ok" } else { "an error" }));
                    }
                }
                LogLine::Cmd(c) => self.command(c),
                LogLine::Frame(fl) => {
                    if let Some(p) = &mut self.pair {
                        p.wait(fl.ts_ns);
                    }
                    for kind in [KIND_GYRO, KIND_ACCEL] {
                        if let Some(&hi) = fl.imu.get(&kind) {
                            self.give_imu(kind, prev.get(&kind).copied(), hi);
                        }
                    }
                    prev.extend(fl.imu.iter().map(|(k, t)| (*k, *t)));
                    let next = || lines[i + 1..].iter().find_map(|l| if let LogLine::Frame(f) = l { Some(f.ts_ns) } else { None });
                    let late = self.pace.is_some() && self.late(fl.ts_ns, next());
                    self.logged_frame(fl, late)?;
                }
                LogLine::Close(_) => break,
                LogLine::Open(_) => {}
            }
        }
        Ok(())
    }

    /// Paced: waits for the frame's time, and whether the next one is there already.
    fn late(&mut self, ts_ns: i64, next: Option<i64>) -> bool {
        let Some(from) = &mut self.pace else { return false };
        let (t0, first) = *from.get_or_insert_with(|| (Instant::now(), ts_ns));
        let due = |ts: i64| Duration::from_nanos((ts - first).max(0) as u64);
        std::thread::sleep(due(ts_ns).saturating_sub(t0.elapsed()));
        next.is_some_and(|n| t0.elapsed() >= due(n))
    }

    /// `late`: decoded, and let go.
    fn logged_frame(&mut self, fl: &LogFrame, late: bool) -> Result<(), String> {
        if !(16..=MAX_SIDE).contains(&fl.w) || !(16..=MAX_SIDE).contains(&fl.h) {
            self.s.differ(format!("frame {}: logged as {}x{}, not a frame's size: skipped", fl.ts_ns, fl.w, fl.h));
            self.s.skipped.push(fl.ts_ns);
            return Ok(());
        }
        // the phone took a solve's outcome up at this frame (a log of an engine
        // before `solve` was logged says so only for a calibration saved or verified)
        self.release_due |= fl.solve.is_some() || fl.ev & (ev::INTRINSICS_SAVED | ev::INTRINSICS_VERIFIED) != 0;
        let Some((f, src)) = self.frame(fl.ts_ns, Some((fl.w, fl.h)))? else {
            self.s.skipped.push(fl.ts_ns);
            return Ok(());
        };
        if late {
            self.s.behind += 1;
            return Ok(());
        }
        if std::mem::take(&mut self.release_due) {
            self.wait_for_solve();
            self.engine.release_solve();
        }
        // what the phone's engine was given, no more: a replay runs as the phone did
        let stepped = self.step(fl.ts_ns, &f, src, &fl.meta.unwrap_or_default());
        let solve = self.engine.last_solve();
        if fl.solve.is_some() || solve.is_some() {
            let r = self.s.log.as_mut().expect("set");
            r.solves += 1;
            if fl.solve.as_deref() == solve {
                r.solves_equal += 1;
            } else {
                self.s.differ(format!("frame {}: solve {:?} logged, {solve:?} replayed", fl.ts_ns, fl.solve));
            }
        }
        let o = match stepped {
            Ok(o) => o,
            Err(e) => {
                let logged = fl.error.as_deref().map_or("did not".to_string(), |l| format!("failed too ({l})"));
                self.s.differ(format!("frame {}: the engine failed ({e}); on the phone it {logged}", fl.ts_ns));
                return Ok(());
            }
        };
        if let Some(l) = &fl.error {
            self.s.differ(format!("frame {}: the engine failed on the phone ({l}), not here", fl.ts_ns));
        }
        let e = o[h::EVENTS] as u32;
        let check = (count(o[h::N_CORNERS]), count(o[h::GATE_REASON]), count(o[h::CLOUD_RAW]));
        let r = self.s.log.as_mut().expect("set");
        r.processed += 1;
        if e == fl.ev && check == (fl.check.corners, fl.check.gate, fl.check.points) && fl.error.is_none() {
            r.as_logged_from = Some(r.as_logged_from.unwrap_or(r.processed));
        } else {
            r.as_logged_from = None;
        }
        if e == fl.ev {
            r.ev_equal += 1;
        } else {
            self.s.differ(format!("frame {}: events {} logged, {e} replayed", fl.ts_ns, fl.ev));
        }
        let r = self.s.log.as_mut().expect("set");
        if check == (fl.check.corners, fl.check.gate, fl.check.points) {
            r.check_equal += 1;
        } else {
            self.s.differ(format!("frame {}: corners, gate, points {:?} logged, {check:?} replayed", fl.ts_ns, fl.check));
        }
        Ok(())
    }

    fn command(&mut self, c: &LogCmd) {
        let name = c.name.clone().unwrap_or_else(|| c.code.to_string());
        let arg = match self.rewrite(c.code, c.arg.as_deref().unwrap_or("")) {
            Ok(a) => a,
            Err(why) => {
                // a path from the log never reaches the engine as it is
                let r = self.s.log.as_mut().expect("set");
                r.answers += 1;
                r.not_run += 1;
                self.s.differ(format!("{name}: not run: {why}"));
                return;
            }
        };
        let answer = self.engine.command_from(c.code, &arg, &c.from);
        self.refined(c.code, &arg, &answer);
        // the replay's paths back to the phone's, the longest first, so one never replaces part of another
        let mut paths: Vec<(String, String)> =
            self.sessions.iter().chain(&self.exports).map(|(orig, new)| (new.display().to_string(), orig.clone())).collect();
        paths.sort_by_key(|(new, _)| std::cmp::Reverse(new.len()));
        let mut said = answer.clone();
        for (new, orig) in &paths {
            said = said.replace(new, orig);
        }
        let r = self.s.log.as_mut().expect("set");
        r.answers += 1;
        if said == c.answer {
            r.answers_equal += 1;
        } else {
            self.s.differ(format!("{name}: {:?} logged, {said:?} replayed", c.answer));
        }
    }

    /// A command's argument with every path in it moved into the replay's
    /// folder, parsed as the engine's own argument and written again. An
    /// argument that cannot be (not an object, no file) is an error: the
    /// command is not run.
    fn rewrite(&mut self, code: i32, arg: &str) -> Result<String, String> {
        match code {
            cmd::PHOTOS_START => {
                let mut a: PhotosStartArg = object(arg)?;
                let orig = a.dir.display().to_string();
                // the same folder of the phone's is the same folder of the replay's
                let new = match self.sessions.iter().find(|(o, _)| *o == orig) {
                    Some((_, n)) => n.clone(),
                    None => {
                        let n = unused(self.out.join("sessions").join(base_name(&orig)));
                        self.sessions.push((orig, n.clone()));
                        n
                    }
                };
                a.dir = new;
                serde_json::to_string(&a).map_err(|e| e.to_string())
            }
            cmd::EXPORT_PLY => {
                if arg.trim().is_empty() {
                    return Err("no file".into());
                }
                let dir = self.out.join("exports");
                fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                let new = unused_export(dir.join(base_name(arg)));
                self.exports.push((arg.to_string(), new.clone()));
                Ok(new.display().to_string())
            }
            cmd::PHOTO_ADD => {
                let mut a: PhotoAddArg = object(arg)?;
                let session = self.sessions.iter().rev().find(|(orig, _)| a.file.starts_with(orig)).map(|(_, new)| new.clone());
                let pending = format!(".pending_{}.jpg", a.ts);
                let target = match &session {
                    Some(new) => new.join("photos").join(&pending),
                    // after its session closed: the engine drops it, as on the phone
                    None => self.out.join(".dropped").join(&pending),
                };
                if session.is_some() {
                    self.copy_still(a.ts, &target);
                }
                a.file = target;
                serde_json::to_string(&a).map_err(|e| e.to_string())
            }
            // never logged (CAPTURE.md): one in a log would close the replay's own log, or open one anywhere
            cmd::LOG_OPEN | cmd::LOG_CLOSE => Err("a log never holds LOG_OPEN or LOG_CLOSE".into()),
            _ => Ok(arg.to_string()),
        }
    }

    /// The still taken at `ts` copied to `to`, where the engine takes it from.
    fn copy_still(&mut self, ts: i64, to: &Path) {
        let Some(st) = self.cap.still_at(ts) else {
            self.s.notes.push(format!("PHOTO_ADD of a still at {ts} that the capture does not hold"));
            return;
        };
        let from = self.cap.dir.join(&st.file);
        // the capture's own file, not one a link leads to
        if !fs::symlink_metadata(&from).is_ok_and(|m| m.file_type().is_file()) {
            self.s.notes.push(format!("still {}: not a file of the capture's own: not copied", from.display()));
            return;
        }
        let copied = to.parent().map_or(Ok(()), fs::create_dir_all).and_then(|_| fs::copy(&from, to));
        if let Err(e) = copied {
            self.s.notes.push(format!("still {}: {e}", from.display()));
        }
    }

    // ── without a log ───────────────────────────────────────────────────

    fn script(&mut self, steps: &[Step]) -> Result<(), String> {
        let mut times: Vec<i64> = Vec::new();
        if self.source != Source::Film {
            times.extend(self.clips.timestamps());
        }
        if let Some(f) = &self.film {
            times.extend(f.timestamps());
        }
        times.sort_unstable();
        times.dedup();
        let base = self.cap.camera_to_imu_base_ns().unwrap_or_else(|| {
            self.s.notes.push("the camera's clock against the IMU's is not known: taken as the same".into());
            0
        });
        self.s.steps = steps.iter().map(|&s| (s, None)).collect();
        let mut at = 0;
        let mut scanning = false;
        self.enter(steps, &mut at, 0, &mut scanning);
        let mut given: [Option<i64>; 2] = [None, None];
        for (i, &ts) in times.iter().enumerate() {
            if let Some(p) = &mut self.pair {
                p.wait(ts);
            }
            self.wait_for_solve();
            let hi = ts + base + IMU_LEAD_NS;
            for (j, kind) in [KIND_GYRO, KIND_ACCEL].into_iter().enumerate() {
                if given[j].is_none_or(|g| g < hi) {
                    self.give_imu(kind, given[j], hi);
                    given[j] = Some(hi);
                }
            }
            let Some((f, src)) = self.frame(ts, None)? else {
                self.s.skipped.push(ts);
                continue;
            };
            // asked for: the capture result's numbers from the film's record of the frame, raw or not
            let record = self.film.as_ref().filter(|_| self.sidecar_meta).and_then(|fm| fm.record(ts));
            let mut meta = record.map(|r| FrameMeta { exposure_ns: r.exposure_ns, skew_ns: r.skew_ns, duration_ns: r.duration_ns, ..FrameMeta::default() }).unwrap_or_default();
            if let Some(p) = &self.pair {
                p.lit(ts, &mut meta);
            }
            let o = self.step(ts, &f, src, &meta)?;
            let e = o[h::EVENTS] as u32;
            let done = match steps.get(at) {
                Some(Step::Calib) => e & (ev::INTRINSICS_SAVED | ev::INTRINSICS_VERIFIED) != 0,
                Some(Step::Plane) => e & ev::PLANE_SAVED != 0,
                _ => false,
            };
            if done {
                self.s.steps[at].1 = Some(i);
                at += 1;
                self.enter(steps, &mut at, i + 1, &mut scanning);
            }
        }
        if scanning {
            let a = self.engine.command_from(cmd::PHOTOS_STOP, "", "host");
            self.s.notes.push(format!("scan closed: {a}"));
            self.refined(cmd::PHOTOS_STOP, "", &a);
        }
        Ok(())
    }

    /// Start step `at` before frame `frame`; a plane step is done at once
    /// when the engine has a plane it can use.
    fn enter(&mut self, steps: &[Step], at: &mut usize, frame: usize, scanning: &mut bool) {
        while let Some(&step) = steps.get(*at) {
            match step {
                Step::Calib => {
                    let code = if self.cap.calibration.has(scan_algo::config::INTRINSICS_FILE) { cmd::CALIB_CHECK } else { cmd::CALIB_START };
                    let answer = self.engine.command_from(code, "", "host");
                    self.paired(code, "", &answer);
                    return;
                }
                Step::Plane => {
                    if self.engine.has_usable_plane() {
                        self.s.steps[*at].1 = Some(frame);
                        *at += 1;
                        continue;
                    }
                    let answer = self.engine.command_from(cmd::PLANE_START, "", "host");
                    self.paired(cmd::PLANE_START, "", &answer);
                    return;
                }
                Step::Scan => {
                    // the session the phone made beside the capture, where it says, else the capture's name
                    let cap = self.cap;
                    let m = &cap.meta;
                    let id = m.record.session_id.as_deref().unwrap_or(&m.capture_id);
                    let id = if id.is_empty() { "scan" } else { base_name(id) };
                    let arg = json!({
                        "dir": unused(self.out.join("sessions").join(id)),
                        "session_id": id,
                        "started_utc": self.cap.meta.started_utc.clone().unwrap_or_default(),
                        "photos": false,
                        "fresh": true,
                    });
                    self.s.steps[*at].1 = Some(frame);
                    let opened = self.engine.command_from(cmd::PHOTOS_START, &arg.to_string(), "host");
                    self.refined(cmd::PHOTOS_START, &arg.to_string(), &opened);
                    let started = self.engine.command_from(cmd::SCAN_START, "", "host");
                    self.paired(cmd::SCAN_START, "", &started);
                    *scanning = opened.starts_with("photos on");
                    if !started.starts_with("scanning") {
                        self.s.notes.push(format!("scan: {started}"));
                    }
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unused_name_is_found_past_those_taken() {
        let d = std::env::temp_dir().join(format!("easyscanner-unused-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("x.ply");
        assert_eq!(unused(p.clone()), p);
        std::fs::write(&p, b"").unwrap();
        assert_eq!(unused(p.clone()), d.join("x.ply-2"));
        for i in 2..=100 {
            std::fs::write(d.join(format!("x.ply-{i}")), b"").unwrap();
        }
        assert_eq!(unused(p.clone()), d.join("x.ply-101"));
        // a name freed among them: a free one all the same
        std::fs::remove_file(d.join("x.ply-40")).unwrap();
        assert!(!unused(p.clone()).exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
