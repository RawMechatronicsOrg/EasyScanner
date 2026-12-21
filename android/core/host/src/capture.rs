//! Reading a capture, `easyscanner.capture.v1` (`docs/CAPTURE.md`): what a
//! phone's sensors gave over a stretch of time, kept raw, and the engine's
//! control log where the engine ran.
//!
//! The rules of the format a reader keeps:
//!
//! - `capture.json` is required and its `schema` must be the one known here;
//!   a folder without it (a hosted recording) is not a capture.
//! - Keys a reader does not know are ignored, and so are line kinds (`k`) it
//!   does not know: every struct here is `#[serde(default)]`, none denies
//!   unknown fields.
//! - Names that begin with `.` (a file being written) and anything else not
//!   in the format are skipped.
//! - Numbered files (`video_`, `imu_`, `clock_`, `still_`, `yuv_`) count from
//!   `0001`, at least four digits, without gaps; a gap is noted, not fatal.
//! - A `.jsonl` file's last line without its `\n` was being written when the
//!   writer died: it is dropped.
//!
//! What the reader finds wrong but can read past goes into
//! [`Capture::notes`].

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use scan_algo::imu_record::{self, Record};
use scan_algo::rolling::FrameMeta;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

pub const SCHEMA: &str = "easyscanner.capture.v1";
pub const CAPTURE_JSON: &str = "capture.json";
pub const ENGINE_LOG: &str = "engine.jsonl";
pub const STILLS: &str = "stills.jsonl";
pub const RUN_JSON: &str = "run.json";
pub const CALIBRATION_DIR: &str = "calibration";

/// A number as JSON has it, a whole one without its `.0`: what the phone
/// writes as an integer (a frame rate, an ISO) is written back as one.
fn whole<S: Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    match v {
        Some(x) if x.fract() == 0.0 && x.abs() < 9.0e15 => s.serialize_i64(*x as i64),
        Some(x) => s.serialize_f64(*x),
        None => s.serialize_none(),
    }
}

/// A name a capture's folder, a recording or a scan session may have: a
/// letter or digit, then up to 79 of `A-Z a-z 0-9 _ -`.
pub fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty() && b.len() <= 80 && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'-')
}

// ── capture.json ────────────────────────────────────────────────────────────

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct CaptureJson {
    pub schema: String,
    pub capture_id: String,
    pub started_utc: Option<String>,
    pub record: RecordInfo,
    pub device: Device,
    pub clocks: Clocks,
    /// `null` without a film.
    pub camera: Option<Camera>,
    /// `null` without IMU files.
    pub imu: Option<ImuInfo>,
    pub calibration: CalibrationInfo,
    pub source: Option<Value>,
}

/// `record`: how the capture was made.
#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RecordInfo {
    /// `device`, `hosted` or `stream`.
    pub mode: String,
    pub writer: Writer,
    #[serde(serialize_with = "whole")]
    pub chunk_s: Option<f64>,
    #[serde(serialize_with = "whole")]
    pub fps: Option<f64>,
    pub imu_hz: Option<u32>,
    pub film: bool,
    pub stills: bool,
    pub engine_log: bool,
    pub yuv: bool,
    pub analysis_size: Option<[u32; 2]>,
    pub rec_id: Option<String>,
    pub stream_id: Option<String>,
    pub address: Option<String>,
    pub session_id: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Writer {
    pub app: String,
    pub version: Option<String>,
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Device {
    pub platform: Option<String>,
    pub manufacturer: Option<String>,
    pub model: Option<String>,
    pub sdk: Option<i64>,
    pub app_version: Option<String>,
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Clocks {
    /// `realtime` or `unknown`.
    pub timestamp_source: Option<String>,
    /// `sensor` or `monotonic`; `null` without a film.
    pub video_timebase: Option<String>,
    pub boot_minus_mono_ns: Option<i64>,
    pub reference: Option<Value>,
}

/// The camera block (`docs/HOSTED.md`, "Camera block"), with what a capture
/// adds: the keys a replay uses, typed; the reader keeps no more of it.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Camera {
    pub camera_id: Option<String>,
    pub timestamp_source: Option<String>,
    pub video_pts: Option<String>,
    pub video_size: Option<[u32; 2]>,
    pub fps: Option<f64>,
    pub codec: Option<String>,
    pub chunk_s: Option<f64>,
    pub sensor_orientation: Option<i32>,
    pub exposure_ns: Option<i64>,
    pub iso: Option<f64>,
    pub focus_diopters: Option<f64>,
    /// The app's calibration when it holds at the film's focus (the keys of
    /// `live_intrinsics.json`).
    pub intrinsics: Option<Value>,
    pub geometry: Option<Value>,
    /// Absent where the writer does not know it.
    pub video_color: Option<VideoColor>,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct VideoColor {
    /// `full` or `limited`.
    pub range: Option<String>,
    /// `bt601`, `bt709` or `bt2020`.
    pub standard: Option<String>,
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ImuInfo {
    pub requested_hz: Option<u32>,
    pub sensors: Vec<Value>,
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(default)]
pub struct CalibrationInfo {
    pub files: Vec<String>,
    pub complete: bool,
}

// ── the film's sidecars ─────────────────────────────────────────────────────

/// `video_NNNN.json`: one record per frame of its MP4, in the MP4's order.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Sidecar {
    pub chunk: u32,
    pub file: String,
    pub codec: Option<String>,
    pub size: Option<[u32; 2]>,
    pub frames: Vec<FrameRecord>,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct FrameRecord {
    /// `SENSOR_TIMESTAMP`, camera clock.
    pub ts_ns: i64,
    pub frame_number: Option<i64>,
    pub exposure_ns: Option<i64>,
    pub iso: Option<f64>,
    pub skew_ns: Option<i64>,
    pub duration_ns: Option<i64>,
    pub focus_diopters: Option<f64>,
    pub physical_id: Option<String>,
    pub focal_length_mm: Option<f64>,
    pub lens_state: Option<String>,
    pub intrinsic: Option<[f64; 5]>,
}

impl FrameRecord {
    /// What the engine is given of the record ([`easyscanner_engine::Engine::process_with`]).
    pub fn meta(&self) -> FrameMeta {
        FrameMeta { exposure_ns: self.exposure_ns, skew_ns: self.skew_ns, duration_ns: self.duration_ns }
    }
}

/// One chunk of the film: its number, its MP4 (when it is there) and its
/// sidecar (when it is there).
#[derive(Clone, Debug)]
pub struct Chunk {
    pub n: u32,
    pub mp4: Option<PathBuf>,
    pub sidecar: Option<Sidecar>,
}

impl Chunk {
    pub fn records(&self) -> &[FrameRecord] {
        self.sidecar.as_ref().map_or(&[], |s| &s.frames)
    }
}

// ── clock exchanges ─────────────────────────────────────────────────────────

/// One `x` line of `clock_NNNN.jsonl` (`docs/HOSTED.md`, "clock_NNNN.jsonl").
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(default)]
pub struct ClockExchange {
    pub t1_ns: i64,
    pub t2_us: i64,
    pub t3_us: i64,
    pub t4_ns: i64,
    pub boot: Option<i64>,
}

impl ClockExchange {
    /// θ: the reference clock less the camera clock, ns.
    pub fn offset_ns(&self) -> f64 {
        ((self.t2_us as f64 * 1e3 - self.t1_ns as f64) + (self.t3_us as f64 * 1e3 - self.t4_ns as f64)) / 2.0
    }

    /// δ: the round trip less the reference's own time, ns.
    pub fn rtt_ns(&self) -> i64 {
        (self.t4_ns - self.t1_ns) - (self.t3_us - self.t2_us) * 1000
    }

    fn mid_ns(&self) -> i64 {
        self.t1_ns + (self.t4_ns - self.t1_ns) / 2
    }
}

/// The map from the camera clock to one reference clock, fitted to the
/// lower envelope of the exchanges: in each second of camera time the
/// exchange with the least round trip, then a line through those.
#[derive(Clone, Debug, PartialEq)]
pub struct ClockFit {
    /// The reference clock's `boot`.
    pub boot: Option<i64>,
    pub exchanges: usize,
    /// Exchanges the line was fitted to.
    pub used: usize,
    /// The camera time the line is anchored at (its first exchange), ns.
    pub t0_ns: i64,
    /// θ at `t0_ns`, ns.
    pub offset_ns: f64,
    /// How much faster the reference runs, parts per million.
    pub drift_ppm: f64,
    pub min_rtt_ns: i64,
    /// The used exchanges' distance from the line, ns.
    pub rms_ns: f64,
}

impl ClockFit {
    /// A camera time on the reference clock, µs.
    pub fn reference_us(&self, t_cam_ns: i64) -> f64 {
        let dt = (t_cam_ns - self.t0_ns) as f64;
        (t_cam_ns as f64 + self.offset_ns + self.drift_ppm * 1e-6 * dt) * 1e-3
    }
}

/// The fits of a capture's exchanges, one per reference clock: a new one
/// where `boot` changes or `t2_us` goes backwards.
pub fn fit_clock(xs: &[ClockExchange]) -> Vec<ClockFit> {
    let mut fits = Vec::new();
    let mut start = 0;
    for i in 1..=xs.len() {
        let split = i == xs.len() || xs[i].boot != xs[i - 1].boot || xs[i].t2_us < xs[i - 1].t2_us;
        if split {
            if let Some(f) = fit_one(&xs[start..i]) {
                fits.push(f);
            }
            start = i;
        }
    }
    fits
}

fn fit_one(xs: &[ClockExchange]) -> Option<ClockFit> {
    let first = xs.first()?;
    const WINDOW_NS: i64 = 1_000_000_000;
    // the least round trip of each second
    let mut best: BTreeMap<i64, &ClockExchange> = BTreeMap::new();
    for x in xs {
        let w = (x.t1_ns - first.t1_ns).div_euclid(WINDOW_NS);
        let e = best.entry(w).or_insert(x);
        if x.rtt_ns() < e.rtt_ns() {
            *e = x;
        }
    }
    let pts: Vec<(f64, f64)> = best.values().map(|x| ((x.mid_ns() - first.t1_ns) as f64, x.offset_ns())).collect();
    let n = pts.len() as f64;
    let (mt, mo) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    let stt: f64 = pts.iter().map(|p| (p.0 - mt).powi(2)).sum();
    let slope = if pts.len() > 1 && stt > 0.0 { pts.iter().map(|p| (p.0 - mt) * (p.1 - mo)).sum::<f64>() / stt } else { 0.0 };
    let at0 = mo - slope * mt;
    let rms = (pts.iter().map(|p| (p.1 - at0 - slope * p.0).powi(2)).sum::<f64>() / n).sqrt();
    Some(ClockFit {
        boot: first.boot,
        exchanges: xs.len(),
        used: pts.len(),
        t0_ns: first.t1_ns,
        offset_ns: at0,
        drift_ppm: slope * 1e6,
        min_rtt_ns: xs.iter().map(ClockExchange::rtt_ns).min().unwrap_or(0),
        rms_ns: rms,
    })
}

// ── stills ──────────────────────────────────────────────────────────────────

/// One line of `stills.jsonl`.
#[derive(Deserialize, Serialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Still {
    pub n: u32,
    pub file: String,
    pub ts_ns: i64,
    pub w: u32,
    pub h: u32,
    pub bytes: Option<u64>,
    pub sha256: Option<String>,
    pub exposure_ns: Option<i64>,
    #[serde(serialize_with = "whole")]
    pub iso: Option<f64>,
    pub focus_diopters: Option<f64>,
    pub physical_id: Option<String>,
    /// `timestamp` or `order`.
    pub paired: Option<String>,
    pub same_request: Option<bool>,
    pub id: Option<String>,
    /// Absent where the app's calibration does not hold at the still's focus.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intrinsics: Option<Value>,
    /// Hosted: the shot record as the phone gave it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shot: Option<Value>,
}

// ── engine.jsonl ────────────────────────────────────────────────────────────

/// A line of the engine's control log (`docs/CAPTURE.md`, "The engine's
/// log"). Lines of a kind not known here are skipped by the reader.
#[derive(Clone, Debug, PartialEq)]
pub enum LogLine {
    Open(LogOpen),
    Config(LogConfig),
    Cmd(LogCmd),
    Frame(LogFrame),
    Close(LogClose),
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct LogOpen {
    pub engine: String,
    pub engine_version: String,
    pub app_version: Option<String>,
    pub frame_out_header: usize,
    pub fresh: bool,
    /// The configuration in force; `null`: the engine's defaults.
    pub config: Value,
    pub imu: BTreeMap<i32, i64>,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct LogConfig {
    /// As given: an object, or a string when it was not JSON.
    pub config: Value,
    /// `ok` or the error.
    pub result: String,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct LogCmd {
    pub code: i32,
    pub name: Option<String>,
    pub arg: Option<String>,
    pub answer: String,
    /// `app`, `phone` or `host`.
    pub from: String,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct LogFrame {
    pub ts_ns: i64,
    pub w: usize,
    pub h: usize,
    /// `analysis` or `film`.
    pub src: String,
    /// What the engine was given of the frame's capture result; `None` for
    /// nothing (and in every log from before it was given any).
    pub meta: Option<FrameMeta>,
    /// By kind, the newest IMU sample given before this frame.
    pub imu: BTreeMap<i32, i64>,
    pub ev: u32,
    pub ms: Option<f64>,
    pub check: LogCheck,
    /// The calibration solve's outcome this frame took up: `solved`,
    /// `rejected`, `holds`, `drifted`.
    pub solve: Option<String>,
    /// The engine failed on this frame (after it may have changed its state).
    pub error: Option<String>,
}

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(default)]
pub struct LogCheck {
    pub corners: Option<u64>,
    pub gate: Option<u64>,
    pub points: Option<u64>,
}

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(default)]
pub struct LogClose {
    pub frames: u64,
}

impl LogLine {
    /// A line by its `k`; `None` for a kind not known here.
    pub fn parse(v: Value) -> Result<Option<LogLine>, String> {
        let k = v.get("k").and_then(Value::as_str).unwrap_or("").to_string();
        let typed = |v| -> Result<_, String> { Ok(Some(v)) };
        match k.as_str() {
            "open" => typed(LogLine::Open(from_value(v)?)),
            "config" => typed(LogLine::Config(from_value(v)?)),
            "cmd" => typed(LogLine::Cmd(from_value(v)?)),
            "frame" => typed(LogLine::Frame(from_value(v)?)),
            "close" => typed(LogLine::Close(from_value(v)?)),
            _ => Ok(None),
        }
    }
}

fn from_value<T: DeserializeOwned>(v: Value) -> Result<T, String> {
    serde_json::from_value(v).map_err(|e| e.to_string())
}

// ── run.json ────────────────────────────────────────────────────────────────

/// `run.json`: what the capture came to. Everything is optional: a hosted
/// capture's is the phone's, which knows no stills or engine.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RunJson {
    pub ended_utc: Option<String>,
    pub outcome: Option<String>,
    pub reason: Option<String>,
    pub video_chunks: Option<u32>,
    pub clock_chunks: Option<u32>,
    pub imu_chunks: Option<u32>,
    pub imu_samples: Option<u64>,
    pub imu_dropped: Option<u64>,
    pub film: Vec<Value>,
    pub physical_ids: Vec<String>,
    pub stills: Option<u32>,
    pub engine_frames: Option<u64>,
    pub yuv_chunks: Option<u32>,
    pub yuv_frames: Option<u64>,
    pub boot_minus_mono_ns_end: Option<i64>,
    pub stream: Option<Value>,
    /// Sentences for a person: what the writer had to give up by the close.
    pub notes: Vec<String>,
}

// ── the capture ─────────────────────────────────────────────────────────────

/// The IMU series: each file's header, and every record in file order.
#[derive(Clone, Debug, Default)]
pub struct Imu {
    pub headers: Vec<Value>,
    pub records: Vec<Record>,
}

impl Imu {
    /// The samples of one kind, in time order.
    pub fn kind(&self, kind: u32) -> Vec<Record> {
        let mut v: Vec<Record> = self.records.iter().filter(|r| r.kind == kind).copied().collect();
        v.sort_by_key(|r| r.t_ns);
        v
    }
}

#[derive(Clone, Debug, Default)]
pub struct Calibration {
    /// The files as they were at the open.
    pub files: Vec<PathBuf>,
    /// `close/`: the files whose contents differ at the close.
    pub close: Vec<PathBuf>,
}

impl Calibration {
    pub fn has(&self, name: &str) -> bool {
        self.files.iter().any(|f| f.file_name().is_some_and(|n| n == name))
    }
}

#[derive(Clone, Debug)]
pub struct Capture {
    pub dir: PathBuf,
    pub meta: CaptureJson,
    /// The film's chunks in order; a chunk with an MP4 or a sidecar.
    pub film: Vec<Chunk>,
    pub imu: Imu,
    pub clock: Vec<ClockExchange>,
    pub stills: Vec<Still>,
    pub calibration: Calibration,
    /// `None` without an `engine.jsonl`.
    pub engine_log: Option<Vec<LogLine>>,
    /// The raw frame files, `yuv_NNNN.bin`, in order.
    pub yuv: Vec<PathBuf>,
    pub run: Option<RunJson>,
    /// What the reader found wrong and read past, for a person.
    pub notes: Vec<String>,
}

impl Capture {
    pub fn open(dir: &Path) -> Result<Capture, String> {
        let meta_path = dir.join(CAPTURE_JSON);
        if !own_file(&meta_path) {
            return Err(format!("{}: no {CAPTURE_JSON}, not a capture", dir.display()));
        }
        let mut meta: CaptureJson = read_json(&meta_path)?;
        if meta.schema != SCHEMA {
            return Err(format!("{}: schema {:?}, this reader knows {SCHEMA}", meta_path.display(), meta.schema));
        }
        let mut notes = Vec::new();
        // names that become paths: only of the format's form
        if !valid_id(&meta.capture_id) {
            let folder = dir.file_name().map(|n| n.to_string_lossy().into_owned()).filter(|n| valid_id(n)).unwrap_or_else(|| "capture".into());
            notes.push(format!("{CAPTURE_JSON}: capture_id {:?} is not a capture's name: {folder} taken", meta.capture_id));
            meta.capture_id = folder;
        }
        if let Some(sid) = meta.record.session_id.take() {
            if valid_id(&sid) {
                meta.record.session_id = Some(sid);
            } else {
                notes.push(format!("{CAPTURE_JSON}: session_id {sid:?} is not a session's name: left out"));
            }
        }

        let mp4s = numbered(dir, "video", "mp4", &mut notes);
        let jsons = numbered(dir, "video", "json", &mut notes);
        let mut film: BTreeMap<u32, Chunk> = BTreeMap::new();
        for (n, p) in mp4s {
            film.entry(n).or_insert(Chunk { n, mp4: None, sidecar: None }).mp4 = Some(p);
        }
        for (n, p) in jsons {
            let s: Sidecar = read_json(&p)?;
            film.entry(n).or_insert(Chunk { n, mp4: None, sidecar: None }).sidecar = Some(s);
        }
        for c in film.values() {
            match (&c.mp4, &c.sidecar) {
                (Some(_), None) => notes.push(format!("video_{:04}.mp4 has no sidecar: its frames have no times", c.n)),
                (None, Some(_)) => notes.push(format!("video_{:04}.json has no film", c.n)),
                _ => {}
            }
        }

        let mut imu = Imu::default();
        for (_, p) in numbered(dir, "imu", "bin", &mut notes) {
            let (h, recs) = imu_record::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            imu.headers.push(h);
            imu.records.extend(recs);
        }

        let mut clock = Vec::new();
        for (_, p) in numbered(dir, "clock", "jsonl", &mut notes) {
            for v in jsonl(&p, &mut notes)? {
                if v.get("k").and_then(Value::as_str) == Some("x") {
                    clock.push(from_value(v).map_err(|e| format!("{}: {e}", p.display()))?);
                }
            }
        }

        let stills_path = dir.join(STILLS);
        let mut stills: Vec<Still> = Vec::new();
        if own_file(&stills_path) {
            for v in jsonl(&stills_path, &mut notes)? {
                let mut st: Still = from_value(v).map_err(|e| format!("{STILLS}: {e}"))?;
                // a still's file is still_NNNN.jpg beside stills.jsonl, nowhere else
                if !still_name(&st.file) {
                    let name = format!("still_{:04}.jpg", st.n);
                    notes.push(format!("{STILLS}: still {} names its file {:?}, not still_NNNN.jpg: {name} taken", st.n, st.file));
                    st.file = name;
                }
                stills.push(st);
            }
        }
        let still_files = numbered(dir, "still", "jpg", &mut notes);
        if still_files.len() != stills.len() {
            notes.push(format!("{} still files, {} lines in {STILLS}", still_files.len(), stills.len()));
        }

        let cal = dir.join(CALIBRATION_DIR);
        let calibration = Calibration { files: plain_files(&cal), close: plain_files(&cal.join("close")) };
        for name in &meta.calibration.files {
            if !calibration.has(name) {
                notes.push(format!("{CALIBRATION_DIR}/{name} is listed but not there"));
            }
        }

        let log_path = dir.join(ENGINE_LOG);
        let engine_log = if own_file(&log_path) {
            let mut lines = Vec::new();
            for (i, v) in jsonl(&log_path, &mut notes)?.into_iter().enumerate() {
                if let Some(l) = LogLine::parse(v).map_err(|e| format!("{ENGINE_LOG} line {}: {e}", i + 1))? {
                    lines.push(l);
                }
            }
            if !matches!(lines.first(), Some(LogLine::Open(_))) {
                return Err(format!("{ENGINE_LOG}: the first line is not its open line"));
            }
            if !matches!(lines.last(), Some(LogLine::Close(_))) {
                notes.push(format!("{ENGINE_LOG} has no close line: the engine did not close it"));
            }
            Some(lines)
        } else {
            None
        };

        let yuv = numbered(dir, "yuv", "bin", &mut notes).into_iter().map(|(_, p)| p).collect();

        let run_path = dir.join(RUN_JSON);
        let run: Option<RunJson> = if own_file(&run_path) { Some(read_json(&run_path)?) } else { None };
        for p in [&stills_path, &log_path, &run_path] {
            if fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
                notes.push(format!("{} is a link: skipped", file_name(p)));
            }
        }

        let mut c = Capture {
            dir: dir.to_path_buf(),
            meta,
            film: film.into_values().collect(),
            imu,
            clock,
            stills,
            calibration,
            engine_log,
            yuv,
            run,
            notes,
        };
        if c.run.is_none() {
            c.notes.push(format!("no {RUN_JSON}: the writer did not finish; the complete files are read"));
        } else if !c.complete() {
            c.notes.push(format!("{RUN_JSON} counts files that are not there"));
        }
        if let (Some(open), Some(end)) = (c.meta.clocks.boot_minus_mono_ns, c.run.as_ref().and_then(|r| r.boot_minus_mono_ns_end))
            && (end - open).abs() > 1_000_000
        {
            c.notes.push(format!(
                "the phone slept during the capture (boot minus monotonic {:+.1} ms from the open to the close): \
                 monotonic camera and film times cannot be joined to the IMU across the sleep",
                (end - open) as f64 * 1e-6
            ));
        }
        Ok(c)
    }

    /// `run.json` is there, and every numbered series it counts runs from
    /// `0001` up to its count.
    pub fn complete(&self) -> bool {
        let Some(run) = &self.run else { return false };
        let has = |prefix: &str, ext: &str, count: Option<u32>| {
            let found = numbered(&self.dir, prefix, ext, &mut Vec::new());
            count.is_none_or(|n| (1..=n).all(|i| found.iter().any(|(m, _)| *m == i)))
        };
        has("video", "mp4", run.video_chunks)
            && has("video", "json", run.video_chunks)
            && has("clock", "jsonl", run.clock_chunks)
            && has("imu", "bin", run.imu_chunks)
            && has("yuv", "bin", run.yuv_chunks)
    }

    /// `t_imu = t_cam + base`: 0 for a `realtime` camera, else the
    /// boot-minus-monotonic difference (`capture.json`, else the IMU files'
    /// header); `None` when it is not known. The calibrated offset
    /// (`imu_calib.json`) comes on top.
    pub fn camera_to_imu_base_ns(&self) -> Option<i64> {
        let source = self.meta.clocks.timestamp_source.as_deref().or(self.meta.camera.as_ref().and_then(|c| c.timestamp_source.as_deref()));
        if source == Some("realtime") {
            return Some(0);
        }
        self.meta.clocks.boot_minus_mono_ns.or_else(|| {
            self.imu.headers.iter().find_map(|h| h.get("boot_minus_mono_ns").and_then(Value::as_i64))
        })
    }

    /// The frame rate: the camera block's, else the one asked for.
    pub fn fps(&self) -> Option<f64> {
        self.meta.camera.as_ref().and_then(|c| c.fps).or(self.meta.record.fps).filter(|f| *f > 0.0)
    }

    /// The still taken at `ts_ns`.
    pub fn still_at(&self, ts_ns: i64) -> Option<&Still> {
        self.stills.iter().find(|s| s.ts_ns == ts_ns)
    }
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// A `.jsonl` file's objects. A last line without its `\n` is dropped (the
/// writer died while writing it); blank lines are skipped.
pub fn jsonl(path: &Path, notes: &mut Vec<String>) -> Result<Vec<Value>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let complete = match text.rfind('\n') {
        Some(i) => &text[..=i],
        None => "",
    };
    if complete.len() < text.len() {
        notes.push(format!("{}: a last line without its end, dropped", file_name(path)));
    }
    let mut out = Vec::new();
    for (i, l) in complete.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        match serde_json::from_str::<Value>(l) {
            Ok(v) if v.is_object() => out.push(v),
            // a line spoiled in the middle: the rest is still good
            Ok(_) => notes.push(format!("{} line {}: not a JSON object, skipped", file_name(path), i + 1)),
            Err(e) => notes.push(format!("{} line {}: {e}, skipped", file_name(path), i + 1)),
        }
    }
    Ok(out)
}

fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// A still's file name as `stills.jsonl` may give it: `still_NNNN.jpg`, at
/// least four digits, no folder.
fn still_name(name: &str) -> bool {
    name.strip_prefix("still_").and_then(|r| r.strip_suffix(".jpg")).is_some_and(|d| d.len() >= 4 && d.bytes().all(|b| b.is_ascii_digit()))
}

/// A regular file at `p`, not a link to one.
fn own_file(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file())
}

/// A regular file and not a link: a capture's files are its own.
fn plain_file(e: &fs::DirEntry) -> bool {
    e.file_type().is_ok_and(|t| t.is_file())
}

/// The files of a numbered series, `<prefix>_NNNN.<ext>`, by number. A gap
/// in the numbers is noted; so is a link, which is skipped.
pub fn numbered(dir: &Path, prefix: &str, ext: &str, notes: &mut Vec<String>) -> Vec<(u32, PathBuf)> {
    let mut found: Vec<(u32, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let digits = name.strip_prefix(prefix)?.strip_prefix('_')?.strip_suffix(ext)?.strip_suffix('.')?;
            let ok = digits.len() >= 4 && digits.bytes().all(|b| b.is_ascii_digit());
            if ok && e.file_type().is_ok_and(|t| t.is_symlink()) {
                notes.push(format!("{name} is a link: skipped"));
                return None;
            }
            (ok && plain_file(&e)).then(|| Some((digits.parse().ok()?, e.path())))?
        })
        .collect();
    // the canonical name of a number first (four digits or as few as it needs), then any other
    found.sort_by_key(|(n, p)| (*n, p.file_name().map(|f| f.len()).unwrap_or(0)));
    found.dedup_by(|b, a| {
        let dup = a.0 == b.0;
        if dup {
            notes.push(format!("{} and {} have one number: the first kept", file_name(&a.1), file_name(&b.1)));
        }
        dup
    });
    for (i, (n, _)) in found.iter().enumerate() {
        if *n != i as u32 + 1 {
            notes.push(format!("{prefix}_NNNN.{ext}: number {n} where {} was due", i + 1));
            break;
        }
    }
    found
}

/// The regular files of a folder, names beginning with `.` and links left
/// out, by name.
fn plain_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.') && plain_file(e))
        .map(|e| e.path())
        .collect();
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_fit_follows_the_lower_envelope_and_splits_on_a_new_reference() {
        // the reference runs 50 ppm fast, 7 s ahead; round trips of 2–2.6 ms
        // with one slow and lopsided exchange a second, which would put the
        // offset 14 ms off if the envelope took it
        let truth = |t_ns: i64| 7e9 + t_ns as f64 * (1.0 + 50e-6);
        let mut xs = Vec::new();
        for i in 0..100i64 {
            let t1 = 1_000_000_000 + i * 100_000_000;
            let (out, back) = if i % 10 == 3 { (30_000_000, 2_000_000) } else { (1_000_000 + (i % 7) * 50_000, 1_000_000 + (i % 7) * 50_000) };
            let t2 = truth(t1 + out) / 1e3;
            let t3 = t2 + 100.0;
            let t4 = t1 + out + 100_000 + back;
            xs.push(ClockExchange { t1_ns: t1, t2_us: t2.round() as i64, t3_us: t3.round() as i64, t4_ns: t4, boot: Some(1) });
        }
        // the reference restarts: another clock
        let mut later: Vec<ClockExchange> = xs.iter().take(5).map(|x| ClockExchange { boot: Some(2), ..*x }).collect();
        later.iter_mut().enumerate().for_each(|(i, x)| x.t1_ns += 20_000_000_000 + i as i64);
        xs.extend(later);
        let fits = fit_clock(&xs);
        assert_eq!(fits.len(), 2);
        let f = &fits[0];
        assert_eq!((f.exchanges, f.used, f.boot, f.min_rtt_ns), (100, 10, Some(1), 2_000_000));
        assert!((f.drift_ppm - 50.0).abs() < 1.0, "{f:?}");
        let t = 6_000_000_000i64;
        assert!((f.reference_us(t) - truth(t) / 1e3).abs() < 1.0, "{} vs {}", f.reference_us(t), truth(t) / 1e3);
        assert_eq!((fits[1].boot, fits[1].exchanges, fits[1].used, fits[1].drift_ppm), (Some(2), 5, 1, 0.0));
    }

    #[test]
    fn numbered_files_count_from_one_without_gaps() {
        let d = std::env::temp_dir().join(format!("es-host-numbered-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        for n in ["video_0001.mp4", "video_0002.mp4", "video_10000.mp4", ".video_0003.mp4.part", "video_001.mp4", "video_0004.mp4x", "video_00002.mp4"] {
            fs::write(d.join(n), b"").unwrap();
        }
        let mut notes = Vec::new();
        let found: Vec<(u32, PathBuf)> = numbered(&d, "video", "mp4", &mut notes);
        assert_eq!(found.iter().map(|(n, _)| *n).collect::<Vec<_>>(), [1, 2, 10000]);
        assert!(found[1].1.ends_with("video_0002.mp4"), "the canonical name kept");
        assert_eq!(notes, ["video_0002.mp4 and video_00002.mp4 have one number: the first kept", "video_NNNN.mp4: number 10000 where 3 was due"]);
        fs::remove_dir_all(&d).unwrap();
    }
}
