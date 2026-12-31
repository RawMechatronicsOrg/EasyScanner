//! The host of a live stream (docs/STREAM.md): a phone streams its frames,
//! its motion sensors and its clock exchanges to this PC, which writes them
//! as a capture (`record.mode` `stream`, [`crate::stream_capture`]),
//! decodes the frames as they come ([`crate::decode`]), runs the phone's
//! engine on them, and sends each result back.
//!
//! Both ways to connect: [`live`] drives a phone in hosted mode (identify,
//! lock, `POST /stream/open`, connect to its stream port, `POST
//! /stream/close`), the PC leading with a script; [`serve`] listens for
//! phones that connect on their own (phone-led), their screens leading the
//! engine with `CONFIG` and `COMMAND`.
//!
//! One stream, across its connections, is a [`Stream`]: three threads of
//! its own besides each connection's reading and writing threads
//! ([`easyscanner_stream::link`]):
//!
//! - the ingest thread takes every message in the order it came: writes the
//!   capture, feeds the decoder from the connection's first key frame on,
//!   hands the IMU and the commands to the engine, answers nothing it need
//!   not (pings are answered on the reading thread), and once a second
//!   sends `HOST_STATUS`, writes `stream.jsonl` and prints a line;
//! - the decoder's threads hand each decoded frame to the engine, the
//!   newest replacing one the engine has not taken;
//! - the engine thread takes the newest frame whenever it is free, as the
//!   phone's takes the newest image: first the commands that came, then
//!   every IMU sample of kinds 1 and 2 not yet given, then the frame; reads
//!   the result's events and clears them; sends `RESULT`, `CLOUD` when the
//!   preview was sampled anew, `MESSAGES`, `STILL_REQUEST`, `CALIBRATION`.
//!
//! The engine runs on a folder of its own beside the capture
//! (`<capture>.engine`), holding at the start the phone's calibration files
//! and nothing else, and logs into the capture's `engine.jsonl` from before
//! its first command or frame (`fresh`), so `easyscanner-host replay` gives
//! a new engine the same inputs: a replay of the capture is the live run.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use easyscanner_engine::{Engine, FrameMeta, KIND_ACCEL, KIND_GYRO, PhotosStartArg, YuvFrame, cmd, ev, h};
use easyscanner_stream::clock::{self, Exchange, Fit, RefClock};
use easyscanner_stream::framing::{Reader, Writer};
use easyscanner_stream::hello::{self, Expect, HandshakeError, Hello};
use easyscanner_stream::life::{self, KeyFrameGate, Liveness};
use easyscanner_stream::link::{self, Event, HostLink};
use easyscanner_stream::message::{CALIBRATION_FILES, Cloud, Dot, Frame, FrameOut, ImuSample, Json, Message, Side, ty, valid_stream_id};
use scan_algo::geom::Pose;
use serde_json::{Map, Value, json};

use crate::annexb::{self, Codec, ParamSets, Picture};
use crate::boardless::{self, Boardless, Parts};
use crate::capture::{CalibrationInfo, Clocks, Device, ImuInfo, RecordInfo, Writer as CaptureApp};
use crate::decode::{self, Decoded, Feed, LiveDecoder};
use crate::flash::{self, Luma};
use crate::hosted::Phone;
use crate::refine::{Refiner, When};
use crate::replay::{Step, base_name, object, unused, unused_export};
use crate::stream_capture::{Filed, Notes, StreamCapture};
use crate::strobe::{self, Light, Moment, Strobe};
use crate::view::View;
use crate::writer::{CaptureWriter, NewCapture, utc};
use crate::yuv::{Colour, Range};

/// The types a host that runs an engine reads: all of the phone's.
pub const ACCEPTS: [u8; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The clock fit holds once it has this many exchanges.
const FIT_EXCHANGES: usize = 10;
/// The engine gets at most the IMU samples of this long before its next
/// frame (a stream whose frames stopped keeps no more), and at most this many.
const IMU_KEEP_NS: i64 = 10_000_000_000;
const IMU_KEEP: usize = 16_384;
/// At most this many commands and configurations wait for the engine: one
/// more `COMMAND` is answered `refused` at once.
const MAX_CONTROLS: usize = 256;
/// A phone's commands make at most this many exports and photo sessions in
/// a stream's engine folder.
const MAX_EXPORTS: usize = 64;
const MAX_SESSIONS: usize = 64;

#[derive(Clone, Debug)]
pub struct LiveOptions {
    /// Captures go into `<out>/<capture_id>/`, each engine's folder beside it.
    pub out: PathBuf,
    /// The film's chunks, s.
    pub chunk_s: f64,
    /// The engine gets the film scaled down to this long side, when longer.
    pub max_side: Option<usize>,
    /// Hosted: the engine's configuration (the app's settings, JSON); its
    /// camera is the phone's `HELLO`'s `engine_camera` where it says none.
    pub config: Option<Value>,
    /// Hosted: the script's steps, in order.
    pub script: Vec<Step>,
    /// Fit the scan's frames to each other beside the engine ([`crate::refine`]).
    pub adjust: When,
    /// Carry the scan on where the board is out of sight ([`crate::boardless`]); its points are in the fit's cloud, so there is
    /// a fit then, [`When::Live`] where `adjust` says none.
    pub boardless: Option<boardless::Options>,
    /// Hosted: the scan takes photo keyframes, the phone's stills asked
    /// for with `STILL_REQUEST`.
    pub photos: bool,
    /// Hosted: a strobe board run in step with the phone's frames.
    pub strobe: Option<strobe::Options>,
    /// How long the camera takes from its first row to its last, in place of what the phone reports.
    pub readout_ns: Option<i64>,
    /// The calibration files are this folder's, not the phone's: read from it at the start, written to it as the engine saves them.
    pub calibrations: Option<PathBuf>,
    /// A line a second on the standard output.
    pub print: bool,
    /// A stream with no connection this long ends ([`life::GIVE_UP`]).
    pub give_up: Duration,
    /// At most this many `FRAME`s wait for the ingest thread: past them,
    /// video is dropped down to the next key frame, which is asked for.
    pub max_queued_frames: usize,
    /// At most this many bytes of messages wait for the ingest thread: past
    /// them the connection ends, as the phone's messages but video are never dropped.
    pub max_queued_bytes: usize,
    /// The disk that holds the captures keeps this much free: a chunk that
    /// would begin with less ends the stream, a still is not written.
    pub min_free_bytes: u64,
}

impl LiveOptions {
    pub fn new(out: PathBuf) -> LiveOptions {
        LiveOptions {
            out,
            chunk_s: 5.0,
            max_side: None,
            config: None,
            script: vec![Step::Calib, Step::Plane, Step::Scan],
            adjust: When::Off,
            boardless: None,
            photos: false,
            strobe: None,
            readout_ns: None,
            calibrations: None,
            print: true,
            give_up: life::GIVE_UP,
            max_queued_frames: 30,
            max_queued_bytes: 512 << 20,
            min_free_bytes: 512 << 20,
        }
    }
}

/// What gets a stream's frames after its engine and its tracker, in place of a fit of its own: where two phones are joined
/// ([`crate::pair`]).
pub trait Tap: Send {
    fn imu(&mut self, kind: i32, ts: &[i64], xyz: &[f32]);
    fn frame(&mut self, f: Tapped);
    /// A command the engine ran, as it was given it, and its answer.
    fn after(&mut self, code: i32, arg: &str, answer: &str);
    /// The cloud to draw, by level, and how many times it has changed; `None`: the engine's own.
    fn preview(&self) -> Option<(u64, &[Vec<[f32; 3]>])>;
    /// Where this camera was at the last frame given, by the other phone, and how far off that may be, mm.
    fn elsewhere(&self) -> Option<(Pose, f64)> {
        None
    }
}

/// A frame as a [`Tap`] gets it.
pub struct Tapped<'a> {
    pub ts_ns: i64,
    pub meta: FrameMeta,
    pub flash: Option<Moment>,
    /// The whole result, as [`crate::boardless`] left it.
    pub out: &'a [f32],
    pub frame: &'a YuvFrame<'a>,
    /// What [`Boardless`] says after this frame of its parts, of the board moved and of the print.
    pub parts: Parts,
    pub doubt: Option<i64>,
    pub shape: Option<Arc<easyscanner_track::board::Shape>>,
}

/// Whether what joins two phones holds no frame any more after this command.
pub(crate) fn empties(code: i32, arg: &str, answer: &str) -> bool {
    code == cmd::CLOUD_CLEAR || code == cmd::PHOTOS_START && answer.starts_with("photos on") && serde_json::from_str::<PhotosStartArg>(arg).is_ok_and(|a| a.fresh)
}

/// Who leads the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The host connects to the phone and runs its script.
    Hosted,
    /// The phone connects; its `CONFIG` and `COMMAND` drive the engine.
    PhoneLed,
}

/// How a stream ended, as `run.json`'s `stream.end` says it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    /// The phone's `END`, with its reason.
    Phone(String),
    /// The host ended it, for this reason.
    Host(String),
    /// No connection for 60 s, or the host gave up.
    Lost(String),
}

impl End {
    fn word(&self) -> &'static str {
        match self {
            End::Phone(_) => "end",
            End::Host(_) => "host",
            End::Lost(_) => "lost",
        }
    }

    fn reason(&self) -> &str {
        match self {
            End::Phone(r) | End::Host(r) | End::Lost(r) => r,
        }
    }
}

/// Median and 95th percentile.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spread {
    pub median: f64,
    pub p95: f64,
}

fn spread(v: &[f64]) -> Option<Spread> {
    if v.is_empty() {
        return None;
    }
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return None;
    }
    s.sort_by(f64::total_cmp);
    let at = |q: f64| s[((s.len() - 1) as f64 * q).round() as usize];
    Some(Spread { median: at(0.5), p95: at(0.95) })
}

fn spread_json(s: Option<Spread>) -> Value {
    s.map_or(Value::Null, |s| json!({"median": round2(s.median), "p95": round2(s.p95)}))
}

/// The stream's last second for a program of this PC: what the phone is told, and the line of `stream.jsonl` over it, whose
/// latencies say more.
fn second(status: &Value, line: &Value) -> Value {
    let mut all = status.clone();
    if let (Some(a), Some(l)) = (all.as_object_mut(), line.as_object()) {
        a.extend(l.clone());
    }
    all
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// What a stream came to.
#[derive(Clone, Debug, Default)]
pub struct StreamSummary {
    pub stream_id: String,
    pub capture: PathBuf,
    pub engine_dir: PathBuf,
    pub role: Option<Role>,
    pub end: Option<End>,
    pub outcome: String,
    pub connections: u32,
    pub frames_received: u64,
    /// `FRAME`s dropped because the host was behind.
    pub frames_dropped: u64,
    pub frames_written: u64,
    pub frames_decoded: u64,
    pub frames_processed: u64,
    /// Decoded frames a newer one replaced before the engine took them.
    pub frames_skipped: u64,
    pub key_frames_asked: u64,
    pub imu_samples: u64,
    pub stills: u32,
    pub results_sent: u64,
    pub clouds_sent: u64,
    /// From the exposure to the `FRAME`'s arrival, ms, through the clock fit.
    pub arrival_ms: Option<Spread>,
    /// From the `FRAME`'s arrival to its frame decoded, ms (host clock).
    pub decode_ms: Option<Spread>,
    pub engine_ms: Option<Spread>,
    /// From the exposure to its `RESULT` sent, ms, through the clock fit.
    pub result_ms: Option<Spread>,
    pub clock: Option<Fit>,
    pub clock_exchanges: usize,
    /// Hosted: each script step and the processed frame it was done at.
    pub steps: Vec<(Step, Option<u64>)>,
    pub notes: Vec<String>,
    /// Hosted: `/stream/close`'s answer.
    pub closed: Option<Value>,
}

impl fmt::Display for StreamSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |s: &Option<Spread>| s.map_or("-".to_string(), |s| format!("{:.1}/{:.1}", s.median, s.p95));
        writeln!(
            f,
            "stream {} ({}): capture {}",
            self.stream_id,
            match self.role {
                Some(Role::Hosted) => "hosted",
                Some(Role::PhoneLed) => "phone-led",
                None => "?",
            },
            self.capture.display()
        )?;
        writeln!(
            f,
            "  ended: {} ({}); outcome {}; {} connection(s)",
            self.end.as_ref().map_or("?", End::word),
            self.end.as_ref().map_or("", End::reason),
            self.outcome,
            self.connections
        )?;
        writeln!(
            f,
            "  frames: {} received ({} dropped, the host behind), {} written, {} decoded, {} processed ({} skipped by the engine), {} key frames asked",
            self.frames_received,
            self.frames_dropped,
            self.frames_written,
            self.frames_decoded,
            self.frames_processed,
            self.frames_skipped,
            self.key_frames_asked
        )?;
        writeln!(
            f,
            "  latency ms (median/p95): exposure to arrival {}, arrival to decoded {}, engine {}, exposure to result sent {}",
            ms(&self.arrival_ms),
            ms(&self.decode_ms),
            ms(&self.engine_ms),
            ms(&self.result_ms)
        )?;
        writeln!(
            f,
            "  sent: {} results, {} clouds; IMU {} samples; {} stills; clock {} exchanges{}",
            self.results_sent,
            self.clouds_sent,
            self.imu_samples,
            self.stills,
            self.clock_exchanges,
            self.clock.map_or(String::new(), |c| format!(", rms {:.0} µs, min round trip {:.2} ms", c.rms_us, c.min_rtt_us / 1000.0))
        )?;
        if !self.steps.is_empty() {
            let steps: Vec<String> = self
                .steps
                .iter()
                .map(|(s, at)| match (s, at) {
                    (_, None) => format!("{} not done", s.name()),
                    (Step::Scan, Some(i)) => format!("scan from frame {i}"),
                    (_, Some(i)) => format!("{} done at frame {i}", s.name()),
                })
                .collect();
            writeln!(f, "  script: {}", steps.join(", "))?;
        }
        if let Some(c) = &self.closed {
            writeln!(f, "  /stream/close: {c}")?;
        }
        for n in &self.notes {
            writeln!(f, "  note: {n}")?;
        }
        write!(f, "  engine folder: {}", self.engine_dir.display())
    }
}

// ── the shared state of one stream ──────────────────────────────────────────

enum Input {
    /// A connection's link, once its threads run.
    Link(u32, HostLink, String),
    Msg(u32, Message, i64),
    Closed(u32, Option<String>),
    /// The host ends the stream.
    End(End),
    /// A command given on the host, and who waits for the engine's answer.
    Command(i32, String, Option<mpsc::Sender<String>>),
    /// A line for `stream.jsonl`.
    Log(Value),
    /// The host cannot go on with the stream, for this reason: it ends, failed.
    Failed(String),
}

/// A frame fed to the decoder, by its unit number.
#[derive(Clone, Copy)]
struct Fed {
    ts_ns: i64,
    arrival_us: i64,
    /// The FRAME record's exposure, skew and duration, for the engine.
    meta: FrameMeta,
}

/// The newest decoded frame, waiting for the engine.
struct Ready {
    f: Decoded,
    ts_ns: i64,
    meta: FrameMeta,
    flash: Option<Moment>,
}

enum Control {
    Config(Json),
    Command(Json),
    Host(i32, String, Option<mpsc::Sender<String>>),
    Still(Json, Vec<u8>),
}

#[derive(Default)]
struct EngineIn {
    frame: Option<Ready>,
    controls: VecDeque<Control>,
    imu: Vec<ImuSample>,
    stop: bool,
}

#[derive(Default)]
struct Stats {
    received: u64,
    /// `FRAME`s dropped because the ingest thread was behind.
    dropped: u64,
    bytes: u64,
    written: u64,
    decoded: u64,
    processed: u64,
    skipped: u64,
    missing: u64,
    key_frames_asked: u64,
    results: u64,
    clouds: u64,
    decoder_errors: u64,
    /// This second's: (ts_ns, arrival µs) of each frame, decode ms, engine ms, (ts_ns, sent µs) of each result.
    w_arrival: Vec<(i64, i64)>,
    w_decode: Vec<f64>,
    w_engine: Vec<f64>,
    w_result: Vec<(i64, i64)>,
    w_bytes: u64,
    w_processed: u64,
    all_arrival: Vec<(i64, i64)>,
    all_decode: Vec<f64>,
    all_engine: Vec<f64>,
    all_result: Vec<(i64, i64)>,
}

struct Shared {
    stream_id: String,
    capture_id: String,
    capture_dir: PathBuf,
    engine_dir: PathBuf,
    role: Role,
    clock: RefClock,
    input: Mutex<mpsc::Sender<Input>>,
    sender: Mutex<Option<link::Sender>>,
    gate: Mutex<KeyFrameGate>,
    stats: Mutex<Stats>,
    /// The decoder session's units fed: session, unit → the frame.
    fed: Mutex<(u32, BTreeMap<u64, Fed>)>,
    engine_in: Mutex<EngineIn>,
    engine_cv: Condvar,
    fit: Mutex<Option<Fit>>,
    liveness: Mutex<Liveness>,
    /// The newest connection attached, set under `liveness`'s lock.
    latest: AtomicU32,
    /// What waits for the ingest thread: `FRAME`s, and the bytes of every message.
    queued_frames: AtomicUsize,
    queued_bytes: AtomicUsize,
    /// The ids of the `STILL_REQUEST`s whose `STILL` has not come.
    asked_stills: Mutex<BTreeSet<String>>,
    seen: Mutex<Seen>,
    strobe: OnceLock<Box<dyn Light>>,
    /// Set once somebody looks.
    view: Arc<View>,
    /// Held from taking pieces of the room until they are queued: an older one of a number is not to come after a newer.
    of_room: Mutex<()>,
    readout_ns: Option<i64>,
    calibrations: Option<PathBuf>,
    /// What the engine was configured with at the start.
    config: Value,
    done: Mutex<Option<StreamSummary>>,
    done_cv: Condvar,
}

/// The newest of what a status tells ([`Stream::status`]).
#[derive(Default)]
struct Seen {
    second: Value,
    messages: Value,
    /// How the fit of the frames goes, when there is one.
    adjust: Value,
    /// How the pose without the board goes, when it is looked for.
    boardless: Value,
    /// The newest result's header.
    header: Vec<f32>,
    /// Why the last connection was lost.
    lost: String,
}

/// The numbers of a result's header a status gives, by name.
const NUMBERS: [(&str, usize); 40] = {
    macro_rules! named { ($($n:ident)*) => { [$((stringify!($n), h::$n)),*] } }
    named!(
        FRAME_W FRAME_H DETECTED N_CORNERS N_MARKERS DISTANCE REPROJ_RMS POSE_MARGIN POSE_SIGMA_MM POSE_FROM_MARKERS FOCUS_PCT
        LASER_STATE LASER_POINTS IN_VOLUME CALIB_STATE CALIB_COUNT CALIB_TARGET CALIB_RMS K_OK
        PLANE_ACTIVE PLANE_LINES PLANE_TARGET PLANE_SPREAD PLANE_RMS PLANE_OK
        SCAN_ON CLOUD_POINTS CLOUD_RAW VOXELS VOXELS_CONFIRMED VOXELS_CONFLICT VOXELS_CARVED
        GATE_REASON GATE_ACCEPT_PCT CAM_SPEED CAM_TURN PHOTO_STATE PHOTO_COUNT IMU_STATE T_TOTAL_MS
    )
};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn send(&self, m: Message) -> bool {
        lock(&self.sender).as_ref().is_some_and(|s| s.send(m))
    }

    fn accepts(&self, t: u8) -> bool {
        lock(&self.sender).as_ref().is_some_and(|s| s.accepts(t))
    }

    /// A little more of the room to a phone that draws it: one message at a time, and none while enough is on its way
    /// ([`link::ROOM_ON_ITS_WAY`]). Asked with every frame and every finished clock exchange.
    fn more_of_room(&self, seen: Option<&easyscanner_stream::message::Pose>) {
        let Some(tx) = lock(&self.sender).clone() else { return };
        let _one = lock(&self.of_room);
        if tx.accepts(ty::ROOM)
            && let left @ 1.. = tx.room_left()
            && let Some(r) = self.view.next_of_room(left, seen)
        {
            tx.send(Message::Room(r));
        }
    }

    fn input(&self, i: Input) {
        let _ = lock(&self.input).send(i);
    }

    /// A decoder's event, on its thread: a frame to the engine, matched to
    /// its unit, the newest replacing one the engine has not taken.
    fn decoded(&self, session: u32, e: decode::Event) {
        match e {
            decode::Event::Frame(d) => {
                let (fed, undecoded) = {
                    let mut fed = lock(&self.fed);
                    if fed.0 != session {
                        return;
                    }
                    // units before this one that gave no frame did not decode
                    let undecoded = fed.1.range(..d.k).count();
                    let f = fed.1.remove(&d.k);
                    fed.1 = fed.1.split_off(&d.k);
                    (f, undecoded)
                };
                if undecoded > 0 {
                    self.ask_key_frame("a frame did not decode");
                }
                let Some(mut fed) = fed else { return };
                let luma = Luma { w: d.w, h: d.h, y: &d.planes, limited: d.colour.range == Range::Limited };
                let flash = self.strobe.get().and_then(|s| s.decoded(fed.ts_ns, luma, &mut fed.meta));
                let now_us = self.clock.now_us();
                {
                    let mut st = lock(&self.stats);
                    st.decoded += 1;
                    let ms = (now_us - fed.arrival_us) as f64 / 1000.0;
                    st.w_decode.push(ms);
                    st.all_decode.push(ms);
                }
                let mut ein = lock(&self.engine_in);
                if ein.frame.replace(Ready { f: d, ts_ns: fed.ts_ns, meta: fed.meta, flash }).is_some() {
                    lock(&self.stats).skipped += 1;
                }
                drop(ein);
                self.engine_cv.notify_all();
            }
            decode::Event::Error(line) => {
                if lock(&self.fed).0 == session {
                    lock(&self.stats).decoder_errors += 1;
                    log::info!("decoder: {line}");
                    self.ask_key_frame("the decoder reported an error");
                }
            }
            decode::Event::Ended(_) => {}
        }
    }

    /// A message the ingest thread took: no longer waiting.
    fn taken(&self, m: &Message) {
        if matches!(m, Message::Frame(_)) {
            self.queued_frames.fetch_sub(1, Ordering::SeqCst);
        }
        self.queued_bytes.fetch_sub(m.weight(), Ordering::SeqCst);
    }

    /// `KEY_FRAME`, at most once a second, and a line in `stream.jsonl`.
    fn ask_key_frame(&self, why: &str) {
        let now = Instant::now();
        if !lock(&self.gate).ask(now) {
            return;
        }
        if self.send(Message::KeyFrame) {
            lock(&self.stats).key_frames_asked += 1;
            self.input(Input::Log(Value::Object(log_line("key_frame", &self.clock, json!({"why": why})))));
        }
    }
}

/// What a panic said.
pub(crate) fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "a panic".into())
}

fn log_line(k: &str, clock: &RefClock, rest: Value) -> Map<String, Value> {
    let mut o = Map::new();
    o.insert("k".into(), json!(k));
    o.insert("t_host_us".into(), json!(clock.now_us()));
    if let Value::Object(r) = rest {
        o.extend(r);
    }
    o
}

/// One stream across its connections.
pub struct Stream {
    sh: Arc<Shared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    next_connection: Mutex<u32>,
    max_queued_frames: usize,
    max_queued_bytes: usize,
}

/// What the stream begins with: the phone's `HELLO` and, hosted, what the
/// host learned over HTTP.
pub struct Opening {
    pub hello: Hello,
    /// `http://<ip>:<port>` (hosted) or `tcp://<ip>:<port>` (phone-led).
    pub address: String,
    /// Hosted: `/stream/open`'s answer.
    pub open: Option<Value>,
    /// Hosted: the phone's calibration files from `GET /calibration`, byte for byte.
    pub calibration: Option<Vec<(String, Vec<u8>)>>,
    /// Hosted: `/status`'s `device`, for what the `HELLO` does not say.
    pub status_device: Option<Value>,
}

/// A capture's name: `yyyyMMdd-HHmmss-<6 hex of the stream>`, UTC; `-2`, `-3`, … where taken.
pub fn new_capture_id(out: &Path, stream_id: &str) -> String {
    let t: String = utc(SystemTime::now()).chars().filter(char::is_ascii_digit).collect();
    let short: String = stream_id.chars().filter(char::is_ascii_alphanumeric).take(6).collect();
    let base = format!("{}-{}-{short}", &t[..8], &t[8..14]);
    let mut id = base.clone();
    let mut i = 2;
    while out.join(&id).exists() || out.join(format!("{id}.engine")).exists() {
        id = format!("{base}-{i}");
        i += 1;
    }
    id
}

/// The host's `HELLO` for a stream written into `capture_id`.
pub fn host_hello(stream_id: &str, clock: &RefClock, capture_id: &str) -> Json {
    let engine = json!({"name": "easyscanner-core", "version": VERSION, "frame_out_header": h::LEN});
    hello::host_hello(stream_id, VERSION, &ACCEPTS, engine, clock.boot, capture_id, Map::new())
}

/// The engine's configuration of a hosted stream: the host's own, the
/// camera as the phone's `HELLO` gives it where the host's says nothing,
/// `imu.boot_minus_mono_ns` from its clocks.
fn hosted_config(given: Option<&Value>, hello: &Json) -> Value {
    let mut cfg = given.filter(|v| v.is_object()).cloned().unwrap_or_else(|| json!({}));
    let o = cfg.as_object_mut().expect("an object");
    if let Some(Value::Object(cam)) = hello.get("engine_camera") {
        let c = o.entry("camera").or_insert_with(|| json!({}));
        if let Some(c) = c.as_object_mut() {
            for (k, v) in cam {
                if !v.is_null() {
                    c.entry(k.clone()).or_insert(v.clone());
                }
            }
        }
    }
    if let Some(b) = hello.get("clocks").and_then(|c| c.get("boot_minus_mono_ns")).filter(|v| v.is_i64()) {
        let i = o.entry("imu").or_insert_with(|| json!({}));
        if let Some(i) = i.as_object_mut() {
            i.entry("boot_minus_mono_ns").or_insert(b.clone());
        }
    }
    cfg
}

/// `capture.json` of a stream (CAPTURE.md, STREAM.md "The capture the host writes").
fn stream_meta(o: &Opening, chunk_s: f64, boot: u32, files: &[String], complete: bool, stills: bool) -> NewCapture {
    let hj = &o.hello.json;
    let get = |k: &str| hj.get(k).cloned().unwrap_or(Value::Null);
    let dev = get("device");
    let sd = o.status_device.clone().unwrap_or(Value::Null);
    let text = |k: &str, alt: &str| dev.get(k).and_then(Value::as_str).or(sd.get(alt).and_then(Value::as_str)).map(str::to_string);
    let mut camera = get("camera");
    if let Some(c) = camera.as_object_mut() {
        c.insert("video_pts".into(), json!("sensor_timestamp_us"));
        c.insert("chunk_s".into(), json!(chunk_s));
    }
    let clocks = get("clocks");
    let imu = get("imu");
    NewCapture {
        started_utc: Some(utc(SystemTime::now())),
        record: RecordInfo {
            mode: "stream".into(),
            writer: CaptureApp { app: "easyscanner-host".into(), version: Some(VERSION.into()) },
            chunk_s: Some(chunk_s),
            fps: camera.get("fps").and_then(Value::as_f64),
            imu_hz: Some(imu.get("requested_hz").and_then(Value::as_u64).unwrap_or(0) as u32),
            film: true,
            stills,
            engine_log: true,
            yuv: false,
            analysis_size: None,
            rec_id: None,
            stream_id: Some(o.hello.stream_id.clone()),
            address: Some(o.address.clone()),
            session_id: None,
            notes: Vec::new(),
        },
        device: Device {
            platform: dev.get("platform").and_then(Value::as_str).map(str::to_string).or(Some("android".into())),
            manufacturer: text("manufacturer", "manufacturer"),
            model: text("model", "model"),
            sdk: dev.get("sdk").and_then(Value::as_i64).or(sd.get("sdk_int").and_then(Value::as_i64)),
            app_version: hj.str("app_version").map(str::to_string),
            phone_number: dev.get("phone_number").and_then(Value::as_i64),
        },
        clocks: Clocks {
            timestamp_source: clocks.get("timestamp_source").and_then(Value::as_str).map(str::to_string),
            // the film is timed by the records' ts_ns, whatever the encoder's timebase
            video_timebase: Some("sensor".into()),
            boot_minus_mono_ns: clocks.get("boot_minus_mono_ns").and_then(Value::as_i64),
            // the exchanges ran in the stream, against this host's clock
            reference: Some(json!({"kind": "stream", "boot": boot})),
        },
        camera: (!camera.is_null()).then_some(camera),
        imu: (!imu.is_null()).then(|| ImuInfo {
            requested_hz: imu.get("requested_hz").and_then(Value::as_u64).map(|v| v as u32),
            sensors: imu.get("sensors").and_then(Value::as_array).cloned().unwrap_or_default(),
        }),
        calibration: CalibrationInfo { files: files.to_vec(), complete },
        source: Some(json!({"address": o.address, "hello": Value::Object(hj.object().clone()), "open": o.open})),
    }
}

impl Stream {
    /// Opens the stream's capture and engine at its first `HELLO` and
    /// starts its threads; its connections are given with
    /// [`Stream::attach`].
    pub fn create(o: &LiveOptions, role: Role, capture_id: &str, clock: &RefClock, opening: Opening) -> Result<Arc<Stream>, String> {
        Stream::create_tapped(o, role, capture_id, clock, opening, None)
    }

    /// [`Stream::create`], its frames given to `tap` and not fitted here.
    pub fn create_tapped(o: &LiveOptions, role: Role, capture_id: &str, clock: &RefClock, opening: Opening, tap: Option<Box<dyn Tap>>) -> Result<Arc<Stream>, String> {
        if !(o.chunk_s.is_finite() && o.chunk_s > 0.0) {
            return Err(format!("chunk_s {}: a time above 0 is needed", o.chunk_s));
        }
        let hj = opening.hello.json.clone();
        let capture_dir = o.out.join(capture_id);
        let engine_dir = o.out.join(format!("{capture_id}.engine"));
        if engine_dir.exists() {
            return Err(format!("{} exists: each stream's engine gets a new folder", engine_dir.display()));
        }
        let w = CaptureWriter::create(&capture_dir)?;
        fs::create_dir_all(&engine_dir).map_err(|e| format!("{}: {e}", engine_dir.display()))?;
        // the calibration files: as the phone holds them (hosted, GET /calibration), else its HELLO's
        let mut notes = Vec::new();
        let (files, complete): (Vec<(String, Vec<u8>)>, bool) = match &opening.calibration {
            Some(f) => (f.clone(), true),
            None => {
                let mut v = Vec::new();
                if let Some(Value::Object(c)) = hj.get("calibration") {
                    for (name, content) in c {
                        if !CALIBRATION_FILES.contains(&name.as_str()) || !content.is_object() {
                            notes.push(format!("the HELLO's calibration {name:?} is not a calibration file: left out"));
                            continue;
                        }
                        let mut text = serde_json::to_string_pretty(content).map_err(|e| e.to_string())?;
                        text.push('\n');
                        v.push((name.clone(), text.into_bytes()));
                    }
                }
                (v, hj.get("calibration").is_some_and(Value::is_object))
            }
        };
        for (name, bytes) in &files {
            fs::write(engine_dir.join(name), bytes).map_err(|e| format!("{}: {e}", engine_dir.join(name).display()))?;
        }
        let camera = hj.get("camera").cloned().unwrap_or(Value::Null);
        let codec = camera.get("codec").and_then(Value::as_str).and_then(Codec::from_mime).unwrap_or_else(|| {
            notes.push("the HELLO's camera names no codec this host knows: taken as video/avc".into());
            Codec::Avc
        });
        let size = camera.get("video_size").and_then(Value::as_array).and_then(|a| Some([a.first()?.as_u64()? as u32, a.get(1)?.as_u64()? as u32]));
        let size = size.unwrap_or_else(|| {
            notes.push("the HELLO's camera has no video_size".into());
            [0, 0]
        });
        // Android's encoder takes a negative interval for key frames at the start only: the stall's cut counts 1 s
        let key_s = match camera.get("key_frame_interval_s").filter(|v| !v.is_null()) {
            Some(v) => match v.as_f64().filter(|k| k.is_finite() && *k > 0.0 && *k <= 3600.0) {
                Some(k) => k,
                None => {
                    notes.push(format!("the HELLO's key_frame_interval_s {v} is no interval to wait for: taken as 1 s"));
                    1.0
                }
            },
            None => 1.0,
        };
        let stills = opening.hello.accepts.contains(ty::STILL_REQUEST);
        let names: Vec<String> = files.iter().map(|(n, _)| n.clone()).collect();
        let meta = stream_meta(&opening, o.chunk_s, clock.boot, &names, complete, stills);
        let imu_head = hj.get("imu").cloned().unwrap_or(Value::Null);
        let mut cap = StreamCapture::open(w, &meta, &files, codec, size, o.chunk_s, key_s, imu_head)?;
        cap.min_free = o.min_free_bytes;
        cap.notes.extend(notes);

        // the engine: new, its log open before anything else
        let adjust = if tap.is_some() { When::Off } else if o.boardless.is_some() && o.adjust == When::Off { When::Live } else { o.adjust };
        let mut cfg = json!({});
        let mut engine = match role {
            Role::Hosted => {
                cfg = hosted_config(o.config.as_ref(), &hj);
                if adjust != When::Off || tap.is_some() {
                    Refiner::needs(&mut cfg);
                }
                Engine::with_config(engine_dir.clone(), &cfg.to_string())?
            }
            Role::PhoneLed => Engine::new(engine_dir.clone())?,
        };
        let refine = Refiner::new(adjust, &engine_dir, &cfg)?;
        let follow = o.boardless.as_ref().map(|b| Boardless::new(b, &engine_dir, &cfg)).transpose()?;
        let open = json!({"path": capture_dir.join(crate::capture::ENGINE_LOG), "app_version": format!("easyscanner-host {VERSION}")});
        let a = engine.command_from(cmd::LOG_OPEN, &open.to_string(), "host");
        if a != "ok" {
            return Err(format!("the engine's log: {a}"));
        }

        let (tx, rx) = mpsc::channel();
        let now = Instant::now();
        let sh = Arc::new(Shared {
            stream_id: opening.hello.stream_id.clone(),
            capture_id: capture_id.to_string(),
            capture_dir: capture_dir.clone(),
            engine_dir: engine_dir.clone(),
            role,
            clock: clock.clone(),
            input: Mutex::new(tx),
            sender: Mutex::new(None),
            gate: Mutex::new(KeyFrameGate::default()),
            stats: Mutex::new(Stats::default()),
            fed: Mutex::new((0, BTreeMap::new())),
            engine_in: Mutex::new(EngineIn::default()),
            engine_cv: Condvar::new(),
            fit: Mutex::new(None),
            liveness: Mutex::new(Liveness::new(now)),
            latest: AtomicU32::new(0),
            queued_frames: AtomicUsize::new(0),
            queued_bytes: AtomicUsize::new(0),
            asked_stills: Mutex::new(BTreeSet::new()),
            seen: Mutex::new(Seen::default()),
            strobe: OnceLock::new(),
            view: Arc::default(),
            of_room: Mutex::new(()),
            readout_ns: o.readout_ns,
            calibrations: o.calibrations.clone(),
            config: cfg,
            done: Mutex::new(None),
            done_cv: Condvar::new(),
        });
        let fallback = camera
            .get("video_color")
            .map(|vc| Colour {
                range: vc.get("range").and_then(Value::as_str).and_then(Colour::range_named).unwrap_or(Colour::FILM_DEFAULT.range),
                matrix: vc.get("standard").and_then(Value::as_str).and_then(Colour::matrix_named).unwrap_or(Colour::FILM_DEFAULT.matrix),
            })
            .unwrap_or(Colour::FILM_DEFAULT);
        let scale = o.max_side.and_then(|m| {
            let (w, h) = (size[0] as f64, size[1] as f64);
            let long = w.max(h);
            (long > m as f64 && m >= 16).then(|| {
                let r = m as f64 / long;
                let even = |x: f64| ((x * r / 2.0).round() as usize * 2).max(16);
                (even(w), even(h))
            })
        });
        let plan = Plan {
            script: if role == Role::Hosted { o.script.clone() } else { Vec::new() },
            photos: o.photos,
            has_intrinsics: engine_dir.join(scan_algo::config::INTRINSICS_FILE).exists(),
            started_utc: utc(SystemTime::now()),
            accepts_still: stills,
        };
        let eng_sh = sh.clone();
        let engine_thread = std::thread::Builder::new()
            .name("stream-engine".into())
            .spawn(move || {
                // a panic of the engine's ends the stream, failed, its capture written
                let r = panic::catch_unwind(AssertUnwindSafe(|| run_engine(&eng_sh, engine, follow, refine, tap, plan))).unwrap_or_else(|p| {
                    eng_sh.input(Input::Failed(format!("the engine failed: {}", panic_text(&*p))));
                    EngineReport::default()
                });
                // the ingest thread's summary takes these up
                let mut d = lock(&eng_sh.done);
                let s = d.get_or_insert_with(StreamSummary::default);
                s.steps = r.steps;
                s.notes.extend(r.notes.to_vec());
                s.frames_processed = r.processed;
            })
            .map_err(|e| e.to_string())?;
        let ing_sh = sh.clone();
        let print = o.print;
        let ingest = Ingest {
            sh: ing_sh.clone(),
            cap,
            codec,
            size: (size[0], size[1]),
            scale,
            fallback,
            params: None,
            decoder: None,
            session: 0,
            need_key: true,
            current: 0,
            link: None,
            closed_early: BTreeMap::new(),
            connections: 0,
            end: None,
            exchanges: Vec::new(),
            last_status: None,
            boot_mm: None,
            queue_ms: None,
            last_frame_number: None,
            hello_at: None,
            key_seen: false,
            print,
            give_up: o.give_up,
            failed: None,
            engine_thread: Some(engine_thread),
            started: Instant::now(),
            ticks: 0,
        };
        let ingest_thread = std::thread::Builder::new()
            .name("stream-ingest".into())
            .spawn(move || ingest.run(rx))
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(Stream {
            sh,
            threads: Mutex::new(vec![ingest_thread]),
            next_connection: Mutex::new(1),
            max_queued_frames: o.max_queued_frames,
            max_queued_bytes: o.max_queued_bytes,
        }))
    }

    /// The strobe that lights the stream's frames, given before its first
    /// connection: run in step with them, and dark at the stream's end.
    pub fn light_with(&self, s: impl Light + 'static) {
        let _ = self.sh.strobe.set(Box::new(s));
    }

    pub fn stream_id(&self) -> &str {
        &self.sh.stream_id
    }

    pub fn capture_id(&self) -> &str {
        &self.sh.capture_id
    }

    pub fn capture_dir(&self) -> &Path {
        &self.sh.capture_dir
    }

    /// A new connection may take this one's place: there is none, or it
    /// has been silent for 2 s.
    pub fn may_take_over(&self) -> bool {
        lock(&self.sh.liveness).may_take_over(Instant::now())
    }

    pub fn is_connected(&self) -> bool {
        lock(&self.sh.liveness).is_connected()
    }

    /// A connection for the stream has passed its `HELLO`: until it is
    /// attached, or for [`life::SILENCE`] if it never is, no other
    /// connection takes the stream.
    pub fn reserve(&self) {
        lock(&self.sh.liveness).connected(Instant::now());
    }

    /// The stream ends as lost, for this reason: its connection never came.
    pub fn give_up(&self, why: &str) {
        self.sh.input(Input::End(End::Lost(why.to_string())));
    }

    /// A connection whose `HELLO`s are done: its reading and writing
    /// threads start, and its messages go to the stream.
    pub fn attach<R: std::io::Read + Send + 'static>(&self, reader: Reader<R>, stream: &TcpStream, peer: &Hello, address: String) -> Result<(), String> {
        let n = {
            let mut c = lock(&self.next_connection);
            let n = *c;
            *c += 1;
            n
        };
        let sh = self.sh.clone();
        let cut = stream.try_clone().map_err(|e| format!("the connection: {e}"))?;
        let (max_frames, max_bytes) = (self.max_queued_frames, self.max_queued_bytes);
        // the ingest is behind: video goes again from a key frame
        let mut dropping = false;
        // the connection was cut because what is never dropped did not fit
        let mut behind = false;
        let link = HostLink::start(reader, stream, peer.accepts, self.sh.clock.clone(), move |ev, _tx| {
            lock(&sh.liveness).heard(Instant::now());
            let i = match ev {
                // answered by the link already: it says the connection is alive, and no more
                Event::Message(Message::ClockPing(_), _) => return,
                Event::Message(m, t) => {
                    if let Message::Frame(f) = &m {
                        if sh.queued_frames.load(Ordering::SeqCst) >= max_frames || (dropping && !f.is_key()) {
                            dropping = true;
                            lock(&sh.stats).dropped += 1;
                            sh.ask_key_frame("the host fell behind");
                            return;
                        }
                        dropping = false;
                        sh.queued_frames.fetch_add(1, Ordering::SeqCst);
                    }
                    let w = m.weight();
                    if sh.queued_bytes.fetch_add(w, Ordering::SeqCst) + w > max_bytes {
                        // what is never dropped does not fit: the connection ends, lost
                        behind = true;
                        let _ = cut.shutdown(std::net::Shutdown::Both);
                    }
                    Input::Msg(n, m, t)
                }
                Event::Closed(_) if behind => Input::Closed(n, Some("the host fell behind: more of the phone's messages waited for it than it keeps".into())),
                Event::Closed(why) => Input::Closed(n, why),
            };
            sh.input(i);
        })
        .map_err(|e| format!("the connection's threads: {e}"))?;
        // connected under the lock a loss is judged under: an older connection's loss, read after this, does not undo it
        {
            let mut live = lock(&self.sh.liveness);
            live.connected(Instant::now());
            self.sh.latest.store(n, Ordering::SeqCst);
        }
        self.sh.input(Input::Link(n, link, address));
        Ok(())
    }

    /// The host ends the stream: its `END` goes last on the connection.
    pub fn end(&self, reason: &str) {
        self.sh.input(Input::End(End::Host(reason.to_string())));
    }

    /// A command for the engine, typed on the host: an `engine::cmd` name
    /// or code and its argument.
    pub fn command(&self, code: i32, arg: &str) {
        self.sh.input(Input::Command(code, arg.to_string(), None));
    }

    /// [`Stream::command`], waiting for the engine's answer; `None` when it
    /// does not come within `wait` (the stream is over, or the engine busy).
    pub fn ask(&self, code: i32, arg: &str, wait: Duration) -> Option<String> {
        let (tx, rx) = mpsc::channel();
        self.sh.input(Input::Command(code, arg.to_string(), Some(tx)));
        rx.recv_timeout(wait).ok()
    }

    /// How the stream goes, for a program on this PC ([`crate::control`]):
    /// where it is written, the last second's counters and latencies, the
    /// engine's status lines and the newest result's numbers by name.
    pub fn status(&self) -> Value {
        let seen = lock(&self.sh.seen);
        let numbers: Map<String, Value> = NUMBERS.iter().filter_map(|&(n, i)| Some((n.to_lowercase(), json!(seen.header.get(i)?)))).collect();
        json!({
            "stream_id": self.sh.stream_id, "capture_id": self.sh.capture_id,
            "capture_dir": self.sh.capture_dir, "engine_dir": self.sh.engine_dir,
            "connected": self.is_connected(), "over": self.is_done(),
            "last_second": seen.second, "messages": seen.messages, "numbers": numbers, "adjust": seen.adjust, "boardless": seen.boardless,
        })
    }

    /// What the engine was configured with at the start.
    pub fn config(&self) -> &Value {
        &self.sh.config
    }

    pub fn engine_dir(&self) -> &Path {
        &self.sh.engine_dir
    }

    /// Why the last connection was lost, or how the stream ended.
    pub fn why_lost(&self) -> String {
        let ended = lock(&self.sh.done).as_ref().and_then(|s| s.end.as_ref().map(|e| e.reason().to_string()));
        ended.unwrap_or_else(|| lock(&self.sh.seen).lost.clone())
    }

    /// What is seen, for [`crate::view::serve`].
    pub fn view(&self) -> Arc<View> {
        self.sh.view.clone()
    }

    /// The stream is over and its capture written.
    pub fn is_done(&self) -> bool {
        lock(&self.sh.done).as_ref().is_some_and(|s| !s.outcome.is_empty())
    }

    /// Waits for the stream to be over; its summary.
    pub fn wait(&self, timeout: Duration) -> Option<StreamSummary> {
        let until = Instant::now() + timeout;
        let mut d = lock(&self.sh.done);
        while !d.as_ref().is_some_and(|s| !s.outcome.is_empty()) {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            d = self.sh.done_cv.wait_timeout(d, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        drop(d);
        for t in lock(&self.threads).drain(..) {
            let _ = t.join();
        }
        lock(&self.sh.done).clone()
    }
}

// ── the ingest thread ───────────────────────────────────────────────────────

struct Ingest {
    sh: Arc<Shared>,
    cap: StreamCapture,
    codec: Codec,
    /// The film's size, as the `HELLO` says it.
    size: (u32, u32),
    scale: Option<(usize, usize)>,
    fallback: Colour,
    params: Option<ParamSets>,
    decoder: Option<LiveDecoder>,
    /// The decoder session, from 1.
    session: u32,
    /// The decoder takes nothing before a key frame.
    need_key: bool,
    /// The connection whose messages count.
    current: u32,
    link: Option<HostLink>,
    /// The connections that closed before their links were handed on, and why.
    closed_early: BTreeMap<u32, Option<String>>,
    connections: u32,
    end: Option<End>,
    exchanges: Vec<Exchange>,
    last_status: Option<Json>,
    boot_mm: Option<(i64, i64)>,
    queue_ms: Option<f64>,
    last_frame_number: Option<i64>,
    hello_at: Option<Instant>,
    key_seen: bool,
    print: bool,
    give_up: Duration,
    /// Why the host could not go on with the stream.
    failed: Option<String>,
    engine_thread: Option<JoinHandle<()>>,
    started: Instant,
    ticks: u64,
}

impl Ingest {
    fn run(mut self, rx: mpsc::Receiver<Input>) {
        let mut next_tick = Instant::now() + Duration::from_secs(1);
        loop {
            let wait = next_tick.saturating_duration_since(Instant::now());
            let over = match rx.recv_timeout(wait) {
                Ok(i) => self.guarded(|me| me.input(i)),
                Err(mpsc::RecvTimeoutError::Timeout) => false,
                Err(mpsc::RecvTimeoutError::Disconnected) => true,
            };
            // a failure on the way (the disk full) ends the stream too
            if over || self.failed.is_some() {
                break;
            }
            if Instant::now() >= next_tick {
                next_tick += Duration::from_secs(1);
                if self.guarded(Ingest::tick) {
                    break;
                }
            }
        }
        let sh = self.sh.clone();
        if let Err(p) = panic::catch_unwind(AssertUnwindSafe(move || self.finish(rx))) {
            // whoever waits for the stream learns it is over
            let mut d = lock(&sh.done);
            let s = d.get_or_insert_with(StreamSummary::default);
            s.stream_id = sh.stream_id.clone();
            s.capture = sh.capture_dir.clone();
            s.engine_dir = sh.engine_dir.clone();
            s.role = Some(sh.role);
            s.outcome = "failed".into();
            s.notes.push(format!("the host failed as it finished the capture: {}", panic_text(&*p)));
            drop(d);
            sh.done_cv.notify_all();
        }
    }

    /// `f`, a panic in it the stream's failure; true when the stream is over.
    fn guarded(&mut self, f: impl FnOnce(&mut Ingest) -> bool) -> bool {
        match panic::catch_unwind(AssertUnwindSafe(|| f(self))) {
            Ok(over) => over,
            Err(p) => {
                self.fail(format!("the host failed: {}", panic_text(&*p)));
                true
            }
        }
    }

    /// The host cannot go on: the phone is told why in the host's `END`,
    /// and the stream ends, failed.
    fn fail(&mut self, why: String) {
        self.note(why.clone());
        if self.end.is_none() {
            self.end = Some(End::Host(why.clone()));
        }
        if let Some(l) = self.link.take() {
            *lock(&self.sh.sender) = None;
            l.end(&why);
        }
        self.failed.get_or_insert(why);
    }

    /// A note for `run.json`: said once, the next of its kind counted.
    fn note(&mut self, n: String) {
        if self.cap.notes.push(n.clone()) {
            log::warn!("stream {}: {n}", self.sh.stream_id);
        }
    }

    fn log(&mut self, k: &str, rest: Value) {
        let line = Value::Object(log_line(k, &self.sh.clock, rest));
        self.cap.log(&line);
    }

    /// A connection's first event: it is the stream's connection now.
    fn begin(&mut self, n: u32) {
        if n <= self.current {
            return;
        }
        // taken over: the connection still up is gone (one lost was counted when it was)
        if let Some(l) = self.link.take() {
            l.abort();
            self.closed("another connection took the stream over".into());
        }
        self.current = n;
        self.connections += 1;
        self.cap.connected();
        self.need_key = true;
        self.key_seen = false;
        self.hello_at = Some(Instant::now());
        self.last_frame_number = None;
        let c = self.connections;
        self.log(if c == 1 { "connected" } else { "reconnected" }, json!({"connection": c}));
    }

    /// The stream's connection has closed, for this reason or at the
    /// phone's `END`; true when the stream is over with it.
    fn over(&mut self, why: Option<String>) -> bool {
        self.link = None;
        match (why, &self.end) {
            (_, Some(_)) => return true,
            (None, None) => {
                self.end = Some(End::Phone(String::new()));
                return true;
            }
            (Some(why), None) => self.lose(why),
        }
        false
    }

    /// The connection is lost: the stream's 60 s begin, unless a newer
    /// connection is attached already.
    fn lose(&mut self, why: String) {
        lock(&self.sh.seen).lost = why.clone();
        {
            let mut live = lock(&self.sh.liveness);
            if self.sh.latest.load(Ordering::SeqCst) <= self.current {
                live.lost(Instant::now());
            }
        }
        self.closed(why);
    }

    /// The connection is over: its chunk ends, its decoder finishes.
    fn closed(&mut self, why: String) {
        *lock(&self.sh.sender) = None;
        if let Err(e) = self.cap.lost() {
            self.note(e);
        }
        self.stop_decoder();
        self.log("lost", json!({"connection": self.connections, "why": why}));
    }

    fn stop_decoder(&mut self) {
        if let Some(d) = self.decoder.take() {
            let how = d.finish(|_| {});
            if !how.starts_with("ffmpeg ended") {
                self.note(format!("decoder: {how}"));
            }
        }
        self.need_key = true;
    }

    /// One input; true when the stream is over.
    fn input(&mut self, i: Input) -> bool {
        match i {
            Input::Link(n, link, addr) => {
                self.begin(n);
                if n == self.current {
                    let to = link.sender();
                    self.sh.view.phone_is_new(move |p| to.picture(p));
                    *lock(&self.sh.sender) = Some(link.sender());
                    self.log("peer", json!({"connection": self.connections, "address": addr}));
                    self.link = Some(link);
                    if let Some(why) = self.closed_early.remove(&n) {
                        return self.over(why);
                    }
                } else {
                    link.abort();
                }
            }
            Input::Log(line) => self.cap.log(&line),
            Input::Msg(n, m, t) => {
                self.sh.taken(&m);
                self.begin(n);
                if n == self.current {
                    return self.message(m, t);
                }
            }
            Input::Closed(n, why) => {
                if n == self.current && self.link.is_some() {
                    return self.over(why);
                }
                if n >= self.current {
                    self.closed_early.insert(n, why);
                }
            }
            Input::End(end) => {
                if self.end.is_none() {
                    self.end = Some(end.clone());
                }
                if let Some(l) = self.link.take() {
                    *lock(&self.sh.sender) = None;
                    l.end(end.reason());
                }
                return true;
            }
            Input::Command(code, arg, reply) => self.control(Control::Host(code, arg, reply)),
            Input::Failed(why) => {
                self.fail(why);
                return true;
            }
        }
        false
    }

    fn control(&mut self, c: Control) {
        let mut ein = lock(&self.sh.engine_in);
        if ein.controls.len() >= MAX_CONTROLS {
            drop(ein);
            if let Control::Command(j) = &c {
                let a = json!({"seq": j.get("seq"), "code": j.get("code"), "answer": format!("refused: {MAX_CONTROLS} commands wait for the engine")});
                self.sh.send(Message::CommandAnswer(Json::from_value(a).expect("an object")));
            }
            self.note(format!("{MAX_CONTROLS} commands and configurations waited for the engine: one more was not given to it"));
            return;
        }
        ein.controls.push_back(c);
        drop(ein);
        self.sh.engine_cv.notify_all();
    }

    fn message(&mut self, m: Message, t_us: i64) -> bool {
        match m {
            Message::Frame(f) => self.frame(f, t_us),
            Message::CodecConfig(b) => {
                self.cap.codec_config(&b);
                if let Some(p) = ParamSets::from_annexb(self.codec, &b) {
                    ParamSets::merge_into(&mut self.params, p);
                }
            }
            Message::Imu(samples) => {
                if let Err(e) = self.cap.imu(&samples) {
                    self.note(e);
                }
                let mut ein = lock(&self.sh.engine_in);
                ein.imu.extend(samples.iter().filter(|s| s.kind as i32 == KIND_GYRO || s.kind as i32 == KIND_ACCEL));
                trim_imu(&mut ein.imu);
            }
            Message::ClockDone(d) => {
                if let Err(e) = self.cap.clock_done(&d) {
                    self.note(e);
                }
                self.exchanges.push(Exchange::from(&d));
                self.sh.more_of_room(None);
            }
            Message::Status(s) => {
                if let Some(d) = s.i64("imu_dropped") {
                    self.cap.imu_dropped = d.max(0) as u64;
                }
                if let Some(b) = s.i64("boot_minus_mono_ns") {
                    self.boot_mm = Some(self.boot_mm.map_or((b, b), |(lo, hi)| (lo.min(b), hi.max(b))));
                }
                self.queue_ms = s.get("queue_ms").and_then(Value::as_f64);
                // what it draws over its picture; an app that knows nothing of that has no such key
                self.sh.view.draws_room(s.get("layer").unwrap_or(&Value::Null));
                if let Some(b) = self.sh.strobe.get() {
                    b.status(&s);
                }
                self.last_status = Some(s);
            }
            Message::Still(st) => {
                // only a still the host asked for is written and given to the engine
                let id = st.meta.str("id").unwrap_or("").to_string();
                if !lock(&self.sh.asked_stills).remove(&id) {
                    self.note(format!("a STILL {id:?} no request of this host's asked for: not written"));
                    return false;
                }
                if st.error().is_none() && !st.jpeg.is_empty() {
                    if let Err(e) = self.cap.still(&st.meta, &st.jpeg) {
                        self.note(format!("still {id}: {e}"));
                    }
                }
                self.control(Control::Still(st.meta, st.jpeg));
            }
            Message::Config(c) => {
                if self.sh.role == Role::PhoneLed {
                    self.control(Control::Config(c));
                } else {
                    self.note("the phone sent a CONFIG to a hosted stream: not applied".into());
                }
            }
            Message::Command(c) => {
                if self.sh.role == Role::PhoneLed {
                    self.control(Control::Command(c));
                } else {
                    let a = json!({"seq": c.get("seq"), "code": c.get("code"), "answer": "refused: a hosted stream's engine is the host's"});
                    self.sh.send(Message::CommandAnswer(Json::from_value(a).expect("an object")));
                }
            }
            Message::End(e) => {
                // the host's own END went first: the phone's answers it
                if self.end.is_none() {
                    self.end = Some(End::Phone(e.str("reason").unwrap_or("").to_string()));
                }
                self.log("end", json!({"end": "end", "reason": e.str("reason")}));
                // the phone sends nothing more: its side closes, and the link's end follows
            }
            _ => {}
        }
        false
    }

    fn frame(&mut self, f: Frame, t_us: i64) {
        let Some(ts) = f.ts_ns() else { return };
        {
            let mut st = lock(&self.sh.stats);
            st.received += 1;
            st.bytes += f.access_unit.len() as u64;
            st.w_bytes += f.access_unit.len() as u64;
            st.w_arrival.push((ts, t_us));
            st.all_arrival.push((ts, t_us));
            if let (Some(fnum), Some(last)) = (f.record.i64("frame_number"), self.last_frame_number)
                && fnum > last + 1
            {
                st.missing += (fnum - last - 1) as u64;
            }
        }
        if let Some(fnum) = f.record.i64("frame_number") {
            self.last_frame_number = Some(fnum);
        }
        // a unit that starts no picture is neither written nor decoded: a decoder makes no frame of it, or half of one
        match annexb::picture(self.codec, &f.access_unit) {
            Picture::Starts => {}
            Picture::None => {
                // parameter sets alone are a CODEC_CONFIG
                if ParamSets::from_annexb(self.codec, &f.access_unit).is_some() {
                    self.message(Message::CodecConfig(f.access_unit), t_us);
                }
                self.note(format!("frame {ts}: its access unit holds no slice: left out of the film and the decoder"));
                return;
            }
            Picture::Continues => {
                self.note(format!("frame {ts}: its access unit is the rest of a picture begun in the one before: left out of the film and the decoder"));
                self.sh.ask_key_frame("a picture came in two units");
                return;
            }
        }
        match self.cap.frame(&f, ts) {
            Ok(Filed::Written) => lock(&self.sh.stats).written += 1,
            Ok(Filed::NoRoom) => {
                let why = self.cap.no_room.clone().unwrap_or_else(|| "the disk is full".into());
                self.fail(why);
                return;
            }
            Ok(Filed::NoParams) => {
                self.note(format!("frame {ts}: a key frame without parameter sets, and no CODEC_CONFIG before it: not written"));
            }
            Ok(Filed::BeforeKey) => {}
            Err(e) => self.note(e),
        }
        if f.is_key() {
            self.key_seen = true;
            // the newest of each kind of parameter set: a key frame's own, whole or not
            if let Some(p) = ParamSets::from_annexb(self.codec, &f.access_unit) {
                ParamSets::merge_into(&mut self.params, p);
            }
        }
        // the decoder: from a key frame on, with its parameter sets
        if self.decoder.as_mut().is_some_and(|d| !d.alive()) {
            self.note("the decoder died: started again at the next key frame".into());
            self.stop_decoder();
            self.sh.ask_key_frame("the decoder died");
        }
        if self.need_key {
            if !f.is_key() {
                self.sh.ask_key_frame("no key frame to start decoding from");
                return;
            }
            if self.decoder.is_none() && !self.start_decoder() {
                return;
            }
            self.need_key = false;
        }
        let key = f.is_key();
        let au: Vec<u8> = if key && !annexb::has_parameter_sets(self.codec, &f.access_unit) {
            let mut b = self.params.as_ref().map(ParamSets::annexb).unwrap_or_default();
            b.extend_from_slice(&f.access_unit);
            b
        } else {
            f.access_unit
        };
        let d = self.decoder.as_mut().expect("started");
        let k = d.fed();
        {
            let mut fed = lock(&self.sh.fed);
            let rec = &f.record;
            let meta = FrameMeta { exposure_ns: rec.i64("exposure_ns"), skew_ns: self.sh.readout_ns.or(rec.i64("skew_ns")), duration_ns: rec.i64("duration_ns"), ..FrameMeta::default() };
            if let Some(s) = self.sh.strobe.get() {
                s.frame(ts, &meta);
            }
            fed.1.insert(k, Fed { ts_ns: ts, arrival_us: t_us, meta });
        }
        match d.feed(&au, key) {
            Feed::Fed(_) => {}
            Feed::Full => {
                // the decoder is behind: it goes on from the next key frame
                lock(&self.sh.fed).1.remove(&k);
                self.need_key = true;
                self.note(format!("frame {ts}: the decoder was behind: units left out until the next key frame"));
                self.sh.ask_key_frame("the decoder fell behind");
            }
            Feed::NoPicture(_) | Feed::Gone => {
                lock(&self.sh.fed).1.remove(&k);
            }
        }
    }

    fn start_decoder(&mut self) -> bool {
        let Some(config) = self.params.as_ref().and_then(|p| p.config_record(self.codec)) else {
            self.note("a key frame, and no parameter sets to decode it with: decoding starts at a key frame that has them".into());
            return false;
        };
        let size = self.params.as_ref().and_then(|p| p.sps.last()).and_then(|s| annexb::sps_info(self.codec, s)).map_or(self.size, |i| (i.width, i.height));
        // the SPS's size, before FFmpeg makes room for it
        if !decode::fits(size.0, size.1) {
            self.note(format!("the SPS says pictures of {}x{}: too large to decode, not decoded", size.0, size.1));
            return false;
        }
        self.session += 1;
        let session = self.session;
        *lock(&self.sh.fed) = (session, BTreeMap::new());
        let sh = self.sh.clone();
        // each decoded frame goes to the engine from the decoder's own thread: none waits in a queue
        match LiveDecoder::start(self.codec, &config, size, self.scale, self.fallback, move |e| sh.decoded(session, e)) {
            Ok(d) => {
                self.decoder = Some(d);
                true
            }
            Err(e) => {
                self.note(format!("the decoder: {e}"));
                false
            }
        }
    }

    /// Once a second; true when the stream is over.
    fn tick(&mut self) -> bool {
        self.ticks += 1;
        let now = Instant::now();
        if let Err(e) = self.cap.tick() {
            self.note(e);
        }
        // the clock fit, on this host's reference
        let fit = clock::segments(&self.exchanges).last().filter(|s| s.len() >= FIT_EXCHANGES).and_then(|s| clock::fit(s));
        *lock(&self.sh.fit) = fit;
        if self.link.is_some() && !self.key_seen && self.hello_at.is_some_and(|t| now.duration_since(t) >= life::FIRST_KEY_FRAME_WAIT) {
            self.sh.ask_key_frame("no key frame within 2 s of the HELLOs");
        }
        // the decoder's watchdog: a unit fed over 1 s ago without its frame, though one was fed after it 0.5 s ago
        if self.decoder.is_some() {
            let now_us = self.sh.clock.now_us();
            let stuck = {
                let fed = lock(&self.sh.fed);
                let mut units = fed.1.values();
                matches!((units.next(), units.next()), (Some(a), Some(b)) if now_us - a.arrival_us > 1_000_000 && now_us - b.arrival_us > 500_000)
            };
            if stuck {
                self.note("the decoder gave no frame for 1 s: started again at the next key frame".into());
                // killed, not waited for
                drop(self.decoder.take());
                self.need_key = true;
                self.sh.ask_key_frame("the decoder gave no frame for 1 s");
            }
        }
        let lat = |v: &[(i64, i64)]| -> Option<Spread> {
            let f = fit?;
            spread(&v.iter().map(|&(ts, t)| (t as f64 * 1000.0 - f.to_ref_ns(ts)) / 1e6).collect::<Vec<_>>())
        };
        let (line, status) = {
            let mut st = lock(&self.sh.stats);
            let arrival = lat(&st.w_arrival);
            let result = lat(&st.w_result);
            let decode = spread(&st.w_decode);
            let engine = spread(&st.w_engine);
            let frames = st.w_arrival.len();
            let status = json!({
                "frames_received": st.received, "frames_decoded": st.decoded, "frames_processed": st.processed,
                "latency_ms": if fit.is_some() { json!({"arrival": spread_json(arrival), "result": spread_json(result)}) } else { Value::Null },
                "engine_ms": engine.map(|s| round2(s.median)),
                "capture_id": self.sh.capture_id, "writing": true, "room": self.sh.view.has_room(),
                "clock": fit.map(|f| json!({"rms_us": f.rms_us.round(), "min_rtt_us": f.min_rtt_us.round()})),
                "decode_ms": spread_json(decode), "frames_skipped": st.skipped, "frames_written": st.written,
                "key_frames_asked": st.key_frames_asked,
            });
            let line = json!({
                "frames": frames, "bytes": st.w_bytes, "frames_total": st.received,
                "latency_ms": spread_json(arrival), "missing": st.missing, "queue_ms": self.queue_ms,
                "decode_ms": spread_json(decode), "engine_ms": spread_json(engine), "processed": st.w_processed,
                "result_ms": spread_json(result),
            });
            if self.print && (self.link.is_some() || frames > 0) {
                let ms = |s: Option<Spread>| s.map_or("-".into(), |s| format!("{:.0}/{:.0}", s.median, s.p95));
                println!(
                    "{} {:>5.0} s: {} frames in ({frames}/s), {} decoded, {} processed ({}/s); ms arrival {}, decode {}, engine {}, result {}; clock {}",
                    self.sh.capture_id,
                    self.started.elapsed().as_secs_f64(),
                    st.received,
                    st.decoded,
                    st.processed,
                    st.w_processed,
                    ms(arrival),
                    ms(decode),
                    ms(engine),
                    ms(result),
                    fit.map_or("-".into(), |f| format!("rms {:.0} µs", f.rms_us)),
                );
            }
            st.w_arrival.clear();
            st.w_decode.clear();
            st.w_engine.clear();
            st.w_result.clear();
            st.w_bytes = 0;
            st.w_processed = 0;
            (line, status)
        };
        let mut seen = second(&status, &line);
        self.log("second", line);
        let said = self.sh.strobe.get().map(|s| {
            seen["strobe"] = s.describe();
            s.said()
        });
        for (text, line) in said.into_iter().flatten() {
            if !text.is_empty() {
                eprintln!("strobe: {text}");
            }
            self.log("strobe", line);
        }
        if let Some(p) = seen["strobe"]["problem"].as_str().filter(|_| self.print && self.ticks.is_multiple_of(5)) {
            eprintln!("strobe: {p}");
        }
        lock(&self.sh.seen).second = seen;
        if self.link.is_some() {
            self.sh.send(Message::HostStatus(Json::from_value(status).expect("an object")));
        }
        // the link decides: a stream whose connection is up is connected, and is not given up
        let up = self.link.as_ref().is_some_and(|l| !l.is_over());
        let mut live = lock(&self.sh.liveness);
        if up && !live.is_connected() {
            live.connected(now);
        }
        // a connection reserved that never came
        if !up && live.is_silent(now) {
            live.lost(now);
        }
        if !up && live.gave_up_after(now, self.give_up) {
            drop(live);
            self.end = Some(End::Lost(format!("no connection for {} s", self.give_up.as_secs_f64())));
            return true;
        }
        false
    }

    /// The stream is over: the decoder's last frames to the engine, the
    /// engine's log closed, the capture finished.
    fn finish(mut self, rx: mpsc::Receiver<Input>) {
        if let Some(l) = self.link.take() {
            *lock(&self.sh.sender) = None;
            l.abort();
        }
        // what the phone sent before its side closed is the stream's too: read to the end
        while let Ok(i) = rx.try_recv() {
            match i {
                Input::Msg(n, m, t) if n == self.current => {
                    self.message(m, t);
                }
                Input::Log(line) => self.cap.log(&line),
                _ => {}
            }
        }
        let end = self.end.clone().unwrap_or_else(|| End::Host("stopped".into()));
        self.log("end", json!({"end": end.word(), "reason": end.reason()}));
        if let Err(e) = self.cap.lost() {
            self.note(e);
        }
        if let Some(s) = self.sh.strobe.get() {
            s.stop();
        }
        // its last frames go to the engine as it finishes
        if let Some(d) = self.decoder.take() {
            let _ = d.finish(|_| {});
        }
        {
            lock(&self.sh.engine_in).stop = true;
            self.sh.engine_cv.notify_all();
        }
        if let Some(t) = self.engine_thread.take() {
            let _ = t.join();
        }
        // what the engine saved since the open
        for name in CALIBRATION_FILES {
            let now = fs::read(self.sh.engine_dir.join(name)).ok();
            let then = fs::read(self.cap.w.dir().join(crate::capture::CALIBRATION_DIR).join(name)).ok();
            if let Some(now) = now
                && then.as_ref() != Some(&now)
                && let Err(e) = self.cap.w.calibration_at_close(name, &now)
            {
                self.note(e);
            }
        }
        let fit = clock::segments(&self.exchanges).last().and_then(|s| clock::fit(s));
        let mut done = lock(&self.sh.done).take().unwrap_or_default();
        let st = std::mem::take(&mut *lock(&self.sh.stats));
        let to_ms = |v: &[(i64, i64)]| -> Option<Spread> {
            let f = fit?;
            spread(&v.iter().map(|&(ts, t)| (t as f64 * 1000.0 - f.to_ref_ns(ts)) / 1e6).collect::<Vec<_>>())
        };
        let arrival = to_ms(&st.all_arrival);
        let result = to_ms(&st.all_result);
        let mut notes = std::mem::take(&mut self.cap.notes).to_vec();
        notes.append(&mut done.notes);
        if let Some((lo, hi)) = self.boot_mm
            && hi - lo > 1_000_000
        {
            notes.push(format!(
                "the phone slept during the stream (boot minus monotonic moved {:.1} ms): its camera and IMU times cannot be joined across the sleep",
                (hi - lo) as f64 * 1e-6
            ));
        }
        let complete = matches!(end, End::Phone(_) | End::Host(_));
        let stream = json!({
            "connections": self.connections, "frames_received": st.received, "frames_dropped": st.dropped, "frames_written": st.written,
            "frames_undecodable": st.received.saturating_sub(st.decoded), "frames_decoded": st.decoded,
            "frames_processed": done.frames_processed, "frames_skipped": st.skipped, "frames_missing": st.missing,
            "key_frames_asked": st.key_frames_asked,
            "last_status": self.last_status.as_ref().map(|s| Value::Object(s.object().clone())),
            "boot_minus_mono_ns": self.boot_mm.map(|(lo, hi)| json!({"min": lo, "max": hi})),
            "latency_ms": spread_json(arrival), "result_latency_ms": spread_json(result),
            "decode_ms": spread_json(spread(&st.all_decode)), "engine_ms": spread_json(spread(&st.all_engine)),
            "clock": fit.map(|f| json!({"rms_us": f.rms_us.round(), "min_rtt_us": f.min_rtt_us.round()})),
            "end": end.word(),
        });
        let mut run = Map::new();
        run.insert("ended_utc".into(), json!(utc(SystemTime::now())));
        let ok = complete && self.failed.is_none() && notes.iter().all(|n| !n.contains("not written"));
        run.insert("outcome".into(), json!(if ok { "done" } else { "failed" }));
        run.insert("reason".into(), json!(if ok { String::new() } else { format!("{}: {}", end.word(), end.reason()) }));
        run.insert("engine_frames".into(), json!(done.frames_processed));
        run.insert(
            "boot_minus_mono_ns_end".into(),
            self.last_status.as_ref().and_then(|s| s.i64("boot_minus_mono_ns")).map_or(Value::Null, |b| json!(b)),
        );
        run.insert("stream".into(), stream);
        if !notes.is_empty() {
            run.insert("notes".into(), json!(notes));
        }
        let written = self.cap.finish(run);
        let mut summary = StreamSummary {
            stream_id: self.sh.stream_id.clone(),
            capture: self.sh.capture_dir.clone(),
            engine_dir: self.sh.engine_dir.clone(),
            role: Some(self.sh.role),
            outcome: if ok && written.is_ok() { "done".into() } else { "failed".into() },
            end: Some(end),
            connections: self.connections,
            frames_received: st.received,
            frames_dropped: st.dropped,
            frames_written: st.written,
            frames_decoded: st.decoded,
            frames_processed: done.frames_processed,
            frames_skipped: st.skipped,
            key_frames_asked: st.key_frames_asked,
            imu_samples: self.cap.imu_samples,
            stills: self.cap.w.stills(),
            results_sent: st.results,
            clouds_sent: st.clouds,
            arrival_ms: arrival,
            decode_ms: spread(&st.all_decode),
            engine_ms: spread(&st.all_engine),
            result_ms: result,
            clock: fit,
            clock_exchanges: self.exchanges.len(),
            steps: std::mem::take(&mut done.steps),
            notes,
            closed: None,
        };
        if let Err(e) = written {
            summary.notes.push(format!("run.json: {e}"));
        }
        *lock(&self.sh.done) = Some(summary);
        self.sh.done_cv.notify_all();
    }
}

// ── the engine thread ───────────────────────────────────────────────────────

/// The IMU samples waiting for the engine, without those more than
/// [`IMU_KEEP_NS`] older than the newest, and at most [`IMU_KEEP`] of them.
fn trim_imu(imu: &mut Vec<ImuSample>) {
    if imu.len() <= IMU_KEEP / 2 {
        return;
    }
    if let Some(newest) = imu.iter().map(|s| s.t_ns).max() {
        imu.retain(|s| s.t_ns >= newest.saturating_sub(IMU_KEEP_NS));
    }
    if imu.len() > IMU_KEEP {
        imu.drain(..imu.len() - IMU_KEEP);
    }
}

struct Plan {
    script: Vec<Step>,
    photos: bool,
    has_intrinsics: bool,
    started_utc: String,
    accepts_still: bool,
}

#[derive(Default)]
struct EngineReport {
    processed: u64,
    steps: Vec<(Step, Option<u64>)>,
    notes: Notes,
}

struct Driver<'a> {
    sh: &'a Shared,
    e: Engine,
    follow: Option<Boardless>,
    refine: Option<Refiner>,
    tap: Option<Box<dyn Tap>>,
    plan: Plan,
    /// The phone's session folders and export files, and the engine's.
    sessions: Vec<(String, PathBuf)>,
    exports: Vec<(String, PathBuf)>,
    /// The photo session open, the engine's folder.
    session: Option<PathBuf>,
    stills_asked: u32,
    /// `STILL_REQUEST`s waiting: id → the session they were asked for.
    pending: BTreeMap<String, Option<PathBuf>>,
    /// Whose preview the phone has (the fit's, or the engine's), and which.
    preview_serial: (bool, u64),
    /// How the phone's gyroscope lies to its camera and how late it tells, where that was calibrated.
    gyro: Option<([f32; 4], f32)>,
    at: usize,
    r: EngineReport,
}

fn run_engine(sh: &Shared, e: Engine, follow: Option<Boardless>, refine: Option<Refiner>, tap: Option<Box<dyn Tap>>, plan: Plan) -> EngineReport {
    let steps = plan.script.iter().map(|&s| (s, None)).collect();
    let mut d = Driver {
        sh,
        e,
        follow,
        refine,
        tap,
        plan,
        sessions: Vec::new(),
        exports: Vec::new(),
        session: None,
        stills_asked: 0,
        pending: BTreeMap::new(),
        preview_serial: (false, 0),
        gyro: gyro(sh),
        at: 0,
        r: EngineReport { steps, ..EngineReport::default() },
    };
    d.enter(0);
    loop {
        let (ready, controls, imu, stop) = {
            let mut ein = lock(&sh.engine_in);
            while ein.frame.is_none() && ein.controls.is_empty() && !ein.stop {
                ein = sh.engine_cv.wait(ein).unwrap_or_else(|e| e.into_inner());
            }
            let ready = ein.frame.take();
            // the IMU goes to the engine right before a frame, after the commands
            let imu = if ready.is_some() { std::mem::take(&mut ein.imu) } else { Vec::new() };
            (ready, std::mem::take(&mut ein.controls), imu, ein.stop)
        };
        for c in controls {
            d.control(c);
        }
        if let Some(r) = ready {
            d.imu(&imu);
            d.frame(r);
        }
        if stop && lock(&sh.engine_in).frame.is_none() {
            break;
        }
    }
    d.close();
    d.r
}

/// The gyroscope's axes and its delay on the frames' `ts_ns`, as the engine's folder has them (`imu_calib.json`).
fn gyro(sh: &Shared) -> Option<([f32; 4], f32)> {
    let camera = &sh.config["camera"];
    let c = scan_algo::imu::load_imu_calib(&sh.engine_dir, camera["id"].as_str()?, camera["timestamp_source"].as_str()?)?;
    Some((c.q_ci_wxyz.map(|v| v as f32), c.offset_ms as f32))
}

impl Driver<'_> {
    fn imu(&mut self, samples: &[ImuSample]) {
        for kind in [KIND_GYRO, KIND_ACCEL] {
            let of: Vec<&ImuSample> = samples.iter().filter(|s| s.kind as i32 == kind).collect();
            if of.is_empty() {
                continue;
            }
            let ts: Vec<i64> = of.iter().map(|s| s.t_ns).collect();
            let xyz: Vec<f32> = of.iter().flat_map(|s| s.v).collect();
            self.e.imu_samples(kind, &ts, &xyz);
            if let Some(b) = &mut self.follow {
                b.imu(kind, &ts, &xyz);
            }
            if let Some(r) = &mut self.refine {
                r.imu(kind, &ts, &xyz);
            }
            if let Some(t) = &mut self.tap {
                t.imu(kind, &ts, &xyz);
            }
        }
    }

    fn frame(&mut self, r: Ready) {
        let Some(f) = r.f.to_camera() else {
            self.r.notes.push(format!("frame {}: a decoded frame of an odd size", r.ts_ns));
            return;
        };
        let t0 = Instant::now();
        let mut out = match self.e.process_with(&f.frame(), r.ts_ns, &r.meta, "film") {
            Ok(o) => o.to_vec(),
            Err(err) => {
                self.e.clear_events();
                // errors of every kind are counted, up to so many kinds
                if self.r.notes.len() < 64 {
                    self.r.notes.push(format!("frame {}: the engine failed: {err}", r.ts_ns));
                }
                return;
            }
        };
        let engine_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let events = out[h::EVENTS] as u32;
        self.e.clear_events();
        self.r.processed += 1;
        self.followed(&f.frame(), &r, &mut out);
        if let Some(s) = self.sh.strobe.get() {
            let (far, px_s) = flash::sight(&out, self.follow.as_ref());
            s.seen(r.ts_ns, far, px_s, r.f.w);
        }
        lock(&self.sh.seen).header = out[..h::LEN].to_vec();
        if self.sh.view.asked() {
            self.sh.view.frame(r.ts_ns, (r.f.w, r.f.h), r.f.planes.clone(), r.f.colour, &out, self.follow.as_ref().and_then(Boardless::part));
        }
        let kept = (self.refine.is_some() || self.tap.is_some()).then(|| out.clone());
        let part = self.follow.as_ref().and_then(Boardless::part).and_then(|p| p["part"].as_i64());
        let pose = self.sh.view.pose(r.ts_ns, &out[..h::LEN], part, self.gyro);
        let sent = self.sh.send(Message::Result(FrameOut { ts_ns: r.ts_ns, header_len: h::LEN as u32, floats: out }));
        let sent_us = self.sh.clock.now_us();
        if let Some(p) = pose {
            self.sh.send(Message::Pose(p));
            self.sh.more_of_room(Some(&p));
        }
        let doubt = self.follow.as_mut().and_then(Boardless::doubt);
        let mut parts = self.follow.as_mut().map(Boardless::parts).unwrap_or_default();
        if let (Some(t), Some(out)) = (&mut self.tap, &kept) {
            let shape = self.follow.as_ref().and_then(Boardless::shape).cloned();
            t.frame(Tapped { ts_ns: r.ts_ns, meta: r.meta, flash: r.flash, out, frame: &f.frame(), parts: std::mem::take(&mut parts), doubt, shape });
        }
        // the phone has its result: the fit costs it no time
        if let Some(out) = kept
            && let Some((status, said)) = self.fitted(|fit| {
                fit.parts(parts);
                fit.frame(&f.frame(), r.ts_ns, &r.meta, &out);
                let said = doubt.and_then(|since| fit.doubt(since));
                (fit.status(), said)
            })
        {
            lock(&self.sh.seen).adjust = status;
            if let Some(said) = said {
                eprintln!("{said}");
                self.r.notes.push(said);
            }
        }
        // the fitted scan where there is one: the phone's picture of the cloud follows the fit
        let (serial, levels) = match self.refine.as_ref().and_then(Refiner::preview).or_else(|| self.tap.as_ref().and_then(|t| t.preview())) {
            Some((n, levels)) => ((true, n), levels),
            None => {
                let (n, levels) = self.e.cloud_preview();
                ((false, n), levels)
            }
        };
        let mut dots = None;
        if serial != self.preview_serial {
            self.preview_serial = serial;
            let own: Vec<Dot> = levels.iter().enumerate().flat_map(|(l, v)| v.iter().map(move |p| Dot { p: *p, level: l as u8 })).collect();
            if self.sh.view.asked() {
                self.sh.view.cloud(own.iter().flat_map(|d| [d.p[0], d.p[1], d.p[2], d.level as f32]).collect());
            }
            dots = Some(own);
        }
        // the map of a room, from who builds it, in place of the engine's preview; it waits while the phone is away
        if self.sh.view.gives_clouds() {
            dots = if self.sh.accepts(ty::CLOUD) { self.sh.view.take_cloud() } else { None };
        }
        let cloud = dots.is_some_and(|dots| self.sh.send(Message::Cloud(Cloud { ts_ns: r.ts_ns, dots })));
        {
            let mut st = lock(&self.sh.stats);
            st.processed += 1;
            st.w_processed += 1;
            st.w_engine.push(engine_ms);
            st.all_engine.push(engine_ms);
            if sent {
                st.results += 1;
                st.w_result.push((r.ts_ns, sent_us));
                st.all_result.push((r.ts_ns, sent_us));
            }
            st.clouds += u64::from(cloud);
        }
        if events & ev::MESSAGES != 0 {
            self.messages();
        }
        if events & ev::PHOTO_DUE != 0 {
            self.photo_due(r.ts_ns);
        }
        for (flag, name) in [
            (ev::INTRINSICS_SAVED, scan_algo::config::INTRINSICS_FILE),
            (ev::PLANE_SAVED, scan_algo::config::PLANE_FILE),
            (ev::IMU_CALIB_SAVED, scan_algo::imu::IMU_CALIB_FILE),
        ] {
            if events & flag != 0 {
                self.calibration(name);
                if flag == ev::IMU_CALIB_SAVED {
                    self.gyro = gyro(self.sh);
                }
            }
        }
        // the script: the step under way done?
        let done = match self.plan.script.get(self.at) {
            Some(Step::Calib) => events & (ev::INTRINSICS_SAVED | ev::INTRINSICS_VERIFIED) != 0,
            Some(Step::Plane) => events & ev::PLANE_SAVED != 0,
            _ => false,
        };
        if done {
            self.r.steps[self.at].1 = Some(self.r.processed);
            self.at += 1;
            self.enter(self.r.processed + 1);
        }
    }

    /// The script's step `at`, before processed frame `frame`.
    fn enter(&mut self, frame: u64) {
        while let Some(&step) = self.plan.script.get(self.at) {
            match step {
                Step::Calib => {
                    let code = if self.plan.has_intrinsics { cmd::CALIB_CHECK } else { cmd::CALIB_START };
                    self.run(code, "", "host");
                    return;
                }
                Step::Plane => {
                    if self.e.has_usable_plane() {
                        self.r.steps[self.at].1 = Some(frame);
                        self.at += 1;
                        continue;
                    }
                    self.run(cmd::PLANE_START, "", "host");
                    return;
                }
                Step::Scan => {
                    let id = self.sh.capture_id.clone();
                    let dir = unused(self.sh.engine_dir.join("sessions").join(&id));
                    let photos = self.plan.photos && self.plan.accepts_still;
                    if self.plan.photos && !self.plan.accepts_still {
                        self.r.notes.push("the phone takes no stills over the stream: the scan takes no photos".into());
                    }
                    let arg = json!({"dir": dir, "session_id": id, "started_utc": self.plan.started_utc, "photos": photos, "fresh": true});
                    self.r.steps[self.at].1 = Some(frame);
                    let opened = self.run(cmd::PHOTOS_START, &arg.to_string(), "host");
                    if opened.starts_with("photos on") {
                        self.session = Some(dir);
                    }
                    let started = self.run(cmd::SCAN_START, "", "host");
                    if !started.starts_with("scanning") {
                        self.r.notes.push(format!("scan: {started}"));
                    }
                    self.at += 1;
                    return;
                }
            }
        }
    }

    /// The result written anew where the pose without the board is there.
    fn followed(&mut self, f: &YuvFrame, r: &Ready, out: &mut Vec<f32>) {
        let Some(b) = &mut self.follow else { return };
        let joined = || self.tap.as_ref().and_then(|t| t.preview());
        let dots = self.refine.as_ref().and_then(Refiner::preview).or_else(joined).map_or_else(|| self.e.cloud_preview().1, |p| p.1);
        if b.is_lost() && let Some((pose, mm)) = self.tap.as_ref().and_then(|t| t.elsewhere()) {
            b.guess(&pose, mm);
        }
        b.frame(f, r.ts_ns, &r.meta, dots, self.refine.as_ref().and_then(Refiner::confirmed), out);
        for n in b.notes.drain(..) {
            eprintln!("{n}");
            self.r.notes.push(n);
        }
        lock(&self.sh.seen).boardless = b.status();
        if let Some(r) = &mut self.refine {
            r.print(b.shape());
        }
    }

    /// `f` of the fit beside the engine, when there is one. It is an extra: if
    /// it fails the stream, the engine and the capture go on without it.
    fn fitted<T>(&mut self, f: impl FnOnce(&mut Refiner) -> T) -> Option<T> {
        let r = self.refine.as_mut()?;
        match panic::catch_unwind(AssertUnwindSafe(|| f(r))) {
            Ok(v) => Some(v),
            Err(p) => {
                self.r.notes.push(format!("adjust: failed, off from here on: {}", panic_text(&*p)));
                self.refine = None;
                None
            }
        }
    }

    fn run(&mut self, code: i32, arg: &str, from: &str) -> String {
        let answer = self.e.command_from(code, arg, from);
        let fitted = self.fitted(|r| (r.after(code, arg, &answer), r.is_empty()));
        if let Some(b) = &mut self.follow {
            b.after(code, arg, &answer, if self.tap.is_some() { empties(code, arg, &answer) } else { fitted.as_ref().is_none_or(|f| f.1) });
            // who asks next is told of this scan, not of the frame before the command
            lock(&self.sh.seen).boardless = b.status();
        }
        if let Some(t) = &mut self.tap {
            t.after(code, arg, &answer);
        }
        match fitted.and_then(|f| f.0) {
            Some(said) => {
                self.r.notes.push(said.clone());
                format!("{answer}; {said}")
            }
            None => answer,
        }
    }

    /// `MESSAGES`, the engine's paths in them the phone's, as in a `COMMAND_ANSWER`.
    fn messages(&mut self) {
        let Ok(mut v) = serde_json::from_str::<Value>(&self.e.messages()) else { return };
        lock(&self.sh.seen).messages = v.clone();
        if self.sh.accepts(ty::MESSAGES) {
            to_phone(&mut v, &self.phone_paths());
            if let Some(j) = Json::from_value(v) {
                self.sh.send(Message::Messages(j));
            }
        }
    }

    /// The engine's paths of the phone's sessions and exports, and the
    /// phone's, the longest first.
    fn phone_paths(&self) -> Vec<(String, String)> {
        let mut paths: Vec<(String, String)> =
            self.sessions.iter().chain(&self.exports).map(|(orig, new)| (new.display().to_string(), orig.clone())).collect();
        paths.sort_by_key(|(new, _)| std::cmp::Reverse(new.len()));
        paths
    }

    /// `CALIBRATION` of a file the engine saved, or deleted (`content` null).
    fn calibration(&mut self, name: &str) {
        let content = match fs::read(self.sh.engine_dir.join(name)) {
            Ok(b) => match serde_json::from_slice::<Value>(&b) {
                Ok(v) => v,
                Err(_) => return,
            },
            Err(_) => Value::Null,
        };
        if let Some(dir) = &self.sh.calibrations {
            let (from, to) = (self.sh.engine_dir.join(name), dir.join(name));
            let kept = if content.is_null() { fs::remove_file(&to) } else { fs::create_dir_all(dir).and_then(|()| fs::copy(from, &to).map(drop)) };
            if let Err(e) = kept {
                self.r.notes.push(format!("{}: {e}", to.display()));
            }
            return;
        }
        if let Some(j) = Json::from_value(json!({"name": name, "content": content})) {
            self.sh.send(Message::Calibration(j));
        }
    }

    fn photo_due(&mut self, ts_ns: i64) {
        if !self.sh.accepts(ty::STILL_REQUEST) {
            self.run(cmd::PHOTO_FAILED, "the phone takes no stills over the stream", "host");
            return;
        }
        self.stills_asked += 1;
        let id = format!("p{:04}", self.stills_asked);
        let req = json!({"id": id, "meta": {"ts_ns": ts_ns}});
        // asked before it goes: its STILL may come back at once
        lock(&self.sh.asked_stills).insert(id.clone());
        if self.sh.send(Message::StillRequest(Json::from_value(req).expect("an object"))) {
            self.pending.insert(id, self.session.clone());
        } else {
            lock(&self.sh.asked_stills).remove(&id);
            self.run(cmd::PHOTO_FAILED, "the still could not be asked for: no connection", "host");
        }
    }

    /// A `STILL` came: its JPEG to the engine's session, as the phone hands
    /// its own (`PHOTO_ADD`), or its failure (`PHOTO_FAILED`).
    fn still(&mut self, meta: Json, jpeg: Vec<u8>) {
        let id = meta.str("id").unwrap_or("").to_string();
        let Some(session) = self.pending.remove(&id) else {
            self.r.notes.push(format!("a still {id:?} no request of this host's asked for: not given to the engine"));
            return;
        };
        if let Some(err) = meta.str("error") {
            self.run(cmd::PHOTO_FAILED, err, "host");
            return;
        }
        let Some(ts) = meta.i64("ts_ns") else {
            self.run(cmd::PHOTO_FAILED, "a still without its time", "host");
            return;
        };
        let pending = format!(".pending_{ts}.jpg");
        // after its session closed: a path outside every session, which the engine drops, as on the phone
        let target = session.as_ref().map_or_else(|| self.sh.engine_dir.join(".dropped").join(&pending), |s| s.join("photos").join(&pending));
        let written = target.parent().map_or(Ok(()), fs::create_dir_all).and_then(|_| fs::write(&target, &jpeg));
        if let Err(e) = written {
            self.run(cmd::PHOTO_FAILED, &format!("the still could not be written: {e}"), "host");
            return;
        }
        let arg = json!({"file": target, "ts": ts, "w": meta.i64("w").unwrap_or(0), "h": meta.i64("h").unwrap_or(0)});
        self.run(cmd::PHOTO_ADD, &arg.to_string(), "host");
    }

    fn control(&mut self, c: Control) {
        match c {
            Control::Config(j) => {
                let mut cfg = Value::Object(j.object().clone());
                if self.follow.is_some() {
                    Refiner::needs(&mut cfg);
                }
                for n in clamp_config(&mut cfg) {
                    self.r.notes.push(format!("the phone's configuration: {n}"));
                }
                if let Err(e) = self.e.configure(&cfg.to_string()) {
                    self.r.notes.push(format!("the phone's configuration: {e}"));
                } else {
                    if let Some(b) = &mut self.follow {
                        b.configure(&cfg);
                    }
                    if let Some(r) = &mut self.refine {
                        r.configure(&cfg);
                    }
                }
                self.messages();
            }
            Control::Command(j) => {
                let seq = j.get("seq").cloned().unwrap_or(Value::Null);
                let code = j.i64("code").unwrap_or(-1) as i32;
                let arg = j.str("arg").unwrap_or("").to_string();
                let answer = self.phone_command(code, &arg);
                let a = json!({"seq": seq, "code": code, "answer": answer});
                self.sh.send(Message::CommandAnswer(Json::from_value(a).expect("an object")));
                self.messages();
            }
            Control::Host(code, arg, reply) => {
                let answer = match self.rewrite(code, &arg) {
                    Ok(a) => {
                        let ans = self.run(code, &a, "host");
                        self.after(code, &ans);
                        ans
                    }
                    Err(why) => format!("refused: {why}"),
                };
                println!("{} {}: {answer}", cmd::name(code).unwrap_or("?"), arg);
                self.messages();
                if let Some(r) = reply {
                    let _ = r.send(answer);
                }
            }
            Control::Still(meta, jpeg) => self.still(meta, jpeg),
        }
    }

    /// A phone's command, its paths moved into the engine's folder (STREAM.md, `COMMAND`).
    fn phone_command(&mut self, code: i32, arg: &str) -> String {
        let a = match self.rewrite(code, arg) {
            Ok(a) => a,
            Err(why) => return format!("refused: {why}"),
        };
        let answer = self.run(code, &a, "phone");
        self.after(code, &answer);
        // the engine's paths back to the phone's
        let mut said = answer;
        for (new, orig) in &self.phone_paths() {
            said = said.replace(new, orig);
        }
        said
    }

    /// What a command leaves for the phone to know.
    fn after(&mut self, code: i32, answer: &str) {
        match code {
            cmd::FORGET_INTRINSICS => self.calibration(scan_algo::config::INTRINSICS_FILE),
            cmd::FORGET_PLANE => self.calibration(scan_algo::config::PLANE_FILE),
            cmd::PHOTOS_START if answer.starts_with("photos on") => {
                self.session = self.sessions.last().map(|(_, n)| n.clone());
            }
            cmd::PHOTOS_STOP => self.session = None,
            _ => {}
        }
    }

    /// A command's argument with its paths moved into the engine's folder.
    fn rewrite(&mut self, code: i32, arg: &str) -> Result<String, String> {
        match code {
            cmd::LOG_OPEN | cmd::LOG_CLOSE => Err("the host's engine keeps its own log".into()),
            cmd::PHOTO_ADD | cmd::PHOTO_FAILED => Err("the host makes them itself from the stream's stills".into()),
            cmd::PHOTOS_START => {
                let mut a: PhotosStartArg = object(arg)?;
                let orig = a.dir.display().to_string();
                let new = match self.sessions.iter().find(|(o, _)| *o == orig) {
                    Some((_, n)) => n.clone(),
                    None => {
                        if self.sessions.len() >= MAX_SESSIONS {
                            return Err(format!("this stream has made {MAX_SESSIONS} photo sessions"));
                        }
                        let n = unused(self.sh.engine_dir.join("sessions").join(base_name(&orig)));
                        self.sessions.push((orig, n.clone()));
                        n
                    }
                };
                // the one this command opens is the last
                if let Some(i) = self.sessions.iter().position(|(_, n)| *n == new) {
                    let s = self.sessions.remove(i);
                    self.sessions.push(s);
                }
                a.dir = new;
                serde_json::to_string(&a).map_err(|e| e.to_string())
            }
            cmd::EXPORT_PLY => {
                if arg.trim().is_empty() {
                    return Err("no file".into());
                }
                if self.exports.len() >= MAX_EXPORTS {
                    return Err(format!("this stream has made {MAX_EXPORTS} exports"));
                }
                let dir = self.sh.engine_dir.join("exports");
                fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                let new = unused_export(dir.join(base_name(arg)));
                self.exports.push((arg.to_string(), new.clone()));
                Ok(new.display().to_string())
            }
            _ => Ok(arg.to_string()),
        }
    }

    /// The end: an open photo session closed (its files written), the log closed.
    fn close(&mut self) {
        if self.session.is_some() {
            let a = self.run(cmd::PHOTOS_STOP, "", "host");
            self.r.notes.push(format!("scan closed: {a}"));
            self.session = None;
        }
        let a = self.run(cmd::LOG_CLOSE, "", "host");
        if a != "ok" {
            self.r.notes.push(format!("the engine's log: {a}"));
        }
        if let Some(b) = self.follow.take() {
            self.r.notes.extend(b.close());
        }
        // a session the engine closed by itself, and what there is to say
        let said = self.fitted(|r| r.close().into_iter().chain(std::mem::take(&mut r.notes)).collect::<Vec<_>>());
        self.r.notes.extend(said.into_iter().flatten());
    }
}

/// The engine's paths in a JSON value the phone's: every string, each
/// path of `paths` (the engine's, the phone's; the longest first) replaced.
fn to_phone(v: &mut Value, paths: &[(String, String)]) {
    match v {
        Value::String(s) => {
            for (new, orig) in paths {
                if s.contains(new.as_str()) {
                    *s = s.replace(new.as_str(), orig);
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| to_phone(x, paths)),
        Value::Object(o) => o.values_mut().for_each(|x| to_phone(x, paths)),
        _ => {}
    }
}

/// A phone's `CONFIG` with the values that size the engine's memory held
/// to ranges a phone's settings stay in; what was changed.
fn clamp_config(cfg: &mut Value) -> Vec<String> {
    let mut said = Vec::new();
    for (path, lo, hi) in [
        (&["max_cloud_points"][..], 1, 20_000_000),
        (&["calib_views"], 4, 1000),
        (&["plane_views"], 3, 1000),
        (&["board", "squares_x"], 2, 64),
        (&["board", "squares_y"], 2, 64),
    ] {
        let Some(v) = path.iter().try_fold(&mut *cfg, |v, k| v.get_mut(*k)) else { continue };
        let Some(n) = v.as_f64() else { continue };
        let c = (n.round() as i64).clamp(lo, hi);
        if c as f64 != n {
            said.push(format!("{} {n} taken as {c}", path.join(".")));
            *v = json!(c);
        }
    }
    said
}

// ── hosted: the host connects to the phone ──────────────────────────────────

/// What `live` asks of the phone.
#[derive(Clone, Debug)]
pub struct HostedOptions {
    /// `POST /lock` first with this body; else the camera must be locked.
    pub lock: Option<Value>,
    /// The `/stream/open` body (STREAM.md): `fps`, `bitrate`, … as given.
    pub open: Value,
    /// End after this long; else on Enter, `end`, the phone's `END`.
    pub seconds: Option<f64>,
    /// Read commands and the end from the standard input.
    pub stdin: bool,
    /// Take them from programs on this PC too, on this port of 127.0.0.1 ([`crate::control`]).
    pub control: Option<u16>,
    /// Show them the newest frame and the cloud, on this port of 127.0.0.1 ([`crate::view`]).
    pub view: Option<u16>,
}

/// `easyscanner-host live`: a phone in hosted mode streams to this PC, which
/// leads its engine (STREAM.md, "Hosted").
pub fn live(url: &str, o: &LiveOptions, ho: &HostedOptions) -> Result<StreamSummary, String> {
    let mut phone = Phone::new(url)?;
    let status = phone.identify()?;
    let caps = phone.capabilities()?;
    let port = match &caps.stream {
        Some(s) => s.port,
        None => {
            return Err(format!(
                "this phone cannot stream: {}",
                caps.stream_refusal.as_deref().unwrap_or("its capabilities have no stream (an app from before 0.7?)")
            ));
        }
    };
    let status = match &ho.lock {
        Some(hint) => {
            phone.lock(hint)?;
            phone.identify()?
        }
        None => status,
    };
    if status.mode != "locked" {
        return Err(format!("the camera is {} (not locked on a profile): lock it first, or pass --lock", status.mode));
    }
    let mut notes = Vec::new();
    // the calibration files byte for byte where the phone serves them, else the HELLO's
    let calibration = match &o.calibrations {
        Some(dir) => Some(crate::hosted::CALIBRATION_FILES.iter().filter_map(|n| Some((n.to_string(), fs::read(dir.join(n)).ok()?))).collect()),
        None if caps.serves_calibration() => Some(phone.calibration_files(&mut notes)?),
        None => None,
    };
    let mut open = ho.open.clone();
    let strobe = match &o.strobe {
        Some(s) => {
            if !caps.stream.as_ref().is_some_and(|c| c.clock) {
                return Err("this phone's app is too old for a strobe: it cannot exchange times with its clock".into());
            }
            let board = strobe::Board::find(&s.url)?;
            open["clock"] = json!(board.clock_url());
            if open.get("exposure_ns").is_none_or(Value::is_null) {
                open["exposure_ns"] = json!(strobe::EXPOSURE_NS);
            }
            Some(Strobe::start(board, s)?)
        }
        None => None,
    };
    let opened = phone.stream_open(&open)?;
    let stream_id = opened.get("stream_id").and_then(Value::as_str).unwrap_or("").to_string();
    if !valid_stream_id(&stream_id) {
        let _ = phone.stream_close(None);
        return Err(format!("/stream/open answered stream_id {:?}, not 12 lower-case hex digits: the stream is closed", opened.get("stream_id")));
    }
    let port = opened.get("port").and_then(Value::as_u64).map(|p| p as u16).or(port).unwrap_or(life::STREAM_PORT);
    eprintln!("stream {stream_id} open on {}, port {port}", phone.address());
    let addr = SocketAddr::new(phone.socket_addr().ip(), port);
    // from here on the stream is closed on the phone whatever happens
    let ran = run_hosted(o, ho, &mut phone, addr, &stream_id, opened, calibration, &status.device, strobe);
    let closed = phone.stream_close(Some(&stream_id));
    let mut s = ran?;
    match closed {
        Ok(c) => s.closed = Some(c),
        Err(e) => s.notes.push(format!("/stream/close: {e}")),
    }
    s.notes.extend(notes);
    Ok(s)
}

/// Hosted, the first connection is tried for this long.
pub(crate) const FIRST_CONNECT: Duration = Duration::from_secs(10);

/// One attempt at a hosted connection: the host's `HELLO` first.
pub(crate) fn connect(addr: SocketAddr, stream_id: &str, clock: &RefClock, capture_id: &str) -> Result<(TcpStream, Reader<BufReader<TcpStream>>, Hello), String> {
    let s = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(|e| format!("{addr}: {e}"))?;
    s.set_nodelay(true).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(life::HELLO_WAIT)).map_err(|e| e.to_string())?;
    let mut r = Reader::new(BufReader::new(s.try_clone().map_err(|e| e.to_string())?), Side::Phone);
    let mut w = Writer::new(s.try_clone().map_err(|e| e.to_string())?);
    let phone = hello::open(&mut r, &mut w, &host_hello(stream_id, clock, capture_id), &Expect { from: Side::Phone, stream_id: Some(stream_id) })
        .map_err(|e: HandshakeError| e.to_string())?;
    Ok((s, r, phone))
}

/// Commands from the standard input: `end` (or an empty line, or `q`)
/// ends the stream; `<NAME or code> [arg]` runs an engine command.
pub(crate) fn stdin_lines() -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                return;
            }
        }
    });
    rx
}

/// An engine command typed: its code and argument.
pub fn parse_command(line: &str) -> Option<(i32, String)> {
    let line = line.trim();
    let (name, arg) = line.split_once(char::is_whitespace).map_or((line, ""), |(n, a)| (n, a.trim()));
    let code = name.parse::<i32>().ok().or_else(|| (1..=40).find(|&c| cmd::name(c).is_some_and(|n| n.eq_ignore_ascii_case(name))))?;
    Some((code, arg.to_string()))
}

/// What a line on the standard input asks for; true to end.
fn typed(stream: &Stream, line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t == "end" || t == "q" || t == "quit" {
        return true;
    }
    match parse_command(t) {
        Some((code, arg)) => stream.command(code, &arg),
        None => eprintln!("{t:?}: not an engine command (SCAN_START, PLANE_START, CALIB_START, PHOTOS_STOP, EXPORT_PLY <file>, …), nor end"),
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn run_hosted(
    o: &LiveOptions,
    ho: &HostedOptions,
    phone: &mut Phone,
    addr: SocketAddr,
    stream_id: &str,
    opened: Value,
    calibration: Option<Vec<(String, Vec<u8>)>>,
    status_device: &Value,
    strobe: Option<Strobe>,
) -> Result<StreamSummary, String> {
    let clock = RefClock::new();
    let capture_id = new_capture_id(&o.out, stream_id);
    // the phone has just begun to listen: its port is tried for a while
    let t = Instant::now();
    let (s, r, hello) = loop {
        match connect(addr, stream_id, &clock, &capture_id) {
            Ok(c) => break c,
            Err(e) if t.elapsed() < FIRST_CONNECT => {
                log::info!("stream {stream_id}: connecting: {e}");
                std::thread::sleep(life::RECONNECT);
            }
            Err(e) => return Err(e),
        }
    };
    let opening = Opening {
        hello: hello.clone(),
        address: phone.address().to_string(),
        open: Some(opened),
        calibration,
        status_device: Some(status_device.clone()),
    };
    let stream = Stream::create(o, Role::Hosted, &capture_id, &clock, opening)?;
    if let Some(s) = strobe {
        stream.light_with(s);
    }
    if let Err(e) = stream.attach(r, &s, &hello, format!("{addr}")) {
        stream.give_up(&format!("its first connection: {e}"));
        stream.wait(Duration::from_secs(60));
        return Err(e);
    }
    eprintln!("capture {}", stream.capture_dir().display());
    let _control = match ho.control.map(|p| crate::control::Control::listen(p, stream.clone())) {
        Some(Err(e)) => {
            // told before the scan is under way: a program that counts on the port would find none
            stream.end("the control port cannot be opened");
            stream.wait(Duration::from_secs(60));
            return Err(e);
        }
        c => c.and_then(Result::ok),
    };
    let _view = match ho.view.map(|p| crate::view::serve(p, stream.view())) {
        Some(Err(e)) => {
            stream.end("the view port cannot be opened");
            stream.wait(Duration::from_secs(60));
            return Err(e);
        }
        v => v.and_then(Result::ok),
    };
    let input = ho.stdin.then(stdin_lines);
    if ho.stdin {
        eprintln!("streaming: Enter (or end) stops it; an engine command (SCAN_START, PLANE_START, …) runs it");
    }
    let t0 = Instant::now();
    let mut last_try = Instant::now();
    let mut ended = false;
    loop {
        if let Some(s) = stream.wait(Duration::from_millis(100)) {
            return Ok(s);
        }
        if !ended && ho.seconds.is_some_and(|sec| t0.elapsed().as_secs_f64() >= sec) {
            stream.end("done");
            ended = true;
        }
        if let Some(rx) = &input {
            while let Ok(line) = rx.try_recv() {
                if !ended && typed(&stream, &line) {
                    stream.end("done");
                    ended = true;
                }
            }
        }
        // the connection lost: again with the same stream_id, once a second
        if !ended && !stream.is_connected() && last_try.elapsed() >= life::RECONNECT {
            last_try = Instant::now();
            match connect(addr, stream_id, &clock, stream.capture_id()) {
                Ok((s, r, hello)) => match stream.attach(r, &s, &hello, format!("{addr}")) {
                    Ok(()) => eprintln!("stream {stream_id}: connected again"),
                    Err(e) => eprintln!("stream {stream_id}: connected again, but {e}"),
                },
                Err(e) => log::info!("stream {stream_id}: connecting again: {e}"),
            }
        }
    }
}

// ── phone-led: the phone connects ───────────────────────────────────────────

/// What `serve` does beyond listening.
#[derive(Clone, Debug)]
pub struct ServeOptions {
    /// Stop once the first stream is over.
    pub once: bool,
    /// Stop after this long, ending every stream.
    pub seconds: Option<f64>,
    /// `q` (or `quit`) on the standard input ends every stream and stops.
    pub stdin: bool,
    /// At most this many streams at once, and this many from one address:
    /// a phone's `HELLO` past them is refused.
    pub max_streams: usize,
    pub max_streams_per_peer: usize,
    /// At most this many connections whose `HELLO` has not come: one more
    /// is closed at once.
    pub max_handshakes: usize,
    /// A phone's whole `HELLO` must come within this of its connection.
    pub hello_wait: Duration,
    /// Who may connect: a connection from elsewhere is closed at once.
    /// Empty: anyone (`easyscanner-host serve` always gives some, the
    /// network it listens on by default).
    pub allow: Vec<crate::net::Net>,
}

impl Default for ServeOptions {
    fn default() -> ServeOptions {
        ServeOptions {
            once: false,
            seconds: None,
            stdin: false,
            max_streams: 8,
            max_streams_per_peer: 3,
            max_handshakes: 16,
            hello_wait: life::HELLO_WAIT,
            allow: Vec::new(),
        }
    }
}

/// `easyscanner-host serve`: listens for phones (phone-led, STREAM.md); one
/// stream per phone, each its own capture. Returns each stream's summary.
pub fn serve(listener: TcpListener, o: &LiveOptions, so: &ServeOptions) -> Result<Vec<StreamSummary>, String> {
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    serve_from(|| listener.accept(), o, so)
}

/// [`serve`] with its connections from `incoming`, which must not wait for
/// one (`WouldBlock` when none is there). An error of `incoming` (no file
/// descriptor left, a connection reset before it was taken) is said and
/// waited out: `serve` goes on, and every stream is ended and written when
/// it stops.
pub fn serve_from(mut incoming: impl FnMut() -> std::io::Result<(TcpStream, SocketAddr)>, o: &LiveOptions, so: &ServeOptions) -> Result<Vec<StreamSummary>, String> {
    let clock = RefClock::new();
    let served = Arc::new(Served::default());
    let mut summaries = Vec::new();
    let input = so.stdin.then(stdin_lines);
    let t0 = Instant::now();
    let mut stopping = false;
    let mut handshakes = 0u64;
    let mut backoff = Duration::ZERO;
    loop {
        match incoming() {
            Ok((s, peer)) => {
                backoff = Duration::ZERO;
                handshakes += 1;
                take(s, peer, handshakes, &served, &clock, o, so);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => {
                backoff = (backoff * 2).clamp(Duration::from_millis(50), Duration::from_secs(1));
                eprintln!("accept: {e}; again in {} ms", backoff.as_millis());
                std::thread::sleep(backoff);
            }
        }
        // a HELLO not whole by its deadline: its connection is cut
        let now = Instant::now();
        for (deadline, cut) in lock(&served.handshakes).values() {
            if now >= *deadline {
                let _ = cut.shutdown(std::net::Shutdown::Both);
            }
        }
        if let Some(rx) = &input {
            while let Ok(line) = rx.try_recv() {
                let t = line.trim();
                if t == "q" || t == "quit" {
                    stopping = true;
                }
            }
        }
        if so.seconds.is_some_and(|s| t0.elapsed().as_secs_f64() >= s) {
            stopping = true;
        }
        // the streams that are over
        let over: Vec<String> = lock(&served.streams).iter().filter(|(_, (_, s))| s.is_done()).map(|(k, _)| k.clone()).collect();
        for k in over {
            if let Some((_, s)) = lock(&served.streams).remove(&k)
                && let Some(sum) = s.wait(Duration::from_secs(60))
            {
                println!("{sum}");
                summaries.push(sum);
            }
        }
        if so.once && !summaries.is_empty() {
            stopping = true;
        }
        if stopping {
            for (_, cut) in lock(&served.handshakes).values() {
                let _ = cut.shutdown(std::net::Shutdown::Both);
            }
            let all: Vec<Arc<Stream>> = std::mem::take(&mut *lock(&served.streams)).into_values().map(|(_, s)| s).collect();
            for s in &all {
                s.end("the host stopped");
            }
            for s in all {
                if let Some(sum) = s.wait(Duration::from_secs(60)) {
                    println!("{sum}");
                    summaries.push(sum);
                }
            }
            return Ok(summaries);
        }
    }
}

/// What `serve` shares with its connections' threads.
#[derive(Default)]
struct Served {
    /// By capture id, with the address of the phone that opened it: a
    /// stream that is over keeps its place until its summary is taken.
    streams: Mutex<BTreeMap<String, (std::net::IpAddr, Arc<Stream>)>>,
    /// The connections whose `HELLO` has not come, by number: its deadline,
    /// and the connection, to cut it then.
    handshakes: Mutex<BTreeMap<u64, (Instant, TcpStream)>>,
}

/// A new connection: closed at once when it comes from outside the
/// networks allowed, or when too many wait for their `HELLO`; else
/// answered on a thread of its own.
fn take(s: TcpStream, peer: SocketAddr, n: u64, served: &Arc<Served>, clock: &RefClock, o: &LiveOptions, so: &ServeOptions) {
    if !so.allow.is_empty() && !so.allow.iter().any(|net| net.contains(peer.ip())) {
        log::warn!("{peer}: not of a network allowed to connect: closed");
        return;
    }
    {
        let mut waiting = lock(&served.handshakes);
        if waiting.len() >= so.max_handshakes {
            log::warn!("phone {peer}: {} connections wait for their HELLO: closed", waiting.len());
            return;
        }
        let Ok(cut) = s.try_clone() else { return };
        waiting.insert(n, (Instant::now() + so.hello_wait, cut));
    }
    let (sv, clock, o, so) = (served.clone(), clock.clone(), o.clone(), so.clone());
    let spawned = std::thread::Builder::new().name("stream-accept".into()).spawn(move || {
        let r = accept(s, peer, n, &sv, &clock, &o, &so);
        lock(&sv.handshakes).remove(&n);
        if let Err(e) = r {
            eprintln!("phone {peer}: {e}");
        }
    });
    // without its thread the connection is dropped, and closed, with the closure
    if let Err(e) = spawned {
        lock(&served.handshakes).remove(&n);
        eprintln!("phone {peer}: no thread for its connection: {e}");
    }
}

/// A phone's connection: its `HELLO` first, the host's answer; a new
/// stream, or one it reconnects to (taking over a connection silent for 2 s).
/// A new stream is made while its `HELLO` is answered, under the lock of the
/// streams, so a second `HELLO` for it finds it; a stream that cannot be made,
/// or one past the limits of [`ServeOptions`], is refused in the host's `HELLO`.
fn accept(s: TcpStream, peer: SocketAddr, n: u64, served: &Served, clock: &RefClock, o: &LiveOptions, so: &ServeOptions) -> Result<(), String> {
    s.set_nonblocking(false).map_err(|e| e.to_string())?;
    s.set_nodelay(true).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(so.hello_wait)).map_err(|e| e.to_string())?;
    let mut r = Reader::new(BufReader::new(s.try_clone().map_err(|e| e.to_string())?), Side::Phone);
    let mut w = Writer::new(s.try_clone().map_err(|e| e.to_string())?);
    let address = format!("tcp://{peer}");
    // the stream, and whether it is new
    let mut taken: Option<(Arc<Stream>, bool)> = None;
    let answered = hello::answer(&mut r, &mut w, &Expect { from: Side::Phone, stream_id: None }, |p| {
        // the HELLO came in time: its connection is no longer cut at the deadline
        if lock(&served.handshakes).remove(&n).is_none() {
            return Err("the HELLO came too late".into());
        }
        let mut map = lock(&served.streams);
        if let Some((_, st)) = map.values().find(|(_, st)| st.stream_id() == p.stream_id && !st.is_done()) {
            if !st.may_take_over() {
                return Err(format!("stream {} has a connection that is not silent", p.stream_id));
            }
            st.reserve();
            taken = Some((st.clone(), false));
            return Ok(host_hello(&p.stream_id, clock, st.capture_id()));
        }
        let open: Vec<std::net::IpAddr> = map.values().filter(|(_, st)| !st.is_done()).map(|(ip, _)| *ip).collect();
        if open.len() >= so.max_streams {
            return Err(format!("this host takes {} streams at once", so.max_streams));
        }
        if open.iter().filter(|ip| **ip == peer.ip()).count() >= so.max_streams_per_peer {
            return Err(format!("this host takes {} streams at once from one address", so.max_streams_per_peer));
        }
        let id = new_capture_id(&o.out, &p.stream_id);
        let opening = Opening { hello: p.clone(), address: address.clone(), open: None, calibration: None, status_device: None };
        let st = Stream::create(o, Role::PhoneLed, &id, clock, opening).map_err(|e| format!("the host cannot take the stream: {e}"))?;
        st.reserve();
        map.insert(id.clone(), (peer.ip(), st.clone()));
        taken = Some((st, true));
        Ok(host_hello(&p.stream_id, clock, &id))
    });
    let (hello, stream, new) = match (answered, taken) {
        (Ok(h), Some((st, new))) => (h, st, new),
        (Err(e), Some((st, true))) => {
            st.give_up(&format!("the host's HELLO did not go: {e}"));
            return Err(e.to_string());
        }
        (Err(e), _) => return Err(e.to_string()),
        (Ok(_), None) => return Err("no stream".into()),
    };
    if new {
        eprintln!("phone {peer}: stream {} into {}", stream.stream_id(), stream.capture_dir().display());
    }
    stream.attach(r, &s, &hello, address).inspect_err(|e| {
        if new {
            stream.give_up(&format!("its first connection: {e}"));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_second_has_the_counters_and_the_whole_latencies() {
        // research/lines/strobed.py reads these names: `frames`, `bytes`, and a `median` of each latency
        let ms = spread_json(spread(&[4.0, 5.0, 6.0]));
        let status = json!({"frames_received": 9, "engine_ms": 5.0, "latency_ms": {"arrival": ms, "result": ms}});
        let line = json!({"frames": 3, "bytes": 1000, "latency_ms": ms, "decode_ms": ms, "engine_ms": ms, "result_ms": ms});
        let s = second(&status, &line);
        assert_eq!((&s["frames_received"], &s["frames"], &s["bytes"]), (&json!(9), &json!(3), &json!(1000)));
        for k in ["latency_ms", "decode_ms", "engine_ms", "result_ms"] {
            assert_eq!(s[k]["median"], 5.0, "{k}");
        }
        assert_eq!(status["engine_ms"], 5.0, "the phone is told what it was");
    }

    #[test]
    fn spreads_and_commands() {
        let s = spread(&[5.0, 1.0, 3.0, 2.0, 4.0]).unwrap();
        assert_eq!((s.median, s.p95), (3.0, 5.0));
        assert!(spread(&[]).is_none());
        assert_eq!(parse_command("SCAN_START"), Some((cmd::SCAN_START, String::new())));
        assert_eq!(parse_command("export_ply  out.ply "), Some((cmd::EXPORT_PLY, "out.ply".into())));
        assert_eq!(parse_command("8"), Some((8, String::new())));
        assert_eq!(parse_command("SCAN"), None);
    }

    #[test]
    fn the_phones_paths_in_messages_and_its_configuration_held_in_range() {
        let paths = vec![("/host/c.engine/exports/x.ply".to_string(), "/sdcard/x.ply".to_string())];
        let mut m = json!({"lines": ["saved /host/c.engine/exports/x.ply", 3], "last": {"file": "/host/c.engine/exports/x.ply"}});
        to_phone(&mut m, &paths);
        assert_eq!(m, json!({"lines": ["saved /sdcard/x.ply", 3], "last": {"file": "/sdcard/x.ply"}}));
        let mut cfg = json!({"max_cloud_points": 1e12, "board": {"squares_x": 100000, "squares_y": 8}, "calib_views": -5, "laser": {"thresh": 12}});
        let said = clamp_config(&mut cfg);
        assert_eq!(cfg["max_cloud_points"], 20_000_000);
        assert_eq!((cfg["board"]["squares_x"].as_i64(), cfg["board"]["squares_y"].as_i64(), cfg["calib_views"].as_i64()), (Some(64), Some(8), Some(4)));
        assert_eq!(said.len(), 3, "{said:?}");
        assert_eq!(cfg["laser"]["thresh"], 12, "the rest as it was");
    }

    #[test]
    fn a_capture_is_named_by_its_streams_first_letters_and_digits() {
        let out = std::env::temp_dir().join("easyscanner-capture-id");
        assert!(new_capture_id(&out, "5f1c2a9e0b7d").ends_with("-5f1c2a"));
        // no panic on letters of more than a byte, nothing but letters and digits
        assert!(new_capture_id(&out, "ü/../ab").ends_with("-ab"));
    }

    #[test]
    fn the_imu_waiting_for_the_engine_is_its_last_ten_seconds() {
        // 30 s at 1 kHz, no frame taken: the last 10 s stay
        let mut imu: Vec<ImuSample> = (0..30_000).map(|i| ImuSample { t_ns: i * 1_000_000, kind: 1, v: [0.0; 3] }).collect();
        trim_imu(&mut imu);
        assert_eq!((imu.len(), imu[0].t_ns), (10_001, 29_999_000_000 - IMU_KEEP_NS));
        // times that do not move: the count is bounded all the same
        let mut same: Vec<ImuSample> = (0..40_000).map(|_| ImuSample { t_ns: 5, kind: 2, v: [0.0; 3] }).collect();
        trim_imu(&mut same);
        assert_eq!(same.len(), IMU_KEEP);
    }

    #[test]
    fn a_hosted_engine_takes_the_phones_camera_where_its_own_settings_say_none() {
        let hello = Json::from_value(json!({
            "engine_camera": {"id": "0", "guess": {"fx": 3125.0}, "focus_diopters": 2.22, "timestamp_source": "realtime"},
            "clocks": {"boot_minus_mono_ns": 1234},
        }))
        .unwrap();
        let cfg = hosted_config(Some(&json!({"camera": {"id": "mine"}, "laser": {"enabled": true}})), &hello);
        assert_eq!(cfg["camera"]["id"], "mine");
        assert_eq!(cfg["camera"]["focus_diopters"], 2.22);
        assert_eq!(cfg["imu"]["boot_minus_mono_ns"], 1234);
        assert_eq!(cfg["laser"]["enabled"], true);
    }
}
