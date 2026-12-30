//! Two phones in one scan (docs/TWO_PHONES.md): `easyscanner-host pair` and
//! `replay-pair`.
//!
//! Each phone's stream is what it is with one phone, with a capture, an engine
//! and a tracker of its own ([`Stream`]). What is of both is here: one strobe
//! board ([`PairStrobe`]), the commands to both engines, one folder that holds
//! the two captures, and the [`Joint`], which is given every frame of both
//! after its own engine has had it ([`EyeTap`]) and owns the one cloud.
//!
//! A phone that drops out does not end the scan, the other goes on. Both
//! phones' streams are closed and the board is dark however it ends
//! ([`Open`], [`Ends`]).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::net::SocketAddr;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::{Duration, Instant, SystemTime};

use easyscanner_engine::{FrameMeta, cmd};
use easyscanner_stream::clock::{Fit, RefClock, fits};
use easyscanner_stream::life;
use easyscanner_stream::message::valid_stream_id;
use scan_algo::gate::GateCfg;
use scan_algo::geom::Pose;
use serde_json::{Map, Value, json};

use crate::boardless;
use crate::capture::{CALIBRATION_DIR, Capture, jsonl};
use crate::control::Control;
use crate::hosted::{CALIBRATION_FILES, Phone};
use crate::joint::{self, Joint, Seen};
use crate::live::{self, LiveOptions, Opening, Role, Stream, StreamSummary, Tap, Tapped, parse_command};
use crate::pair_strobe::{GAP_NS, PairStrobe, Side, fastest};
use crate::refine::When;
use crate::replay::{self, InTurn, Source, Step};
use crate::rig::{A, B, EYES, PAIR_JSON, PAIR_SCHEMA, Rig};
use crate::strobe::{self, Board, Moment};
use crate::writer::{publish, utc};

pub const CAPTURE_SCHEMA: &str = "easyscanner.pair_capture.v1";
pub const PAIR_LOG: &str = "pair.jsonl";
pub const JOINT_DIR: &str = "joint";
/// The pair's own folder among the calibrations.
pub const TWO: &str = "two";
/// The readout taken for the frame rate where none is given: a phone may report one far too short, and this is the longest
/// measured so far (a Galaxy A23's).
const READOUT_NS: i64 = 29_650_000;
/// A camera's focal length is another one from this much on.
const OTHER_LENS: f64 = 1e-3;
/// How long an engine command may take ([`crate::control`]).
const ANSWER_WAIT: Duration = Duration::from_secs(60);
const END_WAIT: Duration = Duration::from_secs(60);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ── what the two have in common, live and replayed ──────────────────────────

/// What the engines ran, for the joint to be told once of what both did.
#[derive(Default)]
struct Ran {
    /// What one ran and the other has not yet: the code, the argument, the answer.
    waiting: [VecDeque<(i32, String, String)>; 2],
    /// An engine that runs nothing any more.
    over: [bool; 2],
}

/// The [`Joint`] of two streams, or none: without the pair's calibration each phone goes by itself. It is an extra: if it fails,
/// the streams, their engines and their captures go on.
#[derive(Default)]
struct Both {
    joint: RwLock<Option<Joint>>,
    ran: Mutex<Ran>,
    /// What it had to say of the last command.
    said: Mutex<Option<String>>,
    notes: Mutex<Vec<String>>,
}

impl Both {
    fn with<T>(&self, f: impl FnOnce(&Joint) -> T) -> Option<T> {
        let failed = {
            let j = self.joint.read().unwrap_or_else(PoisonError::into_inner);
            let j = j.as_ref()?;
            match panic::catch_unwind(AssertUnwindSafe(|| f(j))) {
                Ok(v) => return Some(v),
                Err(p) => live::panic_text(&*p),
            }
        };
        self.joint.write().unwrap_or_else(PoisonError::into_inner).take();
        self.note(format!("joint: failed, off from here on, each phone goes by itself: {failed}"));
        None
    }

    fn note(&self, n: String) {
        eprintln!("{n}");
        lock(&self.notes).push(n);
    }

    fn after(&self, eye: usize, code: i32, arg: &str, answer: &str) {
        // each engine's own log
        if matches!(code, cmd::LOG_OPEN | cmd::LOG_CLOSE) {
            return;
        }
        let mine = (code, arg.to_string(), answer.to_string());
        let theirs = {
            let mut ran = lock(&self.ran);
            let other = &mut ran.waiting[1 - eye];
            match other.iter().position(|r| r.0 == code).and_then(|i| other.remove(i)) {
                Some(t) => t,
                None if ran.over[1 - eye] => (code, String::new(), String::new()),
                None => return ran.waiting[eye].push_back(mine),
            }
        };
        self.both_ran(if eye == A { [mine, theirs] } else { [theirs, mine] });
    }

    fn both_ran(&self, [a, b]: [(i32, String, String); 2]) {
        let arg = if a.1.is_empty() { &b.1 } else { &a.1 };
        log::debug!(target: "joint", "after {}", cmd::name(a.0).unwrap_or("?"));
        if let Some(said) = self.with(|j| j.after(a.0, arg, [&a.2, &b.2])).flatten() {
            lock(&self.notes).push(said.clone());
            *lock(&self.said) = Some(said);
        }
    }

    /// This phone's engine runs nothing any more: what the other's ran alone is told so.
    fn over(&self, eye: usize) {
        let left = {
            let mut ran = lock(&self.ran);
            ran.over[eye] = true;
            std::mem::take(&mut ran.waiting[1 - eye])
        };
        for r in left {
            let none = (r.0, String::new(), String::new());
            self.both_ran(if eye == A { [none, r] } else { [r, none] });
        }
    }

    /// The end of it: what there is to say.
    fn close(&self) -> Vec<String> {
        let j = self.joint.write().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(j) = j {
            match panic::catch_unwind(AssertUnwindSafe(|| j.said().into_iter().chain(j.close()).collect::<Vec<_>>())) {
                Ok(said) => lock(&self.notes).extend(said),
                Err(p) => lock(&self.notes).push(format!("joint: failed as it closed: {}", live::panic_text(&*p))),
            }
        }
        std::mem::take(&mut *lock(&self.notes))
    }
}

/// One phone's frames on their way to the [`Joint`].
struct EyeTap {
    eye: usize,
    both: Arc<Both>,
    /// The joint's cloud as last given out.
    serial: u64,
    levels: Vec<Vec<[f32; 3]>>,
    /// The flash that lit the last frame.
    last: Option<i64>,
}

impl EyeTap {
    fn new(eye: usize, both: &Arc<Both>) -> EyeTap {
        EyeTap { eye, both: both.clone(), serial: 0, levels: Vec::new(), last: None }
    }
}

impl Tap for EyeTap {
    fn imu(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        self.both.with(|j| j.imu(self.eye, kind, ts, xyz));
    }

    fn frame(&mut self, f: Tapped) {
        let Moment { n, t_ns } = f.flash.unwrap_or_default();
        log::debug!(target: "joint", "frame {} {} {n:?} {t_ns:?}", EYES[self.eye], f.ts_ns);
        self.last = n;
        let (eye, have) = (self.eye, self.serial);
        let newer = self.both.with(|j| {
            j.frame(Seen { eye, n, t_ns, ts_ns: f.ts_ns, meta: f.meta, out: f.out, frame: f.frame, parts: f.parts, doubt: f.doubt, shape: f.shape });
            j.cloud(have)
        });
        if let Some((serial, dots)) = newer.flatten() {
            self.serial = serial;
            self.levels.iter_mut().for_each(Vec::clear);
            for [x, y, z, level] in dots {
                let l = level.max(0.0) as usize;
                if self.levels.len() <= l {
                    self.levels.resize(l + 1, Vec::new());
                }
                self.levels[l].push([x, y, z]);
            }
        }
    }

    fn after(&mut self, code: i32, arg: &str, answer: &str) {
        self.both.after(self.eye, code, arg, answer);
    }

    fn preview(&self) -> Option<(u64, &[Vec<[f32; 3]>])> {
        (self.serial > 0).then_some((self.serial, &self.levels[..]))
    }

    fn elsewhere(&self) -> Option<(Pose, f64)> {
        let n = self.last?;
        self.both.with(|j| j.from_the_other(self.eye, n)).flatten()
    }
}

/// The pair's calibration, `pair.json`, as it was read and as it is used: not where it is of other cameras than those whose
/// calibrations lie in `eyes`. What there is to say of it.
fn rig(text: &Value, eyes: [&Path; 2]) -> Result<Rig, String> {
    if text["schema"] != PAIR_SCHEMA {
        return Err(format!("{PAIR_JSON}: schema {}, not {PAIR_SCHEMA}", text["schema"]));
    }
    let r: Rig = serde_json::from_value(text.clone()).map_err(|e| format!("{PAIR_JSON}: {e}"))?;
    for (e, of) in [(A, r.a), (B, r.b)] {
        let file = eyes[e].join(scan_algo::config::INTRINSICS_FILE);
        let own: Option<Value> = fs::read(&file).ok().and_then(|b| serde_json::from_slice(&b).ok());
        let (Some(of), Some(own)) = (of, own) else { continue };
        let own = ["width", "height", "fx"].map(|k| own[k].as_f64().unwrap_or(0.0));
        if (of.width, of.height) != (own[0], own[1]) || (of.fx / own[2] - 1.0).abs() > OTHER_LENS {
            return Err(format!(
                "{PAIR_JSON} is of another calibration of phone {}'s camera ({}x{}, fx {:.1}) than the one beside it ({}x{}, fx {:.1})",
                EYES[e], of.width, of.height, of.fx, own[0], own[1], own[2]
            ));
        }
    }
    Ok(r)
}

fn by_itself(why: &str) -> String {
    format!("the two phones are not joined, each goes by itself: {why}")
}

/// `--boardless`: each phone's own file, in its folder.
fn follow(o: &Option<boardless::Options>, dir: &Path) -> Result<Option<boardless::Options>, String> {
    let Some(o) = o else { return Ok(None) };
    let phone = dir.join(boardless::PHONE_JSON);
    if !phone.is_file() {
        return Err(format!("--boardless: no {}", phone.display()));
    }
    Ok(Some(boardless::Options { phone, ..o.clone() }))
}

// ── live ────────────────────────────────────────────────────────────────────

/// What `pair` is asked for.
#[derive(Clone, Debug)]
pub struct Options {
    /// The pair's capture goes into `<out>/<pair_id>/`.
    pub out: PathBuf,
    /// Its folder [`TWO`] is the pair's: `pair.json`, and each phone's own files in `a` and `b`.
    pub calibrations: PathBuf,
    pub strobe: strobe::Options,
    /// `POST /lock` first with this body; else both cameras must be locked.
    pub lock: Option<Value>,
    /// The `/stream/open` body of both; the frame rate, the exposure and the ISO come from below.
    pub open: Value,
    /// Default: the highest whole rate at which a flash fits both shutters in every phase.
    pub fps: Option<u32>,
    pub exposure_ns: Option<i64>,
    pub iso: [Option<i64>; 2],
    pub readout_ns: [Option<i64>; 2],
    pub config: Option<Value>,
    /// A scan begins with the streams.
    pub scan: bool,
    pub adjust: When,
    /// Its `phone` is each phone's own `boardless.json`.
    pub boardless: Option<boardless::Options>,
    pub chunk_s: f64,
    pub max_side: Option<usize>,
    pub print: bool,
    pub seconds: Option<f64>,
    pub stdin: bool,
    pub control: Option<u16>,
    pub view: Option<u16>,
    /// A phone without a connection for so long is not waited for any more.
    pub give_up: Duration,
}

/// On the mount the light meets a camera's line of sight at 12 to 14 deg at a scan's distances, and at 9 where the gate still takes points
/// (cad/two-phones/README.md): asked for the 15 deg that a laser beside one phone gives, it would throw most of them away.
const LEAST_DEG: f64 = 8.0;

/// The engines' configuration for a pair at `fps`. `given` is meant for one phone at 30 frames a second: the gate's `recover_frames` is to
/// last as long, and its `min_incidence_deg` to suit the mount.
fn paced(given: Option<&Value>, fps: u32) -> Value {
    let mut cfg = given.filter(|v| v.is_object()).cloned().unwrap_or_else(|| json!({}));
    let gate = cfg.as_object_mut().expect("an object").entry("gate").or_insert_with(|| json!({}));
    if let Some(g) = gate.as_object_mut() {
        let of_one = GateCfg::default();
        let frames = g.get("recover_frames").and_then(Value::as_f64).unwrap_or(f64::from(of_one.recover_frames));
        // none is none
        let frames = if frames > 0.0 { (frames * f64::from(fps) / 30.0).round().max(2.0) } else { 0.0 };
        g.insert("recover_frames".into(), json!(frames as u32));
        let deg = g.get("min_incidence_deg").and_then(Value::as_f64).unwrap_or(of_one.min_incidence_deg);
        g.insert("min_incidence_deg".into(), json!(deg.min(LEAST_DEG)));
    }
    cfg
}

/// What a pair's run came to.
#[derive(Clone, Debug)]
pub struct Summary {
    pub pair_id: String,
    pub dir: PathBuf,
    pub streams: Vec<StreamSummary>,
    pub notes: Vec<String>,
}

impl Summary {
    /// One phone at least went to the end, and nothing failed on this side.
    pub fn done(&self) -> bool {
        self.streams.iter().any(|s| s.outcome == "done")
    }
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pair {}: {}", self.pair_id, self.dir.display())?;
        for (e, s) in EYES.iter().zip(&self.streams) {
            write!(f, "\nphone {e}: {s}")?;
        }
        for n in &self.notes {
            write!(f, "\n  note: {n}")?;
        }
        Ok(())
    }
}

/// A phone whose stream may be open: closed when this is dropped.
pub(crate) struct Open {
    phone: Phone,
    /// What a person is told of it begins with this: `phone a`.
    name: String,
    port: u16,
    stream_id: Option<String>,
    answer: Value,
    device: Value,
}

/// A phone's connection, its `HELLO` read.
type Met = (std::net::TcpStream, easyscanner_stream::framing::Reader<std::io::BufReader<std::net::TcpStream>>, easyscanner_stream::hello::Hello);

impl Open {
    /// The phone found, its camera locked; nothing is open yet.
    pub(crate) fn find(name: &str, url: &str, hint: Option<&Value>) -> Result<Open, String> {
        let of = |e: String| format!("{name} ({url}): {e}");
        let mut phone = Phone::new(url).map_err(of)?;
        let mut status = phone.identify().map_err(|e| of(e.into()))?;
        let caps = phone.capabilities().map_err(|e| of(e.into()))?;
        let Some(stream) = &caps.stream else {
            return Err(of(format!("it cannot stream: {}", caps.stream_refusal.as_deref().unwrap_or("its capabilities have no stream"))));
        };
        if !stream.clock {
            return Err(of("its app is too old for a strobe: it cannot exchange times with its clock".into()));
        }
        if let Some(hint) = hint {
            phone.lock(hint).map_err(|e| of(e.into()))?;
            status = phone.identify().map_err(|e| of(e.into()))?;
        }
        if status.mode != "locked" {
            return Err(of(format!("the camera is {} (not locked on a profile): lock it first, or pass --lock", status.mode)));
        }
        Ok(Open { phone, name: name.into(), port: stream.port.unwrap_or(life::STREAM_PORT), stream_id: None, answer: Value::Null, device: status.device })
    }

    pub(crate) fn open(&mut self, body: &Value) -> Result<(), String> {
        let of = |e: String| format!("{}: {e}", self.name);
        self.answer = self.phone.stream_open(body).map_err(|e| of(e.into()))?;
        let id = self.answer["stream_id"].as_str().unwrap_or("").to_string();
        if !valid_stream_id(&id) {
            let _ = self.phone.stream_close(None);
            return Err(of(format!("/stream/open answered stream_id {:?}, not 12 lower-case hex digits: the stream is closed", self.answer.get("stream_id"))));
        }
        self.port = self.answer["port"].as_u64().map_or(self.port, |p| p as u16);
        eprintln!("{}: stream {id} open on {}, port {}", self.name, self.phone.address(), self.port);
        self.stream_id = Some(id);
        Ok(())
    }

    fn addr(&self) -> SocketAddr {
        SocketAddr::new(self.phone.socket_addr().ip(), self.port)
    }

    pub(crate) fn address(&self) -> &str {
        self.phone.address()
    }

    /// It has just begun to listen, and is tried for a while.
    pub(crate) fn meet(&self, clock: &RefClock, capture_id: &str) -> Result<Met, String> {
        let id = self.stream_id.as_deref().unwrap_or("");
        let t = Instant::now();
        loop {
            match live::connect(self.addr(), id, clock, capture_id) {
                Ok(c) => return Ok(c),
                Err(e) if t.elapsed() < live::FIRST_CONNECT => {
                    log::info!("{}: connecting: {e}", self.name);
                    std::thread::sleep(life::RECONNECT);
                }
                Err(e) => return Err(format!("{}: {e}", self.name)),
            }
        }
    }

    fn close(&mut self) -> Option<Result<Value, String>> {
        let id = self.stream_id.take()?;
        // on a connection of its own: a phone that vanished costs seconds then, and not the two minutes the kept one waits for it
        let closed = Phone::new(self.phone.address()).and_then(|mut p| Ok(p.stream_close(Some(&id))?));
        Some(closed.map_err(|e| format!("/stream/close: {e}")))
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// The streams end with this, whatever happened to what drove them.
struct Ends(Vec<Arc<Stream>>);

impl Drop for Ends {
    fn drop(&mut self) {
        self.0.iter().filter(|s| !s.is_done()).for_each(|s| s.end("the host failed"));
        for s in &self.0 {
            let _ = s.wait(END_WAIT);
        }
    }
}

/// The board is dark after this.
struct Dark(Arc<PairStrobe>);

impl Drop for Dark {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// `pair.jsonl`.
struct Log {
    file: Mutex<BufWriter<File>>,
    clock: RefClock,
    /// The latest frame's moment on a's camera clock.
    latest: AtomicI64,
}

impl Log {
    fn line(&self, k: &str, rest: Value) {
        let mut o = Map::new();
        o.insert("k".into(), json!(k));
        o.insert("t_host_us".into(), json!(self.clock.now_us()));
        if let Value::Object(r) = rest {
            o.extend(r);
        }
        let mut f = lock(&self.file);
        let ok = serde_json::to_writer(&mut *f, &o).is_ok() && f.write_all(b"\n").is_ok() && f.flush().is_ok();
        if !ok {
            log::warn!("{PAIR_LOG}: a line could not be written");
        }
    }

    /// When a frame was: by the flash that lit it, else by the clocks.
    fn moment(&self, eye: usize, ts_ns: i64, m: Moment) {
        self.latest.fetch_max(m.t_ns.unwrap_or(i64::MIN), Ordering::SeqCst);
        if m.n.is_some() {
            self.line("flash", json!({"eye": EYES[eye], "ts_ns": ts_ns, "n": m.n, "t_ns": m.t_ns}));
        } else if m.t_ns.is_some() {
            self.line("frame", json!({"eye": EYES[eye], "ts_ns": ts_ns, "t_ns": m.t_ns}));
        }
    }

    fn latest(&self) -> Option<i64> {
        Some(self.latest.load(Ordering::SeqCst)).filter(|t| *t != i64::MIN)
    }
}

/// A pair's run: what its ports and its threads share.
struct Run {
    pair_id: String,
    dir: PathBuf,
    streams: [Arc<Stream>; 2],
    strobe: Arc<PairStrobe>,
    both: Arc<Both>,
    log: Arc<Log>,
    /// Why a phone is not there.
    gone: Mutex<[Option<String>; 2]>,
    ending: AtomicBool,
}

impl Run {
    fn end(&self, why: &str) {
        self.ending.store(true, Ordering::SeqCst);
        self.strobe.ending();
        self.streams.iter().for_each(|s| s.end(why));
    }

    fn gone(&self, eye: usize, why: String) {
        if lock(&self.gone)[eye].replace(why.clone()).is_some() {
            return;
        }
        self.strobe.gone(eye);
        eprintln!("phone {} is gone: {why}; the other goes on", EYES[eye]);
        self.log.line("gone", json!({"eye": EYES[eye], "why": why, "t_ns": self.log.latest()}));
        self.both.with(|j| j.gone(eye));
    }

    fn back(&self, eye: usize) {
        if lock(&self.gone)[eye].take().is_none() {
            return;
        }
        self.strobe.back(eye);
        eprintln!("phone {} is back", EYES[eye]);
        self.log.line("back", json!({"eye": EYES[eye], "t_ns": self.log.latest()}));
        self.both.with(|j| j.back(eye));
    }

    /// Watches a phone's connection until its stream is over, and connects again when it is lost, once a second.
    fn watch(&self, eye: usize, addr: SocketAddr, clock: &RefClock) {
        let s = &self.streams[eye];
        let mut tried = Instant::now();
        while !s.is_done() {
            std::thread::sleep(Duration::from_millis(50));
            if s.is_connected() {
                self.back(eye);
                continue;
            }
            if self.ending.load(Ordering::SeqCst) || s.is_done() {
                continue;
            }
            self.gone(eye, s.why_lost());
            if tried.elapsed() < life::RECONNECT {
                continue;
            }
            tried = Instant::now();
            match live::connect(addr, s.stream_id(), clock, s.capture_id()) {
                Ok((c, r, hello)) => {
                    if let Err(e) = s.attach(r, &c, &hello, addr.to_string()) {
                        eprintln!("phone {}: connected again, but {e}", EYES[eye]);
                    }
                }
                Err(e) => log::info!("phone {}: connecting again: {e}", EYES[eye]),
            }
        }
        if self.ending.load(Ordering::SeqCst) {
            self.strobe.gone(eye);
        } else {
            self.gone(eye, s.why_lost());
        }
        self.both.over(eye);
    }

    /// The command to every engine that still runs, at once, and their answers.
    fn command(&self, code: i32, arg: &str) -> Value {
        let name = cmd::name(code).map_or_else(|| code.to_string(), str::to_string);
        self.log.line("cmd", json!({"name": name, "arg": arg}));
        lock(&self.both.said).take();
        let answers: Vec<(usize, Option<String>)> = std::thread::scope(|s| {
            let asked: Vec<_> = [A, B].into_iter().filter(|&e| !self.streams[e].is_done()).map(|e| (e, s.spawn(move || self.streams[e].ask(code, arg, ANSWER_WAIT)))).collect();
            asked.into_iter().map(|(e, t)| (e, t.join().ok().flatten())).collect()
        });
        let bad: Vec<String> = answers
            .iter()
            .filter_map(|(e, a)| match a {
                None => Some(format!("phone {}: the engine did not answer: its stream is over, or it is busy", EYES[*e])),
                Some(a) => a.starts_with("refused:").then(|| format!("phone {}: {a}", EYES[*e])),
            })
            .collect();
        if answers.is_empty() {
            return json!({"error": "both streams are over"});
        }
        if !bad.is_empty() {
            return json!({"error": bad.join("; ")});
        }
        let mut ok: Map<String, Value> = answers.into_iter().filter_map(|(e, a)| Some((EYES[e].to_string(), json!(a?)))).collect();
        if let Some(said) = lock(&self.both.said).take() {
            ok.insert("joint".into(), json!(said));
        }
        json!({"ok": ok})
    }

    fn status(&self) -> Value {
        let gone: Vec<Value> = lock(&self.gone).iter().zip(EYES).filter_map(|(why, e)| Some(json!({"eye": e, "why": why.as_ref()?}))).collect();
        json!({
            "pair_id": self.pair_id, "capture_dir": self.dir, "eyes": {"a": self.streams[A].status(), "b": self.streams[B].status()},
            "joint": self.both.with(Joint::status), "strobe": self.strobe.describe(), "gone": gone,
        })
    }

    /// A line on the control port ([`crate::control`]).
    fn answer(&self, line: &str) -> Value {
        match line {
            "status" => json!({"ok": self.status()}),
            "end" => {
                self.end("done");
                json!({"ok": "ending"})
            }
            _ => match parse_command(line) {
                Some((code, arg)) => self.command(code, &arg),
                None => json!({"error": format!("{line:?}: not status, end or an engine command")}),
            },
        }
    }

    /// A line on the standard input; true to end.
    fn typed(&self, line: &str) -> bool {
        let t = line.trim();
        if matches!(t, "" | "end" | "q" | "quit") {
            return true;
        }
        match parse_command(t) {
            Some((code, arg)) => println!("{}", self.command(code, &arg)),
            None => eprintln!("{t:?}: not an engine command (SCAN_START, PLANE_START, PHOTOS_STOP, …), nor end"),
        }
        false
    }

    fn scan(&self, started_utc: &str) {
        let arg = json!({"dir": self.pair_id, "session_id": self.pair_id, "started_utc": started_utc, "photos": false, "fresh": true});
        for (code, arg) in [(cmd::PHOTOS_START, arg.to_string()), (cmd::SCAN_START, String::new())] {
            let a = self.command(code, &arg);
            if a.get("ok").is_none() {
                self.both.note(format!("scan: {}", a["error"].as_str().unwrap_or("not started")));
            }
        }
    }

    /// What the strobe and the joint have to tell, to a person and into the log.
    fn tell(&self, problem: bool) {
        for (eye, text, mut line) in self.strobe.said() {
            if let Some(e) = eye {
                line["eye"] = json!(EYES[e]);
            }
            if let Some(text) = text {
                eprintln!("strobe: {text}");
            }
            self.log.line("strobe", line);
        }
        if problem && let Some(p) = self.strobe.describe()["problem"].as_str() {
            eprintln!("strobe: {p}");
        }
        for s in self.both.with(Joint::said).unwrap_or_default() {
            self.both.note(s);
        }
    }
}

/// The frame rate at which the longest pulse fits both shutters, whatever their phases.
fn rate(readout_ns: [Option<i64>; 2], strobe: &strobe::Options) -> u32 {
    fastest(readout_ns.map(|r| r.unwrap_or(READOUT_NS)), strobe.longest())
}

/// `easyscanner-host pair`: both phones, in hosted mode, stream to this PC until it is asked to end or both are over.
pub fn run(phones: [&str; 2], o: &Options) -> Result<Summary, String> {
    if o.strobe.pulses.iter().any(|p| !p.is_led() && (p.every != 1 || p.widths.steps().len() > 1)) {
        return Err("--flash: a pair's laser goes with every flash, for the board keeps its driver awake only then".into());
    }
    let two = o.calibrations.join(TWO);
    let own = EYES.map(|e| two.join(e));
    let follow = [follow(&o.boardless, &own[A])?, follow(&o.boardless, &own[B])?];
    let fps = o.fps.unwrap_or_else(|| {
        for ((e, r), flag) in EYES.iter().zip(o.readout_ns).zip(["--readout-ns", "--readout-ns-b"]) {
            if r.is_none() {
                eprintln!(
                    "phone {e}: its readout is not given ({flag}): for the frame rate it is taken as {:.2} ms, for the flash as the phone reports it, which may be wrong: easyscanner-host readout measures it",
                    READOUT_NS as f64 / 1e6
                );
            }
        }
        rate(o.readout_ns, &o.strobe)
    });
    let config = paced(o.config.as_ref(), fps);
    if o.boardless.is_none() {
        eprintln!("a pair is meant to run with --boardless: without it a frame counts only where its own phone sees the board, and at {fps} frames a second half as many do");
    }
    let exposure = o.exposure_ns.unwrap_or(1_000_000_000 / i64::from(fps.max(1)) - GAP_NS);

    // dropped in the opposite order: the streams end, the board goes dark, the phones' streams are closed
    let mut open = [Open::find("phone a", phones[A], o.lock.as_ref())?, Open::find("phone b", phones[B], o.lock.as_ref())?];
    let board = Board::find(&o.strobe.url)?;
    let clock_url = board.clock_url();
    let strobe = Arc::new(PairStrobe::start(board, &o.strobe)?);
    let _dark = Dark(strobe.clone());
    for (e, p) in open.iter_mut().enumerate() {
        let mut body = o.open.clone();
        (body["fps"], body["exposure_ns"], body["clock"]) = (json!(fps), json!(exposure), json!(clock_url));
        if let Some(iso) = o.iso[e] {
            body["iso"] = json!(iso);
        }
        p.open(&body)?;
    }

    let clock = RefClock::new();
    let started_utc = utc(SystemTime::now());
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let pair_id = live::new_capture_id(&o.out, open[A].stream_id.as_deref().unwrap_or(""));
    let dir = o.out.join(&pair_id);
    fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let log = File::create(dir.join(PAIR_LOG)).map_err(|e| format!("{PAIR_LOG}: {e}"))?;
    let log = Arc::new(Log { file: Mutex::new(BufWriter::new(log)), clock: clock.clone(), latest: AtomicI64::new(i64::MIN) });

    let mut met = Vec::new();
    for (p, eye) in open.iter().zip(EYES) {
        met.push(p.meet(&clock, eye)?);
    }
    let both = Arc::<Both>::default();
    let mut ends = Ends(Vec::new());
    for (e, (p, m)) in open.iter().zip(&met).enumerate() {
        let lo = LiveOptions {
            chunk_s: o.chunk_s,
            max_side: o.max_side,
            config: Some(config.clone()),
            script: Vec::new(),
            boardless: follow[e].clone(),
            readout_ns: o.readout_ns[e],
            calibrations: Some(own[e].clone()),
            print: o.print,
            give_up: o.give_up,
            ..LiveOptions::new(dir.clone())
        };
        let opening = Opening {
            hello: m.2.clone(),
            address: p.address().to_string(),
            open: Some(p.answer.clone()),
            calibration: Some(CALIBRATION_FILES.iter().filter_map(|n| Some((n.to_string(), fs::read(own[e].join(n)).ok()?))).collect()),
            status_device: Some(p.device.clone()),
        };
        let s = Stream::create_tapped(&lo, Role::Hosted, EYES[e], &clock, opening, Some(Box::new(EyeTap::new(e, &both))))?;
        ends.0.push(s.clone());
        if let Some(b) = &follow[e] {
            // the pair's folder is whole without the calibrations' one
            let to = s.engine_dir().join(boardless::PHONE_JSON);
            fs::copy(&b.phone, &to).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        let l = log.clone();
        s.light_with(Side { strobe: strobe.clone(), eye: e, heard: Box::new(move |eye, ts, m| l.moment(eye, ts, m)) });
    }
    let streams: [Arc<Stream>; 2] = [ends.0[A].clone(), ends.0[B].clone()];

    // the pair's calibration and what joins the two is an extra: without it, or where it cannot be used, each phone goes by itself
    let mut used = None;
    match fs::read_to_string(two.join(PAIR_JSON)) {
        Err(_) => both.note(format!("no {TWO}/{PAIR_JSON}: the phones are not calibrated to each other, each goes by itself")),
        Ok(t) => {
            let join = || -> Result<Value, String> {
                let text: Value = serde_json::from_str(&t).map_err(|e| format!("{}: {e}", two.join(PAIR_JSON).display()))?;
                let engines = [A, B].map(|e| streams[e].engine_dir().to_path_buf());
                let rig = rig(&text, [&engines[A], &engines[B]])?;
                let j = Joint::new(joint::Options { rig, adjust: o.adjust, wait: false }, &dir.join(JOINT_DIR), engines, [streams[A].config(), streams[B].config()])?;
                *both.joint.write().unwrap_or_else(PoisonError::into_inner) = Some(j);
                Ok(text)
            };
            match join() {
                Ok(text) => used = Some(text),
                Err(why) => both.note(by_itself(&why)),
            }
        }
    }
    let eyes: Vec<Value> = [A, B]
        .into_iter()
        .map(|e| {
            let number = met[e].2.json.get("device").and_then(|d| d.get("phone_number")).cloned();
            json!({"eye": EYES[e], "capture": EYES[e], "engine": format!("{}.engine", EYES[e]), "address": open[e].address(), "phone_number": number, "readout_ns": o.readout_ns[e]})
        })
        .collect();
    let about = json!({"schema": CAPTURE_SCHEMA, "pair_id": pair_id, "started_utc": started_utc, "fps": fps, "eyes": eyes, "rig": used});
    write_json(&dir.join(PAIR_JSON), &about)?;

    let run = Arc::new(Run {
        pair_id: pair_id.clone(),
        dir: dir.clone(),
        streams,
        strobe: strobe.clone(),
        both: both.clone(),
        log,
        gone: Mutex::new([None, None]),
        ending: AtomicBool::new(false),
    });
    // the ports first: a program that counts on them is told before the scan is under way
    let r = run.clone();
    let _control = o.control.map(|p| Control::serve(p, move |line| r.answer(line))).transpose()?;
    let b = both.clone();
    let views = [run.streams[A].view(), run.streams[B].view()];
    let _view = o.view.map(|p| crate::view::serve_two(p, views, move |have| b.with(|j| j.cloud(have)))).transpose()?;
    for (e, (stream, reader, hello)) in met.into_iter().enumerate() {
        run.streams[e].attach(reader, &stream, &hello, open[e].addr().to_string()).map_err(|why| format!("phone {}: {why}", EYES[e]))?;
    }
    eprintln!("capture {}: {fps} frames a second, exposed for {:.2} ms", dir.display(), exposure as f64 / 1e6);
    drive(&run, o, [open[A].addr(), open[B].addr()], &clock, &started_utc);
    let mut notes = Vec::new();
    let mut streams = Vec::new();
    for (e, p) in open.iter_mut().enumerate() {
        let mut s = run.streams[e].wait(END_WAIT).ok_or_else(|| format!("phone {}: its stream did not end", EYES[e]))?;
        match p.close() {
            Some(Ok(c)) => s.closed = Some(c),
            Some(Err(why)) => s.notes.push(why),
            None => {}
        }
        streams.push(s);
    }
    strobe.stop();
    run.tell(false);
    notes.extend(both.close());
    Ok(Summary { pair_id, dir, streams, notes })
}

/// Until both streams are over.
fn drive(run: &Run, o: &Options, addrs: [SocketAddr; 2], clock: &RefClock, started_utc: &str) {
    let input = o.stdin.then(live::stdin_lines);
    if o.stdin {
        eprintln!("streaming: Enter (or end) stops it; an engine command (SCAN_START, PLANE_START, …) goes to both engines");
    }
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for e in [A, B] {
            s.spawn(move || run.watch(e, addrs[e], clock));
        }
        if o.scan {
            s.spawn(|| run.scan(started_utc));
        }
        let mut said = Instant::now();
        while !run.streams.iter().all(|s| s.is_done()) {
            std::thread::sleep(Duration::from_millis(50));
            let problem = said.elapsed() >= Duration::from_secs(5);
            if problem {
                said = Instant::now();
            }
            let ending = run.ending.load(Ordering::SeqCst);
            run.tell(problem && !ending);
            let typed = input.as_ref().is_some_and(|rx| rx.try_iter().any(|line| !ending && run.typed(&line)));
            if !ending && (typed || o.seconds.is_some_and(|sec| t0.elapsed().as_secs_f64() >= sec)) {
                run.end("done");
            }
        }
    });
}

fn write_json(to: &Path, v: &Value) -> Result<(), String> {
    let part = to.with_file_name(format!(".{}.part", to.file_name().unwrap_or_default().to_string_lossy()));
    let mut text = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    text.push('\n');
    fs::write(&part, text).map_err(|e| format!("{}: {e}", part.display()))?;
    publish(&part, to).map(drop)
}

// ── replayed ────────────────────────────────────────────────────────────────

/// What `replay-pair` is asked for, as [`replay::Options`] say it of one.
#[derive(Clone, Debug)]
pub struct ReplayOptions {
    pub pair: PathBuf,
    pub out: PathBuf,
    /// The pair's calibration and `boardless.json` from this folder, not from the capture.
    pub calibrations: Option<PathBuf>,
    pub source: Source,
    pub config: Option<Value>,
    /// The steps to run, whether there is an engine's log or not. `None`: by the logs, and all steps where there are none.
    pub script: Option<Vec<Step>>,
    pub sidecar_meta: bool,
    pub force: bool,
    pub adjust: When,
    pub boardless: Option<boardless::Options>,
}

#[derive(Clone, Debug)]
pub struct ReplaySummary {
    pub eyes: [replay::Summary; 2],
    pub notes: Vec<String>,
    pub out: PathBuf,
}

impl fmt::Display for ReplaySummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (e, s) in EYES.iter().zip(&self.eyes) {
            writeln!(f, "phone {e}: {s}")?;
        }
        for n in &self.notes {
            writeln!(f, "  note: {n}")?;
        }
        write!(f, "pair: {}", self.out.display())
    }
}

/// What the pair's capture says of the frames beside the two captures.
struct Known {
    /// When each frame was, as the run knew it.
    moments: [HashMap<i64, Moment>; 2],
    /// Of the frames whose moment is known: their own times and those, in order.
    at: [Vec<(i64, i64)>; 2],
    /// The flash of a frame by its record in the film: where in it, how long, and whether with the laser.
    records: [HashMap<i64, FrameMeta>; 2],
    /// The readouts the run went by, in place of what the records say.
    readout_ns: [Option<i64>; 2],
    /// b's camera clock to a's, where no flash tells.
    clocks: Option<[Fit; 2]>,
    /// A phone that dropped out or came back, and when, a's clock.
    drops: Vec<(i64, usize, bool)>,
}

impl Known {
    fn read(dir: &Path, about: &Value, captures: [&Capture; 2], notes: &mut Vec<String>) -> Result<Known, String> {
        let readout_ns = [A, B].map(|e| about["eyes"][e]["readout_ns"].as_i64());
        let mut k = Known { moments: Default::default(), at: Default::default(), records: Default::default(), readout_ns, clocks: None, drops: Vec::new() };
        // one flash is one moment
        let mut flashes: BTreeMap<i64, i64> = BTreeMap::new();
        for l in jsonl(&dir.join(PAIR_LOG), notes)? {
            let Some(eye) = EYES.iter().position(|e| l["eye"] == *e) else { continue };
            let t = l["t_ns"].as_i64();
            match l["k"].as_str() {
                Some("flash" | "frame") => {
                    let (Some(ts), n) = (l["ts_ns"].as_i64(), l["n"].as_i64()) else { continue };
                    let t_ns = t.map(|t| n.map_or(t, |n| *flashes.entry(n).or_insert(t)));
                    k.moments[eye].insert(ts, Moment { n, t_ns });
                    k.at[eye].extend(t_ns.map(|t| (ts, t)));
                }
                Some(w @ ("gone" | "back")) => k.drops.push((t.unwrap_or(i64::MIN), eye, w == "gone")),
                _ => {}
            }
        }
        k.at.iter_mut().for_each(|v| v.sort_unstable());
        for (eye, c) in captures.iter().enumerate() {
            for (n, _) in c.film.iter().filter(|f| f.sidecar.is_some()).map(|f| (f.n, ())) {
                let file = c.dir.join(crate::writer::numbered_name("video", n, "json"));
                let v: Value = fs::read(&file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
                for r in v["frames"].as_array().into_iter().flatten() {
                    let m: FrameMeta = serde_json::from_value(json!({"flash_at_ns": r["flash_at_ns"], "flash_ns": r["flash_ns"], "laser": r["laser"]})).unwrap_or_default();
                    if let Some(ts) = r["ts_ns"].as_i64().filter(|_| !m.is_empty()) {
                        k.records[eye].insert(ts, m);
                    }
                }
            }
        }
        let of = captures.map(|c| fits(&c.clock).last().copied());
        if let [Some(a), Some(b)] = of
            && a.boot == b.boot
        {
            k.clocks = Some([a, b]);
        }
        Ok(k)
    }

    /// When the frame was, on a's camera clock: as the run knew it, else by the nearest one it knew that of, else by the clocks.
    fn when(&self, eye: usize, ts_ns: i64) -> i64 {
        if let Some(t) = self.moments[eye].get(&ts_ns).and_then(|m| m.t_ns) {
            return t;
        }
        let at = &self.at[eye];
        let i = at.partition_point(|x| x.0 < ts_ns);
        let near = at[i.saturating_sub(1)..(i + 1).min(at.len())].iter().min_by_key(|x| (x.0 - ts_ns).abs());
        match (near, &self.clocks) {
            (Some(x), _) => x.1 + ts_ns - x.0,
            (None, Some([a, b])) if eye == B => a.to_camera_ns(b.to_ref_ns(ts_ns)) as i64,
            _ => ts_ns,
        }
    }
}

/// Two replays that run one at a time, each frame of both in the order of their moments: every replay is then the same.
struct Turns {
    now: Mutex<Turn>,
    changed: Condvar,
}

#[derive(Default)]
struct Turn {
    whose: usize,
    /// When the frame is that an eye has next, once that is known.
    next: [Option<(i64, usize)>; 2],
    over: [bool; 2],
    /// The engines, once they are there.
    engines: [Option<(PathBuf, Value)>; 2],
    dropped: usize,
}

impl Turns {
    fn until<'a>(&self, t: MutexGuard<'a, Turn>, eye: usize) -> MutexGuard<'a, Turn> {
        self.changed.wait_while(t, |t| t.whose != eye).unwrap_or_else(PoisonError::into_inner)
    }

    fn give<'a>(&self, mut t: MutexGuard<'a, Turn>, to: usize) -> MutexGuard<'a, Turn> {
        t.whose = to;
        self.changed.notify_all();
        t
    }

    /// Before the frame of time `t_ns`: goes on when it is the next of all.
    fn wait(&self, eye: usize, t_ns: i64) -> MutexGuard<'_, Turn> {
        let mut t = lock(&self.now);
        let (mine, other) = ((t_ns, eye), 1 - eye);
        t.next[eye] = Some(mine);
        let to = match t.next[other] {
            _ if t.over[other] => eye,
            Some(theirs) if mine <= theirs => eye,
            _ => other,
        };
        t = self.give(t, to);
        t = self.until(t, eye);
        t.next[eye] = None;
        t
    }

    fn over(&self, eye: usize) {
        let mut t = lock(&self.now);
        t.over[eye] = true;
        drop(self.give(t, 1 - eye));
    }
}

/// Makes the joint for two engines, from their folders and what each was configured with; `None` without the pair's calibration.
type Make = Arc<dyn Fn([PathBuf; 2], [&Value; 2]) -> Result<Option<Joint>, String> + Send + Sync>;

/// One of the two replays' side.
struct EyeTurn {
    tap: EyeTap,
    turns: Arc<Turns>,
    known: Arc<Known>,
    by_script: bool,
    /// The joint made once both engines are there.
    make: Make,
}

impl Tap for EyeTurn {
    fn imu(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        self.tap.imu(kind, ts, xyz);
    }

    fn frame(&mut self, f: Tapped) {
        self.tap.frame(f);
    }

    fn after(&mut self, code: i32, arg: &str, answer: &str) {
        self.tap.after(code, arg, answer);
    }

    fn preview(&self) -> Option<(u64, &[Vec<[f32; 3]>])> {
        self.tap.preview()
    }

    fn elsewhere(&self) -> Option<(Pose, f64)> {
        self.tap.elsewhere()
    }
}

impl InTurn for EyeTurn {
    fn by_script(&self) -> bool {
        self.by_script
    }

    fn begin(&mut self, engine_dir: &Path, config: &Value) -> Result<(), String> {
        let eye = self.tap.eye;
        let mut t = lock(&self.turns.now);
        if t.over[1 - eye] {
            return Err("the other phone's replay did not begin".into());
        }
        t.engines[eye] = Some((engine_dir.to_path_buf(), config.clone()));
        if eye == A {
            t = self.turns.give(t, B);
        }
        t = self.turns.until(t, eye);
        if t.over[1 - eye] {
            return Err("the other phone's replay did not begin".into());
        }
        if eye == B {
            let [Some(a), Some(b)] = &t.engines else { return Err("the other phone's replay did not begin".into()) };
            match (self.make)([a.0.clone(), b.0.clone()], [&a.1, &b.1]) {
                Ok(j) => *self.tap.both.joint.write().unwrap_or_else(PoisonError::into_inner) = j,
                Err(why) => self.tap.both.note(by_itself(&why)),
            }
            t = self.turns.give(t, A);
            drop(self.turns.until(t, B));
        }
        Ok(())
    }

    fn wait(&mut self, ts_ns: i64) {
        let at = self.known.when(self.tap.eye, ts_ns);
        let mut t = self.turns.wait(self.tap.eye, at);
        while let Some(&(_, eye, gone)) = self.known.drops.get(t.dropped).filter(|d| d.0 < at) {
            t.dropped += 1;
            self.tap.both.with(|j| if gone { j.gone(eye) } else { j.back(eye) });
        }
    }

    fn lit(&self, ts_ns: i64, meta: &mut FrameMeta) {
        if meta.skew_ns.is_some() {
            meta.skew_ns = self.known.readout_ns[self.tap.eye].or(meta.skew_ns);
        }
        if let Some(m) = self.known.records[self.tap.eye].get(&ts_ns) {
            (meta.flash_at_ns, meta.flash_ns, meta.laser) = (m.flash_at_ns, m.flash_ns, m.laser);
        }
    }

    fn flash(&self, ts_ns: i64) -> Option<Moment> {
        self.known.moments[self.tap.eye].get(&ts_ns).copied()
    }
}

/// A replay that is over, or failed, does not keep the other waiting.
struct LetsGo<'a>(&'a Turns, &'a Both, usize);

impl Drop for LetsGo<'_> {
    fn drop(&mut self) {
        self.1.over(self.2);
        self.1.with(|j| j.gone(self.2));
        self.0.over(self.2);
    }
}

/// `easyscanner-host replay-pair`: a pair's capture through two new engines, two trackers and a new joint, the same every time.
/// Into `<out>/a`, `<out>/b` (each as [`replay`] writes one) and `<out>/joint`.
pub fn replay(o: &ReplayOptions) -> Result<ReplaySummary, String> {
    let read = |p: PathBuf| -> Result<Value, String> {
        let text = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))
    };
    let about = read(o.pair.join(PAIR_JSON))?;
    if about["schema"] != CAPTURE_SCHEMA {
        return Err(format!("{}: schema {}, not {CAPTURE_SCHEMA}", o.pair.join(PAIR_JSON).display(), about["schema"]));
    }
    let real = |p: &Path| replay::resolved(&std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()));
    if real(&o.out).starts_with(real(&o.pair)) {
        return Err("the replay writes outside the capture: give --out another folder".into());
    }
    let dirs = EYES.map(|e| o.pair.join(e));
    let captures = [Capture::open(&dirs[A])?, Capture::open(&dirs[B])?];
    let mut notes = Vec::new();
    let known = Arc::new(Known::read(&o.pair, &about, [&captures[A], &captures[B]], &mut notes)?);
    if known.moments.iter().any(|m| m.values().all(|m| m.n.is_none())) {
        notes.push(format!("{PAIR_LOG} names no flash of one of the phones: nothing says which of their frames are of one moment"));
    }
    let two = o.calibrations.as_ref().map(|c| c.join(TWO));
    let text = match &two {
        Some(t) => read(t.join(PAIR_JSON))?,
        None => about["rig"].clone(),
    };
    let rig = if text.is_null() {
        notes.push("the capture has no pair's calibration: each phone goes by itself".into());
        None
    } else {
        let own = [captures[A].dir.join(CALIBRATION_DIR), captures[B].dir.join(CALIBRATION_DIR)];
        rig(&text, [&own[A], &own[B]]).map_err(|why| notes.push(by_itself(&why))).ok()
    };
    let out = std::path::absolute(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let (adjust, joint_dir) = (o.adjust, out.join(JOINT_DIR));
    let make = move |engines: [PathBuf; 2], configs: [&Value; 2]| {
        let Some(rig) = &rig else { return Ok(None) };
        Joint::new(joint::Options { rig: rig.clone(), adjust, wait: true }, &joint_dir, engines, configs).map(Some)
    };
    let make: Make = Arc::new(make);
    let both = Arc::<Both>::default();
    let turns = Arc::new(Turns { now: Mutex::default(), changed: Condvar::new() });
    let mut own = Vec::new();
    for (e, eye) in EYES.iter().enumerate() {
        let told = two.as_ref().map_or_else(|| o.pair.join(format!("{eye}.engine")), |t| t.join(eye));
        own.push(replay::Options {
            capture: dirs[e].clone(),
            out: out.join(eye),
            source: o.source,
            // by an engine's log it is what the live run gave
            config: o.config.as_ref().map(|c| paced(Some(c), about["fps"].as_u64().map_or(30, |f| f as u32))),
            script: o.script.clone().unwrap_or_else(|| vec![Step::Calib, Step::Plane, Step::Scan]),
            force: o.force,
            sidecar_meta: o.sidecar_meta,
            adjust: When::Off,
            boardless: follow(&o.boardless, &told)?,
            pace: false,
            view: None,
            flash: false,
        });
    }
    let ran: Vec<Result<replay::Summary, String>> = std::thread::scope(|s| {
        let threads: Vec<_> = own
            .iter()
            .enumerate()
            .map(|(e, ro)| {
                let turn = EyeTurn { tap: EyeTap::new(e, &both), turns: turns.clone(), known: known.clone(), by_script: o.script.is_some(), make: make.clone() };
                let (turns, both) = (&turns, &both);
                s.spawn(move || {
                    let _go = LetsGo(turns, both, e);
                    replay::run_in_turn(ro, Some(Box::new(turn))).map_err(|why| format!("phone {}: {why}", EYES[e]))
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap_or_else(|p| Err(format!("the replay failed: {}", live::panic_text(&*p))))).collect()
    });
    notes.extend(both.close());
    let mut ran = ran.into_iter();
    let (Some(a), Some(b)) = (ran.next(), ran.next()) else { unreachable!("two were started") };
    // the reason first: the other one's error may only be that this one did not begin
    let eyes = match (a, b) {
        (Ok(a), Ok(b)) => [a, b],
        (Err(a), Err(b)) if a.ends_with("did not begin") => return Err(b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    Ok(ReplaySummary { eyes, notes, out })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calibration_of_other_cameras_is_not_used() {
        let d = std::env::temp_dir().join(format!("easyscanner-pair-rig-{}", std::process::id()));
        let eyes = [d.join("a"), d.join("b")];
        for (e, fx) in eyes.iter().zip([1094.0, 1101.0]) {
            fs::create_dir_all(e).unwrap();
            fs::write(e.join("live_intrinsics.json"), json!({"width": 1440, "height": 1080, "fx": fx}).to_string()).unwrap();
        }
        let mut v = json!({"schema": PAIR_SCHEMA, "b_in_a": {"r": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t_mm": [150, 0, 0]}, "laser": {"n": [1, 0, 0], "d": 75.0, "rms_mm": 0.1},
                           "a": {"width": 1440, "height": 1080, "fx": 1094.2, "phone_number": 1}, "b": {"width": 1440, "height": 1080, "fx": 1101.0}});
        let of = [eyes[A].as_path(), eyes[B].as_path()];
        assert_eq!(rig(&v, of).unwrap().baseline_mm(), 150.0);
        v["b"]["fx"] = json!(1140.0);
        let why = rig(&v, of).unwrap_err();
        assert!(why.contains("phone b") && why.contains("fx 1140.0"), "{why}");
        v["schema"] = json!("other");
        assert!(rig(&v, of).is_err());
        let _ = fs::remove_dir_all(&d);
    }

    /// Without a laser, whose pulse is longer than either: by the long one of two flashes, as the board can give it.
    #[test]
    fn the_frame_rate_is_that_of_the_longest_pulse() {
        let of = |flash: &[&str], two| rate([None; 2], &strobe::Options::new("").with(flash.iter().map(|p| strobe::Pulse::parse(p).unwrap()).collect(), false, two).unwrap());
        let alone = |us| fastest([READOUT_NS; 2], us);
        assert!(alone(300) > alone(1200));
        assert_eq!((of(&["a=300"], None), of(&["a=300"], Some(4.0)), of(&["a=300", "d=2500"], Some(4.0))), (alone(300), alone(1200), alone(2500)));
        assert_eq!(of(&["a=2000"], Some(20.0)), alone(2500));
    }

    #[test]
    fn the_settings_of_one_phone_are_made_to_suit_a_pair() {
        let gate = |given: Option<Value>, fps| paced(given.as_ref(), fps)["gate"].clone();
        let is = |frames: u32, deg: f64| json!({"recover_frames": frames, "min_incidence_deg": deg});
        assert_eq!([gate(None, 30), gate(None, 15), gate(None, 5)], [is(5, 8.0), is(3, 8.0), is(2, 8.0)]);
        // what the settings say is said for one phone at 30 frames a second; none is none, and a smaller angle stays
        assert_eq!(gate(Some(json!({"gate": {"recover_frames": 8, "min_incidence_deg": 15}})), 15), is(4, 8.0));
        assert_eq!(gate(Some(json!({"gate": {"recover_frames": 0, "min_incidence_deg": 5}})), 15), is(0, 5.0));
        let kept = paced(Some(&json!({"gate": {"max_speed_mm_s": 200}, "volume": {"height_mm": 90}})), 15);
        assert_eq!(kept, json!({"gate": {"max_speed_mm_s": 200, "recover_frames": 3, "min_incidence_deg": 8.0}, "volume": {"height_mm": 90}}));
    }

    #[test]
    fn a_frame_without_a_flash_is_placed_by_its_neighbours() {
        let f = |n, t| Moment { n: Some(n), t_ns: Some(t) };
        let k = Known {
            moments: [HashMap::from([(100, f(7, 150))]), HashMap::from([(9_000, f(7, 150)), (9_200, f(9, 350))])],
            at: [vec![(100, 150)], vec![(9_000, 150), (9_200, 350)]],
            records: Default::default(),
            readout_ns: [None; 2],
            clocks: None,
            drops: Vec::new(),
        };
        assert_eq!((k.when(A, 100), k.when(A, 200), k.when(B, 9_000), k.when(B, 9_090), k.when(B, 9_110), k.when(B, 8_900)), (150, 250, 150, 240, 260, 50));
    }

    #[test]
    fn frames_of_two_replays_come_in_the_order_of_their_moments_a_before_b() {
        let turns = Turns { now: Mutex::default(), changed: Condvar::new() };
        let both = Both::default();
        let order = Mutex::new(Vec::new());
        let times: [Vec<i64>; 2] = [vec![10, 20, 20, 30, 70], vec![5, 20, 25, 30, 40, 50, 60]];
        std::thread::scope(|s| {
            for e in [A, B] {
                let (turns, both, order, times) = (&turns, &both, &order, &times);
                s.spawn(move || {
                    let _go = LetsGo(turns, both, e);
                    drop(turns.until(lock(&turns.now), e));
                    for &t in &times[e] {
                        drop(turns.wait(e, t));
                        order.lock().unwrap().push((t, e));
                        // what follows a frame before the next is still this one's turn
                        std::thread::sleep(Duration::from_millis(2));
                        order.lock().unwrap().push((t, e));
                    }
                });
            }
        });
        let got = order.into_inner().unwrap();
        let mut want: Vec<(i64, usize)> = times.iter().enumerate().flat_map(|(e, v)| v.iter().map(move |&t| (t, e))).collect();
        want.sort_unstable();
        assert_eq!(got, want.iter().flat_map(|x| [*x, *x]).collect::<Vec<_>>());
    }

    #[test]
    fn a_command_is_told_once_when_both_have_run_it_or_one_is_over() {
        // without a joint nothing is told: what waits is seen in the queues
        let b = Both::default();
        let waiting = |b: &Both| [A, B].map(|e| lock(&b.ran).waiting[e].iter().map(|r| r.0).collect::<Vec<_>>());
        b.after(A, cmd::PHOTOS_START, "x", "photos on");
        b.after(A, cmd::SCAN_START, "", "scanning");
        assert_eq!(waiting(&b), [vec![cmd::PHOTOS_START, cmd::SCAN_START], vec![]]);
        b.after(B, cmd::PHOTOS_START, "y", "photos on");
        b.after(B, cmd::LOG_CLOSE, "", "ok");
        assert_eq!(waiting(&b), [vec![cmd::SCAN_START], vec![]]);
        b.over(B);
        assert_eq!(waiting(&b), [Vec::<i32>::new(), vec![]]);
        b.after(A, cmd::SCAN_STOP, "", "stopped");
        assert_eq!(waiting(&b), [Vec::<i32>::new(), vec![]]);
    }
}
