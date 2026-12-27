//! The host's side of hosted mode, protocol `easyscanner.hosted` version 1
//! (`docs/HOSTED.md`): the phone serves its camera over HTTP and the host
//! drives it — locks the profile, takes stills, films the stretches it
//! chooses, fetches every file and frees the phone's copy.
//!
//! [`Phone`] speaks to one phone over one kept connection, blocking. Every
//! answer is read by the protocol's rules: keys a host does not know are
//! ignored (every struct here is `#[serde(default)]`, and keeps the answer
//! as it came in `raw`), a refusal is an [`Error`] with the status and the
//! phone's own `{"error"}` text. [`Phone::identify`] refuses a phone that
//! does not answer protocol `easyscanner.hosted` version 1.
//!
//! A fetched file is written under a temporary name, its size and SHA-256
//! checked against the listing and the `X-Sha256` header, renamed into
//! place, and only then deleted on the phone ([`Phone::fetch_file`],
//! [`Phone::fetch_recording`]).

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::net::{SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::http::{Client, Response};
use crate::sha256::Sha256;
use crate::writer::publish;

/// The calibration files a phone holds and a capture's `calibration/` keeps.
pub use easyscanner_stream::message::CALIBRATION_FILES;

pub const APP: &str = "easyscanner";
pub const PROTOCOL: &str = "easyscanner.hosted";
pub const PROTOCOL_VERSION: i64 = 1;
/// The phone's port unless its settings say another.
pub const DEFAULT_PORT: u16 = 8080;

/// An answer the phone gives at once.
const T_QUICK: Duration = Duration::from_secs(15);
/// A lock or a profile change: autofocus, metering and settling, up to about 7 s.
const T_CAMERA: Duration = Duration::from_secs(30);
/// An open, start, stop or close: the encoder set up or finished, a clock exchange.
const T_RECORD: Duration = Duration::from_secs(120);
/// Each wait for more of a file.
const T_FILE: Duration = Duration::from_secs(60);

/// What went wrong: the phone's refusal (`status`, its `{"error"}` text), or
/// no answer at all (`status` `None`).
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    pub status: Option<u16>,
    pub message: String,
}

impl Error {
    fn new(status: Option<u16>, message: impl Into<String>) -> Error {
        Error { status, message: message.into() }
    }

    fn refused(what: &str, r: &Response) -> Error {
        Error::new(Some(r.status), format!("{what}: {}", r.error_text()))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.status {
            Some(s) => write!(f, "{} (HTTP {s})", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl From<Error> for String {
    fn from(e: Error) -> String {
        e.to_string()
    }
}

/// An answer kept as it came, beside its typed keys.
trait Raw {
    fn set_raw(&mut self, v: Value);
}

macro_rules! raw {
    ($($t:ty),*) => {$(impl Raw for $t { fn set_raw(&mut self, v: Value) { self.raw = v; } })*};
}

fn typed<T: DeserializeOwned + Raw>(what: &str, v: Value) -> Result<T, Error> {
    let mut t: T = serde_json::from_value(v.clone()).map_err(|e| Error::new(None, format!("{what}: an answer this host cannot read: {e}")))?;
    t.set_raw(v);
    Ok(t)
}

// ── answers ─────────────────────────────────────────────────────────────────

/// `GET /status`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Status {
    pub app: String,
    pub protocol: String,
    pub protocol_version: Option<i64>,
    pub app_version: String,
    /// `ready`, `opening`, `error`, `closed`.
    pub state: String,
    /// `locked` or `metering`.
    pub mode: String,
    pub settled: bool,
    pub settle_issues: Vec<String>,
    pub control_op: Option<String>,
    pub last_error: Option<String>,
    pub camera_id: String,
    pub still_size: Option<[u32; 2]>,
    pub profile: Option<Value>,
    pub profile_fingerprint: Option<String>,
    /// `{"rec_id", "state"}` of the open recording.
    pub recording: Option<Value>,
    pub storage_free_bytes: Option<u64>,
    pub device: Value,
    /// The wire before version 1 said `"vendor": "easyscanner"`.
    pub vendor: Option<String>,
    #[serde(skip)]
    pub raw: Value,
}

impl Status {
    /// What the phone is, from `device` (added within version 1:
    /// `manufacturer`, `model`, `sdk_int`); each `None` on a phone from
    /// before it.
    pub fn identity(&self) -> (Option<String>, Option<String>, Option<i64>) {
        let text = |k: &str| self.device.get(k).and_then(Value::as_str).filter(|t| !t.is_empty()).map(str::to_string);
        (text("manufacturer"), text("model"), self.device.get("sdk_int").and_then(Value::as_i64))
    }

    /// The phone answers protocol `easyscanner.hosted` version 1, or why not.
    pub fn check(&self) -> Result<(), Error> {
        if self.vendor.as_deref() == Some(APP) && self.protocol.is_empty() {
            return Err(Error::new(
                None,
                "the phone answers the wire of EasyScanner up to 0.5, not protocol easyscanner.hosted version 1: update the app (HOSTED.md, Migration)",
            ));
        }
        if self.app != APP {
            return Err(Error::new(None, format!("not EasyScanner's hosted mode: /status says app {:?}", self.app)));
        }
        if self.protocol != PROTOCOL {
            return Err(Error::new(None, format!("protocol {:?}: this host speaks {PROTOCOL}", self.protocol)));
        }
        match self.protocol_version {
            Some(PROTOCOL_VERSION) => Ok(()),
            v => Err(Error::new(
                None,
                format!("{PROTOCOL} version {}: this host knows version {PROTOCOL_VERSION}", v.map_or("none".into(), |v| v.to_string())),
            )),
        }
    }
}

/// `GET /capabilities`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Capabilities {
    pub camera_id: String,
    pub lens_facing: Option<String>,
    /// `main`, `ultra_wide`, `tele`, `unknown`.
    pub lens: Option<String>,
    pub equivalent_focal_mm: Option<f64>,
    pub sensor_orientation: Option<i32>,
    pub manual_sensor: bool,
    pub focus_fixed: bool,
    pub focus_min_diopters: Option<f64>,
    pub iso_range: Option<[i64; 2]>,
    pub exposure_range_ns: Option<[i64; 2]>,
    pub still_size: Option<[u32; 2]>,
    pub still_sizes: Vec<[u32; 2]>,
    pub preview_size: Option<[u32; 2]>,
    /// The app's calibration of this camera: the keys of `live_intrinsics.json`.
    pub intrinsics: Option<Value>,
    /// `null` where the phone cannot record (`record_refusal` says why).
    pub record: Option<RecordCaps>,
    pub record_refusal: Option<String>,
    /// The live stream (`docs/STREAM.md`): `null` where the phone cannot
    /// stream (`stream_refusal` says why), absent on a phone from before it.
    pub stream: Option<StreamCaps>,
    pub stream_refusal: Option<String>,
    /// Added within version 1: the calibration files the phone serves
    /// (`routes`, `names`); absent on a phone from before them.
    pub calibration: Option<Value>,
    #[serde(skip)]
    pub raw: Value,
}

/// `capabilities.stream`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct StreamCaps {
    pub version: Option<i64>,
    pub schema: String,
    pub routes: Vec<String>,
    /// The port the phone listens on for its host once a stream is open.
    pub port: Option<u16>,
    pub video_timebase: Option<String>,
    pub imu: Option<ImuCaps>,
    /// It takes a `clock` in `/stream/open`: another clock to exchange times with, besides this host's.
    pub clock: bool,
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RecordCaps {
    pub version: Option<i64>,
    pub routes: Vec<String>,
    pub idle_close_s: Option<f64>,
    pub files: Vec<String>,
    /// `null`: no gyroscope and no accelerometer.
    pub imu: Option<ImuCaps>,
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ImuCaps {
    pub kinds: Vec<u32>,
    pub max_hz: Option<u32>,
}

impl Capabilities {
    /// The phone serves its calibration files (`GET /calibration`): a
    /// phone from before them has no `calibration` key.
    pub fn serves_calibration(&self) -> bool {
        self.calibration.as_ref().is_some_and(Value::is_object)
    }

    /// `calibration/live_intrinsics.json` of a hosted capture: the
    /// `intrinsics` block, whose keys are the file's (CAPTURE.md,
    /// "Calibration snapshot"). `None` when the app holds no calibration of
    /// this camera; an error when the block is not such a file.
    pub fn live_intrinsics(&self) -> Result<Option<Vec<u8>>, String> {
        let Some(k) = self.intrinsics.as_ref().filter(|k| !k.is_null()) else { return Ok(None) };
        serde_json::from_value::<scan_algo::config::IntrinsicsFile>(k.clone())
            .map_err(|e| format!("the phone's intrinsics are not a live_intrinsics.json: {e}"))?;
        let mut text = serde_json::to_string_pretty(k).map_err(|e| e.to_string())?;
        text.push('\n');
        Ok(Some(text.into_bytes()))
    }
}

/// The answer of `/lock`, `/profile` and `/unlock`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ProfileAnswer {
    pub mode: String,
    pub settled: bool,
    pub settle_ms: Option<i64>,
    pub profile: Option<Value>,
    pub profile_fingerprint: Option<String>,
    #[serde(skip)]
    pub raw: Value,
}

/// `POST /shots`.
#[derive(Serialize, Clone, Debug)]
pub struct ShotRequest {
    /// The host's name for the shot; `None`: the phone names it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
    /// `exposed`, `stored` or `none`.
    pub wait: String,
    pub timeout_ms: u64,
}

/// A shot record.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ShotRecord {
    pub id: String,
    /// `queued`, `exposed`, `stored`, `failed`.
    pub state: String,
    pub meta: Value,
    pub error: Option<String>,
    pub created_at_ms: Option<i64>,
    pub profile: Option<Value>,
    pub profile_fingerprint: Option<String>,
    pub verified: Option<bool>,
    pub deviations: Vec<String>,
    /// What the sensor reported; `None` until exposed.
    pub frame: Option<ShotFrame>,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub sha256: Option<String>,
    /// Added within version 1: how the JPEG was paired with its capture
    /// result, `timestamp` or `order`; `None` until stored, and on a phone
    /// from before it.
    pub paired: Option<String>,
    pub intrinsics: Option<Value>,
    #[serde(skip)]
    pub raw: Value,
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ShotFrame {
    /// The camera clock: the film's.
    pub sensor_timestamp_ns: i64,
    pub exposure_ns: Option<i64>,
    pub iso: Option<f64>,
    pub focus_diopters: Option<f64>,
    pub physical_camera_id: Option<String>,
}

/// `POST /record/open`.
#[derive(Serialize, Clone, Debug)]
pub struct RecordOpen {
    pub rec_id: String,
    /// 1–60.
    pub chunk_s: f64,
    /// 1–120.
    pub fps: u32,
    pub bitrate: u64,
    /// `vbr` or `cq`.
    pub bitrate_mode: String,
    /// The film's own; `None`: the locked profile's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exposure_ns: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iso: Option<i64>,
    /// 0: no IMU files.
    pub imu_hz: u32,
    /// The clock reference's URL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock: Option<String>,
}

impl RecordOpen {
    /// 5 s chunks at 30 fps, constant quality where the encoder has it
    /// (else 40 Mbit/s, CAPTURE.md "Lossy video and the laser stripe"), no
    /// IMU files, no clock.
    pub fn new(rec_id: &str) -> RecordOpen {
        RecordOpen {
            rec_id: rec_id.into(),
            chunk_s: 5.0,
            fps: 30,
            bitrate: 40_000_000,
            bitrate_mode: "cq".into(),
            exposure_ns: None,
            iso: None,
            imu_hz: 0,
            clock: None,
        }
    }
}

/// The record answer.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RecordAnswer {
    pub rec_id: String,
    /// `open`, `filming`, `closed`.
    pub state: String,
    /// The complete files.
    pub files: Vec<FileEntry>,
    /// The camera block.
    pub camera: Option<Value>,
    pub clock: Option<ClockStats>,
    pub frames: Option<u64>,
    pub chunks: Option<u64>,
    pub physical_ids: Vec<String>,
    pub error: Option<String>,
    pub imu: Option<Value>,
    /// Once closed: `done` or `failed`.
    pub outcome: Option<String>,
    pub reason: Option<String>,
    #[serde(skip)]
    pub raw: Value,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct FileEntry {
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ClockStats {
    pub url: String,
    pub exchanges: u64,
    pub failed: u64,
    pub last_delay_ns: Option<i64>,
    pub last_error: Option<String>,
}

raw!(Status, Capabilities, ProfileAnswer, ShotRecord, RecordAnswer);

/// What [`Phone::fetch_recording`] brought over.
#[derive(Clone, Debug, Default)]
pub struct Fetched {
    pub files: Vec<FileEntry>,
    pub bytes: u64,
    /// Files freed on the phone.
    pub deleted: usize,
}

/// A name the host writes a fetched file under: a letter or digit, then
/// letters, digits, `_`, `-` and `.`; no folder, nothing hidden.
pub fn safe_file_name(name: &str) -> bool {
    let b = name.as_bytes();
    !b.is_empty()
        && b.len() <= 128
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
        && !name.contains("..")
}

/// A recording's or a shot's id as the phone takes it: a letter or digit,
/// then up to 79 of `A-Z a-z 0-9 _ -`.
pub fn valid_id(id: &str) -> bool {
    crate::writer::valid_id(id)
}

// ── the phone ───────────────────────────────────────────────────────────────

/// One phone in hosted mode.
pub struct Phone {
    client: Client,
    address: String,
}

/// The address and the `Host` header of `http://<host>[:<port>]`, or
/// `<host>[:<port>]`; `port` when it names none.
pub(crate) fn resolve(url: &str, port: u16) -> Result<(SocketAddr, String), String> {
    let rest = if url.len() >= 7 && url[..7].eq_ignore_ascii_case("http://") {
        &url[7..]
    } else if url.contains("://") {
        return Err(format!("{url}: only plain http:// is spoken here"));
    } else {
        url
    };
    let authority = rest.split('/').next().unwrap_or("");
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().map_err(|_| format!("{url}: port {p:?}"))?),
        None => (authority, port),
    };
    if host.is_empty() {
        return Err(format!("{url}: no host"));
    }
    let addrs: Vec<SocketAddr> = (host, port).to_socket_addrs().map_err(|e| format!("{host}: {e}"))?.collect();
    // a phone listens on its Wi-Fi IPv4 address and nowhere else
    let addr = addrs.iter().find(|a| a.is_ipv4()).or(addrs.first()).copied().ok_or_else(|| format!("{host}: no address"))?;
    Ok((addr, format!("{host}:{port}")))
}

impl Phone {
    /// `http://<host>[:<port>]`, or `<host>[:<port>]`; port 8080 when none.
    pub fn new(url: &str) -> Result<Phone, String> {
        let (addr, host) = resolve(url, DEFAULT_PORT)?;
        Ok(Phone { client: Client::new(addr, host), address: format!("http://{}:{}", addr.ip(), addr.port()) })
    }

    /// `http://<ip>:<port>`: the phone's address as a capture keeps it.
    pub fn address(&self) -> &str {
        &self.address
    }

    pub fn socket_addr(&self) -> SocketAddr {
        self.client.addr()
    }

    fn call(&mut self, method: &str, path: &str, body: Option<&Value>, timeout: Duration) -> Result<Response, Error> {
        let bytes = body.map(|b| b.to_string().into_bytes());
        self.client
            .request(method, path, bytes.as_deref(), timeout)
            .map_err(|e| Error::new(None, format!("{method} {path} on {}: {e}", self.address)))
    }

    /// A JSON answer of a 2xx status; another status is the phone's refusal.
    fn json(&mut self, method: &str, path: &str, body: Option<&Value>, timeout: Duration) -> Result<(u16, Value), Error> {
        let what = format!("{method} {path}");
        let r = self.call(method, path, body, timeout)?;
        if !(200..300).contains(&r.status) {
            return Err(Error::refused(&what, &r));
        }
        r.json().map(|v| (r.status, v)).map_err(|e| Error::new(Some(r.status), format!("{what}: {e}")))
    }

    // ── identity ────────────────────────────────────────────────────────

    /// `GET /status`, as it is.
    pub fn status(&mut self) -> Result<Status, Error> {
        let (_, v) = self.json("GET", "/status", None, T_QUICK)?;
        typed("GET /status", v)
    }

    /// `GET /status`, refused unless the phone answers protocol
    /// `easyscanner.hosted` version 1.
    pub fn identify(&mut self) -> Result<Status, Error> {
        let s = self.status()?;
        s.check()?;
        Ok(s)
    }

    pub fn capabilities(&mut self) -> Result<Capabilities, Error> {
        let (_, v) = self.json("GET", "/capabilities", None, T_QUICK)?;
        typed("GET /capabilities", v)
    }

    // ── profile ─────────────────────────────────────────────────────────

    /// `POST /lock`: `{}`, or `{"iso": n}` or `{"exposure_ns": n}` to fix one beforehand.
    pub fn lock(&mut self, hint: &Value) -> Result<ProfileAnswer, Error> {
        let (_, v) = self.json("POST", "/lock", Some(hint), T_CAMERA)?;
        typed("POST /lock", v)
    }

    /// `POST /profile`: any of `exposure_ns`, `iso`, `focus_diopters`, `torch`.
    pub fn profile(&mut self, patch: &Value) -> Result<ProfileAnswer, Error> {
        let (_, v) = self.json("POST", "/profile", Some(patch), T_CAMERA)?;
        typed("POST /profile", v)
    }

    pub fn unlock(&mut self) -> Result<ProfileAnswer, Error> {
        let (_, v) = self.json("POST", "/unlock", Some(&json!({})), T_CAMERA)?;
        typed("POST /unlock", v)
    }

    // ── stills ──────────────────────────────────────────────────────────

    /// `POST /shots`: the status (`201` new, `200` known, `202` not
    /// waited for, `504` not there yet: ask again with the same id) and the
    /// record. A shot that failed (`500`) is an error, final for its id.
    pub fn shoot(&mut self, req: &ShotRequest) -> Result<(u16, ShotRecord), Error> {
        let body = serde_json::to_value(req).map_err(|e| Error::new(None, e.to_string()))?;
        let timeout = Duration::from_millis(req.timeout_ms) + T_QUICK;
        let r = self.call("POST", "/shots", Some(&body), timeout)?;
        match r.status {
            200 | 201 | 202 | 504 => {
                let v = r.json().map_err(|e| Error::new(Some(r.status), format!("POST /shots: {e}")))?;
                Ok((r.status, typed("POST /shots", v)?))
            }
            500 => {
                let rec: ShotRecord = r.json().ok().and_then(|v| typed("POST /shots", v).ok()).unwrap_or_default();
                Err(Error::new(Some(500), format!("shot {} failed: {}", rec.id, rec.error.unwrap_or_else(|| r.error_text()))))
            }
            _ => Err(Error::refused("POST /shots", &r)),
        }
    }

    /// `GET /shots/{id}`.
    pub fn shot(&mut self, id: &str) -> Result<ShotRecord, Error> {
        let path = format!("/shots/{id}");
        let (_, v) = self.json("GET", &path, None, T_QUICK)?;
        typed(&path, v)
    }

    /// `GET /shots[?state=]`: the records the phone holds.
    pub fn shots(&mut self, state: Option<&str>) -> Result<Vec<ShotRecord>, Error> {
        let path = state.map_or("/shots".to_string(), |s| format!("/shots?state={s}"));
        let (_, v) = self.json("GET", &path, None, T_QUICK)?;
        let Value::Array(items) = v else { return Err(Error::new(None, format!("GET {path}: not a list"))) };
        items.into_iter().map(|v| typed(&path, v)).collect()
    }

    /// `GET /shots/{id}.jpg?wait_ms=`: the JPEG, its SHA-256 checked against
    /// `X-Sha256`. `504`: not stored yet; `409`: the shot failed.
    pub fn still(&mut self, id: &str, wait_ms: u64) -> Result<Vec<u8>, Error> {
        let path = format!("/shots/{id}.jpg?wait_ms={}", wait_ms.min(60_000));
        let r = self.call("GET", &path, None, Duration::from_millis(wait_ms) + T_FILE)?;
        if r.status != 200 {
            return Err(Error::refused(&format!("GET {path}"), &r));
        }
        let said = r.header("x-sha256").unwrap_or("").to_ascii_lowercase();
        let got = crate::sha256::hex(&r.body);
        if said != got {
            return Err(Error::new(None, format!("shot {id}: its JPEG hashes to {got}, X-Sha256 says {said:?}")));
        }
        Ok(r.body)
    }

    /// `DELETE /shots/{id}`: the phone frees its copy.
    pub fn delete_shot(&mut self, id: &str) -> Result<(), Error> {
        self.json("DELETE", &format!("/shots/{id}"), None, T_QUICK).map(|_| ())
    }

    /// A still on the locked profile, waited for until stored, and its
    /// JPEG fetched and checked against the record and the header. The
    /// phone keeps its copy until [`Phone::delete_shot`].
    pub fn take_still(&mut self, id: &str, meta: Option<Value>) -> Result<(ShotRecord, Vec<u8>), Error> {
        let req = ShotRequest { id: Some(id.into()), meta, wait: "stored".into(), timeout_ms: 20_000 };
        let mut rec = None;
        for _ in 0..4 {
            let (status, r) = self.shoot(&req)?;
            if status != 504 && r.state == "stored" {
                rec = Some(r);
                break;
            }
        }
        let rec = rec.ok_or_else(|| Error::new(Some(504), format!("shot {id} was not stored within 80 s")))?;
        let jpeg = self.still(id, 10_000)?;
        let sha = crate::sha256::hex(&jpeg);
        if rec.sha256.as_deref() != Some(sha.as_str()) || rec.bytes != jpeg.len() as u64 {
            return Err(Error::new(
                None,
                format!("shot {id}: {} bytes hashing to {sha}, the record says {} bytes, {:?}", jpeg.len(), rec.bytes, rec.sha256),
            ));
        }
        Ok((rec, jpeg))
    }

    // ── recording ───────────────────────────────────────────────────────

    pub fn record_open(&mut self, o: &RecordOpen) -> Result<RecordAnswer, Error> {
        let body = serde_json::to_value(o).map_err(|e| Error::new(None, e.to_string()))?;
        let (_, v) = self.json("POST", "/record/open", Some(&body), T_RECORD)?;
        typed("POST /record/open", v)
    }

    pub fn record_start(&mut self, rec_id: &str) -> Result<RecordAnswer, Error> {
        self.record_op("start", rec_id)
    }

    pub fn record_stop(&mut self, rec_id: &str) -> Result<RecordAnswer, Error> {
        self.record_op("stop", rec_id)
    }

    pub fn record_close(&mut self, rec_id: &str) -> Result<RecordAnswer, Error> {
        self.record_op("close", rec_id)
    }

    fn record_op(&mut self, op: &str, rec_id: &str) -> Result<RecordAnswer, Error> {
        let path = format!("/record/{op}");
        let (_, v) = self.json("POST", &path, Some(&json!({ "rec_id": rec_id })), T_RECORD)?;
        typed(&path, v)
    }

    /// `GET /record/{rec_id}`. Asking counts as the host being there: an
    /// open recording is closed after `idle_close_s` without a request.
    pub fn recording(&mut self, rec_id: &str) -> Result<RecordAnswer, Error> {
        let path = format!("/record/{rec_id}");
        let (_, v) = self.json("GET", &path, None, T_QUICK)?;
        typed(&path, v)
    }

    /// One complete file of a recording into `dir`: written as
    /// `.<name>.part`, its size and SHA-256 checked against `f` (the
    /// listing) and `X-Sha256`, synced and renamed to `<name>`. Nothing is
    /// deleted on the phone. A file that does not check out is not kept.
    pub fn fetch_file(&mut self, rec_id: &str, f: &FileEntry, dir: &Path) -> Result<PathBuf, Error> {
        if !safe_file_name(&f.name) {
            return Err(Error::new(None, format!("the phone lists a file named {:?}: not a name this host writes", f.name)));
        }
        let to = dir.join(&f.name);
        if to.exists() {
            return Err(Error::new(None, format!("{} exists: a fetched file is not written over", to.display())));
        }
        let part = dir.join(format!(".{}.part", f.name));
        let io_err = |e: io::Error| Error::new(None, format!("{}: {e}", part.display()));
        let file = File::create(&part).map_err(io_err)?;
        let mut sink = Hashing { file, sha: Sha256::new(), n: 0 };
        let path = format!("/record/{rec_id}/files/{}", f.name);
        let got = self.client.request_into("GET", &path, T_FILE, &mut sink);
        let fail = |e: Error| {
            let _ = fs::remove_file(&part);
            Err(e)
        };
        let (head, small) = match got {
            Ok(x) => x,
            Err(e) => return fail(Error::new(None, format!("GET {path}: {e}"))),
        };
        if head.status != 200 {
            let r = Response { status: head.status, headers: head.headers, body: small };
            return fail(Error::refused(&format!("GET {path}"), &r));
        }
        let said = head.header("x-sha256").unwrap_or("").to_ascii_lowercase();
        let Hashing { file, sha, n } = sink;
        let sha = sha.hex();
        if n != f.size || sha != f.sha256.to_ascii_lowercase() || said != sha {
            return fail(Error::new(
                None,
                format!(
                    "{}: {n} bytes hashing to {sha}; the listing says {} bytes, {}, and X-Sha256 {said:?}: not kept, left on the phone",
                    f.name, f.size, f.sha256
                ),
            ));
        }
        if let Err(e) = file.sync_all() {
            return fail(io_err(e));
        }
        drop(file);
        publish(&part, &to).map_err(|e| Error::new(None, e))
    }

    // ── calibration ─────────────────────────────────────────────────────

    /// `GET /calibration` (added within version 1): the calibration files
    /// the app holds, each `{name, size, sha256}`.
    pub fn calibration_list(&mut self) -> Result<Vec<FileEntry>, Error> {
        let (_, v) = self.json("GET", "/calibration", None, T_QUICK)?;
        serde_json::from_value(v).map_err(|e| Error::new(None, format!("GET /calibration: not a list of files: {e}")))
    }

    /// `GET /calibration/{name}`: the file's bytes, checked against
    /// `X-Sha256`. Only the three names a capture's `calibration/` holds.
    pub fn calibration_file(&mut self, name: &str) -> Result<Vec<u8>, Error> {
        if !CALIBRATION_FILES.contains(&name) {
            return Err(Error::new(None, format!("{name:?} is not a calibration file")));
        }
        let path = format!("/calibration/{name}");
        let r = self.call("GET", &path, None, T_QUICK)?;
        if r.status != 200 {
            return Err(Error::refused(&format!("GET {path}"), &r));
        }
        let said = r.header("x-sha256").unwrap_or("").to_ascii_lowercase();
        let got = crate::sha256::hex(&r.body);
        if said != got {
            return Err(Error::new(None, format!("{name}: its bytes hash to {got}, X-Sha256 says {said:?}")));
        }
        Ok(r.body)
    }

    /// Every calibration file the phone holds, as it holds it, each checked
    /// by its `X-Sha256`: `(name, bytes)`. Names other than the three of a
    /// capture's `calibration/` are left out. A file the app saved anew
    /// between the list and its fetch is taken as fetched, and noted.
    pub fn calibration_files(&mut self, notes: &mut Vec<String>) -> Result<Vec<(String, Vec<u8>)>, Error> {
        let mut out = Vec::new();
        for f in self.calibration_list()? {
            if !CALIBRATION_FILES.contains(&f.name.as_str()) || out.iter().any(|(n, _)| *n == f.name) {
                notes.push(format!("GET /calibration lists {:?}: not a calibration file, left out", f.name));
                continue;
            }
            let bytes = self.calibration_file(&f.name)?;
            if crate::sha256::hex(&bytes) != f.sha256.to_ascii_lowercase() || bytes.len() as u64 != f.size {
                notes.push(format!("calibration/{}: the app saved it anew between the list and its fetch; the fetched one is kept", f.name));
            }
            out.push((f.name, bytes));
        }
        Ok(out)
    }

    // ── stream ──────────────────────────────────────────────────────────

    /// `POST /stream/open` (`docs/STREAM.md`): the answer as it came.
    pub fn stream_open(&mut self, body: &Value) -> Result<Value, Error> {
        self.json("POST", "/stream/open", Some(body), T_RECORD).map(|(_, v)| v)
    }

    /// `POST /stream/close`: the stream's last counters and how it ended.
    pub fn stream_close(&mut self, stream_id: Option<&str>) -> Result<Value, Error> {
        let body = stream_id.map_or_else(|| json!({}), |id| json!({ "stream_id": id }));
        self.json("POST", "/stream/close", Some(&body), T_RECORD).map(|(_, v)| v)
    }

    /// `DELETE /record/{rec_id}/files/{name}`: the host holds the file, the phone frees it.
    pub fn delete_file(&mut self, rec_id: &str, name: &str) -> Result<(), Error> {
        self.json("DELETE", &format!("/record/{rec_id}/files/{name}"), None, T_QUICK).map(|_| ())
    }

    /// Every file of a closed recording into `dir`, each checked and in
    /// place before it is deleted on the phone (when `delete`). Stops at
    /// the first file that does not check out: what is not fetched stays
    /// on the phone.
    pub fn fetch_recording(&mut self, rec_id: &str, dir: &Path, delete: bool) -> Result<Fetched, Error> {
        let a = self.recording(rec_id)?;
        if a.state != "closed" {
            return Err(Error::new(None, format!("recording {rec_id} is {}: its files are complete once it is closed", a.state)));
        }
        let mut out = Fetched::default();
        for f in &a.files {
            self.fetch_file(rec_id, f, dir)?;
            out.bytes += f.size;
            out.files.push(f.clone());
            if delete {
                self.delete_file(rec_id, &f.name)?;
                out.deleted += 1;
            }
        }
        Ok(out)
    }
}

/// A file written and hashed as it comes.
struct Hashing {
    file: File,
    sha: Sha256,
    n: u64,
}

impl Write for Hashing {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let k = self.file.write(b)?;
        self.sha.update(&b[..k]);
        self.n += k as u64;
        Ok(k)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(v: Value) -> Status {
        typed("t", v).unwrap()
    }

    #[test]
    fn only_protocol_version_1_is_spoken() {
        let ok = status(json!({"app": "easyscanner", "protocol": "easyscanner.hosted", "protocol_version": 1, "new_key": 3}));
        assert!(ok.check().is_ok());
        assert_eq!(ok.raw["new_key"], 3);
        let old = status(json!({"app": "OpenCamera-node", "vendor": "easyscanner", "version": "0.5.0"}));
        assert!(old.check().unwrap_err().message.contains("up to 0.5"));
        let v2 = status(json!({"app": "easyscanner", "protocol": "easyscanner.hosted", "protocol_version": 2}));
        assert!(v2.check().unwrap_err().message.contains("version 2: this host knows version 1"));
        assert!(status(json!({"app": "other"})).check().is_err());
        assert!(status(json!({"app": "easyscanner", "protocol": "x", "protocol_version": 1})).check().is_err());
    }

    #[test]
    fn a_phone_url_and_the_names_a_host_writes() {
        let p = Phone::new("http://127.0.0.1:8123/").unwrap();
        assert_eq!(p.address(), "http://127.0.0.1:8123");
        assert_eq!(Phone::new("127.0.0.1").unwrap().address(), "http://127.0.0.1:8080");
        assert!(Phone::new("https://127.0.0.1").is_err());
        assert!(Phone::new("http://127.0.0.1:x").is_err());
        assert!(safe_file_name("video_0001.mp4") && safe_file_name("run.json") && safe_file_name("rig_0001.jsonl"));
        for bad in ["", ".recording.json", "../x", "a/b", "a\\b", "x..y", "-a"] {
            assert!(!safe_file_name(bad), "{bad}");
        }
    }

    #[test]
    fn the_apps_calibration_is_a_live_intrinsics_file() {
        let caps: Capabilities = typed(
            "t",
            json!({"intrinsics": {"fx": 1001.2, "fy": 1000.8, "cx": 639.1, "cy": 480.3, "width": 1280, "height": 960,
                                  "dist": [0.08, -0.2, 0.0, 0.0, 0.15], "rms_px": 0.31, "focus_diopters": 2.22,
                                  "calibrated": true, "camera_id": "0"}}),
        )
        .unwrap();
        let bytes = caps.live_intrinsics().unwrap().unwrap();
        let k: scan_algo::config::IntrinsicsFile = serde_json::from_slice(&bytes).unwrap();
        assert_eq!((k.fx, k.width, k.focus_diopters, k.camera_id.as_deref()), (1001.2, 1280, Some(2.22), Some("0")));
        let none: Capabilities = typed("t", json!({"intrinsics": null})).unwrap();
        assert_eq!(none.live_intrinsics(), Ok(None));
        let bad: Capabilities = typed("t", json!({"intrinsics": {"fx": 1.0}})).unwrap();
        assert!(bad.live_intrinsics().is_err());
    }
}
