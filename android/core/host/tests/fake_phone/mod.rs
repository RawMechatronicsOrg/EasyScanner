//! A phone in hosted mode for the tests: protocol `easyscanner.hosted`
//! version 1 as `docs/HOSTED.md` says it and the app answers it
//! (`HostedApi.kt`, `HostedRecording.kt`, `ClockClient.kt`, `FilmFiles.kt`),
//! the same routes, keys, statuses and refusals, over the host crate's
//! HTTP server.
//!
//! Its camera is the engine's synthetic one (`easyscanner_engine::synth`):
//! a stretch of film is the frames of `Options::script` from the start to
//! the stop, rendered when the stretch stops — an H.264 MP4 made by FFmpeg
//! with its sidecar, as a phone's encoder writes one, or, without FFmpeg,
//! raw frames (`yuv_NNNN.bin`, which a real phone never serves). Its camera
//! clock runs `drift_ppm` off the machine's monotonic clock, stamps the
//! frames, the stills, the IMU samples and the clock exchanges, which it
//! makes with the host's reference as a phone does: one at the open (`502`
//! when it fails), 20 at 25 ms, then one every 100 ms, one at the close.

#![allow(dead_code)]

/// A phone that streams, for two at once, and the strobe board they share.
pub mod stream;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use easyscanner_engine::synth::{Block, H, Renderer, W, Yuv, truth_k, truth_plane};
use easyscanner_host::clock::is_local_host;
use easyscanner_host::http::{Answer, Request, Server};
use easyscanner_host::sha256;
use easyscanner_host::yuv::{ClipWriter, I420};
use scan_algo::geom::Pose;
use scan_algo::imu_record::{self, ImuRecorder};
use serde_json::{Value, json};

/// The camera clock at the start: a phone's boot time, ns.
pub const CAM0: i64 = 218_388_400_000_000;
/// `elapsedRealtimeNanos − System.nanoTime()`: the time the phone has slept.
pub const BOOT_MINUS_MONO_NS: i64 = 1_234_567_890_123;
/// The focus the profile locks at; the app's calibration was solved there.
pub const FOCUS: f64 = 2.22;
pub const BLOCK: Block = Block { x: [117.0, 171.0], y: [117.0, 171.0], height_mm: 40.0 };

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wire {
    V1,
    /// The wire of app versions up to 0.5.
    Old,
    /// `easyscanner.hosted` with another version.
    Version(i64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FilmKind {
    /// H.264 through FFmpeg, with sidecars.
    Mp4,
    /// Raw frames, `yuv_NNNN.bin`: no encoder needed.
    Raw,
}

pub struct Options {
    pub wire: Wire,
    /// Frame k of the film shows `script[k % len]`: (with the block, the board's pose).
    pub script: Vec<(bool, Pose)>,
    pub film: FilmKind,
    /// No request about recordings or stills for this long closes an open recording.
    pub idle_close_ms: u64,
    /// A file served with one byte changed (its listing and header unchanged).
    pub corrupt: Option<String>,
    /// How much faster the camera clock runs than the machine's, ppm.
    pub drift_ppm: f64,
    /// The app holds a calibration of the camera.
    pub intrinsics: bool,
    /// The phone has what was added within version 1 (HOSTED.md, "Added
    /// within version 1"): `GET /calibration`, the shot record's `paired`,
    /// `/status` `device`'s identity, the camera block's `boot_minus_mono_ns`.
    pub additions: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            wire: Wire::V1,
            script: Vec::new(),
            film: FilmKind::Raw,
            idle_close_ms: 60_000,
            corrupt: None,
            drift_ppm: -25.0,
            intrinsics: true,
            additions: true,
        }
    }
}

/// The phone's clock exchanges of one recording.
#[derive(Default)]
struct ClockLog {
    lines: Vec<Value>,
    failed: u64,
    last_error: Option<String>,
    last_delay_ns: Option<i64>,
}

struct Rec {
    id: String,
    dir: PathBuf,
    state: &'static str,
    camera: Value,
    clock_url: Option<String>,
    clock: Arc<Mutex<ClockLog>>,
    clock_stop: Arc<AtomicBool>,
    clock_thread: Option<JoinHandle<()>>,
    fps: u32,
    chunk_s: f64,
    imu_hz: u32,
    opened_ns: i64,
    film: Vec<(i64, Option<i64>)>,
    frames: u64,
    video_chunks: u32,
    yuv_chunks: u32,
    imu_chunks: u32,
    imu_samples: u64,
    clock_chunks: u32,
    outcome: String,
    reason: String,
    /// Every file made, by name: its SHA-256.
    made: BTreeMap<String, String>,
}

struct Shot {
    record: Value,
    jpeg: Vec<u8>,
}

struct State {
    profile: Option<Value>,
    saved: Option<Value>,
    shots: BTreeMap<String, Shot>,
    recs: BTreeMap<String, Rec>,
    current: Option<String>,
    last_touch: Instant,
    /// Frame k of the film overall.
    next_frame: usize,
    /// What was filmed: each frame's time and the board's pose.
    filmed: Vec<(i64, Pose)>,
    plain: Option<Renderer>,
    blocked: Option<Renderer>,
}

pub struct FakePhone {
    server: Server,
    pub url: String,
    pub root: PathBuf,
    shared: Arc<Shared>,
}

struct Shared {
    opts: Options,
    epoch: Instant,
    root: PathBuf,
    state: Mutex<State>,
    requests: AtomicU64,
}

impl Shared {
    fn cam_ns(&self) -> i64 {
        CAM0 + (self.epoch.elapsed().as_nanos() as f64 * (1.0 + self.opts.drift_ppm * 1e-6)) as i64
    }
}

impl FakePhone {
    pub fn start(name: &str, opts: Options) -> FakePhone {
        let root = std::env::temp_dir().join(format!("easyscanner-fake-phone-{}", std::process::id())).join(name);
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let state = State {
            profile: None,
            saved: None,
            shots: BTreeMap::new(),
            recs: BTreeMap::new(),
            current: None,
            last_touch: Instant::now(),
            next_frame: 0,
            filmed: Vec::new(),
            plain: None,
            blocked: None,
        };
        let shared = Arc::new(Shared { opts, epoch: Instant::now(), root: root.clone(), state: Mutex::new(state), requests: AtomicU64::new(0) });
        let s = shared.clone();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = Server::start(listener, Arc::new(move |r: &Request| handle(&s, r))).unwrap();
        FakePhone { url: format!("http://127.0.0.1:{}", server.addr().port()), server, root, shared }
    }

    /// The camera clock now, ns.
    pub fn camera_ns(&self) -> i64 {
        self.shared.cam_ns()
    }

    /// Each frame filmed: its time on the camera clock and the board's pose.
    pub fn filmed(&self) -> Vec<(i64, Pose)> {
        self.shared.state.lock().unwrap().filmed.clone()
    }

    /// Every file a recording made, by name, with its SHA-256.
    pub fn made(&self, rec_id: &str) -> BTreeMap<String, String> {
        self.shared.state.lock().unwrap().recs.get(rec_id).map(|r| r.made.clone()).unwrap_or_default()
    }

    /// The clock exchanges of a recording that worked.
    pub fn exchanges(&self, rec_id: &str) -> Vec<Value> {
        self.shared.state.lock().unwrap().recs.get(rec_id).map(|r| r.clock.lock().unwrap().lines.clone()).unwrap_or_default()
    }

    /// The files the phone still holds, of every recording.
    pub fn files_held(&self) -> Vec<String> {
        let st = self.shared.state.lock().unwrap();
        st.recs.values().flat_map(|r| finals(&r.dir)).map(|(n, _)| n).collect()
    }

    pub fn recording_state(&self, rec_id: &str) -> Option<(String, String, String)> {
        let st = self.shared.state.lock().unwrap();
        st.recs.get(rec_id).map(|r| (r.state.to_string(), r.outcome.clone(), r.reason.clone()))
    }

    /// The stills the phone holds: id, JPEG.
    pub fn stills_held(&self) -> Vec<(String, Vec<u8>)> {
        self.shared.state.lock().unwrap().shots.iter().map(|(k, s)| (k.clone(), s.jpeg.clone())).collect()
    }

    pub fn shot_record(&self, id: &str) -> Option<Value> {
        self.shared.state.lock().unwrap().shots.get(id).map(|s| s.record.clone())
    }
}

impl Drop for FakePhone {
    fn drop(&mut self) {
        self.server.stop();
        let mut st = self.shared.state.lock().unwrap();
        for r in st.recs.values_mut() {
            r.clock_stop.store(true, Ordering::SeqCst);
            if let Some(t) = r.clock_thread.take() {
                let _ = t.join();
            }
        }
    }
}

// ── routes ──────────────────────────────────────────────────────────────────

fn err(status: u16, m: &str) -> Answer {
    Answer::error(status, m)
}

fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty() && b.len() <= 80 && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'-')
}

fn handle(s: &Shared, r: &Request) -> Answer {
    s.requests.fetch_add(1, Ordering::Relaxed);
    let path = r.path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    let mut st = s.state.lock().unwrap();
    // a host that went quiet: its open recording is closed, as a lease running out
    if let Some(id) = st.current.clone()
        && st.last_touch.elapsed() > Duration::from_millis(s.opts.idle_close_ms)
    {
        let why = format!("no request from the host for {} s: the node stopped filming and closed the recording", s.opts.idle_close_ms / 1000);
        close(s, &mut st, &id, "failed", &why);
    }
    let touch = path.starts_with("/record") || path.starts_with("/shots");
    if touch {
        st.last_touch = Instant::now();
    }
    let (get, post) = (r.method == "GET", r.method == "POST");
    let filming = st.current.as_ref().is_some_and(|id| st.recs[id].state == "filming");
    let body = match r.json() {
        Ok(v) if v.is_object() => v,
        _ => return err(400, "the body is not a JSON object"),
    };
    let a = match path {
        "/status" if get => Answer::json(200, &status(s, &st)),
        "/capabilities" if get => Answer::json(200, &capabilities(s)),
        "/healthz" if get => Answer::bytes(200, "text/plain", b"ok".to_vec()),
        "/lock" | "/profile" | "/unlock" if post && filming => err(409, "filming: the profile cannot change until POST /record/stop"),
        "/lock" if post => {
            if body.get("iso").is_some() && body.get("exposure_ns").is_some() {
                return err(400, "give iso or exposure_ns, not both");
            }
            for k in ["iso", "exposure_ns"] {
                if let Some(v) = body.get(k)
                    && !v.as_f64().is_some_and(|x| x >= 1.0)
                {
                    return err(400, &format!("{k} must be a positive number"));
                }
            }
            let mut p = json!({"exposure_ns": 4000000, "iso": 200, "focus_diopters": FOCUS, "focus_fixed": false,
                               "wb_mode": "manual", "wb_gains": [1.92, 1.0, 1.0, 1.71], "torch": false});
            if let Some(iso) = body.get("iso").and_then(Value::as_i64) {
                p["exposure_ns"] = json!(4_000_000 * 200 / iso);
                p["iso"] = json!(iso);
            }
            st.profile = Some(p.clone());
            st.saved = Some(p.clone());
            Answer::json(200, &profile_answer(Some(&p), 840))
        }
        "/profile" if post => {
            let unknown: Vec<&String> = body.as_object().unwrap().keys().filter(|k| !["exposure_ns", "iso", "focus_diopters", "torch"].contains(&k.as_str())).collect();
            if !unknown.is_empty() {
                return err(400, &format!("unknown profile keys: {unknown:?}"));
            }
            let Some(mut p) = st.saved.clone() else {
                return err(400, "no profile yet: send exposure_ns, iso and focus_diopters, or POST /lock");
            };
            for k in ["exposure_ns", "iso", "focus_diopters", "torch"] {
                if let Some(v) = body.get(k) {
                    p[k] = v.clone();
                }
            }
            st.profile = Some(p.clone());
            st.saved = Some(p.clone());
            Answer::json(200, &profile_answer(Some(&p), 120))
        }
        "/unlock" if post => {
            st.profile = None;
            Answer::json(200, &json!({"mode": "metering", "settled": false, "profile": null, "profile_fingerprint": null}))
        }
        "/shots" if post => shoot(s, &mut st, &body, filming),
        "/shots" if get => {
            let want = r.query("state");
            Answer::json(200, &Value::Array(st.shots.values().filter(|x| want.is_none_or(|w| x.record["state"] == w)).map(|x| x.record.clone()).collect()))
        }
        p if p.starts_with("/shots/") => {
            let name = &p["/shots/".len()..];
            let (id, jpeg) = name.strip_suffix(".jpg").map_or((name, false), |i| (i, true));
            let Some(shot) = st.shots.get(id) else { return err(404, &format!("no shot {id}")) };
            match (r.method.as_str(), jpeg) {
                ("GET", true) => Answer::bytes(200, "image/jpeg", shot.jpeg.clone())
                    .with_header("X-Sha256", &sha256::hex(&shot.jpeg))
                    .with_header("Cache-Control", "no-store"),
                ("GET", false) => Answer::json(200, &shot.record),
                ("DELETE", false) => {
                    st.shots.remove(id);
                    Answer::json(200, &json!({ "deleted": id }))
                }
                _ => err(405, &format!("{} is not for a shot", r.method)),
            }
        }
        "/calibration" if get && s.opts.additions => Answer::json(
            200,
            &Value::Array(
                calibration_files(s).iter().map(|(n, b)| json!({"name": n, "size": b.len(), "sha256": sha256::hex(b)})).collect(),
            ),
        ),
        p if p.starts_with("/calibration/") && s.opts.additions => {
            let name = &p["/calibration/".len()..];
            if !get {
                return err(405, &format!("{} is not for {p}", r.method));
            }
            match calibration_files(s).into_iter().find(|(n, _)| n == name) {
                Some((_, mut bytes)) => {
                    let sha = sha256::hex(&bytes);
                    if s.opts.corrupt.as_deref() == Some(name) {
                        let mid = bytes.len() / 2;
                        bytes[mid] ^= 0x40;
                    }
                    Answer::bytes(200, "application/json", bytes).with_header("X-Sha256", &sha)
                }
                None => err(404, &format!("no calibration file {name}")),
            }
        }
        "/preview" | "/tilt" if get => err(503, "not in this fake"),
        p if p.starts_with("/record") => record(s, &mut st, &r.method, p, &body),
        "/status" | "/capabilities" | "/lock" | "/profile" | "/unlock" | "/shots" | "/healthz" => err(405, &format!("{} is not for {path}", r.method)),
        _ => err(404, &format!("no route {path}")),
    };
    // the phone's own work (rendering a stretch here) is not the host's silence
    if touch {
        st.last_touch = Instant::now();
    }
    a
}

fn fingerprint(p: &Value) -> String {
    sha256::hex(p.to_string().as_bytes())[..12].to_string()
}

fn profile_answer(p: Option<&Value>, settle_ms: i64) -> Value {
    json!({"mode": "locked", "settled": true, "settle_ms": settle_ms, "profile": p, "profile_fingerprint": p.map(fingerprint)})
}

fn status(s: &Shared, st: &State) -> Value {
    let mut o = json!({
        "app": "easyscanner", "protocol": "easyscanner.hosted", "protocol_version": 1,
        "app_version": "0.6.0+installed.20261221T1200Z",
        "state": "ready", "mode": if st.profile.is_some() { "locked" } else { "metering" },
        "settled": st.profile.is_some(), "settle_issues": [], "control_op": null, "last_error": null,
        "camera_id": "0", "still_size": [4080, 3060],
        "profile": st.profile, "profile_fingerprint": st.profile.as_ref().map(fingerprint),
        "shots": {"queued": 0, "exposed": 0, "stored": st.shots.len(), "failed": 0,
                  "stored_bytes": st.shots.values().map(|x| x.jpeg.len()).sum::<usize>()},
        "recording": st.current.as_ref().map(|id| json!({"rec_id": id, "state": st.recs[id].state})),
        "storage_free_bytes": 52_000_000_000u64,
        "device": {"battery_pct": 81, "charging": true, "battery_temp_c": 31.5, "thermal": "none"},
    });
    if s.opts.additions {
        let d = o["device"].as_object_mut().unwrap();
        d.insert("manufacturer".into(), json!("synth"));
        d.insert("model".into(), json!("renderer"));
        d.insert("sdk_int".into(), json!(34));
    }
    match s.opts.wire {
        Wire::V1 => {}
        Wire::Version(v) => o["protocol_version"] = json!(v),
        Wire::Old => {
            let m = o.as_object_mut().unwrap();
            m.remove("protocol");
            m.remove("protocol_version");
            m.insert("app".into(), json!("OpenCamera-node"));
            m.insert("vendor".into(), json!("easyscanner"));
        }
    }
    o
}

fn intrinsics() -> Value {
    let k = truth_k();
    json!({"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": W, "height": H, "dist": k.dist,
           "rms_px": 0.1, "focus_diopters": FOCUS, "calibrated": true, "camera_id": "0"})
}

/// The calibration files the app holds: its camera calibration when it has one.
fn calibration_files(s: &Shared) -> Vec<(String, Vec<u8>)> {
    let mut v = Vec::new();
    if s.opts.intrinsics {
        let mut text = serde_json::to_string_pretty(&intrinsics()).unwrap();
        text.push('\n');
        v.push(("live_intrinsics.json".to_string(), text.into_bytes()));
    }
    v
}

fn capabilities(s: &Shared) -> Value {
    let mut c = capabilities_v1(s);
    if s.opts.additions {
        c["calibration"] = json!({"routes": ["GET /calibration", "GET /calibration/{name}"],
                                  "names": ["live_intrinsics.json", "laser_plane.json", "imu_calib.json"]});
    }
    c
}

fn capabilities_v1(s: &Shared) -> Value {
    json!({
        "camera_id": "0", "lens_facing": "back", "lens": "main", "equivalent_focal_mm": 24.3,
        "sensor_orientation": 90, "manual_sensor": true, "focus_fixed": false, "focus_min_diopters": 10.0,
        "iso_range": [50, 3200], "exposure_range_ns": [10000, 500000000],
        "still_size": [4080, 3060], "still_sizes": [[4080, 3060], [2040, 1530]], "preview_size": [640, 480],
        "intrinsics": if s.opts.intrinsics { intrinsics() } else { Value::Null },
        "record": {
            "version": 3,
            "routes": ["POST /record/open", "POST /record/start", "POST /record/stop", "POST /record/close",
                       "GET /record/{rec_id}", "GET /record/{rec_id}/files/{name}", "DELETE /record/{rec_id}/files/{name}"],
            "idle_close_s": s.opts.idle_close_ms as f64 / 1000.0,
            "files": ["video_NNNN.mp4", "video_NNNN.json", "imu_NNNN.bin", "clock_NNNN.jsonl", "run.json"],
            "imu": {"kinds": [1, 2], "max_hz": 500},
        },
        "record_refusal": null,
    })
}

// ── stills ──────────────────────────────────────────────────────────────────

fn shoot(s: &Shared, st: &mut State, body: &Value, filming: bool) -> Answer {
    let id = match body.get("id") {
        None | Some(Value::Null) => format!("s{}-{}", s.epoch.elapsed().as_millis(), st.shots.len() + 1),
        Some(Value::String(i)) => i.clone(),
        Some(_) => return err(400, "bad shot id"),
    };
    if !valid_id(&id) {
        return err(400, "bad shot id: a letter or digit, then up to 79 of A-Z a-z 0-9 _ -");
    }
    let wait = body.get("wait").and_then(Value::as_str).unwrap_or("exposed");
    if !["none", "exposed", "stored"].contains(&wait) {
        return err(400, "wait must be none, exposed or stored");
    }
    if !body.get("timeout_ms").is_none_or(|t| t.as_u64().is_some_and(|t| t <= 60_000)) {
        return err(400, "timeout_ms must be 0..60000");
    }
    if let Some(known) = st.shots.get(&id) {
        return Answer::json(200, &known.record);
    }
    if filming {
        return err(409, "filming: a still is taken between the stretches, after POST /record/stop");
    }
    let Some(profile) = st.profile.clone() else { return err(409, "no locked profile") };
    let ts = s.cam_ns();
    let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe0];
    jpeg.extend_from_slice(format!("a still of the synthetic camera, shot {id} at {ts}").as_bytes());
    jpeg.extend_from_slice(&[0xff, 0xd9]);
    let mut rec = json!({
        "id": id, "state": "stored", "meta": body.get("meta").cloned().unwrap_or(Value::Null), "error": null,
        "created_at_ms": 1_766_318_400_123i64, "profile": profile, "profile_fingerprint": fingerprint(&profile),
        "verified": true, "deviations": [],
        "frame": {"sensor_timestamp_ns": ts, "exposure_ns": profile["exposure_ns"], "iso": profile["iso"],
                  "focus_diopters": profile["focus_diopters"], "physical_camera_id": null},
        "latency_ms": {"to_exposed": 180, "to_stored": 640},
        "width": 4080, "height": 3060, "bytes": jpeg.len(), "sha256": sha256::hex(&jpeg),
    });
    if s.opts.additions {
        rec["paired"] = json!("timestamp");
    }
    if s.opts.intrinsics && profile["focus_diopters"].as_f64().is_some_and(|f| (f - FOCUS).abs() <= 0.1) {
        rec["intrinsics"] = intrinsics();
    }
    st.shots.insert(id, Shot { record: rec.clone(), jpeg });
    Answer::json(if wait == "none" { 202 } else { 201 }, &rec)
}

// ── recording ───────────────────────────────────────────────────────────────

fn record(s: &Shared, st: &mut State, method: &str, path: &str, body: &Value) -> Answer {
    let post = method == "POST";
    match path {
        "/record/open" if post => open(s, st, body),
        "/record/start" | "/record/stop" if post => {
            let Some(id) = st.current.clone() else { return err(409, "no recording is open") };
            if let Some(want) = body.get("rec_id").and_then(Value::as_str).filter(|w| !w.is_empty())
                && want != id
            {
                return err(409, &format!("recording {want} is not the one open ({id})"));
            }
            if path == "/record/start" {
                let r = st.recs.get_mut(&id).unwrap();
                if r.state != "filming" {
                    r.film.push((s.cam_ns(), None));
                    r.state = "filming";
                }
            } else if st.recs[&id].state == "filming" {
                end_stretch(s, st, &id);
            }
            Answer::json(200, &answer(&st.recs[&id]))
        }
        "/record/close" if post => {
            let id = match body.get("rec_id").and_then(Value::as_str).filter(|w| !w.is_empty()) {
                Some(id) if st.recs.contains_key(id) => id.to_string(),
                Some(id) => return err(404, &format!("no recording {id}")),
                None => match st.current.clone().or_else(|| st.recs.keys().last().cloned()) {
                    Some(id) => id,
                    None => return err(409, "no recording"),
                },
            };
            if st.recs[&id].state != "closed" {
                close(s, st, &id, "done", "");
            }
            Answer::json(200, &answer(&st.recs[&id]))
        }
        "/record/open" | "/record/start" | "/record/stop" | "/record/close" => err(405, &format!("{method} is not for {path}")),
        _ => {
            let parts: Vec<&str> = path["/record/".len().min(path.len())..].split('/').collect();
            let Some(r) = st.recs.get(parts[0]) else { return err(404, &format!("no recording {}", parts[0])) };
            match (method, parts.len()) {
                ("GET", 1) => Answer::json(200, &answer(r)),
                (_, 3) if parts[1] == "files" => {
                    let name = parts[2];
                    let f = r.dir.join(name);
                    if !final_name(name) || !f.is_file() {
                        return err(404, &format!("recording {} has no file {name}", r.id));
                    }
                    if method == "DELETE" {
                        fs::remove_file(&f).unwrap();
                        if r.state == "closed" && finals(&r.dir).is_empty() {
                            fs::remove_dir_all(&r.dir).unwrap();
                        }
                        return Answer::json(200, &json!({ "deleted": name }));
                    }
                    if method != "GET" {
                        return err(405, &format!("{method} is not for {path}"));
                    }
                    let mut bytes = fs::read(&f).unwrap();
                    let sha = sha256::hex(&bytes);
                    if s.opts.corrupt.as_deref() == Some(name) {
                        let mid = bytes.len() / 2;
                        bytes[mid] ^= 0x40;
                    }
                    let ty = if name.ends_with(".mp4") { "video/mp4" } else { "application/octet-stream" };
                    Answer::bytes(200, ty, bytes).with_header("X-Sha256", &sha).with_header("Cache-Control", "no-store")
                }
                _ => err(405, &format!("{method} is not for {path}")),
            }
        }
    }
}

fn final_name(n: &str) -> bool {
    let num = |rest: &str, ext: &str| rest.strip_suffix(ext).is_some_and(|d| (4..=6).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit()));
    n == "run.json"
        || n.strip_prefix("video_").is_some_and(|r| num(r, ".mp4") || num(r, ".json"))
        || n.strip_prefix("clock_").is_some_and(|r| num(r, ".jsonl"))
        || n.strip_prefix("imu_").is_some_and(|r| num(r, ".bin"))
        || n.strip_prefix("yuv_").is_some_and(|r| num(r, ".bin"))
}

/// The complete files of a recording's folder, by name: (name, size).
fn finals(dir: &Path) -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            (final_name(&n) && e.path().is_file()).then(|| (n, e.metadata().unwrap().len()))
        })
        .collect();
    v.sort();
    v
}

fn answer(r: &Rec) -> Value {
    let files: Vec<Value> = finals(&r.dir)
        .into_iter()
        .map(|(n, size)| json!({"name": n, "size": size, "sha256": sha256::hex(&fs::read(r.dir.join(&n)).unwrap())}))
        .collect();
    let log = r.clock.lock().unwrap();
    let clock = r.clock_url.as_ref().map(|u| {
        json!({"url": u, "exchanges": log.lines.len(), "failed": log.failed, "last_delay_ns": log.last_delay_ns, "last_error": log.last_error})
    });
    let mut o = json!({"rec_id": r.id, "state": r.state, "files": files, "camera": r.camera, "clock": clock,
                       "frames": r.frames, "chunks": r.video_chunks, "physical_ids": [], "error": null});
    if r.imu_hz > 0 {
        o["imu"] = json!({"requested_hz": r.imu_hz, "chunks": r.imu_chunks, "samples": r.imu_samples, "dropped": 0, "error": null});
    }
    if r.state == "closed" {
        o["outcome"] = json!(r.outcome);
        o["reason"] = json!(r.reason);
    }
    o
}

fn open(s: &Shared, st: &mut State, b: &Value) -> Answer {
    let id = b.get("rec_id").and_then(Value::as_str).unwrap_or("").to_string();
    if !valid_id(&id) {
        return err(400, "rec_id: a letter or digit, then up to 79 of A-Z a-z 0-9 _ -");
    }
    if ["open", "start", "stop", "close"].contains(&id.as_str()) {
        return err(400, "rec_id: open, start, stop, close are routes, not recording ids");
    }
    let clock_url = match b.get("clock") {
        None | Some(Value::Null) => None,
        Some(Value::String(u)) => match local_url(u) {
            Some(_) => Some(u.clone()),
            None => return err(400, &format!("clock: {u:?} is not an http:// URL of a host on the local network")),
        },
        Some(_) => return err(400, "clock must be a URL"),
    };
    let number = |k: &str| b.get(k).and_then(Value::as_f64);
    let Some(chunk_s) = number("chunk_s").filter(|c| (1.0..=60.0).contains(c)) else { return err(400, "chunk_s must be 1..60") };
    let Some(fps) = number("fps").filter(|f| f.fract() == 0.0 && (1.0..=120.0).contains(f)) else {
        return err(400, "fps must be a whole number 1..120");
    };
    if !number("bitrate").is_some_and(|x| (1e6..=1e9).contains(&x)) {
        return err(400, "bitrate must be 1000000..1000000000");
    }
    let mode = b.get("bitrate_mode").and_then(Value::as_str).unwrap_or("vbr");
    if mode != "vbr" && mode != "cq" {
        return err(400, "bitrate_mode must be vbr or cq");
    }
    let exposure = b.get("exposure_ns").and_then(Value::as_i64);
    if exposure.is_some_and(|e| e <= 0 || e > 1_000_000_000 / fps as i64) {
        return err(400, "exposure_ns does not fit a frame");
    }
    let imu_hz = match b.get("imu_hz") {
        None | Some(Value::Null) => 0,
        Some(v) => match v.as_f64().filter(|h| h.fract() == 0.0 && (0.0..=1000.0).contains(h)) {
            Some(h) => h as u32,
            None => return err(400, "imu_hz must be a whole number 0..1000"),
        },
    };
    if let Some(cur) = st.current.clone() {
        if cur == id {
            return Answer::json(200, &answer(&st.recs[&cur]));
        }
        return err(409, &format!("recording {cur} is open; close it first"));
    }
    if st.recs.contains_key(&id) {
        return err(409, &format!("recording {id} exists already"));
    }
    let Some(profile) = st.profile.clone() else { return err(409, "no locked profile: POST /lock first") };

    let clock = Arc::new(Mutex::new(ClockLog::default()));
    if let Some(u) = &clock_url {
        match exchange(s, u) {
            Ok(x) => clock.lock().unwrap().lines.push(x),
            Err(e) => return err(502, &format!("the clock reference does not answer: {e}")),
        }
    }
    let dir = s.root.join("node-recordings").join(&id);
    fs::create_dir_all(&dir).unwrap();
    let camera = json!({
        "camera_id": "0", "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us",
        "active_array": [W, H], "video_size": [W, H], "fps": fps as u32, "codec": "video/avc",
        "bitrate": b["bitrate"], "bitrate_mode": if mode == "cq" { "cq" } else { "vbr" },
        "key_frame_interval_s": 1, "chunk_s": b["chunk_s"], "sensor_orientation": 90,
        "exposure_ns": exposure.map_or(profile["exposure_ns"].clone(), |e| json!(e)),
        "iso": b.get("iso").filter(|v| !v.is_null()).cloned().unwrap_or(profile["iso"].clone()),
        "focus_diopters": profile["focus_diopters"], "ois": false, "zoom": 1.0,
        "intrinsics": if s.opts.intrinsics { intrinsics() } else { Value::Null },
        "geometry": {"calibration": null, "distortion": null, "pose_rotation": null, "pose_translation": null,
                     "pose_reference": null, "pixel_array": [W, H], "pre_correction_active_array": [0, 0, W, H],
                     "active_array_rect": [0, 0, W, H], "physical_size_mm": [5.6, 4.2], "crop_region": [0, 0, W, H],
                     "distortion_correction": "off", "video_stabilization": "off"},
    });
    let mut cam = camera.clone();
    if mode == "cq" {
        cam["quality"] = json!(95);
    }
    if s.opts.additions {
        cam["boot_minus_mono_ns"] = json!(BOOT_MINUS_MONO_NS);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let thread = clock_url.clone().map(|u| {
        let (log, stop, sh) = (clock.clone(), stop.clone(), SharedClock { epoch: s.epoch, drift_ppm: s.opts.drift_ppm });
        std::thread::spawn(move || {
            let mut n = 0;
            while !stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(if n < 20 { 25 } else { 100 }));
                n += 1;
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                record_exchange(&log, exchange_with(&|| sh.cam_ns(), &u));
            }
        })
    });
    let r = Rec {
        id: id.clone(),
        dir,
        state: "open",
        camera: cam,
        clock_url,
        clock,
        clock_stop: stop,
        clock_thread: thread,
        fps: fps as u32,
        chunk_s,
        imu_hz,
        opened_ns: s.cam_ns(),
        film: Vec::new(),
        frames: 0,
        video_chunks: 0,
        yuv_chunks: 0,
        imu_chunks: 0,
        imu_samples: 0,
        clock_chunks: 0,
        outcome: String::new(),
        reason: String::new(),
        made: BTreeMap::new(),
    };
    st.recs.insert(id.clone(), r);
    st.current = Some(id.clone());
    Answer::json(200, &answer(&st.recs[&id]))
}

/// The camera clock without the rest of the phone, for the exchange thread.
#[derive(Clone, Copy)]
struct SharedClock {
    epoch: Instant,
    drift_ppm: f64,
}

impl SharedClock {
    fn cam_ns(&self) -> i64 {
        CAM0 + (self.epoch.elapsed().as_nanos() as f64 * (1.0 + self.drift_ppm * 1e-6)) as i64
    }
}

fn record_exchange(log: &Mutex<ClockLog>, x: Result<Value, String>) {
    let mut l = log.lock().unwrap();
    match x {
        Ok(v) => {
            let d = (v["t4_ns"].as_i64().unwrap() - v["t1_ns"].as_i64().unwrap()) - (v["t3_us"].as_i64().unwrap() - v["t2_us"].as_i64().unwrap()) * 1000;
            l.last_delay_ns = Some(d);
            l.lines.push(v);
        }
        Err(e) => {
            l.failed += 1;
            l.last_error = Some(e);
        }
    }
}

/// `http://host[:port]/path`: (host:port, path) when the phone takes it.
fn local_url(u: &str) -> Option<(String, String)> {
    let rest = u.strip_prefix("http://")?;
    if rest.contains(['#', '@', ' ']) {
        return None;
    }
    let (auth, path) = rest.find(['/', '?']).map_or((rest, "/"), |i| (&rest[..i], &rest[i..]));
    let host = auth.split(':').next()?;
    let path = if path.starts_with('?') { format!("/{path}") } else { path.to_string() };
    is_local_host(host).then(|| (if auth.contains(':') { auth.to_string() } else { format!("{auth}:80") }, path))
}

fn exchange(s: &Shared, u: &str) -> Result<Value, String> {
    exchange_with(&|| s.cam_ns(), u)
}

/// One exchange as `ClockClient.exchange`: `t1` once the connection is
/// up, `t4` once the whole reply is read.
fn exchange_with(cam: &dyn Fn() -> i64, u: &str) -> Result<Value, String> {
    let (auth, path) = local_url(u).ok_or("not a local URL")?;
    let addr = auth.to_socket_addrs().map_err(|e| e.to_string())?.next().ok_or("no address")?;
    let mut c = TcpStream::connect_timeout(&addr, Duration::from_millis(2500)).map_err(|e| format!("cannot reach {u} ({e})"))?;
    c.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let t1 = cam();
    c.write_all(format!("GET {path} HTTP/1.1\r\nHost: {auth}\r\nConnection: close\r\nAccept: application/json\r\n\r\n").as_bytes())
        .map_err(|e| e.to_string())?;
    let mut reply = Vec::new();
    c.read_to_end(&mut reply).map_err(|e| format!("the clock at {u} did not answer in time ({e})"))?;
    let t4 = cam();
    let text = String::from_utf8_lossy(&reply);
    let (head, body) = text.split_once("\r\n\r\n").ok_or("no answer")?;
    if !head.starts_with("HTTP/1.1 200") {
        return Err(format!("the clock at {u} answered {}", head.lines().next().unwrap_or("")));
    }
    let v: Value = serde_json::from_str(body).map_err(|_| "the answer is not a JSON object")?;
    let (t2, t3) = (v["t2_us"].as_i64().ok_or("no t2_us")?, v["t3_us"].as_i64().ok_or("no t3_us")?);
    let mut x = json!({"k": "x", "t1_ns": t1, "t2_us": t2, "t3_us": t3, "t4_ns": t4});
    if let Some(b) = v.get("boot").and_then(Value::as_i64) {
        x["boot"] = json!(b);
    }
    Ok(x)
}

/// The stretch under way ends: its frames rendered into the film, chunk by chunk.
fn end_stretch(s: &Shared, st: &mut State, id: &str) {
    let end = s.cam_ns();
    let (start, fps, chunk_s, dir) = {
        let r = st.recs.get_mut(id).unwrap();
        let last = r.film.len() - 1;
        r.film[last].1 = Some(end);
        r.state = "open";
        (r.film[last].0, r.fps, r.chunk_s, r.dir.clone())
    };
    let frame_ns = 1_000_000_000 / fps as i64;
    let times: Vec<i64> = (0..).map(|k| start + k * frame_ns).take_while(|t| *t < end).collect();
    if s.opts.script.is_empty() || times.is_empty() {
        return;
    }
    if st.plain.is_none() {
        st.plain = Some(Renderer::new());
        st.blocked = Some(Renderer::with_block(BLOCK));
    }
    let per_chunk = (chunk_s * fps as f64).round().max(1.0) as usize;
    let (k, laser) = (truth_k(), Some(truth_plane()));
    for chunk in times.chunks(per_chunk) {
        let n = {
            let r = st.recs.get_mut(id).unwrap();
            match s.opts.film {
                FilmKind::Mp4 => r.video_chunks += 1,
                FilmKind::Raw => r.yuv_chunks += 1,
            }
            if s.opts.film == FilmKind::Mp4 { r.video_chunks } else { r.yuv_chunks }
        };
        let mut enc: Option<Child> = None;
        let mut clip: Option<ClipWriter> = None;
        let mp4 = dir.join(format!("video_{n:04}.mp4"));
        let part = dir.join(format!(".video_{n:04}.mp4.part"));
        match s.opts.film {
            FilmKind::Mp4 => enc = Some(encoder(&part, fps)),
            FilmKind::Raw => {
                let head = json!({"chunk": n, "source": "analysis", "camera_id": "0", "range": "full", "standard": "bt601"});
                clip = Some(ClipWriter::create(&dir.join(format!("yuv_{n:04}.bin")), &head).unwrap());
            }
        }
        let mut recs = Vec::new();
        for &ts in chunk {
            let (block, pose) = s.opts.script[st.next_frame % s.opts.script.len()];
            st.next_frame += 1;
            let rend = if block { st.blocked.as_ref() } else { st.plain.as_ref() }.unwrap();
            let rgb = rend.render_rgb(&k, &pose, laser);
            match (&mut enc, &mut clip) {
                (Some(e), _) => e.stdin.as_mut().unwrap().write_all(&rgb).unwrap(),
                (_, Some(c)) => {
                    let y = Yuv::from_rgb(&rgb, W, H);
                    c.write(ts, &I420 { w: y.w, h: y.h, y: y.y, u: y.u, v: y.v }).unwrap();
                }
                _ => unreachable!(),
            }
            st.filmed.push((ts, pose));
            // the synthetic camera's shutter is global: no skew, which the engine would correct for
            recs.push(json!({"ts_ns": ts, "frame_number": 4000 + st.next_frame, "exposure_ns": 4000000, "iso": 200,
                             "skew_ns": 0, "duration_ns": frame_ns, "focus_diopters": FOCUS, "physical_id": null,
                             "focal_length_mm": 5.43, "lens_state": "stationary", "intrinsic": null}));
        }
        let r = st.recs.get_mut(id).unwrap();
        r.frames += chunk.len() as u64;
        if let Some(mut e) = enc {
            drop(e.stdin.take());
            assert!(e.wait().unwrap().success(), "ffmpeg");
            fs::rename(&part, &mp4).unwrap();
            r.made.insert(format!("video_{n:04}.mp4"), sha256::hex(&fs::read(&mp4).unwrap()));
            let lines: Vec<String> = recs.iter().map(Value::to_string).collect();
            let sidecar = format!(
                "{{\"chunk\":{n},\"file\":\"video_{n:04}.mp4\",\"codec\":\"video/avc\",\"size\":[{W},{H}],\"frames\":[\n{}\n]}}\n",
                lines.join(",\n")
            );
            let name = format!("video_{n:04}.json");
            fs::write(dir.join(&name), &sidecar).unwrap();
            r.made.insert(name, sha256::hex(sidecar.as_bytes()));
        }
        if let Some(c) = clip {
            c.finish().unwrap();
            let name = format!("yuv_{n:04}.bin");
            r.made.insert(name.clone(), sha256::hex(&fs::read(dir.join(&name)).unwrap()));
        }
    }
}

fn encoder(path: &Path, fps: u32) -> Child {
    Command::new("ffmpeg")
        .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{H}"), "-r", &fps.to_string(), "-i", "-"])
        .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"])
        .args(["-c:v", "libx264", "-preset", "fast", "-b:v", "18M", "-maxrate", "24M", "-bufsize", "36M", "-bf", "0", "-g", &fps.to_string()])
        .args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-f", "mp4"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .expect("ffmpeg")
}

/// Ends a recording for good: the film stopped, the exchanges ended with
/// one more, the clock and IMU files and `run.json` written.
fn close(s: &Shared, st: &mut State, id: &str, outcome: &str, reason: &str) {
    if st.recs[id].state == "filming" {
        end_stretch(s, st, id);
    }
    let end = s.cam_ns();
    let r = st.recs.get_mut(id).unwrap();
    r.clock_stop.store(true, Ordering::SeqCst);
    if let Some(t) = r.clock_thread.take() {
        t.join().unwrap();
    }
    if let Some(u) = r.clock_url.clone() {
        record_exchange(&r.clock, exchange(s, &u));
    }
    // the clock files: a new one once chunk_s of camera time has passed since a file's first line
    let lines = r.clock.lock().unwrap().lines.clone();
    let mut files: Vec<Vec<&Value>> = Vec::new();
    for x in &lines {
        let t = x["t1_ns"].as_i64().unwrap();
        let first = files.last().map(|f| f[0]["t1_ns"].as_i64().unwrap());
        if first.is_none_or(|f| t - f >= (r.chunk_s * 1e9) as i64) {
            files.push(Vec::new());
        }
        files.last_mut().unwrap().push(x);
    }
    for (i, f) in files.iter().enumerate() {
        let name = format!("clock_{:04}.jsonl", i + 1);
        let text: String = f.iter().map(|x| format!("{x}\n")).collect();
        fs::write(r.dir.join(&name), &text).unwrap();
        r.made.insert(name, sha256::hex(text.as_bytes()));
    }
    r.clock_chunks = files.len() as u32;
    // the IMU: held still, at the rate asked, from the open to the close
    if r.imu_hz > 0 {
        let step = 1_000_000_000 / r.imu_hz as i64;
        let chunk_ns = (r.chunk_s * 1e9) as i64;
        let mut t = r.opened_ns;
        while t < end {
            r.imu_chunks += 1;
            let n = r.imu_chunks;
            let head = imu_record::header(json!({
                "requested_hz": r.imu_hz, "camera_timestamp_source": "realtime", "boot_minus_mono_ns": 0,
                "sensors": [{"kind": 1, "name": "fake gyroscope", "vendor": "test", "resolution": 0.0011, "max_range": 34.9, "min_delay_us": 2000},
                            {"kind": 2, "name": "fake accelerometer", "vendor": "test", "resolution": 0.0024, "max_range": 78.4, "min_delay_us": 2000}],
                "chunk": n, "dropped": 0,
            }));
            let name = format!("imu_{n:04}.bin");
            let mut w = ImuRecorder::create(&r.dir.join(&name), &head).unwrap();
            let until = (t + chunk_ns).min(end);
            while t < until {
                w.write(1, t, [0.001, -0.002, 0.0005]).unwrap();
                w.write(2, t + 500_000, [0.0, 9.81, 0.3]).unwrap();
                r.imu_samples += 2;
                t += step;
            }
            w.finish().unwrap();
            r.made.insert(name.clone(), sha256::hex(&fs::read(r.dir.join(&name)).unwrap()));
        }
    }
    let film: Vec<Value> = r.film.iter().map(|(a, b)| json!({"t_start_ns": a, "t_end_ns": b.unwrap_or(end)})).collect();
    let mut run = json!({"ended_utc": "2026-12-21T12:03:04Z", "outcome": outcome, "reason": reason,
                         "video_chunks": r.video_chunks, "clock_chunks": r.clock_chunks, "physical_ids": [], "film": film});
    if r.imu_hz > 0 {
        run["imu_chunks"] = json!(r.imu_chunks);
        run["imu_samples"] = json!(r.imu_samples);
        run["imu_dropped"] = json!(0);
    }
    let text = serde_json::to_string_pretty(&run).unwrap();
    fs::write(r.dir.join("run.json"), &text).unwrap();
    r.made.insert("run.json".into(), sha256::hex(text.as_bytes()));
    r.state = "closed";
    r.outcome = outcome.into();
    r.reason = reason.into();
    if st.current.as_deref() == Some(id) {
        st.current = None;
    }
}
