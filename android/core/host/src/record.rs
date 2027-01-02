//! `easyscanner-host record`: the PC as the brain of a hosted recording
//! (`docs/HOSTED.md`), its files made a capture (`docs/CAPTURE.md`,
//! `record.mode` `hosted`).
//!
//! The steps: `/status` (protocol `easyscanner.hosted` version 1, else
//! refused) and `/capabilities`; a lock when asked; the app's calibration of
//! the camera written as `calibration/live_intrinsics.json`, as it is at the
//! open; `/record/open` with this PC as the clock reference
//! ([`crate::clock`]); the stills asked for, each fetched, checked and freed
//! on the phone; `start`, the wait (asking after the recording now and then,
//! which also keeps the phone's idle close away), `stop`, `close`; every
//! file fetched and checked, then freed on the phone; `capture.json` written
//! last, once the IMU files say what sensors there were. A recording that
//! was opened is closed whatever goes wrong after.

use std::fmt;
use std::io::BufRead;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime};

use easyscanner_stream::clock::{Fit, fits};
use serde_json::{Value, json};

use crate::capture::{CalibrationInfo, Capture, Clocks, Device, ImuInfo, RecordInfo, Still, Writer};
use crate::clock::{ClockServer, local_ip_towards};
use crate::hosted::{Capabilities, ClockStats, Fetched, Phone, RecordAnswer, RecordOpen, ShotRecord, Status};
use crate::replay;
use crate::sha256;
use crate::writer::{self, CaptureWriter, NewCapture, utc};

/// How long the film runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Until {
    Seconds(f64),
    /// Until a line on the standard input (Enter), or its end.
    Enter,
}

#[derive(Clone, Debug)]
pub struct RecordOptions {
    /// The phone: `http://<ip>[:<port>]`.
    pub phone: String,
    /// The folder the capture goes into, as `<out>/<rec_id>/`.
    pub out: PathBuf,
    /// `None`: `scan-<UTC time>-<6 hex>`.
    pub rec_id: Option<String>,
    pub until: Until,
    /// `POST /lock` first, with this body (`{}`, `{"iso": n}` or `{"exposure_ns": n}`).
    pub lock: Option<Value>,
    pub fps: u32,
    pub chunk_s: f64,
    pub bitrate: u64,
    pub bitrate_mode: String,
    pub exposure_ns: Option<i64>,
    pub iso: Option<i64>,
    /// `None`: 200 Hz, or the phone's fastest where that is slower; 0 where it has no IMU.
    pub imu_hz: Option<u32>,
    /// Stills taken before the film starts.
    pub stills: u32,
    /// Leave every file on the phone after fetching it.
    pub keep_on_phone: bool,
    /// The address the clock reference listens on; `None`: the one the phone reaches this PC by.
    pub clock_ip: Option<IpAddr>,
    /// Replay the capture once written (`<out>/<rec_id>.replay`).
    pub replay: bool,
}

impl RecordOptions {
    pub fn new(phone: &str, out: PathBuf, until: Until) -> RecordOptions {
        let d = RecordOpen::new("x");
        RecordOptions {
            phone: phone.into(),
            out,
            rec_id: None,
            until,
            lock: None,
            fps: d.fps,
            chunk_s: d.chunk_s,
            bitrate: d.bitrate,
            bitrate_mode: d.bitrate_mode,
            exposure_ns: None,
            iso: None,
            imu_hz: None,
            stills: 0,
            keep_on_phone: false,
            clock_ip: None,
            replay: false,
        }
    }
}

/// Times on the reference clock (µs) of what the host did: when it asked
/// for the film's start and stop and when the phone answered.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostTimes {
    pub start_sent_us: i64,
    pub start_answered_us: i64,
    pub stop_sent_us: i64,
    pub stop_answered_us: i64,
}

#[derive(Clone, Debug, Default)]
pub struct RecordSummary {
    pub capture: PathBuf,
    pub rec_id: String,
    pub address: String,
    pub app_version: String,
    pub camera: String,
    pub profile_fingerprint: Option<String>,
    pub clock_url: String,
    /// The close's answer.
    pub closed: RecordAnswer,
    pub fetched: Fetched,
    pub stills: u32,
    pub imu_samples: usize,
    pub clock_exchanges: usize,
    pub fit: Vec<Fit>,
    pub host: HostTimes,
    pub notes: Vec<String>,
    pub replay: Option<replay::Summary>,
}

impl fmt::Display for RecordSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = &self.closed;
        writeln!(
            f,
            "phone {}: easyscanner {}, camera {}, profile {}",
            self.address,
            self.app_version,
            self.camera,
            self.profile_fingerprint.as_deref().unwrap_or("?")
        )?;
        let clock = c.clock.as_ref().map_or("no clock".into(), |k: &ClockStats| format!("clock {} exchanges, {} failed", k.exchanges, k.failed));
        writeln!(
            f,
            "recording {}: {}{}; {} frames in {} chunks; {clock}",
            self.rec_id,
            c.outcome.as_deref().unwrap_or("?"),
            c.reason.as_deref().filter(|r| !r.is_empty()).map_or(String::new(), |r| format!(" ({r})")),
            c.frames.unwrap_or(0),
            c.chunks.unwrap_or(0),
        )?;
        let h = &self.host;
        writeln!(
            f,
            "host, on the reference clock: start asked {:.3} s, answered {:.3} s; stop asked {:.3} s, answered {:.3} s",
            h.start_sent_us as f64 * 1e-6,
            h.start_answered_us as f64 * 1e-6,
            h.stop_sent_us as f64 * 1e-6,
            h.stop_answered_us as f64 * 1e-6
        )?;
        writeln!(
            f,
            "fetched {} files, {:.1} MB, each checked by size and SHA-256; {} freed on the phone",
            self.fetched.files.len(),
            self.fetched.bytes as f64 / 1e6,
            self.fetched.deleted
        )?;
        writeln!(f, "stills: {}; IMU samples: {}; clock exchanges logged: {}", self.stills, self.imu_samples, self.clock_exchanges)?;
        for k in &self.fit {
            writeln!(
                f,
                "clock fit: {} exchanges, {} used, least round trip {:.2} ms, rms {:.0} µs, drift {:+.1} ppm",
                k.exchanges,
                k.used,
                k.min_rtt_us * 1e-3,
                k.rms_us,
                k.drift * 1e6
            )?;
        }
        for n in &self.notes {
            writeln!(f, "  note: {n}")?;
        }
        write!(f, "capture: {}", self.capture.display())?;
        if let Some(r) = &self.replay {
            write!(f, "\n\n{r}")?;
        }
        Ok(())
    }
}

/// A new recording's id: `scan-<UTC yyyyMMdd-HHmmss>-<6 hex>`.
pub fn new_rec_id() -> String {
    let now = SystemTime::now();
    let t = utc(now);
    let stamp: String = t.chars().filter(char::is_ascii_digit).collect();
    let salt = sha256::hex(format!("{:?} {}", now, std::process::id()).as_bytes());
    format!("scan-{}-{}-{}", &stamp[..8], &stamp[8..14], &salt[..6])
}

/// Records with a clock reference of its own, on the address the phone reaches this PC by.
pub fn run(o: &RecordOptions) -> Result<RecordSummary, String> {
    let phone = Phone::new(&o.phone)?;
    let ip = match o.clock_ip {
        Some(ip) => ip,
        None => local_ip_towards(phone.socket_addr()).map_err(|e| format!("which of this PC's addresses reaches {}: {e}", phone.address()))?,
    };
    let clock = ClockServer::start(ip, 0)?;
    run_with(o, phone, &clock)
}

/// Records with `clock` as the reference.
pub fn run_with(o: &RecordOptions, mut phone: Phone, clock: &ClockServer) -> Result<RecordSummary, String> {
    let mut notes = Vec::new();
    let status = phone.identify()?;
    let caps = phone.capabilities()?;
    let Some(rec_caps) = caps.record.clone() else {
        return Err(format!("this phone cannot record: {}", caps.record_refusal.as_deref().unwrap_or("its capabilities have no record")));
    };
    let rec_id = o.rec_id.clone().unwrap_or_else(new_rec_id);
    if !writer::valid_id(&rec_id) || ["open", "start", "stop", "close"].contains(&rec_id.as_str()) {
        return Err(format!("recording id {rec_id:?}: a letter or digit, then up to 79 of A-Z a-z 0-9 _ -, not open, start, stop or close"));
    }
    let mut w = CaptureWriter::create(&o.out.join(&rec_id))?;
    let status = match &o.lock {
        Some(hint) => {
            phone.lock(hint)?;
            phone.identify()?
        }
        None => status,
    };
    if status.mode != "locked" {
        return Err(format!("the camera is {} (not locked on a profile): lock it first, or pass --lock", status.mode));
    }
    // the app's calibration files, as they are at the open
    let (files, cal_complete) = calibration_snapshot(&mut phone, &caps, &mut notes)?;
    let mut cal_files = Vec::new();
    for (name, bytes) in &files {
        w.calibration(name, bytes)?;
        cal_files.push(name.clone());
    }
    let imu_hz = o.imu_hz.unwrap_or_else(|| rec_caps.imu.as_ref().map_or(0, |i| i.max_hz.unwrap_or(200).min(200)));
    let req = RecordOpen {
        rec_id: rec_id.clone(),
        chunk_s: o.chunk_s,
        fps: o.fps,
        bitrate: o.bitrate,
        bitrate_mode: o.bitrate_mode.clone(),
        exposure_ns: o.exposure_ns,
        iso: o.iso,
        imu_hz,
        clock: Some(clock.url().to_string()),
    };
    let started = SystemTime::now();
    let opened = phone.record_open(&req)?;
    eprintln!("recording {rec_id} open on {}, clock reference {}", phone.address(), clock.url());

    // from here on the recording is closed whatever goes wrong
    let poll = Duration::from_secs_f64((rec_caps.idle_close_s.unwrap_or(60.0) / 4.0).clamp(0.2, 5.0));
    let mut host = HostTimes::default();
    let mut unpaired = 0;
    let filmed = film(o, &mut phone, &mut w, clock, &rec_id, poll, &mut host, &mut unpaired);
    let closed = phone.record_close(&rec_id);
    filmed?;
    let closed = closed?;
    if closed.outcome.as_deref() != Some("done") {
        notes.push(format!("the recording closed {}: {}", closed.outcome.as_deref().unwrap_or("?"), closed.reason.as_deref().unwrap_or("")));
    }

    let fetched = phone.fetch_recording(&rec_id, w.dir(), !o.keep_on_phone)?;
    let imu_header = fetched
        .files
        .iter()
        .find(|f| f.name.starts_with("imu_"))
        .map(|f| scan_algo::imu_record::read(&w.dir().join(&f.name)).map(|(h, _)| h))
        .transpose()
        .map_err(|e| format!("the IMU file: {e}"))?;
    if unpaired > 0 {
        notes.push(format!("the phone does not say how {unpaired} of the stills' JPEGs were paired with their capture results: paired is null"));
    }
    let meta = hosted_meta(&phone, &status, &caps, &opened, &req, started, imu_header, w.stills(), &fetched, (cal_files, cal_complete), &notes);
    w.write_meta(&meta)?;

    let cap = Capture::open(w.dir())?;
    let mut s = RecordSummary {
        capture: w.dir().to_path_buf(),
        rec_id: rec_id.clone(),
        address: phone.address().to_string(),
        app_version: status.app_version.clone(),
        camera: format!("{} ({})", caps.camera_id, caps.lens.as_deref().unwrap_or("?")),
        profile_fingerprint: status.profile_fingerprint.clone(),
        clock_url: clock.url().to_string(),
        closed,
        fetched,
        stills: w.stills(),
        imu_samples: cap.imu.records.len(),
        clock_exchanges: cap.clock.len(),
        fit: fits(&cap.clock),
        host,
        notes: cap.notes.clone(),
        replay: None,
    };
    s.notes.extend(notes);
    if o.replay {
        let out = o.out.join(format!("{rec_id}.replay"));
        let r = replay::Options {
            capture: w.dir().to_path_buf(),
            out,
            source: replay::Source::Auto,
            config: None,
            script: vec![replay::Step::Calib, replay::Step::Plane, replay::Step::Scan],
            force: false,
            sidecar_meta: false,
            adjust: Default::default(),
            boardless: None,
            pace: false,
            view: None,
            flash: false,
        };
        s.replay = Some(replay::run(&r)?);
    }
    Ok(s)
}

/// The stills, then the film: start, the wait, stop.
fn film(
    o: &RecordOptions,
    phone: &mut Phone,
    w: &mut CaptureWriter,
    clock: &ClockServer,
    rec_id: &str,
    poll: Duration,
    host: &mut HostTimes,
    unpaired: &mut u32,
) -> Result<(), String> {
    for i in 1..=o.stills {
        let id = format!("{}-{i:04}", &rec_id[..rec_id.len().min(70)]);
        let (rec, jpeg) = phone.take_still(&id, Some(json!({ "rec_id": rec_id, "n": i })))?;
        *unpaired += u32::from(rec.paired.is_none());
        w.add_still(&jpeg, still_line(&rec))?;
        if !o.keep_on_phone {
            phone.delete_shot(&id)?;
        }
    }
    host.start_sent_us = clock.now_us();
    phone.record_start(rec_id)?;
    host.start_answered_us = clock.now_us();
    let t0 = Instant::now();
    let enter = (o.until == Until::Enter).then(|| {
        eprintln!("filming: Enter stops it");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut line = String::new();
            let _ = std::io::stdin().lock().read_line(&mut line);
            let _ = tx.send(());
        });
        rx
    });
    loop {
        let wait = match o.until {
            Until::Seconds(s) => {
                let left = Duration::from_secs_f64(s.max(0.0)).saturating_sub(t0.elapsed());
                if left.is_zero() {
                    break;
                }
                left.min(poll)
            }
            Until::Enter => poll,
        };
        match &enter {
            Some(rx) => match rx.recv_timeout(wait) {
                Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            },
            None => std::thread::sleep(wait),
        }
        let a = phone.recording(rec_id)?;
        if a.state != "filming" {
            return Err(format!("the phone stopped filming ({}): {}", a.state, a.error.or(a.reason).unwrap_or_default()));
        }
        let k = a.clock.unwrap_or_default();
        eprintln!(
            "filming {:.1} s: {} frames, {} chunks; clock {} exchanges, {} failed, last round trip {:.1} ms",
            t0.elapsed().as_secs_f64(),
            a.frames.unwrap_or(0),
            a.chunks.unwrap_or(0),
            k.exchanges,
            k.failed,
            k.last_delay_ns.unwrap_or(0) as f64 * 1e-6
        );
    }
    host.stop_sent_us = clock.now_us();
    phone.record_stop(rec_id)?;
    host.stop_answered_us = clock.now_us();
    Ok(())
}

/// A hosted capture's `calibration/`: the files the phone serves at `GET
/// /calibration`, byte for byte (complete), or, on a phone from before that
/// route, `live_intrinsics.json` rebuilt from `/capabilities` (not
/// complete). `(name, bytes)` and whether the snapshot is complete.
pub fn calibration_snapshot(phone: &mut Phone, caps: &Capabilities, notes: &mut Vec<String>) -> Result<(Vec<(String, Vec<u8>)>, bool), String> {
    if caps.serves_calibration() {
        let files = phone.calibration_files(notes)?;
        if files.is_empty() {
            notes.push("the app holds no calibration files: calibration/ is empty".into());
        }
        return Ok((files, true));
    }
    notes.push("the phone does not serve its calibration files (GET /calibration): calibration/ holds only live_intrinsics.json, from /capabilities".into());
    match caps.live_intrinsics() {
        Ok(Some(bytes)) => Ok((vec![(scan_algo::config::INTRINSICS_FILE.to_string(), bytes)], false)),
        Ok(None) => {
            notes.push("the app holds no calibration of this camera: calibration/ is empty".into());
            Ok((Vec::new(), false))
        }
        Err(e) => {
            notes.push(e);
            Ok((Vec::new(), false))
        }
    }
}

/// A still's line as a hosted capture has it, from its shot record.
fn still_line(rec: &ShotRecord) -> Still {
    let f = rec.frame.clone().unwrap_or_default();
    Still {
        ts_ns: f.sensor_timestamp_ns,
        w: rec.width,
        h: rec.height,
        exposure_ns: f.exposure_ns,
        iso: f.iso,
        focus_diopters: f.focus_diopters,
        physical_id: f.physical_camera_id,
        // the record's, added within version 1; a phone from before it does not say
        paired: rec.paired.clone(),
        same_request: Some(false),
        id: Some(rec.id.clone()),
        intrinsics: rec.intrinsics.clone(),
        shot: Some(rec.raw.clone()),
        ..Still::default()
    }
}

/// `capture.json` of a hosted recording: from `/status`, `/capabilities`
/// and the open's answer, as CAPTURE.md says.
#[allow(clippy::too_many_arguments)]
fn hosted_meta(
    phone: &Phone,
    status: &Status,
    caps: &Capabilities,
    opened: &RecordAnswer,
    req: &RecordOpen,
    started: SystemTime,
    imu_header: Option<Value>,
    stills: u32,
    fetched: &Fetched,
    (cal_files, cal_complete): (Vec<String>, bool),
    notes: &[String],
) -> NewCapture {
    let (manufacturer, model, sdk) = status.identity();
    let camera = opened.camera.clone().filter(|c| !c.is_null());
    let cam = camera.clone().unwrap_or(Value::Null);
    let video_timebase = (cam["video_pts"] == "sensor_timestamp_us").then(|| "sensor".to_string());
    let has = |prefix: &str| fetched.files.iter().any(|f| f.name.starts_with(prefix));
    NewCapture {
        started_utc: Some(utc(started)),
        record: RecordInfo {
            mode: "hosted".into(),
            writer: Writer { app: "easyscanner-host".into(), version: Some(env!("CARGO_PKG_VERSION").into()) },
            chunk_s: cam["chunk_s"].as_f64().or(Some(req.chunk_s)),
            fps: Some(req.fps as f64),
            imu_hz: Some(req.imu_hz),
            film: true,
            stills: stills > 0,
            engine_log: false,
            yuv: has("yuv_"),
            analysis_size: None,
            rec_id: Some(req.rec_id.clone()),
            stream_id: None,
            address: Some(phone.address().to_string()),
            session_id: None,
            notes: notes.to_vec(),
        },
        device: Device {
            platform: Some("android".into()),
            manufacturer,
            model,
            sdk,
            app_version: Some(status.app_version.clone()),
            phone_number: status.device.get("phone_number").and_then(Value::as_i64),
        },
        clocks: Clocks {
            timestamp_source: cam["timestamp_source"].as_str().map(str::to_string),
            video_timebase: if has("video_") { video_timebase } else { None },
            // the camera block's, read at the open (added within version 1); null on a phone from before it
            boot_minus_mono_ns: cam["boot_minus_mono_ns"].as_i64(),
            reference: req.clock.as_ref().map(|u| json!({"kind": "http", "url": u})),
        },
        camera,
        imu: imu_header.map(|h| ImuInfo {
            requested_hz: h["requested_hz"].as_u64().map(|v| v as u32),
            sensors: h["sensors"].as_array().cloned().unwrap_or_default(),
        }),
        calibration: CalibrationInfo { files: cal_files, complete: cal_complete },
        source: Some(json!({"address": phone.address(), "status": status.raw, "capabilities": caps.raw, "record": opened.raw})),
    }
}
