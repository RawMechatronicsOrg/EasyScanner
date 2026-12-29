//! The engine's control log: a capture's `engine.jsonl` (`docs/CAPTURE.md`,
//! "The engine's log"). Everything the engine was given, in the order it was
//! given it — its configuration, its commands, and every frame it processed
//! with the newest IMU sample of each kind it had by then — so that a replay
//! can give a new engine the same inputs in the same order.
//!
//! The engine writes it itself (`cmd::LOG_OPEN`, `cmd::LOG_CLOSE`), so the
//! phone and a host write it alike. One JSON object per line, each ending
//! with `\n`; a reader drops a last line without one.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use scan_algo::rolling::FrameMeta;
use serde_json::Value;

use crate::frame_out::h;

/// The `engine` of the `open` line: the engine's name in every log.
pub const ENGINE_NAME: &str = "easyscanner-core";
/// Buffered lines reach the disk at least this often while lines come.
const FLUSH_EVERY: Duration = Duration::from_secs(1);

/// `cmd::LOG_OPEN`'s argument.
#[derive(Deserialize)]
pub struct OpenArg {
    pub path: PathBuf,
    /// The version of the program that drives the engine.
    #[serde(default)]
    pub app_version: Option<String>,
}

/// By kind, the `t_ns` of the newest inertial sample given to the engine.
pub type ImuNewest = BTreeMap<i32, i64>;

#[derive(Serialize)]
struct OpenLine<'a> {
    k: &'static str,
    engine: &'static str,
    engine_version: &'static str,
    app_version: Option<&'a str>,
    frame_out_header: usize,
    fresh: bool,
    config: &'a Value,
    imu: &'a ImuNewest,
}

#[derive(Serialize)]
struct ConfigLine<'a> {
    k: &'static str,
    config: &'a Value,
    result: &'a str,
}

#[derive(Serialize)]
struct CmdLine<'a> {
    k: &'static str,
    code: i32,
    name: Option<&'static str>,
    arg: Option<&'a str>,
    answer: &'a str,
    from: &'a str,
}

/// Three header values to see a replay part ways.
#[derive(Serialize)]
struct Check {
    corners: Option<u64>,
    gate: Option<u64>,
    points: Option<u64>,
}

#[derive(Serialize)]
struct FrameLine<'a> {
    k: &'static str,
    ts_ns: i64,
    w: usize,
    h: usize,
    src: &'a str,
    /// What the camera reported of the frame, when it was given.
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<&'a FrameMeta>,
    imu: &'a ImuNewest,
    ev: u32,
    ms: Option<f64>,
    check: Check,
    /// The calibration solve's outcome this frame took up.
    #[serde(skip_serializing_if = "Option::is_none")]
    solve: Option<&'a str>,
}

/// A frame the engine failed on, after it may have changed its state.
#[derive(Serialize)]
struct FailedFrameLine<'a> {
    k: &'static str,
    ts_ns: i64,
    w: usize,
    h: usize,
    src: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<&'a FrameMeta>,
    imu: &'a ImuNewest,
    error: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    solve: Option<&'a str>,
}

#[derive(Serialize)]
struct CloseLine {
    k: &'static str,
    frames: u64,
}

/// A count the header holds as a float, back as an integer; `None` for NaN.
fn count(v: f32) -> Option<u64> {
    (v.is_finite() && v >= 0.0).then_some(v as u64)
}

pub struct ControlLog {
    w: BufWriter<File>,
    path: PathBuf,
    frames: u64,
    flushed: Instant,
}

impl ControlLog {
    /// A new log at `path` with its `open` line; an existing file is refused.
    pub fn open(path: &Path, app_version: Option<&str>, fresh: bool, config: &Value, imu: &ImuNewest) -> io::Result<Self> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut log = ControlLog { w: BufWriter::new(file), path: path.to_path_buf(), frames: 0, flushed: Instant::now() };
        log.line(&OpenLine {
            k: "open",
            engine: ENGINE_NAME,
            engine_version: env!("CARGO_PKG_VERSION"),
            app_version,
            frame_out_header: h::LEN,
            fresh,
            config,
            imu,
        })?;
        log.flush()?;
        Ok(log)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// A configuration applied: as given, and `ok` or the engine's error.
    pub fn config(&mut self, config: &Value, result: &str) -> io::Result<()> {
        self.line(&ConfigLine { k: "config", config, result })?;
        self.flush()
    }

    /// A command, its argument exactly as given (`None` for none) and the
    /// engine's answer; `from` says who sent it.
    pub fn command(&mut self, code: i32, arg: &str, answer: &str, from: &str) -> io::Result<()> {
        let arg = (!arg.is_empty()).then_some(arg);
        self.line(&CmdLine { k: "cmd", code, name: crate::engine::cmd::name(code), arg, answer, from })?;
        self.flush()
    }

    /// A processed frame: `meta` what it was given of its capture result,
    /// `out` its result, events not yet cleared; `solve` the calibration
    /// outcome it took up.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &mut self,
        ts_ns: i64,
        wh: (usize, usize),
        src: &str,
        meta: Option<&FrameMeta>,
        imu: &ImuNewest,
        out: &[f32],
        solve: Option<&str>,
    ) -> io::Result<()> {
        let ms = out[h::T_TOTAL_MS] as f64;
        self.line(&FrameLine {
            k: "frame",
            ts_ns,
            w: wh.0,
            h: wh.1,
            src,
            meta,
            imu,
            ev: out[h::EVENTS] as u32,
            ms: ms.is_finite().then(|| (ms * 100.0).round() / 100.0),
            check: Check {
                corners: count(out[h::N_CORNERS]),
                gate: count(out[h::GATE_REASON]),
                points: count(out[h::CLOUD_RAW]),
            },
            solve,
        })?;
        self.frames += 1;
        if self.flushed.elapsed() >= FLUSH_EVERY {
            self.flush()?;
        }
        Ok(())
    }

    /// A frame the engine failed on: its `error`, and the outcome it took up before.
    #[allow(clippy::too_many_arguments)]
    pub fn failed_frame(
        &mut self,
        ts_ns: i64,
        wh: (usize, usize),
        src: &str,
        meta: Option<&FrameMeta>,
        imu: &ImuNewest,
        solve: Option<&str>,
        error: &str,
    ) -> io::Result<()> {
        self.line(&FailedFrameLine { k: "frame", ts_ns, w: wh.0, h: wh.1, src, meta, imu, error, solve })?;
        self.frames += 1;
        self.flush()
    }

    /// The `close` line, and everything onto the disk.
    pub fn close(mut self) -> io::Result<u64> {
        let frames = self.frames;
        self.line(&CloseLine { k: "close", frames })?;
        self.w.flush()?;
        self.w.get_ref().sync_all()?;
        Ok(frames)
    }

    fn line(&mut self, line: &impl Serialize) -> io::Result<()> {
        serde_json::to_writer(&mut self.w, line)?;
        self.w.write_all(b"\n")
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flushed = Instant::now();
        self.w.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::{Value, json};

    use crate::engine::{Engine, cmd};
    use crate::frame_out::ev;
    use scan_algo::laser::YuvFrame;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("easyscanner-control-log-{}", std::process::id())).join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A grey frame: nothing in it, but processed like any other.
    fn grey(e: &mut Engine, ts_ns: i64, src: &str) -> u32 {
        let (y, uv) = (vec![128u8; 320 * 240], vec![128u8; 160 * 120]);
        let f = YuvFrame { width: 320, height: 240, y: &y, y_stride: 320, u: &uv, v: &uv, uv_stride: 160, uv_pixel_stride: 1 };
        let events = e.process_from(&f, ts_ns, src).unwrap()[crate::frame_out::h::EVENTS] as u32;
        e.clear_events();
        events
    }

    fn lines(path: &std::path::Path) -> Vec<Value> {
        let text = std::fs::read_to_string(path).unwrap();
        assert!(text.ends_with('\n'), "every line ends with a newline");
        text.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    fn keys(v: &Value) -> Vec<&str> {
        let mut k: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        k.sort_unstable();
        k
    }

    #[test]
    fn the_log_holds_every_input_in_order_with_the_specs_keys() {
        let d = dir("inputs");
        let mut e = Engine::new(d.clone()).unwrap();
        // before the log: the open line's configuration and IMU
        let cfg1 = json!({"camera": {"id": "0"}, "laser": {"color": "green"}});
        e.configure(&cfg1.to_string()).unwrap();
        e.imu_samples(1, &[100, 200], &[0.0; 6]);
        e.imu_samples(2, &[150], &[0.0; 3]);
        let path = d.join("engine.jsonl");
        let open = json!({"path": path, "app_version": "test 1.0"}).to_string();
        assert_eq!(e.command(cmd::LOG_OPEN, &open), "ok");
        assert!(e.command(cmd::LOG_OPEN, &open).starts_with("a control log is open already"));

        assert!(e.configure("{not json").is_err());
        e.configure(r#"{"camera":{"id":"0"}}"#).unwrap();
        assert_eq!(e.command(cmd::SCAN_START, ""), "calibrate the laser plane first");
        e.command_from(cmd::PHOTO_FAILED, "still capture failed", "host");
        e.imu_samples(1, &[300, 250], &[0.0; 6]);
        assert_ne!(grey(&mut e, 1_000, "analysis") & ev::MESSAGES, 0, "a command leaves a message");
        assert_eq!(grey(&mut e, 34_000_000, "film"), 0, "the events the driver cleared stay cleared");
        e.command(99, "x");
        assert_eq!(e.command(cmd::LOG_CLOSE, ""), "ok");
        assert_eq!(e.command(cmd::LOG_CLOSE, ""), "no control log open");
        grey(&mut e, 67_000_000, "analysis");

        let l = lines(&path);
        let kinds: Vec<&str> = l.iter().map(|v| v["k"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["open", "config", "config", "cmd", "cmd", "frame", "frame", "cmd", "close"]);
        // the spec's keys and no others; `k` first in the text
        assert_eq!(keys(&l[0]), ["app_version", "config", "engine", "engine_version", "frame_out_header", "fresh", "imu", "k"]);
        assert_eq!(keys(&l[1]), ["config", "k", "result"]);
        assert_eq!(keys(&l[3]), ["answer", "arg", "code", "from", "k", "name"]);
        assert_eq!(keys(&l[5]), ["check", "ev", "h", "imu", "k", "ms", "src", "ts_ns", "w"]);
        assert_eq!(keys(&l[5]["check"]), ["corners", "gate", "points"]);
        assert_eq!(keys(&l[8]), ["frames", "k"]);
        assert!(std::fs::read_to_string(&path).unwrap().lines().all(|t| t.starts_with(r#"{"k":""#)));

        let o = &l[0];
        assert_eq!((o["engine"].as_str(), o["engine_version"].as_str()), (Some("easyscanner-core"), Some(env!("CARGO_PKG_VERSION"))));
        assert_eq!((o["app_version"].as_str(), o["frame_out_header"].as_u64()), (Some("test 1.0"), Some(78)));
        assert_eq!(o["fresh"], true, "configurations do not count");
        assert_eq!(o["config"], cfg1);
        assert_eq!(o["imu"], json!({"1": 200, "2": 150}));
        // a configuration the engine refused: its text, and why
        assert_eq!(l[1]["config"], "{not json");
        assert!(l[1]["result"].as_str().unwrap().starts_with("bad config"));
        assert_eq!((&l[2]["config"], &l[2]["result"]), (&json!({"camera": {"id": "0"}}), &json!("ok")));
        assert_eq!(l[3], json!({"k": "cmd", "code": 8, "name": "SCAN_START", "arg": null,
                                "answer": "calibrate the laser plane first", "from": "app"}));
        assert_eq!((&l[4]["arg"], &l[4]["from"], &l[4]["name"]), (&json!("still capture failed"), &json!("host"), &json!("PHOTO_FAILED")));
        let f = &l[5];
        assert_eq!((f["ts_ns"].as_i64(), f["w"].as_u64(), f["h"].as_u64(), f["src"].as_str()), (Some(1_000), Some(320), Some(240), Some("analysis")));
        assert_eq!(f["imu"], json!({"1": 300, "2": 150}), "the newest of each kind, not the last given");
        assert_ne!(f["ev"].as_u64().unwrap() & ev::MESSAGES as u64, 0, "before the driver clears them");
        assert!(f["ms"].as_f64().unwrap() >= 0.0);
        assert_eq!(f["check"], json!({"corners": 0, "gate": f["check"]["gate"], "points": 0}));
        assert_eq!((l[6]["src"].as_str(), l[6]["ev"].as_u64()), (Some("film"), Some(0)));
        assert_eq!((&l[7]["name"], &l[7]["answer"]), (&Value::Null, &json!("unknown command 99")));
        assert_eq!(l[8]["frames"], 2, "LOG_OPEN and LOG_CLOSE are not logged, a frame after the close is not");
    }

    #[test]
    fn a_frames_metadata_is_logged_as_given() {
        use scan_algo::rolling::FrameMeta;
        let d = dir("meta");
        let mut e = Engine::new(d.clone()).unwrap();
        let path = d.join("engine.jsonl");
        assert_eq!(e.command(cmd::LOG_OPEN, &json!({"path": path, "app_version": "t"}).to_string()), "ok");
        let (y, uv) = (vec![128u8; 320 * 240], vec![128u8; 160 * 120]);
        let f = YuvFrame { width: 320, height: 240, y: &y, y_stride: 320, u: &uv, v: &uv, uv_stride: 160, uv_pixel_stride: 1 };
        let meta = FrameMeta { exposure_ns: Some(8_000_000), skew_ns: Some(16_500_000), ..FrameMeta::default() };
        e.process_with(&f, 1_000, &meta, "film").unwrap();
        e.process_with(&f, 34_000_000, &FrameMeta::default(), "film").unwrap();
        let bad = YuvFrame { width: 8, ..f };
        assert!(e.process_with(&bad, 67_000_000, &meta, "film").is_err());
        e.command(cmd::LOG_CLOSE, "");
        let l = lines(&path);
        // what was reported, and no more; nothing given, no key: such a line is an old one
        assert_eq!(l[1]["meta"], json!({"exposure_ns": 8_000_000, "skew_ns": 16_500_000}));
        assert!(l[2].get("meta").is_none());
        assert_eq!(keys(&l[2]), ["check", "ev", "h", "imu", "k", "ms", "src", "ts_ns", "w"]);
        assert_eq!(serde_json::from_value::<FrameMeta>(l[1]["meta"].clone()).unwrap(), meta);
        // a frame refused before the engine looked at it is not logged at all
        assert_eq!(l.len(), 4);
    }

    #[test]
    fn an_existing_log_is_refused_and_a_used_engine_is_not_fresh() {
        let d = dir("fresh");
        let taken = d.join("taken.jsonl");
        std::fs::write(&taken, "x\n").unwrap();
        let mut e = Engine::new(d.clone()).unwrap();
        let open = |p: &std::path::Path| json!({"path": p, "app_version": "t"}).to_string();
        assert_ne!(e.command(cmd::LOG_OPEN, &open(&taken)), "ok");
        assert_eq!(std::fs::read_to_string(&taken).unwrap(), "x\n", "a file there is never written into");
        assert!(e.command(cmd::LOG_OPEN, "{}").starts_with("bad log request"));

        // opening and closing a log runs nothing
        assert_eq!(e.command(cmd::LOG_OPEN, &open(&d.join("a.jsonl"))), "ok");
        assert_eq!(e.command(cmd::LOG_CLOSE, ""), "ok");
        assert_eq!(e.command(cmd::LOG_OPEN, &open(&d.join("b.jsonl"))), "ok");
        e.command(cmd::LOG_CLOSE, "");
        assert_eq!(lines(&d.join("b.jsonl"))[0]["fresh"], true);
        assert_eq!(lines(&d.join("b.jsonl"))[0]["config"], Value::Null, "no configuration: the defaults");

        // a command run before: the engine holds state the log does not
        e.command(cmd::CLOUD_CLEAR, "");
        assert_eq!(e.command(cmd::LOG_OPEN, &open(&d.join("c.jsonl"))), "ok");
        e.command(cmd::LOG_CLOSE, "");
        assert_eq!(lines(&d.join("c.jsonl"))[0]["fresh"], false);
        let mut e = Engine::new(d.clone()).unwrap();
        grey(&mut e, 5, "analysis");
        assert_eq!(e.command(cmd::LOG_OPEN, &open(&d.join("d.jsonl"))), "ok");
        e.command(cmd::LOG_CLOSE, "");
        let l = lines(&d.join("d.jsonl"));
        assert_eq!((&l[0]["fresh"], &l[1]), (&json!(false), &json!({"k": "close", "frames": 0})));
    }
}
