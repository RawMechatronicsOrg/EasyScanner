//! `easyscanner-probe`: measures a phone's live stream on this PC's clock.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use easyscanner_probe::{Hosted, Options, hosted, run, serve};
use serde_json::{Map, Value, json};

const USAGE: &str = "\
easyscanner-probe: measures EasyScanner's live stream (docs/STREAM.md) on this PC's clock

  easyscanner-probe hosted http://<phone>:8080 [options] [stream options]
      the PC connects to a phone in hosted mode: POST /lock (with --lock), POST /stream/open,
      the stream for --seconds, POST /stream/close
  easyscanner-probe serve [--bind 127.0.0.1] [--port 8090] [options]
      phone-led: one phone connects (adb reverse tcp:8090 tcp:8090, and the phone's engine
      address 127.0.0.1:8090); after --seconds the probe ends the stream

options:
  --seconds N        how long to stream, from the first connection (20)
  --out DIR          where the files go (probe-<unix time>): frames.csv, imu.csv, clock.jsonl,
                     status.jsonl, hello.json, summary.json
  --echo-results     answer each frame with a RESULT of its size alone (nothing to draw), so the
                     phone's STATUS has result_latency_ms (exposure to drawn, on the phone)
  --save-video       write the film as it came (video.hevc or video.h264, Annex B)
  --trial FILE       a room and a way through it, for a phone that lays them over its picture
                     (research/ar/trial.py writes such files)
  --view PORT        with --trial: where the phone is, for a program of this PC that draws the room
                     for its screen, on 127.0.0.1 (docs/REMOTE.md, GET /eye, POST /picture)
  --quiet            no line each second
hosted only:
  --lock             POST /lock first (once more on a 503)
  --lock-exposure-ns N, --lock-iso N
                     the same, one of the two fixed beforehand: the phone picks the other as bright
  --close-first      POST /stream/close first (a stream an earlier run left open)
stream options (the /stream/open body, docs/HOSTED.md; left out: the phone's default):
  --fps N  --bitrate N (5M, 500k)  --bitrate-mode vbr|cq  --max-long-side N  --key-frame-s N
  --imu-hz N  --exposure-ns N  --iso N  --low-latency true|false  --results true|false
  --codec hevc|avc  --encoder-keys JSON (MediaFormat keys set on the encoder, an integer or null each; experiments)
";

/// The `/stream/open` keys a flag may set.
const OPEN_KEYS: [&str; 12] = [
    "fps", "bitrate", "bitrate_mode", "max_long_side", "key_frame_s", "imu_hz", "exposure_ns", "iso", "low_latency", "results", "codec", "encoder_keys",
];

/// A flag's value as JSON: a number, `true`/`false` or an object as such,
/// `5M` and `500k` as numbers, anything else a string.
fn value(s: &str) -> Value {
    let scaled = |suffix: char, k: f64| s.strip_suffix(suffix).and_then(|n| n.parse::<f64>().ok()).map(|n| Value::from((n * k).round() as i64));
    if let Some(v) = scaled('M', 1e6).or_else(|| scaled('k', 1e3)) {
        return v;
    }
    serde_json::from_str::<Value>(s).ok().filter(|v| v.is_number() || v.is_boolean() || v.is_object()).unwrap_or_else(|| Value::String(s.to_owned()))
}

fn parse(args: &[String]) -> Result<(Options, Option<Hosted>, SocketAddr), String> {
    let mut o = Options { seconds: 20.0, out: run::default_out(), echo_results: false, save_video: false, quiet: false, trial: None, view: None };
    let mode = args.first().map(String::as_str);
    let mut h = Hosted { url: String::new(), lock: None, close_first: false, open: Map::new() };
    let (mut bind, mut port) = ("127.0.0.1".to_owned(), 8090u16);
    let mut i = 1;
    if mode == Some("hosted") {
        h.url = args.get(1).filter(|u| !u.starts_with("--")).ok_or("hosted: give the phone, http://<ip>:8080")?.clone();
        i = 2;
    } else if mode != Some("serve") {
        return Err("hosted or serve?".into());
    }
    while i < args.len() {
        let flag = args[i].as_str();
        let arg = || args.get(i + 1).cloned().ok_or(format!("{flag} needs a value"));
        let num = |s: String| s.parse::<f64>().map_err(|_| format!("{flag} {s}: not a number"));
        let mut took = true;
        match flag {
            "--seconds" => o.seconds = num(arg()?)?,
            "--out" => o.out = PathBuf::from(arg()?),
            "--trial" => o.trial = Some(PathBuf::from(arg()?)),
            "--view" => o.view = Some(arg()?.parse().map_err(|e| format!("--view: {e}"))?),
            "--bind" if mode == Some("serve") => bind = arg()?,
            "--port" if mode == Some("serve") => port = arg()?.parse().map_err(|_| "--port: a port number")?,
            "--echo-results" | "--save-video" | "--quiet" | "--lock" | "--close-first" => {
                took = false;
                match flag {
                    "--echo-results" => o.echo_results = true,
                    "--save-video" => o.save_video = true,
                    "--quiet" => o.quiet = true,
                    "--lock" if mode == Some("hosted") => {
                        h.lock.get_or_insert_with(|| json!({}));
                    }
                    "--close-first" if mode == Some("hosted") => h.close_first = true,
                    _ => return Err(format!("{flag}: hosted only")),
                }
            }
            "--lock-exposure-ns" | "--lock-iso" if mode == Some("hosted") => {
                h.lock.get_or_insert_with(|| json!({}))[flag["--lock-".len()..].replace('-', "_")] = value(&arg()?);
            }
            f if mode == Some("hosted") && f.starts_with("--") && OPEN_KEYS.contains(&f[2..].replace('-', "_").as_str()) => {
                h.open.insert(f[2..].replace('-', "_"), value(&arg()?));
            }
            f => return Err(format!("{f}: unknown")),
        }
        i += if took { 2 } else { 1 };
    }
    if o.seconds <= 0.0 {
        return Err("--seconds must be above 0".into());
    }
    let bind: SocketAddr = format!("{bind}:{port}").parse().map_err(|_| format!("--bind {bind}: an IP address"))?;
    Ok((o, (mode == Some("hosted")).then_some(h), bind))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return if args.is_empty() { ExitCode::from(2) } else { ExitCode::SUCCESS };
    }
    let (o, h, bind) = match parse(&args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let ran = match &h {
        Some(h) => hosted(&o, h),
        None => serve(&o, bind),
    };
    match ran {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("easyscanner-probe: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn stream_options_go_into_the_open_body() {
        let (o, h, _) = parse(&args("hosted http://1.2.3.4:8080 --seconds 5 --lock --bitrate 5M --max-long-side 960 --bitrate-mode cq --low-latency false --key-frame-s 2 --echo-results")).unwrap();
        let h = h.unwrap();
        assert_eq!((o.seconds, o.echo_results, h.lock), (5.0, true, Some(json!({}))));
        assert_eq!(Value::Object(h.open), serde_json::json!({"bitrate": 5_000_000, "max_long_side": 960, "bitrate_mode": "cq", "low_latency": false, "key_frame_s": 2}));
        let (_, h, _) = parse(&args(r#"hosted http://1.2.3.4:8080 --codec avc --encoder-keys {"latency":1,"operating-rate":null}"#)).unwrap();
        assert_eq!(Value::Object(h.unwrap().open), serde_json::json!({"codec": "avc", "encoder_keys": {"latency": 1, "operating-rate": null}}));
        let (_, h, bind) = parse(&args("serve --port 9000 --bind 0.0.0.0")).unwrap();
        assert!(h.is_none());
        assert_eq!(bind, "0.0.0.0:9000".parse().unwrap());
        assert!(parse(&args("serve --lock")).is_err());
        assert!(parse(&args("serve --lock-iso 400")).is_err());
        let lock = |s: &str| parse(&args(&format!("hosted http://1.2.3.4:8080 {s}"))).unwrap().1.unwrap().lock;
        assert_eq!(lock("--lock-exposure-ns 8000000"), Some(json!({"exposure_ns": 8_000_000})));
        assert_eq!(lock("--lock-iso 400 --lock"), Some(json!({"iso": 400})));
        // both: the phone refuses them together
        assert_eq!(lock("--lock-iso 400 --lock-exposure-ns 8000000"), Some(json!({"iso": 400, "exposure_ns": 8_000_000})));
        assert_eq!(lock("--fps 30"), None);
        assert!(parse(&args("serve --fps 30")).is_err());
        assert!(parse(&args("hosted --fps 30")).is_err());
        assert!(parse(&args("hosted http://x --colour red")).is_err());
        assert_eq!(value("500k"), Value::from(500_000));
        assert_eq!(value("0.5"), Value::from(0.5));
    }
}
