//! `easyscanner-host`: EasyScanner's program for a PC. See the crate's
//! library for what it does and `android/README.md` ("The host on a PC")
//! for how to build and run it.

use std::path::PathBuf;
use std::process::ExitCode;

use easyscanner_host::replay::{self, Options, Source, Step};

const USAGE: &str = "\
easyscanner-host replay <capture> [options]

Replays a capture (easyscanner.capture.v1) through EasyScanner's engine: by
its engine.jsonl when it has one, else by a script over every frame.

  --out <dir>        where the replay writes (default: <capture>.replay);
                     must not be inside the capture, and new or empty
  --source <s>       auto (raw frames where they hold a frame, else the film;
                     the default), raw, or film (decode the film even where
                     raw frames are there: what the film costs)
  --config <file>    without a log: the engine's configuration (JSON, the
                     app's settings); the camera comes from the capture
  --script <steps>   without a log: the steps, comma-separated, of calib
                     (check calibration/'s camera calibration, else solve
                     one), plane (calibrate the laser plane unless the engine
                     has one), scan (to the end); default calib,plane,scan
  --force            replay a log opened on an engine that had already run

The film is decoded with ffmpeg and ffprobe, which must be on the PATH.
Log level: EASYSCANNER_LOG=error|warn|info|debug (default warn).";

/// Log lines of the engine to stderr.
struct StderrLog(log::LevelFilter);

impl log::Log for StderrLog {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= self.0
    }

    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("{} {}: {}", r.level(), r.target(), r.args());
        }
    }

    fn flush(&self) {}
}

fn main() -> ExitCode {
    let level = match std::env::var("EASYSCANNER_LOG").as_deref() {
        Ok("error") => log::LevelFilter::Error,
        Ok("info") => log::LevelFilter::Info,
        Ok("debug") => log::LevelFilter::Debug,
        _ => log::LevelFilter::Warn,
    };
    if log::set_logger(Box::leak(Box::new(StderrLog(level)))).is_ok() {
        log::set_max_level(level);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("replay") => match options(&args[1..]) {
            Ok(o) => match replay::run(&o) {
                Ok(s) => {
                    println!("{s}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("easyscanner-host: {e}");
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("easyscanner-host: {e}\n\n{USAGE}");
                ExitCode::from(2)
            }
        },
        Some("--version" | "-V") => {
            println!("easyscanner-host {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--help" | "-h" | "help") | None => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("easyscanner-host: no command {other:?}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn options(args: &[String]) -> Result<Options, String> {
    let mut capture: Option<PathBuf> = None;
    let mut o = Options {
        capture: PathBuf::new(),
        out: PathBuf::new(),
        source: Source::Auto,
        config: None,
        script: vec![Step::Calib, Step::Plane, Step::Scan],
        force: false,
    };
    let mut out = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--source" => {
                o.source = match value("--source")?.as_str() {
                    "auto" => Source::Auto,
                    "raw" => Source::Raw,
                    "film" => Source::Film,
                    s => return Err(format!("--source {s:?}: auto, raw or film")),
                }
            }
            "--config" => {
                let p = value("--config")?;
                let text = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?;
                o.config = Some(serde_json::from_str(&text).map_err(|e| format!("{p}: {e}"))?);
            }
            "--script" => {
                o.script = value("--script")?
                    .split(',')
                    .map(|s| Step::named(s.trim()).ok_or_else(|| format!("--script: no step {s:?}")))
                    .collect::<Result<_, _>>()?;
            }
            "--force" => o.force = true,
            s if s.starts_with("--") => return Err(format!("no option {s}")),
            s if capture.is_none() => capture = Some(PathBuf::from(s)),
            s => return Err(format!("one capture at a time ({s:?})")),
        }
    }
    o.capture = capture.ok_or("which capture?")?;
    o.out = out.unwrap_or_else(|| {
        let mut name = o.capture.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| "capture".into());
        name.push(".replay");
        o.capture.with_file_name(name)
    });
    Ok(o)
}
