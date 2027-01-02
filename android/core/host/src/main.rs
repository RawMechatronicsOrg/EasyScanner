//! `easyscanner-host`: EasyScanner's program for a PC. See the crate's
//! library for what it does and `android/README.md` ("The host on a PC")
//! for how to build and run it.

use std::path::PathBuf;
use std::process::ExitCode;

use easyscanner_host::boardless;
use easyscanner_host::live::{self, HostedOptions, LiveOptions, ServeOptions};
use easyscanner_host::net::{self, Net};
use easyscanner_host::pair;
use easyscanner_host::readout;
use easyscanner_host::record::{self, RecordOptions, Until};
use easyscanner_host::refine::When;
use easyscanner_host::replay::{self, Options, Source, Step};
use easyscanner_host::strobe;
use serde_json::{Value, json};

const USAGE: &str = "\
easyscanner-host record <phone> --out <dir> (--seconds <s> | --until-enter) [options]
easyscanner-host replay <capture> [options]
easyscanner-host live <phone> --out <dir> [options]
easyscanner-host serve --out <dir> [--port 8090] [options]
easyscanner-host pair <phone a> <phone b> --out <dir> --calibrations <dir>
                 --strobe <board> [options]
easyscanner-host replay-pair <pair capture> [options]
easyscanner-host readout <phone> --strobe <board> [--lock] [--iso <n>]

record: drives a phone in hosted mode (protocol easyscanner.hosted 1, the
app's hosted mode switched on; <phone> is http://<ip>[:<port>], port 8080 by
default) with this PC as the clock reference: locks the camera if asked,
takes the stills asked for, films, fetches every file (each checked by size
and SHA-256, then freed on the phone) and writes them as a capture,
<dir>/<rec_id>/ (CAPTURE.md, record.mode hosted).

  --seconds <s>      film this long
  --until-enter      film until Enter
  --lock             POST /lock first (else the camera must be locked)
  --lock-iso <n>     the same, the ISO fixed beforehand
  --lock-exposure-ns <n>
                     the same, the exposure fixed beforehand, the ISO as bright
  --stills <n>       stills before the film starts (default 0)
  --fps <n>          default 30
  --chunk-s <s>      default 5
  --bitrate <bit/s>  default 40000000
  --bitrate-mode <m> cq (default) or vbr
  --exposure-ns <n>, --iso <n>
                     the film's own exposure (default: the locked profile's)
  --imu-hz <n>       default 200, or the phone's fastest where slower; 0: none
  --rec-id <id>      default scan-<UTC time>-<6 hex>
  --clock-ip <ip>    the address the clock reference listens on (default: the
                     one this PC reaches the phone from; it must be one the
                     phone can reach: on WSL 2, mirrored networking)
  --keep-on-phone    do not free the files on the phone
  --replay           replay the capture afterwards into <dir>/<rec_id>.replay

replay: runs a capture (easyscanner.capture.v1) through EasyScanner's
engine again: by its engine.jsonl when it has one, else by a script over
every frame.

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
                     (fresh: false) of a capture without a calibration/
                     snapshot to start from (with one it needs no --force)
  --sidecar-meta     without a log: give the engine each frame's exposure,
                     rolling-shutter skew and duration from the film's
                     sidecar records (default: none, as the capture's own
                     engine had them; with a log, the log's always)
  --adjust <when>    fit the scan's frames to each other by the laser's
                     lines, beside the engine: end (once the scan is over),
                     live (on the way too), off (the default). It writes
                     scan_adjusted.ply, scan_adjusted_laser.ply (the laser
                     plane fitted too, where the part allows it) and
                     adjust.json beside the engine's own scan.ply
  --boardless <file> carry the scan on where the board is out of sight, by the
                     scene's own texture: <file> is the phone's
                     boardless.json (research/boardless/phone.py). The board
                     must be seen for the scan's first ten seconds and more. Its
                     points go into the fitted clouds, not the engine's own;
                     --adjust is end where it is not given, live's live
  --board-s <s>      to try --boardless: the board gives poses for so many
                     seconds of the scan and then no more, though it is seen,
                     and how far the poses without it are from its is told
  --room             --boardless for a walk through a room that begins at the
                     board: seen for some twelve seconds, it is not asked any
                     more, and the laser's line is told wherever it falls
  --no-board         with --boardless and --room: there is no board anywhere.
                     The walk begins where the phone is, and the laser's line
                     tells its size, by the laser_plane.json beside <file>
  --best <n>         with --boardless: only the n best of the known points are
                     looked for in a picture, 0 for all (default: 250 with
                     --room, where the time is short, else all)
  --twin <file>      with --boardless: a model of the room, its things.json or
                     room.ply, is asked in every frame what the camera should
                     see, and boardless.jsonl says how that agrees with what it
                     does. The poses stay as they are. The board lies where it
                     lay when the room was built. This program has no such
                     model of its own: build android/twin
  --twin-helps       and what the room hides is not looked for
  --view <port>      what is seen, for a program on this PC (docs/REMOTE.md)
  --flash            with a log of a run with a strobe: how much of each picture
                     its flash burnt out or left black, and how long a flash
                     live's --auto-flash would have asked for: flash.jsonl and a
                     line that sums it up
  --pace             with a log: each frame no sooner than it came to the
                     camera, and one let go when the next is there before its
                     turn, as a live run does: whether this PC keeps up

live: a phone in hosted mode streams to this PC (easyscanner.stream.v1, the
app 0.7 or later): POST /stream/open, the connection to its stream port, the
engine run here on every frame it can take and each result sent back, POST
/stream/close. The stream is written as a capture, <dir>/<capture_id>/
(record.mode stream), its engine's folder beside it (<capture_id>.engine);
`easyscanner-host replay` replays it. A line a second says how it goes. It
ends after --seconds, on Enter or `end`, or when the phone ends it; another
line is an engine command (SCAN_START, PLANE_START, CALIB_START, PHOTOS_STOP,
EXPORT_PLY <file>, … or its code), run by the host.

  --seconds <s>      end after this long
  --lock             POST /lock first (else the camera must be locked)
  --lock-iso <n>     the same, the ISO fixed beforehand
  --lock-exposure-ns <n>
                     the same, the exposure fixed beforehand, the ISO as bright
  --fps <n>, --bitrate <bit/s>, --bitrate-mode <m>, --max-long-side <px>,
  --key-frame-s <s>, --imu-hz <n>, --exposure-ns <n>, --iso <n>
                     the /stream/open body (the phone's defaults otherwise)
  --calibration      the phone keeps the calibrations this engine saves
  --calibrations <folder>
                     the calibration files are this folder's, not the
                     phone's: read at the start, written as the engine saves
                     them; the phone's stay as they are
  --no-results       the phone draws no results
  --script <steps>   calib, plane, scan, comma-separated (default all three,
                     as replay's); none: only commands typed
  --photos           the scan takes photo keyframes (STILL_REQUEST)
  --config <file>    the engine's configuration (the app's settings, JSON);
                     the camera is the phone's where it says none
  --strobe <board>   http://<ip> of a strobe board (strobe/README.md): its
                     LEDs flash while every row of the shutter is open, its
                     laser in every second frame, and the engine is told of
                     both. Exposes for 33 ms unless --exposure-ns says other
  --flash <o>=<us>[/<n>]
                     the pulse of an output, again for more: a, b, c LEDs, d
                     the laser; every n-th frame. Those not given stay dark.
                     Default a=2000 b=2000 c=2000 d=1500/2. Up to eight lengths
                     with | between them (in quotes) come one after the other,
                     0 for a frame without: a=300|1200, or light from three
                     sides in turn with a=900|0|0 b=0|900|0 c=0|0|900
  --auto-flash       the LEDs' pulses are what it begins with: how long they
                     are is found from the pictures and the distance on the
                     way, so that no more than 2 % of a picture is burnt out
                     and the camera's motion does not smear it
  --two-flashes <n>  a short flash (that of --flash) and one n times as long in
                     turn, 4 to begin with: the short one for what is bright,
                     the long one for what is dark. With --auto-flash up to n
                     times. It flickers at half the frame rate: a danger for
                     people with photosensitive epilepsy
  --no-measure       do not measure the flash's moment in the picture first
  --readout-ns <n>   from the first row of the shutter to the last, for the
                     engine and the strobe, in place of what the phone
                     reports: a Galaxy A23 says 20.1 ms and takes 29650000
  --control <port>   take `status`, `end` and engine commands from programs
                     on this PC, on 127.0.0.1:<port>: one line in, one line
                     of JSON out (docs/REMOTE.md)
  --view <port>      show them the newest frame, what the engine draws in it
                     and the cloud, on 127.0.0.1:<port>
  --no-stdin         not from the standard input

serve: listens for phones that stream on their own (phone-led: the app's
scan screen with its engine on this PC); each phone's stream is a capture,
its screen drives the engine with CONFIG and COMMAND. `q` on the standard
input ends every stream and stops. Anyone allowed to connect can stream to
this PC and drive an engine on it: it listens on the LAN, and takes phones
of the network it listens on only.

  --port <n>         default 8090
  --bind <ip>        default: the address this PC reaches its LAN from
                     (0.0.0.0, every interface, when it has none)
  --allow <ip[/n]>   who may connect, again for more; default: the network
                     of the interface it listens on (each interface's on
                     0.0.0.0)
  --once             stop once the first stream is over
  --seconds <s>      end every stream after this long and stop

live and serve:
  --out <dir>        where the captures go
  --chunk-s <s>      the film's chunks (default 5)
  --max-side <px>    the engine gets the film scaled to this long side
  --quiet            no line a second
  --adjust <when>    as replay's; live also sends the phone the fitted
                     cloud's preview in place of the engine's
  --boardless <file>, --board-s <s>, --room, --no-board, --best <n>,
  --twin <file>, --twin-helps
                     as replay's; with --no-board live wants --script none,
                     for its steps need the board

The film is decoded with ffmpeg and ffprobe, which must be on the PATH.
Log level: EASYSCANNER_LOG=error|warn|info|debug (default warn).";

const USAGE_PAIR: &str = "
pair: two phones on one mount in one scan (docs/TWO_PHONES.md), both in
hosted mode as for live: a is the left one, seen from behind the scanner.
One strobe board lights both: each flash comes while every row of both
shutters is open. Each phone's stream is a capture with an engine of its own,
<dir>/<pair_id>/a and b, with pair.json, pair.jsonl (which flash lit which
frame) and joint/, what both gave together. A phone that drops out does not
end the scan, the other goes on. An engine command goes to both engines.

  --strobe <board>   http://<ip> of the strobe board, as live's
  --calibrations <folder>
                     its folder two/ is the pair's: two/pair.json, and in two/a
                     and two/b each phone's own files, read at the start and
                     written as its engine saves them. Without two/pair.json
                     each phone goes by itself, as while they are calibrated
  --readout-ns <n>, --readout-ns-b <n>
                     from the first row of the shutter to the last, of a and of
                     b: 29650000 for a Galaxy A23, whatever the phone reports
  --fps <n>          both phones' frame rate (default: the highest whole one, 30
                     at most, at which one flash fits both shutters however they
                     stand to each other: 15 for two A23, 19 with a readout of
                     15 ms beside one)
  --exposure-ns <n>  default: a frame less 0.32 ms
  --iso <n>, --iso-b <n>
                     a's and b's; b's is a's where it is not given
  --flash <o>=<us>   as live's; the laser goes with every flash. Default a=300
                     b=300 c=300 d=2500
  --auto-flash, --two-flashes <n>
                     as live's: neither phone gets more light than suits it
  --no-measure       do not measure the flash's moment in the pictures first
  --script <steps>   scan (the default) or none: only commands typed
  --boardless        carry the scan on where the board is out of sight, by
                     two/a/boardless.json and two/b/boardless.json
  --adjust <when>    live (the default), end or off: both phones' frames fitted
                     to each other
  --seconds, --lock, --lock-iso, --lock-exposure-ns, --bitrate,
  --bitrate-mode, --max-long-side, --key-frame-s, --imu-hz, --no-results,
  --config, --chunk-s, --max-side, --quiet, --no-stdin, --board-s, --room
                     as live's, for both phones
  --control <port>   as live's: a command's answer has both engines' ({\"a\",
                     \"b\"}), status has eyes.a and eyes.b, joint, strobe, gone
  --view <port>      as live's: /frame?eye=b is b's, /cloud what both gave

replay-pair: a pair's capture through two new engines and what joins them,
the frames in the order of their flashes, the same every time. Into <dir>/a
and <dir>/b, each as replay writes one, and <dir>/joint.

  --out <dir>        default <pair capture>.replay
  --calibrations <folder>
                     two/pair.json and boardless.json from there, not from the
                     capture
  --boardless, --adjust <when> (default end)
                     as pair's
  --script <steps>   as replay's, though the captures have an engine's log
  --source, --config, --sidecar-meta, --force, --board-s, --room
                     as replay's, for both phones; without a log a frame's flash
                     is what pair.jsonl and its sidecar record say, and the
                     readout is pair.json's

readout: how long the phone's camera takes from its first row to its last,
by the board's flashes: a minute or less, nothing is kept. Phones report it
wrong. Hold the phone still before something plain that the LEDs light, in a
dark room. What it prints goes to live and pair as --readout-ns.

  --strobe <board>, --lock, --lock-iso <n>, --lock-exposure-ns <n>, --iso <n>
                     as live's";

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

/// `android/twin` runs it too.
pub fn main() -> ExitCode {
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
        Some("record") => match record_options(&args[1..]) {
            Ok(o) => match record::run(&o) {
                Ok(s) => {
                    println!("{s}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("easyscanner-host record: {e}");
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("easyscanner-host: {e}\n\n{USAGE}");
                ExitCode::from(2)
            }
        },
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
        Some("live") => match live_options(&args[1..]) {
            Ok((url, o, h)) => match live::live(&url, &o, &h) {
                Ok(s) => {
                    println!("{s}");
                    if s.outcome == "done" { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                Err(e) => {
                    eprintln!("easyscanner-host live: {e}");
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("easyscanner-host: {e}\n\n{USAGE}");
                ExitCode::from(2)
            }
        },
        Some("serve") => match serve_options(&args[1..]) {
            Ok((bind, o, so)) => {
                let allowed: Vec<String> = so.allow.iter().map(ToString::to_string).collect();
                eprintln!("serving on {bind}; phones from {}", allowed.join(", "));
                let listener = match std::net::TcpListener::bind(bind) {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("easyscanner-host serve: cannot listen on {bind}: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                // the port first, on its own line: a program that starts the host waits for it
                println!("listening {}", listener.local_addr().map(|a| a.port()).unwrap_or(0));
                use std::io::Write;
                let _ = std::io::stdout().flush();
                match live::serve(listener, &o, &so) {
                    Ok(all) => {
                        if all.iter().all(|s| s.outcome == "done") { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                    }
                    Err(e) => {
                        eprintln!("easyscanner-host serve: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
            Err(e) => {
                eprintln!("easyscanner-host: {e}\n\n{USAGE}");
                ExitCode::from(2)
            }
        },
        Some("pair") => match pair_options(&args[1..]) {
            Ok((phones, o)) => match pair::run([&phones[0], &phones[1]], &o) {
                Ok(s) => {
                    println!("{s}");
                    if s.done() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                Err(e) => {
                    eprintln!("easyscanner-host pair: {e}");
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("easyscanner-host: {e}\n{USAGE_PAIR}");
                ExitCode::from(2)
            }
        },
        Some("replay-pair") => match replay_pair_options(&args[1..]) {
            Ok(o) => match pair::replay(&o) {
                Ok(s) => {
                    println!("{s}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("easyscanner-host replay-pair: {e}");
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("easyscanner-host: {e}\n{USAGE_PAIR}");
                ExitCode::from(2)
            }
        },
        Some("readout") => match readout_options(&args[1..]) {
            Ok((phone, board, lock, iso)) => match readout::run(&phone, &board, lock.as_ref(), iso) {
                Ok(r) => {
                    println!("{r}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("easyscanner-host readout: {e}");
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("easyscanner-host: {e}\n{USAGE_PAIR}");
                ExitCode::from(2)
            }
        },
        Some("--version" | "-V") => {
            println!("easyscanner-host {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--help" | "-h" | "help") | None => {
            println!("{USAGE}\n{USAGE_PAIR}");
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
        sidecar_meta: false,
        adjust: When::Off,
        boardless: None,
        pace: false,
        view: None,
        flash: false,
    };
    let (mut out, mut trial) = (None, Trial::default());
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
            "--sidecar-meta" => o.sidecar_meta = true,
            "--adjust" => o.adjust = when(value("--adjust")?)?,
            "--boardless" => o.boardless = Some(boardless(value("--boardless")?, true)),
            "--board-s" => trial.board_s = Some(number("--board-s", value("--board-s")?)?),
            "--pace" => o.pace = true,
            "--flash" => o.flash = true,
            "--room" => trial.room = true,
            "--no-board" => trial.no_board = true,
            "--best" => trial.best = Some(number("--best", value("--best")?)?),
            "--twin" => trial.twin = Some(value("--twin")?),
            "--twin-helps" => trial.twin_helps = true,
            "--view" => o.view = Some(number("--view", value("--view")?)?),
            s if s.starts_with("--") => return Err(format!("no option {s}")),
            s if capture.is_none() => capture = Some(PathBuf::from(s)),
            s => return Err(format!("one capture at a time ({s:?})")),
        }
    }
    o.capture = capture.ok_or("which capture?")?;
    trial.of(&mut o.boardless)?;
    if let Some(b) = &mut o.boardless {
        b.wait = !o.pace;
    }
    o.out = out.unwrap_or_else(|| {
        let mut name = o.capture.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| "capture".into());
        name.push(".replay");
        o.capture.with_file_name(name)
    });
    Ok(o)
}

fn record_options(args: &[String]) -> Result<RecordOptions, String> {
    let mut phone: Option<String> = None;
    let (mut out, mut until) = (None, None);
    let mut o = RecordOptions::new("", PathBuf::new(), Until::Enter);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
            v.parse().map_err(|_| format!("{name} {v:?}: not a number"))
        }
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--seconds" => until = Some(Until::Seconds(num("--seconds", value("--seconds")?)?)),
            "--until-enter" => until = Some(Until::Enter),
            "--lock" => {
                o.lock.get_or_insert_with(|| serde_json::json!({}));
            }
            "--lock-iso" => o.lock.get_or_insert_with(|| serde_json::json!({}))["iso"] = num::<i64>("--lock-iso", value("--lock-iso")?)?.into(),
            "--lock-exposure-ns" => o.lock.get_or_insert_with(|| serde_json::json!({}))["exposure_ns"] = num::<i64>("--lock-exposure-ns", value("--lock-exposure-ns")?)?.into(),
            "--stills" => o.stills = num("--stills", value("--stills")?)?,
            "--fps" => o.fps = num("--fps", value("--fps")?)?,
            "--chunk-s" => o.chunk_s = num("--chunk-s", value("--chunk-s")?)?,
            "--bitrate" => o.bitrate = num("--bitrate", value("--bitrate")?)?,
            "--bitrate-mode" => o.bitrate_mode = value("--bitrate-mode")?,
            "--exposure-ns" => o.exposure_ns = Some(num("--exposure-ns", value("--exposure-ns")?)?),
            "--iso" => o.iso = Some(num("--iso", value("--iso")?)?),
            "--imu-hz" => o.imu_hz = Some(num("--imu-hz", value("--imu-hz")?)?),
            "--rec-id" => o.rec_id = Some(value("--rec-id")?),
            "--clock-ip" => o.clock_ip = Some(num("--clock-ip", value("--clock-ip")?)?),
            "--keep-on-phone" => o.keep_on_phone = true,
            "--replay" => o.replay = true,
            s if s.starts_with("--") => return Err(format!("no option {s}")),
            s if phone.is_none() => phone = Some(s.to_string()),
            s => return Err(format!("one phone at a time ({s:?})")),
        }
    }
    o.phone = phone.ok_or("which phone? http://<ip>[:<port>]")?;
    o.out = out.ok_or("--out: where the capture goes")?;
    o.until = until.ok_or("how long: --seconds <s> or --until-enter")?;
    Ok(o)
}

fn boardless(phone: String, wait: bool) -> boardless::Options {
    boardless::Options { phone: PathBuf::from(phone), board_s: None, room: false, no_board: false, best: None, twin: None, wait }
}

/// What is given with `--boardless`, before it or after.
#[derive(Default)]
struct Trial {
    board_s: Option<f64>,
    room: bool,
    no_board: bool,
    best: Option<usize>,
    twin: Option<String>,
    twin_helps: bool,
}

impl Trial {
    fn of(&self, o: &mut Option<boardless::Options>) -> Result<(), String> {
        let Some(o) = o else {
            return match self {
                Trial { no_board: true, .. } => Err("--no-board is for a --boardless with --room".into()),
                Trial { room: true, .. } => Err("--room is for a --boardless".into()),
                Trial { board_s: Some(_), .. } => Err("--board-s is for a --boardless".into()),
                Trial { best: Some(_), .. } => Err("--best is for a --boardless".into()),
                Trial { twin: Some(_), .. } => Err("--twin is for a --boardless".into()),
                Trial { twin_helps: true, .. } => Err("--twin-helps is for a --twin".into()),
                _ => Ok(()),
            };
        };
        if self.no_board && !self.room {
            return Err("--no-board is for a walk through a room: --room is missing".into());
        }
        if self.no_board && self.board_s.is_some() {
            return Err("--board-s is how long the board gives poses, and by --no-board there is none".into());
        }
        if let Some(s) = self.board_s.filter(|s| !(s.is_finite() && *s > 0.0)) {
            return Err(format!("--board-s {s}: a time above 0"));
        }
        o.twin = match &self.twin {
            None if self.twin_helps => return Err("--twin-helps is for a --twin".into()),
            None => None,
            Some(_) if self.no_board => return Err("--twin is in the board's frame, and by --no-board there is none".into()),
            Some(file) => {
                let open = boardless::OPEN_TWIN.get().ok_or("--twin: this program has no model of a room to ask; android/twin/README.md says which one has")?;
                Some(boardless::Room { sight: open(std::path::Path::new(file))?, helps: self.twin_helps })
            }
        };
        (o.board_s, o.room, o.no_board, o.best) = (self.board_s, self.room, self.no_board, self.best);
        Ok(())
    }
}

/// The options `live` and `serve` share; false when `a` is not one of them.
fn common(a: &str, value: &mut dyn FnMut(&str) -> Result<String, String>, o: &mut LiveOptions, trial: &mut Trial) -> Result<bool, String> {
    match a {
        "--out" => o.out = PathBuf::from(value("--out")?),
        "--chunk-s" => {
            let v: f64 = number("--chunk-s", value("--chunk-s")?)?;
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("--chunk-s {v}: a time above 0"));
            }
            o.chunk_s = v;
        }
        "--max-side" => o.max_side = Some(number("--max-side", value("--max-side")?)?),
        "--quiet" => o.print = false,
        "--adjust" => o.adjust = when(value("--adjust")?)?,
        "--boardless" => o.boardless = Some(boardless(value("--boardless")?, false)),
        "--board-s" => trial.board_s = Some(number("--board-s", value("--board-s")?)?),
        "--room" => trial.room = true,
        "--no-board" => trial.no_board = true,
        "--best" => trial.best = Some(number("--best", value("--best")?)?),
        "--twin" => trial.twin = Some(value("--twin")?),
        "--twin-helps" => trial.twin_helps = true,
        "--config" => {
            let p = value("--config")?;
            let text = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?;
            o.config = Some(serde_json::from_str(&text).map_err(|e| format!("{p}: {e}"))?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn when(v: String) -> Result<When, String> {
    When::named(&v).ok_or_else(|| format!("--adjust {v:?}: off, end or live"))
}

fn number<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
    v.parse().map_err(|_| format!("{name} {v:?}: not a number"))
}

fn live_options(args: &[String]) -> Result<(String, LiveOptions, HostedOptions), String> {
    let mut phone: Option<String> = None;
    let mut o = LiveOptions::new(PathBuf::new());
    let mut h = HostedOptions { lock: None, open: json!({}), seconds: None, stdin: true, control: None, view: None };
    let (mut strobe, mut pulses, mut measure) = (None::<String>, Vec::new(), true);
    let (mut auto, mut two) = (false, None);
    let mut trial = Trial::default();
    let mut out = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        out |= a == "--out";
        if common(a, &mut value, &mut o, &mut trial)? {
            continue;
        }
        let mut open_num = |key: &str, flag: &str, h: &mut HostedOptions| -> Result<(), String> {
            let v: f64 = number(flag, value(flag)?)?;
            h.open[key] = if v.fract() == 0.0 { json!(v as i64) } else { json!(v) };
            Ok(())
        };
        match a.as_str() {
            "--seconds" => h.seconds = Some(number("--seconds", value("--seconds")?)?),
            "--lock" => {
                h.lock.get_or_insert_with(|| json!({}));
            }
            "--lock-iso" => h.lock.get_or_insert_with(|| json!({}))["iso"] = number::<i64>("--lock-iso", value("--lock-iso")?)?.into(),
            "--lock-exposure-ns" => h.lock.get_or_insert_with(|| json!({}))["exposure_ns"] = number::<i64>("--lock-exposure-ns", value("--lock-exposure-ns")?)?.into(),
            "--fps" => open_num("fps", "--fps", &mut h)?,
            "--bitrate" => open_num("bitrate", "--bitrate", &mut h)?,
            "--max-long-side" => open_num("max_long_side", "--max-long-side", &mut h)?,
            "--key-frame-s" => open_num("key_frame_s", "--key-frame-s", &mut h)?,
            "--imu-hz" => open_num("imu_hz", "--imu-hz", &mut h)?,
            "--exposure-ns" => open_num("exposure_ns", "--exposure-ns", &mut h)?,
            "--iso" => open_num("iso", "--iso", &mut h)?,
            "--bitrate-mode" => h.open["bitrate_mode"] = Value::from(value("--bitrate-mode")?),
            "--calibration" => h.open["calibration"] = json!(true),
            "--no-results" => h.open["results"] = json!(false),
            "--photos" => o.photos = true,
            "--strobe" => strobe = Some(value("--strobe")?),
            "--flash" => pulses.push(strobe::Pulse::parse(&value("--flash")?).map_err(|e| format!("--flash {e}"))?),
            "--no-measure" => measure = false,
            "--auto-flash" => auto = true,
            "--two-flashes" => two = Some(number("--two-flashes", value("--two-flashes")?)?),
            "--calibrations" => o.calibrations = Some(PathBuf::from(value("--calibrations")?)),
            "--readout-ns" => o.readout_ns = Some(number("--readout-ns", value("--readout-ns")?)?),
            "--control" => h.control = Some(number("--control", value("--control")?)?),
            "--view" => h.view = Some(number("--view", value("--view")?)?),
            "--no-stdin" => h.stdin = false,
            "--script" => {
                let v = value("--script")?;
                o.script = if v == "none" {
                    Vec::new()
                } else {
                    v.split(',').map(|s| Step::named(s.trim()).ok_or_else(|| format!("--script: no step {s:?}"))).collect::<Result<_, _>>()?
                };
            }
            s if s.starts_with("--") => return Err(format!("no option {s}")),
            s if phone.is_none() => phone = Some(s.to_string()),
            s => return Err(format!("one phone at a time ({s:?})")),
        }
    }
    if !out {
        return Err("--out: where the capture goes".into());
    }
    trial.of(&mut o.boardless)?;
    match strobe {
        Some(url) => {
            let s = strobe::Options { measure, ..strobe::Options::new(&url) };
            o.strobe = Some(s.with(pulses, auto, two)?);
        }
        None if !pulses.is_empty() || !measure || auto || two.is_some() => return Err("--flash, --auto-flash, --two-flashes and --no-measure are for a --strobe".into()),
        None => {}
    }
    Ok((phone.ok_or("which phone? http://<ip>[:<port>]")?, o, h))
}

fn serve_options(args: &[String]) -> Result<(std::net::SocketAddr, LiveOptions, ServeOptions), String> {
    let mut o = LiveOptions::new(PathBuf::new());
    let mut so = ServeOptions { stdin: true, ..ServeOptions::default() };
    let (mut bind, mut port) = (None::<std::net::IpAddr>, easyscanner_stream::life::HOST_PORT);
    let mut allow: Vec<Net> = Vec::new();
    let mut trial = Trial::default();
    let mut out = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        out |= a == "--out";
        if a == "--config" {
            return Err("serve: each engine's configuration is its phone's CONFIG; --config is live's".into());
        }
        if common(a, &mut value, &mut o, &mut trial)? {
            continue;
        }
        match a.as_str() {
            "--port" => port = number("--port", value("--port")?)?,
            "--bind" => bind = Some(value("--bind")?.parse().map_err(|_| "--bind: an IP address".to_string())?),
            "--allow" => allow.push(Net::parse(&value("--allow")?).map_err(|e| format!("--allow {e}"))?),
            "--once" => so.once = true,
            "--seconds" => so.seconds = Some(number("--seconds", value("--seconds")?)?),
            "--no-stdin" => so.stdin = false,
            s => return Err(format!("no option {s}")),
        }
    }
    if !out {
        return Err("--out: where the captures go".into());
    }
    trial.of(&mut o.boardless)?;
    let bind = bind.unwrap_or_else(|| {
        net::lan_address().unwrap_or_else(|| {
            eprintln!("easyscanner-host serve: no route to a LAN found: listening on every interface");
            std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED)
        })
    });
    so.allow = if allow.is_empty() { net::default_allow(bind) } else { allow };
    Ok((std::net::SocketAddr::new(bind, port), o, so))
}

/// What `--boardless` of a pair begins with: each phone's own file is found in its folder.
fn pair_boardless(wait: bool) -> boardless::Options {
    boardless(String::new(), wait)
}

fn pair_options(args: &[String]) -> Result<([String; 2], pair::Options), String> {
    let mut phones: Vec<String> = Vec::new();
    let (mut strobe, mut pulses, mut measure) = (None::<String>, Vec::new(), true);
    let (mut auto, mut two) = (false, None);
    let (mut trial, mut out, mut calibrations) = (Trial::default(), None, None);
    let pulse = |output, us| strobe::Pulse { output, widths: strobe::Widths::one(us), every: 1, phase: 0 };
    let mut o = pair::Options {
        out: PathBuf::new(),
        calibrations: PathBuf::new(),
        strobe: strobe::Options { url: String::new(), pulses: vec![pulse('a', 300), pulse('b', 300), pulse('c', 300), pulse('d', 2500)], measure: true, auto: false, two: None },
        lock: None,
        open: json!({}),
        fps: None,
        exposure_ns: None,
        iso: [None; 2],
        readout_ns: [None; 2],
        config: None,
        scan: true,
        adjust: When::Live,
        boardless: None,
        chunk_s: 5.0,
        max_side: None,
        print: true,
        seconds: None,
        stdin: true,
        control: None,
        view: None,
        give_up: easyscanner_stream::life::GIVE_UP,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--calibrations" => calibrations = Some(PathBuf::from(value("--calibrations")?)),
            "--strobe" => strobe = Some(value("--strobe")?),
            "--flash" => pulses.push(strobe::Pulse::parse(&value("--flash")?).map_err(|e| format!("--flash {e}"))?),
            "--no-measure" => measure = false,
            "--auto-flash" => auto = true,
            "--two-flashes" => two = Some(number("--two-flashes", value("--two-flashes")?)?),
            "--lock" => {
                o.lock.get_or_insert_with(|| json!({}));
            }
            "--lock-iso" => o.lock.get_or_insert_with(|| json!({}))["iso"] = number::<i64>("--lock-iso", value("--lock-iso")?)?.into(),
            "--lock-exposure-ns" => o.lock.get_or_insert_with(|| json!({}))["exposure_ns"] = number::<i64>("--lock-exposure-ns", value("--lock-exposure-ns")?)?.into(),
            "--fps" => o.fps = Some(number::<std::num::NonZeroU32>("--fps", value("--fps")?)?.get()),
            "--exposure-ns" => o.exposure_ns = Some(number("--exposure-ns", value("--exposure-ns")?)?),
            "--iso" => o.iso[0] = Some(number("--iso", value("--iso")?)?),
            "--iso-b" => o.iso[1] = Some(number("--iso-b", value("--iso-b")?)?),
            "--readout-ns" => o.readout_ns[0] = Some(number("--readout-ns", value("--readout-ns")?)?),
            "--readout-ns-b" => o.readout_ns[1] = Some(number("--readout-ns-b", value("--readout-ns-b")?)?),
            "--bitrate" => o.open["bitrate"] = number::<i64>("--bitrate", value("--bitrate")?)?.into(),
            "--bitrate-mode" => o.open["bitrate_mode"] = Value::from(value("--bitrate-mode")?),
            "--max-long-side" => o.open["max_long_side"] = number::<i64>("--max-long-side", value("--max-long-side")?)?.into(),
            "--key-frame-s" => o.open["key_frame_s"] = number::<i64>("--key-frame-s", value("--key-frame-s")?)?.into(),
            "--imu-hz" => o.open["imu_hz"] = number::<i64>("--imu-hz", value("--imu-hz")?)?.into(),
            "--no-results" => o.open["results"] = json!(false),
            "--config" => o.config = Some(json_file(&value("--config")?)?),
            "--script" => {
                o.scan = match value("--script")?.as_str() {
                    "scan" => true,
                    "none" => false,
                    s => return Err(format!("--script {s:?}: scan or none (a pair is calibrated by commands)")),
                }
            }
            "--adjust" => o.adjust = when(value("--adjust")?)?,
            "--boardless" => o.boardless = Some(pair_boardless(false)),
            "--board-s" => trial.board_s = Some(number("--board-s", value("--board-s")?)?),
            "--room" => trial.room = true,
            "--no-board" => trial.no_board = true,
            "--chunk-s" => o.chunk_s = number("--chunk-s", value("--chunk-s")?)?,
            "--max-side" => o.max_side = Some(number("--max-side", value("--max-side")?)?),
            "--quiet" => o.print = false,
            "--seconds" => o.seconds = Some(number("--seconds", value("--seconds")?)?),
            "--control" => o.control = Some(number("--control", value("--control")?)?),
            "--view" => o.view = Some(number("--view", value("--view")?)?),
            "--no-stdin" => o.stdin = false,
            s if s.starts_with("--") => return Err(format!("no option {s}")),
            s => phones.push(s.to_string()),
        }
    }
    trial.of(&mut o.boardless)?;
    o.strobe = o.strobe.with(pulses, auto, two)?;
    (o.strobe.url, o.strobe.measure) = (strobe.ok_or("--strobe: the board whose flashes the two phones share")?, measure);
    o.out = out.ok_or("--out: where the capture goes")?;
    o.calibrations = calibrations.ok_or("--calibrations: the folder whose two/ is the pair's")?;
    o.iso[1] = o.iso[1].or(o.iso[0]);
    let phones = <[String; 2]>::try_from(phones).map_err(|p| format!("two phones, a and b: http://<ip>[:<port>] each ({} given)", p.len()))?;
    Ok((phones, o))
}

fn replay_pair_options(args: &[String]) -> Result<pair::ReplayOptions, String> {
    let (mut capture, mut out, mut trial) = (None::<PathBuf>, None, Trial::default());
    let mut o = pair::ReplayOptions {
        pair: PathBuf::new(),
        out: PathBuf::new(),
        calibrations: None,
        source: Source::Auto,
        config: None,
        script: None,
        sidecar_meta: false,
        force: false,
        adjust: When::End,
        boardless: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--calibrations" => o.calibrations = Some(PathBuf::from(value("--calibrations")?)),
            "--source" => {
                o.source = match value("--source")?.as_str() {
                    "auto" => Source::Auto,
                    "raw" => Source::Raw,
                    "film" => Source::Film,
                    s => return Err(format!("--source {s:?}: auto, raw or film")),
                }
            }
            "--config" => o.config = Some(json_file(&value("--config")?)?),
            "--script" => o.script = Some(value("--script")?.split(',').map(|s| Step::named(s.trim()).ok_or_else(|| format!("--script: no step {s:?}"))).collect::<Result<_, _>>()?),
            "--sidecar-meta" => o.sidecar_meta = true,
            "--force" => o.force = true,
            "--adjust" => o.adjust = when(value("--adjust")?)?,
            "--boardless" => o.boardless = Some(pair_boardless(true)),
            "--board-s" => trial.board_s = Some(number("--board-s", value("--board-s")?)?),
            "--room" => trial.room = true,
            "--no-board" => trial.no_board = true,
            s if s.starts_with("--") => return Err(format!("no option {s}")),
            s if capture.is_none() => capture = Some(PathBuf::from(s)),
            s => return Err(format!("one pair's capture at a time ({s:?})")),
        }
    }
    trial.of(&mut o.boardless)?;
    o.pair = capture.ok_or("which pair's capture?")?;
    o.out = out.unwrap_or_else(|| {
        let mut name = o.pair.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| "pair".into());
        name.push(".replay");
        o.pair.with_file_name(name)
    });
    Ok(o)
}

/// The phone, the board, the lock and the ISO.
fn readout_options(args: &[String]) -> Result<(String, String, Option<Value>, Option<i64>), String> {
    let (mut phone, mut board, mut lock, mut iso) = (None::<String>, None, None::<Value>, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--strobe" => board = Some(value("--strobe")?),
            "--lock" => {
                lock.get_or_insert_with(|| json!({}));
            }
            "--lock-iso" => lock.get_or_insert_with(|| json!({}))["iso"] = number::<i64>("--lock-iso", value("--lock-iso")?)?.into(),
            "--lock-exposure-ns" => lock.get_or_insert_with(|| json!({}))["exposure_ns"] = number::<i64>("--lock-exposure-ns", value("--lock-exposure-ns")?)?.into(),
            "--iso" => iso = Some(number("--iso", value("--iso")?)?),
            s if s.starts_with("--") => return Err(format!("no option {s}")),
            s if phone.is_none() => phone = Some(s.to_string()),
            s => return Err(format!("one phone at a time ({s:?})")),
        }
    }
    Ok((phone.ok_or("which phone? http://<ip>[:<port>]")?, board.ok_or("--strobe: the board that flashes")?, lock, iso))
}

fn json_file(p: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{p}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_board_is_for_a_walk_through_a_room() {
        let given = |of: &str, more: &str| -> Result<boardless::Options, String> {
            let words = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
            Ok(match of {
                "live" => live_options(&words(&format!("http://127.0.0.1:9 --out x {more}")))?.1.boardless,
                "serve" => serve_options(&words(&format!("--out x --bind 127.0.0.1 {more}")))?.1.boardless,
                _ => options(&words(&format!("x {more}")))?.boardless,
            }
            .expect("it was given"))
        };
        for of in ["live", "serve", "replay"] {
            // in whatever order they come
            for all in ["--boardless a/boardless.json --room --no-board", "--no-board --room --boardless a/boardless.json"] {
                let o = given(of, all).unwrap();
                assert!(o.no_board && o.room && o.board_s.is_none(), "{of} {all}");
            }
            let o = given(of, "--boardless b --room --board-s 5").unwrap();
            assert!(!o.no_board && o.room && o.board_s == Some(5.0) && o.best.is_none(), "{of}");
            assert_eq!(given(of, "--best 0 --boardless b --room").unwrap().best, Some(0), "{of}");
            for (wrong, why) in [
                ("--no-board", "--boardless"),
                ("--room --no-board", "--boardless"),
                ("--boardless b --no-board", "--room"),
                ("--boardless b --room --no-board --board-s 5", "--board-s"),
                ("--boardless b --board-s 0", "above 0"),
                ("--room", "--room is for"),
                ("--board-s 5", "--board-s is for"),
                ("--best 5", "--best is for"),
                ("--twin r", "--twin is for"),
                ("--boardless b --twin-helps", "--twin-helps is for"),
                ("--boardless b --room --no-board --twin r", "--no-board"),
                ("--boardless b --room --twin r --twin-helps", "android/twin"),
            ] {
                assert!(given(of, wrong).unwrap_err().contains(why), "{of} {wrong}");
            }
        }
    }
}
