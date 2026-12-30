//! Two phones in one scan, end to end: `easyscanner-host pair` with two fake
//! phones (`fake_phone/stream.rs`), each with a camera of its own phase, pace
//! and clock, and a fake strobe board. Every frame that `pair.jsonl` says was
//! lit is held against what the board ran: lit in every row, by that flash
//! alone, and the frames of both phones with one number by the same. A phone
//! that drops out and comes back, one that ends for good, one that never
//! opens, a stop from the control port; and `replay-pair` of the capture,
//! which gives the joint what the live run gave it, the same every time.
//!
//! What the joint is given is read from the log (`EASYSCANNER_LOG=debug`).
//!
//! Needs `ffmpeg` and `ffprobe` with libx264 on the PATH, and says so and
//! passes without them.

mod fake_phone;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use easyscanner_engine::h;
use easyscanner_engine::synth::{H, W, pose, truth_k, truth_plane};
use easyscanner_host::capture::Capture;
use fake_phone::stream::{BOARD0, Camera, Streamer, Strobe, ready};
use scan_algo::config;
use serde_json::{Value, json};

fn root(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-pair-e2e-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// `two/` with both phones' lens and plane, and the pair's calibration: b beside a, looking the same way.
fn calibrations(root: &Path) -> PathBuf {
    calibrations_with(root, true)
}

/// The same, or without the laser's plane anywhere.
fn calibrations_with(root: &Path, laser: bool) -> PathBuf {
    let k = truth_k();
    let lens = json!({"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "dist": k.dist, "calibrated": true, "width": W, "height": H, "camera_id": "0", "rms_px": 0.1});
    let (n, d) = truth_plane();
    let two = root.join("calibrations").join("two");
    for e in ["a", "b"] {
        fs::create_dir_all(two.join(e)).unwrap();
        fs::write(two.join(e).join("live_intrinsics.json"), lens.to_string()).unwrap();
        if laser {
            config::save_plane(&two.join(e), "0", &config::SavedPlane { n, d, k: Some(k) }, 0.05, 1000).unwrap();
        }
    }
    let of = json!({"width": W, "height": H, "fx": k.fx});
    let mut pair = json!({"schema": "easyscanner.pair.v1", "b_in_a": {"r": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t_mm": [150, 0, 0]},
                      "sure": {"turn_deg": 0.01, "shift_mm": 0.05}, "laser": {"n": n, "d": d, "rms_mm": 0.1}, "a": of, "b": of});
    if !laser {
        pair["laser"] = Value::Null;
    }
    fs::write(two.join("pair.json"), pair.to_string()).unwrap();
    root.join("calibrations")
}

/// A port nobody has.
fn free_port() -> u16 {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap().local_addr().unwrap().port()
}

struct Host {
    child: Child,
    out: thread::JoinHandle<String>,
    err: thread::JoinHandle<String>,
}

impl Host {
    fn start(args: &[&str]) -> Host {
        let mut child = Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
            .args(args)
            .env("EASYSCANNER_LOG", "debug")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let read = |mut r: Box<dyn Read + Send>| {
            thread::spawn(move || {
                let mut b = Vec::new();
                r.read_to_end(&mut b).unwrap();
                String::from_utf8_lossy(&b).into_owned()
            })
        };
        let (out, err) = (read(Box::new(child.stdout.take().unwrap())), read(Box::new(child.stderr.take().unwrap())));
        Host { child, out, err }
    }

    /// Whether it went well, what it printed, and its log.
    fn finish(mut self) -> (bool, String, String) {
        let ok = self.child.wait().unwrap().success();
        let (out, err) = (self.out.join().unwrap(), self.err.join().unwrap());
        let told: Vec<&str> = err.lines().filter(|l| !l.starts_with("DEBUG")).collect();
        eprintln!("{out}\n{}", told.join("\n"));
        (ok, out, err)
    }
}

/// One line to the control port, one of JSON back; `None` while nobody listens.
fn ask(port: u16, line: &str) -> Option<Value> {
    let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).ok()?;
    s.write_all(format!("{line}\n").as_bytes()).ok()?;
    let mut a = String::new();
    s.read_to_string(&mut a).ok()?;
    serde_json::from_str(&a).ok()
}

/// The status once `ok` says so of it.
fn wait_for(port: u16, what: &str, ok: impl Fn(&Value) -> bool) -> Value {
    let t = Instant::now();
    let mut last = Value::Null;
    while t.elapsed() < Duration::from_secs(60) {
        if let Some(s) = ask(port, "status") {
            last = s["ok"].clone();
            if ok(&last) {
                return last;
            }
        }
        thread::sleep(Duration::from_millis(200));
    }
    panic!("no {what} within a minute: {last}");
}

fn lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn the_pair(out: &Path) -> PathBuf {
    let mut found: Vec<PathBuf> = fs::read_dir(out).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("pair.jsonl").is_file()).collect();
    assert_eq!(found.len(), 1, "{found:?}");
    found.remove(0)
}

fn of(l: &Value) -> usize {
    ["a", "b"].iter().position(|e| l["eye"] == *e).expect("an eye")
}

/// Every frame said to be lit was, whole, by one flash alone, the same for the same number. How many of each phone's were, how
/// many flashes both saw, and how near one came to the edge of the time every row is open, us.
fn check_flashes(pair: &Path, phones: [&Streamer; 2], board: &Strobe) -> ([usize; 2], usize, f64) {
    let (leds, laser) = (board.lamp.flashes('a'), board.lamp.flashes('d'));
    let mut by_number: BTreeMap<i64, (i64, [usize; 2])> = BTreeMap::new();
    let (mut lit, mut nearest) = ([0; 2], f64::INFINITY);
    for l in lines(&pair.join("pair.jsonl")).iter().filter(|l| l["k"] == "flash") {
        let (e, ts, n) = (of(l), l["ts_ns"].as_i64().unwrap(), l["n"].as_i64().unwrap());
        let p = phones[e];
        let (skew, exposure) = (p.camera.readout_ns, p.opened()[0]["exposure_ns"].as_i64().unwrap());
        let at = |ns: i64| p.clock.us_after(board.lamp.start, ts + ns) + BOARD0 as f64;
        for (what, pulses) in [("LEDs", &leds), ("laser", &laser)] {
            let touch: Vec<&(i64, i64)> = pulses.iter().filter(|f| (f.1 as f64) > at(0) && (f.0 as f64) < at(skew + exposure)).collect();
            assert_eq!(touch.len(), 1, "{l}: the {what} {touch:?}");
            let inside = (touch[0].0 as f64 - at(skew)).min(at(exposure) - touch[0].1 as f64);
            assert!(inside > 0.0, "{l}: the {what} {inside} us from the edge");
            nearest = nearest.min(inside);
            if what == "LEDs" {
                let known = by_number.entry(n).or_insert((touch[0].0, [0; 2]));
                assert_eq!(known.0, touch[0].0, "{l}: two flashes of one number");
                known.1[e] += 1;
            }
        }
        lit[e] += 1;
    }
    assert!(by_number.values().map(|f| f.0).is_sorted(), "the numbers go with the flashes");
    assert!(by_number.values().all(|f| f.1[0] <= 1 && f.1[1] <= 1));
    (lit, by_number.values().filter(|f| f.1 == [1, 1]).count(), nearest)
}

/// What the joint was given, by the log.
fn joint_calls(log: &str) -> Vec<String> {
    log.lines().filter_map(|l| l.strip_prefix("DEBUG joint: ")).map(str::to_string).collect()
}

fn two_phones() -> [Camera; 2] {
    [Camera { phase: 0.1, drift_ppm: 35.0, ..Camera::new(1) }, Camera { phase: 0.7, drift_ppm: -20.0, slower_ppm: 60.0, readout_ns: 12_000_000, ..Camera::new(2) }]
}

#[test]
fn two_phones_share_the_flashes_and_the_replay_gives_the_joint_the_same() {
    if !ready() {
        return;
    }
    let root = root("whole");
    let cal = calibrations(&root);
    let board = Strobe::start(true);
    let [a, b] = two_phones().map(Streamer::start);
    let (out, control, view) = (root.join("out"), free_port(), free_port());
    let (c, v) = (control.to_string(), view.to_string());
    let host = Host::start(&[
        "pair", &a.url, &b.url, "--out", out.to_str().unwrap(), "--calibrations", cal.to_str().unwrap(), "--strobe", &board.url, "--lock", "--no-measure", "--no-stdin",
        "--fps", "15", "--readout-ns", "20000000", "--readout-ns-b", "12000000", "--iso", "200", "--iso-b", "320", "--control", &c, "--view", &v,
    ]);
    let first = wait_for(control, "status", |s| s["pair_id"].is_string());
    assert_eq!((&first["gone"], first["capture_dir"].is_string()), (&json!([]), true));
    let s = wait_for(control, "flashes for both", |s| s["strobe"]["state"] == "running" && s["strobe"]["by"] == "ab");
    assert!(s["strobe"]["overlap_ms"].as_f64().unwrap() > 10.0, "{}", s["strobe"]);
    thread::sleep(Duration::from_secs(8));
    // what each sees
    let see = |path: &str| {
        let mut client = easyscanner_host::http::Client::new((Ipv4Addr::LOCALHOST, view).into(), format!("127.0.0.1:{view}"));
        client.request("GET", path, None, Duration::from_secs(2)).unwrap()
    };
    for (path, phone) in [("/frame", &a), ("/frame?eye=b&after=5", &b)] {
        let t = Instant::now();
        let mut r = see(path);
        while r.status == 204 && t.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(50));
            r = see(path);
        }
        let head: Value = serde_json::from_slice(r.body.split(|c| *c == b'\n').next().unwrap()).unwrap();
        let ts = head["ts_ns"].as_i64().unwrap();
        assert!(phone.got(|g| g.sent.contains(&ts)), "{path}: a frame of that phone's");
    }
    let s = ask(control, "status").unwrap()["ok"].clone();
    for e in ["a", "b"] {
        assert!(s["eyes"][e]["numbers"]["detected"] == 1.0 && s["eyes"][e]["connected"] == true && s["eyes"][e]["numbers"]["scan_on"] == 1.0, "{e}: {}", s["eyes"][e]);
    }
    let stopped = ask(control, "SCAN_STOP").unwrap();
    assert!(stopped["ok"]["a"].is_string() && stopped["ok"]["b"].is_string(), "{stopped}");
    assert_eq!(ask(control, "NOT_A_COMMAND").unwrap()["error"], "\"NOT_A_COMMAND\": not status, end or an engine command");
    let refused = ask(control, "LOG_CLOSE").unwrap();
    assert!(refused["error"].as_str().is_some_and(|e| e.contains("phone a: refused:") && e.contains("phone b: refused:")), "{refused}");
    assert_eq!(ask(control, "end").unwrap(), json!({"ok": "ending"}));
    let (ok, text, log) = host.finish();
    assert!(ok && text.contains("phone a: stream") && text.contains("phone b: stream"), "{text}");

    assert_eq!(log.matches("a pair is meant to run with --boardless").count(), 1);

    // both opened alike, each with its own ISO, and closed once
    let (oa, ob) = (a.opened()[0].clone(), b.opened()[0].clone());
    let clock = json!(format!("{}/clock", board.url));
    assert_eq!((&oa["fps"], &oa["exposure_ns"], &oa["iso"], &oa["clock"]), (&json!(15), &json!(66_346_666), &json!(200), &clock));
    assert_eq!((&ob["fps"], &ob["exposure_ns"], &ob["iso"], &ob["clock"]), (&json!(15), &json!(66_346_666), &json!(320), &clock));
    assert_eq!((a.closes(), b.closes()), (1, 1));
    // the board: every train keeps the laser's driver awake, and it is dark at the end
    let asked = board.lamp.asked();
    assert_eq!(asked.last().unwrap().1, "/stop?");
    let trains: Vec<_> = asked.iter().filter(|a| a.1.contains("t0_us")).collect();
    assert!(trains.len() > 10 && trains.iter().all(|t| t.1.ends_with("&keep=500") && t.1.contains("&d=2500,")), "{asked:?}");

    // the capture
    let pair = the_pair(&out);
    let about: Value = serde_json::from_slice(&fs::read(pair.join("pair.json")).unwrap()).unwrap();
    assert_eq!((&about["schema"], &about["fps"], &about["rig"]["b_in_a"]["t_mm"]), (&json!("easyscanner.pair_capture.v1"), &json!(15), &json!([150, 0, 0])));
    assert_eq!(about["pair_id"].as_str(), pair.file_name().unwrap().to_str());
    assert_eq!((&about["eyes"][1]["eye"], &about["eyes"][1]["phone_number"], &about["eyes"][1]["readout_ns"]), (&json!("b"), &json!(2), &json!(12_000_000)));
    for (e, p) in [("a", &a), ("b", &b)] {
        let cap = Capture::open(&pair.join(e)).unwrap();
        assert!(cap.complete(), "{:?}", cap.notes);
        let film: Vec<i64> = cap.film.iter().flat_map(|c| c.records().iter().map(|r| r.ts_ns)).collect();
        assert_eq!(film, p.got(|g| g.sent.clone()), "{e}: the frames sent");
        let session = pair.join(format!("{e}.engine")).join("sessions").join(about["pair_id"].as_str().unwrap());
        let log = lines(&pair.join(e).join("engine.jsonl"));
        assert_eq!(log[0]["config"]["gate"]["recover_frames"], 3, "{e}: at half the rate");
        let arg = log.iter().find(|l| l["name"] == "PHOTOS_START").expect("a scan")["arg"].as_str().unwrap();
        assert!(arg.contains(&json!(session).to_string()), "{e}: the scan has the pair's name: {arg}");
        assert!(p.got(|g| g.results.iter().filter(|r| r.1[h::DETECTED] == 1.0).count()) > 40, "{e}: its results came back");
    }
    let told = lines(&pair.join("pair.jsonl"));
    let commands: Vec<&str> = told.iter().filter(|l| l["k"] == "cmd").map(|l| l["name"].as_str().unwrap()).collect();
    assert_eq!(commands, ["PHOTOS_START", "SCAN_START", "SCAN_STOP", "LOG_CLOSE"]);
    assert!(told.iter().any(|l| l["k"] == "strobe" && l["what"] == "running" && l["by"] == "ab"));
    assert!(!told.iter().any(|l| l["k"] == "gone"), "nobody was gone");
    let (lit, shared, nearest) = check_flashes(&pair, [&a, &b], &board);
    eprintln!("lit: {lit:?}, {shared} flashes in both; the nearest {:.1} ms inside the window", nearest / 1000.0);
    // where the machine has too much to do its decoders miss seconds of it
    assert!(lit[0] > 40 && lit[1] > 40 && shared > 30, "{lit:?} {shared}");
    // the engine was told where in the frame the flash was
    let logged: Vec<Value> = lines(&pair.join("b").join("engine.jsonl")).into_iter().filter(|l| l["k"] == "frame" && l["meta"]["flash_ns"] == 300_000).collect();
    assert!(logged.len() > 25 && logged.iter().all(|l| l["meta"]["laser"] == true), "{}", logged.len());

    // what the joint got, live and by two replays
    let live = joint_calls(&log);
    let replayed: Vec<Vec<String>> = ["r1", "r2"]
        .iter()
        .map(|r| {
            let (ok, text, log) = Host::start(&["replay-pair", pair.to_str().unwrap(), "--out", root.join(r).to_str().unwrap()]).finish();
            assert!(ok, "{text}");
            for l in text.lines().filter(|l| l.trim_start().starts_with("as logged:")) {
                let n: Vec<&str> = l.split([' ', ',', ';']).filter(|w| w.contains('/')).collect();
                assert!(n.iter().all(|x| x.split_once('/').is_some_and(|(a, b)| a == b)), "{l}");
            }
            joint_calls(&log)
        })
        .collect();
    assert_eq!(replayed[0], replayed[1], "the same every time");
    for k in ["frame a ", "frame b ", "after "] {
        let of = |v: &[String]| v.iter().filter(|l| l.starts_with(k)).cloned().collect::<Vec<_>>();
        assert_eq!(of(&live), of(&replayed[0]), "{k}");
        assert!(!of(&live).is_empty());
    }
    assert_eq!(live.iter().filter(|l| l.starts_with("after ")).map(String::as_str).collect::<Vec<_>>(), ["after PHOTOS_START", "after SCAN_START", "after SCAN_STOP", "after PHOTOS_STOP"]);
    // in the order of the flashes, a's frame of one before b's
    let numbered: Vec<(i64, char)> = replayed[0]
        .iter()
        .filter_map(|l| {
            let mut w = l.strip_prefix("frame ")?.split(' ');
            let e = w.next()?.chars().next()?;
            Some((w.nth(1)?.strip_prefix("Some(")?.strip_suffix(')')?.parse().ok()?, e))
        })
        .collect();
    assert!(numbered.len() > 50 && numbered.is_sorted(), "{numbered:?}");
    assert!(root.join("r1/joint").is_dir() && root.join("r1/a/results.jsonl").is_file() && root.join("r1/b/results.jsonl").is_file());

    // by a script, as a rendered capture is run: every frame of the film, its flash from its record
    let flashed: Vec<i64> = told.iter().filter(|l| l["k"] == "flash" && l["eye"] == "b").map(|l| l["ts_ns"].as_i64().unwrap()).collect();
    let mut film = 0;
    for c in Capture::open(&pair.join("b")).unwrap().film {
        let side = pair.join("b").join(format!("video_{:04}.json", c.n));
        let mut v: Value = serde_json::from_slice(&fs::read(&side).unwrap()).unwrap();
        for f in v["frames"].as_array_mut().unwrap() {
            film += 1;
            if flashed.contains(&f["ts_ns"].as_i64().unwrap()) {
                (f["flash_at_ns"], f["flash_ns"], f["laser"]) = (json!(31_000_000), json!(300_000), json!(true));
            }
            // as a phone reports it wrong: pair.json has what the run went by
            f["skew_ns"] = json!(9_000_000);
        }
        fs::write(&side, v.to_string()).unwrap();
    }
    let (ok, text, log) = Host::start(&["replay-pair", pair.to_str().unwrap(), "--out", root.join("s").to_str().unwrap(), "--script", "scan", "--sidecar-meta"]).finish();
    assert!(ok && text.contains("scripted run (scan from frame 0)"), "{text}");
    let calls = joint_calls(&log);
    assert_eq!(calls.iter().filter(|l| l.starts_with("after ")).map(String::as_str).collect::<Vec<_>>(), ["after PHOTOS_START", "after SCAN_START", "after PHOTOS_STOP"]);
    assert_eq!(calls.iter().filter(|l| l.starts_with("frame b ")).count(), film);
    let given: Vec<Value> = lines(&root.join("s/b/engine.jsonl")).into_iter().filter(|l| l["k"] == "frame").collect();
    let lit = given.iter().filter(|l| l["meta"]["flash_at_ns"] == 31_000_000 && l["meta"]["laser"] == true && l["meta"]["exposure_ns"] == 66_346_666).count();
    assert_eq!((given.len(), lit), (film, flashed.len()));
    assert!(given.iter().all(|l| l["meta"]["skew_ns"] == 12_000_000));
}

#[test]
fn a_phone_drops_out_and_comes_back_and_the_other_ends_and_the_scan_goes_on() {
    if !ready() {
        return;
    }
    let root = root("drops");
    let cal = calibrations(&root);
    // a firmware from before the pulse that keeps the laser awake
    let board = Strobe::start(false);
    let [a, b] = two_phones();
    let (a, b) = (Streamer::start(Camera { ends: Some((26.0, "the battery is empty")), ..a }), Streamer::start(Camera { away: Some((12.0, 15.0)), ..b }));
    let (out, control) = (root.join("out"), free_port());
    let host = Host::start(&[
        "pair", &a.url, &b.url, "--out", out.to_str().unwrap(), "--calibrations", cal.to_str().unwrap(), "--strobe", &board.url, "--lock", "--no-measure", "--no-stdin",
        "--fps", "15", "--readout-ns", "20000000", "--readout-ns-b", "12000000", "--control", &control.to_string(), "--script", "none", "--seconds", "33", "--quiet",
    ]);
    let gone = wait_for(control, "phone b gone", |s| s["gone"][0]["eye"] == "b");
    assert!(gone["gone"][0]["why"].as_str().is_some_and(|w| !w.is_empty()) && gone["eyes"]["b"]["connected"] == false, "{gone}");
    wait_for(control, "both again", |s| s["gone"] == json!([]) && s["strobe"]["by"] == "ab");
    wait_for(control, "phone a gone", |s| s["gone"][0]["eye"] == "a" && s["strobe"]["by"] == "b" && s["strobe"]["state"] == "running");
    // its engine is over: the other's answer alone
    let alone = ask(control, "SCAN_START").unwrap();
    assert!(alone["ok"].get("a").is_none() && alone["ok"]["b"].as_str().is_some_and(|a| a.starts_with("scanning")), "{alone}");
    let (ok, text, log) = host.finish();
    assert!(ok, "{text}");
    assert!(log.contains("phone b is gone: ") && log.contains("phone b is back") && log.contains("phone a is gone: the battery is empty; the other goes on"));
    assert_eq!(log.matches("this board cannot keep its driver awake").count(), 1, "said once");
    let pair = the_pair(&out);
    let told = lines(&pair.join("pair.jsonl"));
    let drops: Vec<(String, usize)> = told.iter().filter(|l| l["k"] == "gone" || l["k"] == "back").map(|l| (l["k"].as_str().unwrap().to_string(), of(l))).collect();
    assert_eq!(drops, [("gone".into(), 1), ("back".into(), 1), ("gone".into(), 0)]);
    let by: Vec<&str> = told.iter().filter(|l| l["what"] == "running").map(|l| l["by"].as_str().unwrap()).collect();
    assert!(by.first() == Some(&"ab") && by.contains(&"a") && by.last() == Some(&"b"), "{by:?}");
    let (lit, shared, nearest) = check_flashes(&pair, [&a, &b], &board);
    // a's frames were lit while b was away: some 45 of them
    let at = |k: &str| told.iter().position(|l| l["k"] == k).unwrap();
    let meanwhile = told[at("gone")..at("back")].iter().filter(|l| l["k"] == "flash" && l["eye"] == "a").count();
    eprintln!("lit: {lit:?}, {shared} in both, the nearest {:.1} ms inside; {meanwhile} of a's while b was away", nearest / 1000.0);
    assert!(meanwhile > 10 && lit[0] > 80 && lit[1] > 80, "{meanwhile} {lit:?}");
    assert_eq!((b.got(|g| g.connections), a.closes(), b.closes()), (2, 1, 1));
    for e in ["a", "b"] {
        assert!(Capture::open(&pair.join(e)).unwrap().complete());
    }
    assert_eq!(board.lamp.asked().last().unwrap().1, "/stop?");
    // and it is replayed, the drops where they were
    let (ok, text, again) = Host::start(&["replay-pair", pair.to_str().unwrap(), "--out", root.join("replay").to_str().unwrap()]).finish();
    assert!(ok, "{text}");
    let frames = |v: &str, e: &str| joint_calls(v).into_iter().filter(|l| l.starts_with(&format!("frame {e} "))).collect::<Vec<_>>();
    for e in ["a", "b"] {
        assert_eq!(frames(&log, e), frames(&again, e));
    }
}

#[test]
fn a_phone_that_does_not_open_leaves_the_other_closed_and_the_board_dark() {
    let root = root("refused");
    let cal = calibrations(&root);
    let board = Strobe::start(true);
    let [a, b] = two_phones();
    let (a, b) = (Streamer::start(a), Streamer::start(Camera { refuses: Some("no encoder takes the sensor's aspect"), ..b }));
    let out = root.join("out");
    let nobody = format!("http://127.0.0.1:{}", free_port());
    let run = |second: &str, more: &[&str]| {
        let args = ["pair", &a.url, second, "--out", out.to_str().unwrap(), "--calibrations", cal.to_str().unwrap(), "--strobe", &board.url, "--lock", "--no-stdin"];
        Host::start(&[&args[..], more].concat()).finish()
    };
    let (ok, _, log) = run(&b.url, &["--readout-ns", "29650000", "--readout-ns-b", "29650000"]);
    assert!(!ok && log.contains("phone b: POST /stream/open: no encoder takes the sensor's aspect"), "{log}");
    assert_eq!((a.closes(), b.closes()), (1, 0));
    assert_eq!(a.opened()[0]["fps"], 15, "two A23 with a laser's pulse of 2.5 ms");
    assert_eq!(board.lamp.asked().iter().map(|a| a.1.as_str()).collect::<Vec<_>>(), ["/stop?"]);
    assert!(!out.exists(), "nothing was written");
    // one that is not there: nothing is opened at all
    let (ok, _, log) = run(&nobody, &[]);
    assert!(!ok && log.contains("phone b (http://127.0.0.1:"), "{log}");
    assert_eq!((a.opened().len(), a.closes()), (1, 1));
    // a laser in every second flash could not be kept awake
    let (ok, _, log) = run(&b.url, &["--flash", "a=300", "--flash", "d=2500/2"]);
    assert!(!ok && log.contains("goes with every flash") && a.opened().len() == 1, "{log}");
}

/// The fake phone's pictures know nothing of the board: that is said, and nothing is left behind. What is measured where they do is
/// the unit tests' part.
#[test]
fn a_readout_that_cannot_be_measured_is_said_and_everything_is_closed() {
    if !ready() {
        return;
    }
    let (board, a) = (Strobe::start(true), Streamer::start(Camera::new(3)));
    let host = Host::start(&["readout", &a.url, "--strobe", &board.url, "--lock", "--iso", "400"]);
    let folder = format!("easyscanner-readout-{}-", host.child.id());
    let (ok, _, log) = host.finish();
    assert!(!ok && log.contains("easyscanner-host readout: the flash ends nowhere in the picture"), "{log}");
    let asked = a.opened()[0].clone();
    assert_eq!((&asked["fps"], &asked["exposure_ns"], &asked["iso"]), (&json!(15), &json!(66_346_666), &json!(400)));
    assert_eq!((a.closes(), board.lamp.asked().last().unwrap().1.as_str()), (1, "/stop?"));
    assert!(board.lamp.asked().iter().any(|a| a.1.contains("&a=500,") && !a.1.contains("&d=")), "the LEDs alone");
    assert!(!fs::read_dir(std::env::temp_dir()).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with(&folder)));
}

/// With the flash measured in the pictures, a's first, then b's: both see the board all that time, and none of their frames has a
/// number yet. b's camera clock is far ahead of a's. The first flash they share is joined, and all after it.
#[test]
fn the_flash_is_measured_in_both_and_what_they_see_meanwhile_is_not_in_the_way() {
    if !ready() {
        return;
    }
    let root = root("measured");
    let cal = calibrations(&root);
    let board = Strobe::start(true);
    // the board in the middle between the two, 150 mm apart
    let see = |x: f64| Some((pose(520.0, 0.25, 0.15, 0.1, [x, 0.0]), board.lamp.clone()));
    let [a, b] = two_phones();
    let (a, b) = (Streamer::start(Camera { looks: see(75.0), ..a }), Streamer::start(Camera { looks: see(-75.0), slower_ppm: 0.0, ..b }));
    let (out, control) = (root.join("out"), free_port());
    let host = Host::start(&[
        "pair", &a.url, &b.url, "--out", out.to_str().unwrap(), "--calibrations", cal.to_str().unwrap(), "--strobe", &board.url, "--lock", "--no-stdin",
        "--fps", "15", "--readout-ns", "20000000", "--readout-ns-b", "12000000", "--control", &control.to_string(), "--quiet",
    ]);
    wait_for(control, "measuring", |s| s["strobe"]["state"] == "measuring" && s["strobe"]["by"] == "b");
    wait_for(control, "flashes for both", |s| s["strobe"]["state"] == "running" && s["strobe"]["by"] == "ab");
    thread::sleep(Duration::from_secs(5));
    let s = ask(control, "status").unwrap()["ok"].clone();
    assert_eq!(ask(control, "end").unwrap(), json!({"ok": "ending"}));
    let (ok, text, log) = host.finish();
    assert!(ok, "{text}");
    for e in ["a", "b"] {
        assert!(log.contains(&format!("strobe: phone {e}: the flash's moment measured")), "{e}");
    }
    assert!(s["strobe"]["problem"].is_null(), "{}", s["strobe"]);
    let pair = the_pair(&out);
    let (lit, shared, nearest) = check_flashes(&pair, [&a, &b], &board);
    // the frames from before: b saw the board in them, and the joint was told when they were as soon as the clocks were known
    let told = lines(&pair.join("pair.jsonl"));
    let first = told.iter().find(|l| l["k"] == "flash" && l["eye"] == "b").unwrap()["ts_ns"].as_i64().unwrap();
    let seen: Vec<i64> = lines(&pair.join("b").join("engine.jsonl")).iter().filter(|l| l["k"] == "frame" && l["check"]["corners"].as_u64() > Some(12)).map(|l| l["ts_ns"].as_i64().unwrap()).collect();
    let before = seen.iter().filter(|t| **t < first).count();
    let placed = told.iter().filter(|l| l["k"] == "frame" && l["eye"] == "b" && l["ts_ns"].as_i64().unwrap() < first).count();
    eprintln!("lit: {lit:?}, {shared} in both, the nearest {:.1} ms inside; before the first b saw the board in {before} frames, {placed} were placed; joint: {}", nearest / 1000.0, s["joint"]);
    assert!(before > 60 && placed > 60, "{before} {placed}");
    let calls = joint_calls(&log);
    assert!(calls.iter().any(|l| l.starts_with("frame b ") && l.ends_with(" None None")) && calls.iter().any(|l| l.starts_with("frame b ") && l.contains(" None Some(")));
    // the flashes are joined, and the two agree where they are; one or the other late is this machine's doing
    let j = &s["joint"];
    let count = |v: &Value| v.as_u64().unwrap();
    assert!(count(&j["by"]["ab"]) > 15 && count(&j["by"]["none"]) == 0 && count(&j["late"]) * 5 < count(&j["by"]["ab"]), "{j}");
    assert!(j["apart_mm"].as_f64().is_some_and(|mm| mm < 3.0), "{j}");
}

/// What joins the two is an extra: where it cannot be made that is said, and the phones are filmed all the same.
#[test]
fn a_joint_that_cannot_be_made_does_not_end_the_run() {
    if !ready() {
        return;
    }
    let root = root("no-joint");
    let cal = calibrations_with(&root, false);
    let board = Strobe::start(true);
    let [a, b] = two_phones().map(Streamer::start);
    let out = root.join("out");
    let (ok, text, log) = Host::start(&[
        "pair", &a.url, &b.url, "--out", out.to_str().unwrap(), "--calibrations", cal.to_str().unwrap(), "--strobe", &board.url, "--lock", "--no-measure", "--no-stdin",
        "--fps", "15", "--readout-ns", "20000000", "--readout-ns-b", "12000000", "--seconds", "9", "--quiet",
    ])
    .finish();
    let why = "the two phones are not joined, each goes by itself: phone a: no laser plane, and none in the pair's calibration";
    assert!(ok && log.matches(why).count() == 1 && text.contains(why), "{text}");
    let pair = the_pair(&out);
    let about: Value = serde_json::from_slice(&fs::read(pair.join("pair.json")).unwrap()).unwrap();
    assert!(about["rig"].is_null(), "what was not used is not written as used");
    for (e, p) in [("a", &a), ("b", &b)] {
        assert!(Capture::open(&pair.join(e)).unwrap().complete() && p.got(|g| g.results.len()) > 20, "{e}");
    }
    let (ok, text, _) = Host::start(&["replay-pair", pair.to_str().unwrap(), "--out", root.join("replay").to_str().unwrap(), "--calibrations", cal.to_str().unwrap()]).finish();
    assert!(ok && text.contains(why), "{text}");
}
