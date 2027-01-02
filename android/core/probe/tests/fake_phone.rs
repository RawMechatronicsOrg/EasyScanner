//! The probe against a phone made here, in Rust, with easyscanner-stream's
//! messages, over the loopback interface, both ways of connecting. The phone
//! stamps each frame's `ts_ns` 50 ms before it sends it (its exposure began
//! then: 10 ms of exposure and 20 ms of rolling shutter, so 20 ms after the
//! readout), its IMU batches' newest sample 10 ms before, and runs its
//! camera clock 3000 s apart from the probe's: the probe's numbers must find
//! those 50 ms, 20 ms and 10 ms through its clock fit alone.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use easyscanner_probe::{Hosted, Options, hosted, serve_on};
use easyscanner_stream::clock::done;
use easyscanner_stream::framing::{Reader, Writer};
use easyscanner_stream::hello::{self, Expect};
use easyscanner_stream::message::{ClockPing, Frame, ImuSample, Json, Message, Side};
use serde_json::{Map, Value, json};

const ID: &str = "0a1b2c3d4e5f";
/// A frame is sent this long after its exposure began.
const LATENCY_NS: i64 = 50_000_000;
const EXPOSURE_NS: i64 = 10_000_000;
const SKEW_NS: i64 = 20_000_000;
/// An IMU batch is sent this long after its newest sample.
const IMU_LATE_NS: i64 = 10_000_000;
const SKIPPED_FRAME: i64 = 15;
const CODEC_CONFIG: [u8; 7] = [0, 0, 0, 1, 0x40, 0x01, 0x0C];

/// The phone's camera clock: its boot time, 3000 s ahead of the probe's start.
struct Camera(Instant);

impl Camera {
    fn now(&self) -> i64 {
        self.0.elapsed().as_nanos() as i64 + 3_000_000_000_000
    }
}

fn obj(v: Value) -> Json {
    Json::from_value(v).unwrap()
}

/// What the phone saw and sent.
#[derive(Default, Debug)]
struct Seen {
    sent_ts: Vec<i64>,
    sent_bytes: usize,
    key_frames: usize,
    results: Vec<(i64, Vec<f32>)>,
    answers: Vec<Json>,
    host_end: bool,
    requests: Vec<String>,
}

fn phone_hello(stream_id: &str) -> Json {
    let mut extra = Map::new();
    extra.insert("clocks".into(), json!({"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 123}));
    extra.insert("camera".into(), json!({"codec": "video/hevc", "video_size": [1440, 1080], "fps": 30, "bitrate": 20_000_000}));
    extra.insert("video".into(), json!({"encoder": "fake.hevc.encoder", "low_latency": false}));
    hello::phone_hello(stream_id, "test", &(64..=74).collect::<Vec<u8>>(), extra)
}

/// The phone's side of a connection once the `HELLO`s are done: a reading
/// thread that answers each pong with its `CLOCK_DONE`, and this thread
/// streaming 30 frames a second, the IMU every 20 ms, pings and a `STATUS`
/// a second. Hosted it stops when `stop` is set and ends with its `END`;
/// phone-led it stops at the host's `END`.
fn stream(s: TcpStream, mut r: Reader<BufReader<TcpStream>>, w: Writer<TcpStream>, stop: &AtomicBool, phone_led: bool) -> Seen {
    let cam = Arc::new(Camera(Instant::now()));
    let w = Arc::new(Mutex::new(w));
    let seen = Arc::new(Mutex::new(Seen::default()));
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let reader = {
        let (w, seen, cam) = (w.clone(), seen.clone(), cam.clone());
        thread::spawn(move || {
            while let Ok(Some(m)) = r.read() {
                match m {
                    Message::ClockPong(p) => {
                        let t4 = cam.now();
                        let mut w = w.lock().unwrap();
                        let _ = w.send(&Message::ClockDone(done(&p, t4))).map(|_| w.flush());
                    }
                    Message::Result(f) => seen.lock().unwrap().results.push((f.ts_ns, f.floats)),
                    Message::CommandAnswer(a) => seen.lock().unwrap().answers.push(a),
                    Message::HostEnd(_) => seen.lock().unwrap().host_end = true,
                    _ => {}
                }
            }
        })
    };
    let send = |m: Message| {
        let mut w = w.lock().unwrap();
        w.send(&m).is_ok() && w.flush().is_ok()
    };
    send(Message::CodecConfig(CODEC_CONFIG.to_vec()));
    if phone_led {
        send(Message::Config(obj(json!({"camera": {"id": "0"}}))));
        send(Message::Command(obj(json!({"seq": 0, "code": 8, "arg": null}))));
    }
    let t0 = Instant::now();
    let (mut n_frame, mut n_ping, mut n_imu, mut n_status) = (0i64, 0u32, 0u32, 0u32);
    let ping_at = |n: u32| Duration::from_millis(if n < 20 { 25 * n as u64 } else { 475 + 100 * (n as u64 - 19) });
    loop {
        if (!phone_led && stop.load(Ordering::SeqCst)) || (phone_led && seen.lock().unwrap().host_end) {
            break;
        }
        let now = t0.elapsed();
        if now >= ping_at(n_ping) {
            send(Message::ClockPing(ClockPing { seq: n_ping, t1_ns: cam.now() }));
            n_ping += 1;
        }
        if now >= Duration::from_millis(20) * n_imu {
            let newest = cam.now() - IMU_LATE_NS;
            send(Message::Imu((0..8).map(|k| ImuSample { t_ns: newest - (7 - k) * 2_500_000, kind: 1 + (k % 2) as u32, v: [0.0, 0.0, 9.8] }).collect()));
            n_imu += 1;
        }
        if now >= Duration::from_secs(1) * n_status {
            send(Message::Status(obj(json!({"queue_ms": 0, "frames_dropped": 0, "frames_sent": n_frame}))));
            n_status += 1;
        }
        if now >= Duration::from_nanos(33_333_333) * n_frame as u32 {
            let key = n_frame % 30 == 0;
            if n_frame != SKIPPED_FRAME {
                let ts = cam.now() - LATENCY_NS;
                let record = obj(json!({"ts_ns": ts, "frame_number": 1000 + n_frame, "exposure_ns": EXPOSURE_NS, "skew_ns": SKEW_NS, "duration_ns": 33_333_333, "iso": 800}));
                let au = vec![if key { 0x26 } else { 0x02 }; if key { 20_000 } else { 4_000 }];
                let bytes = au.len();
                if send(Message::Frame(Frame { pts_us: ts / 1000, flags: u32::from(key), record, access_unit: au })) {
                    let mut s = seen.lock().unwrap();
                    s.sent_ts.push(ts);
                    s.sent_bytes += bytes;
                    s.key_frames += usize::from(key);
                }
            }
            n_frame += 1;
        }
        thread::sleep(Duration::from_millis(1));
    }
    if phone_led {
        // the host ended: the phone closes
        let _ = s.shutdown(Shutdown::Both);
    } else {
        send(Message::Status(obj(json!({"queue_ms": 0, "frames_dropped": 0, "frames_sent": n_frame}))));
        send(Message::End(obj(json!({"reason": "close"}))));
        let _ = s.shutdown(Shutdown::Write);
    }
    reader.join().unwrap();
    Arc::try_unwrap(seen).unwrap().into_inner().unwrap()
}

/// One HTTP request: its line and its body.
fn request(s: &TcpStream) -> (String, Value) {
    let mut r = BufReader::new(s.try_clone().unwrap());
    let mut first = String::new();
    r.read_line(&mut first).unwrap();
    let mut length = 0;
    loop {
        let mut l = String::new();
        r.read_line(&mut l).unwrap();
        if l.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            length = v.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; length];
    r.read_exact(&mut body).unwrap();
    let line = first.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
    (line, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

fn answer(mut s: &TcpStream, status: u16, v: &Value) {
    let body = v.to_string();
    write!(s, "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
}

/// A phone in hosted mode: `/lock` (a 503 the first time, as an autofocus
/// that did not finish), `/stream/open`, `/stream/close`. Returns once the
/// stream is closed, with what the phone saw.
fn hosted_phone(http: TcpListener) -> Seen {
    let stream_port = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = stream_port.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let mut streaming = None;
    let mut requests = Vec::new();
    let mut locks = 0;
    for s in http.incoming() {
        let s = s.unwrap();
        let (line, body) = request(&s);
        requests.push(line.clone());
        match line.as_str() {
            "POST /lock" => {
                locks += 1;
                assert_eq!(body, json!({"exposure_ns": EXPOSURE_NS}), "the lock's hint is its body, the second time too");
                if locks == 1 {
                    answer(&s, 503, &json!({"error": "autofocus did not finish within 4 s"}));
                } else {
                    answer(&s, 200, &json!({"mode": "locked", "settled": true, "profile": {"exposure_ns": EXPOSURE_NS, "iso": 800}}));
                }
            }
            "POST /stream/open" => {
                assert_eq!(body["bitrate"], 5_000_000, "the stream options go into the body");
                let (listener, stop) = (stream_port.try_clone().unwrap(), stop.clone());
                streaming = Some(thread::spawn(move || {
                    let (c, _) = listener.accept().unwrap();
                    c.set_nodelay(true).unwrap();
                    let mut r = Reader::new(BufReader::new(c.try_clone().unwrap()), Side::Host);
                    let mut w = Writer::new(c.try_clone().unwrap());
                    hello::answer(&mut r, &mut w, &Expect { from: Side::Host, stream_id: Some(ID) }, |_| Ok(phone_hello(ID))).unwrap();
                    stream(c, r, w, &stop, false)
                }));
                answer(&s, 200, &json!({"stream_id": ID, "port": port, "state": "listening", "camera": {"codec": "video/hevc"}}));
            }
            "POST /stream/close" => {
                stop.store(true, Ordering::SeqCst);
                let mut seen = streaming.take().expect("a stream was open").join().unwrap();
                answer(&s, 200, &json!({"stream_id": ID, "state": "closed", "reason": "close", "frames_sent": seen.sent_ts.len()}));
                seen.requests = requests;
                return seen;
            }
            other => answer(&s, 404, &json!({"error": format!("no route {other}")})),
        }
    }
    unreachable!()
}

fn out(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-probe-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn within(v: &Value, lo: f64, hi: f64, what: &str) {
    let x = v.as_f64().unwrap_or_else(|| panic!("{what}: {v}"));
    assert!((lo..=hi).contains(&x), "{what}: {x}, not within {lo}..{hi}");
}

/// The latencies the fake phone made, found through the probe's clock fit.
fn check_numbers(s: &Value, seen: &Seen) {
    let l = &s["latency_ms"];
    within(&l["exposure_to_arrival"]["median"], 50.0, 58.0, "exposure to arrival");
    within(&l["exposure_to_arrival"]["p95"], 50.0, 80.0, "exposure to arrival p95");
    within(&l["after_readout"]["median"], 20.0, 28.0, "after readout");
    within(&s["imu"]["lateness_ms"]["newest"]["median"], 10.0, 18.0, "IMU lateness");
    within(&s["clock"]["min_rtt_us"], 0.0, 5_000.0, "min round trip");
    assert_eq!(s["frames"]["received"], seen.sent_ts.len());
    assert_eq!(s["frames"]["missing"], 1, "frame number {SKIPPED_FRAME} never came");
    assert_eq!(s["frame_bytes"]["median"], 4_000.0);
    assert_eq!(s["key_frame_bytes"]["max"], 20_000.0);
    within(&s["frames"]["fps"], 25.0, 35.0, "fps");
    assert_eq!(s["probe"]["codec_configs"], 1);
}

#[test]
fn hosted_the_probe_opens_the_stream_and_measures_it() {
    let http = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", http.local_addr().unwrap());
    let phone = thread::spawn(move || hosted_phone(http));
    let o = Options { seconds: 2.0, out: out("hosted"), echo_results: true, save_video: true, quiet: true, trial: None, view: None };
    let mut open = Map::new();
    open.insert("bitrate".into(), json!(5_000_000));
    let h = Hosted { url, lock: Some(json!({"exposure_ns": EXPOSURE_NS})), close_first: false, open };
    let s = hosted(&o, &h).unwrap();
    let seen = phone.join().unwrap();
    assert_eq!(seen.requests, ["POST /lock", "POST /lock", "POST /stream/open", "POST /stream/close"], "the lock once more after its 503");
    check_numbers(&s, &seen);
    assert_eq!(s["mode"], "hosted");
    assert_eq!(s["phone_end"], "close");
    assert_eq!(s["connections"], 1);
    assert!(s["lost"].as_array().unwrap().is_empty(), "{}", s["lost"]);
    assert_eq!(s["phone"]["close"]["state"], "closed");
    assert_eq!(s["phone"]["last_status"]["frames_sent"].as_u64().unwrap() as usize, seen.sent_ts.len() + 1, "the skipped frame counts as made");
    // each frame came back as a RESULT of its own time and the film's size
    assert_eq!(s["probe"]["results_sent"], seen.sent_ts.len());
    assert_eq!(seen.results.iter().map(|r| r.0).collect::<Vec<_>>(), seen.sent_ts);
    assert!(seen.results.iter().all(|r| r.1 == [1440.0, 1080.0]));
    // the files
    let frames = std::fs::read_to_string(o.out.join("frames.csv")).unwrap();
    assert_eq!(frames.lines().count(), seen.sent_ts.len() + 1);
    let summary: Value = serde_json::from_str(&std::fs::read_to_string(o.out.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["frames"], s["frames"]);
    for f in ["imu.csv", "clock.jsonl", "status.jsonl", "hello.json"] {
        assert!(o.out.join(f).is_file(), "{f}");
    }
    // the film: the codec configuration before each key frame, then the units
    let video = std::fs::metadata(o.out.join("video.hevc")).unwrap().len() as usize;
    assert_eq!(video, seen.sent_bytes + seen.key_frames * CODEC_CONFIG.len());
    let _ = std::fs::remove_dir_all(&o.out);
}

#[test]
fn phone_led_the_phone_connects_and_its_commands_are_answered() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let o = Options { seconds: 1.5, out: out("serve"), echo_results: false, save_video: false, quiet: true, trial: None, view: None };
    let probe = {
        let o = o.clone();
        thread::spawn(move || serve_on(&o, listener))
    };
    let c = TcpStream::connect(addr).unwrap();
    c.set_nodelay(true).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut r = Reader::new(BufReader::new(c.try_clone().unwrap()), Side::Host);
    let mut w = Writer::new(c.try_clone().unwrap());
    let host = hello::open(&mut r, &mut w, &phone_hello(ID), &Expect { from: Side::Host, stream_id: Some(ID) }).unwrap();
    assert_eq!(host.json.str("app"), Some("easyscanner-probe"));
    assert!(host.json.get("engine").unwrap().is_null(), "a host without an engine");
    let seen = stream(c, r, w, &AtomicBool::new(false), true);
    let s = probe.join().unwrap().unwrap();
    assert!(seen.host_end, "the probe ends the stream with its END");
    check_numbers(&s, &seen);
    assert_eq!(s["mode"], "phone-led");
    assert_eq!((s["probe"]["configs"].as_u64(), s["probe"]["commands"].as_u64()), (Some(1), Some(1)));
    assert_eq!(seen.answers.len(), 1);
    assert_eq!(seen.answers[0].i64("seq"), Some(0));
    assert!(seen.answers[0].str("answer").unwrap().starts_with("refused"));
    assert!(seen.results.is_empty(), "no RESULT without --echo-results");
    let _ = std::fs::remove_dir_all(&o.out);
}
