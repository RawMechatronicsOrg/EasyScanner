//! The live host when things go wrong (docs/STREAM.md): connections that
//! drop and come back, values from a phone that no host should take as
//! they are, more connections than it should serve. A phone here speaks the
//! protocol over real TCP connections but films nothing unless a test needs
//! frames (then FFmpeg's libx264 makes a few, and the test says so and
//! passes without it).

use std::fs;
use std::io::BufReader;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use easyscanner_host::http::{Answer, Request, Server};
use easyscanner_host::live::{self, End, HostedOptions, LiveOptions, Opening, Role, ServeOptions, Stream, StreamSummary};
use easyscanner_host::replay;
use easyscanner_stream::clock::RefClock;
use easyscanner_stream::framing::{Reader, Writer};
use easyscanner_stream::hello::{self, Expect, Hello};
use easyscanner_stream::message::{ClockDone, Json, Message, Side};
use serde_json::{Map, Value, json};

const STREAM_ID: &str = "5f1c2a9e0b7d";

fn root(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-live-faults-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A live host's options for a test: no line a second, no script.
fn options(out: PathBuf) -> LiveOptions {
    let mut o = LiveOptions::new(out);
    o.print = false;
    o.script = Vec::new();
    o
}

fn camera(key_frame_interval_s: Value) -> Value {
    json!({"camera_id": "0", "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us", "video_size": [320, 240],
           "fps": 30, "codec": "video/avc", "key_frame_interval_s": key_frame_interval_s, "chunk_s": null})
}

fn phone_hello_with(stream_id: &str, camera: Value) -> Json {
    let mut extra = Map::new();
    extra.insert("device".into(), json!({"platform": "android", "manufacturer": "synth", "model": "faults", "sdk": 34}));
    extra.insert("clocks".into(), json!({"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 0}));
    extra.insert("camera".into(), camera);
    hello::phone_hello(stream_id, "0.7.0+test", &[64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74], extra)
}

fn phone_hello(stream_id: &str) -> Json {
    phone_hello_with(stream_id, camera(json!(1)))
}

fn checked(j: &Json) -> Hello {
    Hello::check(j, &Expect { from: Side::Phone, stream_id: None }).unwrap()
}

/// A stream made as `serve` makes one, without a connection yet.
fn new_stream(o: &LiveOptions, hello: &Json) -> Arc<Stream> {
    let h = checked(hello);
    let clock = RefClock::new();
    let id = live::new_capture_id(&o.out, &h.stream_id);
    let opening = Opening { hello: h, address: "tcp://127.0.0.1:1".into(), open: None, calibration: None, status_device: None };
    Stream::create(o, Role::PhoneLed, &id, &clock, opening).unwrap()
}

/// A connection over the loopback interface: the phone's end, the host's.
fn pair() -> (TcpStream, TcpStream) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let phone = TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let (host, _) = l.accept().unwrap();
    (phone, host)
}

/// A connection handed to the stream as `serve` hands one after the `HELLO`s; the phone's end.
fn connect(st: &Stream, hello: &Json) -> TcpStream {
    let (phone, host) = pair();
    let r = Reader::new(BufReader::new(host.try_clone().unwrap()), Side::Phone);
    st.attach(r, &host, &checked(hello), "tcp://127.0.0.1:2".into()).unwrap();
    phone
}

fn until(timeout: Duration, mut f: impl FnMut() -> bool) -> bool {
    let t = Instant::now();
    while t.elapsed() < timeout {
        if f() {
            return true;
        }
        thread::sleep(Duration::from_millis(20));
    }
    f()
}

// ── a connection that drops and comes back ──────────────────────────────────

/// The second connection of a stream is its connection: the stream is not
/// given up while it is up, and its end is the host's, not a loss.
#[test]
fn a_stream_that_reconnected_is_connected_and_not_given_up() {
    let mut o = options(root("reconnected"));
    o.give_up = Duration::from_millis(1500);
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let first = connect(&st, &hello);
    assert!(st.is_connected());
    // the Wi-Fi drops: the phone's end is gone without END
    first.shutdown(Shutdown::Both).unwrap();
    assert!(until(Duration::from_secs(3), || !st.is_connected()), "the loss is seen");
    let second = connect(&st, &hello);
    assert!(until(Duration::from_secs(1), || st.is_connected()));
    // past the give-up time, one tick after it
    thread::sleep(o.give_up + Duration::from_millis(1200));
    assert!(st.is_connected(), "the second connection is the stream's");
    assert!(!st.is_done(), "a connected stream is not given up");
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).expect("the stream ends");
    assert_eq!(s.end, Some(End::Host("done".into())), "{s}");
    assert_eq!((s.connections, s.outcome.as_str()), (2, "done"), "{s}");
    let lines = fs::read_to_string(s.capture.join("stream.jsonl")).unwrap();
    let lost: Vec<&str> = lines.lines().filter(|l| l.contains("\"k\":\"lost\"")).collect();
    assert_eq!(lost.len(), 1, "one loss, the first connection's: {lost:?}");
    assert!(!lost[0].contains("took the stream over"), "{lost:?}");
    drop(second);
}

/// A connection that takes the place of one gone silent: the stream stays
/// connected, and the old one is the one lost.
#[test]
fn a_connection_that_takes_over_a_silent_one_is_the_streams() {
    let mut o = options(root("taken-over"));
    o.give_up = Duration::from_millis(1500);
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let _first = connect(&st, &hello);
    // silent for the takeover time (2 s), still open
    assert!(until(Duration::from_secs(4), || st.may_take_over()));
    let _second = connect(&st, &hello);
    thread::sleep(o.give_up + Duration::from_millis(1200));
    assert!(st.is_connected() && !st.is_done());
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).expect("the stream ends");
    assert_eq!((s.connections, s.outcome.as_str()), (2, "done"), "{s}");
    let lines = fs::read_to_string(s.capture.join("stream.jsonl")).unwrap();
    assert_eq!(lines.lines().filter(|l| l.contains("took the stream over")).count(), 1, "{lines}");
}

// ── hosted: the host connects again only while it has no connection ────────

/// A phone in hosted mode whose stream port counts the connections it
/// gets: the first is dropped after a moment, the ones after it stay until
/// the host's `END`.
struct FakePhone {
    server: Server,
    url: String,
    connections: Arc<AtomicU32>,
}

impl FakePhone {
    fn start() -> FakePhone {
        FakePhone::with_id(STREAM_ID)
    }

    /// One whose `/stream/open` answers `stream_id`.
    fn with_id(stream_id: &'static str) -> FakePhone {
        let connections = Arc::new(AtomicU32::new(0));
        let stream_port: Arc<Mutex<Option<u16>>> = Arc::new(Mutex::new(None));
        let (c, sp) = (connections.clone(), stream_port.clone());
        let handler = move |r: &Request| -> Answer {
            match (r.method.as_str(), r.path.as_str()) {
                ("GET", "/status") => Answer::json(
                    200,
                    &json!({"app": "easyscanner", "protocol": "easyscanner.hosted", "protocol_version": 1, "app_version": "0.7.0+test",
                            "state": "ready", "mode": "locked", "camera_id": "0", "device": {"model": "faults"}}),
                ),
                ("GET", "/capabilities") => Answer::json(
                    200,
                    &json!({"camera_id": "0", "record": null, "record_refusal": "a stream only",
                            "stream": {"version": 1, "schema": "easyscanner.stream.v1", "routes": ["POST /stream/open", "POST /stream/close"],
                                       "port": 8081, "video_timebase": "sensor", "imu": {"kinds": [], "max_hz": 0}},
                            "stream_refusal": null}),
                ),
                ("POST", "/stream/open") => {
                    let l = TcpListener::bind("127.0.0.1:0").unwrap();
                    *sp.lock().unwrap() = Some(l.local_addr().unwrap().port());
                    let c = c.clone();
                    thread::spawn(move || {
                        for s in l.incoming().map_while(Result::ok) {
                            let n = c.fetch_add(1, Ordering::SeqCst) + 1;
                            thread::spawn(move || phone_side(s, n));
                        }
                    });
                    let port = sp.lock().unwrap().unwrap();
                    Answer::json(200, &json!({"stream_id": stream_id, "port": port, "state": "listening", "camera": camera(json!(1))}))
                }
                ("POST", "/stream/close") => Answer::json(200, &json!({"stream_id": STREAM_ID, "state": "closed", "reason": "close"})),
                _ => Answer::error(404, "no route"),
            }
        };
        let server = Server::start(TcpListener::bind("127.0.0.1:0").unwrap(), Arc::new(handler)).unwrap();
        FakePhone { url: format!("http://127.0.0.1:{}", server.addr().port()), server, connections }
    }
}

impl Drop for FakePhone {
    fn drop(&mut self) {
        self.server.stop();
    }
}

/// The phone's end of hosted connection `n`: the host's `HELLO` answered;
/// the first dropped after 300 ms, the others read until the host's `END`.
fn phone_side(s: TcpStream, n: u32) {
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut r = Reader::new(BufReader::new(s.try_clone().unwrap()), Side::Host);
    let mut w = Writer::new(s.try_clone().unwrap());
    if hello::answer(&mut r, &mut w, &Expect { from: Side::Host, stream_id: Some(STREAM_ID) }, |_| Ok(phone_hello(STREAM_ID))).is_err() {
        return;
    }
    if n == 1 {
        thread::sleep(Duration::from_millis(300));
        let _ = s.shutdown(Shutdown::Both);
        return;
    }
    while let Ok(Some(m)) = r.read() {
        if matches!(m, Message::HostEnd(_)) {
            let _ = w.send(&Message::End(Json::from_value(json!({"reason": "close"})).unwrap()));
            let _ = w.flush();
            break;
        }
    }
    let _ = s.shutdown(Shutdown::Both);
}

#[test]
fn hosted_the_host_connects_again_once_and_not_while_connected() {
    let fake = FakePhone::start();
    let o = options(root("hosted-again"));
    let ho = HostedOptions { lock: None, open: json!({}), seconds: Some(4.0), stdin: false, control: None, view: None };
    let s = live::live(&fake.url, &o, &ho).unwrap();
    assert_eq!(fake.connections.load(Ordering::SeqCst), 2, "one connection, then one again after the drop: {s}");
    assert_eq!((s.connections, s.outcome.as_str()), (2, "done"), "{s}");
    assert_eq!(s.end, Some(End::Host("done".into())), "{s}");
}

// ── values from a phone that no host takes as they are ──────────────────────

/// A key frame interval the phone's encoder may be given (negative: key
/// frames only at the start, on Android), or none a host can count with:
/// the stream runs and ends as any other.
#[test]
fn a_key_frame_interval_no_host_counts_with_stops_nothing() {
    for (name, v) in [("negative", json!(-100)), ("huge", json!(1e300))] {
        let o = options(root(&format!("key-interval-{name}")));
        let hello = phone_hello_with(STREAM_ID, camera(v.clone()));
        let st = new_stream(&o, &hello);
        let _phone = connect(&st, &hello);
        // two ticks: each cuts the IMU and clock files of a stalled video by this interval
        thread::sleep(Duration::from_millis(2500));
        assert!(!st.is_done(), "{name}: the stream goes on");
        st.end("done");
        let s = st.wait(Duration::from_secs(10)).unwrap_or_else(|| panic!("{name}: the stream never ended"));
        assert_eq!(s.outcome, "done", "{name}: {s}");
    }
}

#[test]
fn a_chunk_length_that_is_no_time_is_refused() {
    for chunk_s in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let mut o = options(root("chunk-s"));
        o.chunk_s = chunk_s;
        let h = checked(&phone_hello(STREAM_ID));
        let opening = Opening { hello: h, address: "tcp://127.0.0.1:1".into(), open: None, calibration: None, status_device: None };
        let r = Stream::create(&o, Role::PhoneLed, "c", &RefClock::new(), opening);
        assert!(r.is_err(), "chunk_s {chunk_s} taken");
    }
    for v in ["0", "-1", "nan", "inf"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
            .args(["serve", "--out", root("chunk-s-cli").to_str().unwrap(), "--bind", "127.0.0.1", "--port", "0"])
            .args(["--chunk-s", v, "--seconds", "0.2", "--no-stdin"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "--chunk-s {v}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

// ── serve: who gets a stream ────────────────────────────────────────────────

/// `serve` on a listener of its own, in a thread; its summaries when it stops.
fn serve(o: LiveOptions, so: ServeOptions) -> (SocketAddr, thread::JoinHandle<Result<Vec<StreamSummary>, String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    (addr, thread::spawn(move || live::serve(listener, &o, &so)))
}

/// A phone's connection with its `HELLO` sent: the host's answer.
fn phone_connects(addr: SocketAddr, hello: &Json) -> (TcpStream, Result<Hello, String>) {
    let s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut r = Reader::new(BufReader::new(s.try_clone().unwrap()), Side::Host);
    let mut w = Writer::new(s.try_clone().unwrap());
    let h = hello::open(&mut r, &mut w, hello, &Expect { from: Side::Host, stream_id: hello.str("stream_id") }).map_err(|e| e.to_string());
    (s, h)
}

fn captures(out: &std::path::Path) -> Vec<PathBuf> {
    fs::read_dir(out).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("capture.json").is_file()).collect()
}

/// Two `HELLO`s of one new stream at once: one stream, one capture; the
/// second connection is refused, as a second one for a stream with a
/// connection is.
#[test]
fn two_hellos_of_one_new_stream_make_one_stream() {
    let out = root("same-stream");
    let (addr, server) = serve(options(out.clone()), ServeOptions { seconds: Some(3.0), ..ServeOptions::default() });
    let go = Arc::new(Barrier::new(2));
    let phones: Vec<_> = (0..2)
        .map(|_| {
            let go = go.clone();
            thread::spawn(move || {
                go.wait();
                phone_connects(addr, &phone_hello(STREAM_ID))
            })
        })
        .collect();
    let answers: Vec<(TcpStream, Result<Hello, String>)> = phones.into_iter().map(|p| p.join().unwrap()).collect();
    let summaries = server.join().unwrap().unwrap();
    assert_eq!(captures(&out).len(), 1, "one capture: {answers:?}");
    assert_eq!(summaries.len(), 1);
    let taken: Vec<&Hello> = answers.iter().filter_map(|(_, h)| h.as_ref().ok()).collect();
    assert_eq!(taken.len(), 1, "{answers:?}");
    let refused = answers.iter().find_map(|(_, h)| h.as_ref().err()).unwrap();
    assert!(refused.contains("not silent"), "{refused}");
}

/// The phone's end, polled: the host closed the connection.
fn closed(s: &TcpStream) -> bool {
    use std::io::Read;
    s.set_nonblocking(true).unwrap();
    let r = (&*s).read(&mut [0u8; 4096]);
    s.set_nonblocking(false).unwrap();
    match r {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => e.kind() != std::io::ErrorKind::WouldBlock,
    }
}

/// `accept` failing (out of file descriptors, say) loses no stream: serve
/// goes on, and its streams are ended and written when it stops.
#[test]
fn serve_goes_on_when_accept_fails_and_ends_its_streams() {
    let out = root("accept-fails");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let failing = Arc::new(AtomicU32::new(0));
    let f = failing.clone();
    let (o, so) = (options(out.clone()), ServeOptions { seconds: Some(5.0), ..ServeOptions::default() });
    let server = thread::spawn(move || {
        live::serve_from(
            || {
                if f.load(Ordering::SeqCst) > 0 {
                    f.fetch_sub(1, Ordering::SeqCst);
                    return Err(std::io::Error::from_raw_os_error(24)); // EMFILE
                }
                listener.accept()
            },
            &o,
            &so,
        )
    });
    let (phone, h) = phone_connects(addr, &phone_hello(STREAM_ID));
    h.unwrap();
    // five failures in a row: serve waits 50, 100, … ms between them
    failing.store(5, Ordering::SeqCst);
    assert!(until(Duration::from_secs(4), || failing.load(Ordering::SeqCst) == 0), "serve asks again");
    // and still takes phones
    let (_other, h) = phone_connects(addr, &phone_hello("0123456789ab"));
    h.unwrap();
    let summaries = server.join().unwrap().expect("serve stops when asked, not when accept fails");
    assert_eq!(summaries.len(), 2);
    for c in captures(&out) {
        assert!(c.join("run.json").is_file(), "{} is finished", c.display());
    }
    drop(phone);
}

/// Connections that wait for their `HELLO` are few: one more is closed at once.
#[test]
fn connections_past_the_cap_of_handshakes_are_closed_at_once() {
    let so = ServeOptions { seconds: Some(3.0), max_handshakes: 4, ..ServeOptions::default() };
    let (addr, server) = serve(options(root("handshakes")), so);
    let idle: Vec<TcpStream> = (0..4).map(|_| TcpStream::connect(addr).unwrap()).collect();
    thread::sleep(Duration::from_millis(200));
    let extra = TcpStream::connect(addr).unwrap();
    assert!(until(Duration::from_millis(600), || closed(&extra)), "the fifth is closed at once");
    assert!(!idle.iter().any(closed), "the four wait for their HELLOs");
    server.join().unwrap().unwrap();
}

/// A `HELLO` sent a byte at a time is cut at its deadline, however often
/// its bytes come.
#[test]
fn a_hello_that_trickles_in_is_cut_at_its_deadline() {
    let so = ServeOptions { seconds: Some(4.0), hello_wait: Duration::from_secs(1), ..ServeOptions::default() };
    let (addr, server) = serve(options(root("trickle")), so);
    let s = TcpStream::connect(addr).unwrap();
    let bytes = easyscanner_stream::framing::encode(&Message::Hello(phone_hello(STREAM_ID))).unwrap();
    let t = Instant::now();
    let mut cut = None;
    for b in bytes.iter().take(bytes.len() - 1) {
        if std::io::Write::write_all(&mut &s, &[*b]).is_err() || closed(&s) {
            cut = Some(t.elapsed());
            break;
        }
        thread::sleep(Duration::from_millis(150));
        if t.elapsed() > Duration::from_secs(3) {
            break;
        }
    }
    let cut = cut.expect("the host closed the connection");
    assert!(cut < Duration::from_millis(1800), "cut after {cut:?}");
    server.join().unwrap().unwrap();
}

/// Streams are few, and few from one address: one more is refused in the host's `HELLO`.
#[test]
fn streams_past_their_caps_are_refused_in_the_hello() {
    let so = ServeOptions { seconds: Some(2.0), max_streams_per_peer: 1, ..ServeOptions::default() };
    let (addr, server) = serve(options(root("per-peer")), so);
    let (_a, h) = phone_connects(addr, &phone_hello(STREAM_ID));
    h.unwrap();
    let (_b, h) = phone_connects(addr, &phone_hello("0123456789ab"));
    assert!(h.unwrap_err().contains("from one address"));
    assert_eq!(server.join().unwrap().unwrap().len(), 1);

    let so = ServeOptions { seconds: Some(2.0), max_streams: 1, ..ServeOptions::default() };
    let (addr, server) = serve(options(root("streams")), so);
    let (_a, h) = phone_connects(addr, &phone_hello(STREAM_ID));
    h.unwrap();
    let (_b, h) = phone_connects(addr, &phone_hello("0123456789ab"));
    assert!(h.unwrap_err().contains("streams at once"));
    assert_eq!(server.join().unwrap().unwrap().len(), 1);
}

/// Many at once: phones that stream and end, and connections that never
/// say a `HELLO` (garbage, nothing, closed at once). Every phone's stream
/// is written; the others leave nothing.
#[test]
fn serve_takes_many_connections_at_once() {
    let out = root("stress");
    let so = ServeOptions { seconds: Some(5.0), max_streams_per_peer: 8, max_handshakes: 64, hello_wait: Duration::from_secs(1), ..ServeOptions::default() };
    let (addr, server) = serve(options(out.clone()), so);
    let mut threads = Vec::new();
    for i in 0..6u32 {
        threads.push(thread::spawn(move || {
            let id = format!("{:012x}", 0xa000 + i);
            let (s, h) = phone_connects(addr, &phone_hello(&id));
            h.unwrap();
            let mut w = Writer::new(s.try_clone().unwrap());
            for k in 0..5 {
                let st = json!({"frames_encoded": k, "queue_ms": 0});
                w.send(&Message::Status(Json::from_value(st).unwrap())).unwrap();
                w.flush().unwrap();
                thread::sleep(Duration::from_millis(50));
            }
            w.send(&Message::End(Json::from_value(json!({"reason": "the user stopped"})).unwrap())).unwrap();
            w.flush().unwrap();
            let _ = s.shutdown(Shutdown::Write);
            // the host closes its side
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let _ = std::io::copy(&mut &s, &mut std::io::sink());
        }));
    }
    for i in 0..30u32 {
        threads.push(thread::spawn(move || {
            let Ok(s) = TcpStream::connect(addr) else { return };
            match i % 3 {
                0 => {
                    let _ = std::io::Write::write_all(&mut &s, &[0xff; 64]);
                }
                1 => thread::sleep(Duration::from_millis(1500)),
                _ => {}
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    let summaries = server.join().unwrap().unwrap();
    assert_eq!(summaries.len(), 6, "{summaries:?}");
    assert!(summaries.iter().all(|s| s.outcome == "done" && s.end == Some(End::Phone("the user stopped".into()))), "{summaries:?}");
    let caps = captures(&out);
    assert_eq!(caps.len(), 6);
    assert!(caps.iter().all(|c| c.join("run.json").is_file()));
}

// ── what waits for the host is bounded ──────────────────────────────────────

fn frame(ts_ns: i64, key: bool) -> Message {
    let record = Json::from_value(json!({"ts_ns": ts_ns})).unwrap();
    Message::Frame(easyscanner_stream::message::Frame { pts_us: ts_ns / 1000, flags: u32::from(key), record, access_unit: vec![0, 0, 0, 1, 0x65, 0x88, 0x84] })
}

/// Video the ingest cannot take now is dropped down to a key frame, which
/// the host asks for; it never waits without bound.
#[test]
fn video_past_what_may_wait_is_dropped_and_a_key_frame_asked() {
    let mut o = options(root("frames-behind"));
    o.max_queued_frames = 0;
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    for i in 0..5 {
        w.send(&frame(1_000_000_000 + i * 33_000_000, i == 0)).unwrap();
    }
    w.flush().unwrap();
    // the host's KEY_FRAME comes back
    phone.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let mut r = Reader::new(BufReader::new(phone.try_clone().unwrap()), Side::Host);
    let mut asked = false;
    while let Ok(Some(m)) = r.read() {
        if matches!(m, Message::KeyFrame) {
            asked = true;
            break;
        }
    }
    assert!(asked, "a KEY_FRAME");
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    assert_eq!((s.frames_dropped, s.frames_received), (5, 0), "{s}");
}

/// What is never dropped and does not fit ends the connection, as lost.
#[test]
fn messages_past_what_may_wait_end_the_connection() {
    let mut o = options(root("bytes-behind"));
    o.max_queued_bytes = 4096;
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    let meta = Json::from_value(json!({"id": "p0001", "ts_ns": 1, "error": null})).unwrap();
    w.send(&Message::Still(easyscanner_stream::message::Still { meta, jpeg: vec![0xff; 16384] })).unwrap();
    w.flush().unwrap();
    assert!(until(Duration::from_secs(3), || !st.is_connected()), "the connection is cut");
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    let lines = fs::read_to_string(s.capture.join("stream.jsonl")).unwrap();
    assert!(lines.contains("the host fell behind"), "{lines}");
}

/// A connection can be over before the stream has been handed it: the
/// reason it ended is logged all the same.
#[test]
fn a_connection_over_before_it_was_handed_on_says_why() {
    let o = options(root("over-at-once"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    // which comes first is the threads' luck: often enough, the end does
    for _ in 0..40 {
        let (phone, host) = pair();
        drop(phone);
        let r = Reader::new(BufReader::new(host.try_clone().unwrap()), Side::Phone);
        st.attach(r, &host, &checked(&hello), "tcp://127.0.0.1:2".into()).unwrap();
        assert!(until(Duration::from_secs(3), || !st.is_connected()), "the connection is lost");
    }
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    let lines = fs::read_to_string(s.capture.join("stream.jsonl")).unwrap();
    let lost: Vec<&str> = lines.lines().filter(|l| l.contains(r#""k":"lost""#)).collect();
    assert_eq!(lost.len(), 40, "{lines}");
    assert!(lost.iter().all(|l| l.contains("the phone closed the connection without END")), "{lost:#?}");
}

// ── what a phone may make the host write ────────────────────────────────────

/// The phone's end of a connection, reading on a thread of its own: the
/// `COMMAND_ANSWER`s it got.
fn answers_of(phone: &TcpStream) -> Arc<Mutex<Vec<Value>>> {
    let got = Arc::new(Mutex::new(Vec::new()));
    let g = got.clone();
    let mut r = Reader::new(BufReader::new(phone.try_clone().unwrap()), Side::Host);
    thread::spawn(move || {
        while let Ok(Some(m)) = r.read() {
            if let Message::CommandAnswer(a) = m {
                g.lock().unwrap().push(Value::Object(a.object().clone()));
            }
        }
    });
    got
}

/// A still no request of the host's asked for is neither written nor given to the engine.
#[test]
fn a_still_nobody_asked_for_is_not_written() {
    let o = options(root("unasked-still"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    let meta = Json::from_value(json!({"id": "p9999", "ts_ns": 1, "w": 8, "h": 8, "error": null})).unwrap();
    w.send(&Message::Still(easyscanner_stream::message::Still { meta, jpeg: vec![0xff, 0xd8, 0xff, 0xd9] })).unwrap();
    w.flush().unwrap();
    thread::sleep(Duration::from_millis(500));
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    assert_eq!(s.stills, 0, "{s}");
    assert!(!s.capture.join("stills.jsonl").exists());
    assert!(s.notes.iter().any(|n| n.contains("p9999")), "{s}");
}

/// A phone's commands make at most so many exports and photo sessions.
#[test]
fn exports_and_sessions_are_counted() {
    let o = options(root("exports"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let answers = answers_of(&phone);
    let mut w = Writer::new(phone.try_clone().unwrap());
    let mut seq = 0;
    let mut command = |code: i32, arg: String| {
        w.send(&Message::Command(Json::from_value(json!({"seq": seq, "code": code, "arg": arg})).unwrap())).unwrap();
        w.flush().unwrap();
        seq += 1;
    };
    for _ in 0..66 {
        command(easyscanner_engine::cmd::EXPORT_PLY, "/sdcard/x.ply".into());
    }
    for i in 0..66 {
        let s = json!({"dir": format!("/sdcard/sessions/s{i}"), "session_id": format!("s{i}"), "started_utc": "2026-12-21T12:00:00Z", "photos": false, "fresh": true});
        command(easyscanner_engine::cmd::PHOTOS_START, s.to_string());
    }
    assert!(until(Duration::from_secs(20), || answers.lock().unwrap().len() == 132), "{} answers", answers.lock().unwrap().len());
    let a = answers.lock().unwrap().clone();
    let refused = |range: std::ops::Range<usize>| a[range].iter().filter(|a| a["answer"].as_str().unwrap().starts_with("refused")).count();
    assert_eq!(refused(0..64), 0, "{:?}", &a[..3]);
    assert_eq!(refused(64..66), 2, "{:?}", &a[64..66]);
    assert_eq!(refused(130..132), 2, "{:?}", &a[130..132]);
    st.end("done");
    st.wait(Duration::from_secs(10)).unwrap();
}

/// A disk without the room the host keeps free ends the stream at the
/// first chunk, failed and saying why, rather than filling the disk.
#[test]
fn a_full_disk_ends_the_stream() {
    let mut o = options(root("disk-full"));
    o.min_free_bytes = u64::MAX;
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    // a key frame with its parameter sets: the first chunk begins with it
    let au = [&[0, 0, 0, 1, 0x67, 0x64, 0x00, 0x28, 0xac][..], &[0, 0, 0, 1, 0x68, 0xee, 0x3c, 0x80], &[0, 0, 0, 1, 0x65, 0x88, 0x84]].concat();
    let record = Json::from_value(json!({"ts_ns": 1_000_000_000})).unwrap();
    w.send(&Message::Frame(easyscanner_stream::message::Frame { pts_us: 1_000_000, flags: 1, record, access_unit: au })).unwrap();
    w.flush().unwrap();
    let s = st.wait(Duration::from_secs(10)).expect("the stream ends by itself");
    assert_eq!(s.outcome, "failed", "{s}");
    assert!(s.end.as_ref().is_some_and(|e| matches!(e, End::Host(r) if r.contains("MiB free"))), "{s}");
}

// ── who may connect, and what is decoded ────────────────────────────────────

/// A phone outside the networks allowed is closed before its `HELLO`.
#[test]
fn a_phone_from_outside_the_networks_allowed_is_closed() {
    let allow = vec![easyscanner_host::net::Net::parse("10.0.0.0/8").unwrap()];
    let so = ServeOptions { seconds: Some(2.0), allow, ..ServeOptions::default() };
    let out = root("not-allowed");
    let (addr, server) = serve(options(out.clone()), so);
    let (_s, h) = phone_connects(addr, &phone_hello(STREAM_ID));
    assert!(h.is_err(), "taken from 127.0.0.1");
    assert!(server.join().unwrap().unwrap().is_empty());
    assert!(captures(&out).is_empty());
}

/// An SPS that says pictures larger than any phone films: nothing is decoded.
#[test]
fn pictures_too_large_are_not_decoded() {
    let o = options(root("too-large"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    // Baseline, 1024 x 1024 macroblocks: 16384 x 16384
    let sps = [0x67, 0x42, 0x00, 0x33, 0xda, 0x00, 0x10, 0x00, 0x00, 0x80, 0x19];
    let au = [&[0, 0, 0, 1][..], &sps, &[0, 0, 0, 1, 0x68, 0xce, 0x38, 0x80], &[0, 0, 0, 1, 0x65, 0x88, 0x84]].concat();
    let record = Json::from_value(json!({"ts_ns": 1_000_000_000})).unwrap();
    w.send(&Message::Frame(easyscanner_stream::message::Frame { pts_us: 1_000_000, flags: 1, record, access_unit: au })).unwrap();
    w.flush().unwrap();
    thread::sleep(Duration::from_millis(500));
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    assert!(s.notes.iter().any(|n| n.contains("16384x16384: too large")), "{s}");
    assert_eq!(s.frames_decoded, 0);
}

/// `serve --allow`: a phone of another network is closed at once.
#[test]
fn serve_takes_phones_of_the_networks_it_is_told_only() {
    use std::io::BufRead;
    let out = root("allow-cli");
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
        .args(["serve", "--out", out.to_str().unwrap(), "--bind", "127.0.0.1", "--port", "0", "--allow", "10.0.0.0/8"])
        .args(["--seconds", "2", "--no-stdin", "--quiet"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut first = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut first).unwrap();
    let port: u16 = first.trim().strip_prefix("listening ").unwrap().parse().unwrap();
    let (_s, h) = phone_connects(SocketAddr::from(([127, 0, 0, 1], port)), &phone_hello(STREAM_ID));
    assert!(h.is_err(), "a phone of 127.0.0.1 taken");
    let o = child.wait_with_output().unwrap();
    assert!(String::from_utf8_lossy(&o.stderr).contains("phones from 10.0.0.0/8"), "{}", String::from_utf8_lossy(&o.stderr));
}

// ── smaller things ──────────────────────────────────────────────────────────

/// A connection that only pings (the camera paused) is not silent: no
/// other connection takes its stream.
#[test]
fn a_connection_that_only_pings_is_not_silent() {
    let o = options(root("pings"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    for seq in 0..30 {
        w.send(&Message::ClockPing(easyscanner_stream::message::ClockPing { seq, t1_ns: 0 })).unwrap();
        w.flush().unwrap();
        thread::sleep(Duration::from_millis(100));
    }
    assert!(!st.may_take_over(), "pinged 3 s long, and taken as silent");
    st.end("done");
    st.wait(Duration::from_secs(10)).unwrap();
}

/// A hosted phone whose `/stream/open` gives a stream_id that is none is
/// refused, its stream closed, without a panic.
#[test]
fn hosted_a_stream_id_that_is_none_is_refused() {
    let fake = FakePhone::with_id("ünïcödé-strèam");
    let o = options(root("bad-id"));
    let ho = HostedOptions { lock: None, open: json!({}), seconds: Some(1.0), stdin: false, control: None, view: None };
    let e = live::live(&fake.url, &o, &ho).unwrap_err();
    assert!(e.contains("12 lower-case hex digits"), "{e}");
    assert_eq!(fake.connections.load(Ordering::SeqCst), 0);
}

#[test]
fn serve_refuses_a_configuration_of_its_own() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
        .args(["serve", "--out", root("serve-config").to_str().unwrap(), "--config", "x.json", "--no-stdin"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--config is live's"));
}

/// A `CODEC_CONFIG` of an SPS alone keeps the PPS that came before: a key
/// frame without its parameter sets is still written.
#[test]
fn a_codec_config_of_one_kind_keeps_the_others() {
    let o = options(root("params"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    let (sps, pps) = (vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e, 0xda], vec![0, 0, 0, 1, 0x68, 0xce, 0x38, 0x80]);
    w.send(&Message::CodecConfig([sps.clone(), pps].concat())).unwrap();
    w.send(&Message::CodecConfig(sps)).unwrap();
    let record = Json::from_value(json!({"ts_ns": 1_000_000_000})).unwrap();
    w.send(&Message::Frame(easyscanner_stream::message::Frame { pts_us: 1_000_000, flags: 1, record, access_unit: vec![0, 0, 0, 1, 0x65, 0x88, 0x84] })).unwrap();
    w.flush().unwrap();
    thread::sleep(Duration::from_millis(500));
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    assert_eq!(s.frames_written, 1, "{s}");
}

/// A note for every frame is a note once, with its count: `run.json` does
/// not grow with the stream.
#[test]
fn a_note_of_every_frame_is_said_once_and_counted() {
    let o = options(root("notes"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    for i in 0..50i64 {
        let record = Json::from_value(json!({"ts_ns": 1_000_000_000 + i * 33_000_000})).unwrap();
        let sei = vec![0, 0, 0, 1, 0x06, 0x05, 0x01, 0x00, 0x80];
        w.send(&Message::Frame(easyscanner_stream::message::Frame { pts_us: 0, flags: 0, record, access_unit: sei })).unwrap();
    }
    w.flush().unwrap();
    thread::sleep(Duration::from_millis(500));
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    let said: Vec<&String> = s.notes.iter().filter(|n| n.contains("holds no slice")).collect();
    assert_eq!(said.len(), 1, "{said:?}");
    // each FRAME the ingest took (a burst may pass what waits for it)
    assert!(s.frames_received > 1 && said[0].ends_with(&format!("({} times)", s.frames_received)), "{said:?} {s}");
}

// ── the clock ───────────────────────────────────────────────────────────────

/// A stream's clock fit in its `run.json` is its replay's: one fit, the
/// same exchanges, the same outliers left out (R5 of docs/SENSOR_HEAD.md).
/// Here every exchange of the fifth second waited 9 ms on the way out,
/// which would put the offset 4 ms off there if the fit kept it.
#[test]
fn a_streams_clock_fit_is_its_replays() {
    let o = options(root("clock-fit"));
    let hello = phone_hello(STREAM_ID);
    let st = new_stream(&o, &hello);
    let phone = connect(&st, &hello);
    let mut w = Writer::new(phone.try_clone().unwrap());
    // the reference 3 s ahead of the camera and 40 ppm fast; 1 ms each way, the host's own 0.1 ms between
    let reference_us = |t_ns: i64| ((3e9 + t_ns as f64 * (1.0 + 40e-6)) / 1e3).round() as i64;
    for i in 0..100i64 {
        let t1_ns = 1_000_000_000 + i * 100_000_000;
        let out = if (40..50).contains(&i) { 9_000_000 } else { 1_000_000 };
        let t2_us = reference_us(t1_ns + out);
        let t4_ns = t1_ns + out + 100_000 + 1_000_000;
        w.send(&Message::ClockDone(ClockDone { seq: i as u32, t1_ns, t2_us, t3_us: t2_us + 100, t4_ns, boot: 7 })).unwrap();
    }
    w.flush().unwrap();
    thread::sleep(Duration::from_millis(500));
    st.end("done");
    let s = st.wait(Duration::from_secs(10)).unwrap();
    assert_eq!(s.clock_exchanges, 100, "{s}");
    let live = s.clock.expect("the live run's fit");
    assert_eq!((live.exchanges, live.used, live.min_rtt_us), (100, 9, 2000.0), "the waiting second is left out: {live:?}");
    assert!(live.rms_us < 1.0 && (live.drift - 40e-6).abs() < 1e-7, "{live:?}");
    let run: Value = serde_json::from_str(&fs::read_to_string(s.capture.join("run.json")).unwrap()).unwrap();
    assert_eq!(run["stream"]["clock"], json!({"rms_us": live.rms_us.round(), "min_rtt_us": live.min_rtt_us.round()}));

    // the replay fits the exchanges its clock files hold: the live run's fit, to the bit
    let o = replay::Options {
        capture: s.capture.clone(),
        out: root("clock-fit-replay"),
        source: replay::Source::Auto,
        config: None,
        script: Vec::new(),
        force: false,
        sidecar_meta: false,
        adjust: Default::default(),
        boardless: None,
        pace: false,
        view: None,
        flash: false,
    };
    let r = replay::run(&o).unwrap();
    assert_eq!(r.clock, [live], "{}", r.capture);
    assert!(r.capture.contains("clock: 100 exchanges, 9 used, min round trip 2000 µs, rms 0 µs"), "{}", r.capture);
}
