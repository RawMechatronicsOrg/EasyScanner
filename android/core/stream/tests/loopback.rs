//! A live stream over the loopback interface: a phone made here, in Rust,
//! with the crate's framing, against the echo host ([`echo`]), both ways of
//! connecting. The phone sends its codec configuration, frames with their
//! records, IMU batches and pings; the host answers each ping, each frame
//! with a `RESULT`, every third with a `CLOUD`, and asks for a still; the
//! phone's `CLOCK_DONE`s give the host a clock fit that must find the offset
//! between the two clocks, which are made to differ by 500 s.

use std::io::BufReader;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use easyscanner_stream::clock::{self, RefClock, done};
use easyscanner_stream::echo::{self, Options, Summary};
use easyscanner_stream::framing::{Reader, Writer};
use easyscanner_stream::hello::{self, Accepts, Expect, Hello};
use easyscanner_stream::link::{HostLink, ROOM_ON_ITS_WAY};
use easyscanner_stream::message::{ClockPing, Frame, ImuSample, Json, Message, Piece, Pose, Room, Side, Still};
use serde_json::{Map, json};

const ID: &str = "0123456789ab";
const FRAMES: u64 = 30;
/// The phone's camera clock runs this far behind the host's reference.
const CAMERA_BEHIND_NS: i64 = 500_000_000_000;

/// The camera clock: its own epoch, 500 s apart from the host's.
struct CameraClock(Instant);

impl CameraClock {
    fn now(&self) -> i64 {
        self.0.elapsed().as_nanos() as i64 - CAMERA_BEHIND_NS
    }
}

#[derive(Default)]
struct Got {
    results: Vec<(i64, Vec<f32>)>,
    clouds: u64,
    poses: u64,
    pieces: Vec<i32>,
    still_requests: Vec<String>,
    host_end: Option<String>,
    pongs: u64,
}

/// The phone, once the `HELLO`s are done: a reading thread that answers
/// every pong with a `CLOCK_DONE` and every `STILL_REQUEST` with a `STILL`,
/// and the main thread sending frames.
fn phone_runs(stream: TcpStream, mut r: Reader<BufReader<TcpStream>>, w: Writer<TcpStream>, host: &Hello, stop_after_host_end: bool) -> Got {
    let cam = Arc::new(CameraClock(Instant::now()));
    let w = Arc::new(Mutex::new(w));
    let got = Arc::new(Mutex::new(Got::default()));
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let reader = {
        let (w, got, cam) = (w.clone(), got.clone(), cam.clone());
        let accepts = host.accepts;
        thread::spawn(move || {
            while let Ok(Some(m)) = r.read() {
                let mut g = got.lock().unwrap();
                match m {
                    Message::ClockPong(p) => {
                        let t4 = cam.now();
                        g.pongs += 1;
                        let _ = w.lock().unwrap().send(&Message::ClockDone(done(&p, t4)));
                    }
                    Message::Result(r) => g.results.push((r.ts_ns, r.floats)),
                    Message::Cloud(_) => g.clouds += 1,
                    Message::Pose(_) => g.poses += 1,
                    Message::Room(r) => g.pieces.extend(r.pieces.iter().map(|p| p.number)),
                    Message::StillRequest(s) => {
                        let id = s.str("id").unwrap().to_owned();
                        g.still_requests.push(id.clone());
                        assert!(accepts.may_send(8), "the host accepts STILL");
                        let meta = Json::from_value(json!({"id": id, "ts_ns": 1, "w": 2, "h": 2, "bytes": 4, "error": null})).unwrap();
                        let _ = w.lock().unwrap().send(&Message::Still(Still { meta, jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9] }));
                    }
                    Message::HostEnd(e) => g.host_end = Some(e.str("reason").unwrap_or("").to_owned()),
                    _ => {}
                }
            }
        })
    };
    let send = |m: Message| {
        let mut w = w.lock().unwrap();
        w.send(&m).unwrap();
        w.flush().unwrap();
    };
    send(Message::CodecConfig(vec![0, 0, 0, 1, 0x40, 0x01, 0x0C]));
    for i in 0..FRAMES {
        if stop_after_host_end && got.lock().unwrap().host_end.is_some() {
            break;
        }
        send(Message::ClockPing(ClockPing { seq: i as u32, t1_ns: cam.now() }));
        let ts = cam.now();
        let record = Json::from_value(json!({"ts_ns": ts, "frame_number": 100 + i})).unwrap();
        let au = vec![0, 0, 0, 1, if i % 10 == 0 { 0x26 } else { 0x02 }, i as u8];
        send(Message::Frame(Frame { pts_us: ts / 1000, flags: u32::from(i % 10 == 0), record, access_unit: au }));
        let t = ts;
        send(Message::Imu((0..4).map(|k| ImuSample { t_ns: t + k, kind: 1 + (k as u32 % 2), v: [k as f32, 0.0, 9.8] }).collect()));
        if i % 10 == 5 {
            send(Message::Status(Json::from_value(json!({"frames_sent": i + 1})).unwrap()));
        }
        thread::sleep(Duration::from_millis(5));
    }
    if !stop_after_host_end {
        // the last pongs and results come back before the END
        thread::sleep(Duration::from_millis(200));
        send(Message::End(Json::from_value(json!({"reason": "user"})).unwrap()));
        stream.shutdown(Shutdown::Write).unwrap();
    } else {
        let until = Instant::now() + Duration::from_secs(3);
        while got.lock().unwrap().host_end.is_none() && Instant::now() < until {
            thread::sleep(Duration::from_millis(10));
        }
        // the host ended: the phone closes
        stream.shutdown(Shutdown::Both).unwrap();
    }
    reader.join().unwrap();
    Arc::try_unwrap(got).ok().unwrap().into_inner().unwrap()
}

fn phone_hello() -> Json {
    let mut extra = Map::new();
    extra.insert("clocks".into(), json!({"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 0}));
    hello::phone_hello(ID, "test", &(64..=76).collect::<Vec<u8>>(), extra)
}

fn check_clock(s: &Summary) {
    let segs = clock::segments(&s.clock);
    assert_eq!(segs.len(), 1, "one reference");
    let f = clock::fit(segs[0]).unwrap();
    // the two clocks were made within a few ms of each other
    assert!((f.offset_ns - CAMERA_BEHIND_NS as f64).abs() < 50e6, "offset {} ns", f.offset_ns);
    assert!(f.min_rtt_us < 50_000.0, "min rtt {} µs", f.min_rtt_us);
}

#[test]
fn phone_led_the_phone_connects_and_speaks_first() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let host = thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        echo::serve_accepted(s, RefClock::new(), Options::default()).unwrap()
    });

    let stream = TcpStream::connect(addr).unwrap();
    stream.set_nodelay(true).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut r = Reader::new(BufReader::new(stream.try_clone().unwrap()), Side::Host);
    let mut w = Writer::new(stream.try_clone().unwrap());
    let h = hello::open(&mut r, &mut w, &phone_hello(), &Expect { from: Side::Host, stream_id: Some(ID) }).unwrap();
    assert_eq!(h.stream_id, ID, "the host echoes the phone's stream");
    let got = phone_runs(stream, r, w, &h, false);
    let s = host.join().unwrap();

    assert_eq!(s.stream_id, ID);
    assert_eq!(s.frames, FRAMES);
    assert_eq!(s.key_frames, 3);
    assert_eq!(s.codec_configs, 1);
    assert_eq!(s.imu_samples, 4 * FRAMES);
    assert_eq!(s.imu_kinds, vec![1, 2]);
    assert_eq!(s.statuses, 3);
    assert_eq!(s.end.as_deref(), Some("user"));
    assert_eq!(s.lost, None, "ended on purpose");
    assert_eq!(s.pings, FRAMES);
    assert_eq!(s.clock.len() as u64, got.pongs, "a CLOCK_DONE for every pong");
    assert_eq!(got.pongs, FRAMES);
    check_clock(&s);

    // every RESULT is a frame's, in order; those not received were replaced by a newer one
    assert_eq!(got.results.len() as u64 + s.replaced.0, FRAMES);
    assert!(!got.results.is_empty());
    let mut last = 0.0;
    for (ts, floats) in &got.results {
        let n = floats[0];
        assert!(n > last, "results in the order of their frames");
        last = n;
        assert_eq!(*ts, s.frame_ts_ns[n as usize - 1], "a RESULT carries its frame's ts_ns");
        assert_eq!(floats[1], 6.0, "the access unit's bytes");
    }
    assert_eq!(got.clouds + s.replaced.1, FRAMES / 3);
    assert!(got.poses > 0 && got.poses <= FRAMES && s.poses == FRAMES);
    assert_eq!(got.pieces, (1..=FRAMES as i32).collect::<Vec<_>>(), "every piece of the room, none twice");
    assert_eq!(got.still_requests, vec!["p0001".to_owned()]);
    assert_eq!(s.stills, 1, "the still the host asked for came");
}

#[test]
fn hosted_the_host_connects_and_speaks_first_and_may_end() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let host = thread::spawn(move || {
        echo::serve_connected(addr, ID, RefClock::new(), Options { end_after_frames: Some(5) }).unwrap()
    });

    let (stream, _) = listener.accept().unwrap();
    stream.set_nodelay(true).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut r = Reader::new(BufReader::new(stream.try_clone().unwrap()), Side::Host);
    let mut w = Writer::new(stream.try_clone().unwrap());
    let h = hello::answer(&mut r, &mut w, &Expect { from: Side::Host, stream_id: Some(ID) }, |_| Ok(phone_hello())).unwrap();
    assert!(h.json.get("engine").unwrap().is_null(), "the echo host runs no engine");
    let got = phone_runs(stream, r, w, &h, true);
    let s = host.join().unwrap();

    assert!(s.host_ended);
    assert_eq!(got.host_end.as_deref(), Some("done"));
    assert!(s.frames >= 5 && s.frames < FRAMES, "the phone stopped at the host's END: {} frames", s.frames);
    assert_eq!(s.lost, None);
    assert_eq!(s.end, None, "the phone sent no END of its own");
}

#[test]
fn a_hosted_phone_refuses_a_host_of_another_stream() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let host = thread::spawn(move || echo::serve_connected(addr, "ffffffffffff", RefClock::new(), Options::default()));
    let (stream, _) = listener.accept().unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut r = Reader::new(BufReader::new(stream.try_clone().unwrap()), Side::Host);
    let mut w = Writer::new(stream.try_clone().unwrap());
    let e = hello::answer(&mut r, &mut w, &Expect { from: Side::Host, stream_id: Some(ID) }, |_| Ok(phone_hello()));
    assert!(matches!(e, Err(hello::HandshakeError::Refusing(_))));
    drop((r, w));
    stream.shutdown(Shutdown::Both).unwrap();
    match host.join().unwrap() {
        Err(hello::HandshakeError::Refused(why)) => assert!(why.contains("another stream"), "{why}"),
        other => panic!("{other:?}"),
    }
}

/// A phone that sends but never reads what it is sent: what waits for it
/// is bounded, and the connection ends as lost.
#[test]
fn a_phone_that_reads_nothing_is_lost() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let phone = TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let (host, _) = l.accept().unwrap();
    let r = Reader::new(BufReader::new(host.try_clone().unwrap()), Side::Phone);
    let closed: Arc<Mutex<Option<Option<String>>>> = Arc::new(Mutex::new(None));
    let c = closed.clone();
    let accepts = easyscanner_stream::hello::Accepts::of(&[71]);
    let link = easyscanner_stream::link::HostLink::start(r, &host, accepts, RefClock::new(), move |ev, _| {
        if let easyscanner_stream::link::Event::Closed(why) = ev {
            *c.lock().unwrap() = Some(why);
        }
    })
    .unwrap();
    // the phone keeps its connection busy with pings, so it is never silent
    let pinging = {
        let phone = phone.try_clone().unwrap();
        thread::spawn(move || {
            let mut w = Writer::new(phone);
            for seq in 0..400 {
                if w.send(&Message::ClockPing(ClockPing { seq, t1_ns: 0 })).and_then(|_| w.flush().map_err(Into::into)).is_err() {
                    return;
                }
                thread::sleep(Duration::from_millis(10));
            }
        })
    };
    let big = Json::from_value(json!({"text": "x".repeat(1 << 20)})).unwrap();
    let tx = link.sender();
    let t = Instant::now();
    while closed.lock().unwrap().is_none() && t.elapsed() < Duration::from_secs(8) {
        tx.send(Message::Messages(big.clone()));
        thread::sleep(Duration::from_millis(5));
    }
    let why = closed.lock().unwrap().clone().expect("the connection ends");
    assert!(why.is_some(), "lost, not ended");
    assert!(t.elapsed() < Duration::from_secs(7), "{:?}: {why:?}", t.elapsed());
    drop(link);
    drop(phone);
    pinging.join().unwrap();
}

/// How much of a room is on its way is bounded by what the phone says it has read, not by what the kernel takes.
#[test]
fn no_more_of_a_room_is_on_its_way_than_a_pose_may_wait_behind() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let phone = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (host, _) = listener.accept().unwrap();
    let r = Reader::new(BufReader::new(host.try_clone().unwrap()), Side::Phone);
    let link = HostLink::start(r, &host, Accepts::of(&[75, 76]), RefClock::new(), |_, _| {}).unwrap();
    let tx = link.sender();
    let mut from_host = Reader::new(BufReader::new(phone.try_clone().unwrap()), Side::Host);
    let mut to_host = Writer::new(phone.try_clone().unwrap());
    phone.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let room = |number| Message::Room(Room { room: 1, side: 0.2, apart: 0.02, pieces: vec![Piece { number, low: [0.0; 3], dots: vec![[7; 8]; 1000] }] });
    let mut n = 0;
    while tx.room_left() > 8036 {
        assert!(tx.send(room(n)));
        n += 1;
    }
    assert_eq!(n, 4, "of 8 kB each");
    // the phone has them all, and has not said so
    for k in 0..n {
        assert!(matches!(from_host.read().unwrap().unwrap(), Message::Room(r) if r.pieces[0].number == k));
    }
    let left = tx.room_left();
    assert!(left < 8036);
    // a pose goes all the same
    assert!(tx.send(Message::Pose(Pose { ts_ns: 5, ..Pose::default() })));
    assert!(matches!(from_host.read().unwrap().unwrap(), Message::Pose(p) if p.ts_ns == 5));
    // what was written before a pong is there once the phone answers that pong
    to_host.send(&Message::ClockPing(ClockPing { seq: 1, t1_ns: 0 })).unwrap();
    to_host.flush().unwrap();
    let Message::ClockPong(p) = from_host.read().unwrap().unwrap() else { panic!() };
    assert_eq!(tx.room_left(), left);
    to_host.send(&Message::ClockDone(done(&p, 1))).unwrap();
    to_host.flush().unwrap();
    let until = Instant::now() + Duration::from_secs(5);
    while tx.room_left() != ROOM_ON_ITS_WAY && Instant::now() < until {
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(tx.room_left(), ROOM_ON_ITS_WAY);
    drop((phone, from_host, to_host));
    link.abort();
    assert_eq!(tx.room_left(), 0, "nothing goes to a phone that is gone");
}
