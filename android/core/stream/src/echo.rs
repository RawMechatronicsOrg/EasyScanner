//! A host without an engine, to check a phone's side of the stream: it
//! takes the `HELLO`s either way, answers every ping, counts what comes, and
//! answers each `FRAME` with a `RESULT` made of the frame's own numbers
//! (header `[n, access unit bytes]`, `n` from 1), with a `POSE` at `[n, 0, 0]`
//! and a `ROOM` of piece `n` with `n` dots, and a `PICTURE` `n` of `n` bytes, the first a key picture, and every third with a
//! `CLOUD` of one dot (`[n, 0, 0]`, level `n % 4`). When the phone accepts
//! `STILL_REQUEST`, it asks for one still after the second frame. The crate's
//! loopback test runs it against a phone in Rust, the example `stream-echo`
//! against the app's Kotlin side.

use std::io::BufReader;
use std::net::{SocketAddr, TcpStream};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::clock::{Exchange, RefClock};
use crate::framing::{Reader, Writer};
use crate::hello::{self, Expect, HandshakeError, Hello};
use crate::life::{self, KeyFrameGate};
use crate::link::{Event, HostLink};
use crate::message::{Cloud, Dot, FrameOut, Json, Message, Picture, Piece, Pose, Room, Side, ty};

/// The types the echo host reads: all of the phone's.
pub const ACCEPTS: [u8; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// What the echo host does beyond answering.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// After this many frames the host ends the stream with its own `END`.
    pub end_after_frames: Option<u64>,
}

/// What came on the connection.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub stream_id: String,
    pub frames: u64,
    pub key_frames: u64,
    pub frame_ts_ns: Vec<i64>,
    pub codec_configs: u64,
    pub imu_samples: u64,
    pub imu_kinds: Vec<u32>,
    pub pings: u64,
    pub clock: Vec<Exchange>,
    pub statuses: u64,
    pub stills: u64,
    pub configs: u64,
    pub commands: u64,
    pub results: u64,
    pub clouds: u64,
    pub poses: u64,
    pub rooms: u64,
    pub pictures: u64,
    /// `RESULT`s and `CLOUD`s a newer one replaced in the queue before they went.
    pub replaced: (u64, u64),
    pub key_frames_asked: u64,
    pub still_requests: u64,
    /// The phone's `END`, its reason.
    pub end: Option<String>,
    /// The host's own `END`.
    pub host_ended: bool,
    /// Why the connection was lost; `None` when it ended on purpose.
    pub lost: Option<String>,
}

impl Summary {
    /// As one JSON object, for a program that runs the example.
    pub fn json(&self) -> Value {
        let fit = crate::clock::fit(&self.clock);
        json!({
            "stream_id": self.stream_id, "frames": self.frames, "key_frames": self.key_frames,
            "frame_ts_ns": self.frame_ts_ns, "codec_configs": self.codec_configs,
            "imu_samples": self.imu_samples, "imu_kinds": self.imu_kinds, "pings": self.pings,
            "clock_done": self.clock.len(),
            "clock": fit.map(|f| json!({"rms_us": f.rms_us, "min_rtt_us": f.min_rtt_us, "used": f.used})),
            "statuses": self.statuses, "stills": self.stills, "configs": self.configs, "commands": self.commands,
            "results": self.results, "clouds": self.clouds, "poses": self.poses, "rooms": self.rooms, "pictures": self.pictures, "replaced": [self.replaced.0, self.replaced.1], "key_frames_asked": self.key_frames_asked,
            "still_requests": self.still_requests, "end": self.end, "host_ended": self.host_ended, "lost": self.lost,
        })
    }
}

/// The host's `HELLO` for `stream_id`.
pub fn hello(stream_id: &str, clock: &RefClock) -> Json {
    hello::host_hello(stream_id, env!("CARGO_PKG_VERSION"), &ACCEPTS, Value::Null, clock.boot, &format!("echo-{stream_id}"), Map::new())
}

/// Phone-led: serves a connection the phone opened; the phone's `HELLO`
/// comes first, and its `stream_id` is echoed.
pub fn serve_accepted(stream: TcpStream, clock: RefClock, options: Options) -> Result<Summary, HandshakeError> {
    stream.set_read_timeout(Some(life::HELLO_WAIT)).map_err(HandshakeError::Io)?;
    let mut r = Reader::new(BufReader::new(stream.try_clone().map_err(HandshakeError::Io)?), Side::Phone);
    let mut w = Writer::new(stream.try_clone().map_err(HandshakeError::Io)?);
    let c = clock.clone();
    let phone = hello::answer(&mut r, &mut w, &Expect { from: Side::Phone, stream_id: None }, |p| Ok(hello(&p.stream_id, &c)))?;
    run(r, &stream, phone, clock, options)
}

/// Hosted: connects to a phone listening at `addr` for `stream_id`; the host's `HELLO` goes first.
pub fn serve_connected(addr: SocketAddr, stream_id: &str, clock: RefClock, options: Options) -> Result<Summary, HandshakeError> {
    let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(HandshakeError::Io)?;
    stream.set_nodelay(true).map_err(HandshakeError::Io)?;
    stream.set_read_timeout(Some(life::HELLO_WAIT)).map_err(HandshakeError::Io)?;
    let mut r = Reader::new(BufReader::new(stream.try_clone().map_err(HandshakeError::Io)?), Side::Phone);
    let mut w = Writer::new(stream.try_clone().map_err(HandshakeError::Io)?);
    let phone = hello::open(&mut r, &mut w, &hello(stream_id, &clock), &Expect { from: Side::Phone, stream_id: Some(stream_id) })?;
    run(r, &stream, phone, clock, options)
}

fn run(r: Reader<BufReader<TcpStream>>, stream: &TcpStream, phone: Hello, clock: RefClock, options: Options) -> Result<Summary, HandshakeError> {
    let summary = Arc::new(Mutex::new(Summary { stream_id: phone.stream_id.clone(), ..Summary::default() }));
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let (end_tx, end_rx) = mpsc::channel::<()>();
    let s = summary.clone();
    let mut gate = KeyFrameGate::default();
    let mut started = false;
    let link = HostLink::start(r, stream, phone.accepts, clock, move |ev, tx| {
        let mut s = s.lock().unwrap_or_else(|e| e.into_inner());
        match ev {
            Event::Message(Message::Frame(f), _) => {
                s.frames += 1;
                let n = s.frames;
                let ts = f.ts_ns().unwrap_or(0);
                s.frame_ts_ns.push(ts);
                if f.is_key() {
                    s.key_frames += 1;
                    started = true;
                } else if !started && gate.ask(std::time::Instant::now()) && tx.send(Message::KeyFrame) {
                    // a connection's video begins with a key frame: ask for one
                    s.key_frames_asked += 1;
                }
                if tx.send(Message::Result(FrameOut { ts_ns: ts, header_len: 2, floats: vec![n as f32, f.access_unit.len() as f32] })) {
                    s.results += 1;
                }
                if n.is_multiple_of(3) && tx.send(Message::Cloud(Cloud { ts_ns: ts, dots: vec![Dot { p: [n as f32, 0.0, 0.0], level: (n % 4) as u8 }] })) {
                    s.clouds += 1;
                }
                if tx.send(Message::Pose(Pose { ts_ns: ts, flags: Pose::KNOWN, room: 5, turn: [1.0, 0.0, 0.0, 0.0], place: [n as f32, 0.0, 0.0], ..Pose::default() })) {
                    s.poses += 1;
                }
                let piece = Piece { number: n as i32, low: [n as f32, 0.0, 0.0], dots: vec![[n as u8; 8]; n as usize] };
                if tx.room_left() > piece.bytes() && tx.send(Message::Room(Room { room: 5, side: 0.25, apart: 0.02, pieces: vec![piece] })) {
                    s.rooms += 1;
                }
                if tx.picture(Picture { flags: if n == 1 { Picture::KEY } else { 0 }, number: n as u32, ts_ns: ts, room: 5, data: vec![n as u8; n as usize], ..Picture::default() }) {
                    s.pictures += 1;
                }
                if n == 2
                    && tx.accepts(ty::STILL_REQUEST)
                    && tx.send(Message::StillRequest(Json::from_value(json!({"id": "p0001", "meta": {"frame": n}})).unwrap()))
                {
                    s.still_requests += 1;
                }
                if options.end_after_frames == Some(n) {
                    let _ = end_tx.send(());
                }
            }
            Event::Message(Message::CodecConfig(_), _) => s.codec_configs += 1,
            Event::Message(Message::Imu(samples), _) => {
                s.imu_samples += samples.len() as u64;
                for x in samples {
                    if !s.imu_kinds.contains(&x.kind) {
                        s.imu_kinds.push(x.kind);
                    }
                }
            }
            Event::Message(Message::ClockDone(d), _) => s.clock.push(Exchange::from(&d)),
            Event::Message(Message::Status(_), _) => s.statuses += 1,
            Event::Message(Message::Still(_), _) => s.stills += 1,
            Event::Message(Message::Config(_), _) => s.configs += 1,
            Event::Message(Message::Command(c), _) => {
                s.commands += 1;
                let answer = json!({"seq": c.get("seq"), "code": c.get("code"), "answer": "refused: the echo host runs no engine"});
                tx.send(Message::CommandAnswer(Json::from_value(answer).unwrap()));
            }
            Event::Message(Message::End(e), _) => s.end = Some(e.str("reason").unwrap_or("").to_owned()),
            Event::Message(_, _) => {}
            Event::Closed(why) => {
                s.lost = why;
                let _ = done_tx.send(());
            }
        }
    })
    .map_err(HandshakeError::Io)?;
    let (pings, replaced) = loop {
        if done_rx.recv_timeout(Duration::from_millis(20)).is_ok() {
            break (link.pings(), link.replaced());
        }
        if end_rx.try_recv().is_ok() {
            summary.lock().unwrap_or_else(|e| e.into_inner()).host_ended = true;
            // nothing is queued after the END, so nothing more is replaced
            let counts = (link.pings(), link.replaced());
            link.end("done");
            let _ = done_rx.recv_timeout(life::CLOSE_WAIT);
            break counts;
        }
    };
    let mut out = summary.lock().unwrap_or_else(|e| e.into_inner()).clone();
    out.pings = pings;
    out.replaced = replaced;
    Ok(out)
}
