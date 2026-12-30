//! A phone in hosted mode that streams (docs/STREAM.md), as many side by side
//! as a test wants: each with a camera of its own pace, phase and clock, that
//! can lose its connection for a while, end by itself, or refuse to open. And
//! a strobe board that answers and keeps what it was asked.
//!
//! The film is the engine's synthetic board from some known poses, encoded
//! once by FFmpeg's libx264 and played round and round; or one pose that is
//! brighter in the rows the board's flash reached ([`Still`]). The cameras'
//! clocks and the board's are all functions of [`Instant`], so that a test can
//! hold each frame against each flash.

use std::io::{BufReader, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use easyscanner_engine::synth::{H, Renderer, W, truth_k, truth_plane, viewpoints};
use easyscanner_host::annexb::{self, Codec};
use easyscanner_host::http::{Answer, Client, Request, Server};
use easyscanner_stream::clock::done;
use easyscanner_stream::framing::{Reader, Writer};
use easyscanner_stream::hello::{self, Expect};
use easyscanner_stream::message::{ClockPing, Frame, ImuSample, Json, Message, Side};
use scan_algo::geom::Pose;
use serde_json::{Map, Value, json};

/// From the end of a frame's exposure to its `FRAME` on the wire.
const PIPELINE_NS: i64 = 15_000_000;
/// A key frame every so many frames of the film, which has a whole number of such stretches.
const GOP: usize = 15;
const FRAMES: usize = 3 * GOP;

struct Unit {
    au: Vec<u8>,
    key: bool,
}

struct Film {
    units: Vec<Unit>,
    config: Vec<u8>,
}

/// The poses the film shows, frame after frame.
pub fn poses() -> Vec<Pose> {
    viewpoints(FRAMES)
}

fn film() -> &'static Film {
    static FILM: OnceLock<Film> = OnceLock::new();
    FILM.get_or_init(|| {
        let mut c = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{H}"), "-r", "15", "-i", "-"])
            .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"])
            .args(["-c:v", "libx264", "-preset", "veryfast", "-b:v", "10M", "-maxrate", "14M", "-bufsize", "20M", "-bf", "0", "-g", &GOP.to_string()])
            .args(["-x264-params", "aud=1:scenecut=0"])
            .args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-f", "h264", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = c.stdin.take().unwrap();
        let feeder = thread::spawn(move || {
            let (r, k) = (Renderer::new(), truth_k());
            for p in poses() {
                stdin.write_all(&r.render_rgb(&k, &p, Some(truth_plane()))).unwrap();
            }
        });
        let mut es = Vec::new();
        std::io::Read::read_to_end(c.stdout.as_mut().unwrap(), &mut es).unwrap();
        feeder.join().unwrap();
        assert!(c.wait().unwrap().success());
        let (mut units, mut config): (Vec<Vec<u8>>, Vec<u8>) = Default::default();
        for nal in annexb::nals(&es) {
            let t = Codec::Avc.nal_type(nal);
            if t == 9 {
                units.push(Vec::new());
                continue;
            }
            if matches!(t, 7 | 8) && units.len() == 1 {
                config.extend_from_slice(&[0, 0, 0, 1]);
                config.extend_from_slice(nal);
            }
            let u = units.last_mut().unwrap();
            u.extend_from_slice(&[0, 0, 0, 1]);
            u.extend_from_slice(nal);
        }
        assert_eq!(units.len(), FRAMES);
        let units = units.into_iter().map(|au| Unit { key: annexb::nals(&au).iter().any(|n| Codec::Avc.nal_type(n) == 5), au }).collect::<Vec<_>>();
        assert!(units.iter().enumerate().all(|(i, u)| u.key == (i % GOP == 0)));
        Film { units, config }
    })
}

/// Rows in a slice of a [`Still`]'s pictures.
const SLICE: usize = 16;

/// One place seen by the room's light alone and by the flash, each picture encoded in slices that stand by themselves: one whose
/// upper rows the flash reached and whose lower ones it did not is put together of the slices of both.
struct Still {
    config: Vec<u8>,
    /// Dark or lit, for even and odd frames (two key pictures in a row differ in their number), the slices from above.
    slices: [[Vec<Vec<u8>>; 2]; 2],
}

impl Still {
    fn new(pose: &Pose) -> Still {
        let lit = Renderer::new().render_rgb(&truth_k(), pose, None);
        let dark: Vec<u8> = lit.iter().map(|v| (*v as f32 * 0.35) as u8).collect();
        let mut c = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{H}"), "-r", "15", "-i", "-"])
            .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-qp", "22", "-bf", "0", "-g", "1"])
            .args(["-x264-params", &format!("aud=1:keyint=1:slices={}:no-deblock=1:threads=1", H / SLICE)])
            .args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-f", "h264", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = c.stdin.take().unwrap();
        let feeder = thread::spawn(move || [&dark, &dark, &lit, &lit].iter().for_each(|p| stdin.write_all(p).unwrap()));
        let mut es = Vec::new();
        std::io::Read::read_to_end(c.stdout.as_mut().unwrap(), &mut es).unwrap();
        feeder.join().unwrap();
        assert!(c.wait().unwrap().success());
        let mut s = Still { config: Vec::new(), slices: Default::default() };
        let mut frame = 0;
        for nal in annexb::nals(&es) {
            let bytes = [&[0, 0, 0, 1], nal].concat();
            match Codec::Avc.nal_type(nal) {
                9 => frame += 1,
                7 | 8 if frame == 1 => s.config.extend(bytes),
                5 => s.slices[(frame - 1) / 2][(frame - 1) % 2].push(bytes),
                _ => {}
            }
        }
        assert!(s.slices.iter().flatten().all(|p| p.len() == H / SLICE), "{:?}", s.slices.iter().flatten().map(Vec::len).collect::<Vec<_>>());
        s
    }

    /// Frame `i`, its rows lit where `lit` says so.
    fn picture(&self, i: i64, lit: impl Fn(f64) -> bool) -> Vec<u8> {
        let of = |y: usize| &self.slices[usize::from(lit((y * SLICE + SLICE / 2) as f64))][i as usize % 2][y];
        std::iter::once(&self.config).chain((0..H / SLICE).map(of)).flatten().copied().collect()
    }
}

/// FFmpeg is there, and the film is made before any phone answers a host.
pub fn ready() -> bool {
    let ok = easyscanner_host::film::ffmpeg_available()
        && Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("libx264"));
    if !ok {
        eprintln!("SKIPPED: needs ffmpeg and ffprobe with libx264 on the PATH");
        return false;
    }
    film();
    true
}

/// What sets one phone apart from another, and what becomes of it.
#[derive(Clone, Debug)]
pub struct Camera {
    pub number: i64,
    pub readout_ns: i64,
    /// Its first frame is this much of a period later than it would be.
    pub phase: f64,
    /// How much faster its clock runs than the machine's, and how much longer its frames are than asked for, ppm.
    pub drift_ppm: f64,
    pub slower_ppm: f64,
    /// It has no connection from so many seconds of the stream until so many.
    pub away: Option<(f64, f64)>,
    /// It ends the stream then, for this reason.
    pub ends: Option<(f64, &'static str)>,
    /// `/stream/open` is refused, for this reason.
    pub refuses: Option<&'static str>,
    /// It looks at one place from here, and its pictures show the flashes of this board.
    pub looks: Option<(Pose, Arc<Lamp>)>,
}

impl Camera {
    pub fn new(number: i64) -> Camera {
        Camera { number, readout_ns: 20_000_000, phase: 0.0, drift_ppm: 0.0, slower_ppm: 0.0, away: None, ends: None, refuses: None, looks: None }
    }
}

/// A camera's clock: a phone up for some days.
#[derive(Clone, Copy, Debug)]
pub struct CamClock {
    pub start: Instant,
    pub at_start: i64,
    pub rate: f64,
}

impl CamClock {
    pub fn now(&self) -> i64 {
        self.at_start + (self.start.elapsed().as_nanos() as f64 * self.rate) as i64
    }

    /// What the camera's clock shows `us` after `since`, ns.
    fn at(&self, since: Instant, us: f64) -> f64 {
        self.at_start as f64 + (us * 1000.0 - self.us_after(since, self.at_start) * 1000.0) * self.rate
    }

    /// How long after `since` the camera's clock shows `ns`, us.
    pub fn us_after(&self, since: Instant, ns: i64) -> f64 {
        let own = (ns - self.at_start) as f64 / self.rate / 1000.0;
        own - since.saturating_duration_since(self.start).as_nanos() as f64 / 1000.0 + self.start.saturating_duration_since(since).as_nanos() as f64 / 1000.0
    }
}

#[derive(Default)]
pub struct Got {
    pub sent: Vec<i64>,
    pub results: Vec<(i64, Vec<f32>)>,
    pub clouds: usize,
    pub host_end: Option<String>,
    pub connections: usize,
}

#[derive(Default)]
struct State {
    locked: bool,
    opened: Vec<Value>,
    phone: Option<thread::JoinHandle<()>>,
    closes: u32,
}

pub struct Streamer {
    server: Server,
    pub url: String,
    pub clock: CamClock,
    pub camera: Camera,
    state: Arc<Mutex<State>>,
    got: Arc<Mutex<Got>>,
}

fn send(w: &Mutex<Writer<TcpStream>>, m: &Message) -> bool {
    let mut w = w.lock().unwrap();
    w.send(m).is_ok() && w.flush().is_ok()
}

fn stream_id(number: i64) -> String {
    format!("5f1c2a9e0b{number:02x}")
}

fn camera_block(body: &Value) -> Value {
    json!({"camera_id": "0", "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us", "active_array": [W, H], "video_size": [W, H],
           "fps": body["fps"], "codec": "video/avc", "bitrate": 10000000, "bitrate_mode": "vbr", "key_frame_interval_s": 1, "chunk_s": null,
           "sensor_orientation": 90, "exposure_ns": body["exposure_ns"], "iso": body["iso"], "focus_diopters": null, "ois": false, "zoom": 1.0,
           "intrinsics": null, "video_color": {"range": "limited", "standard": "bt709"}})
}

fn phone_hello(number: i64, body: &Value) -> Json {
    let mut extra = Map::new();
    extra.insert("device".into(), json!({"platform": "android", "manufacturer": "synth", "model": "streamer", "sdk": 34, "phone_number": number}));
    extra.insert("clocks".into(), json!({"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 1_234_567_890_123i64}));
    extra.insert("camera".into(), camera_block(body));
    extra.insert(
        "imu".into(),
        json!({"schema": "easyscanner.imu.v1", "clock": "boottime", "requested_hz": 200, "camera_timestamp_source": "realtime",
               "boot_minus_mono_ns": 1_234_567_890_123i64, "sensors": [{"kind": 1, "name": "gyro"}, {"kind": 2, "name": "accel"}]}),
    );
    extra.insert("engine_camera".into(), json!({"id": "0", "timestamp_source": "realtime"}));
    hello::phone_hello(&stream_id(number), "0.7.0+test", &[64, 65, 66, 67, 68, 69, 70, 71, 73, 74], extra)
}

/// A connection of the phone's, both `HELLO`s done: pings go out and are answered, and what the host sends is noted.
struct Conn {
    stream: TcpStream,
    w: Arc<Mutex<Writer<TcpStream>>>,
    over: Arc<AtomicBool>,
    threads: Vec<thread::JoinHandle<()>>,
}

impl Conn {
    fn accept(l: &TcpListener, number: i64, config: &[u8], body: &Value, cam: CamClock, got: &Arc<Mutex<Got>>, stop: &AtomicBool) -> Option<Conn> {
        l.set_nonblocking(true).unwrap();
        loop {
            if stop.load(Ordering::SeqCst) {
                return None;
            }
            let Ok((s, _)) = l.accept() else {
                thread::sleep(Duration::from_millis(10));
                continue;
            };
            s.set_nonblocking(false).unwrap();
            s.set_nodelay(true).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut r = Reader::new(BufReader::new(s.try_clone().unwrap()), Side::Host);
            let mut w = Writer::new(s.try_clone().unwrap());
            if hello::answer(&mut r, &mut w, &Expect { from: Side::Host, stream_id: Some(&stream_id(number)) }, |_| Ok(phone_hello(number, body))).is_err() {
                continue;
            }
            got.lock().unwrap().connections += 1;
            return Some(Conn::start(s, r, w, config, cam, got.clone()));
        }
    }

    fn start(stream: TcpStream, mut r: Reader<BufReader<TcpStream>>, w: Writer<TcpStream>, config: &[u8], cam: CamClock, got: Arc<Mutex<Got>>) -> Conn {
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let (w, over) = (Arc::new(Mutex::new(w)), Arc::new(AtomicBool::new(false)));
        let (rw, ro) = (w.clone(), over.clone());
        let reader = thread::spawn(move || {
            while let Ok(Some(m)) = r.read() {
                match m {
                    Message::ClockPong(p) => {
                        send(&rw, &Message::ClockDone(done(&p, cam.now())));
                    }
                    Message::Result(r) => got.lock().unwrap().results.push((r.ts_ns, r.floats)),
                    Message::Cloud(_) => got.lock().unwrap().clouds += 1,
                    Message::HostEnd(e) => got.lock().unwrap().host_end = Some(e.str("reason").unwrap_or("").into()),
                    _ => {}
                }
            }
            ro.store(true, Ordering::SeqCst);
        });
        let (pw, po) = (w.clone(), over.clone());
        let pinger = thread::spawn(move || {
            for seq in 0u32.. {
                if po.load(Ordering::SeqCst) || !send(&pw, &Message::ClockPing(ClockPing { seq, t1_ns: cam.now() })) {
                    return;
                }
                thread::sleep(Duration::from_millis(if seq < 19 { 25 } else { 100 }));
            }
        });
        let c = Conn { stream, w, over, threads: vec![reader, pinger] };
        send(&c.w, &Message::CodecConfig(config.to_vec()));
        c
    }

    /// Gone without a word, or after an `END`.
    fn close(self, end: Option<&str>) {
        if let Some(why) = end {
            send(&self.w, &Message::End(Json::from_value(json!({"reason": why})).unwrap()));
        } else {
            self.over.store(true, Ordering::SeqCst);
        }
        let _ = self.stream.shutdown(if end.is_some() { Shutdown::Write } else { Shutdown::Both });
        for t in self.threads {
            let _ = t.join();
            self.over.store(true, Ordering::SeqCst);
        }
    }
}

/// The phone's camera and its connection, from `/stream/open` to `/stream/close` or its own end.
fn film_it(c: Camera, still: Option<Arc<Still>>, cam: CamClock, body: Value, l: TcpListener, got: Arc<Mutex<Got>>, stop: Arc<AtomicBool>) {
    let config = still.as_ref().map_or_else(|| &film().config, |s| &s.config);
    let port = l.local_addr().unwrap().port();
    let mut listener = Some(l);
    let Some(first) = Conn::accept(listener.as_ref().unwrap(), c.number, config, &body, cam, &got, &stop) else { return };
    let mut conn = Some(first);
    let period = 1e9 / body["fps"].as_f64().unwrap() * (1.0 + c.slower_ppm * 1e-6);
    let (exposure_ns, t0) = (body["exposure_ns"].as_i64().unwrap(), cam.now() + (c.phase * period) as i64);
    let board = body["clock"].as_str().unwrap()["http://".len()..].trim_end_matches("/clock").parse().unwrap();
    let mut board = Client::new(board, "board".into());
    let (mut exchanges, mut last_status) = (Vec::new(), Instant::now());
    let mut imu_t = t0 - 500_000_000;
    let mut started = false;
    let mut away = c.away;
    for i in 0i64.. {
        let ts = t0 + (i as f64 * period).round() as i64;
        let s = (ts - t0) as f64 * 1e-9;
        if away.is_some_and(|(from, _)| s >= from) {
            let (_, until) = away.take().unwrap();
            conn.take().unwrap().close(None);
            drop(listener.take());
            while ((cam.now() - t0) as f64 * 1e-9) < until && !stop.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(20));
            }
            let l = TcpListener::bind(("127.0.0.1", port)).unwrap();
            conn = Conn::accept(&l, c.number, config, &body, cam, &got, &stop);
            listener = Some(l);
            started = false;
        }
        let Some(now) = &conn else { return };
        if let Some((from, why)) = c.ends
            && s >= from
        {
            conn.take().unwrap().close(Some(why));
            return;
        }
        // a frame that fell into the time away was never sent
        if ts < cam.now() - 1_000_000_000 {
            continue;
        }
        // a frame leaves once it is read out and encoded
        let leaves = ts + c.readout_ns + exposure_ns + PIPELINE_NS;
        loop {
            if stop.load(Ordering::SeqCst) || now.over.load(Ordering::SeqCst) || got.lock().unwrap().host_end.is_some() {
                conn.take().unwrap().close(Some("close"));
                return;
            }
            let t = cam.now();
            let mut batch = Vec::new();
            while imu_t <= t {
                batch.push(ImuSample { t_ns: imu_t, kind: 1, v: [0.001, -0.002, 0.0005] });
                batch.push(ImuSample { t_ns: imu_t + 1_000_000, kind: 2, v: [0.0, 9.81, 0.3] });
                imu_t += 5_000_000;
            }
            if !batch.is_empty() {
                send(&now.w, &Message::Imu(batch));
            }
            if t >= leaves {
                break;
            }
            thread::sleep(Duration::from_nanos(((leaves - t) as u64).min(20_000_000)));
        }
        let t1 = cam.now();
        if let Ok(a) = board.request("GET", "/clock", None, Duration::from_secs(1)) {
            let (t4, a) = (cam.now(), a.json().unwrap());
            exchanges.push(json!({"t1_ns": t1, "t2_us": a["t2_us"], "t3_us": a["t3_us"], "t4_ns": t4, "boot": a["boot"]}));
        }
        if last_status.elapsed() >= Duration::from_secs(1) {
            last_status = Instant::now();
            let st = json!({"imu_dropped": 0, "queue_ms": 0, "boot_minus_mono_ns": 1_234_567_890_123i64, "device": {"battery_pct": 80},
                            "clock": {"exchanges": std::mem::take(&mut exchanges), "failed": 0, "last_error": null}});
            send(&now.w, &Message::Status(Json::from_value(st).unwrap()));
        }
        let (au, key) = match (&still, &c.looks) {
            (Some(s), Some((_, lamp))) => {
                let flashes: Vec<f64> = lamp.flashes('a').iter().map(|f| cam.at(lamp.start, (f.0 + f.1) as f64 / 2.0 - BOARD0 as f64)).collect();
                let lit = |y: f64| {
                    let open = ts as f64 + c.readout_ns as f64 * y / H as f64;
                    flashes.iter().any(|f| (open..open + exposure_ns as f64).contains(f))
                };
                (s.picture(i, lit), true)
            }
            _ => {
                let u = &film().units[i as usize % FRAMES];
                (u.au.clone(), u.key)
            }
        };
        started |= key;
        if !started {
            continue;
        }
        let record = json!({"ts_ns": ts, "frame_number": 4000 + i, "exposure_ns": exposure_ns, "iso": body["iso"], "skew_ns": c.readout_ns,
                            "duration_ns": period as i64, "focus_diopters": null, "physical_id": null, "focal_length_mm": 5.43,
                            "lens_state": "stationary", "intrinsic": null});
        let f = Frame { pts_us: ts / 1000, flags: u32::from(key), record: Json::from_value(record).unwrap(), access_unit: au };
        if send(&now.w, &Message::Frame(f)) {
            got.lock().unwrap().sent.push(ts);
        }
    }
}

impl Streamer {
    pub fn start(camera: Camera) -> Streamer {
        let clock = CamClock { start: Instant::now(), at_start: 218_388_400_000_000 * camera.number + 777, rate: 1.0 + camera.drift_ppm * 1e-6 };
        let (state, got) = (Arc::new(Mutex::new(State::default())), Arc::<Mutex<Got>>::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (st, g, c) = (state.clone(), got.clone(), camera.clone());
        let still = camera.looks.as_ref().map(|(p, _)| Arc::new(Still::new(p)));
        let handler = move |r: &Request| -> Answer {
            let mut s = st.lock().unwrap();
            match (r.method.as_str(), r.path.as_str()) {
                ("GET", "/status") => Answer::json(
                    200,
                    &json!({"app": "easyscanner", "protocol": "easyscanner.hosted", "protocol_version": 1, "app_version": "0.7.0+test", "state": "ready",
                            "mode": if s.locked { "locked" } else { "metering" }, "camera_id": "0",
                            "device": {"battery_pct": 80, "manufacturer": "synth", "model": "streamer", "sdk_int": 34, "phone_number": c.number}}),
                ),
                ("GET", "/capabilities") => Answer::json(
                    200,
                    &json!({"camera_id": "0", "record": null, "record_refusal": "a stream only", "stream_refusal": null,
                            "stream": {"version": 1, "schema": "easyscanner.stream.v1", "routes": ["POST /stream/open", "POST /stream/close"], "port": 8081,
                                       "video_timebase": "sensor", "imu": {"kinds": [1, 2], "max_hz": 500}, "clock": true}}),
                ),
                ("POST", "/lock") => {
                    s.locked = true;
                    Answer::json(200, &json!({"mode": "locked", "settled": true, "profile": {}, "profile_fingerprint": "f"}))
                }
                ("POST", "/stream/open") => {
                    let body = r.json().unwrap();
                    s.opened.push(body.clone());
                    if let Some(why) = c.refuses {
                        return Answer::error(503, why);
                    }
                    let l = TcpListener::bind("127.0.0.1:0").unwrap();
                    let port = l.local_addr().unwrap().port();
                    let a = json!({"stream_id": stream_id(c.number), "port": port, "state": "listening", "camera": camera_block(&body)});
                    let (c, g, stop, still) = (c.clone(), g.clone(), stop.clone(), still.clone());
                    s.phone = Some(thread::spawn(move || film_it(c, still, clock, body, l, g, stop)));
                    Answer::json(200, &a)
                }
                ("POST", "/stream/close") => {
                    s.closes += 1;
                    stop.store(true, Ordering::SeqCst);
                    let phone = s.phone.take();
                    drop(s);
                    if let Some(p) = phone {
                        p.join().unwrap();
                    }
                    Answer::json(200, &json!({"stream_id": stream_id(c.number), "state": "closed", "reason": "close"}))
                }
                _ => Answer::error(404, "no route"),
            }
        };
        let server = Server::start(TcpListener::bind("127.0.0.1:0").unwrap(), Arc::new(handler)).unwrap();
        Streamer { url: format!("http://127.0.0.1:{}", server.addr().port()), server, clock, camera, state, got }
    }

    /// The bodies of `/stream/open`.
    pub fn opened(&self) -> Vec<Value> {
        self.state.lock().unwrap().opened.clone()
    }

    pub fn closes(&self) -> u32 {
        self.state.lock().unwrap().closes
    }

    pub fn got<T>(&self, f: impl FnOnce(&Got) -> T) -> T {
        f(&self.got.lock().unwrap())
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        self.server.stop();
    }
}

/// What a board was asked and when, by its clock, us, and so when it flashed.
#[derive(Debug)]
pub struct Lamp {
    /// When its clock showed [`BOARD0`].
    pub start: Instant,
    asked: Mutex<Vec<(i64, String)>>,
}

/// A strobe board.
pub struct Strobe {
    server: Server,
    pub url: String,
    pub lamp: Arc<Lamp>,
}

/// The board's clock when it started, us.
pub const BOARD0: i64 = 5_000_000;

impl Strobe {
    pub fn start(keep: bool) -> Strobe {
        let lamp = Arc::new(Lamp { start: Instant::now(), asked: Mutex::default() });
        let l = lamp.clone();
        let handler = move |r: &Request| -> Answer {
            let now = l.start.elapsed().as_micros() as i64 + BOARD0;
            if r.path == "/clock" {
                return Answer::json(200, &json!({"t2_us": now, "t3_us": now, "boot": 77}));
            }
            if r.method == "POST" {
                let q: Vec<String> = r.query.iter().map(|(k, v)| format!("{k}={v}")).collect();
                l.asked.lock().unwrap().push((now, format!("{}?{}", r.path, q.join("&"))));
            }
            let hold = r.query("hold_ms").and_then(|h| h.parse::<i64>().ok()).unwrap_or(0);
            let mut a = json!({"device": "easyscanner-strobe", "version": 1, "boot": 77, "now_us": now, "until_us": now + hold * 1000});
            if keep {
                a["keep"] = json!(true);
            }
            Answer::json(200, &a)
        };
        let server = Server::start(TcpListener::bind("127.0.0.1:0").unwrap(), Arc::new(handler)).unwrap();
        Strobe { url: format!("http://{}", server.addr()), server, lamp }
    }
}

impl Lamp {
    pub fn asked(&self) -> Vec<(i64, String)> {
        self.asked.lock().unwrap().clone()
    }

    /// Each flash of output `o` there was, from when to when, us: a train runs until the next is taken, and begins half a period
    /// after the last light at the earliest.
    pub fn flashes(&self, o: char) -> Vec<(i64, i64)> {
        let asked = self.asked();
        let num = |t: &str, k: &str| -> Option<Vec<i64>> { t.split(['?', '&']).find_map(|p| p.strip_prefix(&format!("{k}=")))?.split(',').map(|n| n.parse().ok()).collect() };
        let (mut all, mut dark) = (Vec::new(), 0i64);
        for (i, (now, t)) in asked.iter().enumerate() {
            let until = asked.get(i + 1).map_or(i64::MAX, |n| n.0);
            let (Some(t0), Some(period), Some(p)) = (num(t, "t0_us"), num(t, "period_ns"), num(t, &o.to_string())) else { continue };
            let until = until.min(now + num(t, "hold_ms").unwrap()[0] * 1000);
            let from = (*now).max(dark + period[0] / 2000);
            let first = (from - t0[0]) * 1000 / period[0] - 3;
            for n in first.. {
                let start = t0[0] + n * period[0] / 1000 + p[1];
                if start >= until {
                    break;
                }
                if start >= from && n.rem_euclid(p[2]) == p[3] {
                    all.push((start, start + p[0]));
                    dark = start + p[0];
                }
            }
        }
        all
    }
}

impl Drop for Strobe {
    fn drop(&mut self) {
        self.server.stop();
    }
}
