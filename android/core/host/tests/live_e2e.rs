//! The live host end to end: a synthetic phone made here, in Rust, streams
//! over real TCP connections (`easyscanner.stream.v1`) to the
//! `easyscanner-host` binary, both ways of connecting:
//!
//! - phone-led: `easyscanner-host serve`; the phone connects, speaks first,
//!   leads the engine with `CONFIG` and `COMMAND` (the laser plane, then a
//!   scan with photos), loses its connection once and comes back;
//! - hosted: `easyscanner-host live` drives a fake phone over HTTP (its
//!   identity, the lock, `GET /calibration`, `/stream/open`, `/stream/close`)
//!   and connects to it; the host leads with its script (the camera
//!   calibration checked, the plane, the scan with photos).
//!
//! The phone's film is the engine's synthetic camera (the ChArUco board from
//! known poses with a known laser plane, then a block on it, 1280 x 960)
//! encoded by FFmpeg's libx264 into access units, sent at 30 frames a
//! second on the camera's clock with their records, the IMU at 200 Hz, the
//! clock pings, `STATUS`; it answers every pong, every `STILL_REQUEST`.
//! Checked: what came back (`RESULT`s with the poses of the truth, `CLOUD`,
//! `MESSAGES`, `CALIBRATION`, `COMMAND_ANSWER`, `HOST_STATUS`), the capture
//! the host wrote, the laser plane and the cloud against the truth, and that
//! `easyscanner-host replay` of the capture reproduces the live run: every
//! frame's events and check as logged, the same plane, the same cloud. And a
//! hosted scan with `--boardless`, the camera on a smooth way and its motion
//! sensors on the same.
//!
//! Needs `ffmpeg` and `ffprobe` with libx264 on the PATH, and says so and
//! passes without them.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use easyscanner_engine::synth::{Block, FRAME_NS, H, Renderer, W, pose, truth_k, truth_plane, viewpoints};
use easyscanner_engine::{cmd, h};
use easyscanner_host::annexb::{self, Codec};
use easyscanner_host::capture::Capture;
use easyscanner_host::http::{Answer, Client, Request, Server};
use easyscanner_host::sha256;
use easyscanner_stream::clock::done;
use easyscanner_stream::framing::{Reader, Writer};
use easyscanner_stream::hello::{self, Expect, Hello};
use easyscanner_stream::message::{ClockPing, Frame, ImuSample, Json, Message, Picture, Piece, Pose as RoomPose, Room, Side, Still};
use scan_algo::config::{self, IntrinsicsFile};
use scan_algo::geom::{M3, Pose, V3, add, dot, mat_mul, mat_t_vec, mat_vec, norm, quat_from_mat, scale, sub, transpose};
use scan_algo::imu::q_log;
use serde_json::{Map, Value, json};

const BLOCK: Block = Block { x: [117.0, 171.0], y: [117.0, 171.0], height_mm: 40.0 };
const CAM0: i64 = 218_388_400_000_000;
const BOOT_MINUS_MONO: i64 = 1_234_567_890_123;
/// From a frame's exposure to its `FRAME` on the wire: the camera and the encoder.
const PIPELINE_NS: i64 = 40_000_000;

fn root(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-live-e2e-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// FFmpeg is there, and the film is made (before any phone answers a host).
fn ready() -> bool {
    let ok = easyscanner_host::film::ffmpeg_available()
        && Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("libx264"));
    if !ok {
        eprintln!("SKIPPED: needs ffmpeg and ffprobe with libx264 on the PATH");
        return false;
    }
    film();
    true
}

// ── the film ────────────────────────────────────────────────────────────────

struct Shot {
    pose: Pose,
    /// The access unit, Annex B, its parameter sets in front on a key frame.
    au: Vec<u8>,
    key: bool,
}

struct Film {
    shots: Vec<Shot>,
    /// SPS and PPS: the `CODEC_CONFIG`.
    config: Vec<u8>,
    /// The first frame of the scan (the block on the board).
    scan_from: usize,
}

/// The board while the camera calibration is checked and the laser plane
/// calibrated, then the block swept by the stripe from four directions
/// (as `replay_e2e.rs`).
fn views() -> (Vec<(bool, Pose)>, usize) {
    let mut v: Vec<(bool, Pose)> = viewpoints(56).into_iter().chain(viewpoints(56)).map(|p| (false, p)).collect();
    let scan_from = v.len();
    let (n, d) = truth_plane();
    for ay in [-0.24, -0.08, 0.08, 0.24] {
        let r = pose(440.0, 0.42, ay, 0.1, [0.0, 0.0]).r;
        let top = mat_vec(&r, [0.0, 0.0, -BLOCK.height_mm]);
        let x = (d - n[2] * 440.0 - dot(n, top)) / n[0];
        for k in 0..76 {
            v.push((true, pose(440.0, 0.42, ay, 0.1, [x - 45.0 + 1.2 * k as f64, 0.0])));
        }
    }
    (v, scan_from)
}

/// Rendered and encoded once: libx264 as a phone's encoder writes it (no
/// B-frames, a key frame a second, limited-range BT.709), cut into access
/// units without delimiters.
fn film() -> &'static Film {
    static FILM: OnceLock<Film> = OnceLock::new();
    FILM.get_or_init(|| {
        let (views, scan_from) = views();
        encoded(views, scan_from)
    })
}

/// A hand's way about the block, `WALK_S` long, and a film of it.
fn walk() -> &'static Film {
    static FILM: OnceLock<Film> = OnceLock::new();
    FILM.get_or_init(|| encoded((0..(WALK_S * 30.0) as usize).map(|i| (true, way(i as f64 * FRAME_NS as f64 * 1e-9))).collect(), 0))
}

const WALK_S: f64 = 17.0;

fn way(t: f64) -> Pose {
    let s = |a: f64, f: f64, p: f64| a * (f * t + p).sin();
    pose(420.0 + s(15.0, 0.8, 0.0), 0.3 + s(0.16, 0.9, 0.0), s(0.2, 0.7, 1.0), 0.1 + s(0.08, 0.5, 2.0), [s(14.0, 0.6, 0.5), s(10.0, 0.8, 2.0)])
}

/// How the sensors sit in the phone: their axes the camera's, a quarter turn aside; the accelerometer from the lens, mm.
const AXES: M3 = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
const LEVER: V3 = [-5.0, 21.0, -6.0];

/// What the gyroscope (rad/s) and the accelerometer (m/s2) tell on that way.
fn felt(t: f64) -> [[f32; 3]; 2] {
    let h = 2e-3;
    let place = |t: f64| add(way(t).camera_position(), mat_t_vec(&way(t).r, LEVER));
    let w = scale(q_log(quat_from_mat(&mat_mul(&way(t + h).r, &transpose(&way(t - h).r)))), -0.5 / h);
    let a = scale(sub(add(place(t + h), place(t - h)), scale(place(t), 2.0)), 1.0 / (h * h));
    let f = mat_vec(&way(t).r, sub(a, [0.0, 0.0, 9810.0]));
    [mat_t_vec(&AXES, w), scale(mat_t_vec(&AXES, f), 1e-3)].map(|v| v.map(|x| x as f32))
}

/// Encoded as a phone does it, and cut into its access units.
fn encoded(views: Vec<(bool, Pose)>, scan_from: usize) -> Film {
    {
        let mut c = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{H}"), "-r", "30", "-i", "-"])
            .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"])
            .args(["-c:v", "libx264", "-preset", "fast", "-b:v", "18M", "-maxrate", "24M", "-bufsize", "36M", "-bf", "0", "-g", "30"])
            .args(["-x264-params", "aud=1:scenecut=0"])
            .args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
            .args(["-f", "h264", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = c.stdin.take().unwrap();
        let v = views.clone();
        let feeder = thread::spawn(move || {
            let (plain, blocked, k, laser) = (Renderer::new(), Renderer::with_block(BLOCK), truth_k(), Some(truth_plane()));
            for (scan, p) in &v {
                let rgb = if *scan { blocked.render_rgb(&k, p, laser) } else { plain.render_rgb(&k, p, laser) };
                stdin.write_all(&rgb).unwrap();
            }
        });
        let mut es = Vec::new();
        std::io::Read::read_to_end(c.stdout.as_mut().unwrap(), &mut es).unwrap();
        feeder.join().unwrap();
        assert!(c.wait().unwrap().success());
        let mut units: Vec<Vec<u8>> = Vec::new();
        let mut config = Vec::new();
        for nal in annexb::nals(&es) {
            let t = Codec::Avc.nal_type(nal);
            if t == 9 {
                units.push(Vec::new());
                continue;
            }
            if (t == 7 || t == 8) && units.len() == 1 {
                config.extend_from_slice(&[0, 0, 0, 1]);
                config.extend_from_slice(nal);
            }
            let u = units.last_mut().unwrap();
            u.extend_from_slice(&[0, 0, 0, 1]);
            u.extend_from_slice(nal);
        }
        assert_eq!(units.len(), views.len());
        let shots = units
            .into_iter()
            .zip(&views)
            .map(|(au, (_, p))| {
                let key = annexb::nals(&au).iter().any(|n| Codec::Avc.nal_type(n) == 5);
                Shot { pose: *p, au, key }
            })
            .collect();
        Film { shots, config, scan_from }
    }
}

// ── the phone ───────────────────────────────────────────────────────────────

/// The camera clock: `CLOCK_BOOTTIME` of a phone up for a few days.
#[derive(Clone, Copy)]
struct CamClock(Instant);

impl CamClock {
    fn now(&self) -> i64 {
        CAM0 + self.0.elapsed().as_nanos() as i64
    }
}

#[derive(Default)]
struct Got {
    results: Vec<(i64, Vec<f32>)>,
    header_lens: Vec<u32>,
    /// Each `CLOUD`: its frame, dots, the highest level.
    clouds: Vec<(i64, usize, u8)>,
    poses: Vec<RoomPose>,
    /// The numbers of the room's pieces, and their dots, as they came.
    pieces: Vec<(i32, usize)>,
    /// Each `PICTURE`: its number, its frame, whether it can stand by itself, its bytes.
    pictures: Vec<(u32, i64, bool, usize)>,
    still_requests: Vec<String>,
    key_frames: u64,
    messages: u64,
    answers: Vec<Value>,
    calibrations: Vec<(String, bool)>,
    host_status: Vec<Value>,
    host_end: Option<String>,
    pongs: u64,
    /// `ts_ns` of each frame sent.
    sent: Vec<i64>,
    stills_sent: Vec<i64>,
    imu_sent: usize,
    clock_done: usize,
}

/// One connection of the phone's: its writer (pings, frames and answers all
/// go through it), and its reading thread.
struct Conn {
    stream: TcpStream,
    w: Arc<Mutex<Writer<TcpStream>>>,
    reader: Option<thread::JoinHandle<()>>,
    pinger: Option<thread::JoinHandle<()>>,
    over: Arc<AtomicBool>,
}

fn send(w: &Mutex<Writer<TcpStream>>, m: &Message) -> bool {
    let mut w = w.lock().unwrap();
    w.send(m).is_ok() && w.flush().is_ok()
}

impl Conn {
    /// After both `HELLO`s: the reading thread (pongs answered with
    /// `CLOCK_DONE`, everything else noted) and the pings.
    fn start(stream: TcpStream, mut r: Reader<BufReader<TcpStream>>, w: Writer<TcpStream>, cam: CamClock, got: Arc<Mutex<Got>>, stills: Arc<Mutex<Vec<String>>>) -> Conn {
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let w = Arc::new(Mutex::new(w));
        let over = Arc::new(AtomicBool::new(false));
        let reader = {
            let (w, got, over) = (w.clone(), got.clone(), over.clone());
            thread::spawn(move || {
                while let Ok(Some(m)) = r.read() {
                    let mut g = got.lock().unwrap();
                    match m {
                        Message::ClockPong(p) => {
                            g.pongs += 1;
                            if send(&w, &Message::ClockDone(done(&p, cam.now()))) {
                                g.clock_done += 1;
                            }
                        }
                        Message::Result(r) => {
                            g.header_lens.push(r.header_len);
                            g.results.push((r.ts_ns, r.floats));
                        }
                        Message::Cloud(c) => {
                            let top = c.dots.iter().map(|d| d.level).max().unwrap_or(0);
                            g.clouds.push((c.ts_ns, c.dots.len(), top));
                        }
                        Message::Pose(p) => g.poses.push(p),
                        Message::Picture(p) => g.pictures.push((p.number, p.ts_ns, p.is_key(), p.data.len())),
                        Message::Room(r) => g.pieces.extend(r.pieces.iter().map(|p| (p.number, p.dots.len()))),
                        Message::StillRequest(s) => {
                            let id = s.str("id").unwrap().to_string();
                            g.still_requests.push(id.clone());
                            stills.lock().unwrap().push(id);
                        }
                        Message::KeyFrame => g.key_frames += 1,
                        Message::Messages(_) => g.messages += 1,
                        Message::CommandAnswer(a) => g.answers.push(Value::Object(a.object().clone())),
                        Message::Calibration(c) => g.calibrations.push((c.str("name").unwrap_or("").into(), c.get("content").is_some_and(|v| !v.is_null()))),
                        Message::HostStatus(s) => g.host_status.push(Value::Object(s.object().clone())),
                        Message::HostEnd(e) => g.host_end = Some(e.str("reason").unwrap_or("").into()),
                        _ => {}
                    }
                }
                over.store(true, Ordering::SeqCst);
            })
        };
        let pinger = {
            let (w, over) = (w.clone(), over.clone());
            thread::spawn(move || {
                for seq in 0u32.. {
                    if over.load(Ordering::SeqCst) {
                        return;
                    }
                    let ok = {
                        let mut w = w.lock().unwrap();
                        // stamped just before it is written
                        let p = Message::ClockPing(ClockPing { seq, t1_ns: cam.now() });
                        w.send(&p).is_ok() && w.flush().is_ok()
                    };
                    if !ok {
                        return;
                    }
                    thread::sleep(Duration::from_millis(if seq < 19 { 25 } else { 100 }));
                }
            })
        };
        Conn { stream, w, reader: Some(reader), pinger: Some(pinger), over }
    }

    fn send(&self, m: &Message) -> bool {
        send(&self.w, m)
    }

    /// Gone without `END`, as a Wi-Fi drop leaves it.
    fn drop_now(mut self) {
        self.over.store(true, Ordering::SeqCst);
        let _ = self.stream.shutdown(Shutdown::Both);
        self.join();
    }

    /// `END`, the phone's side shut, the host's read to its end.
    fn end(mut self, reason: &str) {
        self.send(&Message::End(Json::from_value(json!({"reason": reason})).unwrap()));
        let _ = self.stream.shutdown(Shutdown::Write);
        self.join();
    }

    fn join(&mut self) {
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
        self.over.store(true, Ordering::SeqCst);
        if let Some(p) = self.pinger.take() {
            let _ = p.join();
        }
    }
}

const STREAM_ID: &str = "5f1c2a9e0b7d";

fn intrinsics(camera_id: &str) -> Value {
    let k = truth_k();
    serde_json::to_value(IntrinsicsFile {
        fx: k.fx,
        fy: k.fy,
        cx: k.cx,
        cy: k.cy,
        dist: k.dist.to_vec(),
        calibrated: true,
        width: W as u32,
        height: H as u32,
        camera_id: Some(camera_id.into()),
        focus_diopters: None,
        rms_px: Some(0.1),
    })
    .unwrap()
}

fn camera_block(camera_id: &str) -> Value {
    json!({"camera_id": camera_id, "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us",
           "active_array": [W, H], "video_size": [W, H], "fps": 30, "codec": "video/avc", "bitrate": 18000000,
           "bitrate_mode": "vbr", "key_frame_interval_s": 1, "chunk_s": null, "sensor_orientation": 90,
           "exposure_ns": 4000000, "iso": 200, "focus_diopters": null, "ois": false, "zoom": 1.0, "intrinsics": null,
           "boot_minus_mono_ns": BOOT_MINUS_MONO, "video_color": {"range": "limited", "standard": "bt709"}})
}

fn imu_header() -> Value {
    json!({"schema": "easyscanner.imu.v1", "clock": "boottime", "requested_hz": 200, "camera_timestamp_source": "realtime",
           "boot_minus_mono_ns": BOOT_MINUS_MONO, "sensors": [{"kind": 1, "name": "gyro"}, {"kind": 2, "name": "accel"}]})
}

fn phone_hello(camera_id: &str, calibration: bool) -> Json {
    // the phone takes the host's calibrations when it leads, or when a hosted open asks for them
    let accepts: &[u8] = if calibration { &[64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74] } else { &[64, 65, 66, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77] };
    let mut extra = Map::new();
    extra.insert("device".into(), json!({"platform": "android", "manufacturer": "synth", "model": "streamer", "sdk": 34}));
    extra.insert("video".into(), json!({"encoder": "libx264", "prepend_header_requested": true, "low_latency": false}));
    extra.insert("clocks".into(), json!({"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": BOOT_MINUS_MONO}));
    extra.insert("camera".into(), camera_block(camera_id));
    extra.insert("imu".into(), imu_header());
    extra.insert("engine_camera".into(), json!({"id": camera_id, "timestamp_source": "realtime"}));
    if calibration {
        extra.insert("calibration".into(), json!({"live_intrinsics.json": intrinsics(camera_id)}));
    }
    hello::phone_hello(STREAM_ID, "0.7.0+test", accepts, extra)
}

/// What the phone does besides filming.
#[derive(Clone, Default)]
struct Plan {
    /// Phone-led: `CONFIG` and the commands of the app's scan screen.
    leads: bool,
    /// The connection drops after this frame; the phone comes back.
    drop_after: Option<usize>,
    /// Frames that never come, as in a hole of the Wi-Fi; the film goes on at the key frame after them.
    lost: std::ops::Range<usize>,
    /// Frames to send: all when `None`.
    frames: Option<usize>,
    /// Key frames go without their parameter sets (the `CODEC_CONFIG` has them).
    bare_keys: bool,
    /// `END` after the last frame; else the phone streams until the host's `END`.
    end: bool,
    /// The clock of `/stream/open` (a strobe's): exchanged times with, in every `STATUS`; and the shutter
    /// a strobe needs, open 28 ms and read out in 20.
    clock: Option<String>,
    /// The film of [`walk`], and what the sensors feel on that way.
    walk: bool,
    /// The phone draws the room over its picture, and says so in its `STATUS`.
    draws: bool,
}

/// The phone streams the film: frames at 30 a second on its camera clock,
/// the IMU, the status, its stills; leading the engine when the plan says.
/// `connect` makes a connection whose `HELLO`s are done; it is called again
/// after a drop.
fn stream_phone(plan: &Plan, mut connect: impl FnMut() -> (TcpStream, Reader<BufReader<TcpStream>>, Writer<TcpStream>)) -> Got {
    let film = if plan.walk { walk() } else { film() };
    let cam = CamClock(Instant::now());
    let got = Arc::new(Mutex::new(Got::default()));
    let stills: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let open = |connect: &mut dyn FnMut() -> (TcpStream, Reader<BufReader<TcpStream>>, Writer<TcpStream>)| {
        let (s, r, w) = connect();
        let c = Conn::start(s, r, w, cam, got.clone(), stills.clone());
        c.send(&Message::CodecConfig(film.config.clone()));
        if plan.leads {
            c.send(&Message::Config(Json::from_value(json!({"camera": {"id": "test", "timestamp_source": "realtime"}})).unwrap()));
        }
        c
    };
    let mut seq = 0;
    let command = |c: &Conn, seq: &mut i64, code: i32, arg: Option<String>| {
        c.send(&Message::Command(Json::from_value(json!({"seq": *seq, "code": code, "arg": arg})).unwrap()));
        *seq += 1;
    };
    let mut conn = open(&mut connect);
    let t0 = cam.now() + 200_000_000;
    let mut imu_t = t0 - 500_000_000;
    let mut last_status = Instant::now();
    let mut strobe = plan.clock.as_ref().map(|u| (Client::new(u["http://".len()..].trim_end_matches("/clock").parse().unwrap(), "board".into()), Vec::new()));
    let (exposure_ns, skew_ns) = if strobe.is_some() { (33_000_000, 20_000_000) } else if plan.walk { (2, 0) } else { (4_000_000, 0) };
    let mut started = false;
    let n = plan.frames.unwrap_or(film.shots.len()).min(film.shots.len());
    if plan.leads {
        command(&conn, &mut seq, cmd::PLANE_START, None);
    }
    let session = "/storage/emulated/0/Android/data/com.rawmechatronics.easyscanner/files/sessions/s1";
    for (i, shot) in film.shots.iter().enumerate().take(n) {
        let ts = t0 + i as i64 * FRAME_NS;
        if got.lock().unwrap().host_end.is_some() {
            break;
        }
        // the IMU, drained every 20 ms until the frame is out of the encoder
        loop {
            let now = cam.now();
            let mut batch = Vec::new();
            while imu_t <= now {
                let [gyro, accel] = if plan.walk { felt((imu_t - t0) as f64 * 1e-9) } else { [[0.001, -0.002, 0.0005], [0.0, 9.81, 0.3]] };
                let late = if plan.walk { 0 } else { 1_000_000 };
                batch.push(ImuSample { t_ns: imu_t, kind: 1, v: gyro });
                batch.push(ImuSample { t_ns: imu_t + late, kind: 2, v: accel });
                imu_t += 5_000_000;
            }
            if !batch.is_empty() {
                got.lock().unwrap().imu_sent += batch.len();
                conn.send(&Message::Imu(batch));
            }
            if now >= ts + PIPELINE_NS {
                break;
            }
            thread::sleep(Duration::from_nanos(((ts + PIPELINE_NS - now) as u64).min(20_000_000)));
        }
        if let Some((board, exchanges)) = &mut strobe {
            let t1 = cam.now();
            let c = board.request("GET", "/clock", None, Duration::from_secs(1)).unwrap().json().unwrap();
            exchanges.push(json!({"k": "x", "t1_ns": t1, "t2_us": c["t2_us"], "t3_us": c["t3_us"], "t4_ns": cam.now(), "boot": c["boot"]}));
        }
        if last_status.elapsed() >= Duration::from_secs(1) {
            last_status = Instant::now();
            let mut st = json!({"frames_encoded": i, "frames_sent": got.lock().unwrap().sent.len(), "frames_dropped": 0, "key_frames_asked": 0,
                            "queue_ms": 0, "bytes_sent": 0, "imu_dropped": 0, "prepend_header_seen": !plan.bare_keys,
                            "boot_minus_mono_ns": BOOT_MINUS_MONO, "stills_sent": got.lock().unwrap().stills_sent.len(),
                            "results": 0, "result_latency_ms": null, "encoder_failure": null, "device": {"battery_pct": 80}});
            if plan.draws {
                st["layer"] = json!({"look": "model", "film": {"key": false, "ahead_ms": 80.0}});
            }
            if let Some((_, exchanges)) = &mut strobe {
                st["clock"] = json!({"exchanges": std::mem::take(exchanges), "failed": 0, "last_error": null});
            }
            conn.send(&Message::Status(Json::from_value(st).unwrap()));
        }
        if plan.leads && i == film.scan_from {
            // the board moved off the plane's calibration, the block set on it: a scan with photos
            command(&conn, &mut seq, cmd::PLANE_STOP, None);
            let s = json!({"dir": session, "session_id": "s1", "started_utc": "2026-12-21T12:05:00Z", "photos": true, "fresh": true});
            command(&conn, &mut seq, cmd::PHOTOS_START, Some(s.to_string()));
            command(&conn, &mut seq, cmd::SCAN_START, None);
        }
        // after a connection began, the video starts at a key frame
        started = (started || shot.key) && !plan.lost.contains(&i);
        if started {
            let mut au = shot.au.clone();
            if plan.bare_keys && shot.key {
                au = annexb::nals(&shot.au)
                    .into_iter()
                    .filter(|n| !matches!(Codec::Avc.nal_type(n), 7 | 8))
                    .flat_map(|n| [&[0, 0, 0, 1][..], n].concat())
                    .collect();
            }
            // the synthetic camera's shutter is global: no skew, which the engine would correct for
            let record = json!({"ts_ns": ts, "frame_number": 4000 + i, "exposure_ns": exposure_ns, "iso": 200, "skew_ns": skew_ns,
                                "duration_ns": FRAME_NS, "focus_diopters": null, "physical_id": null, "focal_length_mm": 5.43,
                                "lens_state": "stationary", "intrinsic": null});
            let f = Frame { pts_us: ts / 1000, flags: u32::from(shot.key), record: Json::from_value(record).unwrap(), access_unit: au };
            if conn.send(&Message::Frame(f)) {
                got.lock().unwrap().sent.push(ts);
            }
            // a still asked for is taken with the next frame that goes to the encoder: this one
            for id in std::mem::take(&mut *stills.lock().unwrap()) {
                let jpeg: Vec<u8> = [&[0xff, 0xd8, 0xff, 0xe0][..], format!("still {id} at {ts}").as_bytes(), &[0xff, 0xd9]].concat();
                let meta = json!({"id": id, "ts_ns": ts, "w": 4080, "h": 3060, "bytes": jpeg.len(), "sha256": sha256::hex(&jpeg),
                                  "exposure_ns": 4000000, "iso": 200, "focus_diopters": null, "physical_id": null,
                                  "paired": "timestamp", "same_request": true, "error": null});
                if conn.send(&Message::Still(Still { meta: Json::from_value(meta).unwrap(), jpeg })) {
                    got.lock().unwrap().stills_sent.push(ts);
                }
            }
        }
        if plan.drop_after == Some(i) {
            conn.drop_now();
            thread::sleep(Duration::from_millis(300));
            conn = open(&mut connect);
            started = false;
        }
    }
    if plan.leads {
        command(&conn, &mut seq, cmd::SCAN_STOP, None);
        command(&conn, &mut seq, cmd::PHOTOS_STOP, None);
        command(&conn, &mut seq, cmd::EXPORT_PLY, Some("/storage/emulated/0/Download/export.ply".into()));
        command(&conn, &mut seq, cmd::LOG_OPEN, Some(json!({"path": "/sdcard/x.jsonl"}).to_string()));
        // the answers, before the phone stops
        let t = Instant::now();
        while got.lock().unwrap().answers.len() < seq as usize && t.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(20));
        }
    }
    if plan.end {
        conn.end("the user stopped");
    } else {
        // until the host's END
        let t = Instant::now();
        while got.lock().unwrap().host_end.is_none() && t.elapsed() < Duration::from_secs(20) {
            thread::sleep(Duration::from_millis(20));
        }
        conn.end("close");
    }
    let g = std::mem::take(&mut *got.lock().unwrap());
    g
}

// ── the host ────────────────────────────────────────────────────────────────

fn host(args: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
        .args(args)
        .env("EASYSCANNER_LOG", "warn")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

fn finish(c: Child) -> String {
    let out = c.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    eprintln!("{text}{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "easyscanner-host failed");
    text
}

fn lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// The summary's "as logged" counts: (equal, of) for events, check and answers.
fn as_logged(summary: &str) -> ((usize, usize), (usize, usize), (usize, usize)) {
    let l = summary.lines().find(|l| l.trim_start().starts_with("as logged:")).expect("an as-logged line");
    let nums: Vec<usize> = l.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).map(|t| t.parse().unwrap()).collect();
    ((nums[0], nums[1]), (nums[2], nums[3]), (nums[4], nums[5]))
}

/// The plane an engine saved, against the truth: degrees, mm.
fn plane_error(dir: &Path, camera: &str) -> (f64, f64) {
    let p = config::load_plane(dir, camera).expect("a laser plane");
    let (n, d) = truth_plane();
    (dot(p.n, n).abs().min(1.0).acos().to_degrees(), (p.d - d).abs())
}

/// `laser.ply`'s points against the block's top: count, height worst, share off the top.
fn cloud_error(ply: &Path) -> (usize, f64, f64) {
    let b = fs::read(ply).unwrap();
    let end = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    let n: usize = String::from_utf8_lossy(&b[..end]).lines().find_map(|l| l.strip_prefix("element vertex ")).unwrap().parse().unwrap();
    let (mut worst, mut outside) = (0.0f64, 0);
    for i in 0..n {
        let r = &b[end + 15 * i..end + 15 * i + 12];
        let f = |j: usize| f32::from_le_bytes(r[4 * j..4 * j + 4].try_into().unwrap()) as f64;
        let (x, y, z) = (f(0) + 144.0, 144.0 - f(1), f(2));
        worst = worst.max((z - BLOCK.height_mm).abs());
        let off = (BLOCK.x[0] - x).max(x - BLOCK.x[1]).max(BLOCK.y[0] - y).max(y - BLOCK.y[1]);
        outside += (off > 1.5) as usize;
    }
    (n, worst, outside as f64 / n.max(1) as f64)
}

/// `scan.ply`'s points (Z up over the board) against the block's top: how
/// many, and the band (mm) nine in ten of them lie in. Not the rms: a few
/// points of the block's edge, a millimetre or two down its side, go in or
/// stay out with where the voxels happen to be cut.
fn scan_band(ply: &Path) -> (usize, f64) {
    let b = fs::read(ply).unwrap();
    let end = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    let mut z: Vec<f64> = b[end..].chunks_exact(15).map(|r| f32::from_le_bytes(r[8..12].try_into().unwrap()) as f64 - BLOCK.height_mm).collect();
    z.sort_by(f64::total_cmp);
    let at = |p: f64| z[(z.len() - 1) * (p * 100.0) as usize / 100];
    assert!(at(0.5).abs() < 0.3, "the top is {:.2} mm off", at(0.5));
    (z.len(), at(0.95) - at(0.05))
}

/// The poses of the `RESULT`s the phone got, against the truth: frames with
/// the board, share within 1.5 mm and 0.5 px, rms mm.
fn result_poses(got: &Got) -> (usize, f64, f64) {
    let film = film();
    let (mut n, mut ok, mut sum2) = (0, 0, 0.0);
    for (ts, o) in &got.results {
        if o[h::DETECTED] != 1.0 {
            continue;
        }
        let Some(i) = frame_index(got, *ts) else { continue };
        let cam: V3 = [o[h::CAM_X] as f64, o[h::CAM_Y] as f64, o[h::CAM_Z] as f64];
        let err = norm(sub(cam, film.shots[i].pose.camera_position()));
        n += 1;
        ok += (err < 1.5 && (o[h::REPROJ_RMS] as f64) < 0.5) as usize;
        sum2 += err * err;
    }
    (n, ok as f64 / n.max(1) as f64, (sum2 / n.max(1) as f64).sqrt())
}

/// The film's frame of a `ts_ns`: frames are 33.3 ms apart from the first sent's time.
fn frame_index(got: &Got, ts: i64) -> Option<usize> {
    // the first frame sent may be after the film's start (a drop): count from the stream's t0
    let first = *got.sent.first()?;
    let film = film();
    // the frames sent are a run of the film's from some index: find t0 from the first key frame sent
    let i0 = film.shots.iter().position(|s| s.key)?;
    let t0 = first - i0 as i64 * FRAME_NS;
    let i = (ts - t0 + FRAME_NS / 2).div_euclid(FRAME_NS);
    (0..film.shots.len() as i64).contains(&i).then_some(i as usize)
}

/// The capture against what the phone sent, then its replay against the live run.
fn check_capture_and_replay(capture: &Path, engine: &Path, got: &Got, camera: &str, out: &Path) {
    let cap = Capture::open(capture).unwrap();
    assert!(cap.complete(), "{:?}", cap.notes);
    assert_eq!(cap.meta.record.mode, "stream");
    assert_eq!(cap.meta.record.stream_id.as_deref(), Some(STREAM_ID));
    assert_eq!(cap.meta.clocks.video_timebase.as_deref(), Some("sensor"));
    assert_eq!(cap.meta.clocks.reference.as_ref().unwrap()["kind"], "stream");
    assert_eq!(cap.meta.clocks.boot_minus_mono_ns, Some(BOOT_MINUS_MONO));
    let run = cap.run.as_ref().unwrap();
    assert_eq!(run.outcome.as_deref(), Some("done"), "{:?}", run.reason);
    // every frame sent is in the film from its connection's first key frame on, each with its record
    let records: Vec<i64> = cap.film.iter().flat_map(|c| c.records().iter().map(|r| r.ts_ns)).collect();
    assert_eq!(records, got.sent, "the film's records are the frames sent");
    assert_eq!(cap.imu.records.len(), got.imu_sent, "every IMU sample");
    assert_eq!(cap.clock.len(), got.clock_done, "every clock exchange");
    assert_eq!(cap.stills.len(), got.stills_sent.len(), "every still");
    assert_eq!(cap.stills.iter().map(|s| s.ts_ns).collect::<Vec<_>>(), got.stills_sent);
    let fits = easyscanner_stream::clock::fits(&cap.clock);
    assert_eq!(fits.len(), 1);
    let f = &fits[0];
    // the clock files' fit is the one the live run wrote (one fit, R5 of docs/SENSOR_HEAD.md)
    let live_clock = &run.stream.as_ref().expect("run.json's stream")["clock"];
    assert_eq!(*live_clock, json!({"rms_us": f.rms_us.round(), "min_rtt_us": f.min_rtt_us.round()}), "{f:?}");
    let log = cap.engine_log.as_ref().expect("engine.jsonl");
    let frames_logged = log.iter().filter(|l| matches!(l, easyscanner_host::capture::LogLine::Frame(_))).count();
    assert!(frames_logged >= got.sent.len() / 2, "the engine processed {frames_logged} of {} frames", got.sent.len());

    // the replay: every frame as logged, the same plane, the same cloud
    let summary = finish(host(&["replay", capture.to_str().unwrap(), "--out", out.to_str().unwrap()]));
    let clock = format!("clock: {} exchanges, {} used, min round trip {} µs, rms {} µs", f.exchanges, f.used, live_clock["min_rtt_us"].as_f64().unwrap(), live_clock["rms_us"].as_f64().unwrap());
    assert!(summary.contains(&clock), "the replay's clock is not the live run's ({clock}): {summary}");
    assert!(summary.contains(&format!("fresh, {frames_logged} frames logged): {frames_logged} processed (0 raw, {frames_logged} film), 0 in no file")), "{summary}");
    let (evs, check, answers) = as_logged(&summary);
    assert_eq!((evs, check), ((frames_logged, frames_logged), (frames_logged, frames_logged)), "{summary}");
    assert_eq!(answers.0, answers.1, "{summary}");
    assert_eq!(fs::read(out.join("engine").join(config::PLANE_FILE)).unwrap(), fs::read(engine.join(config::PLANE_FILE)).unwrap());
    let live_ply = fs::read_dir(engine.join("sessions")).unwrap().flatten().next().unwrap().path().join("laser.ply");
    let replay_ply = fs::read_dir(out.join("sessions")).unwrap().flatten().next().unwrap().path().join("laser.ply");
    assert_eq!(fs::read(&replay_ply).unwrap(), fs::read(&live_ply).unwrap(), "the same cloud");
    // and the poses the phone was sent are the replay's
    let replayed: BTreeMap<i64, Value> = lines(&out.join("results.jsonl")).into_iter().map(|r| (r["ts_ns"].as_i64().unwrap(), r)).collect();
    let mut compared = 0;
    for (ts, o) in &got.results {
        let r = &replayed[ts];
        if let Some(c) = r["cam_mm"].as_array() {
            for (k, slot) in [h::CAM_X, h::CAM_Y, h::CAM_Z].into_iter().enumerate() {
                assert!((c[k].as_f64().unwrap() - o[slot] as f64).abs() < 0.0015, "frame {ts}: {c:?} replayed, {} live", o[slot]);
            }
            compared += 1;
        }
    }
    assert!(compared > 100, "{compared} poses compared");

    // the truth
    let (ang, dd) = plane_error(engine, camera);
    let (pts, z_worst, outside) = cloud_error(&live_ply);
    let (n, within, rms) = result_poses(got);
    eprintln!(
        "live: {} frames sent, {frames_logged} processed, {} results back; board found in {n}, camera rms {rms:.2} mm, {:.1} % within 1.5 mm and 0.5 px; \
         plane {ang:.3}° / {dd:.2} mm; cloud {pts} points, height worst {z_worst:.2} mm, {:.2} % off the top",
        got.sent.len(),
        got.results.len(),
        within * 100.0,
        outside * 100.0
    );
    assert!(within >= 0.95 && rms < 0.75, "camera rms {rms:.2} mm, {:.1} % within", within * 100.0);
    assert!(ang < 0.5 && dd < 1.5, "plane {ang}° {dd} mm");
    assert!(pts >= 1000 && z_worst < 1.5 && outside < 0.01, "{pts} points, height worst {z_worst:.2} mm, {outside} off the top");
}

/// The latency the host measured, from its `run.json`.
fn report_latency(capture: &Path) -> Value {
    let run: Value = serde_json::from_str(&fs::read_to_string(capture.join("run.json")).unwrap()).unwrap();
    let s = &run["stream"];
    eprintln!(
        "latency ms: exposure to arrival {}, arrival to decoded {}, engine {}, exposure to result sent {}; clock {}",
        s["latency_ms"], s["decode_ms"], s["engine_ms"], s["result_latency_ms"], s["clock"]
    );
    s.clone()
}

// ── phone-led ───────────────────────────────────────────────────────────────

#[test]
fn phone_led_the_phone_connects_leads_drops_and_comes_back() {
    if !ready() {
        return;
    }
    let out = root("phone-led");
    let mut child = host(&["serve", "--out", out.to_str().unwrap(), "--bind", "127.0.0.1", "--port", "0", "--once", "--no-stdin"]);
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut first = String::new();
    stdout.read_line(&mut first).unwrap();
    let port: u16 = first.trim().strip_prefix("listening ").expect("the port first").parse().unwrap();
    let rest = thread::spawn(move || {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut stdout, &mut s).unwrap();
        s
    });
    let mut hosts: Vec<Hello> = Vec::new();
    let plan = Plan { leads: true, drop_after: Some(70), bare_keys: true, end: true, ..Plan::default() };
    let got = stream_phone(&plan, || {
        let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_nodelay(true).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut r = Reader::new(BufReader::new(s.try_clone().unwrap()), Side::Host);
        let mut w = Writer::new(s.try_clone().unwrap());
        let host = hello::open(&mut r, &mut w, &phone_hello("test", true), &Expect { from: Side::Host, stream_id: Some(STREAM_ID) }).unwrap();
        hosts.push(host);
        (s, r, w)
    });
    let out_text = finish_with(child, rest);
    assert!(out_text.contains("ended: end (the user stopped); outcome done; 2 connection(s)"), "{out_text}");

    // the host's HELLO: its engine, the capture, the same capture after the reconnection
    assert_eq!(hosts.len(), 2);
    let capture_id = hosts[0].json.str("capture_id").unwrap().to_string();
    assert_eq!(hosts[1].json.str("capture_id"), Some(capture_id.as_str()));
    assert_eq!(hosts[0].json.get("engine").unwrap()["frame_out_header"], h::LEN);
    assert!(hosts[0].accepts.contains(9) && hosts[0].accepts.contains(10), "it runs an engine");

    // what came back
    assert!(got.header_lens.iter().all(|&l| l == h::LEN as u32));
    assert!(got.results.len() > got.sent.len() / 2, "{} results for {} frames", got.results.len(), got.sent.len());
    assert!(got.pongs > 50 && got.host_status.len() >= 8, "{} pongs, {} statuses", got.pongs, got.host_status.len());
    let clouds: Vec<_> = got.clouds.iter().filter(|c| c.1 > 0).collect();
    assert!(!clouds.is_empty() && clouds.iter().all(|c| c.1 <= 4000), "{:?}", &got.clouds[..got.clouds.len().min(5)]);
    assert!(got.messages > 0);
    assert!(got.calibrations.iter().any(|(n, has)| n == "laser_plane.json" && *has), "{:?}", got.calibrations);
    assert!(!got.still_requests.is_empty() && got.stills_sent.len() == got.still_requests.len(), "{:?}", got.still_requests);
    // the commands answered in order, the phone's paths in the answers; LOG_OPEN refused
    let seqs: Vec<i64> = got.answers.iter().map(|a| a["seq"].as_i64().unwrap()).collect();
    assert_eq!(seqs, (0..seqs.len() as i64).collect::<Vec<_>>());
    let answer = |code: i32| got.answers.iter().find(|a| a["code"] == code).map(|a| a["answer"].as_str().unwrap().to_string()).unwrap();
    assert!(answer(cmd::PHOTOS_START).starts_with("photos on"), "{}", answer(cmd::PHOTOS_START));
    assert!(answer(cmd::EXPORT_PLY).contains("/storage/emulated/0/Download/export.ply"), "{}", answer(cmd::EXPORT_PLY));
    assert!(answer(cmd::LOG_OPEN).starts_with("refused"), "{}", answer(cmd::LOG_OPEN));
    let status = got.host_status.last().unwrap();
    assert_eq!(status["capture_id"], capture_id);
    assert!(status["latency_ms"]["arrival"]["median"].is_number(), "{status}");

    let capture = out.join(&capture_id);
    let engine = out.join(format!("{capture_id}.engine"));
    let run = report_latency(&capture);
    assert_eq!((run["connections"].as_u64(), run["end"].as_str()), (Some(2), Some("end")));
    let lines = lines(&capture.join("stream.jsonl"));
    assert!(lines.iter().any(|l| l["k"] == "reconnected") && lines.iter().any(|l| l["k"] == "lost"));
    assert!(engine.join("exports/export.ply").is_file(), "EXPORT_PLY wrote into the engine's folder");
    check_capture_and_replay(&capture, &engine, &got, "test", &out.join("replay"));
}

fn finish_with(child: Child, rest: thread::JoinHandle<String>) -> String {
    let out = child.wait_with_output().unwrap();
    let text = rest.join().unwrap();
    eprintln!("{text}{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "easyscanner-host failed");
    text
}

// ── hosted ──────────────────────────────────────────────────────────────────

/// A phone in hosted mode for the stream: `/status`, `/capabilities`,
/// `/lock`, `GET /calibration`, and `/stream/open`, which starts the
/// synthetic phone listening on its stream port, `/stream/close`.
struct FakeHosted {
    server: Server,
    url: String,
    state: Arc<Mutex<HostedState>>,
}

#[derive(Default)]
struct HostedState {
    locked: bool,
    open: Option<Value>,
    phone: Option<thread::JoinHandle<Got>>,
    got: Option<Got>,
    closes: u32,
}

impl FakeHosted {
    fn start(plan: Plan) -> FakeHosted {
        let state = Arc::new(Mutex::new(HostedState::default()));
        let st = state.clone();
        let cal = {
            let mut t = serde_json::to_string_pretty(&intrinsics("0")).unwrap();
            t.push('\n');
            t.into_bytes()
        };
        let handler = move |r: &Request| -> Answer {
            let mut s = st.lock().unwrap();
            match (r.method.as_str(), r.path.as_str()) {
                ("GET", "/status") => Answer::json(
                    200,
                    &json!({"app": "easyscanner", "protocol": "easyscanner.hosted", "protocol_version": 1, "app_version": "0.7.0+test",
                            "state": "ready", "mode": if s.locked { "locked" } else { "metering" }, "camera_id": "0",
                            "device": {"battery_pct": 80, "manufacturer": "synth", "model": "streamer", "sdk_int": 34}}),
                ),
                ("GET", "/capabilities") => Answer::json(
                    200,
                    &json!({"camera_id": "0", "record": null, "record_refusal": "a stream only",
                            "stream": {"version": 1, "schema": "easyscanner.stream.v1", "routes": ["POST /stream/open", "POST /stream/close"],
                                       "port": 8081, "video_timebase": "sensor", "imu": {"kinds": [1, 2], "max_hz": 500}, "clock": true},
                            "stream_refusal": null,
                            "calibration": {"routes": ["GET /calibration", "GET /calibration/{name}"], "names": ["live_intrinsics.json"]}}),
                ),
                ("POST", "/lock") => {
                    s.locked = true;
                    Answer::json(200, &json!({"mode": "locked", "settled": true, "profile": {}, "profile_fingerprint": "f"}))
                }
                ("GET", "/calibration") => Answer::json(200, &json!([{"name": "live_intrinsics.json", "size": cal.len(), "sha256": sha256::hex(&cal)}])),
                ("GET", "/calibration/live_intrinsics.json") => {
                    Answer::bytes(200, "application/json", cal.clone()).with_header("X-Sha256", &sha256::hex(&cal))
                }
                ("POST", "/stream/open") => {
                    if !s.locked {
                        return Answer::error(409, "no locked profile");
                    }
                    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                    let port = listener.local_addr().unwrap().port();
                    let body = r.json().unwrap_or(Value::Null);
                    let plan = Plan { clock: body["clock"].as_str().map(str::to_string), ..plan.clone() };
                    let listener = Arc::new(listener);
                    s.phone = Some(thread::spawn(move || {
                        stream_phone(&plan, || {
                            let (c, _) = listener.accept().unwrap();
                            c.set_nodelay(true).unwrap();
                            c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                            let mut r = Reader::new(BufReader::new(c.try_clone().unwrap()), Side::Host);
                            let mut w = Writer::new(c.try_clone().unwrap());
                            hello::answer(&mut r, &mut w, &Expect { from: Side::Host, stream_id: Some(STREAM_ID) }, |_| Ok(phone_hello("0", false))).unwrap();
                            (c, r, w)
                        })
                    }));
                    let a = json!({"stream_id": STREAM_ID, "port": port, "state": "listening",
                                   "video": {"encoder": "libx264", "prepend_header_requested": true, "low_latency": false},
                                   "clocks": {"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": BOOT_MINUS_MONO},
                                   "camera": camera_block("0"), "imu": imu_header(), "body": body});
                    s.open = Some(a.clone());
                    Answer::json(200, &a)
                }
                ("POST", "/stream/close") => {
                    s.closes += 1;
                    if let Some(p) = s.phone.take() {
                        drop(s);
                        let got = p.join().unwrap();
                        let mut s = st.lock().unwrap();
                        let a = json!({"stream_id": STREAM_ID, "state": "closed", "reason": "close", "frames_sent": got.sent.len()});
                        s.got = Some(got);
                        return Answer::json(200, &a);
                    }
                    Answer::json(200, &json!({"stream_id": STREAM_ID, "state": "closed", "reason": "close"}))
                }
                _ => Answer::error(404, "no route"),
            }
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = Server::start(listener, Arc::new(handler)).unwrap();
        FakeHosted { url: format!("http://127.0.0.1:{}", server.addr().port()), server, state }
    }
}

impl Drop for FakeHosted {
    fn drop(&mut self) {
        self.server.stop();
    }
}

/// The capture a run of `live` wrote: the one folder with a `capture.json`.
fn the_capture(out: &Path) -> (PathBuf, PathBuf) {
    let cap = fs::read_dir(out).unwrap().flatten().map(|e| e.path()).find(|p| p.join("capture.json").is_file()).expect("a capture");
    let engine = cap.with_file_name(format!("{}.engine", cap.file_name().unwrap().to_string_lossy()));
    (cap, engine)
}

#[test]
fn hosted_the_host_drives_the_phone_and_leads_with_its_script() {
    if !ready() {
        return;
    }
    let fake = FakeHosted::start(Plan { end: true, ..Plan::default() });
    let out = root("hosted");
    let text = finish(host(&["live", &fake.url, "--out", out.to_str().unwrap(), "--lock", "--photos", "--seconds", "60", "--no-stdin", "--adjust", "live"]));
    assert!(text.contains("ended: end (the user stopped); outcome done; 1 connection(s)"), "{text}");
    let script = text.lines().find(|l| l.trim_start().starts_with("script:")).expect("the script's line");
    assert!(script.contains("calib done at frame") && script.contains("plane done at frame") && script.contains("scan from frame"), "{text}");
    assert!(text.contains("/stream/close: {"), "{text}");
    let s = fake.state.lock().unwrap();
    assert_eq!(s.closes, 1);
    let got = s.got.as_ref().expect("the phone streamed");
    assert!(got.results.len() > got.sent.len() / 2);
    assert!(!got.still_requests.is_empty(), "the script's scan takes photos");
    assert!(got.calibrations.is_empty(), "the open did not ask for the host's calibrations");

    let (capture, engine) = the_capture(&out);
    let cap = Capture::open(&capture).unwrap();
    // calibration/ as the phone holds it (GET /calibration), byte for byte
    assert!(cap.meta.calibration.complete);
    let mut t = serde_json::to_string_pretty(&intrinsics("0")).unwrap();
    t.push('\n');
    assert_eq!(fs::read(capture.join("calibration/live_intrinsics.json")).unwrap(), t.into_bytes());
    assert_eq!(cap.meta.device.model.as_deref(), Some("streamer"));
    assert_eq!(cap.meta.record.address.as_deref(), Some(fake.url.as_str()));
    report_latency(&capture);
    // the frames fitted beside the engine: its own files as ever (the replay below), the fit's with them
    let session = fs::read_dir(engine.join("sessions")).unwrap().flatten().next().expect("the script's session").path();
    let said: Value = serde_json::from_slice(&fs::read(session.join("adjust.json")).unwrap()).unwrap();
    eprintln!("adjusted: {}", said["adjusted"]);
    let ((n, engine_band), (fitted, band)) = (scan_band(&session.join("scan.ply")), scan_band(&session.join("scan_adjusted.ply")));
    eprintln!("the block's top: the engine's {n} points in a band of {engine_band:.3} mm, the fit's {fitted} in {band:.3}");
    assert!(fitted * 10 >= n * 9 && band < 0.9 * engine_band, "{fitted} points in {band:.3} mm, the engine's {n} in {engine_band:.3}");
    assert!(text.contains("note: adjusted "), "{text}");
    check_capture_and_replay(&capture, &engine, got, "0", &out.join("replay"));
}

/// The board gives poses for four seconds of the scan, then none; as `research/lines/strobed.py` runs it, its calibrations in a
/// folder on the PC.
#[test]
fn hosted_a_scan_goes_on_without_the_board() {
    if !ready() {
        return;
    }
    walk();
    let out = root("boardless");
    let cal = out.join("calibrations");
    fs::create_dir_all(&cal).unwrap();
    fs::write(cal.join("live_intrinsics.json"), intrinsics("0").to_string()).unwrap();
    let (n, d) = truth_plane();
    config::save_plane(&cal, "0", &config::SavedPlane { n, d, k: Some(truth_k()) }, 0.05, 1000).unwrap();
    let mut told = json!({"schema": "easyscanner.boardless.v1", "camera": intrinsics("0"), "gyroscope": {"axes": AXES, "late_s": 0.0, "bias": [0.0, 0.0, 0.0]},
                          "accelerometer": {"axes": AXES, "lever_mm": LEVER, "late_s": 0.0}});
    told["camera"]["rms_px"] = json!(0.1);
    let phone = cal.join("boardless.json");
    fs::write(&phone, told.to_string()).unwrap();
    let cfg = out.join("engine.json");
    fs::write(&cfg, json!({"gate": {"max_speed_mm_s": 200, "max_turn_deg_s": 40}, "volume": {"height_mm": 90}}).to_string()).unwrap();

    // who builds a room beside it: the room is the board's own frame, z up, and its pieces are wherever
    let view = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let builder = thread::spawn(move || {
        let mut c = Client::new(format!("127.0.0.1:{view}").parse().unwrap(), format!("127.0.0.1:{view}"));
        let mut post = |path: &str, body: &[u8]| {
            let until = Instant::now() + Duration::from_secs(30);
            loop {
                match c.request("POST", path, Some(body), Duration::from_secs(2)) {
                    Ok(r) => return assert_eq!(r.status, 200, "{path}: {}", r.error_text()),
                    Err(e) => assert!(Instant::now() < until, "{path}: {e}"),
                }
                thread::sleep(Duration::from_millis(50));
            }
        };
        let k = truth_k();
        let lens = json!({"width": W, "height": H, "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "dist": k.dist});
        post("/mend", json!({"room": 9, "mended": 0, "part": null, "by": [[1, 0, 0, 0.0], [0, -1, 0, 0.0], [0, 0, -1, 0.0]], "lens": lens}).to_string().as_bytes());
        let pieces = (0..60).map(|i| Piece { number: i, low: [i as f32 * 0.24, 0.0, 0.0], dots: vec![[i as u8; 8]; 150] }).collect();
        let mut body = Vec::new();
        Message::Room(Room { room: 9, side: 0.27, apart: 0.02, pieces }).write_payload(&mut body);
        post("/room", &body);
        post("/cloud", &[1.0f32, 2.0, 3.0, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    });
    // and who draws it as the phone would see it: a picture for each pose, as large as one of the engine's is
    let painter = thread::spawn(move || {
        let mut c = Client::new(format!("127.0.0.1:{view}").parse().unwrap(), format!("127.0.0.1:{view}"));
        let (mut n, mut after, mut told) = (0u32, 0i64, Vec::new());
        let until = Instant::now() + Duration::from_secs(120);
        while Instant::now() < until {
            let Ok(r) = c.request("GET", &format!("/eye?after={after}"), None, Duration::from_secs(2)) else {
                if n > 0 {
                    break; // the host has ended
                }
                thread::sleep(Duration::from_millis(50));
                continue;
            };
            let e = r.json().unwrap();
            let Some(ts) = e["pose"]["ts_ns"].as_i64().filter(|t| *t != after) else { continue };
            after = ts;
            if e["pose"]["known"] != json!(true) {
                continue;
            }
            assert!(e["film"] == json!(true) && e["pose"]["room"] == 9 && e["ahead_ms"] == 80.0, "{e}");
            n += 1;
            let mut b = Vec::new();
            Message::Picture(Picture { flags: u32::from(e["key"] == json!(true)), number: n, ts_ns: ts, room: 9, data: vec![7; 20_000], ..Picture::default() }).write_payload(&mut b);
            if let Ok(r) = c.request("POST", "/picture", Some(&b), Duration::from_secs(2)) {
                told.push(r.json().unwrap()["sent"] == json!(true));
            }
        }
        told
    });
    let fake = FakeHosted::start(Plan { end: true, walk: true, draws: true, ..Plan::default() });
    let text = finish(host(&[
        "live", &fake.url, "--out", out.to_str().unwrap(), "--lock", "--script", "scan", "--seconds", "60", "--no-stdin", "--config", cfg.to_str().unwrap(),
        "--calibrations", cal.to_str().unwrap(), "--boardless", phone.to_str().unwrap(), "--board-s", "4", "--view", &view.to_string(),
    ]));
    builder.join().unwrap();
    let painted = painter.join().unwrap();
    assert!(text.contains("outcome done"), "{text}");
    let said = text.lines().find(|l| l.contains("boardless: ") && l.contains("without it")).unwrap_or_else(|| panic!("{text}"));
    eprintln!("{said}");
    // what the phone was sent: poses all along, those without the board as those of markers, near the truth
    let s = fake.state.lock().unwrap();
    let got = s.got.as_ref().expect("the phone streamed");
    let (mut by_map, mut worst) = (0, 0.0f64);
    for (ts, o) in got.results.iter().filter(|(_, o)| o[h::POSE_FROM_MARKERS] == 1.0) {
        let i = got.sent.iter().position(|t| t == ts).expect("a frame that was sent");
        let cam: V3 = [o[h::CAM_X] as f64, o[h::CAM_Y] as f64, o[h::CAM_Z] as f64];
        worst = worst.max(norm(sub(cam, walk().shots[i].pose.camera_position())));
        by_map += 1;
    }
    assert!(by_map > 60, "{by_map} frames without the board");
    assert!(worst < 2.5, "the camera {worst:.2} mm off");
    let last = got.results.iter().rev().take(30).filter(|(_, o)| o[h::DETECTED] == 1.0).count();
    assert!(last > 25, "{last} of the last 30 with a pose");
    // the same poses in the room, for the phone draws it: each with its frame's time, unknown while the map is not there yet, and how fast the hand goes
    let known: Vec<&RoomPose> = got.poses.iter().filter(|p| p.flags & RoomPose::KNOWN != 0).collect();
    assert!(known.len() > 60 && got.poses.len() >= known.len() && got.poses.iter().all(|p| p.room == 9 && p.size == [W as u32, H as u32]), "{} of {}", known.len(), got.poses.len());
    let (mut off, mut slow) = (Vec::new(), Vec::new());
    for p in &known {
        let i = got.sent.iter().position(|t| *t == p.ts_ns).expect("a frame that was sent");
        let t = i as f64 * FRAME_NS as f64 * 1e-9;
        let up = |v: V3| [v[0] / 1000.0, -v[1] / 1000.0, -v[2] / 1000.0];
        off.push(norm(sub(up(way(t).camera_position()), p.place.map(|v| v as f64))));
        let go = scale(sub(up(way(t).camera_position()), up(way(t - 1.0 / 30.0).camera_position())), 30.0);
        slow.push(norm(sub(go, p.going.map(|v| v as f64))));
    }
    off.sort_by(f64::total_cmp);
    slow.sort_by(f64::total_cmp);
    eprintln!("{} poses in the room, {:.2} mm off at the worst; the speed {:.1} mm/s off at the median", known.len(), 1000.0 * off[off.len() - 1], 1000.0 * slow[slow.len() / 2]);
    assert!(off[off.len() - 1] < 0.0025 && slow[slow.len() / 2] < 0.012);
    // the engine's pictures: the first can stand by itself, none is missing after it, each is of a frame whose pose went before
    let went = painted.iter().filter(|s| **s).count();
    eprintln!("{went} of {} pictures of the room went to the phone", painted.len());
    assert!(went > 60 && got.pictures.len() == went && got.pictures[0].2 && got.pictures.windows(2).all(|w| w[1].0 == w[0].0 + 1), "{went} went, {} came", got.pictures.len());
    assert!(got.pictures.iter().all(|p| p.3 == 20_000 && got.poses.iter().any(|q| q.ts_ns == p.1)));
    // every piece of the room once, and the map in place of the engine's own preview
    let mut pieces = got.pieces.clone();
    pieces.sort();
    assert_eq!(pieces, (0..60).map(|i| (i, 150)).collect::<Vec<_>>());
    assert_eq!(got.clouds.iter().filter(|c| (c.1, c.2) == (1, 2)).count(), 1);
    assert_eq!((got.clouds.last().unwrap().1, got.clouds.last().unwrap().2), (1, 2), "the engine's preview goes no more");
    // the fitted cloud has their points, the engine's own files are as ever
    let (_, engine) = the_capture(&out);
    assert!(lines(&engine.join("boardless.jsonl")).iter().filter(|l| l["pose"] == "map").count() >= by_map);
    let session = fs::read_dir(engine.join("sessions")).unwrap().flatten().next().expect("the script's session").path();
    let (fitted, band) = scan_band(&session.join("scan_adjusted.ply"));
    eprintln!("the block's top: {fitted} points in a band of {band:.3} mm; the camera {worst:.2} mm off at the worst of {by_map} frames");
    assert!(fitted > 3000 && band < 0.6, "{fitted} points in {band:.3} mm");
}

#[test]
fn hosted_the_host_connects_again_and_ends_the_stream() {
    if !ready() {
        return;
    }
    let fake = FakeHosted::start(Plan { drop_after: Some(40), frames: Some(150), ..Plan::default() });
    let out = root("host-ends");
    let text = finish(host(&["live", &fake.url, "--out", out.to_str().unwrap(), "--lock", "--script", "none", "--seconds", "4", "--no-stdin"]));
    assert!(text.contains("ended: host (done); outcome done; 2 connection(s)"), "{text}");
    let s = fake.state.lock().unwrap();
    let got = s.got.as_ref().expect("the phone streamed");
    assert_eq!(got.host_end.as_deref(), Some("done"), "the host's END");
    assert!(got.poses.is_empty() && got.pieces.is_empty(), "a phone that draws no room gets nothing of one");
    let (capture, _) = the_capture(&out);
    let cap = Capture::open(&capture).unwrap();
    assert!(cap.complete(), "{:?}", cap.notes);
    let run = cap.run.as_ref().unwrap();
    assert_eq!(run.stream.as_ref().unwrap()["end"], "host");
    assert_eq!(run.film.len(), 2, "a stretch for each connection: {:?}", run.film);
    let records: Vec<i64> = cap.film.iter().flat_map(|c| c.records().iter().map(|r| r.ts_ns)).collect();
    assert_eq!(records, got.sent);
    // the lost connection ended its chunk
    assert!(cap.film.len() >= 2);
}

#[test]
fn hosted_the_laser_is_woken_again_after_a_hole_in_the_film() {
    if !ready() {
        return;
    }
    let (board, asked) = board(false);
    // 2.7 s without a frame: the board has gone dark by itself, and the laser's driver has gone to sleep
    let fake = FakeHosted::start(Plan { frames: Some(300), lost: 110..190, ..Plan::default() });
    let out = root("strobe-hole");
    let strobe = format!("http://{}", board.addr());
    let text = finish(host(&[
        "live", &fake.url, "--out", out.to_str().unwrap(), "--lock", "--script", "none", "--seconds", "10", "--no-stdin",
        "--strobe", &strobe, "--flash", "a=2000", "--flash", "d=1500/2", "--no-measure", "--readout-ns", "29000000",
    ]));
    assert!(text.contains("outcome done"), "{text}");
    let asked = asked.lock().unwrap();
    let on: Vec<&(i64, String)> = asked.iter().filter(|a| a.1.starts_with("/strobe?")).collect();
    let woken: Vec<usize> = (0..on.len()).filter(|&i| on[i].1.ends_with("&d=steady")).collect();
    assert_eq!(woken.len(), 2, "at the beginning and after the hole: {asked:?}");
    assert!(on[woken[1]].0 - on[woken[1] - 1].0 > 1_900_000, "{asked:?}");
}

/// A strobe's board on the synthetic camera's own clock, 5 s ahead of it,
/// so that a train can be held against the frames to the microsecond. `cycle`: its firmware knows flashes of different lengths in turn.
fn board(cycle: bool) -> (Server, Arc<Mutex<Vec<(i64, String)>>>) {
    let asked: Arc<Mutex<Vec<(i64, String)>>> = Arc::default();
    let log = asked.clone();
    let start = Instant::now();
    let handler = move |r: &Request| -> Answer {
        let now = start.elapsed().as_micros() as i64 + 5_000_000;
        if r.path == "/clock" {
            return Answer::json(200, &json!({"t2_us": now, "t3_us": now, "boot": 77}));
        }
        if r.method == "POST" {
            let q: Vec<String> = r.query.iter().map(|(k, v)| format!("{k}={v}")).collect();
            log.lock().unwrap().push((now, format!("{}?{}", r.path, q.join("&"))));
        }
        let hold = r.query("hold_ms").and_then(|h| h.parse::<i64>().ok()).unwrap_or(0);
        let mut state = json!({"device": "easyscanner-strobe", "version": 1, "boot": 77, "now_us": now, "until_us": now + hold * 1000});
        if cycle {
            state["cycle"] = json!(8);
        }
        Answer::json(200, &state)
    };
    (Server::start(TcpListener::bind("127.0.0.1:0").unwrap(), Arc::new(handler)).unwrap(), asked)
}

#[test]
fn hosted_a_strobe_is_run_in_step_with_the_frames() {
    if !ready() {
        return;
    }
    let (board, asked) = board(false);
    let fake = FakeHosted::start(Plan { frames: Some(330), ..Plan::default() });
    let out = root("strobe");
    let strobe = format!("http://{}", board.addr());
    let text = finish(host(&[
        "live", &fake.url, "--out", out.to_str().unwrap(), "--lock", "--script", "none", "--seconds", "10", "--no-stdin",
        "--strobe", &strobe, "--flash", "a=2000", "--flash", "d=1500/2", "--no-measure",
        // the camera says 20 ms, as an A23 does
        "--readout-ns", "29000000",
    ]));
    assert!(text.contains("outcome done"), "{text}");
    let s = fake.state.lock().unwrap();
    let body = &s.open.as_ref().unwrap()["body"];
    assert_eq!((&body["clock"], &body["exposure_ns"]), (&json!(format!("{strobe}/clock")), &json!(33_000_000)));

    // the frames as the engine was told of them, and the exchanges that join the clocks
    let (capture, _) = the_capture(&out);
    let frames: Vec<Value> = lines(&capture.join("engine.jsonl")).into_iter().filter(|l| l["k"] == "frame").collect();
    let lit: Vec<&Value> = frames.iter().filter(|f| f["meta"]["flash_ns"] == 2_000_000).collect();
    assert!(lit.len() > 60, "{} of {} frames told lit", lit.len(), frames.len());
    let asked = asked.lock().unwrap();
    assert_eq!(asked.last().unwrap().1, "/stop?");
    let (woken, trains): (Vec<&(i64, String)>, Vec<_>) = asked.iter().filter(|a| a.1.starts_with("/strobe?")).partition(|a| a.1.ends_with("&d=steady"));
    // the laser is woken once, before its first pulses
    assert_eq!(woken.len(), 1, "{asked:?}");
    assert!(woken[0].0 < trains[0].0 && trains[0].0 - woken[0].0 < 1_000_000, "{asked:?}");
    assert!((6..=16).contains(&trains.len()), "{} trains", trains.len());

    // each lit frame against the train the board ran then: both clocks are this process's
    let num = |t: &str, k: &str| -> Vec<i64> {
        let v = t.split(['?', '&']).find_map(|p| p.strip_prefix(&format!("{k}="))).unwrap_or_else(|| panic!("{k} in {t}"));
        v.split(',').map(|n| n.parse().unwrap()).collect()
    };
    let ahead_us = {
        // the camera's clock and the board's both run on Instant: their distance from any one train and frame, by the frames' pace
        let st = lines(&capture.join("stream.jsonl"));
        assert!(st.iter().any(|l| l["k"] == "strobe" && l["what"] == "running" && l["laser"]["every"] == 2), "{st:?}");
        let run: Value = serde_json::from_str(&fs::read_to_string(capture.join("run.json")).unwrap()).unwrap();
        let xs = run["stream"]["last_status"]["clock"]["exchanges"].as_array().unwrap().clone();
        let x = xs.iter().min_by_key(|x| x["t4_ns"].as_i64().unwrap() - x["t1_ns"].as_i64().unwrap()).unwrap();
        (x["t2_us"].as_i64().unwrap() as f64) - (x["t1_ns"].as_i64().unwrap() + x["t4_ns"].as_i64().unwrap()) as f64 / 2000.0
    };
    let mut worst = 0.0f64;
    for f in &lit {
        let ts_us = f["ts_ns"].as_i64().unwrap() as f64 / 1000.0 + ahead_us;
        let t = &trains.iter().rev().find(|t| (t.0 as f64) < ts_us).unwrap_or(&trains[0]).1;
        let (t0, period) = (num(t, "t0_us")[0] as f64, num(t, "period_ns")[0] as f64 / 1000.0);
        let n = ((ts_us - t0) / period).round();
        let off = |o: &str, width: f64| t0 + n * period + num(t, o)[1] as f64 + width / 2.0 - ts_us;
        assert_eq!(num(t, "d")[2..], [2, 0]);
        // the middle of the 4 ms in which every row is open
        worst = worst.max((off("a", 2000.0) - 31_000.0).abs()).max((off("d", 1500.0) - 31_000.0).abs());
        assert_eq!(f["meta"]["laser"], json!((n as i64).rem_euclid(2) == 0), "{f}");
        assert_eq!((&f["meta"]["flash_at_ns"], &f["meta"]["skew_ns"]), (&json!(31_000_000), &json!(29_000_000)));
    }
    eprintln!("{} lit frames, the pulses at most {worst:.0} us off the middle of the window; {} trains", lit.len(), trains.len());
    assert!(worst < 1000.0, "{worst} us");
}

/// A short and a long flash in turn, on a board that knows cycles and on one that does not: each frame's record has the length the board
/// was told for that very frame. And where their lengths are to be found from the pictures of a film that is as bright whatever flashes,
/// it is the room that lights it: that is said, and no frame has a flash any more, but each is told to be the room's. A long one longer
/// than the board gives makes the short one shorter, and that is said too.
#[test]
fn hosted_each_frame_has_the_length_of_its_own_flash() {
    if !ready() {
        return;
    }
    for (name, cycle, options) in [("strobe-two", true, &["a=300|1200"][..]), ("strobe-one", false, &["a=300|1200"]), ("strobe-lamp", true, &["a=1200", "--two-flashes", "4", "--auto-flash"])] {
        let (board, asked) = board(cycle);
        let fake = FakeHosted::start(Plan { frames: Some(330), ..Plan::default() });
        let (out, url) = (root(name), format!("http://{}", board.addr()));
        let mut args = vec!["live", &fake.url, "--out", out.to_str().unwrap(), "--lock", "--script", "none", "--seconds", "11", "--no-stdin", "--strobe", &url, "--no-measure", "--readout-ns", "29000000", "--flash", "d=2500", "--flash"];
        args.extend(options);
        let text = finish(host(&args));
        assert!(text.contains("outcome done"), "{text}");
        let (capture, _) = the_capture(&out);
        let st = lines(&capture.join("stream.jsonl"));
        let told = |what: &str| st.iter().any(|l| l["k"] == "strobe" && l["what"] == what);
        let lamp = name == "strobe-lamp";
        assert_eq!((told("warning"), told("no cycle"), told("outshone"), told("shorter")), (true, !cycle, lamp, lamp), "{st:?}");
        let run: Value = serde_json::from_str(&fs::read_to_string(capture.join("run.json")).unwrap()).unwrap();
        let xs = run["stream"]["last_status"]["clock"]["exchanges"].as_array().unwrap().clone();
        let x = xs.iter().min_by_key(|x| x["t4_ns"].as_i64().unwrap() - x["t1_ns"].as_i64().unwrap()).unwrap();
        let ahead_us = x["t2_us"].as_i64().unwrap() as f64 - (x["t1_ns"].as_i64().unwrap() + x["t4_ns"].as_i64().unwrap()) as f64 / 2000.0;
        let asked = asked.lock().unwrap();
        let trains: Vec<&(i64, String)> = asked.iter().filter(|a| a.1.contains("&a=")).collect();
        let of = |t: &str, k: &str| -> String { t.split(['?', '&']).find_map(|p| p.strip_prefix(&format!("{k}="))).unwrap().to_string() };
        let mut seen = BTreeMap::<i64, usize>::new();
        let frames: Vec<Value> = lines(&capture.join("engine.jsonl")).into_iter().filter(|l| l["k"] == "frame").collect();
        let by_room = frames.iter().filter(|f| f["meta"]["flash_ns"] == 0 && f["meta"]["flash_at_ns"].is_null()).count();
        assert!(if lamp { by_room > 80 } else { by_room == 0 }, "{name}: {by_room} of {}", frames.len());
        for f in frames.iter().filter(|f| f["meta"]["flash_ns"].as_i64().is_some_and(|ns| ns > 0)) {
            // the middle of the time every row is open, on the board's clock, and the train it ran then
            let at = f["ts_ns"].as_i64().unwrap() as f64 / 1000.0 + ahead_us + 31_000.0;
            let t = &trains.iter().rev().find(|t| (t.0 as f64) < at).unwrap().1;
            let (t0, period): (f64, f64) = (of(t, "t0_us").parse().unwrap(), of(t, "period_ns").parse::<f64>().unwrap() / 1000.0);
            let a = of(t, "a");
            let widths: Vec<i64> = a.split(',').next().unwrap().split('|').map(|w| w.parse().unwrap()).collect();
            let step = ((at - 31_000.0 - t0) / period).round() as i64;
            let us = widths[step.rem_euclid(widths.len() as i64) as usize];
            assert_eq!(f["meta"]["flash_ns"], json!(us * 1000), "{f} by {t}");
            *seen.entry(us).or_default() += 1;
        }
        let of_us = |us: i64| seen.get(&us).copied().unwrap_or(0);
        eprintln!("{name}: frames by the length of their flash, us: {seen:?}; {} trains", trains.len());
        match name {
            "strobe-two" => assert!(of_us(300) > 40 && of_us(1200) > 40 && seen.len() == 2, "{seen:?}"),
            "strobe-one" => assert!(of_us(1200) > 80 && seen.len() == 1, "{seen:?}"),
            _ => assert!(seen.values().sum::<usize>() < 40, "{seen:?}"),
        }
    }
}
