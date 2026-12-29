//! The replay end to end: a synthetic capture made the way a phone makes a
//! device capture, replayed by the `easyscanner-host` binary, and what the
//! replay recovers checked against the truth the capture was rendered from.
//!
//! The capture: the synthetic camera (`easyscanner_engine::synth`, the
//! engine's end-to-end tests' renderer) films the ChArUco board from a
//! known pose with a known laser plane, then a block standing on it, at
//! 1280 x 960 and 30 fps; a "phone" engine processes the frames as the app
//! does (with its control log open, skipping one frame in seven, its IMU
//! samples fed before each frame), calibrates the laser plane and scans the
//! block in four passes. The capture holds the raw frames the engine got,
//! the film (when FFmpeg is there: H.264 in limited-range BT.709, as a
//! phone's encoder writes it, made by FFmpeg from the rendered RGB), the IMU
//! file, the calibration snapshot and the engine's log.
//!
//! Tolerances are the engine's end-to-end tests': camera within 1.5 mm,
//! reprojection under 0.5 px, the plane's normal within 0.5° and its offset
//! within 1.5 mm; the scanned points within 1.5 mm of the block's top.
//! The film's test needs `ffmpeg` and `ffprobe` on the PATH, and says so
//! and passes without them.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;

use easyscanner_engine::synth::{Block, FRAME_NS, H, Renderer, W, Yuv, pose, truth_k, truth_plane, viewpoints};
use easyscanner_engine::{Engine, KIND_ACCEL, KIND_GYRO, cmd, h};
use easyscanner_host::film::ffmpeg_available;
use easyscanner_host::yuv::{ClipWriter, I420};
use scan_algo::config::{self, IntrinsicsFile};
use scan_algo::geom::{Pose, V3, dot, mat_vec, norm, sub};
use scan_algo::imu_record::{self, ImuRecorder};
use serde_json::{Value, json};

const BLOCK: Block = Block { x: [117.0, 171.0], y: [117.0, 171.0], height_mm: 40.0 };
/// The phone's engine skips one frame in this many (it takes the newest
/// image when its thread is free): those are in the film only.
const SKIP_EVERY: usize = 7;
/// Frames in a raw frame file (the format's limit is 10 s).
const CLIP_FRAMES: u64 = 200;
/// The phone hands its engine the IMU samples up to about this long past a
/// frame's time.
const IMU_LATENCY_NS: i64 = 40_000_000;
const T0: i64 = 218_388_400_000_000;

/// A frame filmed.
struct Shot {
    ts: i64,
    /// The board's pose: the truth.
    pose: Pose,
    /// The phone's engine processed it …
    processed: bool,
    /// … and found the camera there (board frame, mm).
    live_cam: Option<V3>,
}

struct Synth {
    capture: PathBuf,
    /// The phone engine's own folder, with what it saved.
    phone: PathBuf,
    frames: Vec<Shot>,
    imu_given: usize,
    film: bool,
}

static SYNTH: OnceLock<Synth> = OnceLock::new();

fn root() -> PathBuf {
    std::env::temp_dir().join(format!("easyscanner-host-e2e-{}", std::process::id()))
}

/// The board seen while the laser plane is calibrated: varied tilts.
fn plane_views() -> Vec<Pose> {
    viewpoints(56)
}

/// The scan: four passes from directions 9° apart, each a steady sideways
/// move of the phone (36 mm/s) that sweeps the stripe across the block's top.
fn scan_views() -> Vec<Pose> {
    let (n, d) = truth_plane();
    let mut v = Vec::new();
    for ay in [-0.24, -0.08, 0.08, 0.24] {
        let r = pose(440.0, 0.42, ay, 0.1, [0.0, 0.0]).r;
        // where the stripe crosses the middle of the top: n·(R·(0,0,−h) + (x, 0, 440)) = d
        let top = mat_vec(&r, [0.0, 0.0, -BLOCK.height_mm]);
        let x = (d - n[2] * 440.0 - dot(n, top)) / n[0];
        for k in 0..76 {
            v.push(pose(440.0, 0.42, ay, 0.1, [x - 45.0 + 1.2 * k as f64, 0.0]));
        }
    }
    v
}

fn encoder(path: &Path) -> Child {
    Command::new("ffmpeg")
        .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{H}"), "-r", "30", "-i", "-"])
        // the phone's encoder: limited range, BT.709, said so in the stream
        .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"])
        // without a constant-quality mode a phone films at 0.5 bit per pixel or more (CAPTURE.md):
        // 18 Mbit/s at 1280 x 960 and 30 fps
        .args(["-c:v", "libx264", "-preset", "fast", "-b:v", "18M", "-maxrate", "24M", "-bufsize", "36M", "-bf", "0", "-g", "30"])
        .args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .expect("ffmpeg")
}

/// Make the capture once; every test replays it.
fn synth() -> &'static Synth {
    SYNTH.get_or_init(|| {
        let root = root();
        let _ = fs::remove_dir_all(&root);
        let capture = root.join("20261221-130500");
        let phone = root.join("phone");
        let k = truth_k();
        let laser = Some(truth_plane());
        fs::create_dir_all(capture.join("calibration")).unwrap();
        fs::create_dir_all(phone.join("engine")).unwrap();
        // the phone's camera is calibrated already: the snapshot holds it
        let intr = IntrinsicsFile {
            fx: k.fx,
            fy: k.fy,
            cx: k.cx,
            cy: k.cy,
            dist: k.dist.to_vec(),
            calibrated: true,
            width: W as u32,
            height: H as u32,
            camera_id: Some("test".into()),
            focus_diopters: None,
            rms_px: Some(0.1),
        };
        config::save_intrinsics(&phone.join("engine"), &intr).unwrap();
        config::save_intrinsics(&capture.join("calibration"), &intr).unwrap();

        let mut e = Engine::new(phone.join("engine")).unwrap();
        let open = json!({"path": capture.join("engine.jsonl"), "app_version": "e2e"});
        assert_eq!(e.command(cmd::LOG_OPEN, &open.to_string()), "ok");
        e.configure(r#"{"camera":{"id":"test","timestamp_source":"realtime"}}"#).unwrap();

        let film = ffmpeg_available();
        if !film {
            eprintln!("no ffmpeg on the PATH: the capture has no film");
        }
        let (plain, blocked) = (Renderer::new(), Renderer::with_block(BLOCK));
        let views: Vec<(bool, Pose)> = plane_views().into_iter().map(|p| (false, p)).chain(scan_views().into_iter().map(|p| (true, p))).collect();
        let n_plane = plane_views().len();

        // the IMU: a phone held still for the gyroscope (a small bias), gravity
        // for the accelerometer, at 200 Hz over the whole capture and beyond
        let end = T0 + views.len() as i64 * FRAME_NS;
        let imu: Vec<(i64, i32, [f32; 3])> = (0..)
            .map(|i| T0 - 500_000_000 + i * 5_000_000)
            .take_while(|&t| t < end + 500_000_000)
            .flat_map(|t| [(t, KIND_GYRO, [0.001, -0.002, 0.0005]), (t + 1_000_000, KIND_ACCEL, [0.0, 9.81, 0.3])])
            .collect();
        let head = imu_record::header(json!({
            "requested_hz": 200, "camera_timestamp_source": "realtime", "boot_minus_mono_ns": null,
            "sensors": [{"kind": 1, "name": "gyro"}, {"kind": 2, "name": "accel"}], "chunk": 1, "dropped": 0,
        }));
        let mut rec = ImuRecorder::create(&capture.join("imu_0001.bin"), &head).unwrap();
        for &(t, kind, v) in &imu {
            rec.write(kind as u32, t, v).unwrap();
        }
        rec.finish().unwrap();
        let mut fed = 0;
        let mut imu_given = 0;

        let mut frames = Vec::new();
        let mut clip: Option<ClipWriter> = None;
        let (mut clips, mut processed) = (0, 0);
        let mut chunk: Option<(Child, Vec<Value>)> = None;
        let mut chunks = 0;
        let finish_chunk = |chunk: &mut Option<(Child, Vec<Value>)>, chunks: &mut u32| {
            if let Some((mut child, recs)) = chunk.take() {
                drop(child.stdin.take());
                assert!(child.wait().unwrap().success());
                *chunks += 1;
                let lines: Vec<String> = recs.iter().map(Value::to_string).collect();
                let sidecar = format!(
                    "{{\"chunk\":{0},\"file\":\"video_{0:04}.mp4\",\"codec\":\"video/avc\",\"size\":[{W},{H}],\"frames\":[\n{1}\n]}}\n",
                    chunks,
                    lines.join(",\n")
                );
                fs::write(capture.join(format!("video_{chunks:04}.json")), sidecar).unwrap();
            }
        };
        for (i, (scan, p)) in views.iter().enumerate() {
            let ts = T0 + i as i64 * FRAME_NS;
            if i == n_plane {
                // the board is moved off the plane's calibration and the block set on it
                e.command(cmd::PLANE_STOP, "");
                let s = json!({"dir": phone.join("sessions").join("s1"), "session_id": "s1",
                               "started_utc": "2026-12-21T12:05:00Z", "photos": false, "fresh": true});
                assert!(e.command(cmd::PHOTOS_START, &s.to_string()).starts_with("photos on"));
                assert_eq!(e.command(cmd::SCAN_START, ""), "scanning…");
            } else if i == 0 {
                e.command(cmd::PLANE_START, "");
            }
            let rgb = if *scan { blocked.render_rgb(&k, p, laser) } else { plain.render_rgb(&k, p, laser) };
            if film {
                if i == 0 || i == n_plane {
                    finish_chunk(&mut chunk, &mut chunks);
                    chunk = Some((encoder(&capture.join(format!("video_{:04}.mp4", chunks + 1))), Vec::new()));
                }
                let (child, recs) = chunk.as_mut().unwrap();
                child.stdin.as_mut().unwrap().write_all(&rgb).unwrap();
                // the synthetic camera's shutter is global: no skew, which the engine would correct for
                recs.push(json!({"ts_ns": ts, "frame_number": 4000 + i, "exposure_ns": 4000000, "iso": 200,
                                 "skew_ns": 0, "duration_ns": FRAME_NS, "focus_diopters": null,
                                 "physical_id": null, "focal_length_mm": 5.43, "lens_state": "stationary", "intrinsic": null}));
            }
            let skip = i % SKIP_EVERY == SKIP_EVERY - 1;
            frames.push(Shot { ts, pose: *p, processed: !skip, live_cam: None });
            if skip {
                continue;
            }
            // the samples drained before the frame, kind 1 then kind 2
            let upto = imu.partition_point(|s| s.0 <= ts + IMU_LATENCY_NS);
            for kind in [KIND_GYRO, KIND_ACCEL] {
                let batch: Vec<_> = imu[fed..upto].iter().filter(|s| s.1 == kind).collect();
                let t: Vec<i64> = batch.iter().map(|s| s.0).collect();
                let v: Vec<f32> = batch.iter().flat_map(|s| s.2).collect();
                e.imu_samples(kind, &t, &v);
                imu_given += t.len();
            }
            fed = upto;
            let yuv = Yuv::from_rgb(&rgb, W, H);
            let f = I420 { w: yuv.w, h: yuv.h, y: yuv.y.clone(), u: yuv.u.clone(), v: yuv.v.clone() };
            if processed % CLIP_FRAMES == 0 {
                if let Some(c) = clip.take() {
                    c.finish().unwrap();
                }
                clips += 1;
                let head = json!({"chunk": clips, "source": "analysis", "camera_id": "test", "range": "full", "standard": "bt601"});
                clip = Some(ClipWriter::create(&capture.join(format!("yuv_{clips:04}.bin")), &head).unwrap());
            }
            clip.as_mut().unwrap().write(ts, &f).unwrap();
            processed += 1;
            let o = e.process(&yuv.frame(), ts).unwrap();
            let found = o[h::DETECTED] == 1.0;
            frames.last_mut().unwrap().live_cam = found.then(|| [o[h::CAM_X], o[h::CAM_Y], o[h::CAM_Z]].map(f64::from));
            e.clear_events();
        }
        finish_chunk(&mut chunk, &mut chunks);
        clip.take().unwrap().finish().unwrap();
        e.command(cmd::SCAN_STOP, "");
        let stop = e.command(cmd::PHOTOS_STOP, "");
        eprintln!("phone: {stop}");
        let export = e.command(cmd::EXPORT_PLY, &phone.join("export.ply").display().to_string());
        assert!(export.starts_with("exported"), "{export}");
        assert_eq!(e.command(cmd::LOG_CLOSE, ""), "ok");

        let meta = json!({
            "schema": "easyscanner.capture.v1",
            "capture_id": "20261221-130500",
            "started_utc": "2026-12-21T12:05:00Z",
            "record": {"mode": "device", "writer": {"app": "easyscanner", "version": "e2e"}, "chunk_s": 5, "fps": 30,
                       "imu_hz": 200, "film": film, "stills": false, "engine_log": true, "yuv": true,
                       "analysis_size": [W, H], "rec_id": null, "stream_id": null, "address": null,
                       "session_id": "s1", "notes": []},
            "device": {"platform": "android", "manufacturer": "synth", "model": "renderer", "sdk": 34, "app_version": "e2e"},
            "clocks": {"timestamp_source": "realtime", "video_timebase": if film { json!("sensor") } else { Value::Null },
                       "boot_minus_mono_ns": 0, "reference": null},
            "camera": if film { json!({"camera_id": "test", "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us",
                                       "video_size": [W, H], "fps": 30, "codec": "video/avc", "chunk_s": 5,
                                       "sensor_orientation": 90, "exposure_ns": 4000000, "iso": 200,
                                       "focus_diopters": null, "intrinsics": null}) } else { Value::Null },
            "imu": {"requested_hz": 200, "sensors": [{"kind": 1, "name": "gyro"}, {"kind": 2, "name": "accel"}]},
            "calibration": {"files": ["live_intrinsics.json"], "complete": true},
        });
        fs::write(capture.join("capture.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
        let run = json!({"ended_utc": "2026-12-21T12:06:00Z", "outcome": "done", "reason": "", "video_chunks": chunks,
                         "clock_chunks": 0, "imu_chunks": 1, "imu_samples": imu.len(), "imu_dropped": 0,
                         "stills": 0, "engine_frames": processed, "yuv_chunks": clips, "yuv_frames": processed});
        fs::write(capture.join("run.json"), run.to_string()).unwrap();
        Synth { capture, phone, frames, imu_given, film }
    })
}

/// Run `easyscanner-host` with `args`; its summary.
fn host(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_easyscanner-host")).args(args).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    eprintln!("{text}{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "easyscanner-host {args:?} failed");
    text
}

/// A capture folder beside the synthetic one without the files named, its
/// other files linked.
fn without(name: &str, drop: &[&str]) -> PathBuf {
    let s = synth();
    let to = root().join(name).join("20261221-130500");
    let _ = fs::remove_dir_all(to.parent().unwrap());
    fs::create_dir_all(to.join("calibration")).unwrap();
    for e in fs::read_dir(&s.capture).unwrap().flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if e.path().is_dir() {
            for f in fs::read_dir(e.path()).unwrap().flatten() {
                fs::copy(f.path(), to.join(&n).join(f.file_name())).unwrap();
            }
        } else if !drop.iter().any(|d| n == *d || (d.ends_with('*') && n.starts_with(d.trim_end_matches('*')))) {
            fs::hard_link(e.path(), to.join(&n)).or_else(|_| fs::copy(e.path(), to.join(&n)).map(|_| ())).unwrap();
        }
    }
    to
}

fn lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// How a replay's poses compare with the truth, and with what the phone's
/// engine found on its own frames.
struct PoseError {
    /// Frames the board was found in.
    n: usize,
    /// The camera's distance from the truth: the largest, the rms.
    worst: f64,
    rms: f64,
    /// Share of the frames within the engine's end-to-end tolerance (camera
    /// within 1.5 mm, reprojection under 0.5 px).
    within: f64,
    /// The camera's distance from where the phone's engine put it: the largest, the rms.
    live_worst: f64,
    live_rms: f64,
}

fn pose_error(results: &Path) -> PoseError {
    let s = synth();
    let (mut worst, mut sum2, mut n, mut ok) = (0.0f64, 0.0, 0, 0);
    let (mut live_worst, mut live2, mut nl) = (0.0f64, 0.0, 0);
    for r in lines(results) {
        let Some(cam) = r["cam_mm"].as_array() else { continue };
        let ts = r["ts_ns"].as_i64().unwrap();
        let shot = s.frames.iter().find(|f| f.ts == ts).unwrap();
        let got: V3 = [cam[0].as_f64().unwrap(), cam[1].as_f64().unwrap(), cam[2].as_f64().unwrap()];
        let err = norm(sub(got, shot.pose.camera_position()));
        worst = worst.max(err);
        sum2 += err * err;
        n += 1;
        ok += (err < 1.5 && r["reproj_px"].as_f64().unwrap() < 0.5) as usize;
        if let Some(live) = shot.live_cam {
            let d = norm(sub(got, live));
            live_worst = live_worst.max(d);
            live2 += d * d;
            nl += 1;
        }
    }
    let rms = |s: f64, n: usize| (s / n.max(1) as f64).sqrt();
    PoseError { n, worst, rms: rms(sum2, n), within: ok as f64 / n.max(1) as f64, live_worst, live_rms: rms(live2, nl) }
}

/// The engine's end-to-end tolerance on the frames the board was found in:
/// all but a few of them (the views the phone's own engine has outside it
/// too, an extreme tilt or corners at the block's edge), and none far off.
fn assert_poses(p: &PoseError, logged: usize) {
    assert!(p.n >= logged * 9 / 10, "the board was found in {} of {logged} frames", p.n);
    assert!(p.within >= 0.95, "{:.1} % of the frames within 1.5 mm and 0.5 px", p.within * 100.0);
    assert!(p.rms < 0.75 && p.worst < 3.0, "camera rms {:.2} mm, worst {:.2} mm", p.rms, p.worst);
}

/// The plane an engine saved, against the truth: degrees, mm.
fn plane_error(dir: &Path) -> (f64, f64) {
    let p = config::load_plane(dir, "test").expect("a laser plane");
    let (n, d) = truth_plane();
    (dot(p.n, n).abs().min(1.0).acos().to_degrees(), (p.d - d).abs())
}

/// `laser.ply`'s points (board-centred, Z up over the board) against the
/// block's top: the count, rms and largest distance, and the share off the
/// top's outline by more than 1.5 mm.
fn cloud_error(ply: &Path) -> (usize, f64, f64, f64) {
    let b = fs::read(ply).unwrap();
    let end = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    let head = String::from_utf8_lossy(&b[..end]);
    let n: usize = head.lines().find_map(|l| l.strip_prefix("element vertex ")).unwrap().parse().unwrap();
    let (cx, cy) = (144.0, 144.0);
    let (mut sum2, mut worst, mut outside) = (0.0f64, 0.0f64, 0);
    for i in 0..n {
        let r = &b[end + 15 * i..end + 15 * i + 12];
        let f = |j: usize| f32::from_le_bytes(r[4 * j..4 * j + 4].try_into().unwrap()) as f64;
        let (x, y, z) = (f(0) + cx, cy - f(1), f(2));
        let dz = z - BLOCK.height_mm;
        sum2 += dz * dz;
        worst = worst.max(dz.abs());
        let off = (BLOCK.x[0] - x).max(x - BLOCK.x[1]).max(BLOCK.y[0] - y).max(y - BLOCK.y[1]);
        outside += (off > 1.5) as usize;
    }
    (n, (sum2 / n.max(1) as f64).sqrt(), worst, outside as f64 / n.max(1) as f64)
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

/// The summary's "as logged" counts: (equal, of) for events and check.
fn as_logged(summary: &str) -> ((usize, usize), (usize, usize), (usize, usize)) {
    let l = summary.lines().find(|l| l.trim_start().starts_with("as logged:")).expect("an as-logged line");
    let nums: Vec<usize> = l.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).map(|t| t.parse().unwrap()).collect();
    ((nums[0], nums[1]), (nums[2], nums[3]), (nums[4], nums[5]))
}

#[test]
fn a_logged_run_replays_exactly_from_its_raw_frames() {
    let s = synth();
    let out = root().join("raw.replay");
    // the default source: the raw frames, which hold every frame the engine got
    let summary = host(&["replay", s.capture.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    let logged = s.frames.iter().filter(|f| f.processed).count();
    assert!(summary.contains(&format!("fresh, {logged} frames logged): {logged} processed ({logged} raw, 0 film), 0 in no file")), "{summary}");
    let (evs, check, answers) = as_logged(&summary);
    assert_eq!((evs, check), ((logged, logged), (logged, logged)), "every frame's events and check as logged");
    assert_eq!(answers.0, answers.1, "every command answered as logged");
    assert!(summary.contains(&format!("IMU samples given: {}", s.imu_given)), "{summary}");

    // the same pixels and inputs: the same plane, the same cloud, to the bit
    assert_eq!(
        fs::read(out.join("engine/laser_plane.json")).unwrap(),
        fs::read(s.phone.join("engine/laser_plane.json")).unwrap()
    );
    let ply = out.join("sessions/s1/laser.ply");
    assert_eq!(fs::read(&ply).unwrap(), fs::read(s.phone.join("sessions/s1/laser.ply")).unwrap());
    assert_eq!(fs::read(out.join("exports/export.ply")).unwrap(), fs::read(s.phone.join("export.ply")).unwrap());
    assert_eq!(lines(&out.join("sessions/s1/frames.jsonl")), lines(&s.phone.join("sessions/s1/frames.jsonl")));
    // the replay's own log: a fresh engine, frames from the raw frames
    let own = lines(&out.join("engine.jsonl"));
    assert_eq!((own[0]["fresh"].as_bool(), own.last().unwrap()["frames"].as_u64()), (Some(true), Some(logged as u64)));
    assert!(own.iter().filter(|l| l["k"] == "frame").all(|l| l["src"] == "analysis"));

    // and the truth
    let p = pose_error(&out.join("results.jsonl"));
    let (ang, dd) = plane_error(&out.join("engine"));
    let (pts, z_rms, z_worst, outside) = cloud_error(&ply);
    eprintln!(
        "raw replay: camera {:.2} mm rms from the truth, {:.2} at worst, {:.1} % of {} frames within the e2e tolerance, \
         {:.3} mm from the phone's at worst; plane {ang:.3}° / {dd:.2} mm; cloud {pts} points, height rms {z_rms:.2} mm, \
         worst {z_worst:.2} mm, {:.1} % off the top",
        p.rms, p.worst, p.within * 100.0, p.n, p.live_worst, outside * 100.0
    );
    // results.jsonl rounds to 0.001 mm
    assert!(p.live_worst < 0.001, "the phone's poses: {} mm off", p.live_worst);
    assert_poses(&p, logged);
    assert!(ang < 0.5 && dd < 1.5, "plane {ang}° {dd} mm");
    assert!(pts >= 1000, "{pts} points");
    assert!(z_worst < 1.5 && outside < 0.01, "height worst {z_worst:.2} mm, {outside} off the top");
}

/// The frames fitted to each other beside the engine: what the engine does
/// and writes is the same to the bit, and the fitted scan lies nearer to the
/// truth. On the way or only at the end, the files are the same.
#[test]
fn the_frames_are_fitted_beside_the_engine_not_in_it() {
    let s = synth();
    let mut files = Vec::new();
    for when in ["live", "end"] {
        let out = root().join(format!("{when}.replay"));
        let summary = host(&["replay", s.capture.to_str().unwrap(), "--out", out.to_str().unwrap(), "--adjust", when]);
        let ((ev, evs), (check, checks), (answer, answers)) = as_logged(&summary);
        assert_eq!((ev, check, answer), (evs, checks, answers), "the engine ran as without a fit");
        let session = out.join("sessions/s1");
        for f in ["laser.ply", "scan.ply"] {
            assert_eq!(fs::read(session.join(f)).unwrap(), fs::read(s.phone.join("sessions/s1").join(f)).unwrap(), "{f}");
        }
        let ((n0, engine), (n, fitted)) = (scan_band(&session.join("scan.ply")), scan_band(&session.join("scan_adjusted.ply")));
        let said: Value = serde_json::from_slice(&fs::read(session.join("adjust.json")).unwrap()).unwrap();
        eprintln!("{when}: the block's top: the engine's {n0} points in a band of {engine:.3} mm, the fit's {n} in {fitted:.3}; {}", said["adjusted"]);
        assert!(fitted < 0.9 * engine && n * 10 >= n0 * 9, "{n} points in {fitted:.3} mm, the engine's {n0} in {engine:.3}");
        // a flat top tells nothing of the laser plane
        assert!(!session.join("scan_adjusted_laser.ply").exists() && said["adjusted_laser"]["not_done"].is_string());
        assert!(said["adjusted"]["fit"]["frames"].as_u64().unwrap() > 100 && said["adjusted"]["points"] == json!(n));
        // the export too, beside the engine's
        assert!(out.join("exports/export_adjusted.ply").exists() && out.join("exports/export_adjust.json").exists());
        files.push(fs::read(session.join("scan_adjusted.ply")).unwrap());
    }
    assert!(files[0] == files[1], "the fits on the way changed the last one");
}

#[test]
fn the_film_replays_close_to_the_truth_needs_ffmpeg() {
    let s = synth();
    if !s.film {
        eprintln!("SKIPPED: needs ffmpeg and ffprobe on the PATH");
        return;
    }
    let out = root().join("film.replay");
    let summary = host(&["replay", s.capture.to_str().unwrap(), "--out", out.to_str().unwrap(), "--source", "film"]);
    let logged = s.frames.iter().filter(|f| f.processed).count();
    assert!(summary.contains(&format!("{logged} processed (0 raw, {logged} film), 0 in no file")), "{summary}");
    let own = lines(&out.join("engine.jsonl"));
    assert!(own.iter().filter(|l| l["k"] == "frame").all(|l| l["src"] == "film"));
    let (evs, check, answers) = as_logged(&summary);
    let p = pose_error(&out.join("results.jsonl"));
    let (ang, dd) = plane_error(&out.join("engine"));
    let (live_ang, live_dd) = plane_error(&s.phone.join("engine"));
    let (pts, z_rms, z_worst, outside) = cloud_error(&out.join("sessions/s1/laser.ply"));
    let (live_pts, live_rms, live_z_worst, _) = cloud_error(&s.phone.join("sessions/s1/laser.ply"));
    let film_bytes: u64 = fs::read_dir(&s.capture)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".mp4"))
        .map(|e| e.metadata().unwrap().len())
        .sum();
    let bpp = film_bytes as f64 * 8.0 / (s.frames.len() * W * H) as f64;
    eprintln!(
        "film replay (libx264, {bpp:.2} bit per pixel, limited-range BT.709): as logged: events {}/{}, check {}/{}, answers {}/{}\n\
         \x20 camera from the truth: rms {:.2} mm, worst {:.2} mm, {:.1} % of {} frames within the e2e tolerance\n\
         \x20 camera from the phone's own result on the same frame: rms {:.3} mm, worst {:.3} mm\n\
         \x20 plane from the truth: {ang:.4}° / {dd:.3} mm (the phone's: {live_ang:.4}° / {live_dd:.3} mm)\n\
         \x20 cloud: {pts} points (the phone's {live_pts}), height from the truth rms {z_rms:.3} mm, worst {z_worst:.2} mm \
         (the phone's {live_rms:.3}, {live_z_worst:.2}), {:.2} % off the top",
        evs.0, evs.1, check.0, check.1, answers.0, answers.1, p.rms, p.worst, p.within * 100.0, p.n, p.live_rms, p.live_worst,
        outside * 100.0
    );
    assert_poses(&p, logged);
    // the film's frames give the engine nearly what the phone's raw frames gave it
    assert!(p.live_rms < 0.3 && p.live_worst < 3.0, "from the phone's own poses: rms {:.3} mm, worst {:.3} mm", p.live_rms, p.live_worst);
    assert!(ang < 0.5 && dd < 1.5, "plane {ang}° {dd} mm");
    assert!(pts >= 1000, "{pts} points");
    assert!(z_worst < 1.5 && outside < 0.01, "height worst {z_worst:.2} mm, {outside} off the top");
}

#[test]
fn without_a_log_a_script_checks_the_camera_calibrates_the_plane_and_scans() {
    let s = synth();
    let cap = without("script", &["engine.jsonl"]);
    let out = root().join("script.replay");
    let summary = host(&["replay", cap.to_str().unwrap(), "--out", out.to_str().unwrap(), "--source", "raw"]);
    let steps = summary.lines().find(|l| l.starts_with("scripted run")).expect("a scripted run");
    assert!(steps.contains("calib done at frame") && steps.contains("plane done at frame") && steps.contains("scan from frame"), "{summary}");
    assert!(summary.contains("camera calibration verified"), "{summary}");
    let processed = s.frames.iter().filter(|f| f.processed).count();
    assert!(summary.contains(&format!("{processed} frames ({processed} raw, 0 film), 0 in no file")), "{summary}");
    // the camera's clock is the IMU's: every sample up to 50 ms past the last frame
    let last = s.frames.iter().filter(|f| f.processed).map(|f| f.ts).max().unwrap();
    let imu = imu_record::read(&cap.join("imu_0001.bin")).unwrap().1;
    let given = imu.iter().filter(|r| r.t_ns <= last + 50_000_000).count();
    assert!(summary.contains(&format!("IMU samples given: {given}")), "{summary}");

    let (ang, dd) = plane_error(&out.join("engine"));
    let (pts, z_rms, z_worst, outside) = cloud_error(&out.join("sessions/s1/laser.ply"));
    eprintln!("scripted run: plane {ang:.3}° / {dd:.2} mm; cloud {pts} points, height rms {z_rms:.2} mm, worst {z_worst:.2} mm");
    assert!(ang < 0.5 && dd < 1.5, "plane {ang}° {dd} mm");
    assert!(pts >= 1000, "{pts} points");
    assert!(z_worst < 1.5 && outside < 0.01, "height worst {z_worst:.2} mm, {outside} off the top");
    // a replay never writes into its capture, nor over another's folder
    let inside = cap.join("replay");
    let refused = Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
        .args(["replay", cap.to_str().unwrap(), "--out", inside.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!refused.status.success() && !inside.exists());
    let again = Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
        .args(["replay", cap.to_str().unwrap(), "--out", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&again.stderr).contains("is not empty"));
}

/// Without a log, a capture's frames go to the engine without their
/// capture metadata, as its own engine had them; `--sidecar-meta` gives each
/// its film sidecar record's exposure, skew and duration.
#[test]
fn without_a_log_the_sidecars_metadata_is_given_only_when_asked_needs_ffmpeg() {
    let s = synth();
    if !s.film {
        eprintln!("SKIPPED: needs ffmpeg and ffprobe on the PATH");
        return;
    }
    let cap = without("sidecar-meta", &["engine.jsonl"]);
    let metas = |flag: Option<&str>| {
        let out = root().join(format!("sidecar-meta-{}.replay", flag.is_some()));
        let mut args = vec!["replay", cap.to_str().unwrap(), "--out", out.to_str().unwrap(), "--script", "scan"];
        args.extend(flag);
        host(&args);
        let frames: Vec<Value> = lines(&out.join("engine.jsonl")).into_iter().filter(|l| l["k"] == "frame").collect();
        assert!(frames.len() > 100, "{} frames", frames.len());
        frames.into_iter().map(|l| l.get("meta").cloned()).collect::<Vec<_>>()
    };
    assert!(metas(None).iter().all(Option::is_none), "a frame was given metadata it was not asked for");
    let given = metas(Some("--sidecar-meta"));
    let expect = json!({"exposure_ns": 4000000, "skew_ns": 0, "duration_ns": FRAME_NS});
    assert!(given.iter().all(|m| m.as_ref() == Some(&expect)), "{:?}", given.iter().find(|m| m.as_ref() != Some(&expect)));
}

/// A logged run whose engine solved the camera's calibration on its own
/// thread: the replay takes every outcome up at the frame the phone's
/// engine did, so it replays exactly, however fast this machine solves.
#[test]
fn a_logged_calibration_solve_is_taken_up_where_the_phone_took_it() {
    // not in root(): the first test that needs the synthetic capture empties that while this one runs
    let base = std::env::temp_dir().join(format!("easyscanner-host-solve-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let capture = base.join("20261221-140000");
    let phone = base.join("phone");
    fs::create_dir_all(&capture).unwrap();
    fs::create_dir_all(&phone).unwrap();
    let k = truth_k();
    let mut e = Engine::new(phone.clone()).unwrap();
    let open = json!({"path": capture.join("engine.jsonl"), "app_version": "e2e"});
    assert_eq!(e.command(cmd::LOG_OPEN, &open.to_string()), "ok");
    // a guess 8 % off: the camera is calibrated in the run
    let cfg = json!({"camera": {"id": "test", "timestamp_source": "realtime",
                     "guess": {"fx": k.fx * 1.08, "fy": k.fy * 1.08, "cx": k.cx, "cy": k.cy, "dist": [0, 0, 0, 0, 0], "width": W, "height": H}}});
    e.configure(&cfg.to_string()).unwrap();
    e.command(cmd::CALIB_START, "");
    let r = Renderer::new();
    let views = viewpoints(80);
    let mut clip = ClipWriter::create(&capture.join("yuv_0001.bin"), &json!({"chunk": 1, "source": "analysis", "range": "full", "standard": "bt601"})).unwrap();
    let (mut i, mut after) = (0usize, None);
    let start = std::time::Instant::now();
    // until 20 frames after the calibration was saved
    while after.is_none_or(|n: usize| n < 20) && start.elapsed() < std::time::Duration::from_secs(120) {
        let ts = T0 + i as i64 * FRAME_NS;
        let yuv = r.render(&k, &views[i % views.len()], None);
        i += 1;
        clip.write(ts, &I420 { w: yuv.w, h: yuv.h, y: yuv.y.clone(), u: yuv.u.clone(), v: yuv.v.clone() }).unwrap();
        let o = e.process(&yuv.frame(), ts).unwrap();
        if o[h::EVENTS] as u32 & easyscanner_engine::ev::INTRINSICS_SAVED != 0 {
            after = Some(0);
        }
        e.clear_events();
        after = after.map(|n| n + 1);
    }
    clip.finish().unwrap();
    assert!(after.is_some(), "the phone's engine never saved a calibration");
    assert_eq!(e.command(cmd::LOG_CLOSE, ""), "ok");
    let meta = json!({"schema": "easyscanner.capture.v1", "capture_id": "20261221-140000",
                      "record": {"mode": "device", "writer": {"app": "easyscanner", "version": "e2e"}, "yuv": true, "engine_log": true},
                      "clocks": {"timestamp_source": "realtime"}, "calibration": {"files": [], "complete": true}});
    fs::write(capture.join("capture.json"), meta.to_string()).unwrap();
    let solves = lines(&capture.join("engine.jsonl")).iter().filter(|l| l.get("solve").is_some()).count();
    assert!(solves >= 1);

    let out = base.join("replay");
    let summary = host(&["replay", capture.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    let (evs, check, answers) = as_logged(&summary);
    assert_eq!((evs.0, check.0, answers.0), (evs.1, check.1, answers.1), "{summary}");
    assert_eq!(evs.1, i, "{summary}");
    assert!(summary.contains(&format!("calibration solves taken up as logged: {solves}/{solves}")), "{summary}");
    // the same solve over the same views: equal to OpenCV's last digits (its reductions run in parallel)
    let (a, b) = (config::load_intrinsics(&out.join("engine"), "test").unwrap(), config::load_intrinsics(&phone, "test").unwrap());
    for (x, y) in [(a.fx, b.fx), (a.fy, b.fy), (a.cx, b.cx), (a.cy, b.cy)].into_iter().chain(a.dist.iter().copied().zip(b.dist.iter().copied())) {
        assert!((x - y).abs() <= 1e-9 * x.abs().max(1.0), "{a:?} vs {b:?}");
    }
}

/// A device capture's log opens with its scan session, on an engine that has
/// run (`fresh: false`): with the capture's calibration/ snapshot it is
/// replayed without --force, from the snapshot, and the summary says so.
#[test]
fn a_log_opened_on_a_used_engine_replays_from_the_calibration_snapshot() {
    let s = synth();
    let cap = without("not-fresh", &["engine.jsonl"]);
    let text = fs::read_to_string(s.capture.join("engine.jsonl")).unwrap();
    let (first, rest) = text.split_once('\n').unwrap();
    let mut open: Value = serde_json::from_str(first).unwrap();
    open["fresh"] = json!(false);
    fs::write(cap.join("engine.jsonl"), format!("{open}\n{rest}")).unwrap();
    let out = root().join("not-fresh.replay");
    let _ = fs::remove_dir_all(&out);
    let summary = host(&["replay", cap.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    let logged = s.frames.iter().filter(|f| f.processed).count();
    assert!(summary.contains(&format!("(not fresh: started from calibration/, {logged} frames logged)")), "{summary}");
    assert!(summary.contains("started from the calibration/ snapshot") && summary.contains("every frame is as logged"), "{summary}");
    let (evs, check, _) = as_logged(&summary);
    assert_eq!((evs, check), ((logged, logged), (logged, logged)));
}
