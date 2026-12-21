//! The film of the app's live end-to-end test (`LiveHostE2eTest.kt` in
//! `android/app/src/test/`): the app's own stream code, run on the JVM,
//! streams it to this crate's `easyscanner-host` as a phone's camera and
//! hardware encoder would hand it over. Neither runs off a phone, so this
//! film is what they would have made.
//!
//! The film is `tests/live_e2e.rs`'s: the engine's synthetic camera
//! (`easyscanner_engine::synth`, 1280 x 960, 30 frames a second) sees the
//! ChArUco board from known poses while the camera calibration is checked
//! and the laser plane calibrated, then a block on the board swept by the
//! stripe from four directions. FFmpeg's libx264 encodes it as a phone's
//! encoder does for a stream: no B-frames, a key frame a second, and the
//! parameter sets in front of every key frame (the app asks for
//! `KEY_PREPEND_HEADER_TO_SYNC_FRAMES`).
//!
//! `cargo run --release -p easyscanner-host --example live-e2e-film -- <dir>`
//! writes into `<dir>`:
//!
//! - `film.h264`: the codec configuration (SPS, PPS), then every frame's
//!   access unit, Annex B, back to back;
//! - `film.json`: where each of them is in `film.h264`, whether a frame is a
//!   key frame, the camera's position in the board frame (mm) and whether
//!   the block is on the board; the first frame of the scan; the truth (the
//!   camera model, the laser plane, the block); and `live_intrinsics.json`
//!   as the app holds it for camera `0`.
//!
//! Needs `ffmpeg` with libx264 on the PATH.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;

use easyscanner_engine::synth::{Block, FRAME_NS, H, Renderer, W, pose, truth_k, truth_plane, viewpoints};
use easyscanner_host::annexb::{self, Codec};
use scan_algo::config::IntrinsicsFile;
use scan_algo::geom::{Pose, dot, mat_vec};
use serde_json::{Value, json};

/// The block of `tests/live_e2e.rs`.
const BLOCK: Block = Block { x: [117.0, 171.0], y: [117.0, 171.0], height_mm: 40.0 };
const FPS: u32 = 30;
/// The camera the film is of, as the app names it.
const CAMERA_ID: &str = "0";

/// The board while the camera calibration is checked and the laser plane
/// calibrated, then the block swept by the stripe from four directions, as
/// `tests/live_e2e.rs` has them: (the block on the board, the board's pose).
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

fn main() {
    let Some(dir) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: live-e2e-film <dir>");
        std::process::exit(2);
    };
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let (views, scan_from) = views();

    // libx264 as a phone's encoder writes a stream: no B-frames, a key frame a
    // second, SPS and PPS before every key frame, limited-range BT.709; the
    // access unit delimiters only to cut the units, and dropped
    let mut c = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{H}"), "-r", &FPS.to_string(), "-i", "-"])
        .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"])
        .args(["-c:v", "libx264", "-preset", "fast", "-b:v", "18M", "-maxrate", "24M", "-bufsize", "36M", "-bf", "0", "-g", &FPS.to_string()])
        .args(["-x264-params", "aud=1:scenecut=0:repeat-headers=1"])
        .args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
        .args(["-f", "h264", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("ffmpeg with libx264 on the PATH");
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
    assert!(c.wait().unwrap().success(), "ffmpeg failed");

    // cut at the delimiters; the first unit's SPS and PPS are the codec configuration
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
        let u = units.last_mut().expect("an access unit delimiter first");
        u.extend_from_slice(&[0, 0, 0, 1]);
        u.extend_from_slice(nal);
    }
    assert_eq!(units.len(), views.len(), "one access unit per frame");

    let mut bytes = config.clone();
    let mut frames = Vec::new();
    for (au, (scan, p)) in units.iter().zip(&views) {
        let key = annexb::nals(au).iter().any(|n| Codec::Avc.nal_type(n) == 5);
        let head = annexb::nals(au).first().map(|n| Codec::Avc.nal_type(n));
        assert!(!key || head == Some(7), "a key frame begins with its SPS");
        frames.push(json!({"at": bytes.len(), "len": au.len(), "key": key, "block": scan, "camera_mm": p.camera_position()}));
        bytes.extend_from_slice(au);
    }
    let k = truth_k();
    let intrinsics = serde_json::to_value(IntrinsicsFile {
        fx: k.fx,
        fy: k.fy,
        cx: k.cx,
        cy: k.cy,
        dist: k.dist.to_vec(),
        calibrated: true,
        width: W as u32,
        height: H as u32,
        camera_id: Some(CAMERA_ID.into()),
        focus_diopters: None,
        rms_px: Some(0.1),
    })
    .unwrap();
    let (n, d) = truth_plane();
    let film = json!({
        "schema": "easyscanner.live-e2e-film.v1",
        "width": W, "height": H, "fps": FPS, "frame_ns": FRAME_NS, "codec": "video/avc",
        "camera_id": CAMERA_ID,
        "config": {"at": 0, "len": config.len()},
        "scan_from": scan_from,
        "frames": frames,
        "truth": {
            "k": {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "dist": k.dist},
            "plane": {"n": n, "d": d},
            "block": {"x": BLOCK.x, "y": BLOCK.y, "height_mm": BLOCK.height_mm},
        },
        "live_intrinsics.json": intrinsics,
    });
    std::fs::write(dir.join("film.h264"), &bytes).unwrap();
    let text = serde_json::to_string_pretty(&film).unwrap();
    std::fs::write(dir.join("film.json"), text + "\n").unwrap();
    let keys = film["frames"].as_array().unwrap().iter().filter(|f| f["key"] == Value::Bool(true)).count();
    println!("{} frames ({keys} key frames, the scan from {scan_from}), {} bytes, into {}", views.len(), bytes.len(), dir.display());
}
