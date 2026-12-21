//! `easyscanner-host record` end to end: the binary drives a fake phone in
//! hosted mode (`tests/fake_phone`) whose synthetic camera films the
//! ChArUco board from known poses with a known laser plane, then a block on
//! it; the host locks, takes stills, films five seconds with itself as the
//! clock reference, fetches and checks every file, writes the capture and
//! replays it. What the replay recovers — the camera calibration verified,
//! the poses, the laser plane, the block's top — is checked against the
//! truth the fake phone rendered from, with the engine's end-to-end
//! tolerances.
//!
//! The film is H.264 made by FFmpeg when `ffmpeg` and `ffprobe` are on the
//! PATH, else raw frames (which a real phone never serves, so the test says
//! so).

mod fake_phone;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use easyscanner_engine::synth::{pose, truth_plane, viewpoints};
use easyscanner_host::capture::Capture;
use easyscanner_host::film::ffmpeg_available;
use fake_phone::{BLOCK, FakePhone, FilmKind, Options};
use scan_algo::config;
use scan_algo::geom::{Pose, dot, mat_vec, norm, sub};
use serde_json::Value;

fn root(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-host-record-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// The board while the laser plane is calibrated, then the block swept by
/// the stripe from four directions (as `replay_e2e.rs`).
fn script() -> Vec<(bool, Pose)> {
    let (n, d) = truth_plane();
    let mut v: Vec<(bool, Pose)> = viewpoints(56).into_iter().map(|p| (false, p)).collect();
    for ay in [-0.24, -0.08, 0.08, 0.24] {
        let r = pose(440.0, 0.42, ay, 0.1, [0.0, 0.0]).r;
        let top = mat_vec(&r, [0.0, 0.0, -BLOCK.height_mm]);
        let x = (d - n[2] * 440.0 - dot(n, top)) / n[0];
        for k in 0..76 {
            v.push((true, pose(440.0, 0.42, ay, 0.1, [x - 45.0 + 1.2 * k as f64, 0.0])));
        }
    }
    v
}

fn host(args: &[&str], stdin: Option<&[u8]>) -> (bool, String, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_easyscanner-host"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if let Some(input) = stdin {
        std::thread::sleep(std::time::Duration::from_millis(1500));
        c.stdin.as_mut().unwrap().write_all(input).unwrap();
    }
    let out = c.wait_with_output().unwrap();
    let (o, e) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned());
    eprintln!("{o}{e}");
    (out.status.success(), o, e)
}

fn lines(p: &Path) -> Vec<Value> {
    fs::read_to_string(p).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn a_phone_is_recorded_fetched_written_and_replayed_against_the_truth() {
    let film = if ffmpeg_available() {
        FilmKind::Mp4
    } else {
        eprintln!("no ffmpeg on the PATH: the fake phone serves raw frames, which a real phone does not");
        FilmKind::Raw
    };
    let fake = FakePhone::start("e2e", Options { script: script(), film, ..Options::default() });
    let out = root("e2e");
    let (ok, summary, _) = host(
        &["record", &fake.url, "--out", out.to_str().unwrap(), "--seconds", "5", "--lock", "--stills", "2", "--rec-id", "e2e-rec", "--replay"],
        None,
    );
    assert!(ok, "easyscanner-host record failed");
    assert!(summary.contains("recording e2e-rec: done;"), "{summary}");
    assert!(summary.contains("freed on the phone"), "{summary}");

    // the capture: every file the phone made, the phone left with none
    let cap = Capture::open(&out.join("e2e-rec")).unwrap();
    assert!(cap.complete(), "{:?}", cap.notes);
    assert_eq!(cap.meta.record.mode, "hosted");
    assert!(fake.files_held().is_empty() && fake.stills_held().is_empty());
    let made = fake.made("e2e-rec");
    for (name, sha) in &made {
        assert_eq!(&easyscanner_host::sha256::hex(&fs::read(cap.dir.join(name)).unwrap()), sha, "{name}");
    }
    assert_eq!(cap.stills.len(), 2);
    let filmed = fake.filmed();
    assert!(filmed.len() >= 140, "{} frames in 5 s", filmed.len());
    if film == FilmKind::Mp4 {
        let records: Vec<i64> = cap.film.iter().flat_map(|c| c.records().iter().map(|r| r.ts_ns)).collect();
        assert_eq!(records, filmed.iter().map(|f| f.0).collect::<Vec<_>>());
        assert_eq!(cap.meta.clocks.video_timebase.as_deref(), Some("sensor"));
    }

    // the replay: the camera calibration verified, the plane calibrated, a scan
    let steps = summary.lines().find(|l| l.starts_with("scripted run")).expect("a scripted run");
    assert!(steps.contains("calib done at frame") && steps.contains("plane done at frame") && steps.contains("scan from frame"), "{summary}");
    assert!(summary.contains("camera calibration verified"), "{summary}");
    let replay = out.join("e2e-rec.replay");
    let (mut n, mut ok, mut sum2, mut worst) = (0, 0, 0.0f64, 0.0f64);
    for r in lines(&replay.join("results.jsonl")) {
        let Some(cam) = r["cam_mm"].as_array() else { continue };
        let ts = r["ts_ns"].as_i64().unwrap();
        let truth = filmed.iter().find(|f| f.0 == ts).expect("a frame the phone filmed").1.camera_position();
        let err = norm(sub([cam[0].as_f64().unwrap(), cam[1].as_f64().unwrap(), cam[2].as_f64().unwrap()], truth));
        n += 1;
        ok += (err < 1.5 && r["reproj_px"].as_f64().unwrap() < 0.5) as usize;
        sum2 += err * err;
        worst = worst.max(err);
    }
    let rms = (sum2 / n.max(1) as f64).sqrt();
    let p = config::load_plane(&replay.join("engine"), "0").expect("a laser plane");
    let (tn, td) = truth_plane();
    let (ang, dd) = (dot(p.n, tn).abs().min(1.0).acos().to_degrees(), (p.d - td).abs());
    let ply = fs::read_dir(replay.join("sessions")).unwrap().flatten().next().unwrap().path().join("laser.ply");
    let b = fs::read(&ply).unwrap();
    let end = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    let pts: usize = String::from_utf8_lossy(&b[..end]).lines().find_map(|l| l.strip_prefix("element vertex ")).unwrap().parse().unwrap();
    let z_worst = (0..pts)
        .map(|i| (f32::from_le_bytes(b[end + 15 * i + 8..end + 15 * i + 12].try_into().unwrap()) as f64 - BLOCK.height_mm).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "record e2e ({film:?}): {} frames filmed, board found in {n}; camera rms {rms:.2} mm, worst {worst:.2} mm, {:.1} % within 1.5 mm and 0.5 px; \
         plane {ang:.3}° / {dd:.2} mm; cloud {pts} points, height worst {z_worst:.2} mm",
        filmed.len(),
        ok as f64 * 100.0 / n.max(1) as f64
    );
    assert!(n >= filmed.len() * 9 / 10, "the board was found in {n} of {} frames", filmed.len());
    assert!(ok as f64 >= 0.95 * n as f64 && rms < 0.75 && worst < 3.0, "camera rms {rms:.2} mm, worst {worst:.2} mm");
    assert!(ang < 0.5 && dd < 1.5, "plane {ang}° {dd} mm");
    assert!(pts > 0 && z_worst < 1.5, "{pts} points, height worst {z_worst:.2} mm");
}

#[test]
fn enter_stops_the_film_and_a_locked_camera_is_needed() {
    let fake = FakePhone::start("enter", Options::default());
    let out = root("enter");
    // not locked, and not asked to lock: refused before anything is opened
    let (ok, _, err) = host(&["record", &fake.url, "--out", out.to_str().unwrap(), "--seconds", "1"], None);
    assert!(!ok && err.contains("not locked"), "{err}");
    let (ok, summary, _) = host(&["record", &fake.url, "--out", out.to_str().unwrap(), "--until-enter", "--lock", "--rec-id", "by-hand"], Some(b"\n"));
    assert!(ok && summary.contains("recording by-hand: done;"), "{summary}");
    let cap = Capture::open(&out.join("by-hand")).unwrap();
    assert!(cap.complete(), "{:?}", cap.notes);
    assert!(cap.run.as_ref().unwrap().film[0]["t_end_ns"].as_i64().unwrap() - cap.run.as_ref().unwrap().film[0]["t_start_ns"].as_i64().unwrap() >= 1_000_000_000);
    // the same id again: the folder exists
    let (ok, _, err) = host(&["record", &fake.url, "--out", out.to_str().unwrap(), "--seconds", "1", "--rec-id", "by-hand"], None);
    assert!(!ok && err.contains("exists"), "{err}");
    let (ok, _, err) = host(&["record", &fake.url, "--out", out.to_str().unwrap()], None);
    assert!(!ok && err.contains("how long"), "{err}");
}
