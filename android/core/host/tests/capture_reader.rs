//! The capture reader against a hand-written capture
//! (`tests/fixtures/20261221-130500`): every file of the format, with keys,
//! line kinds and files a v1 reader does not know, a still line its writer
//! did not finish, and a file being written.

use std::fs;
use std::path::{Path, PathBuf};

use easyscanner_host::capture::{Capture, FrameRecord, LogCheck, LogClose, LogCmd, LogConfig, LogFrame, LogLine, LogOpen, SCHEMA, Still};
use easyscanner_stream::clock::{Exchange, fits};
use scan_algo::imu_record::Record;
use serde_json::json;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/20261221-130500")
}

/// A copy of the fixture to spoil.
fn copy(name: &str) -> PathBuf {
    let to = std::env::temp_dir().join(format!("easyscanner-host-reader-{}", std::process::id())).join(name).join("20261221-130500");
    let _ = fs::remove_dir_all(&to);
    fn walk(from: &Path, to: &Path) {
        fs::create_dir_all(to).unwrap();
        for e in fs::read_dir(from).unwrap().flatten() {
            if e.path().is_dir() {
                walk(&e.path(), &to.join(e.file_name()));
            } else {
                fs::copy(e.path(), to.join(e.file_name())).unwrap();
            }
        }
    }
    walk(&fixture(), &to);
    to
}

#[test]
fn a_capture_reads_by_the_formats_rules() {
    let c = Capture::open(&fixture()).unwrap();
    let m = &c.meta;
    assert_eq!((m.schema.as_str(), m.capture_id.as_str()), (SCHEMA, "20261221-130500"));
    assert_eq!(m.record.mode, "device");
    assert_eq!(m.record.writer.app, "easyscanner");
    assert_eq!((m.record.chunk_s, m.record.fps, m.record.imu_hz), (Some(5.0), Some(30.0), Some(400)));
    assert_eq!((m.record.film, m.record.stills, m.record.engine_log, m.record.yuv), (true, true, true, false));
    assert_eq!(m.record.analysis_size, Some([1280, 960]));
    assert_eq!(m.record.notes, ["no raw frames"]);
    assert_eq!((m.device.model.as_deref(), m.device.sdk), (Some("SM-A236B"), Some(34)));
    assert_eq!(m.clocks.video_timebase.as_deref(), Some("monotonic"));
    assert_eq!(m.clocks.reference.as_ref().unwrap()["kind"], "http");
    let cam = m.camera.as_ref().unwrap();
    assert_eq!((cam.camera_id.as_deref(), cam.video_size, cam.exposure_ns, cam.focus_diopters), (Some("0"), Some([1280, 960]), None, Some(2.22)));
    assert_eq!(cam.video_color.as_ref().map(|v| (v.range.as_deref(), v.standard.as_deref())), Some((Some("limited"), Some("bt709"))));
    assert_eq!(cam.intrinsics.as_ref().unwrap()["fx"], 1001.2);
    assert_eq!(m.imu.as_ref().unwrap().requested_hz, Some(400));
    assert!(m.calibration.complete);
    // the camera stamps CLOCK_MONOTONIC: the IMU's clock is the boot-minus-monotonic difference ahead
    assert_eq!(c.camera_to_imu_base_ns(), Some(1_234_567_890_123));
    assert_eq!(c.fps(), Some(30.0));

    // the film: the chunk being written is not part of it
    assert_eq!(c.film.len(), 1);
    assert!(c.film[0].mp4.as_ref().unwrap().ends_with("video_0001.mp4"));
    let recs = c.film[0].records();
    assert_eq!(recs.len(), 2);
    assert_eq!(
        recs[0],
        FrameRecord {
            ts_ns: 218_388_412_345_678,
            frame_number: Some(4411),
            exposure_ns: Some(4_000_000),
            iso: Some(200.0),
            skew_ns: Some(16_500_000),
            duration_ns: Some(33_333_333),
            focus_diopters: Some(2.22),
            physical_id: None,
            focal_length_mm: Some(5.43),
            lens_state: Some("stationary".into()),
            intrinsic: Some([3125.0, 3125.0, 2040.0, 1530.0, 0.0]),
        }
    );
    assert_eq!(recs[1], FrameRecord { ts_ns: 218_388_445_679_011, frame_number: Some(4412), ..FrameRecord::default() });

    // the IMU file is the hosted recording's golden one
    assert_eq!(c.imu.headers.len(), 1);
    assert_eq!(c.imu.headers[0]["requested_hz"], 400);
    assert_eq!(c.imu.records.len(), 4);
    assert_eq!(c.imu.kind(1), [Record { t_ns: 1_000_000_000, kind: 1, v: [0.5, -0.25, 1.0] }]);
    assert_eq!(c.imu.kind(3)[0].t_ns, 1_002_500_000);

    // the exchanges: lines of another kind skipped; a third reference without a boot
    assert_eq!(c.clock.len(), 3);
    assert_eq!(
        c.clock[0],
        Exchange { t1_ns: 218_388_400_000_000, t2_us: 123_456_789_012, t3_us: 123_456_789_410, t4_ns: 218_388_402_120_000, boot: Some(3_735_928_559) }
    );
    assert_eq!(c.clock[0].delay_ns(), 2_120_000 - 398_000);
    let fits = fits(&c.clock);
    assert_eq!(fits.iter().map(|f| (f.boot, f.exchanges)).collect::<Vec<_>>(), [(Some(3_735_928_559), 2), (None, 1)]);
    assert_eq!(fits[0].min_rtt_us, 1_722.0);

    // the still whose line was being written when the writer died is not there
    assert_eq!(
        c.stills,
        [Still {
            n: 1,
            file: "still_0001.jpg".into(),
            ts_ns: 218_388_412_345_678,
            w: 4080,
            h: 3060,
            bytes: Some(4),
            sha256: Some("9f2c".into()),
            exposure_ns: Some(4_000_000),
            iso: Some(200.0),
            focus_diopters: Some(2.22),
            physical_id: None,
            paired: Some("timestamp".into()),
            same_request: Some(true),
            id: Some("p0007".into()),
            intrinsics: None,
            shot: None,
        }]
    );
    assert_eq!(c.still_at(218_388_412_345_678).map(|s| s.n), Some(1));

    let names = |v: &[PathBuf]| v.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>();
    assert_eq!(names(&c.calibration.files), ["laser_plane.json", "live_intrinsics.json"]);
    assert_eq!(names(&c.calibration.close), ["laser_plane.json"]);
    assert!(c.calibration.has("live_intrinsics.json") && !c.calibration.has("imu_calib.json"));

    // the engine's log, a line of a kind not known here left out
    let log = c.engine_log.as_ref().unwrap();
    assert_eq!(log.len(), 7);
    assert_eq!(
        log[0],
        LogLine::Open(LogOpen {
            engine: "easyscanner-core".into(),
            engine_version: "0.1.0".into(),
            app_version: Some("0.7.0".into()),
            frame_out_header: 78,
            fresh: true,
            config: json!({"camera": {"id": "0"}}),
            imu: Default::default(),
        })
    );
    assert_eq!(log[1], LogLine::Config(LogConfig { config: json!({"camera": {"id": "0"}, "laser": {"color": "green"}}), result: "ok".into() }));
    assert_eq!(
        log[2],
        LogLine::Cmd(LogCmd { code: 8, name: Some("SCAN_START".into()), arg: None, answer: "scanning…".into(), from: "app".into() })
    );
    assert_eq!(
        log[3],
        LogLine::Frame(LogFrame {
            ts_ns: 218_388_412_345_678,
            w: 1280,
            h: 960,
            src: "analysis".into(),
            meta: None,
            imu: [(1, 218_388_420_001_234), (2, 218_388_419_876_543)].into(),
            ev: 0,
            ms: Some(23.4),
            check: LogCheck { corners: Some(49), gate: Some(0), points: Some(12345) },
            solve: None,
            error: None,
        })
    );
    let LogLine::Frame(f) = &log[4] else { panic!("{:?}", log[4]) };
    assert_eq!((f.ev, f.ms, f.imu.len(), f.check.gate, f.solve.as_deref()), (9, None, 1, Some(3), Some("rejected")));
    // what the engine was given of the capture result; a frame without the key had none
    let given = f.meta.expect("meta");
    assert_eq!((given.exposure_ns, given.skew_ns, given.duration_ns), (Some(4_000_000), Some(16_500_000), Some(33_333_333)));
    let LogLine::Cmd(c14) = &log[5] else { panic!() };
    assert_eq!((c14.arg.as_deref(), c14.from.as_str()), (Some(r#"{"dir":"/sdcard/x/sessions/s1"}"#), "phone"));
    assert_eq!(log[6], LogLine::Close(LogClose { frames: 2 }));

    assert!(c.yuv.is_empty());
    let run = c.run.as_ref().unwrap();
    assert_eq!((run.outcome.as_deref(), run.engine_frames, run.boot_minus_mono_ns_end), (Some("done"), Some(2), Some(1_234_567_890_999)));
    assert!(c.complete());
    assert_eq!(
        c.notes,
        [
            "stills.jsonl: a last line without its end, dropped",
            "calibration/imu_calib.json is listed but not there",
        ]
    );
}

#[test]
fn what_is_not_a_v1_capture_is_refused() {
    let d = copy("schema");
    let text = fs::read_to_string(d.join("capture.json")).unwrap().replace("easyscanner.capture.v1", "easyscanner.capture.v2");
    fs::write(d.join("capture.json"), text).unwrap();
    assert!(Capture::open(&d).unwrap_err().contains("easyscanner.capture.v2"));

    // a hosted recording without capture.json is not a capture
    fs::remove_file(d.join("capture.json")).unwrap();
    assert!(Capture::open(&d).unwrap_err().contains("not a capture"));

    let d = copy("log");
    let log = fs::read_to_string(d.join("engine.jsonl")).unwrap();
    fs::write(d.join("engine.jsonl"), log.lines().skip(1).map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    assert!(Capture::open(&d).unwrap_err().contains("open line"));
}

#[test]
fn a_capture_whose_writer_died_is_read_as_far_as_it_got() {
    let d = copy("died");
    fs::remove_file(d.join("run.json")).unwrap();
    // the engine's log stops in the middle of a frame line
    let log = fs::read_to_string(d.join("engine.jsonl")).unwrap();
    let cut = log.find(r#"{"k":"a_later_kind""#).unwrap();
    fs::write(d.join("engine.jsonl"), &log[..cut + 10]).unwrap();
    // and a second chunk's sidecar came without its film
    fs::copy(d.join("video_0001.json"), d.join("video_0003.json")).unwrap();
    let c = Capture::open(&d).unwrap();
    assert!(!c.complete());
    assert_eq!(c.engine_log.as_ref().unwrap().len(), 4);
    assert_eq!(c.film.iter().map(|ch| (ch.n, ch.mp4.is_some())).collect::<Vec<_>>(), [(1, true), (3, false)]);
    for n in [
        "engine.jsonl: a last line without its end, dropped",
        "engine.jsonl has no close line: the engine did not close it",
        "video_NNNN.json: number 3 where 2 was due",
        "video_0003.json has no film",
        "no run.json: the writer did not finish; the complete files are read",
    ] {
        assert!(c.notes.iter().any(|m| m == n), "{n:?} not in {:#?}", c.notes);
    }
}

#[test]
fn a_spoiled_line_a_sleep_and_the_writers_notes_are_said() {
    let d = copy("spoiled");
    // a line spoiled in the middle of the clock log: the lines around it are read
    let clock = fs::read_to_string(d.join("clock_0001.jsonl")).unwrap();
    let (first, rest) = clock.split_once('\n').unwrap();
    fs::write(d.join("clock_0001.jsonl"), format!("{first}\n{{\"k\":\"x\",\"t1_ns\":\n[1,2]\n{rest}")).unwrap();
    // the phone slept 5 ms of monotonic time, and its writer had something to say
    let mut run: serde_json::Value = serde_json::from_str(&fs::read_to_string(d.join("run.json")).unwrap()).unwrap();
    run["boot_minus_mono_ns_end"] = json!(1_234_567_890_123i64 + 5_000_000);
    run["notes"] = json!(["the IMU stopped for 2 s"]);
    fs::write(d.join("run.json"), run.to_string()).unwrap();
    let full = Capture::open(&fixture()).unwrap();
    let c = Capture::open(&d).unwrap();
    assert_eq!(c.clock, full.clock, "every good line read");
    assert_eq!(c.run.as_ref().unwrap().notes, ["the IMU stopped for 2 s"]);
    for n in ["clock_0001.jsonl line 2: EOF while parsing a value at line 1 column 17, skipped", "clock_0001.jsonl line 3: not a JSON object, skipped"] {
        assert!(c.notes.iter().any(|m| m == n), "{n:?} not in {:#?}", c.notes);
    }
    assert!(c.notes.iter().any(|m| m.starts_with("the phone slept during the capture (boot minus monotonic +5.0 ms")), "{:#?}", c.notes);
    // the fixture itself: 876 ns apart at the close, no sleep
    assert!(!full.notes.iter().any(|m| m.contains("slept")));
}
