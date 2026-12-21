//! The capture writer against golden files (`tests/fixtures/written`): a
//! hosted capture written from fixed inputs is, key for key, the files the
//! format says, and the reader reads it back.

use std::fs;
use std::path::{Path, PathBuf};

use easyscanner_host::capture::{CalibrationInfo, Capture, Clocks, Device, ImuInfo, RecordInfo, Still, Writer};
use easyscanner_host::writer::{CaptureWriter, NewCapture};
use serde_json::{Value, json};

const ID: &str = "scan-20261221-120000-a1b2c3";

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/written").join(name)
}

fn root(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-host-writer-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    d
}

fn hosted() -> NewCapture {
    NewCapture {
        started_utc: Some("2026-12-21T12:00:00Z".into()),
        record: RecordInfo {
            mode: "hosted".into(),
            writer: Writer { app: "easyscanner-host".into(), version: Some("0.1.0".into()) },
            chunk_s: Some(5.0),
            fps: Some(30.0),
            imu_hz: Some(400),
            film: true,
            stills: true,
            rec_id: Some(ID.into()),
            address: Some("http://192.168.0.42:8080".into()),
            notes: vec!["the phone does not say how a still's JPEG was paired with its capture result: paired is null".into()],
            ..RecordInfo::default()
        },
        device: Device { platform: Some("android".into()), app_version: Some("0.6.0+installed.20261221T1200Z".into()), ..Device::default() },
        clocks: Clocks {
            timestamp_source: Some("realtime".into()),
            video_timebase: Some("sensor".into()),
            boot_minus_mono_ns: None,
            reference: Some(json!({"kind": "http", "url": "http://192.168.0.10:47123/clock"})),
        },
        camera: Some(json!({"camera_id": "0", "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us",
            "active_array": [4080, 3060], "video_size": [3840, 2880], "fps": 30, "codec": "video/hevc",
            "bitrate": 40000000, "bitrate_mode": "vbr", "key_frame_interval_s": 1, "chunk_s": 5,
            "sensor_orientation": 90, "exposure_ns": 4000000, "iso": 200, "focus_diopters": 2.22,
            "ois": false, "zoom": 1.0, "intrinsics": null, "geometry": null})),
        imu: Some(ImuInfo {
            requested_hz: Some(400),
            sensors: vec![json!({"kind": 1, "name": "gyro", "vendor": "x", "resolution": 0.0011, "max_range": 34.9, "min_delay_us": 2500})],
        }),
        calibration: CalibrationInfo { files: vec!["live_intrinsics.json".into()], complete: false },
        source: Some(json!({"address": "http://192.168.0.42:8080", "status": {"app": "easyscanner"},
            "capabilities": {"camera_id": "0"}, "record": {"rec_id": ID, "state": "open"}})),
    }
}

fn still(ts_ns: i64, id: &str) -> Still {
    Still {
        ts_ns,
        w: 4080,
        h: 3060,
        exposure_ns: Some(4_000_000),
        iso: Some(200.0),
        focus_diopters: Some(2.22),
        same_request: Some(false),
        id: Some(id.into()),
        ..Still::default()
    }
}

fn lines(p: &Path) -> Vec<Value> {
    fs::read_to_string(p).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn a_hosted_capture_is_written_as_the_golden_files_and_reads_back() {
    let dir = root("golden").join(ID);
    let mut w = CaptureWriter::create(&dir).unwrap();
    assert_eq!(w.capture_id(), ID);
    let k = fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/20261221-130500/calibration/live_intrinsics.json")).unwrap();
    w.calibration("live_intrinsics.json", &k).unwrap();
    let first = Still {
        intrinsics: Some(json!({"fx": 1001.2})),
        shot: Some(json!({"id": "scan-0001", "state": "stored"})),
        ..still(218_388_412_345_678, "scan-0001")
    };
    let line = w.add_still(b"\xff\xd8still-1", first).unwrap();
    assert_eq!((line.n, line.file.as_str(), line.bytes), (1, "still_0001.jpg", Some(9)));
    w.add_still(b"\xff\xd8still-2", still(218_389_412_345_678, "scan-0002")).unwrap();
    w.write_meta(&hosted()).unwrap();

    let written: Value = serde_json::from_str(&fs::read_to_string(dir.join("capture.json")).unwrap()).unwrap();
    let expected: Value = serde_json::from_str(&fs::read_to_string(golden("capture.json")).unwrap()).unwrap();
    assert_eq!(written, expected);
    assert_eq!(lines(&dir.join("stills.jsonl")), lines(&golden("stills.jsonl")));
    assert_eq!(fs::read(dir.join("still_0002.jpg")).unwrap(), b"\xff\xd8still-2");
    assert_eq!(fs::read(dir.join("calibration/live_intrinsics.json")).unwrap(), k);
    // nothing half written is left
    assert!(fs::read_dir(&dir).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with('.')));

    let c = Capture::open(&dir).unwrap();
    let m = &c.meta;
    assert_eq!((m.capture_id.as_str(), m.record.mode.as_str(), m.record.rec_id.as_deref()), (ID, "hosted", Some(ID)));
    assert_eq!((m.record.chunk_s, m.record.fps, m.record.imu_hz), (Some(5.0), Some(30.0), Some(400)));
    assert_eq!(m.camera.as_ref().unwrap().video_size, Some([3840, 2880]));
    assert_eq!(m.clocks.reference.as_ref().unwrap()["url"], "http://192.168.0.10:47123/clock");
    assert!(!m.calibration.complete && c.calibration.has("live_intrinsics.json"));
    assert_eq!(c.stills.len(), 2);
    assert_eq!(c.stills[0], line);
    assert_eq!(c.still_at(218_389_412_345_678).map(|s| s.n), Some(2));
    // a hosted capture's run.json is the phone's: until it is fetched the reader says the writer did not finish
    assert_eq!(c.notes, ["no run.json: the writer did not finish; the complete files are read"]);
    fs::remove_dir_all(dir.parent().unwrap()).unwrap();
}

#[test]
fn a_capture_is_written_once_into_a_new_folder() {
    let base = root("once");
    let dir = base.join("c1");
    let mut w = CaptureWriter::create(&dir).unwrap();
    assert!(CaptureWriter::create(&dir).unwrap_err().contains("exists"));
    assert!(CaptureWriter::create(&base.join("bad.name")).is_err());
    assert!(CaptureWriter::create(&base.join("-x")).is_err());
    w.write_meta(&hosted()).unwrap();
    assert!(w.write_meta(&hosted()).unwrap_err().contains("written once"));
    assert!(w.calibration("../escape.json", b"{}").is_err());
    assert!(w.calibration(".hidden", b"{}").is_err());
    w.calibration_at_close("laser_plane.json", b"{}").unwrap();
    assert!(dir.join("calibration/close/laser_plane.json").is_file());

    // a stream's chunk: written as its part, then published once
    let part = w.part("video_0001.mp4").unwrap();
    assert_eq!(part, dir.join(".video_0001.mp4.part"));
    fs::write(&part, b"film").unwrap();
    w.publish("video_0001.mp4").unwrap();
    assert_eq!(fs::read(dir.join("video_0001.mp4")).unwrap(), b"film");
    fs::write(&part, b"other").unwrap();
    assert!(w.publish("video_0001.mp4").is_err());
    fs::remove_file(&part).unwrap();
    fs::write(w.part("video_0001.json").unwrap(), br#"{"chunk":1,"file":"video_0001.mp4","frames":[]}"#).unwrap();
    w.publish("video_0001.json").unwrap();

    w.finish(&json!({"ended_utc": "2026-12-21T12:01:00Z", "outcome": "done", "reason": "", "video_chunks": 1, "clock_chunks": 0, "stills": 0}))
        .unwrap();
    assert!(w.finish(&json!({})).is_err());
    let c = Capture::open(&dir).unwrap();
    assert!(c.complete(), "{:?}", c.notes);
    assert_eq!(c.run.as_ref().unwrap().stills, Some(0));
    fs::remove_dir_all(&base).unwrap();
}
