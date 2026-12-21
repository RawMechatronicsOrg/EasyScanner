//! The hosted client against a fake phone that speaks protocol
//! `easyscanner.hosted` version 1 (`tests/fake_phone`): the identity check,
//! the profile, stills and recording routes with their refusals (400, 404,
//! 409, 502), fetching with SHA-256 checks, and a recording through the
//! library with this process as the clock reference, its clock fit checked
//! against the fake phone's true camera clock.

mod fake_phone;

use std::fs;
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;

use easyscanner_engine::synth::viewpoints;
use easyscanner_host::capture::Capture;
use easyscanner_host::clock::ClockServer;
use easyscanner_host::hosted::{Phone, RecordOpen, ShotRequest};
use easyscanner_host::record::{self, RecordOptions, Until};
use easyscanner_host::sha256;
use easyscanner_stream::clock::fits;
use fake_phone::{FakePhone, FilmKind, Options, Wire};
use serde_json::json;

fn out(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-host-client-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn status_of<T: std::fmt::Debug>(r: Result<T, easyscanner_host::hosted::Error>) -> Option<u16> {
    r.expect_err("a refusal").status
}

#[test]
fn only_a_phone_that_speaks_version_1_is_driven() {
    let v1 = FakePhone::start("v1", Options::default());
    let s = Phone::new(&v1.url).unwrap().identify().unwrap();
    assert_eq!((s.app_version.as_str(), s.state.as_str(), s.mode.as_str()), ("0.6.0+installed.20261221T1200Z", "ready", "metering"));
    let old = FakePhone::start("old", Options { wire: Wire::Old, ..Options::default() });
    let e = Phone::new(&old.url).unwrap().identify().unwrap_err();
    assert!(e.message.contains("up to 0.5"), "{e}");
    let v2 = FakePhone::start("v2", Options { wire: Wire::Version(2), ..Options::default() });
    let e = Phone::new(&v2.url).unwrap().identify().unwrap_err();
    assert!(e.message.contains("version 2"), "{e}");
    // and a recording refuses to start on either
    let o = RecordOptions::new(&old.url, out("old"), Until::Seconds(0.1));
    assert!(record::run(&o).unwrap_err().contains("up to 0.5"));
}

#[test]
fn the_profile_and_its_refusals() {
    let fake = FakePhone::start("profile", Options::default());
    let mut p = Phone::new(&fake.url).unwrap();
    let caps = p.capabilities().unwrap();
    assert_eq!((caps.camera_id.as_str(), caps.record.as_ref().unwrap().version), ("0", Some(3)));
    assert_eq!(caps.record.as_ref().unwrap().imu.as_ref().unwrap().max_hz, Some(500));
    // no locked profile: no still, no recording
    assert_eq!(status_of(p.shoot(&ShotRequest { id: Some("a1".into()), meta: None, wait: "stored".into(), timeout_ms: 1000 })), Some(409));
    assert_eq!(status_of(p.record_open(&RecordOpen::new("r0"))), Some(409));
    assert_eq!(status_of(p.lock(&json!({"iso": 100, "exposure_ns": 1000}))), Some(400));
    assert_eq!(status_of(p.lock(&json!({"iso": -5}))), Some(400));
    let l = p.lock(&json!({})).unwrap();
    assert_eq!((l.mode.as_str(), l.settled, l.profile_fingerprint.as_ref().map(String::len)), ("locked", true, Some(12)));
    let e = p.profile(&json!({"zoom": 2})).unwrap_err();
    assert_eq!(e.status, Some(400));
    assert!(e.message.contains("unknown profile keys"), "{e}");
    let pr = p.profile(&json!({"torch": true})).unwrap();
    assert_eq!(pr.profile.unwrap()["torch"], true);
    assert_ne!(pr.profile_fingerprint, l.profile_fingerprint);

    // while filming the profile is fixed and no still is taken
    p.record_open(&RecordOpen::new("r1")).unwrap();
    assert_eq!(p.record_start("r1").unwrap().state, "filming");
    assert_eq!(status_of(p.lock(&json!({}))), Some(409));
    assert_eq!(status_of(p.unlock()), Some(409));
    assert_eq!(status_of(p.shoot(&ShotRequest { id: Some("a2".into()), meta: None, wait: "exposed".into(), timeout_ms: 1000 })), Some(409));
    assert_eq!(p.status().unwrap().recording.unwrap()["state"], "filming");
    p.record_stop("r1").unwrap();
    p.record_close("r1").unwrap();
    assert_eq!(p.unlock().unwrap().mode, "metering");
    assert_eq!(p.status().unwrap().mode, "metering");
}

#[test]
fn a_recordings_refusals() {
    let fake = FakePhone::start("refusals", Options::default());
    let mut p = Phone::new(&fake.url).unwrap();
    p.lock(&json!({})).unwrap();
    let bad = |f: &dyn Fn(&mut RecordOpen)| {
        let mut o = RecordOpen::new("r1");
        f(&mut o);
        o
    };
    for o in [
        bad(&|o| o.fps = 0),
        bad(&|o| o.chunk_s = 0.5),
        bad(&|o| o.bitrate = 10),
        bad(&|o| o.bitrate_mode = "cbr".into()),
        bad(&|o| o.rec_id = "close".into()),
        bad(&|o| o.rec_id = "-x".into()),
        bad(&|o| o.exposure_ns = Some(50_000_000)),
        bad(&|o| o.imu_hz = 2000),
        bad(&|o| o.clock = Some("http://8.8.8.8/clock".into())),
        bad(&|o| o.clock = Some("https://192.168.0.10/clock".into())),
    ] {
        let e = p.record_open(&o).unwrap_err();
        assert_eq!(e.status, Some(400), "{o:?}: {e}");
    }
    // a reference that does not answer: nothing is filmed against it
    let e = p.record_open(&bad(&|o| o.clock = Some("http://127.0.0.1:9/clock".into()))).unwrap_err();
    assert_eq!(e.status, Some(502), "{e}");
    assert!(e.message.contains("clock reference does not answer"), "{e}");
    assert_eq!(status_of(p.recording("r1")), Some(404));

    let a = p.record_open(&RecordOpen::new("r1")).unwrap();
    assert_eq!((a.state.as_str(), a.camera.as_ref().unwrap()["video_pts"].as_str()), ("open", Some("sensor_timestamp_us")));
    // the same open again is answered as it is; another is refused while it is open
    assert_eq!(p.record_open(&RecordOpen::new("r1")).unwrap().state, "open");
    assert_eq!(status_of(p.record_open(&RecordOpen::new("r2"))), Some(409));
    assert_eq!(status_of(p.record_start("r2")), Some(409));
    assert_eq!(status_of(p.record_close("nope")), Some(404));
    let c = p.record_close("r1").unwrap();
    assert_eq!((c.state.as_str(), c.outcome.as_deref()), ("closed", Some("done")));
    assert_eq!(p.record_close("r1").unwrap().outcome.as_deref(), Some("done"));
    assert_eq!(status_of(p.record_open(&RecordOpen::new("r1"))), Some(409));
    assert_eq!(status_of(p.record_start("r1")), Some(409));
}

#[test]
fn stills_are_fetched_checked_and_freed() {
    let fake = FakePhone::start("stills", Options::default());
    let mut p = Phone::new(&fake.url).unwrap();
    p.lock(&json!({})).unwrap();
    let (rec, jpeg) = p.take_still("scan-0001", Some(json!({"az_deg": 90.0}))).unwrap();
    assert_eq!(rec.state, "stored");
    assert_eq!(rec.meta, json!({"az_deg": 90.0}));
    assert_eq!(rec.sha256.as_deref(), Some(sha256::hex(&jpeg).as_str()));
    assert_eq!(fake.stills_held(), [("scan-0001".to_string(), jpeg.clone())]);
    assert!(rec.intrinsics.is_some(), "the app's calibration holds at the still's focus");
    // a known id is never shot twice
    let (status, again) = p.shoot(&ShotRequest { id: Some("scan-0001".into()), meta: None, wait: "stored".into(), timeout_ms: 1000 }).unwrap();
    assert_eq!((status, again.frame.unwrap().sensor_timestamp_ns), (200, rec.frame.as_ref().unwrap().sensor_timestamp_ns));
    assert_eq!(p.shots(Some("stored")).unwrap().len(), 1);
    p.delete_shot("scan-0001").unwrap();
    assert_eq!(status_of(p.shot("scan-0001")), Some(404));
    assert_eq!(status_of(p.still("scan-0001", 0)), Some(404));
    assert!(fake.stills_held().is_empty());
    assert_eq!(status_of(p.shoot(&ShotRequest { id: Some("bad id".into()), meta: None, wait: "stored".into(), timeout_ms: 1000 })), Some(400));
}

#[test]
fn a_file_that_does_not_check_out_is_not_kept_and_stays_on_the_phone() {
    let fake = FakePhone::start("corrupt", Options { corrupt: Some("run.json".into()), ..Options::default() });
    let mut p = Phone::new(&fake.url).unwrap();
    p.lock(&json!({})).unwrap();
    p.record_open(&RecordOpen::new("r1")).unwrap();
    p.record_start("r1").unwrap();
    p.record_stop("r1").unwrap();
    // not closed: its files are not complete
    let dir = out("corrupt");
    assert!(p.fetch_recording("r1", &dir, true).unwrap_err().message.contains("is open"));
    let closed = p.record_close("r1").unwrap();
    assert_eq!(closed.files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["run.json"]);
    let e = p.fetch_recording("r1", &dir, true).unwrap_err();
    assert!(e.message.contains("not kept, left on the phone"), "{e}");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "neither the file nor its part");
    assert_eq!(fake.files_held(), ["run.json"]);
}

#[test]
fn a_recording_through_the_library_against_the_fake_phones_true_clock() {
    let fake = FakePhone::start(
        "library",
        Options { script: viewpoints(8).into_iter().map(|p| (false, p)).collect(), film: FilmKind::Raw, idle_close_ms: 1500, ..Options::default() },
    );
    let clock = ClockServer::start(IpAddr::V4(Ipv4Addr::LOCALHOST), 0).unwrap();
    // the truth: the reference clock against the camera clock, read side by side before and after
    let pair = || {
        let a = clock.now_us();
        let c = fake.camera_ns();
        let b = clock.now_us();
        (c, (a + b) as f64 / 2.0)
    };
    let before = pair();
    let dir = out("library");
    let mut o = RecordOptions::new(&fake.url, dir.clone(), Until::Seconds(2.5));
    o.rec_id = Some("lib-rec".into());
    o.lock = Some(json!({}));
    o.stills = 2;
    let s = record::run_with(&o, Phone::new(&fake.url).unwrap(), &clock).unwrap();
    let after = pair();
    eprintln!("{s}");

    // kept alive past the phone's 1.5 s idle close by asking after the recording
    assert_eq!(s.closed.outcome.as_deref(), Some("done"), "{s}");
    let cap = Capture::open(&dir.join("lib-rec")).unwrap();
    assert_eq!((cap.meta.record.mode.as_str(), cap.meta.capture_id.as_str()), ("hosted", "lib-rec"));
    assert_eq!(cap.meta.record.imu_hz, Some(200));
    assert!(cap.meta.record.yuv && cap.meta.clocks.video_timebase.is_none(), "raw frames, no film");
    assert!(cap.calibration.has("live_intrinsics.json"));
    assert_eq!(cap.meta.imu.as_ref().unwrap().sensors.len(), 2);
    // every file as the phone made it, and nothing left on the phone
    let made = fake.made("lib-rec");
    let fetched: Vec<(String, String)> = s.fetched.files.iter().map(|f| (f.name.clone(), f.sha256.clone())).collect();
    assert_eq!(fetched, made.into_iter().collect::<Vec<_>>());
    assert!(fake.files_held().is_empty() && fake.stills_held().is_empty());
    assert_eq!(s.fetched.deleted, s.fetched.files.len());
    // the stills: their lines name the shot, the camera time and the JPEG
    assert_eq!(cap.stills.len(), 2);
    for st in &cap.stills {
        let shot = st.shot.as_ref().unwrap();
        assert_eq!(st.ts_ns, shot["frame"]["sensor_timestamp_ns"].as_i64().unwrap());
        assert_eq!(st.sha256.as_deref(), Some(sha256::hex(&fs::read(cap.dir.join(&st.file)).unwrap()).as_str()));
        assert_eq!((st.same_request, st.paired.as_deref()), (Some(false), Some("timestamp")), "the shot record's paired");
    }
    // what was added within version 1: the calibration files as the phone holds them, the device, the clocks
    assert!(cap.meta.calibration.complete);
    assert_eq!(cap.meta.calibration.files, ["live_intrinsics.json"]);
    let served = Phone::new(&fake.url).unwrap().calibration_file("live_intrinsics.json").unwrap();
    assert_eq!(fs::read(cap.dir.join("calibration/live_intrinsics.json")).unwrap(), served, "byte for byte");
    let d = &cap.meta.device;
    assert_eq!((d.manufacturer.as_deref(), d.model.as_deref(), d.sdk), (Some("synth"), Some("renderer"), Some(34)));
    assert_eq!(cap.meta.clocks.boot_minus_mono_ns, Some(fake_phone::BOOT_MINUS_MONO_NS));
    assert!(!s.notes.iter().any(|n| n.contains("paired") || n.contains("GET /calibration")), "{:?}", s.notes);
    // the clock exchanges as the phone made them
    assert_eq!(cap.clock.len(), fake.exchanges("lib-rec").len());
    assert!(cap.clock.len() >= 25, "{} exchanges", cap.clock.len());

    // the fit against the truth: within half a millisecond over the recording
    let fits = fits(&cap.clock);
    assert_eq!(fits.len(), 1);
    let f = &fits[0];
    let truth = |t: i64| before.1 + (t - before.0) as f64 * (after.1 - before.1) / (after.0 - before.0) as f64;
    let filmed = fake.filmed();
    assert!(filmed.len() >= 60, "{} frames", filmed.len());
    let worst = filmed.iter().map(|(t, _)| (f.to_ref_ns(*t) / 1e3 - truth(*t)).abs()).fold(0.0, f64::max);
    eprintln!("clock fit: {} of {} exchanges, rms {:.0} µs, drift {:+.1} ppm (truth +25); worst {worst:.0} µs off the truth", f.used, f.exchanges, f.rms_us, f.drift * 1e6);
    assert!(worst < 500.0, "the fit is {worst:.0} µs off the truth");
    // the film's first frame comes between the host's asking for the start and the answer
    let first = (f.to_ref_ns(filmed[0].0) / 1e3) as i64;
    let last = (f.to_ref_ns(filmed.last().unwrap().0) / 1e3) as i64;
    assert!(s.host.start_sent_us - 1000 <= first && first <= s.host.start_answered_us + 1000, "{first} {:?}", s.host);
    assert!(last <= s.host.stop_answered_us + 1000, "{last} {:?}", s.host);
}

#[test]
fn the_calibration_files_are_served_by_name_and_checked() {
    let fake = FakePhone::start("calibration", Options::default());
    let mut p = Phone::new(&fake.url).unwrap();
    assert!(p.capabilities().unwrap().serves_calibration());
    let list = p.calibration_list().unwrap();
    assert_eq!(list.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["live_intrinsics.json"]);
    let bytes = p.calibration_file("live_intrinsics.json").unwrap();
    assert_eq!((bytes.len() as u64, sha256::hex(&bytes)), (list[0].size, list[0].sha256.clone()));
    let mut notes = Vec::new();
    assert_eq!(p.calibration_files(&mut notes).unwrap(), [("live_intrinsics.json".to_string(), bytes)]);
    assert!(notes.is_empty(), "{notes:?}");
    // a file the phone does not hold, and a name that is no calibration file's
    assert_eq!(status_of(p.calibration_file("laser_plane.json")), Some(404));
    assert!(p.calibration_file("../status").unwrap_err().message.contains("not a calibration file"));
    let (manufacturer, model, sdk) = p.identify().unwrap().identity();
    assert_eq!((manufacturer.as_deref(), model.as_deref(), sdk), (Some("synth"), Some("renderer"), Some(34)));

    // a file whose bytes are not those of its X-Sha256 is refused
    let bad = FakePhone::start("calibration-bad", Options { corrupt: Some("live_intrinsics.json".into()), ..Options::default() });
    let e = Phone::new(&bad.url).unwrap().calibration_file("live_intrinsics.json").unwrap_err();
    assert!(e.message.contains("X-Sha256"), "{e}");
}

#[test]
fn a_phone_from_before_the_additions_is_recorded_as_before() {
    let fake = FakePhone::start(
        "before",
        Options { script: viewpoints(4).into_iter().map(|p| (false, p)).collect(), film: FilmKind::Raw, additions: false, ..Options::default() },
    );
    let mut p = Phone::new(&fake.url).unwrap();
    let caps = p.capabilities().unwrap();
    assert!(!caps.serves_calibration() && caps.calibration.is_none());
    assert_eq!(p.identify().unwrap().identity(), (None, None, None));
    let clock = ClockServer::start(IpAddr::V4(Ipv4Addr::LOCALHOST), 0).unwrap();
    let dir = out("before");
    let mut o = RecordOptions::new(&fake.url, dir.clone(), Until::Seconds(0.5));
    o.rec_id = Some("old-rec".into());
    o.lock = Some(json!({}));
    o.stills = 1;
    let s = record::run_with(&o, Phone::new(&fake.url).unwrap(), &clock).unwrap();
    let cap = Capture::open(&dir.join("old-rec")).unwrap();
    // live_intrinsics.json rebuilt from /capabilities, and the snapshot not complete
    assert!(!cap.meta.calibration.complete);
    assert_eq!(cap.meta.calibration.files, ["live_intrinsics.json"]);
    let k: serde_json::Value = serde_json::from_slice(&fs::read(cap.dir.join("calibration/live_intrinsics.json")).unwrap()).unwrap();
    assert_eq!(k, caps.intrinsics.unwrap());
    assert_eq!(cap.stills[0].paired, None);
    assert_eq!((cap.meta.device.model.as_deref(), cap.meta.device.sdk), (None, None));
    assert_eq!(cap.meta.clocks.boot_minus_mono_ns, None);
    for said in ["GET /calibration", "paired"] {
        assert!(s.notes.iter().any(|n| n.contains(said)), "a note on {said}: {:?}", s.notes);
        assert!(cap.meta.record.notes.iter().any(|n| n.contains(said)), "capture.json says {said}: {:?}", cap.meta.record.notes);
    }
}
