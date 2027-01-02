//! A replay of a log written to do harm: commands whose paths point out of
//! the replay's folder, in shapes the engine would read (an array where an
//! object is meant), must neither delete nor create anything outside it.

use std::fs;
use std::path::{Path, PathBuf};

use easyscanner_host::replay::{self, Options, Source, Step};
use serde_json::{Value, json};

fn root(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-host-hostile-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A capture of no film whose `engine.jsonl` is `cmds` between its open and close lines.
fn capture(dir: &Path, cmds: &[Value]) -> PathBuf {
    let c = dir.join("20261221-130500");
    fs::create_dir_all(&c).unwrap();
    let meta = json!({"schema": "easyscanner.capture.v1", "capture_id": "20261221-130500",
                      "record": {"mode": "device", "writer": {"app": "easyscanner"}}});
    fs::write(c.join("capture.json"), meta.to_string()).unwrap();
    let mut log = vec![json!({"k": "open", "engine": "easyscanner-core", "engine_version": "0.1.0", "app_version": "x",
                              "frame_out_header": 78, "fresh": true, "config": null, "imu": {}})];
    log.extend(cmds.iter().cloned());
    log.push(json!({"k": "close", "frames": 0}));
    fs::write(c.join("engine.jsonl"), log.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    c
}

fn cmd(code: i32, name: &str, arg: &str) -> Value {
    json!({"k": "cmd", "code": code, "name": name, "arg": arg, "answer": "x", "from": "app"})
}

fn run(cap: &Path, out: &Path) -> replay::Summary {
    let o = Options {
        capture: cap.to_path_buf(),
        out: out.to_path_buf(),
        source: Source::Auto,
        config: None,
        script: vec![Step::Calib],
        force: false,
        sidecar_meta: false,
        adjust: Default::default(),
        boardless: None,
        pace: false,
        view: None,
        flash: false,
    };
    replay::run(&o).unwrap()
}

#[test]
fn paths_in_a_log_never_reach_the_engine_as_they_are() {
    let base = root("paths");
    let victim = base.join("victim.txt");
    fs::write(&victim, b"keep me").unwrap();
    let outside = base.join("outside");
    let v = victim.display().to_string();
    let o = outside.display().to_string();
    let cap = capture(
        &base,
        &[
            // serde reads a struct from an array: the engine would delete the victim, or make a session anywhere
            cmd(17, "PHOTO_ADD", &json!([v, 1, 2, 2]).to_string()),
            cmd(14, "PHOTOS_START", &json!([format!("{o}/s0"), "s0", "t", 0.0, true, true]).to_string()),
            cmd(14, "PHOTOS_START", "not json"),
            // objects: their paths are moved into the output folder
            cmd(14, "PHOTOS_START", &json!({"dir": format!("{o}/s1"), "session_id": "s1", "started_utc": "t", "photos": true}).to_string()),
            cmd(17, "PHOTO_ADD", &json!({"file": v, "ts": 5, "w": 2, "h": 2}).to_string()),
            cmd(17, "PHOTO_ADD", &json!({"file": format!("{o}/s1/photos/../../../victim.txt"), "ts": 6, "w": 2, "h": 2}).to_string()),
            cmd(15, "PHOTOS_STOP", ""),
            cmd(11, "EXPORT_PLY", &format!("{o}/cloud.ply")),
            cmd(11, "EXPORT_PLY", ".."),
            cmd(11, "EXPORT_PLY", ""),
        ],
    );
    let out = base.join("replay");
    let s = run(&cap, &out);
    eprintln!("{s}");
    assert_eq!(fs::read(&victim).unwrap(), b"keep me");
    assert!(!outside.exists(), "nothing is made outside the replay's folder");
    let r = s.log.as_ref().unwrap();
    assert_eq!((r.answers, r.not_run), (10, 4));
    assert!(r.differences.iter().any(|d| d.starts_with("PHOTO_ADD: not run: not a JSON object")), "{:?}", r.differences);
    assert!(r.differences.iter().any(|d| d.starts_with("EXPORT_PLY: not run: no file")), "{:?}", r.differences);
    // the object's session went into the output folder
    assert!(out.join("sessions").read_dir().unwrap().flatten().all(|e| e.file_name() == "s1"));
    // and nothing was written next to it but the replay's own folder
    let around: Vec<String> = fs::read_dir(&base).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let mut around = around;
    around.sort();
    assert_eq!(around, ["20261221-130500", "replay", "victim.txt"]);
}

#[test]
fn a_log_cannot_close_the_replays_own_log_or_open_one_elsewhere() {
    let base = root("log");
    let evil = base.join("evil.jsonl");
    let cap = capture(
        &base,
        &[
            cmd(23, "LOG_CLOSE", ""),
            cmd(22, "LOG_OPEN", &json!({"path": evil, "app_version": "x"}).to_string()),
            cmd(8, "SCAN_START", ""),
        ],
    );
    let out = base.join("replay");
    let s = run(&cap, &out);
    assert!(!evil.exists());
    let r = s.log.as_ref().unwrap();
    assert_eq!((r.answers, r.not_run), (3, 2));
    assert!(r.differences.iter().any(|d| d == "LOG_CLOSE: not run: a log never holds LOG_OPEN or LOG_CLOSE"), "{:?}", r.differences);
    // the replay's own log went on to its end: SCAN_START in it, then its close line
    let own: Vec<Value> = fs::read_to_string(out.join("engine.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(own.iter().filter(|l| l["k"] == "cmd").map(|l| l["name"].as_str().unwrap()).collect::<Vec<_>>(), ["SCAN_START"]);
    assert_eq!(own.last().unwrap()["k"], "close");
}

/// Every file under `dir`, links not followed.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut v = Vec::new();
    for e in fs::read_dir(dir).unwrap().flatten() {
        let t = e.file_type().unwrap();
        if t.is_dir() {
            v.extend(files_under(&e.path()));
        } else {
            v.push(e.path());
        }
    }
    v
}

#[cfg(unix)]
#[test]
fn a_still_is_read_only_from_the_captures_own_files() {
    use easyscanner_host::capture::Capture;
    let base = root("stills");
    let victim = base.join("victim.txt");
    fs::write(&victim, b"keep me").unwrap();
    let cap = capture(
        &base,
        &[
            cmd(14, "PHOTOS_START", &json!({"dir": "/phone/s1", "session_id": "s1", "started_utc": "t", "photos": true}).to_string()),
            cmd(17, "PHOTO_ADD", &json!({"file": "/phone/s1/photos/a.jpg", "ts": 100, "w": 2, "h": 2}).to_string()),
            cmd(17, "PHOTO_ADD", &json!({"file": "/phone/s1/photos/b.jpg", "ts": 200, "w": 2, "h": 2}).to_string()),
        ],
    );
    // a line naming a file outside the capture, and a still that is a link to one
    let lines = [
        json!({"n": 1, "file": "../victim.txt", "ts_ns": 100, "w": 2, "h": 2}),
        json!({"n": 2, "file": "still_0002.jpg", "ts_ns": 200, "w": 2, "h": 2}),
    ];
    fs::write(cap.join("stills.jsonl"), lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    std::os::unix::fs::symlink(&victim, cap.join("still_0002.jpg")).unwrap();
    fs::create_dir_all(cap.join("calibration")).unwrap();
    std::os::unix::fs::symlink(&victim, cap.join("calibration/live_intrinsics.json")).unwrap();

    let c = Capture::open(&cap).unwrap();
    assert_eq!(c.stills.iter().map(|s| s.file.as_str()).collect::<Vec<_>>(), ["still_0001.jpg", "still_0002.jpg"]);
    assert!(c.notes.iter().any(|n| n.contains("names its file \"../victim.txt\"")), "{:?}", c.notes);
    assert!(c.notes.iter().any(|n| n == "still_0002.jpg is a link: skipped"), "{:?}", c.notes);
    assert!(c.calibration.files.is_empty(), "a linked calibration file is not the capture's");

    let out = base.join("replay");
    let s = run(&cap, &out);
    assert!(s.notes.iter().any(|n| n.contains("not a file of the capture's own")), "{:?}", s.notes);
    for f in files_under(&out) {
        assert_ne!(fs::read(&f).unwrap_or_default(), b"keep me", "{} is the victim's copy", f.display());
    }
}

#[test]
fn names_in_capture_json_that_would_be_paths_are_not_taken() {
    use easyscanner_host::capture::Capture;
    let base = root("names");
    let c = base.join("20261221-130500");
    fs::create_dir_all(&c).unwrap();
    let meta = json!({"schema": "easyscanner.capture.v1", "capture_id": "../../evil",
                      "record": {"mode": "device", "writer": {"app": "easyscanner"}, "session_id": "/tmp/evil-session"}});
    fs::write(c.join("capture.json"), meta.to_string()).unwrap();
    let cap = Capture::open(&c).unwrap();
    assert_eq!((cap.meta.capture_id.as_str(), cap.meta.record.session_id.as_deref()), ("20261221-130500", None));
    assert!(cap.notes.iter().any(|n| n.contains("capture_id \"../../evil\" is not a capture's name")), "{:?}", cap.notes);
    assert!(cap.notes.iter().any(|n| n.contains("session_id \"/tmp/evil-session\" is not a session's name")), "{:?}", cap.notes);
    // the scripted run's session is named after the folder, inside the replay's
    let out = base.join("replay");
    let o = Options { capture: c.clone(), out: out.clone(), source: Source::Auto, config: None, script: vec![Step::Scan], force: false, sidecar_meta: false, adjust: Default::default(), boardless: None, pace: false, view: None, flash: false };
    replay::run(&o).unwrap();
    let own: Vec<Value> = fs::read_to_string(out.join("engine.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let start = own.iter().find(|l| l["name"] == "PHOTOS_START").expect("the scan's session");
    let arg: Value = serde_json::from_str(start["arg"].as_str().unwrap()).unwrap();
    assert_eq!(arg["dir"], json!(out.join("sessions").join("20261221-130500")));
    assert_eq!(arg["session_id"], "20261221-130500");
    assert!(!base.join("evil").exists() && !Path::new("/tmp/evil-session").exists());
}

#[test]
fn a_log_of_a_used_engine_without_a_snapshot_is_refused_before_anything_is_written() {
    let base = root("not-fresh");
    let cap = capture(&base, &[]);
    let text = fs::read_to_string(cap.join("engine.jsonl")).unwrap().replace("\"fresh\":true", "\"fresh\":false");
    fs::write(cap.join("engine.jsonl"), text).unwrap();
    let out = base.join("replay");
    let o = Options { capture: cap.clone(), out: out.clone(), source: Source::Auto, config: None, script: vec![], force: false, sidecar_meta: false, adjust: Default::default(), boardless: None, pace: false, view: None, flash: false };
    let e = replay::run(&o).unwrap_err();
    assert!(e.contains("no calibration/ snapshot") && e.contains("--force"), "{e}");
    assert!(!out.exists(), "refused before anything was written");
    let forced = replay::run(&Options { force: true, ..o }).unwrap();
    assert!(forced.to_string().contains("NOT fresh, forced"), "{forced}");
}
