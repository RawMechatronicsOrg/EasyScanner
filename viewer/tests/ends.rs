//! The program itself, off screen: when who started it ends, it ends too, but for one that shows a finished room and is to stay. It needs a graphics card.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn begun(folder: &Path, more: &[&str]) -> Child {
    let steps = folder.join("steps.json");
    std::fs::write(&steps, r#"[{"at": 300.0}]"#).unwrap();
    Command::new(env!("CARGO_BIN_EXE_easyscanner-viewer")).args(["--led", "--host", "none", "--size", "320x240", "--stills"]).arg(&steps).args(more).stdin(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap()
}

/// Whether it ends by itself within `s`.
fn ends(p: &mut Child, s: u64) -> bool {
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(s) {
        if let Some(how) = p.try_wait().unwrap() {
            assert!(how.success(), "{how}");
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

/// A folder with the smallest finished room there is.
fn room() -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-ends-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("room.json"), r#"{"version": 1, "size_mm": [1, 1, 1], "grid": {"low": [0, 0, 0], "pieces": [1, 1, 1], "side": 0.24, "cube": 0.015, "span": 0.27, "step": 0.005}}"#).unwrap();
    let mut b = 1i64.to_le_bytes().to_vec();
    b.extend([0i32, 1].iter().flat_map(|n| n.to_le_bytes()));
    b.extend([0; 12]);
    std::fs::write(d.join("room.bin"), b).unwrap();
    d
}

#[test]
fn it_ends_with_who_started_it_unless_it_is_to_stay_with_a_finished_room() {
    let d = room();
    let folder = d.to_string_lossy().into_owned();
    for (more, goes) in [(vec!["--room", "http://127.0.0.1:9/room"], true), (vec!["--room", "http://127.0.0.1:9/room", "--stays"], true), (vec![folder.as_str()], true), (vec![folder.as_str(), "--stays"], false)] {
        let mut p = begun(&d, &more);
        assert!(!ends(&mut p, 3), "{more:?}: while somebody holds its input it stays");
        drop(p.stdin.take());
        let gone = ends(&mut p, if goes { 20 } else { 3 });
        if !gone {
            p.kill().unwrap();
            p.wait().unwrap();
        }
        assert_eq!(gone, goes, "{more:?}");
    }
    std::fs::remove_dir_all(&d).unwrap();
}
