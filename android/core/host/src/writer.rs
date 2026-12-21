//! Writing a capture, `easyscanner.capture.v1` (`docs/CAPTURE.md`): the
//! counterpart of [`crate::capture`], which reads back everything written
//! here.
//!
//! The rules a writer keeps:
//!
//! - The folder's name is the `capture_id`: a letter or digit, then up to 79
//!   of `A-Z a-z 0-9 _ -`. A folder that exists is never written into.
//! - `capture.json` is written once and never changes; `run.json` likewise,
//!   last. Both, like every file of a numbered series, are written as
//!   `.<name>.part` and renamed into place when complete
//!   ([`CaptureWriter::part`], [`CaptureWriter::publish`]); a file that has
//!   its final name is never written again.
//! - A still's JPEG gets its final name before its line is appended to
//!   `stills.jsonl`, so a line always has its file.
//! - `calibration/` holds the calibration files byte for byte as they were
//!   at the open, `calibration/close/` those that differ at the close.
//!
//! A hosted capture (`record.mode` `hosted`) is a hosted recording's files
//! fetched as they are, with `capture.json`, the stills and `calibration/`
//! added; its `run.json` is the phone's. A stream capture (`stream`) will
//! write its chunks through [`CaptureWriter::part`] and
//! [`CaptureWriter::publish`], and its `run.json` with
//! [`CaptureWriter::finish`].

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;

use crate::capture::{CALIBRATION_DIR, CAPTURE_JSON, CalibrationInfo, Clocks, Device, ImuInfo, RUN_JSON, RecordInfo, SCHEMA, STILLS, Still};
use crate::sha256;

/// `capture.json` but its `schema` and `capture_id`, which the writer sets.
#[derive(Serialize, Clone, Debug, Default)]
pub struct NewCapture {
    /// `yyyy-MM-ddTHH:mm:ssZ` ([`utc`]).
    pub started_utc: Option<String>,
    pub record: RecordInfo,
    pub device: Device,
    pub clocks: Clocks,
    /// The camera block as the phone gave it; `null` without a film.
    pub camera: Option<Value>,
    /// `null` without IMU files.
    pub imu: Option<ImuInfo>,
    pub calibration: CalibrationInfo,
    /// Optional: what the host got from the phone, as it got it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Value>,
}

#[derive(Serialize)]
struct CaptureJsonOut<'a> {
    schema: &'static str,
    capture_id: &'a str,
    #[serde(flatten)]
    rest: &'a NewCapture,
}

/// A capture being written, in its own folder.
#[derive(Debug)]
pub struct CaptureWriter {
    dir: PathBuf,
    id: String,
    stills: u32,
    stills_file: Option<File>,
}

pub use crate::capture::valid_id;

/// `<prefix>_NNNN.<ext>`: a numbered file's name, at least four digits.
pub fn numbered_name(prefix: &str, n: u32, ext: &str) -> String {
    format!("{prefix}_{n:04}.{ext}")
}

/// A file name a capture can hold: no folder, nothing hidden.
fn plain_name(name: &str) -> Result<(), String> {
    let ok = !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', ':']);
    if ok { Ok(()) } else { Err(format!("{name:?} is not a file name a capture holds")) }
}

impl CaptureWriter {
    /// A new capture in `dir`, which must not exist; its name is the
    /// capture's id. Its parent is made where it is missing.
    pub fn create(dir: &Path) -> Result<CaptureWriter, String> {
        let id = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if !valid_id(&id) {
            return Err(format!("{}: a capture's folder is named a letter or digit, then up to 79 of A-Z a-z 0-9 _ -", dir.display()));
        }
        if dir.exists() {
            return Err(format!("{} exists: a capture is written into a new folder", dir.display()));
        }
        if let Some(p) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        fs::create_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(CaptureWriter { dir: dir.to_path_buf(), id, stills: 0, stills_file: None })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn capture_id(&self) -> &str {
        &self.id
    }

    /// Stills written so far.
    pub fn stills(&self) -> u32 {
        self.stills
    }

    /// `capture.json`, once.
    pub fn write_meta(&mut self, c: &NewCapture) -> Result<PathBuf, String> {
        let out = CaptureJsonOut { schema: SCHEMA, capture_id: &self.id, rest: c };
        let mut text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
        text.push('\n');
        self.write_file(CAPTURE_JSON, text.as_bytes())
    }

    /// A still: its JPEG as `still_NNNN.jpg`, then its line in
    /// `stills.jsonl`. `n`, `file`, `bytes` and `sha256` of `still` are the
    /// writer's; the rest is the caller's. Returns the line written.
    pub fn add_still(&mut self, jpeg: &[u8], mut still: Still) -> Result<Still, String> {
        let n = self.stills + 1;
        let name = numbered_name("still", n, "jpg");
        self.write_file(&name, jpeg)?;
        still.n = n;
        still.file = name;
        still.bytes = Some(jpeg.len() as u64);
        still.sha256 = Some(sha256::hex(jpeg));
        let mut line = serde_json::to_string(&still).map_err(|e| e.to_string())?;
        line.push('\n');
        if self.stills_file.is_none() {
            let p = self.dir.join(STILLS);
            self.stills_file = Some(OpenOptions::new().create(true).append(true).open(&p).map_err(|e| format!("{}: {e}", p.display()))?);
        }
        let f = self.stills_file.as_mut().expect("opened");
        f.write_all(line.as_bytes()).and_then(|_| f.sync_data()).map_err(|e| format!("{STILLS}: {e}"))?;
        self.stills = n;
        Ok(still)
    }

    /// A calibration file as it was at the open: `calibration/<name>`.
    pub fn calibration(&mut self, name: &str, bytes: &[u8]) -> Result<PathBuf, String> {
        plain_name(name)?;
        self.write_file(&format!("{CALIBRATION_DIR}/{name}"), bytes)
    }

    /// A calibration file whose contents differ at the close: `calibration/close/<name>`.
    pub fn calibration_at_close(&mut self, name: &str, bytes: &[u8]) -> Result<PathBuf, String> {
        plain_name(name)?;
        self.write_file(&format!("{CALIBRATION_DIR}/close/{name}"), bytes)
    }

    /// Where a file of the capture is written before it is complete:
    /// `.<name>.part` beside it.
    pub fn part(&self, name: &str) -> Result<PathBuf, String> {
        plain_name(name)?;
        Ok(self.dir.join(format!(".{name}.part")))
    }

    /// The part of `name` renamed into place, its bytes on the disk first.
    /// A file that has its final name already is not replaced.
    pub fn publish(&self, name: &str) -> Result<PathBuf, String> {
        publish(&self.part(name)?, &self.dir.join(name))
    }

    /// `run.json`, written last: what the capture came to. Not for a hosted
    /// capture, whose `run.json` is the phone's.
    pub fn finish(&mut self, run: &Value) -> Result<PathBuf, String> {
        let mut text = serde_json::to_string_pretty(run).map_err(|e| e.to_string())?;
        text.push('\n');
        self.write_file(RUN_JSON, text.as_bytes())
    }

    /// `rel` (`name` or `folder/name`) written as `.<name>.part` and renamed.
    fn write_file(&self, rel: &str, bytes: &[u8]) -> Result<PathBuf, String> {
        let to = self.dir.join(rel);
        let folder = to.parent().expect("inside the capture");
        fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        let name = to.file_name().expect("a name").to_string_lossy().into_owned();
        let part = folder.join(format!(".{name}.part"));
        if to.exists() {
            return Err(format!("{} exists: a capture's file is written once", to.display()));
        }
        let mut f = File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
        f.write_all(bytes).map_err(|e| format!("{}: {e}", part.display()))?;
        drop(f);
        publish(&part, &to)
    }
}

/// `part` renamed to `to` once its bytes are on the disk; `to` must not exist.
pub fn publish(part: &Path, to: &Path) -> Result<PathBuf, String> {
    if to.exists() {
        return Err(format!("{} exists: a file with its final name is not written again", to.display()));
    }
    File::open(part).and_then(|f| f.sync_all()).map_err(|e| format!("{}: {e}", part.display()))?;
    fs::rename(part, to).map_err(|e| format!("{} → {}: {e}", part.display(), to.display()))?;
    // the rename on the disk too (Linux; elsewhere a folder cannot be opened so, and this is skipped)
    if let Some(d) = to.parent()
        && let Ok(f) = File::open(d)
    {
        let _ = f.sync_all();
    }
    Ok(to.to_path_buf())
}

/// A time as `capture.json` and `run.json` carry it: `yyyy-MM-ddTHH:mm:ssZ`, UTC.
pub fn utc(t: SystemTime) -> String {
    let secs = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // the proleptic Gregorian calendar from a day count (H. Hinnant's civil_from_days)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// The bytes free for this program on the disk that holds `path`; `None`
/// where it cannot be told.
#[cfg(unix)]
pub fn free_bytes(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a NUL-terminated path and a statvfs the call fills
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return None;
    }
    Some((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
}

#[cfg(not(unix))]
pub fn free_bytes(_path: &Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn utc_times() {
        let at = |s: u64| utc(UNIX_EPOCH + Duration::from_secs(s));
        assert_eq!(at(0), "1970-01-01T00:00:00Z");
        assert_eq!(at(1_766_318_400), "2025-12-21T12:00:00Z");
        assert_eq!(at(1_797_854_400), "2026-12-21T12:00:00Z");
        assert_eq!(at(1_709_251_199), "2024-02-29T23:59:59Z");
        assert_eq!(at(951_782_400), "2000-02-29T00:00:00Z");
    }

    #[test]
    fn names() {
        assert!(valid_id("scan-20261221-120000-a1b2c3") && valid_id("a") && valid_id(&"x".repeat(80)));
        assert!(!valid_id("") && !valid_id("-a") && !valid_id("a.b") && !valid_id(&"x".repeat(81)) && !valid_id("a/b"));
        assert_eq!(numbered_name("video", 1, "mp4"), "video_0001.mp4");
        assert_eq!(numbered_name("imu", 12345, "bin"), "imu_12345.bin");
        assert!(plain_name("live_intrinsics.json").is_ok());
        assert!(plain_name("../x").is_err() && plain_name(".x").is_err() && plain_name("a/b").is_err());
    }
}
