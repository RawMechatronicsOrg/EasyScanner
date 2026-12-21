//! The raw inertial samples of a photo session, `<session>/imu.bin`, for a
//! reconstruction to use later (visual-inertial refinement, rolling
//! shutter): everything the phone's gyroscope and accelerometer delivered
//! while the session was open, unfiltered, in the sensors' own clock. The
//! format is `easyscanner.imu.v1` (`docs/HOSTED.md`, "IMU files"), the same
//! as a hosted recording's `imu_NNNN.bin` files, with one header dialect.
//!
//! ```text
//! offset 0   8 bytes   magic "ESIMU01\n"
//! offset 8   u32 LE    n = length of the JSON header in bytes
//! offset 12  n bytes   JSON header (UTF-8), space-padded so the records start 8-aligned
//! then       24 bytes per record, little-endian:
//!              i64 t_ns   SensorEvent.timestamp (CLOCK_BOOTTIME, ns)
//!              u32 kind   1 gyroscope (rad/s), 2 accelerometer (m/s²)
//!              f32 x, y, z  in Android's sensor frame
//! ```
//!
//! numpy: `np.frombuffer(b, np.dtype([('t','<i8'),('kind','<u4'),('x','<f4'),('y','<f4'),('z','<f4')]), offset=12+n)`.
//!
//! Records are in arrival order: each kind on its own is in time order, the
//! two kinds come interleaved in batches — sort by `t_ns` to merge them. The
//! header says how the camera's timestamps relate to this clock
//! (`camera_timestamp_source`, `camera_to_imu_base_ns`) and carries the
//! camera↔IMU calibration known when the session opened; the one in use at
//! the close is written next to it as `imu_calib.json`. `clock` is
//! `boottime`, `requested_hz` the rate asked of the sensors and `sensors` one
//! object per kind, as in a recording's files.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use serde_json::{Value, json};

pub const IMU_FILE: &str = "imu.bin";
pub const MAGIC: [u8; 8] = *b"ESIMU01\n";
pub const SCHEMA: &str = "easyscanner.imu.v1";
pub const RECORD_BYTES: usize = 24;
/// Flush at least this often (sensor time): a killed process loses no more.
const FLUSH_NS: i64 = 1_000_000_000;

/// One sample as stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub t_ns: i64,
    pub kind: u32,
    pub v: [f32; 3],
}

/// The fixed part of the header, with `meta` (camera, clocks, rate,
/// calibration, sensors) merged in. `clock` is the one key of it a reader
/// parses; the others are sentences for a person.
pub fn header(meta: Value) -> Value {
    let mut h = json!({
        "schema": SCHEMA,
        "record": "<i8 t_ns, <u4 kind, <f4 x, <f4 y, <f4 z (24 bytes, little-endian)",
        "kinds": {
            "1": "gyroscope, rad/s (TYPE_GYROSCOPE: the OS's bias estimate already removed)",
            "2": "accelerometer, m/s^2 (TYPE_ACCELEROMETER, gravity included)",
        },
        "frame": "Android sensor frame: x right, y up, z out of the screen, in the device's natural orientation",
        "clock": "boottime",
        "order": "each kind in time order; kinds interleaved in batches — sort by t_ns to merge",
        "camera_clock": "t_imu = t_cam + camera_to_imu_base_ns + calibration.offset_ms·1e6",
    });
    if let (Some(h), Value::Object(m)) = (h.as_object_mut(), meta) {
        h.extend(m);
    }
    h
}

pub struct ImuRecorder {
    w: BufWriter<File>,
    n: u64,
    flushed_at: i64,
}

impl ImuRecorder {
    /// Start a new file at `path`; an existing one is never overwritten.
    pub fn create(path: &Path, header: &Value) -> io::Result<Self> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);
        let mut text = serde_json::to_vec(header)?;
        // trailing spaces keep it valid JSON and the records 8-aligned
        while !(MAGIC.len() + 4 + text.len()).is_multiple_of(8) {
            text.push(b' ');
        }
        w.write_all(&MAGIC)?;
        w.write_all(&(text.len() as u32).to_le_bytes())?;
        w.write_all(&text)?;
        w.flush()?;
        Ok(ImuRecorder { w, n: 0, flushed_at: i64::MIN })
    }

    pub fn write(&mut self, kind: u32, t_ns: i64, v: [f32; 3]) -> io::Result<()> {
        let mut rec = [0u8; RECORD_BYTES];
        rec[0..8].copy_from_slice(&t_ns.to_le_bytes());
        rec[8..12].copy_from_slice(&kind.to_le_bytes());
        for (i, c) in v.iter().enumerate() {
            rec[12 + 4 * i..16 + 4 * i].copy_from_slice(&c.to_le_bytes());
        }
        self.w.write_all(&rec)?;
        self.n += 1;
        if self.flushed_at == i64::MIN {
            self.flushed_at = t_ns;
        } else if t_ns - self.flushed_at >= FLUSH_NS {
            self.flush()?;
            self.flushed_at = t_ns;
        }
        Ok(())
    }

    /// Everything written so far onto the disk (the app is leaving the screen).
    pub fn flush(&mut self) -> io::Result<()> {
        self.w.flush()
    }

    pub fn count(&self) -> u64 {
        self.n
    }

    /// Flush and close; the number of records.
    pub fn finish(mut self) -> io::Result<u64> {
        self.w.flush()?;
        self.w.get_ref().sync_all()?;
        Ok(self.n)
    }
}

/// Read an `imu.bin` back: its header and records.
pub fn read(path: &Path) -> io::Result<(Value, Vec<Record>)> {
    let mut b = Vec::new();
    File::open(path)?.read_to_end(&mut b)?;
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    if b.len() < 12 || b[0..8] != MAGIC {
        return Err(bad("not an imu.bin"));
    }
    let n = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let body = b.get(12 + n..).ok_or_else(|| bad("header runs past the end"))?;
    let head: Value = serde_json::from_slice(&b[12..12 + n])?;
    let f32_at = |r: &[u8], i: usize| f32::from_le_bytes(r[i..i + 4].try_into().unwrap());
    let recs = body
        .as_chunks::<RECORD_BYTES>()
        .0
        .iter()
        .map(|r| Record {
            t_ns: i64::from_le_bytes(r[0..8].try_into().unwrap()),
            kind: u32::from_le_bytes(r[8..12].try_into().unwrap()),
            v: [f32_at(r, 12), f32_at(r, 16), f32_at(r, 20)],
        })
        .collect();
    Ok((head, recs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_aligned_and_never_overwrite() {
        let dir = std::env::temp_dir().join(format!("es-imu-record-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(IMU_FILE);
        let head = header(json!({
            "camera_id": "0",
            "camera_timestamp_source": "realtime",
            "requested_hz": 200,
            "sensors": [{ "kind": 1, "name": "Gyro" }, { "kind": 2, "name": "Accel" }],
        }));
        let mut r = ImuRecorder::create(&path, &head).unwrap();
        let t0 = 1_234_567_890_123_456_789i64;
        r.write(1, t0, [0.1, -0.2, 0.3]).unwrap();
        r.write(2, t0 + 5_000_000, [0.0, 9.81, -0.5]).unwrap();
        r.write(1, t0 + 2_000_000_000, [1.0, 2.0, 3.0]).unwrap();
        assert_eq!(r.finish().unwrap(), 3);

        let bytes = std::fs::read(&path).unwrap();
        let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        assert_eq!((12 + n) % 8, 0, "records start 8-aligned");
        assert_eq!((bytes.len() - 12 - n) % RECORD_BYTES, 0);
        let (h, recs) = read(&path).unwrap();
        assert_eq!(h["schema"], SCHEMA);
        assert_eq!(h["camera_id"], "0");
        // the keys a reader parses, in the dialect of a recording's files
        assert_eq!(h["clock"], "boottime");
        assert_eq!(h["requested_hz"], 200);
        assert_eq!(h["sensors"][1]["kind"], 2);
        assert!(h["kinds"]["1"].as_str().unwrap().contains("rad/s"));
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0], Record { t_ns: t0, kind: 1, v: [0.1, -0.2, 0.3] });
        assert_eq!(recs[1].kind, 2);
        assert_eq!(recs[2].t_ns, t0 + 2_000_000_000);
        // a session's file is never written over
        assert!(ImuRecorder::create(&path, &head).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A hosted recording writes its `imu_NNNN.bin` files in Kotlin (`ImuFiles.kt`);
    /// the app's JVM tests check that writer against this golden file, and this
    /// reader must read it: one format on both sides.
    #[test]
    fn reads_a_hosted_recordings_golden_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../app/src/test/resources/imu_golden.bin");
        let (h, recs) = read(&path).unwrap();
        assert_eq!(h["schema"], SCHEMA);
        assert_eq!(h["chunk"], 1);
        assert_eq!(h["clock"], "boottime");
        assert_eq!(h["requested_hz"], 400);
        assert_eq!(h["sensors"].as_array().unwrap().len(), 4);
        assert_eq!(
            recs,
            vec![
                Record { t_ns: 1_000_000_000, kind: 1, v: [0.5, -0.25, 1.0] },
                Record { t_ns: 1_000_000_000, kind: 2, v: [0.0, 9.75, -0.125] },
                Record { t_ns: 1_002_500_000, kind: 3, v: [0.515625, -0.25, 1.0] },
                Record { t_ns: 1_002_500_000, kind: 4, v: [0.0, 9.75, -0.125] },
            ]
        );
    }
}
