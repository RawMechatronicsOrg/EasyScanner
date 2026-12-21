//! The capture a host writes of a stream (docs/STREAM.md, "The capture the
//! host writes"; docs/CAPTURE.md, `record.mode` `stream`): the film remuxed
//! from the received access units without re-encoding ([`crate::mp4`]),
//! timed by their records; the sidecars of the records as they came; the
//! IMU records and the clock exchanges as they came; the stills; the
//! calibration files of the phone's `HELLO`; `stream.jsonl`, the host's own
//! view a line a second; and `run.json` at the end.
//!
//! The film, IMU and clock series are cut together at each video chunk,
//! so their numbers stay in step: a video chunk begins with a key frame and
//! ends at the first key frame at or after `chunk_s` of film, and at a lost
//! connection. When no chunk has been cut for `chunk_s` plus the key frame
//! interval of host time (the video stalled), the IMU and clock files are
//! cut on their own. Every numbered file and `run.json` is written as
//! `.<name>.part` and renamed when complete.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

use easyscanner_stream::clock::Exchange;
use easyscanner_stream::message::{ClockDone, Frame, ImuSample, Json};
use scan_algo::imu_record::ImuRecorder;
use serde_json::{Map, Value, json};

use crate::annexb::{self, Codec, ParamSets};
use crate::capture::Still;
use crate::mp4::Mp4Writer;
use crate::writer::{CaptureWriter, NewCapture, numbered_name};

pub const STREAM_LOG: &str = "stream.jsonl";

/// Notes for `run.json`, each said once: a note of a kind said before (the
/// same but for its numbers: another frame's time) is counted, and the
/// count said with the first.
#[derive(Clone, Debug, Default)]
pub struct Notes {
    list: Vec<(String, u64)>,
    kinds: std::collections::BTreeMap<String, usize>,
}

impl Notes {
    /// True the first time a note of its kind is given.
    pub fn push(&mut self, n: String) -> bool {
        let kind: String = n.chars().map(|c| if c.is_ascii_digit() { '#' } else { c }).collect();
        match self.kinds.get(&kind) {
            Some(&i) => {
                self.list[i].1 += 1;
                false
            }
            None => {
                self.kinds.insert(kind, self.list.len());
                self.list.push((n, 1));
                true
            }
        }
    }

    pub fn extend(&mut self, notes: impl IntoIterator<Item = String>) {
        for n in notes {
            self.push(n);
        }
    }

    /// The kinds of notes given.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Each note, and how often it came when more than once.
    pub fn to_vec(&self) -> Vec<String> {
        self.list.iter().map(|(n, k)| if *k > 1 { format!("{n} ({k} times)") } else { n.clone() }).collect()
    }
}

struct FilmChunk {
    n: u32,
    mp4: Mp4Writer,
    /// Each frame's record, as it came.
    records: Vec<String>,
    first_ts: i64,
}

/// What became of a `FRAME` in the capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filed {
    Written,
    /// Before the connection's first key frame: it cannot be decoded.
    BeforeKey,
    /// No parameter sets to write the chunk's sample entry with.
    NoParams,
    /// The disk has not the room the capture keeps free: why in [`StreamCapture::no_room`].
    NoRoom,
}

pub struct StreamCapture {
    pub w: CaptureWriter,
    codec: Codec,
    size: [u32; 2],
    chunk_s: f64,
    key_interval_s: f64,
    params: Option<ParamSets>,
    chunk: Option<FilmChunk>,
    pub video_chunks: u32,
    pub frames_written: u64,
    /// Each connection's stretch of frames written: first and last `ts_ns`.
    stretches: Vec<(i64, i64)>,
    stretch_open: bool,
    imu_head: Value,
    imu: Option<(u32, ImuRecorder)>,
    pub imu_chunks: u32,
    pub imu_samples: u64,
    pub imu_dropped: u64,
    clock: Option<(u32, BufWriter<File>)>,
    pub clock_chunks: u32,
    last_cut: Instant,
    log: BufWriter<File>,
    pub notes: Notes,
    /// The disk keeps this much free: a chunk or a still that would begin
    /// with less is not written.
    pub min_free: u64,
    /// Why the last chunk or still found no room.
    pub no_room: Option<String>,
}

impl StreamCapture {
    /// Opens the capture: `capture.json`, `calibration/` (the files as
    /// given, byte for byte) and `stream.jsonl`. `imu_head` is the phone's
    /// IMU header (its `HELLO`'s `imu`), `null` without IMU.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        mut w: CaptureWriter,
        meta: &NewCapture,
        calibration: &[(String, Vec<u8>)],
        codec: Codec,
        size: [u32; 2],
        chunk_s: f64,
        key_interval_s: f64,
        imu_head: Value,
    ) -> Result<StreamCapture, String> {
        if !(chunk_s.is_finite() && chunk_s > 0.0) {
            return Err(format!("chunk_s {chunk_s}: a time above 0 is needed"));
        }
        // no interval to count with (a phone's encoder may be told to make key frames at the start only): 1 s
        let key_interval_s = if key_interval_s.is_finite() && key_interval_s > 0.0 { key_interval_s } else { 1.0 };
        for (name, bytes) in calibration {
            w.calibration(name, bytes)?;
        }
        w.write_meta(meta)?;
        let path = w.dir().join(STREAM_LOG);
        let log = OpenOptions::new().create_new(true).append(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(StreamCapture {
            w,
            codec,
            size,
            chunk_s,
            key_interval_s,
            params: None,
            chunk: None,
            video_chunks: 0,
            frames_written: 0,
            stretches: Vec::new(),
            stretch_open: false,
            imu_head,
            imu: None,
            imu_chunks: 0,
            imu_samples: 0,
            imu_dropped: 0,
            clock: None,
            clock_chunks: 0,
            last_cut: Instant::now(),
            log: BufWriter::new(log),
            notes: Notes::default(),
            min_free: 0,
            no_room: None,
        })
    }

    /// A `CODEC_CONFIG`: the parameter sets of the key frames to come.
    pub fn codec_config(&mut self, data: &[u8]) {
        if let Some(p) = ParamSets::from_annexb(self.codec, data) {
            ParamSets::merge_into(&mut self.params, p);
        }
    }

    /// A new connection: its frames are written from its first key frame on.
    pub fn connected(&mut self) {
        self.stretch_open = false;
    }

    /// One `FRAME`, its record's `ts_ns` given.
    pub fn frame(&mut self, f: &Frame, ts_ns: i64) -> Result<Filed, String> {
        if f.is_key() {
            // the newest of each kind of parameter set: a key frame's own, whole or not
            if let Some(p) = ParamSets::from_annexb(self.codec, &f.access_unit) {
                ParamSets::merge_into(&mut self.params, p);
            }
            // a chunk begins with a key frame and ends at the first at or after chunk_s of film
            if self.chunk.as_ref().is_none_or(|c| (ts_ns - c.first_ts) as f64 >= self.chunk_s * 1e9) {
                self.cut_film()?;
                let Some(config) = self.params.as_ref().and_then(|p| p.config_record(self.codec)) else {
                    return Ok(Filed::NoParams);
                };
                if !self.room() {
                    return Ok(Filed::NoRoom);
                }
                let n = self.video_chunks + 1;
                let part = self.w.part(&numbered_name("video", n, "mp4"))?;
                let _ = std::fs::remove_file(&part);
                let mp4 = Mp4Writer::create(&part, self.codec, self.size[0], self.size[1], config).map_err(|e| format!("{}: {e}", part.display()))?;
                self.chunk = Some(FilmChunk { n, mp4, records: Vec::new(), first_ts: ts_ns });
            }
        }
        // a lost connection ended its chunk: until the next key frame nothing decodes
        let Some(c) = self.chunk.as_mut() else {
            return Ok(Filed::BeforeKey);
        };
        // a key frame without its parameter sets gets the latest ones in front
        let au: Vec<u8> = if f.is_key() && !annexb::has_parameter_sets(self.codec, &f.access_unit) {
            let mut b = self.params.as_ref().map(ParamSets::annexb).unwrap_or_default();
            b.extend_from_slice(&f.access_unit);
            b
        } else {
            f.access_unit.clone()
        };
        let pts_us = ts_ns.div_euclid(1000);
        if let Err(e) = c.mp4.add(&annexb::to_sample(self.codec, &au), pts_us, f.is_key()) {
            self.notes.push(format!("frame {ts_ns}: not written: {e}"));
            return Ok(Filed::BeforeKey);
        }
        c.records.push(f.record.text().to_string());
        self.frames_written += 1;
        if self.stretch_open {
            if let Some(s) = self.stretches.last_mut() {
                s.1 = ts_ns;
            }
        } else {
            self.stretches.push((ts_ns, ts_ns));
            self.stretch_open = true;
        }
        Ok(Filed::Written)
    }

    /// The video chunk under way finished, and the IMU and clock files with it.
    pub fn cut(&mut self) -> Result<(), String> {
        self.cut_film()?;
        self.cut_series()
    }

    /// A connection ended: its chunk ends with it.
    pub fn lost(&mut self) -> Result<(), String> {
        self.stretch_open = false;
        self.cut()
    }

    fn cut_film(&mut self) -> Result<(), String> {
        let Some(c) = self.chunk.take() else { return Ok(()) };
        let name = numbered_name("video", c.n, "mp4");
        c.mp4.finish().map_err(|e| format!("{name}: {e}"))?;
        self.w.publish(&name)?;
        let side = numbered_name("video", c.n, "json");
        let text = format!(
            "{{\"chunk\":{},\"file\":\"{name}\",\"codec\":\"{}\",\"size\":[{},{}],\"frames\":[\n{}\n]}}\n",
            c.n,
            self.codec.mime(),
            self.size[0],
            self.size[1],
            c.records.join(",\n")
        );
        let part = self.w.part(&side)?;
        std::fs::write(&part, text).map_err(|e| format!("{}: {e}", part.display()))?;
        self.w.publish(&side)?;
        self.video_chunks = c.n;
        if self.imu.is_some() || self.clock.is_some() {
            self.cut_series()?;
        }
        self.last_cut = Instant::now();
        Ok(())
    }

    fn cut_series(&mut self) -> Result<(), String> {
        if let Some((n, rec)) = self.imu.take() {
            let name = numbered_name("imu", n, "bin");
            rec.finish().map_err(|e| format!("{name}: {e}"))?;
            self.w.publish(&name)?;
            self.imu_chunks = n;
        }
        if let Some((n, mut f)) = self.clock.take() {
            let name = numbered_name("clock", n, "jsonl");
            f.flush().map_err(|e| format!("{name}: {e}"))?;
            drop(f);
            self.w.publish(&name)?;
            self.clock_chunks = n;
        }
        self.last_cut = Instant::now();
        Ok(())
    }

    /// The `IMU` records as they came, every kind.
    pub fn imu(&mut self, samples: &[ImuSample]) -> Result<(), String> {
        if samples.is_empty() || self.imu_head.is_null() {
            return Ok(());
        }
        if self.imu.is_none() {
            let n = self.imu_chunks + 1;
            let mut head: Map<String, Value> = self.imu_head.as_object().cloned().unwrap_or_default();
            head.entry("schema").or_insert(json!(scan_algo::imu_record::SCHEMA));
            head.entry("clock").or_insert(json!("boottime"));
            head.insert("chunk".into(), json!(n));
            head.insert("dropped".into(), json!(self.imu_dropped));
            let part = self.w.part(&numbered_name("imu", n, "bin"))?;
            let _ = std::fs::remove_file(&part);
            let rec = ImuRecorder::create(&part, &Value::Object(head)).map_err(|e| format!("{}: {e}", part.display()))?;
            self.imu = Some((n, rec));
        }
        let (_, rec) = self.imu.as_mut().expect("opened");
        for s in samples {
            rec.write(s.kind, s.t_ns, s.v).map_err(|e| format!("imu: {e}"))?;
        }
        self.imu_samples += samples.len() as u64;
        Ok(())
    }

    /// A `CLOCK_DONE`, as an `x` line.
    pub fn clock_done(&mut self, d: &ClockDone) -> Result<(), String> {
        if self.clock.is_none() {
            let n = self.clock_chunks + 1;
            let part = self.w.part(&numbered_name("clock", n, "jsonl"))?;
            let f = File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
            self.clock = Some((n, BufWriter::new(f)));
        }
        let (_, f) = self.clock.as_mut().expect("opened");
        writeln!(f, "{}", Exchange::from(d).line()).map_err(|e| format!("clock: {e}"))
    }

    /// The video stalled: the IMU and clock files are cut on their own.
    pub fn tick(&mut self) -> Result<(), String> {
        let stall = Duration::try_from_secs_f64(self.chunk_s + self.key_interval_s).unwrap_or(Duration::MAX);
        if self.last_cut.elapsed() >= stall && (self.imu.is_some() || self.clock.is_some()) {
            self.cut_series()?;
        }
        Ok(())
    }

    /// A still with its JPEG: the file, then its line. `meta` is the
    /// `STILL`'s object (a `stills.jsonl` line without `n` and `file`).
    pub fn still(&mut self, meta: &Json, jpeg: &[u8]) -> Result<Still, String> {
        if !self.room() {
            return Err(self.no_room.clone().unwrap_or_default());
        }
        let text = |k: &str| meta.str(k).map(str::to_string);
        let num = |k: &str| meta.get(k).and_then(Value::as_f64);
        let st = Still {
            ts_ns: meta.i64("ts_ns").unwrap_or(0),
            w: meta.i64("w").unwrap_or(0).clamp(0, u32::MAX as i64) as u32,
            h: meta.i64("h").unwrap_or(0).clamp(0, u32::MAX as i64) as u32,
            exposure_ns: meta.i64("exposure_ns"),
            iso: num("iso"),
            focus_diopters: num("focus_diopters"),
            physical_id: text("physical_id"),
            paired: text("paired"),
            same_request: meta.get("same_request").and_then(Value::as_bool),
            id: text("id"),
            intrinsics: meta.get("intrinsics").filter(|v| !v.is_null()).cloned(),
            ..Still::default()
        };
        self.w.add_still(jpeg, st)
    }

    /// The disk has the room the capture keeps free; else why not is in `no_room`.
    fn room(&mut self) -> bool {
        match crate::writer::free_bytes(self.w.dir()) {
            Some(free) if free < self.min_free => {
                self.no_room = Some(format!("the disk holding the capture has {} MiB free, less than the {} MiB it keeps", free >> 20, self.min_free >> 20));
                false
            }
            _ => true,
        }
    }

    /// A line of `stream.jsonl`, at once on the disk.
    pub fn log(&mut self, line: &Value) {
        let ok = serde_json::to_writer(&mut self.log, line).is_ok() && self.log.write_all(b"\n").is_ok() && self.log.flush().is_ok();
        if !ok {
            self.notes.push(format!("{STREAM_LOG}: a line could not be written"));
        }
    }

    /// Each connection's stretch of frames written, as `run.json`'s `film`.
    pub fn film(&self) -> Vec<Value> {
        self.stretches.iter().map(|(a, b)| json!({"t_start_ns": a, "t_end_ns": b})).collect()
    }

    /// Everything still open finished, then `run.json` with `run`'s keys
    /// and the counts of the files.
    pub fn finish(&mut self, mut run: Map<String, Value>) -> Result<(), String> {
        self.cut()?;
        run.insert("video_chunks".into(), json!(self.video_chunks));
        run.insert("clock_chunks".into(), json!(self.clock_chunks));
        run.insert("imu_chunks".into(), json!(self.imu_chunks));
        run.insert("imu_samples".into(), json!(self.imu_samples));
        run.insert("imu_dropped".into(), json!(self.imu_dropped));
        run.insert("film".into(), Value::Array(self.film()));
        run.insert("stills".into(), json!(self.w.stills()));
        run.entry("physical_ids").or_insert(json!([]));
        if !self.notes.is_empty() {
            let notes = run.entry("notes").or_insert(json!([]));
            if let Some(a) = notes.as_array_mut() {
                a.extend(self.notes.to_vec().into_iter().map(|n| json!(n)));
            }
        }
        self.w.finish(&Value::Object(run)).map(|_| ())
    }
}
