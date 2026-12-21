//! What the probe keeps of a stream, and the numbers it makes of it: per
//! frame its sensor time and record, its size, when its first and last byte
//! came on the PC's clock; per `IMU` message its samples' times and its
//! arrival; the clock exchanges; the phone's `STATUS`es.
//!
//! The latencies go through the clock fit ([`crate::stats::clock_fit`]):
//! - *exposure to arrival*: from the frame's `ts_ns` (the start of the first
//!   row's exposure) to its last byte read on the PC, as the host's
//!   `latency_ms.arrival`;
//! - *exposure to first byte*: to its first byte read;
//! - *after readout*: exposure to arrival less exposure and rolling-shutter
//!   skew, i.e. from the end of the last row's exposure: what the phone's
//!   image processor, encoder, queue and the network took;
//! - *receive*: from the first byte to the last, on the PC's clock alone.
//!
//! A record with the phone's times (docs/STREAM.md, "FRAME": `result_ns`,
//! `encoded_ns`, `queued_ns`, `sent_ns`, on the camera clock) cuts the
//! phone's part ([`SPLIT`]): from the end of the readout to the capture
//! result reaching the stream, to the encoder's output reaching it, from that
//! output to the `FRAME` queued (the wait for its result), queued to written,
//! and written to its first byte read here (through the fit).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use easyscanner_stream::clock::{Exchange, Fit};
use easyscanner_stream::message::{Frame, FrameOut, Json, Message};
use easyscanner_stream::records::FrameRecord;
use serde_json::{Map, Value, json};

use crate::stats::{Spread, latency_ms, r2, spread_json};

/// One `FRAME` as it came.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameRow {
    /// The connection it came on, from 1.
    pub conn: u32,
    pub frame_number: Option<i64>,
    /// The start of the first row's exposure, camera clock.
    pub ts_ns: i64,
    pub pts_us: i64,
    pub key: bool,
    pub au_bytes: usize,
    pub exposure_ns: Option<i64>,
    pub skew_ns: Option<i64>,
    pub duration_ns: Option<i64>,
    pub iso: Option<f64>,
    /// When its first byte was read, PC clock (µs of the probe's reference).
    pub t_first_us: i64,
    /// When its last byte was read.
    pub t_arrival_us: i64,
    /// The phone's times, camera clock, where the record has them.
    pub result_ns: Option<i64>,
    pub encoded_ns: Option<i64>,
    pub queued_ns: Option<i64>,
    pub sent_ns: Option<i64>,
}

/// The stages of [`FrameRow::split_ms`], in order.
pub const SPLIT: [&str; 5] = ["readout_to_result", "readout_to_encoded", "encoded_to_queued", "queued_to_sent", "sent_to_first_byte"];

impl FrameRow {
    /// `f` as it came, its record read as a sidecar's ([`FrameRecord`]).
    pub fn new(f: &Frame, conn: u32, t_first_us: i64, t_arrival_us: i64) -> Result<FrameRow, String> {
        let r: FrameRecord = serde_json::from_str(f.record.text()).map_err(|e| e.to_string())?;
        Ok(FrameRow {
            conn,
            frame_number: r.frame_number,
            ts_ns: r.ts_ns,
            pts_us: f.pts_us,
            key: f.is_key(),
            au_bytes: f.access_unit.len(),
            exposure_ns: r.exposure_ns,
            skew_ns: r.skew_ns,
            duration_ns: r.duration_ns,
            iso: r.iso,
            t_first_us,
            t_arrival_us,
            result_ns: f.record.i64("result_ns"),
            encoded_ns: f.record.i64("encoded_ns"),
            queued_ns: f.record.i64("queued_ns"),
            sent_ns: f.record.i64("sent_ns"),
        })
    }

    /// The phone's part from the end of the readout, ms, stage by stage
    /// ([`SPLIT`]); the last through `fit`. `None` where the record lacks a time.
    pub fn split_ms(&self, fit: Option<&Fit>) -> [Option<f64>; 5] {
        let end = self.readout_ns().map(|r| self.ts_ns + r);
        let ms = |a: Option<i64>, b: Option<i64>| a.zip(b).map(|(a, b)| (b - a) as f64 / 1e6);
        [
            ms(end, self.result_ns),
            ms(end, self.encoded_ns),
            ms(self.encoded_ns, self.queued_ns),
            ms(self.queued_ns, self.sent_ns),
            fit.zip(self.sent_ns).map(|(fit, s)| latency_ms(fit, s, self.t_first_us)),
        ]
    }

    /// From the start of the first row's exposure to the end of the last
    /// row's: the exposure plus the rolling shutter's skew, ns.
    pub fn readout_ns(&self) -> Option<i64> {
        Some(self.exposure_ns? + self.skew_ns.unwrap_or(0))
    }
}

/// One `IMU` message as it came.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuRow {
    pub t_arrival_us: i64,
    pub samples: usize,
    /// Its oldest and newest samples' times, on the IMU's clock (`CLOCK_BOOTTIME`).
    pub oldest_ns: i64,
    pub newest_ns: i64,
}

/// What the probe makes of frame `i` with the one before it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Derived {
    pub exp_to_arrival_ms: Option<f64>,
    pub exp_to_first_ms: Option<f64>,
    pub after_readout_ms: Option<f64>,
    pub recv_ms: f64,
    /// Since the frame before it on the same connection, PC clock.
    pub inter_arrival_ms: Option<f64>,
    /// Its inter-arrival less its inter-exposure: how much later than the
    /// frame before it this one came (RFC 3550's `D`).
    pub transit_delta_ms: Option<f64>,
    /// Frames the camera made between the one before it and this one that never came.
    pub missing_before: u64,
    /// [`FrameRow::split_ms`].
    pub split: [Option<f64>; 5],
}

pub fn derive(frames: &[FrameRow], i: usize, fit: Option<&Fit>) -> Derived {
    let f = &frames[i];
    let prev = i.checked_sub(1).map(|j| &frames[j]);
    let exp = fit.map(|fit| latency_ms(fit, f.ts_ns, f.t_arrival_us));
    let same = prev.filter(|p| p.conn == f.conn);
    let inter = same.map(|p| (f.t_arrival_us - p.t_arrival_us) as f64 / 1000.0);
    Derived {
        exp_to_arrival_ms: exp,
        exp_to_first_ms: fit.map(|fit| latency_ms(fit, f.ts_ns, f.t_first_us)),
        after_readout_ms: exp.zip(f.readout_ns()).map(|(e, r)| e - r as f64 / 1e6),
        recv_ms: (f.t_arrival_us - f.t_first_us) as f64 / 1000.0,
        inter_arrival_ms: inter,
        transit_delta_ms: same.zip(inter).map(|(p, inter)| inter - (f.ts_ns - p.ts_ns) as f64 / 1e6),
        missing_before: match (prev.and_then(|p| p.frame_number), f.frame_number) {
            (Some(a), Some(b)) if b > a + 1 => (b - a - 1) as u64,
            _ => 0,
        },
        split: f.split_ms(fit),
    }
}

/// The numbers of a stretch of the stream.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub frames: usize,
    pub key_frames: usize,
    pub missing: u64,
    /// The camera time the frames cover, s: one frame interval each.
    pub span_s: Option<f64>,
    pub fps: Option<f64>,
    pub bitrate_bps: Option<f64>,
    pub frame_bytes: Option<Spread>,
    pub key_frame_bytes: Option<Spread>,
    pub exp_to_arrival: Option<Spread>,
    pub exp_to_first: Option<Spread>,
    pub after_readout: Option<Spread>,
    pub recv: Option<Spread>,
    pub inter_arrival: Option<Spread>,
    /// `|D|` of each frame, ms.
    pub jitter: Option<Spread>,
    pub imu_batches: usize,
    pub imu_samples: u64,
    /// Samples a second, every kind together, over the samples' own times.
    pub imu_rate_hz: Option<f64>,
    /// From a batch's newest sample to its arrival, ms; and from its oldest.
    pub imu_late_newest: Option<Spread>,
    pub imu_late_oldest: Option<Spread>,
    /// The phone's part, stage by stage ([`SPLIT`]).
    pub split: [Option<Spread>; 5],
}

/// The film's elementary stream, Annex B, from the first key frame on.
struct VideoOut {
    file: BufWriter<File>,
    config: Vec<u8>,
    started: bool,
}

/// Everything the probe keeps of one stream, across its connections.
#[derive(Default)]
pub struct Recorder {
    pub stream_id: Option<String>,
    /// The phone's last `HELLO`.
    pub phone_hello: Option<Value>,
    /// Hosted: `/stream/open`'s and `/stream/close`'s answers.
    pub open: Option<Value>,
    pub close: Option<Value>,
    /// `[w, h]` of the film, from the `HELLO`'s camera block.
    pub video_size: Option<[u32; 2]>,
    /// Added to an IMU sample's time (`CLOCK_BOOTTIME`) to put it on the
    /// camera clock: 0 when the camera stamps `realtime`, else
    /// `−boot_minus_mono_ns`.
    pub imu_to_camera_ns: i64,
    pub frames: Vec<FrameRow>,
    pub imu: Vec<ImuRow>,
    /// Per kind: samples, the first and the last sample's time.
    pub imu_kinds: BTreeMap<u32, (u64, i64, i64)>,
    pub exchanges: Vec<Exchange>,
    /// Each `STATUS` with its arrival, PC clock.
    pub statuses: Vec<(i64, Value)>,
    pub codec_configs: u64,
    pub pings: u64,
    pub configs: u64,
    pub commands: u64,
    pub stills: u64,
    pub results_sent: u64,
    pub connections: u32,
    /// Why each connection that was lost was lost.
    pub lost: Vec<String>,
    /// The phone's `END`, its reason.
    pub phone_end: Option<String>,
    pub notes: Vec<String>,
    video_out: Option<VideoOut>,
}

fn obj(v: Value) -> Json {
    Json::from_value(v).expect("an object")
}

impl Recorder {
    /// Writes the film's elementary stream into `path` as it comes.
    pub fn save_video(&mut self, path: &Path) -> io::Result<()> {
        self.video_out = Some(VideoOut { file: BufWriter::new(File::create(path)?), config: Vec::new(), started: false });
        Ok(())
    }

    /// A connection began with the phone's `HELLO`: its number.
    pub fn connected(&mut self, stream_id: &str, hello: &Json) -> u32 {
        self.connections += 1;
        self.stream_id = Some(stream_id.to_owned());
        let clocks = hello.get("clocks");
        let source = clocks.and_then(|c| c.get("timestamp_source")).and_then(Value::as_str);
        let bmm = clocks.and_then(|c| c.get("boot_minus_mono_ns")).and_then(Value::as_i64);
        self.imu_to_camera_ns = match (source, bmm) {
            (Some("realtime"), _) => 0,
            (_, Some(b)) => -b,
            (_, None) => {
                self.notes.push("the HELLO's clocks give no boot_minus_mono_ns: IMU lateness taken on the camera clock as it is".into());
                0
            }
        };
        self.video_size = hello.get("camera").and_then(|c| c.get("video_size")).and_then(Value::as_array).and_then(|a| {
            let w = a.first()?.as_u64()?;
            let h = a.get(1)?.as_u64()?;
            Some([w as u32, h as u32])
        });
        self.phone_hello = Some(Value::Object(hello.object().clone()));
        self.connections
    }

    /// A message of connection `conn`, its first byte read at `t_first_us`
    /// and its last at `t_us`: what to answer, if anything (a `RESULT` when
    /// `echo_results`, a `COMMAND_ANSWER`).
    pub fn message(&mut self, m: Message, conn: u32, t_first_us: i64, t_us: i64, echo_results: bool) -> Option<Message> {
        match m {
            Message::Frame(f) => {
                if let Some(v) = &mut self.video_out {
                    v.started |= f.is_key();
                    if v.started {
                        if f.is_key() && !v.config.is_empty() {
                            let _ = v.file.write_all(&v.config);
                        }
                        let _ = v.file.write_all(&f.access_unit);
                    }
                }
                let row = match FrameRow::new(&f, conn, t_first_us, t_us) {
                    Ok(row) => row,
                    Err(e) => {
                        // a phone whose every record fails says so a few times, not thirty a second
                        if self.notes.len() < 20 {
                            self.notes.push(format!("a FRAME left out, its record does not read ({e}): {}", f.record.text()));
                        }
                        return None;
                    }
                };
                let ts = row.ts_ns;
                self.frames.push(row);
                let size = self.video_size?;
                // the phone draws a result only with its frame's size (FRAME_W, FRAME_H); the rest is NaN, nothing to draw
                echo_results.then(|| Message::Result(FrameOut { ts_ns: ts, header_len: 2, floats: vec![size[0] as f32, size[1] as f32] }))
            }
            Message::Imu(samples) => {
                let (Some(oldest), Some(newest)) = (samples.iter().map(|s| s.t_ns).min(), samples.iter().map(|s| s.t_ns).max()) else {
                    return None;
                };
                for s in &samples {
                    let k = self.imu_kinds.entry(s.kind).or_insert((0, s.t_ns, s.t_ns));
                    k.0 += 1;
                    k.1 = k.1.min(s.t_ns);
                    k.2 = k.2.max(s.t_ns);
                }
                self.imu.push(ImuRow { t_arrival_us: t_us, samples: samples.len(), oldest_ns: oldest, newest_ns: newest });
                None
            }
            Message::ClockPing(_) => {
                self.pings += 1;
                None
            }
            Message::ClockDone(d) => {
                self.exchanges.push(Exchange::from(&d));
                None
            }
            Message::CodecConfig(c) => {
                self.codec_configs += 1;
                if let Some(v) = &mut self.video_out {
                    v.config = c;
                }
                None
            }
            Message::Status(s) => {
                self.statuses.push((t_us, Value::Object(s.object().clone())));
                None
            }
            Message::End(e) => {
                self.phone_end = Some(e.str("reason").unwrap_or("").to_owned());
                None
            }
            Message::Config(_) => {
                self.configs += 1;
                None
            }
            Message::Command(c) => {
                self.commands += 1;
                Some(Message::CommandAnswer(obj(json!({"seq": c.get("seq"), "code": c.get("code"), "answer": "refused: the probe runs no engine"}))))
            }
            Message::Still(_) => {
                self.stills += 1;
                None
            }
            _ => None,
        }
    }

    /// The connection is over: `why` it was lost, `None` when it ended on purpose.
    pub fn closed(&mut self, conn: u32, why: Option<String>) {
        if let Some(why) = why {
            self.lost.push(format!("connection {conn}: {why}"));
        }
        if let Some(v) = &mut self.video_out {
            let _ = v.file.flush();
        }
    }

    /// The numbers of the frames and IMU messages that arrived after
    /// `since_us` (PC clock), through `fit`.
    pub fn analyze(&self, fit: Option<&Fit>, since_us: i64) -> Analysis {
        let a = self.frames.partition_point(|f| f.t_arrival_us <= since_us);
        let fr = &self.frames[a..];
        let d: Vec<Derived> = (a..self.frames.len()).map(|i| derive(&self.frames, i, fit)).collect();
        let span_s = match (fr.first(), fr.last()) {
            (Some(f), Some(l)) if fr.len() >= 2 && l.ts_ns > f.ts_ns => Some((l.ts_ns - f.ts_ns) as f64 / 1e9 * fr.len() as f64 / (fr.len() - 1) as f64),
            _ => None,
        };
        let bytes: usize = fr.iter().map(|f| f.au_bytes).sum();
        let b = self.imu.partition_point(|x| x.t_arrival_us <= since_us);
        let imu = &self.imu[b..];
        let imu_samples: u64 = imu.iter().map(|x| x.samples as u64).sum();
        let imu_span = imu.iter().map(|x| x.newest_ns).max().zip(imu.iter().map(|x| x.oldest_ns).min()).map(|(n, o)| (n - o) as f64 / 1e9);
        let imu_late = |t: fn(&ImuRow) -> i64| fit.and_then(|fit| Spread::of(imu.iter().map(|x| latency_ms(fit, t(x) + self.imu_to_camera_ns, x.t_arrival_us))));
        Analysis {
            frames: fr.len(),
            key_frames: fr.iter().filter(|f| f.key).count(),
            missing: d.iter().map(|d| d.missing_before).sum(),
            span_s,
            fps: span_s.map(|s| fr.len() as f64 / s),
            bitrate_bps: span_s.map(|s| bytes as f64 * 8.0 / s),
            frame_bytes: Spread::of(fr.iter().map(|f| f.au_bytes as f64)),
            key_frame_bytes: Spread::of(fr.iter().filter(|f| f.key).map(|f| f.au_bytes as f64)),
            exp_to_arrival: Spread::of(d.iter().filter_map(|d| d.exp_to_arrival_ms)),
            exp_to_first: Spread::of(d.iter().filter_map(|d| d.exp_to_first_ms)),
            after_readout: Spread::of(d.iter().filter_map(|d| d.after_readout_ms)),
            recv: Spread::of(d.iter().map(|d| d.recv_ms)),
            inter_arrival: Spread::of(d.iter().filter_map(|d| d.inter_arrival_ms)),
            jitter: Spread::of(d.iter().filter_map(|d| d.transit_delta_ms.map(f64::abs))),
            imu_batches: imu.len(),
            imu_samples,
            imu_rate_hz: imu_span.filter(|s| *s > 0.0).map(|s| imu_samples as f64 / s),
            imu_late_newest: imu_late(|x| x.newest_ns),
            imu_late_oldest: imu_late(|x| x.oldest_ns),
            split: std::array::from_fn(|k| Spread::of(d.iter().filter_map(|d| d.split[k]))),
        }
    }

    /// The last `STATUS`'s number at `key`.
    fn status_f64(&self, key: &str) -> Option<f64> {
        self.statuses.last().and_then(|(_, s)| s.get(key)).and_then(Value::as_f64)
    }

    /// The line printed each second: the last second's frames through the running fit.
    pub fn line(&self, fit: Option<&Fit>, now_us: i64, elapsed_s: f64) -> String {
        let a = self.analyze(fit, now_us - 1_000_000);
        let ms = |s: Option<Spread>| s.map_or("--".to_owned(), |s| format!("{:.0}/{:.0}", s.median, s.p95));
        let med = |s: Option<Spread>| s.map_or("--".to_owned(), |s| format!("{:.0}", s.median));
        let kb = |s: Option<Spread>| s.map_or("--".to_owned(), |s| format!("{:.0}k", s.median / 1000.0));
        let opt = |x: Option<f64>, digits: usize| x.map_or("--".to_owned(), |x| format!("{x:.digits$}"));
        format!(
"{elapsed_s:4.0} s  {} fps {} Mbit/s  frame {} key {} {}  exp>arrival {} ms (first byte {}, recv {}, after readout {}: result {} enc {} pair {} queue {} net {})  jitter {} ms  imu {}/s late {} ms  phone queue {} ms dropped {}  clock rms {} us rtt {} ms",
            opt(a.fps, 1),
            opt(a.bitrate_bps.map(|b| b / 1e6), 1),
            kb(a.frame_bytes),
            a.key_frames,
            kb(a.key_frame_bytes),
            ms(a.exp_to_arrival),
            med(a.exp_to_first),
            med(a.recv),
            med(a.after_readout),
            med(a.split[0]),
            med(a.split[1]),
            med(a.split[2]),
            med(a.split[3]),
            med(a.split[4]),
            opt(a.jitter.map(|j| j.mean), 1),
            opt(a.imu_rate_hz, 0),
            med(a.imu_late_newest),
            opt(self.status_f64("queue_ms"), 0),
            opt(self.status_f64("frames_dropped"), 0),
            opt(fit.map(|f| f.rms_us), 0),
            opt(fit.map(|f| f.min_rtt_us / 1000.0), 1),
        )
    }

    /// The run's numbers through `fit`, the final one, as `summary.json` has them.
    pub fn summary(&self, fit: Option<&Fit>, mode: &str, seconds: f64) -> Value {
        let a = self.analyze(fit, i64::MIN);
        let camera = self.phone_hello.as_ref().and_then(|h| h.get("camera"));
        let cam = |k: &str| camera.and_then(|c| c.get(k)).cloned().unwrap_or(Value::Null);
        let video = self.phone_hello.as_ref().and_then(|h| h.get("video")).cloned().unwrap_or(Value::Null);
        let statuses = |k: &str| Spread::of(self.statuses.iter().filter_map(|(_, s)| s.get(k).and_then(Value::as_f64)));
        let kinds: Map<String, Value> = self
            .imu_kinds
            .iter()
            .map(|(k, (n, first, last))| {
                let hz = (*last > *first).then(|| r2((*n - 1) as f64 / ((*last - *first) as f64 / 1e9)));
                (k.to_string(), json!({"samples": n, "hz": hz}))
            })
            .collect();
        let mut notes = self.notes.clone();
        if fit.is_none() {
            notes.push(format!("fewer than {} clock exchanges: no latency", crate::stats::MIN_EXCHANGES));
        }
        if self.frames.iter().all(|f| f.sent_ns.is_none()) {
            notes.push("the FRAME records carry no phone times (result_ns, encoded_ns, queued_ns, sent_ns): after_readout is not split".into());
        }
        let split: Map<String, Value> = SPLIT.iter().zip(a.split).map(|(k, s)| (k.to_string(), spread_json(s))).collect();
        json!({
            "mode": mode,
            "seconds": seconds,
            "stream_id": self.stream_id,
            "connections": self.connections,
            "lost": self.lost,
            "phone_end": self.phone_end,
            "video": {
                "codec": cam("codec"), "size": cam("video_size"), "fps": cam("fps"), "bitrate": cam("bitrate"),
                "bitrate_mode": cam("bitrate_mode"), "key_frame_interval_s": cam("key_frame_interval_s"),
                "exposure_ns": cam("exposure_ns"), "iso": cam("iso"),
                "encoder": video.get("encoder"), "low_latency": video.get("low_latency"),
            },
            "frames": {
                "received": a.frames, "key": a.key_frames, "missing": a.missing,
                "fps": a.fps.map(r2), "span_s": a.span_s.map(r2),
            },
            "bitrate_mbps": a.bitrate_bps.map(|b| r2(b / 1e6)),
            "frame_bytes": spread_json(a.frame_bytes),
            "key_frame_bytes": spread_json(a.key_frame_bytes),
            "latency_ms": {
                "exposure_to_arrival": spread_json(a.exp_to_arrival),
                "exposure_to_first_byte": spread_json(a.exp_to_first),
                "after_readout": spread_json(a.after_readout),
                "receive": spread_json(a.recv),
            },
            "phone_split_ms": split,
            "inter_arrival_ms": spread_json(a.inter_arrival),
            "jitter_ms": spread_json(a.jitter),
            "imu": {
                "samples": a.imu_samples, "batches": a.imu_batches, "rate_hz": a.imu_rate_hz.map(r2), "kinds": kinds,
                "lateness_ms": {"newest": spread_json(a.imu_late_newest), "oldest": spread_json(a.imu_late_oldest)},
                "imu_to_camera_ns": self.imu_to_camera_ns,
            },
            "clock": fit.map(|f| json!({
                "exchanges": f.exchanges, "used": f.used, "rms_us": r2(f.rms_us), "min_rtt_us": r2(f.min_rtt_us),
                "asymmetry_bound_ms": r2(f.min_rtt_us / 2000.0), "drift_ppm": r2(f.drift * 1e6),
                "offset_ns": f.offset_ns.round(), "t_ref_ns": f.t_ref_ns,
            })),
            "phone": {
                "statuses": self.statuses.len(),
                "queue_ms": spread_json(statuses("queue_ms")),
                "result_latency_ms": spread_json(statuses("result_latency_ms")),
                "last_status": self.statuses.last().map(|(_, s)| s.clone()),
                "close": self.close,
            },
            "probe": {
                "pings": self.pings, "codec_configs": self.codec_configs, "results_sent": self.results_sent,
                "configs": self.configs, "commands": self.commands, "stills": self.stills,
            },
            "notes": notes,
        })
    }

    /// `frames.csv`, `imu.csv`, `clock.jsonl`, `status.jsonl`, `hello.json`
    /// and `summary.json` into `dir`.
    pub fn write(&self, dir: &Path, fit: Option<&Fit>, summary: &Value) -> io::Result<()> {
        fs::create_dir_all(dir)?;
        let opt = |x: Option<i64>| x.map_or(String::new(), |x| x.to_string());
        let ms = |x: Option<f64>| x.map_or(String::new(), |x| format!("{x:.3}"));
        let mut w = BufWriter::new(File::create(dir.join("frames.csv"))?);
        writeln!(
            w,
            "n,conn,frame_number,ts_ns,pts_us,key,au_bytes,exposure_ns,skew_ns,duration_ns,iso,t_first_us,t_arrival_us,exp_to_first_ms,exp_to_arrival_ms,after_readout_ms,recv_ms,inter_arrival_ms,transit_delta_ms,missing_before,result_ns,encoded_ns,queued_ns,sent_ns,{}",
            SPLIT.map(|k| format!("{k}_ms")).join(",")
        )?;
        for (i, f) in self.frames.iter().enumerate() {
            let d = derive(&self.frames, i, fit);
            writeln!(
                w,
                "{i},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{},{},{},{},{},{},{},{}",
                f.conn,
                opt(f.frame_number),
                f.ts_ns,
                f.pts_us,
                u8::from(f.key),
                f.au_bytes,
                opt(f.exposure_ns),
                opt(f.skew_ns),
                opt(f.duration_ns),
                f.iso.map_or(String::new(), |x| x.to_string()),
                f.t_first_us,
                f.t_arrival_us,
                ms(d.exp_to_first_ms),
                ms(d.exp_to_arrival_ms),
                ms(d.after_readout_ms),
                d.recv_ms,
                ms(d.inter_arrival_ms),
                ms(d.transit_delta_ms),
                d.missing_before,
                opt(f.result_ns),
                opt(f.encoded_ns),
                opt(f.queued_ns),
                opt(f.sent_ns),
                d.split.map(ms).join(",")
            )?;
        }
        w.flush()?;
        let mut w = BufWriter::new(File::create(dir.join("imu.csv"))?);
        writeln!(w, "t_arrival_us,samples,oldest_ns,newest_ns,late_newest_ms,late_oldest_ms")?;
        for x in &self.imu {
            let late = |t: i64| ms(fit.map(|f| latency_ms(f, t + self.imu_to_camera_ns, x.t_arrival_us)));
            writeln!(w, "{},{},{},{},{},{}", x.t_arrival_us, x.samples, x.oldest_ns, x.newest_ns, late(x.newest_ns), late(x.oldest_ns))?;
        }
        w.flush()?;
        let mut w = BufWriter::new(File::create(dir.join("clock.jsonl"))?);
        for x in &self.exchanges {
            writeln!(w, "{}", x.line())?;
        }
        w.flush()?;
        let mut w = BufWriter::new(File::create(dir.join("status.jsonl"))?);
        for (t, s) in &self.statuses {
            writeln!(w, "{}", json!({"t_us": t, "status": s}))?;
        }
        w.flush()?;
        let hello = json!({"phone_hello": self.phone_hello, "open": self.open, "close": self.close});
        fs::write(dir.join("hello.json"), serde_json::to_string_pretty(&hello)? + "\n")?;
        fs::write(dir.join("summary.json"), serde_json::to_string_pretty(summary)? + "\n")?;
        Ok(())
    }
}

/// The run's summary for a person: a few lines of `summary`.
pub fn text(s: &Value) -> String {
    let n = |v: &Value| v.as_f64().map_or("--".to_owned(), |x| format!("{x:.1}"));
    let sp = |v: &Value| {
        if v.is_null() {
            return "--".to_owned();
        }
        format!("median {} p95 {} p99 {} max {}", n(&v["median"]), n(&v["p95"]), n(&v["p99"]), n(&v["max"]))
    };
    let kb = |v: &Value| v.as_f64().map_or("--".to_owned(), |x| format!("{:.1} kB", x / 1000.0));
    let v = &s["video"];
    let l = &s["latency_ms"];
    let c = &s["clock"];
    let mut out = vec![
        format!(
            "stream {} ({} {} at {} fps, {} bit/s {}, key frame every {} s, {}), {} connection(s), phone END {}",
            s["stream_id"].as_str().unwrap_or("?"),
            v["codec"].as_str().unwrap_or("?"),
            v["size"],
            v["fps"],
            v["bitrate"],
            v["bitrate_mode"].as_str().unwrap_or("?"),
            v["key_frame_interval_s"],
            v["encoder"].as_str().unwrap_or("?"),
            s["connections"],
            s["phone_end"],
        ),
        format!(
            "frames {} ({} key), missing {}, phone dropped {}; {} fps, {} Mbit/s",
            s["frames"]["received"],
            s["frames"]["key"],
            s["frames"]["missing"],
            s["phone"]["last_status"]["frames_dropped"],
            n(&s["frames"]["fps"]),
            n(&s["bitrate_mbps"])
        ),
        format!(
            "frame size median {} p95 {}; key frames median {} max {}",
            kb(&s["frame_bytes"]["median"]),
            kb(&s["frame_bytes"]["p95"]),
            kb(&s["key_frame_bytes"]["median"]),
            kb(&s["key_frame_bytes"]["max"])
        ),
        format!("exposure > arrival ms:     {}", sp(&l["exposure_to_arrival"])),
        format!("exposure > first byte ms:  {}", sp(&l["exposure_to_first_byte"])),
        format!("after readout ms:          {}  (ISP, encoder, queue, network)", sp(&l["after_readout"])),
        format!("receive ms:                {}  (first to last byte)", sp(&l["receive"])),
        format!("phone, from readout end:   {}", SPLIT.map(|k| format!("{k} {}", sp(&s["phone_split_ms"][k]))).join("; ")),
        format!("jitter |D| ms:             {}", sp(&s["jitter_ms"])),
        format!("inter-arrival ms:          {}", sp(&s["inter_arrival_ms"])),
        format!(
            "IMU: {} samples in {} batches, {}/s, kinds {}; lateness ms newest {}; oldest {}",
            s["imu"]["samples"],
            s["imu"]["batches"],
            n(&s["imu"]["rate_hz"]),
            s["imu"]["kinds"],
            sp(&s["imu"]["lateness_ms"]["newest"]),
            sp(&s["imu"]["lateness_ms"]["oldest"])
        ),
        if c.is_null() {
            "clock: no fit".to_owned()
        } else {
            format!(
                "clock: {} exchanges ({} used), rms {} us, min round trip {} us (an asymmetric link moves every latency by at most {} ms), drift {} ppm",
                c["exchanges"],
                c["used"],
                n(&c["rms_us"]),
                n(&c["min_rtt_us"]),
                n(&c["asymmetry_bound_ms"]),
                n(&c["drift_ppm"])
            )
        },
        format!("phone queue_ms: {}; result_latency_ms: {}", sp(&s["phone"]["queue_ms"]), sp(&s["phone"]["result_latency_ms"])),
    ];
    if let Some(lost) = s["lost"].as_array().filter(|l| !l.is_empty()) {
        out.push(format!("lost: {}", Value::Array(lost.clone())));
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use easyscanner_stream::message::ImuSample;

    /// A fit with no drift: the PC's clock is the camera's plus `offset_ns`.
    fn fit(offset_ns: f64) -> Fit {
        Fit { boot: Some(1), t_ref_ns: 0, offset_ns, drift: 0.0, rms_us: 0.0, min_rtt_us: 0.0, exchanges: 10, used: 10 }
    }

    fn frame(n: i64, ts_ns: i64, key: bool, bytes: usize) -> Frame {
        let record = obj(json!({"ts_ns": ts_ns, "frame_number": n, "exposure_ns": 10_000_000, "skew_ns": 20_000_000, "duration_ns": 33_333_333, "iso": 800}));
        Frame { pts_us: ts_ns / 1000, flags: u32::from(key), record, access_unit: vec![0; bytes] }
    }

    fn hello(source: &str) -> Json {
        obj(json!({"stream_id": "0123456789ab", "clocks": {"timestamp_source": source, "boot_minus_mono_ns": 5_000_000_000i64},
                   "camera": {"codec": "video/hevc", "video_size": [1440, 1080]}}))
    }

    /// 30 frames a second, the camera clock 1000 s behind the PC's; frame
    /// `n` comes `40 + (n % 3)` ms after its exposure, its first byte 5 ms
    /// before its last; frame number 12 never comes.
    fn recorder() -> Recorder {
        let mut r = Recorder::default();
        let conn = r.connected("0123456789ab", &hello("realtime"));
        for n in (0..31).filter(|&n| n != 12) {
            let ts = 7_000_000_000 + n * 33_333_333;
            let arrival_us = (ts + 1_000_000_000_000 + (40 + n % 3) * 1_000_000) / 1000;
            let f = frame(n, ts, n % 10 == 0, if n % 10 == 0 { 20_000 } else { 5_000 });
            let reply = r.message(Message::Frame(f), conn, arrival_us - 5_000, arrival_us, true);
            assert!(matches!(reply, Some(Message::Result(FrameOut { ts_ns, header_len: 2, ref floats })) if ts_ns == ts && floats == &[1440.0, 1080.0]));
        }
        r
    }

    #[test]
    fn latency_jitter_gaps_and_sizes_come_from_the_frames() {
        let r = recorder();
        let f = fit(1e12);
        let a = r.analyze(Some(&f), i64::MIN);
        assert_eq!((a.frames, a.key_frames, a.missing), (30, 4, 1));
        let e = a.exp_to_arrival.unwrap();
        assert!((e.min - 40.0).abs() < 1e-3 && (e.max - 42.0).abs() < 1e-3 && (e.median - 41.0).abs() < 1e-3, "{e:?}");
        assert!((a.exp_to_first.unwrap().median - 36.0).abs() < 1e-3);
        // exposure 10 ms and skew 20 ms: 30 ms of the 41 are the sensor's
        assert!((a.after_readout.unwrap().median - 11.0).abs() < 1e-3);
        assert!((a.recv.unwrap().median - 5.0).abs() < 1e-9);
        // |D| is 1 or 2 ms (n % 3 steps up by 1, back down by 2), and 1 ms across the gap
        let j = a.jitter.unwrap();
        assert!(j.min >= 1.0 - 1e-3 && j.max <= 2.0 + 1e-3, "{j:?}");
        assert!((a.inter_arrival.unwrap().median - 33.333).abs() < 2.0);
        // frames 0 to 30 cover 31 frame intervals, 30 of them came: the span is 30 intervals of the 30 frames' own spacing
        let span = 30.0 * 0.033_333_333 * 30.0 / 29.0;
        assert!((a.span_s.unwrap() - span).abs() < 1e-6, "{:?} vs {span}", a.span_s);
        assert_eq!(a.frame_bytes.unwrap().median, 5_000.0);
        assert_eq!(a.key_frame_bytes.unwrap().max, 20_000.0);
        let bytes = 26.0 * 5_000.0 + 4.0 * 20_000.0;
        assert!((a.bitrate_bps.unwrap() - bytes * 8.0 / span).abs() < 1.0);
        // without a fit: sizes and the PC's own times, no latency
        let a = r.analyze(None, i64::MIN);
        assert!(a.exp_to_arrival.is_none() && a.after_readout.is_none());
        assert!(a.recv.is_some() && a.jitter.is_some());
        // a window: only what arrived after its start
        let since = r.frames[20].t_arrival_us;
        assert_eq!(r.analyze(Some(&f), since).frames, r.frames.len() - 21);
    }

    #[test]
    fn the_phones_times_split_its_part_after_the_readout() {
        let mut r = Recorder::default();
        let conn = r.connected("0123456789ab", &hello("realtime"));
        // exposure 10 ms and skew 20 ms: the readout ends at 7.030 s; result 10 ms later, output 25 ms, paired 1 ms after it, written 2 ms after that, its first byte read 3 ms later
        let ms = |x: i64| 7_000_000_000 + x * 1_000_000;
        let record = obj(json!({"ts_ns": ms(0), "frame_number": 1, "exposure_ns": 10_000_000, "skew_ns": 20_000_000,
                                "result_ns": ms(40), "encoded_ns": ms(55), "queued_ns": ms(56), "sent_ns": ms(58)}));
        let f = Frame { pts_us: ms(0) / 1000, flags: 1, record, access_unit: vec![0; 100] };
        let first_us = (ms(61) + 1_000_000_000_000) / 1000;
        r.message(Message::Frame(f), conn, first_us, first_us + 1000, false);
        let fit = fit(1e12);
        let split = r.frames[0].split_ms(Some(&fit));
        for (got, want) in split.iter().zip([10.0, 25.0, 1.0, 2.0, 3.0]) {
            assert!((got.unwrap() - want).abs() < 1e-6, "{split:?}");
        }
        let s = r.summary(Some(&fit), "hosted", 1.0);
        assert!((s["phone_split_ms"]["encoded_to_queued"]["median"].as_f64().unwrap() - 1.0).abs() < 1e-6, "{}", s["phone_split_ms"]);
        assert!(!s["notes"].to_string().contains("no phone times"));
        // a record without them: no split, and said
        let mut old = recorder();
        assert!(old.frames[0].split_ms(Some(&fit)).iter().all(Option::is_none));
        old.frames.truncate(3);
        assert!(old.summary(Some(&fit), "hosted", 1.0)["notes"].to_string().contains("no phone times"));
    }

    #[test]
    fn imu_lateness_takes_the_imu_clock_to_the_camera_clock() {
        let f = fit(1e12);
        for (source, to_camera) in [("realtime", 0i64), ("unknown", -5_000_000_000)] {
            let mut r = Recorder::default();
            let conn = r.connected("0123456789ab", &hello(source));
            assert_eq!(r.imu_to_camera_ns, to_camera);
            for b in 0..50i64 {
                // boot-time samples 2.5 ms apart; the newest of each batch 12 ms old when it arrives
                let newest_boot = 9_000_000_000 + b * 20_000_000;
                let samples: Vec<ImuSample> = (0..8).map(|k| ImuSample { t_ns: newest_boot - (7 - k) * 2_500_000, kind: 1 + (k % 2) as u32, v: [0.0; 3] }).collect();
                let arrival_us = (newest_boot + to_camera + 1_000_000_000_000 + 12_000_000) / 1000;
                assert!(r.message(Message::Imu(samples), conn, arrival_us, arrival_us, false).is_none());
            }
            let a = r.analyze(Some(&f), i64::MIN);
            assert_eq!((a.imu_batches, a.imu_samples), (50, 400));
            assert!((a.imu_late_newest.unwrap().median - 12.0).abs() < 1e-3, "{source}: {:?}", a.imu_late_newest);
            assert!((a.imu_late_oldest.unwrap().median - 29.5).abs() < 1e-3);
            assert_eq!(r.imu_kinds[&1].0, 200);
            // 400 samples over the 0.9975 s from the first to the last
            assert!((a.imu_rate_hz.unwrap() - 400.0 / 0.9975).abs() < 1.0, "{:?}", a.imu_rate_hz);
        }
    }

    #[test]
    fn a_command_is_answered_and_the_rest_is_counted() {
        let mut r = Recorder::default();
        let conn = r.connected("0123456789ab", &hello("realtime"));
        let a = r.message(Message::Command(obj(json!({"seq": 4, "code": 8, "arg": null}))), conn, 0, 0, false);
        let Some(Message::CommandAnswer(a)) = a else { panic!("{a:?}") };
        assert_eq!((a.i64("seq"), a.i64("code")), (Some(4), Some(8)));
        assert!(a.str("answer").unwrap().starts_with("refused"));
        r.message(Message::Status(obj(json!({"queue_ms": 12, "frames_dropped": 3}))), conn, 1, 1, false);
        r.message(Message::End(obj(json!({"reason": "close"}))), conn, 2, 2, false);
        // no echo without the flag
        assert!(r.message(Message::Frame(frame(1, 5, true, 10)), conn, 3, 3, false).is_none());
        // a record that does not read as a sidecar's is left out, and said
        let odd = Frame { record: obj(json!({"ts_ns": 9, "iso": "high"})), ..frame(2, 9, false, 10) };
        assert!(r.message(Message::Frame(odd), conn, 4, 4, true).is_none());
        assert_eq!(r.frames.len(), 1);
        assert!(r.notes[0].contains("left out"), "{:?}", r.notes);
        let s = r.summary(None, "hosted", 1.0);
        assert_eq!(s["phone"]["last_status"]["frames_dropped"], 3);
        assert_eq!(s["phone_end"], "close");
        assert_eq!(s["probe"]["commands"], 1);
        assert!(s["clock"].is_null());
        assert!(text(&s).contains("frames 1 (1 key)"));
    }
}
