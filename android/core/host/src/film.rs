//! The film: a capture's MP4 chunks decoded by FFmpeg (`ffprobe` and
//! `ffmpeg` on the `PATH`) into frames the engine takes, each matched to its
//! sidecar record (`docs/CAPTURE.md`, "Matching a decoded frame to its
//! record") and turned into full-range BT.601 4:2:0 by the stream's own
//! colour description, else the capture's `camera.video_color`, else limited
//! range and BT.709 ("Lossy video and the laser stripe").
//!
//! The decoder runs as a child process writing raw frames to a pipe, one
//! chunk at a time, so a long film never sits in memory.

use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};

use serde_json::Value;

use crate::capture::{Capture, Chunk, FrameRecord};
use crate::yuv::{Colour, I420, to_camera};

/// `ffmpeg` and `ffprobe` both answer.
pub fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].iter().all(|b| {
        Command::new(b).arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
    })
}

/// What `ffprobe` says of a chunk's video stream.
#[derive(Clone, Debug, PartialEq)]
pub struct Probe {
    pub codec: String,
    pub w: usize,
    pub h: usize,
    pub pix_fmt: String,
    pub color_range: Option<String>,
    pub color_space: Option<String>,
    /// Every frame's presentation time, ns, in presentation order.
    pub pts_ns: Vec<i64>,
}

impl Probe {
    /// The colours the stream says it has, as far as it says.
    pub fn colour(&self, fallback: Colour) -> Colour {
        let range = if self.pix_fmt.starts_with("yuvj") {
            Some(crate::yuv::Range::Full)
        } else {
            self.color_range.as_deref().and_then(Colour::range_named)
        };
        let matrix = self.color_space.as_deref().and_then(Colour::matrix_named);
        Colour { range: range.unwrap_or(fallback.range), matrix: matrix.unwrap_or(fallback.matrix) }
    }
}

/// A record and a frame's time are the same frame within this: the MP4
/// keeps µs, and a frame whose capture result never came has the MP4's time
/// in its record (HOSTED.md, `video_NNNN.json`), a µs or, through the
/// monotonic timebase, a few µs off its sensor time.
pub const TS_TOLERANCE_NS: i64 = 5_000;

/// `-i file:<absolute path>` as an input FFmpeg reads as a file and nothing
/// else: no other protocol, an MP4's demuxer, no rotation by its metadata.
fn input(cmd: &mut Command, mp4: &Path, ffmpeg: bool) -> Result<(), String> {
    let abs = std::path::absolute(mp4).map_err(|e| format!("{}: {e}", mp4.display()))?;
    cmd.args(["-protocol_whitelist", if ffmpeg { "file,pipe" } else { "file" }, "-f", "mov"]);
    if ffmpeg {
        cmd.arg("-noautorotate");
    }
    let mut arg = std::ffi::OsString::from("file:");
    arg.push(abs.as_os_str());
    cmd.arg("-i").arg(arg);
    Ok(())
}

pub fn probe(mp4: &Path) -> Result<Probe, String> {
    let mut cmd = Command::new("ffprobe");
    cmd.args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg("stream=codec_name,width,height,pix_fmt,color_range,color_space,time_base:packet=pts")
        .args(["-of", "json"]);
    input(&mut cmd, mp4, false)?;
    let out = cmd.output().map_err(|e| format!("ffprobe: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffprobe {}: {}", mp4.display(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe {}: {e}", mp4.display()))?;
    let s = v["streams"].get(0).ok_or_else(|| format!("{}: no video stream", mp4.display()))?;
    let text = |k: &str| s[k].as_str().filter(|t| !t.is_empty() && *t != "unknown").map(str::to_string);
    let (num, den) = text("time_base").and_then(|t| ratio(&t)).ok_or_else(|| format!("{}: no time base", mp4.display()))?;
    let mut pts_ns: Vec<i64> = v["packets"].as_array().into_iter().flatten().filter_map(|p| p["pts"].as_i64()).map(|p| to_ns(p, num, den)).collect();
    pts_ns.sort_unstable();
    Ok(Probe {
        codec: text("codec_name").unwrap_or_default(),
        w: s["width"].as_u64().unwrap_or(0) as usize,
        h: s["height"].as_u64().unwrap_or(0) as usize,
        pix_fmt: text("pix_fmt").unwrap_or_default(),
        color_range: text("color_range"),
        color_space: text("color_space"),
        pts_ns,
    })
}

/// `a/b` with `b` > 0.
fn ratio(t: &str) -> Option<(i128, i128)> {
    let (a, b) = t.trim().split_once('/')?;
    let (a, b) = (a.trim().parse::<i128>().ok()?, b.trim().parse::<i128>().ok()?);
    (b > 0).then_some((a, b))
}

fn to_ns(pts: i64, num: i128, den: i128) -> i64 {
    (pts as i128 * num * 1_000_000_000 / den) as i64
}

/// The shift from presentation times `pts` to record times `rec` that
/// matches the most frames: times relative to the first frame equal within
/// `tol`. A container or decoder that rebased the times changes nothing; one
/// that dropped or repeated a frame is re-aligned by time. `absolute`:
/// `rec = pts + absolute` where the container kept the times the phone
/// wrote (`video_timebase`), tried first; without it a first frame that was
/// dropped cannot be told from times shifted by a frame.
pub fn best_shift(rec: &[i64], pts: &[i64], tol: i64, absolute: Option<i64>) -> Option<i64> {
    if rec.is_empty() || pts.is_empty() {
        return absolute;
    }
    let anchors = (0..pts.len().min(4)).map(|a| rec[0] - pts[a]).chain((1..rec.len().min(4)).map(|b| rec[b] - pts[0]));
    let mut best: Option<(usize, i64)> = None;
    for shift in absolute.into_iter().chain(anchors) {
        let n = align_by(rec, pts, tol, shift).iter().flatten().count();
        if best.is_none_or(|(b, _)| n > b) {
            best = Some((n, shift));
        }
    }
    best.map(|(_, s)| s)
}

fn align_by(rec: &[i64], pts: &[i64], tol: i64, shift: i64) -> Vec<Option<usize>> {
    let (mut m, mut j) = (vec![None; pts.len()], 0);
    for (i, &p) in pts.iter().enumerate() {
        let t = p + shift;
        while j < rec.len() && rec[j] < t - tol {
            j += 1;
        }
        if j < rec.len() && (rec[j] - t).abs() <= tol {
            m[i] = Some(j);
            j += 1;
        }
    }
    m
}

/// For each frame (presentation times `pts`), the index of its record
/// (sensor times `rec`), by [`best_shift`].
pub fn align(rec: &[i64], pts: &[i64], tol: i64, absolute: Option<i64>) -> Vec<Option<usize>> {
    match best_shift(rec, pts, tol, absolute) {
        Some(shift) => align_by(rec, pts, tol, shift),
        None => vec![None; pts.len()],
    }
}

/// What the decoder said of a frame: its presentation time, ns.
type Shown = Option<i64>;

/// One chunk being decoded: frames from the decoder's output, each with the
/// presentation time the decoder itself gave it (FFmpeg's `showinfo`, read
/// from its log in step), so a packet that did not decode shifts nothing.
struct Decoder {
    child: Child,
    out: BufReader<ChildStdout>,
    shown: mpsc::Receiver<Shown>,
    /// What FFmpeg said at the error level.
    errors: Arc<Mutex<Vec<String>>>,
    mp4: PathBuf,
    w: usize,
    h: usize,
    colour: Colour,
    /// The chunk's records' times.
    rec: Vec<i64>,
    shift: Option<i64>,
    tol: i64,
    /// Records already handed out or passed.
    used: Vec<bool>,
    /// The highest record index met so far.
    passed: Option<usize>,
    /// A frame decoded ahead of the one asked for: its record and planes.
    pending: Option<(Option<usize>, Vec<u8>)>,
    packets: usize,
    decoded: usize,
    done: bool,
}

impl Decoder {
    fn open(mp4: &Path, chunk: &Chunk, size: Option<(usize, usize)>, film: &Film) -> Result<Decoder, String> {
        let p = probe(mp4)?;
        let recs = chunk.records();
        let tol = recs
            .first()
            .and_then(|r| r.duration_ns)
            .filter(|d| *d > 0)
            .map(|d| d / 4)
            .or(film.fps.map(|f| (250e6 / f) as i64))
            .unwrap_or(8_000_000);
        let rec: Vec<i64> = recs.iter().map(|r| r.ts_ns).collect();
        let shift = best_shift(&rec, &p.pts_ns, tol, film.absolute);
        let (w, h) = size.unwrap_or((p.w, p.h));
        // decoded as it is: only a full-range stream says so in its format
        let pix_fmt = if p.pix_fmt.starts_with("yuvj") { "yuvj420p" } else { "yuv420p" };
        let mut cmd = Command::new("ffmpeg");
        // the container's own times, as ffprobe gave them: not moved to start at 0
        cmd.args(["-nostdin", "-hide_banner", "-nostats", "-loglevel", "info", "-copyts"]);
        input(&mut cmd, mp4, true)?;
        cmd.args(["-map", "0:v:0", "-fps_mode", "passthrough"]);
        let scale = if (w, h) != (p.w, p.h) { format!("scale={w}:{h}:flags=area,") } else { String::new() };
        cmd.args(["-vf", &format!("{scale}showinfo")]);
        cmd.args(["-pix_fmt", pix_fmt, "-f", "rawvideo", "pipe:1"]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("ffmpeg: {e}"))?;
        let out = BufReader::with_capacity(1 << 22, child.stdout.take().expect("piped"));
        let err = BufReader::new(child.stderr.take().expect("piped"));
        let (tx, shown) = mpsc::channel();
        let errors = Arc::new(Mutex::new(Vec::new()));
        let errs = errors.clone();
        std::thread::spawn(move || {
            let mut base: Option<(i128, i128)> = None;
            for line in err.lines().map_while(Result::ok) {
                let Some(at) = line.find("[Parsed_showinfo") else {
                    if line.contains("rror") || line.contains("nvalid") {
                        errs.lock().expect("not poisoned").push(line.trim().to_string());
                    }
                    continue;
                };
                let info = line[at..].split_once("] ").map_or("", |(_, r)| r);
                if let Some(tb) = info.strip_prefix("config in time_base:") {
                    base = ratio(tb.split(',').next().unwrap_or(""));
                } else if info.starts_with("n:") {
                    // `pts: 1200` pads to six places, so a longer time comes as one `pts:218388400001`
                    let pts = crate::decode::token(info, "pts:").and_then(|t| t.parse::<i64>().ok());
                    let ns = match (pts, base) {
                        (Some(p), Some((n, d))) => Some(to_ns(p, n, d)),
                        _ => None,
                    };
                    if tx.send(ns).is_err() {
                        return;
                    }
                }
            }
        });
        Ok(Decoder {
            child,
            out,
            shown,
            errors,
            mp4: mp4.to_path_buf(),
            w,
            h,
            colour: p.colour(film.fallback),
            used: vec![false; rec.len()],
            rec,
            shift,
            tol,
            passed: None,
            pending: None,
            packets: p.pts_ns.len(),
            decoded: 0,
            done: false,
        })
    }

    /// The record of a frame the decoder showed at `pts`: the nearest
    /// unused one within the tolerance, after the shift.
    fn record_of(&mut self, pts: Shown) -> Option<usize> {
        let t = pts? + self.shift?;
        let j = self.rec.partition_point(|r| *r < t - self.tol);
        let k = (j..self.rec.len()).take_while(|&k| self.rec[k] <= t + self.tol).filter(|&k| !self.used[k]).min_by_key(|&k| (self.rec[k] - t).abs())?;
        self.used[k] = true;
        Some(k)
    }

    /// The next decoded frame's record and planes; `None` at the end.
    fn next(&mut self, notes: &mut Vec<String>) -> io::Result<Option<(Option<usize>, Vec<u8>)>> {
        if let Some(p) = self.pending.take() {
            return Ok(Some(p));
        }
        if self.done {
            return Ok(None);
        }
        let mut buf = vec![0u8; I420::bytes(self.w, self.h)];
        match self.out.read_exact(&mut buf) {
            Ok(()) => {
                self.decoded += 1;
                let pts = self.shown.recv().unwrap_or(None);
                let k = self.record_of(pts);
                if let Some(k) = k {
                    self.passed = Some(self.passed.map_or(k, |p| p.max(k)));
                }
                Ok(Some((k, buf)))
            }
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                self.done = true;
                self.finish(notes);
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// The decoder ended: its exit status, its errors, and its frames
    /// against the chunk's packets, noted where they are not right.
    fn finish(&mut self, notes: &mut Vec<String>) {
        let status = self.child.wait();
        let errors = self.errors.lock().expect("not poisoned").clone();
        let name = self.mp4.display();
        match status {
            Ok(s) if s.success() => {}
            Ok(s) => notes.push(format!("{name}: ffmpeg exited with {s}: {}", errors.join("; "))),
            Err(e) => notes.push(format!("{name}: ffmpeg: {e}")),
        }
        if self.decoded != self.packets {
            notes.push(format!("{name}: {} packets, {} frames decoded", self.packets, self.decoded));
        }
        let unmatched = self.used.iter().filter(|u| !**u).count();
        if unmatched > 0 {
            notes.push(format!("{name}: {unmatched} of {} records have no decoded frame", self.rec.len()));
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if !self.done {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// The film of a capture, read forward: [`Film::frame`] hands out the
/// frame of a sensor time, decoding from the chunk that holds it.
pub struct Film {
    chunks: Vec<(PathBuf, Chunk)>,
    /// Chunks FFmpeg could not read: skipped.
    bad: Vec<bool>,
    fallback: Colour,
    fps: Option<f64>,
    /// `record time = presentation time + absolute` if the container kept them.
    absolute: Option<i64>,
    cur: Option<(usize, Decoder)>,
    /// What the decoding found wrong, for a person.
    pub notes: Vec<String>,
}

impl Film {
    /// The capture's chunks that have both an MP4 and a sidecar.
    pub fn new(c: &Capture) -> Film {
        let fallback = c
            .meta
            .camera
            .as_ref()
            .and_then(|cam| cam.video_color.as_ref())
            .map_or(Colour::FILM_DEFAULT, |vc| Colour {
                range: vc.range.as_deref().and_then(Colour::range_named).unwrap_or(Colour::FILM_DEFAULT.range),
                matrix: vc.standard.as_deref().and_then(Colour::matrix_named).unwrap_or(Colour::FILM_DEFAULT.matrix),
            });
        let chunks: Vec<(PathBuf, Chunk)> =
            c.film.iter().filter_map(|ch| Some((ch.mp4.clone()?, ch.clone()))).filter(|(_, ch)| ch.sidecar.is_some()).collect();
        let absolute = match c.meta.clocks.video_timebase.as_deref() {
            Some("sensor") => Some(0),
            Some("monotonic") => c.meta.clocks.boot_minus_mono_ns,
            _ => None,
        };
        Film { bad: vec![false; chunks.len()], chunks, fallback, fps: c.fps(), absolute, cur: None, notes: Vec::new() }
    }

    /// Every sensor time the film has a record for, in order.
    pub fn timestamps(&self) -> Vec<i64> {
        self.chunks.iter().flat_map(|(_, c)| c.records().iter().map(|r| r.ts_ns)).collect()
    }

    pub fn holds(&self, ts_ns: i64) -> bool {
        self.record_at(ts_ns).is_some()
    }

    /// The sidecar's record of `ts_ns`, within the MP4's precision.
    pub fn record(&self, ts_ns: i64) -> Option<&FrameRecord> {
        let (k, i) = self.record_at(ts_ns)?;
        self.chunks[k].1.records().get(i)
    }

    /// The film's size at `ts_ns`: its sidecar's, as the decoder gives it.
    pub fn size(&self, ts_ns: i64) -> Option<(usize, usize)> {
        let (k, _) = self.record_at(ts_ns)?;
        self.chunks[k].1.sidecar.as_ref()?.size.map(|[w, h]| (w as usize, h as usize))
    }

    /// The chunk and record of `ts_ns`, within the MP4's precision.
    fn record_at(&self, ts_ns: i64) -> Option<(usize, usize)> {
        self.chunks.iter().enumerate().find_map(|(k, (_, c))| {
            let r = c.records();
            let i = r.partition_point(|x| x.ts_ns < ts_ns - TS_TOLERANCE_NS);
            (i..r.len()).take_while(|&i| r[i].ts_ns <= ts_ns + TS_TOLERANCE_NS).min_by_key(|&i| (r[i].ts_ns - ts_ns).abs()).map(|i| (k, i))
        })
    }

    /// The frame of sensor time `ts_ns` at `size` (the film's own when
    /// `None`), in the camera's colours. `None`: no frame of that time was
    /// decoded. Frames are read forward; asking for an earlier one than the
    /// last decodes its chunk again. A chunk FFmpeg cannot read is noted and
    /// skipped.
    pub fn frame(&mut self, ts_ns: i64, size: Option<(usize, usize)>) -> Result<Option<I420>, String> {
        let Some((k, ri)) = self.record_at(ts_ns) else { return Ok(None) };
        if self.bad[k] {
            return Ok(None);
        }
        let reopen = match &self.cur {
            // another chunk, another size, or a frame already passed
            Some((c, d)) => *c != k || size.is_some_and(|s| s != (d.w, d.h)) || d.passed.is_some_and(|p| p >= ri) && !d.pending.as_ref().is_some_and(|(r, _)| *r == Some(ri)),
            None => true,
        };
        if reopen {
            self.cur = None;
            let (mp4, chunk) = &self.chunks[k];
            match Decoder::open(mp4, chunk, size, self) {
                Ok(d) => self.cur = Some((k, d)),
                Err(e) => {
                    self.notes.push(format!("{e}: the chunk is skipped"));
                    self.bad[k] = true;
                    return Ok(None);
                }
            }
        }
        let (_, d) = self.cur.as_mut().expect("opened above");
        loop {
            let Some((r, planes)) = d.next(&mut self.notes).map_err(|e| format!("ffmpeg: {e}"))? else {
                self.notes.push(format!("the film's frame at {ts_ns} did not decode"));
                return Ok(None);
            };
            match r {
                Some(r) if r == ri => {
                    let mut f = I420::from_planes(d.w, d.h, &planes).ok_or("ffmpeg: a frame of an odd size")?;
                    to_camera(&mut f, d.colour);
                    return Ok(Some(f));
                }
                // a later frame: the one asked for did not decode; this one waits for its turn
                Some(r) if r > ri => {
                    d.pending = Some((Some(r), planes));
                    self.notes.push(format!("the film's frame at {ts_ns} did not decode"));
                    return Ok(None);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_frames_find_their_records_by_relative_time() {
        let rec: Vec<i64> = (0..10).map(|i| 5_000_000_000 + i * 33_333_333).collect();
        // rebased to 0 by the container, every frame there
        let pts: Vec<i64> = (0..10).map(|i| i * 33_333_000).collect();
        assert_eq!(align(&rec, &pts, 8_000_000, Some(0)), (0..10).map(Some).collect::<Vec<_>>());
        // the decoder dropped the fifth frame
        let pts: Vec<i64> = [0, 1, 2, 3, 5, 6, 7, 8, 9].iter().map(|i| 1000 + i * 33_333_333).collect();
        assert_eq!(align(&rec, &pts, 8_000_000, None), [0, 1, 2, 3, 5, 6, 7, 8, 9].map(Some));
        // ... and the first: only times the container kept tell
        let pts: Vec<i64> = rec[1..].iter().map(|t| t / 1000 * 1000).collect();
        assert_eq!(align(&rec, &pts, 8_000_000, None)[0], Some(0), "relative times alone take it for a shift");
        assert_eq!(align(&rec, &pts, 8_000_000, Some(0)), (1..10).map(Some).collect::<Vec<_>>());
        // a frame twice: the second has no record of its own
        let pts = [0, 33_333_333, 33_333_333, 66_666_666];
        assert_eq!(align(&rec, &pts, 8_000_000, None), [Some(0), Some(1), None, Some(2)]);
    }

    #[test]
    fn a_time_finds_its_record_within_the_mp4s_precision() {
        use crate::capture::{FrameRecord, Sidecar};
        // the second frame's capture result never came: its record has the MP4's time, cut to µs
        let frames = [1_000_000_000_640i64, 1_000_033_333_000, 1_000_066_667_306]
            .map(|ts_ns| FrameRecord { ts_ns, ..FrameRecord::default() })
            .to_vec();
        let chunk = Chunk { n: 1, mp4: None, sidecar: Some(Sidecar { chunk: 1, frames, ..Sidecar::default() }) };
        let film = Film {
            chunks: vec![(PathBuf::from("video_0001.mp4"), chunk)],
            bad: vec![false],
            fallback: Colour::FILM_DEFAULT,
            fps: Some(30.0),
            absolute: Some(0),
            cur: None,
            notes: Vec::new(),
        };
        assert_eq!(film.record_at(1_000_000_000_640), Some((0, 0)));
        assert_eq!(film.record_at(1_000_033_333_640), Some((0, 1)), "640 ns off: the same frame");
        assert_eq!(film.record_at(1_000_066_670_000), Some((0, 2)), "a few µs off on the monotonic timebase");
        assert_eq!(film.record_at(1_000_033_343_000), None, "10 µs off: another frame");
        assert!(film.holds(1_000_000_000_000));
    }

    #[test]
    fn a_stream_says_its_colours_or_the_capture_does() {
        let p = Probe {
            codec: "h264".into(),
            w: 4,
            h: 4,
            pix_fmt: "yuv420p".into(),
            color_range: Some("tv".into()),
            color_space: Some("bt709".into()),
            pts_ns: vec![],
        };
        use crate::yuv::{Matrix, Range};
        let fb = Colour { range: Range::Full, matrix: Matrix::Bt2020 };
        assert_eq!(p.colour(fb), Colour { range: Range::Limited, matrix: Matrix::Bt709 });
        let p = Probe { pix_fmt: "yuvj420p".into(), color_range: None, color_space: Some("smpte170m".into()), ..p };
        assert_eq!(p.colour(Colour::FILM_DEFAULT), Colour::CAMERA);
        let p = Probe { pix_fmt: "yuv420p".into(), color_space: None, ..p };
        assert_eq!(p.colour(fb), fb, "nothing in the stream: the capture's video_color");
    }
}
