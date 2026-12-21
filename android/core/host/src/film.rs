//! The film: a capture's MP4 chunks decoded by FFmpeg (`ffprobe` and
//! `ffmpeg` on the `PATH`) into frames the engine takes, each matched to its
//! sidecar record (`docs/CAPTURE.md`, "Matching a decoded frame to its
//! record") and turned into full-range BT.601 4:2:0 by the stream's own
//! colour description, else the capture's `camera.video_color`, else limited
//! range and BT.709 ("Lossy video and the laser stripe").
//!
//! The decoder runs as a child process writing raw frames to a pipe, one
//! chunk at a time, so a long film never sits in memory.

use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use serde_json::Value;

use crate::capture::{Capture, Chunk};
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

pub fn probe(mp4: &Path) -> Result<Probe, String> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg("stream=codec_name,width,height,pix_fmt,color_range,color_space,time_base:packet=pts")
        .args(["-of", "json"])
        .arg(mp4)
        .output()
        .map_err(|e| format!("ffprobe: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffprobe {}: {}", mp4.display(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe {}: {e}", mp4.display()))?;
    let s = v["streams"].get(0).ok_or_else(|| format!("{}: no video stream", mp4.display()))?;
    let text = |k: &str| s[k].as_str().filter(|t| !t.is_empty() && *t != "unknown").map(str::to_string);
    let (num, den) = text("time_base")
        .and_then(|t| {
            let (a, b) = t.split_once('/')?;
            Some((a.parse::<i128>().ok()?, b.parse::<i128>().ok()?))
        })
        .filter(|&(_, d)| d > 0)
        .ok_or_else(|| format!("{}: no time base", mp4.display()))?;
    let mut pts_ns: Vec<i64> = v["packets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| p["pts"].as_i64())
        .map(|p| (p as i128 * num * 1_000_000_000 / den) as i64)
        .collect();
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

/// For each decoded frame (presentation times `pts`), the index of its
/// record (sensor times `rec`): times relative to the first frame equal
/// within `tol`. A container or decoder that rebased the times changes
/// nothing; one that dropped or repeated a frame is re-aligned by time.
/// `absolute`: `rec = pts + absolute` where the container kept the times the
/// phone wrote (`video_timebase`), tried first; without it a first frame
/// that was dropped cannot be told from times shifted by a frame.
pub fn align(rec: &[i64], pts: &[i64], tol: i64, absolute: Option<i64>) -> Vec<Option<usize>> {
    let mut best = vec![None; pts.len()];
    let mut best_n = 0;
    if rec.is_empty() || pts.is_empty() {
        return best;
    }
    // or anchor one of the first decoded frames on one of the first records
    let anchors = (0..pts.len().min(4)).map(|a| rec[0] - pts[a]).chain((1..rec.len().min(4)).map(|b| rec[b] - pts[0]));
    for shift in absolute.into_iter().chain(anchors) {
        let (mut m, mut j, mut n) = (vec![None; pts.len()], 0, 0);
        for (i, &p) in pts.iter().enumerate() {
            let t = p + shift;
            while j < rec.len() && rec[j] < t - tol {
                j += 1;
            }
            if j < rec.len() && (rec[j] - t).abs() <= tol {
                m[i] = Some(j);
                j += 1;
                n += 1;
            }
        }
        if n > best_n {
            (best, best_n) = (m, n);
        }
    }
    best
}

/// One chunk being decoded.
struct Decoder {
    child: Child,
    out: BufReader<ChildStdout>,
    w: usize,
    h: usize,
    colour: Colour,
    /// The record time of each decoded frame, in order; `None`: no record.
    ts: Vec<Option<i64>>,
    /// The next decoded frame's index.
    next: usize,
}

impl Decoder {
    fn open(mp4: &Path, chunk: &Chunk, size: Option<(usize, usize)>, film: &Film) -> Result<(Decoder, Vec<String>), String> {
        let p = probe(mp4)?;
        let mut notes = Vec::new();
        let recs = chunk.records();
        let tol = recs
            .first()
            .and_then(|r| r.duration_ns)
            .filter(|d| *d > 0)
            .map(|d| d / 4)
            .or(film.fps.map(|f| (250e6 / f) as i64))
            .unwrap_or(8_000_000);
        let rec_ts: Vec<i64> = recs.iter().map(|r| r.ts_ns).collect();
        let matched = align(&rec_ts, &p.pts_ns, tol, film.absolute);
        let ts: Vec<Option<i64>> = matched.iter().map(|m| m.map(|j| rec_ts[j])).collect();
        let found = ts.iter().flatten().count();
        if found != recs.len() || found != p.pts_ns.len() {
            notes.push(format!(
                "{}: {} frames, {} records, {found} matched by time",
                mp4.display(),
                p.pts_ns.len(),
                recs.len()
            ));
        }
        let (w, h) = size.unwrap_or((p.w, p.h));
        // decoded as it is: only a full-range stream says so in its format
        let pix_fmt = if p.pix_fmt.starts_with("yuvj") { "yuvj420p" } else { "yuv420p" };
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-nostdin", "-v", "error", "-i"]).arg(mp4).args(["-map", "0:v:0", "-fps_mode", "passthrough"]);
        if (w, h) != (p.w, p.h) {
            cmd.args(["-vf", &format!("scale={w}:{h}:flags=area")]);
        }
        cmd.args(["-pix_fmt", pix_fmt, "-f", "rawvideo", "pipe:1"]).stdin(Stdio::null()).stdout(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("ffmpeg: {e}"))?;
        let out = BufReader::with_capacity(1 << 22, child.stdout.take().expect("piped"));
        Ok((Decoder { child, out, w, h, colour: p.colour(film.fallback), ts, next: 0 }, notes))
    }

    /// The next decoded frame's planes into `buf`; false at the end.
    fn read(&mut self, buf: &mut Vec<u8>) -> io::Result<bool> {
        buf.resize(I420::bytes(self.w, self.h), 0);
        match self.out.read_exact(buf) {
            Ok(()) => {
                self.next += 1;
                Ok(true)
            }
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The film of a capture, read forward: [`Film::frame`] hands out the
/// frame of a sensor time, decoding from the chunk that holds it.
pub struct Film {
    chunks: Vec<(PathBuf, Chunk)>,
    fallback: Colour,
    fps: Option<f64>,
    /// `record time = presentation time + absolute` if the container kept them.
    absolute: Option<i64>,
    cur: Option<(usize, Decoder)>,
    buf: Vec<u8>,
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
        let chunks = c.film.iter().filter_map(|ch| Some((ch.mp4.clone()?, ch.clone()))).filter(|(_, ch)| ch.sidecar.is_some()).collect();
        let absolute = match c.meta.clocks.video_timebase.as_deref() {
            Some("sensor") => Some(0),
            Some("monotonic") => c.meta.clocks.boot_minus_mono_ns,
            _ => None,
        };
        Film { chunks, fallback, fps: c.fps(), absolute, cur: None, buf: Vec::new(), notes: Vec::new() }
    }

    /// Every sensor time the film has a record for, in order.
    pub fn timestamps(&self) -> Vec<i64> {
        self.chunks.iter().flat_map(|(_, c)| c.records().iter().map(|r| r.ts_ns)).collect()
    }

    pub fn holds(&self, ts_ns: i64) -> bool {
        self.chunk_of(ts_ns).is_some()
    }

    /// The film's size at `ts_ns`: its sidecar's, as the decoder gives it.
    pub fn size(&self, ts_ns: i64) -> Option<(usize, usize)> {
        let (_, c) = &self.chunks[self.chunk_of(ts_ns)?];
        c.sidecar.as_ref()?.size.map(|[w, h]| (w as usize, h as usize))
    }

    fn chunk_of(&self, ts_ns: i64) -> Option<usize> {
        self.chunks.iter().position(|(_, c)| c.records().iter().any(|r| r.ts_ns == ts_ns))
    }

    /// The frame of sensor time `ts_ns` at `size` (the film's own when
    /// `None`), in the camera's colours. `None`: no frame of that time was
    /// decoded. Frames are read forward; asking for an earlier one than the
    /// last decodes its chunk again.
    pub fn frame(&mut self, ts_ns: i64, size: Option<(usize, usize)>) -> Result<Option<I420>, String> {
        let Some(k) = self.chunk_of(ts_ns) else { return Ok(None) };
        let reopen = match &self.cur {
            Some((c, d)) => {
                // another chunk, another size, or a frame already passed
                *c != k || size.is_some_and(|s| s != (d.w, d.h)) || d.ts[..d.next.min(d.ts.len())].contains(&Some(ts_ns))
            }
            None => true,
        };
        if reopen {
            self.cur = None;
            let (mp4, chunk) = &self.chunks[k];
            let (d, notes) = Decoder::open(mp4, chunk, size, self)?;
            self.notes.extend(notes);
            self.cur = Some((k, d));
        }
        let (_, d) = self.cur.as_mut().expect("opened above");
        if !d.ts[d.next.min(d.ts.len())..].contains(&Some(ts_ns)) {
            // its record is there, but no decoded frame matched it
            return Ok(None);
        }
        loop {
            let at = d.ts.get(d.next).copied().flatten();
            if !d.read(&mut self.buf).map_err(|e| format!("ffmpeg: {e}"))? {
                self.notes.push(format!("the film's frame at {ts_ns} did not decode"));
                return Ok(None);
            }
            if at == Some(ts_ns) {
                let mut f = I420::from_planes(d.w, d.h, &self.buf).ok_or("ffmpeg: a frame of an odd size")?;
                to_camera(&mut f, d.colour);
                return Ok(Some(f));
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
