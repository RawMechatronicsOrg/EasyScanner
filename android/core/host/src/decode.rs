//! The live decoder: a stream's access units decoded as they come by an
//! `ffmpeg` child, fed through its standard input, its raw frames read from
//! its standard output (docs/STREAM.md, "The engine on the host").
//!
//! The units go in as a Matroska stream written here: the `avcC` or `hvcC`
//! of the stream's parameter sets as the track's `CodecPrivate`, then each
//! unit as a cluster of one block, its NAL units behind their lengths, the
//! block's time the unit's number. FFmpeg's Matroska demuxer hands each block
//! to the decoder as one packet, whole as soon as its bytes are in, so the
//! demuxer probes nothing and no parser cuts the units anew. A frame comes
//! out as soon as it is decoded and waits for no later unit
//! (`tests/live_decode.rs`; the times are in docs/LATENCY.md, "The host's
//! decoder"). That takes `-threads 1` for the output as well: FFmpeg's
//! `rawvideo` encoder otherwise works on threads of its own and hands a frame
//! out only as the next one goes in, one for one: about a frame interval late,
//! and once it is further behind, on a loaded machine, it stays there.
//!
//! A frame is matched back to the unit it was decoded from by the time the
//! decoder gives it, which is the unit's number (FFmpeg's `showinfo`, read
//! from its log in step with the frames, as [`crate::film`] does): a unit
//! that gives no frame, or two, moves no other frame to another unit. A unit
//! that starts no picture ([`annexb::picture`]: nothing, parameter sets or
//! SEI alone, a picture's later slices) is not fed. The colours are the stream's own (`showinfo`'s
//! format and colour line, from the bitstream's VUI), else the fallback; the
//! filter chain and the pixel formats are those the replay decodes the
//! film's MP4 with ([`crate::film`]), so a frame decoded here and the same
//! frame decoded from the capture are equal.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::annexb::{self, Codec, Picture};
use crate::yuv::{Colour, I420};

/// A frame the decoder gave.
#[derive(Debug)]
pub struct Decoded {
    /// The access unit it was decoded from: 0 for the first fed.
    pub k: u64,
    pub w: usize,
    pub h: usize,
    /// Y, U and V planes one after the other.
    pub planes: Vec<u8>,
    /// What the frame's YUV encodes: the stream's, else the fallback.
    pub colour: Colour,
    pub at: Instant,
}

/// A `w` x `h` frame at half its size, its planes one after the other.
pub fn halved(w0: usize, h0: usize, planes: &[u8]) -> (usize, usize, Vec<u8>) {
    let (w, h) = (w0 / 4 * 2, h0 / 4 * 2);
    let (cw, ch) = (w0.div_ceil(2), h0.div_ceil(2));
    let mut out = Vec::with_capacity(w * h * 3 / 2);
    let (y, uv) = planes.split_at((w0 * h0).min(planes.len()));
    for r in 0..h {
        let (a, b) = (&y[2 * r * w0..], &y[(2 * r + 1) * w0..]);
        out.extend((0..w).map(|c| ((a[2 * c] as u16 + a[2 * c + 1] as u16 + b[2 * c] as u16 + b[2 * c + 1] as u16 + 2) / 4) as u8));
    }
    for p in uv.chunks_exact(cw * ch).take(2) {
        for r in 0..h / 2 {
            out.extend((0..w / 2).map(|c| p[2 * r * cw + 2 * c]));
        }
    }
    (w, h, out)
}

impl Decoded {
    /// The frame in the camera's colours, as the engine takes it.
    pub fn to_camera(&self) -> Option<I420> {
        let mut f = I420::from_planes(self.w, self.h, &self.planes)?;
        crate::yuv::to_camera(&mut f, self.colour);
        Some(f)
    }
}

/// What comes out of the decoder.
#[derive(Debug)]
pub enum Event {
    Frame(Decoded),
    /// A line FFmpeg logged at its error level (`error`, `fatal` or
    /// `panic`); its warnings are logged here, not sent.
    Error(String),
    /// The decoder ended: how, and its errors.
    Ended(String),
}

/// What `showinfo` said of a frame.
#[derive(Clone, Debug, Default)]
struct Shown {
    pts: Option<i64>,
    w: usize,
    h: usize,
    full_range: bool,
    range: Option<String>,
    space: Option<String>,
}

/// The value of `key` in a log line of FFmpeg's: the next word, or the rest
/// of the word where the value is written on to the key (`pts:218388400001`).
pub(crate) fn token<'a>(info: &'a str, key: &str) -> Option<&'a str> {
    let mut it = info.split_whitespace();
    while let Some(t) = it.next() {
        if t == key {
            return it.next();
        }
        if let Some(v) = t.strip_prefix(key)
            && !v.is_empty()
        {
            return Some(v);
        }
    }
    None
}

/// The level a line of FFmpeg's log was written at, as far as the decoder
/// cares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// `error`, `fatal` or `panic`.
    Error,
    Warning,
    /// `info` and below.
    Info,
}

/// A line FFmpeg logged under `-loglevel level+…`: its level and the
/// message after it. The level comes in brackets after those of what logged
/// the line, if anything did (a parent's, then its own):
/// `[h264 @ 0x55ec69386980] [error] decode_slice_header error`,
/// `[fatal] Error opening input files: …`. `None` for a line without one
/// (`    Last message repeated 3 times`, the rest of a message run on).
pub(crate) fn logged(line: &str) -> Option<(Level, &str)> {
    let mut rest = line;
    for _ in 0..3 {
        let (tag, after) = rest.strip_prefix('[')?.split_once("] ")?;
        let level = match tag {
            "panic" | "fatal" | "error" => Level::Error,
            "warning" => Level::Warning,
            "info" | "verbose" | "debug" | "trace" => Level::Info,
            _ if tag.contains(" @ ") => {
                rest = after;
                continue;
            }
            _ => return None,
        };
        return Some((level, after));
    }
    None
}

impl Shown {
    fn parse(info: &str) -> Shown {
        let size = token(info, "s:").and_then(|s| s.split_once('x')).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
        let (w, h) = size.unwrap_or((0, 0));
        Shown {
            pts: token(info, "pts:").and_then(|t| t.parse().ok()),
            w,
            h,
            full_range: token(info, "fmt:").is_some_and(|f| f.starts_with("yuvj")),
            range: None,
            space: None,
        }
    }

    fn colour(&self, fallback: Colour) -> Colour {
        fn known(s: &Option<String>) -> Option<&str> {
            s.as_deref().filter(|t| *t != "unknown")
        }
        let range = if self.full_range { Some(crate::yuv::Range::Full) } else { known(&self.range).and_then(Colour::range_named) };
        let matrix = known(&self.space).and_then(Colour::matrix_named);
        Colour { range: range.unwrap_or(fallback.range), matrix: matrix.unwrap_or(fallback.matrix) }
    }

    /// The access unit of this frame: its time is the unit's number.
    fn unit(&self) -> Option<u64> {
        self.pts.and_then(|p| u64::try_from(p).ok())
    }
}

// ── the Matroska stream the units go in as ──────────────────────────────────

/// An EBML element: its ID as written, its size (8 bytes), its data.
fn ebml(id: &[u8], data: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(id.len() + 8 + data.len());
    b.extend_from_slice(id);
    b.push(0x01);
    b.extend_from_slice(&(data.len() as u64).to_be_bytes()[1..]);
    b.extend_from_slice(data);
    b
}

fn ebml_uint(id: &[u8], v: u64) -> Vec<u8> {
    let bytes = v.to_be_bytes();
    let first = bytes.iter().position(|&x| x != 0).unwrap_or(7);
    ebml(id, &bytes[first..])
}

/// The EBML header, the segment (of unknown size: it ends with the input),
/// its info (times in ms) and the one video track.
fn matroska_head(codec: Codec, config: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut head = ebml(
        &[0x1a, 0x45, 0xdf, 0xa3],
        &[
            ebml_uint(&[0x42, 0x86], 1),
            ebml_uint(&[0x42, 0xf7], 1),
            ebml_uint(&[0x42, 0xf2], 4),
            ebml_uint(&[0x42, 0xf3], 8),
            ebml(&[0x42, 0x82], b"matroska"),
            ebml_uint(&[0x42, 0x87], 4),
            ebml_uint(&[0x42, 0x85], 2),
        ]
        .concat(),
    );
    head.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    let app = b"easyscanner-host";
    head.extend(ebml(&[0x15, 0x49, 0xa9, 0x66], &[ebml_uint(&[0x2a, 0xd7, 0xb1], 1_000_000), ebml(&[0x4d, 0x80], app), ebml(&[0x57, 0x41], app)].concat()));
    let video = [ebml_uint(&[0xb0], w as u64), ebml_uint(&[0xba], h as u64)].concat();
    let track = [
        ebml_uint(&[0xd7], 1),
        ebml_uint(&[0x73, 0xc5], 1),
        ebml_uint(&[0x83], 1),
        ebml_uint(&[0x9c], 0),
        ebml(&[0x86], codec.matroska_id().as_bytes()),
        ebml(&[0x63, 0xa2], config),
        ebml(&[0xe0], &video),
    ]
    .concat();
    head.extend(ebml(&[0x16, 0x54, 0xae, 0x6b], &ebml(&[0xae], &track)));
    head
}

/// One unit as a cluster of one block, at time `k`.
fn matroska_unit(k: u64, sample: &[u8], key: bool) -> Vec<u8> {
    let mut block = vec![0x81, 0, 0, if key { 0x80 } else { 0 }];
    block.extend_from_slice(sample);
    ebml(&[0x1f, 0x43, 0xb6, 0x75], &[ebml_uint(&[0xe7], k), ebml(&[0xa3], &block)].concat())
}

/// At most this many units wait to be written to the decoder: a second of
/// video at 30 frames a second.
pub const MAX_WAITING_UNITS: usize = 30;
/// The largest picture decoded: a side of at most 8192 pixels, at most 8K
/// UHD's area (a phone films 4096 at most on its long side).
pub const MAX_SIDE: u32 = 8192;
pub const MAX_PIXELS: u64 = 8192 * 4320;

/// A picture of `w` × `h` is one the decoder takes.
pub fn fits(w: u32, h: u32) -> bool {
    w > 0 && h > 0 && w <= MAX_SIDE && h <= MAX_SIDE && w as u64 * h as u64 <= MAX_PIXELS
}

/// What became of a unit given to [`LiveDecoder::feed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    /// Fed, as this unit number.
    Fed(u64),
    /// It starts no picture: not fed.
    NoPicture(Picture),
    /// [`MAX_WAITING_UNITS`] wait already, the decoder behind: not fed.
    Full,
    /// The decoder is gone.
    Gone,
}

/// One `ffmpeg` decoding one stream.
pub struct LiveDecoder {
    codec: Codec,
    child: Child,
    input: Option<mpsc::SyncSender<Vec<u8>>>,
    threads: Vec<JoinHandle<()>>,
    fed: u64,
    errors: Arc<Mutex<Vec<String>>>,
}

impl LiveDecoder {
    /// Starts `ffmpeg` for `codec` with its decoder configuration `config`
    /// (the `avcC` or `hvcC` of [`annexb::ParamSets::config_record`]) for
    /// pictures of `size`, scaling to `scale` when given (the replay's
    /// filter, `flags=area`); `fallback` is what a frame's colours are taken
    /// to be where the stream does not say. Every event goes to `on`, called
    /// from the decoder's own threads.
    pub fn start<F>(codec: Codec, config: &[u8], size: (u32, u32), scale: Option<(usize, usize)>, fallback: Colour, on: F) -> Result<LiveDecoder, String>
    where
        F: FnMut(Event) + Send + 'static,
    {
        let mut cmd = Command::new("ffmpeg");
        // each line of the log with its level (`[error]`, `[warning]`, `[info]`); the times as they are: each a unit's
        // number; no block of memory larger than a picture of the largest size needs
        cmd.args(["-nostdin", "-hide_banner", "-nostats", "-loglevel", "level+info", "-copyts", "-max_alloc", "268435456"]);
        // decode at once: no probing, no frame or filter threads, no reordering delay
        cmd.args(["-flags", "low_delay", "-threads", "1", "-filter_threads", "1", "-probesize", "32", "-analyzeduration", "1", "-fpsprobesize", "0"]);
        // the phone's bytes reach FFmpeg's demuxer through the pipe and nothing else
        cmd.args(["-protocol_whitelist", "pipe", "-f", "matroska", "-i", "pipe:0", "-map", "0:v:0", "-fps_mode", "passthrough"]);
        let scale = scale.map(|(w, h)| format!("scale={w}:{h}:flags=area,")).unwrap_or_default();
        // as the replay: decoded as it is, only a full-range stream says so in its format; the log without the checksums
        // of every frame, which nobody reads (a millisecond or two for 1440 x 1080)
        cmd.args(["-vf", &format!("{scale}format=pix_fmts=yuv420p|yuvj420p,showinfo=checksum=0")]);
        // the frames out on the units' own time base: on the frame rate FFmpeg guesses, units 1 ms apart
        // would share times, and its muxer would log each as invalid, which is no error of the decoder's
        // (FFmpeg 6.1 warns that `-1` is deprecated for `demux`, which 6.0 and older do not take: logged only)
        cmd.args(["-enc_time_base:v", "-1"]);
        // each frame out as soon as it is there: the `-threads` above is the decoder's alone, and the `rawvideo` encoder
        // on threads of its own gives a frame only when a later one goes in
        cmd.args(["-threads:v", "1"]);
        // … and as large as `showinfo` said: after a new size in the middle FFmpeg would scale each to the first one's size
        // (`-autoscale 0` is FFmpeg 6 alone: later ones take the 0 for the output's name)
        cmd.args(["-noautoscale:v"]);
        cmd.args(["-f", "rawvideo", "-flush_packets", "1", "pipe:1"]);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("ffmpeg: {e}"))?;
        let stdin: ChildStdin = child.stdin.take().expect("piped");
        let stdout = child.stdout.take().expect("piped");
        let stderr = child.stderr.take().expect("piped");
        let on = Arc::new(Mutex::new(on));
        let errors = Arc::new(Mutex::new(Vec::new()));
        let mut threads = Vec::new();

        // the units in, on a thread of their own: a slow decoder never holds up the caller
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(MAX_WAITING_UNITS);
        tx.send(matroska_head(codec, config, size.0, size.1)).map_err(|e| e.to_string())?;
        threads.push(
            std::thread::Builder::new()
                .name("decode-in".into())
                .spawn(move || {
                    let mut stdin = stdin;
                    for b in rx {
                        if stdin.write_all(&b).and_then(|_| stdin.flush()).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| e.to_string())?,
        );

        // the log: what showinfo says of each frame, the errors, the warnings
        let (shown_tx, shown_rx) = mpsc::channel::<Shown>();
        let (on_err, errs) = (on.clone(), errors.clone());
        threads.push(
            std::thread::Builder::new()
                .name("decode-log".into())
                .spawn(move || {
                    let mut pending: Option<Shown> = None;
                    for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                        let Some((level, text)) = logged(&line) else { continue };
                        if level != Level::Info || !line.contains("[Parsed_showinfo") {
                            match level {
                                Level::Error => {
                                    errs.lock().unwrap_or_else(|e| e.into_inner()).push(line.trim().to_string());
                                    (on_err.lock().unwrap_or_else(|e| e.into_inner()))(Event::Error(line.trim().to_string()));
                                }
                                // a NAL unit skipped, a frame concealed: the decoder goes on, and so does the stream
                                Level::Warning => log::info!("decoder: {}", line.trim()),
                                Level::Info => {}
                            }
                            continue;
                        }
                        let info = text.trim_start();
                        if info.starts_with("n:") {
                            if let Some(p) = pending.take()
                                && shown_tx.send(p).is_err()
                            {
                                return;
                            }
                            pending = Some(Shown::parse(info));
                        } else if info.starts_with("color_range:") {
                            if let Some(mut p) = pending.take() {
                                p.range = token(info, "color_range:").map(str::to_string);
                                p.space = token(info, "color_space:").map(str::to_string);
                                if shown_tx.send(p).is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    if let Some(p) = pending.take() {
                        let _ = shown_tx.send(p);
                    }
                })
                .map_err(|e| e.to_string())?,
        );

        // the frames: each read once the log has said its size
        let on_out = on.clone();
        threads.push(
            std::thread::Builder::new()
                .name("decode-out".into())
                .spawn(move || {
                    let mut out = BufReader::with_capacity(1 << 22, stdout);
                    for s in shown_rx {
                        if !fits(s.w.min(u32::MAX as usize) as u32, s.h.min(u32::MAX as usize) as u32) {
                            (on_out.lock().unwrap_or_else(|e| e.into_inner()))(Event::Error(format!("a frame of {}x{}: not taken", s.w, s.h)));
                            break;
                        }
                        let mut planes = vec![0u8; I420::bytes(s.w, s.h)];
                        if s.w == 0 || s.h == 0 || out.read_exact(&mut planes).is_err() {
                            break;
                        }
                        let mut on = on_out.lock().unwrap_or_else(|e| e.into_inner());
                        match s.unit() {
                            Some(k) => on(Event::Frame(Decoded { k, w: s.w, h: s.h, planes, colour: s.colour(fallback), at: Instant::now() })),
                            None => on(Event::Error(format!("a frame without a unit's time: pts {:?}", s.pts))),
                        }
                    }
                    // drain what is left so the child is never blocked on its output
                    let _ = io::copy(&mut out, &mut io::sink());
                })
                .map_err(|e| e.to_string())?,
        );
        Ok(LiveDecoder { codec, child, input: Some(tx), threads, fed: 0, errors })
    }

    /// One access unit (Annex B, start codes included, parameter sets in
    /// front where it needs them), a key frame or not: it becomes unit
    /// [`LiveDecoder::fed`] before the call, unless it starts no picture or
    /// the decoder is behind. It never waits.
    pub fn feed(&mut self, au: &[u8], key: bool) -> Feed {
        let p = annexb::picture(self.codec, au);
        if p != Picture::Starts {
            return Feed::NoPicture(p);
        }
        let k = self.fed;
        let b = matroska_unit(k, &annexb::to_sample(self.codec, au), key);
        match self.input.as_ref().map(|tx| tx.try_send(b)) {
            Some(Ok(())) => {
                self.fed += 1;
                Feed::Fed(k)
            }
            Some(Err(mpsc::TrySendError::Full(_))) => Feed::Full,
            _ => Feed::Gone,
        }
    }

    /// Access units fed so far.
    pub fn fed(&self) -> u64 {
        self.fed
    }

    /// The decoder is still running.
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// No more input: the decoder gives its last frames and ends. Returns
    /// how it ended; its last event is [`Event::Ended`].
    pub fn finish(mut self, on_end: impl FnOnce(Event)) -> String {
        self.input = None;
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        let status = loop {
            match self.child.try_wait() {
                Ok(Some(s)) => break Some(s),
                Ok(None) if Instant::now() < deadline => std::thread::sleep(std::time::Duration::from_millis(5)),
                _ => break None,
            }
        };
        if status.is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        let errors = self.errors.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let how = match status {
            Some(s) if s.success() => "ffmpeg ended".to_string(),
            Some(s) => format!("ffmpeg exited with {s}: {}", errors.join("; ")),
            None => "ffmpeg did not end within 10 s: killed".to_string(),
        };
        on_end(Event::Ended(how.clone()));
        how
    }
}

impl Drop for LiveDecoder {
    fn drop(&mut self) {
        if !self.threads.is_empty() {
            self.input = None;
            let _ = self.child.kill();
            let _ = self.child.wait();
            for t in self.threads.drain(..) {
                let _ = t.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn showinfo_lines_are_read() {
        let s = Shown::parse(
            "n:   3 pts: 120000 pts_time:0.1     duration:  40000 duration_time:0.0333333 fmt:yuvj420p cl:left sar:1/1 s:320x240 i:P iskey:0",
        );
        assert_eq!((s.pts, s.w, s.h, s.full_range), (Some(120000), 320, 240, true));
        assert_eq!(s.unit(), Some(120000));
        let s = Shown { range: Some("tv".into()), space: Some("bt709".into()), full_range: false, ..s };
        assert_eq!(s.colour(Colour::CAMERA), Colour::FILM_DEFAULT);
        let s = Shown { range: Some("unknown".into()), space: Some("unknown".into()), ..s };
        assert_eq!(s.colour(Colour::CAMERA), Colour::CAMERA, "the fallback where the stream says nothing");
        // the time is the unit's number, whatever the frame's own
        let s = Shown::parse("n:   4 pts:      6 pts_time:0.006 duration:  1 fmt:yuv420p s:320x240");
        assert_eq!(s.unit(), Some(6));
        assert_eq!(Shown::parse("n:   0 pts:NOPTS s:320x240").unit(), None);
    }

    /// Lines FFmpeg 6.1 logged under `-loglevel level+info`.
    #[test]
    fn log_lines_are_read_by_their_level() {
        let (level, text) = logged(
            "[Parsed_showinfo_0 @ 0x55ee7440f740] [info] n:   0 pts:      0 pts_time:0       duration:  40000 duration_time:0.0333333 fmt:yuv444p cl:left sar:1/1 s:320x240 i:P iskey:1 type:I",
        )
        .expect("a level");
        assert_eq!(level, Level::Info);
        assert_eq!(Shown::parse(text).unit(), Some(0));
        assert_eq!(logged("[info] Input #0, matroska,webm, from 'pipe:0':").map(|l| l.0), Some(Level::Info));
        // a slice that does not decode, and what ffmpeg made of it
        for line in [
            "[h264 @ 0x55ec69386980] [error] decode_slice_header error",
            "[h264 @ 0x55ec69386980] [error] no frame!",
            "[vist#0:0/h264 @ 0x55ec69384d00] [error] Error submitting packet to decoder: Invalid data found when processing input",
            "[fatal] Error opening input files: Invalid data found when processing input",
        ] {
            assert_eq!(logged(line).map(|l| l.0), Some(Level::Error), "{line}");
        }
        // warnings, though some say "Invalid" or "error": the decoder goes on
        for line in [
            "[h264 @ 0x55dcd31bc8c0] [warning] Invalid NAL unit 0, skipping.",
            "[vist#0:0/h264 @ 0x55ad4a2da280] [warning] corrupt decoded frame",
            "[vost#0:0/rawvideo @ 0x56240141b480] [warning] -enc_time_base -1 is deprecated, use -enc_timebase demux",
        ] {
            assert_eq!(logged(line).map(|l| l.0), Some(Level::Warning), "{line}");
        }
        assert_eq!(logged("[h264 @ 0x55ec69386980] [error] no frame!").map(|l| l.1), Some("no frame!"));
        // no level of its own
        assert_eq!(logged("    Last message repeated 3 times"), None);
        assert_eq!(logged("decode_slice_header error"), None);
        assert_eq!(logged("[h264 @ 0x55ec69386980] decode_slice_header error"), None);
    }
}
