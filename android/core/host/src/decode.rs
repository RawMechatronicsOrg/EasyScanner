//! The live decoder: a stream's access units decoded as they come by an
//! `ffmpeg` child, fed Annex B through its standard input, its raw frames
//! read from its standard output (docs/STREAM.md, "The engine on the host").
//!
//! Each access unit fed is followed by an access unit delimiter, so FFmpeg's
//! parser knows the unit is whole and the frame is decoded at once; the
//! demuxer probes nothing. FFmpeg 6's own loop still hands a decoded frame
//! to its output only once the next unit is read: a frame comes out about
//! one frame interval after its unit went in.
//!
//! A frame is matched back to the unit it was decoded from by the time the
//! decoder gives it (FFmpeg's `showinfo`, read from its log in step with the
//! frames, as [`crate::film`] does): the raw demuxer times the `k`-th unit
//! `k` frame durations from the start, so a unit that does not decode
//! shifts no later frame. The colours are the stream's own (`showinfo`'s
//! format and colour line, from the bitstream's VUI), else the fallback; the
//! filter chain and the pixel formats are those the replay decodes the
//! film's MP4 with ([`crate::film`]), so a frame decoded here and the same
//! frame decoded from the capture are equal.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::annexb::Codec;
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
    /// A line FFmpeg logged at its error level.
    Error(String),
    /// The decoder ended: how, and its errors.
    Ended(String),
}

/// What `showinfo` said of a frame.
#[derive(Clone, Debug, Default)]
struct Shown {
    pts: Option<i64>,
    duration: Option<i64>,
    n: u64,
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

impl Shown {
    fn parse(info: &str) -> Shown {
        let size = token(info, "s:").and_then(|s| s.split_once('x')).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
        let (w, h) = size.unwrap_or((0, 0));
        Shown {
            pts: token(info, "pts:").and_then(|t| t.parse().ok()),
            duration: token(info, "duration:").and_then(|t| t.parse().ok()),
            n: token(info, "n:").and_then(|t| t.parse().ok()).unwrap_or(0),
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

    /// The access unit of this frame: `pts` in frame durations.
    fn unit(&self) -> u64 {
        match (self.pts, self.duration) {
            (Some(p), Some(d)) if d > 0 && p >= 0 => ((p + d / 2) / d) as u64,
            _ => self.n,
        }
    }
}

/// One `ffmpeg` decoding one stream.
pub struct LiveDecoder {
    codec: Codec,
    child: Child,
    input: Option<mpsc::Sender<Vec<u8>>>,
    threads: Vec<JoinHandle<()>>,
    fed: u64,
    errors: Arc<Mutex<Vec<String>>>,
}

impl LiveDecoder {
    /// Starts `ffmpeg` for `codec`, scaling to `scale` when given (the
    /// replay's filter, `flags=area`); `fallback` is what a frame's colours
    /// are taken to be where the stream does not say. Every event goes to
    /// `on`, called from the decoder's own threads.
    pub fn start<F>(codec: Codec, scale: Option<(usize, usize)>, fallback: Colour, on: F) -> Result<LiveDecoder, String>
    where
        F: FnMut(Event) + Send + 'static,
    {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-nostdin", "-hide_banner", "-nostats", "-loglevel", "info"]);
        // decode at once: no probing, no frame threads, no reordering delay
        cmd.args(["-flags", "low_delay", "-threads", "1", "-probesize", "32", "-analyzeduration", "1", "-fpsprobesize", "0"]);
        cmd.args(["-f", codec.ffmpeg_format(), "-i", "pipe:0", "-map", "0:v:0", "-fps_mode", "passthrough"]);
        let scale = scale.map(|(w, h)| format!("scale={w}:{h}:flags=area,")).unwrap_or_default();
        // as the replay: decoded as it is, only a full-range stream says so in its format
        cmd.args(["-vf", &format!("{scale}format=pix_fmts=yuv420p|yuvj420p,showinfo")]);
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
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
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

        // the log: what showinfo says of each frame, and the errors
        let (shown_tx, shown_rx) = mpsc::channel::<Shown>();
        let (on_err, errs) = (on.clone(), errors.clone());
        threads.push(
            std::thread::Builder::new()
                .name("decode-log".into())
                .spawn(move || {
                    let mut pending: Option<Shown> = None;
                    for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                        let Some(at) = line.find("[Parsed_showinfo") else {
                            if line.contains("rror") || line.contains("nvalid") {
                                errs.lock().unwrap_or_else(|e| e.into_inner()).push(line.trim().to_string());
                                (on_err.lock().unwrap_or_else(|e| e.into_inner()))(Event::Error(line.trim().to_string()));
                            }
                            continue;
                        };
                        let info = line[at..].split_once("] ").map_or("", |(_, r)| r).trim_start();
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
                        let mut planes = vec![0u8; I420::bytes(s.w, s.h)];
                        if s.w == 0 || s.h == 0 || out.read_exact(&mut planes).is_err() {
                            break;
                        }
                        let d = Decoded { k: s.unit(), w: s.w, h: s.h, planes, colour: s.colour(fallback), at: Instant::now() };
                        (on_out.lock().unwrap_or_else(|e| e.into_inner()))(Event::Frame(d));
                    }
                    // drain what is left so the child is never blocked on its output
                    let _ = io::copy(&mut out, &mut io::sink());
                })
                .map_err(|e| e.to_string())?,
        );
        Ok(LiveDecoder { codec, child, input: Some(tx), threads, fed: 0, errors })
    }

    /// One access unit (Annex B, start codes included, parameter sets in
    /// front where it needs them); it becomes unit [`LiveDecoder::fed`]
    /// before the call. False once the decoder is gone.
    pub fn feed(&mut self, au: &[u8]) -> bool {
        let mut b = Vec::with_capacity(au.len() + 8);
        b.extend_from_slice(au);
        b.extend_from_slice(self.codec.aud());
        let ok = self.input.as_ref().is_some_and(|tx| tx.send(b).is_ok());
        if ok {
            self.fed += 1;
        }
        ok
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
        assert_eq!((s.n, s.pts, s.duration, s.w, s.h, s.full_range), (3, Some(120000), Some(40000), 320, 240, true));
        assert_eq!(s.unit(), 3);
        let s = Shown { range: Some("tv".into()), space: Some("bt709".into()), full_range: false, ..s };
        assert_eq!(s.colour(Colour::CAMERA), Colour::FILM_DEFAULT);
        let s = Shown { range: Some("unknown".into()), space: Some("unknown".into()), ..s };
        assert_eq!(s.colour(Colour::CAMERA), Colour::CAMERA, "the fallback where the stream says nothing");
        // a unit that did not decode: the next frame keeps its own number
        let s = Shown::parse("n:   4 pts: 240000 pts_time:0.2 duration:  40000 fmt:yuv420p s:320x240");
        assert_eq!(s.unit(), 6);
    }
}
