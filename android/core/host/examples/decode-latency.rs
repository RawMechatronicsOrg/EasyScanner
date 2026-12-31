//! How long the live decoder takes: a capture's own access units, as the
//! phone sent them, fed to [`LiveDecoder`] at the camera's pace, and the time
//! from each unit's going in to its frame's coming out (docs/LATENCY.md, "The
//! host's decoder").
//!
//! `cargo run --release -p easyscanner-host --example decode-latency -- <capture> [--fps 30] [--seconds 60] [--streams 1] [--scale <w>x<h>]`
//!
//! `--streams 2` feeds two decoders at the same moments, as two phones do.
//! Besides the times it says how many units were in the decoder without their
//! frame each time the next one was fed, the median of the last third alone (a
//! decoder that fell behind and stays there), and the decoders' processor time
//! a frame (on Linux).
//!
//! Needs `ffmpeg` and `ffprobe` on the PATH.

use std::path::{Path, PathBuf};
use std::process::{Command, exit};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use easyscanner_host::annexb::{Codec, ParamSets, sps_info};
use easyscanner_host::capture::Capture;
use easyscanner_host::decode::{Event, Feed, LiveDecoder};
use easyscanner_host::yuv::Colour;

struct Args {
    capture: PathBuf,
    fps: f64,
    seconds: f64,
    streams: usize,
    scale: Option<(usize, usize)>,
}

fn args() -> Option<Args> {
    let mut a = Args { capture: PathBuf::new(), fps: 30.0, seconds: 60.0, streams: 1, scale: None };
    let mut it = std::env::args().skip(1);
    while let Some(t) = it.next() {
        match t.as_str() {
            "--fps" => a.fps = it.next()?.parse().ok().filter(|f| *f > 0.0)?,
            "--seconds" => a.seconds = it.next()?.parse().ok()?,
            "--streams" => a.streams = it.next()?.parse().ok().filter(|n| *n > 0)?,
            "--scale" => a.scale = Some(it.next()?.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))?),
            _ if a.capture.as_os_str().is_empty() && !t.starts_with("--") => a.capture = t.into(),
            _ => return None,
        }
    }
    (!a.capture.as_os_str().is_empty()).then_some(a)
}

/// The film's access units in Annex B, as the phone sent them, each a key frame or not.
fn units(mp4: &Path) -> Vec<(Vec<u8>, bool)> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pos,size,flags", "-of", "json"])
        .arg(mp4)
        .output()
        .expect("ffprobe on the PATH");
    let packets: serde_json::Value = serde_json::from_slice(&out.stdout).expect("ffprobe's packets");
    let bytes = std::fs::read(mp4).unwrap_or_else(|e| panic!("{}: {e}", mp4.display()));
    let number = |v: &serde_json::Value| v.as_str().and_then(|s| s.parse::<usize>().ok()).expect("a packet's place and size");
    let packets = packets["packets"].as_array().cloned().unwrap_or_default();
    packets
        .iter()
        .map(|p| {
            let (at, n) = (number(&p["pos"]), number(&p["size"]));
            let (mut nals, mut au) = (&bytes[at..at + n], Vec::with_capacity(n));
            while let Some((len, rest)) = nals.split_first_chunk::<4>() {
                let (nal, after) = rest.split_at(u32::from_be_bytes(*len) as usize);
                au.extend_from_slice(&[0, 0, 0, 1]);
                au.extend_from_slice(nal);
                nals = after;
            }
            (au, p["flags"].as_str().is_some_and(|f| f.starts_with('K')))
        })
        .collect()
}

/// The processor time of the children waited for so far, s: `/proc/self/stat`'s `cutime` and `cstime`, in 1/100 s.
fn children_cpu() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let after = stat.rsplit_once(')')?.1;
    let f: Vec<&str> = after.split_whitespace().collect();
    Some((f.get(13)?.parse::<f64>().ok()? + f.get(14)?.parse::<f64>().ok()?) / 100.0)
}

/// How long each frame took, ms, how many units waited for their frames as each was fed, and how many found no room.
type Measured = (Vec<f64>, Vec<usize>, usize);

/// Feeds one decoder, a unit each `gap` from the common start.
fn feed(codec: Codec, units: &[(Vec<u8>, bool)], scale: Option<(usize, usize)>, gap: Duration, start: &Barrier) -> Measured {
    let params = ParamSets::from_annexb(codec, &units[0].0).expect("the film begins with its parameter sets");
    let size = params.sps.last().and_then(|s| sps_info(codec, s)).map(|i| (i.width, i.height)).expect("an SPS");
    let config = params.config_record(codec).expect("the parameter sets");
    let out: Arc<Mutex<Vec<(u64, Instant)>>> = Arc::default();
    let o = out.clone();
    let mut d = LiveDecoder::start(codec, &config, size, scale, Colour::FILM_DEFAULT, move |e| match e {
        Event::Frame(f) => o.lock().unwrap().push((f.k, f.at)),
        Event::Error(e) => eprintln!("decoder: {e}"),
        Event::Ended(_) => {}
    })
    .unwrap_or_else(|e| panic!("{e}"));
    start.wait();
    let t0 = Instant::now();
    let (mut fed, mut behind, mut left_out, mut need_key) = (Vec::new(), Vec::new(), 0, false);
    for (i, (au, key)) in units.iter().enumerate() {
        std::thread::sleep((t0 + gap * i as u32).saturating_duration_since(Instant::now()));
        behind.push(fed.len() - out.lock().unwrap().len());
        if need_key && !key {
            left_out += 1;
            continue;
        }
        let t = Instant::now();
        need_key = match d.feed(au, *key) {
            Feed::Fed(_) => {
                fed.push(t);
                false
            }
            // the decoder is behind: on from the next key frame, as the host does
            Feed::Full => {
                left_out += 1;
                true
            }
            f => panic!("unit {i}: {f:?}"),
        };
    }
    d.finish(|_| {});
    let took = out.lock().unwrap().iter().map(|(k, at)| at.duration_since(fed[*k as usize]).as_secs_f64() * 1000.0).collect();
    (took, behind, left_out)
}

fn main() {
    let Some(a) = args() else {
        eprintln!("usage: decode-latency <capture> [--fps 30] [--seconds 60] [--streams 1] [--scale <w>x<h>]");
        exit(2);
    };
    let c = Capture::open(&a.capture).unwrap_or_else(|e| panic!("{e}"));
    let codec = c.meta.camera.as_ref().and_then(|m| m.codec.as_deref()).and_then(Codec::from_mime).expect("the capture's codec");
    let n = (a.fps * a.seconds) as usize;
    let mut film = Vec::new();
    for mp4 in c.film.iter().filter_map(|ch| ch.mp4.as_deref()) {
        if film.len() < n {
            film.extend(units(mp4));
        }
    }
    film.truncate(n);
    assert!(film.first().is_some_and(|u| u.1), "the film begins with a key frame");
    let (gap, start, before) = (Duration::from_secs_f64(1.0 / a.fps), Barrier::new(a.streams), children_cpu());
    let each: Vec<Measured> = std::thread::scope(|s| {
        let streams: Vec<_> = (0..a.streams).map(|_| s.spawn(|| feed(codec, &film, a.scale, gap, &start))).collect();
        streams.into_iter().map(|t| t.join().expect("a stream's thread")).collect()
    });
    let cpu = children_cpu().zip(before).map(|(b, a)| b - a);
    let mut last: Vec<f64> = each.iter().flat_map(|m| m.0[m.0.len() * 2 / 3..].iter().copied()).collect();
    last.sort_by(f64::total_cmp);
    let mut took: Vec<f64> = each.iter().flat_map(|m| m.0.iter().copied()).collect();
    took.sort_by(f64::total_cmp);
    let at = |q: f64| took[((took.len() - 1) as f64 * q).round() as usize];
    let mut behind: Vec<usize> = each.iter().flat_map(|m| m.1.iter().copied()).collect();
    behind.sort_unstable();
    let ends: Vec<usize> = each.iter().map(|m| m.1[m.1.len() - 1]).collect();
    println!(
        "{} units, {} left out, {} frames, {} stream(s) at {} a second: median {:.1} ms, 95 % {:.1}, 99 % {:.1}, longest {:.1}, the last third median {:.1}; units waiting as the next came: median {}, most {}, at the end {ends:?}; processor {} ms a frame",
        film.len() * a.streams,
        each.iter().map(|m| m.2).sum::<usize>(),
        took.len(),
        a.streams,
        a.fps,
        at(0.5),
        at(0.95),
        at(0.99),
        at(1.0),
        last[last.len() / 2],
        behind[behind.len() / 2],
        behind[behind.len() - 1],
        cpu.map_or("?".into(), |c| format!("{:.1}", c * 1000.0 / took.len() as f64)),
    );
}
