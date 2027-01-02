//! The live decoder and the film the host writes of a stream, against each
//! other: synthetic frames encoded by FFmpeg (H.264 by libx264, HEVC by
//! libx265, limited-range BT.709 as a phone's encoder writes them) into
//! access units, the units written into an MP4 by the host's own muxer,
//! its times read back by `ffprobe`, and every frame decoded live (fed unit
//! by unit) equal, pixel for pixel, to the same frame the replay decodes
//! from the MP4 — at the film's size and scaled down. Also how long a frame
//! takes from its unit fed to its frame out, at 30 frames a second.
//!
//! Needs `ffmpeg` and `ffprobe` with libx264 and libx265 on the PATH, and
//! says so and passes without them.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use easyscanner_engine::synth::{FRAME_NS, H, Renderer, W, truth_k, viewpoints};
use easyscanner_host::annexb::{self, Codec, ParamSets};
use easyscanner_host::capture::Capture;
use easyscanner_host::decode::{Event, Feed, LiveDecoder};
use easyscanner_host::film::{Film, ffmpeg_available, probe};
use easyscanner_host::mp4::Mp4Writer;
use easyscanner_host::yuv::{Colour, I420};
use serde_json::json;

const T0: i64 = 218_388_400_000_640;

fn root(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-live-decode-{}", std::process::id())).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn encoder_available(name: &str) -> bool {
    ffmpeg_available()
        && Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains(name))
}

/// `n` synthetic frames encoded as a phone's encoder would: access units
/// in Annex B, without delimiters, each with its key flag.
fn encode(codec: Codec, n: usize) -> Vec<(Vec<u8>, bool)> {
    encode_with(codec, n, "")
}

/// [`encode`] with more of libx264's parameters (`:`-separated, after the others).
fn encode_with(codec: Codec, n: usize, x264: &str) -> Vec<(Vec<u8>, bool)> {
    encode_sized(codec, n, x264, (W, H))
}

/// [`encode_with`], the pictures scaled to `size` first.
fn encode_sized(codec: Codec, n: usize, x264: &str, size: (usize, usize)) -> Vec<(Vec<u8>, bool)> {
    let r = Renderer::new();
    let views = viewpoints(n);
    let mut c = Command::new("ffmpeg");
    c.args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{H}"), "-r", "30", "-i", "-"]);
    c.args(["-vf", &format!("scale={}:{}:out_color_matrix=bt709:out_range=tv,format=yuv420p", size.0, size.1)]);
    match codec {
        Codec::Avc => c.args(["-c:v", "libx264", "-preset", "fast", "-b:v", "12M", "-bf", "0", "-g", "10", "-x264-params", &format!("aud=1:scenecut=0{x264}")]),
        Codec::Hevc => c.args(["-c:v", "libx265", "-preset", "fast", "-b:v", "12M", "-x265-params", "aud=1:bframes=0:keyint=10:min-keyint=10:scenecut=0:open-gop=0:log-level=error"]),
    };
    c.args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]);
    c.args(["-f", codec.ffmpeg_format(), "-"]).stdin(Stdio::piped()).stdout(Stdio::piped());
    let mut child = c.spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let feeder = std::thread::spawn(move || {
        for p in &views {
            stdin.write_all(&r.render_rgb(&truth_k(), p, None)).unwrap();
        }
    });
    let out = child.wait_with_output().unwrap();
    feeder.join().unwrap();
    assert!(out.status.success());
    // the units, cut at each delimiter, which a phone's encoder does not write
    let aud = |n: &[u8]| (codec == Codec::Avc && codec.nal_type(n) == 9) || (codec == Codec::Hevc && codec.nal_type(n) == 35);
    let es = out.stdout;
    let mut units: Vec<Vec<u8>> = Vec::new();
    for nal in annexb::nals(&es) {
        if aud(nal) {
            units.push(Vec::new());
            continue;
        }
        let u = units.last_mut().expect("the stream begins with a delimiter");
        u.extend_from_slice(&[0, 0, 0, 1]);
        u.extend_from_slice(nal);
    }
    units
        .into_iter()
        .map(|u| {
            let key = annexb::nals(&u).iter().any(|n| match codec {
                Codec::Avc => codec.nal_type(n) == 5,
                Codec::Hevc => (16..=21).contains(&codec.nal_type(n)),
            });
            (u, key)
        })
        .collect()
}

/// The frames' times: 30 a second, a little off (as a camera's are), not whole µs.
fn times(n: usize) -> Vec<i64> {
    (0..n as i64).map(|i| T0 + i * FRAME_NS + (i * 7919) % 2000 * 1000 + 377).collect()
}

/// A capture of one chunk: the units written by the host's muxer, its sidecar.
fn capture(dir: &Path, codec: Codec, units: &[(Vec<u8>, bool)], ts: &[i64]) -> PathBuf {
    let cap = dir.join("capture");
    fs::create_dir_all(&cap).unwrap();
    let params = ParamSets::from_annexb(codec, &units[0].0).unwrap();
    let mut mp4 = Mp4Writer::create(&cap.join("video_0001.mp4"), codec, W as u32, H as u32, params.config_record(codec).unwrap()).unwrap();
    for ((u, key), t) in units.iter().zip(ts) {
        mp4.add(&annexb::to_sample(codec, u), t / 1000, *key).unwrap();
    }
    mp4.finish().unwrap();
    let recs: Vec<String> = ts.iter().map(|t| json!({"ts_ns": t, "duration_ns": FRAME_NS}).to_string()).collect();
    fs::write(
        cap.join("video_0001.json"),
        format!("{{\"chunk\":1,\"file\":\"video_0001.mp4\",\"codec\":\"{}\",\"size\":[{W},{H}],\"frames\":[\n{}\n]}}\n", codec.mime(), recs.join(",\n")),
    )
    .unwrap();
    let meta = json!({"schema": "easyscanner.capture.v1", "capture_id": "capture",
                      "record": {"mode": "stream", "writer": {"app": "test"}, "film": true},
                      "clocks": {"timestamp_source": "realtime", "video_timebase": "sensor"},
                      "camera": {"video_pts": "sensor_timestamp_us", "video_size": [W, H], "fps": 30, "codec": codec.mime()},
                      "calibration": {"files": [], "complete": true}});
    fs::write(cap.join("capture.json"), meta.to_string()).unwrap();
    cap
}

/// Every unit fed live, `gap` apart; the frames in camera colours by unit,
/// and how long each took from its unit fed to its frame out. The first
/// unit carries the parameter sets.
fn decode_live(codec: Codec, units: &[(Vec<u8>, bool)], scale: Option<(usize, usize)>, gap: Duration) -> (Vec<Option<I420>>, Vec<f64>) {
    let got: Arc<Mutex<Vec<(u64, I420, Instant)>>> = Arc::new(Mutex::new(Vec::new()));
    let g = got.clone();
    let config = ParamSets::from_annexb(codec, &units[0].0).unwrap().config_record(codec).unwrap();
    let mut d = LiveDecoder::start(codec, &config, (W as u32, H as u32), scale, Colour::FILM_DEFAULT, move |e| {
        if let Event::Frame(f) = e {
            g.lock().unwrap().push((f.k, f.to_camera().unwrap(), f.at));
        }
    })
    .unwrap();
    // by unit number: the unit, when it was fed
    let mut fed = Vec::new();
    for (i, (u, key)) in units.iter().enumerate() {
        let t = Instant::now();
        loop {
            match d.feed(u, *key) {
                Feed::Fed(k) => {
                    assert_eq!(k as usize, fed.len());
                    fed.push((i, t));
                }
                Feed::NoPicture(_) => {}
                // every unit goes in here: the test waits for the decoder
                Feed::Full => {
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
                Feed::Gone => panic!("the decoder is gone"),
            }
            break;
        }
        std::thread::sleep(gap);
    }
    let how = d.finish(|_| {});
    assert_eq!(how, "ffmpeg ended");
    let mut frames: Vec<Option<I420>> = vec![None; units.len()];
    let mut lat = Vec::new();
    for (k, f, at) in got.lock().unwrap().drain(..) {
        let (i, t) = fed[k as usize];
        lat.push(at.duration_since(t).as_secs_f64() * 1000.0);
        frames[i] = Some(f);
    }
    (frames, lat)
}

fn round_trip(codec: Codec, name: &str) {
    let dir = root(name);
    let units = encode(codec, 30);
    assert_eq!(units.len(), 30);
    let keys: Vec<usize> = units.iter().enumerate().filter(|(_, u)| u.1).map(|(i, _)| i).collect();
    assert_eq!(keys, [0, 10, 20], "a key frame every 10");
    let ts = times(units.len());
    let cap = capture(&dir, codec, &units, &ts);
    let sps = ParamSets::from_annexb(codec, &units[0].0).unwrap().sps.pop().unwrap();
    let info = annexb::sps_info(codec, &sps).expect("the SPS is read");
    assert_eq!((info.width, info.height, info.chroma_format_idc, info.bit_depth_luma), (W as u32, H as u32, 1, 8), "{info:?}");

    // the MP4's own times are the phone's: ts_ns / 1000, absolute
    let p = probe(&cap.join("video_0001.mp4")).unwrap();
    assert_eq!((p.w, p.h), (W, H));
    assert_eq!(p.pts_ns, ts.iter().map(|t| t / 1000 * 1000).collect::<Vec<_>>(), "absolute presentation times");

    let c = Capture::open(&cap).unwrap();
    let mut film = Film::new(&c);
    let (live, lat) = decode_live(codec, &units, None, Duration::from_millis(33));
    for (i, t) in ts.iter().enumerate() {
        let replayed = film.frame(*t, None).unwrap().unwrap_or_else(|| panic!("{name}: the film's frame {i}: {:?}", film.notes));
        assert!(live[i].as_ref() == Some(&replayed), "{name}: frame {i} decoded live is not the replay's");
    }
    assert!(film.notes.is_empty(), "{:?}", film.notes);
    // scaled down for the engine: the same filter both ways
    let small = (640, 480);
    let mut film = Film::new(&c);
    let (live_small, _) = decode_live(codec, &units, Some(small), Duration::ZERO);
    for (i, t) in ts.iter().enumerate().step_by(7) {
        let replayed = film.frame(*t, Some(small)).unwrap().expect("the film's frame");
        assert_eq!((replayed.w, replayed.h), small);
        assert!(live_small[i].as_ref() == Some(&replayed), "{name}: scaled frame {i} is not the replay's");
    }
    let mut sorted = lat.clone();
    sorted.sort_by(f64::total_cmp);
    eprintln!(
        "{name}: {} frames of {W}x{H}, fed 33 ms apart: from unit fed to frame out median {:.1} ms, p95 {:.1} ms, max {:.1} ms",
        lat.len(),
        sorted[sorted.len() / 2],
        sorted[sorted.len() * 95 / 100],
        sorted[sorted.len() - 1]
    );
    // no bound on these, which a loaded machine stretches: that no frame waits for the next unit is tested without a
    // clock (`no_frame_waits_for_the_next_unit`)
}

#[test]
fn h264_decoded_live_is_the_replays_film() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg and ffprobe with libx264 on the PATH");
        return;
    }
    round_trip(Codec::Avc, "h264");
}

#[test]
fn hevc_decoded_live_is_the_replays_film() {
    if !encoder_available("libx265") {
        eprintln!("SKIPPED: needs ffmpeg and ffprobe with libx265 on the PATH");
        return;
    }
    round_trip(Codec::Hevc, "hevc");
}

/// Each unit is fed only when the frame of the one before it is out, to two
/// decoders at once as two phones have: a frame waits for no later unit.
/// Without `-threads 1` for FFmpeg's `rawvideo` encoder it does, and the
/// first frame never comes (`decode.rs`).
fn no_frame_waits_for_the_next_unit(codec: Codec, name: &str) {
    let units = encode(codec, 20);
    let config = ParamSets::from_annexb(codec, &units[0].0).unwrap().config_record(codec).unwrap();
    std::thread::scope(|s| {
        for n in 0..2 {
            let (units, config) = (&units, &config);
            s.spawn(move || {
                let (tx, frames) = mpsc::channel();
                let mut d = LiveDecoder::start(codec, config, (W as u32, H as u32), None, Colour::FILM_DEFAULT, move |e| {
                    if let Event::Frame(f) = e {
                        let _ = tx.send(f.k);
                    }
                })
                .unwrap();
                for (i, (u, key)) in units.iter().enumerate() {
                    assert_eq!(d.feed(u, *key), Feed::Fed(i as u64));
                    // long enough for any machine: a frame that waits for a unit waits for ever
                    let k = frames.recv_timeout(Duration::from_secs(20));
                    assert_eq!(k, Ok(i as u64), "{name}, decoder {n}: the frame of unit {i} did not come by itself");
                }
                assert_eq!(d.finish(|_| {}), "ffmpeg ended");
            });
        }
    });
}

#[test]
fn no_h264_frame_waits_for_the_next_unit() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg with libx264 on the PATH");
        return;
    }
    no_frame_waits_for_the_next_unit(Codec::Avc, "h264");
}

#[test]
fn no_hevc_frame_waits_for_the_next_unit() {
    if !encoder_available("libx265") {
        eprintln!("SKIPPED: needs ffmpeg with libx265 on the PATH");
        return;
    }
    no_frame_waits_for_the_next_unit(Codec::Hevc, "hevc");
}

/// A unit that does not decode (here garbled after its slice header,
/// which a TCP stream never does) stops nothing: the units before it are
/// untouched, the decoder goes on, and no frame is given a unit that was not
/// fed. (What the decoder makes of the units after it, until the next key
/// frame, is its own: the replay's decoder gets the same units.)
#[test]
fn a_unit_that_does_not_decode_stops_nothing() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg with libx264 on the PATH");
        return;
    }
    let units = encode(Codec::Avc, 20);
    let (clean, _) = decode_live(Codec::Avc, &units, None, Duration::ZERO);
    assert!(clean.iter().all(Option::is_some));
    let mut bad = units.clone();
    let mut garbled = Vec::new();
    for n in annexb::nals(&bad[5].0) {
        garbled.extend_from_slice(&[0, 0, 0, 1, n[0]]);
        garbled.extend(std::iter::repeat_n(0xff, n.len() - 1));
    }
    bad[5].0 = garbled;
    let (frames, _) = decode_live(Codec::Avc, &bad, None, Duration::ZERO);
    assert_eq!(frames.len(), 20, "no frame for a unit that was not fed");
    assert!(frames[..5] == clean[..5], "the frames before it are untouched");
    let after = frames[6..].iter().filter(|f| f.is_some()).count();
    assert!(after >= 12, "the decoder went on: {after} frames of the 14 units after");
    assert!(frames[10..] == clean[10..], "from the next key frame on, each frame is its own unit's, as it should be");
}

/// Units that start no picture (one empty, an SEI alone, the second half
/// of a unit split in two) move no frame to another unit: the frames
/// before them and from the next key frame on are each their own unit's.
#[test]
fn units_that_start_no_picture_move_no_frame() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg with libx264 on the PATH");
        return;
    }
    // two slices a picture, so a unit can be cut between them
    let units = encode_with(Codec::Avc, 20, ":slices=2");
    let (clean, _) = decode_live(Codec::Avc, &units, None, Duration::ZERO);
    assert!(clean.iter().all(Option::is_some));
    let sei = annexb::nals(&units[0].0).into_iter().find(|n| Codec::Avc.nal_type(n) == 6).expect("x264's SEI").to_vec();
    let with_start = |nals: &[&[u8]]| -> Vec<u8> { nals.iter().flat_map(|n| [&[0, 0, 0, 1][..], n].concat()).collect() };
    // the units sent, and the clean unit each is
    let mut sent: Vec<(Vec<u8>, bool)> = Vec::new();
    let mut of: Vec<Option<usize>> = Vec::new();
    for (i, u) in units.iter().enumerate() {
        if i == 5 {
            let nals = annexb::nals(&u.0);
            let second = nals.iter().rposition(|n| matches!(Codec::Avc.nal_type(n), 1 | 5)).unwrap();
            sent.push((with_start(&nals[..second]), u.1));
            of.push(None);
            sent.push((with_start(&nals[second..]), false));
            of.push(None);
        } else {
            sent.push(u.clone());
            of.push(Some(i));
        }
        if i == 3 {
            sent.push((Vec::new(), false));
            of.push(None);
        }
        if i == 4 {
            sent.push((with_start(&[&sei]), false));
            of.push(None);
        }
    }
    let (frames, _) = decode_live(Codec::Avc, &sent, None, Duration::ZERO);
    for (k, i) in of.iter().enumerate() {
        match i {
            Some(i) if *i < 5 || *i >= 10 => assert!(frames[k] == clean[*i], "unit {i}: another unit's frame, or none"),
            Some(i) => assert!(frames[k].is_some(), "unit {i} gave no frame"),
            None => {}
        }
    }
}

/// A stream whose pictures change their size in the middle, and back: each
/// frame has its own unit's size and is the one its part of the stream gives
/// alone. (FFmpeg left to itself scales every later frame to the first one's
/// size, behind `showinfo`: the frames read were then pieces of others, and
/// the decoder stood still.)
#[test]
fn a_new_size_in_the_middle_moves_no_frame() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg with libx264 on the PATH");
        return;
    }
    let (large, small) = (encode(Codec::Avc, 10), encode_sized(Codec::Avc, 10, "", (W / 2, H / 2)));
    let alone = [&large, &small, &large].map(|u| decode_live(Codec::Avc, u, None, Duration::ZERO).0).concat();
    assert_eq!(alone.iter().map(|f| f.as_ref().map(|f| f.w)).collect::<Vec<_>>(), [[Some(W); 10], [Some(W / 2); 10], [Some(W); 10]].concat());
    let (frames, _) = decode_live(Codec::Avc, &[large.clone(), small, large].concat(), None, Duration::ZERO);
    for (k, (got, own)) in frames.iter().zip(&alone).enumerate() {
        assert!(got == own, "unit {k}: another unit's frame, or none");
    }
}

/// A clean stream, as a phone's encoder writes it (its parameter sets in
/// front of every key frame), fed at 30 frames a second, makes the decoder
/// report no error: the host asks the phone for a key frame for each one it
/// reports (`live.rs`), so one reported for nothing would have the phone's
/// encoder make a key frame a second more than its own all stream long.
#[test]
fn a_clean_stream_reports_no_error() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg with libx264 on the PATH");
        return;
    }
    let units = encode_with(Codec::Avc, 60, ":repeat-headers=1");
    let config = ParamSets::from_annexb(Codec::Avc, &units[0].0).unwrap().config_record(Codec::Avc).unwrap();
    let (frames, errors) = (Arc::new(Mutex::new(0usize)), Arc::new(Mutex::new(Vec::new())));
    let (f, e) = (frames.clone(), errors.clone());
    let mut d = LiveDecoder::start(Codec::Avc, &config, (W as u32, H as u32), None, Colour::FILM_DEFAULT, move |ev| match ev {
        Event::Frame(_) => *f.lock().unwrap() += 1,
        Event::Error(line) => e.lock().unwrap().push(line),
        Event::Ended(_) => {}
    })
    .unwrap();
    for (i, (u, key)) in units.iter().enumerate() {
        assert_eq!(d.feed(u, *key), Feed::Fed(i as u64));
        std::thread::sleep(Duration::from_millis(33));
    }
    assert_eq!(d.finish(|_| {}), "ffmpeg ended");
    assert_eq!(*frames.lock().unwrap(), units.len(), "a frame for every unit");
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{} errors reported for a clean stream, the first: {:?}", errors.len(), errors.first());
}

/// A warning is no error: a NAL unit with its forbidden bit set, which
/// FFmpeg skips with a warning ("Invalid NAL unit 0, skipping."), behind the
/// picture of a unit that decodes, is reported as nothing, so the host asks
/// for no key frame for it.
#[test]
fn a_warning_is_no_error() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg with libx264 on the PATH");
        return;
    }
    let mut units = encode(Codec::Avc, 20);
    for i in [3, 13] {
        units[i].0.extend_from_slice(&[0, 0, 0, 1, 0xff, 0xff, 0xff, 0xff]);
    }
    let config = ParamSets::from_annexb(Codec::Avc, &units[0].0).unwrap().config_record(Codec::Avc).unwrap();
    let (frames, errors) = (Arc::new(Mutex::new(0usize)), Arc::new(Mutex::new(Vec::new())));
    let (f, e) = (frames.clone(), errors.clone());
    let mut d = LiveDecoder::start(Codec::Avc, &config, (W as u32, H as u32), None, Colour::FILM_DEFAULT, move |ev| match ev {
        Event::Frame(_) => *f.lock().unwrap() += 1,
        Event::Error(line) => e.lock().unwrap().push(line),
        Event::Ended(_) => {}
    })
    .unwrap();
    for (i, (u, key)) in units.iter().enumerate() {
        assert_eq!(d.feed(u, *key), Feed::Fed(i as u64));
    }
    assert_eq!(d.finish(|_| {}), "ffmpeg ended");
    assert_eq!(*frames.lock().unwrap(), units.len(), "a frame for every unit");
    let errors = errors.lock().unwrap();
    assert!(errors.is_empty(), "{} errors reported for two NAL units skipped, the first: {:?}", errors.len(), errors.first());
}

/// A decoder behind the units takes no more until it has caught up, and
/// says so: what waits for it is bounded, and it goes on, from the next key
/// frame, as the host feeds it (`live.rs`). A unit after one it did not
/// take may need that one: given it, FFmpeg makes no frame of it. Here the
/// film comes ten times at once, so which units find room depends on how
/// fast the decoder takes them: on a loaded machine room came free in the
/// middle of a later repetition's group of pictures, whose key frame had
/// found none, and the test fed those units anyway: 29 to 31 frames for 32
/// units.
#[test]
fn a_decoder_behind_takes_no_more_and_goes_on() {
    if !encoder_available("libx264") {
        eprintln!("SKIPPED: needs ffmpeg with libx264 on the PATH");
        return;
    }
    let units = encode(Codec::Avc, 30);
    let config = ParamSets::from_annexb(Codec::Avc, &units[0].0).unwrap().config_record(Codec::Avc).unwrap();
    let frames = Arc::new(Mutex::new(0usize));
    let f = frames.clone();
    let mut d = LiveDecoder::start(Codec::Avc, &config, (W as u32, H as u32), None, Colour::FILM_DEFAULT, move |e| {
        if let Event::Frame(_) = e {
            *f.lock().unwrap() += 1;
        }
    })
    .unwrap();
    // ten times the film at once, no unit waited for; after one not taken, nothing until a key frame
    let mut full = 0;
    let mut fed = 0;
    let mut need_key = false;
    for _ in 0..10 {
        for (u, key) in &units {
            if need_key && !key {
                continue;
            }
            match d.feed(u, *key) {
                Feed::Fed(_) => {
                    fed += 1;
                    need_key = false;
                }
                Feed::Full => {
                    full += 1;
                    need_key = true;
                }
                other => panic!("{other:?}"),
            }
        }
    }
    assert!(full > 0, "the decoder was never behind: {fed} fed");
    assert_eq!(d.finish(|_| {}), "ffmpeg ended");
    assert_eq!(*frames.lock().unwrap(), fed, "a frame for every unit fed");
}
