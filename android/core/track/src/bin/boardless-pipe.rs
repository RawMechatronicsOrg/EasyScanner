//! The tracker for a program that feeds it by its standard input: for
//! `research/boardless/judge.py --tracker native`, which judges it on the
//! films the Python one is judged on.
//!
//! A line of JSON, then what it announces, in little-endian bytes:
//!
//! ```text
//! {"cam": {fx, fy, cx, cy, dist, width, height}, "opt": {…}, "gyro": {axes, late, bias, n} | null, "acc": {axes, lever, late, n} | null}
//!     gyro: n x 4 f64 (s; rad/s), acc: n x 4 f64 (s; mm/s2)
//! {"t", "readout", "board": {r, t, w, v} | null, "blocked": bool, "stripe": bool, "laser": n}
//!     the grey picture, and each mask announced: width x height bytes; the laser's points: n x 5 f64 (px; mm in the camera's frame)
//! ```
//!
//! Each picture is answered by a line of JSON.

use std::io::{BufRead, Read, Write};

use easyscanner_track::geom::{Camera, Motion};
use easyscanner_track::gyro::Gyro;
use easyscanner_track::image::{Grey, Mask};
use easyscanner_track::inertia::{Accelerometer, Inertia};
use easyscanner_track::tracker::{Frame, Lit, Options, Tracker};
use scan_algo::geom::{Intrinsics, M3, Pose, V3};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Head {
    cam: Cam,
    #[serde(default)]
    opt: Options,
    gyro: Option<GyroHead>,
    acc: Option<AccHead>,
}

#[derive(Deserialize)]
struct Cam {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    dist: [f64; 5],
    width: usize,
    height: usize,
}

#[derive(Deserialize)]
struct GyroHead {
    axes: M3,
    late: f64,
    bias: V3,
    n: usize,
}

#[derive(Deserialize)]
struct AccHead {
    axes: M3,
    lever: V3,
    late: f64,
    n: usize,
}

#[derive(Deserialize)]
struct Shown {
    t: f64,
    readout: f64,
    board: Option<Board>,
    blocked: bool,
    stripe: bool,
    #[serde(default)]
    laser: usize,
}

#[derive(Deserialize)]
struct Board {
    r: M3,
    t: V3,
    w: V3,
    v: V3,
}

fn bytes(from: &mut impl Read, n: usize) -> std::io::Result<Vec<u8>> {
    let mut b = vec![0; n];
    from.read_exact(&mut b)?;
    Ok(b)
}

fn samples(from: &mut impl Read, n: usize) -> std::io::Result<Vec<[f64; 4]>> {
    let b = bytes(from, 32 * n)?;
    let v: Vec<f64> = b.as_chunks().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
    Ok(v.as_chunks().0.to_vec())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut from = std::io::BufReader::with_capacity(1 << 20, std::io::stdin().lock());
    let mut to = std::io::stdout().lock();
    let mut line = String::new();
    from.read_line(&mut line)?;
    let h: Head = serde_json::from_str(&line)?;
    let (w, hgt) = (h.cam.width, h.cam.height);
    let k = Intrinsics { fx: h.cam.fx, fy: h.cam.fy, cx: h.cam.cx, cy: h.cam.cy, dist: h.cam.dist, width: w as f64, height: hgt as f64 };
    // a recording's samples are all there before its pictures
    let (mut gyro, mut acc) = (None, None);
    if let Some(g) = h.gyro {
        let mut o = Gyro::new(g.axes, g.late, g.bias);
        samples(&mut from, g.n)?.iter().for_each(|s| o.push(s[0], [s[1], s[2], s[3]]));
        gyro = Some(o);
    }
    if let Some(a) = h.acc {
        let mut o = Accelerometer::new(a.axes, a.lever, a.late);
        samples(&mut from, a.n)?.iter().for_each(|s| o.push(s[0], [s[1], s[2], s[3]]));
        acc = Some(o);
    }
    let mut tracker = Tracker::new(Camera::new(&k, w, hgt), gyro, acc.map(Inertia::new), h.opt);
    loop {
        line.clear();
        if from.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let s: Shown = serde_json::from_str(&line)?;
        let grey = Grey { w, h: hgt, px: bytes(&mut from, w * hgt)? };
        let mut mask = |there: bool| -> std::io::Result<Option<Mask>> { there.then(|| bytes(&mut from, w * hgt)).transpose().map(|b| b.map(|b| Mask::of(w, hgt, &b))) };
        let (blocked, stripe) = (mask(s.blocked)?, mask(s.stripe)?);
        let laser = bytes(&mut from, 40 * s.laser)?;
        let laser: Vec<f64> = laser.as_chunks().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
        let laser = laser.as_chunks::<5>().0.iter().map(|l| Lit { px: [l[0], l[1]], x: [l[2], l[3], l[4]] }).collect();
        let board = s.board.map(|b| (Pose { r: b.r, t: b.t }, Motion { w: b.w, v: b.v, readout: s.readout }));
        let o = tracker.step(Frame { t: s.t, readout: s.readout, grey, stripe, laser }, board, blocked.as_ref());
        let pose = |p: Option<Pose>| p.map(|p| json!({"r": p.r, "t": p.t}));
        let (points, known, kept) = tracker.size();
        let said = json!({
            "pose": pose(o.pose), "believed": pose(tracker.believed()), "how": o.how, "points": o.points, "rms": o.rms, "ms": o.ms, "sure_mm": o.sure_mm,
            "expected_px": o.expected_px, "looked": o.looked, "found": o.found, "wide": o.wide, "kept": o.kept, "size": [points, known, kept],
            "part": o.part, "joined": o.joined.iter().map(|j| json!({"part": j.part, "by": pose(Some(j.by))})).collect::<Vec<_>>(),
        });
        serde_json::to_writer(&mut to, &said)?;
        to.write_all(b"\n")?;
        to.flush()?;
    }
}
