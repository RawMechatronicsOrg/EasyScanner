//! Minutes of scanning on a mount that is as it was calibrated, or is not.

use super::*;
use crate::rig::scene::{Bench, Layout, Part, Rand, Sweep, TARGET};
use crate::rig::{A, B};
use crate::stereo::Stereo;
use rayon::prelude::*;
use scan_algo::geom::{V3, add, mat_vec, rodrigues, scale, sub};

/// Flashes a second that are looked at here: a scan has more, and they say the same.
const RATE: usize = 4;

/// How a mount is off its calibration from some time on.
#[derive(Clone, Copy)]
struct Knock {
    turn: V3,
    by: V3,
    laser: (V3, V3),
    at_s: f64,
}

const NONE: Knock = Knock { turn: [0.0; 3], by: [0.0; 3], laser: ([0.0; 3], [0.0; 3]), at_s: 0.0 };

/// Scans for `secs`, the calibration being off by what it says it may be; the first warning and when it came, and what was found last.
fn scan(seed: u64, bench: &Bench, k: &Knock, secs: usize) -> (Option<(f64, String)>, Option<Found>) {
    let mut r = Rand::new(seed);
    // what was calibrated is not quite what is there
    let turn = 0.01f64.to_radians();
    // … the plane where the phones scan better than elsewhere
    let (w, from) = (r.vec(turn), sub(bench.light, bench.cross));
    let by = add(sub(mat_vec(&rodrigues(w), from), from), scale(bench.plane.0, 0.025 * r.gauss()));
    let there = bench.clone().b_moved(r.vec(turn), r.vec(0.05)).laser_moved(w, by);
    let after = there.clone().b_moved(k.turn, k.by).laser_moved(k.laser.0, k.laser.1);
    let (rig, plane) = (bench.rig(), bench.plane);
    let s = Stereo::new(&rig, [&bench.k[A], &bench.k[B]]).unwrap();
    let mut w = Watch::new(&rig);
    let mut first = None;
    let mut sweep = Sweep::new(bench, &mut r, 0.0, 40.0);
    for i in 0..secs * RATE {
        let t = i as f64 / RATE as f64;
        if i % (5 * RATE) == 0 {
            let side = r.within(0.0, 360.0);
            sweep = Sweep::new(bench, &mut r, side, 40.0);
        }
        let there = if t >= k.at_s { &after } else { &there };
        let [a, b] = there.flash(&sweep.pose(t % 5.0 - 2.5), &mut r).map(|l| l.line.iter().map(|p| p.0.map(|v| v as f32)).collect::<Vec<_>>());
        let ns = (t * 1e9) as i64;
        w.line(ns, &s.line(&a, &b, plane));
        w.look(ns);
        if let Some(s) = w.said().pop() {
            first.get_or_insert((t, s));
        }
    }
    (first, w.found)
}

fn many<T: Send>(n: u64, f: impl Fn(u64) -> T + Send + Sync) -> Vec<T> {
    (0..n).into_par_iter().map(f).collect()
}

const RUNS: u64 = 6;

#[test]
fn a_mount_that_holds_is_not_doubted() {
    for (name, gloss) in [("matt", 0.0), ("shiny, the line up to 1 px off", 0.5), ("a mirror, the line up to 3 px off", 1.5)] {
        let bench = Bench { gloss_px: gloss, ..Bench::new(Layout::Upright, Part::Mixed) };
        let v = many(RUNS, |seed| scan(seed, &bench, &NONE, 130));
        let warned = v.iter().filter(|v| v.0.is_some()).count();
        // where hardly a flash agrees with itself nothing is found at all
        let found: Vec<Found> = v.iter().filter_map(|v| v.1).collect();
        let mut off: Vec<f64> = found.iter().map(|f| f.scan_mm).collect();
        let limit = median(&mut found.iter().map(|f| f.limit_mm).collect::<Vec<_>>());
        let changed = found.iter().filter_map(|f| f.changed).fold(0.0f64, |a, c| a.max(c.0));
        eprintln!("{name}: {warned} of {RUNS} scans of 130 s doubted; {} told anything, {:.2} mm off at the median, {:.2} at most, the limit {limit:.2}; {changed:.2} at most more than in the first minute", found.len(), median(&mut off), off.iter().fold(0.0f64, |a, b| a.max(*b)));
        assert_eq!(warned, 0, "{:?}", v.iter().find_map(|v| v.0.clone()));
        assert!(gloss > 0.0 || found.len() as u64 == RUNS);
    }
}

#[test]
fn a_mount_that_moved_is_told_of_once() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    // 180 mm apart along y, looking 12 deg to each other: x is along the line, y along the mount
    for (name, k) in [
        ("b turned in by 0.1 deg", Knock { turn: [0.1f64.to_radians(), 0.0, 0.0], ..NONE }),
        ("b 0.8 mm nearer to a", Knock { by: [0.0, 0.8, 0.0], ..NONE }),
        ("the laser turned by 0.1 deg", Knock { laser: ([0.1f64.to_radians(), 0.0, 0.0], [0.0; 3]), ..NONE }),
        ("b turned about where it looks by 0.4 deg", Knock { turn: [0.0, 0.0, 0.4f64.to_radians()], ..NONE }),
    ] {
        let v = many(RUNS, |seed| scan(100 + seed, &bench, &k, 60));
        let mut when: Vec<f64> = v.iter().filter_map(|v| v.0.as_ref().map(|w| w.0)).collect();
        let mut off: Vec<f64> = v.iter().map(|v| v.1.unwrap().scan_mm).collect();
        eprintln!("{name}: told in {} of {RUNS}, after {:.0} s; the scan {:.2} mm off, the limit {:.2}", when.len(), median(&mut when), median(&mut off), v[0].1.unwrap().limit_mm);
        assert!(when.len() as u64 == RUNS, "{name}");
        let said = &v[0].0.as_ref().unwrap().1;
        assert!(said.starts_with("The phones or the laser have moved on the mount since the calibration: the scan is ") && said.ends_with(" mm off. Calibrate again."), "{said}");
    }
    // knocked in the middle of it
    let k = Knock { turn: [0.15f64.to_radians(), 0.0, 0.0], at_s: 60.0, ..NONE };
    let v = many(RUNS, |seed| scan(200 + seed, &bench, &k, 120));
    let mut when: Vec<f64> = v.iter().map(|v| v.0.as_ref().expect("told").0 - 60.0).collect();
    eprintln!("knocked by 0.15 deg after a minute: told {:.0} s later at the median, {:.0} at most", median(&mut when), when.iter().fold(0.0f64, |a, b| a.max(*b)));
    assert!(when.iter().all(|w| (0.0..60.0).contains(w)));
    // by less than a calibration may be off: only the change tells
    let k = Knock { turn: [0.025f64.to_radians(), 0.0, 0.0], at_s: 65.0, ..NONE };
    let v = many(RUNS, |seed| scan(300 + seed, &bench, &k, 130));
    let mut when: Vec<f64> = v.iter().map(|v| v.0.as_ref().expect("told").0 - 65.0).collect();
    eprintln!("knocked by 0.025 deg: told {:.0} s later at the median, {:.2} mm more than in the first minute", median(&mut when), median(&mut v.iter().map(|v| v.1.unwrap().changed.unwrap().0).collect::<Vec<_>>()));
    let during = v.iter().filter(|v| v.0.as_ref().unwrap().1.contains(" during this scan: the scan is ")).count() as u64;
    assert!(when.iter().all(|w| (0.0..60.0).contains(w)) && during > RUNS / 2, "{during} {:?}", v[0].0);
}

/// What the line cannot tell apart, and what it hardly sees: each move of b against the three moves of the plane.
#[test]
fn the_line_alone_does_not_tell_the_phones_from_the_laser() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let s = Stereo::new(&bench.rig(), [&bench.k[A], &bench.k[B]]).unwrap();
    let mut r = Rand::new(1);
    let mut pieces = Vec::new();
    for i in 0..60 {
        let rig = bench.looking(add(TARGET, r.vec(25.0)), 6.0 * i as f64, r.within(45.0, 75.0), 0.0);
        let [a, b] = bench.flash(&rig, &mut r).map(|l| l.line.iter().map(|p| p.0.map(|v| v as f32)).collect::<Vec<_>>());
        pieces.extend(s.line(&a, &b, bench.plane).pieces);
    }
    let rows: Vec<[f64; 3]> = pieces.iter().map(|p| p.plane).collect();
    let mut left = Vec::new();
    for (i, name) in ["turned about the line", "turned about the mount", "turned about where it looks", "moved along the line", "moved along the mount", "moved ahead"].iter().enumerate() {
        // a tenth of a deg, or a millimetre
        let of = if i < 3 { 0.1f64.to_radians() } else { 1.0 };
        let v: Vec<f64> = pieces.iter().map(|p| of * p.mount[i]).collect();
        let (x, _) = settle(&rows, &v, &vec![1.0; v.len()], [1e-3; 3]);
        let rms = |f: &dyn Fn(usize) -> f64| ((0..v.len()).map(|k| f(k).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        let (all, rest) = (rms(&|k| v[k]), rms(&|k| v[k] - dot(&rows[k], &x)));
        eprintln!("b {name}: the line {all:.3} mm off the plane, {rest:.3} of it no move of the plane would do");
        left.push((all, rest));
    }
    // in towards a, nearer to it and about where it looks: seen well, and taken for the plane's
    for i in [0, 2, 4] {
        assert!(left[i].0 > 0.05 && left[i].1 < 0.12 * left[i].0, "{i} {:?}", left[i]);
    }
}

/// The corners tell a turn of b, and that it did not turn.
#[test]
fn corners_tell_whether_it_was_the_phones() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let s = Stereo::new(&bench.rig(), [&bench.k[A], &bench.k[B]]).unwrap();
    let minute = |seed: u64, there: &Bench, line: bool| {
        let mut r = Rand::new(seed);
        let mut w = Watch::new(&bench.rig());
        let mut said = Vec::new();
        for i in 0..100 {
            let t = i as i64 * 600_000_000;
            let rig = bench.looking(add(TARGET, r.vec(20.0)), 37.0 * i as f64, r.within(45.0, 75.0), r.within(-10.0, 10.0));
            let mut d = Vec::new();
            while d.len() < 60 {
                let x = [r.within(0.0, 288.0), r.within(0.0, 288.0), r.within(-45.0, 0.0)];
                let at = [A, B].map(|e| there.pixel(e, there.eye_of(e, &rig).to_cam(x)));
                let [Some(p), Some(q)] = at else { continue };
                // its own noise, and the lens's error, the same at one place of the picture
                let lens = |a: f64, b: f64| 0.2 * (a / 170.0 + 1.0).sin() * (b / 130.0).cos();
                let q = [q[0] + 0.1 * r.gauss() + lens(q[0], q[1]), q[1] + 0.1 * r.gauss() + lens(q[1], q[0])];
                d.extend(s.met(p, q));
            }
            w.corners(t, &d);
            if line {
                let [a, b] = there.flash(&rig, &mut r).map(|l| l.line.iter().map(|p| p.0.map(|v| v as f32)).collect::<Vec<_>>());
                w.line(t, &s.line(&a, &b, bench.plane));
            }
            w.look(t);
            said.extend(w.said());
        }
        (said, w.found.unwrap().turned.unwrap())
    };
    let (said, (deg, sure)) = minute(1, &bench, true);
    eprintln!("as it was: {deg:.3?} deg");
    assert!(said.is_empty() && !sure);
    // each way by 0.12 deg, found with nothing but the corners
    for axis in 0..3 {
        let mut turn = [0.0; 3];
        turn[axis] = 0.12f64.to_radians();
        let (said, (deg, sure)) = minute(2 + axis as u64, &bench.clone().b_moved(turn, [0.0; 3]), false);
        eprintln!("b turned by 0.12 deg about {}: {deg:.3?} deg, {sure}", ["x", "y", "z"][axis]);
        assert!((deg[axis] - 0.12).abs() < 0.05, "{deg:?}");
        assert!(!sure || said.len() == 1 && said[0].starts_with("The phones have turned against each other"), "{said:?}");
        assert!(sure || axis == 0, "{axis}");
    }
    // the laser moved: the line is off, and the corners say it was not the phones
    let (said, _) = minute(9, &bench.clone().laser_moved([0.0025, 0.0, 0.0], [0.0; 3]), true);
    assert!(said.len() == 1 && said[0].starts_with("The laser or the distance between the phones is not"), "{said:?}");
}

#[test]
fn a_warning_is_taken_back_when_it_is_over_and_a_new_clock_begins_anew() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut w = Watch::new(&bench.rig());
    let line = |off: f64| {
        let p = |v: f64| LinePiece { points: 100, off_mm: off, spread_mm: 0.05, gain: 4.0, plane: [1.0, v, -v], mount: [0.0; 6] };
        Line { points: 300, off_mm: off, scan_mm: 4.0 * off, depths: None, pieces: vec![p(-0.5), p(0.0), p(0.5)] }
    };
    let s = |t: f64| (t * 1e9) as i64;
    let run = |w: &mut Watch, from: usize, to: usize, off: f64| (from..to).for_each(|i| (w.line(s(i as f64 * 0.2), &line(off)), w.look(s(i as f64 * 0.2))).1);
    assert_eq!(w.status()["state"], "unknown");
    run(&mut w, 0, 400, 0.0);
    assert!(w.status()["state"] == "holds" && w.said().is_empty());
    run(&mut w, 400, 800, 0.3);
    assert_eq!((w.status()["state"].as_str(), w.said().len()), (Some("moved"), 1));
    assert!(w.why().unwrap().contains("1.2 mm off"), "{:?}", w.why());
    // it stays so, is not said again, and holds a while after the line is right again
    run(&mut w, 800, 900, 0.3);
    run(&mut w, 900, 950, 0.0);
    assert!(w.status()["state"] == "moved" && w.said().is_empty());
    run(&mut w, 950, 1400, 0.0);
    assert!(w.status()["state"] == "holds" && w.why().is_none());
    // the clock went back
    run(&mut w, 0, 3, 0.3);
    assert_eq!(w.status()["state"], "unknown");
    // a line nobody agrees on says nothing
    w.line(s(1e3), &Line::default());
    assert_eq!(w.flashes.len(), 3);
}
