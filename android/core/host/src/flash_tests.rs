//! The flash regulated in a simulated world: the phone, the board and the way
//! between them are those of [`crate::strobe`]'s tests, the scene is made of
//! things of their own brightness at their own distances.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use easyscanner_engine::FrameMeta;
use easyscanner_stream::clock::Exchange;

use super::*;
use crate::strobe::tests::World;
use crate::strobe::{Core, Options, Pulse, Reply, Shutter, Train};

/// Below this level, with black at 16, a video keeps little of a colour.
const POOR: u8 = 50;
/// The places of a picture that are looked at.
const PLACES: usize = 600;
/// A white wall at 300 mm is at 150 of 255 with a flash of 300 us: what the guide's ISO makes of it.
const WHITE: (f64, f64, f64, f64) = (0.85, 300.0, 300.0, 150.0);

/// Some of the picture: its share, how much of the light it gives back, and how far behind the nearest thing it is, mm.
#[derive(Clone, Copy)]
struct Thing(f64, f64, f64);

/// What the phone looks at, by the time since the first frame, s: how far off the nearest thing is, mm, and how fast the picture
/// goes, px/s of a frame 1280 wide.
#[derive(Clone)]
struct Scene {
    name: &'static str,
    things: Vec<Thing>,
    far: fn(f64) -> f64,
    speed: fn(f64) -> f64,
    /// From here on it is counted, s, …
    from: f64,
    /// … with no frame at all from the first to the second time of every four seconds, and one of so many lost.
    gap: (f64, f64),
    loses: f64,
    /// The board's answer takes so much longer, ms, one time in three.
    late_ms: f64,
    /// A lamp gives so much of the light that makes a place white.
    lamp: fn(f64) -> f64,
    /// The tracker is lost from the first to the second of these times, s.
    lost: (f64, f64),
}

impl Default for Scene {
    fn default() -> Scene {
        Scene { name: "", things: vec![Thing(1.0, 0.5, 0.0)], far: |_| 300.0, speed: |t| 150.0 + 100.0 * (t * 2.0).sin(), from: 10.0, gap: (0.0, 0.0), loses: 0.03, late_ms: 0.0, lamp: |_| 0.0, lost: (0.0, 0.0) }
    }
}

/// The levels of the picture's places at `t`, lit for `us`, as a Galaxy A23's film has them: black at 16 and white at 235, though it
/// is marked full range.
fn levels(s: &Scene, t: f64, us: f64) -> Vec<u8> {
    let white = WHITE.0 * WHITE.2 / WHITE.1.powi(2);
    // another curve than the regulator thinks, a bit of the room, and each thing with darker and brighter places
    let full = ((WHITE.3 - 16.0) / 219.0f64).powf(2.0) / white;
    let mut all = Vec::with_capacity(PLACES);
    for Thing(share, albedo, behind) in &s.things {
        let far = (s.far)(t) + behind;
        for k in 0..(share * PLACES as f64).round() as usize {
            let texture = 1.0 + 0.35 * (k as f64 * 2.4).sin();
            let light = full * albedo * texture * us / far.powi(2) + 0.0004 + albedo * texture * (s.lamp)(t);
            all.push((16.0 + 219.0 * light.min(1.0).sqrt()).round() as u8);
        }
    }
    all
}

fn seen(all: &[u8]) -> Levels {
    let mut l = Levels { of: [0; 256], n: all.len() as u32 };
    all.iter().for_each(|v| l.of[*v as usize] += 1);
    l
}

enum Event {
    Arrives(i64),
    Decoded(i64, u32),
    Followed(i64),
    Exchanges,
    Poll,
    Taken(Train),
    Answered(Train, Reply),
}

/// A frame as it came out: its time, s, what it was told of its flash, and what lit it, us.
struct Shot {
    t: f64,
    told: Option<u32>,
    /// The room lit it, and it is no dark one.
    by_room: bool,
    us: f64,
}

struct Run {
    shots: Vec<Shot>,
    trains: usize,
    seconds: f64,
    /// What the core had to tell, and when, s.
    said: Vec<(f64, Value)>,
}

fn play(s: &Scene, o: &Options, seconds: f64, seed: u64) -> Run {
    let mut w = World { random: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, shutter: Shutter { exposure_ns: 33_000_000, skew_ns: 29_650_000 }, flash: 200.0, ..World::new() };
    let mut c = Core::lit(o, 2500);
    let begin = w.frame_ns(0);
    let end = begin + (seconds * 1e9) as i64;
    let since = |ns: i64| (ns - begin) as f64 * 1e-9;
    let mut events: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    let mut store: Vec<Option<Event>> = Vec::new();
    let put = |events: &mut BinaryHeap<Reverse<(i64, usize)>>, store: &mut Vec<Option<Event>>, ns: i64, e: Event| {
        store.push(Some(e));
        events.push(Reverse((ns, store.len() - 1)));
    };
    for n in 0..(seconds * 1e9 / w.period_ns) as i64 {
        let t = since(w.frame_ns(n));
        let gone = t > s.from && (s.gap.0..s.gap.1).contains(&(t % 4.0));
        let lost = w.uniform() < s.loses;
        let on_its_way = 15_000_000 + (25e6 * w.uniform()) as i64;
        if !gone && !lost {
            put(&mut events, &mut store, w.frame_ns(n) + 62_650_000 + on_its_way, Event::Arrives(n));
        }
    }
    let mut t = begin + 950_000_000;
    while t < end {
        put(&mut events, &mut store, t, Event::Exchanges);
        t += 1_000_000_000;
    }
    put(&mut events, &mut store, begin, Event::Poll);
    let (mut shots, mut trains, mut said) = (Vec::new(), 0, Vec::new());
    let meta = FrameMeta { exposure_ns: Some(w.shutter.exposure_ns), skew_ns: Some(w.shutter.skew_ns), duration_ns: Some(33_333_333), ..FrameMeta::default() };
    while let Some(Reverse((now, i))) = events.pop() {
        if now > end {
            break;
        }
        match store[i].take().expect("once") {
            Event::Arrives(n) => {
                c.frame(w.frame_ns(n), &meta);
                put(&mut events, &mut store, now + 12_000_000, Event::Decoded(n, 0));
            }
            Event::Decoded(n, waited) => {
                let ts = w.frame_ns(n);
                if c.waits(ts) && waited < 25 {
                    put(&mut events, &mut store, now + 2_000_000, Event::Decoded(n, waited + 1));
                    continue;
                }
                if c.wants(ts) {
                    let p = w.picture(ts, 720);
                    c.picture(ts, &p);
                }
                let mut m = meta;
                c.light(ts, &mut m);
                // what lit it, by the board: all of it within the time every row is open
                let (from, to) = (ts as f64 + w.shutter.skew_ns as f64, ts as f64 + w.shutter.exposure_ns as f64);
                let lit: Vec<(f64, f64)> = w.pulses('a', ts).into_iter().filter(|(m, us)| m + us / 2.0 > ts as f64 && m - us / 2.0 < to + w.shutter.skew_ns as f64).collect();
                let us = lit.iter().map(|l| l.1 / 1000.0).sum::<f64>();
                if let Some(ns) = m.flash_ns {
                    let [(middle, wide)] = lit[..] else { panic!("{}: {} flashes in the frame at {:.3} s, told of {ns} ns", s.name, lit.len(), since(ts)) };
                    assert_eq!((wide.round() as i64, m.laser), (ns, Some(true)), "{}: at {:.3} s", s.name, since(ts));
                    assert!(middle - wide / 2.0 >= from && middle + wide / 2.0 <= to, "{}: at {:.3} s it is not in every row", s.name, since(ts));
                    c.shows(ts, &mut m, &seen(&levels(s, since(ts), us)));
                }
                shots.push(Shot { t: since(ts), told: m.flash_ns.filter(|ns| *ns > 0).map(|ns| (ns / 1000) as u32), by_room: (m.flash_at_ns, m.flash_ns) == (None, Some(0)), us });
                let takes = 25_000_000 + (30e6 * w.uniform()) as i64;
                put(&mut events, &mut store, now + takes, Event::Followed(n));
            }
            Event::Followed(n) => {
                // the middle of what is seen, and not exactly
                let ts = w.frame_ns(n);
                if (s.lost.0..s.lost.1).contains(&since(ts)) {
                    c.light.seen(ts, None, None, 1280);
                    continue;
                }
                let mut behind: Vec<(f64, f64)> = s.things.iter().map(|t| (t.2, t.0)).collect();
                behind.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut all = 0.0;
                let middle = behind.iter().find(|b| {
                    all += b.1;
                    all >= 0.5
                });
                let far = ((s.far)(since(ts)) + middle.unwrap().0) * (1.0 + 0.02 * (w.uniform() - 0.5));
                c.light.seen(ts, Some(far), Some((s.speed)(since(ts)) * (1.0 + 0.2 * (w.uniform() - 0.5))), 1280);
            }
            Event::Exchanges => {
                let xs: Vec<Exchange> = (0..10).map(|k| w.exchange(now - 940_000_000 + 90_000_000 * k)).collect();
                c.exchanged(&xs);
            }
            Event::Poll => {
                said.extend(c.said().into_iter().map(|x| (since(now), x.1)));
                match c.next() {
                    Some(t) => put(&mut events, &mut store, now + 1_000_000 + (12e6 * w.uniform()) as i64, Event::Taken(t)),
                    None => put(&mut events, &mut store, now + 30_000_000, Event::Poll),
                }
            }
            Event::Taken(t) => {
                let r = w.run(t.clone(), now);
                trains += 1;
                let late = if w.uniform() < 0.33 { s.late_ms * 1e6 * (0.3 + 0.7 * w.uniform()) } else { 0.0 };
                put(&mut events, &mut store, now + 1_000_000 + (12e6 * w.uniform() + late) as i64, Event::Answered(t, r));
            }
            Event::Answered(t, r) => {
                c.posted(&t, &r);
                put(&mut events, &mut store, now + 30_000_000, Event::Poll);
            }
        }
    }
    shots.sort_by(|a, b| a.t.total_cmp(&b.t));
    Run { shots, trains, seconds, said }
}

/// What came of a run, in shares.
#[derive(Default, Debug)]
struct Sum {
    /// Frames with more than 2 % of the picture burnt out.
    burnt_frames: f64,
    /// Of the picture, on the average: burnt out, and nearly black.
    burnt: f64,
    dark: f64,
    /// Of the picture, what neither this frame nor the one before shows well: burnt out in both, or below `POOR`.
    unseen: f64,
    /// Frames told of no flash.
    doubt: f64,
    trains_s: f64,
    /// The mean flash of the shorter and of the longer frames of two neighbours, us; the worst smear, px of 1280.
    us: [f64; 2],
    blur: f64,
}

fn sum(s: &Scene, r: &Run) -> Sum {
    let of: Vec<&Shot> = r.shots.iter().filter(|x| x.t >= s.from).collect();
    let mut a = Sum { trains_s: r.trains as f64 / r.seconds, ..Sum::default() };
    let mut before: Option<Vec<u8>> = None;
    let (mut pairs, n) = (0.0, of.len() as f64);
    for (k, x) in of.iter().enumerate() {
        let all = levels(s, x.t, x.us);
        let l = seen(&all);
        a.burnt_frames += f64::from(l.burnt() > 0.02) / n;
        a.burnt += l.burnt() / n;
        a.dark += l.dark() / n;
        a.doubt += f64::from(x.told.is_none()) / n;
        a.blur = a.blur.max((s.speed)(x.t) * x.us * 1e-6);
        if let Some(b) = &before
            && x.t - of[k - 1].t < 0.05
        {
            let bad = |v: u8| !(POOR..BURNT).contains(&v);
            a.unseen += all.iter().zip(b).filter(|(p, q)| bad(**p) && bad(**q)).count() as f64 / all.len() as f64;
            a.us[0] += x.us.min(of[k - 1].us);
            a.us[1] += x.us.max(of[k - 1].us);
            pairs += 1.0;
        }
        before = Some(all);
    }
    (a.unseen, a.us) = (a.unseen / pairs, a.us.map(|v| v / pairs));
    a
}

/// `a=<us>` with the laser beside it in every frame.
fn options(us: u32, auto: bool, two: Option<f64>) -> Options {
    Options::new("").with(vec![Pulse::parse(&format!("a={us}")).unwrap(), Pulse::parse("d=2500").unwrap()], auto, two).unwrap()
}

fn ways() -> [(&'static str, Options); 6] {
    [
        ("fixed 1500", options(1500, false, None)),
        ("fixed 300", options(300, false, None)),
        ("fixed 300|1200", options(300, false, Some(4.0))),
        ("auto", options(300, true, None)),
        ("auto, two", options(300, true, Some(4.0))),
        ("auto from 1500", options(1500, true, None)),
    ]
}

/// To and fro between 700 and 200 mm, half a second for the way there: at the worst a metre and a half a second.
fn approach(t: f64) -> f64 {
    let p = (t - 10.0).rem_euclid(4.0);
    let near = if p < 1.0 { 0.0 } else if p < 1.5 { (1.0 - ((p - 1.0) * 2.0 * std::f64::consts::PI).cos()) / 2.0 } else if p < 2.5 { 1.0 } else { (1.0 + ((p - 2.5) / 1.5 * std::f64::consts::PI).cos()) / 2.0 };
    700.0 - 500.0 * near
}

fn scenes() -> Vec<Scene> {
    let table = vec![Thing(0.35, 0.8, 60.0), Thing(0.4, 0.4, 30.0), Thing(0.25, 0.12, 0.0)];
    let coming = Scene { things: table.clone(), far: approach, ..Scene::default() };
    vec![
        Scene { name: "near, 180 mm", things: table.clone(), far: |t| 180.0 + 15.0 * (t * 1.3).sin(), ..Scene::default() },
        Scene { name: "far, 900 mm", things: table, far: |t| 900.0 + 60.0 * (t * 0.7).sin(), ..Scene::default() },
        Scene { name: "a white cup before a dark room", things: vec![Thing(0.15, 0.85, 0.0), Thing(0.85, 0.3, 500.0)], far: |t| 250.0 + 20.0 * (t * 1.1).sin(), ..Scene::default() },
        Scene { name: "a quick approach", ..coming.clone() },
        Scene { name: "the same, frames lost", loses: 0.3, gap: (0.4, 1.1), ..coming.clone() },
        Scene { name: "the same, a late network", late_ms: 400.0, ..coming },
    ]
}

/// The numbers of strobe/README.md, "The flash finds its own length". Each frame told of a flash has exactly that one, in every row, whatever is asked for
/// on the way: [`play`] asserts that.
#[test]
fn fixed_regulated_and_two_flashes_in_six_scenes() {
    let mut table = String::new();
    for s in scenes() {
        table += &format!("\n{}\n  {:16} {:>8} {:>7} {:>6} {:>7} {:>7} {:>9} {:>14} {:>6}\n", s.name, "", ">2% burnt", "burnt", "dark", "unseen", "doubt", "trains/s", "us", "px");
        let mut all = Vec::new();
        for (name, o) in ways() {
            let a = sum(&s, &play(&s, &o, 50.0, 7));
            table += &format!(
                "  {name:16} {:8.0}% {:6.1}% {:5.1}% {:6.1}% {:6.1}% {:9.1} {:6.0} {:6.0} {:7.2}\n",
                100.0 * a.burnt_frames,
                100.0 * a.burnt,
                100.0 * a.dark,
                100.0 * a.unseen,
                100.0 * a.doubt,
                a.trains_s,
                a.us[0],
                a.us[1],
                a.blur
            );
            all.push(a);
        }
        let [long, short, _, auto, two, _] = &all[..] else { unreachable!() };
        assert!(auto.burnt < 0.03 && auto.burnt <= long.burnt && auto.unseen <= long.unseen.max(short.unseen).max(0.9), "{table}");
        assert!(two.unseen <= auto.unseen + 0.01 && two.unseen < 0.12, "{table}");
        assert!(all.iter().all(|a| a.blur < 1.3), "{table}");
        // a frame that comes while the board has not answered waits for that, but not for long
        let more = if s.late_ms > 0.0 { 0.2 } else { 0.02 };
        assert!(auto.doubt < short.doubt + more && two.doubt < short.doubt + more, "{table}");
    }
    eprintln!("{table}");
}

/// How long it takes from a flash far too long or too short: until no more than 2 % of the picture is burnt out and the brightest
/// places are bright, and stays so for a second. From the first flash that is told of on.
#[test]
fn it_settles_within_a_second_from_too_long_and_within_three_from_too_short() {
    for (name, first, mm, within) in [("eight times too long", 2400, 300.0, 1.0), ("eight times too short", 100, 550.0, 4.0)] {
        for two in [None, Some(4.0)] {
            let mut worst = 0.0f64;
            for seed in 1..=10 {
                let far: fn(f64) -> f64 = if mm == 300.0 { |_| 300.0 } else { |_| 550.0 };
                let s = Scene { name, things: vec![Thing(0.6, 0.85, 0.0), Thing(0.4, 0.2, 0.0)], far, ..Scene::default() };
                let r = play(&s, &options(first, true, two), 20.0, seed);
                let begin = r.shots.iter().find(|x| x.told.is_some()).unwrap().t;
                let good = |x: &Shot| {
                    let l = seen(&levels(&s, x.t, x.us));
                    l.burnt() <= 0.02 && l.below(GLINTS) > 150.0
                };
                // of two flashes the short one
                let of: Vec<&Shot> = r.shots.windows(2).filter(|p| two.is_none() || p[0].us <= p[1].us && p[1].t - p[0].t < 0.05).map(|p| &p[0]).filter(|x| x.told.is_some()).collect();
                let last = of.iter().take_while(|x| x.t < begin + 12.0).filter(|x| !good(x)).map(|x| x.t).fold(begin, f64::max);
                worst = worst.max(last - begin);
            }
            eprintln!("{name}, {}: settled after {worst:.2} s at the most", if two.is_some() { "two flashes" } else { "one flash" });
            assert!(worst < within, "{name}, {two:?}: {worst} s");
        }
    }
}

/// What the changes cost: in a scene that stands still hardly a train more than the two a second that keep the board going.
#[test]
fn a_scene_that_stands_still_costs_no_trains() {
    let s = Scene { things: scenes()[0].things.clone(), ..Scene::default() };
    for two in [None, Some(4.0)] {
        let mut trains = Vec::new();
        for auto in [false, true] {
            let r = play(&s, &options(300, auto, two), 60.0, 3);
            let a = sum(&s, &r);
            let widths = r.shots.windows(3).filter(|x| x[0].t > 12.0 && x[0].told.is_some() && x[2].told.is_some() && x[0].us != x[2].us && x[2].t - x[0].t < 0.07).count();
            eprintln!("{two:?}, auto {auto}: {} trains in {} s, {:.2} % of the frames in doubt, the flash changed {widths} times after the first seconds", r.trains, r.seconds, 100.0 * a.doubt);
            trains.push((r.trains, widths));
        }
        assert!(trains[1].0 <= trains[0].0 + 10 && trains[1].1 <= 2, "{trains:?}");
    }
}

/// A lamp is switched on in the middle of a scan and off again. While it gives clearly more light than the flash, no frame is told of a flash, but
/// for the first ones; that is said; and once it is dark again everything is as before. A flash that stays as it is cannot tell a lamp
/// that burns everything out from a thing that is too near, so for that only the middling one is tried.
#[test]
fn a_lamp_switched_on_is_noticed_and_no_frame_is_told_of_a_flash_it_outshines() {
    let table = scenes()[0].things.clone();
    let lamps: [(&str, fn(f64) -> f64); 2] = [("bright", |t| if (14.0..22.0).contains(&t) { 3.0 } else { 0.0 }), ("middling", |t| if (14.0..22.0).contains(&t) { 0.5 } else { 0.0 })];
    for (name, lamp) in lamps {
        for (auto, two) in [(true, None), (true, Some(4.0)), (false, Some(4.0))].into_iter().filter(|x| x.0 || name == "middling") {
            let s = Scene { name, things: table.clone(), lamp, ..Scene::default() };
            let r = play(&s, &options(300, auto, two), 32.0, 5);
            // the flash's light at a place that gives back as much as the brightest thing, against the lamp's
            let flash = |x: &Shot| ((WHITE.3 - 16.0) / 219.0).powi(2) * x.us / WHITE.2 * (WHITE.1 / ((s.far)(x.t) + 60.0)).powi(2) / WHITE.0;
            let wrong: Vec<&Shot> = r.shots.iter().filter(|x| x.told.is_some() && lamp(x.t) > 1.5 * flash(x)).collect();
            let last = wrong.iter().map(|x| x.t - 14.0).fold(0.0, f64::max);
            let again = r.shots.iter().filter(|x| x.t > 25.0).filter(|x| x.told.is_none()).count() as f64 / r.shots.iter().filter(|x| x.t > 25.0).count() as f64;
            let said: Vec<(f64, bool)> = r.said.iter().filter(|x| x.1["what"] == "outshone").map(|x| (x.0, x.1["is"] == true)).collect();
            eprintln!("a {name} lamp, auto {auto}, {two:?}: {} frames told of a flash it outshines, the last {last:.2} s after it came on; {:.1} % in doubt from 3 s after it went off; said {said:.2?}", wrong.len(), 100.0 * again);
            assert!(last < 1.5 && again < 0.05, "{last} {again}");
            // each of them is told to be the room's, so that it is followed as that
            assert!(r.shots.iter().filter(|x| (16.0..21.9).contains(&x.t) && x.told.is_none()).filter(|x| !x.by_room).count() < 5 && r.shots.iter().all(|x| !x.by_room || lamp(x.t) > 0.0 || x.t < 25.0));
            if name == "bright" {
                assert!(said.len() == 2 && said[0].1 && (14.0..16.0).contains(&said[0].0) && !said[1].1 && (22.0..25.0).contains(&said[1].0), "{said:?}");
            }
        }
    }
}

/// One flash that stays as it is: whether it outshines the room was measured at the start, and no frame loses it later, neither to a
/// lamp nor to the distance.
#[test]
fn a_flash_that_stays_as_it_is_goes_by_what_the_start_measured() {
    let quiet = Scene { things: scenes()[0].things.clone(), ..Scene::default() };
    let told = |s: Scene| {
        let r = play(&s, &options(300, false, None), 32.0, 5);
        assert!(r.said.iter().all(|x| x.1["what"] != "outshone"), "{}", s.name);
        r.shots.iter().map(|x| x.told).collect::<Vec<_>>()
    };
    let as_before = told(quiet.clone());
    assert!(as_before.iter().filter(|t| t.is_some()).count() * 10 > as_before.len() * 6);
    assert_eq!(told(Scene { name: "a lamp", lamp: |t| if t > 14.0 { 3.0 } else { 0.0 }, ..quiet.clone() }), as_before);
    assert_eq!(told(Scene { name: "far off", far: |t| if t > 12.0 { 300.0 + 1200.0 * ((t - 12.0) / 4.0).min(1.0) } else { 300.0 }, ..quiet }), as_before);
}

/// The tracker is lost for three seconds while the phone comes nearer: the pictures alone do, and the distance that is then told, less
/// than half of the last one, is no jump of the flash.
#[test]
fn a_tracker_lost_in_the_middle_leaves_the_flash_to_the_pictures() {
    let far: fn(f64) -> f64 = |t| 600.0 - 350.0 * ((t - 14.0) / 2.5).clamp(0.0, 1.0);
    for two in [None, Some(4.0)] {
        let s = Scene { name: "lost", things: scenes()[0].things.clone(), far, lost: (14.0, 17.0), ..Scene::default() };
        let r = play(&s, &options(300, true, two), 26.0, 9);
        let short: Vec<&Shot> = r.shots.windows(2).filter(|p| two.is_none() || p[0].us <= p[1].us && p[1].t - p[0].t < 0.05).map(|p| &p[0]).filter(|x| x.t > 12.0).collect();
        let burnt = short.iter().filter(|x| seen(&levels(&s, x.t, x.us)).burnt() > 0.02).count() as f64 / short.len() as f64;
        let (before, after) = (r.shots.iter().rfind(|x| x.t < 14.0).unwrap().us, r.shots.last().unwrap().us);
        let least = short.iter().filter(|x| x.t > 17.0).map(|x| seen(&levels(&s, x.t, x.us)).below(GLINTS)).fold(255.0, f64::min);
        eprintln!("{two:?}: {before:.0} us before, {after:.0} at the end; {:.0} % of the frames with too much burnt out, the brightest places at {least} at the least once it is back", 100.0 * burnt);
        assert!(burnt < 0.12 && least > 130.0 && r.shots.iter().filter(|x| x.t > 12.0 && x.told.is_none()).count() < 20, "{burnt} {least}");
    }
}
