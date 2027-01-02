//! How long the LEDs of a strobe board flash, by what the pictures show and by
//! what the tracker knows (`--auto-flash` and `--two-flashes` of `live`).
//!
//! In a dark room the flash is all the light there is, and while a stream is
//! open its length is all that can be changed: the ISO cannot. Every frame's
//! flash is known, so every frame says how long one would have suited it:
//! light adds up in proportion to the flash ([`light_of`]). [`Regulator`]
//! takes that per square of the distance, since the light on a thing falls so,
//! and knows the flash for another distance before a picture shows it. What it
//! wants is worked out anew from frames whose flash is known, not stepped
//! towards from the last wish, so that the time a wish takes to come true
//! makes it swing no more.
//!
//! [`Dial`] turns what is wanted into what the board is told: shorter at once,
//! longer in steps, and not for a little, since each change may cost a frame.
//!
//! No clock, no network and no camera in here: times are of the frames.
//! [`Report`] looks at a recorded scan the same way.

use std::collections::VecDeque;

use easyscanner_engine::h;
use serde_json::{Value, json};

use crate::boardless::Boardless;

/// A place of the picture is burnt out from this level on, of 255, and nearly black up to this one.
pub const BURNT: u8 = 230;
pub const DARK: u8 = 20;
/// Where no more than so much of a picture is brighter than that there is nothing to follow in it.
const SEEN: f64 = 0.1;
/// From here on a level says "at least so bright": white is at 235 in the films of a Galaxy A23, though they are marked full range.
const FULL: f64 = 232.0;
/// The brightest places are to be as bright as this, all but so much of the picture: half as much light again is not burnt out yet,
/// and the laser's line still shows on them.
const AIM: f64 = 180.0;
const GLINTS: f64 = 0.02;
/// So much of the picture the longer of two flashes may burn out: the shorter one shows that, and the tracker needs the rest.
const LONG_BURNT: f64 = 0.5;
/// What it does not burn out stays this far below that, for the flash is not asked for anew for a little.
const LONG_AIM: f64 = 215.0;
/// Light to level, as cameras have it, near enough: what is left of the error the next picture shows.
const GAMMA: f64 = 2.2;
/// One picture makes the flash no longer than so many times.
const TIMES: f64 = 4.0;

/// The picture is looked at in so many squares along its long side.
const SQUARES: usize = 45;

/// Longer only where every picture of so long says so, and shorter where two of so long do that had the same flash of the cycle.
const LONGER_NS: i64 = 600_000_000;
/// The flashes of a cycle are told apart, so many at most (strobe/firmware/main/plan.h).
const STEPS: usize = 8;

/// The flash is asked for so much ahead of the newest frame: the way of the train to the board, and the frame that comes then.
const AHEAD_NS: i64 = 100_000_000;
/// A distance is carried on for no longer than this, and no thing comes nearer faster, as a share of its distance a second.
const CARRIED_NS: i64 = 300_000_000;
const LINE_NS: i64 = 180_000_000;
const FASTEST: f64 = 3.5;

/// A flash smears the picture by so much at most, px of a frame 1280 wide …
const BLUR_PX: f64 = 1.0;
const BLUR_WIDTH: f64 = 1280.0;
/// … but is not made shorter than this for that, µs: a dark picture is no better.
const BLUR_LEAST_US: f64 = 300.0;
/// A speed is forgotten by half in this time: a hand goes to and fro.
const HALF_NS: f64 = 400_000_000.0;

/// No shorter than this, µs: LEDs and their switches take tens of them to come on.
pub const LEAST_US: u32 = 100;

/// A picture is the flash's, and not that of the whole exposure, where the flash gives so many times the light of the room: some
/// twice its level. So it is asked where the room was seen without a flash.
const OUTSHINES: f64 = 3.6;
/// Two flashes so different, in two pictures no further apart in time and in the square of the distance, tell the light of the room
/// from theirs. That only says so where the room gives more than the flash: a camera that evens out its pictures, or bright and dark
/// in them, makes the two more alike than they are …
const UNLIKE: f64 = 1.5;
const SAME_NS: i64 = 100_000_000;
const SAME: f64 = 1.1;
/// … by places that are not near black in either.
const PLAIN: f64 = 70.0;
/// So many pictures in a row are to say so before it is believed.
const SURE: usize = 3;

/// What an amount of light there is behind a level of 255.
fn light_of(level: f64) -> f64 {
    (level.max(0.5) / 255.0).powf(GAMMA)
}

/// The same with black at 16, as films have it: for the light of a dark room, which is not to be taken for more than it is.
fn light_over_black(level: f64) -> f64 {
    ((level - 16.0).max(0.0) / 219.0).powf(GAMMA)
}

/// A luma plane.
#[derive(Clone, Copy)]
pub struct Luma<'a> {
    pub w: usize,
    pub h: usize,
    pub y: &'a [u8],
    /// Black at 16 and white at 235.
    pub limited: bool,
}

/// How bright the places of a picture are: squares of 32 px of a frame 1440 wide, each by the middle one of its levels. So the
/// laser's stripe, which is narrower than half of a square, does not count, nor does a glint on metal.
pub struct Levels {
    /// How many squares are of each level.
    of: [u32; 256],
    n: u32,
}

impl Levels {
    pub fn of(p: Luma) -> Levels {
        let mut l = Levels { of: [0; 256], n: 0 };
        let side = (p.w.max(p.h) / SQUARES).max(1).next_multiple_of(8);
        for y0 in (0..(p.h / side) * side).step_by(side) {
            for x0 in (0..(p.w / side) * side).step_by(side) {
                let mut px = [0u8; 64];
                for (k, row) in px.chunks_exact_mut(8).enumerate() {
                    let at = (y0 + k * side / 8) * p.w + x0;
                    let Some(line) = p.y.get(at..at + side) else { return l };
                    row.iter_mut().zip(line.iter().step_by(side / 8)).for_each(|(o, v)| *o = *v);
                }
                let v = *px.select_nth_unstable(32).1;
                let v = if p.limited { ((v.saturating_sub(16)) as f64 * 255.0 / 219.0).min(255.0) as u8 } else { v };
                l.of[v as usize] += 1;
                l.n += 1;
            }
        }
        l
    }

    fn share(&self, of: impl std::slice::SliceIndex<[u32], Output = [u32]>) -> f64 {
        self.of[of].iter().sum::<u32>() as f64 / self.n.max(1) as f64
    }

    /// The share of the picture that is burnt out.
    pub fn burnt(&self) -> f64 {
        self.share(BURNT as usize..)
    }

    /// The share of the picture that is nearly black.
    pub fn dark(&self) -> f64 {
        self.share(..=DARK as usize)
    }

    /// Whether next to nothing is to be seen in it.
    pub fn black(&self) -> bool {
        self.below(SEEN) <= DARK as f64
    }

    /// As the picture would have been by so many times the light: what is burnt out has at least a level of 232.
    fn by(&self, times: f64) -> Levels {
        let mut l = Levels { of: [0; 256], n: self.n };
        for (v, n) in self.of.iter().enumerate() {
            let light = light_of((v as f64).min(FULL)) * times;
            l.of[(255.0 * light.powf(1.0 / GAMMA)).min(255.0).round() as usize] += n;
        }
        l
    }

    /// The level that no more than `share` of the picture is brighter than.
    fn below(&self, share: f64) -> f64 {
        let mut brighter = 0;
        for (v, n) in self.of.iter().enumerate().rev() {
            brighter += n;
            if brighter as f64 > share * self.n as f64 {
                return v as f64;
            }
        }
        0.0
    }
}

/// The longest flash that suits a part of the picture, µs for each mm² of the distance.
struct Suits {
    us: f64,
    /// What the last pictures said: their times, which flash of the cycle they had, and that.
    said: VecDeque<(i64, usize, f64)>,
}

impl Suits {
    fn new() -> Suits {
        Suits { us: f64::INFINITY, said: VecDeque::new() }
    }

    /// A picture says `us`, or, where it is too bright to tell, no more than that.
    fn say(&mut self, ts_ns: i64, step: usize, us: f64, at_most: bool) {
        // "no more than" what is not asked for anyway tells nothing
        if at_most && us >= self.us {
            return;
        }
        self.said.retain(|s| (0..LONGER_NS).contains(&(ts_ns - s.0)));
        if let Some(before) = self.said.iter().rev().find(|s| s.1 == step) {
            self.us = self.us.min(us.max(before.2));
        }
        self.said.push_back((ts_ns, step, us));
        if self.said.len() >= 3 {
            self.us = self.us.max(self.said.iter().map(|s| s.2).fold(f64::INFINITY, f64::min));
        }
    }

    fn scale(&mut self, by: f64) {
        self.us *= by;
        self.said.iter_mut().for_each(|s| s.2 *= by);
    }
}

/// A picture: its time, where its flash came from, how long it was, µs, the square of the distance, and the levels of its brightest
/// places and of the middle one.
#[derive(Clone, Copy)]
struct Lit {
    ts_ns: i64,
    side: usize,
    us: f64,
    square: f64,
    levels: [f64; 2],
}

/// The light of the room: the shortest flash that outshines it, µs for each mm² of the distance, for the flash's light falls with that
/// and the room's does not.
#[derive(Default)]
struct Room {
    /// Before the scan, by frames with a flash and without.
    measured: f64,
    /// By the last pictures that had different flashes one right after the other.
    pairs: VecDeque<f64>,
    before: Option<Lit>,
    /// So many pictures in a row were far too bright by the shortest flash there is.
    glare: usize,
    /// What was last told, and for how many pictures it has been otherwise.
    told: (bool, usize),
}

impl Room {
    fn picture(&mut self, new: Lit) {
        let Some(old) = self.before.replace(new) else { return };
        let (short, long) = if old.us < new.us { (old, new) } else { (new, old) };
        let near = (old.square / new.square).max(new.square / old.square) < SAME && (0..SAME_NS).contains(&(new.ts_ns - old.ts_ns));
        if !near || old.side != new.side || long.us < UNLIKE * short.us {
            return;
        }
        let (x1, x2) = (short.us / short.square, long.us / long.square);
        // light = what the place gives back · (the flash + as much of a flash as the room is)
        let Some((a, b)) = short.levels.into_iter().zip(long.levels).find(|(a, b)| *a > PLAIN && a.max(*b) < FULL) else { return };
        let more = light_over_black(b) / light_over_black(a);
        self.pairs.push_back(if more < 1.02 { f64::INFINITY } else { ((x2 - more * x1) / (more - 1.0)).max(0.0) });
        if self.pairs.len() > 5 {
            self.pairs.pop_front();
        }
    }

    fn least(&self) -> f64 {
        if self.pairs.len() < SURE {
            return self.measured;
        }
        let mut all: Vec<f64> = self.pairs.iter().copied().collect();
        all.sort_by(f64::total_cmp);
        all[all.len() / 2]
    }
}

/// How far off what is seen is: the logarithms of the last distances, mm, and the line through them.
struct Far {
    seen: VecDeque<(i64, f64)>,
    now: f64,
    /// A second.
    rate: f64,
}

impl Far {
    fn new(ts_ns: i64, mm: f64) -> Far {
        Far { seen: VecDeque::from([(ts_ns, mm.ln())]), now: mm.ln(), rate: 0.0 }
    }

    /// `false`: that is no way from there to here, but another thing that is looked at.
    fn goes_on(&mut self, ts_ns: i64, mm: f64) -> bool {
        let &(last, ln) = self.seen.back().expect("never empty");
        let dt = (ts_ns - last) as f64 * 1e-9;
        if !(0.0..0.5).contains(&dt) || (mm.ln() - ln).abs() > 0.1 + FASTEST * dt {
            return false;
        }
        self.seen.push_back((ts_ns, mm.ln()));
        self.seen.retain(|s| ts_ns - s.0 < LINE_NS);
        let n = self.seen.len() as f64;
        let t = |s: &(i64, f64)| (s.0 - ts_ns) as f64 * 1e-9;
        let (mt, ml) = (self.seen.iter().map(t).sum::<f64>() / n, self.seen.iter().map(|s| s.1).sum::<f64>() / n);
        let (tt, tl) = self.seen.iter().fold((0.0, 0.0), |(a, b), s| (a + (t(s) - mt).powi(2), b + (t(s) - mt) * (s.1 - ml)));
        // two or three say little of how fast it goes
        self.rate = if n < 4.0 || tt == 0.0 { 0.0 } else { (tl / tt).clamp(-FASTEST, FASTEST) };
        self.now = ml - self.rate * mt;
        true
    }

    /// mm.
    fn at(&self, ts_ns: i64) -> f64 {
        let dt = (ts_ns - self.seen.back().expect("never empty").0).clamp(-CARRIED_NS, CARRIED_NS);
        (self.now + self.rate * dt as f64 * 1e-9).exp()
    }
}

/// The flash wanted now: the short one of two, or the only one, and the long one, µs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Want {
    pub us: [f64; 2],
    /// What decided the longer of them.
    pub by: &'static str,
}

impl Want {
    /// One flash for two cameras: neither may get more than suits it.
    pub fn both(self, o: Want) -> Want {
        let by = if o.us[1] < self.us[1] { o.by } else { self.by };
        Want { us: [self.us[0].min(o.us[0]), self.us[1].min(o.us[1])], by }
    }
}

/// What a camera's pictures ask for.
pub struct Regulator {
    /// For the brightest places, and for half of the picture.
    bright: Suits,
    most: Suits,
    far: Option<Far>,
    /// The fastest the picture went lately, px/s of a frame 1280 wide.
    fast: Option<(i64, f64)>,
    room: Room,
    /// Of the last frame with each flash of the cycle: its time, the flash, and the shares burnt out and nearly black.
    last: [Option<(i64, u32, f64, f64)>; STEPS],
}

impl Default for Regulator {
    fn default() -> Regulator {
        Regulator { bright: Suits::new(), most: Suits::new(), far: None, fast: None, room: Room::default(), last: [None; STEPS] }
    }
}

impl Regulator {
    /// A frame that a flash of `us` lit: the `step`-th of a cycle, and `share` of the one that is regulated. `side`: where it came
    /// from, for flashes from the same place to be compared.
    pub fn picture(&mut self, ts_ns: i64, us: u32, share: f64, step: usize, side: usize, l: &Levels) {
        if us == 0 || share <= 0.0 || l.n == 0 {
            return;
        }
        let step = step % STEPS;
        self.last[step] = Some((ts_ns, us, l.burnt(), l.dark()));
        self.room.picture(Lit { ts_ns, side, us: us as f64, square: self.square(ts_ns), levels: [l.below(GLINTS), l.below(0.5)] });
        if us as f64 <= 1.2 * LEAST_US as f64 {
            self.room.glare = if light_of(AIM) < 0.7 * light_of(l.below(GLINTS)) { self.room.glare + 1 } else { 0 };
        }
        let per = us as f64 / share / self.square(ts_ns);
        for (suits, part, aim) in [(&mut self.bright, GLINTS, AIM), (&mut self.most, LONG_BURNT, LONG_AIM)] {
            let level = l.below(part);
            let full = level >= FULL;
            // how much more light than the camera can show is not seen: the more of the picture is burnt out, the more it will be
            let less = if full { 1.0 - 0.7 * (l.burnt() - part).max(0.0) } else { 1.0 };
            suits.say(ts_ns, step, per * (light_of(aim) / light_of(level) * less).min(TIMES), full);
        }
    }

    /// Before the scan, without a flash the picture was at the level `room`, and one of `us` added `added` levels.
    pub fn room_was(&mut self, ts_ns: i64, us: u32, room: f64, added: f64) {
        let dark = light_over_black(room);
        let flash = light_over_black(room + added) - dark;
        // in a black room any flash will do, also one that hardly shows
        self.room.measured = if dark > 0.0 { OUTSHINES * dark / flash.max(0.0) * us as f64 / self.square(ts_ns) } else { 0.0 };
    }

    /// Whether a flash of `us` lit the frame, and not the room. `auto`: at its shortest it is so because of the light there is.
    pub fn outshines(&self, ts_ns: i64, us: u32, auto: bool) -> bool {
        !(auto && self.room.glare >= SURE) && us as f64 / self.square(ts_ns) > self.room.least()
    }

    /// Whether that was last told to be so.
    pub fn is_outshone(&self) -> bool {
        self.room.told.0
    }

    /// Whether the room outshines even `longest_us` from now on, or no more: told once each time.
    pub fn outshone(&mut self, ts_ns: i64, longest_us: u32, auto: bool) -> Option<bool> {
        let is = !self.outshines(ts_ns, longest_us, auto);
        self.room.told.1 = if is == self.room.told.0 { 0 } else { self.room.told.1 + 1 };
        (self.room.told.1 >= SURE).then(|| {
            self.room.told = (is, 0);
            is
        })
    }

    /// The square of the distance at a time, mm²; 1 while none is known.
    fn square(&self, ts_ns: i64) -> f64 {
        self.far.as_ref().map_or(1.0, |f| f.at(ts_ns).powi(2))
    }

    /// What the tracker knows of the frame at `ts_ns`: how far off what it sees is, mm, and how fast the picture goes, px/s of a frame
    /// `width` wide.
    pub fn seen(&mut self, ts_ns: i64, far_mm: Option<f64>, px_s: Option<f64>, width: usize) {
        if let Some(v) = px_s.filter(|v| v.is_finite()).map(|v| v * BLUR_WIDTH / width.max(1) as f64) {
            self.fast = Some((ts_ns, self.speed(ts_ns).max(v)));
        }
        let Some(mm) = far_mm.filter(|v| v.is_finite() && *v > 1.0) else { return };
        // one out of its turn tells nothing; a clock that went back for good is another one
        if let Some(f) = &mut self.far
            && ((-CARRIED_NS..=0).contains(&(ts_ns - f.seen.back().expect("never empty").0)) || f.goes_on(ts_ns, mm))
        {
            return;
        }
        // known for the first time, or another thing is looked at: the flash stays as it is, and the picture shows whether it suits
        let by = self.square(ts_ns) / (mm * mm);
        if self.far.is_none() {
            // told of any distance so far. Later the light of the room stays what it is, whatever is looked at
            self.room.measured *= by;
            self.room.pairs.clear();
        }
        self.room.before = None;
        self.bright.scale(by);
        self.most.scale(by);
        self.far = Some(Far::new(ts_ns, mm));
    }

    fn speed(&self, ts_ns: i64) -> f64 {
        self.fast.map_or(0.0, |(t, v)| v * 0.5f64.powf((ts_ns - t).max(0) as f64 / HALF_NS))
    }

    /// The flash wanted by the newest frame's time, no longer than `most_us`; `two`: how many times as long the second of two may
    /// be. `None` before any picture told.
    pub fn want(&self, now_ns: i64, two: Option<f64>, most_us: f64) -> Option<Want> {
        if !self.bright.us.is_finite() {
            return None;
        }
        let square = self.square(now_ns + AHEAD_NS);
        let speed = self.speed(now_ns);
        let sharp = if speed > 0.0 { (BLUR_PX / speed * 1e6).max(BLUR_LEAST_US) } else { f64::INFINITY };
        let least = LEAST_US as f64;
        let within = |of: [(f64, &'static str); 4]| of.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).expect("four");
        let (short, by) = within([(self.bright.us * square, "light"), (sharp, "speed"), (most_us, "longest"), (f64::INFINITY, "")]);
        let short = short.max(least);
        let (long, by) = match two {
            None => (short, by),
            Some(times) => within([(short * times, "ratio"), (self.most.us * square, "light"), (sharp, "speed"), (most_us, "longest")]),
        };
        Some(Want { us: [short, long.max(short)], by: if long <= least { "shortest" } else { by } })
    }

    /// The last frames' flashes and what they showed.
    pub fn describe(&self) -> Value {
        let share = |v: f64| (v * 1000.0).round() / 1000.0;
        let newest = self.last.iter().flatten().map(|l| l.0).max().unwrap_or(0);
        // what no frame has any more says nothing
        let last = self.last.iter().flatten().filter(|l| newest - l.0 < 1_000_000_000);
        json!({
            "lit": last.map(|&(_, us, burnt, dark)| json!({"us": us, "burnt": share(burnt), "dark": share(dark)})).collect::<Vec<_>>(),
            "far_mm": self.far.as_ref().map(|f| f.now.exp().round()), "outshone": self.is_outshone(),
        })
    }
}

/// What is told of a frame's result, `out`: how far off what is seen is, mm, by the tracker, else the board, and how fast the picture
/// goes, px/s.
pub(crate) fn sight(out: &[f32], tracker: Option<&Boardless>) -> (Option<f64>, Option<f64>) {
    let known = |i: usize| Some(out[i] as f64).filter(|v| v.is_finite());
    let far = tracker.and_then(Boardless::far_mm).or(known(h::DISTANCE).filter(|_| out[h::DETECTED] == 1.0));
    let px_s = far.zip(known(h::CAM_SPEED)).zip(known(h::CAM_TURN)).map(|((mm, v), deg)| out[h::FX] as f64 * (v / mm + deg.to_radians()));
    (far, px_s)
}

/// A recorded scan's flashes: what its pictures show, and what `--auto-flash` would have asked for (`replay --flash`). It is only
/// asked: the film stays as it is, so how it would have looked is reckoned from it.
#[derive(Default)]
pub struct Report {
    light: Regulator,
    dial: Option<Dial>,
    told_ns: i64,
    /// Of each frame with a flash: us, burnt, dark; us asked for, and burnt and dark by that.
    frames: Vec<[f64; 6]>,
}

impl Report {
    /// A frame that a flash of `us` lit, and its result; the line of `flash.jsonl`.
    pub(crate) fn frame(&mut self, ts_ns: i64, us: u32, p: Luma, (far, px_s): (Option<f64>, Option<f64>)) -> Value {
        let l = Levels::of(p);
        self.light.picture(ts_ns, us, 1.0, 0, 0, &l);
        self.light.seen(ts_ns, far, px_s, p.w);
        let dial = self.dial.get_or_insert(Dial::new([us; 2]));
        let due = ts_ns - self.told_ns >= 500_000_000;
        if due {
            self.told_ns = ts_ns;
        }
        // the dial is where it was before this picture as the frame is taken
        let asked = dial.us[0];
        if let Some(w) = self.light.want(ts_ns, None, 2500.0) {
            dial.turn(&w, ts_ns, due);
        }
        let then = l.by(asked as f64 / us as f64);
        let of = [us as f64, l.burnt(), l.dark(), asked as f64, then.burnt(), then.dark()];
        self.frames.push(of);
        let round = |v: f64| (v * 1000.0).round() / 1000.0;
        json!({"ts_ns": ts_ns, "us": us, "burnt": round(of[1]), "dark": round(of[2]), "far_mm": far.map(f64::round), "px_s": px_s.map(f64::round),
            "auto": {"us": asked, "burnt": round(of[4]), "dark": round(of[5])}})
    }

    /// For a person; `None`: no frame has a flash.
    pub fn told(&self) -> Option<String> {
        let n = self.frames.len() as f64;
        if n == 0.0 {
            return None;
        }
        let share = |i: usize, over: f64| 100.0 * self.frames.iter().filter(|f| f[i] > over).count() as f64 / n;
        let mut asked: Vec<f64> = self.frames.iter().map(|f| f[3]).collect();
        asked.sort_by(f64::total_cmp);
        let at = |q: f64| asked[((n - 1.0) * q) as usize];
        Some(format!(
            "the flash in {n} frames: more than 2 % of the picture burnt out in {:.0} % of them, more than a third nearly black in {:.0} %; --auto-flash would have asked for {:.0} us ({:.0} to {:.0} in eight of ten), and by reckoning {:.0} % and {:.0} %",
            share(1, 0.02),
            share(2, 1.0 / 3.0),
            at(0.5),
            at(0.1),
            at(0.9),
            share(4, 0.02),
            share(5, 1.0 / 3.0)
        ))
    }
}

/// What is asked for differs from what is wanted by less than this, or stays: shorter, longer.
const LET_BE: [f64; 2] = [0.87, 1.15];
/// So long at least from a shorter one to the next, and by how much one longer than the last is longer at most.
const AGAIN_NS: i64 = 130_000_000;
const STEP: f64 = 2.0;

/// What the board is asked for.
#[derive(Clone, Copy, Debug)]
pub struct Dial {
    pub us: [u32; 2],
    turned_ns: Option<i64>,
}

impl Dial {
    pub fn new(us: [u32; 2]) -> Dial {
        Dial { us, turned_ns: None }
    }

    /// Whether what is asked for is another from now on. `due`: the board is told again anyway, which is when one gets longer.
    pub fn turn(&mut self, want: &Want, now_ns: i64, due: bool) -> bool {
        let of = |i: usize| want.us[i] / self.us[i] as f64;
        let since = self.turned_ns.map_or(i64::MAX, |t| (now_ns - t).abs());
        let shorter = (0..2).any(|i| of(i) < LET_BE[0]);
        if !(shorter && since >= AGAIN_NS || due && (0..2).any(|i| of(i) > LET_BE[1])) {
            return false;
        }
        let new = [0, 1].map(|i| {
            let most = if due { STEP } else { 1.0 };
            // whole tens: nobody sees less
            ((self.us[i] as f64 * of(i).min(most) / 10.0).round() as u32 * 10).max(LEAST_US)
        });
        let other = new != self.us;
        self.us = new;
        if other {
            self.turned_ns = Some(now_ns);
        }
        other
    }
}

#[cfg(test)]
#[path = "flash_tests.rs"]
mod by_a_simulated_board;

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 480;
    const H: usize = 360;
    const FRAME: i64 = 33_321_484;

    fn picture(of: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        (0..W * H).map(|k| of(k % W, k / W)).collect()
    }

    fn levels(of: impl Fn(usize, usize) -> u8) -> Levels {
        Levels::of(Luma { w: W, h: H, y: &picture(of), limited: false })
    }

    /// A plain picture of one level.
    fn plain(v: u8) -> Levels {
        levels(|_, _| v)
    }

    #[test]
    fn the_shares_are_those_of_the_picture_without_the_lasers_line() {
        let l = levels(|x, _| if x < W / 4 { 250 } else if x < W / 2 { 10 } else { 120 });
        assert!((l.burnt() - 0.25).abs() < 0.04 && (l.dark() - 0.25).abs() < 0.04, "{} {}", l.burnt(), l.dark());
        assert_eq!((l.below(0.02), l.below(0.4)), (250.0, 120.0));
        // a line of 6 px in all of the picture, straight and slanting, and glints
        for of in [(|_, y| if (170..176).contains(&y) { 255 } else { 90 }) as fn(usize, usize) -> u8, |x, y| if (x + 2 * y) % 400 < 9 { 255 } else { 90 }, |x, y| if x % 40 < 4 && y % 40 < 4 { 255 } else { 90 }] {
            let l = levels(of);
            assert_eq!((l.burnt(), l.below(0.02)), (0.0, 90.0));
        }
        // a video's black and white
        let y = picture(|x, _| if x < W / 2 { 16 } else { 235 });
        let l = Levels::of(Luma { w: W, h: H, y: &y, limited: true });
        assert!(l.of[0] > 0 && l.of[255] > 0 && l.of[0] + l.of[255] == l.n);
        // no picture at all, and one too small to look at
        assert_eq!(Levels::of(Luma { w: 1440, h: 1080, y: &[], limited: false }).n, 0);
        assert_eq!(Levels::of(Luma { w: 5, h: 3, y: &[0; 15], limited: false }).n, 0);
    }

    /// A thing whose level at 1 ms and 300 mm is as given, `k` of these for one picture: what the regulator asks for from it.
    fn level(albedo: f64, us: f64, mm: f64) -> u8 {
        (255.0 * (albedo * us / 1000.0 * (300.0 / mm).powi(2)).min(1.0).powf(1.0 / 2.0)).round() as u8
    }

    #[test]
    fn a_flash_that_suits_is_found_from_too_long_and_from_too_short_whatever_the_cameras_curve() {
        for first in [100u32, 300, 2500] {
            let (mut r, mut d) = (Regulator::default(), Dial::new([first; 2]));
            let mut trains = 0;
            for n in 0..300 {
                let ts = n * FRAME;
                r.picture(ts, d.us[0], 1.0, 0, 0, &plain(level(2.0, d.us[0] as f64, 300.0)));
                if let Some(w) = r.want(ts, None, 2500.0) {
                    trains += usize::from(d.turn(&w, ts, n % 15 == 0));
                }
            }
            let v = level(2.0, d.us[0] as f64, 300.0);
            assert!((160..=195).contains(&v), "from {first}: {} us, {v}", d.us[0]);
            assert!(trains <= 7, "from {first}: {trains}");
        }
    }

    #[test]
    fn a_picture_is_black_where_next_to_nothing_shows() {
        // a film has black at 16, and a few bright places in the dark are nothing to go by
        assert!(plain(0).black() && plain(17).black() && levels(|x, _| if x < W / 20 { 200 } else { 16 }).black());
        assert!(!plain(40).black() && !levels(|x, _| if x < W / 5 { 60 } else { 16 }).black());
    }

    #[test]
    fn one_picture_that_differs_changes_nothing() {
        let (mut r, mut d) = (Regulator::default(), Dial::new([300; 2]));
        for n in 0..120 {
            let ts = n * FRAME;
            r.picture(ts, 300, 1.0, 0, 0, &plain(if n % 20 == 19 { 255 } else { 180 }));
            assert!(!r.want(ts, None, 2500.0).is_some_and(|w| d.turn(&w, ts, true)), "frame {n}: {:?}", d.us);
        }
    }

    #[test]
    fn the_distance_is_followed_before_a_picture_shows_it_and_another_thing_is_not_taken_for_a_jump() {
        let mut r = Regulator::default();
        let mut ts = 0;
        for _ in 0..30 {
            ts += FRAME;
            r.seen(ts, Some(400.0), Some(100.0), 1280);
            r.picture(ts, 800, 1.0, 0, 0, &plain(180));
        }
        let at_first = r.want(ts, None, 2500.0).unwrap().us[0];
        assert!((at_first - 800.0).abs() < 1.0, "{at_first}");
        // 400 to 300 mm in half a second, no picture meanwhile
        for k in 1..=15 {
            ts += FRAME;
            r.seen(ts, Some(400.0 - 100.0 * k as f64 / 15.0), Some(100.0), 1280);
        }
        let near = r.want(ts, None, 2500.0).unwrap().us[0];
        assert!(near < 800.0 * 0.5625 && near > 800.0 * 0.45, "{near}: ahead of 450");
        // it stands, and then the tracker has other points: twice as far from one frame to the next
        for _ in 0..15 {
            ts += FRAME;
            r.seen(ts, Some(300.0), Some(100.0), 1280);
        }
        let before = r.want(ts, None, 2500.0).unwrap().us[0];
        ts += FRAME;
        r.seen(ts, Some(600.0), Some(100.0), 1280);
        let after = r.want(ts, None, 2500.0).unwrap().us[0];
        assert!((before - 450.0).abs() < 10.0 && (after / before - 1.0).abs() < 0.05, "{before} {after}");
        // a tracker that has nothing to say
        r.seen(ts + FRAME, None, None, 1280);
        r.seen(ts + 2 * FRAME, Some(f64::NAN), Some(f64::NAN), 1280);
        assert_eq!(r.want(ts, None, 2500.0).unwrap().us[0], after);
    }

    #[test]
    fn a_clock_that_begins_anew_stops_nothing() {
        let (mut r, mut d) = (Regulator::default(), Dial::new([800; 2]));
        for (begin, mm) in [(9_000_000_000_000, 400.0), (0, 200.0)] {
            for n in 0..60 {
                let ts = begin + n * FRAME;
                r.seen(ts, Some(mm), Some(100.0), 1280);
                r.picture(ts, d.us[0], 1.0, 0, 0, &plain(level(2.0, d.us[0] as f64, mm)));
                if let Some(w) = r.want(ts, None, 2500.0) {
                    d.turn(&w, ts, n % 15 == 0);
                }
            }
            let v = level(2.0, d.us[0] as f64, mm);
            assert!((155..=200).contains(&v), "at {mm} mm: {} us, {v}", d.us[0]);
        }
    }

    #[test]
    fn a_quick_hand_has_a_short_flash_and_a_slow_one_the_long_one_again() {
        let mut r = Regulator::default();
        for n in 0..30 {
            r.picture(n * FRAME, 500, 1.0, 0, 0, &plain(180));
        }
        let now = 30 * FRAME;
        assert_eq!(r.want(now, Some(4.0), 2500.0).unwrap().by, "light");
        // a picture that is dark but for a few places: the long one is as long as it may be
        for n in 30..60 {
            r.picture(n * FRAME, 500, 1.0, 0, 0, &levels(|x, _| if x < 40 { 180 } else { 30 }));
        }
        let now = 60 * FRAME;
        let slow = r.want(now, Some(4.0), 2500.0).unwrap();
        assert!((slow.us[0] - 500.0).abs() < 1.0 && (slow.us[1] - 2000.0).abs() < 1.0 && slow.by == "ratio", "{slow:?}");
        assert_eq!(r.want(now, Some(4.0), 1500.0).unwrap(), Want { by: "longest", us: [slow.us[0], 1500.0] });
        // 1000 px/s of a frame 1440 wide
        r.seen(now, None, Some(1000.0), 1440);
        let quick = r.want(now, Some(4.0), 2500.0).unwrap();
        assert!((quick.us[1] - 1125.0).abs() < 1.0 && quick.by == "speed" && quick.us[0] == slow.us[0], "{quick:?}");
        r.seen(now, None, Some(9000.0), 1440);
        assert_eq!(r.want(now, Some(4.0), 2500.0).unwrap().us, [300.0; 2]);
        // two seconds later
        assert_eq!(r.want(now + 2_600_000_000, Some(4.0), 2500.0).unwrap().by, "ratio");
    }

    #[test]
    fn of_two_flashes_the_long_one_leaves_most_of_the_picture_whole() {
        // six tenths of it are white and the rest a tenth as bright; then all of it white
        for (dark, long_us) in [(0.1, 1.0..2.0), (1.0, 1.0..2.0)] {
            let (mut r, mut d) = (Regulator::default(), Dial::new([300, 1200]));
            let see = |us: u32| levels(|x, _| level(if x < W * 6 / 10 { 2.0 } else { 2.0 * dark }, us as f64, 300.0));
            for n in 0..200 {
                let long = n % 2 == 1;
                let us = d.us[long as usize];
                r.picture(n * FRAME, us, 1.0, long as usize, 0, &see(us));
                if let Some(w) = r.want(n * FRAME, Some(4.0), 2500.0) {
                    d.turn(&w, n * FRAME, n % 15 == 0);
                }
            }
            assert!(see(d.us[0]).burnt() == 0.0 && see(d.us[1]).burnt() < 0.1 && long_us.contains(&(d.us[1] as f64 / d.us[0] as f64)), "{dark}: {:?}", d.us);
        }
        // a white cup in a dark corner: here the long one has work to do
        let (mut r, mut d) = (Regulator::default(), Dial::new([300; 2]));
        let see = |us: u32| levels(|x, y| level(if x < 100 && y < 100 { 2.0 } else { 0.06 }, us as f64, 300.0));
        for n in 0..200 {
            let long = n % 2 == 1;
            let us = d.us[long as usize];
            r.picture(n * FRAME, us, 1.0, long as usize, 0, &see(us));
            if let Some(w) = r.want(n * FRAME, Some(4.0), 2500.0) {
                d.turn(&w, n * FRAME, n % 15 == 0);
            }
        }
        assert!(see(d.us[0]).burnt() == 0.0 && (3.4..=4.6).contains(&(d.us[1] as f64 / d.us[0] as f64)), "{:?}", d.us);
    }

    /// Measured before the scan: what outshines the room at 300 mm does not at 600, and less of it does nearer by.
    #[test]
    fn each_flash_is_judged_by_the_light_of_the_room() {
        let mut r = Regulator::default();
        r.seen(0, Some(300.0), None, 1280);
        assert!(r.outshines(0, LEAST_US, true), "nothing is known of a room");
        // the dark picture at 40 of 255, and 300 us bring it to 100
        r.room_was(0, 300, 40.0, 60.0);
        assert_eq!([20, 60, 120, 300].map(|us| r.outshines(0, us, false)), [false, false, true, true]);
        let far = 400_000_000;
        for k in 1..=12 {
            r.seen(k * far / 12, Some(300.0 + 25.0 * k as f64), None, 1280);
        }
        assert_eq!([120, 250, 600].map(|us| r.outshines(far, us, false)), [false, false, true]);
        // a black one; and one the flash adds nothing to
        r.room_was(far, 100, 12.0, 1.0);
        assert!(r.outshines(far, 10, false));
        r.room_was(far, 1000, 200.0, 0.0);
        assert!(!r.outshines(far, 2500, false));
    }

    /// A camera that takes a fifth of each picture from the one before, as noise is taken out of a film, is no lamp.
    #[test]
    fn a_camera_that_evens_out_its_pictures_is_not_taken_for_a_lamp() {
        let mut r = Regulator::default();
        let light = |us: f64| us / 1200.0 * 0.6;
        for n in 0..60 {
            let (us, other) = if n % 2 == 0 { (300, 1200.0) } else { (1200, 300.0) };
            let seen = 0.8 * light(us as f64) + 0.2 * light(other);
            r.picture(n * FRAME, us, 1.0, n as usize % 2, 0, &plain((16.0 + 219.0 * seen.powf(1.0 / GAMMA)) as u8));
        }
        assert!(r.outshines(60 * FRAME, 1200, true) && r.outshone(60 * FRAME, 1200, true).is_none());
        // and with a tenth the short one is still its own
        let mut r = Regulator::default();
        for n in 0..60 {
            let (us, other) = if n % 2 == 0 { (300, 1200.0) } else { (1200, 300.0) };
            let seen = 0.9 * light(us as f64) + 0.1 * light(other);
            r.picture(n * FRAME, us, 1.0, n as usize % 2, 0, &plain((16.0 + 219.0 * seen.powf(1.0 / GAMMA)) as u8));
        }
        assert!(r.outshines(60 * FRAME, 300, true));
    }

    /// Light from the left and from the right in turn: what is lit from the right is twice as bright, and that is what counts.
    #[test]
    fn of_several_sides_the_brightest_decides() {
        let (mut r, mut d) = (Regulator::default(), Dial::new([900; 2]));
        for n in 0..90 {
            let side = n as usize % 2;
            r.picture(n * FRAME, d.us[0], 1.0, side, side, &plain(level([1.0, 2.0][side], d.us[0] as f64, 300.0)));
            if let Some(w) = r.want(n * FRAME, None, 2500.0) {
                d.turn(&w, n * FRAME, n % 15 == 0);
            }
        }
        let v = [1.0, 2.0].map(|albedo| level(albedo, d.us[0] as f64, 300.0));
        assert!((160..=195).contains(&v[1]) && v[0] < 140, "{:?} {v:?}", d.us);
        // a side that is lit for half as long asks for the same
        let mut r = Regulator::default();
        for n in 0..30 {
            let side = n as usize % 2;
            r.picture(n * FRAME, [800, 400][side], [1.0, 0.5][side], side, side, &plain(180));
        }
        assert!((r.want(30 * FRAME, None, 2500.0).unwrap().us[0] - 800.0).abs() < 1.0);
    }

    #[test]
    fn the_dial_goes_down_at_once_and_up_in_steps_and_stays_for_a_little() {
        let want = |a: f64, b: f64| Want { us: [a, b], by: "light" };
        let mut d = Dial::new([400, 1600]);
        assert!(!d.turn(&want(440.0, 1700.0), 0, true) && !d.turn(&want(360.0, 1450.0), 0, true));
        // longer waits until the board is told again, shorter does not
        assert!(!d.turn(&want(1000.0, 1600.0), 0, false));
        assert!(d.turn(&want(1000.0, 1600.0), 0, true) && d.us == [800, 1600], "{:?}", d.us);
        assert!(d.turn(&want(300.0, 1700.0), AGAIN_NS, false) && d.us == [300, 1600], "{:?}", d.us);
        assert!(!d.turn(&want(200.0, 800.0), AGAIN_NS + 1, false), "one after the other");
        assert!(d.turn(&want(200.0, 800.0), 2 * AGAIN_NS, false) && d.us == [200, 800]);
        assert!(d.turn(&want(1.0, 1.0), 3 * AGAIN_NS, false) && d.us == [LEAST_US; 2]);
        assert!(!d.turn(&want(1.0, 1.0), 4 * AGAIN_NS, false), "it cannot go lower, and says no more");
    }
}
