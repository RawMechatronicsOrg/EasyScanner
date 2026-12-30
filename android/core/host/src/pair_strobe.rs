//! One strobe board for the frames of two phones (docs/TWO_PHONES.md): each
//! flash comes while every row of both rolling shutters is open.
//!
//! Each phone has a [`Core`] of its own, as with one phone: its frames' pace,
//! its clock against the board's, and how far off its clocks have the flash,
//! which is measured in its pictures, first in phone a's, then in b's. The
//! board's clock is where the two meet. There the stretches in which all of
//! a's rows and all of b's are open are laid on each other, and the flash goes
//! into the middle of the longest overlap, once a frame of a's.
//!
//! The two cameras slide against each other. When the overlap with b's next
//! frame has become the longer one, the flash moves there, by half a period:
//! around that moment a frame of b's gets two flashes, or none. What the board
//! ran is kept ([`Ran`]), and a frame is told of a flash only where exactly
//! one is sure to have come while all its rows were open, and no other can
//! have touched it.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use easyscanner_engine::FrameMeta;
use easyscanner_stream::clock::Fit;
use easyscanner_stream::message::Json;
use serde_json::{Value, json};

use crate::rig::{A, B, EYES};
use crate::flash::{Levels, Luma, Want};
use crate::strobe::{
    AGAIN_NS, ANSWER, Board, Conductor, Core, DOUBT_NS, KEEP_RAN_NS, LASER, Lamps, Light, Line, Moment, Options, Pulse, Reply, Runner, SPARE_NS, Shutter, Train, brightness, by_room, held, lit_for, shown,
};

/// A row is closed for so long between two frames: 33.0 of 33.32 ms are open on the A23.
pub const GAP_NS: i64 = 320_000;
/// How far a flash may be from where it should be, to either side (strobe/README.md, "How well it holds"): it wanders by 0.3 ms
/// rms and, seldom, by twice that.
const OFF_NS: i64 = 400_000;
/// The flash moves to the other overlap once that is so much longer: the clocks' fits waver, and at the turn both are alike.
const MOVE_NS: f64 = 400_000.0;
/// A phone whose frames are so much older than the other's gives none.
const STALE_NS: f64 = 3_000_000_000.0;
/// The driver of a cheap laser module sleeps after 41 ms without its supply, and shows no light in the first millisecond with it.
const DARK_NS: f64 = 40_000_000.0;
const KEEP_US: u32 = 500;

/// The highest whole frame rate, 30 at most, at which one flash fits both shutters whatever their phases (strobe/two.py).
/// `readouts` in ns, `pulse_us` the longest pulse.
pub fn fastest(readouts: [i64; 2], pulse_us: u32) -> u32 {
    let least = readouts[A] + readouts[B] + 2 * GAP_NS + 2 * (pulse_us as i64 * 1000 + 2 * OFF_NS);
    ((1_000_000_000 / least.max(1)) as u32).clamp(1, 30)
}

/// Whom the board flashes for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who {
    /// The flash's moment is being measured in this phone's pictures.
    Measure(usize),
    Both,
    /// The other one is not there.
    Alone(usize),
}

impl Who {
    /// The phone whose frames the train counts.
    fn leads(self) -> usize {
        match self {
            Who::Measure(e) | Who::Alone(e) => e,
            Who::Both => A,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Who::Measure(e) | Who::Alone(e) => EYES[e],
            Who::Both => "ab",
        }
    }
}

/// A train the board ran, on its clock, ns: the moments as they are asked for.
#[derive(Clone, Debug)]
struct Ran {
    pulses: Vec<Pulse>,
    /// The middle of flash number `n0`, and how far apart they are.
    t0: f64,
    n0: i64,
    period: f64,
    /// The board took it then, and goes dark at `until`.
    at: f64,
    until: f64,
    /// Which run of the board's clock all that is on.
    boot: Option<i64>,
}

impl Ran {
    /// The number of a flash at `at`, were there one.
    fn number(&self, at: f64) -> f64 {
        self.n0 as f64 + (at - self.t0) / self.period
    }

    fn middle(&self, n: i64) -> f64 {
        self.t0 + (n - self.n0) as f64 * self.period
    }

    /// Half of the longest pulse of flash `n`; `None` where it has none.
    fn half(&self, n: i64) -> Option<f64> {
        self.pulses.iter().map(|p| p.width(n)).max().filter(|us| *us > 0).map(|us| us as f64 * 500.0)
    }
}

/// A train on its way to the board.
#[derive(Clone, Copy)]
struct Sent {
    who: Who,
    /// The states of the two [`Core`]s it was made from.
    made: [u64; 2],
    /// The board cannot have it before then.
    since: f64,
    n0: i64,
}

/// What a frame saw of the flashes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Seen {
    /// Not known, or not whole.
    Doubt,
    None,
    /// Flash number `n` of the `i`-th train kept, its middle asked for at `at`.
    One { i: usize, n: i64, at: f64 },
}

/// Without a clock or a network of its own, as [`Core`]; [`PairStrobe`] is the thread.
pub struct Pair {
    /// As they are to be now.
    pulses: Vec<Pulse>,
    lamps: Lamps,
    eyes: [Core; 2],
    there: [bool; 2],
    /// Both were there and ready once: from then on one alone is lit too.
    begun: bool,
    /// The board can keep the laser's driver awake; whether that it cannot was said.
    keeps: bool,
    told_keep: bool,
    who: Option<Who>,
    /// b's frame less a's, of the overlap the flash is in, as long as both count on.
    apart: Option<([u64; 2], i64)>,
    overlap_ns: Option<f64>,
    ran: VecDeque<Ran>,
    /// The last train of all, for the flashes' numbers to go on from, and the highest number one of any train may have had.
    last: Option<Ran>,
    highest: i64,
    /// The run of the board's clock before the one it is in, once that is known to be over: a phone may go by it for a while.
    over: Option<i64>,
    sent: Option<Sent>,
    running: Option<Sent>,
    /// What was last said to run.
    told: Option<(Who, [u64; 2])>,
    /// Each flash's moment on a's camera clock, as it was first told.
    moments: BTreeMap<i64, i64>,
    problem: Option<String>,
    said: Vec<(Option<usize>, Option<String>, Value)>,
}

impl Pair {
    /// `most_us`: an LED's longest pulse, as the board has it.
    pub fn new(o: &Options, most_us: u32, keeps: bool) -> Pair {
        let lamps = Lamps::new(o, most_us);
        Pair {
            pulses: lamps.pulses(),
            lamps,
            eyes: [Core::lit(o, most_us), Core::lit(o, most_us)],
            there: [true; 2],
            begun: false,
            keeps,
            told_keep: false,
            who: None,
            apart: None,
            overlap_ns: None,
            ran: VecDeque::new(),
            last: None,
            highest: 0,
            over: None,
            sent: None,
            running: None,
            told: None,
            moments: BTreeMap::new(),
            problem: None,
            said: Vec::new(),
        }
    }

    pub fn frame(&mut self, eye: usize, ts_ns: i64, meta: &FrameMeta) {
        self.eyes[eye].frame(ts_ns, meta);
    }

    pub fn status(&mut self, eye: usize, s: &Json) {
        self.eyes[eye].status(s);
    }

    /// The phone gives no frames any more: the flash is the other's.
    pub fn gone(&mut self, eye: usize) {
        self.there[eye] = false;
    }

    pub fn back(&mut self, eye: usize) {
        self.there[eye] = true;
    }

    fn made(&self) -> [u64; 2] {
        [self.eyes[A].state, self.eyes[B].state]
    }

    /// When a phone's newest frame was read out: the board's clock has passed that by now.
    fn newest(&self, eye: usize) -> Option<f64> {
        let c = &self.eyes[eye];
        let (ts, s, fit) = (c.frames.seen.back()?.1, c.shutter?, c.fit().filter(|f| !self.stopped(f))?);
        Some(fit.to_ref_ns(ts + s.skew_ns + s.exposure_ns) + c.trim_ns as f64)
    }

    /// Whether a phone still goes by a clock of the board's that is no more.
    fn stopped(&self, fit: &Fit) -> bool {
        self.over.is_some() && fit.boot == self.over
    }

    fn now(&self) -> Option<f64> {
        [A, B].into_iter().filter(|&e| self.there[e]).filter_map(|e| self.newest(e)).reduce(f64::max)
    }

    /// Whom to flash for now, or what is waited for.
    fn whom(&self) -> Result<Who, String> {
        let now = self.now();
        let ready = [A, B].map(|e| {
            if !self.there[e] {
                return Err("it is not there".to_string());
            }
            if self.stopped(&self.eyes[e].ready()?.2) {
                return Err("the board started anew: reading its clock".into());
            }
            match self.newest(e).zip(now) {
                Some((own, now)) if now - own > STALE_NS => Err(format!("no frame for {:.0} s", (now - own) / 1e9)),
                _ => Ok(()),
            }
        });
        let why = |e: usize| format!("phone {}: {}", EYES[e], ready[e].as_ref().err().map_or("", String::as_str));
        if self.there == [true; 2]
            && !self.begun
            && let Some(e) = [A, B].into_iter().find(|&e| ready[e].is_err())
        {
            return Err(why(e));
        }
        let can: Vec<usize> = [A, B].into_iter().filter(|&e| ready[e].is_ok()).collect();
        match can[..] {
            [] => Err([A, B].into_iter().filter(|&e| self.there[e]).map(why).next().unwrap_or_else(|| "no phone is there".into())),
            [e, ..] if !self.eyes[e].measured() => Ok(Who::Measure(e)),
            [_, e] if !self.eyes[e].measured() => Ok(Who::Measure(e)),
            [e] => Ok(Who::Alone(e)),
            _ => {
                let [a, b] = [A, B].map(|e| self.eyes[e].fit().and_then(|f| f.boot));
                match &self.last {
                    // the board started anew, and one of them has not heard of it yet
                    Some(l) if a != b => Ok(Who::Alone(if a == l.boot { B } else { A })),
                    _ => Ok(Who::Both),
                }
            }
        }
    }

    fn longest_ns(&self) -> i64 {
        self.pulses.iter().map(|p| p.longest() as i64 * 1000).max().unwrap_or(0)
    }

    /// The LEDs' pulses as the pictures of whoever is lit ask for them: neither phone gets more than suits it.
    fn regulate(&mut self, who: Who, due: bool) {
        let of = match who {
            Who::Both => vec![A, B],
            Who::Alone(e) => vec![e],
            Who::Measure(_) => return,
        };
        let eyes = &self.eyes;
        let lead = &eyes[who.leads()];
        let (Some((newest, line)), true) = (lead.frames.seen.back().zip(lead.ready().ok()).map(|(f, r)| (f.1, r.0)), of.iter().all(|&e| eyes[e].lit)) else { return };
        // each on its own camera's clock
        let want = |two: Option<f64>, most: f64| of.iter().filter_map(|&e| eyes[e].light.want(eyes[e].frames.seen.back()?.1, two, most)).reduce(Want::both);
        // the laser's pulse has to fit as well, and no LED's needs to be longer. Without one, what the last train left room for
        let laser = self.pulses.iter().filter(|p| !p.is_led()).map(|p| p.longest() as f64).reduce(f64::max);
        let open_us = laser.or(self.overlap_ns.map(|ns| (ns - SPARE_NS as f64) / 1000.0)).unwrap_or(self.longest_ns() as f64 / 1000.0);
        let Some(w) = self.lamps.turn(want, open_us, line.period, newest, due) else { return };
        self.pulses = self.lamps.pulses();
        let light = json!({"a": eyes[A].light.describe(), "b": eyes[B].light.describe()});
        self.said.push((None, None, self.lamps.told(&w, light)));
        self.eyes.iter_mut().for_each(|e| e.pulses.clone_from(&self.pulses));
    }

    /// The flashes are numbered on from those of the last train: whosever frames it counted, and wherever in them the flash was.
    fn count(&mut self, eye: usize, line: &Line, fit: &Fit, aim_ns: i64) {
        let Some(last) = &self.last else { return };
        if last.boot != fit.boot {
            // between two runs of the board's clock nothing tells how many flashes would have come
            self.eyes[eye].offset = self.highest + 1 - line.n0;
            return;
        }
        // the board lets half a period pass between two trains' flashes: two that are nearer than that are never both there, so
        // the nearest number is right for either
        let at = fit.to_ref_ns(line.time_ns(line.n0) + aim_ns) + self.eyes[eye].trim_ns as f64;
        self.eyes[eye].offset = last.number(at).round() as i64 - line.n0;
    }

    fn alone(&mut self, eye: usize) -> Result<Train, String> {
        let (line, s, fit) = self.eyes[eye].ready()?;
        self.overlap_ns = None;
        self.apart = None;
        self.eyes[eye].aim_ns = None;
        self.count(eye, &line, &fit, s.middle_ns());
        self.eyes[eye].train().map_err(|why| format!("phone {}: {why}", EYES[eye]))
    }

    fn both(&mut self) -> Result<Train, String> {
        let [(la, sa, fa), (lb, sb, fb)] = [self.eyes[A].ready()?, self.eyes[B].ready()?];
        if fa.boot != fb.boot {
            return Err("the board started anew: reading its clock".into());
        }
        let trims = [self.eyes[A].trim_ns as f64, self.eyes[B].trim_ns as f64];
        let all_open = |line: &Line, s: &Shutter, fit: &Fit, trim: f64, n: i64| {
            let ts = line.time_ns(n);
            (fit.to_ref_ns(ts + s.skew_ns) + trim, fit.to_ref_ns(ts + s.exposure_ns) + trim)
        };
        // as it is in the middle of the time this train will run for
        let n = la.n0 + (0.7 * AGAIN_NS as f64 / la.period).round() as i64;
        let of_a = all_open(&la, &sa, &fa, trims[A], n);
        let overlap = |m: i64| {
            let of_b = all_open(&lb, &sb, &fb, trims[B], m);
            (of_a.0.max(of_b.0), of_a.1.min(of_b.1))
        };
        let long = |m: i64| overlap(m).1 - overlap(m).0;
        let near = lb.number(fb.to_camera_ns(of_a.0 - trims[B]) as i64);
        let mut m = (near - 2..=near + 2).max_by(|&x, &y| long(x).total_cmp(&long(y))).expect("some");
        let made = self.made();
        if let Some((of, apart)) = self.apart
            && of == made
            && long(n + apart) + MOVE_NS >= long(m)
        {
            m = n + apart;
        }
        let ms = |ns: f64| ns / 1e6;
        let longest = self.longest_ns();
        let open = overlap(m);
        if open.1 - open.0 < (longest + SPARE_NS) as f64 {
            return Err(format!(
                "every row of both phones is open together for {:.1} ms at most as they stand now, too little for a {:.1} ms pulse (exposed for {:.1} and {:.1} ms, read out in {:.1} and {:.1}): at {} frames a second it is enough at any time",
                ms(open.1 - open.0).max(0.0),
                ms(longest as f64),
                ms(sa.exposure_ns as f64),
                ms(sb.exposure_ns as f64),
                ms(sa.skew_ns as f64),
                ms(sb.skew_ns as f64),
                fastest([sa.skew_ns, sb.skew_ns], (longest / 1000) as u32)
            ));
        }
        if self.apart.is_some_and(|(of, apart)| of == made && apart != m - n) {
            self.said.push((None, None, json!({"what": "moved", "overlap_ms": round2(ms(open.1 - open.0))})));
        }
        self.apart = Some((made, m - n));
        self.overlap_ns = Some(open.1 - open.0);
        let aim = fa.to_camera_ns((open.0 + open.1) / 2.0 - trims[A]).round() as i64 - la.time_ns(n);
        self.eyes[A].aim_ns = Some(aim);
        self.count(A, &la, &fa, aim);
        self.eyes[A].train().map_err(|why| format!("phone a: {why}"))
    }

    /// A frame's rows on the board's clock: the first opens, all are open, the first closes, the last closes.
    fn rows(&self, eye: usize, ts_ns: i64) -> Option<[f64; 4]> {
        let c = &self.eyes[eye];
        let (s, fit) = (c.shutter?, c.fit()?);
        Some([0, s.skew_ns, s.exposure_ns, s.skew_ns + s.exposure_ns].map(|ns| fit.to_ref_ns(ts_ns + ns) + c.trim_ns as f64))
    }

    /// A train is on its way that may light this frame: the board's answer will tell.
    pub fn waits(&self, eye: usize, ts_ns: i64) -> bool {
        self.sent.is_some_and(|s| !matches!(s.who, Who::Measure(_)) && self.rows(eye, ts_ns).is_some_and(|r| r[3] > s.since))
    }

    /// What lit the frame, by the trains the board ran.
    fn saw(&self, eye: usize, ts_ns: i64) -> Seen {
        let doubt = DOUBT_NS as f64;
        let (Some([opens, all, closes, over]), Some(first)) = (self.rows(eye, ts_ns), self.ran.front()) else { return Seen::Doubt };
        // its own clock may still be the board's from before it started anew
        if self.eyes[eye].fit().is_none_or(|f| f.boot != first.boot) {
            return Seen::Doubt;
        }
        // what ran before the first train is not known, nor what one on its way does
        if opens < first.at + doubt || self.sent.is_some_and(|s| over > s.since) {
            return Seen::Doubt;
        }
        let mut seen = Seen::None;
        // when the last flash of the trains before may have ended
        let mut dark = first.at;
        for (i, r) in self.ran.iter().enumerate() {
            let next = self.ran.get(i + 1).map_or(f64::INFINITY, |n| n.at);
            let from = r.number(opens).floor() as i64 - 1;
            let to = r.number(over).ceil() as i64 + 1;
            for n in from..=to {
                let (Some(h), at) = (r.half(n), r.middle(n)) else { continue };
                let (begins, ends) = (at - h, at + h);
                if ends <= opens || begins >= over || begins < r.at - doubt || begins > next + doubt || begins > r.until {
                    continue;
                }
                // a new train begins half a period after the last light at the earliest; the shorter pulses begin later, up to
                // the middle, and the next train may come between
                let sure = begins > r.at + doubt && begins > dark + r.period / 2.0 + doubt && at < next - doubt && ends < r.until;
                let whole = begins >= all && ends <= closes;
                if !sure || !whole || seen != Seen::None {
                    return Seen::Doubt;
                }
                seen = Seen::One { i, n, at };
            }
            // its last flash
            let n = r.number(next.min(r.until) + doubt).floor() as i64;
            if let Some(ends) = (n - 100..=n + 1).rev().filter_map(|n| Some((r.middle(n) - r.half(n)?, r.middle(n) + r.half(n)?))).find(|f| f.0 < next.min(r.until) + doubt) {
                dark = dark.max(ends.1);
            }
        }
        seen
    }

    /// What the flash did in the frame at `ts_ns`, added to `meta`, and when the frame was.
    pub fn light(&mut self, eye: usize, ts_ns: i64, meta: &mut FrameMeta) -> Moment {
        if self.who == Some(Who::Measure(eye)) {
            self.eyes[eye].light(ts_ns, meta);
        } else if let Some((n, at)) = self.lit(eye, ts_ns, meta) {
            return Moment { n: Some(n), t_ns: self.moment(n, at) };
        }
        Moment { n: None, t_ns: self.middle(eye, ts_ns) }
    }

    /// The flash that exposed the frame, and when it was asked for; what it did is added to `meta`.
    ///
    /// A frame the room exposes has none, though the flash is known that fell into it: each of its rows was open for nearly the whole
    /// frame, the other phone's up to half a frame earlier or later, 33 ms at 15 a second, and the camera moves meanwhile. The poses
    /// told by two such pictures are not of one moment, and one number for both would say they are. The laser's line is of the
    /// flash all the same, but where the camera was then neither picture tells. So each goes by itself, and [`Pair::unjoined`] says
    /// why.
    fn lit(&mut self, eye: usize, ts_ns: i64, meta: &mut FrameMeta) -> Option<(i64, f64)> {
        let laser = self.pulses.iter().find(|p| !p.is_led()).copied();
        let (i, n, at) = match self.saw(eye, ts_ns) {
            Seen::Doubt => return None,
            Seen::None => {
                meta.laser = laser.map(|_| false);
                return None;
            }
            Seen::One { i, n, at } => (i, n, at),
        };
        meta.laser = laser.map(|p| p.fires(n));
        let c = &self.eyes[eye];
        let long = lit_for(&self.ran[i].pulses, n).filter(|_| c.lit)?;
        meta.flash_at_ns = Some(c.fit()?.to_camera_ns(at - c.trim_ns as f64).round() as i64 - ts_ns);
        meta.flash_ns = Some(long as i64 * 1000);
        Some((n, at))
    }

    /// The moment of flash `n` on a's camera clock, the same whoever asks.
    fn moment(&mut self, n: i64, at: f64) -> Option<i64> {
        if !self.moments.contains_key(&n) {
            let c = &self.eyes[A];
            let fit = c.fit().filter(|f| self.ran.front().is_some_and(|r| r.boot == f.boot))?;
            self.moments.insert(n, fit.to_camera_ns(at - c.trim_ns as f64).round() as i64);
            if self.moments.len() > 256 {
                self.moments.pop_first();
            }
        }
        self.moments.get(&n).copied()
    }

    /// The middle of a frame's own exposure on a's camera clock.
    fn middle(&self, eye: usize, ts_ns: i64) -> Option<i64> {
        let t = ts_ns + self.eyes[eye].shutter?.middle_ns();
        if eye == A {
            return Some(t);
        }
        let (a, b) = (self.eyes[A].fit()?, self.eyes[B].fit()?);
        let trims = (self.eyes[B].trim_ns - self.eyes[A].trim_ns) as f64;
        (a.boot == b.boot).then(|| a.to_camera_ns(b.to_ref_ns(t) + trims).round() as i64)
    }

    /// Why no frame of the one phone is of the same moment as one of the other's, though one flash serves both.
    fn unjoined(&self) -> Option<String> {
        if self.who != Some(Who::Both) {
            return None;
        }
        let why = if self.pulses.iter().any(Pulse::is_led) {
            // as measured at the start, or as the pictures have shown since
            let dim: Vec<&str> = [A, B].into_iter().filter(|&e| !self.eyes[e].lit || self.eyes[e].light.is_outshone()).map(|e| EYES[e]).collect();
            if dim.is_empty() {
                return None;
            }
            // how long a regulated one is nobody gives
            let or = if self.lamps.auto() { "" } else { ", or give the LEDs longer pulses (--flash)" };
            format!("the room outshines the flash in the pictures of phone {}: darken it{or}", dim.join(" and "))
        } else {
            "no LED flashes, the room exposes the pictures: give one a pulse (--flash a=300)".into()
        };
        Some(format!("the two phones are not joined, each goes by itself: {why}"))
    }

    /// How bright the picture of a frame is that a flash lit ([`Pair::light`]). Where the room lit it and not that flash, `meta` says that,
    /// and the frame goes by itself, as any that the room exposes.
    pub fn shows(&mut self, eye: usize, ts_ns: i64, meta: &mut FrameMeta, m: Moment, l: &Levels) -> Moment {
        let (Some(n), Some(ns)) = (m.n, meta.flash_ns) else { return m };
        let (by_flash, told) = shown(&mut self.eyes[eye].light, &self.lamps, ts_ns, n, (ns / 1000) as u32, l);
        if let Some((text, mut line)) = told {
            line["not_joined"] = json!(self.unjoined());
            self.said.push((Some(eye), Some(format!("phone {}: {text}", EYES[eye])), line));
        }
        if by_flash {
            return m;
        }
        by_room(meta, l);
        Moment { n: None, t_ns: self.middle(eye, ts_ns) }
    }

    /// Whether [`Pair::picture`] has a use for the frame.
    pub fn wants(&self, eye: usize, ts_ns: i64) -> bool {
        self.who == Some(Who::Measure(eye)) && self.eyes[eye].wants(ts_ns)
    }

    pub fn picture(&mut self, eye: usize, ts_ns: i64, brightness: &[f32]) {
        self.eyes[eye].picture(ts_ns, brightness);
    }

    /// What there is to tell since the last time: of which phone, for a person, and for the log.
    pub fn said(&mut self) -> Vec<(Option<usize>, Option<String>, Value)> {
        let mut all = Vec::new();
        for (e, name) in EYES.iter().enumerate() {
            all.extend(self.eyes[e].said().into_iter().map(|(text, line)| (Some(e), Some(format!("phone {name}: {text}")), line)));
        }
        all.append(&mut self.said);
        all
    }

    pub fn describe(&self) -> Value {
        let state = match (&self.problem, self.who, self.running) {
            (Some(_), ..) | (None, None, _) => "waiting",
            (None, Some(Who::Measure(_)), _) => "measuring",
            (None, _, Some(_)) => "running",
            _ => "waiting",
        };
        let flash = self.lamps.describe();
        // the two share the pair's lamps: what each core has of its own is what it began with
        let eye = |e: usize| {
            let mut d = self.eyes[e].describe();
            d["flash"]["us"] = flash["us"].clone();
            d
        };
        json!({
            "state": state, "problem": self.problem.clone().or_else(|| self.unjoined()), "by": self.who.map(Who::name), "overlap_ms": self.overlap_ns.map(|o| round2(o / 1e6)),
            "flash": flash, "a": eye(A), "b": eye(B),
        })
    }

    /// The board runs a train of another kind than before: that is said.
    fn tell(&mut self, s: &Sent, t: &Train) {
        if self.told.replace((s.who, s.made)) == Some((s.who, s.made)) {
            return;
        }
        let good = |e: usize| self.eyes[e].fit().map_or("?".into(), |f| format!("{:.2}", f.min_rtt_us / 2000.0));
        let every = t.period_ns as f64 / 1e6;
        let mut text = match s.who {
            Who::Both => format!(
                "flashing in step: both phones, a flash every {every:.4} ms, every row of both open for {:.1} ms of it, clocks good to {} and {} ms",
                self.overlap_ns.unwrap_or(0.0) / 1e6,
                good(A),
                good(B)
            ),
            Who::Alone(e) | Who::Measure(e) => format!("flashing in step: phone {} alone, a flash every {every:.4} ms, clock good to {} ms", EYES[e], good(e)),
        };
        let of = if s.who == Who::Both { vec![A, B] } else { vec![s.who.leads()] };
        let laser = self.pulses.iter().find(|p| !p.is_led());
        let dim: Vec<&str> = of.iter().filter(|&&e| !self.eyes[e].lit || !self.pulses.iter().any(Pulse::is_led)).map(|&e| EYES[e]).collect();
        if laser.is_some() && !dim.is_empty() {
            text += &format!("; no LED lights the frames of phone {}, so its line is placed by the shutter: hold still", dim.join(" and "));
        }
        let unjoined = self.unjoined();
        if let Some(why) = &unjoined {
            text += &format!("; {why}");
        }
        let each = |f: &dyn Fn(&Core) -> Value| json!({"a": f(&self.eyes[A]), "b": f(&self.eyes[B])});
        let line = json!({
            "what": "running", "by": s.who.name(), "period_ns": t.period_ns, "overlap_ms": self.overlap_ns.map(|o| round2(o / 1e6)),
            "trim_us": each(&|c| json!(c.trim_ns / 1000)), "lit": each(&|c| json!(c.lit)),
            "laser": laser.map(|p| json!({"every": p.every, "phase": p.phase})), "not_joined": unjoined,
        });
        self.said.push(((s.who != Who::Both).then(|| s.who.leads()), Some(text), line));
    }
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

impl Conductor for Pair {
    fn next(&mut self) -> Option<Train> {
        let who = match self.whom() {
            Ok(w) => w,
            Err(why) => {
                self.problem = Some(why);
                return None;
            }
        };
        self.begun = true;
        if self.who.replace(who) != Some(who) {
            self.running = None;
        }
        let since = self.now()?;
        let made = self.made();
        if let Who::Measure(e) = who {
            // by the phone's own frames, as with one; what the other one sees meanwhile is nobody's
            self.ran.clear();
            let t = self.eyes[e].next();
            self.problem = self.eyes[e].problem.as_ref().map(|why| format!("phone {}: {why}", EYES[e]));
            self.sent = t.as_ref().map(|_| Sent { who, made, since, n0: 0 });
            return t;
        }
        // one phone's new state does not matter to the other's train
        let same = |r: &Sent| match who {
            Who::Both => r.made == made,
            w => r.made[w.leads()] == made[w.leads()],
        };
        let due = !self.running.is_some_and(|r| r.who == who && same(&r) && since - r.since < AGAIN_NS as f64);
        self.regulate(who, due);
        if !due && self.ran.back().is_some_and(|r| r.pulses == self.pulses) {
            return None;
        }
        let t = match who {
            Who::Alone(e) => self.alone(e),
            _ => self.both(),
        };
        let t = match t {
            Ok(t) => t,
            Err(why) => {
                self.problem = Some(why);
                self.running = None;
                return None;
            }
        };
        self.problem = None;
        let lead = &self.eyes[who.leads()];
        let (line, _, fit) = lead.ready().ok()?;
        let n0 = line.number(fit.to_camera_ns(t.t0_us as f64 * 1000.0).round() as i64) + lead.offset;
        self.sent = Some(Sent { who, made, since, n0 });
        Some(t)
    }

    fn woken(&mut self) {
        // the laser was on for tens of milliseconds, and no LED
        self.ran.clear();
    }

    fn keep_us(&mut self, t: &Train) -> Option<u32> {
        let (p, _) = t.pulses.iter().find(|(p, _)| p.output == LASER)?;
        let dark_ns = p.every as f64 * t.period_ns as f64 - p.longest() as f64 * 1000.0;
        if dark_ns <= DARK_NS || p.every != 1 || p.widths.steps().len() != 1 {
            return None;
        }
        if !self.keeps && !self.told_keep {
            self.told_keep = true;
            let text = format!(
                "the laser is dark for {:.0} ms between two flashes and this board cannot keep its driver awake (its firmware knows no keep): a cheap module goes to sleep after 41 ms, and shows no line",
                dark_ns / 1e6
            );
            self.said.push((None, Some(text), json!({"what": "no keep", "dark_ms": round2(dark_ns / 1e6)})));
        }
        self.keeps.then_some(KEEP_US)
    }

    fn posted(&mut self, t: &Train, r: &Reply) {
        let Some(s) = self.sent.take() else { return };
        if let Who::Measure(e) = s.who {
            self.eyes[e].posted(t, r);
            if t.boot != Some(r.boot) {
                self.over = t.boot;
            }
            return;
        }
        if t.boot != Some(r.boot) {
            // another clock than the one the train was made for
            self.failed("the board started anew".into());
            self.over = t.boot;
            return;
        }
        let Some((p, delay)) = t.pulses.first() else { return };
        let ran = Ran {
            pulses: t.pulses.iter().map(|p| p.0).collect(),
            t0: (t.t0_us + *delay as i64) as f64 * 1000.0 + p.longest() as f64 * 500.0,
            n0: s.n0,
            period: t.period_ns as f64,
            at: r.now_us as f64 * 1000.0,
            until: r.until_us as f64 * 1000.0,
            boot: t.boot,
        };
        if let Some(l) = self.last.as_ref().filter(|l| l.boot != t.boot) {
            self.over = l.boot;
            self.ran.clear();
        }
        self.highest = self.highest.max(ran.number(ran.until).ceil() as i64);
        self.ran.push_back(ran.clone());
        while self.ran.get(1).is_some_and(|r| ran.at - r.at > KEEP_RAN_NS as f64) {
            self.ran.pop_front();
        }
        self.last = Some(ran);
        self.running = Some(s);
        self.tell(&s, t);
    }

    fn failed(&mut self, why: String) {
        if let Some(Sent { who: Who::Measure(e), .. }) = self.sent.take() {
            self.eyes[e].failed(why.clone());
        }
        // what the board does now is not known
        self.ran.clear();
        self.running = None;
        self.problem = Some(why);
    }
}

/// The board run in step with two streams, until stopped or dropped.
pub struct PairStrobe {
    core: Arc<Mutex<Pair>>,
    runner: Runner,
}

impl PairStrobe {
    pub fn start(board: Board, o: &Options) -> Result<PairStrobe, String> {
        let (o, most_us, told) = board.fit(o, true);
        let mut core = Pair::new(&o, most_us, board.keeps);
        core.said = told.into_iter().map(|(text, line)| (None, Some(text), line)).collect();
        let core = Arc::new(Mutex::new(core));
        let runner = Runner::start(board, core.clone())?;
        Ok(PairStrobe { core, runner })
    }

    pub fn gone(&self, eye: usize) {
        held(&self.core).gone(eye);
    }

    pub fn back(&self, eye: usize) {
        held(&self.core).back(eye);
    }

    /// The streams are ending: what runs is not told again.
    pub fn ending(&self) {
        let mut c = held(&self.core);
        [A, B].into_iter().for_each(|e| c.gone(e));
    }

    pub fn describe(&self) -> Value {
        held(&self.core).describe()
    }

    pub fn said(&self) -> Vec<(Option<usize>, Option<String>, Value)> {
        held(&self.core).said()
    }

    /// Dark, and no more trains.
    pub fn stop(&self) {
        self.runner.stop();
    }
}

/// What a frame is written down with: whose it is, its own time, and when it was.
pub type Heard = Box<dyn Fn(usize, i64, Moment) + Send + Sync>;

/// One of the two streams' side of a [`PairStrobe`].
pub struct Side {
    pub strobe: Arc<PairStrobe>,
    pub eye: usize,
    pub heard: Heard,
}

impl Light for Side {
    fn frame(&self, ts_ns: i64, meta: &FrameMeta) {
        held(&self.strobe.core).frame(self.eye, ts_ns, meta);
    }

    fn status(&self, s: &Json) {
        held(&self.strobe.core).status(self.eye, s);
    }

    fn decoded(&self, ts_ns: i64, luma: Luma, meta: &mut FrameMeta) -> Option<Moment> {
        let t = std::time::Instant::now();
        while held(&self.strobe.core).waits(self.eye, ts_ns) && t.elapsed() < ANSWER {
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut core = held(&self.strobe.core);
        if core.wants(self.eye, ts_ns) {
            core.picture(self.eye, ts_ns, &brightness(luma));
        }
        let m = core.light(self.eye, ts_ns, meta);
        drop(core);
        let m = if m.n.is_some() {
            let levels = Levels::of(luma);
            held(&self.strobe.core).shows(self.eye, ts_ns, meta, m, &levels)
        } else {
            m
        };
        (self.heard)(self.eye, ts_ns, m);
        Some(m)
    }

    fn seen(&self, ts_ns: i64, far_mm: Option<f64>, px_s: Option<f64>, width: usize) {
        held(&self.strobe.core).eyes[self.eye].light.seen(ts_ns, far_mm, px_s, width);
    }

    fn describe(&self) -> Value {
        self.strobe.describe()
    }

    /// Told once for both, by the pair.
    fn said(&self) -> Vec<(String, Value)> {
        Vec::new()
    }

    fn stop(&self) {
        self.strobe.gone(self.eye);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use easyscanner_stream::clock::Exchange;
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    /// The board as its firmware runs trains (strobe/firmware): a pulse under way is ended, and a new train's first comes half a
    /// period after the last light at the earliest.
    #[derive(Default)]
    struct TheBoard {
        train: Option<(Train, i64, i64)>,
        /// Each pulse there was: its output, from when to when, us.
        pulses: Vec<(char, i64, i64)>,
        shown_us: i64,
        dark_us: i64,
        trains: usize,
    }

    impl TheBoard {
        fn run_to(&mut self, to_us: i64) {
            let Some((t, from, until)) = self.train.clone() else {
                self.shown_us = to_us;
                return;
            };
            let first = (self.shown_us - t.t0_us) * 1000 / t.period_ns as i64 - 2;
            let last = (to_us - t.t0_us) * 1000 / t.period_ns as i64 + 1;
            for n in first..=last {
                for (p, delay) in &t.pulses {
                    let width = p.width(n) as i64;
                    let start = t.t0_us + n * t.period_ns as i64 / 1000 + *delay as i64 + (p.longest() as i64 - width) / 2;
                    if width > 0 && start > self.shown_us && start <= to_us && start >= from && start < until {
                        self.pulses.push((p.output, start, start + width));
                        self.dark_us = self.dark_us.max(start + width);
                    }
                }
            }
            self.shown_us = to_us;
        }

        fn take(&mut self, t: Train, now_us: i64) -> Reply {
            self.run_to(now_us);
            let from = now_us.max(self.dark_us + t.period_ns as i64 / 2000);
            self.train = Some((t, from, now_us + 2_000_000));
            self.trains += 1;
            Reply { boot: 5, now_us, until_us: now_us + 2_000_000 }
        }
    }

    /// One phone's camera and its clock against the board's.
    #[derive(Clone, Debug)]
    struct Phone {
        /// The board's clock is this far ahead of the camera's, and this much faster.
        ahead_ns: f64,
        drift: f64,
        /// One way of an exchange takes this much longer, and an LED lights this late.
        lopsided_ns: i64,
        period_ns: f64,
        first_ns: i64,
        shutter: Shutter,
        /// Every so many-th frame is lost.
        loses: i64,
        /// It gives no frames between these times of the board, s.
        away: (f64, f64),
        /// From then on it cannot ask for the board's clock, s.
        deaf: f64,
    }

    const LED_LATE_NS: i64 = 150_000;

    impl Phone {
        fn board_ns(&self, cam_ns: f64) -> f64 {
            cam_ns * (1.0 + self.drift) + self.ahead_ns
        }

        fn camera_ns(&self, board_ns: f64) -> f64 {
            (board_ns - self.ahead_ns) / (1.0 + self.drift)
        }

        fn frame_ns(&self, n: i64) -> i64 {
            self.first_ns + (n as f64 * self.period_ns).round() as i64
        }
    }

    enum Event {
        Arrives(usize, i64),
        Decoded(usize, i64, usize),
        Exchanges(usize),
        Poll,
        Taken(Train),
        Answered(Train, Reply),
        Gone(usize),
        Back(usize),
        Restarts,
    }

    struct World {
        phones: [Phone; 2],
        board: TheBoard,
        random: u64,
        told: Vec<(usize, i64, FrameMeta, Moment)>,
        said: Vec<(Option<usize>, Option<String>, Value)>,
        problems: Vec<String>,
        /// A laser's pulse that is not whole is counted, not refused.
        may_cut: bool,
        /// The room's light, levels.
        room: f64,
        /// The board starts anew at this time, s, its clock with it.
        restarts: Option<f64>,
        /// The flash that would suit each phone's pictures, us, where they are looked at.
        suits_us: [Option<f64>; 2],
    }

    impl World {
        fn new(phones: [Phone; 2], seed: u64) -> World {
            World { phones, board: TheBoard::default(), random: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, told: Vec::new(), said: Vec::new(), problems: Vec::new(), may_cut: false, room: 12.0, restarts: None, suits_us: [None; 2] }
        }

        fn uniform(&mut self) -> f64 {
            self.random ^= self.random << 13;
            self.random ^= self.random >> 7;
            self.random ^= self.random << 17;
            (self.random >> 11) as f64 / (1u64 << 53) as f64
        }

        /// What the board's own clock shows at `us` of the world's, and which run of it that is.
        fn shows(&self, us: i64) -> (i64, i64) {
            match self.restarts.map(|s| 1_000_000 + (s * 1e6) as i64) {
                Some(at) if us >= at => (us - at + 200_000, 6),
                _ => (us, 5),
            }
        }

        fn exchange(&mut self, eye: usize, board_ns: f64) -> Exchange {
            let wait = |r: f64| (900_000.0 + if r > 0.8 { 9e6 * r } else { 1.5e6 * r }) as i64;
            let (r1, r2) = (self.uniform(), self.uniform());
            let p = &self.phones[eye];
            let t = p.camera_ns(board_ns) as i64;
            let (out, back) = (wait(r1) + p.lopsided_ns, wait(r2));
            let (t2, boot) = self.shows((p.board_ns((t + out) as f64) / 1000.0).floor() as i64);
            Exchange { t1_ns: t, t2_us: t2, t3_us: t2 + 200, t4_ns: t + out + 200_000 + back, boot: Some(boot) }
        }

        /// The rows' mean brightness: a dim room, and the LEDs of `a`.
        fn picture(&mut self, eye: usize, ts: i64, rows: usize) -> Vec<f32> {
            let p = self.phones[eye].clone();
            let near: Vec<(f64, f64)> = self.board.pulses.iter().rev().take(24).filter(|p| p.0 == 'a').map(|&(_, a, b)| (p.camera_ns(a as f64 * 1000.0) + LED_LATE_NS as f64, p.camera_ns(b as f64 * 1000.0) + LED_LATE_NS as f64)).collect();
            (0..rows)
                .map(|y| {
                    let open = ts as f64 + p.shutter.skew_ns as f64 * (y as f64 + 0.5) / rows as f64;
                    let close = open + p.shutter.exposure_ns as f64;
                    let lit: f64 = near.iter().map(|(a, b)| (b.min(close) - a.max(open)).max(0.0) / 1e6).sum();
                    let albedo = 0.5 + 0.4 * (y as f64 / 23.0).sin();
                    let noise = self.uniform() + self.uniform() - 1.0;
                    (albedo * (self.room + 200.0 * lit) + noise).round().clamp(0.0, 255.0) as f32
                })
                .collect()
        }

        /// `seconds` of both phones and the thread that drives the board, each at its own pace on the board's clock.
        fn play(&mut self, c: &mut Pair, seconds: f64) {
            let begin = 1e9;
            let end = begin + seconds * 1e9;
            let mut events: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
            // the heap orders the times; what happens then is looked up by number
            let mut store: Vec<Option<Event>> = Vec::new();
            let push = |events: &mut BinaryHeap<Reverse<(i64, usize)>>, store: &mut Vec<Option<Event>>, ns: f64, e: Event| {
                store.push(Some(e));
                events.push(Reverse((ns as i64, store.len() - 1)));
            };
            for eye in [A, B] {
                let p = self.phones[eye].clone();
                let gone = |t: f64| t > begin + p.away.0 * 1e9 && t < begin + p.away.1 * 1e9;
                let mut n = 0;
                loop {
                    let ts = p.frame_ns(n);
                    let over = p.board_ns((ts + p.shutter.skew_ns + p.shutter.exposure_ns) as f64);
                    if over > end {
                        break;
                    }
                    if n % p.loses != p.loses / 2 && !gone(over) {
                        let late = 20e6 + 25e6 * self.uniform();
                        push(&mut events, &mut store, over + late, Event::Arrives(eye, ts));
                    }
                    n += 1;
                }
                if p.away.1 > p.away.0 {
                    push(&mut events, &mut store, begin + p.away.0 * 1e9, Event::Gone(eye));
                    push(&mut events, &mut store, begin + p.away.1 * 1e9, Event::Back(eye));
                }
                let mut t = begin + 0.9e9;
                while t < end {
                    if !gone(t) && t < begin + p.deaf * 1e9 {
                        push(&mut events, &mut store, t, Event::Exchanges(eye));
                    }
                    t += 1e9;
                }
            }
            if let Some(s) = self.restarts {
                push(&mut events, &mut store, begin + s * 1e9, Event::Restarts);
            }
            push(&mut events, &mut store, begin, Event::Poll);
            while let Some(Reverse((now, i))) = events.pop() {
                if now as f64 > end {
                    break;
                }
                let now_ns = now as f64;
                match store[i].take().expect("once") {
                    Event::Arrives(eye, ts) => {
                        let m = self.meta(eye);
                        c.frame(eye, ts, &m);
                        push(&mut events, &mut store, now_ns + 12e6, Event::Decoded(eye, ts, 0));
                    }
                    Event::Decoded(eye, ts, waited) => {
                        if c.waits(eye, ts) && waited < 25 {
                            push(&mut events, &mut store, now_ns + 2e6, Event::Decoded(eye, ts, waited + 1));
                            continue;
                        }
                        self.board.run_to(now / 1000);
                        if c.wants(eye, ts) {
                            let p = self.picture(eye, ts, 540);
                            c.picture(eye, ts, &p);
                        }
                        let mut m = self.meta(eye);
                        let mut when = c.light(eye, ts, &mut m);
                        if let (Some(_), Some(suits_us)) = (when.n, self.suits_us[eye]) {
                            // a plain wall, at 180 of 255 with the flash that suits this phone
                            let v = (255.0 * ((180.0f64 / 255.0).powi(2) * m.flash_ns.unwrap() as f64 / 1000.0 / suits_us).min(1.0).sqrt()).round() as u8;
                            when = c.shows(eye, ts, &mut m, when, &Levels::of(Luma { w: 64, h: 48, y: &[v; 64 * 48], limited: false }));
                        }
                        self.told.push((eye, ts, m, when));
                    }
                    Event::Exchanges(eye) => {
                        let xs: Vec<Exchange> = (0..10).map(|k| self.exchange(eye, now_ns - 0.95e9 + 0.09e9 * k as f64)).collect();
                        c.eyes[eye].exchanged(&xs);
                    }
                    Event::Poll => {
                        self.said.extend(c.said());
                        if let Some(p) = &c.problem
                            && self.problems.last() != Some(p)
                        {
                            self.problems.push(p.clone());
                        }
                        match c.next() {
                            Some(t) => {
                                let there = 1e6 + 12e6 * self.uniform();
                                push(&mut events, &mut store, now_ns + there, Event::Taken(t));
                            }
                            None => push(&mut events, &mut store, now_ns + 30e6, Event::Poll),
                        }
                    }
                    Event::Taken(t) => {
                        // the board takes a train of its clock from before as well, and flashes somewhere
                        let (now_us, boot) = self.shows(now / 1000);
                        let ahead = now / 1000 - now_us;
                        let mut taken = t.clone();
                        taken.t0_us += ahead;
                        let r = self.board.take(taken, now / 1000);
                        let r = Reply { boot, now_us: r.now_us - ahead, until_us: r.until_us - ahead };
                        // now and then the answer takes its time
                        let back = if self.uniform() > 0.95 { 120e6 } else { 1e6 + 12e6 * self.uniform() };
                        push(&mut events, &mut store, now_ns + back, Event::Answered(t, r));
                    }
                    Event::Answered(t, r) => {
                        c.posted(&t, &r);
                        push(&mut events, &mut store, now_ns + 30e6, Event::Poll);
                    }
                    Event::Restarts => {
                        self.board.run_to(now / 1000);
                        self.board.train = None;
                    }
                    Event::Gone(eye) => c.gone(eye),
                    Event::Back(eye) => c.back(eye),
                }
            }
            self.board.run_to(end as i64 / 1000);
            // one that waited for the board's answer here lets the next one by, which a decoder's thread does not
            let phones = &self.phones;
            self.told.sort_by(|x, y| phones[x.0].board_ns(x.1 as f64).total_cmp(&phones[y.0].board_ns(y.1 as f64)));
        }

        fn meta(&self, eye: usize) -> FrameMeta {
            let p = &self.phones[eye];
            FrameMeta { exposure_ns: Some(p.shutter.exposure_ns), skew_ns: Some(p.shutter.skew_ns), duration_ns: Some(p.period_ns as i64), ..FrameMeta::default() }
        }

        /// Every frame said to be lit was, in every row, by the one flash it is said to be, and by nothing else. What it came to.
        fn check(&self) -> Told {
            let mut t = Told { least_ns: f64::INFINITY, ..Told::default() };
            // number -> the pulse, by when it began
            let mut flashes: BTreeMap<i64, i64> = BTreeMap::new();
            let first = [A, B].map(|e| self.told.iter().position(|x| x.0 == e && x.3.n.is_some()).unwrap_or(usize::MAX));
            let mut last = [i64::MIN; 2];
            for (i, (eye, ts, m, when)) in self.told.iter().enumerate() {
                let p = &self.phones[*eye];
                let s = p.shutter;
                let on_board = |ns: i64| p.board_ns((ts + ns) as f64) / 1000.0;
                // a board that has stopped is found out when it is told again, twice a second: until then it is believed to flash
                if self.restarts.is_some_and(|at| (at - 0.1..at + 0.7).contains(&(on_board(0) / 1e6 - 1.0))) {
                    if let Some(n) = when.n {
                        assert!(n > last[*eye], "the numbers grow");
                        last[*eye] = n;
                    }
                    continue;
                }
                let (opens, over) = (on_board(0), on_board(s.skew_ns + s.exposure_ns));
                let from = self.board.pulses.partition_point(|x| (x.1 as f64) < opens - 20_000.0);
                let touch: Vec<&(char, i64, i64)> =
                    self.board.pulses[from..].iter().take_while(|x| (x.1 as f64) < over + 1000.0).filter(|x| x.2 as f64 + LED_LATE_NS as f64 / 1000.0 > opens && (x.1 as f64) < over).collect();
                let of = |o: char| touch.iter().filter(|x| x.0 == o).copied().collect::<Vec<_>>();
                if let Some(laser) = m.laser {
                    assert_eq!(!of('d').is_empty(), laser, "the laser in {}'s frame at {ts}", EYES[*eye]);
                }
                if i > first[A].max(first[B]) {
                    t.frames[*eye] += 1;
                }
                let Some(n) = when.n else {
                    // it is in its place among a's frames all the same, but for what the clocks cannot know before they are measured
                    if let Some(t) = when.t_ns {
                        let own = self.phones[A].camera_ns(p.board_ns((ts + s.middle_ns()) as f64));
                        assert!((t as f64 - own).abs() < 2.5e6, "{}'s frame at {ts} is {} ms off", EYES[*eye], (t as f64 - own) / 1e6);
                    }
                    continue;
                };
                let lit = of('a');
                assert_eq!(lit.len(), 1, "{}'s frame at {ts} was told of flash {n} and saw {touch:?}", EYES[*eye]);
                let &(_, a, b) = lit[0];
                let late = LED_LATE_NS as f64 / 1000.0;
                let (from, to) = (a as f64 + late - on_board(s.skew_ns), on_board(s.exposure_ns) - (b as f64 + late));
                assert!(from >= 0.0 && to >= 0.0, "{}'s frame at {ts}: {from} and {to} us from the edges", EYES[*eye]);
                let d = of('d');
                assert_eq!(d.len(), 1);
                let edge = (d[0].1 as f64 + late - on_board(s.skew_ns)).min(on_board(s.exposure_ns) - (d[0].2 as f64 + late));
                assert!(edge >= 0.0 || self.may_cut, "{}'s frame at {ts}: the laser {edge} us from the edge", EYES[*eye]);
                t.cut += usize::from(edge < 0.0);
                t.least_ns = t.least_ns.min(edge * 1000.0);
                assert_eq!(m.flash_ns, Some((b - a) * 1000), "{}'s frame at {ts}", EYES[*eye]);
                let at = p.camera_ns((a + b) as f64 * 500.0) + LED_LATE_NS as f64 - *ts as f64;
                t.worst_ns = t.worst_ns.max((at - m.flash_at_ns.unwrap() as f64).abs());
                assert!(*flashes.entry(n).or_insert(a) == a, "flash {n} is two");
                assert!(n > last[*eye], "the numbers grow");
                last[*eye] = n;
                if i > first[A].max(first[B]) {
                    t.lit[*eye] += 1;
                }
            }
            let times: Vec<i64> = flashes.values().copied().collect();
            assert!(times.is_sorted(), "and the flashes with them");
            t.shared = flashes.keys().filter(|n| [A, B].iter().all(|e| self.told.iter().any(|x| x.0 == *e && x.3.n == Some(**n)))).count();
            t.flashes = flashes.len();
            t
        }
    }

    #[derive(Default, Debug)]
    struct Told {
        /// Since both were lit first: the frames that came, and those told of a flash.
        frames: [usize; 2],
        lit: [usize; 2],
        flashes: usize,
        shared: usize,
        /// The flash from where it is said to be, and the least a laser's pulse was from the edge of the time every row is open.
        worst_ns: f64,
        least_ns: f64,
        /// Frames of whose laser's pulse some row missed a part.
        cut: usize,
    }

    /// Two phones at `fps`, b's frames `phase` of a period after a's and `ppm` longer.
    fn phones(fps: f64, readouts: [f64; 2], phase: f64, ppm: f64, clocks: [f64; 2]) -> [Phone; 2] {
        let period = 1e9 / fps;
        let one = |e: usize, ahead: f64, drift: f64, period_ns: f64, shift: f64| {
            let mut p = Phone {
                ahead_ns: ahead,
                drift,
                lopsided_ns: [1_400_000, -900_000][e],
                period_ns,
                first_ns: 0,
                shutter: Shutter { exposure_ns: (period - GAP_NS as f64) as i64, skew_ns: (readouts[e] * 1e6) as i64 },
                loses: [7, 11][e],
                away: (0.0, 0.0),
                deaf: f64::INFINITY,
            };
            p.first_ns = p.camera_ns(1e9 + shift) as i64;
            p
        };
        [one(A, -8.7e14, clocks[A], period, 3e6), one(B, -2.18e14, clocks[B], period * (1.0 + ppm * 1e-6), 3e6 + phase * period)]
    }

    fn pulses(s: &[&str]) -> Vec<Pulse> {
        s.iter().map(|s| Pulse::parse(s).unwrap()).collect()
    }

    fn fixed(s: &[&str], measure: bool) -> Options {
        Options { measure, ..Options::new("") }.with(pulses(s), false, None).unwrap()
    }

    #[test]
    fn the_highest_rate_is_two_pys() {
        let ms = |x: f64| (x * 1e6) as i64;
        for (a, b, led, laser) in [(29.65, 29.65, 16, 15), (29.65, 20.0, 19, 17), (29.65, 15.0, 21, 19), (29.65, 10.0, 23, 21), (15.0, 15.0, 30, 26), (10.0, 10.0, 30, 30)] {
            assert_eq!((fastest([ms(a), ms(b)], 300), fastest([ms(a), ms(b)], 2500)), (led, laser), "{a} {b}");
        }
        assert_eq!(fastest([0, 0], 300), 30);
    }

    /// Phases all over the period, clocks up to 60 ppm apart, one way of the exchanges longer than the other, frames lost.
    #[test]
    fn every_frame_told_of_a_flash_was_lit_in_every_row_by_that_one() {
        for (fps, readouts, laser) in [(15.0, [29.65, 29.65], "d=1500"), (15.0, [29.65, 29.65], "d=2500"), (14.0, [29.65, 29.65], "d=2500"), (15.0, [29.65, 15.0], "d=2500"), (20.0, [29.65, 15.0], "d=300"), (19.0, [29.65, 15.0], "d=2500")] {
            let (mut worst, mut least, mut frames, mut lit) = (0.0f64, f64::INFINITY, 0, 0);
            for k in 0..16 {
                let clocks = [(k as f64 - 8.0) * 7e-6, (7.0 - k as f64) * 8e-6];
                let mut w = World::new(phones(fps, readouts, k as f64 / 16.0, 0.0, clocks), k + 1);
                let mut c = Pair::new(&fixed(&["a=300", laser], true), 2500, true);
                w.play(&mut c, 80.0);
                let t = w.check();
                assert!(w.problems.iter().all(|p| p.contains("waiting") || p.contains("reading")), "{:?}", w.problems);
                assert_eq!(w.said.iter().filter(|s| s.2["what"] == "measured").count(), 2, "{:?}", w.said);
                assert!(t.frames[A] as f64 > 30.0 * fps && t.lit.iter().zip(t.frames).all(|(l, f)| *l * 100 >= f * 95), "phase {k}/16 at {fps}: {t:?}");
                worst = worst.max(t.worst_ns);
                least = least.min(t.least_ns);
                frames += t.frames[A] + t.frames[B];
                lit += t.lit[A] + t.lit[B];
            }
            eprintln!(
                "{fps} fps, {readouts:?} ms, {laser}: {lit} of {frames} frames told lit ({:.2} % in doubt), the flash {:.2} ms from where it is said to be, the laser's pulse {:.2} ms inside the window at the least",
                100.0 * (1.0 - lit as f64 / frames as f64),
                worst / 1e6,
                least / 1e6
            );
            assert!(worst < 700_000.0, "{worst}");
        }
    }

    /// Two A23 at 15 frames a second, held where both overlaps are equally short, 3.4 ms: forty runs, and a laser's pulse of 2.5 ms
    /// is 0.1 ms and more inside the time every row is open. Over Wi-Fi a flash was once 0.65 ms off (strobe/README.md): one of
    /// 1.8 ms bears that too.
    #[test]
    fn at_the_worst_phase_the_lasers_pulse_is_whole() {
        let mut least = Vec::new();
        for width in [2500, 1800] {
            let (mut inside, mut frames, mut lit, mut cut) = (f64::INFINITY, 0, 0, 0);
            for seed in 1..=40 {
                let clocks = [(seed as f64 - 20.0) * 3e-6, (seed as f64 * 7.0 % 40.0 - 20.0) * 3e-6];
                let mut w = World::new(phones(15.0, [29.65, 29.65], 0.5, 0.0, clocks), seed);
                w.may_cut = true;
                let mut c = Pair::new(&fixed(&["a=300", &format!("d={width}")], true), 2500, true);
                w.play(&mut c, 80.0);
                let t = w.check();
                inside = inside.min(t.least_ns / 1e6);
                cut += t.cut;
                frames += t.frames[A] + t.frames[B];
                lit += t.lit[A] + t.lit[B];
            }
            // one that is not told of has not passed
            assert!(frames > 40_000 && lit * 100 >= frames * 95, "{width} us: {lit} of {frames}");
            eprintln!("a pulse of {width} us: {inside:.2} ms inside at the least, {cut} of {lit} frames cut, {lit} of {frames} told lit");
            least.push((width, inside, cut));
        }
        assert!(least[0].1 > 0.1 && least[1].1 > 0.4 && least.iter().all(|l| l.2 == 0), "{least:?}");
    }

    /// One phone near and the other far off: the flash is the near one's, and every frame of both is told how long its own was
    /// (`check`), while it changes and with a short and a long one in turn; and goes on so when the board starts anew.
    #[test]
    fn a_flash_that_is_regulated_burns_neither_phones_picture_out() {
        for (two, suits_us, restarts) in [(None, [250.0, 900.0], None), (None, [1200.0, 400.0], None), (Some(4.0), [250.0, 900.0], None), (Some(4.0), [250.0, 900.0], Some(30.0))] {
            let mut w = World::new(phones(14.0, [29.65, 29.65], 0.4, 60.0, [30e-6, -20e-6]), 11);
            w.suits_us = suits_us.map(Some);
            w.restarts = restarts;
            let o = Options::new("").with(pulses(&["a=700", "d=2500"]), true, two).unwrap();
            w.play(&mut Pair::new(&o, 2500, true), 60.0);
            let t = w.check();
            let last: Vec<f64> = w.told.iter().rev().filter_map(|x| x.2.flash_ns).take(60).map(|ns| ns as f64 / 1000.0).collect();
            let (least, most) = last.iter().fold((f64::INFINITY, 0.0f64), |(a, b), us| (a.min(*us), b.max(*us)));
            let suits = suits_us[A].min(suits_us[B]);
            eprintln!("{two:?}, {suits_us:?}: {least} to {most} us, {:?} of {:?} frames told lit, {} trains", t.lit, t.frames, w.board.trains);
            assert!((0.8..1.25).contains(&(least / suits)) && most / suits < if two.is_some() { 2.0 } else { 1.25 }, "{least} {most}");
            // a board that starts anew is followed after some seconds
            let share = if restarts.is_some() { 80 } else { 94 };
            assert!(t.lit.iter().zip(t.frames).all(|(l, f)| *l * 100 >= f * share), "{t:?}");
        }
    }

    /// A lamp is on in what one phone sees, far too bright by the shortest flash there is: that phone's frames go by themselves, as any the
    /// room exposes, and the other's stay with the flash. One flash that stays as it is goes by what was measured at the start.
    #[test]
    fn a_frame_the_room_lit_is_of_no_flash_and_keeps_its_moment() {
        for auto in [true, false] {
            let mut w = World::new(phones(14.0, [29.65, 29.65], 0.4, 0.0, [0.0; 2]), 11);
            w.suits_us = [Some(20.0), Some(900.0)];
            let o = Options::new("").with(pulses(&["a=300", "d=2500"]), auto, None).unwrap();
            let mut c = Pair::new(&o, 2500, true);
            w.play(&mut c, 60.0);
            w.check();
            let last = |e: usize| w.told.iter().rev().filter(move |x| x.0 == e).take(200).collect::<Vec<_>>();
            let lit = [A, B].map(|e| last(e).iter().filter(|x| x.3.n.is_some() && x.2.flash_ns.is_some()).count());
            assert!(if auto { lit[A] == 0 } else { lit[A] > 180 } && lit[B] > 180, "{auto}: {lit:?}");
            assert!(last(A).iter().all(|x| x.3.t_ns.is_some()));
            // and the status says so: why the two are not joined, and how long the flash is by now
            let (d, said) = (c.describe(), w.said.iter().rfind(|s| s.0 == Some(A) && s.2["what"] == "outshone"));
            assert_eq!(said.is_some(), auto);
            assert!([A, B].iter().all(|&e| d[EYES[e]]["flash"]["us"] == d["flash"]["us"]) && (d["flash"]["us"] != json!([300])) == auto, "{d}");
            if let Some(s) = said {
                let problem = d["problem"].as_str().unwrap_or("none");
                assert!(problem.contains("not joined") && problem.contains("pictures of phone a: darken it") && !problem.contains("longer pulses"), "{problem}");
                assert!(s.2["not_joined"] == problem && s.1.as_ref().unwrap().contains("is a lamp on"), "{s:?}");
            } else {
                assert!(d["problem"].is_null(), "{d}");
            }
        }
    }

    /// The cameras' periods 500 ppm apart: in four minutes the phase goes round, and the flash from one overlap to the other.
    #[test]
    fn the_phase_goes_round_and_no_frame_is_told_of_a_wrong_flash() {
        for (fps, readouts, laser, ppm) in [(15.0, [29.65, 29.65], "d=1500", 500.0), (15.0, [29.65, 29.65], "d=2500", 500.0), (14.0, [29.65, 29.65], "d=2500", -500.0), (15.0, [29.65, 15.0], "d=2500", 500.0), (19.0, [29.65, 15.0], "d=2500", -500.0), (15.0, [15.0, 29.65], "d=2500", -500.0)] {
            let mut w = World::new(phones(fps, readouts, 0.3, ppm, [60e-6, -20e-6]), 7);
            let mut c = Pair::new(&fixed(&["a=300", laser], true), 2500, true);
            w.play(&mut c, 260.0);
            let t = w.check();
            let moved = w.said.iter().filter(|s| s.2["what"] == "moved").count();
            eprintln!(
                "{fps} fps, {readouts:?} ms, {laser}, {ppm} ppm: moved {moved} times, {:?} of {:?} told lit, {} of {} flashes in both; {:.2} ms off, {:.2} ms inside",
                t.lit,
                t.frames,
                t.shared,
                t.flashes,
                t.worst_ns / 1e6,
                t.least_ns / 1e6
            );
            assert!((1..=4).contains(&moved), "{moved}");
            assert!(t.lit.iter().zip(t.frames).all(|(l, f)| *l * 100 >= f * 95), "{t:?}");
            assert!(t.shared * 10 > t.flashes * 6, "{t:?}");
        }
    }

    #[test]
    fn a_phone_that_goes_leaves_the_flash_to_the_other_and_shares_it_again() {
        for eye in [A, B] {
            let mut ph = phones(15.0, [29.65, 29.65], 0.6, 80.0, [20e-6, -30e-6]);
            ph[eye].away = (40.0, 55.0);
            let mut w = World::new(ph, 3);
            let mut c = Pair::new(&fixed(&["a=300", "d=1500"], true), 2500, true);
            w.play(&mut c, 90.0);
            let t = w.check();
            let by: Vec<&str> = w.said.iter().filter(|s| s.2["what"] == "running").map(|s| s.2["by"].as_str().unwrap()).collect();
            assert_eq!(by[0], "ab");
            assert!(by.contains(&EYES[1 - eye]) && by.last() == Some(&"ab"), "{by:?}");
            // the other one went on without a hole
            let other: Vec<i64> = w.told.iter().filter(|x| x.0 == 1 - eye && x.3.n.is_some()).map(|x| x.1).collect();
            let hole = other.windows(2).map(|p| p[1] - p[0]).max().unwrap();
            assert!(hole < 1_000_000_000, "{} ms", hole / 1_000_000);
            eprintln!("{} away: {by:?}, {t:?}, the longest hole {} ms", EYES[eye], hole / 1_000_000);
        }
    }

    #[test]
    fn phases_that_leave_no_overlap_are_said_with_the_rate_that_would_do() {
        let mut w = World::new(phones(30.0, [29.65, 29.65], 0.5, 0.0, [0.0; 2]), 5);
        let mut c = Pair::new(&fixed(&["a=300", "d=2500"], false), 2500, true);
        w.play(&mut c, 15.0);
        let why = w.problems.last().unwrap();
        assert!(why.contains("0.0 ms at most") && why.contains("at 15 frames a second"), "{why}");
        assert_eq!((c.describe()["state"].as_str(), w.board.trains), (Some("waiting"), 0));
        assert!(w.told.iter().all(|t| t.3.n.is_none()));
    }

    #[test]
    fn a_short_exposure_and_a_phone_without_the_clock_are_said() {
        let mut ph = phones(15.0, [29.65, 29.65], 0.5, 0.0, [0.0; 2]);
        ph[B].shutter.exposure_ns = 20_000_000;
        let mut w = World::new(ph, 5);
        let mut c = Pair::new(&fixed(&["a=300"], false), 2500, true);
        w.play(&mut c, 12.0);
        assert!(w.problems.last().unwrap().contains("exposed for 66.3 and 20.0 ms, read out in 29.6 and 29.6"), "{:?}", w.problems.last());
        let mut c = Pair::new(&fixed(&["a=300"], false), 2500, true);
        for n in 0..30 {
            for e in [A, B] {
                c.frame(e, w.phones[e].frame_ns(n), &w.meta(e));
            }
        }
        c.status(A, &Json::from_value(json!({"clock": {"exchanges": [], "failed": 3, "last_error": "nothing answers"}})).unwrap());
        assert!(c.next().is_none() && c.describe()["problem"].as_str().unwrap().starts_with("phone a: the phone cannot read the board's clock: nothing answers"));
    }

    #[test]
    fn the_lasers_driver_is_kept_awake_where_it_would_sleep_and_a_board_that_cannot_is_said_once() {
        let train = |period_ns: u32, d: &str| {
            let mut t = Core::new(&pulses(&["a=300", d]), false);
            let p = Phone { period_ns: period_ns as f64, ..phones(15.0, [10.0; 2], 0.0, 0.0, [0.0; 2])[A].clone() };
            let mut w = World::new([p.clone(), p.clone()], 1);
            let xs: Vec<Exchange> = (0..60).map(|k| w.exchange(A, 1e9 + k as f64 * 0.1e9)).collect();
            t.exchanged(&xs);
            (0..60).for_each(|n| t.frame(p.frame_ns(n), &FrameMeta { exposure_ns: Some(period_ns as i64 - 320_000), skew_ns: Some(10_000_000), duration_ns: Some(period_ns as i64), ..FrameMeta::default() }));
            t.train().unwrap()
        };
        let slow = train(66_666_667, "d=2500");
        let mut c = Pair::new(&fixed(&["a=300", "d=2500"], false), 2500, true);
        assert_eq!((c.keep_us(&slow), c.keep_us(&train(33_333_333, "d=2500"))), (Some(KEEP_US), None));
        assert!(c.said().is_empty());
        let mut c = Pair::new(&fixed(&["a=300", "d=2500"], false), 2500, false);
        assert_eq!((c.keep_us(&slow), c.keep_us(&slow)), (None, None));
        let said = c.said();
        assert!(said.len() == 1 && said[0].1.as_ref().unwrap().contains("dark for 64 ms"), "{said:?}");
    }

    #[test]
    fn a_board_that_fails_or_is_another_is_claimed_nothing_of() {
        let mut w = World::new(phones(15.0, [29.65, 15.0], 0.2, 0.0, [0.0; 2]), 9);
        let mut c = Pair::new(&fixed(&["a=300", "d=1500"], false), 2500, true);
        w.play(&mut c, 20.0);
        let (eye, ts, ..) = *w.told.iter().rev().find(|t| t.3.n.is_some()).unwrap();
        let told = |c: &mut Pair| {
            let mut m = w.meta(eye);
            (c.light(eye, ts, &mut m).n, m)
        };
        assert!(told(&mut c).0.is_some());
        c.failed("no answer".into());
        assert_eq!(told(&mut c), (None, w.meta(eye)));
        let t = c.next().unwrap();
        c.posted(&t, &Reply { boot: 6, now_us: 5, until_us: 2_000_005 });
        assert_eq!(told(&mut c), (None, w.meta(eye)));
        assert_eq!(c.describe()["problem"], "the board started anew");
    }

    /// A brown-out: the board's clock begins at nothing, and what was told goes on where it was.
    #[test]
    fn a_board_that_starts_anew_is_followed_and_the_numbers_go_on() {
        for (deaf, restarts) in [(None, 50.0), (Some(A), 50.0), (Some(B), 50.0)] {
            let mut ph = phones(15.0, [29.65, 15.0], 0.3, 40.0, [30e-6, -20e-6]);
            if let Some(e) = deaf {
                ph[e].deaf = restarts;
            }
            let mut w = World::new(ph, 21);
            w.restarts = Some(restarts);
            let mut c = Pair::new(&fixed(&["a=300", "d=2500"], true), 2500, true);
            w.play(&mut c, 100.0);
            // that the numbers grow, each of one flash, is asserted there
            w.check();
            let anew = |x: &&(usize, i64, FrameMeta, Moment)| w.phones[x.0].board_ns(x.1 as f64) > 1e9 + (restarts + 9.0) * 1e9;
            for e in [A, B] {
                let after: Vec<_> = w.told.iter().filter(|x| x.0 == e).filter(anew).collect();
                let lit = after.iter().filter(|x| x.3.n.is_some()).count();
                if deaf == Some(e) {
                    assert_eq!(lit, 0, "nobody knows when {}'s frames are", EYES[e]);
                } else {
                    assert!(lit * 100 > after.len() * 90, "{deaf:?}: {lit} of {} of {}'s", after.len(), EYES[e]);
                }
            }
            if deaf != Some(A) {
                // and each has its moment, later than the one before
                let mut of_a: Vec<(i64, Option<i64>)> = w.told.iter().filter_map(|x| Some((x.3.n?, x.3.t_ns))).collect();
                of_a.sort_unstable();
                assert!(of_a.iter().all(|x| x.1.is_some()) && of_a.is_sorted_by_key(|x| x.1), "{deaf:?}");
            }
            assert!(w.problems.iter().any(|p| p.contains("started anew")), "{:?}", w.problems);
        }
    }

    /// The room exposes the pictures: the flashes are known and the laser told, but no two frames are of one moment, and that is said.
    #[test]
    fn frames_the_room_exposes_are_not_joined_and_that_is_said() {
        for (room, flash, why) in [(170.0, &["a=300", "d=1500"][..], "the room outshines the flash in the pictures of phone a and b"), (12.0, &["d=2500"][..], "no LED flashes")] {
            let mut w = World::new(phones(15.0, [29.65, 15.0], 0.4, 0.0, [0.0; 2]), 4);
            w.room = room;
            let mut c = Pair::new(&fixed(flash, true), 2500, true);
            w.play(&mut c, 60.0);
            let after = &w.told[w.told.len() - 200..];
            assert!(after.iter().all(|t| t.3.n.is_none() && t.3.t_ns.is_some() && t.2.flash_at_ns.is_none()), "{why}");
            assert!(after.iter().filter(|t| t.2.laser == Some(true)).count() > 180, "the laser is told of");
            let (d, said) = (c.describe(), w.said.iter().find(|s| s.2["what"] == "running").unwrap());
            assert_eq!((d["state"].as_str(), d["by"].as_str()), (Some("running"), Some("ab")), "{d}");
            let problem = d["problem"].as_str().unwrap();
            assert!(problem.starts_with("the two phones are not joined") && problem.contains(why), "{problem}");
            assert!(said.1.as_ref().unwrap().contains(problem) && said.2["not_joined"] == problem, "{said:?}");
        }
    }
}
