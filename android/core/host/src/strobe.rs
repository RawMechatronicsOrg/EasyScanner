//! A strobe board (`strobe/README.md`) kept in step with a phone's frames:
//! its LEDs flash in the few milliseconds in which every row of the rolling
//! shutter is open, its laser in some of the frames only.
//!
//! Two clocks matter, and this PC's is not one of them. The phone exchanges
//! times with the board itself (`clock` in `POST /stream/open`,
//! docs/STREAM.md) and sends the exchanges in its `STATUS`; the fit of those
//! ([`clock::fit`]) takes a frame's time on the camera clock to the board's.
//! The camera's frames come at an even pace, so the time of the next ones is
//! the line through the last ones ([`Frames`]).
//!
//! What an exchange cannot show is how much longer one way took than the
//! other, and how late an LED lights: a millisecond or so, the same each
//! time. The picture shows it. Flashed in the middle of the readout, only the
//! rows that were open by then are lit, and the row where the light ends says
//! when the flash was ([`edge`]). [`Core`] measures that once, corrects by
//! it, measures again, and goes on with the pulses asked for.
//!
//! An output's pulses may take different lengths in turn ([`Widths`]): the
//! board goes through them by itself, and what a frame was lit with follows
//! from its number. How long they are may also be found on the way, from the
//! pictures ([`crate::flash`]): then the board is told of others at once, and
//! every frame goes by what the board ran when it was taken.
//!
//! [`Core`] does all of it without a clock or a network of its own;
//! [`Strobe`] is the thread that carries its trains to the board.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use easyscanner_engine::FrameMeta;
use easyscanner_stream::clock::{self, Exchange, Fit};
use easyscanner_stream::message::Json;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::flash::{Dial, Levels, Luma, Regulator, Want};
use crate::hosted;
use crate::http::Client;

/// The shutter a stream with a strobe opens with where none is asked for, as
/// long as 30 frames a second allow: on the A23 (29.65 ms of readout, whatever
/// it reports) every row is open for 3.3 ms of it.
pub const EXPOSURE_NS: i64 = 33_000_000;
/// The output with the laser; the others have LEDs.
pub(crate) const LASER: char = 'd';
const OUTPUTS: [char; 4] = ['a', 'b', 'c', LASER];

/// Frames before their pace is trusted, and kept to take it from.
const WARM_FRAMES: usize = 20;
const KEEP_FRAMES: usize = 300;
/// Exchanges before the fit is trusted, and how long they are kept.
const WARM_EXCHANGES: usize = 10;
const KEEP_EXCHANGES_NS: i64 = 60_000_000_000;
/// They must span this much before anything is flashed by them: over a second or two their own scatter
/// passes for a drift. No two crystals differ by more than `MAX_DRIFT`.
const SETTLE_NS: i64 = 4_000_000_000;
const MAX_DRIFT: f64 = 100e-6;
/// The board is told again this often, and goes dark this long after the last time.
pub(crate) const AGAIN_NS: i64 = 500_000_000;
const HOLD_MS: u32 = 2000;
/// All rows are open this much longer than the longest pulse, or there is no strobing.
pub(crate) const SPARE_NS: i64 = 500_000;
/// The pulse the flash's moment is measured with, at most; frames with and without it for each picture.
const MEASURE_US: u32 = 1000;
const MEASURE_FRAMES: usize = 10;
/// A measurement that agrees with the one before it to this much is good, and no more than this many are made.
const STEADY_NS: i64 = 400_000;
const MEASUREMENTS: u32 = 4;
/// What a flash adds to the picture is seen from this many of its 255 levels on.
const MIN_LIGHT: f64 = 1.5;
/// A frame this far from the pace of the others is not of it: the A23's are within a microsecond.
const PACE_NS: f64 = 1_000_000.0;
/// The shutter's reported times may waver by this much.
const SAME_SHUTTER_NS: i64 = 100_000;
/// The laser is held on this long before its pulses begin: the driver in a cheap module takes 21 ms to
/// start, sleeps again after 41 to 64 ms without its supply, and lights within 1 ms while awake.
const WAKE: Duration = Duration::from_millis(60);
/// So long after the board last took a train the laser is still awake: then the train is over, and it goes dark.
const AWAKE: Duration = Duration::from_millis(HOLD_MS as u64 - 100);
/// A frame whose pulse the board was told anew within this of may have lost it.
pub(crate) const DOUBT_NS: i64 = 1_000_000;
/// What the board ran is kept for so long, for frames that come late; a frame waits so long for its answer to a train that may have
/// lit it.
pub(crate) const KEEP_RAN_NS: i64 = 4_000_000_000;
pub(crate) const ANSWER: Duration = Duration::from_millis(50);

/// So many lengths a cycle has at most (strobe/firmware/main/plan.h).
const STEPS: usize = 8;
/// An LED's longest pulse where the board does not say, us, and its share of the time.
const LED_MOST_US: u32 = 2500;
const LED_SHARE: f64 = 0.1;

/// How long an output's pulses are, us, one after the other and then from the first again; 0: none in that frame.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Widths {
    us: [u32; STEPS],
    steps: u8,
}

impl Widths {
    /// `None` for none, for more than eight, and where all are 0.
    pub fn of(us: &[u32]) -> Option<Widths> {
        let mut w = Widths { us: [0; STEPS], steps: us.len() as u8 };
        w.us.get_mut(..us.len())?.copy_from_slice(us);
        (w.longest() > 0).then_some(w)
    }

    pub fn one(us: u32) -> Widths {
        let mut w = Widths { us: [0; STEPS], steps: 1 };
        w.us[0] = us;
        w
    }

    pub fn steps(&self) -> &[u32] {
        &self.us[..self.steps as usize]
    }

    pub fn longest(&self) -> u32 {
        self.steps().iter().copied().max().unwrap_or(0)
    }

    fn times(&self, by: f64) -> Widths {
        Widths { us: self.us.map(|us| (us as f64 * by).round() as u32), ..*self }
    }
}

/// As the board reads them: `300|1200`.
impl std::fmt::Display for Widths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, us) in self.steps().iter().enumerate() {
            write!(f, "{}{us}", if i > 0 { "|" } else { "" })?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for Widths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self}")
    }
}

/// One output's pulses, on the frames `n` with `n % every == phase`; of different lengths, their middles are where the longest's is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pulse {
    pub output: char,
    pub widths: Widths,
    pub every: u32,
    pub phase: u32,
}

impl Pulse {
    /// `a=2000`, `d=1500/2` (every second frame), `d=1500/2+1` (the others), `a=300|1200|0` (a cycle of three).
    pub fn parse(s: &str) -> Result<Pulse, String> {
        let bad = || format!("{s:?}: an output and its pulse, as a=2000, d=1500/2 (us, every how many frames) or a=300|1200 (one after the other, eight at most, 0: none)");
        let (o, rest) = s.split_once('=').ok_or_else(bad)?;
        let output = o.chars().next().filter(|c| o.len() == 1 && OUTPUTS.contains(c)).ok_or_else(bad)?;
        let (width, rate) = rest.split_once('/').unwrap_or((rest, "1"));
        let (every, phase) = rate.split_once('+').unwrap_or((rate, "0"));
        let n = |t: &str| t.parse::<u32>().map_err(|_| bad());
        let widths = Widths::of(&width.split('|').map(n).collect::<Result<Vec<_>, _>>()?).ok_or_else(bad)?;
        let p = Pulse { output, widths, every: n(every)?, phase: n(phase)? };
        if !(1..=100).contains(&p.every) || p.phase >= p.every {
            return Err(bad());
        }
        Ok(p)
    }

    /// How long its pulse in frame `n` is, us; 0: it has none.
    pub(crate) fn width(&self, n: i64) -> u32 {
        let (every, past) = (self.every as i64, n - self.phase as i64);
        if past.rem_euclid(every) != 0 {
            return 0;
        }
        self.widths.us[past.div_euclid(every).rem_euclid(self.widths.steps as i64) as usize]
    }

    pub(crate) fn fires(&self, n: i64) -> bool {
        self.width(n) > 0
    }

    pub(crate) fn longest(&self) -> u32 {
        self.widths.longest()
    }

    /// After so many frames it begins again.
    fn round(&self) -> i64 {
        self.every as i64 * self.widths.steps as i64
    }

    pub(crate) fn is_led(&self) -> bool {
        self.output != LASER
    }
}

/// How long the LEDs light frame `n`, us, the longest of them; `None`: none does.
pub(crate) fn lit_for(pulses: &[Pulse], n: i64) -> Option<u32> {
    pulses.iter().filter(|p| p.is_led()).map(|p| p.width(n)).max().filter(|us| *us > 0)
}

#[derive(Clone, Debug)]
pub struct Options {
    /// `http://<ip>[:<port>]`, port 80 when none.
    pub url: String,
    pub pulses: Vec<Pulse>,
    /// Measure the flash's moment in the picture first.
    pub measure: bool,
    /// The LEDs' pulses are only what it begins with: how long they are is found from the pictures.
    pub auto: bool,
    /// A short and a long flash in turn, the long one so many times as long, or, with `auto`, up to so many.
    pub two: Option<f64>,
}

impl Options {
    /// Every LED in every frame, the laser in every second one: an output
    /// with nothing on it does no harm, as the measurement tells.
    pub fn new(url: &str) -> Options {
        let pulse = |output, us, every| Pulse { output, widths: Widths::one(us), every, phase: 0 };
        Options { url: url.into(), pulses: vec![pulse('a', 2000, 1), pulse('b', 2000, 1), pulse('c', 2000, 1), pulse(LASER, 1500, 2)], measure: true, auto: false, two: None }
    }

    /// `--flash`, `--auto-flash` and `--two-flashes`, as they are given: what does not go together is told.
    pub fn with(mut self, pulses: Vec<Pulse>, auto: bool, two: Option<f64>) -> Result<Options, String> {
        if pulses.iter().enumerate().any(|(i, p)| pulses[..i].iter().any(|q| q.output == p.output)) {
            return Err("--flash: one pulse an output".into());
        }
        if !pulses.is_empty() {
            self.pulses = pulses;
        }
        (self.auto, self.two) = (auto, two);
        let mut leds = self.pulses.iter().filter(|p| p.is_led()).peekable();
        if (auto || two.is_some()) && leds.peek().is_none() {
            return Err("--auto-flash and --two-flashes are for LEDs, and no --flash is of one".into());
        }
        if two.is_some() && leds.any(|p| p.widths.steps().len() > 1) {
            return Err("--two-flashes makes a cycle of its own: give each LED one length".into());
        }
        if two.is_some_and(|t| !(1.0..=20.0).contains(&t)) {
            return Err("--two-flashes: how many times as long the long one is, 1 to 20".into());
        }
        Ok(self)
    }

    fn led_us(&self) -> u32 {
        self.pulses.iter().filter(|p| p.is_led()).map(Pulse::longest).max().unwrap_or(0)
    }

    /// The LEDs' first length, us, or the short one's and the long one's, where the board lets a pulse be `most_us` long: the long one is as
    /// many times as long as was asked for, and the short one shorter where that takes it.
    fn first_us(&self, most_us: u32) -> [u32; 2] {
        let led = self.led_us().min(most_us);
        let Some(times) = self.two else { return [led; 2] };
        let short = led.min((most_us as f64 / times) as u32);
        [short, (short as f64 * times).round() as u32]
    }

    /// The longest pulse of any output, us, the long one of two flashes with them.
    pub(crate) fn longest(&self) -> u32 {
        self.pulses.iter().map(Pulse::longest).max().unwrap_or(0).max(self.first_us(LED_MOST_US)[1])
    }

    /// What is to be told where the short one of two flashes is not what was asked for.
    fn shorter(&self, most_us: u32) -> Option<(String, Value)> {
        let (times, [short, long], asked) = (self.two?, self.first_us(most_us), self.led_us());
        (short < asked).then(|| {
            let text = format!("the short flash begins with {short} us and not with {asked}: the long one is to be {times} times as long, and this board lights an LED for {most_us} us at most");
            (text, json!({"what": "shorter", "us": [short, long], "asked_us": asked}))
        })
    }

    /// A laser in every second frame would always meet the same one of two flashes: it is lit in two frames in a row and not in the
    /// next two. In every frame it meets both.
    fn laser_in_both(mut self) -> Options {
        if self.two.is_some() {
            for p in self.pulses.iter_mut().filter(|p| !p.is_led() && p.every == 2 && p.widths.steps().len() == 1) {
                let us = p.longest();
                *p = Pulse { widths: Widths::of(&[us, us, 0, 0]).unwrap_or(p.widths), every: 1, phase: 0, ..*p };
            }
        }
        self
    }

    /// What is to be told before anything flashes, for one phone or for two that share the flash.
    fn warning(&self, pair: bool) -> Option<String> {
        if !self.pulses.iter().any(Pulse::is_led) {
            return None;
        }
        let turns = self.two.is_some() || self.pulses.iter().any(|p| p.is_led() && (p.widths.steps().len() > 1 || p.every > 1));
        let how = match (turns, pair, self.measure) {
            (true, false, _) => "of different lengths in turn, so that it flickers at half the frame rate or less: 15 times a second at 30 frames",
            (true, true, _) => "of different lengths in turn, so that it flickers at half the frame rate or less: 7 times a second at 15 frames",
            (false, true, true) => "once a frame, about 15 times a second, and half as often while their moment is measured",
            (false, true, false) => "once a frame, about 15 times a second",
            (false, false, true) => "once a frame, and at first, for some seconds while their moment is measured, in every second one: 15 times a second at 30 frames",
            (false, false, false) => "once a frame, 30 times a second at 30 frames",
        };
        Some(format!("WARNING: the LEDs flash {how}. That can trigger a seizure in people with photosensitive epilepsy, around 15 times a second most of all: nobody who may have it may be in the room"))
    }

    /// As a board can do it whose firmware knows no cycles: one flash, and what is told of that.
    fn without_cycles(&self) -> (Options, Option<String>) {
        let mut o = self.clone();
        o.two = None;
        o.pulses.iter_mut().for_each(|p| p.widths = Widths::one(p.longest()));
        let told = (o.two != self.two || o.pulses != self.pulses).then(|| {
            "this board's firmware is too old for flashes of different lengths in turn: it goes on with one (strobe/README.md, \"Firmware\", has the update)".to_string()
        });
        (o, told)
    }
}

/// The LEDs' pulses as they are now, where they do not stay as they were given.
pub(crate) struct Lamps {
    given: Vec<Pulse>,
    two: Option<f64>,
    auto: bool,
    /// The board lets an LED's pulse be so long.
    most_us: u32,
    dial: Dial,
}

impl Lamps {
    pub(crate) fn new(o: &Options, most_us: u32) -> Lamps {
        Lamps { given: o.pulses.clone(), two: o.two, auto: o.auto, most_us, dial: Dial::new(o.first_us(most_us)) }
    }

    /// The outputs' pulses, as the dial has them.
    pub(crate) fn pulses(&self) -> Vec<Pulse> {
        let [short, long] = self.dial.us;
        let first = self.given.iter().filter(|p| p.is_led()).map(Pulse::longest).max().unwrap_or(0).max(1);
        // outputs of different lengths stay so to each other
        let turned = |p: &Pulse| match self.two {
            Some(_) => Widths::of(&[short, long]).map_or(p.widths, |w| w.times(p.longest() as f64 / first as f64)),
            None if self.auto => p.widths.times(short as f64 / first as f64),
            None => p.widths,
        };
        self.given.iter().map(|p| if p.is_led() { Pulse { widths: turned(p), ..*p } } else { *p }).collect()
    }

    /// Whether the pulses are others from now on. `want`: what the pictures ask for, for flashes of so many us at most and with the
    /// second of two so many times as long; `open_us`: every row is open for so long.
    pub(crate) fn turn(&mut self, want: impl Fn(Option<f64>, f64) -> Option<Want>, open_us: f64, period_ns: f64, now_ns: i64, due: bool) -> Option<Want> {
        if !self.auto {
            return None;
        }
        let most = open_us.min(self.most_us as f64).min(LED_SHARE * period_ns / 1000.0).max(crate::flash::LEAST_US as f64);
        want(self.two, most).filter(|w| self.dial.turn(w, now_ns, due))
    }

    /// Whether the pictures decide how long the pulses are.
    pub(crate) fn auto(&self) -> bool {
        self.auto
    }

    /// Whether the LEDs have more than one length, in turn or in time.
    fn varies(&self) -> bool {
        self.auto || self.two.is_some() || self.given.iter().any(|p| p.is_led() && p.widths.steps().len() > 1)
    }

    /// The longest one an LED has now; and that it may get, where every row is open for `open_us`.
    pub(crate) fn longest(&self) -> u32 {
        self.dial.us[1].max(self.dial.us[0])
    }

    fn reach(&self, open_us: f64) -> f64 {
        if self.auto { open_us.min(self.most_us as f64) } else { self.longest() as f64 }
    }

    /// Of flash `n`: the how manieth of the LEDs' cycle is it, what share of the one that is regulated, and from which side does it
    /// come? Two in turn come from the same.
    pub(crate) fn part(&self, n: i64) -> (usize, f64, usize) {
        let leds = || self.given.iter().filter(|p| p.is_led());
        let round = leds().fold(1, |m, p| lcm(m, p.round() * if self.two.is_some() { 2 } else { 1 }));
        // of two each is what it is for: the short one is regulated, and the long one says "no more than" of it
        let share = if self.two.is_some() { 1.0 } else { lit_for(&self.given, n).unwrap_or(0) as f64 / leds().map(Pulse::longest).max().unwrap_or(0).max(1) as f64 };
        let step = n.rem_euclid(round) as usize;
        (step, share, if self.two.is_some() { 0 } else { step })
    }

    pub(crate) fn describe(&self) -> Value {
        let us = &self.dial.us[..if self.two.is_some() { 2 } else { 1 }];
        json!({"us": us, "auto": self.auto})
    }

    /// For the log.
    pub(crate) fn told(&self, w: &Want, light: Value) -> Value {
        json!({"what": "flash", "us": self.describe()["us"], "by": w.by, "of": light})
    }
}

/// The camera's last frames, numbered by the pace they come at, so that a
/// frame that never arrived still counts.
#[derive(Default)]
pub(crate) struct Frames {
    pub(crate) seen: VecDeque<(i64, i64)>,
}

/// `time(n) = t + a + period·(n − n0)`, ns of the camera clock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Line {
    pub(crate) n0: i64,
    t: i64,
    a: f64,
    pub(crate) period: f64,
}

impl Line {
    pub(crate) fn time_ns(&self, n: i64) -> i64 {
        self.t + (self.a + self.period * (n - self.n0) as f64).round() as i64
    }

    pub(crate) fn number(&self, ts_ns: i64) -> i64 {
        self.n0 + (((ts_ns - self.t) as f64 - self.a) / self.period).round() as i64
    }
}

impl Frames {
    /// Takes a frame; true when it does not go on at the pace of the ones
    /// before it (the first, or the camera started anew): the numbers begin again.
    fn push(&mut self, ts_ns: i64, duration_ns: Option<i64>) -> bool {
        if let Some(&(n, last)) = self.seen.back() {
            let line = self.line();
            let period = line.map_or(duration_ns.unwrap_or(33_333_333) as f64, |l| l.period);
            let steps = ((ts_ns - last) as f64 / period).round();
            // from the line of the last ones once there is one to speak of, so that no slow slide is followed
            let due = match line.filter(|_| self.seen.len() >= WARM_FRAMES) {
                Some(l) => l.time_ns(n + steps as i64),
                None => last + (steps * period).round() as i64,
            };
            if steps >= 1.0 && ((ts_ns - due) as f64).abs() < PACE_NS {
                self.seen.push_back((n + steps as i64, ts_ns));
                if self.seen.len() > KEEP_FRAMES {
                    self.seen.pop_front();
                }
                return false;
            }
        }
        self.seen.clear();
        self.seen.push_back((0, ts_ns));
        true
    }

    fn line(&self) -> Option<Line> {
        let &(n0, t) = self.seen.back()?;
        if self.seen.len() < 2 {
            return None;
        }
        let k = self.seen.len() as f64;
        let (mut sn, mut st) = (0.0, 0.0);
        for &(n, ts) in &self.seen {
            sn += (n - n0) as f64;
            st += (ts - t) as f64;
        }
        let (mn, mt) = (sn / k, st / k);
        let (mut nn, mut nt) = (0.0, 0.0);
        for &(n, ts) in &self.seen {
            let d = (n - n0) as f64 - mn;
            nn += d * d;
            nt += d * ((ts - t) as f64 - mt);
        }
        let period = nt / nn;
        Some(Line { n0, t, a: mt - period * mn, period })
    }
}

/// How the shutter opens: row `y` of `H` from `skew·(y + ½)/H` after the timestamp, for `exposure`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shutter {
    pub(crate) exposure_ns: i64,
    pub(crate) skew_ns: i64,
}

impl Shutter {
    /// The middle of the time in which every row is open.
    pub(crate) fn middle_ns(&self) -> i64 {
        (self.skew_ns + self.exposure_ns) / 2
    }
}

/// What the board is told: `POST /strobe`.
#[derive(Clone, Debug, PartialEq)]
pub struct Train {
    /// The moment of a frame every output counts from, µs of the board's clock.
    pub t0_us: i64,
    pub period_ns: u32,
    /// Each pulse with the delay of its longest from the frame's moment, µs.
    pub pulses: Vec<(Pulse, u32)>,
    /// The state of [`Core`] it was made from, and the board's clock it is on.
    made: u64,
    pub(crate) boot: Option<i64>,
}

impl Train {
    /// `owner` names this program to the board, which is driven by one at a time.
    fn path(&self, owner: u32) -> String {
        let mut s = format!("/strobe?owner={owner}&t0_us={}&period_ns={}&hold_ms={HOLD_MS}", self.t0_us, self.period_ns);
        for (p, delay) in &self.pulses {
            let _ = write!(s, "&{}={},{},{},{}", p.output, p.widths, delay, p.every, p.phase);
        }
        s
    }
}

/// The board's answer to a train.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct Reply {
    pub boot: i64,
    pub now_us: i64,
    pub until_us: i64,
}

/// Mean pictures, row by row, of the frames with the flash and of those without.
#[derive(Default)]
pub(crate) struct Rows {
    sums: [Vec<f64>; 2],
    n: [usize; 2],
}

impl Rows {
    pub(crate) fn add(&mut self, lit: bool, rows: &[f32]) {
        let i = lit as usize;
        if self.sums[i].len() != rows.len() {
            *self = Rows::default();
            self.sums = [vec![0.0; rows.len()], vec![0.0; rows.len()]];
        }
        if self.n[i] < MEASURE_FRAMES {
            self.n[i] += 1;
            self.sums[i].iter_mut().zip(rows).for_each(|(s, r)| *s += *r as f64);
        }
    }

    pub(crate) fn full(&self) -> bool {
        self.n.iter().all(|&n| n >= MEASURE_FRAMES)
    }

    fn mean(&self, lit: bool) -> Vec<f64> {
        let i = lit as usize;
        self.sums[i].iter().map(|s| s / self.n[i] as f64).collect()
    }

    /// What the flash adds.
    pub(crate) fn light(&self) -> Vec<f64> {
        self.mean(true).iter().zip(self.mean(false)).map(|(a, b)| a - b).collect()
    }
}

enum Stage {
    /// Finding the flash's moment, for the `nth` time (0 first): `full`, what it adds when it reaches
    /// every row and how bright the picture then is, once that is taken.
    Measure { nth: u32, full: Option<(Vec<f64>, f64)>, rows: Rows },
    Run,
}

impl Stage {
    fn measure(nth: u32) -> Stage {
        Stage::Measure { nth, full: None, rows: Rows::default() }
    }
}

/// A train the board runs, by the camera clock.
#[derive(Clone, Copy)]
struct Running {
    /// The state of [`Core`] it was made from.
    made: u64,
    sent_ns: i64,
    /// Every frame from here on has its pulses …
    from_ns: i64,
    /// … up to here, unless the board is told again.
    until_ns: i64,
}

/// Pulses the board was given: a train of other ones is on its way since the frame of this time was the newest.
#[derive(Clone, Copy)]
struct Sent {
    newest_ns: i64,
    other: bool,
}

pub struct Core {
    /// As they are to be now.
    pub(crate) pulses: Vec<Pulse>,
    lamps: Lamps,
    /// What the pictures ask for.
    pub(crate) light: Regulator,
    /// The pulses the board ran, each from when on, on the camera clock: the last ones still.
    ran: VecDeque<(i64, Vec<Pulse>)>,
    sent: Option<Sent>,
    pub(crate) frames: Frames,
    pub(crate) shutter: Option<Shutter>,
    exchanges: Vec<Exchange>,
    /// What the phone says of its exchanges that failed.
    refused: Option<String>,
    /// Added to every pulse: what the measurement found the flash to be off by.
    pub(crate) trim_ns: i64,
    /// From a frame's timestamp to the middle of its flash, in place of the middle of the time every row is open: where two
    /// phones have to be lit by one flash ([`crate::pair_strobe`]).
    pub(crate) aim_ns: Option<i64>,
    /// The number of a frame's flash is the frame's and this: the pulses' rates count by it.
    pub(crate) offset: i64,
    /// The LEDs light the frames, not the room: seen in the picture, or taken for granted unmeasured.
    pub(crate) lit: bool,
    stage: Stage,
    /// Frames that may have lost their pulse as the board was told anew.
    doubts: VecDeque<i64>,
    /// Counts what makes a train another one: the stage, the frames' numbers, the shutter.
    pub(crate) state: u64,
    running: Option<Running>,
    pub(crate) problem: Option<String>,
    said: Vec<(String, Value)>,
}

impl Core {
    /// Pulses that stay as they are.
    pub fn new(pulses: &[Pulse], measure: bool) -> Core {
        Core::lit(&Options { url: String::new(), pulses: pulses.to_vec(), measure, auto: false, two: None }, LED_MOST_US)
    }

    /// `most_us`: an LED's longest pulse, as the board has it.
    pub(crate) fn lit(o: &Options, most_us: u32) -> Core {
        let measure = o.measure && o.pulses.iter().any(Pulse::is_led);
        let lamps = Lamps::new(o, most_us);
        Core {
            pulses: lamps.pulses(),
            lamps,
            light: Regulator::default(),
            ran: VecDeque::new(),
            sent: None,
            frames: Frames::default(),
            shutter: None,
            exchanges: Vec::new(),
            refused: None,
            trim_ns: 0,
            aim_ns: None,
            offset: 0,
            lit: true,
            stage: if measure { Stage::measure(0) } else { Stage::Run },
            doubts: VecDeque::new(),
            state: 0,
            running: None,
            problem: None,
            said: Vec::new(),
        }
    }

    /// A frame, as it arrives.
    pub fn frame(&mut self, ts_ns: i64, meta: &FrameMeta) {
        let shutter = meta.exposure_ns.zip(meta.skew_ns).map(|(exposure_ns, skew_ns)| Shutter { exposure_ns, skew_ns });
        let changed = shutter.is_some_and(|n| {
            self.shutter.is_none_or(|o| (n.exposure_ns - o.exposure_ns).abs().max((n.skew_ns - o.skew_ns).abs()) > SAME_SHUTTER_NS)
        });
        if changed {
            self.shutter = shutter;
        }
        if self.frames.push(ts_ns, meta.duration_ns) || changed {
            self.begin(None);
        }
    }

    /// Another state: the train the board runs is not the one it should.
    fn begin(&mut self, stage: Option<Stage>) {
        self.state += 1;
        self.doubts.clear();
        match stage {
            Some(s) => self.stage = s,
            None => {
                if let Stage::Measure { nth, .. } = self.stage {
                    self.stage = Stage::measure(nth);
                }
            }
        }
    }

    /// Another aim: the train the board runs is not the one it should.
    pub(crate) fn again(&mut self) {
        self.begin(None);
    }

    /// A `STATUS`: the phone's exchanges with the board since the last one.
    pub fn status(&mut self, s: &Json) {
        let Some(c) = s.get("clock").filter(|c| c.is_object()) else { return };
        self.refused = c.get("last_error").and_then(Value::as_str).map(str::to_string);
        let new = c.get("exchanges").cloned().and_then(|x| serde_json::from_value::<Vec<Exchange>>(x).ok()).unwrap_or_default();
        self.exchanged(&new);
    }

    pub fn exchanged(&mut self, new: &[Exchange]) {
        self.exchanges.extend_from_slice(new);
        if let Some(last) = self.exchanges.last().map(|x| x.t4_ns) {
            self.exchanges.retain(|x| last - x.t4_ns < KEEP_EXCHANGES_NS);
        }
    }

    pub(crate) fn fit(&self) -> Option<Fit> {
        let xs = *clock::segments(&self.exchanges).last()?;
        if xs.len() < WARM_EXCHANGES || xs[xs.len() - 1].t4_ns - xs[0].t1_ns < SETTLE_NS {
            return None;
        }
        clock::fit(xs).map(|f| Fit { drift: f.drift.clamp(-MAX_DRIFT, MAX_DRIFT), ..f })
    }

    /// The train to send now; `None` when the board runs the right one, or
    /// something is missing ([`Core::describe`] says what).
    pub fn next(&mut self) -> Option<Train> {
        let newest = self.frames.seen.back()?.1;
        let due = self.running.is_none_or(|r| r.made != self.state || newest - r.sent_ns >= AGAIN_NS);
        if self.lit
            && self.measured()
            && let (Some(line), Some(s)) = (self.frames.line(), self.shutter)
        {
            let open_us = (s.exposure_ns - s.skew_ns - SPARE_NS) as f64 / 1000.0;
            let light = &self.light;
            if let Some(w) = self.lamps.turn(|two, most| light.want(newest, two, most), open_us, line.period, newest, due) {
                self.pulses = self.lamps.pulses();
                self.said.push((String::new(), self.lamps.told(&w, self.light.describe())));
            }
        }
        let other = self.measured() && self.ran.back().is_some_and(|r| r.1 != self.pulses);
        if !due && !other {
            return None;
        }
        let r = self.train();
        self.problem = r.as_ref().err().cloned();
        if r.is_ok() {
            self.sent = Some(Sent { newest_ns: newest, other });
        }
        r.ok()
    }

    /// The flash's moment is known, as far as it can be.
    pub(crate) fn measured(&self) -> bool {
        matches!(self.stage, Stage::Run)
    }

    /// The frames' pace, their shutter and the board's clock, once each is known.
    pub(crate) fn ready(&self) -> Result<(Line, Shutter, Fit), String> {
        if self.frames.seen.len() < WARM_FRAMES {
            return Err("waiting for frames".into());
        }
        let line = self.frames.line().ok_or("waiting for frames")?;
        let s = self.shutter.ok_or("the phone reports no exposure and readout of its frames")?;
        let fit = self.fit().ok_or_else(|| match &self.refused {
            Some(why) => format!("the phone cannot read the board's clock: {why}"),
            None => "reading the board's clock".into(),
        })?;
        Ok((line, s, fit))
    }

    pub(crate) fn train(&self) -> Result<Train, String> {
        let (line, s, fit) = self.ready()?;
        let longest = self.longest_ns();
        if s.exposure_ns - s.skew_ns < longest + SPARE_NS {
            return Err(format!(
                "an exposure of {:.1} ms with a readout of {:.1} ms leaves {:.1} ms in which every row is open: too little for a {:.1} ms pulse; expose for {:.0} ms",
                s.exposure_ns as f64 / 1e6,
                s.skew_ns as f64 / 1e6,
                (s.exposure_ns - s.skew_ns).max(0) as f64 / 1e6,
                longest as f64 / 1e6,
                ((s.skew_ns + longest) as f64 / 1e6 + 4.0).ceil()
            ));
        }
        let (middle_ns, pulses) = match &self.stage {
            Stage::Run => (self.aim_ns.unwrap_or(s.middle_ns()), self.pulses.clone()),
            Stage::Measure { full, .. } => {
                let leds = self.pulses.iter().filter(|p| p.is_led());
                let pulses = leds.map(|p| Pulse { widths: Widths::one(p.longest().min(MEASURE_US)), every: 2, phase: 0, ..*p }).collect();
                (if full.is_none() { s.middle_ns() } else { s.skew_ns / 2 }, pulses)
            }
        };
        let pulses: Vec<(Pulse, u32)> = pulses
            .into_iter()
            .map(|p| {
                let delay = (middle_ns + self.trim_ns) as f64 / 1000.0 - p.longest() as f64 / 2.0;
                // a trim that large is no trim: the measurement was of something else
                if delay < 0.0 { Err(format!("the flash would have to come {:.1} ms before its frame", -delay / 1000.0)) } else { Ok((p, delay.round() as u32)) }
            })
            .collect::<Result<_, _>>()?;
        // counted from a frame whose number every output's rate and cycle divide
        let round = pulses.iter().fold(1, |m, (p, _)| lcm(m, p.round()));
        let n = (line.n0 + self.offset).div_euclid(round) * round - self.offset;
        Ok(Train {
            t0_us: (fit.to_ref_ns(line.time_ns(n)) / 1000.0).round() as i64,
            period_ns: (line.period * (1.0 + fit.drift)).round() as u32,
            pulses,
            made: self.state,
            boot: fit.boot,
        })
    }

    fn longest_ns(&self) -> i64 {
        self.pulses.iter().map(|p| p.longest() as i64 * 1000).max().unwrap_or(0)
    }

    /// From a frame's timestamp to the middle of its flash, as the clocks have it.
    fn flash_ns(&self) -> Option<i64> {
        Some(self.aim_ns.unwrap_or(self.shutter?.middle_ns()) + self.trim_ns)
    }

    /// The board runs `t`.
    pub fn posted(&mut self, t: &Train, r: &Reply) {
        self.sent = None;
        let (Some(fit), Some(line)) = (self.fit(), self.frames.line()) else { return };
        if t.boot != Some(r.boot) || fit.boot != t.boot {
            // another clock than the one the train was made for
            self.running = None;
            self.problem = Some("the board started anew".into());
            return;
        }
        let now_ns = fit.to_camera_ns(r.now_us as f64 * 1000.0) as i64;
        let pulses: Vec<Pulse> = t.pulses.iter().map(|p| p.0).collect();
        let longest = |of: &[Pulse]| of.iter().map(|p| p.longest() as i64 * 500).max().unwrap_or(0);
        let from_ns = match self.running {
            Some(o) if o.made == t.made && o.until_ns > now_ns => {
                // a pulse due just now may be cut short or lost, as the new train has it before now, or be of the old one still
                if let Some(at) = self.flash_ns() {
                    let half = longest(&pulses).max(self.ran.back().map_or(0, |r| longest(&r.1)));
                    let n = line.number(now_ns - at);
                    if (now_ns - line.time_ns(n) - at).abs() < half + DOUBT_NS {
                        self.doubts.push_back(n);
                    }
                }
                o.from_ns
            }
            // the board lets half a frame pass first, and a frame begun before that has no pulse
            _ => {
                self.ran.clear();
                now_ns + (1.5 * line.period) as i64
            }
        };
        if self.ran.back().is_none_or(|r| r.1 != pulses) {
            self.ran.push_back((now_ns, pulses));
        }
        // no frame is told of so late, and no more than one of a train is in doubt
        while self.ran.get(1).is_some_and(|r| now_ns - r.0 > KEEP_RAN_NS) {
            self.ran.pop_front();
        }
        while self.doubts.front().is_some_and(|n| now_ns - line.time_ns(*n) > KEEP_RAN_NS) {
            self.doubts.pop_front();
        }
        let until_ns = fit.to_camera_ns(r.until_us as f64 * 1000.0) as i64 - line.period as i64;
        let first = self.running.is_none_or(|o| o.made != t.made);
        self.running = Some(Running { made: t.made, sent_ns: line.t, from_ns, until_ns });
        if first && matches!(self.stage, Stage::Run) && t.made == self.state {
            let laser = self.pulses.iter().find(|p| !p.is_led()).map(|p| {
                let n = line.number(from_ns) + 1;
                let n = (n..n + p.round()).find(|&n| p.fires(n + self.offset)).unwrap_or(n);
                json!({"ts_ns": line.time_ns(n), "every": p.every})
            });
            let pulses: Value = self.pulses.iter().map(|p| (p.output.to_string(), json!(p.widths.steps()))).collect::<serde_json::Map<_, _>>().into();
            let mut text = format!("flashing in step: a frame every {:.4} ms, clock good to {:.2} ms", line.period / 1e6, fit.min_rtt_us / 2000.0);
            if self.pulses.iter().any(|p| !p.is_led()) && !(self.lit && self.pulses.iter().any(Pulse::is_led)) {
                text += "; no LED lights the laser's frames, so the line is placed by the shutter, up to 10 ms from its flash: hold still";
            }
            self.said.push((text, json!({"what": "running", "period_ns": line.period, "trim_us": self.trim_ns / 1000, "lit": self.lit, "laser": laser, "pulses": pulses})));
        }
    }

    /// The board did not answer, or refused: what it does now is not known.
    pub fn failed(&mut self, why: String) {
        self.sent = None;
        self.running = None;
        self.problem = Some(why);
    }

    /// Other pulses are on their way to the board, and may have lit this frame: its answer will tell.
    pub(crate) fn waits(&self, ts_ns: i64) -> bool {
        self.sent.is_some_and(|s| s.other && ts_ns > s.newest_ns)
    }

    /// The pulses the board ran as the frame at `ts_ns` was lit.
    fn lit_by(&self, ts_ns: i64) -> Option<&[Pulse]> {
        let at = ts_ns + self.flash_ns()?;
        self.ran.iter().rev().find(|r| r.0 <= at).or(self.ran.front()).map(|r| &r.1[..]).filter(|_| !self.waits(ts_ns))
    }

    /// The number of the flash of the frame at `ts_ns`, when it was taken under a train.
    pub(crate) fn under(&self, ts_ns: i64) -> Option<i64> {
        let r = self.running.filter(|r| r.made == self.state && (r.from_ns..=r.until_ns).contains(&ts_ns))?;
        debug_assert_eq!(r.made, self.state);
        self.frames.line().map(|l| l.number(ts_ns)).filter(|n| !self.doubts.contains(n)).map(|n| n + self.offset)
    }

    /// What the strobe did in the frame at `ts_ns`, added to `meta`.
    pub fn light(&self, ts_ns: i64, meta: &mut FrameMeta) {
        let (Some(n), Some(s)) = (self.under(ts_ns), self.shutter) else { return };
        if !self.measured() {
            meta.laser = self.pulses.iter().any(|p| !p.is_led()).then_some(false);
            return;
        }
        let Some(pulses) = self.lit_by(ts_ns) else { return };
        if let Some(laser) = pulses.iter().find(|p| !p.is_led()) {
            meta.laser = Some(laser.fires(n));
        }
        if self.lit && let Some(us) = lit_for(pulses, n) {
            meta.flash_at_ns = Some(self.aim_ns.unwrap_or(s.middle_ns()));
            meta.flash_ns = Some(us as i64 * 1000);
        }
    }

    /// How bright the picture of a frame is whose flash is known ([`Core::light`]). Where the room lit it rather than that flash, `meta`
    /// says that ([`by_room`]).
    pub fn shows(&mut self, ts_ns: i64, meta: &mut FrameMeta, l: &Levels) {
        let (Some(n), Some(ns)) = (self.under(ts_ns), meta.flash_ns) else { return };
        let told = shown(&mut self.light, &self.lamps, ts_ns, n, (ns / 1000) as u32, l);
        if !told.0 {
            by_room(meta, l);
        }
        self.said.extend(told.1);
    }

    /// Whether [`Core::picture`] has a use for the frame at `ts_ns`.
    pub fn wants(&self, ts_ns: i64) -> bool {
        matches!(self.stage, Stage::Measure { .. }) && self.under(ts_ns).is_some()
    }

    /// The mean brightness of each row of a frame [`Core::wants`].
    pub fn picture(&mut self, ts_ns: i64, brightness: &[f32]) {
        let (Some(n), Some(s)) = (self.under(ts_ns), self.shutter) else { return };
        let Stage::Measure { nth, full, rows } = &mut self.stage else { return };
        rows.add(n.rem_euclid(2) == 0, brightness);
        if !rows.full() {
            return;
        }
        let (nth, light) = (*nth, rows.light());
        let Some((all, level)) = full.take() else {
            // does the longest pulse there may be outshine the room over the whole exposure? Each shorter one is judged by its own picture
            let us = self.pulses.iter().filter(|p| p.is_led()).map(|p| p.longest().min(MEASURE_US)).max().unwrap_or(1).max(1);
            let (added, room) = (median(&light), median(&rows.mean(false)));
            let open_us = (s.exposure_ns - s.skew_ns - SPARE_NS) as f64 / 1000.0;
            self.lit = added * self.lamps.reach(open_us) / us as f64 > room.max(MIN_LIGHT);
            self.light.room_was(ts_ns, us, room, added);
            *full = Some((light, median(&rows.mean(true))));
            *rows = Rows::default();
            self.state += 1;
            return;
        };
        let room = if self.lit { "" } else { ". The room outshines the flash: the engine takes the frames as exposed by the room, for as long as the shutter was open" };
        match edge(&all, &light) {
            Err(why) => {
                let text = format!("the flash's moment cannot be measured ({why}): going by the clocks alone{room}");
                self.said.push((text, json!({"what": "not measured", "why": why, "level": level.round(), "lit": self.lit})));
                self.begin(Some(Stage::Run));
            }
            Ok(row) => {
                let off = (s.skew_ns as f64 * (row / all.len() as f64 - 0.5)).round() as i64;
                self.trim_ns -= off;
                let steady = off.abs() <= STEADY_NS;
                if nth == 0 || (!steady && nth + 1 < MEASUREMENTS) {
                    self.begin(Some(Stage::measure(nth + 1)));
                    return;
                }
                let ms = |ns: i64| ns as f64 / 1e6;
                let steady = if steady { "" } else { ": NOT steady, is something moving, or does the light flicker?" };
                let long = self.pulses.iter().filter(|p| p.is_led()).map(|p| p.longest().min(MEASURE_US)).max().unwrap_or(0) as f64 / 1000.0;
                let bright = if level > 230.0 { ": burnt out, take a lower --iso" } else { "" };
                let text = format!(
                    "the flash's moment measured {} times: {:+.2} ms from what the clocks say, the last time {:+.2} ms from the one before{steady}; lit for {long} ms the picture is at {level:.0} of 255{bright}{room}",
                    nth + 1,
                    ms(-self.trim_ns),
                    ms(off)
                );
                self.said.push((text, json!({"what": "measured", "times": nth + 1, "trim_us": self.trim_ns / 1000, "again_us": off / 1000, "level": level.round(), "lit": self.lit})));
                self.begin(Some(Stage::Run));
            }
        }
    }

    /// What there is to tell since the last time: for a person, and for the log.
    pub fn said(&mut self) -> Vec<(String, Value)> {
        std::mem::take(&mut self.said)
    }

    pub fn describe(&self) -> Value {
        let fit = self.fit();
        let state = match (&self.problem, &self.stage, self.running) {
            (Some(_), ..) => "waiting",
            (None, Stage::Measure { .. }, _) => "measuring",
            (None, Stage::Run, Some(_)) => "running",
            _ => "waiting",
        };
        let mut flash = self.lamps.describe();
        if let (Some(o), Value::Object(l)) = (flash.as_object_mut(), self.light.describe()) {
            o.extend(l);
        }
        json!({
            "state": state, "problem": self.problem, "trim_us": self.trim_ns / 1000, "flash": flash,
            "period_ns": self.frames.line().map(|l| l.period.round()),
            "clock": fit.map(|f| json!({"rms_us": f.rms_us.round(), "min_rtt_us": f.min_rtt_us.round(), "drift_ppm": (f.drift * 1e7).round() / 10.0})),
        })
    }
}

/// The room lit the frame and not the flash that came in it: exposed for as long as the shutter was open, as any without a flash. A black
/// one is left as one that nothing lit.
pub(crate) fn by_room(meta: &mut FrameMeta, l: &Levels) {
    (meta.flash_at_ns, meta.flash_ns) = (None, (!l.black()).then_some(0));
}

/// The picture of a frame that flash `n` of `us` was to light: whether it did and not the room, and what there is to tell of that.
pub(crate) fn shown(light: &mut Regulator, lamps: &Lamps, ts_ns: i64, n: i64, us: u32, l: &Levels) -> (bool, Option<(String, Value)>) {
    let (step, share, side) = lamps.part(n);
    light.picture(ts_ns, us, share, step, side, l);
    if !lamps.varies() {
        // one flash that stays as it is: whether it outshines the room was measured before the scan, for all of it
        return (true, None);
    }
    let told = light.outshone(ts_ns, lamps.longest(), lamps.auto()).map(|is| {
        let text = if is {
            format!("the room outshines the flash, which is at {} us: is a lamp on? The frames count as lit by the room, until it is dark again", lamps.longest())
        } else {
            "the flash outshines the room again".to_string()
        };
        (text, json!({"what": "outshone", "is": is, "us": lamps.longest()}))
    });
    (light.outshines(ts_ns, us, lamps.auto()), told)
}

fn lcm(a: i64, b: i64) -> i64 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s.get(s.len() / 2).copied().unwrap_or(0.0)
}

/// The row at which the light of a flash ends, going down the picture, a
/// fraction of a row: `light`, what the flash added to each row, against
/// `all`, what the same flash adds when it reaches every row. The rows above
/// were open when it came, those below were not yet.
///
/// The step that fits best over all rows, so that noise and a dark object
/// move it little.
pub(crate) fn edge(all: &[f64], light: &[f64]) -> Result<f64, String> {
    let typical = median(all);
    if typical < MIN_LIGHT {
        return Err(format!("it adds {typical:.1} of 255 levels to the picture: too weak, or the room too bright"));
    }
    // rows the flash hardly reaches say nothing
    let shares: Vec<(usize, f64)> =
        all.iter().zip(light).enumerate().filter(|(_, (a, _))| **a > 0.3 * typical).map(|(y, (a, l))| (y, l / a)).collect();
    if shares.len() * 2 < all.len() {
        return Err("it reaches less than half of the rows".into());
    }
    // the cost of a step after the first k shares: 1 above, 0 below
    let mut cost: f64 = shares.iter().map(|(_, q)| q * q).sum();
    let mut best = (cost, 0);
    for (k, (_, q)) in shares.iter().enumerate() {
        cost += (q - 1.0).powi(2) - q * q;
        if cost < best.0 {
            best = (cost, k + 1);
        }
    }
    let (above, below) = shares.split_at(best.1);
    let mean = |s: &[(usize, f64)]| s.iter().map(|x| x.1).sum::<f64>() / s.len().max(1) as f64;
    if above.len() < 5 || below.len() < 5 || mean(above) < 0.7 || mean(below) > 0.3 {
        return Err("no row is seen at which it ends".into());
    }
    Ok((above[above.len() - 1].0 + below[0].0 + 1) as f64 / 2.0)
}

/// The mean brightness of each row of a luma plane, from every fourth pixel, 0 for black and 255 for white.
pub fn brightness(Luma { w, h, y, limited }: Luma) -> Vec<f32> {
    let n = w.div_ceil(4).max(1) as f32;
    let level = |v: f32| if limited { (v - 16.0) * 255.0 / 219.0 } else { v };
    y.chunks_exact(w.max(1)).take(h).map(|r| level(r.iter().step_by(4).map(|&v| v as u32).sum::<u32>() as f32 / n)).collect()
}

/// The board, over HTTP.
pub struct Board {
    client: Client,
    addr: SocketAddr,
    /// This program's name to it.
    owner: u32,
    /// It can keep the laser's driver awake between two pulses that are far apart (`keep`).
    pub(crate) keeps: bool,
    /// It goes through a cycle of lengths (`cycle`), and an LED's pulse may be so long.
    cycles: bool,
    led_most_us: u32,
}

impl Board {
    /// Finds the board at `url` and makes sure it is one.
    pub fn find(url: &str) -> Result<Board, String> {
        let (addr, host) = hosted::resolve(url, 80)?;
        let mut b = Board { client: Client::new(addr, host), addr, owner: clock::RefClock::new().boot, keeps: false, cycles: false, led_most_us: LED_MOST_US };
        let v = b.ask("GET", "/strobe")?;
        if v.get("device").and_then(Value::as_str) != Some("easyscanner-strobe") {
            return Err(format!("{addr} answers, but is no easyscanner-strobe"));
        }
        b.keeps = v.get("keep").and_then(Value::as_bool) == Some(true);
        b.cycles = v.get("cycle").and_then(Value::as_u64).is_some_and(|n| n >= STEPS as u64);
        b.led_most_us = v["outputs"]["a"]["max_width_us"].as_u64().map_or(LED_MOST_US, |us| us as u32);
        Ok(b)
    }

    /// Its clock, as the phone is given it.
    pub fn clock_url(&self) -> String {
        format!("http://{}/clock", self.addr)
    }

    /// What it is to run of what was asked for, how long an LED's pulse may be, and what a person is told of it.
    /// `pair`: two phones share it.
    pub(crate) fn fit(&self, o: &Options, pair: bool) -> (Options, u32, Vec<(String, Value)>) {
        let (o, less) = if self.cycles { (o.clone().laser_in_both(), None) } else { o.without_cycles() };
        let mut told: Vec<(String, Value)> = o.warning(pair).map(|w| (w, json!({"what": "warning"}))).into_iter().collect();
        told.extend(less.map(|t| (t, json!({"what": "no cycle"}))));
        told.extend(o.shorter(self.led_most_us));
        (o, self.led_most_us, told)
    }

    fn ask(&mut self, method: &str, path: &str) -> Result<Value, String> {
        let r = self.client.request(method, path, None, Duration::from_millis(1000)).map_err(|e| format!("the strobe at {}: {e}", self.addr))?;
        if r.status != 200 {
            return Err(format!("the strobe refuses: {}", r.error_text()));
        }
        r.json().map_err(|e| format!("the strobe at {}: {e}", self.addr))
    }

    /// The laser on, for the train that follows to take over.
    fn wake(&mut self, t: &Train) -> Result<(), String> {
        self.ask("POST", &format!("/strobe?owner={}&period_ns={}&hold_ms=500&{LASER}=steady", self.owner, t.period_ns))?;
        std::thread::sleep(WAKE);
        Ok(())
    }

    /// `keep_us`: a pulse so short that it shows no line halfway between two flashes, for the laser's driver.
    fn run(&mut self, t: &Train, keep_us: Option<u32>) -> Result<Reply, String> {
        let path = t.path(self.owner) + &keep_us.map_or(String::new(), |us| format!("&keep={us}"));
        serde_json::from_value(self.ask("POST", &path)?).map_err(|e| format!("the strobe's answer: {e}"))
    }
}

/// Whose trains a board runs.
pub(crate) trait Conductor: Send {
    /// The train to send now, if there is one to send.
    fn next(&mut self) -> Option<Train>;
    /// The laser was held on for its driver to wake: what ran before that is over.
    fn woken(&mut self) {}
    fn keep_us(&mut self, _t: &Train) -> Option<u32> {
        None
    }
    fn posted(&mut self, t: &Train, r: &Reply);
    fn failed(&mut self, why: String);
}

impl Conductor for Core {
    fn next(&mut self) -> Option<Train> {
        Core::next(self)
    }

    fn posted(&mut self, t: &Train, r: &Reply) {
        Core::posted(self, t, r);
    }

    fn failed(&mut self, why: String) {
        Core::failed(self, why);
    }
}

/// The thread that carries a [`Conductor`]'s trains to the board, until stopped or dropped.
pub(crate) struct Runner {
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Runner {
    pub(crate) fn start<C: Conductor + 'static>(mut board: Board, core: Arc<Mutex<C>>) -> Result<Runner, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let (c, s) = (core, stop.clone());
        let thread = std::thread::Builder::new()
            .name("strobe".into())
            .spawn(move || {
                let mut lit: Option<Instant> = None;
                while !s.load(Ordering::SeqCst) {
                    let next = held(&c).next();
                    if let Some(t) = next {
                        // the frames go on meanwhile
                        let laser = t.pulses.iter().any(|(p, _)| p.output == LASER);
                        let (asked, awake) = (Instant::now(), lit.is_some_and(|t| t.elapsed() < AWAKE));
                        let woken = if laser && !awake { board.wake(&t).map(|()| held(&c).woken()) } else { Ok(()) };
                        let keep = held(&c).keep_us(&t);
                        let r = woken.and_then(|()| board.run(&t, keep));
                        lit = (laser && r.is_ok()).then_some(asked);
                        let failed = r.is_err();
                        match r {
                            Ok(r) => held(&c).posted(&t, &r),
                            Err(e) => held(&c).failed(e),
                        }
                        if failed {
                            std::thread::sleep(Duration::from_millis(300));
                        }
                    }
                    std::thread::sleep(Duration::from_millis(30));
                }
                // should this fail, it goes dark by itself within its hold
                let _ = board.ask("POST", "/stop");
            })
            .map_err(|e| e.to_string())?;
        Ok(Runner { stop, thread: Mutex::new(Some(thread)) })
    }

    /// Dark, and no more trains.
    pub(crate) fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = t.join();
        }
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.stop();
    }
}

/// What lights a stream's frames, as the stream drives it ([`crate::live`]).
pub trait Light: Send + Sync {
    /// A frame, as it arrives.
    fn frame(&self, ts_ns: i64, meta: &FrameMeta);
    /// A `STATUS` of the phone's.
    fn status(&self, s: &Json);
    /// The frame is decoded: what the light did in it is added to `meta`. When the frame was, where two phones have to know that of
    /// each other's.
    fn decoded(&self, ts_ns: i64, luma: Luma, meta: &mut FrameMeta) -> Option<Moment>;
    /// What the tracker says of the frame: how far off what it sees is, mm, and how fast the picture goes, px/s of a frame `width` wide.
    fn seen(&self, _ts_ns: i64, _far_mm: Option<f64>, _px_s: Option<f64>, _width: usize) {}
    fn describe(&self) -> Value;
    /// What there is to tell since the last time: for a person, and for the log.
    fn said(&self) -> Vec<(String, Value)>;
    /// The stream is over.
    fn stop(&self);
}

/// When a frame of one of two phones was ([`crate::pair_strobe`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moment {
    /// The number of the flash that lit it, all of it and alone: the other phone's frame of that flash has the same, and the
    /// numbers grow with the flashes. `None` where that is not sure, or where something else exposed the frame.
    pub n: Option<i64>,
    /// On phone a's camera clock: the flash's, else the middle of the frame's own exposure. `None` until the clocks are known.
    pub t_ns: Option<i64>,
}

/// The board run in step with a stream, until stopped or dropped.
pub struct Strobe {
    core: Arc<Mutex<Core>>,
    runner: Runner,
}

impl Strobe {
    pub fn start(board: Board, o: &Options) -> Result<Strobe, String> {
        let (o, most_us, told) = board.fit(o, false);
        let mut core = Core::lit(&o, most_us);
        core.said = told;
        let core = Arc::new(Mutex::new(core));
        let runner = Runner::start(board, core.clone())?;
        Ok(Strobe { core, runner })
    }

    pub fn core(&self) -> MutexGuard<'_, Core> {
        held(&self.core)
    }

    /// Dark, and no more trains.
    pub fn stop(&self) {
        self.runner.stop();
    }
}

impl Light for Strobe {
    fn frame(&self, ts_ns: i64, meta: &FrameMeta) {
        self.core().frame(ts_ns, meta);
    }

    fn status(&self, s: &Json) {
        self.core().status(s);
    }

    fn decoded(&self, ts_ns: i64, luma: Luma, meta: &mut FrameMeta) -> Option<Moment> {
        let t = Instant::now();
        while self.core().waits(ts_ns) && t.elapsed() < ANSWER {
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut core = self.core();
        if core.wants(ts_ns) {
            core.picture(ts_ns, &brightness(luma));
        }
        core.light(ts_ns, meta);
        drop(core);
        if meta.flash_ns.is_some() {
            let levels = Levels::of(luma);
            self.core().shows(ts_ns, meta, &levels);
        }
        None
    }

    fn seen(&self, ts_ns: i64, far_mm: Option<f64>, px_s: Option<f64>, width: usize) {
        self.core().light.seen(ts_ns, far_mm, px_s, width);
    }

    fn describe(&self) -> Value {
        self.core().describe()
    }

    fn said(&self) -> Vec<(String, Value)> {
        self.core().said()
    }

    fn stop(&self) {
        Strobe::stop(self);
    }
}

pub(crate) fn held<C>(m: &Mutex<C>) -> MutexGuard<'_, C> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A phone, a board and a scene, each on its own clock.
    pub(crate) struct World {
        /// The board's clock: this far ahead of the camera's, and this much faster.
        pub(crate) ahead_ns: f64,
        pub(crate) drift: f64,
        /// One way of an exchange takes this much longer, and an LED lights this late.
        pub(crate) lopsided_ns: i64,
        pub(crate) led_late_ns: i64,
        pub(crate) period_ns: f64,
        pub(crate) shutter: Shutter,
        /// The room's light and the flash's, and the noise of a row, levels.
        pub(crate) room: f64,
        pub(crate) flash: f64,
        pub(crate) noise: f64,
        pub(crate) random: u64,
        /// What the board runs, and what it ran before, from which moment on.
        pub(crate) trains: Vec<(i64, Train)>,
        pub(crate) boot: i64,
    }

    impl World {
        pub(crate) fn new() -> World {
            World {
                ahead_ns: 7.5e12,
                drift: 40e-6,
                lopsided_ns: 1_400_000,
                led_late_ns: 150_000,
                period_ns: 33_321_484.4,
                shutter: Shutter { exposure_ns: EXPOSURE_NS, skew_ns: 20_087_867 },
                room: 12.0,
                flash: 60.0,
                noise: 1.0,
                random: 88172645463325252,
                trains: Vec::new(),
                boot: 5,
            }
        }

        pub(crate) fn uniform(&mut self) -> f64 {
            self.random ^= self.random << 13;
            self.random ^= self.random >> 7;
            self.random ^= self.random << 17;
            (self.random >> 11) as f64 / (1u64 << 53) as f64
        }

        pub(crate) fn board_us(&self, cam_ns: f64) -> i64 {
            ((cam_ns * (1.0 + self.drift) + self.ahead_ns) / 1000.0).floor() as i64
        }

        pub(crate) fn camera_ns(&self, board_us: f64) -> f64 {
            (board_us * 1000.0 - self.ahead_ns) / (1.0 + self.drift)
        }

        pub(crate) fn frame_ns(&self, n: i64) -> i64 {
            874_488_056_665_222 + (n as f64 * self.period_ns).round() as i64
        }

        pub(crate) fn meta(&self) -> FrameMeta {
            FrameMeta { exposure_ns: Some(self.shutter.exposure_ns), skew_ns: Some(self.shutter.skew_ns), duration_ns: Some(33_333_333), ..FrameMeta::default() }
        }

        /// An exchange begun at camera time `t`: some milliseconds, now and then many.
        pub(crate) fn exchange(&mut self, t: i64) -> Exchange {
            let wait = |r: f64| (900_000.0 + if r > 0.8 { 9e6 * r } else { 1.5e6 * r }) as i64;
            let (out, back) = (wait(self.uniform()) + self.lopsided_ns, wait(self.uniform()));
            let t2 = self.board_us((t + out) as f64);
            Exchange { t1_ns: t, t2_us: t2, t3_us: t2 + 200, t4_ns: t + out + 200_000 + back, boot: Some(self.boot) }
        }

        pub(crate) fn run(&mut self, t: Train, cam_ns: i64) -> Reply {
            let now_us = self.board_us(cam_ns as f64);
            self.trains.push((now_us, t));
            Reply { boot: self.boot, now_us, until_us: now_us + HOLD_MS as i64 * 1000 }
        }

        /// The pulses of `output` near camera time `cam_ns`: their middles, on the camera clock, with their lengths. A train is run
        /// from when it was given to when the next is, and none of its pulses that would have begun before that: so one due
        /// just then is lost when the new train has it a little earlier than the old.
        pub(crate) fn pulses(&self, output: char, cam_ns: i64) -> Vec<(f64, f64)> {
            let at = self.board_us(cam_ns as f64);
            let first = self.trains.iter().rposition(|(_, t)| t.boot != Some(self.boot)).map_or(0, |i| i + 1);
            let trains = &self.trains[first..];
            let near = trains.partition_point(|(since, _)| *since <= at);
            let mut all = Vec::new();
            for i in near.saturating_sub(2)..(near + 2).min(trains.len()) {
                let (since, t) = &trains[i];
                let until = trains.get(i + 1).map_or(i64::MAX, |t| t.0);
                let Some((p, delay)) = t.pulses.iter().find(|(p, _)| p.output == output) else { continue };
                let n = (at - t.t0_us) * 1000 / t.period_ns as i64;
                all.extend(
                    (n - 4..n + 5)
                        .map(|n| (t.t0_us + n * t.period_ns as i64 / 1000 + *delay as i64 + (p.longest() - p.width(n)) as i64 / 2, p.width(n)))
                        .filter(|(start, us)| *us > 0 && (*since..until).contains(start))
                        .map(|(start, us)| (self.camera_ns(start as f64 + us as f64 / 2.0) + self.led_late_ns as f64, us as f64 * 1000.0)),
                );
            }
            all
        }

        /// The rows of the frame at `ts`: each lit by the room for its exposure and by the flashes that fall in it.
        pub(crate) fn picture(&mut self, ts: i64, rows: usize) -> Vec<f32> {
            let flashes = self.pulses('a', ts);
            (0..rows)
                .map(|y| {
                    let open = ts as f64 + self.shutter.skew_ns as f64 * (y as f64 + 0.5) / rows as f64;
                    let close = open + self.shutter.exposure_ns as f64;
                    let lit: f64 = flashes.iter().map(|(m, w)| ((m + w / 2.0).min(close) - (m - w / 2.0).max(open)).clamp(0.0, *w) / 1e6).sum();
                    // a scene of dark and bright bands
                    let albedo = 0.5 + 0.4 * (y as f64 / 23.0).sin();
                    let noise = self.noise * (self.uniform() + self.uniform() - 1.0);
                    (albedo * (self.room + self.flash * lit) + noise).round().clamp(0.0, 255.0) as f32
                })
                .collect()
        }
    }

    /// `frames` frames through a core, as a stream brings them: each some
    /// frames after it was taken, every seventh lost, ten exchanges a second
    /// that come together once a second. Returns what the engine was told of each.
    fn play(w: &mut World, c: &mut Core, from: i64, frames: i64) -> Vec<(i64, FrameMeta)> {
        play_late(w, c, from, frames, |_| 120_000_000)
    }

    /// As `play`, each frame `late` ns after it was taken.
    fn play_late(w: &mut World, c: &mut Core, from: i64, frames: i64, late: impl Fn(i64) -> i64) -> Vec<(i64, FrameMeta)> {
        let mut told = Vec::new();
        let mut status = Vec::new();
        for n in from..from + frames {
            let ts = w.frame_ns(n);
            let now = ts + late(n);
            if n % 3 == 0 {
                status.push(w.exchange(now - 40_000_000));
            }
            if n % 30 == 29 {
                c.exchanged(&std::mem::take(&mut status));
            }
            if n % 7 == 3 {
                continue;
            }
            let mut meta = w.meta();
            c.frame(ts, &meta);
            if c.wants(ts) {
                let p = w.picture(ts, 720);
                c.picture(ts, &p);
            }
            c.light(ts, &mut meta);
            told.push((ts, meta));
            if let Some(t) = c.next() {
                let r = w.run(t.clone(), now);
                c.posted(&t, &r);
            }
        }
        told
    }

    fn pulses(s: &[&str]) -> Vec<Pulse> {
        s.iter().map(|s| Pulse::parse(s).unwrap()).collect()
    }

    /// In every frame the engine is told a flash of, the flash is where it is
    /// said to be, and the laser on where it is said to be; the worst error, ms.
    fn check(w: &World, told: &[(i64, FrameMeta)]) -> (usize, f64) {
        let (mut n, mut worst) = (0, 0.0f64);
        for (ts, m) in told {
            let in_frame = |o: char| w.pulses(o, *ts).into_iter().map(|p| p.0 - *ts as f64).find(|d| (0.0..w.period_ns).contains(d));
            if let Some(laser) = m.laser {
                assert_eq!(in_frame('d').is_some(), laser, "the laser in the frame at {ts}");
            }
            if let Some(at) = m.flash_at_ns {
                let d = in_frame('a').unwrap_or_else(|| panic!("no flash in the frame at {ts}"));
                worst = worst.max((d - at as f64).abs() / 1e6);
                n += 1;
            }
        }
        (n, worst)
    }

    #[test]
    fn the_flash_is_measured_and_stays_in_the_window_for_minutes() {
        let mut w = World::new();
        let mut c = Core::new(&pulses(&["a=2000", "d=1500/2"]), true);
        let told = play(&mut w, &mut c, 0, 450);
        let said: Vec<String> = c.said().into_iter().map(|s| s.0).collect();
        assert_eq!(said.len(), 2, "{said:?}");
        assert!(said[0].contains("measured") && !said[0].contains("NOT"), "{said:?}");
        let (n, worst) = check(&w, &told);
        eprintln!("{said:?}\nin 15 s: {n} frames told lit, the flash at most {worst:.3} ms off");
        assert!(n > 100 && worst < 0.7, "{n} frames, {worst} ms");
        // the laser's frames are those of one parity
        let lit: Vec<bool> = told.iter().filter(|t| t.1.flash_at_ns.is_some()).map(|t| t.1.laser.unwrap()).collect();
        assert!(lit.iter().filter(|l| **l).count().abs_diff(lit.len() / 2) <= 2);
        // four minutes on, from a clock 40 ppm fast
        let told = play(&mut w, &mut c, 450, 7200);
        let (n, worst) = check(&w, &told);
        eprintln!("in 4 min: {n} frames, at most {worst:.3} ms off");
        // but for the few whose pulse a renewal may have cost
        assert!(n + 60 > told.len() && worst < 0.7, "{n} of {}, {worst} ms", told.len());
        assert_eq!(c.describe()["state"], "running");
    }

    /// A renewal may cost the pulse that is due just then: the frame is told of none, also where the measured moment lies
    /// milliseconds from what the clocks say (up to 2.8 ms on the A23).
    #[test]
    fn a_pulse_lost_to_a_renewal_is_not_told_however_large_the_trim() {
        for seed in 1..=60u64 {
            for lopsided_ns in [-5_500_000, 5_500_000] {
                let mut w = World { random: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), lopsided_ns, ..World::new() };
                let mut c = Core::new(&pulses(&["a=1500", "d=2500"]), true);
                let told = play_late(&mut w, &mut c, 0, 2400, |n| 105_000_000 + n * 7_919_317 % 33_321_484);
                assert!(c.trim_ns.abs() > 1_500_000, "{} ns", c.trim_ns);
                // it asserts that each flash and each laser it was told of is there
                let (n, _) = check(&w, &told);
                assert!(n > 1200, "seed {seed}: {n} frames");
            }
        }
    }

    /// Forty phones, each with its own scatter of the exchanges: how far the
    /// flash strays in the first half minute, and from then on.
    #[test]
    fn it_holds_whatever_the_exchanges_scatter() {
        let (mut early, mut late) = (Vec::new(), Vec::new());
        for seed in 1..=40u64 {
            let mut w = World { random: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), drift: (seed as f64 - 20.0) * 3e-6, ..World::new() };
            let mut c = Core::new(&pulses(&["a=2000", "d=1500/2"]), true);
            let told = play(&mut w, &mut c, 0, 900);
            let (n, worst) = check(&w, &told);
            assert!(n > 400, "seed {seed}: {n} frames");
            early.push(worst);
            let told = play(&mut w, &mut c, 900, 900);
            late.push(check(&w, &told).1);
        }
        early.sort_by(f64::total_cmp);
        late.sort_by(f64::total_cmp);
        eprintln!("forty runs, the worst frame of each, ms: the first 30 s median {:.2}, worst {:.2}; the next 30 s {:.2}, {:.2}", early[20], early[39], late[20], late[39]);
        // a 2 ms pulse has 2.9 ms to either side
        assert!(early[39] < 2.0 && late[39] < 1.5, "{early:?} {late:?}");
    }

    #[test]
    fn unmeasured_it_is_as_good_as_the_clocks() {
        let mut w = World::new();
        let mut c = Core::new(&pulses(&["a=2000"]), false);
        let told = play(&mut w, &mut c, 0, 450);
        let (n, worst) = check(&w, &told);
        eprintln!("unmeasured: {n} frames, at most {worst:.3} ms off");
        // half of the 1.4 ms one way takes longer, less the 0.15 ms the LED is late, and the exchanges' own scatter
        assert!(n > 200 && worst < 1.8, "{n}, {worst}");
        assert!(told.iter().all(|t| t.1.laser.is_none()), "no laser on the board: nothing to say of one");
    }

    #[test]
    fn a_flash_not_seen_is_said_and_the_clocks_alone_do() {
        let mut w = World { flash: 0.0, ..World::new() };
        let mut c = Core::new(&pulses(&["a=2000", "d=1500/2"]), true);
        let told = play(&mut w, &mut c, 0, 450);
        let said = c.said();
        assert!(said[0].0.contains("cannot be measured") && said[1].0.contains("in step") && said[1].0.contains("no LED lights"), "{said:?}");
        assert_eq!(c.trim_ns, 0);
        // the engine is told of the laser, which nothing speaks against, and of no flash
        assert!(told.iter().all(|t| t.1.flash_at_ns.is_none()));
        assert!(told.iter().filter(|t| t.1.laser == Some(true)).count() > 80);
        check(&w, &told);
    }

    #[test]
    fn a_flash_the_room_outshines_is_measured_but_is_not_what_exposed_the_frame() {
        // 28 ms of a lit room against 2 ms of a flash
        let mut w = World { room: 170.0, flash: 20.0, ..World::new() };
        let mut c = Core::new(&pulses(&["a=2000", "d=1500/2"]), true);
        let told = play(&mut w, &mut c, 0, 500);
        let said = c.said();
        assert!(said[0].0.contains("measured") && said[0].0.contains("outshines") && !said[0].0.contains("cannot"), "{said:?}");
        assert!(told.iter().all(|t| t.1.flash_at_ns.is_none()) && told.iter().any(|t| t.1.laser == Some(true)));
        let (_, worst) = check(&w, &told);
        assert_eq!(worst, 0.0);
    }

    #[test]
    fn a_board_that_fails_or_is_another_is_claimed_nothing_of() {
        let mut w = World::new();
        let mut c = Core::new(&pulses(&["a=2000", "d=1500/2"]), false);
        play(&mut w, &mut c, 0, 300);
        let ts = w.frame_ns(300);
        c.frame(ts, &w.meta());
        let told = |c: &Core| {
            let mut m = w.meta();
            c.light(ts, &mut m);
            m
        };
        assert!(told(&c).laser.is_some() && told(&c).flash_ns.is_some());
        c.failed("no answer".into());
        assert_eq!(told(&c), w.meta());
        // an answer on another clock than the train was made for
        let t = c.next().unwrap();
        c.posted(&t, &Reply { boot: 6, now_us: 5, until_us: 2_000_005 });
        assert_eq!(told(&c), w.meta());
    }

    #[test]
    fn a_camera_started_anew_and_a_board_started_anew_are_followed() {
        let mut w = World::new();
        let mut c = Core::new(&pulses(&["a=2000", "d=1500/2"]), true);
        play(&mut w, &mut c, 0, 450);
        c.said();
        // the camera's pace jumps by a thirtieth of a frame; some frames later it is right again
        let mut told = Vec::new();
        for n in 460..560 {
            let ts = w.frame_ns(n) + 1_200_000;
            c.exchanged(&[w.exchange(ts + 100_000_000)]);
            let mut meta = w.meta();
            c.frame(ts, &meta);
            c.light(ts, &mut meta);
            told.push((ts, meta));
            if let Some(t) = c.next() {
                let r = w.run(t.clone(), ts + 120_000_000);
                c.posted(&t, &r);
            }
        }
        let (n, worst) = check(&w, &told);
        assert!((50..=80).contains(&n) && worst < 0.7, "{n} frames, {worst} ms");
        assert!(told[..WARM_FRAMES - 1].iter().all(|t| t.1.laser.is_none()), "nothing is claimed before it is known");
        // the board restarts: its clock is another one, and the train of the old one is refused by its answer
        w.boot = 6;
        w.ahead_ns = 3e9 - 874_488e9;
        let told = play(&mut w, &mut c, 1000, 400);
        assert!(told[40..110].iter().all(|t| t.1.laser.is_none()), "nothing is claimed of the new one before its clock is known");
        let (n, worst) = check(&w, &told[40..]);
        assert!(n > 150 && worst < 1.0, "{n}, {worst}");
    }

    #[test]
    fn too_short_an_exposure_is_refused_with_the_one_it_takes() {
        let mut w = World { shutter: Shutter { exposure_ns: 8_000_000, skew_ns: 20_087_867 }, ..World::new() };
        let mut c = Core::new(&pulses(&["a=2000"]), true);
        play(&mut w, &mut c, 0, 200);
        assert!(w.trains.is_empty());
        let why = c.describe()["problem"].as_str().unwrap().to_string();
        assert!(why.contains("0.0 ms in which every row is open") && why.contains("expose for 27 ms"), "{why}");
        // and a phone that cannot reach the board
        let mut c = Core::new(&pulses(&["a=2000"]), true);
        c.status(&Json::from_value(json!({"clock": {"exchanges": [], "failed": 3, "last_error": "nothing answers"}})).unwrap());
        for n in 0..30 {
            c.frame(w.frame_ns(n), &w.meta());
        }
        assert!(c.next().is_none() && c.describe()["problem"].as_str().unwrap().contains("nothing answers"));
    }

    #[test]
    fn pulses_are_read_as_they_are_written() {
        assert_eq!(Pulse::parse("a=2000"), Ok(Pulse { output: 'a', widths: Widths::one(2000), every: 1, phase: 0 }));
        assert_eq!(Pulse::parse("d=1500/2+1"), Ok(Pulse { output: 'd', widths: Widths::one(1500), every: 2, phase: 1 }));
        let p = Pulse::parse("b=300|1200|0/2+1").unwrap();
        assert_eq!((p.widths, p.longest(), p.round()), (Widths::of(&[300, 1200, 0]).unwrap(), 1200, 6));
        assert_eq!((-6..7).map(|n| p.width(n)).collect::<Vec<_>>(), [0, 300, 0, 1200, 0, 0, 0, 300, 0, 1200, 0, 0, 0]);
        for bad in ["", "a", "e=5", "ab=5", "a=0", "a=-5", "a=5/0", "a=5/2+2", "a=5/2/3", "a=5 ", "a=0|0", "a=|5", "a=5|", "a=1|2|3|4|5|6|7|8|9"] {
            assert!(Pulse::parse(bad).is_err(), "{bad}");
        }
        let t = Train { t0_us: 5, period_ns: 33_321_484, pulses: vec![(Pulse::parse("d=1500/2").unwrap(), 23_294)], made: 0, boot: None };
        assert_eq!(t.path(77), "/strobe?owner=77&t0_us=5&period_ns=33321484&hold_ms=2000&d=1500,23294,2,0");
        let t = Train { pulses: vec![(p, 23_294)], ..t };
        assert!(t.path(77).ends_with("&b=300|1200|0,23294,2,1"));
    }

    /// Of two flashes in turn each comes with the laser and without: in every second frame it would only ever meet the short one.
    #[test]
    fn the_laser_meets_both_of_two_flashes() {
        let o = Options::new("").with(pulses(&["a=300", "d=1500/2"]), false, Some(4.0)).unwrap().laser_in_both();
        let mut c = Core::lit(&Options { measure: false, ..o }, 2500);
        let mut w = World::new();
        let told = play(&mut w, &mut c, 0, 600);
        let (n, _) = check(&w, &told);
        let count = |us: i64, laser: bool| told.iter().filter(|t| t.1.flash_ns == Some(us * 1000) && t.1.laser == Some(laser)).count();
        let all = [count(300, true), count(1200, true), count(300, false), count(1200, false)];
        assert!(n > 350 && all.iter().sum::<usize>() == n && all.iter().all(|k| k * 5 > n), "{all:?} of {n}");
        // one that is in every frame, or has a cycle of its own, stays as it is
        for d in ["d=2500", "d=1500|0|0"] {
            let o = Options::new("").with(pulses(&["a=300", d]), false, Some(4.0)).unwrap();
            assert_eq!(o.clone().laser_in_both().pulses, o.pulses);
        }
    }

    /// The board cuts neither of two flashes: the short one begins shorter where the long one would be too long.
    #[test]
    fn the_long_flash_is_as_many_times_as_long_as_was_asked_for() {
        for (us, times, want) in [(2000, 4.0, [625, 2500]), (300, 4.0, [300, 1200]), (2000, 1.5, [1666, 2499]), (2500, 1.0, [2500, 2500])] {
            for auto in [false, true] {
                let o = Options::new("").with(pulses(&[&format!("a={us}"), "d=2500"]), auto, Some(times)).unwrap();
                assert_eq!(Core::lit(&o, 2500).pulses[0].widths.steps(), want, "{us} and {times} times");
                assert_eq!(o.shorter(2500).map(|t| t.1["us"].clone()), (want[0] < us).then(|| json!(want)));
            }
        }
        // one flash stays what it is
        let o = Options::new("").with(pulses(&["a=2000", "b=900"]), false, None).unwrap();
        assert_eq!(Core::lit(&o, 2500).pulses, o.pulses);
        assert!(o.shorter(2500).is_none() && o.longest() == 2000);
    }

    /// Whatever flickers is warned of, and with 15 times a second where that is so.
    #[test]
    fn every_flicker_is_warned_of() {
        let o = |measure, two| Options { measure, ..Options::new("") }.with(pulses(&["a=300", "d=2500"]), false, two).unwrap();
        for (o, pair, says) in [(o(true, None), false, "in every second one: 15 times"), (o(false, None), false, "30 times"), (o(false, Some(4.0)), false, "15 times a second at 30"), (o(true, None), true, "about 15 times a second, and half"), (o(true, Some(4.0)), true, "7 times")] {
            let w = o.warning(pair).unwrap();
            assert!(w.contains(says) && w.contains("photosensitive epilepsy"), "{says}: {w}");
        }
        assert_eq!(Options::new("").with(pulses(&["d=2500"]), false, None).unwrap().warning(false), None, "the laser alone is a line");
    }

    #[test]
    fn brightness_is_a_mean_a_row() {
        let y: Vec<u8> = (0..8).flat_map(|r| [r * 10; 16]).collect();
        assert_eq!(brightness(Luma { w: 16, h: 8, y: &y, limited: false }), (0..8).map(|r| r as f32 * 10.0).collect::<Vec<_>>());
        assert_eq!(brightness(Luma { w: 4, h: 2, y: &[16, 16, 16, 16, 235, 235, 235, 235], limited: true }), [0.0, 255.0]);
    }
}
