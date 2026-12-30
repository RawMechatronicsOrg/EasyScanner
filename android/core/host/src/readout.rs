//! How long a camera takes from its first row to its last, measured with the
//! strobe board (`easyscanner-host readout`): phones report it wrong, a Galaxy
//! A23 20.09 ms where it takes 29.65 (strobe/README.md), and the flash misses
//! rows by it.
//!
//! A flash in the middle of the readout lights the rows that are open by then:
//! the picture ends at the row that was just opening. Two such flashes end at
//! two rows, and the time between them over the rows between them is the
//! readout. What the clocks do not know, how much longer one way takes and how
//! late an LED lights, is the same for both and falls out. They come first at a
//! quarter and at three quarters of the readout the phone reports, and then,
//! the readout roughly known by that, near its two ends.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use easyscanner_engine::FrameMeta;
use easyscanner_stream::clock::RefClock;
use easyscanner_stream::message::Json;
use serde_json::{Value, json};

use crate::live::{LiveOptions, Opening, Role, Stream};
use crate::pair::Open;
use crate::pair_strobe::GAP_NS;
use crate::flash::Luma;
use crate::strobe::{Board, Conductor, Core, Light, Moment, Pulse, Reply, Rows, Runner, Train, Widths, brightness, edge, held};

/// Slow enough for every row to be open at once for a long time, whatever the readout.
const FPS: i64 = 15;
/// The pulse of each LED output, on every second frame.
const PULSE_US: u32 = 500;
/// How often it is measured once it is roughly known.
const TIMES: usize = 3;
/// No camera takes longer.
const MOST_NS: f64 = 1e8;
/// It is given up after this long.
const WAIT: Duration = Duration::from_secs(120);

#[derive(Clone, Debug, PartialEq)]
pub struct Readout {
    /// Each time it was measured, ns, in order of size.
    pub each_ns: Vec<i64>,
    pub reported_ns: i64,
}

impl Readout {
    pub fn ns(&self) -> i64 {
        let v = &self.each_ns;
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2
    }
}

impl fmt::Display for Readout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |ns: i64| ns as f64 / 1e6;
        write!(
            f,
            "readout {:.2} ms ({:.2} to {:.2} in {} measurements); the phone reports {:.2} ms: --readout-ns {}",
            ms(self.ns()),
            ms(self.each_ns[0]),
            ms(self.each_ns[self.each_ns.len() - 1]),
            self.each_ns.len(),
            ms(self.reported_ns),
            self.ns()
        )
    }
}

/// Where in the readout the two flashes are: by what the phone reports, then by what that gave, each time somewhere else, for a
/// dark thing in the picture hides where a flash ends; …
const PARTS: [[f64; 2]; 1 + TIMES] = [[0.25, 0.75], [0.12, 0.88], [0.16, 0.84], [0.2, 0.8]];
/// … and which comes when: the clocks' fit creeps from second to second, and taken there and back that falls out.
const ORDER: [usize; 4] = [0, 1, 1, 0];

/// The measurement, without a clock or a network of its own, as [`Core`].
pub struct Measure {
    core: Core,
    /// What a flash adds when it reaches every row, once that is known.
    all: Option<Vec<f64>>,
    rows: Rows,
    /// The rows at which the flashes of this round ended, as shares of all, in [`ORDER`].
    ends: Vec<f64>,
    /// The readout as each round found it, ns: the first one is the rough one.
    each_ns: Vec<f64>,
    done: Option<Result<Readout, String>>,
}

impl Measure {
    pub fn new() -> Measure {
        let pulses: Vec<Pulse> = ['a', 'b', 'c'].into_iter().map(|output| Pulse { output, widths: Widths::one(PULSE_US), every: 2, phase: 0 }).collect();
        // the core flashes where it is told to, and measures nothing itself
        Measure { core: Core::new(&pulses, false), all: None, rows: Rows::default(), ends: Vec::new(), each_ns: Vec::new(), done: None }
    }

    pub fn core(&mut self) -> &mut Core {
        &mut self.core
    }

    pub fn done(&self) -> Option<&Result<Readout, String>> {
        self.done.as_ref()
    }

    /// Where this round's two flashes are, ns from the frame's timestamp.
    fn at(&self, reported_ns: i64) -> [f64; 2] {
        let of = self.each_ns.first().copied().unwrap_or(reported_ns as f64);
        PARTS[self.each_ns.len()].map(|p| p * of)
    }

    /// The frame's rows: mean brightness each.
    pub fn picture(&mut self, ts_ns: i64, brightness: &[f32]) {
        let (Some(n), Some(s), None) = (self.core.under(ts_ns), self.core.shutter, &self.done) else { return };
        self.rows.add(n.rem_euclid(2) == 0, brightness);
        if !self.rows.full() {
            return;
        }
        let light = std::mem::take(&mut self.rows).light();
        match &self.all {
            None => self.all = Some(light),
            Some(all) => match edge(all, &light) {
                Ok(row) => self.ends.push(row / all.len() as f64),
                Err(why) => {
                    self.done = Some(Err(format!("the flash ends nowhere in the picture ({why}): hold the phone still before something plain that the LEDs light, in a dark room")));
                    return;
                }
            },
        }
        if self.ends.len() == ORDER.len() {
            let [from, to] = self.at(s.skew_ns);
            let e = std::mem::take(&mut self.ends);
            let found = 2.0 * (to - from) / (e[1] + e[2] - e[0] - e[3]);
            if !(found > 0.0 && found < MOST_NS) {
                self.done = Some(Err("the later flash did not end lower in the picture than the earlier one".into()));
                return;
            }
            self.each_ns.push(found);
        }
        if self.each_ns.len() > TIMES {
            let mut each_ns: Vec<i64> = self.each_ns[1..].iter().map(|r| r.round() as i64).collect();
            each_ns.sort_unstable();
            self.done = Some(Ok(Readout { each_ns, reported_ns: s.skew_ns }));
            return;
        }
        self.core.aim_ns = Some(self.at(s.skew_ns)[ORDER[self.ends.len()]] as i64);
        self.core.again();
    }
}

impl Default for Measure {
    fn default() -> Measure {
        Measure::new()
    }
}

impl Conductor for Measure {
    fn next(&mut self) -> Option<Train> {
        self.done.is_none().then(|| self.core.next()).flatten()
    }

    fn posted(&mut self, t: &Train, r: &Reply) {
        self.core.posted(t, r);
    }

    fn failed(&mut self, why: String) {
        self.core.failed(why);
    }
}

struct Lamp {
    m: Arc<Mutex<Measure>>,
    runner: Runner,
}

impl Light for Lamp {
    fn frame(&self, ts_ns: i64, meta: &FrameMeta) {
        held(&self.m).core.frame(ts_ns, meta);
    }

    fn status(&self, s: &Json) {
        held(&self.m).core.status(s);
    }

    fn decoded(&self, ts_ns: i64, luma: Luma, _meta: &mut FrameMeta) -> Option<Moment> {
        held(&self.m).picture(ts_ns, &brightness(luma));
        None
    }

    fn describe(&self) -> Value {
        held(&self.m).core.describe()
    }

    fn said(&self) -> Vec<(String, Value)> {
        Vec::new()
    }

    fn stop(&self) {
        self.runner.stop();
    }
}

/// Measures a phone's readout: a stream of a minute at most, of which nothing is kept.
pub fn run(phone: &str, strobe: &str, lock: Option<&Value>, iso: Option<i64>) -> Result<Readout, String> {
    let mut open = Open::find("phone", phone, lock)?;
    let board = Board::find(strobe)?;
    let clock_url = board.clock_url();
    let m = Arc::new(Mutex::new(Measure::new()));
    eprintln!("WARNING: the LEDs flash 7 times a second for a minute or less. Flicker can trigger a seizure in people with photosensitive epilepsy: nobody who may have it may be in the room");
    let runner = Runner::start(board, m.clone())?;
    let mut body = json!({"fps": FPS, "exposure_ns": 1_000_000_000 / FPS - GAP_NS, "clock": clock_url, "imu_hz": 0, "results": false});
    if let Some(iso) = iso {
        body["iso"] = json!(iso);
    }
    open.open(&body)?;
    let clock = RefClock::new();
    let dir = Scratch(std::env::temp_dir().join(format!("easyscanner-readout-{}-{}", std::process::id(), clock.boot)));
    let (tcp, reader, hello) = open.meet(&clock, "readout")?;
    let o = LiveOptions { script: Vec::new(), print: false, ..LiveOptions::new(dir.0.clone()) };
    let opening = Opening { hello: hello.clone(), address: open.address().to_string(), open: None, calibration: Some(Vec::new()), status_device: None };
    let stream = Stream::create(&o, Role::Hosted, "readout", &clock, opening)?;
    stream.light_with(Lamp { m: m.clone(), runner });
    let attached = stream.attach(reader, &tcp, &hello, open.address().to_string());
    let t = Instant::now();
    let mut told = Instant::now();
    let done = loop {
        if let Err(e) = &attached {
            break Err(e.clone());
        }
        if let Some(d) = held(&m).done() {
            break d.clone();
        }
        let problem = held(&m).core.problem.clone();
        if stream.is_done() || !stream.is_connected() {
            break Err(format!("the stream ended: {}", stream.why_lost()));
        }
        if t.elapsed() > WAIT {
            break Err(problem.unwrap_or_else(|| "no measurement within two minutes".into()));
        }
        if told.elapsed() > Duration::from_secs(5) {
            told = Instant::now();
            eprintln!("readout: {}", problem.unwrap_or_else(|| "measuring: hold the phone still".into()));
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    stream.end("done");
    stream.wait(Duration::from_secs(60));
    done
}

/// A folder that is gone afterwards.
struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use easyscanner_stream::clock::Exchange;

    /// A camera that reads out in `real_ns` and says `reported_ns`, 15 frames a second, a board on a clock of its own whose
    /// exchanges take 1.4 ms longer one way, and LEDs that light 0.15 ms late.
    fn measured(real_ns: i64, reported_ns: i64, flash: f64) -> Result<Readout, String> {
        const ROWS: usize = 540;
        let (period, exposure) = (66_666_667i64, 66_346_667i64);
        let board_us = |cam_ns: i64| (cam_ns + 7_000_000_000_000) / 1000;
        let mut m = Measure::new();
        let mut trains: Vec<(i64, Train)> = Vec::new();
        let mut random = 88172645463325252u64;
        let mut uniform = || {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            (random >> 11) as f64 / (1u64 << 53) as f64
        };
        for n in 0..900i64 {
            let ts = 1_000_000_000 + n * period;
            let now = ts + real_ns + exposure + 30_000_000;
            let (out, back) = (900_000 + 1_400_000 + (1.5e6 * uniform()) as i64, 900_000 + (1.5e6 * uniform()) as i64);
            m.core.exchanged(&[Exchange { t1_ns: now, t2_us: board_us(now + out), t3_us: board_us(now + out), t4_ns: now + out + back, boot: Some(3) }]);
            let meta = FrameMeta { exposure_ns: Some(exposure), skew_ns: Some(reported_ns), duration_ns: Some(period), ..FrameMeta::default() };
            m.core.frame(ts, &meta);
            // the middle of each flash near the frame, on the camera's clock
            let flashes: Vec<i64> = trains
                .iter()
                .enumerate()
                .flat_map(|(i, (since, t))| {
                    let until = trains.get(i + 1).map_or(i64::MAX, |t| t.0);
                    let (p, delay) = t.pulses[0];
                    let at = (board_us(ts) - t.t0_us) * 1000 / t.period_ns as i64;
                    (at - 3..at + 4)
                        .filter(move |&k| p.fires(k))
                        .map(move |k| t.t0_us + k * t.period_ns as i64 / 1000 + delay as i64)
                        .filter(move |s| (*since..until).contains(s))
                        .map(move |s| s * 1000 - 7_000_000_000_000 + p.longest() as i64 * 500 + 150_000)
                })
                .collect();
            let rows: Vec<f32> = (0..ROWS)
                .map(|y| {
                    let open = ts + (real_ns as f64 * (y as f64 + 0.5) / ROWS as f64) as i64;
                    let lit = flashes.iter().filter(|f| (open..open + exposure).contains(f)).count() as f64;
                    let albedo = 0.6 + 0.2 * (y as f64 / 23.0).sin();
                    (albedo * (12.0 + flash * lit) + uniform() + uniform() - 1.0).round().clamp(0.0, 255.0) as f32
                })
                .collect();
            m.picture(ts, &rows);
            if let Some(d) = m.done() {
                return d.clone();
            }
            if let Some(t) = m.next() {
                let now_us = board_us(now);
                trains.push((now_us, t.clone()));
                m.posted(&t, &Reply { boot: 3, now_us, until_us: now_us + 2_000_000 });
            }
        }
        Err("it did not end".into())
    }

    #[test]
    fn a_readout_reported_too_short_or_right_is_found() {
        for (real, reported) in [(29_650_000, 20_087_867), (15_000_000, 15_000_000), (12_000_000, 14_000_000), (22_000_000, 12_000_000)] {
            let r = measured(real, reported, 60.0).unwrap();
            eprintln!("{real}: {r}");
            assert!((r.ns() - real).abs() < 200_000 && r.each_ns.len() == TIMES, "{r}");
            assert!(r.to_string().ends_with(&format!("--readout-ns {}", r.ns())));
        }
    }

    #[test]
    fn a_flash_that_is_not_seen_is_said() {
        let why = measured(29_650_000, 20_087_867, 0.0).unwrap_err();
        assert!(why.contains("too weak"), "{why}");
    }
}
