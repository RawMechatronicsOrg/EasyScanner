//! Whether the phones and the laser still sit on the mount as they were when
//! it was calibrated. A knock, a warm plastic part or a phone put back in its
//! holder a little askew bends the whole scan and leaves every single frame
//! looking good; only what both cameras saw of one flash shows it.
//!
//! **What the laser's line seen by both tells** ([`crate::stereo`]): how far it
//! is from the calibrated plane, over the last minute, as a shift of the plane
//! and its two tilts. It cannot tell whose fault that is. The same is seen when
//!
//! - the plane shifted, or b moved along the line between the lenses;
//! - the plane tilted ahead, or b turned in towards a or away;
//! - the plane tilted along its line, or b turned about where it looks.
//!
//! What b does otherwise (nods along the line, moves ahead or along it) moves
//! what the line shows by a small part of that, and mostly in the same ways.
//!
//! **What texture tells**: how far corners are beside the lines they must be
//! on, and only a turn or a shift of b makes them so. Its nod and its turn
//! about where it looks show well, that in towards a less so, and how far
//! apart the lenses are not at all. So where the line is off and the corners
//! are not, it is the laser or the distance between the phones, and where both
//! are, the phones have turned.
//!
//! **When it says so.** An error of the calibration itself is always there,
//! and is no news: the limit is three times what the calibration says of its
//! own. But it stays what it is: what the line shows now and did not in the
//! first minute is no fault of the calibration, and is told of much sooner
//! ([`CHANGED_MM`]). What a shiny thing does to the line's middle, or the other's shade, is
//! another in every place; so what is found has to hold in most tens of seconds
//! of the minute by themselves.
//!
//! On made-up scans, the calibration off by what it says of itself (b's turn by
//! 0.01 deg and its place by 0.05 mm about each axis, the plane by half of what
//! the two cameras had it apart): of 200 of 90 s, half of them on a part that
//! shines, none was doubted. The scan was 0.3 mm off then at the median and 1.0
//! at most, and the limit about 1.3. b turned in by 0.06 deg was told of in 24 of
//! 30 scans, by 0.08 in all; 1.3 mm off is told in half of the cases, 1.8 in
//! nearly all, 26 s after the first flash. A knock after the first minute is
//! told of within 50 s once it moves the scan by [`CHANGED_MM`], which b turned
//! in by 0.02 deg or moved by 0.15 mm does; of 200 scans of 150 s without one
//! none was doubted.

use std::collections::VecDeque;

use easyscanner_track::mat::{self, M, median};
use serde_json::{Value, json};

use crate::rig::Rig;
use crate::stereo::{AHEAD_MM, Depth, Line, LinePiece, TILT_MM};

/// So long is looked back, and it is looked at so often, ns; what is found has to hold in most of the pieces so long.
const BACK_NS: i64 = 60_000_000_000;
const EVERY_NS: i64 = 2_000_000_000;
const PIECE_NS: i64 = 10_000_000_000;
/// So many such pieces at least, each of so many flashes, or of so many corners.
const PIECES: usize = 3;
const FLASHES: usize = 15;
const CORNERS: usize = 100;
/// The scan off by less than this, mm, is never worth a word; nor is it before it is so many times what the calibration may be off.
const LEAST_MM: f64 = 0.35;
const SIGMAS: f64 = 3.0;
/// The scan off by so much more than in the first minute, mm: something moved. Where nothing did it came to 0.02 at most on made-up
/// scans, 0.10 on a part that shines.
const CHANGED_MM: f64 = 0.4;
/// Said once it is over the limit so often in a row, and taken back once it was so often under this share of it.
const STRIKES: usize = 2;
const AGAIN: usize = 5;
const UNDER: f64 = 0.6;
/// A piece of the time says the same when what it has is at least this share of what all have.
const SAME: f64 = 0.5;
/// The middle of the line of one flash, mm: what the light and the surface do to it that its points share.
const FLASH_MM: f64 = 0.03;
/// A corner is so many px beside its line by its noise and the lens's, and the lens's is the same again and again: no more than so
/// many count.
const CORNER_PX: f64 = 0.3;
const COUNT: f64 = 100.0;
/// Turns smaller than this, deg, are not worth a word.
const LEAST_DEG: f64 = 0.06;
/// Corners kept of one flash.
const KEPT: usize = 80;
/// Nothing on a mount moves farther without falling off: mm, and rad.
const FAR_MM: f64 = 3.0;
const FAR_RAD: f64 = 0.03;

struct Corner {
    t: i64,
    px: f64,
    mount: [f64; 6],
}

/// What a look back found.
#[derive(Clone, Copy, Debug, Default)]
pub struct Found {
    /// The scan is so far off by the line, mm (rms over where it was), and may be before it is said.
    pub scan_mm: f64,
    pub limit_mm: f64,
    /// It is so in most of the time.
    pub steady: bool,
    /// By how much more than in the first minute, mm, and whether that is so in most of the time; `None`: it is not over yet.
    pub changed: Option<(f64, bool)>,
    /// b's turn by the corners about each of a's axes, deg, and whether it is one for sure; `None`: there were too few.
    pub turned: Option<([f64; 3], bool)>,
}

pub struct Watch {
    /// What the calibration may be off, 1 sigma: b's turn (rad) and place (mm), the plane's shift (mm) and tilts (mm in [`TILT_MM`]).
    mount: [f64; 6],
    plane: [f64; 3],
    lines: VecDeque<(i64, LinePiece)>,
    flashes: VecDeque<i64>,
    corners: VecDeque<Corner>,
    /// When the first flash was that says anything, and what the plane was off by the end of the first minute.
    began: Option<i64>,
    first: Option<[f64; 3]>,
    looked: Option<i64>,
    pub found: Option<Found>,
    over: usize,
    under: usize,
    warns: bool,
    /// The last warning, while it holds.
    why: Option<String>,
    said: Vec<String>,
}

impl Watch {
    pub fn new(rig: &Rig) -> Watch {
        let (turn, shift) = (rig.sure.turn_deg.to_radians(), rig.sure.shift_mm);
        // the plane both cameras found together is surer than how far apart they had it alone
        let apart = rig.laser.map_or((0.02, 0.05), |p| (0.5 * p.apart_deg.unwrap_or(0.04), 0.5 * p.apart_mm.unwrap_or(0.1)));
        let tilt = apart.0.to_radians() * TILT_MM;
        Watch {
            mount: [turn, turn, turn, shift, shift, shift],
            plane: [apart.1, tilt, tilt],
            lines: VecDeque::new(),
            flashes: VecDeque::new(),
            corners: VecDeque::new(),
            began: None,
            first: None,
            looked: None,
            found: None,
            over: 0,
            under: 0,
            warns: false,
            why: None,
            said: Vec::new(),
        }
    }

    /// What the line of the flash at `t`, ns, says.
    pub fn line(&mut self, t: i64, l: &Line) {
        self.anew(t);
        if !l.pieces.is_empty() {
            self.began.get_or_insert(t);
            self.flashes.push_back(t);
            self.lines.extend(l.pieces.iter().map(|p| (t, p.clone())));
        }
    }

    /// The corners found in both pictures of it.
    pub fn corners(&mut self, t: i64, d: &[Depth]) {
        self.anew(t);
        let every = d.len().div_ceil(KEPT).max(1);
        self.corners.extend(d.iter().step_by(every).map(|d| Corner { t, px: d.across_px, mount: d.mount }));
    }

    /// A clock begun anew: what was seen by the old one is forgotten.
    fn anew(&mut self, t: i64) {
        if self.looked.is_some_and(|l| t < l - PIECE_NS) {
            (self.lines, self.flashes, self.corners, self.looked) = Default::default();
            // what the plane was off is of no clock
            self.began = None;
        }
    }

    /// Looks back from `t`, when it is time to.
    pub fn look(&mut self, t: i64) {
        self.anew(t);
        if self.looked.is_some_and(|l| t - l < EVERY_NS) {
            return;
        }
        self.looked = Some(t);
        let old = |q: i64| t - q > BACK_NS;
        while self.lines.front().is_some_and(|l| old(l.0)) {
            self.lines.pop_front();
        }
        while self.flashes.front().is_some_and(|l| old(*l)) {
            self.flashes.pop_front();
        }
        while self.corners.front().is_some_and(|c| old(c.t)) {
            self.corners.pop_front();
        }
        let (line, turned) = (self.by_line(t), self.by_corners(t));
        if line.is_none() && turned.is_none() {
            self.found = None;
            return;
        }
        let f = Found { turned, ..line.unwrap_or(Found { limit_mm: LEAST_MM, ..Found::default() }) };
        self.found = Some(f);
        let surely = f.turned.filter(|t| t.1).map(|t| mat_norm(t.0));
        let (off, changed) = (f.scan_mm > f.limit_mm && f.steady, f.changed.filter(|c| c.0 > CHANGED_MM && c.1));
        if off || changed.is_some() || surely.is_some() {
            (self.over, self.under) = (self.over + 1, 0);
        } else if f.scan_mm < UNDER * f.limit_mm && f.changed.is_none_or(|c| c.0 < UNDER * CHANGED_MM) {
            (self.over, self.under) = (0, self.under + 1);
        } else {
            (self.over, self.under) = (0, 0);
        }
        if self.warns && self.under >= AGAIN {
            (self.warns, self.why) = (false, None);
        }
        if self.over >= STRIKES {
            // a turn moves b's part of the scan by the lever, where the line does not show it
            let by_line = if off { f.scan_mm } else { changed.map_or(f.scan_mm, |c| c.0) };
            let off = by_line.max(surely.unwrap_or(0.0).to_radians() * AHEAD_MM);
            let what = match (surely, f.turned, changed) {
                (Some(deg), ..) => format!("The phones have turned against each other on the mount since the calibration, by {deg:.2} deg"),
                (None, _, Some(_)) => "The phones or the laser have moved on the mount during this scan".into(),
                (None, Some(_), None) => "The laser or the distance between the phones is not what it was at the calibration".into(),
                (None, None, None) => "The phones or the laser have moved on the mount since the calibration".into(),
            };
            let why = format!("{what}: the scan is {off:.1} mm off. Calibrate again.");
            if !std::mem::replace(&mut self.warns, true) {
                self.said.push(why.clone());
            }
            self.why = Some(why);
        }
    }

    pub fn said(&mut self) -> Vec<String> {
        std::mem::take(&mut self.said)
    }

    /// The warning, while it holds.
    pub fn why(&self) -> Option<&str> {
        self.why.as_deref()
    }

    /// For a program that watches: `state` is `"moved"`, `"holds"` or `"unknown"` while too little was seen by both.
    pub fn status(&self) -> Value {
        let round = |v: f64| (v * 1000.0).round() / 1000.0;
        let f = self.found;
        json!({
            "state": if self.warns { "moved" } else if f.is_some() { "holds" } else { "unknown" },
            "scan_off_mm": f.map(|f| round(f.scan_mm)), "limit_mm": f.map(|f| round(f.limit_mm)), "changed_mm": f.and_then(|f| f.changed).map(|c| round(c.0)),
            "turned_deg": f.and_then(|f| f.turned).map(|t| t.0.map(round)),
        })
    }

    /// Which piece of the time something was in.
    fn piece(now: i64, t: i64) -> usize {
        ((now - t).clamp(0, BACK_NS) / PIECE_NS) as usize
    }

    fn by_line(&mut self, now: i64) -> Option<Found> {
        let mut per = [0usize; (BACK_NS / PIECE_NS) as usize + 1];
        self.flashes.iter().for_each(|t| per[Watch::piece(now, *t)] += 1);
        if per.iter().filter(|n| **n >= FLASHES).count() < PIECES {
            return None;
        }
        let sigma: Vec<f64> = self.lines.iter().map(|(_, p)| FLASH_MM.hypot(p.spread_mm / (0.1 * p.points as f64).max(1.0).sqrt())).collect();
        let off: Vec<f64> = self.lines.iter().map(|(_, p)| p.off_mm).collect();
        let rows: Vec<[f64; 3]> = self.lines.iter().map(|(_, p)| p.plane).collect();
        let (x, _) = settle(&rows, &off, &sigma, [1.0 / FAR_MM; 3]);
        let at: Vec<usize> = self.lines.iter().map(|(t, _)| Watch::piece(now, *t)).collect();
        let n = rows.len() as f64;
        // what a plane that is off by `x` more than by `than` does to the scan where the line was, rms, and whether that is steady
        let scan = |x: [f64; 3], than: [f64; 3]| {
            let more: [f64; 3] = std::array::from_fn(|i| x[i] - than[i]);
            let told: Vec<f64> = self.lines.iter().map(|(_, p)| p.gain * dot(&p.plane, &more)).collect();
            let seen: Vec<f64> = self.lines.iter().map(|(_, p)| p.gain * (p.off_mm - dot(&p.plane, &than))).collect();
            ((told.iter().map(|v| v * v).sum::<f64>() / n).sqrt(), steady(&at, &seen, &told))
        };
        let (scan_mm, steady) = scan(x, [0.0; 3]);
        let changed = self.first.map(|f| scan(x, f));
        let own = |p: &LinePiece| -> f64 {
            let of = |r: &[f64], s: &[f64]| r.iter().zip(s).map(|(r, s)| (r * s).powi(2)).sum::<f64>();
            p.gain.powi(2) * (of(&p.mount, &self.mount) + of(&p.plane, &self.plane))
        };
        let limit_mm = LEAST_MM.max(SIGMAS * (self.lines.iter().map(|(_, p)| own(p)).sum::<f64>() / n).sqrt());
        if self.first.is_none() && self.began.is_some_and(|b| now - b >= BACK_NS) {
            self.first = Some(x);
        }
        Some(Found { scan_mm, limit_mm, steady, changed, turned: None })
    }

    fn by_corners(&self, now: i64) -> Option<([f64; 3], bool)> {
        let at: Vec<usize> = self.corners.iter().map(|c| Watch::piece(now, c.t)).collect();
        let mut per = [0usize; (BACK_NS / PIECE_NS) as usize + 1];
        at.iter().for_each(|i| per[*i] += 1);
        if per.iter().filter(|n| **n >= CORNERS).count() < PIECES {
            return None;
        }
        let rows: Vec<[f64; 6]> = self.corners.iter().map(|c| c.mount).collect();
        let px: Vec<f64> = self.corners.iter().map(|c| c.px).collect();
        let far = [FAR_RAD, FAR_RAD, FAR_RAD, FAR_MM, FAR_MM, FAR_MM].map(|v| 1.0 / v);
        let (x, h) = settle(&rows, &px, &vec![CORNER_PX; px.len()], far);
        // so many are not that many witnesses
        let mut h = mat::scaled(&h, (COUNT / px.len() as f64).min(1.0));
        (0..6).for_each(|i| h[i][i] += far[i] * far[i]);
        let mut c: M<3, 3> = mat::part(&mat::inv(&h), 0, 0);
        (0..3).for_each(|i| c[i][i] += self.mount[i].powi(2));
        let w = [x[0], x[1], x[2]];
        let z2 = dot(&w, &mat::vec_mul(&mat::inv(&c), &w)) / 3.0;
        let told: Vec<f64> = rows.iter().map(|r| dot(r, &x)).collect();
        let deg = w.map(f64::to_degrees);
        Some((deg, z2 > SIGMAS * SIGMAS && mat_norm(deg) > LEAST_DEG && steady(&at, &px, &told)))
    }
}

fn dot<const K: usize>(a: &[f64; K], b: &[f64; K]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn mat_norm(v: [f64; 3]) -> f64 {
    dot(&v, &v).sqrt()
}

/// The numbers `x` with `rows · x = off` as nearly as may be, those that fit none of the others held down; and what is known of them.
/// `far`: 1 over what each may be at most, or so.
fn settle<const K: usize>(rows: &[[f64; K]], off: &[f64], sigma: &[f64], far: [f64; K]) -> ([f64; K], M<K, K>) {
    let mut x = [0.0; K];
    let mut known = mat::diag(far.map(|f| f * f));
    let mut wide = f64::INFINITY;
    for _ in 0..12 {
        let (mut h, mut g) = (mat::diag(far.map(|f| f * f)), [0.0; K]);
        for ((r, o), s) in rows.iter().zip(off).zip(sigma) {
            let e = (o - dot(r, &x)) / (s * wide);
            let w = 1.0 / (s * s * (1.0 + e * e));
            for i in 0..K {
                g[i] += w * r[i] * o;
                for k in 0..K {
                    h[i][k] += w * r[i] * r[k];
                }
            }
        }
        let Some(next) = mat::solve_vec(&h, &g) else { break };
        (x, known) = (next, h);
        // as wide as they turn out to spread
        let mut e: Vec<f64> = rows.iter().zip(off).zip(sigma).map(|((r, o), s)| ((o - dot(r, &x)) / s).abs()).collect();
        wide = 2.4 * (1.48 * median(&mut e)).max(1.0);
    }
    (x, known)
}

/// Whether most pieces of the time say by themselves what all say together: `seen` against `told`, each in its piece `at`.
fn steady(at: &[usize], seen: &[f64], told: &[f64]) -> bool {
    let mut of = [(0.0f64, 0.0f64, 0usize); (BACK_NS / PIECE_NS) as usize + 1];
    // one far off is no witness of more than the others
    let most = 4.0 * (told.iter().map(|v| v * v).sum::<f64>() / told.len().max(1) as f64).sqrt();
    for ((i, s), t) in at.iter().zip(seen).zip(told) {
        let o = &mut of[*i];
        *o = (o.0 + s.clamp(-most, most) * t, o.1 + t * t, o.2 + 1);
    }
    let all: f64 = of.iter().map(|o| o.1).sum::<f64>() / told.len().max(1) as f64;
    // where little of it could be seen nothing is said
    let speak: Vec<bool> = of.iter().filter(|o| o.2 >= FLASHES && o.1 > 0.25 * all * o.2 as f64).map(|o| o.0 > SAME * o.1).collect();
    let no = speak.iter().filter(|s| !**s).count();
    speak.len() >= PIECES && no * 5 <= speak.len()
}

#[cfg(test)]
#[path = "watch_tests.rs"]
mod tests;
