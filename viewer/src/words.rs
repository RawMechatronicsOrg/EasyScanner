//! The numbers beside the picture and what is said of a scan: what each stands for is told where it is worked out here, and in README.md. A number that is not known
//! is a dash, and never a guess.

use std::time::Instant;

use crate::follow::{Link, Told};

/// Longer than this without a pose, and it is lost, s; without a new frame, and the phone is silent.
const LOST_S: f32 = 0.7;
const SILENT_S: f32 = 2.5;
/// With less of its memory free the card is as good as full, MB.
const TIGHT_MB: f32 = 400.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tone {
    /// Nothing is amiss.
    #[default]
    Calm,
    /// The person is to do something else.
    Now,
    /// Something does not work.
    Wrong,
}

/// What is said across the picture, to be read from two metres away.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Say {
    pub tone: Tone,
    pub title: String,
    pub more: String,
}

fn say(tone: Tone, title: &str, more: &str) -> Say {
    Say { tone, title: title.into(), more: more.into() }
}

/// What this program knows of itself.
#[derive(Clone, Copy, Debug, Default)]
pub struct Own {
    /// Its pictures a second, and what each takes the card for the cloud, ms.
    pub pictures: f32,
    pub card_ms: f32,
    /// Of the card's memory, for the cloud, bytes; and points not on the card yet.
    pub card_bytes: u64,
    pub waiting: usize,
    /// Pieces that are not drawn, for the card has no room for them.
    pub refused: usize,
    /// Of all points those in the last picture.
    pub drawn: usize,
}

pub fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn or_dash(x: Option<String>) -> String {
    x.unwrap_or_else(|| "–".into())
}

fn seconds(ms: Option<f32>) -> String {
    or_dash(ms.map(|m| format!("{:.1} s", m / 1000.0)))
}

fn gb(mb: f32) -> String {
    if mb < 995.0 { format!("{mb:.0} MB") } else { format!("{:.1} GB", mb / 1000.0) }
}

/// Seconds since the newest frame; `None` while nobody says.
fn since_frame(t: &Told) -> Option<f32> {
    t.now.as_ref().map(|(_, at)| at.elapsed().as_secs_f32())
}

/// Whether the walk goes on: the room grows, and the phone is somewhere.
pub fn walking(t: &Told) -> bool {
    t.link == Link::There && !t.state.over && !t.state.done && !t.state.broken && t.state.finishing.is_none()
}

/// Pictures a second that went into the room, over the last seconds; those that were held back and came in together make it jump, on a walk without a board.
pub fn pace(t: &Told) -> Option<f32> {
    let ((a, n), (b, m)) = (t.paces.first()?, t.paces.last()?);
    let s = b.duration_since(*a).as_secs_f32();
    (s > 1.5).then(|| m.saturating_sub(*n) as f32 / s)
}

/// The three large ones: (what it is, the number).
pub fn large(t: &Told) -> [(&'static str, String); 3] {
    let size = t.size.map(|s| if t.thing { format!("{:.0} × {:.0} × {:.0} mm", s.length * 1000.0, s.width * 1000.0, s.height * 1000.0) } else { format!("{:.1} × {:.1} × {:.1} m", s.length, s.width, s.height) });
    let points = if t.dots >= 1_000_000 { format!("{:.2} million", t.dots as f64 / 1e6) } else { thousands(t.dots as u64) };
    [("scanned: length, width, height", or_dash(size)), ("of surface", if t.thing || t.dots == 0 { "–".into() } else { format!("{:.0} m²", t.area) }), ("points", points)]
}

/// The rest, on demand: (what it is, the number, whether it is amiss).
pub fn small(t: &Told, own: &Own) -> Vec<(String, String, bool)> {
    let (s, mut out) = (&t.state, Vec::new());
    let mut add = |name: &str, value: String, bad: bool| out.push((name.to_string(), value, bad));
    let live = walking(t);
    if !t.thing {
        let clock = |x: f32| format!("{}:{:02}", x as u32 / 60, x as u32 % 60);
        add("walk", or_dash(s.t.map(|x| clock((x - s.since.unwrap_or(0.0)).max(0.0)))), false);
        add("walked", or_dash(s.walked_m.map(|m| format!("{m:.1} m"))), false);
        if live {
            add("into the room", or_dash(pace(t).map(|p| format!("{p:.1} pictures/s"))), false);
            add("from the camera to the room", seconds(s.behind_ms), s.behind_ms.is_some_and(|m| m > 2500.0));
            add("from the camera to here", seconds(t.here_ms), false);
        }
        if s.seldom.is_some() && t.dots > 0 {
            add("seen little", format!("{:.0}% of the surface", 100.0 * t.seldom), false);
        }
        add("pictures in the room", or_dash(s.used.map(thousands)), false);
        if let Some(n) = s.held_back.filter(|n| *n > 0) {
            add("held back, not placed yet", thousands(n), false);
        }
        if let Some(n) = s.known_again {
            add("places known again", thousands(n), false);
        }
    }
    if live && let Some((now, at)) = &t.now {
        let fresh = at.elapsed().as_secs_f32() < SILENT_S;
        add("the phone's place, sure to", if now.sure && fresh { or_dash(now.unsure_mm.map(|m| format!("{m:.1} mm"))) } else { "lost".into() }, !now.sure || !fresh);
    }
    if let Some(m) = s.off_mm.filter(|_| s.done) {
        add("off the laser, half of it within", format!("{m:.0} mm"), false);
    }
    if let Some(m) = s.room_mb {
        add("the room on the card", gb(m), s.full > 0);
    }
    if let Some(c) = s.card.filter(|_| !s.done) {
        add("the builder on its card", gb(c.own), false);
        add("free on that card", format!("{} of {}", gb(c.free), gb(c.all)), c.free < TIGHT_MB);
    }
    add("this window on the card", gb(own.card_bytes as f32 / 1e6), false);
    if own.refused > 0 {
        add("not drawn here, for want of room", format!("{} pieces", thousands(own.refused as u64)), true);
    }
    add("this window's points in memory", gb(t.bytes as f32 / 1e6), false);
    add("this window", format!("{:.0} pictures/s, {:.1} ms each", own.pictures, own.card_ms), false);
    for w in &s.workers {
        let works = matches!(w.state.as_str(), "ready" | "ended");
        add(&w.name, if s.done || w.state == "ended" { format!("{} pictures", thousands(w.pictures)) } else if works { format!("{:.1} pictures/s", w.a_second) } else { w.state.clone() }, !works && !s.done);
    }
    out
}

/// What is to be said across the picture; an empty title: nothing.
pub fn say_of(t: &Told) -> Say {
    let s = &t.state;
    if t.stumbled {
        return say(Tone::Wrong, "This window has lost the thread", "It cannot read what the scan tells, and tries again. The scan goes on without it.");
    }
    match t.link {
        Link::TooNew => return say(Tone::Wrong, "This window is older than the scan", "Build it anew: viewer/README.md. The scan goes on without it."),
        // a room is still there though nobody has one any more: the guide has gone on to something else
        Link::Waiting | Link::NoRoom if t.dots > 0 => return if s.done { Say::default() } else { say(Tone::Calm, "The walk is over", "What it had at its end stays here.") },
        Link::Waiting => return say(Tone::Calm, "Waiting for the scan", "The room will grow here."),
        Link::NoRoom => return say(Tone::Calm, "No room yet", "It will grow here once a walk begins."),
        // the stream of a scan ends with it
        Link::Gone if t.thing => return say(Tone::Calm, "The scan is over", "What it had at its end stays here."),
        // a finished room needs nobody
        Link::Gone if !s.done => return say(Tone::Wrong, "The scan does not answer", if t.dots > 0 { "What was built stays here. It goes on by itself." } else { "It goes on by itself." }),
        _ => {}
    }
    if s.broken && !s.done {
        return say(Tone::Wrong, "The room broke off", "What came till then stays.");
    }
    if let Some(f) = s.finishing.filter(|_| !s.done) {
        return say(Tone::Calm, "Straightening the room", &format!("{:.0}%", 100.0 * f.clamp(0.0, 1.0)));
    }
    if s.over && !s.done && t.link == Link::There {
        return say(Tone::Calm, "Putting the rest together", "");
    }
    if walking(t) && !t.thing {
        // before the first pose nobody is lost: the place is being learnt
        let begun = s.camera.is_some() || !s.path.is_empty();
        if let Some(silent) = since_frame(t) {
            if silent > SILENT_S {
                return say(Tone::Wrong, "No picture from the phone", "Is it still on the Wi-Fi?");
            }
            if begun && lost_for(t).is_some_and(|x| x > LOST_S) {
                return if s.no_board { say(Tone::Now, "Lost. Hold still a moment", "then slowly sideways") } else { say(Tone::Now, "Lost, go back a little", "to what is on the screen, or to the board") };
            }
        }
        if s.apart || t.now.as_ref().is_some_and(|(n, _)| n.apart) {
            return say(Tone::Now, "Found again, but not where", "Go past something you have already filmed.");
        }
        if s.full > 0 && s.card.is_none_or(|c| c.free < 3.0 * TIGHT_MB) || s.card.is_some_and(|c| c.free < TIGHT_MB) {
            return say(Tone::Wrong, "The graphics card is full", if s.full > 0 { "Some of what you see is missing in the room." } else { "Close what else uses it, or finish the walk." });
        }
        if !begun && (s.grid.is_none() || s.workers.iter().any(|w| w.state == "starting")) {
            return say(Tone::Calm, "Waking the graphics cards", "");
        }
        if !begun {
            return say(Tone::Calm, "Learning the place", "The room begins once the phone knows where it is.");
        }
    }
    Say::default()
}

/// For how long the frames have come without a pose, s.
fn lost_for(t: &Told) -> Option<f32> {
    t.lost_since.map(|at: Instant| at.elapsed().as_secs_f32())
}

#[cfg(test)]
mod tests {
    include!("words_tests.rs");
}
