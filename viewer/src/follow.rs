//! Follows a scan on threads of its own, so that a feed that is slow, or gone, never holds the picture up: asks for the state, takes what is new of the cloud, and
//! hands it to whoever draws. What was taken stays, whatever becomes of the feed; when it answers again it goes on from there.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use bevy::math::{Mat3, Vec3};

use crate::feed::{self, Dot, Grid, Now, State};
use crate::http::Get;
use crate::room::{Room, Size};

/// Whoever draws the pieces.
pub trait Draws: Send + Sync + 'static {
    /// `low`, `span`: where the places of the dots are counted from, and over how much, m, z down. Without dots it is empty. `seldom`: it was seen little.
    fn put(&self, number: u64, low: Vec3, span: f32, dots: &[Dot], seldom: bool);
    fn clear(&self);
}

/// What of the feed there is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Link {
    /// Nobody has answered yet.
    #[default]
    Waiting,
    /// Somebody answers, and has no room.
    NoRoom,
    There,
    /// It answered, and does no more.
    Gone,
    /// It keeps to a version of the feed that this program does not know.
    TooNew,
    /// Read from a folder: there is nobody to answer.
    Folder,
}

/// All that is known of the scan at the moment, for the picture and the words.
#[derive(Clone, Default)]
pub struct Told {
    pub link: Link,
    pub state: State,
    /// When it was asked.
    pub at: Option<Instant>,
    pub now: Option<(Now, Instant)>,
    /// Since when the frames come without a pose.
    pub lost_since: Option<Instant>,
    /// Of the points that are there.
    pub dots: usize,
    pub area: f64,
    pub size: Option<Size>,
    pub bytes: usize,
    /// The share of the surface that was seen little, where the state tells it.
    pub seldom: f64,
    /// How old the newest picture was that is in the points when these came, ms: from the camera to here.
    pub here_ms: Option<f32>,
    /// `used` as it was told, to tell the pace by: (when, how many).
    pub paces: Vec<(Instant, u64)>,
    /// This program broke off at what it was told, and tries again.
    pub stumbled: bool,
    /// It is the preview of a scan of a thing: no colours, and no surface to be measured.
    pub thing: bool,
}

impl Told {
    fn see(&mut self, now: Now, at: Instant) {
        self.lost_since = if now.sure { None } else { self.lost_since.or(Some(at)) };
        self.now = Some((now, at));
    }
}

#[derive(Default)]
struct Both {
    told: Mutex<Told>,
    room: Mutex<Room>,
    /// Whether anything was handed over to be drawn since all of it went, and when that was.
    screen: Mutex<(bool, Option<Instant>)>,
    /// Another room, or the same begun anew: what was asked with numbers of the one before is asked from the beginning.
    turn: AtomicU64,
    over: AtomicBool,
    /// Whether somebody has a room: that is what is looked at then, and a thing only where there is none. Held by whoever takes the one or the other.
    has_room: Mutex<bool>,
}

/// Ends its threads when it goes.
pub struct Follow(Arc<Both>);

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// For how long nobody may answer before it is said, s: as many times as it is asked meanwhile.
const SILENT: Duration = Duration::from_secs(3);
/// At least so long what is on the screen stays before all of it may go: a picture that comes and goes again and again is a flash, and a danger for people with
/// photosensitive epilepsy, whatever feed asks for it.
const STAYS: Duration = Duration::from_secs(2);
/// The pace is told over so long.
pub const PACE_S: f32 = 8.0;

impl Follow {
    /// `address`: the guide's or the builder's, `/state` and the others are added; `host`: the scan of a thing, `easyscanner-host --view`.
    pub fn live(address: &str, host: Option<&str>, draws: Arc<dyn Draws>) -> std::io::Result<Follow> {
        let both = Arc::<Both>::default();
        let (mut room, mut now) = (Get::new(address)?, Get::new(address)?);
        let mut thing = host.map(Get::new).transpose()?;
        let follow = Follow(both.clone());
        let d = draws.clone();
        both.clone().keep_at("room", move |b| b.follow_room(&mut room, &*d))?;
        both.clone().keep_at("newest frame", move |b| b.follow_frames(&mut now))?;
        if let Some(mut g) = thing.take() {
            both.keep_at("thing", move |b| b.follow_thing(&mut g, &*draws))?;
        }
        Ok(follow)
    }

    /// The room alone, without where the phone is in it.
    pub fn room(address: &str, draws: Arc<dyn Draws>) -> std::io::Result<Follow> {
        let (both, mut room) = (Arc::<Both>::default(), Get::new(address)?);
        both.clone().keep_at("room", move |b| b.follow_room(&mut room, &*draws))?;
        Ok(Follow(both))
    }

    /// A finished room: `room.bin` and `room.json` of its folder.
    pub fn folder(folder: &Path, draws: &dyn Draws) -> Result<Follow, String> {
        let read = |name: &str| std::fs::read(folder.join(name)).map_err(|e| format!("{}: {e}", folder.join(name).display()));
        let state = State::read(&read("room.json")?).ok_or_else(|| format!("{}: no room.json that can be read", folder.display()))?;
        let grid = state.grid.clone().ok_or_else(|| format!("{}: its room.json has no grid", folder.display()))?;
        if state.too_new() {
            return Err(format!("{}: it was made by a newer Scan Tool; build this window anew", folder.display()));
        }
        let (_, pieces) = feed::pieces(&read("room.bin")?).ok_or_else(|| format!("{}: its room.bin breaks off", folder.display()))?;
        let both = Both::default();
        held(&both.room).on(&grid);
        both.take(&grid, pieces, draws);
        both.mark(&state, &grid, draws);
        both.measure();
        let mut t = held(&both.told);
        (t.link, t.state) = (Link::Folder, State { done: true, over: true, ..state });
        drop(t);
        Ok(Follow(Arc::new(both)))
    }

    pub fn told(&self) -> Told {
        held(&self.0.told).clone()
    }

    /// All that is there handed over once more, on a thread of its own: whoever draws has lost it, as when the card was reset.
    pub fn hand_over_again(&self, draws: Arc<dyn Draws>) {
        let both = self.0.clone();
        thread::spawn(move || {
            let all = held(&both.room).numbers();
            for number in all {
                // held meanwhile, so that a newer one does not come before it
                let room = held(&both.room);
                if let Some((low, span, dots)) = room.piece(number) {
                    both.hand_over(&*draws, number, low, span, dots, room.seldom(number));
                }
            }
        });
    }

    /// The point a look falls on: [`Room::hit`].
    pub fn hit(&self, eye: Vec3, ahead: Vec3, near: f32, below: f32) -> Option<Vec3> {
        held(&self.0.room).hit(eye, ahead, near, below)
    }
}

impl Drop for Follow {
    fn drop(&mut self) {
        self.0.over.store(true, Ordering::Relaxed);
    }
}

impl Both {
    /// A thread that does `what`, and begins it anew where it breaks off, whatever that was: a window that no longer follows, and does not say so, were worse.
    fn keep_at(self: Arc<Both>, name: &str, mut what: impl FnMut(&Both) + Send + 'static) -> std::io::Result<()> {
        thread::Builder::new().name(name.into()).spawn(move || {
            while catch_unwind(AssertUnwindSafe(|| what(&self))).is_err() {
                held(&self.told).stumbled = true;
                self.wait(1.0);
            }
        })?;
        Ok(())
    }

    fn wait(&self, s: f32) {
        thread::sleep(Duration::from_secs_f32(s));
    }

    fn goes_on(&self) -> bool {
        !self.over.load(Ordering::Relaxed)
    }

    fn take(&self, grid: &Grid, pieces: Vec<(i32, Vec<Dot>)>, draws: &dyn Draws) -> bool {
        let mut new = false;
        for (number, dots) in pieces {
            // drawn only where it is another: when a scan ends all of it is sent once more
            let mut room = held(&self.room);
            let corner = grid.corner(number);
            let for_draws = dots.clone();
            if room.put(number, dots) {
                let seldom = room.seldom(number);
                drop(room);
                self.hand_over(draws, number, corner, grid.span, &for_draws, seldom);
                new = true;
            }
        }
        new
    }

    /// Which pieces were seen little: they get another tag.
    fn mark(&self, state: &State, grid: &Grid, draws: &dyn Draws) {
        // where nobody says it any more, as of a room that was finished with --steady, what was said before is not true of it
        let seldom = state.seldom.as_deref().unwrap_or(&[]);
        let other = held(&self.room).mark(seldom);
        for (number, corner, dots) in &other {
            self.hand_over(draws, *number, *corner, grid.span, dots, seldom.contains(number));
        }
        if !other.is_empty() {
            let share = held(&self.room).share_seldom();
            held(&self.told).seldom = share;
        }
    }

    fn measure(&self) {
        let r = held(&self.room);
        let (dots, area, size, bytes, seldom) = (r.dots(), r.area(), r.size(), r.bytes(), r.share_seldom());
        drop(r);
        let mut t = held(&self.told);
        (t.dots, t.area, t.size, t.bytes, t.seldom) = (dots, area, size, bytes, seldom);
    }

    fn hand_over(&self, draws: &dyn Draws, number: i32, low: Vec3, span: f32, dots: &[Dot], seldom: bool) {
        held(&self.screen).0 = true;
        draws.put(u64::from(number.unsigned_abs()), low, span, dots, seldom);
    }

    /// All that is drawn goes, for something else is to come; not before it was there for a while.
    fn wipe(&self, draws: &dyn Draws) {
        let mut screen = held(&self.screen);
        if screen.0 {
            if let Some(left) = screen.1.and_then(|at| STAYS.checked_sub(at.elapsed())) {
                thread::sleep(left);
            }
            draws.clear();
            *screen = (false, Some(Instant::now()));
        }
    }

    fn begin_anew(&self, draws: &dyn Draws) {
        self.wipe(draws);
        held(&self.room).clear();
        self.turn.fetch_add(1, Ordering::Relaxed);
        *held(&self.told) = Told::default();
    }

    fn follow_room(&self, get: &mut Get, draws: &dyn Draws) {
        // the version we have, the one that was told last, and of which room; when somebody last had one
        let (mut version, mut last, mut of, mut heard) = (0, None, None::<Option<String>>, Instant::now());
        if held(&self.told).stumbled {
            // nobody knows what of it was drawn: all is taken once more, and what is on the screen stays till then
            held(&self.room).empty();
        }
        while self.goes_on() {
            let asked = Instant::now();
            let answer = get.get("/state");
            let mut state = match &answer {
                Ok((200, b)) => State::read(b),
                _ => None,
            };
            if let Some(s) = &state
                && s.version.is_none()
                && last.is_some()
                && of.as_ref() == Some(&s.out)
            {
                // the guide knows of the room, and who builds it does not answer: for a moment, or for good. That is no news of the room
                if s.broken {
                    heard = asked;
                    let mut t = held(&self.told);
                    (t.link, t.state.broken) = (Link::There, true);
                    drop(t);
                    self.wait(1.0);
                    continue;
                }
                state = None;
            }
            let Some(state) = state else {
                let (none, long) = (matches!(answer, Ok((404, _))), heard.elapsed() > SILENT);
                if long {
                    *held(&self.has_room) = false;
                }
                let mut t = held(&self.told);
                t.link = match t.link {
                    // whether a thing is there is for its own thread to say
                    l if t.thing => l,
                    // what is on the screen stays there all the same
                    Link::Waiting | Link::NoRoom => if none { Link::NoRoom } else { Link::Waiting },
                    l if !long => l,
                    _ => if none { Link::NoRoom } else { Link::Gone },
                };
                drop(t);
                self.wait(0.5);
                continue;
            };
            heard = asked;
            if state.too_new() {
                *held(&self.has_room) = true;
                let mut t = held(&self.told);
                (t.link, t.thing) = (Link::TooNew, false);
                drop(t);
                self.wait(1.0);
                continue;
            }
            let mut has_room = held(&self.has_room);
            let thing = held(&self.told).thing;
            if of.as_ref() != Some(&state.out) || thing || state.version.is_some_and(|v| v < version) {
                if of.is_some() || thing {
                    self.begin_anew(draws);
                }
                version = 0;
            }
            (of, last) = (Some(state.out.clone()), state.version);
            if !std::mem::replace(&mut *has_room, true) {
                // the last frame of the host is none of this room's, and there comes no other to take its place
                let mut t = held(&self.told);
                (t.now, t.lost_since) = (None, None);
            }
            drop(has_room);
            let done = state.done;
            let mut t = held(&self.told);
            // while no picture goes in there is no way from the camera to here that could be timed: it is the last one's age that grows
            let drawn_ms = state.drawn_ms.filter(|_| state.used > t.state.used);
            if let Some(n) = state.used {
                t.paces.push((asked, n));
                t.paces.retain(|(at, _)| at.elapsed().as_secs_f32() < PACE_S);
            }
            (t.link, t.at, t.thing, t.state) = (Link::There, Some(asked), false, state.clone());
            drop(t);
            let (mut new, mut whole) = (false, true);
            if let Some(grid) = &state.grid {
                if !held(&self.room).on(grid) {
                    self.wipe(draws);
                    self.measure();
                    version = 0;
                }
                while version < state.version.unwrap_or(0) && self.goes_on() {
                    let got = match get.get(&format!("/cloud?have={version}")) {
                        Ok((200, b)) => feed::pieces(&b),
                        _ => None,
                    };
                    let Some((v, pieces)) = got.filter(|(v, _)| *v > version) else {
                        whole = false;
                        break;
                    };
                    new |= self.take(grid, pieces, draws);
                    version = v;
                    if new && self.has_none() {
                        self.measure(); // the first of a large room is shown before the rest has come
                    }
                }
            }
            if let Some(grid) = &state.grid {
                self.mark(&state, grid, draws);
            }
            if new {
                self.measure();
            }
            if new && let Some(ms) = drawn_ms {
                held(&self.told).here_ms = Some(ms + asked.elapsed().as_secs_f32() * 1000.0);
            }
            held(&self.told).stumbled = false;
            self.wait(if done { 1.0 } else if whole { 0.35 } else { 0.1 });
        }
    }

    fn has_none(&self) -> bool {
        held(&self.told).dots == 0
    }

    fn follow_frames(&self, get: &mut Get) {
        let (mut n, mut turn) = (0, 0);
        while self.goes_on() {
            let begun = self.turn.load(Ordering::Relaxed);
            if begun != turn {
                (n, turn) = (0, begun);
            }
            let asked = Instant::now();
            match get.get(&format!("/now?after={n}")) {
                Ok((200, b)) if !b.is_empty() => {
                    if let Some(now) = Now::read(&b) {
                        n = now.n;
                        held(&self.told).see(now, asked);
                    }
                    // no more than the camera has
                    self.wait((0.033 - asked.elapsed().as_secs_f32()).max(0.002));
                }
                Ok((200 | 204, _)) => self.wait(0.02),
                // an older builder, or none: the state's `camera` has to do
                _ => self.wait(0.6),
            }
        }
    }

    fn follow_thing(&self, get: &mut Get, draws: &dyn Draws) {
        let (mut have, mut ts, mut heard) = (0, 0, None::<Instant>);
        while self.goes_on() {
            if *held(&self.has_room) {
                (have, ts, heard) = (0, 0, None);
                self.wait(0.5);
                continue;
            }
            let cloud = get.get(&format!("/cloud?have={have}"));
            let frame = get.get(&format!("/frame?after={ts}"));
            let there = cloud.is_ok() && frame.is_ok();
            let has_room = held(&self.has_room);
            if *has_room {
                continue;
            }
            let thing = held(&self.told).thing;
            if let Ok((200, b)) = &cloud
                && let Some((number, dots)) = feed::preview(b)
                && (thing || !dots.is_empty())
            {
                if !thing {
                    // a scan of a thing has begun: a room that is there still is not what is looked at any more
                    self.begin_anew(draws);
                    held(&self.told).thing = true;
                }
                have = number;
                let (grid, dots) = as_piece(&dots);
                // it grows beyond its bounds many times a second, and is one piece that brings its own: the new takes the place of the old, and nothing is wiped
                if !held(&self.room).on(&grid) && dots.is_empty() {
                    self.hand_over(draws, 0, grid.low, grid.span, &[], false);
                }
                self.take(&grid, vec![(0, dots)], draws);
                self.measure();
            }
            let mut t = held(&self.told);
            // while a room is on the screen the frames alone are no thing: they are those of its walk, or of a calibration
            if t.thing || t.dots == 0 {
                if let Ok((200, b)) = &frame
                    && let Some((at, now)) = of_frame(b)
                {
                    ts = at;
                    t.see(now, Instant::now());
                }
                if there {
                    (heard, t.thing, t.link) = (Some(Instant::now()), true, Link::There);
                } else if heard.is_some_and(|h| h.elapsed() > SILENT) {
                    // the stream of a scan ends with it: the next has numbers of its own
                    t.link = Link::Gone;
                    (have, ts) = (0, 0);
                }
            }
            t.stumbled = false;
            drop(t);
            drop(has_room);
            self.wait(if there { 0.12 } else { 0.8 });
        }
    }
}

/// The preview's points (mm, how sure) as one piece of a room.
fn as_piece(dots: &[[f32; 4]]) -> (Grid, Vec<Dot>) {
    let places = || dots.iter().map(|d| Vec3::new(d[0], d[1], d[2]) / 1000.0).filter(|p| p.is_finite());
    let (low, high) = places().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
    // in steps of 10 cm, so that it is the same grid while the thing grows a little
    let low = if low.x > high.x { Vec3::ZERO } else { ((low - 0.05) * 10.0).floor() / 10.0 };
    let span = (((high - low).max_element().max(0.1) + 0.05) * 5.0).ceil() / 5.0;
    let grid = Grid { low, pieces: [1, 1, 1], side: span, cube: 0.0, span, step: 0.001 };
    let of = |d: &[f32; 4]| {
        let p = (Vec3::new(d[0], d[1], d[2]) / 1000.0 - low) / span * 65535.0;
        // as the guide's page has them: the surer the lighter
        let colour = [[30, 90, 68], [70, 170, 130], [100, 215, 168], [130, 250, 200]][(d[3].max(0.0) as usize).min(3)];
        Dot { at: p.round().to_array().map(|x| x as u16), normal: [0, 0], colour, who: 0 }
    };
    (grid, dots.iter().filter(|d| d[..3].iter().all(|x| x.is_finite())).map(of).collect())
}

/// When a frame of the host was taken, and where the camera was then: of its header (android/core/engine/src/frame_out.rs).
fn of_frame(b: &[u8]) -> Option<(i64, Now)> {
    const DETECTED: usize = 2;
    const CAMERA: usize = 4;
    const ROLL: usize = 7;
    const SIGMA_MM: usize = 72;
    let end = b.iter().position(|c| *c == b'\n')?;
    let j = feed::json(&b[..end])?;
    let (ts, n) = (j["ts_ns"].as_i64()?, j["header"].as_u64()? as usize);
    let h: Vec<f32> = bytemuck::pod_collect_to_vec(b.get(end + 1..end + 1 + 4 * n)?);
    let at = |i: usize| h.get(i).copied().unwrap_or(f32::NAN);
    let place = Vec3::new(at(CAMERA), at(CAMERA + 1), at(CAMERA + 2)) / 1000.0;
    let turn = Mat3::from_rotation_z(at(ROLL + 2).to_radians()) * Mat3::from_rotation_y(at(ROLL + 1).to_radians()) * Mat3::from_rotation_x(at(ROLL).to_radians());
    let sure = at(DETECTED) == 1.0 && place.is_finite() && turn.is_finite();
    let pose = sure.then(|| (feed::up(place), Mat3::from_cols(feed::up(turn.x_axis), feed::up(turn.y_axis), feed::up(turn.z_axis))));
    Some((ts, Now { n: ts, sure, pose, unsure_mm: Some(at(SIGMA_MM)).filter(|x| x.is_finite()), line: Vec::new(), apart: false }))
}

#[cfg(test)]
mod tests {
    include!("follow_tests.rs");
}
